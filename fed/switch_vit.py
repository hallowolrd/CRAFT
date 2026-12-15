"""SwitchViT: a Switch-Transformer style Vision Transformer for CIFAR-10.

Ported for the CRAFT transfer experiment. The architecture follows the
specification of the execution plan:

  * patch embedding: Conv2d(kernel=4, stride=4) -> 256 dims, 64 patch tokens
  * one learnable CLS token + learnable position embedding -> 65 tokens
  * 6 pre-LN transformer blocks, 4 attention heads, hidden size 256, dropout 0
  * dense FFN (256 -> 1024 -> 256, GELU) on blocks 1, 3, 5
  * top-2 MoE with 4 independent experts (same FFN shape) on blocks 2, 4, 6
  * classifier: CLS -> LayerNorm -> Linear(256, 10)

Routing: per-token Linear(256, 4) logits, FP32 softmax over the four experts,
the two highest-probability experts are computed and their outputs are summed
with the *raw* four-way softmax probabilities as weights (the two weights do
not need to sum to one). capacity_factor=0.0, no token dropping, aux loss off.

Total parameter count is 9,504,278.
"""

from typing import List, Optional

import torch
import torch.nn as nn

__all__ = ["SwitchViT", "MoEFFN", "DenseFFN", "build_switch_vit"]


class DenseFFN(nn.Module):
    """Two-layer GELU feed-forward network used as a dense FFN and as an expert."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MoEFFN(nn.Module):
    """Top-k mixture-of-experts feed-forward layer with no capacity limit."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if not 0 < top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts].")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList(
            [DenseFFN(dim, hidden_dim) for _ in range(num_experts)]
        )
        # Diagnostics filled in by forward(); not part of the parameter set.
        self.last_token_count = 0
        self.last_dispatch_count = 0
        # Per-expert dispatch counters for the activation-frequency rho variant.
        # They are only accumulated while ``collect_dispatch_counts`` is True, so
        # the default path performs no extra bookkeeping beyond a bool check.
        self.collect_dispatch_counts = False
        self.expert_dispatch_counts = [0] * self.num_experts
        # Class-conditional dispatch counters, used only by the CRAFT
        # diagnostics: ``route_class_counts[e, c]`` counts the tokens expert ``e``
        # received from class ``c`` during the current round.  Enabled by the
        # client only when the diagnostics are on; the forward maths is identical.
        self.collect_route_classes = False
        self.route_class_counts = None
        # Optional [CLS/patch, count/gate mass, expert, class] on CPU.
        self.diagnostic_routes = None

    def reset_dispatch_counts(self) -> None:
        """Clear the per-expert dispatch counters."""
        for expert_id in range(self.num_experts):
            self.expert_dispatch_counts[expert_id] = 0

    def enable_route_class_counts(self, num_classes: int) -> None:
        """Start counting how many tokens of each class reached each expert."""
        self.collect_route_classes = True
        self.route_class_counts = torch.zeros(
            self.num_experts, int(num_classes), dtype=torch.int64
        )

    def disable_route_class_counts(self) -> None:
        """Stop the class-conditional counting and keep the last matrix."""
        self.collect_route_classes = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, num_tokens, _ = x.shape
        logits = self.router(x)
        # Routing probabilities are computed in FP32 regardless of model dtype.
        probs = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
        topk_prob, topk_idx = torch.topk(probs, self.top_k, dim=-1)

        labels = None
        if self.collect_route_classes:
            from fed.craft_diagnostics import get_current_labels

            labels = get_current_labels()
            if labels is not None and int(labels.numel()) != batch:
                labels = None

        out = x.new_zeros(x.shape)
        dispatched = 0
        for expert_id in range(self.num_experts):
            selected = topk_idx == expert_id  # [B, N, K]
            token_mask = selected.any(dim=-1)  # [B, N]
            if not bool(token_mask.any()):
                continue
            b_idx, n_idx = token_mask.nonzero(as_tuple=True)
            # Raw softmax probability of this expert for the routed tokens.
            weights = (topk_prob * selected.to(topk_prob.dtype)).sum(dim=-1)[b_idx, n_idx]
            tokens = x[b_idx, n_idx]
            observer = getattr(self, "route_pair_observer", None)
            if observer is not None:
                # Top-2 indices are unique; the other routed expert is the sum
                # minus this expert. Observer reads detached values only.
                other = topk_idx[b_idx, n_idx].sum(dim=-1) - expert_id
                observer(expert_id, other, weights, batch)
            expert_out = self.experts[expert_id](tokens) * weights.unsqueeze(-1)
            out = out.index_put((b_idx, n_idx), expert_out, accumulate=True)
            dispatched += int(tokens.shape[0])
            if self.collect_dispatch_counts:
                self.expert_dispatch_counts[expert_id] += int(tokens.shape[0])
            if labels is not None and self.route_class_counts is not None:
                # Attribute every dispatched token to its true class; counting
                # only, never part of the graph.
                histogram = torch.bincount(
                    labels[b_idx].detach(),
                    minlength=self.route_class_counts.shape[1],
                )
                self.route_class_counts[expert_id] += histogram.to(
                    self.route_class_counts.device
                )[: self.route_class_counts.shape[1]]
                if self.diagnostic_routes is not None:
                    # Detached CPU accumulation; never changes the routing graph.
                    cls = labels[b_idx].detach().cpu()
                    patch = (n_idx != 0).detach().cpu()
                    gate = weights.detach().float().cpu()
                    for part, mask in enumerate((~patch, patch)):
                        c = cls[mask]
                        width = self.diagnostic_routes.shape[-1]
                        self.diagnostic_routes[part, 0, expert_id] += torch.bincount(c, minlength=width)
                        self.diagnostic_routes[part, 1, expert_id] += torch.bincount(c, weights=gate[mask], minlength=width)

        self.last_token_count = int(batch * num_tokens)
        self.last_dispatch_count = dispatched
        return out


class Block(nn.Module):
    """Pre-LN transformer block with either a dense FFN or a MoE FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden: int,
        use_moe: bool,
        num_experts: int,
        top_k: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        if use_moe:
            self.ffn = MoEFFN(dim, mlp_hidden, num_experts=num_experts, top_k=top_k)
        else:
            self.ffn = DenseFFN(dim, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class SwitchViT(nn.Module):
    """CIFAR-10 Switch Transformer (ViT backbone with top-2 MoE blocks)."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.ignore_head = bool(getattr(cfg, "ignore_head", False))

        img_size = int(getattr(cfg, "input_size", 32))
        patch_size = int(getattr(cfg, "patch_size", 4))
        in_chans = int(getattr(cfg, "in_chans", 3))
        dim = int(getattr(cfg, "dim", 256))
        depth = int(getattr(cfg, "depth", 6))
        num_heads = int(getattr(cfg, "num_heads", 4))
        mlp_ratio = float(getattr(cfg, "mlp_ratio", 4.0))
        num_experts = int(getattr(cfg, "num_experts", 4))
        top_k = int(getattr(cfg, "top_k", 2))
        num_classes = int(cfg.num_classes)
        # Blocks 2, 4, 6 (1-indexed) are MoE layers: indices 1, 3, 5.
        moe_layers = tuple(int(i) for i in getattr(cfg, "moe_layers", (1, 3, 5)))

        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size.")
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        mlp_hidden = int(dim * mlp_ratio)

        self.patch_embed = nn.Conv2d(
            in_chans, dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim))

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_hidden=mlp_hidden,
                    use_moe=layer_id in moe_layers,
                    num_experts=num_experts,
                    top_k=top_k,
                )
                for layer_id in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        self.apply(_init_module)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, dim]
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches + 1, dim]
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x[:, 0])

    def moe_layers(self) -> List[MoEFFN]:
        """Return every MoE FFN module in layer order."""
        return [m for m in self.modules() if isinstance(m, MoEFFN)]


def _init_module(module: nn.Module) -> None:
    """Apply the specified initialisation, skipping nn.MultiheadAttention."""
    if isinstance(module, nn.MultiheadAttention):
        # The attention input/output projections keep PyTorch's default init.
        return
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        return
    if isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
        return
    for child in module.children():
        _init_module(child)


def build_switch_vit(cfg) -> SwitchViT:
    """Build the SwitchViT model described by ``cfg``."""
    return SwitchViT(cfg)

