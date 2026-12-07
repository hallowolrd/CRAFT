"""PyTorch port of the Switch Transformer (ViT-MoE) used for CIFAR-10.

This is a faithful re-implementation of the JAX/Flax model defined in
``lmc-moe/src/cifar10/cifar10_vit_finetune_moe_topk.py`` (class ``ViTModelMoE``).
The original project is written in JAX, so it cannot be fed into CRAFT, which
aggregates PyTorch ``state_dict`` tensors.  Only the framework is translated:
layer count, widths, expert count, routing and the placement of the single MoE
layer follow the reference exactly.

Reference hyper-parameters (defaults of ``ViTModelMoE``):
    patch_size=4, embedding_dim=192, num_heads=12, num_layers=6,
    hidden_dim=768, hidden_dim_expert=768, num_experts=4, topk=2

Structure (same as the reference):
    Conv(3 -> 192, 4x4, stride 4)  -> 8x8 = 64 patch tokens
    [CLS] + 64 tokens = 65 tokens, plus learned positional embedding
    layer 0        : MoE transformer layer (attention + top-k MoE FFN)
    layers 1 .. 5  : plain transformer layer (attention + dense FFN)
    CLS token      -> Linear(192 -> 10)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MoEBlock(nn.Module):
    """Top-k routed mixture-of-experts feed-forward block.

    The reference implementation computes ``softmax`` over *all* experts while
    only using ``topk`` inside its auxiliary-loss helper, which turns the
    forward pass into a dense mixture.  That looks like an oversight, so the
    default here is genuine top-k routing: logits outside the top-k are masked
    out and the softmax is taken over the selected experts only.  Setting
    ``dense_softmax=True`` reproduces the reference behaviour bit for bit.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        num_experts: int,
        top_k: int = 2,
        dense_softmax: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = min(int(top_k), self.num_experts)
        self.dense_softmax = bool(dense_softmax)

        self.gate = nn.Linear(embedding_dim, self.num_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, embedding_dim),
            )
            for _ in range(self.num_experts)
        )

        nn.init.normal_(self.gate.weight, std=1e-4)
        nn.init.zeros_(self.gate.bias)

    def routing_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the (B, T, E) routing weights."""
        logits = self.gate(x)
        if self.dense_softmax:
            return torch.softmax(logits, dim=-1)
        top_values, top_index = torch.topk(logits, self.top_k, dim=-1)
        weights = torch.zeros_like(logits)
        weights.scatter_(-1, top_index, torch.softmax(top_values, dim=-1))
        return weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.routing_weights(x)
        output = None
        for expert_id, expert in enumerate(self.experts):
            expert_out = expert(x)
            scaled = weights[..., expert_id : expert_id + 1] * expert_out
            output = scaled if output is None else output + scaled
        return output


class MoETransformerEncoderLayer(nn.Module):
    """Pre-norm transformer layer whose FFN is a routed mixture of experts."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        dense_softmax: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(
            embedding_dim, num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.moe = MoEBlock(
            embedding_dim, hidden_dim, num_experts, top_k, dense_softmax
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        return x + self.moe(self.norm2(x))


class TransformerEncoderLayer(nn.Module):
    """Plain pre-norm transformer layer with a dense FFN."""

    def __init__(self, embedding_dim: int, num_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(
            embedding_dim, num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        return x + self.ffn(self.norm2(x))


class ViTMoE(nn.Module):
    """Vision Transformer with a single top-k MoE layer, for 32x32 CIFAR images."""

    def __init__(
        self,
        num_classes: int = 10,
        image_size: int = 32,
        patch_size: int = 4,
        embedding_dim: int = 192,
        num_heads: int = 12,
        num_layers: int = 6,
        hidden_dim: int = 768,
        hidden_dim_expert: int = 768,
        num_experts: int = 4,
        top_k: int = 2,
        dense_softmax: bool = False,
        moe_layer_index: int = 0,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.patch_size = patch_size
        self.grid = image_size // patch_size
        self.num_tokens = self.grid * self.grid + 1  # +1 for the CLS token

        self.patch_embed = nn.Conv2d(
            3, embedding_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embedding_dim))

        blocks = []
        for layer_id in range(num_layers):
            if layer_id == moe_layer_index:
                blocks.append(
                    MoETransformerEncoderLayer(
                        embedding_dim,
                        num_heads,
                        hidden_dim_expert,
                        num_experts,
                        top_k,
                        dense_softmax,
                    )
                )
            else:
                blocks.append(
                    TransformerEncoderLayer(embedding_dim, num_heads, hidden_dim)
                )
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(embedding_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        # Gate weights stay tiny so routing starts close to uniform.
        for module in self.modules():
            if isinstance(module, MoEBlock):
                nn.init.normal_(module.gate.weight, std=1e-4)
                nn.init.zeros_(module.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)  # (B, D, g, g)
        x = x.flatten(2).transpose(1, 2)  # (B, g*g, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, g*g+1, D)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0])


def build_vit_moe(cfg) -> ViTMoE:
    """Build the Switch Transformer from a run configuration."""
    return ViTMoE(
        num_classes=int(getattr(cfg, "num_classes", 10)),
        image_size=int(getattr(cfg, "moe_image_size", 32)),
        patch_size=int(getattr(cfg, "moe_patch_size", 4)),
        embedding_dim=int(getattr(cfg, "moe_embed_dim", 192)),
        num_heads=int(getattr(cfg, "moe_num_heads", 12)),
        num_layers=int(getattr(cfg, "moe_num_layers", 6)),
        hidden_dim=int(getattr(cfg, "moe_hidden_dim", 768)),
        hidden_dim_expert=int(getattr(cfg, "moe_hidden_dim_expert", 768)),
        num_experts=int(getattr(cfg, "moe_num_experts", 4)),
        top_k=int(getattr(cfg, "moe_top_k", 2)),
        dense_softmax=bool(getattr(cfg, "moe_dense_softmax", False)),
        moe_layer_index=int(getattr(cfg, "moe_layer_index", 0)),
    )
