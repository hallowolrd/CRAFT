"""Detached exact SGD token contribution accounting for SwitchViT Top-2 MoE."""
from dataclasses import dataclass
import numpy as np
import torch
from fed.switch_vit import MoEFFN


@dataclass(frozen=True)
class ExpertGroup:
    key: str
    layer: int
    expert: int
    partners: tuple
    names: tuple
    shapes: tuple
    sizes: tuple

    @property
    def dim(self):
        return sum(self.sizes)


def expert_groups(model, scope):
    if scope not in ('fc2', 'all'):
        raise ValueError('route_vr_scope must be fc2 or all')
    groups = []
    for path, moe in model.named_modules():
        if not isinstance(moe, MoEFFN):
            continue
        if moe.top_k != 2:
            raise ValueError('route VR diagnostics require Top-2')
        for e, expert in enumerate(moe.experts):
            key = f'{path}.experts.{e}'
            layers = ('fc2',) if scope == 'fc2' else ('fc1', 'fc2')
            params = [(f'{key}.{l}.{n}', p) for l in layers
                      for n, p in getattr(expert, l).named_parameters(recurse=False)]
            groups.append(ExpertGroup(key, int(path.split('.')[1])+1, e,
                                      tuple(j for j in range(moe.num_experts) if j != e),
                                      tuple(n for n,p in params), tuple(tuple(p.shape) for n,p in params),
                                      tuple(p.numel() for n,p in params)))
    if not groups:
        raise ValueError('route VR diagnostics require SwitchViT MoE groups')
    return groups


def flatten_update(group, client_state, global_state):
    # Sign convention: local model minus its starting global model.
    return torch.cat([(client_state[n].detach().cpu().float() - global_state[n].detach().cpu().float()).reshape(-1)
                      for n in group.names]).numpy()


class RoutePairCollector:
    """Hooks never return modified tensors. Gate is already included in dL/dout.

    For a linear layer, per-pair SGD delta is -lr * [grad.T @ input, grad.sum].
    Accumulate with the true batch CE reduction, not an extra division or gate.
    """
    def __init__(self, model, scope, lr):
        self.groups = expert_groups(model, scope)
        self.lr = float(lr)
        self.records = {}
        self.by_key = {g.key:g for g in self.groups}
        self.context = {}
        self.handles = []
        self.modules = dict(model.named_modules())
        self.moes = []
        for g in self.groups:
            dev = next(self.modules[g.key].parameters()).device
            k = len(g.partners)
            self.records[g.key] = dict(parts=torch.zeros(k,g.dim,device=dev),
                counts=torch.zeros(k,device=dev,dtype=torch.int64),
                gate=torch.zeros(k,device=dev), route_exposure=torch.zeros(k,device=dev),
                task_counts=torch.zeros(k,device=dev,dtype=torch.int64),
                task_gate=torch.zeros(k,device=dev), exposure=torch.zeros(k,device=dev))
            offset = 0
            for l in ('fc2',) if scope == 'fc2' else ('fc1','fc2'):
                linear = self.modules[f'{g.key}.{l}']
                self.handles.append(linear.register_forward_hook(self._hook(g, offset, linear, l == "fc2")))
                offset += sum(p.numel() for p in linear.parameters(recurse=False))
        for path, m in self.modules.items():
            if isinstance(m, MoEFFN):
                m.route_pair_observer = self._observer(path)
                self.moes.append(m)

    def _observer(self, path):
        def observe(e, other, weights, batch_size):
            key = f'{path}.experts.{e}'
            g = self.by_key[key]
            with torch.no_grad():
                masks = tuple(other.detach() == j for j in g.partners)
                w = weights.detach().float()
                counts = torch.stack([m.sum() for m in masks])
                mass = torch.stack([(w*m).sum() for m in masks])
                r = self.records[key]
                r['counts'].add_(counts)
                r['gate'].add_(mass)
                # Effective gate exposure includes lr, batch CE normalization,
                # and local step count. Parameter contribution already gate-weighted.
                r['route_exposure'].add_(mass, alpha=self.lr/int(batch_size))
                self.context[key] = (masks, w, int(batch_size))
        return observe

    def _hook(self, g, offset, linear, is_fc2):
        nw = linear.weight.numel()
        has_bias = linear.bias is not None
        nb = linear.bias.numel() if has_bias else 0
        def forward_hook(module, inputs, out):
            x = inputs[0].detach().float()
            masks, gate, batch_size = self.context[g.key]
            def backward_hook(grad):
                with torch.no_grad():
                    grad = grad.detach().float()
                    r = self.records[g.key]
                    buf = r['parts']
                    if is_fc2:
                        # In a CLS classifier, routed patch tokens in the last
                        # layer may have exactly zero task gradient. Record both
                        # total and task-bearing gate exposure; use the latter
                        # in the predictor, without multiplying the gradient again.
                        active = grad.ne(0).any(dim=-1)
                        active_masks = tuple(mask & active for mask in masks)
                        mass = torch.stack([(gate*m).sum() for m in active_masks])
                        r['task_counts'].add_(torch.stack([m.sum() for m in active_masks]))
                        r['task_gate'].add_(mass)
                        r['exposure'].add_(mass, alpha=self.lr/batch_size)
                    for j, mask in enumerate(masks):
                        dx, dg = x[mask], grad[mask]
                        if dx.shape[0] == 0:
                            continue
                        buf[j, offset:offset+nw].add_((dg.T @ dx).reshape(-1), alpha=-self.lr)
                        if has_bias:
                            buf[j, offset+nw:offset+nw+nb].add_(dg.sum(dim=0), alpha=-self.lr)
                return None
            out.register_hook(backward_hook)
            return None
        return forward_hook

    def finish(self):
        for handle in self.handles:
            handle.remove()
        for m in self.moes:
            m.route_pair_observer = None
        self.context.clear()
        return {key: {n: t.detach().cpu().numpy().copy() for n,t in r.items()}
                for key,r in self.records.items()}
