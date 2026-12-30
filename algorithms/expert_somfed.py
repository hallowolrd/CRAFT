"""SOMFed, author preprint SSRN 5016946, Algorithms 1-2 and Sec. 3.2-3.4.

Use a fixed bank of eight Switch experts. Each client runs MASS on its own
unlabelled training inputs. One slot across blocks represents one feature
extractor. Text uses cyclic shifts instead of image rotation. Peer hiring
is simulated by the server, with no blockchain or variable-size bank.
Each user keeps a private gate. A pooled gate is used only for global
evaluation. The shared Switch backbone and head retain sample weighting.
"""

from itertools import product
from math import comb, pi, sqrt

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset

import base


ALGORITHM_NAME = "expert_somfed"


def views(x):
    """Four transformations, retaining text boundaries and padding."""
    if x.ndim == 4:
        return torch.stack([x.rot90(i, (-2, -1)) for i in range(4)], dim=1)
    n = (x.ne(0).sum(-1, keepdim=True) - 2).clamp_min(1)
    pos = torch.arange(x.size(-1), device=x.device)
    inside = (pos > 0) & (pos <= n) & (x != 0)
    shifted = []
    for i in range(4):
        src = (pos - 1 + (n * i // 4)) % n + 1
        shifted.append(x.gather(-1, torch.where(inside, src, pos)))
    return torch.stack(shifted, dim=1)


def set_lengths(model, args):
    # SwitchSmall8 packs the valid tokens of all sequences into a single row.
    x = args[0]
    lengths = x.ne(0).flatten(1).sum(1) if x.ndim < 4 else None
    for layer in model.moe_layers():
        layer.lengths = lengths


class HardGateFFN(base.MoEFFN):
    """Classify each example with a multi-head gate on frozen expert features."""

    def __init__(self, layer):
        d, n = layer.router.in_features, layer.num_experts
        # Retain the initialized bank and the base layer's diagnostic fields.
        with torch.device("meta"):
            super().__init__(d, layer.experts[0].fc1.out_features, n, 1,
                             switch_dropout=0.0 if layer.switch else None)
        self.experts = layer.experts
        self.router = nn.Linear(d * n, n).to(layer.router.weight)
        self.lengths = self.capture = None

    @torch.no_grad()
    def extract(self, pooled):
        features = torch.stack([expert(pooled) for expert in self.experts], dim=-2)
        return F.layer_norm(features, (pooled.size(-1),))

    def forward(self, x, *, aux=None):
        with torch.no_grad():
            if self.lengths is None:
                pooled = x.mean(1)
            else:
                pooled = torch.segment_reduce(x.squeeze(0), "mean", lengths=self.lengths)
            if self.capture is not None:
                self.capture.append(pooled.unflatten(0, (-1, 4)))
            winner = self.router(self.extract(pooled).flatten(1)).argmax(1)
            if self.lengths is not None:
                winner = winner.repeat_interleave(self.lengths, output_size=x.shape[1]).unsqueeze(0)
            else:
                winner = winner[:, None].expand(-1, x.size(1))
        if aux is not None:
            aux.append(x.new_zeros(()))
        out = torch.zeros_like(x)
        for j, expert in enumerate(self.experts):
            rows, cols = (winner == j).nonzero(as_tuple=True)
            if len(rows):
                out[rows, cols] = expert(x[rows, cols])
                if self.collect_dispatch_counts:
                    self.expert_dispatch_counts[j] += len(rows)
        self.last_token_count = self.last_dispatch_count = x.size(0) * x.size(1)
        return out


def cluster_splits(features, classes, rng):
    """K-means++ on original views. Reserve near-centroid data for validation."""
    x = features[:, 0].flatten(1)
    k = min(classes, len(x) // 2)
    if not k:
        return []
    centers = [x[torch.randint(len(x), (), generator=rng)]]
    nearest = (x - centers[0]).square().sum(-1)
    for _ in range(1, k):
        if nearest.sum() <= 0:
            break
        centers.append(x[torch.multinomial(nearest, 1, generator=rng).item()])
        nearest = torch.minimum(nearest, (x - centers[-1]).square().sum(-1))
    centers = torch.stack(centers)
    groups = torch.full((len(x),), -1, dtype=torch.long)
    for _ in range(20):
        labels = torch.cdist(x, centers).argmin(1)
        if labels.equal(groups):
            break
        groups = labels
        counts = torch.bincount(groups, minlength=len(centers))[:, None]
        sums = torch.zeros_like(centers).index_add_(0, groups, x)
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    splits = []
    for i, center in enumerate(centers):
        idx = (groups == i).nonzero().flatten()
        if len(idx) < 2:
            continue
        ordered = idx[(x[idx] - center).square().sum(-1).argsort()]
        m = max(1, round(len(idx) * 0.1))
        train = ordered[m:][torch.randperm(len(idx) - m, generator=rng)]
        splits.append((train, ordered[:m]))
    return splits


def beta_cutoffs(epochs):
    # Pr(Beta(1+a,1+s-a) > .5) equals the binomial CDF through a for s+1
    # fair coin tosses. Tabulate the first a that crosses delta each step.
    thresholds = []
    for s in range(1, epochs + 1):
        cumulative = 0
        for a in range(s + 2):
            cumulative += comb(s + 1, a)
            if cumulative > 0.95 * 2 ** (s + 1):
                thresholds.append(a)
                break
    return thresholds


CUTOFFS = beta_cutoffs(50)
# Fractions of available training and validation examples, epochs and LR.
GRID = torch.tensor(list(product((0.5, 1.), (0.5, 1.), (5, 10, 20, 50),
                                 (1e-4, 5e-4, 1e-3))), dtype=torch.float64)


def propose(kernel, history, objective):
    """Independent Gaussian process and expected improvement for each cluster."""
    cross = kernel[history]
    system = cross.gather(2, history[:, None, :].expand(-1, history.size(1), -1))
    system = system + torch.eye(history.size(1)) * 1e-6
    projection = torch.linalg.solve(system, cross)
    y = (objective - objective.mean(1, keepdim=True)) / objective.std(
        1, keepdim=True, unbiased=False).clamp_min(1e-8)
    gain = (projection * y[..., None]).sum(1) - y.amax(1, keepdim=True)
    std = (1 - (cross * projection).sum(1)).clamp_min(1e-12).sqrt()
    z = gain / std
    ei = gain * torch.special.ndtr(z) + std * torch.exp(-z.square() / 2) / sqrt(2 * pi)
    return ei.scatter_(1, history, -torch.inf).argmax(1)


def probe_trial(train, valid, ntrain, nvalid, params, initial):
    """One FC per (cluster, expert), four transformations per original sample.

    Fit probes in parallel with the analytic softmax-CE gradient and Adam.
    One batch per cluster and epoch, capped at 64 transformed training views.
    """
    def mask(size, count, fraction):
        limit = (count * fraction).ceil().long().clamp_min(1)
        return (torch.arange(size) < limit[:, None]).repeat_interleave(4, dim=1)[:, None]

    fit = mask(train.size(2) // 4, ntrain, params[:, 0])
    held = mask(valid.size(2) // 4, nvalid, params[:, 1])
    epochs = params[:, 2].long()
    lr = params[:, 3].float()[:, None, None, None]
    truth = F.one_hot(torch.arange(train.size(2)) % 4, 4).float()
    weights = initial.expand(*train.shape[:2], -1, -1).clone()
    hits = torch.zeros(train.shape[:2], dtype=torch.long)
    entire = torch.zeros_like(hits, dtype=torch.bool)
    first = second = 0
    last = train.new_zeros((*train.shape[:2], 5))
    for step in range(int(epochs.max())):
        # Algorithm 2 including the mean/median gap from Sec. 3.4.2.
        logp = (train @ weights).log_softmax(-1)
        losses = -(logp * truth).sum(-1)
        mean = (losses * fit).sum(-1) / fit.sum(-1)
        ordered = losses.masked_fill(~fit, torch.inf).sort(-1).values
        mid = (fit.sum(-1) // 2).expand_as(hits).unsqueeze(-1)
        median = ((ordered.gather(-1, mid - 1) + ordered.gather(-1, mid)) / 2).squeeze(-1)
        skew = ((losses - mean[..., None]).pow(3) * fit).sum(-1)
        hits += (~entire) & (skew > 0) & (median + 0.4 < mean)
        entire |= hits >= CUTOFFS[step]
        keep = fit & (entire[..., None] | (losses <= mean[..., None]))
        error = (logp.exp() - truth) * keep[..., None]
        grad = train.transpose(-2, -1) @ error / keep.sum(-1).clamp_min(1)[..., None, None]
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad.square()
        weights -= lr * (first / (1 - 0.9 ** (step + 1))) / (
            (second / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8)
        evaluating = (epochs > step) & (epochs <= step + 5)
        if evaluating.any():
            pred = (valid @ weights).argmax(-1)
            correct = pred.eq(torch.arange(valid.size(2)) % 4)
            acc = (correct & held).sum(-1) / held.sum(-1)
            last[evaluating, :, step % 5] = acc[evaluating]
    # Eqs. 3-5. Conservative Student-t quantiles at floor(Welch df) for
    # two five-epoch windows. Cap exp to avoid overflow at zero variance.
    means, var = last.mean(-1), last.var(-1)
    best, index = means.topk(2, dim=1)
    v = var.gather(1, index)
    total = v.sum(1)
    df = (4 * total.square() / v.square().sum(1).clamp_min(1e-20)).long().clamp(4, 8)
    critical = torch.tensor([2.77645, 2.57058, 2.44692, 2.36462, 2.30601])[df - 4]
    t = (best[:, 0] - best[:, 1]) / (total / 5).sqrt().clamp_min(1e-8)
    objective = (t > critical) * t.double().clamp_max(30).exp()
    return objective, means


def mass(features, splits, trials, rng):
    """Optimize each cluster independently, sharing only the search grid."""
    def pack(part, limit):
        rows = [pair[part][:limit] for pair in splits]
        sizes = torch.tensor([len(row) for row in rows])
        indices = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        # [clusters, experts, samples * transformations, features]
        return features[indices].flatten(1, 2).transpose(1, 2).contiguous(), sizes

    train, ntrain = pack(0, 16)
    valid, nvalid = pack(1, 8)
    grid = (GRID - GRID.amin(0)) / (GRID.amax(0) - GRID.amin(0))
    kernel = torch.exp(-torch.cdist(grid, grid).square() / 2)
    initial = torch.randn(features.size(-1), 4, generator=rng) / sqrt(features.size(-1))
    history = torch.empty(len(splits), 0, dtype=torch.long)
    scores = torch.empty(len(splits), 0, dtype=torch.float64)
    results = []
    for iteration in range(trials):
        if iteration == 0:
            choice = torch.full((len(splits),), len(grid) - 1)
        else:
            choice = propose(kernel, history, scores)
        objective, means = probe_trial(train, valid, ntrain, nvalid, GRID[choice], initial)
        history = torch.cat([history, choice[:, None]], dim=1)
        scores = torch.cat([scores, objective[:, None]], dim=1)
        results.append(means)
    # A statistically indistinguishable cluster supplies no pseudo-label.
    best, which = scores.max(1)
    selected = torch.stack(results, 1)[torch.arange(len(splits)), which].argmax(1)
    return selected.masked_fill(best <= 0, -1)


def pretrain(layer, pooled, rng):
    """Fit only local experts selected for the original examples (Eq. 1)."""
    with torch.no_grad():
        winner = layer.router(layer.extract(pooled[:, 0]).flatten(1)).argmax(1)
    active = winner.unique().tolist()
    # Temporary pretext heads do not enter the model state or FedAvg.
    d = pooled.size(-1)
    w = torch.randn(len(active), d, 4, generator=rng) / sqrt(d)
    heads = nn.Parameter(w.to(pooled))
    params = [p for j in active for p in layer.experts[j].parameters()]
    optimizer = torch.optim.Adam([heads, *params], lr=1e-4)
    partitions = [pooled[winner == j].flatten(0, 1) for j in active]
    labels = torch.arange(4, device=pooled.device).repeat(len(pooled))
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        pred = [layer.experts[j](part) @ head
                for j, part, head in zip(active, partitions, heads)]
        F.cross_entropy(torch.cat(pred), labels).backward()
        optimizer.step()
    return layer.extract(pooled), active


def fit_router(layer, features, splits, mapping):
    """Fit on centroid labels, then confident examples. Return the number used."""
    pairs = [(pair, expert) for pair, expert in zip(splits, mapping.tolist()) if expert >= 0]
    if not pairs:
        return 0
    used = 0
    device = features.device
    optimizer = torch.optim.Adam(layer.router.parameters(), lr=1e-4)
    for part in (1, 0):
        index = torch.cat([pair[part] for pair, _ in pairs]).to(device)
        target = torch.cat([torch.full_like(pair[part], e) for pair, e in pairs]).to(device)
        logits = layer.router(features[index, 0].flatten(1))
        if part == 0:
            confident = logits.detach().softmax(-1).amax(1) > 0.99
            if not confident.any():
                continue
            logits, target = logits[confident], target[confident]
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(logits, target).backward()
        optimizer.step()
        used += target.numel()
    optimizer.zero_grad(set_to_none=True)
    return used


class SOMClients(base.Clients):
    def __init__(self, cfg, dataset, algorithm):
        super().__init__(cfg, dataset)
        self.local_policy = self
        self.algorithm = algorithm

    def local_update(self, model_server, selected_clients, round_t):
        self.pending = iter(map(int, selected_clients))
        self.round = round_t
        return super().local_update(model_server, selected_clients, round_t)

    def prepare_round(self, model_server):
        pass

    def begin_batch(self, data, labels):
        pass

    def penalty(self, model, model_server):
        return 0.0

    def finish_client(self, model, client_i, res_clients):
        res_clients.setdefault("pretrained", {})[client_i] = self.pretrained
        res_clients.setdefault("router_examples", {})[client_i] = self.router_examples

    def begin_client(self, model):
        cid = next(self.pending)
        # Restore the user's gate before even the first pretext forward.
        # The global evaluation gate is never a local training initializer.
        self.algorithm.restore_routers(model, cid)
        self.router_examples = {}
        rng = torch.Generator().manual_seed(self.cfg.seed + self.round * self.cfg.m + cid)
        local = base.DatasetSplit(self.datasets, cid)
        # Limit the auxiliary search cost, never truncate the downstream loader.
        idx = torch.randperm(len(local), generator=rng)[:self.cfg.somfed_probe_limit]
        sample = Subset(local, idx.tolist())
        model.eval()
        layers = model.moe_layers()
        self.pretrained = {}
        try:
            for layer in layers:
                layer.capture = []
            with torch.no_grad():
                for batch in base.init_data_loader(self.cfg, sample, shuffle=False):
                    x, _ = base.move_batch_to_device(batch, self.cfg.device)
                    model(views(x).flatten(0, 1))
            banks = []
            for i, block in enumerate(model.blocks):
                if isinstance(block.ffn, HardGateFFN):
                    bank, active = pretrain(block.ffn, torch.cat(block.ffn.capture), rng)
                    banks.append(bank)
                    self.pretrained[i] = active
            # Local frozen features only. No downstream labels or test data.
            features = torch.cat(banks, dim=-1).cpu()
            splits = cluster_splits(features, self.cfg.num_classes, rng)
            if splits:
                mapping = mass(features, splits, self.cfg.somfed_trials, rng)
                for i, layer, bank in zip(self.algorithm.blocks, layers, banks, strict=True):
                    self.router_examples[i] = fit_router(layer, bank, splits, mapping)
        finally:
            for layer in layers:
                layer.capture = None
            model.train()


def merge_bank(old, incoming, threshold):
    """Algorithm 1: each incoming FFN has at most one destination."""
    distance = 1 - F.normalize(incoming.float(), dim=1) @ F.normalize(old.float(), dim=1).T
    nearest, index = distance.min(1)
    assignment = F.one_hot(index, len(old)).to(old) * (nearest < threshold)[:, None]
    # The bank is fixed at eight. Unmatched candidates cannot be appended.
    return (old + assignment.T @ incoming) / (1 + assignment.sum(0)[:, None])


class ExpertSOMFed(base.Aggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.shared_step_size = base.shared_step(cfg)
        self.expert_step_size = float(cfg.server_lr)
        cfg.somfed_threshold = 0.6
        cfg.somfed_trials = 10
        cfg.somfed_probe_limit = 128
        cfg.somfed_pretext = "cyclic_shift" if cfg.dataset in base.TEXT_LENGTHS else "rotation"
        cfg.somfed_shared_rule = "sample_weighted_backbone_and_head_private_gates"
        cfg.somfed_eval_gate = "latest_fitted_gates_by_pseudo_label_count"
        self.blocks = []
        for i, block in enumerate(model.blocks):
            if isinstance(block.ffn, base.MoEFFN):
                self.blocks.append(i)
                block.ffn = HardGateFFN(block.ffn)
        model.register_forward_pre_hook(set_lengths)
        self.initial = {}
        self.private = {i: {} for i in self.blocks}
        self.support = {i: {} for i in self.blocks}
        for i in self.blocks:
            router = model.blocks[i].ffn.router
            self.initial[i] = {f"blocks.{i}.ffn.router.{k}": v.detach().to("cpu", copy=True)
                               for k, v in router.state_dict().items()}

    def restore_routers(self, model, cid):
        local = {}
        for i in self.blocks:
            local.update(self.private[i].get(cid, self.initial[i]))
        base.apply_model_state(model, local)

    def evaluation_gate(self, i, res_clients):
        # The paper has personalized gates, not a single test gate. For this
        # global metric, pool the latest fitted copy from each user. A failed
        # MASS selection neither overwrites a private gate nor adds a vote.
        gates, support = self.private[i], self.support[i]
        changed = False
        for cid in res_clients["selected_clients"]:
            used = res_clients["router_examples"][cid].get(i, 0)
            if used:
                upload = res_clients["models"][cid]
                gates[cid] = {k: upload[k].detach().to("cpu", copy=True) for k in self.initial[i]}
                support[cid] = used
                changed = True
        if not changed:
            return {}
        return base.sample_weighted_fedavg_state(self.initial[i], gates, list(gates), support, 1.0)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids, models = res_clients["selected_clients"], res_clients["models"]
        current = server.model.state_dict()
        state = base.sample_weighted_fedavg_state(
            current, models, ids, self.cfg.sample_weights, self.shared_step_size,
            skip_names={k for k in current if ".experts." in k or ".ffn.router." in k})
        for i in self.blocks:
            state.update(self.evaluation_gate(i, res_clients))
            prefix = f"blocks.{i}.ffn.experts."
            experts = server.model.blocks[i].ffn.experts
            fields = list(experts[0].state_dict())

            def pack(source, j):
                return torch.cat([source[f"{prefix}{j}.{field}"].flatten() for field in fields])

            incoming = []
            for cid in ids:
                hits = res_clients["expert_token_counts"][cid][i]
                trained = res_clients["pretrained"][cid][i]
                incoming.extend(pack(models[cid], j) for j, n in enumerate(hits) if n or j in trained)
            if not incoming:
                continue
            old = torch.stack([pack(current, j) for j in range(len(experts))])
            merged = merge_bank(old, torch.stack(incoming), self.cfg.somfed_threshold)
            for j, row in enumerate(old.lerp(merged, self.expert_step_size)):
                sizes = [v.numel() for v in experts[j].state_dict().values()]
                for field, value in zip(fields, row.split(sizes)):
                    name = f"{prefix}{j}.{field}"
                    state[name] = value.view_as(current[name])
        base.apply_model_state(server.model, state)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return ExpertSOMFed(cfg, model)


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, build_aggregator)
    server.state = server.model.state_dict()
    clients = SOMClients(cfg, dataset, server.algorithm)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
