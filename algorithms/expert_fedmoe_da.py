"""FedMoE-DA (Algorithm 1, Eqs. 8-11) with partial participation.

Simulate peer exchange with a CPU bank of the latest available client
experts. The shared feature extractor uses Eq. 5 over participating clients.
The single classifier and the evaluation view of private MoE layers use
sample weights for this project's global classification task.
"""

import math

import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_fedmoe_da"


def mixing_matrix(proxies, neighbors, temperature):
    """One target per client/expert, self plus P nearest proxies (keep ties)."""
    rows = F.normalize(proxies.float(), dim=1)
    scores = (rows @ rows.T).clamp_(-1, 1)
    scores.fill_diagonal_(1.0)
    if neighbors == 0:
        return torch.eye(len(rows), device=scores.device)
    cutoff = scores.topk(min(neighbors + 1, len(rows)), dim=1).values[:, -1:]
    scores.masked_fill_(scores < cutoff, -torch.inf)
    return ((scores - 1.0) / temperature).softmax(1)


class PrivateClients(base.Clients):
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
        pass

    def begin_client(self, model):
        cid = next(self.pending)
        base.apply_model_state(model, self.algorithm.private.get(cid, self.algorithm.initial))


class ExpertFedMoEDA(base.Aggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.shared_step_size = base.shared_step(cfg)
        self.expert_step_size = float(cfg.server_lr)
        cfg.fedmoe_da_shared_rule = "uniform_encoder_sample_weighted_head"
        self.neighbors = int(getattr(cfg, "fedmoe_da_neighbors", 5))
        self.temperature = float(getattr(cfg, "fedmoe_da_temperature", 1.0))
        self.interval = int(getattr(cfg, "fedmoe_da_interval", 5))
        if self.neighbors < 0 or not (0 < self.temperature < math.inf) or self.interval < 1:
            raise ValueError("FedMoE-DA needs P >= 0, finite temperature > 0 and I >= 1")
        cfg.fedmoe_da_neighbors = self.neighbors
        cfg.fedmoe_da_temperature = self.temperature
        cfg.fedmoe_da_interval = self.interval
        self.layers = {name: list(layer.experts[0].state_dict())
                       for name, layer in model.named_modules() if isinstance(layer, base.MoEFFN)}
        prefixes = tuple(name + "." for name in self.layers)
        self.initial = {k: v.detach().to("cpu", copy=True)
                        for k, v in model.state_dict().items() if k.startswith(prefixes)}
        self.head_names = {k for k in model.state_dict() if k.startswith("head.")}
        self.private = {}
        self.order = {}
        self.matrix = {}
        self.round = 0

    def refresh(self):
        # Client identities, not participation order, determine the row mapping.
        self.order = {cid: k for k, cid in enumerate(sorted(self.private))}
        for name in self.layers:
            proxies = torch.cat([self.private[c][name + ".router.weight"] for c in self.order])
            self.matrix[name] = mixing_matrix(proxies, self.neighbors, self.temperature)

    def exchange(self, name, fields, ids, merged):
        # A new participant keeps its own copy until included in a refresh.
        targets = [cid for cid in ids if cid in self.order]
        if not targets or not self.neighbors:
            return
        n = self.cfg.num_experts
        rows = [self.order[cid] * n + e for cid in targets for e in range(n)]
        weights = self.matrix[name][rows]
        # Fetch only requested slots from a common pre-merge snapshot.
        sources = weights.any(0).nonzero().flatten()
        peers = list(self.order)
        slots = [(peers[k // n], k % n) for k in sources.tolist()]
        weights = weights[:, sources].to(self.cfg.device)
        for field in fields:
            keys = [f"{name}.experts.{e}.{field}" for e in range(n)]
            values = torch.stack([self.private[cid][keys[e]] for cid, e in slots])
            mixed = (weights @ values.flatten(1).to(weights)).cpu().view(-1, *values.shape[1:])
            for i, cid in enumerate(targets):
                for e, key in enumerate(keys):
                    local = self.private[cid][key]
                    merged[cid][key] = local.lerp(mixed[i * n + e].to(local), self.expert_step_size)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids, models = res_clients["selected_clients"], res_clients["models"]
        current = server.model.state_dict()
        # Only the shared encoder represents Theta in Eq. 5. N is the
        # number participating this round, independent of their data sizes.
        state = base.sample_weighted_fedavg_state(
            current, models, ids, [1.0] * self.cfg.m, self.shared_step_size,
            skip_names=self.head_names.union(self.initial))
        head = {k: current[k] for k in self.head_names}
        state.update(base.sample_weighted_fedavg_state(
            head, models, ids, self.cfg.sample_weights, self.shared_step_size))
        for cid in ids:
            self.private[cid] = {k: models[cid][k].detach().to("cpu", copy=True) for k in self.initial}
        merged = {cid: self.private[cid].copy() for cid in ids}
        for name, fields in self.layers.items():
            self.exchange(name, fields, ids, merged)
        self.private.update(merged)
        # Algorithm 1 uses the previous A for this exchange, then publishes A.
        if self.round % self.interval == 0:
            self.refresh()
        self.round += 1

        # Evaluation only. PrivateClients replaces this view before SGD.
        readout = base.sample_weighted_fedavg_state(
            {k: current[k].cpu() for k in self.initial}, merged, ids, self.cfg.sample_weights, 1.0)
        state.update(readout)
        base.apply_model_state(server.model, state)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return ExpertFedMoEDA(cfg, model)


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, build_aggregator)
    server.state = server.model.state_dict()
    clients = PrivateClients(cfg, dataset, server.algorithm)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
