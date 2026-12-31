"""FedMoE-DA adapted to partial participation and single-model evaluation.

Each client owns its router and experts. Peer exchange uses only this round's
active external experts. The shared encoder and head use sample-weighted FedAvg.
Only the evaluation view of the private layers is smoothed across rounds.
"""

import logging
import math

import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_fedmoe_da"


def mixing_matrix(proxies, active, neighbors, temperature):
    """Rows are targets, columns are sources, ordered by client then expert."""
    clients, experts, _ = proxies.shape
    rows = F.normalize(proxies.flatten(0, 1).float(), dim=1)
    scores = (rows @ rows.T).clamp_(-1, 1)
    owner = torch.arange(clients, device=rows.device).repeat_interleave(experts)
    scores.masked_fill_(owner[:, None] == owner[None, :], -torch.inf)
    scores.masked_fill_(~active.reshape(1, -1), -torch.inf)
    # Bound the number of peers even when identical initial proxies tie.
    order = scores.argsort(dim=1, descending=True, stable=True)
    scores.scatter_(1, order[:, neighbors:], -torch.inf)
    # Always keep self, including when no external expert was dispatched.
    scores.fill_diagonal_(1.0)
    return ((scores - 1.0) / temperature).softmax(1)


class PrivateClients(base.Clients):
    def __init__(self, cfg, dataset, algorithm):
        super().__init__(cfg, dataset)
        self.local_policy = self
        self.algorithm = algorithm

    def local_update(self, model_server, selected_clients, round_t):
        self.pending = iter(map(int, selected_clients))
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
    requires_activation_counts = True

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.shared_step_size = base.shared_step(cfg)
        self.expert_step_size = float(cfg.server_lr)
        self.neighbors = int(getattr(cfg, "fedmoe_da_neighbors", 5))
        self.temperature = float(getattr(cfg, "fedmoe_da_temperature", 1.0))
        self.eval_beta = float(getattr(cfg, "fedmoe_da_eval_beta", 0.2))
        if self.neighbors < 0 or not 0 < self.temperature < math.inf:
            raise ValueError("FedMoE-DA needs P >= 0 and finite temperature > 0")
        if not 0 < self.eval_beta <= 1:
            raise ValueError("Require 0 < fedmoe_da_eval_beta <= 1")
        cfg.fedmoe_da_shared_rule = "sample_weighted_encoder_and_head"
        cfg.fedmoe_da_neighbors = self.neighbors
        cfg.fedmoe_da_temperature = self.temperature
        cfg.fedmoe_da_interval = 1  # A new participant set needs a new matrix.
        cfg.fedmoe_da_eval_beta = self.eval_beta
        cfg.fedmoe_da_log_raw = bool(getattr(cfg, "fedmoe_da_log_raw", True))
        self.layers = {name: list(layer.experts[0].state_dict())
                       for name, layer in model.named_modules() if isinstance(layer, base.MoEFFN)}
        prefixes = tuple(name + "." for name in self.layers)
        self.initial = {k: v.detach().to("cpu", copy=True)
                        for k, v in model.state_dict().items() if k.startswith(prefixes)}
        self.private = {}
        self.raw_readout = {}

    def exchange(self, name, fields, ids, merged, counts):
        if not self.neighbors or len(ids) < 2:
            return
        block = int(name.split(".")[1])
        proxies = torch.stack([merged[cid][name + ".router.weight"] for cid in ids])
        active = torch.tensor([counts[cid][block] for cid in ids], device=proxies.device) > 0
        weights = mixing_matrix(proxies, active, self.neighbors, self.temperature)
        # All targets use the same pre-exchange snapshot for each tensor.
        for field in fields:
            slots = [(cid, f"{name}.experts.{e}.{field}")
                     for cid in ids for e in range(self.cfg.num_experts)]
            local = torch.stack([merged[cid][key] for cid, key in slots])
            mixed = (weights @ local.flatten(1).float()).view_as(local)
            local.lerp_(mixed.to(local), self.expert_step_size)
            for (cid, key), value in zip(slots, local, strict=True):
                merged[cid][key] = value

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids, models = res_clients["selected_clients"], res_clients["models"]
        current = server.model.state_dict()
        shared = {k: v for k, v in current.items() if k not in self.initial}
        state = base.sample_weighted_fedavg_state(
            shared, models, ids, self.cfg.sample_weights, self.shared_step_size)

        # Historical copies are only used by their owner at the start of SGD.
        # Sort client IDs to break similarity ties independently of upload order.
        peers = sorted(ids)
        merged = {cid: {k: models[cid][k] for k in self.initial} for cid in peers}
        for name, fields in self.layers.items():
            self.exchange(name, fields, peers, merged, res_clients["expert_token_counts"])
        for cid in peers:
            self.private[cid] = {k: v.detach().to("cpu", copy=True) for k, v in merged[cid].items()}

        # PrivateClients replaces all of these tensors before local training.
        previous = {k: current[k] for k in self.initial}
        self.raw_readout = base.sample_weighted_fedavg_state(
            previous, merged, ids, self.cfg.sample_weights, 1.0)
        state.update({k: previous[k].lerp(v, self.eval_beta) for k, v in self.raw_readout.items()})
        base.apply_model_state(server.model, state)
        server.state = server.model.state_dict()


class FedMoEDAServer(base.Server):
    """Keep the unsmoothed comparison in summary.json without changing base.py."""

    def aggregate(self, res_clients):
        super().aggregate(res_clients)
        if not self.cfg.fedmoe_da_log_raw:
            return
        history = self.run_diagnostics.setdefault("fedmoe_da_raw", [])
        raw = self.algorithm.raw_readout
        ema = {k: self.state[k].clone() for k in raw}
        training = self.model.training
        try:
            base.apply_model_state(self.model, raw)
            # Reuse the same deterministic test loader prepared by base.prepare.
            metrics = base.evaluate_server_test(
                self.cfg, self, None, logging.getLogger(__name__), phase="raw", round_t=len(history))
        finally:
            base.apply_model_state(self.model, ema)
            self.model.train(training)
        history.append({
            "round_id": len(history),
            "test_acc": 100.0 * metrics["acc"] if math.isfinite(metrics["acc"]) else None,
            "test_loss": metrics["loss"] if math.isfinite(metrics["loss"]) else None,
        })


def build_aggregator(cfg, model):
    return ExpertFedMoEDA(cfg, model)


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = FedMoEDAServer(cfg, build_aggregator)
    clients = PrivateClients(cfg, dataset, server.algorithm)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
