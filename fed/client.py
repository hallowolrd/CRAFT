"""Federated learning client module."""

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader

from fed.dataset import DatasetSplit
from fed.expert_strength import EXPERT_STRENGTH_WEIGHTS as _STRENGTH_WEIGHTS
from fed.federate import move_batch_to_device
from fed.craft_diagnostics import clear_current_labels, set_current_labels
from fed.switch_vit import MoEFFN

# rho sources accepted by expert_craft. "sample_count" is the original
# train-image weighting; "activation_count" weights each expert group by the
# number of tokens that client actually dispatched to that layer/expert.
EXPERT_RHO_MODES = ("sample_count", "activation_count")

# Weighting schemes for the server-side expert strength estimate of the
# amplitude calibration (expert_strength_power > 0). They are independent of
# ``expert_rho_mode``: the CRAFT alignment target keeps using sample counts.
EXPERT_STRENGTH_WEIGHTS = _STRENGTH_WEIGHTS

# Algorithms that always aggregate their expert groups by dispatch counts, so the
# client-side counting path must be on regardless of ``expert_rho_mode``.
# ``expert_wolf_imq_fedavg`` needs the counts to build its routing-frequency
# history, even though the counts themselves are never used as weights.
ACTIVATION_COUNT_ALGS = ("expert_act_fedavg", "expert_wolf_imq_fedavg")


def resolve_expert_rho_mode(cfg):
    """Return the validated expert CRAFT rho source for ``cfg``."""
    mode = str(getattr(cfg, "expert_rho_mode", "sample_count") or "sample_count").lower()
    if mode not in EXPERT_RHO_MODES:
        raise ValueError(
            f"Unsupported expert_rho_mode: {mode}. Supported: {EXPERT_RHO_MODES}."
        )
    return mode


def resolve_expert_strength_weight(cfg):
    """Return the validated strength-weighting mode of the amplitude calibration."""
    mode = str(
        getattr(cfg, "expert_strength_weight", "sample_count") or "sample_count"
    ).lower()
    if mode not in EXPERT_STRENGTH_WEIGHTS:
        raise ValueError(
            f"Unsupported expert_strength_weight: {mode}. "
            f"Supported: {EXPERT_STRENGTH_WEIGHTS}."
        )
    return mode


def strength_uses_activation_counts(cfg):
    """Return True when the strength estimate needs this round's token counts."""
    if float(getattr(cfg, "expert_strength_power", 0.0) or 0.0) <= 0:
        return False
    return resolve_expert_strength_weight(cfg) == "activation_count"


def federated_diagnostics_enabled(cfg):
    """Return True when the FedAvg update diagnostics are switched on.

    Diagnostics are only meaningful for the plain FedAvg path, so the flag is
    ignored for every other algorithm.
    """
    if not bool(getattr(cfg, "fedavg_diagnostics", False)):
        return False
    return str(getattr(cfg, "alg", "")).lower() == "fedavg"


# Algorithms whose aggregation is CRAFT-based; the CRAFT diagnostics can only
# be attached to them.
CRAFT_ALGS = ("craft", "expert_craft", "shared_craft", "router_craft", "router_expert_craft")


def craft_diagnostics_enabled(cfg):
    """Return True when the CRAFT diagnostics are switched on for this run."""
    if not (bool(getattr(cfg, "craft_diagnostics", False)) or bool(getattr(cfg, "comprehensive_diagnostics", False))):
        return False
    return str(getattr(cfg, "alg", "")).lower() in CRAFT_ALGS


def needs_activation_counts(cfg):
    """Return True when the round needs per-expert token dispatch counts.

    ``log_expert_dispatch`` (on by default) records the counts for every
    algorithm, so a plain ``fedavg`` run also gets its routing statistics.
    ``expert_craft`` asks for them through ``expert_rho_mode=activation_count``;
    ``expert_act_fedavg`` and ``expert_wolf_imq_fedavg`` always build their expert
    weights from dispatch statistics, so the algorithm name alone is enough to
    switch counting on even when the logging is disabled.
    ``fedavg_diagnostics`` and ``craft_diagnostics`` need the counts for their
    activation metrics even when the dispatch tables themselves are off.
    """
    if bool(getattr(cfg, "log_expert_dispatch", True)):
        return True
    if federated_diagnostics_enabled(cfg):
        return True
    if craft_diagnostics_enabled(cfg):
        return True
    if strength_uses_activation_counts(cfg):
        return True
    if resolve_expert_rho_mode(cfg) == "activation_count":
        return True
    return str(getattr(cfg, "alg", "")).lower() in ACTIVATION_COUNT_ALGS


def enable_dispatch_counting(model, enabled):
    """Toggle per-expert dispatch counting on every MoE layer of ``model``."""
    for module in model.moe_layers():
        module.collect_dispatch_counts = bool(enabled)
        if enabled:
            module.reset_dispatch_counts()


def collect_layer_token_counts(model):
    """Return ``{block_index: [count per expert]}`` for the last local training.

    Block indices are the ones used in the state-dict names
    (``blocks.<idx>.ffn.experts.<expert>.fc1``), so they can be matched against
    the expert CRAFT group keys directly.
    """
    counts = {}
    for name, module in model.named_modules():
        if not isinstance(module, MoEFFN):
            continue
        parts = name.split(".")
        if len(parts) < 2 or parts[0] != "blocks":
            raise ValueError(f"Unexpected MoE module path: {name}")
        counts[int(parts[1])] = list(module.expert_dispatch_counts)
    return counts


def collect_layer_class_counts(model):
    """Return ``{block_index: tensor[experts, classes]}`` for the last training.

    Only filled when the CRAFT diagnostics asked every MoE layer to attribute its
    dispatched tokens to the batch label; the matrices are plain counters.
    """
    counts = {}
    for name, module in model.named_modules():
        if not isinstance(module, MoEFFN):
            continue
        if module.route_class_counts is None:
            continue
        parts = name.split(".")
        if len(parts) < 2 or parts[0] != "blocks":
            raise ValueError(f"Unexpected MoE module path: {name}")
        counts[int(parts[1])] = module.route_class_counts.detach().to("cpu", copy=True)
    return counts


def enable_route_class_counting(model, num_classes):
    """Start class-conditional dispatch counting on every MoE layer."""
    for module in model.moe_layers():
        module.enable_route_class_counts(num_classes)


def disable_route_class_counting(model):
    """Stop class-conditional dispatch counting."""
    for module in model.moe_layers():
        module.disable_route_class_counts()


class Clients:
    """Encapsulates all client-side responsibilities for federated learning."""

    def __init__(self, cfg, dataset):
        """Initialize the Clients object with configuration and shared resources."""
        self.cfg = cfg
        self.device = cfg.device
        self.datasets = dataset

    def local_update(self, model_server, selected_clients, round_t, shadow=False):
        """Run local training for each selected client and collect their updates."""
        selected_clients = [int(i) for i in selected_clients]
        res_clients = {"models": {}}
        # Activation-frequency rho only needs the per-round dispatch counts, so
        # the counting path stays off for the sample-count baseline.
        collect_activation = not shadow and needs_activation_counts(self.cfg)
        if collect_activation:
            res_clients["expert_token_counts"] = {}
        # The FedAvg diagnostics need the round index and the true per-client
        # sample count to reproduce the aggregation weights; both are refused by
        # ``_aggregate_fedavg`` otherwise.  Nothing else changes.
        collect_diag = not shadow and federated_diagnostics_enabled(self.cfg)
        if collect_diag:
            res_clients["round"] = int(round_t)
            res_clients["sample_counts"] = {}
        # CRAFT diagnostics need the round index and, per round, how many tokens
        # of each class reached each expert.
        collect_craft_diag = not shadow and craft_diagnostics_enabled(self.cfg)
        if collect_craft_diag:
            res_clients["round"] = int(round_t)
            res_clients["expert_class_counts"] = {}

        comprehensive = not shadow and bool(getattr(self.cfg, "comprehensive_diagnostics", False))
        if comprehensive:
            from fed.comprehensive_diagnostics import ClientMeasurements
            res_clients["comprehensive_clients"] = {}

        route_vr = not shadow and bool(getattr(self.cfg, "route_vr_diagnostics", False))
        if route_vr:
            from fed.route_pair_collector import RoutePairCollector
            res_clients["route_pair_clients"] = {}

        # Local training for each selected client.
        for client_i in selected_clients:
            model_i = copy.deepcopy(model_server).train()
            if collect_activation:
                enable_dispatch_counting(model_i, True)
            if collect_craft_diag:
                enable_route_class_counting(model_i, int(getattr(self.cfg, "num_classes", 10)))
            measurements = ClientMeasurements(model_i, self.cfg.num_classes) if comprehensive else None
            dataset_i = DatasetSplit(self.datasets, client_i)
            data_loader = init_data_loader(self.cfg, dataset_i)
            optimizer = init_optimizer(self.cfg, model_i, round_t)
            pair_collector = RoutePairCollector(
                model_i, self.cfg.route_vr_scope, optimizer.param_groups[0]["lr"]
            ) if route_vr else None
            for _ in range(int(self.cfg.E)):  # Number of local epochs.
                for batch in data_loader:
                    data, labels = move_batch_to_device(batch, self.device)
                    model_i.zero_grad()
                    if collect_craft_diag:
                        # Lets each MoE layer attribute its dispatched tokens to
                        # the true label; a plain lookup, never part of the graph.
                        set_current_labels(labels)
                    pred = model_i(data)
                    loss = model_i.loss(pred, labels)
                    loss.backward()
                    if measurements is not None:
                        measurements.observe(labels, loss)
                    optimizer.step()
            if collect_craft_diag:
                clear_current_labels()
            if collect_activation:
                # Counts are per-round statistics: they are reported next to the
                # upload and never enter the state dict or a checkpoint.
                res_clients["expert_token_counts"][client_i] = collect_layer_token_counts(model_i)
                enable_dispatch_counting(model_i, False)
            if collect_craft_diag:
                res_clients["expert_class_counts"][client_i] = collect_layer_class_counts(model_i)
                disable_route_class_counting(model_i)
            if collect_diag:
                res_clients["sample_counts"][client_i] = int(len(dataset_i))
            if measurements is not None:
                res_clients["comprehensive_clients"][client_i] = measurements.finish()
            if pair_collector is not None:
                res_clients["route_pair_clients"][client_i] = pair_collector.finish()
            res_clients["models"][client_i] = model_i.state_dict()
        res_clients["selected_clients"] = selected_clients
        return res_clients


def init_optimizer(cfg, model, t):
    """Initialize the optimizer for local client training.

    ``momentum`` and ``weight_decay`` default to 0, so configurations that do not
    set them keep the original plain-SGD behaviour.
    """
    lr = resolve_round_lr(cfg, t)
    momentum = float(getattr(cfg, "momentum", 0.0) or 0.0)
    weight_decay = float(getattr(cfg, "weight_decay", 0.0) or 0.0)
    if momentum or weight_decay:
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    return torch.optim.SGD(model.parameters(), lr=lr)


def init_data_loader(cfg, dataset_i, shuffle=True):
    """Initialize a DataLoader for local client training."""
    dataset_len = len(dataset_i)
    if cfg.bs:
        data_loader = DataLoader(dataset_i, batch_size=cfg.bs, shuffle=shuffle)
    else:
        data_loader = DataLoader(dataset_i, batch_size=dataset_len, shuffle=shuffle)
    return data_loader


def resolve_round_lr(cfg, t):
    """Compute the learning rate for a specific communication round.

    ``lr_schedule`` selects the policy and defaults to ``exp`` (the historical
    per-round geometric decay driven by ``lr_decay``). ``cosine`` anneals from
    ``lr`` at round 0 down to ``lr_min`` at round ``T``.
    """
    schedule = str(getattr(cfg, "lr_schedule", "exp") or "exp").lower()
    if schedule == "cosine":
        total = float(cfg.T) if float(cfg.T) > 0 else 1.0
        step = min(max(float(t), 0.0), total)
        lr_min = float(getattr(cfg, "lr_min", 0.0) or 0.0)
        factor = 0.5 * (1.0 + np.cos(np.pi * step / total))
        return lr_min + (float(cfg.lr) - lr_min) * factor
    if cfg.lr_decay:
        decay_base = float(cfg.lr_decay)
        decay_step = max(int(t) - 1, 0)
        return cfg.lr * np.power(decay_base, decay_step)
    return cfg.lr

