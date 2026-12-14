"""Federated learning server module."""

import numpy as np
import torch

from fed.craft import CRAFT
from fed.craft_diagnostics import CRAFTDiagnostics
from fed.expert_act_fedavg import ExpertActFedAvg
from fed.expert_craft import ExpertCRAFT
from fed.expert_wolf_imq_fedavg import ExpertWoLFIMQFedAvg
from fed.fedavg_diagnostics import FedAvgDiagnostics
from fed.fedavg_wm import FedAvgWM
from fed.nets import init_model
from fed.router_craft import RouterCRAFT, RouterExpertCRAFT
from fed.shared_craft import SharedCRAFT
from utils.utils import apply_model_state


class Server:
    """Server-side operations for federated learning."""

    def __init__(self, cfg):
        """Initialize the server with the global model."""
        self.cfg = cfg
        if bool(getattr(cfg, "comprehensive_diagnostics", False)) and cfg.alg != "expert_craft":
            raise ValueError("comprehensive_diagnostics is supported only for expert_craft")
        self.model = init_model(cfg)
        self.state = self.model.state_dict()
        if cfg.alg == "craft":
            self.algorithm = CRAFT(cfg, self.model)
        elif cfg.alg == "expert_craft":
            self.algorithm = ExpertCRAFT(cfg, self.model)
        elif cfg.alg == "wmed":
            self.algorithm = FedAvgWM(cfg, self.model)
        elif cfg.alg == "expert_act_fedavg":
            self.algorithm = ExpertActFedAvg(cfg, self.model)
        elif cfg.alg == "expert_wolf_imq_fedavg":
            self.algorithm = ExpertWoLFIMQFedAvg(cfg, self.model)
        elif cfg.alg == "shared_craft":
            self.algorithm = SharedCRAFT(cfg, self.model)
        elif cfg.alg == "router_craft":
            self.algorithm = RouterCRAFT(cfg, self.model)
        elif cfg.alg == "router_expert_craft":
            self.algorithm = RouterExpertCRAFT(cfg, self.model)
        else:
            self.algorithm = None
        self.active_clients = None
        self.last_wm_stats = None
        # Read-only update diagnostics for the plain FedAvg path.  Built only when
        # the flag is on *and* the run actually aggregates with FedAvg, so no
        # other algorithm ever pays for it.
        self.diagnostics = None
        if str(getattr(cfg, "alg", "")).lower() == "fedavg" and bool(
            getattr(cfg, "fedavg_diagnostics", False)
        ):
            self.diagnostics = FedAvgDiagnostics(cfg, self.state)
        # Read-only CRAFT diagnostics: attached to any CRAFT-based algorithm.
        self.craft_diagnostics = None
        if isinstance(self.algorithm, CRAFT) and (bool(getattr(cfg, "craft_diagnostics", False)) or bool(getattr(cfg, "comprehensive_diagnostics", False))):
            self.craft_diagnostics = CRAFTDiagnostics(cfg)
            self.algorithm.diagnostics = self.craft_diagnostics

    def select_clients(self, frac):
        """Randomly select clients to participate in the current round."""
        # frac <= 1 is a participation ratio; frac > 1 is treated as an absolute count.
        num = int(np.ceil(frac if frac > 1 else frac * self.cfg.m))
        # Always select at least one client and at most all clients.
        num = max(1, min(num, self.cfg.m))
        self.active_clients = np.random.choice(range(self.cfg.m), num, replace=False)
        return self.active_clients

    def aggregate(self, res_clients: dict):
        """Delegate model aggregation to the attached algorithm."""
        if self.algorithm is None:
            self._aggregate_fedavg(res_clients)
        else:
            self.algorithm.aggregate(self, res_clients)

    @torch.no_grad()
    def _aggregate_fedavg(self, res_clients: dict) -> None:
        """Apply the sample-weighted local update with the configured server step."""
        selected = res_clients["selected_clients"]
        # Diagnostics must see theta_t and the raw uploads, so they run before
        # this method touches self.state.  They only read tensors.
        if self.diagnostics is not None:
            round_t = res_clients.get("round")
            if round_t is None:
                # Fallback for callers that do not stamp the round (tests, legacy
                # paths): count aggregations instead.
                round_t = getattr(self, "_diag_fallback_round", -1) + 1
                self._diag_fallback_round = int(round_t)
            self.diagnostics.record(int(round_t), self.state, res_clients)
        weights = [float(self.cfg.rho[client_id]) for client_id in selected]
        total_weight = sum(weights)
        if total_weight <= 0:
            raise ValueError("FedAvg requires at least one training sample.")
        models = res_clients["models"]
        server_lr = float(self.cfg.server_lr)

        next_state = {}
        for name, current in self.state.items():
            if not current.is_floating_point():
                next_state[name] = current
                continue
            update = torch.zeros_like(current)
            for client_id, weight in zip(selected, weights, strict=True):
                update.add_(models[client_id][name] - current, alpha=weight / total_weight)
            next_state[name] = current + server_lr * update

        apply_model_state(self.model, next_state)
        self.state = self.model.state_dict()

