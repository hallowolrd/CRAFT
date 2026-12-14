"""Test allocation against the real ExpertCRAFT aggregator on a tiny model.

The checks follow the acceptance list of the intensity_perception experiment:
``power=0`` equals the original aggregation, both strength weightings are used,
the layer energy and the update direction survive the calibration, ``fc1`` and
``fc2`` share one scale, the non-expert tensors are untouched and degenerate
activation counts never produce NaN/Inf.
"""
import copy
from types import SimpleNamespace
import unittest
import importlib.util


def _build_case():
    """Return ``(base_model, original_state, uploads, token_counts)``."""
    import torch
    from torch import nn

    def model():
        net = nn.Module()
        net.blocks = nn.ModuleList([nn.Module()])
        net.blocks[0].ffn = nn.Module()
        net.blocks[0].ffn.experts = nn.ModuleList([nn.Sequential() for _ in range(4)])
        for expert in net.blocks[0].ffn.experts:
            expert.add_module("fc1", nn.Linear(3, 4))
            expert.add_module("fc2", nn.Linear(4, 3))
        net.shared = nn.Linear(3, 2)
        return net

    torch.manual_seed(17)
    base = model()
    original = copy.deepcopy(base.state_dict())
    uploads = {}
    for cid in range(3):
        uploads[cid] = {}
        for name, tensor in original.items():
            mul = (1 + int(name.split(".")[4])) if ".experts." in name else 1
            uploads[cid][name] = tensor - mul * 0.01 * torch.randn_like(tensor)
    # Client 0 routes almost everything to expert 2, client 2 to expert 2/3.
    token_counts = {
        0: {0: [1, 2, 90, 7]},
        1: {0: [30, 30, 20, 20]},
        2: {0: [5, 5, 60, 30]},
    }
    return base, original, uploads, token_counts


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires training environment (PyTorch)")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.base, self.original, self.uploads, self.token_counts = _build_case()
        self.res = {"selected_clients": [0, 1, 2], "models": self.uploads, "round": 0}

    def _run(self, power=None, weight=None, token_counts=None, diagnostics=False):
        import torch
        from fed.expert_craft import ExpertCRAFT

        cfg = SimpleNamespace(
            m=3, rho=[1, 2, 3], alg="expert_craft", expert_rho_mode="sample_count",
            server_lr=0.1, shared_server_lr=1.0, save_freq=25,
            craft_diagnostics=diagnostics, dir_res=None,
        )
        if power is not None:
            cfg.expert_strength_power = power
        if weight is not None:
            cfg.expert_strength_weight = weight
        res = dict(self.res)
        if token_counts is not None:
            res["expert_token_counts"] = token_counts
        net = copy.deepcopy(self.base)
        server = SimpleNamespace(model=net, state=net.state_dict(), cfg=cfg)
        alg = ExpertCRAFT(cfg, net)
        alg.aggregate(server, res)
        return server.state, alg

    def _expert_steps(self, state, alg):
        """``{(layer, expert): [fc1_step, fc2_step]}`` measured from the base model."""
        import torch
        from fed.expert_craft import parse_expert_group_key

        steps = {}
        for group_id in alg.expert_group_ids:
            group = alg.groups[group_id]
            key = group["key"]
            layer, expert = parse_expert_group_key(key)
            step = torch.cat([
                (self.original[name] - state[name]).reshape(-1) for name in group["names"]
            ])
            steps.setdefault((layer, expert), []).append(step)
        return steps

    def test_power_zero_matches_original_aggregation(self):
        """Check 1: calibration disabled reproduces the baseline bit for bit."""
        import torch

        default, _ = self._run()
        raw, raw_alg = self._run(0)
        self.assertTrue(all(torch.equal(default[k], raw[k]) for k in raw))
        # The new switch must not matter when the calibration is off, and the
        # activation variant must not even need the token counts.
        off, _ = self._run(0, "activation_count")
        self.assertTrue(all(torch.equal(raw[k], off[k]) for k in raw))
        # Sample weights are the default and stay the CRAFT target.
        self.assertEqual(raw_alg.expert_rho_mode, "sample_count")

    def test_calibration_direction_energy_and_shared_params(self):
        """Checks 3-6: same direction, same layer energy, one scale per expert."""
        import torch

        raw, raw_alg = self._run(0)
        base_steps = self._expert_steps(raw, raw_alg)
        for weight in ("sample_count", "activation_count"):
            for power in (0.5, 1.0):
                counts = self.token_counts if weight == "activation_count" else None
                calibrated, alg = self._run(power, weight, counts)
                self.assertEqual(alg.expert_strength_weight, weight)
                # The history keeps the uncalibrated CRAFT update.
                self.assertTrue(all(
                    torch.equal(raw_alg.previous_expert_updates[k], alg.previous_expert_updates[k])
                    for k in raw_alg.previous_expert_updates
                ))
                new_steps = self._expert_steps(calibrated, alg)
                ratios = {}
                for key, (raw_fc1, raw_fc2) in base_steps.items():
                    new_fc1, new_fc2 = new_steps[key]
                    ratio1 = float(torch.linalg.vector_norm(new_fc1) / torch.linalg.vector_norm(raw_fc1))
                    ratio2 = float(torch.linalg.vector_norm(new_fc2) / torch.linalg.vector_norm(raw_fc2))
                    self.assertGreater(ratio1, 0)
                    self.assertAlmostEqual(ratio1, ratio2, places=5)  # check 4
                    torch.testing.assert_close(new_fc1, ratio1 * raw_fc1, atol=2e-7, rtol=1e-5)
                    torch.testing.assert_close(new_fc2, ratio1 * raw_fc2, atol=2e-7, rtol=1e-5)
                    ratios[key] = ratio1
                # Check 3: the whole layer keeps its update energy.
                before = torch.cat([torch.cat(v) for v in base_steps.values()]).norm()
                after = torch.cat([torch.cat(v) for v in new_steps.values()]).norm()
                self.assertAlmostEqual(float(before), float(after), places=5)
                # Check 6: non-expert tensors are untouched by the calibration.
                self.assertTrue(all(
                    torch.equal(raw[k], calibrated[k])
                    for k in raw if k not in raw_alg.expert_names
                ))
                self.assertTrue(all(torch.isfinite(t).all() for t in calibrated.values()))

    def test_weight_modes_differ_and_scale_with_power(self):
        """Check 2: the two weightings use different inputs and both act."""
        import torch

        sample, _ = self._run(1.0, "sample_count")
        active, _ = self._run(1.0, "activation_count", self.token_counts)
        self.assertFalse(all(torch.equal(sample[k], active[k]) for k in sample))

        half, _ = self._run(0.5, "sample_count")
        quarter_of_range, _ = self._run(1.0, "sample_count")
        spread = []
        for state in (half, quarter_of_range):
            steps = self._expert_steps(state, self._run(0)[1])
            norms = [float(torch.cat(v).norm()) for v in steps.values()]
            spread.append(max(norms) / min(norms))
        # A larger power amplifies the same relative strengths, so the spread of
        # the expert step norms must grow with it.
        self.assertGreater(spread[1], spread[0])

    def test_zero_activation_and_zero_update_stay_finite(self):
        """Check 7: degenerate dispatch counts never produce NaN/Inf."""
        import torch

        counts = {
            0: {0: [0, 0, 0, 0]},
            1: {0: [0, 0, 0, 0]},
            2: {0: [0, 0, 0, 0]},
        }
        for power in (0.5, 1.0):
            state, _ = self._run(power, "activation_count", counts)
            self.assertTrue(all(torch.isfinite(t).all() for t in state.values()))

    def test_activation_weight_without_diagnostics(self):
        """Check 8: the activation variant works with every diagnostic off."""
        import torch

        self.assertFalse(self._run(1.0, "activation_count", self.token_counts)[1].diagnostics)
        with self.assertRaises(KeyError):
            self._run(1.0, "activation_count", None)

    def test_needs_activation_counts_for_strength_weight(self):
        """The client pass collects counts even with dispatch logging off."""
        from fed.client import needs_activation_counts

        cfg = SimpleNamespace(
            alg="expert_craft", expert_rho_mode="sample_count", log_expert_dispatch=False,
            expert_strength_power=0.5, expert_strength_weight="activation_count",
        )
        self.assertTrue(needs_activation_counts(cfg))
        cfg.expert_strength_weight = "sample_count"
        self.assertFalse(needs_activation_counts(cfg))


if __name__ == "__main__":
    unittest.main()
