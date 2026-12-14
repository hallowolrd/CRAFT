"""Test allocation against the real ExpertCRAFT aggregator on a tiny model."""
import copy
from types import SimpleNamespace
import unittest
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires training environment (PyTorch)")
class IntegrationTests(unittest.TestCase):
    def test_same_uploads_preserve_history_shared_params_and_layer_energy(self):
        import torch
        from torch import nn
        from fed.expert_craft import ExpertCRAFT, parse_expert_group_key

        def model():
            net = nn.Module()
            net.blocks = nn.ModuleList([nn.Module()])
            net.blocks[0].ffn = nn.Module()
            net.blocks[0].ffn.experts = nn.ModuleList([
                nn.Sequential() for _ in range(4)
            ])
            for e in net.blocks[0].ffn.experts:
                e.add_module("fc1", nn.Linear(3, 4))
                e.add_module("fc2", nn.Linear(4, 3))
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
        res = {"selected_clients": [0, 1, 2], "models": uploads, "round": 0}

        def run(power=None):
            cfg = SimpleNamespace(
                m=3, rho=[1, 2, 3], alg="expert_craft", expert_rho_mode="sample_count",
                server_lr=0.1, shared_server_lr=1.0,
            )
            if power is not None:
                cfg.expert_strength_power = power
            net = copy.deepcopy(base)
            server = SimpleNamespace(model=net, state=net.state_dict(), cfg=cfg)
            alg = ExpertCRAFT(cfg, net)
            alg.aggregate(server, res)
            return server.state, alg

        default, _ = run()
        raw, raw_alg = run(0)
        self.assertTrue(all(torch.equal(default[k], raw[k]) for k in raw))
        for power in (0.5, 1):
            calibrated, changed_alg = run(power)
            self.assertTrue(all(
                torch.equal(raw_alg.previous_expert_updates[k], changed_alg.previous_expert_updates[k])
                for k in raw_alg.previous_expert_updates
            ))
            before, after = [], []
            ratio_by_expert = {}
            for group_id in raw_alg.expert_group_ids:
                group = raw_alg.groups[group_id]
                gid = group["key"]
                layer, expert = parse_expert_group_key(gid)
                raw_step = torch.cat([(original[k] - raw[k]).reshape(-1) for k in group["names"]])
                new_step = torch.cat([(original[k] - calibrated[k]).reshape(-1) for k in group["names"]])
                ratio = float(torch.linalg.vector_norm(new_step) / torch.linalg.vector_norm(raw_step))
                self.assertGreater(ratio, 0)
                torch.testing.assert_close(new_step, ratio * raw_step, atol=2e-7, rtol=1e-5)
                ratio_by_expert.setdefault((layer, expert), []).append(ratio)
                before.append(raw_step)
                after.append(new_step)
            for ratios in ratio_by_expert.values():
                self.assertAlmostEqual(ratios[0], ratios[1], places=5)
            self.assertAlmostEqual(float(torch.cat(before).norm()), float(torch.cat(after).norm()), places=5)
            self.assertTrue(all(
                torch.equal(raw[k], calibrated[k]) for k in raw if k not in raw_alg.expert_names
            ))


if __name__ == "__main__":
    unittest.main()
