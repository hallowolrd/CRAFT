"""CPU tests for routed FC2 moments, history and the five geometry rules."""
import argparse
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))
import base
from expert_craft import ExpertCRAFT
from expert_geometry import ExpertGeometry, MODES, RoutedMoments


class GeometryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)

    def test_routing(self):
        original = base.MoEFFN(4, 8)
        template = copy.deepcopy(original)
        RoutedMoments(template)
        model = copy.deepcopy(template)
        x = torch.randn(3, 5, 4)
        actual = model(x)
        expected = original(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        expected.sum().backward()
        for a, b in zip(model.parameters(), original.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        self.assertIsNone(template.route_observer.total)
        model(x)
        model.eval()(x)
        self.assertFalse(model.route_observer.total.requires_grad)
        with torch.no_grad():
            p = original.router(x).softmax(-1)
            selected = p.topk(2).indices
            for i, expert in enumerate(original.experts):
                z = expert.act(expert.fc1(x))
                z = torch.cat((z, torch.ones_like(z[..., :1])), -1)
                gate = p[..., i] * (selected == i).any(-1)
                sums = (gate.unsqueeze(-1) * z).square().sum((0, 1))
                torch.testing.assert_close(model.route_observer.total[i], 2 * sums)

    def test_formulas(self):
        # Two outputs, three hidden features plus bias. Dense P only in this tiny oracle.
        g = torch.randn(4, 8, dtype=torch.double)
        g[2].zero_()
        w = torch.tensor([.1, .2, .4, .3], dtype=g.dtype)
        prev = torch.randn(8, dtype=g.dtype)
        moment = g.new_tensor([.2, .6, 3., .7])
        diag = moment / moment.mean() + .1
        scale = diag[[0, 1, 2, 0, 1, 2, 3, 3]].sqrt()
        U = torch.nn.functional.normalize(g[[0, 1, 3]])
        P = U.T @ torch.linalg.solve(U @ U.T, U)
        h = prev / prev.norm()
        q = h - P @ h
        c = U.T @ torch.linalg.solve(U @ U.T, g.new_tensor([1., 2., 3.])/6)
        solver = base.CRAFTBase._solve_layer_group_update
        runner = object.__new__(ExpertGeometry)
        df = solver(runner, g * scale, w, prev * scale) / scale
        cf = P @ df
        expected = {"G1": df, "G3": cf + q, "G4": cf * c.norm()/cf.norm() + q,
                    "G5": c * c.norm()/(c * scale / (1.1**.5)).norm() + q, "G6": .85*c + q}
        ctx = base.ExpertContext(1, "fc2", 1, 0, "fc2", (0, 1, 2, 3), (), g, w, True, prev, None)
        runner.rows = []
        for mode in MODES:
            runner.mode = mode
            runner.moments = {} if mode == "G6" else {1: moment[None, :]}
            d = runner.aggregate_expert(ctx)
            torch.testing.assert_close(d, expected[mode], rtol=1e-9, atol=1e-10)
            if mode != "G1":
                torch.testing.assert_close(d - P @ d, q)
            if mode == "G4":
                torch.testing.assert_close(d.norm(), (c+q).norm())
        runner.mode = "G3"
        runner.moments = {1: moment.new_zeros(1, 4)}
        torch.testing.assert_close(runner.aggregate_expert(ctx), c+q)
        self.assertEqual(runner.rows[-1]["status"], "no_mass")
        g[1:] = 0
        torch.testing.assert_close(runner.aggregate_expert(ctx), g[0])
        g.zero_()
        torch.testing.assert_close(runner.aggregate_expert(ctx), torch.zeros_like(prev))

    def test_integration(self):
        cfg = base.load_cfg(argparse.Namespace(
            cfg=str(ROOT / "cfgs/cifar10_switch_vit_unified.yaml")), "expert_geometry")
        cfg.update(dict(m=2, dim=16, num_heads=4, num_classes=10, device="cpu",
                        sample_weights=[.4, .6], geometry_mode="G1", expert_rho_mode="sample_count"))
        initial = base.build_switch_vit(cfg)
        template = copy.deepcopy(initial)
        ExpertGeometry(cfg, template)
        uploads = dict(models={}, selected_clients=[1, 0])
        for i in range(2):
            local = copy.deepcopy(template).train()
            with torch.no_grad():
                local(torch.randn(2, 3, 32, 32))
                for param in local.parameters():
                    param.add_(torch.randn_like(param)*.01)
            uploads["models"][i] = local.state_dict()
        # Reuse identical uploads for every method, including the reference.
        def run(mode):
            cfg.geometry_mode = mode
            m = copy.deepcopy(initial)
            alg = ExpertGeometry(cfg, m) if mode else ExpertCRAFT(cfg, m)
            server = SimpleNamespace(model=m, cfg=cfg, state=m.state_dict())
            alg.aggregate(server, uploads)
            return alg, server.state
        _, ref = run(None)
        for mode in MODES:
            alg, state = run(mode)
            self.assertEqual(len(alg.rows), 12)
            self.assertFalse(alg.moments)
            for key, value in state.items():
                if ".experts." not in key or ".fc1." in key:
                    self.assertTrue(torch.equal(value, ref[key]), key)
            for row in alg.rows:
                self.assertEqual(row["status"], "ok")
                if mode != "G6":
                    b, e = base.parse_expert_group_key(row["group"])
                    mass = sum(s.fc2_moments[b][e, -1] for s in uploads["models"].values())
                    self.assertEqual(row["route_mass_sq"], float(mass))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
