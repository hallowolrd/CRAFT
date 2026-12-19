"""CPU controls for the twelve S/A/P/E modes. No downloads."""
import argparse
import copy
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "algorithms"), str(ROOT)]
import base
import run_sensitivity
from expert_craft import ExpertCRAFT
from expert_riemannian import ExpertRiemannian
from expert_sensitivity import (ExpertMoments, ExpertSensitivity, FIXED, MODES, POWERS,
                                fc1_diagonal, gelu_prime, regularize)


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)

    def test_activation_statistics(self):
        original = base.MoEFFN(4, 8)
        template = copy.deepcopy(original)
        ExpertMoments(template, "E2")
        local = copy.deepcopy(template)
        x = torch.randn(2, 6, 4)
        output, expected = local(x), original(x)
        self.assertTrue(torch.equal(output, expected))
        output.sum().backward()
        expected.sum().backward()
        for p, ref in zip(local.parameters(), original.parameters()):
            self.assertTrue(torch.equal(p.grad, ref.grad))
        local.eval()(x)
        self.assertIsNone(template.route_observer.total)
        stats = local.route_observer.packed()
        self.assertFalse(stats.requires_grad)
        probs = original.router(x).softmax(-1)
        active = probs.topk(2).indices
        for i, expert in enumerate(original.experts):
            gate = probs[..., i] * (active == i).any(-1)
            s = expert.fc1(x)
            z = expert.act(s)
            derivative, = torch.autograd.grad(z.sum(), s)
            torch.testing.assert_close(gelu_prime(s), derivative)
            features = torch.cat((x, derivative, z, torch.ones_like(z[..., :1])), dim=-1)
            ref = (gate.unsqueeze(-1)*features).square().sum((0, 1))
            torch.testing.assert_close(stats[i], ref)
            w = expert.fc2.weight.square().sum(0)
            actual = fc1_diagonal(stats[i], w, 4)
            a = w * ref[4:12] / ref[-1]
            target = torch.cat([torch.outer(a, ref[:4]/ref[-1]).flatten(), a])
            torch.testing.assert_close(actual, target)

    def test_rules_and_history(self):
        self.assertEqual(set(MODES), set(run_sensitivity.MODES))
        self.assertEqual(len(MODES), 12)
        g = torch.randn(4, 12, dtype=torch.double)
        w = g.new_tensor([.1, .2, .3, .4])
        prev = torch.randn_like(g[0])
        ctx = base.ExpertContext(1, "fc2", 1, 0, "fc2", (0, 1, 2, 3), (),
                                 g, w, True, prev, None)
        s = g.new_tensor([.8, .2, 1.5, 2.])
        diag = s/s.mean() + .1

        def expand(d):
            return torch.cat((d[:-1].repeat(3), d[-1].expand(3))).sqrt()

        for mode in MODES:
            alg = object.__new__(ExpertSensitivity)
            alg.mode, alg.rows, alg.previous_metric = mode, [], {}
            alg.sums = {1: s[None, :]}
            alg.downstream = {(1, 0): torch.ones(3)}
            d0 = ExpertCRAFT.aggregate_expert(alg, ctx)
            result = alg.aggregate_expert(ctx)
            expected = d0
            if mode in FIXED:
                expected = d0 * FIXED[mode]
            elif mode in ("A1", "A2"):
                scale = expand(diag / diag.mean())
                expected = d0 * (d0.norm() / (d0*scale).norm())
            elif mode != "E1":
                power = POWERS.get(mode, 1.)
                metric = diag ** power
                metric = metric / metric.mean() * diag.mean()
                torch.testing.assert_close(regularize(s, mode), metric)
                scale = expand(metric)
                functional = alg._solve_layer_group_update(g*scale, w, prev*scale)/scale
                expected = d0 * (functional.norm()/d0.norm()) if mode == "S4" else functional
            torch.testing.assert_close(result, expected)
            if mode == "E3":
                alg.sums = {1: s.flip(0)[None, :]}
                new = diag.pow(.9) * diag.flip(0).pow(.1)
                new_scale = expand(new * (1.1/new.mean()))
                expected = alg._solve_layer_group_update(g*new_scale, w, prev*scale)/new_scale
                torch.testing.assert_close(alg.aggregate_expert(ctx), expected)
                alg.sums[1].zero_()
                torch.testing.assert_close(alg.aggregate_expert(ctx), d0)
                self.assertFalse(alg.previous_metric)

    def test_s4_bypass(self):
        alg = object.__new__(ExpertSensitivity)
        alg.mode, alg.rows, alg.previous_metric = "S4", [], {}
        g = torch.zeros(2, 8)
        ctx = base.ExpertContext(0, "fc2", 1, 0, "fc2", (0, 1), (), g,
                                 torch.ones(2)/2, True, None, None)
        self.assertTrue(torch.equal(alg.aggregate_expert(ctx), g[0]))
        self.assertIsNone(alg.rows[-1]["cosine"])
        self.assertIsNone(alg.rows[-1]["norm_ratio"])
        g[0, 0] = 1
        self.assertTrue(torch.equal(alg.aggregate_expert(ctx), g[0]))
        self.assertEqual(alg.rows[-1]["status"], "bypass")

    def test_end_to_end_and_r4_columns(self):
        cfg = base.load_cfg(argparse.Namespace(
            cfg=str(ROOT / "cfgs/cifar10_switch_vit_unified.yaml")), "expert_sensitivity")
        cfg.update(dict(m=2, dim=16, num_heads=4, num_classes=10, device="cpu",
                        sample_weights=[.4, .6], geometry_mode="R4", expert_rho_mode="sample_count"))
        initial = base.build_switch_vit(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in (*MODES, "R4"):
                cfg.sensitivity_mode = mode
                cfg.dir_res = str(Path(tmp)/mode)
                Path(cfg.dir_res).mkdir()
                m = copy.deepcopy(initial)
                cls = ExpertRiemannian if mode == "R4" else ExpertSensitivity
                alg = cls(cfg, m)
                server = SimpleNamespace(model=m, cfg=cfg, state=m.state_dict())
                for _ in range(3 if mode == "R4" else 2):
                    uploads = dict(models={}, selected_clients=[1, 0])
                    for i in range(2):
                        local = copy.deepcopy(m).train()
                        with torch.no_grad():
                            local(torch.randn(2, 3, 32, 32))
                            for param in local.parameters():
                                param.add_(torch.randn_like(param)*.01)
                        uploads["models"][i] = local.state_dict()
                    ref = copy.deepcopy(initial)
                    ref.load_state_dict(server.state)
                    gold = ExpertCRAFT(cfg, ref)
                    gold.previous_expert_updates = alg.previous_expert_updates.copy()
                    gold.aggregate(SimpleNamespace(cfg=cfg, model=ref, state=ref.state_dict()), uploads)
                    alg.aggregate(server, uploads)
                    for k, value in server.state.items():
                        if (".experts." not in k or (".fc1." in k and mode not in ("A2","E1","E2","E3"))
                                or (".fc2." in k and mode == "E1")):
                            self.assertTrue(torch.equal(value, ref.state_dict()[k]), (mode, k))
                    if mode != "R4":
                        self.assertEqual(len(alg.rows), 24)
                        self.assertFalse(alg.sums or alg.downstream)
                        self.assertEqual(sum(r["status"] == "ok" for r in alg.rows),
                                         24 if mode in ("E2","E3","A2") else 12)
            with (Path(cfg.dir_res)/"geometry.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 36)
            for row in rows[12:]:
                self.assertEqual(row["status"], "ok")
                self.assertFalse(row["transport_cosine"])
                self.assertLess(float(row["functional_after"]), 1e-5)
                self.assertGreater(float(row["retained_cosine"]), 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
