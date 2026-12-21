"""CPU regression tests without CIFAR downloads."""
import argparse
import copy
import csv
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "algorithms"), str(ROOT)]
import base
from expert_craft import ExpertCRAFT
from expert_manifold import ExpertManifold, DirectionBank, Sphere, independent_step


def config(mode):
    cfg = base.load_cfg(argparse.Namespace(
        cfg=str(ROOT / "cfgs/cifar10_switch_vit_unified.yaml")), "expert_manifold")
    cfg.update(dict(m=6, T=3, input_size=8, dim=12, depth=2, moe_layers=[1], num_heads=3,
                    num_classes=10, device="cpu", sample_weights=[.1,.1,.1,.2,.2,.3],
                    manifold_mode=mode))
    return cfg


class ManifoldTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.sphere = Sphere(torch.eye(10, dtype=torch.double)[:2],
                             torch.tensor([.2, .8], dtype=torch.double),
                             torch.eye(10, dtype=torch.double)[2])

    def test_rotation_preserves_projection_and_norm(self):
        s = self.sphere
        u = F.normalize(torch.randn(6, 10, dtype=torch.double))
        u[0] = F.normalize(-s.d + torch.eye(10, dtype=torch.double)[4], dim=0)
        weights = u.new_ones(6) / 6
        d, angle, _, before, after = independent_step(s, u, weights, .1)
        self.assertLess(after, before)
        self.assertGreater(angle, 0.)
        torch.testing.assert_close(s.U @ d, s.U @ s.d)
        torch.testing.assert_close(d.norm(), s.d.norm())
        self.assertAlmostEqual(float((s.q + d - s.d) @ s.q), math.cos(angle))
        good = s.d[None, :]
        self.assertEqual(independent_step(s, good, weights[:1], .1)[1], 0.)

    def test_cache_weighting_and_expiry(self):
        cfg = config("R5-C")
        alg = ExpertManifold(cfg, base.build_switch_vit(cfg))
        alg.round_id = 12
        ids, w, age = alg._absent({0:1, 1:2, 2:11, 3:10, 4:-1}, [3], torch.ones(1))
        self.assertEqual(ids, [1, 2])
        self.assertAlmostEqual(float(w[0]/w[1]), .9**9, places=6)
        self.assertAlmostEqual(age, float(10*w[0]+w[1]), places=5)

    def test_dynamic_bank_matches_dense_and_releases_rows(self):
        bank = DirectionBank(2)
        dense = torch.zeros(6, 9, dtype=torch.half)
        last = {}
        for t, ids in enumerate(([5, 1, 0], [1, 2], [0, 3], [5, 2], [], [])):
            u = torch.randn(len(ids), 9)
            if t == 2:
                u.zero_()
            active = [i for i, x in zip(ids, u) if x.norm() > 0]
            rows = F.normalize(u[u.norm(dim=1) > 0])
            expired = bank.record(t, ids, u.norm(dim=1).tolist(), rows)
            for i, x in zip(active, rows):
                last[i] = t
                dense[i] = x
            valid = sorted(i for i in last if t - last[i] <= 2)
            self.assertEqual(sorted(bank.last), valid)
            self.assertEqual(sorted(bank.directions), valid)
            if valid:
                self.assertTrue(torch.equal(bank.read(valid, u), dense[valid].float()))
                for x in bank.directions.values():
                    self.assertEqual(x.untyped_storage().nbytes(), 18)
            if t == 3:
                self.assertEqual(expired, 2)

    def test_a6_multiround(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config("R5-C")
            folder = Path(tmp)
            model = base.build_switch_vit(cfg)
            alg = ExpertManifold(cfg, model)
            self.assertEqual((alg.window, alg.decay, alg.cap), (10, .9, .35))
            cfg.dir_res = str(folder)
            server = SimpleNamespace(model=model, cfg=cfg, state=model.state_dict())
            for t, ids in enumerate(([0,1,2], [3,4,5], [0,2,3], [0,4,5])):
                models = {}
                for i in ids:
                    local = copy.deepcopy(model).train()
                    with torch.no_grad():
                        local(torch.randn(8,3,8,8))
                        for p in local.parameters():
                            p.add_(torch.randn_like(p)*.01)
                    models[i] = local.state_dict()
                if t == 2:
                    # Force stale directions to conflict with the current history.
                    for key, bank in alg.banks.items():
                        for i in (1,4,5):
                            v = -alg.previous_expert_updates[key] + .02*torch.randn_like(
                                alg.previous_expert_updates[key])
                            bank.directions[i].copy_(F.normalize(v, dim=0))
                expected = base.sample_weighted_fedavg_state(
                    server.state, models, ids, cfg.sample_weights, 1.)
                rng = torch.get_rng_state()
                alg.aggregate(server, dict(models=models, selected_clients=ids))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for key, value in server.state.items():
                    if ".experts." not in key:
                        self.assertTrue(torch.equal(value, expected[key]))
                self.assertEqual(len(alg.rows), 8)
                for row in alg.rows:
                    self.assertLessEqual(row["projection_drift"], 1e-5)
                    self.assertLessEqual(row["norm_error"], 1e-5)
                if t == 0:
                    self.assertTrue(all(r["rotation_angle"] == 0 for r in alg.rows))
                if t == 2:
                    self.assertTrue(any(r["rotation_angle"] > 0 for r in alg.rows))
                    self.assertTrue(all(r["cached"] == 3 for r in alg.rows))
            with (folder/"manifold.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 32)

    def test_zero_angle_and_bypass(self):
        cfg = config("R5-C")
        cfg.max_angle = 0.
        model = base.build_switch_vit(cfg)
        alg = ExpertManifold(cfg, model)
        ref = ExpertCRAFT(cfg, model)
        g = torch.randn(3, 40)
        h = torch.randn(40)
        weights = torch.tensor([.2,.4,.4])
        alg.previous_expert_updates["g"] = h
        for n in (3, 1, 0):
            g[n:] = 0
            _, d, _ = alg._start("g", g, weights, [0,1,2])
            self.assertTrue(torch.equal(d, ref._solve_layer_group_update(g, weights, h)))

if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
