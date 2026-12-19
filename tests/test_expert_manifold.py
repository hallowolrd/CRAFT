"""CPU-only R5-R7 regression tests. No CIFAR download."""
import argparse
import copy
import csv
import math
from pathlib import Path
import random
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
from expert_manifold import ExpertManifold, MODES, PairCounter
from manifold_ops import (PAIRS, Sphere, independent_step, joint_step, pair_objective,
                          row_basis, shuffle_pairs, subspace_step, transport)
import run_manifold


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

    def test_rotation_and_random_control(self):
        s = self.sphere
        u = F.normalize(torch.randn(6, 10, dtype=torch.double))
        u[0] = F.normalize(-s.d + torch.eye(10, dtype=torch.double)[4], dim=0)
        weights = u.new_ones(6) / 6
        d, angle, _, before, after = independent_step(s, u, weights, .1)
        self.assertLess(after, before)
        self.assertGreater(angle, 0.)
        rng = torch.get_rng_state()
        control = independent_step(s, u, weights, .1, random_seed=444)
        self.assertEqual(angle, control[1])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(torch.allclose(control[0], d))
        for v in (control[0], d):
            torch.testing.assert_close(s.U @ v, s.U @ s.d)
            torch.testing.assert_close(v.norm(), s.d.norm())
            self.assertAlmostEqual(float((s.q + v - s.d) @ s.q), math.cos(angle))
        # A replayed angle is exogenous even if there is no local conflict.
        good = s.d[None, :]
        replay = independent_step(s, good, weights[:1], .1, random_seed=1, replay=.025)
        self.assertEqual(replay[1], .025)
        self.assertEqual(independent_step(s, good, weights[:1], .1)[1], 0.)

    def test_pair_counter_and_marginals(self):
        counter = PairCounter()
        counter.enabled = True
        ids = torch.tensor([[pair[::-1] for k, pair in enumerate(PAIRS) for _ in range(k+1)]])
        counter(ids)
        counts = counter.total.tolist()
        self.assertEqual(counts, [1, 2, 3, 4, 5, 6])

        def marginals(c):
            return [sum(x for x, pair in zip(c, PAIRS) if e in pair) for e in range(4)]
        for seed in range(50):
            used = shuffle_pairs(counts, random.Random(seed))
            self.assertNotEqual(used, counts)
            self.assertGreaterEqual(min(used), 0)
            self.assertEqual(marginals(used), marginals(counts))
        unique = [7, 0, 0, 0, 0, 0]
        self.assertEqual(shuffle_pairs(unique, random.Random(4)), unique)

    def test_product_gradient_and_constraints(self):
        experts = [j//2 for j in range(8)]
        mask = torch.tensor([[e in pair for e in experts] for pair in PAIRS], dtype=torch.double)
        weights = torch.rand(12, 6, dtype=torch.double)
        scales = torch.rand(12, 8, dtype=torch.double)
        scales[0] = 0
        dots = torch.randn_like(scales, requires_grad=True)
        loss, neg_grad = pair_objective(dots, scales, mask, weights)
        torch.testing.assert_close(neg_grad, -torch.autograd.grad(loss, dots)[0])
        spheres = [self.sphere] * 7 + [None]
        baseline = [self.sphere.d] * 8
        histories = [F.normalize(torch.randn(12, 10, dtype=torch.double)) for _ in spheres]
        steps, angles, status, before, after = joint_step(
            spheres, baseline, histories, scales, experts, weights, .1)
        self.assertEqual(status, "ok")
        self.assertLess(after, before)
        self.assertLessEqual(max(angles), .1)
        self.assertEqual(angles[-1], 0.)
        self.assertTrue(all(self.sphere.valid(d) for d in steps))
        self.assertTrue(torch.equal(steps[-1], baseline[-1]))

    def test_principal_rotation(self):
        eye = torch.eye(10, dtype=torch.double)
        old = eye[:2].T
        theta = .65
        new = math.cos(theta)*old + math.sin(theta)*eye[2:4].T
        v = eye[2] + eye[7]
        target, distance = transport(old, new, v)
        expected = eye[7] + math.cos(theta)*eye[2] - math.sin(theta)*eye[0]
        torch.testing.assert_close(target, expected)
        self.assertAlmostEqual(distance, math.sin(theta))
        moved, _ = transport(old.flip(1), new, v)
        torch.testing.assert_close(target, moved)
        self.assertEqual(row_basis(torch.stack([eye[0], eye[0]])).shape[1], 1)
        s = Sphere(new.T, eye.new_tensor([.3, .7]), eye[7])
        a, b, c = [subspace_step(s, old, new, v, m, .1) for m in ("R7-A", "R7-B", "R7-C")]
        self.assertTrue(all(s.valid(result[0]) for result in (a, b, c)))
        self.assertAlmostEqual(c[1], b[1]*4*distance*(1-distance))
        self.assertEqual(subspace_step(s, old[:, :1], new, v, "R7-B", .1)[2], "rank_change")

    def test_cache_weighting_and_expiry(self):
        cfg = config("R5-C")
        alg = ExpertManifold(cfg, base.build_switch_vit(cfg))
        alg.round_id = 12
        ids, w, age = alg._absent({0:1, 1:2, 2:11, 3:10, 4:-1}, [3], torch.ones(1))
        self.assertEqual(ids, [1, 2])
        self.assertAlmostEqual(float(w[0]/w[1]), .9**9, places=6)
        self.assertAlmostEqual(age, float(10*w[0]+w[1]), places=5)

    def test_all_modes_multiround(self):
        self.assertEqual(MODES, run_manifold.MODES)
        self.assertEqual(len(set(MODES)), 10)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in MODES:
                with self.subTest(mode=mode):
                    torch.manual_seed(77)
                    cfg = config(mode)
                    folder = Path(tmp)/mode
                    folder.mkdir()
                    if mode == "R5-D":
                        cfg.r5c_replay = str(Path(tmp)/"R5-C"/"manifold.csv")
                    model = base.build_switch_vit(cfg)
                    alg = ExpertManifold(cfg, model)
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
                            if mode.startswith("R6"):
                                self.assertEqual(int(models[i].manifold_pairs[1].sum()), 40)
                        if t == 2 and mode.startswith(("R5", "R6")):
                            # Force stale directions to conflict with the current history.
                            for key, bank in alg.banks.items():
                                for i in (1,4,5):
                                    v = -alg.previous_expert_updates[key] + .02*torch.randn_like(
                                        alg.previous_expert_updates[key])
                                    bank.directions[i] = F.normalize(v, dim=0)
                        expected = base.sample_weighted_fedavg_state(
                            server.state, models, ids, cfg.sample_weights, 1.)
                        rng = torch.get_rng_state()
                        alg.aggregate(server, dict(models=models, selected_clients=ids))
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        for key, value in server.state.items():
                            if ".experts." not in key:
                                self.assertTrue(torch.equal(value, expected[key]))
                        self.assertEqual(len(alg.rows), 8)
                        self.assertTrue(all(row["projection_drift"] < 1e-5 and
                                            row["norm_error"] < 1e-5 for row in alg.rows))
                        if t == 0:
                            self.assertTrue(all(r["rotation_angle"] == 0 for r in alg.rows))
                        if t == 2:
                            self.assertTrue(any(r["rotation_angle"] > 0 for r in alg.rows))
                            if alg.banks:
                                self.assertEqual(len(alg.returns), 24)
                                self.assertTrue(all(r["cached"] == 3 for r in alg.rows))
                    with (folder/"manifold.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual(len(rows), 32)
                    if mode == "R5-D":
                        self.assertTrue(all(r["replay_miss"] == "0" for r in rows))
                    if mode == "R6-D":
                        self.assertTrue(any(float(r["pair_shuffle_rate"] or 0) > 0 for r in rows))

    def test_zero_angle_and_bypass(self):
        cfg = config("R5-A")
        cfg.max_angle = 0.
        model = base.build_switch_vit(cfg)
        alg = ExpertManifold(cfg, model)
        alg.returns = []
        ref = ExpertCRAFT(cfg, model)
        g = torch.randn(3, 40)
        h = torch.randn(40)
        weights = torch.tensor([.2,.4,.4])
        alg.previous_expert_updates["g"] = h
        for n in (3, 1, 0):
            g[n:] = 0
            _, d, _ = alg._start("g", g, weights, [0,1,2])
            self.assertTrue(torch.equal(d, ref._solve_layer_group_update(g, weights, h)))

    def test_replay_on_inactive_group(self):
        cfg = config("R5-D")
        alg = ExpertManifold(cfg, base.build_switch_vit(cfg))
        alg.rows, alg.returns = [], []
        alg.replay = {(0, "g"): .05}
        g = torch.zeros(3, 16)
        g[0, 0] = .2
        ctx = base.ExpertContext(0, "g", 1, 0, "fc1", (0,1,2), (), g,
                                 g.new_tensor([.2,.3,.5]), True, None, None)
        self.assertTrue(torch.equal(alg.aggregate_expert(ctx), g[0]))
        self.assertEqual(alg.rows[-1]["replay_miss"], 1)
        self.assertEqual(alg.rows[-1]["status"], "bypass")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

