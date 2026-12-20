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
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "algorithms"), str(ROOT)]
import base
from expert_craft import ExpertCRAFT
from expert_manifold import ExpertManifold, MODES, DirectionBank, read_schedule
from manifold_ops import (GEOMETRY, geometry_step, Sphere, independent_step, mean_alignment_step,
                          random_sphere_step, euclidean_step)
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
        cfg.manifold_mode = "R5-B"
        plain = ExpertManifold(cfg, base.build_switch_vit(cfg))
        plain.round_id = 12
        _, w, _ = plain._absent({1:2, 2:11}, [], torch.ones(1))
        torch.testing.assert_close(w, torch.tensor([.5, .5]))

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

    def test_control_geometry(self):
        s = self.sphere
        u = F.normalize(-s.d + torch.eye(10, dtype=torch.double)[5], dim=0)[None]
        w = u.new_ones(1)
        angle = .30
        mean, used, *_ = mean_alignment_step(s, u, w, angle)
        self.assertEqual(used, angle)
        self.assertGreater(float(w @ (u @ (mean-s.d))), 0)
        self.assertTrue(s.valid(mean))
        rng = torch.get_rng_state()
        random_d, used, _ = random_sphere_step(s, angle, 123)
        self.assertEqual(used, angle)
        self.assertTrue(s.valid(random_d))
        self.assertTrue(torch.equal(random_d, random_sphere_step(s, angle, 123)[0]))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        d, used, _ = euclidean_step(s, u, w, angle)
        self.assertEqual(used, angle)
        torch.testing.assert_close(s.U @ d, s.U @ s.d)
        torch.testing.assert_close(s.q + d - s.d, (s.q + mean - s.d)/math.cos(angle))
        self.assertGreater(s.errors(d)[1], 0)
        self.assertEqual(euclidean_step(s, -u, w, angle)[2], "zero_tangent")

    def test_replay_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"angles.csv"
            header = "round,group,mode,seed,rotation_angle\n"
            row = "0,g,R5-C,77,0.3\n"
            for bad in ("", row+row, row.replace("77", "42"), row.replace("0.3", "nan"),
                        row.replace("0.3", "0.4"), row.replace("g,", "x,")):
                path.write_text(header + bad)
                with self.assertRaises(ValueError):
                    read_schedule(path, ["g"], 1, 77, .3)

    def test_presets(self):
        self.assertEqual(len(run_manifold.PRESETS), 14)
        self.assertEqual(run_manifold.PRESETS["D1"], ("R5-B", .3, 10, 1.))
        self.assertEqual(run_manifold.PRESETS["A10"], ("R5-C", .6, 10, .9))
        self.assertEqual(run_manifold.PRESETS["L1"], ("R5-C", .3, 1, .9))

    def test_suite_commands(self):
        with patch.object(sys, "argv", ["run_manifold.py", "--suite", "manifold14",
                                        "--angle-replay", "A5.csv"]), \
                patch.object(Path, "is_file", return_value=True), \
                patch("expert_manifold.read_schedule") as validate, \
                patch.object(run_manifold.subprocess, "run") as launch:
            run_manifold.main()
        validate.assert_called_once()
        self.assertEqual(launch.call_count, 14)
        for call, run in zip(launch.call_args_list, run_manifold.PRESETS):
            cmd = call.args[0]
            opts = dict(zip(cmd[3::2], cmd[4::2], strict=True))
            self.assertEqual(opts["--run_name"], run)
            self.assertEqual((opts["--m"], opts["--frac"]), ("200", "20"))
            self.assertEqual("--angle_replay" in opts, run in ("D3", "D4"))
            self.assertEqual((opts["--manifold_mode"], float(opts["--max_angle"]),
                              int(opts["--history_window"]), float(opts["--memory_decay"])),
                             run_manifold.PRESETS[run])

    def test_geometry_constraints(self):
        s = self.sphere
        u = F.normalize(-s.d + torch.eye(10, dtype=torch.double)[5], dim=0)[None]
        for mode in GEOMETRY:
            d, a, status, before, after = geometry_step(s, u, u.new_ones(1), .35, mode)
            self.assertEqual(status, "ok")
            self.assertLess(after, before)
            delta = d - s.d
            drift, relative = s.errors(d)
            self.assertEqual(drift > 1e-5, mode == "M1")
            self.assertEqual(relative < 1e-5, mode == "M4")
            if mode != "M4":
                self.assertAlmostEqual(float(delta.norm()), 2*s.radius*math.sin(a/2))
            if mode == "M3":
                self.assertAlmostEqual(float(delta @ s.q), 0.)
            unchanged = geometry_step(s, -u, u.new_ones(1), .35, mode)
            self.assertTrue(torch.equal(unchanged[0], s.d))

    def test_suite11(self):
        with patch.object(sys, "argv", ["run_manifold.py", "--suite", "manifold11"]), \
                patch.object(run_manifold.subprocess, "run") as launch:
            run_manifold.main()
        self.assertEqual(launch.call_count, 11)
        for call, run in zip(launch.call_args_list, run_manifold.PRESETS11, strict=True):
            cmd = call.args[0]
            opts = dict(zip(cmd[3::2], cmd[4::2], strict=True))
            self.assertEqual(opts["--run_name"], run)
            self.assertEqual(opts["--output_dir"], "outputs/manifold11_s77_T500")
            self.assertNotIn("--angle_replay", opts)
            self.assertEqual((opts["--manifold_mode"], float(opts["--max_angle"]),
                              int(opts["--history_window"]), float(opts["--memory_decay"])),
                             run_manifold.PRESETS11[run])

    def test_all_modes_multiround(self):
        self.assertEqual(MODES, run_manifold.MODES)
        self.assertEqual(MODES, ("R5-B", "R5-C", "D2", "D3", "D4") + GEOMETRY)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in MODES:
                with self.subTest(mode=mode):
                    torch.manual_seed(77)
                    cfg = config(mode)
                    if mode in ("D3", "D4"):
                        cfg.angle_replay = str(Path(tmp)/"R5-C"/"manifold.csv")
                    folder = Path(tmp)/mode
                    folder.mkdir()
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
                        self.assertTrue(all((mode == "M1" or row["projection_drift"] < 1e-5) and
                                            (mode in ("D4", "M1", "M2", "M3") or row["norm_error"] < 1e-5) for row in alg.rows))
                        if t == 0:
                            self.assertTrue(all(r["rotation_angle"] == 0 for r in alg.rows))
                        if t == 2:
                            self.assertTrue(any(r["rotation_angle"] > 0 for r in alg.rows))
                            self.assertTrue(all(r["cached"] == 3 for r in alg.rows))
                    with (folder/"manifold.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual(len(rows), 32)
                    if mode in ("D3", "D4"):
                        for r in rows:
                            self.assertEqual(int(r["replay_miss"]),
                                             int(r["rotation_angle"] != r["requested_angle"]))
                    if mode == "D4":
                        self.assertTrue(any(float(r["norm_error"]) > 1e-5 for r in rows))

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
