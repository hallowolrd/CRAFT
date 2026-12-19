"""CPU properties for FC2 transport, diagonal SPD tracking and spherical history."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
from expert_geometry import ExpertGeometry
from expert_riemannian import ExpertRiemannian, geodesic_metric, expand_scale


class RiemannianTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.g = torch.randn(4, 32, dtype=torch.float64)
        self.prev = torch.randn_like(self.g[0])
        self.m = torch.rand(8, dtype=self.g.dtype) + .05
        self.old = torch.rand_like(self.m) + .2
        self.old *= 1.1 / self.old.mean()
        self.raw = self.m / self.m.mean() + .1
        self.ctx = base.ExpertContext(1, "fc2", 1, 0, "fc2", (0, 1, 2, 3), (),
                                      self.g, self.g.new_tensor([.1,.2,.3,.4]),
                                      True, self.prev, None)

    def runner(self, mode):
        cls = ExpertGeometry if mode == "G1" else ExpertRiemannian
        a = object.__new__(cls)
        a.mode = mode
        a.rows = []
        a.moments = {1: self.m[None, :]}
        a.last_metric = {"fc2": self.old}
        a.retention = .9
        return a

    def test_metric_and_transport(self):
        mid = geodesic_metric(self.old, self.raw, .5)
        target = (self.old * self.raw).sqrt()
        torch.testing.assert_close(mid, target / target.mean() * self.raw.mean())
        old = expand_scale(self.old, 4)
        for mode in ("R1", "R2", "R3"):
            alg = self.runner(mode)
            diag = self.raw
            if mode in ("R2", "R3"):
                diag = self.old.pow(.9) * self.raw.pow(.1)
                diag = diag / diag.mean() * self.raw.mean()
            new = expand_scale(diag, 4)
            prev = self.prev
            if mode in ("R1", "R3"):
                prev = self.prev * old / new
                torch.testing.assert_close((new*prev).norm(), (old*self.prev).norm())
            expected = alg._solve_layer_group_update(
                self.g * new, self.ctx.weights, prev * new) / new
            torch.testing.assert_close(alg.aggregate_expert(self.ctx), expected)
            torch.testing.assert_close(alg.last_metric["fc2"], diag)

    def test_constant_metric_and_reset(self):
        g1 = self.runner("G1").aggregate_expert(self.ctx)
        for mode in ("R1", "R2", "R3"):
            alg = self.runner(mode)
            alg.last_metric["fc2"] = self.raw
            torch.testing.assert_close(alg.aggregate_expert(self.ctx), g1)
            alg.last_metric.clear()
            torch.testing.assert_close(alg.aggregate_expert(self.ctx), g1)
        self.g[1:].zero_()
        self.assertTrue(torch.equal(alg.aggregate_expert(self.ctx), self.g[0]))
        self.assertFalse(alg.last_metric)

    def test_sphere(self):
        alg = self.runner("R4")
        d = alg.aggregate_expert(self.ctx)
        base_d = alg._solve_layer_group_update(self.g, self.ctx.weights, self.prev)
        U = torch.nn.functional.normalize(self.g)
        V = U * expand_scale(self.raw, 4).square()
        c = torch.linalg.pinv(U) @ self.ctx.weights
        torch.testing.assert_close(U @ d, U @ base_d)
        torch.testing.assert_close(d.norm(), base_d.norm())
        torch.testing.assert_close(V @ (d-c), torch.zeros_like(self.ctx.weights))
        self.assertEqual(alg.rows[-1]["status"], "ok")
        self.assertGreater(alg.rows[-1]["functional_before"], 1e-6)
        # Independent reference via a complete QR basis of the intersection.
        basis = torch.linalg.qr(torch.cat([U, V]).T, mode="complete").Q[:, 8:]
        z = basis @ (basis.T @ (base_d-c))
        torch.testing.assert_close(d, c + z * (base_d-c).norm() / z.norm())
        self.m.fill_(1)
        torch.testing.assert_close(alg.aggregate_expert(self.ctx), base_d)

    def test_matched_control(self):
        alg = self.runner("G2")
        g1 = self.runner("G1").aggregate_expert(self.ctx)
        d = alg.aggregate_expert(self.ctx)
        base_d = alg._solve_layer_group_update(self.g, self.ctx.weights, self.prev)
        torch.testing.assert_close(d, g1 * base_d.norm() / g1.norm())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
