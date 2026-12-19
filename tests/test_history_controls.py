"""CPU regression tests for H6, H7 and D1. No downloads required."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics.probe_functional import batches, cosine, matched_controls, response


class HistoryTests(unittest.TestCase):
    def test_controls(self):
        gen = torch.Generator().manual_seed(42)
        U = torch.nn.functional.normalize(torch.randn(20, 1024, generator=gen))
        h = torch.randn(1024, generator=gen)
        h /= h.norm()
        pinv = torch.linalg.pinv(U)
        c = pinv @ torch.full((20,), .05)
        q = h - pinv @ (U @ h)
        original = c + q
        state = torch.get_rng_state()
        for random_null in (False, True):
            args = (U, pinv, c, q, original, 77, random_null)
            d, status = matched_controls(*args)
            self.assertEqual(status, "random_null" if random_null else "matched")
            self.assertTrue(torch.equal(d, matched_controls(*args)[0]))
            torch.testing.assert_close(d.norm(), original.norm())
            self.assertFalse(torch.allclose(d, original))
            if random_null:
                torch.testing.assert_close(U @ d, U @ original, atol=1e-5, rtol=0)
            else:
                self.assertAlmostEqual(cosine(d, c), 1., places=5)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(matched_controls(U, pinv, c, 0*q, c, 77, True)[1], "no_history")

    def test_truncated_pseudoinverse(self):
        U = torch.eye(2, 8)
        pinv = U.T.clone()
        pinv[:, 1] = 0
        c, q = U[0], U[1].clone()
        q[2] = 1.
        d, status = matched_controls(U, pinv, c, q, c+q, 77, True)
        self.assertEqual(status, "random_null_qr")
        torch.testing.assert_close(U @ d, U @ (c+q))
        torch.testing.assert_close(d.norm(), (c+q).norm())

    def test_functional_conflict(self):
        z = torch.tensor([[1., 0., 1.], [0., 10., 1.]])
        c, q = torch.tensor([1., 1., 0.]), torch.tensor([1., -1., 0.])
        self.assertEqual(cosine(c, q), 0.)
        self.assertAlmostEqual(cosine(response(c, z), response(q, z)), -99/101, places=5)
        torch.testing.assert_close(response(torch.tensor([0., 0., 2.]), z), torch.full((2,), 2.))

    def test_separate_probes(self):
        dataset = dict(train=[(torch.tensor(i), i) for i in range(12)],
                       split_dict={"train": {i: range(i*4, i*4+4) for i in range(3)}})
        with torch.random.fork_rng(devices=[]):
            a, b = batches(dataset, {1}, 4, 77, "cpu")
        self.assertTrue(set(a[2]).isdisjoint(b[2]))
        self.assertEqual(set(a[2]+b[2]), set(range(12))-set(range(4, 8)))


if __name__ == "__main__":
    unittest.main()
