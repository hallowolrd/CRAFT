"""CPU-only tests of the expert strength allocation function.

Covers the two strength weightings (sample counts, activation counts), the
zero-activation fallbacks and the energy preservation of the calibration.
"""
import unittest
import numpy as np

from fed.expert_strength import compute_strength_scales


def _per_expert_reference(local, solved, weights, power):
    """Straightforward per-expert implementation used as an oracle."""
    local = np.asarray(local, dtype=float)
    weights = np.asarray(weights, dtype=float)
    means = local.mean(axis=1)
    strength = np.zeros(local.shape[1])
    for expert in range(local.shape[1]):
        column = weights[:, expert].astype(float).copy()
        total = column.sum()
        if total <= 0:
            column = np.ones_like(column)
            total = column.sum()
        strength[expert] = np.sum(column / total * (local[:, expert] / means))
    return strength


class StrengthTests(unittest.TestCase):
    def test_expected_strength_and_energy(self):
        local = [[8, 6, 4, 2], [80, 60, 40, 20]]
        solved = np.array([1.1, 0.9, 1.0, 1.2])
        for power in (0, 0.5, 1):
            strength, scale = compute_strength_scales(local, solved, [1, 3], power)
            np.testing.assert_allclose(strength, [1.6, 1.2, 0.8, 0.4])
            np.testing.assert_allclose(scale / scale[-1], (strength / strength[-1]) ** power)
            np.testing.assert_allclose(np.linalg.norm(solved * scale), np.linalg.norm(solved))
            if power == 0:
                np.testing.assert_array_equal(scale, np.ones(4))

    def test_weights_and_inactive_client(self):
        strength, scale = compute_strength_scales(
            [[3, 1], [1, 3], [0, 0]], [1, 2], [3, 1, 100], 1
        )
        np.testing.assert_allclose(strength, [1.25, 0.75])
        np.testing.assert_allclose(np.linalg.norm(scale * [1, 2]), np.sqrt(5))

    def test_zero_expert_and_all_zero(self):
        strength, scale = compute_strength_scales([[8, 0]], [1, 0], [1], 0.5)
        np.testing.assert_array_equal(strength, [2, 0])
        np.testing.assert_allclose(scale, [1, 0])
        strength, scale = compute_strength_scales([[0, 0]], [0, 0], [1], 1)
        np.testing.assert_array_equal(strength, [0, 0])
        np.testing.assert_array_equal(scale, [1, 1])

    def test_uniform_strength(self):
        _, scale = compute_strength_scales([[1, 1], [3, 3]], [1, 4], [1, 2], 0.5)
        np.testing.assert_array_equal(scale, [1, 1])

    # ------------------------------------------------ activation-count weights
    def test_activation_weights_are_normalised_per_expert(self):
        """Each expert mixes only the clients that routed tokens to it."""
        local = [[3.0, 1.0], [1.0, 3.0]]
        counts = [[10, 0], [10, 5]]
        strength, _ = compute_strength_scales(local, [1.0, 1.0], counts, 1.0)
        # Client means are 2, so the relative strengths are [[1.5, 0.5], [0.5, 1.5]].
        # Expert 0: (0.5, 0.5) -> 1.0; expert 1 only client 1 routed -> 1.5.
        np.testing.assert_allclose(strength, [1.0, 1.5])

    def test_activation_weights_match_reference(self):
        rng = np.random.default_rng(3)
        local = rng.random((5, 4)) + 0.1
        counts = rng.integers(0, 9, size=(5, 4)).astype(float)
        solved = rng.random(4) + 0.5
        for power in (0.5, 1.0):
            strength, scale = compute_strength_scales(local, solved, counts, power)
            np.testing.assert_allclose(strength, _per_expert_reference(local, solved, counts, power))
            np.testing.assert_allclose(np.linalg.norm(solved * scale), np.linalg.norm(solved))

    def test_zero_activation_falls_back_to_sample_count(self):
        local = [[3.0, 1.0], [1.0, 3.0]]
        counts = [[10, 0], [10, 5]]
        sample = [3.0, 1.0]
        stats = {}
        strength, _ = compute_strength_scales(
            local, [1.0, 1.0], counts, 1.0, fallback_weights=sample, stats=stats
        )
        # Client 0 moved expert 1 but activated it 0 times -> its sample count 3,
        # so expert 1 mixes 3:5 instead of 0:5 -> 0.375 * 0.5 + 0.625 * 1.5.
        np.testing.assert_allclose(strength, [1.0, 1.125])
        self.assertEqual(stats["fallback_weights"], 1)

    def test_all_zero_activation_but_nonzero_update_uses_fallback(self):
        local = [[1.0, 0.0], [3.0, 0.0]]
        solved = [1.0, 0.0]
        stats = {}
        strength, scale = compute_strength_scales(
            local, solved, np.zeros((2, 2)), 1.0, fallback_weights=[2.0, 6.0], stats=stats
        )
        # Expert 0 has no activation at all: both clients fall back to their
        # sample counts, which reproduce the uniform relative strength 2.
        np.testing.assert_allclose(strength, [2.0, 0.0])
        np.testing.assert_allclose(scale, [1.0, 0.0])
        self.assertEqual(stats["fallback_weights"], 2)
        self.assertEqual(stats["zero_update_experts"], 1)

    def test_zero_activation_and_zero_update_is_finite(self):
        local = np.zeros((3, 2))
        stats = {}
        strength, scale = compute_strength_scales(
            local, [0.0, 0.0], np.zeros((3, 2)), 1.0,
            fallback_weights=[1.0, 2.0, 3.0], stats=stats,
        )
        np.testing.assert_array_equal(strength, [0.0, 0.0])
        np.testing.assert_array_equal(scale, [1.0, 1.0])
        self.assertTrue(np.all(np.isfinite(strength)) and np.all(np.isfinite(scale)))

    def test_unlearned_expert_keeps_layer_energy(self):
        """An expert nobody moved has strength 0 and no energy to lose."""
        local = [[0.0, 5.0], [0.0, 1.0]]
        solved = [0.0, 3.0]
        counts = [[0, 7], [0, 1]]
        stats = {}
        strength, scale = compute_strength_scales(
            local, solved, counts, 1.0, fallback_weights=[1.0, 1.0], stats=stats
        )
        self.assertEqual(strength[0], 0.0)
        self.assertAlmostEqual(
            float(np.linalg.norm(solved * scale)), float(np.linalg.norm(solved)), places=12
        )

    def test_shape_and_value_validation(self):
        with self.assertRaises(ValueError):
            compute_strength_scales([[1, 2]], [1, 2, 3], [1], 1.0)
        with self.assertRaises(ValueError):
            compute_strength_scales([[1, 2]], [1, 2], [1], 1.5)
        with self.assertRaises(ValueError):
            compute_strength_scales([[1, 2]], [1, 2], [1], -0.1)
        with self.assertRaises(ValueError):
            compute_strength_scales([[1, 2]], [1, 2], [[1], [2]], 1.0)
        with self.assertRaises(ValueError):
            compute_strength_scales([[1, -2]], [1, 2], [1], 1.0)


if __name__ == "__main__":
    unittest.main()
