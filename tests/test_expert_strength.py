"""CPU-only tests of the expert strength allocation function."""
import unittest
import numpy as np

from fed.expert_strength import compute_strength_scales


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


if __name__ == "__main__":
    unittest.main()
