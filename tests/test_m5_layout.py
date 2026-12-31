import unittest

import numpy as np

from src.m5.layout import hellinger, mass_grid, mass_features, valley


class Layout(unittest.TestCase):
    def test_mass_conservation_and_hellinger(self):
        mask = np.zeros((20, 30), bool)
        mask[3:17, 7:23] = True
        grid, transform = mass_grid(mask, 32)
        self.assertAlmostEqual(grid.sum(), 1., places=12)
        self.assertAlmostEqual(hellinger(grid, grid), 0., places=12)
        self.assertAlmostEqual(hellinger(np.array([1., 0.]), np.array([0., 1.])), 1., places=12)
        self.assertGreater(transform["offset_y"], 0)
        stretched, _ = mass_grid(mask, 32, stretch=True)
        self.assertAlmostEqual(stretched.sum(), 1., places=12)

    def test_translation_and_features(self):
        mask = np.zeros((30, 30), bool)
        mask[5:15, 5:15] = True
        shifted = np.roll(mask, 7, axis=1)
        grid, _ = mass_grid(mask, 16)
        shifted_grid, _ = mass_grid(shifted, 16)
        self.assertLess(hellinger(grid, shifted_grid), 1.)
        features = mass_features(grid)
        self.assertTrue(0 <= features["cx"] <= 1)

    def test_valley(self):
        v = np.array([2., 8., 2., 1., 2., 8., 2.])
        candidates = valley(v, min_mass=.1)
        self.assertTrue(any(c["passed"] for c in candidates))


if __name__ == "__main__":
    unittest.main()
