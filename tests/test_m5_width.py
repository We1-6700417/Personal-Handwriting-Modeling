import unittest

import numpy as np

from src.m5.width import ray


class Width(unittest.TestCase):
    def test_vertical_strip(self):
        mask = np.zeros((41, 41), bool)
        mask[2:39, 16:25] = True
        result = ray(mask, [20., -20.], [1., 0.], 8.)
        self.assertAlmostEqual(result["a"], 4.5, places=6)
        self.assertAlmostEqual(result["b"], 4.5, places=6)
        self.assertAlmostEqual(result["width"], 9., places=6)

    def test_asymmetric_and_outside(self):
        mask = np.zeros((41, 41), bool)
        mask[10:31, 12:29] = True
        result = ray(mask, [18., -20.], [1., 0.], 6.)
        self.assertAlmostEqual(result["a"], 10.5, places=6)
        self.assertAlmostEqual(result["b"], 6.5, places=6)
        outside = ray(mask, [2., -2.], [1., 0.], 6.)
        self.assertEqual(outside["status"], "center_outside")

    def test_reverse_width(self):
        mask = np.zeros((41, 41), bool)
        mask[10:31, 12:29] = True
        a = ray(mask, [18., -20.], [1., 0.], 6.)
        b = ray(mask, [18., -20.], [-1., 0.], 6.)
        self.assertAlmostEqual(a["width"], b["width"], places=6)


if __name__ == "__main__":
    unittest.main()
