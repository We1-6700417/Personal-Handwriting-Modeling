import unittest

import numpy as np

from src.m5.axial import fit, grid, log_mix, moment, stats, wrap


class Axial(unittest.TestCase):
    def test_rotation(self):
        x = np.radians([179, 1])
        for shift in [0, .2, np.pi/2, np.pi]:
            mu, r, _ = moment(x+shift, np.ones(2))
            self.assertAlmostEqual(wrap(mu-shift), 0)
            self.assertGreater(r, .99)
        d = stats([0, np.pi/2], [1, 1])
        self.assertTrue(np.isnan(d["axis"]))
        self.assertAlmostEqual(d["R4"], 1)
        self.assertAlmostEqual(d["right_angle_error"], 0)

    def test_grid(self):
        a, b = np.array([[0., .1]]), np.array([[1., .1]])
        g = grid(a, b, np.zeros(1), np.ones(1), 5)
        np.testing.assert_allclose(g[:5, 0], .2)
        np.testing.assert_allclose(grid(b, a, np.array([np.pi]), np.ones(1), 5), g, atol=1e-12)
        self.assertAlmostEqual(g[:, 0].sum(), 1.)

    def test_mixture(self):
        x = np.linspace(0, np.pi, 4096, endpoint=False)
        w = np.cosh(3*np.cos(2*x))
        for n in (1, 2):
            result = fit(x, w, n)
            self.assertTrue(result["converged"])
            self.assertLess(abs(np.pi*np.mean(np.exp(log_mix(x, result)))-1), 1e-6)
            if n == 2:
                np.testing.assert_allclose(result["mix"], .5)
                np.testing.assert_allclose(result["k"], 3., atol=.001)
