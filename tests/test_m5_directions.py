import json
import unittest

import numpy as np
import pandas as pd

from src.m5.directions import angle_weights, fit_models, numeric, sample_grid


class Directions(unittest.TestCase):
    def test_axial_angles_and_reverse(self):
        tangent = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        branch = dict(tangent=tangent, step=.5)
        index, theta, weight = angle_weights(branch, 0, 3, False)
        np.testing.assert_allclose(theta, [0, np.pi/2, 0])
        np.testing.assert_allclose(weight, [.25, .5, .25])
        _, reverse, _ = angle_weights(branch, 0, 3, False)
        np.testing.assert_allclose((reverse+np.pi) % np.pi, reverse)

    def test_grid_mass_and_resultant(self):
        points = np.array([[0., 0.], [1., 0.]])
        field = sample_grid(points, np.array([0., 0.]), np.ones(2), (2, 2), 2)
        self.assertAlmostEqual(field[:, 0].sum(), 1.)
        self.assertAlmostEqual(field[0, 0], .5)
        self.assertAlmostEqual(field[1, 0], .5)
        self.assertAlmostEqual(field[0, 1], 1.)
        self.assertAlmostEqual(field[2, 0], 0.)

    def test_numeric_and_density(self):
        frame = pd.DataFrame(dict(theta=[json.dumps([0., np.pi/2])],
                                  weight=[json.dumps([1., 1.])]))
        np.testing.assert_allclose(numeric(frame, "theta"), [0., np.pi/2])
        models = fit_models(np.array([0., np.pi/2]), np.ones(2))
        self.assertIn("uniform", models)
        self.assertTrue(models["mixture2"]["converged"])


if __name__ == "__main__":
    unittest.main()
