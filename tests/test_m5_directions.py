import json
import unittest

import numpy as np
import pandas as pd

from src.m5.directions import (angle_weights, balanced_weights, combine_grids, fit_models,
                               numeric, sample_grid, stats_all)
from src.m5.horizontal import horizontal_vector, missing_reason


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
        diagonal = sample_grid(np.array([[0., 0.], [1., -1.]]), np.array([0.]),
                               np.array([1.]), (2, 2), 2)
        self.assertGreater(diagonal[0, 3], 0.)
        self.assertGreater(diagonal[3, 3], 0.)
        self.assertAlmostEqual(diagonal[[1, 2], 3].sum(), 0.)

    def test_numeric_and_density(self):
        frame = pd.DataFrame(dict(theta=[json.dumps([0., np.pi/2])],
                                  weight=[json.dumps([1., 1.])]))
        np.testing.assert_allclose(numeric(frame, "theta"), [0., np.pi/2])
        models = fit_models(np.array([0., np.pi/2]), np.ones(2))
        self.assertIn("uniform", models)
        self.assertTrue(models["mixture2"]["converged"])


    def test_combine_grid_vectors_and_sparse_cells(self):
        zeros = [0., 0., 0., 0.]
        a = np.array([[.2, 1., 0., 2.], [.8, 1., np.pi/2, 8.], zeros, zeros])
        b = np.array([[.5, 1., 0., 2.], [.5, 0., 0., 0.], zeros, zeros])
        combined = combine_grids([a, b], 2)
        self.assertAlmostEqual(combined[:, 0].sum(), 1.)
        self.assertAlmostEqual(combined[:, 3].sum(), 12.)
        self.assertAlmostEqual(combined[0, 1], 1.)
        self.assertAlmostEqual(combined[0, 2], 0.)
        self.assertAlmostEqual(combined[1, 1], 1.)
        self.assertAlmostEqual(combined[1, 2], np.pi/2)
        empty = sample_grid(np.array([[0., 0.], [0., 0.]]), np.array([0.]),
                            np.array([1.]), (2, 2), 2)
        self.assertEqual(empty[:, 0].sum(), 0.)
        self.assertTrue(np.isnan(empty[:, 1]).all())

    def test_balanced_weights(self):
        frame = pd.DataFrame(dict(
            page_id=["p"]*2+["q"]*4,
            sample_id=["a"]*2+["b"]*4,
            segment_id=["a0", "a1", "b0", "b1", "b2", "b3"],
            theta=[json.dumps([0., np.pi/2])]*6,
            weight=[json.dumps([1., 3.])]*6))
        w = balanced_weights(frame)
        self.assertAlmostEqual(w[:4].sum(), .5)
        self.assertAlmostEqual(w[4:].sum(), .5)
        np.testing.assert_allclose(w[:2], [.5/2*.25, .5/2*.75])
        self.assertAlmostEqual(sum(w[2:4]), .25)

    def test_three_windows(self):
        result = stats_all(np.array([np.radians(5.)]), np.array([2.]))
        self.assertEqual(result["horizontal_three_window_same"], 1)
        self.assertAlmostEqual(result["horizontal_15"], np.radians(5.))
        self.assertTrue(np.isnan(result["vertical_15"]))
        result = stats_all(np.array([np.radians(22.)]), np.array([2.]))
        self.assertEqual(result["horizontal_three_window_same"], 0)
        self.assertTrue(np.isnan(result["horizontal_15"]))

    def test_empty_packed_curve_is_explicit(self):
        branch = dict(valid=np.ones(2, bool), tangent=np.ones((2, 2)), step=1.,
                      s=np.array([0., 1.]), closed=False)
        self.assertEqual(missing_reason(branch), "")
        empty = dict(closed=False)
        self.assertEqual(missing_reason(empty), "missing:valid,tangent,step,s")
        self.assertEqual(missing_reason(dict(valid=np.ones(2, bool), closed=False)),
                         "missing:tangent,step,s")

    def test_horizontal_common_arc(self):
        branch = dict(tangent=np.array([[1., 0.], [1., .1], [0., 1.]]),
                      step=.5, closed=False, s=np.array([0., .5, 1.]))
        mass, vector = horizontal_vector(branch, np.arange(3))
        self.assertGreater(mass, 0.)
        self.assertGreater(abs(vector), 0.)
        self.assertIsNone(horizontal_vector(branch, np.array([2])))


class Scores(unittest.TestCase):
    def test_loss_and_weight_scale(self):
        from src.m5.directions import _scores
        x = np.arange(180)*np.pi/180
        w = np.cosh(3*np.cos(2*x))
        a, b = [fit_models(x, w*f, np.ones(20)*f) for f in (1, 17)]
        for k in a:
            self.assertAlmostEqual(a[k]["effective_n"], 20)
            self.assertAlmostEqual(a[k]["aic"], b[k]["aic"])
        loss = _scores(x, w, a)
        self.assertAlmostEqual(loss["uniform"], np.log(np.pi))
        self.assertLess(loss["mixture2"], loss["uniform"])


if __name__ == "__main__":
    unittest.main()
