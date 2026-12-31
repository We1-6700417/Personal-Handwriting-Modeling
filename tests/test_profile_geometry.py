import unittest

import cv2
import numpy as np

from src.profile_geometry import measure_geometry, signed_log, vertical_slant


class GeometryTests(unittest.TestCase):
    def test_rectangle_translation_and_scale(self):
        mask = np.zeros((40, 50), bool)
        mask[10:30, 20:40] = True
        geometry, moments, quality = measure_geometry(mask)
        self.assertAlmostEqual(geometry["aspect"], 1.0)
        self.assertAlmostEqual(geometry["occupancy"], 1.0)
        self.assertAlmostEqual(geometry["axis_reliability"], 0.0)
        self.assertEqual(geometry["axis_quality"], "low")
        self.assertEqual(moments["hu7_zero"], 1)
        self.assertGreater(geometry["vertical_weight"], 0)

    def test_long_rectangle_has_reliable_axis(self):
        mask = np.zeros((20, 60), bool)
        mask[5:15, 2:58] = True
        geometry, _, quality = measure_geometry(mask)
        self.assertGreater(geometry["axis_reliability"], .9)
        self.assertAlmostEqual(abs(quality["eigenvector_major_x"]), 1.0)
        self.assertAlmostEqual(quality["eigenvector_major_y"], 0.0)

    def test_signed_log_preserves_sign_and_zero(self):
        values = np.array([-10., 0., 10.])
        transformed = signed_log(values)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertLess(transformed[0], 0)
        self.assertEqual(transformed[1], 0)
        self.assertGreater(transformed[2], 0)

    def test_empty_mask_rejected(self):
        with self.assertRaises(ValueError):
            measure_geometry(np.zeros((3, 3), bool))

    def test_circle_is_near_isotropic(self):
        mask = np.zeros((41, 41), np.uint8)
        cv2.circle(mask, (20, 20), 15, 1, -1)
        geometry, _, _ = measure_geometry(mask.astype(bool))
        self.assertLess(geometry["axis_reliability"], .1)


if __name__ == "__main__":
    unittest.main()
