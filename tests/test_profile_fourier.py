import unittest
from types import SimpleNamespace

import numpy as np

from src.profile_fourier import (vector_spectrum, contour_rings, sample_rings,
                                 index_ring_rows, largest_outer_ring)


class FourierRunnerTests(unittest.TestCase):
    def test_vector_energy_conservation_and_entropy(self):
        paired = np.array([.5, .25, .125, .125, 0.])
        result = vector_spectrum(paired)
        self.assertAlmostEqual(result["low_1_4"] + result["mid_5_12"] +
                               result["high_above_12"], 1.0)
        self.assertEqual(result["order_at_90"], 4)
        self.assertTrue(np.isfinite(result["spectral_entropy"]))

    def test_zero_energy_does_not_take_log(self):
        result = vector_spectrum(np.zeros(4))
        self.assertEqual(result["energy_total"], 0)
        self.assertEqual(result["spectral_entropy"], 0)
        self.assertIsNone(result["order_at_99"])

    def test_sample_rings_preserves_hole(self):
        mask = np.zeros((31, 31), np.uint8)
        import cv2
        cv2.rectangle(mask, (2, 2), (28, 28), 1, -1)
        cv2.rectangle(mask, (10, 10), (20, 20), 0, -1)
        rings = sample_rings(mask.astype(bool), sampling=(128, 256))
        self.assertEqual(len(rings[128]), 2)
        self.assertEqual([ring.depth for ring in rings[128]], [0, 1])
        self.assertTrue(all(ring is not None for ring in rings[256]))

    def test_point_contour_is_failure_not_ring(self):
        mask = np.zeros((3, 3), bool)
        mask[1, 1] = True
        rings = sample_rings(mask, sampling=(128,))
        self.assertIsNone(rings[128][0])

    def test_csv_ring_ids_index_npz_rings_with_integer_keys(self):
        rows = [{"sample_id": "MESO_001_0000", "ring": "0", "depth": "0"},
                {"sample_id": "MESO_001_0000", "ring": "2", "depth": "1"}]
        info, depth = index_ring_rows(rows)
        self.assertIn(("MESO_001_0000", 0), info)
        self.assertIn(("MESO_001_0000", 2), info)
        self.assertEqual(depth["MESO_001_0000", 2], 1)

    def test_largest_outer_uses_original_id_when_earlier_rings_are_omitted(self):
        rows = [{"sample_id": "s", "ring": str(index), "scale": str(scale), "depth": str(depth)}
                for index, scale, depth in ((0, 9, 1), (2, 2, 0), (3, 5, 0))]
        info, _ = index_ring_rows(rows)
        rings = {0: SimpleNamespace(depth=1), 2: SimpleNamespace(depth=0),
                 3: SimpleNamespace(depth=0)}
        ring_index, ring = largest_outer_ring(rings, info, "s")
        self.assertEqual(ring_index, 3)
        self.assertIs(ring, rings[3])


if __name__ == "__main__":
    unittest.main()
