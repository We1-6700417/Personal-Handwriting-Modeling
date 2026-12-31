import unittest

import numpy as np

from src.profile_local import (
    aggregate_orientation, circular_difference, compare_scale_curves,
    direction_window_metrics,
    select_examples, store_prepared,
)


class ProfileLocalTests(unittest.TestCase):
    def test_horizontal_vertical_windows_have_explicit_coverage(self):
        angles = np.array([0.0, np.pi / 2, np.pi / 4])
        weights = np.array([2.0, 1.0, 1.0])
        result = direction_window_metrics(angles, weights)
        self.assertAlmostEqual(result["horizontal_coverage"], .5)
        self.assertAlmostEqual(result["vertical_coverage"], .25)
        self.assertAlmostEqual(result["outside_window_coverage"], .25)
        self.assertAlmostEqual(result["horizontal_conditional_resultant_2"], 1.0)
        self.assertAlmostEqual(result["horizontal_conditional_direction"], 0.0)
        self.assertAlmostEqual(result["vertical_conditional_direction"], np.pi / 2)

    def test_empty_windows_are_missing_not_zero(self):
        result = direction_window_metrics(np.array([]), np.array([]))
        self.assertIsNone(result["horizontal_coverage"])
        self.assertIsNone(result["vertical_conditional_resultant_2"])

    def test_circular_difference_uses_shortest_mod_pi_arc(self):
        self.assertAlmostEqual(circular_difference(.1, np.pi - .1), .2)
        self.assertIsNone(circular_difference("", .2))

    def test_scale_comparison_handles_different_sample_counts_and_gaps(self):
        scales = {}
        for sigma, count in ((1.0, 11), (1.5, 13), (2.5, 17)):
            prepared = {
                "s": np.linspace(0, 12, count),
                "valid": np.ones(count, dtype=bool),
                "kappa": np.linspace(.1, .2, count),
            }
            if sigma == 2.5:
                prepared["valid"][7:10] = False
            scales[sigma] = prepared
        common, result = compare_scale_curves(scales)
        self.assertGreater(len(result["queries"]), 0)
        self.assertLess(result["common_length"], 12.0)
        self.assertTrue(np.isfinite(result["kappa_2.5"]).all())
        empty = {sigma: {"s": np.array([0., 1.]), "valid": np.array([False, False]),
                         "kappa": np.zeros(2)} for sigma in (1., 1.5, 2.5)}
        self.assertIsNone(compare_scale_curves(empty)[0])

    def test_aggregate_orientation_uses_arc_weight_and_preserves_windows(self):
        prepared = {
            "valid": np.array([True, True, True]),
            "step": np.array(1.0),
            "closed": np.array(False),
            "tangent": np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        }
        result = aggregate_orientation([prepared], bins=18)
        self.assertAlmostEqual(result["valid_arc_length"], 2.0)
        self.assertAlmostEqual(result["horizontal_coverage"], .75)
        self.assertAlmostEqual(result["vertical_coverage"], .25)
        self.assertAlmostEqual(result["outside_window_coverage"], 0.0)
        self.assertAlmostEqual(result["resultant_2"], .5)

    def test_prepared_roundtrip_preserves_width_and_coordinate_transform(self):
        arrays = {}
        prepared = {
            name: np.asarray(value)
            for name, value in {
                "s": [0., 1.], "points": [[0., 0.], [1., 0.]],
                "source_points": [[0., 0.], [1., 0.]],
                "tangent": [[1., 0.], [1., 0.]], "normal": [[0., 1.], [0., 1.]],
                "kappa": [0., 0.], "speed": [1., 1.], "valid": [True, True],
                "closed": False, "step": 1., "raw_length": 1., "trim_open": 0,
                "width": [2., 2.], "width_valid": [True, True],
                "width_sample_coordinates": [[0, 0], [1, 0]],
                "sigma_samples": 1.5, "coordinate_transform": "math=(x,-y)",
            }.items()
        }
        store_prepared(arrays, prepared, 3, 1.5)
        self.assertIn("branch3_width", arrays)
        self.assertIn("branch3_coordinate_transform", arrays)
        self.assertTrue(np.array_equal(arrays["branch3_width"], [2., 2.]))

    def test_example_selection_is_reproducible_and_type_stratified(self):
        rows = []
        for kind in ("han", "digit"):
            for index in range(8):
                rows.append({"sample_id": f"{kind}_{index}", "character_type": kind,
                             "page_id": f"P{index % 2}", "raw_length": float(index + 10)})
        first = select_examples(rows, limit=4)
        second = select_examples(rows, limit=4)
        self.assertEqual([row["sample_id"] for row in first],
                         [row["sample_id"] for row in second])
        self.assertEqual({row["character_type"] for row in first}, {"han", "digit"})


if __name__ == "__main__":
    unittest.main()
