import unittest

import numpy as np

from src.profile_qc import (
    ensure_training_page, isolation_candidate, measure_variant, neighbor_distance,
    perturb_mask, select_review_ids, sensitivity_summary, threshold_mask,
)


class ProfileQCTests(unittest.TestCase):
    def test_render_context_preserves_rgb_and_mask_alignment(self):
        from src.profile_qc import _render_context
        gray = np.full((40, 50), 180, np.uint8)
        mask = np.zeros((12, 10), bool)
        mask[2:9, 3:7] = True
        skeleton = np.zeros_like(mask)
        skeleton[5, 4] = True
        page = {"width": 50, "height": 40}
        rendered, box = _render_context(gray, page, [10, 8, 20, 20], mask, skeleton)
        self.assertEqual(rendered.shape, (28, 26, 3))
        self.assertEqual(box, (2, 0, 28, 28))
        self.assertTrue(((rendered >= 0) & (rendered <= 1)).all())

    def test_sensitivity_schema_contains_every_value_and_delta(self):
        from src.profile_qc import SENSITIVITY_FIELDS
        metrics = ("area", "holes", "euler", "components", "endpoints",
                   "junction_pixels", "isolated", "branches", "aspect", "complexity", "width_px")
        for metric in metrics:
            self.assertIn(metric, SENSITIVITY_FIELDS)
            self.assertIn(metric + "_delta", SENSITIVITY_FIELDS)

    def test_threshold_is_strict_and_preserves_shape(self):
        gray = np.array([[144, 145, 146], [154, 155, 156], [164, 165, 166]], np.uint8)
        self.assertEqual(threshold_mask(gray, 145).sum(), 1)
        self.assertEqual(threshold_mask(gray, 155).sum(), 4)
        self.assertEqual(threshold_mask(gray, 165).sum(), 7)
        with self.assertRaises(ValueError):
            threshold_mask(gray.astype(float), 155)

    def test_perturbation_and_empty_result(self):
        mask = np.zeros((5, 5), bool)
        mask[2, 2] = True
        self.assertFalse(perturb_mask(mask, "erode").any())
        self.assertEqual(perturb_mask(mask, "dilate").sum(), 9)
        self.assertEqual(perturb_mask(mask, "erode").shape, mask.shape)

    def test_neighbor_distance_and_isolation(self):
        first = [0, 0, 2, 2]
        second = [5, 0, 7, 2]
        diagonal = [3, 4, 5, 6]
        self.assertEqual(neighbor_distance("a", first, [
            {"sample_id": "a", "bounding_box": first},
            {"sample_id": "b", "bounding_box": second}]), 3)
        self.assertEqual(neighbor_distance("a", first, [
            {"sample_id": "b", "bounding_box": diagonal}]), np.sqrt(5))
        self.assertTrue(isolation_candidate(None, first, 20, 20))
        self.assertTrue(isolation_candidate(8, first, 20, 20))
        self.assertFalse(isolation_candidate(7.9, first, 20, 20))
        self.assertFalse(isolation_candidate(None, [-1, 0, 2, 2], 20, 20))

    def test_holdout_page_is_rejected_before_image_access(self):
        with self.assertRaises(ValueError):
            ensure_training_page({"page_id": "MESO_007", "split": "train"})
        with self.assertRaises(ValueError):
            ensure_training_page({"page_id": "MESO_001", "split": "test"})
        page = {"page_id": "MESO_001", "split": "train"}
        self.assertIs(ensure_training_page(page), page)

    def test_measure_variant_tracks_topology_and_mask_change(self):
        mask = np.zeros((25, 25), bool)
        mask[3:20, 3:20] = True
        mask[8:15, 8:15] = False
        exact = measure_variant(mask)
        self.assertEqual(exact["holes"], 1)
        self.assertEqual(exact["area"], int(mask.sum()))
        self.assertNotIn("mask_iou", exact)
        changed = mask.copy()
        changed[8:15, 8:15] = True
        variant = measure_variant(changed, exact=mask)
        self.assertEqual(variant["holes"], 0)
        self.assertEqual(variant["added_pixels"], 49)
        self.assertEqual(variant["removed_pixels"], 0)
        self.assertLess(variant["mask_iou"], 1)

    def test_empty_variant_has_missing_values(self):
        result = measure_variant(np.zeros((3, 3), bool))
        self.assertEqual(result["area"], 0)
        self.assertIsNone(result["euler"])
        self.assertIsNone(result["width_px"])

    def test_review_sampling_is_deterministic_and_capped(self):
        rows = []
        for index in range(120):
            rows.append({
                "sample_id": f"S{index:03d}", "page_id": f"P{index % 4}",
                "character_type": "han" if index < 80 else "digit",
                "area": (index * 17) % 101, "processing_failed": False,
                "baseline_failed": False, "tiny_area": index in (0, 1),
                "isolated_pixel": False, "point_contour": False,
                "no_curvature": index == 2, "page_edge": False,
                "thin_stroke": False, "crossing_candidate": False,
                "has_holes": False, "small_attachment": False,
                "extreme_value": False,
            })
        first = select_review_ids(rows, seed=59)
        second = select_review_ids(rows, seed=59)
        self.assertEqual([row["sample_id"] for row in first],
                         [row["sample_id"] for row in second])
        counts = {}
        for row in first:
            counts[row["character_type"]] = counts.get(row["character_type"], 0) + 1
        self.assertLessEqual(counts["han"], 40)
        self.assertLessEqual(counts["digit"], 40)
        self.assertIn("S000", [row["sample_id"] for row in first])
        self.assertIn("no curvature", [row["review_reasons"] for row in first])
        self.assertEqual(len({row["sample_id"] for row in first}), len(first))

    def test_sensitivity_summary_handles_constants_and_invalid_rows(self):
        rows = []
        for index in range(4):
            exact = {"sample_id": str(index), "method": "exact", "area": 1,
                     "aspect": 1, "complexity": 1, "endpoints": 1}
            changed = {"sample_id": str(index), "method": "erode_3x3",
                       "method_class": "morphological_perturbation", "valid": True,
                       "area": 2, "aspect": 1, "complexity": 2, "endpoints": 2,
                       "topology_changed": False, "mask_iou": .5}
            rows.extend([exact, changed])
        rows.append({"sample_id": "0", "method": "erode_3x3",
                     "method_class": "morphological_perturbation", "valid": False,
                     "area": 0, "aspect": None, "complexity": None, "endpoints": 0,
                     "topology_changed": False, "mask_iou": 0})
        summary = sensitivity_summary(rows)[0]
        self.assertEqual(summary["comparable"], 4)
        self.assertIsNone(summary["area_spearman"])
        self.assertEqual(summary["topology_change_rate"], 0)
        self.assertEqual(summary["median_mask_iou"], .5)


if __name__ == "__main__":
    unittest.main()
