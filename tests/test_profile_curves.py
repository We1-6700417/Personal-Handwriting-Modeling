import unittest

import numpy as np
from scipy import ndimage

from src.profile_curves import (
    analytic_circle,
    attach_width,
    bending_metrics,
    curvature_metrics,
    distance_width,
    estimate_noise_floor,
    estimate_width_bias,
    orientation_metrics,
    prepare_branch,
    polyline_length,
    resample_polyline,
    valid_runs,
    width_metrics,
)


class ResamplingTests(unittest.TestCase):
    def test_closed_endpoint_and_equal_spacing(self):
        points = analytic_circle(10, count=64, closed=False)
        sampled, arc = resample_polyline(points, step=0.7, closed=True)
        self.assertFalse(np.array_equal(sampled[0], sampled[-1]))
        np.testing.assert_allclose(np.diff(arc), np.diff(arc)[0])
        closingLength = np.linalg.norm(sampled[0] - sampled[-1])
        self.assertAlmostEqual(arc[-1] + closingLength, polyline_length(points, closed=True), places=10)
        self.assertAlmostEqual(closingLength, np.diff(arc)[0], places=10)
        self.assertGreater(len(sampled), len(points))

    def test_repeated_closed_endpoint_is_removed(self):
        repeated = analytic_circle(10, count=64, closed=True)
        first, arc = resample_polyline(repeated, step=0.7, closed=True)
        second, otherArc = resample_polyline(repeated[:-1], step=0.7, closed=True)
        np.testing.assert_allclose(first, second)
        np.testing.assert_allclose(arc, otherArc)
        self.assertFalse(np.array_equal(first[0], first[-1]))

    def test_duplicate_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            prepare_branch(np.array([[0.0, 0.0], [1.0, 1.0], [np.nan, 2.0]]))
        self.assertIsNone(prepare_branch(np.zeros((5, 2))))

    def test_gap_is_not_bridged_when_limit_set(self):
        path = np.array([[0.0, 0.0], [1.0, 0.0], [8.0, 0.0], [9.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "branch gap"):
            prepare_branch(path, max_gap=1.5)


class CurvatureTests(unittest.TestCase):
    def test_analytic_straight_line(self):
        line = np.column_stack([np.linspace(0, 30, 301), np.zeros(301)])
        prepared = prepare_branch(line, sigma=0.0, step=0.5)
        self.assertGreaterEqual(prepared["valid"].sum(), 50)
        np.testing.assert_allclose(prepared["kappa"][prepared["valid"]], 0.0, atol=1e-9)
        np.testing.assert_allclose(
            prepared["tangent"][prepared["valid"]],
            np.tile([1.0, 0.0], (prepared["valid"].sum(), 1)),
            atol=1e-9,
        )
        metrics = curvature_metrics(prepared)
        self.assertEqual(metrics["sign_changes"], 0)
        self.assertLess(metrics["kappa_rms"], 1e-9)

    def test_analytic_circle_and_frenet_frame(self):
        radius = 22.0
        prepared = prepare_branch(analytic_circle(radius, 721, closed=True), sigma=0.0, step=0.5)
        self.assertTrue(prepared["closed"])
        self.assertTrue(prepared["valid"].all())
        np.testing.assert_allclose(np.abs(prepared["kappa"]), 1.0 / radius, atol=5e-4)
        np.testing.assert_allclose(np.linalg.norm(prepared["tangent"], axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(prepared["normal"], axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(
            np.sum(prepared["tangent"] * prepared["normal"], axis=1), 0.0, atol=1e-10,
        )
        bending = bending_metrics(prepared)
        self.assertEqual(bending["segment_count"], 1)
        self.assertAlmostEqual(bending["segments"][0]["total_absolute_curvature"], 2 * np.pi, delta=2e-4)
        self.assertAlmostEqual(bending["segments"][0]["bending_energy"], 4 * np.pi**2, delta=2e-3)
        self.assertGreater(bending["segments"][0]["jerk_energy"], 0.0)
        smoothed = bending_metrics(prepare_branch(
            analytic_circle(radius, 721, closed=True), sigma=1.5, step=0.5,
        ))["segments"][0]["jerk_energy"]
        self.assertLess(smoothed, bending["segments"][0]["jerk_energy"])

    def test_reverse_and_uniform_scaling(self):
        angles = np.linspace(0.15 * np.pi, 0.85 * np.pi, 301)
        path = np.column_stack([30 * np.cos(angles), 30 * np.sin(angles)])
        forward = prepare_branch(path, sigma=0.0, step=0.5)
        reverse = prepare_branch(path[::-1], sigma=0.0, step=0.5)
        np.testing.assert_allclose(
            np.abs(forward["kappa"]), np.abs(reverse["kappa"])[::-1], atol=1e-8,
        )
        large = prepare_branch(path * 3.0, sigma=0.0, step=1.5)
        self.assertAlmostEqual(
            np.median(np.abs(large["kappa"])), np.median(np.abs(forward["kappa"])) / 3.0, places=6,
        )
        self.assertAlmostEqual(
            curvature_metrics(forward)["kappa_length_rms"],
            curvature_metrics(large)["kappa_length_rms"], places=5,
        )

    def test_s_curve_has_one_sign_change(self):
        x = np.linspace(-3 * np.pi, 3 * np.pi, 721)
        path = np.column_stack([x, 30 * np.sin(x / 10.0)])
        prepared = prepare_branch(path, sigma=0.0, step=0.5)
        metrics = curvature_metrics(prepared, deadband=1e-5, min_peak_separation=1.0)
        self.assertEqual(metrics["sign_changes"], 1)
        orientation = orientation_metrics(prepared)
        self.assertIsNotNone(orientation["dominant_direction"])
        self.assertAlmostEqual(orientation["histogram"].sum(), 1.0, places=12)
        self.assertGreater(orientation["direction_entropy"], 0.0)

    def test_deadband_suppresses_small_sign_changes(self):
        x = np.linspace(0, 20, 100)
        path = np.column_stack([x, 1e-5 * np.sin(x)])
        prepared = prepare_branch(path, sigma=0.0, step=0.5)
        self.assertGreater(curvature_metrics(prepared)["sign_changes"], 0)
        self.assertEqual(curvature_metrics(prepared, deadband=1e-3)["sign_changes"], 0)

    def test_undirected_orientation_cancels_axis_components(self):
        path = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0]])
        prepared = prepare_branch(path, sigma=0.0, step=1.0)
        result = orientation_metrics(prepared, min_resultant=0.5)
        self.assertLess(result["resultant_2"], 0.2)
        self.assertGreater(result["resultant_4"], 0.8)
        self.assertIsNone(result["dominant_direction"])
        self.assertAlmostEqual(result["histogram"].sum(), 1.0, places=12)


class SegmentTests(unittest.TestCase):
    def test_invalid_gap_splits_integrals(self):
        path = np.column_stack([np.linspace(0, 300, 3001), np.zeros(3001)])
        prepared = prepare_branch(path, sigma=0.0, step=0.5)
        prepared["valid"][100:150] = False
        self.assertEqual(len(valid_runs(prepared["valid"])), 2)
        bending = bending_metrics(prepared)
        self.assertEqual(bending["segment_count"], 2)
        self.assertEqual(bending["segments"][0]["end_index"], 99)
        self.assertEqual(bending["segments"][1]["start_index"], 150)
        self.assertLess(bending["total_absolute_curvature"], 1e-9)

    def test_invalid_only_returns_no_metrics(self):
        path = np.column_stack([np.linspace(0, 20, 100), np.zeros(100)])
        prepared = prepare_branch(path, sigma=0.0)
        prepared["valid"][:] = False
        metrics = curvature_metrics(prepared)
        self.assertIsNone(metrics["kappa_rms"])
        self.assertEqual(metrics["sign_changes"], 0)
        orientation = orientation_metrics(prepared)
        self.assertIsNone(orientation["direction_entropy"])

    def test_sign_change_does_not_cross_invalid_gap(self):
        x = np.linspace(-3 * np.pi, 3 * np.pi, 721)
        path = np.column_stack([x, 30 * np.sin(x / 10.0)])
        prepared = prepare_branch(path, sigma=0.0, step=0.5)
        middle = int(np.argmin(np.abs(prepared["s"] - prepared["s"][-1] / 2.0)))
        prepared["valid"][middle - 5:middle + 6] = False
        self.assertGreaterEqual(len(valid_runs(prepared["valid"])), 2)
        self.assertEqual(curvature_metrics(prepared, deadband=1e-5)["sign_changes"], 0)

    def test_open_straight_chord_ratio_and_closed_missing(self):
        path = np.column_stack([np.linspace(0, 30, 301), np.zeros(301)])
        prepared = prepare_branch(path, sigma=0.0, step=0.5)
        self.assertAlmostEqual(bending_metrics(prepared)["segments"][0]["chord_ratio"], 1.0, places=6)
        closed = prepare_branch(analytic_circle(12, 361, closed=True), sigma=0.0)
        self.assertIsNone(bending_metrics(closed)["segments"][0]["chord_ratio"])


class WidthTests(unittest.TestCase):
    def test_constant_strip_width(self):
        mask = np.zeros((41, 121), dtype=bool)
        mask[18:23, 5:116] = True
        path = np.column_stack([np.arange(5, 116), np.full(111, 20)])
        mathPath = path.astype(float).copy()
        mathPath[:, 1] *= -1.0
        prepared = attach_width(
            {
                "points": mathPath,
                "source_points": path,
                "closed": False,
                "valid": np.ones(len(path), dtype=bool),
            },
            mask,
        )
        metrics = width_metrics(prepared, mask)
        self.assertGreater(metrics["width_median"], 0.0)
        self.assertLess(metrics["width_relative_mad"], 1e-12)
        self.assertIsNone(metrics["curvature_width_spearman"])

    def test_model_and_shape_validation(self):
        mask = np.zeros((12, 12), dtype=bool)
        mask[5:7, 2:10] = True
        model = distance_width(mask)
        self.assertEqual(model["width"].shape, mask.shape)
        self.assertTrue((model["width"] >= 0).all())
        self.assertTrue(np.any(model["width"][model["skeleton"]] > 0))
        with self.assertRaises(ValueError):
            distance_width(mask, junction_mask=np.zeros((3, 3), dtype=bool))

    def test_relative_sigma_changes_smoothing_scale(self):
        mask = np.zeros((45, 45), dtype=bool)
        yy, xx = np.indices(mask.shape)
        mask[np.abs(np.hypot(xx - 22, yy - 22) - 18) < 1.6] = True
        skeleton = ndimage.binary_erosion(mask, iterations=1)
        path = analytic_circle(18, 361, closed=True) + 22.0
        absolute = prepare_branch(path, mask=mask, junction_mask=~mask, sigma=0.0)
        relative = prepare_branch(
            path, mask=mask, junction_mask=~mask, sigma=1.5, relative_sigma=True,
        )
        self.assertEqual(absolute["sigma_samples"], 0.0)
        self.assertGreater(relative["sigma_samples"], 1.5)
        self.assertIn("width", relative)


class RasterAndCalibrationTests(unittest.TestCase):
    def test_raster_circle_has_looser_curvature_tolerance(self):
        size = 65
        yIndices, xIndices = np.indices((size, size))
        mask = np.abs(np.hypot(xIndices - 32, yIndices - 32) - 22) < 1.6
        from src.skeleton import trace
        _, paths, _, _ = trace(mask)
        prepared = [prepare_branch(path, sigma=1.5) for path in paths]
        prepared = [item for item in prepared if item is not None and item["valid"].any()]
        self.assertTrue(prepared)
        medianCurvature = np.median(np.abs(np.concatenate([
            item["kappa"][item["valid"]] for item in prepared
        ])))
        self.assertAlmostEqual(medianCurvature, 1.0 / 22.0, delta=0.08)

    def test_width_bias_covers_odd_even_and_angles(self):
        result = estimate_width_bias(widths=(1, 2, 5), angles=(0.0, np.pi / 4, np.pi / 2))
        self.assertEqual(len(result["rows"]), 9)
        self.assertEqual({row["true_width"] for row in result["rows"]}, {1, 2, 5})
        self.assertGreaterEqual(result["median_absolute_bias"], 0.0)
        self.assertTrue(all(row["sample_count"] > 0 for row in result["rows"]))


class NoiseFloorTests(unittest.TestCase):
    def test_straight_raster_deadband_is_reported(self):
        result = estimate_noise_floor(lengths=(16, 24, 32))
        self.assertGreater(result["sample_count"], 0)
        self.assertGreaterEqual(result["deadband"], result["p95"])
        self.assertGreater(result["deadband"], 0.0)
        self.assertEqual(result["path_count"], 21)
        self.assertEqual(result["definition"], "max(p95, median+3*MAD) of |kappa| on synthetic raster lines")


if __name__ == "__main__":
    unittest.main()
