import math
import unittest

import cv2
import numpy as np

from src.profile_contour import (
    RingDescription,
    aggregate_sample_spectra,
    analyze_ring,
    compare_decay_fits,
    compare_raster,
    count_self_intersections,
    fit_decay,
    raster_iou,
    rasterize_hierarchy,
    reconstruction_errors,
    reconstruct_ring,
    resample_closed,
    spectrum_features,
)


def circle_points(radius, count=256, center=(0, 0)):
    angles = np.arange(count) * 2 * math.pi / count
    return np.column_stack((center[0] + radius * np.cos(angles),
                            center[1] + radius * np.sin(angles)))


def ellipse_points(count=512):
    angles = np.arange(count) * 2 * math.pi / count
    return np.column_stack((4 * np.cos(angles), 2 * np.sin(angles)))


def synthetic_ring(energies):
    sample_count = len(energies) * 2
    coefficients = np.zeros(sample_count, dtype=complex)
    coefficients[0] = 1
    for index, energy in enumerate(energies, start=1):
        coefficient = math.sqrt(energy if index * 2 == sample_count else energy / 2)
        coefficients[index] = coefficients[-index] = coefficient
    return RingDescription(np.zeros((sample_count, 2)), 0j, 1.0,
                           coefficients, 1.0, sample_count)


class ClosedResamplingTests(unittest.TestCase):
    def test_circle_full_frequency_recovery(self):
        points = circle_points(7)
        ring = analyze_ring(points, sample_count=128)
        np.testing.assert_allclose(ring.energy.sum(), 1, atol=1e-12)
        self.assertAlmostEqual(ring.paired_energy[0], 1, places=12)
        np.testing.assert_allclose(reconstruct_ring(ring, 1), ring.points, atol=1e-10)
        np.testing.assert_allclose(reconstruct_ring(ring, 64), ring.points, atol=1e-12)
        errors = reconstruction_errors(ring, (0, 1, 64))
        self.assertEqual([row["order"] for row in errors], [0, 1, 64])
        self.assertLess(errors[1]["relative_rmse"], 1e-10)
        self.assertLess(errors[-1]["relative_rmse"], 1e-10)
        for row in errors:
            self.assertLess(row["projection_identity_error"], 1e-12)

    def test_closing_point_not_duplicated(self):
        points = circle_points(5, 64)
        resampled, perimeter, source_count = resample_closed(
            np.vstack((points, points[0])), 128)
        self.assertEqual(resampled.shape, (128, 2))
        self.assertEqual(source_count, 64)
        self.assertFalse(np.array_equal(resampled[0], resampled[-1]))
        self.assertAlmostEqual(perimeter, np.linalg.norm(np.diff(
            np.vstack((points, points[0])), axis=0), axis=1).sum())

    def test_projection_errors_are_monotonic_across_sampling_densities(self):
        points = ellipse_points(1024)
        for sample_count in (128, 256, 512):
            ring = analyze_ring(points, sample_count)
            errors = reconstruction_errors(ring, (1, 2, 4, 8, 16, 32))
            rmse_values = np.array([row["relative_rmse"] for row in errors])
            self.assertTrue(np.all(np.diff(rmse_values) <= 1e-12))
            self.assertTrue(all(row["projection_identity_error"] < 1e-12
                                for row in errors))

    def test_translation_and_uniform_scaling_invariance(self):
        points = ellipse_points()
        original = analyze_ring(points, 64)
        transformed = analyze_ring(points * 2.5 + np.array([13, -9]), 64)
        self.assertAlmostEqual(transformed.scale / original.scale, 2.5, places=12)
        np.testing.assert_allclose(transformed.center,
                                   original.center * 2.5 + 13 - 9j, atol=1e-10)
        np.testing.assert_allclose(transformed.coefficients, original.coefficients, atol=1e-10)
        np.testing.assert_allclose(transformed.paired_energy,
                                   original.paired_energy, atol=1e-12)

    def test_cycle_shift_and_reversal_preserve_paired_energy(self):
        points = circle_points(5, 128)
        original = analyze_ring(points, 128)
        shifted = analyze_ring(np.roll(points, 37, axis=0), 128)
        reversed_points = np.roll(points[::-1], 1, axis=0)
        reversed_ring = analyze_ring(reversed_points, 128)
        np.testing.assert_allclose(shifted.paired_energy, original.paired_energy, atol=1e-12)
        np.testing.assert_allclose(reversed_ring.paired_energy, original.paired_energy, atol=1e-10)
        self.assertFalse(np.allclose(shifted.coefficients, original.coefficients))
        np.testing.assert_allclose(reversed_ring.coefficients[1:],
                                   original.coefficients[-1:0:-1], atol=1e-10)

    def test_degenerate_inputs_raise(self):
        with self.assertRaisesRegex(ValueError, "point contour"):
            analyze_ring(np.ones((8, 2)), 16)
        with self.assertRaisesRegex(ValueError, "even"):
            resample_closed(circle_points(3), 127)
        with self.assertRaisesRegex(ValueError, "finite"):
            resample_closed(np.array([[0, 0], [np.nan, 1]]), 16)


class SpectrumTests(unittest.TestCase):
    def test_nyquist_counts_once(self):
        points = np.column_stack(((-1) ** np.arange(64), np.zeros(64)))
        ring = analyze_ring(points, 64)
        paired = ring.paired_energy
        self.assertAlmostEqual(paired.sum(), 1, places=12)
        self.assertAlmostEqual(paired[-1], 1, places=12)
        np.testing.assert_allclose(paired[:-1], 0, atol=1e-12)

    def test_bands_entropy_and_cumulative_orders(self):
        ring = synthetic_ring(np.array([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125]))
        features = spectrum_features(ring)
        self.assertAlmostEqual(features["energy_total"], 1, places=12)
        self.assertAlmostEqual(features["low_1_4"], 0.9375, places=12)
        self.assertAlmostEqual(features["order_at_90"], 4)
        self.assertEqual(features["order_at_95"], 5)
        self.assertEqual(features["order_at_99"], 6)
        self.assertTrue(0 < features["spectral_entropy"] < 1)

    def test_aggregation_uses_declared_weights(self):
        first = synthetic_ring(np.array([0.8, 0.2]))
        second = synthetic_ring(np.array([0.2, 0.8]))
        first.perimeter = 3
        second.perimeter = 1
        largest = aggregate_sample_spectra([first, second], "largest_outer")
        weighted = aggregate_sample_spectra([first, second], "outer_perimeter")
        np.testing.assert_allclose(largest["paired_energy"], first.paired_energy)
        np.testing.assert_allclose(weighted["paired_energy"],
                                   0.75 * first.paired_energy + 0.25 * second.paired_energy)
        self.assertEqual(largest["largest_outer_perimeter_share"], 0.75)
        hole = synthetic_ring(np.array([1.0]))
        hole.depth = 1
        holes = aggregate_sample_spectra([first, hole], "holes")
        np.testing.assert_allclose(holes["paired_energy"], hole.paired_energy)


class DecayTests(unittest.TestCase):
    def test_exact_power_law_and_confidence_interval(self):
        orders = np.arange(1, 33)
        ring = synthetic_ring(orders.astype(float) ** -2)
        fit = fit_decay(ring, min_points=8)
        self.assertTrue(fit["power_law_supported"])
        self.assertEqual((fit["order_start"], fit["order_stop"]), (1, 32))
        self.assertAlmostEqual(fit["power"]["slope"], -2, places=10)
        self.assertLess(abs(fit["power"]["slope_ci95"][1] + 2), 1e-8)
        self.assertLess(fit["delta_aic_power_minus_exponential"], 0)

    def test_exponential_is_not_called_power_law(self):
        orders = np.arange(1, 33)
        fit = fit_decay(synthetic_ring(np.exp(-0.2 * orders)), min_points=8)
        self.assertFalse(fit["power_law_supported"])
        self.assertGreater(fit["delta_aic_power_minus_exponential"], 0)
        self.assertGreater(fit["exponential"]["r_squared"], 0.999)

    def test_zero_energy_is_skipped_and_no_interval_means_no_power_law(self):
        energies = np.arange(1, 17, dtype=float) ** -1.5
        energies[-8:] = 0
        fit = fit_decay(synthetic_ring(energies), min_points=6)
        self.assertEqual(fit["order_stop"], 8)
        self.assertTrue(np.isfinite(fit["power"]["slope_ci95"]).all())
        no_data = fit_decay(synthetic_ring(np.zeros(16)), min_points=6)
        self.assertEqual(no_data["status"], "insufficient_nonzero_orders")
        self.assertFalse(no_data["power_law_supported"])

    def test_sampling_density_comparison_is_explicit(self):
        points = ellipse_points(1024)
        first = fit_decay(analyze_ring(points, 128), min_points=8)
        second = fit_decay(analyze_ring(points, 256), min_points=8)
        comparison = compare_decay_fits(first, second)
        self.assertTrue(comparison["comparable"])
        self.assertGreaterEqual(comparison["exponent_difference"], 0)
        self.assertIsInstance(comparison["slope_intervals_overlap"], bool)


class RasterDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.shape = (80, 80)
        self.outer = analyze_ring(circle_points(28, 256, (40, 40)), 128, depth=0)
        self.hole = analyze_ring(circle_points(12, 256, (40, 40)), 128, depth=1, parent=0)
        self.mask = rasterize_hierarchy(self.shape, [self.outer, self.hole])

    def test_hierarchical_raster_and_full_recovery(self):
        self.assertTrue(self.mask[15, 40])
        self.assertFalse(self.mask[40, 40])
        result = compare_raster(self.mask, [self.outer, self.hole], 64)
        self.assertEqual(result["iou"], 1)
        self.assertEqual(result["reference_holes"], 1)
        self.assertEqual(result["holes_disappeared"], 0)

    def test_missing_hole_and_components_are_reported(self):
        result = compare_raster(self.mask, [self.outer], 1)
        self.assertEqual(result["holes_disappeared"], 1)
        self.assertEqual(result["components_reference"], 1)
        self.assertEqual(result["components_reconstructed"], 1)
        self.assertGreater(result["reconstructed_only"], 0)

    def test_two_discrete_outer_rings(self):
        second = analyze_ring(circle_points(7, 128, (70, 10)), 64)
        second_mask = rasterize_hierarchy(self.shape, [self.outer, second])
        result = compare_raster(second_mask, [self.outer, second], 64)
        self.assertEqual(result["components_reference"], 2)
        self.assertEqual(result["components_reconstructed"], 2)
        self.assertEqual(result["iou"], 1)

    def test_self_intersection_is_detected(self):
        bow_tie = np.array([[0, 0], [2, 2], [2, 0], [0, 2]], dtype=float)
        self.assertGreater(count_self_intersections(bow_tie), 0)
        self.assertEqual(count_self_intersections(circle_points(4, 32)), 0)

    def test_empty_masks_and_iou(self):
        empty = np.zeros((4, 5), bool)
        self.assertEqual(raster_iou(empty, empty)["iou"], 1)
        one = empty.copy()
        one[1, 1] = True
        two = empty.copy()
        two[2, 2] = True
        self.assertEqual(raster_iou(one, two)["iou"], 0)
        with self.assertRaises(ValueError):
            raster_iou(empty, np.zeros((2, 2), bool))


if __name__ == "__main__":
    unittest.main()
