import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from src.profile_common import read, read_table, table, write_json
from src.profile_curve_families import (
    align_curve, bootstrap_stability, curvature_sequence, dtw_curvature,
    fit_curve_bezier, normalize_curve, procrustes_rotation, resample_arc,
    stratified_selection, _non_euclidean_dtw, _normal_bands,
    _control_statistics, _choose_representatives, run,
)


def curved_line(amplitude=.3, count=70, closed=False):
    if closed:
        angle = np.arange(count) * 2 * np.pi / count
        return np.column_stack([np.cos(angle), amplitude * np.sin(angle)])
    x = np.linspace(-1, 1, count)
    return np.column_stack([x, amplitude * np.sin(2 * np.pi * x) + .2 * x])


class CurveAlignmentTests(unittest.TestCase):
    def test_open_resampling_retains_endpoints_and_closed_has_no_duplicate(self):
        points = curved_line()
        sampled = resample_arc(points)
        self.assertEqual(sampled.shape, (64, 2))
        np.testing.assert_allclose(sampled[0], points[0])
        np.testing.assert_allclose(sampled[-1], points[-1])
        ring = resample_arc(curved_line(closed=True), closed=True)
        self.assertFalse(np.array_equal(ring[0], ring[-1]))

    def test_normalize_preserves_direction_and_aspect(self):
        points = curved_line()
        normalized, center, scale = normalize_curve(points)
        self.assertAlmostEqual(np.mean(normalized), 0.0)
        self.assertAlmostEqual(np.mean(np.sum(normalized ** 2, axis=1)), 1.0)
        np.testing.assert_allclose(normalized * scale + center, points)

    def test_procrustes_recovers_rotation_without_reflection(self):
        points = curved_line()
        angle = .73
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        target = points @ rotation.T
        aligned, transform = align_curve(points, target, rotate=True)
        self.assertAlmostEqual(transform["determinant"], 1.0)
        self.assertAlmostEqual(transform["rotation_deg"], np.degrees(angle), places=5)
        self.assertLess(transform["rmse"], 1e-8)
        self.assertFalse(transform["reversed"])
        np.testing.assert_allclose(aligned, normalize_curve(resample_arc(target))[0], atol=1e-8)

    def test_reverse_is_an_alignment_not_an_inferred_stroke_order(self):
        points = curved_line()
        aligned, transform = align_curve(points, points[::-1])
        self.assertTrue(transform["reversed"])
        self.assertLess(transform["rmse"], 1e-8)
        self.assertGreater(transform["forward_error"], transform["reverse_error"])

    def test_closed_ring_uses_cyclic_shift(self):
        points = curved_line(closed=True)
        shifted = np.roll(points, 19, axis=0)
        aligned, transform = align_curve(points, shifted, closed=True)
        # Different original grids make a fractional shift an interpolation problem;
        # retain a small, explicitly raster-limited tolerance rather than exact recovery.
        self.assertLess(transform["rmse"], 5e-3)
        self.assertIsNotNone(transform["cyclic_shift"])
        self.assertIsNone(transform["reverse_error"])
        self.assertAlmostEqual(transform["determinant"], 1.0)

    def test_closed_ring_integer_shift_is_exact(self):
        points = resample_arc(curved_line(closed=True))
        aligned, transform = align_curve(np.roll(points, 17, axis=0), points, closed=True)
        self.assertLess(transform["rmse"], 1e-8)

    def test_bezier_line_has_zero_error(self):
        points = np.column_stack([np.linspace(-1, 1, 64), np.linspace(-1, 1, 64)])
        fit, segments = fit_curve_bezier(points)
        self.assertEqual(fit["segments"], 1)
        self.assertLess(fit["rmse"], 1e-12)
        self.assertEqual(len(segments), 1)

    def test_dtw_reverse_negates_curvature(self):
        points = curved_line()
        kappa = curvature_sequence(resample_arc(points))
        result = dtw_curvature(kappa, -kappa[::-1])
        self.assertTrue(result["reversed"])
        self.assertLess(result["distance"], 1e-8)
        self.assertGreater(result["forward_distance"], result["distance"])
        self.assertEqual(result["path"][0].tolist(), [0, 0])
        self.assertEqual(result["path"][-1].tolist(), [63, 63])

    def test_stratified_selection_is_deterministic(self):
        rows = []
        for index in range(120):
            page = f"MESO_{index % 3 + 1:03d}"
            rows.append({"sample_id": f"S{index:03d}", "branch_id": index,
                         "page_id": page, "character_label": str(index % 7),
                         "stratum": f"{page}|{index % 7}|{index % 2}"})
        first = stratified_selection(rows, 31, 59)
        second = stratified_selection(rows, 31, 59)
        self.assertEqual([row["sample_id"] for row in first], [row["sample_id"] for row in second])
        self.assertEqual(len(first), 31)
        self.assertEqual(len({row["page_id"] for row in first}), 3)

    def test_stratified_limit_does_not_drop_late_pages(self):
        rows = []
        for page in range(20):
            for label in range(10):
                for repeat in range(3):
                    rows.append({"sample_id": f"S{page}_{label}_{repeat}", "branch_id": 0,
                                 "page_id": f"P{page:02d}", "character_label": str(label),
                                 "stratum": f"P{page:02d}|{label}"})
        chosen = stratified_selection(rows, 100, 59)
        counts = Counter(row["page_id"] for row in chosen)
        self.assertEqual(len(chosen), 100)
        self.assertEqual(set(counts), {f"P{page:02d}" for page in range(20)})
        self.assertTrue(all(value == 5 for value in counts.values()))

    def test_control_statistics_keeps_empty_cluster_shapes(self):
        features = np.array([[0., 1.], [2., 3.]])
        controls = np.zeros((2, 4, 2))
        arrays = _control_statistics(features, np.array([0, 0]), controls, 2)
        self.assertEqual(arrays["cluster1_mean"].shape, (2,))
        self.assertEqual(arrays["cluster1_covariance"].shape, (2, 2))
        self.assertEqual(arrays["cluster1_control_mean"].shape, (4, 2))
        self.assertEqual(arrays["cluster1_control_covariance"].shape, (8, 8))
        self.assertTrue(np.isnan(arrays["cluster1_control_covariance"]).all())

    def test_normal_band_collapses_for_constant_curve(self):
        points = resample_arc(curved_line())
        lower, upper, normal = _normal_bands(points, np.array([points, points]))
        np.testing.assert_allclose(lower, points)
        np.testing.assert_allclose(upper, points)
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.0)

    def test_control_covariance_and_representative_foreign_keys(self):
        features = np.array([[0., 0.], [0., 1.], [3., 0.]])
        labels = np.array([0, 0, 1])
        controls = np.zeros((3, 4, 2))
        arrays = _control_statistics(features, labels, controls, 2)
        self.assertEqual(arrays["cluster0_covariance"].shape, (2, 2))
        self.assertEqual(arrays["cluster1_control_covariance"].shape, (8, 8))
        rows = [{"curve_id": "S_0", "sample_id": "S", "branch_id": "0", "page_id": "P",
                 "character_label": "x", "start_x": 0, "start_y": 0, "end_x": 1, "end_y": 1}
                for _ in range(3)]
        representatives = _choose_representatives(features, labels, rows, 2)
        self.assertEqual(len(representatives), 4)
        self.assertTrue(all(row["curve_id"] == "S_0" for row in representatives))

    def test_page_bootstrap_is_reproducible(self):
        features = np.arange(36, dtype=float).reshape(18, 2)
        pages = np.array([f"P{index % 3}" for index in range(18)])
        labels = np.arange(18) % 3
        first = bootstrap_stability(features, pages, labels, [2, 3], 59, 4)
        second = bootstrap_stability(features, pages, labels, [2, 3], 59, 4)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)

    def test_non_euclidean_dtw_returns_paths_and_medoids(self):
        rows = [{"curve_id": f"C{index}"} for index in range(6)]
        aligned = {f"C{index}": resample_arc(curved_line(.1 + index * .1))
                   for index in range(6)}
        pairs, paths, summaries, assignments = _non_euclidean_dtw(rows, aligned)
        self.assertEqual(len(pairs), 15)
        self.assertEqual(len(paths), 15)
        self.assertTrue(any(row["method"] == "dtw_medoid" for row in summaries))
        self.assertTrue(all(row["curve_id"] in aligned for row in assignments))


class CurveFamilyRunTests(unittest.TestCase):
    def test_synthetic_end_to_end_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("inputs", "exp05_topology/tables", "exp05_topology/arrays",
                         "exp06_curvature/tables", "exp06_curvature/arrays",
                         "exp08_bending/tables"):
                (root / name).mkdir(parents=True)
            write_json(root / "config.json", {"seed": 59, "statistics": {"curve_stratified_limit": 500}})
            write_json(root / "progress.json", {"last_passed": "EXP08", "failed": [], "completed": []})
            metadata, branches, energy, array_index = [], [], [], []
            for index in range(12):
                sid = f"MESO_{index % 3 + 1:03d}_S{index:02d}"
                page = sid[:8]
                metadata.append({"sample_id": sid, "page_id": page, "label": f"L{index % 4}",
                                 "character_type": "han", "split": "train",
                                 "bounding_box": json.dumps([10, 20, 100, 120])})
                branches.append({"sample_id": sid, "page_id": page, "character_label": f"L{index % 4}",
                                 "character_type": "han", "split": "train", "branch_id": 0,
                                 "closed": False, "length_px": 50, "start_x": 0, "start_y": 0,
                                 "end_x": 1, "end_y": 1, "prunable": False, "pruned": False})
                energy.append({"sample_id": sid, "branch_id": 0, "total_absolute_curvature": .2 + index * .03})
                array_index.append({"sample_id": sid, "branch_ids": "[0]",
                                    "array_path": f"exp06_curvature/arrays/{sid}.npz"})
                points = curved_line(.1 + .03 * index)
                source = points.copy()
                source[:, 1] *= -1
                math_points = points.copy()
                math_points[:, 1] *= -1
                np.savez_compressed(root / f"exp06_curvature/arrays/{sid}.npz",
                                    branch0_points=math_points, branch0_valid=np.ones(len(points), bool),
                                    branch0_closed=False, branch0_step=1., branch0_raw_length=50.,
                                    branch0_source_points=source)
                np.savez_compressed(root / f"exp05_topology/arrays/{sid}.npz",
                                    junction_mask=np.zeros((100, 100), bool))
            (root / f"exp05_topology/arrays/{metadata[0]['sample_id']}.npz").unlink()
            metadata.append({"sample_id": "MESO_003_NO_BRANCH", "page_id": "MESO_003",
                             "label": "isolated", "character_type": "han", "split": "train",
                             "bounding_box": json.dumps([10, 20, 100, 120])})
            table(root / "inputs/train_ids.csv", metadata)
            table(root / "exp05_topology/tables/branches.csv", branches)
            table(root / "exp08_bending/tables/branch_energy.csv", energy)
            table(root / "exp06_curvature/tables/array_index.csv", array_index)
            for name in ("exp05_topology", "exp06_curvature", "exp08_bending"):
                write_json(root / name / "done.json", {"status": "passed"})
            run(root)
            self.assertTrue((root / "exp10_curves/done.json").is_file())
            checks = read(root / "exp10_curves/checks.json")
            self.assertEqual(checks["selected_branches"], 12)
            self.assertEqual(checks["open_branches"], 12)
            self.assertEqual(checks["closed_branches"], 0)
            selection = read_table(root / "exp10_curves/tables/selection.csv")
            self.assertEqual(len(selection), 12)
            self.assertTrue(all(row["sample_id"] in {item["sample_id"] for item in metadata}
                                for row in selection))
            clusters = read_table(root / "exp10_curves/tables/clusters.csv")
            self.assertTrue(all(row["curve_id"] in {item["sample_id"] + "_0" for item in metadata}
                                for row in clusters))
            with np.load(root / "exp10_curves/arrays/aligned.npz") as aligned:
                self.assertEqual(aligned["fixed_points"].shape, (12, 64, 2))
                self.assertEqual(aligned["procrustes_points"].shape, (12, 64, 2))
                self.assertEqual(len(aligned["source_page_offsets"]), 13)
                self.assertEqual(int(aligned["source_page_offsets"][-1]),
                                 len(aligned["source_page_points"]))
            with np.load(root / "exp10_curves/arrays/dtw_paths.npz") as paths:
                self.assertEqual(len(paths.files), 66)
            membership = read_table(root / "exp10_curves/tables/control_covariance_membership.csv")
            self.assertEqual(len(membership), 12)
            self.assertTrue(all(row["included"] == str(int(row["segment_count"]) == 1)
                                for row in membership))
            exceptions = read_table(root / "exp10_curves/tables/exceptions.csv")
            self.assertIn("no_exp05_branch", {row["kind"] for row in exceptions})
            self.assertIn("missing_topology_array", {row["kind"] for row in exceptions})
            self.assertIn("multisegment_control_covariance_excluded",
                          {row["kind"] for row in exceptions})
            for name in ("families", "bands", "counterexamples"):
                self.assertTrue((root / f"exp10_curves/figures/{name}.png").is_file())
                self.assertTrue((root / f"exp10_curves/figures/{name}.json").is_file())


if __name__ == "__main__":
    unittest.main()
