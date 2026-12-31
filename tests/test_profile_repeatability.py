import tempfile
import unittest
import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import profile_repeatability as stats
from src.profile_common import read, read_table, table, write_json


def make_rows(pages=6, repeats=2, labels=("A", "B")):
    rows = []
    for page_index in range(pages):
        for label_index, label in enumerate(labels):
            for repeat in range(repeats):
                rows.append({
                    "sample_id": f"S{page_index}_{label}_{repeat}",
                    "page_id": f"P{page_index}", "label": label,
                    "character_type": "han", "split": "train",
                    "aspect": 1 + label_index + .1 * page_index + .01 * repeat,
                    "curvature_k": .2 * label_index + page_index + .02 * repeat,
                })
    return rows


class RepeatabilityTests(unittest.TestCase):
    def test_axial_degrees_and_conditional_angles(self):
        self.assertEqual(stats._feature_kind("orientation_vertical_conditional_direction"),"circular")
        self.assertEqual(stats._feature_kind("hole_area_fraction"),"continuous")
        self.assertAlmostEqual(stats._delta(-89,89,stats._phase_factor("vertical_slant_deg")),2)
        self.assertAlmostEqual(stats._delta(.1,np.pi-.1,stats._phase_factor("axis_rad")),.2)

    def test_bootstrap_page_votes(self):
        rows = make_rows(12,3)
        _, data = stats.bootstrap_intervals(rows,["aspect"],formal_runs=12)
        for w, rec in zip(data["aspect"]["multiplicities"],data["aspect"]["records"]):
            if sum(w>0)<5:
                self.assertTrue(np.isnan(rec).all())
                continue
            pm = [float(np.median([r["aspect"] for r in rows
                     if r["page_id"]==p and r["label"]=="A"]))
                  for p in sorted({r["page_id"] for r in rows})]
            self.assertAlmostEqual(rec[0],np.median(np.repeat(pm,w))+.5)

    def test_normalisation_does_not_impute_and_excludes_metadata(self):
        rows = make_rows(2, 1, ("A",))
        rows[0]["aspect"] = None
        normalised, features = stats.normalise_rows(rows)
        self.assertIsNone(normalised[0]["aspect"])
        self.assertIn("aspect", features)
        self.assertNotIn("label", features)

    def test_training_validation_rejects_holdout(self):
        rows = make_rows(1, 1, ("A",))
        rows[0]["page_id"] = "MESO_007"
        whitelist = [{**rows[0], "label": "A"}]
        with self.assertRaises(ValueError):
            stats.validate_training_rows(rows, whitelist)

    def test_training_validation_requires_exact_ids(self):
        rows = make_rows(1, 1, ("A",))
        with self.assertRaises(ValueError):
            stats.validate_training_rows(rows, [])

    def test_page_equal_centres_and_eligibility(self):
        rows = make_rows()
        centres = stats.fit_centers(rows, ["aspect"], min_pages=5, min_samples=10)
        centre = centres["labels"]["aspect"]["A"]
        expected = np.median([np.median([
            row["aspect"] for row in rows if row["label"] == "A" and row["page_id"] == page
        ]) for page in sorted({row["page_id"] for row in rows})])
        self.assertAlmostEqual(centre["center"], expected)
        self.assertEqual(centre["pages"], 6)
        self.assertEqual(centre["samples"], 12)

    def test_zero_scale_is_flagged(self):
        rows = make_rows()
        for row in rows:
            row["constant"] = 3.0
        centres = stats.fit_centers(rows, ["constant"], min_pages=5, min_samples=10)
        self.assertTrue(centres["labels"]["constant"]["A"]["scale_zero"])
        model = stats.fit_pca(rows, ["constant", "aspect"], min_pages=5, min_samples=5)
        self.assertEqual(len(model["zero_scale"]), len(model["kept"]))
        self.assertTrue((model["raw_z"][:, 0] == 0).all())

    def test_leave_page_out_uses_only_training_pages(self):
        rows = make_rows()
        folds, predictions = stats.leave_page_out(
            rows, ["aspect"], min_pages=5, min_samples=10)
        self.assertEqual(len(folds), 6)
        for fold in folds:
            self.assertEqual(fold["train_pages"], 5)
            self.assertTrue(all(row["held_page"] == fold["held_page"]
                                for row in predictions if row["held_page"] == fold["held_page"]))
        first = folds[0]
        recomputed = stats.fit_centers(
            [row for row in rows if row["page_id"] != first["held_page"]],
            ["aspect"], 5, 10)
        self.assertEqual(stats._dictionary_hash(recomputed), first["centers_sha256"])

    def test_circular_centres_use_angular_mean(self):
        rows = make_rows(6, 2, ("A",))
        for index, row in enumerate(rows):
            row["axis_rad"] = .02 if index % 2 else 2 * np.pi - .02
        centres = stats.fit_centers(rows, ["axis_rad"], 5, 10)
        self.assertLess(abs(centres["labels"]["axis_rad"]["A"]["center"]), 1e-10)
        predictions = stats.predict_by_centres(rows, ["axis_rad"], centres, "none")
        self.assertTrue(all(row["abs_error"] < .04 for row in predictions))

    def test_discrete_and_circular_summaries(self):
        self.assertEqual(stats.discrete_summary([1, 1, 2])["mode_agreement"], 2 / 3)
        summary = stats.circular_summary([0, 2 * np.pi - 1e-12])
        self.assertLess(abs(summary["circular_mean"]), 1e-5)
        self.assertAlmostEqual(summary["resultant_length"], 1)

    def test_common_trend_leave_label_out(self):
        rows = make_rows(1, 2, ("A", "B"))
        for row in rows:
            row["value"] = 0 if row["label"] == "A" else 10
        predictions = stats.leave_label_out(rows, ["value"])
        by_label = {row["label"]: row for row in predictions}
        self.assertAlmostEqual(by_label["A"]["type_center"], 10)
        self.assertAlmostEqual(by_label["B"]["type_center"], 0)

    def test_covariance_contains_cross_pairs(self):
        rows = make_rows(3, 2, ("A",))
        for row in rows:
            row["twice_aspect"] = 2 * row["aspect"]
        covariance = stats.covariance_tables(rows, ["aspect", "twice_aspect"])
        off_diagonal = [row for row in covariance
                        if row["feature_x"] == "aspect" and row["feature_y"] == "twice_aspect"]
        self.assertEqual(len(off_diagonal), 2)
        self.assertTrue(all(row["covariance"] > 0 for row in off_diagonal))

    def test_variance_decomposition_recovers_label_effect(self):
        rows = make_rows(6, 3, ("A", "B", "C"))
        for row in rows:
            row["value"] = {"A": 0, "B": 5, "C": 10}[row["label"]] + int(row["page_id"][1]) * .01
        result = stats.variance_component(rows, "value")
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["partial_r2_label"], .9)
        self.assertLess(result["ss_fraction_page"], .001)
        self.assertIn("not an ICC", result["estimand"])

    def test_benjamini_hochberg(self):
        adjusted = stats.benjamini_hochberg([.03, .01, .02])
        np.testing.assert_allclose(adjusted, [.03, .03, .03])

    def test_bootstrap_is_reproducible_and_preserves_multiplicities(self):
        rows = make_rows()
        first, estimates = stats.bootstrap_intervals(
            rows, ["aspect"], debug_runs=3, formal_runs=3)
        second, other = stats.bootstrap_intervals(
            rows, ["aspect"], debug_runs=3, formal_runs=3)
        self.assertEqual(first, second)
        self.assertEqual(estimates["aspect"]["multiplicities"].shape, (3, 6))
        np.testing.assert_array_equal(estimates["aspect"]["records"], other["aspect"]["records"])
        self.assertTrue((estimates["aspect"]["multiplicities"].sum(axis=1) == 6).all())

    def test_parallel_bootstrap_matches_serial_including_feature_index(self):
        rows = make_rows()
        features = ["aspect", "curvature_k"]
        serial_intervals, serial = stats.bootstrap_intervals(
            rows, features, debug_runs=3, formal_runs=3, workers=1)
        parallel_intervals, parallel = stats.bootstrap_intervals(
            rows, features, debug_runs=3, formal_runs=3, workers=2)
        self.assertEqual(serial_intervals, parallel_intervals)
        self.assertEqual(list(serial), list(parallel))
        for feature in features:
            np.testing.assert_array_equal(serial[feature]["records"],
                                          parallel[feature]["records"])
            np.testing.assert_array_equal(serial[feature]["multiplicities"],
                                          parallel[feature]["multiplicities"])
            self.assertEqual(serial[feature]["requested"], parallel[feature]["requested"])

    def test_parallel_pca_bootstrap_matches_serial(self):
        rows = make_rows()
        features = ["aspect", "curvature_k"]
        pages = sorted({row["page_id"] for row in rows})
        full = {group: stats.fit_group_model(rows, group, features)
                for group in ("global_shape", "local")}
        serial, serial_weights = stats.pca_bootstrap(
            rows, features, pages, full, 59, 3, 5.0, workers=1)
        parallel, parallel_weights = stats.pca_bootstrap(
            rows, features, pages, full, 59, 3, 5.0, workers=2)
        self.assertEqual(serial, parallel)
        self.assertEqual(list(serial_weights), list(parallel_weights))
        for key in serial_weights:
            np.testing.assert_array_equal(serial_weights[key], parallel_weights[key])

    def test_pca_zero_scale_and_transform(self):
        rows = make_rows()
        model = stats.fit_pca(rows, ["aspect", "curvature_k"], min_pages=5, min_samples=10)
        kept, raw, scores = stats.transform_pca(model, rows)
        self.assertEqual(len(kept), len(rows))
        np.testing.assert_allclose(scores, model["scores"])

    def test_combined_pca_effective_loadings_reconstruct_scores(self):
        rows = make_rows()
        model = stats.fit_group_model(rows, "combined", ["aspect", "curvature_k"])
        z = np.column_stack([block["raw_z"] for block in model["blocks"]])
        reconstructed = z @ model["effective_components"].T - model["mean"] @ model["components"].T
        np.testing.assert_allclose(reconstructed, model["scores"], atol=1e-9)
        self.assertEqual(model["effective_components"].shape,
                         (model["components"].shape[0], len(model["features"])))

    def test_block_pca_realigns_when_common_cases_remove_label_support(self):
        rows = make_rows(pages=7, repeats=3, labels=("A", "B"))
        for row in rows:
            row["occupancy"] = 1.0 + .01 * int(row["page_id"][1:])
            if row["label"] == "A":
                if row["page_id"] in ("P5", "P6"):
                    row["aspect"] = None
                if row["page_id"] in ("P3", "P4"):
                    row["occupancy"] = None
        # Each feature initially covers at least five pages for A.  Their
        # common complete cases retain only P1, P2 and P7, so both blocks must
        # exclude A before constructing the fused matrices.
        model = stats.fit_group_model(
            rows, "combined", ["aspect", "occupancy", "curvature_k"])
        expected_ids = [row["sample_id"] for row in model["kept"]]
        self.assertEqual(len(expected_ids), 21)
        self.assertEqual({row["label"] for row in model["kept"]}, {"B"})
        self.assertEqual(model["raw_z"].shape, (21, 3))
        for block in model["blocks"]:
            self.assertEqual([row["sample_id"] for row in block["kept"]], expected_ids)
        with tempfile.TemporaryDirectory() as folder:
            stats._save_pca_model(Path(folder) / "model", model)

    def test_save_pca_model_rejects_clipping_row_mismatch(self):
        model = stats.fit_group_model(
            make_rows(), "combined", ["aspect", "curvature_k"])
        model["raw_z"] = model["raw_z"][:-1]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "clipping matrix shape"):
                stats._save_pca_model(Path(folder) / "model", model)

    def test_direct_pca_sign_alignment_keeps_loadings_and_scores_together(self):
        rows = make_rows()
        model = stats.fit_group_model(rows, "global_shape", ["aspect", "curvature_k"])
        reference = copy.deepcopy(model)
        reference["components"] = -reference["components"]
        with tempfile.TemporaryDirectory() as folder:
            stats._save_pca_model(Path(folder) / "model", model, reference)
        np.testing.assert_allclose(model["components"], reference["components"])
        np.testing.assert_allclose(model["effective_components"], model["components"])

    def test_held_label_eligibility_is_learned_from_training_only(self):
        rows = make_rows()
        model = stats.fit_group_model(rows, "combined", ["aspect", "curvature_k"])
        held = dict(rows[0], sample_id="new", label="UNSEEN")
        kept, _ = stats.transform_group_model(model, [held])
        self.assertEqual(kept, [])

    def test_feature_groups_and_reduced_group(self):
        groups = stats.model_feature_groups(["aspect", "curvature_k", "width_px", "holes"])
        self.assertIn("aspect", groups["global_shape"])
        self.assertIn("curvature_k", groups["local"])
        self.assertNotIn("width_px", groups["reduced"])
        self.assertNotIn("holes", groups["combined"])

    def test_rank_handles_missing_without_total_score(self):
        ranks = stats._rank([1, None, 0])
        np.testing.assert_array_equal(ranks[[0, 2]], [2, 1])
        self.assertTrue(np.isnan(ranks[1]))

    def test_missing_sensitivity_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            summaries, failures = stats.perturbation_summary(folder, ["aspect"])
            self.assertEqual(summaries, [])
            self.assertEqual(failures[0]["reason"], "EXP01 sensitivity table missing")

    def test_sensitivity_pairs_are_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exp01_qc/tables/sensitivity.csv"
            table(path, [
                {"sample_id": "a", "method": "155", "aspect": 1, "valid":True},
                {"sample_id": "a", "method": "erode", "aspect": 1.2, "valid":True},
                {"sample_id": "a", "method":"erode", "aspect":99, "valid":False},
            ])
            summaries, _ = stats.perturbation_summary(folder, ["aspect"])
            self.assertAlmostEqual(summaries[0]["median_abs_change"], .2)


class RepeatabilityIntegrationTests(unittest.TestCase):
    def test_complete_run_writes_checkpointed_outputs(self):
        rows = make_rows()
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "inputs").mkdir()
            whitelist = [{key: row[key] for key in
                          ("sample_id", "page_id", "label", "character_type", "split")}
                         for row in rows]
            table(run / "inputs/train_ids.csv", whitelist)
            write_json(run / "config.json", {
                "seed": 59, "statistics": {"bootstrap_debug": 2, "bootstrap_formal": 2,
                                          "pca_bootstrap_runs": 2}})
            write_json(run / "progress.json", {
                "last_passed": "input_verification", "failed": [], "completed": []})
            def prepare(run_path):
                table(run_path / "exp12_fusion/tables/sample_features.csv", rows)
                return rows
            with patch.object(stats, "prepare_sample_features", side_effect=prepare):
                stats.run(run)
            marker = read(run / "exp12_fusion/done.json")
            self.assertEqual(marker["status"], "passed")
            for name in ("feature_evidence", "predictions", "folds", "variance_components",
                         "bootstrap_intervals", "ablation", "clipping", "missingness",
                         "fdr", "distances", "eligibility"):
                self.assertTrue((run / f"exp12_fusion/tables/{name}.csv").is_file(), name)
            for name in ("coverage", "prediction_errors", "intervals", "ablation",
                         "loadings", "stability"):
                self.assertTrue((run / f"exp12_fusion/figures/{name}.png").is_file(), name)
                self.assertTrue((run / f"exp12_fusion/figures/{name}.json").is_file(), name)
            self.assertEqual(len(read_table(run / "exp12_fusion/tables/feature_evidence.csv")), 2)
            self.assertTrue((run / "exp12_fusion/models/combined/full_train/covariance.npz").is_file())


class UpstreamSchemaTests(unittest.TestCase):
    def make_run(self, folder):
        run = Path(folder)
        self.metadata = [
            {"sample_id": "S1", "page_id": "P001", "label": "A",
             "character_type": "han", "split": "train"},
            {"sample_id": "S2", "page_id": "P002", "label": "B",
             "character_type": "han", "split": "train"},
        ]
        table(run / "inputs/train_ids.csv", self.metadata)
        write_json(run / "config.json", {
            "curvature": {"legacy_sigma": 1.5},
            "fourier": {"orders": [1, 2, 4, 8, 16, 32, 64, 128]}})
        for number in range(1, 12):
            folder_name = stats.EXPERIMENT_FOLDERS[number]
            write_json(run / folder_name / "done.json", {"status": "passed"})
        self.write_arrays(run)
        self.write_global_sources(run)
        self.write_local_sources(run)
        return run

    def test_actual_upstream_schemas_and_primary_scales(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.make_run(folder)
            rows = stats.prepare_sample_features(run)
            self.assertEqual([row["sample_id"] for row in rows], ["S1", "S2"])
            normalised, feature_names = stats.normalise_rows(rows)
            self.assertIn("orientation_dominant_direction", feature_names)
            groups = stats.model_feature_groups(feature_names)
            self.assertIn("curvature_abs_kappa_median", groups["local"])
            self.assertIn("aspect", groups["global_shape"])
            first = rows[0]
            self.assertEqual(float(first["aspect"]), 1.25)
            self.assertEqual(float(first["legacy_aspect"]), 1.2)
            self.assertNotIn("legacy_ring", first)
            self.assertNotIn("legacy_usable", first)
            self.assertAlmostEqual(float(first["fourier_relative_rmse_n512_k4"]), .3)
            self.assertAlmostEqual(float(first["fourier_relative_rmse_n512_k4_q90"]), .38)
            self.assertAlmostEqual(float(first["fourier_relative_rmse_n512_k32"]), .1)
            self.assertIsNone(first.get("fourier_relative_rmse_n512_k32_q90") or None)
            self.assertFalse(any("n128" in key for key in first))
            self.assertFalse(any("fourier" in key and "hole" in key for key in first))
            self.assertAlmostEqual(float(first["spectrum_spectral_entropy"]), .7)
            self.assertNotIn("spectrum_low_1_4", first)
            self.assertNotIn("spectrum_ring_count", first)
            self.assertEqual(float(first["topology_holes"]), 1)
            self.assertEqual(float(first["holes"]), 2)
            self.assertAlmostEqual(float(first["curvature_abs_kappa_median"]), .4)
            self.assertAlmostEqual(float(first["curvature_abs_kappa_median_q90"]), .48)
            self.assertNotIn("curvature_deadband", first)
            self.assertEqual(float(first["orientation_resultant_2"]), .8)
            self.assertEqual(float(first["orientation_valid_length_px"]), 12)
            self.assertAlmostEqual(float(first["bending_sum_bending_energy_median"]), 3)
            self.assertAlmostEqual(float(first["stroke_width_median"]), 4)
            self.assertAlmostEqual(float(first["stroke_width_median_q90"]), 4.8)
            self.assertNotIn("stroke_raw_length", first)
            self.assertEqual(float(first["width"]), 10)
            self.assertEqual(float(first["center_cell_emptiness"]), .2)
            self.assertNotIn("projection_sum_error", first)
            flags = read_table(run / "exp12_fusion/tables/quality_flags.csv")
            self.assertEqual(flags[0]["eligible_curvature"], "True")
            self.assertEqual(flags[1]["eligible_curvature"], "False")
            self.assertEqual(len(read_table(run / "exp12_fusion/tables/array_checks.csv")), 7)
            path = run / "exp02_geometry/tables/geometry.csv"
            path.write_text(path.read_text(encoding="utf-8-sig").replace("1.25", "1.26"),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source changed"):
                stats.prepare_sample_features(run)

    def test_source_holdout_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.make_run(folder)
            path = run / "exp02_geometry/tables/geometry.csv"
            rows = read_table(path)
            rows[0]["sample_id"] = "MESO_007_0000"
            path.unlink()
            table(path, rows)
            with self.assertRaisesRegex(ValueError, "outside the training whitelist"):
                stats.prepare_sample_features(run)

    def test_missing_array_is_reported_before_fusion(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.make_run(folder)
            (run / "exp03_fourier/arrays/S2.npz").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "array missing"):
                stats.prepare_sample_features(run)

    def test_perturbation_uses_only_same_measurement_counterparts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exp01_qc/tables/sensitivity.csv"
            table(path, [
                {"sample_id": "a", "method": "exact", "aspect": 1, "holes": 2},
                {"sample_id": "a", "method": "erode_3x3", "aspect": 1.2, "holes": 3},
            ])
            summaries, failures = stats.perturbation_summary(
                folder, ["legacy_aspect", "topology_holes", "stroke_width_median"])
            paired = {row["feature"]: row for row in summaries}
            self.assertEqual(paired["legacy_aspect"]["source_feature"], "aspect")
            self.assertEqual(paired["topology_holes"]["source_feature"], "holes")
            self.assertNotIn("stroke_width_median", paired)
            self.assertIn("no same-mask", failures[0]["reason"])

    def test_circular_direction_kind_and_label_centres(self):
        self.assertEqual(stats._feature_kind("orientation_dominant_direction"), "circular")
        rows = make_rows(6, 2, ("A", "B"))
        for index, row in enumerate(rows):
            row["orientation_dominant_direction"] = .02 if index % 2 else 2 * np.pi - .02
        label_page, summary, centres = stats.summarize_labels(rows, ["orientation_dominant_direction"])
        self.assertLess(abs(summary[0]["centre_of_label_centres"]), 1e-10)
        aggregate = next(row for row in label_page if row["page_id"] == "__label_summary__")
        self.assertLess(abs(aggregate["page_equal_mean"]), 1e-10)
        self.assertIsNone(aggregate["page_equal_variance"])

    def write_global_sources(self, run):
        baseline = [{**row, "ring": index, "usable": 1, "area": 100,
                     "aspect": 1.2 + index * .1, "width_px": 4 + index}
                    for index, row in enumerate(self.metadata)]
        table(run / "baseline/features.csv", baseline)
        qc = [{**row, "eligible_geometry": True, "eligible_curvature": index == 0,
               "raw_exclusion_reason": ""} for index, row in enumerate(self.metadata)]
        table(run / "exp01_qc/tables/samples.csv", qc)
        geometry = [{**row, "area": 100, "width": 10, "height": 8,
                     "aspect": 1.25 + index * .1, "holes": 2, "vertical_weight": .5}
                    for index, row in enumerate(self.metadata)]
        table(run / "exp02_geometry/tables/geometry.csv", geometry)
        errors = []
        for index, meta in enumerate(self.metadata):
            for n, kind, ring, order, value in (
                    ("128", "outer", "0", "4", 99),
                    ("512", "hole", "0", "4", 88),
                    ("512", "outer", "0", "4", .2 + index * .1),
                    ("512", "outer", "1", "4", .4 + index * .1),
                    ("512", "outer", "0", "32", .1 + index * .1)):
                errors.append({**meta, "n": n, "kind": kind, "ring": ring,
                               "order": order, "relative_rmse": value,
                               "pixel_rmse": value * 10})
        table(run / "exp03_fourier/tables/reconstruction_errors.csv", errors)
        spectra = []
        for index, meta in enumerate(self.metadata):
            for method, value in (("holes", 9), ("largest_outer", 5 + index),
                                  ("outer_perimeter", 7)):
                spectra.append({**meta, "method": method, "ring_count": 2,
                                "largest_outer_perimeter_share": .8,
                                "energy_total": 1, "low_1_4": .2,
                                "spectral_entropy": .7 + index * .01,
                                "order_at_90": 16})
        table(run / "exp04_spectrum/tables/sample_spectra.csv", spectra)
        topology = [{**meta, "foreground_components": 1, "holes": 1 + index,
                     "euler": 1 - index, "junction_pixels": 2,
                     "array_path": f"exp05_topology/arrays/{meta['sample_id']}.npz",
                     "prune_factor": 1, "contour_tree_matches": True}
                    for index, meta in enumerate(self.metadata)]
        table(run / "exp05_topology/tables/topology.csv", topology)

    def write_local_sources(self, run):
        branches = []
        for index, meta in enumerate(self.metadata):
            branches.append({**meta, "branch_id": 0, "sigma": 1.0,
                             "status": "ok", "abs_kappa_median": 99, "deadband": .1})
            branches.append({**meta, "branch_id": 0, "sigma": 1.5,
                             "status": "ok", "abs_kappa_median": .3 + index * .1,
                             "deadband": .1, "raw_length": 20})
            if index == 0:
                branches.append({**meta, "branch_id": 1, "sigma": 1.5,
                                 "status": "ok", "abs_kappa_median": .5,
                                 "deadband": .1, "raw_length": 20})
        table(run / "exp06_curvature/tables/branch_metrics.csv", branches)
        table(run / "exp06_curvature/tables/array_index.csv", [
            {"sample_id": "S1", "branch_ids": "[0, 1]",
             "array_path": "exp06_curvature/arrays/S1.npz"},
            {"sample_id": "S2", "branch_ids": "[0]",
             "array_path": "exp06_curvature/arrays/S2.npz"}])
        table(run / "exp07_orientation/tables/sample_orientation.csv", [
            {**meta, "coverage": 12 - index * 4, "resultant_2": .8 - index * .1,
             "dominant_direction": .2, "direction_entropy": 1.1}
            for index, meta in enumerate(self.metadata)])
        energy = []
        for index, meta in enumerate(self.metadata):
            energy.append({**meta, "branch_id": 0, "sum_bending_energy": 2 + index * 4,
                           "arc_chord_ratio": 1.1, "raw_length": 20})
            if index == 0:
                energy.append({**meta, "branch_id": 1, "sum_bending_energy": 4,
                               "arc_chord_ratio": 1.1, "raw_length": 20})
        table(run / "exp08_bending/tables/branch_energy.csv", energy)
        widths = []
        for index, meta in enumerate(self.metadata):
            widths.append({**meta, "branch_id": 0, "junction_end_radius": 0,
                           "width_median": 99, "raw_length": 20})
            widths.append({**meta, "branch_id": 0, "junction_end_radius": .5,
                           "width_median": 3 + index * 2,
                           "raw_length": 20, "width_sample_count": 20})
            if index == 0:
                widths.append({**meta, "branch_id": 1, "junction_end_radius": .5,
                               "width_median": 5, "raw_length": 20,
                               "width_sample_count": 20})
        table(run / "exp09_width/tables/width.csv", widths)
        table(run / "exp11_layout/tables/layout.csv", [
            {**meta, "width": 999, "height": 999, "center_cell_emptiness": .2,
             "hole_area_fraction": .3, "component_count": 1,
             "projection_sum_error": 0, "grid_sum_error": 0,
             "topology_euler_checked": True} for meta in self.metadata])

    def write_arrays(self, run):
        table(run / "exp03_fourier/tables/array_index.csv", [
            {"sample_id": row["sample_id"],
             "array_path": f"exp03_fourier/arrays/{row['sample_id']}.npz",
             "ring_count": 2} for row in self.metadata])
        for relative in (
                "exp03_fourier/arrays/S1.npz", "exp03_fourier/arrays/S2.npz",
                "exp05_topology/arrays/S1.npz", "exp05_topology/arrays/S2.npz",
                "exp06_curvature/arrays/S1.npz", "exp06_curvature/arrays/S2.npz",
                "exp07_orientation/arrays/S1.npz", "exp07_orientation/arrays/S2.npz",
                "exp09_width/arrays/S1.npz", "exp09_width/arrays/S2.npz",
                "exp10_curves/arrays/dtw_paths.npz",
                "exp10_curves/arrays/control_covariance.npz"):
            path = run / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, values=np.asarray([1.]))
        np.savez_compressed(run / "exp10_curves/arrays/aligned.npz",
                            sample_ids=np.asarray(["S1"]), branch_ids=np.asarray([0]))
        (run / "exp11_layout/arrays").mkdir(parents=True, exist_ok=True)
        for name in ("projections", "density"):
            np.savez_compressed(run / f"exp11_layout/arrays/{name}.npz",
                                sample_ids=np.asarray(["S1", "S2"]))


if __name__ == "__main__":
    unittest.main()
