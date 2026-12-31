import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import profile_profile as profile
from src import profile_repeatability as stats
from src.profile_common import read, read_table, table, write_json, record_visual_review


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
                    "width_px": 2 + label_index + .01 * page_index,
                })
    return rows


def add_variable_arrays(run, rows):
    """Create small real NPZ files, not mocks of the profile's array reader."""
    ring_rows, array_rows = [], []
    branch_rows, curvature_index = [], []
    for row in rows:
        sid = row["sample_id"]
        ring_path = run / "exp03_fourier/arrays" / f"{sid}.npz"
        ring_path.parent.mkdir(parents=True, exist_ok=True)
        keys = [f"ring0_{name}" for name in
                ("points", "legacy_coefficients", "n256_coefficients", "n512_coefficients")]
        extra = {}
        if sid == rows[0]["sample_id"]:
            extra = {
                "ring1_points": np.empty((0, 2)),
                "ring1_legacy_coefficients": np.empty(0, complex),
                "ring1_n256_coefficients": np.empty(0, complex),
                "ring1_n512_coefficients": np.empty(0, complex),
            }
            keys.extend(extra)
        np.savez_compressed(
            ring_path, ring0_points=np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], float),
            ring0_legacy_coefficients=np.ones(9, complex),
            ring0_n256_coefficients=np.ones(257, complex),
            ring0_n512_coefficients=np.ones(513, complex), **extra)
        ring_rows.append({
            "sample_id": sid, "page_id": row["page_id"],
            "character_label": row["label"], "character_type": row["character_type"],
            "split": "train", "ring": 0, "depth": 0, "parent": -1,
            "kind": "outer", "status": "ok", "scale": 1,
            "center_x": .5, "center_y": .5, "perimeter": 4,
        })
        array_rows.append({
            "sample_id": sid, "page_id": row["page_id"],
            "array_path": ring_path.relative_to(run).as_posix(),
            "ring_count": 2 if extra else 1,
            "array_keys": json.dumps(keys),
        })
        topology_path = run / "exp05_topology/arrays" / f"{sid}.npz"
        topology_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            topology_path, skeleton=np.ones((4, 4), bool),
            junction_mask=np.zeros((4, 4), bool),
            branch0_xy=np.asarray([[0, 0], [1, 1], [2, 2], [3, 3]], float))
        branch_rows.append({
            **{key: row[key] for key in
               ("sample_id", "page_id", "character_type", "split")},
            "character_label": row["label"], "branch_id": 0, "closed": False,
            "pruned": False, "length_px": 12,
            "array_path": topology_path.relative_to(run).as_posix(),
            "points_key": "branch0_xy",
        })
        curvature_path = run / "exp06_curvature/arrays" / f"{sid}.npz"
        curvature_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            curvature_path, branch0_s=np.linspace(0, 12, 13),
            branch0_kappa=np.zeros(13), branch0_points=np.zeros((13, 2)))
        curvature_index.append({
            "sample_id": sid,
            "array_path": curvature_path.relative_to(run).as_posix(),
            "branch_ids": "[0]", "array_keys": '["branch0_s", "branch0_kappa"]',
        })
        width_path = run / "exp09_width/arrays" / f"{sid}.npz"
        width_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            width_path, branch0_width=np.ones(13),
            branch0_width_valid=np.ones(13, bool),
            branch0_width_coordinates=np.zeros((13, 2)))
    table(run / "exp03_fourier/tables/exceptions.csv", [
        {"sample_id": rows[0]["sample_id"], "kind": "point_or_degenerate_ring",
         "description": "rings [1]", "action": "exclude affected rings"}])
    table(run / "exp03_fourier/tables/rings.csv", ring_rows)
    table(run / "exp03_fourier/tables/array_index.csv", array_rows)
    table(run / "exp05_topology/tables/branches.csv", branch_rows)
    table(run / "exp06_curvature/tables/array_index.csv", curvature_index)
    table(run / "exp06_curvature/tables/branch_metrics.csv", [
        {**row, "branch_id": 0, "status": "ok", "raw_length": 12} for row in rows])
    table(run / "exp09_width/tables/width.csv", [
        {"sample_id": row["sample_id"], "branch_id": 0,
         "junction_end_radius": .5, "width_sample_count": 13} for row in rows])
    for name in ("exp03_fourier", "exp05_topology", "exp06_curvature", "exp09_width"):
        write_json(run / name / "done.json", {"status": "passed", "synthetic": True})


def make_fusion_run(run):
    rows = make_rows()
    rows[0]["width_px"] = None
    (run / "inputs").mkdir()
    whitelist = [{key: row[key] for key in
                  ("sample_id", "page_id", "label", "character_type", "split")}
                 for row in rows]
    table(run / "inputs/train_ids.csv", whitelist)
    write_json(run / "run.json", {
        "run_id": run.name, "checkpoint": "synthetic", "source": "synthetic",
        "holdout_pages_not_analyzed": ["MESO_007", "MESO_011", "MESO_014",
                                       "MESO_016", "MESO_019"]})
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
    add_variable_arrays(run, rows)
    return rows


class ProfileUnitTests(unittest.TestCase):
    def test_primary_branch_not_overwritten_by_secondary_scale(self):
        rows = make_rows()
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            add_variable_arrays(run, rows)
            write_json(run / "config.json", {})
            path = run / "exp06_curvature/tables/branch_metrics.csv"
            with path.open("w", encoding="utf-8") as out:
                out.write("sample_id,branch_id,status,scale_kind,sigma,pruned\n")
                for row in rows:
                    out.write(f"{row['sample_id']},0,ok,fixed,1.5,False\n")
                    out.write(f"{row['sample_id']},0,short_or_invalid,relative_width,1.5,False\n")
            failures = []
            _, _, branches, _ = profile.build_indices(run, run / "exp14_profile", rows, failures)
            self.assertFalse(failures)
            self.assertTrue(all(row["profile_usable"] and row["pruned"] == "False"
                                for row in branches))

    def test_scaled_threshold_does_not_fall_back_to_raw_error(self):
        candidates = [{"feature": "aspect", "kind": "continuous"}]
        rows = make_rows()
        predictions = {"aspect": [dict(row, covered="1", held_page=row["page_id"],
                                       abs_error=1, scaled_abs_error="") for row in rows]}
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            write_json(run / "config.json", {})
            write_json(run / "run.json", {})
            plan = profile.build_validation_plan(run, run, rows, candidates, predictions, candidates)
            self.assertEqual(plan["confirmatory_family_size"], 0)
            self.assertIsNone(plan["candidates"][0]["threshold"]["q95_of_training_fold_medians"])

    def test_axial_z_and_order(self):
        rows = make_rows()
        names = ["axis_rad", "vertical_slant_deg", "aspect", "curvature_k"]
        for i, row in enumerate(rows):
            row["vertical_slant_deg"] = 89 if i % 2 else -89
            row["axis_rad"] = np.deg2rad(row["vertical_slant_deg"])
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)
            (dst / "arrays").mkdir()
            pages = sorted({row["page_id"] for row in rows})
            masks, _, _ = profile.build_normalization(dst, rows, names, pages, {})
            with self.assertRaisesRegex(ValueError, "sample index order"):
                profile.write_feature_vectors(dst, rows, names, masks, rows[::-1])
            values, _ = profile.write_feature_vectors(dst, rows, names, masks, rows)
            z = values["full_train_label_z"]
            np.testing.assert_allclose(z[:, 0], z[:, 1], atol=1e-8)

    def test_stable_filter_uses_all_three_requirements(self):
        evidence = [
            {"feature": "pass", "layer": "primary",
             "same_sample_perturbation_median_scaled": .4,
             "same_label_cross_page_median_scaled": .8,
             "measurement_reliability_rank": 1, "same_label_repeatability_rank": 1},
            {"feature": "sensitive", "layer": "primary",
             "same_sample_perturbation_median_scaled": 1.1,
             "same_label_cross_page_median_scaled": .8},
            {"feature": "sparse", "layer": "exploratory",
             "same_sample_perturbation_median_scaled": .4,
             "same_label_cross_page_median_scaled": .8},
            {"feature": "missing", "layer": "primary",
             "same_sample_perturbation_median_scaled": "",
             "same_label_cross_page_median_scaled": .8},
        ]
        self.assertEqual([row["feature"] for row in profile.stable_candidates(evidence)],
                         ["pass"])

    def test_unknown_feature_keeps_statistical_definition_and_source(self):
        result = profile.feature_definition("future_prefix_unknown")
        self.assertEqual(result["definition_status"], "generic_statistical_only")
        self.assertIn("z=(x−c_label)/s_label", result["definition"])
        self.assertIn("future_prefix_unknown", result["definition"])
        self.assertEqual(profile.feature_definition("curvature_rmse4")["source"], "EXP06")

    def test_representatives_are_error_quantiles_and_keep_ids(self):
        rows = []
        for index in range(8):
            rows.append({
                "sample_id": f"S{index}", "page_id": f"P{index % 2}", "label": "A",
                "held_page": f"P{index % 2}", "covered": "1",
                "scaled_abs_error": index + .0, "actual": index,
                "label_center": 0, "label_scale": 1,
            })
        examples, folds = profile._representative_errors(rows)
        self.assertEqual([row["sample_id"] for row in examples], ["S2", "S4", "S5"])
        self.assertEqual(len(folds), 2)
        self.assertEqual(folds[0]["samples"], 4)

    def test_stable_claim_contains_interval_examples_and_counterexamples(self):
        evidence = [{
            "feature": "aspect", "layer": "primary", "kind": "continuous",
            "pages": 6, "samples": 12, "labels": 2,
            "same_sample_perturbation_median_scaled": .2,
            "same_label_cross_page_median_scaled": .3,
            "different_label_same_page_median_scaled": .8,
            "label_prediction_median_scaled_error": .4,
            "type_prediction_median_scaled_error": .7,
            "mad_of_label_centres": .1,
            "mad_of_label_centres_ci_low": .05, "mad_of_label_centres_ci_high": .2,
            "bootstrap_valid_runs": 20, "bootstrap_tier": "debug",
            "same_sample_perturbation_methods": "morphology",
            "counterexample_ids": json.dumps([
                {"sample_id": "bad", "scaled_abs_error": 9}]),
        }]
        candidate = profile.stable_candidates(evidence)[0]
        predictions = {
            "aspect": [{
                "sample_id": f"S{index}", "page_id": f"P{index}",
                "label": "A", "held_page": f"P{index}", "covered": "1",
                "scaled_abs_error": .1 * index, "actual": index,
                "label_center": 0, "label_scale": 1,
            } for index in range(6)]
        }
        claims, non_claims = profile.build_claims(
            make_rows(), ["aspect"], evidence, [candidate], predictions,
            {}, [], [], [])
        claim = claims[1]
        self.assertEqual(claim["status"], "training_stable_candidate")
        self.assertEqual(claim["estimate_and_interval"]["mad_of_label_centres_ci95"], [.05, .2])
        self.assertEqual(len(claim["representative_examples"]), 3)
        self.assertEqual(claim["counterexamples"][0]["sample_id"], "bad")
        self.assertEqual(non_claims, [])

    def test_lock_rejects_plan_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "validation").mkdir()
            write_json(run / "validation/validation_plan.json", {"status": "locked_not_executed"})
            table(run / "validation/locked_files.csv", [
                {"path": "validation/validation_plan.json", "role": "plan",
                 "source": "test", "bytes": 0, "sha256": "0" * 64}])
            write_json(run / "validation/lock.json", {
                "status": "locked", "validation_executed": False,
                "plan_sha256": profile.digest(run / "validation/validation_plan.json"),
                "locked_files_sha256": profile.digest(run / "validation/locked_files.csv"),
                "code": []})
            with (run / "validation/validation_plan.json").open("a", encoding="utf-8") as stream:
                stream.write(" ")
            with self.assertRaises(ValueError):
                profile.verify_lock(run)


class ProfileIntegrationTests(unittest.TestCase):
    def test_complete_training_profile_and_unexecuted_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            rows = make_fusion_run(run)
            profile.run(run)
            root = run / "exp14_profile"
            for name in (
                    "report.md", "claims.json", "schema.json", "normalization.json",
                    "arrays/vectors.npz", "arrays/missing_mask.npz",
                    "tables/sample_index.csv", "tables/ring_index.csv",
                    "tables/branch_index.csv", "figures/profile.png",
                    "figures/profile.json", "tables/failed.csv",
                    "tables/exceptions.csv", "done.json"):
                self.assertTrue((root / name).is_file(), name)
            for name in ("validation_plan.json", "locked_files.csv", "lock.json"):
                self.assertTrue((run / "validation" / name).is_file(), name)
            report = (root / "report.md").read_text(encoding="utf-8")
            self.assertIn("Personal Handwriting Mathematical Profile v1.0", report)
            self.assertIn("训练页探索版", (root / "report.md").read_text(encoding="utf-8"))
            self.assertIn("验证未执行", (root / "report.md").read_text(encoding="utf-8"))
            with np.load(root / "arrays/vectors.npz") as vectors:
                self.assertEqual(vectors["values"].shape, (len(rows), 3))
                self.assertEqual(vectors["full_train_label_z"].shape, (len(rows), 3))
                self.assertIn("full_train_global_z_combined", vectors.files)
                self.assertTrue(np.isnan(vectors["values"][0, 2]))
                self.assertTrue(np.isnan(vectors["full_train_label_z"][0, 2]))
                schema = read(root / "schema.json")
                feature_names = vectors["feature_names"].tolist()
                for group, model in schema["models"].items():
                    indices = vectors[f"full_train_global_feature_indices_{group}"]
                    self.assertEqual([feature_names[index] for index in indices],
                                     model["feature_order"])
                    with np.load(run / "exp12_fusion/models" / group /
                                 "full_train/covariance.npz") as covariance:
                        self.assertEqual(covariance["feature_names"].tolist(),
                                         model["feature_order"])
            with np.load(root / "arrays/missing_mask.npz") as masks:
                self.assertEqual(masks["missing"].shape, (len(rows), 3))
                self.assertEqual(masks["fold_ineligible"].shape, (6, len(rows), 3))
                self.assertEqual(masks["fold_names"].tolist(), [f"P{index}" for index in range(6)])
                self.assertTrue(masks["missing"][0, 2])
            centres = read_table(root / "tables/normalization_centres.csv")
            self.assertEqual(len({row["fold"] for row in centres}), 7)
            first_fold = [row for row in centres if row["fold"] == "P0" and
                          row["centre_level"] == "label" and row["feature"] == "aspect"]
            self.assertTrue(first_fold)
            for row in first_fold:
                self.assertNotIn("P0", json.loads(row["page_medians_json"]))
            ring_index = read_table(root / "tables/ring_index.csv")
            self.assertEqual(len(ring_index), len(rows) + 1)
            degenerate = next(row for row in ring_index
                              if row["ring_global_id"].endswith(":ring:1"))
            self.assertEqual(degenerate["profile_usable"], "0")
            self.assertEqual(degenerate["kind"], "degenerate")
            branches = read_table(root / "tables/branch_index.csv")
            self.assertEqual(len(branches), len(rows))
            self.assertTrue(all(row["profile_usable"] == "1" for row in branches))
            self.assertTrue(all(row["width_available"] == "1" for row in branches))
            plan = read(run / "validation/validation_plan.json")
            self.assertFalse(plan["validation_executed"])
            self.assertEqual(plan["holdout_features_analyzed"], 0)
            self.assertEqual(plan["confirmatory_family_size"], 0)
            self.assertEqual(plan["configuration_sha256"],
                             profile.digest(run / "config.json"))
            self.assertEqual(len(plan["training_model_files"]), 8)
            claims = read(root / "claims.json")
            self.assertEqual(len({claim["id"] for claim in claims["claims"]}),
                             len(claims["claims"]))
            self.assertTrue(any(claim["status"] == "evidence_insufficient"
                                for claim in claims["claims"]))
            profile.verify_lock(run)
            record_visual_review(
                run, "exp14_profile", "EXP14",
                [{"file": "figures/profile.png", "issues": "synthetic layout test"}],
                "passed")
            profile.verify_lock(run)
            self.assertIn("原生视觉复核", (root / "report.md").read_text(encoding="utf-8"))
            self.assertEqual(read(root / "figures/profile.json")["visual_issue"],
                             "synthetic layout test")


if __name__ == "__main__":
    unittest.main()
