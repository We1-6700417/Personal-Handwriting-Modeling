import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from src import profile_index as indexing


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_text(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_run(root):
    run = root / "synthetic_run"
    for folder in ("inputs", "checks", "reports", "logs", "tmp"):
        (run / folder).mkdir(parents=True, exist_ok=True)
    whitelist = [
        {"sample_id": "SYNTH_001", "page_id": "MESO_001", "label": "甲",
         "character_type": "han", "split": "train", "bounding_box": "[0,0,2,2]"},
        {"sample_id": "SYNTH_002", "page_id": "MESO_002", "label": "0",
         "character_type": "digit", "split": "train", "bounding_box": "[0,0,2,2]"},
    ]
    write_text(run / "inputs/train_ids.csv",
               "sample_id,page_id,label,character_type,split,bounding_box\n" +
               "\n".join(",".join(row[key] for key in (
                   "sample_id", "page_id", "label", "character_type", "split", "bounding_box"))
                          for row in whitelist) + "\n")
    write_text(run / "inputs/checksums.csv", "path,sha256\nsynthetic,none\n")
    write_text(run / "inputs/pages.csv", "page_id,split\nMESO_001,train\nMESO_002,train\n")
    write_json(run / "config.json", {"seed": 59, "statistics": {"bootstrap_formal": 3}})
    write_json(run / "environment.json", {"python": "synthetic"})
    write_json(run / "run.json", {
        "train_samples": 2, "train_pages": ["MESO_001", "MESO_002"],
        "holdout_pages_not_analyzed": sorted(indexing.HOLDOUT),
        "checkpoint": "synthetic_checkpoint",
    })
    write_json(run / "progress.json", {
        "last_passed": "exp14_profile", "failed": [], "completed": list(indexing.EXPERIMENTS)})
    write_text(run / "reports/handoff.md", "# Synthetic handoff\n")
    write_text(run / "logs/commands.jsonl", "{}\n")
    write_text(run / "tmp/cache.txt", "not indexed\n")
    for experiment in indexing.EXPERIMENTS:
        destination = run / experiment
        for relative in indexing.REQUIRED[experiment] + indexing.COMMON_OUTPUTS:
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".csv":
                write_text(path, "sample_id,page_id,label,character_type,split\n")
            elif path.suffix == ".npz":
                path.write_bytes(b"synthetic array placeholder")
            elif path.suffix == ".png":
                path.write_bytes(b"\x89PNG synthetic placeholder")
                write_json(path.with_suffix(".json"), {"source": "synthetic"})
            elif path.suffix == ".json":
                write_json(path, {"status": "synthetic"})
            else:
                write_text(path, "# Synthetic\n")
    # A real sample table and the evidence interface receive synthetic values.
    write_text(run / "exp02_geometry/tables/geometry.csv",
               "sample_id,page_id,label,character_type,split,aspect\n" +
               "SYNTH_001,MESO_001,甲,han,train,1.2\n")
    write_text(run / "exp12_fusion/tables/sample_features.csv",
               "sample_id,page_id,label,character_type,split,aspect,curvature_abs_kappa_median\n" +
               "SYNTH_001,MESO_001,甲,han,train,1.2,0.2\n" +
               "SYNTH_002,MESO_002,0,digit,train,0.8,\n")
    write_text(run / "exp12_fusion/tables/feature_evidence.csv",
               "feature,kind,layer,pages,samples,labels,counterexample_ids\n"
               "aspect,continuous,primary,2,2,2,[]\n")
    for name, rows in {
        "sample_index.csv": [
            {"sample_id": "SYNTH_001", "page_id": "MESO_001", "label": "甲",
             "character_type": "han", "split": "train", "row_index": 0},
            {"sample_id": "SYNTH_002", "page_id": "MESO_002", "label": "0",
             "character_type": "digit", "split": "train", "row_index": 1},
        ],
        "ring_index.csv": [
            {"sample_id": "SYNTH_001", "page_id": "MESO_001", "label": "甲",
             "character_type": "han", "split": "train", "ring": 0, "ring_id": 0,
             "array_path": "exp03_fourier/arrays/SYNTH_001.npz"},
        ],
        "branch_index.csv": [
            {"sample_id": "SYNTH_002", "page_id": "MESO_002", "label": "0",
             "character_type": "digit", "split": "train", "branch_id": 0,
             "array_path": "exp05_topology/arrays/SYNTH_002.npz"},
        ],
    }.items():
        fields = list(rows[0])
        lines = [",".join(fields)] + [",".join(str(row[field]) for field in fields) for row in rows]
        write_text(run / "exp14_profile/tables" / name, "\n".join(lines) + "\n")
    # Existing baseline tables and figures use the same provenance rules.
    write_text(run / "baseline/features.csv",
               "sample_id,page_id,label,character_type,split,area\n" +
               "SYNTH_001,MESO_001,甲,han,train,4\n")
    write_text(run / "baseline/examples.png", "not decoded by the test")
    write_json(run / "baseline/examples.json", {"source": "synthetic"})
    write_json(run / "validation/validation_plan.json", {
        "status": "locked_not_executed", "training_run": run.name,
        "holdout_features_analyzed": 0, "validation_executed": False,
        "candidates": [],
    })
    config_hash = indexing._sha256(run / "config.json")
    for experiment in indexing.EXPERIMENTS:
        outputs = []
        for path in sorted((run / experiment).rglob("*")):
            if path.is_file():
                outputs.append({
                    "path": path.relative_to(run).as_posix(), "role": "experiment_output",
                    "source": "synthetic", "bytes": path.stat().st_size,
                    "sha256": indexing._sha256(path),
                })
        write_json(run / experiment / "done.json", {
            "status": "passed", "config_sha256": config_hash,
            "finished_utc": "synthetic", "outputs": outputs, "inputs": [], "code": [],
        })
    locked_paths = [
        run / "validation/validation_plan.json", run / "config.json",
        run / "run.json", run / "inputs/train_ids.csv",
    ]
    lines = ["path,role,source,bytes,sha256"]
    for path in locked_paths:
        lines.append(",".join((
            path.relative_to(run).as_posix(), "synthetic_lock", "synthetic",
            str(path.stat().st_size), indexing._sha256(path))))
    write_text(run / "validation/locked_files.csv", "\n".join(lines) + "\n")
    write_json(run / "validation/lock.json", {
        "status": "locked", "training_run": run.name,
        "validation_executed": False, "holdout_features_analyzed": 0,
        "plan_sha256": indexing._sha256(run / "validation/validation_plan.json"),
        "locked_files_sha256": indexing._sha256(run / "validation/locked_files.csv"),
        "code": [],
    })
    return run


class ProfileIndexTests(unittest.TestCase):
    def test_finalize_writes_complete_dictionary_and_excludes_mutable_files(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            result = indexing.finalize(run)
            index = indexing._read_json(run / "index.json")
            dictionary = indexing._read_json(run / "feature_dictionary.json")
            self.assertEqual(result["indexed_files"], index["file_count"])
            self.assertEqual(len(index["experiments"]), len(indexing.EXPERIMENTS))
            self.assertEqual(index["training_scope"]["samples"], 2)
            self.assertEqual(index["validation"]["validation_executed"], False)
            paths = {row["path"] for row in index["files"]}
            self.assertIn("validation/lock.json", paths)
            self.assertIn("feature_dictionary.json", paths)
            self.assertIn("dictionary_report.md", paths)
            self.assertNotIn("progress.json", paths)
            self.assertNotIn("index.json", paths)
            self.assertNotIn("logs/commands.jsonl", paths)
            self.assertNotIn("tmp/cache.txt", paths)
            self.assertFalse(any(Path(path).name == "done.json" for path in paths))
            self.assertTrue(all(row["sha256"] and row["bytes"] >= 0 for row in index["files"]))
            self.assertTrue((run / "dictionary_report.md").is_file())
            self.assertGreater(len(dictionary["fields"]), 20)
            for field in dictionary["fields"]:
                self.assertTrue(set(indexing.FIELD_REQUIREMENTS) <= set(field), field["key"])
            aspect = [row for row in dictionary["fields"]
                      if row["experiment"] == "exp02_geometry" and row["column"] == "aspect"]
            self.assertEqual(len(aspect), 1)
            self.assertEqual(aspect[0]["definition_status"], "exact")
            self.assertIn("W/H", aspect[0]["mathematical_definition"])
            self.assertIn("留出", dictionary["limitations"][1])
            first_paths = [row["path"] for row in index["files"]]
            second = indexing.finalize(run)
            second_index = indexing._read_json(run / "index.json")
            self.assertEqual(second["indexed_files"], len(first_paths))
            self.assertEqual(len(second_index["files"]), len(first_paths))
            self.assertEqual(len(set(row["path"] for row in second_index["files"])),
                             len(second_index["files"]))

    def test_changed_sealed_output_and_unsealed_artifact_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            path = run / "exp02_geometry/tables/geometry.csv"
            path.write_text(path.read_text(encoding="utf-8") + "extra\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sealed output changed"):
                indexing.finalize(run)
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            write_text(run / "exp02_geometry/unsealed.txt", "not in done.json")
            with self.assertRaisesRegex(ValueError, "unsealed experiment artifact"):
                indexing.finalize(run)

    def test_missing_done_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            (run / "exp03_fourier/done.json").unlink()
            with self.assertRaisesRegex(ValueError, "no done.json"):
                indexing.finalize(run)

    def test_holdout_sample_and_page_references_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            _, metadata, pages, _ = indexing._load_whitelist(run)
            path = run / "exp02_geometry/tables/geometry.csv"
            write_text(path, "sample_id,page_id,split\nSYNTH_001,MESO_007,train\n")
            with self.assertRaisesRegex(ValueError, "page metadata mismatch|holdout"):
                indexing._validate_csv(path, run, metadata, pages)
            write_text(path, "sample_id,page_id,split\nUNKNOWN,MESO_001,train\n")
            with self.assertRaisesRegex(ValueError, "non-training sample ID"):
                indexing._validate_csv(path, run, metadata, pages)
            write_text(path, "held_page\nMESO_007\n")
            with self.assertRaisesRegex(ValueError, "holdout page reference"):
                indexing._validate_csv(path, run, metadata, pages)

    def test_png_requires_same_name_json(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            (run / "exp01_qc/figures/mask_audit.json").unlink()
            with self.assertRaisesRegex(ValueError, "same-name JSON"):
                indexing._validate_figures(run)

    def test_executed_or_changed_validation_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            lock_path = run / "validation/lock.json"
            lock = indexing._read_json(lock_path)
            lock["validation_executed"] = True
            write_json(lock_path, lock)
            with self.assertRaisesRegex(ValueError, "closed and unexecuted"):
                indexing._verify_validation(run)
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            write_json(run / "validation/validation_plan.json",
                       {"status": "changed", "training_run": run.name,
                        "holdout_features_analyzed": 0, "validation_executed": False})
            with self.assertRaises(ValueError):
                indexing._verify_validation(run)

    def test_unknown_definition_is_flagged_without_inventing_meaning(self):
        field = indexing._field_entry(
            "exp12_fusion", "exp12_fusion/tables/sample_features.csv",
            "mystery_measure", "meso_profile_v1/test")
        self.assertEqual(field["definition_status"], "review_required")
        self.assertIn("不能唯一", field["mathematical_definition"])
        self.assertEqual(field["unit"], "未解析")
        self.assertTrue(set(indexing.FIELD_REQUIREMENTS) <= set(field))

    def test_cli_finalize_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                result = indexing.main(["finalize", str(run)])
            self.assertEqual(Path(result["index"]), run.resolve() / "index.json")
            payload = json.loads(stream.getvalue())
            self.assertEqual(payload["run"], str(run.resolve()))
            self.assertEqual(payload["dictionary_fields"], result["dictionary_fields"])

    def test_raw_manufactcript_copy_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            write_text(run / "source.jpg", "not an actual image")
            with self.assertRaisesRegex(ValueError, "raw manuscript image"):
                indexing.finalize(run)


if __name__ == "__main__":
    unittest.main()
