import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from src import profile_common as common


def artifact(path, run):
    return {"path": path.relative_to(run).as_posix(), "role": "experiment_input",
            "source": "synthetic", "bytes": path.stat().st_size,
            "sha256": common.digest(path)}


def code_record(name):
    path = Path(common.__file__).parent / name
    return {"path": name, "sha256": common.digest(path)}


def make_run(root, experiment="exp01_qc"):
    run = root / "synthetic_run"
    run.mkdir()
    common.write_json(run / "config.json", {"seed": 59})
    source = run / "inputs/source.txt"
    source.parent.mkdir()
    source.write_text("synthetic input", encoding="utf-8")
    output = run / experiment / "tables/output.csv"
    output.parent.mkdir(parents=True)
    output.write_text("sample_id\nSYNTH_001\n", encoding="utf-8")
    input_record = artifact(source, run)
    output_record = artifact(output, run)
    output_record["role"] = "experiment_output"
    dependencies = common.CODE_DEPENDENCIES[experiment]
    done = {
        "status": "passed", "config_sha256": common.digest(run / "config.json"),
        "inputs": [input_record], "outputs": [output_record],
        "code": [code_record(name) for name in sorted(dependencies)],
    }
    common.write_json(run / experiment / "done.json", done)
    common.write_json(run / "progress.json", {
        "last_passed": experiment, "failed": [],
        "completed": [experiment], "resume_command": "old command",
    })
    return run


def resume_output(run):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        result = common.resume(run)
    return result, json.loads(stream.getvalue())


def install_common_review(run, **changes):
    """Create one synthetic, exact-hash review for a planted common-file drift."""
    experiment = changes.get("experiment", "exp01_qc")
    module = changes.get("module", "profile_common.py")
    marker = run / "exp01_qc/done.json"
    done = common.read(marker)
    target = next(row for row in done["code"] if row["path"] == module)
    target["sha256"] = "2" * 64
    common.write_json(marker, done)
    review = {
        "experiment": experiment, "module": module,
        "recorded_sha256": "2" * 64,
        "current_sha256": common.digest(Path(common.__file__).parent / module),
        "status": "reviewed_no_numerical_change",
        "changed_functions": ["finish_experiment"],
        "evidence": "Synthetic diff review with independent numerical rerun evidence",
    }
    review.update(changes)
    common.write_json(run / "code_drift_review.json", {"reviews": [review]})
    return review


class ProfileResumeTests(unittest.TestCase):
    def test_clean_resume_verifies_inputs_outputs_and_writes_next_command(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            marker = run / "exp01_qc/done.json"
            done = common.read(marker)
            # A newly recorded module that is not a dependency of EXP01 must
            # not invalidate the stage merely because it was added later.
            done["code"].append(code_record("profile_baseline.py"))
            common.write_json(marker, done)
            result, printed = resume_output(run)
            self.assertEqual(result["verified"], ["exp01_qc"])
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["unrelated_code_changes"], [])
            self.assertEqual(printed["next_experiment"], "exp02_geometry")
            progress = common.read(run / "progress.json")
            self.assertEqual(progress["failed"], [])
            self.assertEqual(progress["completed"], ["exp01_qc"])
            self.assertEqual(progress["resume_command"],
                             f"python -m src.profile_experiments exp02 {run}")
            self.assertEqual(progress["verification_status"], "passed")
            self.assertEqual(progress["code_drift"], [])
            self.assertFalse((run / "code_drift_review.json").exists())

    def test_changed_input_output_config_and_missing_marker_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            (run / "inputs/source.txt").write_text("synthetic inpuX", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input changed"):
                common.resume(run)
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            (run / "exp01_qc/tables/output.csv").write_text(
                "sample_id\nSYNTH_00X\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output changed"):
                common.resume(run)
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            common.write_json(run / "config.json", {"seed": 60})
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                common.resume(run)
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            (run / "exp01_qc/done.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing completion marker"):
                common.resume(run)

    def test_input_path_cannot_escape_run(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            done = common.read(run / "exp01_qc/done.json")
            done["inputs"][0]["path"] = "../config.json"
            common.write_json(run / "exp01_qc/done.json", done)
            with self.assertRaisesRegex(ValueError, "unsafe input path"):
                common.resume(run)

    def test_relevant_code_drift_names_downstream_and_blocks_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            marker = run / "exp01_qc/done.json"
            done = common.read(marker)
            target = next(row for row in done["code"] if row["path"] == "profile_qc.py")
            target["sha256"] = "0" * 64
            common.write_json(marker, done)
            with self.assertRaisesRegex(ValueError, "code drift in profile_qc.py"):
                common.resume(run)
            progress = common.read(run / "progress.json")
            self.assertEqual(progress["verification_status"], "blocked_code_drift")
            self.assertEqual(progress["resume_command"],
                             f"python -m src.profile_experiments exp02 {run}")
            drift = progress["code_drift"]
            self.assertEqual(drift[0]["experiment"], "exp01_qc")
            self.assertIn("exp02_geometry", drift[0]["affected_experiments"])
            self.assertIn("exp12_fusion", drift[0]["affected_experiments"])
            self.assertIn("new run directory", drift[0]["action"])
            self.assertEqual(progress["completed"], ["exp01_qc"])

    def test_unrelated_code_change_is_reported_without_invalidating_stage(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            marker = run / "exp01_qc/done.json"
            done = common.read(marker)
            unrelated = code_record("profile_baseline.py")
            unrelated["sha256"] = "0" * 64
            done["code"].append(unrelated)
            common.write_json(marker, done)
            result, printed = resume_output(run)
            self.assertEqual(result["verified"], ["exp01_qc"])
            self.assertEqual(result["status"], "passed")
            self.assertEqual(len(result["unrelated_code_changes"]), 1)
            self.assertEqual(result["unrelated_code_changes"][0]["module"],
                             "profile_baseline.py")
            self.assertEqual(printed["code_drift"], [])
            self.assertEqual(common.read(run / "progress.json")["code_drift"], [])

    def test_missing_relevant_code_provenance_is_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            marker = run / "exp01_qc/done.json"
            done = common.read(marker)
            done["code"] = [row for row in done["code"] if row["path"] != "profile_qc.py"]
            common.write_json(marker, done)
            with self.assertRaisesRegex(ValueError, "code drift in profile_qc.py"):
                common.resume(run)
            drift = common.read(run / "progress.json")["code_drift"]
            self.assertEqual(drift[0]["reason"], "code provenance is missing")

    def test_exact_hash_bound_non_numerical_review_allows_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            functions = sorted(common.NON_NUMERICAL_FUNCTION_ALLOWLIST["profile_common.py"])
            install_common_review(run, changed_functions=functions)
            result, printed = resume_output(run)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["verified"], ["exp01_qc"])
            self.assertEqual(result["code_drift"], [])
            self.assertEqual(result["reviewed_code_drift"][0]["changed_functions"], functions)
            self.assertEqual(result["reviewed_code_drift"][0]["review_status"],
                             "reviewed_no_numerical_change")
            self.assertEqual(printed["status"], "passed")
            progress = common.read(run / "progress.json")
            self.assertEqual(progress["code_drift_review_sha256"],
                             common.digest(run / "code_drift_review.json"))
            self.assertEqual(progress["resume_command"],
                             f"python -m src.profile_experiments exp02 {run}")

    def test_review_rejects_numerical_or_mismatched_attestations(self):
        cases = [
            ("numerical function", {"changed_functions": ["iter_training"]}),
            ("wrong status", {"status": "approved"}),
            ("wrong recorded hash", {"recorded_sha256": "3" * 64}),
            ("wrong current hash", {"current_sha256": "4" * 64}),
            ("wrong experiment", {"experiment": "exp02_geometry"}),
            ("other feature module", {"module": "profile_qc.py"}),
        ]
        for message, changes in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as folder:
                run = make_run(Path(folder))
                install_common_review(run, **changes)
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, "code drift"):
                        common.resume(run)
                progress = common.read(run / "progress.json")
                self.assertEqual(progress["verification_status"], "blocked_code_drift")
                self.assertEqual(progress["reviewed_code_drift"], [])
                self.assertEqual(len(progress["code_drift"]), 1)

    def test_review_requires_functions_evidence_and_existing_provenance(self):
        for changes, message in [
                ({"changed_functions": []}, "nonempty"),
                ({"evidence": "  "}, "nonempty"),
        ]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as folder:
                run = make_run(Path(folder))
                install_common_review(run, **changes)
                with self.assertRaisesRegex(ValueError, message):
                    common.resume(run)
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            marker = run / "exp01_qc/done.json"
            done = common.read(marker)
            done["code"] = [row for row in done["code"]
                            if row["path"] != "profile_common.py"]
            common.write_json(marker, done)
            common.write_json(run / "code_drift_review.json", {"reviews": [{
                "experiment": "exp01_qc", "module": "profile_common.py",
                "recorded_sha256": None, "current_sha256": common.digest(
                    Path(common.__file__).parent / "profile_common.py"),
                "status": "reviewed_no_numerical_change",
                "changed_functions": ["resume"], "evidence": "No old hash available",
            }]})
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "code drift in profile_common.py"):
                    common.resume(run)
            progress = common.read(run / "progress.json")
            self.assertEqual(progress["code_drift"][0]["reason"],
                             "code provenance is missing")
            self.assertEqual(progress["reviewed_code_drift"], [])

    def test_completion_marker_refresh_does_not_launder_code_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            marker = run / "exp01_qc/done.json"
            done = common.read(marker)
            done["code"][0]["sha256"] = "1" * 64
            common.write_json(marker, done)
            destination = run / "exp01_qc"
            for relative in ("settings.json", "report.md", "tables/failed.csv",
                             "tables/exceptions.csv"):
                path = destination / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic", encoding="utf-8")
            common.finish_experiment(run, destination, {"status": "passed"})
            refreshed = common.read(marker)
            self.assertEqual(refreshed["code"], done["code"])
            self.assertEqual(refreshed["code"][0]["sha256"], "1" * 64)
            self.assertEqual(common.read(run / "progress.json")["resume_command"],
                             f"python -m src.profile_experiments exp02 {run}")

    def test_completion_marker_refresh_rejects_changed_config(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder))
            common.write_json(run / "config.json", {"seed": 60})
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                common.finish_experiment(run, run / "exp01_qc", {"status": "passed"})

    def test_next_command_uses_done_markers_in_experiment_order(self):
        progress = {"completed": ["exp11_layout", "exp01_qc"]}
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            for name in ("exp11_layout", "exp01_qc"):
                common.write_json(run / name / "done.json", {"status": "passed"})
            common._update_resume_command(progress, run)
            self.assertEqual(progress["next_experiment"], "exp02_geometry")
            self.assertEqual(progress["completed"], ["exp11_layout", "exp01_qc"])
            for name in common.EXPERIMENT_ORDER:
                common.write_json(run / name / "done.json", {"status": "passed"})
            common._update_resume_command(progress, run)
            self.assertIsNone(progress["next_experiment"])
            self.assertEqual(progress["resume_command"],
                             f"python -m src.profile_index finalize {run}")


    def test_experiment_specific_non_numerical_functions_are_scoped(self):
        current = common.digest(Path(common.__file__).parent / "profile_spatial.py")
        review = {
            "experiment": "exp05_topology", "module": "profile_spatial.py",
            "recorded_sha256": "2" * 64, "current_sha256": current,
            "status": "reviewed_no_numerical_change",
            "changed_functions": ["run11"],
            "evidence": "Synthetic review: EXP11 entry point cannot alter EXP05 topology",
        }
        dependencies = common.CODE_DEPENDENCIES["exp05_topology"]
        data = {"code": [
            {"path": name, "sha256": common.digest(Path(common.__file__).parent / name)}
            for name in sorted(dependencies - {"profile_spatial.py"})
        ] + [{"path": "profile_spatial.py", "sha256": "2" * 64}]}
        relevant, unrelated, reviewed = common._verify_code(
            data, "exp05_topology", [review])
        self.assertEqual(relevant, [])
        self.assertEqual(len(reviewed), 1)
        relevant, unrelated, reviewed = common._verify_code(
            data, "exp11_layout", [review])
        self.assertEqual(len(relevant), 1)
        self.assertEqual(reviewed, [])

    def test_topology_cannot_review_a_real_topology_function(self):
        current = common.digest(Path(common.__file__).parent / "profile_spatial.py")
        review = {
            "experiment": "exp05_topology", "module": "profile_spatial.py",
            "recorded_sha256": "2" * 64, "current_sha256": current,
            "status": "reviewed_no_numerical_change",
            "changed_functions": ["run05"],
            "evidence": "This attestation must be rejected because run05 is numerical",
        }
        dependencies = common.CODE_DEPENDENCIES["exp05_topology"]
        data = {"code": [
            {"path": name, "sha256": common.digest(Path(common.__file__).parent / name)}
            for name in sorted(dependencies - {"profile_spatial.py"})
        ] + [{"path": "profile_spatial.py", "sha256": "2" * 64}]}
        relevant, unrelated, reviewed = common._verify_code(
            data, "exp05_topology", [review])
        self.assertEqual(len(relevant), 1)
        self.assertEqual(reviewed, [])


if __name__ == "__main__":
    unittest.main()
