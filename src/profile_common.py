"""Input verification, provenance and checkpoint helpers for profile experiments."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime
from importlib.metadata import version

import cv2
import numpy as np
import scipy
import skimage
import sklearn
import PIL
import matplotlib

EXPECTED_CHECKPOINT = "76af032846b888a71c86fa332123319d87a039cf418b37e9698f3637c1625484"
EXPECTED_SAMPLES = 7407
EXPECTED_TRAIN = 5561
HOLDOUT = {"MESO_007", "MESO_011", "MESO_014", "MESO_016", "MESO_019"}
EXPERIMENTS = {
    "exp01_qc", "exp02_geometry", "exp03_fourier", "exp04_spectrum",
    "exp05_topology", "exp06_curvature", "exp07_orientation",
    "exp08_bending", "exp09_width", "exp10_curves", "exp11_layout",
    "exp12_fusion", "exp14_profile",
}
EXPERIMENT_ORDER = tuple(sorted(EXPERIMENTS))

# Only modules that can change an experiment's numerical result are relevant
# when assessing code drift.  Other recorded profile modules are still checked,
# but their changes are reported separately and do not invalidate this stage.
CODE_DEPENDENCIES = {
    name: {"profile_common.py", *modules}
    for name, modules in {
        "exp01_qc": {"profile_qc.py"},
        "exp02_geometry": {"profile_geometry.py"},
        "exp03_fourier": {"profile_fourier.py", "profile_contour.py"},
        "exp04_spectrum": {"profile_fourier.py", "profile_contour.py"},
        "exp05_topology": {"profile_spatial.py", "profile_topology.py"},
        "exp06_curvature": {"profile_local.py", "profile_curves.py"},
        "exp07_orientation": {"profile_local.py", "profile_curves.py"},
        "exp08_bending": {"profile_local.py", "profile_curves.py"},
        "exp09_width": {"profile_local.py", "profile_curves.py"},
        "exp10_curves": {"profile_curve_families.py"},
        "exp11_layout": {"profile_spatial.py", "profile_topology.py"},
        "exp12_fusion": {"profile_repeatability.py"},
        "exp14_profile": {"profile_profile.py", "profile_repeatability.py"},
    }.items()
}
DIRECT_DEPENDENTS = {
    "exp01_qc": {"exp02_geometry", "exp03_fourier", "exp11_layout", "exp12_fusion"},
    "exp02_geometry": {"exp12_fusion"},
    "exp03_fourier": {"exp04_spectrum", "exp05_topology"},
    "exp04_spectrum": {"exp12_fusion"},
    "exp05_topology": {"exp06_curvature", "exp11_layout", "exp12_fusion"},
    "exp06_curvature": {"exp07_orientation", "exp08_bending", "exp09_width",
                        "exp10_curves", "exp12_fusion"},
    "exp07_orientation": {"exp12_fusion"},
    "exp08_bending": {"exp10_curves", "exp12_fusion"},
    "exp09_width": {"exp12_fusion"},
    "exp10_curves": {"exp12_fusion"},
    "exp11_layout": {"exp12_fusion"},
    "exp12_fusion": {"exp14_profile"},
    "exp14_profile": set(),
}
NON_NUMERICAL_FUNCTION_ALLOWLIST = {
    "profile_common.py": {
        "resume", "finish_experiment", "_update_resume_command",
        "_verify_artifact", "_downstream", "_verify_code",
    },
}
# A function may be numerical for one experiment and only a later-stage
# entry point for another.  Keep those cases experiment-specific.
EXPERIMENT_NON_NUMERICAL_FUNCTIONS = {
    ("exp05_topology", "profile_spatial.py"): {"run11"},
    ("exp06_curvature", "profile_local.py"): {
        "plot_frenet", "run06", "run07", "run08", "run09",
    },
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def table(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def git_state():
    def output(*args):
        try:
            return subprocess.check_output(["git", *args], text=True,
                                           encoding="utf-8", stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"head": output("rev-parse", "HEAD"), "status": output("status", "--short")}


def environment():
    packages = {}
    for name in ("opencv-python-headless", "numpy", "scipy", "scikit-image",
                 "scikit-learn", "Pillow", "matplotlib"):
        packages[name] = version(name)
    return {
        "python_executable": sys.executable, "python": platform.python_version(),
        "platform": platform.platform(), "packages": packages,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "skimage": skimage.__version__, "sklearn": sklearn.__version__,
        "Pillow": PIL.__version__, "matplotlib": matplotlib.__version__,
    }


def file_record(path, root, role, source=""):
    path = Path(path)
    return {"path": path.relative_to(root).as_posix(), "role": role,
            "source": source, "bytes": path.stat().st_size, "sha256": digest(path)}


def verify_release(source):
    source = Path(source)
    checkpoint_path = source / "checkpoint.json"
    actual = digest(checkpoint_path)
    if actual != EXPECTED_CHECKPOINT:
        raise ValueError("checkpoint mismatch")
    checkpoint = read(checkpoint_path)
    for name, expected in checkpoint["files"].items():
        if digest(source / name) != expected:
            raise ValueError(f"frozen file mismatch: {name}")
    if checkpoint["samples"] != EXPECTED_SAMPLES:
        raise ValueError("sample count")
    checksums = [file_record(source / name, source, "frozen", checkpoint["files"][name])
                 for name in sorted(checkpoint["files"])]
    checksums.append(file_record(checkpoint_path, source, "checkpoint", actual))
    pages, ids, metadata = [], [], []
    held = set()
    for number in range(1, 23):
        pid = f"MESO_{number:03d}"
        data = read(source / f"{pid}.json")
        page = data["page"]
        if page["page_id"] != pid or page["split"] not in ("train", "test"):
            raise ValueError(pid)
        if page["split"] == "test" and pid not in HOLDOUT:
            raise ValueError(f"unexpected holdout {pid}")
        if page["split"] == "train" and pid in HOLDOUT:
            raise ValueError(f"split leakage {pid}")
        if digest(Path(page["image_path"])) != page["sha256"]:
            raise ValueError(f"source image mismatch {pid}")
        samples = data["samples"]
        if any(row["annotation_status"] != "verified" for row in samples):
            raise ValueError(f"unverified sample {pid}")
        pages.append({"page_id": pid, "split": page["split"],
                      "width": page["width"], "height": page["height"],
                      "image_sha256": page["sha256"],
                      "samples": len(samples)})
        if page["split"] == "train":
            for row in samples:
                if row["sample_id"] in ids:
                    raise ValueError(f"duplicate ID {row['sample_id']}")
                ids.append(row["sample_id"])
                metadata.append({"sample_id": row["sample_id"], "page_id": pid,
                                 "label": row["character_label"],
                                 "character_type": row["character_type"],
                                 "split": row["split"], "bounding_box": row["bounding_box"]})
        else:
            # Only IDs are checked for uniqueness. No holdout feature or image analysis.
            for row in samples:
                if row["sample_id"] in ids:
                    raise ValueError(f"duplicate holdout ID {row['sample_id']}")
                held.add(row["sample_id"])
    if len(ids) != EXPECTED_TRAIN or len(held) != EXPECTED_SAMPLES - EXPECTED_TRAIN:
        raise ValueError("training/holdout counts")
    if len(metadata) != len(ids) or set(row["split"] for row in metadata) != {"train"}:
        raise ValueError("training metadata")
    return checkpoint, checksums, pages, metadata


def initialize(source, destination, config, adopt=False):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=adopt)
    for name in ("inputs", "logs", "checks", "reports", "tmp"):
        (destination / name).mkdir(exist_ok=adopt)
    checkpoint, checksums, pages, metadata = verify_release(source)
    table(destination / "inputs/checksums.csv", checksums)
    table(destination / "inputs/pages.csv", pages)
    table(destination / "inputs/train_ids.csv", metadata)
    write_json(destination / "config.json", config)
    counts = Counter(row["character_type"] for row in metadata)
    run = {
        "run_id": destination.name, "created_utc": datetime.now().astimezone().isoformat(),
        "source": str(source), "checkpoint": EXPECTED_CHECKPOINT,
        "train_samples": len(metadata), "train_pages": sorted({r["page_id"] for r in metadata}),
        "holdout_pages_not_analyzed": sorted(HOLDOUT),
        "holdout_metadata_samples": checkpoint["samples"] - len(metadata),
        "train_character_types": dict(counts), "seed": config["seed"],
        "coordinate_origin": "original page upper-left; x right, y down",
        "signed_curve_coordinates": "(x,-y); inverse is (x,-y)",
        "git": git_state(), "environment": environment(),
    }
    write_json(destination / "environment.json", run.pop("environment"))
    write_json(destination / "run.json", run)
    write_json(destination / "progress.json", {
        "last_passed": "input_verification", "failed": [], "completed": [],
        "resume_command": f"python -m src.profile_run resume {destination}",
    })
    write_json(destination / "checks/A.json", {
        "status": "passed", "frozen_files": len(checksums), "train_samples": len(metadata),
        "train_pages": len(run["train_pages"]), "holdout_pages": 5,
        "holdout_features_analyzed": 0, "source_image_hashes_verified": 22,
        "config_sha256": digest(destination / "config.json"),
    })
    print(json.dumps({"run": str(destination), "train": len(metadata),
                      "types": dict(counts)}, ensure_ascii=False))
    return metadata


def prepare_experiment(run, name):
    if name not in EXPERIMENTS:
        raise ValueError(name)
    destination = Path(run) / name
    if destination.exists():
        raise FileExistsError(destination)
    for folder in ("tables", "arrays", "figures") :
        (destination / folder).mkdir(parents=True, exist_ok=False)
    write_json(destination / "settings.json", {
        "experiment": name, "run_id": Path(run).name,
        "config_sha256": digest(Path(run) / "config.json"),
        "started_utc": datetime.now().astimezone().isoformat(),
    })
    return destination


def finish_experiment(run, destination, checks, input_files=()):
    run, destination = Path(run), Path(destination)
    previous = read(destination / "done.json") if (destination / "done.json").is_file() else None
    if previous and previous.get("config_sha256") != digest(run / "config.json"):
        raise ValueError("configuration changed before completion-marker refresh")
    write_json(destination / "checks.json", checks)
    if checks.get("status") != "passed":
        raise ValueError("experiment checks did not pass")
    required = ("settings.json", "report.md", "checks.json",
                "tables/failed.csv", "tables/exceptions.csv")
    missing = [name for name in required if not (destination / name).is_file()]
    if missing:
        raise ValueError(f"missing experiment outputs: {missing}")
    outputs = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and path.name != "done.json":
            outputs.append(file_record(path, run, "experiment_output"))
    inputs = [file_record(path, run, "experiment_input") for path in input_files]
    if previous and previous.get("code"):
        # A native-review annotation must not relabel old numerical output as
        # having been produced by the current source.  A genuine rerun writes a
        # new experiment directory and therefore records fresh code hashes.
        code = previous["code"]
    else:
        code = [{"path": path.name, "sha256": digest(path)}
                for path in sorted((Path(__file__).parent).glob("profile_*.py"))]
    previous_inputs = previous.get("inputs", []) if previous else []
    write_json(destination / "done.json", {
        "status": "passed", "finished_utc": datetime.now().astimezone().isoformat(),
        "config_sha256": digest(run / "config.json"), "inputs": inputs or previous_inputs,
        "outputs": outputs, "code": code, "git": git_state(),
    })
    progress = read(run / "progress.json")
    if destination.name not in progress["completed"]:
        progress["completed"].append(destination.name)
    progress["last_passed"] = destination.name
    _update_resume_command(progress, run)
    write_json(run / "progress.json", progress)
    print(f"finished {destination.name}: {len(outputs)} files")


def record_visual_review(run, experiment, stage, rows, summary):
    """Attach native inspection evidence without changing numerical outputs."""
    run, destination = Path(run), Path(run) / experiment
    if not (destination / "done.json").is_file():
        raise ValueError("experiment must pass before visual review")
    table(run / "checks" / stage / "visual_review.csv", rows)
    checks = read(destination / "checks.json")
    checks["native_visual_review"] = summary
    checks["visual_review_rows"] = len(rows)
    write_json(destination / "checks.json", checks)
    write_json(run / "checks" / f"{stage}.json", {
        "status": summary, "experiment": experiment, "rows": len(rows),
        "evidence": f"checks/{stage}/visual_review.csv"})
    for row in rows:
        path = destination / row["file"]
        provenance = path.with_suffix(".json")
        if provenance.is_file():
            data = read(provenance)
            data["native_visual_review"] = summary
            data["visual_issue"] = row.get("issues", "")
            write_json(provenance, data)
    with (destination / "report.md").open("a", encoding="utf-8") as stream:
        stream.write(f"\n## 原生视觉复核\n\n{summary}。逐项记录见运行目录 `checks/{stage}/visual_review.csv`。\n")
    finish_experiment(run, destination, checks)


def log_command(run, command, code, log=None):
    run = Path(run)
    record = {"time": datetime.now().astimezone().isoformat(), "command": str(command),
              "exit_code": int(code), "log": log}
    with (run / "logs/commands.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def iter_training(run):
    """Yield only whitelisted training masks and verify their identity on every run."""
    from .frozen_analysis import training
    from .mathreview import decode
    run = Path(run)
    metadata = {row["sample_id"]: row for row in read_table(run / "inputs/train_ids.csv")}
    source = Path(read(run / "run.json")["source"])
    seen = set()
    for meta, mask in training(source):
        sid = meta["sample_id"]
        expected = metadata.get(sid)
        if expected is None or sid in seen:
            raise ValueError(f"unexpected training ID {sid}")
        if (expected["page_id"] != meta["page_id"] or
                expected["label"] != meta["character_label"] or
                expected["character_type"] != meta["character_type"] or
                json.loads(expected["bounding_box"]) != meta["bounding_box"] or
                meta["split"] != "train"):
            raise ValueError(f"metadata mismatch {sid}")
        if mask.shape != (meta["bounding_box"][3] - meta["bounding_box"][1],
                          meta["bounding_box"][2] - meta["bounding_box"][0]):
            raise ValueError(f"mask shape {sid}")
        seen.add(sid)
        yield meta, mask
    if seen != set(metadata):
        raise ValueError(f"training IDs not closed: {len(seen)} of {len(metadata)}")


def save_figure(figure, path, provenance):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(figure)
    write_json(path.with_suffix(".json"), provenance)


def _update_resume_command(progress, run):
    """Point to the first experiment without done.json, independent of list order."""
    pending = [name for name in EXPERIMENT_ORDER
               if not (Path(run) / name / "done.json").is_file()]
    if pending:
        command = f"python -m src.profile_experiments {pending[0].split('_')[0]} {Path(run)}"
    else:
        command = f"python -m src.profile_index finalize {Path(run)}"
    progress["resume_command"] = command
    progress["next_experiment"] = pending[0] if pending else None
    return pending


def _verify_artifact(record, run, kind, experiment):
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe {kind[:-1]} path {experiment}: {record['path']}")
    path = Path(run) / relative
    if not path.is_file():
        raise ValueError(f"missing {kind[:-1]} {experiment}: {record['path']}")
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"{kind[:-1]} size changed {experiment}: {record['path']}")
    if digest(path) != record["sha256"]:
        raise ValueError(f"{kind[:-1]} changed {experiment}: {record['path']}")


def _downstream(experiment):
    found = set()
    pending = list(DIRECT_DEPENDENTS[experiment])
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending.extend(DIRECT_DEPENDENTS[current] - found)
    return [name for name in EXPERIMENT_ORDER if name in found]


def _verify_code(data, experiment, reviews=()):
    """Return relevant drift and unrelated changes after checking every record."""
    source = Path(__file__).parent
    recorded = {}
    for record in data.get("code", []):
        name = record["path"]
        if Path(name).name != name or name in recorded:
            raise ValueError(f"invalid or duplicate code record {experiment}: {name}")
        recorded[name] = record
    changed = {}
    for name, record in recorded.items():
        path = source / name
        actual = digest(path) if path.is_file() else None
        if actual != record["sha256"]:
            changed[name] = {"experiment": experiment, "module": name,
                             "recorded_sha256": record["sha256"],
                             "current_sha256": actual}
    relevant, reviewed = [], []
    dependencies = CODE_DEPENDENCIES[experiment]
    for name in sorted(dependencies):
        if name not in recorded:
            relevant.append({"experiment": experiment, "module": name,
                             "recorded_sha256": None,
                             "current_sha256": digest(source / name)
                             if (source / name).is_file() else None,
                             "reason": "code provenance is missing"})
        elif name in changed:
            row = changed[name]
            review = None
            if row.get("reason") != "code provenance is missing":
                allowlist = (NON_NUMERICAL_FUNCTION_ALLOWLIST.get(name, set()) |
                             EXPERIMENT_NON_NUMERICAL_FUNCTIONS.get((experiment, name), set()))
                for candidate in reviews:
                    if any(candidate[key] != expected for key, expected in (
                            ("experiment", experiment), ("module", name),
                            ("recorded_sha256", row["recorded_sha256"]),
                            ("current_sha256", row["current_sha256"]))):
                        continue
                    valid_hashes = all(
                        isinstance(candidate[key], str) and len(candidate[key]) == 64
                        and all(character in "0123456789abcdef"
                                for character in candidate[key])
                        for key in ("recorded_sha256", "current_sha256"))
                    if (candidate["status"] == "reviewed_no_numerical_change"
                            and valid_hashes
                            and set(candidate["changed_functions"]) <= allowlist):
                        review = candidate
                        break
            if review is None:
                relevant.append(row)
            else:
                accepted = dict(row)
                accepted.update(
                    review_status=review["status"],
                    changed_functions=review["changed_functions"],
                    review_evidence=review["evidence"],
                    action="reviewed as non-numerical; exact source hashes bound to review")
                reviewed.append(accepted)
    unrelated = [changed[name] for name in sorted(changed) if name not in dependencies]
    if relevant:
        affected = [experiment] + _downstream(experiment)
        for row in relevant:
            row["affected_experiments"] = affected
            row["action"] = ("recalculate this stage and affected downstream in a new run "
                             "directory; reuse only unaffected verified results")
    return relevant, unrelated, reviewed


def resume(run):
    run = Path(run)
    progress = read(run / "progress.json")
    verified = []
    drift, unrelated, reviewed = [], [], []
    review_path = run / "code_drift_review.json"
    reviews, review_sha256 = [], None
    if review_path.is_file():
        payload = read(review_path)
        reviews = payload.get("reviews") if isinstance(payload, dict) else None
        if not isinstance(reviews, list):
            raise ValueError("code_drift_review.json must contain a reviews list")
        for review in reviews:
            if not isinstance(review, dict):
                raise ValueError("code drift review entries must be objects")
            required = {"experiment", "module", "recorded_sha256", "current_sha256",
                        "status", "changed_functions", "evidence"}
            if not required <= set(review):
                raise ValueError(
                    f"incomplete code drift review: {sorted(required - set(review))}")
            functions = review["changed_functions"]
            if (not isinstance(functions, list) or not functions or
                    any(not isinstance(value, str) or not value for value in functions)):
                raise ValueError(
                    "code drift review changed_functions must be nonempty text")
            if not isinstance(review["evidence"], str) or not review["evidence"].strip():
                raise ValueError("code drift review evidence must be nonempty text")
        review_sha256 = digest(review_path)
    # done.json, rather than directory order or progress ordering, determines
    # completion.  Preserve existing progress entries while repairing omissions.
    for name in progress["completed"]:
        if name not in EXPERIMENTS:
            raise ValueError(f"unknown completed experiment {name}")
        marker = run / name / "done.json"
        if not marker.is_file():
            raise ValueError(f"missing completion marker {name}")
    completed = [name for name in EXPERIMENT_ORDER if (run / name / "done.json").is_file()]
    for name in completed:
        marker = run / name / "done.json"
        data = read(marker)
        if data.get("status") != "passed":
            raise ValueError(f"completion marker is not passed {name}")
        if data["config_sha256"] != digest(run / "config.json"):
            raise ValueError(f"configuration changed {name}")
        for kind in ("inputs", "outputs"):
            for record in data.get(kind, []):
                _verify_artifact(record, run, kind, name)
        relevant, other, accepted = _verify_code(data, name, reviews)
        if relevant:
            drift.extend(relevant)
        else:
            verified.append(name)
        unrelated.extend(other)
        reviewed.extend(accepted)
        if name not in progress["completed"]:
            progress["completed"].append(name)
    progress["code_drift"] = drift
    progress["unrelated_code_changes"] = unrelated
    progress["reviewed_code_drift"] = reviewed
    progress["code_drift_review_sha256"] = review_sha256
    progress["verification_status"] = "blocked_code_drift" if drift else "passed"
    _update_resume_command(progress, run)
    write_json(run / "progress.json", progress)
    result = {"run": str(run), "last_passed": progress["last_passed"],
              "status": progress["verification_status"], "verified": verified,
              "code_drift": drift, "unrelated_code_changes": unrelated,
              "reviewed_code_drift": reviewed,
              "next_experiment": progress["next_experiment"],
              "resume_command": progress["resume_command"],
              "failed": progress["failed"]}
    print(json.dumps(result, ensure_ascii=False))
    if drift:
        modules = ", ".join(sorted({row["module"] for row in drift}))
        raise ValueError(f"code drift in {modules}; {drift[0]['action']}")
    return result
