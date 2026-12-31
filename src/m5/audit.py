"""Stage sealing, resume, final indexing and read-only verification for M5."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

from .io import CONFIG, STAGES, digest, load, now, require, save


EXPERIMENTS = {
    "A": ["a_reliability"],
    "B": ["exp15_fpca", "exp17_direction"],
    "C": ["exp16_primitives", "exp18_turns"],
    "D": ["exp19_width", "exp20_spectrum", "exp21_layout"],
    "E": ["exp22_effects"],
}


def _next(progress):
    sealed = progress["sealed"]
    for stage in STAGES:
        if stage not in sealed:
            return stage
    return None


def _run_tests(root, stage):
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    n = len(list(logs.glob(f"tests_stage{stage}_*.log"))) + 1
    path = logs / f"tests_stage{stage}_{n:02d}.log"
    with path.open("w", encoding="utf8") as f:
        proc = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                              stdout=f, stderr=subprocess.STDOUT)
    require(proc.returncode == 0, f"tests failed: {path}")
    text = path.read_text(encoding="utf8", errors="replace")
    m = re.search(r"Ran (\d+) tests?", text)
    require(m, "test count missing")
    return dict(log=path.relative_to(root).as_posix(), tests=int(m.group(1)),
                sha256=digest(path))


def _visual(root, stage):
    path = root / "checks" / f"{stage}.json"
    if not path.exists():
        return None
    return load(path)


def _experiment_complete(root, exp):
    folder = root / exp
    if not folder.is_dir():
        return False
    required = ["settings.json", "checks.json", "report.md", "tables/failed.csv",
                "tables/exceptions.csv", "tables/coverage.csv"]
    if not all((folder / name).is_file() for name in required):
        return False
    for png in folder.rglob("*.png"):
        if not png.with_suffix(".json").is_file():
            return False
    return True


def _hash_tree(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]
    with ThreadPoolExecutor(8) as pool:
        hashes = list(pool.map(digest, files))
    return {p.relative_to(folder).as_posix(): h for p, h in zip(files, hashes)}


def seal(args):
    root, stage = args.root, args.stage
    require(stage in STAGES, "stage required")
    progress = load(root / "progress.json")
    require(_next(progress) == stage, f"stage order: next {_next(progress)}")
    for exp in EXPERIMENTS[stage]:
        require(_experiment_complete(root, exp), f"incomplete {exp}")
    visual = _visual(root, stage)
    require(visual and visual.get("status") == "passed", "native visual review missing")
    tests = _run_tests(root, stage)
    for exp in EXPERIMENTS[stage]:
        done = root / exp / "done.json"
        if not done.exists():
            files = _hash_tree(root / exp)
            save(done, dict(status="passed", finished=now(), files=files,
                            config=digest(root / "config.json"),
                            source=load(root / "source.json")["snapshot"]))
    progress["sealed"].append(stage)
    progress["next"] = _next(progress)
    progress[f"{stage}_tests"] = tests
    progress[f"{stage}_visual"] = visual
    save(root / "progress.json", progress)
    save(root / "checks" / f"{stage}_seal.json",
         dict(stage=stage, sealed=now(), tests=tests, visual=visual))
    print(json.dumps(dict(stage=stage, next=progress["next"], tests=tests), ensure_ascii=False))


def resume(args):
    root = args.root
    src = load(root / "source.json")
    require(digest(root / "config.json") == src["config"], "config drift")
    init = load(root / "checks/init.json")
    require(init["passed"], "init incomplete")
    for name, sha in init["inputs"].items():
        require(digest(root / "inputs" / name) == sha, f"input drift {name}")
    progress = load(root / "progress.json")
    print(json.dumps(progress, ensure_ascii=False, indent=2))


def finalize(args):
    root = args.root
    progress = load(root / "progress.json")
    require(progress["sealed"] == list(STAGES), "all stages must be sealed")
    require(not (root / "index.json").exists(), "already finalized")
    validation = root / "validation"
    validation.mkdir(exist_ok=False)
    locked = []
    for exp in EXPERIMENTS["E"]:
        locked.extend(p for p in (root / exp).rglob("*") if p.is_file())
    for name in ["reports/profile.md", "reports/limitations.md", "reports/handoff.md",
                 "config.json", "source.json", "inputs/train_ids.csv", "inputs/checksums.csv"]:
        locked.append(root / name)
    for stage in STAGES:
        p = root / "checks" / f"{stage}.json"
        if p.exists():
            locked.append(p)
    rows = [dict(path=p.relative_to(root).as_posix(), sha256=digest(p), bytes=p.stat().st_size)
            for p in sorted(set(locked))]
    with (validation / "locked_files.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "sha256", "bytes"])
        w.writeheader()
        w.writerows(rows)
    claims = load(root / "exp22_effects/claims.json") if (root / "exp22_effects/claims.json").exists() else {}
    plan = dict(version="M5-1.0", created=now(), validation_executed=False,
                training_pages=list(load(root / "run.json")["pages"]),
                holdout_pages=["MESO_007", "MESO_011", "MESO_014", "MESO_016", "MESO_019"],
                candidates=claims, config_sha256=digest(root / "config.json"),
                source_sha256=digest(root / "source.json"),
                lock_files_sha256=digest(validation / "locked_files.csv"),
                rules="Future validation must use these frozen candidates and parameters.")
    save(validation / "validation_plan.json", plan)
    save(validation / "lock.json",
         dict(locked_file_count=len(rows), validation_executed=False,
              locked_files_sha256=digest(validation / "locked_files.csv"),
              plan_sha256=digest(validation / "validation_plan.json")))
    files = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if rel.parts[0] in {"tmp", "logs"} or rel.as_posix() in {
                "index.json", "progress.json", "validation/lock.json"} or "__pycache__" in rel.parts:
            continue
        files[rel.as_posix()] = dict(sha256=digest(p), bytes=p.stat().st_size)
    save(root / "index.json", dict(version="M5-1.0", generated=now(),
         status="m5_training_locked_not_validated", files=files,
         file_count=len(files), validation_executed=False))
    print(json.dumps(dict(files=len(files), locked=len(rows)), ensure_ascii=False))


def verify(args):
    root = args.root
    index = load(root / "index.json")
    require(index["status"] == "m5_training_locked_not_validated", "status")
    for rel, meta in index["files"].items():
        p = root / rel
        require(p.is_file() and digest(p) == meta["sha256"], rel)
    lock = load(root / "validation/lock.json")
    require(not lock["validation_executed"], "validation executed")
    with (root / "validation/locked_files.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == lock["locked_file_count"], "lock count")
    for row in rows:
        require(digest(root / row["path"]) == row["sha256"], row["path"])
    print(json.dumps(dict(files=len(index["files"]), locked=len(rows), status="verified")))


def audit(args):
    {"resume": resume, "seal": seal, "finalize": finalize, "verify": verify}[args.action](args)
