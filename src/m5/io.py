"""M5 immutable input checks, training data boundary and atomic manifests."""
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path

import numpy as np

BASE = Path("outputs/meso_profile_v1/20261231_011500")
FROZEN = Path("data/meso_v2h")
CONFIG = Path("configs/meso_m5_v1.json")
PAGES = tuple(f"MESO_{i:03d}" for i in range(1, 23) if i not in {7, 11, 14, 16, 19})
STAGES = dict(A=["a_reliability"], B=["exp15_fpca", "exp17_direction"],
              C=["exp16_primitives", "exp18_turns"],
              D=["exp19_width", "exp20_spectrum", "exp21_layout"], E=["exp22_effects"])


def now():
    return datetime.now().astimezone().isoformat()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def write_csv(path, data, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fields or list(data[0]))
        out.writeheader()
        out.writerows(data)


def checked(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch: {path}")


def truth(x):
    return {"True": True, "False": False, "1": True, "0": False}[str(x)]


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf8").strip()


def snapshot(root, tag):
    files = sorted([*Path("src").rglob("*.py"), *Path("tests").glob("test_m5*.py"),
                    CONFIG, Path("docs/M5数学特征研究技术路线.md")])
    hashes = {p.as_posix(): digest(p) for p in files if p.name != "experiment.py"}
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    folder = root / "source_snapshots" / key
    for name, sha in hashes.items():
        target = folder / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, target)
        checked(target, sha)
    save(folder / "manifest.json", hashes)
    return dict(snapshot=key, tag=tag, head=git("rev-parse", "HEAD"))


def check_ids(data):
    ids = {x["sample_id"]: x for x in data}
    require(len(ids) == len(data), "duplicate sample")
    for k, x in ids.items():
        require(x["page_id"] in PAGES and x["split"] == "train" and
                k.startswith(x["page_id"] + "_") and Path(k).name == k, k)
    return ids


def source_check(base):
    from src.profile_profile import verify_lock
    cfg = load(CONFIG)
    require(base.resolve() == BASE.resolve(), "unexpected base")
    for name, sha in cfg["pins"].items():
        checked(FROZEN / name if name == "checkpoint.json" else base / name, sha)
    state = verify_lock(base)
    require(state["locked_file_count"] == 497 and not state["validation_executed"], "lock")
    index = load(base / "index.json")
    require(index["git"]["head"].startswith("0f9ddf1") and len(index["experiments"]) == 13, "source")
    checks = {x["path"]: x["sha256"] for x in index["files"]}
    for x in index["experiments"]:
        checks[x["marker"]] = x["marker_sha256"]
        require(load(base / x["marker"])["status"] == "passed", x["marker"])
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda k: checked(base / k, checks[k]), checks))
    return checks


def training_masks(ids):
    from src.mathreview import decode
    files = load(FROZEN / "checkpoint.json")["files"]
    seen = set()
    for pid in PAGES:
        name = pid + ".json"
        checked(FROZEN / name, files[name])
        page = load(FROZEN / name)
        require(page["page"]["page_id"] == pid and page["page"]["split"] == "train", pid)
        for s in page["samples"]:
            k = s["sample_id"]
            m = ids[k]
            require(k not in seen and s["annotation_status"] == "verified" and
                    s["page_id"] == pid and s["character_label"] == m["label"] and
                    s["character_type"] == m["character_type"] and s["split"] == "train" and
                    s["bounding_box"] == json.loads(m["bounding_box"]), k)
            seen.add(k)
            yield k, decode(s)
    require(seen == set(ids), "incomplete masks")


def compare_mask(pair):
    sid, mask = pair
    for exp in ["baseline", "exp03_fourier"]:
        with np.load(BASE / exp / "arrays" / (sid + ".npz"), allow_pickle=False) as f:
            require(np.array_equal(mask, f["mask"]), sid)


def initialize(root, base, config, parent=None):
    require(config.resolve() == CONFIG.resolve(), "configuration")
    root.mkdir(parents=True, exist_ok=False)
    for d in ["inputs", "logs", "tmp", "reports", "checks", "checkpoints"]:
        (root / d).mkdir()
    shutil.copyfile(config, root / "config.json")
    save(root / "run.json", dict(run_id=root.name, start=now(), pages=PAGES, seed=59))
    save(root / "environment.json", dict(python=sys.executable, version=sys.version,
         platform=platform.platform(), packages={d.name: d.version for d in distributions()}))
    save(root / "source.json", dict(base=base.as_posix(), parent=parent, source_head="0f9ddf1",
         pins=load(config)["pins"], config=digest(config), **snapshot(root, "init")))
    checks = source_check(base)
    inp = root / "inputs"
    write_csv(inp / "checksums.csv", [dict(path=k, sha256=v) for k, v in checks.items()])
    shutil.copyfile(base / "inputs/train_ids.csv", inp / "train_ids.csv")
    ids = check_ids(rows(inp / "train_ids.csv"))
    require(len(ids) == 5561 and len({x["label"] for x in ids.values()}) == 615 and
            sorted({x["page_id"] for x in ids.values()}) == list(PAGES), "scope")
    write_csv(inp / "folds.csv", [dict(fold=p, evaluation=p, training=" ".join(q for q in PAGES if q != p))
                                  for p in PAGES])
    old = base / "exp14_profile"
    for name, count, usable in [("sample", 5561, None), ("branch", 57559, 24351), ("ring", 15282, 15242)]:
        path = old / "tables" / f"{name}_index.csv"
        data = rows(path)
        require(len(data) == count and len({(x["sample_id"], x.get(name+"_id")) for x in data}) == count, name)
        for x in data:
            m = ids[x["sample_id"]]
            require(all(m[k] == x[k] for k in ("label", "page_id", "split", "character_type")), str(x))
            for k, v in x.items():
                if k.endswith("array_path") and v:
                    require(v in checks and Path(v).stem == x["sample_id"], v)
        if usable:
            require(sum(truth(x["profile_usable"]) for x in data) == usable, name)
            shutil.copyfile(path, inp / f"{name}_map.csv")
        else:
            order = [x["sample_id"] for x in sorted(data, key=lambda y: int(y["row_index"]))]
    with np.load(old / "arrays/vectors.npz") as a, np.load(old / "arrays/missing_mask.npz") as b:
        require(a["values"].shape == (5561, 191) and b["missing"].sum() == 77382 and
                np.array_equal(np.isnan(a["values"]), b["missing"]) and
                a["sample_ids"].tolist() == b["sample_ids"].tolist() == order and
                a["feature_names"].tolist() == b["feature_names"].tolist(), "vectors")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(compare_mask, training_masks(ids)))
    save(root / "checks/init.json", dict(files=len(checks), exact_masks=len(ids), passed=True,
         inputs={p.name: digest(p) for p in inp.glob("*.csv")}))
    (root / "reports/handoff.md").write_text(f"# M5 {root.name}\n\n预检通过，下一步 A 试跑。\n", encoding="utf8")
    save(root / "progress.json", dict(sealed=[], next="pilot A"))
