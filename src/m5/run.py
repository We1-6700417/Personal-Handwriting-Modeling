"""Training-only M5 entry point."""
import argparse
import importlib
import json
import re
import sys
import traceback
from pathlib import Path

from .io import (BASE, CONFIG, STAGES, checked, digest, initialize, load, now,
                 require, save, snapshot)

MODULES = dict(reliability="reliability", matching="matching", exp15="functional",
               exp17="directions", exp16="primitives", exp18="turns", exp19="width",
               exp20="spectrum", exp21="layout", exp22="effects")


def dispatch(args):
    root = args.root
    if args.action == "init":
        return initialize(root, args.base, args.config, args.parent)
    src = load(root / "source.json")
    checked(CONFIG, src["config"])
    checked(root / "config.json", src["config"])
    preflight = load(root / "checks/init.json")
    require(preflight["passed"], "init incomplete")
    for name, sha in preflight["inputs"].items():
        checked(root / "inputs" / name, sha)
    progress = load(root / "progress.json")
    if args.action not in ("pilot", "run"):
        from .audit import audit
        return audit(args)
    stages = {exp.split("_")[0]: s for s, names in STAGES.items() for exp in names}
    stages.update(reliability="A", matching="A")
    stage = stages[args.experiment] if args.experiment else args.stage
    require(stage and list(STAGES)[:len(progress["sealed"])] == progress["sealed"]
            and list(STAGES)[len(progress["sealed"])] == stage, "stage order")
    for key, module in MODULES.items():
        if stages[key] != stage or args.experiment and key != args.experiment:
            continue
        pilot = args.action == "pilot"
        marker = root / "checkpoints" / key / (args.action + "_complete.json")
        if marker.exists():
            checked(Path("src/m5") / (module + ".py"), load(marker)["module_sha256"])
            continue
        if not pilot:
            require((marker.parent / "pilot_complete.json").is_file(), "pilot required")
        meta = snapshot(root, key)
        meta.update(start=now(), config=src["config"], inputs=digest(root / "checks/init.json"),
                    module_sha256=digest(Path("src/m5") / (module + ".py")))
        run = importlib.import_module("." + module, __package__).run
        if stage == "A":
            run(root, pilot=pilot)
        else:
            run(root, BASE, pilot=pilot)
        save(marker, dict(meta, finished=now()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices="init pilot run resume seal finalize verify".split())
    p.add_argument("root", type=Path)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--experiment", choices=MODULES)
    p.add_argument("--parent")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args()
    root = args.root
    require(root.parent.resolve() == Path("outputs/meso_m5_v1").resolve()
            and re.fullmatch(r"\d{8}_\d{6}", root.name) and not root.is_symlink(), "unsafe root")
    require(Path(sys.executable) == Path(r"C:\Users\w1857\miniconda3\envs\handwriting\python.exe"),
            "handwriting interpreter required")
    if args.action == "init":
        require(not root.exists(), "existing run")
    info = dict(start=now(), cwd=str(Path.cwd()), command=sys.orig_argv, exit_code=1)
    try:
        dispatch(args)
        info["exit_code"] = 0
    except BaseException:
        info["error"] = traceback.format_exc()
        raise
    finally:
        if (root / "logs").exists() and args.action not in ("verify", "resume"):
            info.update(end=now(), log="logs/commands.jsonl")
            with (root / "logs/commands.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(info, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
