"""Command-line entry for verified training-page handwriting profile runs."""
import argparse
from pathlib import Path

from .profile_common import initialize, resume, read, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("init", "adopt", "resume", "baseline"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/meso_profile_v1.json"))
    args = parser.parse_args()
    if args.command in ("init", "adopt"):
        if args.source is None:
            args.source = Path(read(args.config)["source"])
        initialize(args.source, args.run, read(args.config), adopt=args.command == "adopt")
    elif args.command == "baseline":
        from .profile_baseline import run as baseline
        baseline(args.run)
    else:
        resume(args.run)


if __name__ == "__main__":
    main()
