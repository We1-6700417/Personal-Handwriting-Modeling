"""Dispatch individual experiments without overwriting previous results."""
import argparse
from pathlib import Path


def main():
    run = None
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.experiment == "baseline":
        from .profile_baseline import run
    elif args.experiment == "exp01":
        from .profile_qc import run
    elif args.experiment == "exp02":
        from .profile_geometry import run
    elif args.experiment in ("exp03", "exp04"):
        from .profile_fourier import run03, run04
        run = run03 if args.experiment == "exp03" else run04
    elif args.experiment == "exp05":
        from .profile_spatial import run05
        run = run05
    elif args.experiment == "exp06":
        from .profile_local import run06
        run = run06
    elif args.experiment in ("exp07", "exp08", "exp09"):
        from .profile_local import run07, run08, run09
        run = {"exp07": run07, "exp08": run08, "exp09": run09}[args.experiment]
    elif args.experiment == "exp10":
        from .profile_curve_families import run as run10
        run = run10
    elif args.experiment == "exp11":
        from .profile_spatial import run11
        run = run11
    elif args.experiment == "exp12":
        from .profile_repeatability import run as run12
        run = run12
    elif args.experiment == "exp14":
        from .profile_profile import run as run14
        run = run14
    else:
        raise ValueError(f"unknown or unimplemented experiment {args.experiment}")
    run(args.run)


if __name__ == "__main__":
    main()
