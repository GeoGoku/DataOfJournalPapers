"""Serial, portable entry point for the versioned forward research release.

Portable serial driver for quick verification, figure regeneration or the complete experiment campaign. Full mode overwrites results in the working copy.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import argparse, os, subprocess, sys
from pathlib import Path


def main():
    """Run the documented module workflow and write its designated output files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("quick", "figures", "full"), default="quick")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    commands = []
    if args.mode == "full":
        commands += [
            ["-m", "gravity_bodyfit.forward_experiments", "--stage", "all"],
            ["-m", "gravity_bodyfit.accuracy_experiments", "--stage", "all"],
            ["-m", "gravity_bodyfit.accuracy_followup"],
            ["-m", "gravity_bodyfit.publication_experiments", "--stage", "all"],
            ["-m", "gravity_bodyfit.publication_benchmarks"],
            ["-m", "gravity_bodyfit.publication_profiles"],
            ["-m", "gravity_bodyfit.publication_dense_maps"],
        ]
    if args.mode in ("quick", "full"):
        commands += [["-m", "gravity_bodyfit.publication_audit"]]
    if args.mode in ("figures", "full"):
        commands += [["-m", "gravity_bodyfit.publication_figures"]]
    for args in commands:
        print("Running:", " ".join(args), flush=True)
        subprocess.run([sys.executable, *args], cwd=root, env=env, check=True)
    print("Requested reproduction stages passed.", flush=True)


if __name__ == "__main__":
    main()
