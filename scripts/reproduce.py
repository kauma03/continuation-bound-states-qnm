"""Recompute data/ from scratch: the generators in the order in which each needs the data of the previous ones.

Each generator skips what is already on disk, so the run can be interrupted and restarted; to recompute a result,
delete its files in data/ first. Rough run times on 10 cores are in README.md (about 8 h in all, most of it for
the branch points).

    python scripts/reproduce.py [--procs N]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# the paths of Tables I and II: (ℓ, path, levels)
FATES = [
    (2, "half-turn:0.3", "0-9"),
    (2, "half-turn:1", "0-9"),
    (2, "half-turn:3", "0-9"),
    (2, "arc:1", "0-9"),
    (2, "half-turn:5", "0-9"),
    (2, "arc:2", "0-9"),
    (2, "deep:10", "0-9"),
    (2, "arc:4", "0-9"),
    (3, "arc:1", "0-12"),
    (4, "arc:1", "0-15"),
    (5, "arc:1", "0-18"),
]


def run(script, *args):
    cmd = [sys.executable, str(HERE/script), *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    procs = sys.argv[sys.argv.index("--procs") + 1] if "--procs" in sys.argv else "10"
    run("qnms.py")
    run("l2_paths.py")
    run("branch_points.py", "--procs", procs)
    for ell, path, levels in FATES:
        run("fates.py", str(ell), path, levels)
    run("zerilli.py")
    run("checks.py")
    run("tables.py")
