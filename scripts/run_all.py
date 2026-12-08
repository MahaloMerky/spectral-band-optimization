"""Run every search and experiment after the statistics exist, in order.

Steps (each skipped if its output already exists, unless --force):
  1. Exact search and merge: every fold and all scenes for k in --k-every
     (default 3), and any --k-split on the --split-fold only. Searches resume from
     their saved chunks, so an interrupted run can simply be started again.
  2. Sensor comparison for all scenes and every fold: OLI, and Landsat Next
     once configs/landsat_next_bands.csv is filled in.
  3. Cirrus sensitivity run: statistics that keep the 1.35-1.42 um window, the
     exact search on them, and OLI with its cirrus band.
  4. Heuristics (SFS, SFFS, mRMR, group lasso, SA, GA) on all scenes.
  5. Classifier check on held-out scenes.
  6. Differentiable sensor design.
  7. Throughput benchmark (RQ4): the CPU at each of --benchmark-threads, and
     also the GPU if --device is not cpu and PyTorch sees one.
  8. Paper figures and tables.

    python scripts/run_all.py --data D:/bandopt-data/screened --device cpu

--data is the folder holding processed/pixels.npz and processed/stats/;
results go to <data>/results/.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(arguments, log):
    command = [sys.executable, "-u", *map(str, arguments)]
    print(f"\n$ {' '.join(command[2:])}", flush=True)
    with log.open("a") as file:
        file.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command[2:])}\n")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        sys.exit(f"Step failed with exit code {result.returncode}: {' '.join(command[2:])}")


def has_band_rows(path):
    """Return True if a band-edge CSV exists and lists at least one band."""
    if not Path(path).exists():
        return False
    with open(path, newline="") as file:
        lines = [line for line in file if line.strip() and not line.lstrip().startswith("#")]
    return len(list(csv.DictReader(lines))) > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="For the exact search: auto, cuda or cpu")
    parser.add_argument("--k-every", type=int, nargs="+", default=[3], help="k searched on every fold")
    parser.add_argument("--k-split", type=int, nargs="*", default=[], help="k searched on one fold only")
    parser.add_argument("--split-fold", default="fold0")
    parser.add_argument("--heuristic-k", type=int, nargs="+", default=[3])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["exact", "sensors", "cirrus", "heuristics", "classifiers", "differentiable",
                                 "benchmark", "figures"])
    parser.add_argument("--landsat-next-bands", type=Path, default=ROOT / "configs" / "landsat_next_bands.csv")
    parser.add_argument("--benchmark-threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--force", action="store_true", help="Redo steps whose outputs exist")
    args = parser.parse_args()

    stats_dir = args.data / "processed" / "stats"
    pixels = args.data / "processed" / "pixels.npz"
    results = args.data / "results"
    results.mkdir(parents=True, exist_ok=True)
    log = results / "run_all.log"
    stats_names = ["all"] + sorted(p.stem.replace("stats_", "") for p in stats_dir.glob("stats_fold*.npz"))
    if not (stats_dir / "stats_all.npz").exists():
        sys.exit(f"No statistics in {stats_dir}; run compute_stats.py first")

    def todo(path):
        return args.force or not Path(path).exists()

    if "exact" not in args.skip:
        jobs = [(name, k) for k in args.k_every for name in stats_names]
        jobs += [(args.split_fold, k) for k in args.k_split]
        for name, k in jobs:
            out = results / f"exact_{name}" / f"k{k}"
            stats = stats_dir / f"stats_{name}.npz"
            if todo(out / "top_subsets.csv"):
                run(["scripts/exact_search.py", "--stats", stats, "--k", k, "--out", out, "--device", args.device], log)
                run(["scripts/merge_exact.py", out, "--stats", stats], log)

    max_k = max(args.k_every + args.k_split)
    if "sensors" not in args.skip:
        landsat_next = has_band_rows(args.landsat_next_bands)
        if not landsat_next:
            print(f"\n{args.landsat_next_bands} has no bands yet; Landsat Next skipped.")
        for name in stats_names:
            common = ["--stats", stats_dir / f"stats_{name}.npz", "--exact-dir", results / f"exact_{name}",
                      "--max-k", max_k]
            out = results / f"sensors_{name}.csv"
            if todo(out):
                run(["scripts/evaluate_sensors.py", *common, "--out", out], log)
            out = results / f"sensors_landsat_next_{name}.csv"
            if landsat_next and todo(out):
                run(["scripts/evaluate_sensors.py", *common, "--sensor", "landsat-next",
                     "--band-edges", args.landsat_next_bands, "--out", out], log)

    if "cirrus" not in args.skip:
        cirrus_stats = args.data / "processed" / "stats_cirrus"
        if todo(cirrus_stats / "stats_all.npz"):
            run(["scripts/compute_stats.py", "--pixels", pixels, "--out", cirrus_stats, "--folds", 0,
                 "--cirrus-run"], log)
        for k in args.k_every:
            out = results / "exact_cirrus_all" / f"k{k}"
            if todo(out / "top_subsets.csv"):
                run(["scripts/exact_search.py", "--stats", cirrus_stats / "stats_all.npz", "--k", k,
                     "--out", out, "--device", args.device], log)
                run(["scripts/merge_exact.py", out, "--stats", cirrus_stats / "stats_all.npz"], log)
        if todo(results / "sensors_cirrus_all.csv"):
            run(["scripts/evaluate_sensors.py", "--stats", cirrus_stats / "stats_all.npz", "--cirrus",
                 "--exact-dir", results / "exact_cirrus_all", "--max-k", max_k,
                 "--out", results / "sensors_cirrus_all.csv"], log)

    if "heuristics" not in args.skip and todo(results / "heuristics_all.csv"):
        run(["scripts/run_heuristics.py", "--stats", stats_dir / "stats_all.npz", "--pixels", pixels,
             "--k", *args.heuristic_k, "--seeds", args.seeds, "--exact-dir", results / "exact_all",
             "--out", results / "heuristics_all.csv"], log)

    if "classifiers" not in args.skip and todo(results / "classifiers.csv"):
        run(["scripts/evaluate_classifiers.py", "--pixels", pixels, "--stats-dir", stats_dir,
             "--results-dir", results, "--k", *args.k_every, "--out", results / "classifiers.csv"], log)

    if "differentiable" not in args.skip and todo(results / "differentiable.csv"):
        device = "cuda" if args.device == "cuda" else "cpu"
        run(["scripts/train_differentiable.py", "--pixels", pixels, "--stats-dir", stats_dir,
             "--k", *args.k_every, "--seeds", 3, "--device", device, "--out", results / "differentiable.csv"], log)

    if "benchmark" not in args.skip and todo(results / "benchmark.csv"):
        import numpy as np
        import torch

        n_bands = int(np.load(stats_dir / "stats_all.npz")["mu"].shape[1])
        common = ["--k", *args.k_every, "--bands", n_bands, "--log", results / "benchmark.csv"]
        if args.force and (results / "benchmark.csv").exists():
            (results / "benchmark.csv").unlink()
        if args.device != "cpu" and torch.cuda.is_available():
            run(["scripts/benchmark.py", "--device", "cuda", *common], log)
        for threads in args.benchmark_threads:
            run(["scripts/benchmark.py", "--device", "cpu", "--threads", threads, *common], log)

    if "figures" not in args.skip:
        run(["scripts/make_figures.py", "--pixels", pixels, "--stats-dir", stats_dir,
             "--results-dir", results, "--k", *args.k_every, *args.k_split], log)
    print(f"\nAll steps done. Results in {results}; log in {log}")


if __name__ == "__main__":
    main()
