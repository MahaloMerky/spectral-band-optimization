"""Check whether the exact optimum depends on bands next to the water-vapour windows.

Bands at a window's edge respond to the amount of water vapour in the air, which
varies between scenes, so an optimum that uses them may partly reflect the
atmosphere rather than the surface. This repeats the exhaustive search with every
candidate within --margin nm of either window removed, and prints the new
optimum next to the original.

    python scripts/window_margin_test.py --stats data/processed/stats/stats_all.npz \
        --k 3 --margin 100
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from bandopt.combinatorics import unrank_subsets
from bandopt.exact import search_rank_range
from bandopt.sensors import WATER_VAPOUR_WINDOWS_NM
from bandopt.separability import jm_from_bhattacharyya


def exact_best(mu, sigma, k):
    n = mu.shape[1]
    result = search_rank_range(mu, sigma, k, 0, math.comb(n, k), 100_000, 10)
    if result.n_failed:
        raise SystemExit(f"{result.n_failed} subsets could not be scored")
    subset = unrank_subsets(result.ranks[:1], n, k)[0].tolist()
    return subset, float(jm_from_bhattacharyya(result.scores[:1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--margin", type=float, nargs="+", default=[100.0], help="nm added on each side")
    args = parser.parse_args()

    stats = np.load(args.stats)
    wavelengths = stats["wavelengths_nm"]
    mu = torch.as_tensor(stats["mu"], dtype=torch.float64)
    sigma = torch.as_tensor(stats["sigma"], dtype=torch.float64)

    for margin in [0.0, *args.margin]:
        keep = np.ones(wavelengths.size, dtype=bool)
        for low, high in WATER_VAPOUR_WINDOWS_NM:
            keep &= ~((wavelengths >= low - margin) & (wavelengths <= high + margin))
        index = np.flatnonzero(keep)
        began = time.perf_counter()
        subset, jm = exact_best(mu[:, index], sigma[:, index][:, :, index], args.k)
        bands = ", ".join(f"{wavelengths[index[i]]:.0f}" for i in subset)
        print(f"margin {margin:5.0f} nm: {index.size} candidates, best {bands} nm, "
              f"worst-case JM {jm:.3f} ({time.perf_counter() - began:.1f} s)")


if __name__ == "__main__":
    main()
