"""Score a real sensor's bands against the exact EMIT optimum (RQ1).

Sensor bands are simulated from a statistics file's candidate bands as Gaussians
(sensors.band_weights), so their class statistics are W mu and W Sigma W^T. For
each k it reports the sensor's best k-band subset (exhaustive over its bands),
and, where an exact search result exists, the EMIT optimum for the same k and the
gap 1 - F(sensor) / F(EMIT). Bands the candidates cannot simulate (thermal, or
inside a removed water-vapour window) are skipped and listed.

    python scripts/evaluate_sensors.py --stats data/processed/stats/stats_all.npz \
        --exact-dir results/exact_all --out results/sensors_all.csv
    # Landsat Next, from band edges you fill in:
    python scripts/evaluate_sensors.py --sensor landsat-next \
        --band-edges configs/landsat_next_bands.csv --max-k 3 ...
    # OLI with the cirrus band (needs a --cirrus-run statistics file): add --cirrus
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from bandopt.sensors import (
    OLI_BAND_EDGES_NM,
    OLI_REFLECTIVE,
    band_weights,
    load_band_edges,
    simulable_bands,
)
from bandopt.separability import pairwise_jm


def exact_optimum(exact_dir, k):
    path = exact_dir / f"k{k}" / "top_subsets.csv" if exact_dir else None
    if not path or not path.exists():
        return None
    with path.open() as file:
        rows = list(csv.DictReader(file))
    best = max(rows, key=lambda r: float(r["min_jm"]))
    return float(best["min_jm"]), best["wavelengths_nm"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--exact-dir", type=Path)
    parser.add_argument("--sensor", choices=["oli", "landsat-next"], default="oli")
    parser.add_argument("--band-edges", type=Path, help="CSV of name, lower_nm, upper_nm (landsat-next)")
    parser.add_argument("--cirrus", action="store_true", help="Include OLI B9 (needs a --cirrus-run stats file)")
    parser.add_argument("--max-k", type=int, help="Largest subset size to score (default: all bands)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    stats = np.load(args.stats)
    wavelengths = stats["wavelengths_nm"]
    if args.sensor == "oli":
        sensor_name = "OLI"
        edges = {n: OLI_BAND_EDGES_NM[n] for n in (OLI_BAND_EDGES_NM if args.cirrus else OLI_REFLECTIVE)}
    else:
        if args.band_edges is None:
            parser.error("--sensor landsat-next needs --band-edges")
        sensor_name = "Landsat Next"
        edges = load_band_edges(args.band_edges)
    names, skipped = simulable_bands(edges, wavelengths)
    if args.cirrus and "B9 cirrus" in skipped:
        raise SystemExit("B9 cirrus lies in a removed window; use a --cirrus-run statistics file")
    if skipped:
        print(f"Skipped {len(skipped)} {sensor_name} bands the candidates cannot simulate: {', '.join(skipped)}")
    if not names:
        raise SystemExit(f"No {sensor_name} band can be simulated from {args.stats}")

    weights = band_weights(wavelengths, [edges[n] for n in names])
    mu = torch.as_tensor(stats["mu"], dtype=torch.float64) @ weights.T
    sigma = weights @ torch.as_tensor(stats["sigma"], dtype=torch.float64) @ weights.T

    rows = []
    for k in range(1, min(args.max_k or len(names), len(names)) + 1):
        subsets = torch.tensor(list(itertools.combinations(range(len(names)), k)))
        jm = pairwise_jm(mu, sigma, subsets)
        worst, mean = jm.min(dim=1).values, jm.mean(dim=1)
        best = int(torch.argmax(worst))
        exact = exact_optimum(args.exact_dir, k)
        row = {
            "sensor": sensor_name, "k": k,
            "sensor_bands": " + ".join(names[i] for i in subsets[best].tolist()),
            "sensor_min_jm": f"{float(worst[best]):.6f}", "sensor_mean_jm": f"{float(mean[best]):.6f}",
            "emit_min_jm": "" if exact is None else f"{exact[0]:.6f}",
            "emit_wavelengths_nm": "" if exact is None else exact[1],
            "gap": "" if exact is None else f"{1 - float(worst[best]) / exact[0]:.6f}",
            "skipped_bands": " + ".join(skipped),
        }
        rows.append(row)
        extra = f"  EMIT optimum {exact[0]:.4f}, gap {row['gap']}" if exact else ""
        print(f"k={k}: best {sensor_name} subset {row['sensor_bands']}: "
              f"worst-case JM {row['sensor_min_jm']}{extra}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
