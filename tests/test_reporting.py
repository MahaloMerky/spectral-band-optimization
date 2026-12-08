"""Tests for real-sensor simulation from band edges and the paper's report tables."""

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bandopt.sensors import (
    WATER_VAPOUR_WINDOWS_NM,
    candidate_band_mask,
    load_band_edges,
    simulable_bands,
)

ROOT = Path(__file__).parents[1]
SCRIPTS = ROOT / "scripts"


def candidate_wavelengths():
    grid = np.arange(400.0, 2501.0, 10.0)
    return grid[candidate_band_mask(grid, WATER_VAPOUR_WINDOWS_NM).numpy()]


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_make_figures():
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPTS / "make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_band_edges_skips_comments_and_keeps_order(tmp_path):
    path = tmp_path / "bands.csv"
    path.write_text("# a comment\nname,lower_nm,upper_nm\nB2,450,510\n\n# another\nB1,430,450\n")
    assert load_band_edges(path) == {"B2": (450.0, 510.0), "B1": (430.0, 450.0)}


def test_load_band_edges_refuses_empty_or_inverted_tables(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("# no bands yet\nname,lower_nm,upper_nm\n")
    with pytest.raises(ValueError, match="no bands"):
        load_band_edges(empty)
    path = tmp_path / "bad.csv"
    path.write_text("name,lower_nm,upper_nm\nB1,500,450\n")
    with pytest.raises(ValueError, match="lower edge"):
        load_band_edges(path)


def test_simulable_bands_skip_removed_windows_and_out_of_range_bands():
    edges = {
        "blue": (450.0, 510.0),
        "swir": (1560.0, 1660.0),
        "cirrus": (1360.0, 1390.0),  # inside the removed 1350-1420 nm window
        "straddle": (1300.0, 1450.0),  # overlaps the window
        "thermal": (10300.0, 11300.0),
    }
    kept, skipped = simulable_bands(edges, candidate_wavelengths())
    assert kept == ["blue", "swir"]
    assert skipped == ["cirrus", "straddle", "thermal"]


def write_stats(path, n_classes=4, seed=0):
    wavelengths = candidate_wavelengths()
    generator = torch.Generator().manual_seed(seed)
    n = wavelengths.size
    mu = torch.rand(n_classes, n, generator=generator, dtype=torch.float64)
    # Smooth spectra so that neighbouring bands are correlated, as in real data.
    factors = torch.randn(n_classes, n, 8, generator=generator, dtype=torch.float64)
    sigma = factors @ factors.mT / 8 + 0.05 * torch.eye(n, dtype=torch.float64)
    np.savez(path, mu=mu.numpy(), sigma=sigma.numpy(), wavelengths_nm=wavelengths)


def run_sensors(*args):
    return subprocess.run([sys.executable, str(SCRIPTS / "evaluate_sensors.py"), *map(str, args)],
                          capture_output=True, text=True)


def test_landsat_next_evaluation_scores_only_simulable_bands(tmp_path):
    write_stats(tmp_path / "stats.npz")
    bands = tmp_path / "bands.csv"
    bands.write_text("name,lower_nm,upper_nm\nblue,450,510\nred,630,680\n"
                     "nir,845,885\ncirrus,1360,1390\nthermal,10300,11300\n")
    out = tmp_path / "sensors.csv"
    done = run_sensors("--stats", tmp_path / "stats.npz", "--sensor", "landsat-next",
                       "--band-edges", bands, "--max-k", 2, "--out", out)
    assert done.returncode == 0, done.stderr
    assert "Skipped 2 Landsat Next bands" in done.stdout

    rows = list(csv.DictReader(out.open()))
    assert [int(r["k"]) for r in rows] == [1, 2]
    assert {r["sensor"] for r in rows} == {"Landsat Next"}
    assert rows[0]["skipped_bands"] == "cirrus + thermal"
    assert all(set(r["sensor_bands"].split(" + ")) <= {"blue", "red", "nir"} for r in rows)
    assert rows[0]["gap"] == ""  # no exact result given


def test_oli_cirrus_needs_cirrus_run_statistics(tmp_path):
    write_stats(tmp_path / "stats.npz")
    done = run_sensors("--stats", tmp_path / "stats.npz", "--cirrus", "--out", tmp_path / "s.csv")
    assert done.returncode != 0
    assert "cirrus-run" in done.stderr


def test_sensor_table_reads_old_and_new_columns_and_filters_k(tmp_path):
    make_figures = load_make_figures()
    write_csv(tmp_path / "sensors_all.csv", [  # old column names
        {"k": 3, "oli_bands": "B3 green + B4 red + B5 NIR", "oli_min_jm": "0.70",
         "emit_min_jm": "0.856", "gap": "0.18"},
        {"k": 4, "oli_bands": "B2 blue + B3 green + B4 red + B5 NIR", "oli_min_jm": "1.03",
         "emit_min_jm": "1.115", "gap": "0.076"},
    ])
    write_csv(tmp_path / "sensors_landsat_next_all.csv", [
        {"sensor": "Landsat Next", "k": 3, "sensor_bands": "a + b + c", "sensor_min_jm": "0.8",
         "emit_min_jm": "0.856", "gap": "0.064", "skipped_bands": ""},
    ])
    make_figures.sensor_table(tmp_path, tmp_path, [3])
    table = (tmp_path / "sensors_table.tex").read_text()
    assert r"OLI & 3 & B3 green, B4 red, B5 NIR & 0.700 & 0.856 & 18\%" in table
    assert r"Landsat Next & 3 & a, b, c & 0.800 & 0.856 & 6\%" in table
    assert "1.030" not in table


def test_per_class_table_averages_folds_and_drops_other_k(tmp_path):
    make_figures = load_make_figures()
    rows = []
    for fold, ice in ((0, "0.5"), (1, "")):
        for features in ("exact k=3", "exact k=4", "OLI (7)"):
            row = {"fold": fold, "features": features, "classifier": "RF", "macro_f1": "0.6"}
            row.update({f"f1_{c}": "0.8" for c in make_figures.CLASSES})
            row["f1_ice_cloud"] = ice
            rows.append(row)
    rows.append({**rows[0], "classifier": "LDA", "f1_vegetation": "0.1"})
    write_csv(tmp_path / "classifiers.csv", rows)

    make_figures.per_class_table(tmp_path, tmp_path, [3])
    lines = (tmp_path / "per_class_table.tex").read_text().splitlines()
    exact = next(line for line in lines if line.startswith("exact k=3"))
    # Vegetation 0.80 (LDA row ignored); ice only in fold 0, so its mean is 0.50.
    assert exact.split(" & ")[1] == "0.80"
    assert exact.rstrip(r" \\").split(" & ")[-1] == "0.50"
    assert not any(line.startswith("exact k=4") for line in lines)
    assert any(line.startswith("OLI (7)") for line in lines)


def test_benchmark_outputs_report_speedup_and_efficiency(tmp_path):
    make_figures = load_make_figures()
    rows = []
    for device, rate in (("CPU, 1 threads", 100.0), ("CPU, 2 threads", 180.0),
                         ("CPU, 4 threads", 300.0), ("NVIDIA GeForce RTX 5080", 5000.0)):
        for batch, factor in ((25_000, 0.9), (100_000, 1.0)):
            rows.append({"k": 3, "device": device, "batch_size": batch,
                         "subsets_per_s": rate * factor, "projected_seconds": 2_800_000 / (rate * factor)})
    rows.append({**rows[0], "k": 4})
    write_csv(tmp_path / "benchmark.csv", rows)

    make_figures.benchmark_outputs(tmp_path, tmp_path, tmp_path, [3])
    table = (tmp_path / "benchmark_table.tex").read_text()
    assert r"3 & CPU, 2 threads & 180 & 1.8 & 90\% &" in table
    assert r"3 & CPU, 4 threads & 300 & 3.0 & 75\% &" in table
    assert r"3 & NVIDIA GeForce RTX 5080 & 5,000 & 50.0 & -- &" in table
    assert "\n4 &" not in table
    assert (tmp_path / "benchmark.pdf").exists()


def test_report_inputs_missing_are_skipped_quietly(tmp_path):
    make_figures = load_make_figures()
    make_figures.sensor_table(tmp_path, tmp_path, [3])
    make_figures.per_class_table(tmp_path, tmp_path, [3])
    make_figures.benchmark_outputs(tmp_path, tmp_path, tmp_path, [3])
    make_figures.method_tables(tmp_path, tmp_path, [3])
    assert list(tmp_path.iterdir()) == []


def test_headline_macros_describe_the_optimum_and_oli_gap(tmp_path):
    make_figures = load_make_figures()
    rows = [("fold0", 3, {"wavelengths": [600.0], "min_jm": 1.0}),
            ("all", 3, {"wavelengths": [589.2, 649.0, 895.4], "min_jm": 0.856})]
    assert make_figures.headline_macros(rows, tmp_path, 3) == {
        "bestBands": "589, 649 and 895", "bestJM": "0.86"}
    write_csv(tmp_path / "sensors_all.csv", [
        {"sensor": "OLI", "k": 3, "sensor_bands": "x", "sensor_min_jm": "0.70",
         "emit_min_jm": "0.856", "gap": "0.182", "skipped_bands": ""}])
    macros = make_figures.headline_macros(rows, tmp_path, 3)
    assert macros["oliJM"] == "0.70" and macros["oliGap"] == r"18\%"


def test_landsat_next_table_has_all_26_bands_and_skips_cirrus_and_thermal():
    edges = load_band_edges(ROOT / "configs" / "landsat_next_bands.csv")
    assert len(edges) == 26
    assert edges["3 Blue"] == (457.5, 522.5)  # 490 nm centre, 65 nm wide
    kept, skipped = simulable_bands(edges, candidate_wavelengths())
    assert len(kept) == 20
    assert skipped == ["17 Cirrus"] + [f"{n} TIR {i}" for n, i in zip(range(22, 27), range(1, 6))]
