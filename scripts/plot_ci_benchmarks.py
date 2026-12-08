#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Merge multi-ISA CI benchmark CSVs and render throughput comparison PNG charts."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csvs(input_paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for p in input_paths:
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def write_merged_csv(rows: list[dict[str, str]], out_csv: Path) -> None:
    fields = ["runner", "cpu", "simd_level", "domain", "dtype", "N", "median_us", "mflops"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def plot_multi_isa(rows: list[dict[str, str]], out_png: Path) -> None:
    grouped: dict[tuple[str, str, str], list[tuple[int, float]]] = defaultdict(list)
    cpu_by_runner: dict[str, str] = {}
    for r in rows:
        runner = r["runner"]
        cpu_by_runner[runner] = f"{runner} ({r['cpu']})"
        grouped[(runner, r["domain"], r["dtype"])].append((int(r["N"]), float(r["mflops"]) / 1000.0))

    runners = sorted(cpu_by_runner.keys())
    colors = {
        "x86_64-avx2-fma-256bit": "#1f77b4",
        "x86_64-sse42": "#ff7f0e",
        "aarch64-neon-128bit": "#2ca02c",
    }
    markers = {
        "x86_64-avx2-fma-256bit": "o",
        "x86_64-sse42": "s",
        "aarch64-neon-128bit": "^",
    }

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    panels = [
        (axes[0, 0], "CFFT", "f32", "CFFT f32 — Multi-ISA Throughput"),
        (axes[0, 1], "CFFT", "f64", "CFFT f64 — Multi-ISA Throughput"),
        (axes[1, 0], "RFFT", "f32", "RFFT f32 — Multi-ISA Throughput"),
        (axes[1, 1], "RFFT", "f64", "RFFT f64 — Multi-ISA Throughput"),
    ]

    for ax, domain, dtype, title in panels:
        for runner in runners:
            pts = sorted(grouped.get((runner, domain, dtype), []))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(
                xs,
                ys,
                marker=markers.get(runner, "o"),
                linewidth=2.0,
                markersize=5,
                color=colors.get(runner, None),
                label=cpu_by_runner[runner],
            )
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Throughput (GFLOPS)")
        ax.legend(fontsize=8, frameon=True, loc="best")

    fig.suptitle("zldsp-fft-rs — Automated Multi-ISA Benchmark CI (x86-64 & AArch64)", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    csvs = sorted(args.input_dir.rglob("*.csv"))
    if not csvs:
        raise SystemExit(f"No CSV files found under {args.input_dir}")
    rows = load_csvs(csvs)
    write_merged_csv(rows, args.out_csv)
    plot_multi_isa(rows, args.out_png)
    print(f"Merged {len(rows)} rows from {len(csvs)} CSV(s) -> {args.out_csv} & {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
