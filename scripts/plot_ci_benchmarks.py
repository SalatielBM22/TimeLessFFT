#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Render per-architecture comparative FFT benchmark charts (TimeLessFFT vs C++ zldsp_fft vs realfft vs microfft)."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def load_rows(csv_path: Path) -> dict[tuple[str, str, str, int], tuple[float, float]]:
    data: dict[tuple[str, str, str, int], tuple[float, float]] = {}
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            data[(r["impl"], r["domain"], r["dtype"], int(r["N"]))] = (
                float(r["median_us"]),
                float(r["mflops"]),
            )
    return data


def render_arch_charts(csv_path: Path, label: str, cpu: str, out_dir: Path) -> str:
    data = load_rows(csv_path)
    ns_all = sorted({k[3] for k in data})
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    styles = {
        "timeless_fft": ("TimeLessFFT (Safe Rust)", "#1f77b4", "o", "-"),
        "zldsp_cpp": ("zldsp_fft (C++ Highway)", "#d62728", "s", "--"),
        "realfft": ("realfft 3.5 (rustfft)", "#2ca02c", "^", "-."),
        "microfft_scalar": ("microfft 0.6 (scalar f32)", "#9467bd", "d", ":"),
    }

    # 1. Throughput chart (2x2: CFFT f32, CFFT f64, RFFT f32, RFFT f64)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=True)
    panels = [
        (axes[0, 0], "CFFT", "f32", "CFFT f32 Throughput"),
        (axes[0, 1], "CFFT", "f64", "CFFT f64 Throughput"),
        (axes[1, 0], "RFFT", "f32", "RFFT f32 Throughput"),
        (axes[1, 1], "RFFT", "f64", "RFFT f64 Throughput"),
    ]
    for ax, domain, dtype, title in panels:
        for impl_key, (disp, color, marker, ls) in styles.items():
            xs, ys = [], []
            for n in ns_all:
                val = data.get((impl_key, domain, dtype, n))
                if val is not None:
                    xs.append(n)
                    ys.append(val[1] / 1000.0)
            if xs:
                ax.plot(xs, ys, label=disp, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5)
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Throughput (GFLOPS)")
        ax.legend(fontsize=8.5, frameon=True, loc="best")

    fig.suptitle(f"FFT Throughput Comparison — {label} ({cpu})", fontsize=13, fontweight="bold")
    fig.savefig(out_dir / f"throughput_{label}.png", dpi=160)
    plt.close(fig)

    # 2. Speedup chart (TimeLessFFT vs C++ zldsp_fft, vs realfft, vs microfft)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    for ax, domain, title in [
        (axes[0], "CFFT", "CFFT Speedup (TimeLessFFT / Reference)"),
        (axes[1], "RFFT", "RFFT Speedup (TimeLessFFT / Reference)"),
    ]:
        ax.axhline(1.0, color="#333333", linewidth=1.2, linestyle="--", alpha=0.7)
        comparisons = [
            ("zldsp_cpp", "f32", "vs C++ zldsp_fft (f32)", "#1f77b4", "o", "-"),
            ("zldsp_cpp", "f64", "vs C++ zldsp_fft (f64)", "#ff7f0e", "s", "-"),
            ("realfft", "f32", "vs realfft 3.5 (f32)", "#2ca02c", "^", "-."),
            ("realfft", "f64", "vs realfft 3.5 (f64)", "#17becf", "v", "-."),
            ("microfft_scalar", "f32", "vs microfft 0.6 (f32)", "#9467bd", "d", ":"),
        ]
        for ref_impl, dtype, lbl, color, marker, ls in comparisons:
            xs, ys = [], []
            for n in ns_all:
                rs_v = data.get(("timeless_fft", domain, dtype, n))
                ref_v = data.get((ref_impl, domain, dtype, n))
                if rs_v and ref_v and rs_v[0] > 0:
                    xs.append(n)
                    ys.append(ref_v[0] / rs_v[0])
            if xs:
                gm = geomean(ys)
                ax.plot(xs, ys, label=f"{lbl} (geo {gm:.2f}x)", color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5)
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Speedup (>1.0 = TimeLessFFT faster)")
        ax.legend(fontsize=8.2, frameon=True, loc="best")

    fig.suptitle(f"Relative Speedup — {label} ({cpu})", fontsize=13, fontweight="bold")
    fig.savefig(out_dir / f"speedup_{label}.png", dpi=160)
    plt.close(fig)

    # Build concise Markdown summary table for GITHUB_STEP_SUMMARY
    md = [
        f"### Architecture: `{label}` ({cpu})",
        "",
        "| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for domain in ("CFFT", "RFFT"):
        for dtype in ("f32", "f64"):
            rs_mfs = [data[("timeless_fft", domain, dtype, n)][1] / 1000.0 for n in ns_all if ("timeless_fft", domain, dtype, n) in data]
            peak = f"{max(rs_mfs):.2f} GFLOPS" if rs_mfs else "—"

            def gm_vs(ref: str) -> str:
                ratios = [
                    data[(ref, domain, dtype, n)][0] / data[("timeless_fft", domain, dtype, n)][0]
                    for n in ns_all
                    if (ref, domain, dtype, n) in data and ("timeless_fft", domain, dtype, n) in data
                ]
                return f"**{geomean(ratios):.3f}x**" if ratios else "—"

            md.append(f"| `{domain} {dtype}` | {peak} | {gm_vs('zldsp_cpp')} | {gm_vs('realfft')} | {gm_vs('microfft_scalar')} |")
    return "\n".join(md) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--cpu", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--summary-md", type=Path, default=None)
    args = parser.parse_args()

    md = render_arch_charts(args.csv, args.label, args.cpu, args.out_dir)
    if args.summary_md:
        args.summary_md.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
