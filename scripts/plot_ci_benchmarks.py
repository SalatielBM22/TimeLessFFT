#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Render publication-grade per-architecture comparative FFT benchmark charts.

Compares TimeLessFFT (Safe Rust) against C++ zldsp_fft (Google Highway),
realfft 3.5 (rustfft), and microfft 0.6 (scalar f32) using an Okabe-Ito
colorblind-safe palette, 300 DPI output, readable power-of-two tick labels,
and collision-free legends.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def fmt_n(n: int) -> str:
    return f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else str(n)


def load_rows(csv_path: Path) -> dict[tuple[str, str, str, int], tuple[float, float]]:
    data: dict[tuple[str, str, str, int], tuple[float, float]] = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data[(r["impl"], r["domain"], r["dtype"], int(r["N"]))] = (
                float(r["median_us"]),
                float(r["mflops"]),
            )
    return data


def apply_common_axes(ax: plt.Axes, ns_all: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ns_all))
    ax.xaxis.set_major_formatter(FixedFormatter([fmt_n(n) for n in ns_all]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.tick_params(axis="y", labelsize=8.8)
    ax.grid(True, which="major", linestyle="--", linewidth=0.65, color="#D5D8DC", alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")


def render_arch_charts(csv_path: Path, label: str, cpu: str, out_dir: Path) -> str:
    data = load_rows(csv_path)
    ns_all = sorted({k[3] for k in data})
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })

    # Okabe-Ito colorblind-safe palette
    styles = {
        "timeless_fft": ("TimeLessFFT (Safe Rust)", "#0072B2", "o", "-", 2.3, 5),
        "zldsp_cpp": ("zldsp_fft (C++ Highway)", "#D55E00", "s", "--", 1.9, 4),
        "realfft": ("realfft 3.5 (rustfft)", "#009E73", "^", "-.", 1.9, 3),
        "microfft_scalar": ("microfft 0.6 (scalar f32)", "#CC79A7", "D", ":", 1.8, 2),
    }

    # 1. Throughput chart (2x2: CFFT f32, CFFT f64, RFFT f32, RFFT f64)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    panels = [
        (axes[0, 0], "CFFT", "f32", "CFFT f32 Throughput"),
        (axes[0, 1], "CFFT", "f64", "CFFT f64 Throughput"),
        (axes[1, 0], "RFFT", "f32", "RFFT f32 Throughput"),
        (axes[1, 1], "RFFT", "f64", "RFFT f64 Throughput"),
    ]
    for ax, domain, dtype, title in panels:
        ymax = 0.0
        for impl_key, (disp, color, marker, ls, lw, zo) in styles.items():
            xs, ys = [], []
            for n in ns_all:
                val = data.get((impl_key, domain, dtype, n))
                if val is not None:
                    xs.append(n)
                    ys.append(val[1] / 1000.0)
            if xs:
                ymax = max(ymax, max(ys))
                ax.plot(
                    xs, ys,
                    label=disp, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=5.2, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=zo,
                )
        apply_common_axes(ax, ns_all)
        ax.set_ylim(0, ymax * 1.32 if ymax > 0 else 1.0)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Throughput (GFLOPS)")
        ax.legend(
            loc="upper left", ncol=2, frameon=True,
            facecolor="white", framealpha=0.92, edgecolor="#CCCCCC",
            handlelength=2.2, columnspacing=1.0,
        )

    fig.suptitle(
        f"FFT Throughput Comparison — {label} ({cpu})",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.text(
        0.5, -0.022,
        f"Source: TimeLessFFT Multi-ISA CI ({label}, 11-round median, N = {ns_all[0]}..{ns_all[-1]}). Higher is faster.",
        ha="center", va="top", fontsize=8.5, color="#555555",
    )
    fig.savefig(out_dir / f"throughput_{label}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # 2. Speedup chart (TimeLessFFT vs C++ zldsp_fft, vs realfft, vs microfft)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)
    comparisons = [
        ("zldsp_cpp", "f32", "vs C++ zldsp_fft (f32)", "#0072B2", "o", "-", 2.2, 5),
        ("zldsp_cpp", "f64", "vs C++ zldsp_fft (f64)", "#E69F00", "s", "-", 2.0, 4),
        ("realfft", "f32", "vs realfft 3.5 (f32)", "#009E73", "^", "-.", 2.0, 3),
        ("realfft", "f64", "vs realfft 3.5 (f64)", "#56B4E9", "v", "-.", 1.9, 3),
        ("microfft_scalar", "f32", "vs microfft 0.6 (f32)", "#CC79A7", "D", ":", 1.8, 2),
    ]
    for ax, domain, title in [
        (axes[0], "CFFT", "CFFT Speedup (TimeLessFFT / Reference)"),
        (axes[1], "RFFT", "RFFT Speedup (TimeLessFFT / Reference)"),
    ]:
        ymin, ymax = 0.85, 1.15
        for ref_impl, dtype, lbl, color, marker, ls, lw, zo in comparisons:
            xs, ys = [], []
            for n in ns_all:
                rs_v = data.get(("timeless_fft", domain, dtype, n))
                ref_v = data.get((ref_impl, domain, dtype, n))
                if rs_v and ref_v and rs_v[0] > 0:
                    xs.append(n)
                    ys.append(ref_v[0] / rs_v[0])
            if xs:
                ymin = min(ymin, min(ys))
                ymax = max(ymax, max(ys))
                gm = geomean(ys)
                ax.plot(
                    xs, ys,
                    label=f"{lbl} (geo {gm:.2f}×)",
                    color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=5.0, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=zo,
                )
        top_lim = ymax * 1.32
        bot_lim = max(0.0, min(0.5, ymin * 0.85))
        ax.axhspan(1.0, top_lim, color="#E8F5E9", alpha=0.38, zorder=0)
        ax.axhline(1.0, color="#333333", linewidth=1.15, linestyle="--", alpha=0.85, zorder=1)
        apply_common_axes(ax, ns_all)
        ax.set_ylim(bot_lim, top_lim)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Speedup (>1.0× = TimeLessFFT faster)")
        ax.legend(
            loc="upper right", ncol=1, frameon=True,
            facecolor="white", framealpha=0.92, edgecolor="#CCCCCC",
            handlelength=2.2,
        )

    fig.suptitle(
        f"Relative Speedup — {label} ({cpu})",
        fontsize=13.2, fontweight="bold", y=1.03,
    )
    fig.text(
        0.5, -0.032,
        f"Source: TimeLessFFT Multi-ISA CI ({label}, 11-round median, N = {ns_all[0]}..{ns_all[-1]}). Shaded green region (>1.0×) indicates TimeLessFFT wins.",
        ha="center", va="top", fontsize=8.5, color="#555555",
    )
    fig.savefig(out_dir / f"speedup_{label}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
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
            rs_mfs = [
                data[("timeless_fft", domain, dtype, n)][1] / 1000.0
                for n in ns_all
                if ("timeless_fft", domain, dtype, n) in data
            ]
            peak = f"{max(rs_mfs):.2f} GFLOPS" if rs_mfs else "—"

            def gm_vs(ref: str) -> str:
                ratios = [
                    data[(ref, domain, dtype, n)][0] / data[("timeless_fft", domain, dtype, n)][0]
                    for n in ns_all
                    if (ref, domain, dtype, n) in data and ("timeless_fft", domain, dtype, n) in data
                ]
                return f"**{geomean(ratios):.3f}×**" if ratios else "—"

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
        args.summary_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
