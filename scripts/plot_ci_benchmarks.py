#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Render publication-grade per-architecture comparative FFT benchmark charts.

Compares TimeLessFFT (Safe Rust) against C++ zldsp_fft (Google Highway),
C PFFFT (ordered SIMD), RustFFT 6.4 / realfft 3.5, and PhastFT 0.4
(single-threaded) using an Okabe-Ito colorblind-safe palette, 300 DPI output,
BCa 95% confidence bands, A/A noise-floor band, readable power-of-two ticks,
and collision-free legends.

Supports both the rigorous v2 CSV schema:
  impl,domain,dtype,N,mode,rounds,seed,median_s,iqr_s,ci95_low_s,ci95_high_s,
  gflops_median,snr_db,status,p50_ns,p95_ns,p99_ns,p999_ns,max_ns
and the legacy v1 CSV schema:
  impl,domain,dtype,N,median_us,iqr_us,p95_us,mflops,status
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator


@dataclass(frozen=True)
class BenchRow:
    median_s: float
    iqr_s: float
    ci95_low_s: float
    ci95_high_s: float
    gflops_median: float
    gflops_low: float
    gflops_high: float
    snr_db: float | None
    status: str
    mode: str
    rounds: int | None
    seed: int | None


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def fmt_n(n: int) -> str:
    return f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else str(n)


def load_rows(csv_path: Path) -> tuple[dict[tuple[str, str, str, int], BenchRow], bool]:
    data: dict[tuple[str, str, str, int], BenchRow] = {}
    is_v2 = False
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        is_v2 = "median_s" in fields
        for r in reader:
            if not r.get("impl") or not r.get("N"):
                continue
            if r.get("mode", "").startswith("in_place_native"):
                continue
            key = (r["impl"], r["domain"], r["dtype"], int(r["N"]))
            # In `--mode both` CSVs, the native in-place group emits a second set of
            # `timeless_fft` / `timeless_fft_aa` / `phastft` rows with the same key;
            # keep the first (out-of-place interleaved group) row so speedup ratios stay
            # strictly paired within the same Fisher-Yates group.
            if key in data:
                continue
            if is_v2:
                median_s = float(r["median_s"])
                iqr_s = float(r["iqr_s"])
                ci_lo = float(r["ci95_low_s"])
                ci_hi = float(r["ci95_high_s"])
                gflops = float(r["gflops_median"])
                gf_lo = gflops * (median_s / ci_hi) if ci_hi > 0.0 else gflops
                gf_hi = gflops * (median_s / ci_lo) if ci_lo > 0.0 else gflops
                snr_db = float(r["snr_db"]) if r.get("snr_db") else None
                rounds = int(r["rounds"]) if r.get("rounds") else None
                seed = int(r["seed"]) if r.get("seed") else None
                mode = r.get("mode", "out_of_place_ordered")
                status = r.get("status", "PASS")
            else:
                median_s = float(r["median_us"]) * 1e-6
                iqr_s = float(r["iqr_us"]) * 1e-6
                ci_lo = median_s
                ci_hi = median_s
                gflops = float(r["mflops"]) / 1000.0
                gf_lo = gflops
                gf_hi = gflops
                snr_db = None
                rounds = 11
                seed = None
                mode = "out_of_place_ordered"
                status = r.get("status", "OK")
            data[key] = BenchRow(
                median_s=median_s,
                iqr_s=iqr_s,
                ci95_low_s=ci_lo,
                ci95_high_s=ci_hi,
                gflops_median=gflops,
                gflops_low=gf_lo,
                gflops_high=gf_hi,
                snr_db=snr_db,
                status=status,
                mode=mode,
                rounds=rounds,
                seed=seed,
            )
    return data, is_v2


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
    data, is_v2 = load_rows(csv_path)
    if not data:
        raise ValueError(f"No benchmark rows found in {csv_path}")

    failed = [k for k, v in data.items() if v.status not in ("PASS", "OK")]
    if failed:
        raise RuntimeError(f"Benchmark CSV contains failing numerical gates: {failed[:5]}")

    ns_all = sorted({k[3] for k in data})
    sample_row = next(iter(data.values()))
    n_rounds = sample_row.rounds if (is_v2 and sample_row.rounds) else 11
    rounds_txt = (
        f"{n_rounds} Fisher-Yates randomized interleaved rounds, median + BCa 95% CI"
        if is_v2 and sample_row.rounds
        else "11 interleaved rounds, median"
    )
    all_aa_ratios: list[float] = []
    for domain in ("CFFT", "RFFT"):
        for dtype in ("f32", "f64"):
            for n in ns_all:
                rs_v = data.get(("timeless_fft", domain, dtype, n))
                aa_v = data.get(("timeless_fft_aa", domain, dtype, n))
                if rs_v and aa_v and rs_v.median_s > 0:
                    all_aa_ratios.append(aa_v.median_s / rs_v.median_s)

    if all_aa_ratios:
        aa_gm_all = geomean(all_aa_ratios)
        aa_lo_all = min(all_aa_ratios)
        aa_hi_all = max(all_aa_ratios)
        max_drift_all = max(abs(r - 1.0) for r in all_aa_ratios) * 100.0
        aa_footer = (
            f"A/A geomean {aa_gm_all:.3f}× [{aa_lo_all:.3f}–{aa_hi_all:.3f}×], "
            f"max drift ±{max_drift_all:.1f}%"
        )
    else:
        aa_footer = "A/A N/A"

    v2_footer = (
        f"{n_rounds} Fisher-Yates randomized interleaved rounds | "
        f"median + BCa 95% CI | {aa_footer} | SNR gate PASS"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
    })

    # Okabe-Ito colorblind-safe palette (5 SIMD libraries)
    styles = {
        "timeless_fft": ("TimeLessFFT (Safe Rust)", "#0072B2", "o", "-", 2.1, 6),
        "zldsp_cpp": ("zldsp_fft (C++ Highway)", "#D55E00", "s", "--", 1.75, 5),
        "pffft_c": ("PFFFT (C SIMD, ordered)", "#E69F00", "P", "-.", 1.75, 4),
        "rustfft": ("RustFFT 6.4 (SIMD)", "#009E73", "^", "-.", 1.75, 3),
        "realfft": ("realfft 3.5 (rustfft)", "#009E73", "^", "-.", 1.75, 3),
        "phastft": ("PhastFT 0.4 (Rust)", "#CC79A7", "D", ":", 1.65, 2),
    }

    # 1. Throughput chart (2x2: CFFT f32, CFFT f64, RFFT f32, RFFT f64)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), constrained_layout=True)
    panels = [
        (axes[0, 0], "CFFT", "f32", "CFFT f32 Throughput"),
        (axes[0, 1], "CFFT", "f64", "CFFT f64 Throughput"),
        (axes[1, 0], "RFFT", "f32", "RFFT f32 Throughput"),
        (axes[1, 1], "RFFT", "f64", "RFFT f64 Throughput"),
    ]
    for ax, domain, dtype, title in panels:
        ymax = 0.0
        for impl_key, (disp, color, marker, ls, lw, zo) in styles.items():
            xs, ys, ylo, yhi = [], [], [], []
            for n in ns_all:
                val = data.get((impl_key, domain, dtype, n))
                if val is not None:
                    xs.append(n)
                    ys.append(val.gflops_median)
                    ylo.append(val.gflops_low)
                    yhi.append(val.gflops_high)
            if xs:
                ymax = max(ymax, max(yhi))
                if is_v2:
                    ax.fill_between(
                        xs, ylo, yhi,
                        color=color, alpha=0.22, edgecolor=color, linewidth=0.6,
                        zorder=zo - 0.5,
                    )
                ax.plot(
                    xs, ys,
                    label=disp, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=4.8, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=zo,
                )
        apply_common_axes(ax, ns_all)
        ax.set_ylim(0, ymax * 1.38 if ymax > 0 else 1.0)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Throughput (GFLOPS)")
        ax.legend(
            loc="upper left", ncol=2, frameon=True,
            facecolor="white", framealpha=0.92, edgecolor="#CCCCCC",
            handlelength=2.1, columnspacing=0.9,
        )

    fig.suptitle(
        f"FFT Throughput Comparison — {label} ({cpu})",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.text(
        0.5, -0.022,
        f"{label} | ordered out-of-place, N = {ns_all[0]}..{ns_all[-1]} | {v2_footer} | Higher is faster.",
        ha="center", va="top", fontsize=8.1, color="#555555",
    )
    fig.savefig(out_dir / f"throughput_{label}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # 2. Speedup chart (2x2: CFFT f32, CFFT f64, RFFT f32, RFFT f64)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), constrained_layout=True)
    speedup_panels = [
        (axes[0, 0], "CFFT", "f32", "CFFT f32 Speedup (TimeLessFFT / Ref)"),
        (axes[0, 1], "CFFT", "f64", "CFFT f64 Speedup (TimeLessFFT / Ref)"),
        (axes[1, 0], "RFFT", "f32", "RFFT f32 Speedup (TimeLessFFT / Ref)"),
        (axes[1, 1], "RFFT", "f64", "RFFT f64 Speedup (TimeLessFFT / Ref)"),
    ]
    ref_styles = [
        ("zldsp_cpp", "vs C++ zldsp_fft", "#D55E00", "s", "--", 1.85, 5),
        ("pffft_c", "vs C PFFFT (ordered)", "#E69F00", "P", "-.", 1.85, 4),
        ("rustfft", "vs RustFFT 6.4", "#009E73", "^", "-", 1.95, 3),
        ("realfft", "vs realfft 3.5", "#009E73", "^", "-", 1.95, 3),
        ("phastft", "vs PhastFT 0.4", "#CC79A7", "D", ":", 1.75, 2),
    ]
    for ax, domain, dtype, title in speedup_panels:
        ymin, ymax = 0.85, 1.15
        panel_aa: list[float] = []
        for n in ns_all:
            rs_v = data.get(("timeless_fft", domain, dtype, n))
            aa_v = data.get(("timeless_fft_aa", domain, dtype, n))
            if rs_v and aa_v and rs_v.median_s > 0:
                panel_aa.append(aa_v.median_s / rs_v.median_s)
        if panel_aa:
            aa_lo = min(panel_aa)
            aa_hi = max(panel_aa)
            ax.axhspan(
                aa_lo, aa_hi, color="#7F8C8D", alpha=0.22, zorder=1,
                label=f"A/A noise ({aa_lo:.3f}–{aa_hi:.3f}×)",
            )
        for ref_impl, lbl, color, marker, ls, lw, zo in ref_styles:
            xs, ys, ylo, yhi = [], [], [], []
            for n in ns_all:
                rs_v = data.get(("timeless_fft", domain, dtype, n))
                ref_v = data.get((ref_impl, domain, dtype, n))
                if rs_v and ref_v and rs_v.median_s > 0:
                    xs.append(n)
                    ys.append(ref_v.median_s / rs_v.median_s)
                    ylo.append(ref_v.ci95_low_s / rs_v.ci95_high_s if rs_v.ci95_high_s > 0 else ys[-1])
                    yhi.append(ref_v.ci95_high_s / rs_v.ci95_low_s if rs_v.ci95_low_s > 0 else ys[-1])
            if xs:
                ymin = min(ymin, min(ylo))
                ymax = max(ymax, max(yhi))
                gm = geomean(ys)
                if is_v2:
                    ax.fill_between(
                        xs, ylo, yhi,
                        color=color, alpha=0.18, edgecolor=color, linewidth=0.55,
                        zorder=zo - 0.5,
                    )
                ax.plot(
                    xs, ys,
                    label=f"{lbl} (geo {gm:.2f}×)",
                    color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=4.6, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=zo,
                )
        top_lim = ymax * 1.38
        bot_lim = max(0.0, min(0.55, ymin * 0.85))
        ax.axhspan(1.0, top_lim, color="#E8F5E9", alpha=0.38, zorder=0)
        ax.axhline(1.0, color="#333333", linewidth=1.15, linestyle="--", alpha=0.85, zorder=1)
        apply_common_axes(ax, ns_all)
        ax.set_ylim(bot_lim, top_lim)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Transform Size N")
        ax.set_ylabel("Speedup (>1.0× = TimeLessFFT faster)")
        ax.legend(
            loc="upper left", ncol=2, frameon=True,
            facecolor="white", framealpha=0.92, edgecolor="#CCCCCC",
            handlelength=2.0, columnspacing=0.8,
        )

    fig.suptitle(
        f"Relative Speedup — {label} ({cpu})",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.text(
        0.5, -0.022,
        f"{label} | ordered out-of-place, N = {ns_all[0]}..{ns_all[-1]} | {v2_footer} | Shaded green (>1.0×) = TimeLessFFT wins.",
        ha="center", va="top", fontsize=8.1, color="#555555",
    )
    fig.savefig(out_dir / f"speedup_{label}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # Build concise Markdown summary table for GITHUB_STEP_SUMMARY and docs sync
    md = [
        f"### Architecture: `{label}` ({cpu})",
        "",
        "| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for domain in ("CFFT", "RFFT"):
        rust_ref = "rustfft" if domain == "CFFT" else "realfft"
        for dtype in ("f32", "f64"):
            rs_gfs = [
                data[("timeless_fft", domain, dtype, n)].gflops_median
                for n in ns_all
                if ("timeless_fft", domain, dtype, n) in data
            ]
            peak = f"{max(rs_gfs):.2f} GFLOPS" if rs_gfs else "—"

            def gm_vs(ref: str) -> str:
                ratios = [
                    data[(ref, domain, dtype, n)].median_s / data[("timeless_fft", domain, dtype, n)].median_s
                    for n in ns_all
                    if (ref, domain, dtype, n) in data and ("timeless_fft", domain, dtype, n) in data
                ]
                return f"**{geomean(ratios):.3f}×**" if ratios else "—"

            md.append(
                f"| `{domain} {dtype}` | {peak} | {gm_vs('zldsp_cpp')} | {gm_vs('pffft_c')} | {gm_vs(rust_ref)} | {gm_vs('phastft')} |"
            )

    if all_aa_ratios:
        aa_gm = geomean(all_aa_ratios)
        aa_lo = min(all_aa_ratios)
        aa_hi = max(all_aa_ratios)
        max_drift = max(abs(r - 1.0) for r in all_aa_ratios) * 100.0
        md.append("")
        md.append(
            f"> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, {rounds_txt}): "
            f"geomean `{aa_gm:.3f}×`, range `[{aa_lo:.3f}×, {aa_hi:.3f}×]` (max drift `±{max_drift:.1f}%`). "
            f"All numerical SNR gates: **PASS**."
        )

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
