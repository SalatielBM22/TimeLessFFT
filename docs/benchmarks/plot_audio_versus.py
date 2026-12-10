#!/usr/bin/env python3
"""Generate publication-grade real-time audio DSP (f32, N=64..8192) head-to-head charts
for TimeLessFFT on ARM64 Cortex-A78 and x86-64 AMD Ryzen 3 2300U (Zen 1).
Follows Okabe-Ito colorblind-safe palette and ABNT/IEEE visual hygiene.
"""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A78_DATA = [
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 64, "tl": 121.39, "rustfft": 163.76, "phastft": 199.52, "pffft_ordered": 129.51},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 128, "tl": 298.68, "rustfft": 380.41, "phastft": 420.68, "pffft_ordered": 253.01},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 256, "tl": 632.22, "rustfft": 817.31, "phastft": 875.0, "pffft_ordered": 574.5},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 512, "tl": 1326.94, "rustfft": 1851.0, "phastft": 1865.38, "pffft_ordered": 1197.12},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 1024, "tl": 2846.12, "rustfft": 4076.88, "phastft": 4038.5, "pffft_ordered": 2702.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 2048, "tl": 6480.75, "rustfft": 9019.25, "phastft": 8846.0, "pffft_ordered": 5750.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 4096, "tl": 13885.0, "rustfft": 19961.5, "phastft": 19384.5, "pffft_ordered": 12808.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 8192, "tl": 31615.0, "rustfft": 44308.0, "phastft": 43308.0, "pffft_ordered": 27615.0},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 64, "tl": 105.77, "rustfft": 195.91, "phastft": 183.59, "pffft_ordered": 155.05},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 128, "tl": 242.79, "rustfft": 442.31, "phastft": 391.83, "pffft_ordered": 302.88},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 256, "tl": 518.03, "rustfft": 938.7, "phastft": 822.12, "pffft_ordered": 658.66},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 512, "tl": 1115.41, "rustfft": 2086.53, "phastft": 1769.22, "pffft_ordered": 1362.97},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 1024, "tl": 2389.38, "rustfft": 4533.62, "phastft": 3870.19, "pffft_ordered": 3057.69},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 2048, "tl": 5480.75, "rustfft": 10077.0, "phastft": 8519.0, "pffft_ordered": 6481.0},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 4096, "tl": 12423.0, "rustfft": 22423.0, "phastft": 18769.5, "pffft_ordered": 14615.5},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 8192, "tl": 27385.0, "rustfft": 51077.0, "phastft": 41769.0, "pffft_ordered": 35385.0},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 64, "tl": 82.63, "realfft": 132.51, "phastft": 128.91, "pffft_ordered": 91.34},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 128, "tl": 156.85, "realfft": 322.12, "phastft": 253.01, "pffft_ordered": 151.44},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 256, "tl": 346.16, "realfft": 688.69, "phastft": 510.83, "pffft_ordered": 317.3},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 512, "tl": 713.94, "realfft": 1415.84, "phastft": 1040.84, "pffft_ordered": 625.0},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 1024, "tl": 1500.0, "realfft": 3038.5, "phastft": 2177.88, "pffft_ordered": 1365.38},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 2048, "tl": 3153.88, "realfft": 6461.5, "phastft": 4653.88, "pffft_ordered": 2846.25},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 4096, "tl": 7000.0, "realfft": 13923.25, "phastft": 10076.75, "pffft_ordered": 6365.25},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 8192, "tl": 15231.0, "realfft": 30000.0, "phastft": 21731.0, "pffft_ordered": 14115.5},
    {"t": "conv", "d": "block", "l": "real", "n": 64, "tl": 147.54, "realfft": 256.91, "phastft": 304.09, "pffft_ordered": 200.42, "pffft_unordered": 168.27},
    {"t": "conv", "d": "block", "l": "real", "n": 128, "tl": 279.45, "realfft": 627.41, "phastft": 577.52, "pffft_ordered": 334.13, "pffft_unordered": 278.84},
    {"t": "conv", "d": "block", "l": "real", "n": 256, "tl": 634.59, "realfft": 1355.78, "phastft": 1144.22, "pffft_ordered": 682.69, "pffft_unordered": 588.97},
    {"t": "conv", "d": "block", "l": "real", "n": 512, "tl": 1307.69, "realfft": 2812.5, "phastft": 2322.12, "pffft_ordered": 1346.19, "pffft_unordered": 1173.06},
    {"t": "conv", "d": "block", "l": "real", "n": 1024, "tl": 2769.25, "realfft": 6086.5, "phastft": 4836.62, "pffft_ordered": 2913.5, "pffft_unordered": 2567.25},
    {"t": "conv", "d": "block", "l": "real", "n": 2048, "tl": 5846.25, "realfft": 13000.0, "phastft": 10384.5, "pffft_ordered": 6077.0, "pffft_unordered": 5403.75},
    {"t": "conv", "d": "block", "l": "real", "n": 4096, "tl": 12961.5, "realfft": 28115.5, "phastft": 22423.0, "pffft_ordered": 13538.5, "pffft_unordered": 12192.5},
    {"t": "conv", "d": "block", "l": "real", "n": 8192, "tl": 28230.0, "realfft": 59385.0, "phastft": 48308.0, "pffft_ordered": 28847.0, "pffft_unordered": 26077.0},
]

ZEN1_DATA = [
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 64, "tl": 150.78, "rustfft": 126.17, "phastft": 323.05, "pffft_ordered": 230.47},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 128, "tl": 238.28, "rustfft": 198.44, "phastft": 433.59, "pffft_ordered": 260.16},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 256, "tl": 506.25, "rustfft": 457.81, "phastft": 856.25, "pffft_ordered": 493.75},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 512, "tl": 1312.5, "rustfft": 1062.5, "phastft": 1731.25, "pffft_ordered": 950.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 1024, "tl": 2700.0, "rustfft": 2550.0, "phastft": 3550.0, "pffft_ordered": 2050.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 2048, "tl": 6275.0, "rustfft": 5600.0, "phastft": 7550.0, "pffft_ordered": 4325.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 4096, "tl": 12200.0, "rustfft": 12700.0, "phastft": 16400.0, "pffft_ordered": 9800.0},
    {"t": "cfft", "d": "fwd", "l": "aos", "n": 8192, "tl": 29100.0, "rustfft": 29600.0, "phastft": 35500.0, "pffft_ordered": 21200.0},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 64, "tl": 103.12, "rustfft": 134.77, "phastft": 212.5, "pffft_ordered": 214.45},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 128, "tl": 225.0, "rustfft": 274.22, "phastft": 393.75, "pffft_ordered": 349.22},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 256, "tl": 446.88, "rustfft": 587.5, "phastft": 768.75, "pffft_ordered": 645.31},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 512, "tl": 1118.75, "rustfft": 1303.12, "phastft": 1553.12, "pffft_ordered": 1203.12},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 1024, "tl": 2512.5, "rustfft": 3087.5, "phastft": 3262.5, "pffft_ordered": 2600.0},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 2048, "tl": 5975.0, "rustfft": 6675.0, "phastft": 7000.0, "pffft_ordered": 5600.0},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 4096, "tl": 11600.0, "rustfft": 14950.0, "phastft": 15200.0, "pffft_ordered": 12050.0},
    {"t": "cfft", "d": "fwd", "l": "soa", "n": 8192, "tl": 27700.0, "rustfft": 33400.0, "phastft": 33300.0, "pffft_ordered": 25900.0},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 64, "tl": 123.44, "realfft": 120.31, "phastft": 310.94, "pffft_ordered": 140.62},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 128, "tl": 151.17, "realfft": 228.91, "phastft": 320.7, "pffft_ordered": 191.8},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 256, "tl": 326.56, "realfft": 468.75, "phastft": 543.75, "pffft_ordered": 382.81},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 512, "tl": 634.38, "realfft": 962.5, "phastft": 996.88, "pffft_ordered": 618.75},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 1024, "tl": 1462.5, "realfft": 2050.0, "phastft": 1950.0, "pffft_ordered": 1387.5},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 2048, "tl": 3125.0, "realfft": 4537.5, "phastft": 3975.0, "pffft_ordered": 2775.0},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 4096, "tl": 7275.0, "realfft": 9575.0, "phastft": 8375.0, "pffft_ordered": 6275.0},
    {"t": "rfft", "d": "fwd", "l": "soa", "n": 8192, "tl": 14450.0, "realfft": 21250.0, "phastft": 18200.0, "pffft_ordered": 13150.0},
    {"t": "conv", "d": "block", "l": "real", "n": 64, "tl": 215.62, "realfft": 247.66, "phastft": 645.31, "pffft_ordered": 267.97, "pffft_unordered": 243.75},
    {"t": "conv", "d": "block", "l": "real", "n": 128, "tl": 255.47, "realfft": 454.69, "phastft": 695.31, "pffft_ordered": 379.69, "pffft_unordered": 335.16},
    {"t": "conv", "d": "block", "l": "real", "n": 256, "tl": 556.25, "realfft": 950.0, "phastft": 1225.0, "pffft_ordered": 759.38, "pffft_unordered": 667.19},
    {"t": "conv", "d": "block", "l": "real", "n": 512, "tl": 1153.12, "realfft": 1950.0, "phastft": 2240.62, "pffft_ordered": 1271.88, "pffft_unordered": 1100.0},
    {"t": "conv", "d": "block", "l": "real", "n": 1024, "tl": 2675.0, "realfft": 4087.5, "phastft": 4362.5, "pffft_ordered": 2762.5, "pffft_unordered": 2425.0},
    {"t": "conv", "d": "block", "l": "real", "n": 2048, "tl": 5950.0, "realfft": 9025.0, "phastft": 8875.0, "pffft_ordered": 5500.0, "pffft_unordered": 4850.0},
    {"t": "conv", "d": "block", "l": "real", "n": 4096, "tl": 13750.0, "realfft": 18900.0, "phastft": 18500.0, "pffft_ordered": 12400.0, "pffft_unordered": 11200.0},
    {"t": "conv", "d": "block", "l": "real", "n": 8192, "tl": 27200.0, "realfft": 42000.0, "phastft": 40300.0, "pffft_ordered": 26400.0, "pffft_unordered": 23700.0},
]

# Okabe-Ito colorblind-safe palette
COLORS = {
    "rustfft": "#0072B2",         # Blue
    "realfft": "#0072B2",         # Blue
    "phastft": "#009E73",         # Bluish Green
    "pffft_ordered": "#D55E00",   # Vermillion
    "pffft_unordered": "#CC79A7", # Reddish Purple
}
MARKERS = {
    "rustfft": "o",
    "realfft": "o",
    "phastft": "s",
    "pffft_ordered": "^",
    "pffft_unordered": "D",
}
STYLES = {
    "rustfft": "-",
    "realfft": "-",
    "phastft": "--",
    "pffft_ordered": "-",
    "pffft_unordered": ":",
}
LABELS = {
    "rustfft": "vs RustFFT 6.4.1 (Rust)",
    "realfft": "vs realfft 3.5.1 (Rust)",
    "phastft": "vs PhastFT 0.4.1 (Rust)",
    "pffft_ordered": "vs PFFFT ordered (C)",
    "pffft_unordered": "vs PFFFT unordered (C)",
}

def gmean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))

def render_figure(data, title, subtitle, out_path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), constrained_layout=True)
    panels = [
        ("cfft", "fwd", "aos", "CFFT f32 — AoS Layout (Forward)", ["rustfft", "phastft", "pffft_ordered"]),
        ("cfft", "fwd", "soa", "CFFT f32 — SoA Layout (Forward)", ["rustfft", "phastft", "pffft_ordered"]),
        ("rfft", "fwd", "soa", "RFFT f32 — SoA Layout (Forward)", ["realfft", "phastft", "pffft_ordered"]),
        ("conv", "block", "real", "Real Block Convolution f32 (convolve_real)", ["realfft", "phastft", "pffft_ordered", "pffft_unordered"]),
    ]
    ns = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    x = np.arange(len(ns))
    x_labels = [str(n) for n in ns]

    for ax, (tr, d, lay, ptitle, opps) in zip(axes.flat, panels):
        rows = {r["n"]: r for r in data if r["t"] == tr and r["d"] == d and r["l"] == lay}
        ax.axhline(1.0, color="#444444", linewidth=1.1, linestyle="-.", zorder=1, label="Parity (1.00×)")
        ax.axhspan(0.0, 1.0, color="#F5F5F5", alpha=0.65, zorder=0)

        ymax = 1.25
        for opp in opps:
            ratios = [rows[n][opp] / rows[n]["tl"] for n in ns]
            gm = gmean(ratios)
            ymax = max(ymax, max(ratios) * 1.34)
            ax.plot(
                x, ratios,
                color=COLORS[opp],
                marker=MARKERS[opp],
                linestyle=STYLES[opp],
                linewidth=2.0,
                markersize=5.5,
                zorder=3,
                label=f"{LABELS[opp]} (gm {gm:.2f}×)",
            )

        ax.set_title(ptitle, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("FFT Size N [samples]")
        ax.set_ylabel("Speedup vs Reference [×]  (> 1.0 = faster)")
        ax.set_ylim(0.55, ymax)
        ax.grid(True, axis="y", alpha=0.30, linestyle="--")
        ax.grid(True, axis="x", alpha=0.15, linestyle=":")
        ax.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.text(0.5, -0.025, subtitle, ha="center", va="top", fontsize=8.5, color="#444444")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    render_figure(
        A78_DATA,
        "TimeLessFFT — Real-Time Audio DSP Head-to-Head on ARM64 Cortex-A78",
        "Source: HOST_TESTED on Motorola Edge 40 Neo (Cortex-A78, cpu7 pinned @ 2.50 GHz, NEON 128-bit, 5-run median, e2e contract, f32, N = 64..8192).",
        out_dir / "audio_f32_head_to_head_a78.png",
    )
    render_figure(
        ZEN1_DATA,
        "TimeLessFFT — Real-Time Audio DSP Head-to-Head on x86-64 Ryzen 3 2300U (Zen 1)",
        "Source: HOST_TESTED on AMD Ryzen 3 2300U (Zen 1, Windows 11, core 2 pinned, AVX2+FMA 256-bit, 5-run median, e2e contract, f32, N = 64..8192).",
        out_dir / "audio_f32_head_to_head_zen1.png",
    )
