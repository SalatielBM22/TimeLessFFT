#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Render Cortex-A78 benchmark comparison charts (throughput & speedup) from CSV."""
import csv
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "cortex_a78_phase4_final.csv")

with open(CSV_PATH, newline="") as f:
    rows = list(csv.DictReader(f))

data = {}
for r in rows:
    data[(r["impl"], r["domain"], r["dtype"], int(r["N"]))] = (
        float(r["median_us"]),
        float(r["mflops"]),
    )

Ns = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

def geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))

plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "zldsp_rs": "#0F766E",
    "zldsp_cpp": "#2563EB",
    "realfft": "#D97706",
    "microfft_scalar": "#DC2626",
}
LABELS = {
    "zldsp_rs": "TimeLessFFT (Rust + FFTL R8/R16)",
    "zldsp_cpp": "zldsp_fft (C++ Highway)",
    "realfft": "realfft 3.5.1 (rustfft NEON)",
    "microfft_scalar": "microfft 0.6.0 (Scalar)",
}
MARKERS = {"zldsp_rs": "o", "zldsp_cpp": "s", "realfft": "^", "microfft_scalar": "D"}

# 1. 2x2 Throughput (GFLOPS)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
panels = [
    ("CFFT", "f32", "CFFT f32 (NEON 128-bit)"),
    ("CFFT", "f64", "CFFT f64 (NEON 128-bit)"),
    ("RFFT", "f32", "RFFT f32 (NEON 128-bit)"),
    ("RFFT", "f64", "RFFT f64 (NEON 128-bit)"),
]
for ax, (dom, dt, title) in zip(axes.flat, panels):
    for impl in ("zldsp_rs", "zldsp_cpp", "realfft", "microfft_scalar"):
        xs, ys = [], []
        for n in Ns:
            if (impl, dom, dt, n) in data:
                xs.append(n)
                ys.append(data[(impl, dom, dt, n)][1] / 1000.0)
        if xs:
            lw = 2.4 if impl == "zldsp_rs" else 1.8
            ls = "-" if impl in ("zldsp_rs", "zldsp_cpp") else "--"
            ax.plot(
                xs, ys, label=LABELS[impl], color=COLORS[impl],
                marker=MARKERS[impl], linewidth=lw, linestyle=ls, markersize=5.5,
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) if n < 1024 else f"{n//1024}K" for n in Ns])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Throughput (GFLOPS)")
    ax.legend(frameon=True, fontsize=8.5, loc="best")

axes[1, 0].set_xlabel("FFT Size (N)")
axes[1, 1].set_xlabel("FFT Size (N)")
fig.suptitle(
    "ARM64 Cortex-A78 (taskset 80, 11-round median): TimeLessFFT vs C++ zldsp_fft, realfft & microfft",
    fontsize=12.5, fontweight="bold", y=0.98,
)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(HERE, "cortex_a78_throughput.png"), dpi=160)
plt.close(fig)

# 2. 1x2 Relative Speedup
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axes[0]
for dom, dt, col, mk in [
    ("CFFT", "f64", "#0F766E", "o"),
    ("RFFT", "f64", "#0284C7", "s"),
    ("RFFT", "f32", "#7C3AED", "^"),
    ("CFFT", "f32", "#EA580C", "D"),
]:
    ys = [data[("zldsp_cpp", dom, dt, n)][0] / data[("zldsp_rs", dom, dt, n)][0] for n in Ns]
    ax.plot(Ns, ys, label=f"{dom} {dt} (geo {geomean(ys):.2f}x)", color=col, marker=mk, linewidth=2.0)
ax.axhline(1.0, color="#111827", linestyle=":", linewidth=1.4, label="1.00x parity with C++")
ax.set_xscale("log", base=2)
ax.set_xticks(Ns)
ax.set_xticklabels([str(n) if n < 1024 else f"{n//1024}K" for n in Ns])
ax.set_title("Speedup vs Original C++ zldsp_fft (Higher = Rust Faster)", fontweight="bold")
ax.set_xlabel("FFT Size (N)")
ax.set_ylabel("Speedup Ratio: t(C++) / t(Rust)")
ax.legend(frameon=True, fontsize=8.5)

ax = axes[1]
for impl, dom, dt, lbl, col, mk in [
    ("realfft", "RFFT", "f32", "vs realfft 3.5.1 (RFFT f32)", "#D97706", "^"),
    ("realfft", "RFFT", "f64", "vs realfft 3.5.1 (RFFT f64)", "#B45309", "v"),
    ("microfft_scalar", "CFFT", "f32", "vs microfft 0.6.0 (CFFT f32)", "#DC2626", "D"),
    ("microfft_scalar", "RFFT", "f32", "vs microfft 0.6.0 (RFFT f32)", "#991B1B", "o"),
]:
    xs = [n for n in Ns if (impl, dom, dt, n) in data]
    ys = [data[(impl, dom, dt, n)][0] / data[("zldsp_rs", dom, dt, n)][0] for n in xs]
    ax.plot(xs, ys, label=f"{lbl} (geo {geomean(ys):.2f}x)", color=col, marker=mk, linewidth=2.0)
ax.axhline(1.0, color="#111827", linestyle=":", linewidth=1.4)
ax.set_xscale("log", base=2)
ax.set_xticks(Ns)
ax.set_xticklabels([str(n) if n < 1024 else f"{n//1024}K" for n in Ns])
ax.set_title("Speedup vs Rust Ecosystem (realfft & microfft)", fontweight="bold")
ax.set_xlabel("FFT Size (N)")
ax.set_ylabel("Speedup Ratio: t(competitor) / t(TimeLessFFT)")
ax.legend(frameon=True, fontsize=8.5)

fig.suptitle(
    "TimeLessFFT (FFTL Symbolic R8/R16) — Relative Speedup on ARM64 Cortex-A78",
    fontsize=12.5, fontweight="bold", y=0.98,
)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(HERE, "cortex_a78_speedup.png"), dpi=160)
plt.close(fig)
print("Charts rendered successfully.")
