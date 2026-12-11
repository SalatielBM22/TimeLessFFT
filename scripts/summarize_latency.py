#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Summarize per-call tail latency (p50/p95/p99/p99.9/max) and
out-of-place vs native in-place kernel separation from compare_rs v2 CSVs.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def summarize(csv_path: Path, title: str) -> str:
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("impl"):
                continue
            if r.get("status") != "PASS":
                raise RuntimeError(f"Non-PASS row found: {r}")
            rows.append(r)

    if not rows:
        raise ValueError(f"Empty CSV: {csv_path}")

    rounds = rows[0].get("rounds", "?")
    seed = rows[0].get("seed", "?")
    ns_all = sorted({int(r["N"]) for r in rows})

    md = [
        f"# {title}",
        "",
        f"- **Protocol**: `compare_rs` v2 (`rounds = {rounds}`, `seed = {seed}`, `N = {ns_all[0]}..{ns_all[-1]}`, 100% numerical SNR gate **PASS**).",
        "",
    ]

    # Part 1: Out-of-place vs Native In-Place Kernel Comparison
    # Index by (impl, domain, dtype, N, mode)
    by_key: dict[tuple[str, str, str, int, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_key[(r["impl"], r["domain"], r["dtype"], int(r["N"]), r["mode"])].append(r)

    has_native = any(r["mode"].startswith("in_place_native") for r in rows)
    if has_native:
        md.extend([
            "## 1. API Out-of-Place vs. Native In-Place Kernel Separation",
            "",
            "Isolates the artificial `copy_from_slice` input-copy overhead imposed on in-place libraries (`realfft`, `PhastFT` CFFT, `RustFFT` in-place) vs. uniform out-of-place API calls.",
            "",
            "| Domain / Type | Library | Out-of-Place Mode | Native Kernel Mode | Geo Copy Overhead | `TimeLessFFT` vs. Out-of-Place | `TimeLessFFT` vs. Native |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
        ])

        comparisons = [
            ("CFFT", "f32", "rustfft", "out_of_place_ordered", "in_place_native"),
            ("CFFT", "f32", "phastft", "out_of_place_copy_soa", "in_place_native_soa"),
            ("CFFT", "f64", "rustfft", "out_of_place_ordered", "in_place_native"),
            ("CFFT", "f64", "phastft", "out_of_place_copy_soa", "in_place_native_soa"),
            ("RFFT", "f32", "realfft", "out_of_place_copy_in", "in_place_native"),
            ("RFFT", "f64", "realfft", "out_of_place_copy_in", "in_place_native"),
        ]
        for domain, dtype, lib, oop_mode, nat_mode in comparisons:
            copy_ratios, vs_oop, vs_nat = [], [], []
            for n in ns_all:
                oop_list = by_key.get((lib, domain, dtype, n, oop_mode))
                nat_list = by_key.get((lib, domain, dtype, n, nat_mode))
                tl_list = by_key.get(("timeless_fft", domain, dtype, n, "out_of_place_ordered"))
                if oop_list and nat_list and tl_list:
                    t_oop = float(oop_list[0]["median_s"])
                    t_nat = float(nat_list[0]["median_s"])
                    t_tl_oop = float(tl_list[0]["median_s"])
                    t_tl_nat = float(tl_list[-1]["median_s"])
                    copy_ratios.append(t_oop / t_nat)
                    vs_oop.append(t_oop / t_tl_oop)
                    vs_nat.append(t_nat / t_tl_nat)
            if copy_ratios:
                ovh_pct = (geomean(copy_ratios) - 1.0) * 100.0
                md.append(
                    f"| `{domain} {dtype}` | `{lib}` | `{oop_mode}` | `{nat_mode}` | "
                    f"{ovh_pct:+.1f}% | **{geomean(vs_oop):.3f}×** | **{geomean(vs_nat):.3f}×** |"
                )
        md.append("")

    # Part 2: Per-call tail latency profile for TimeLessFFT (and peers)
    lat_rows = [r for r in rows if r.get("p50_ns")]
    if lat_rows:
        md.extend([
            "## 2. Per-Call Tail Latency Profile (`TimeLessFFT`, Out-of-Place Ordered)",
            "",
            "| Domain / Type | `N` | `p50` (ns) | `p95` (ns) | `p99` (ns) | `p99.9` (ns) | `max` (ns) | `p99 / p50` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        seen = set()
        for domain in ("CFFT", "RFFT"):
            for dtype in ("f32", "f64"):
                for n in ns_all:
                    key = ("timeless_fft", domain, dtype, n, "out_of_place_ordered")
                    if key in by_key and key not in seen:
                        seen.add(key)
                        r = by_key[key][0]
                        if not r.get("p50_ns"):
                            continue
                        p50 = float(r["p50_ns"])
                        p95 = float(r["p95_ns"])
                        p99 = float(r["p99_ns"])
                        p999 = float(r["p999_ns"])
                        mx = float(r["max_ns"])
                        ratio = p99 / p50 if p50 > 0 else 0.0
                        md.append(
                            f"| `{domain} {dtype}` | {n} | {p50:.1f} | {p95:.1f} | {p99:.1f} | {p999:.1f} | {mx:.1f} | {ratio:.2f}× |"
                        )
        md.append("")

    return "\n".join(md)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--title", type=str, default="Tail Latency & Native Kernel Separation")
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    md = summarize(args.csv, args.title)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
