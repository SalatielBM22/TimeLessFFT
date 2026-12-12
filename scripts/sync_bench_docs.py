#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Synchronize benchmark summary tables in README.md and docs/benchmarks/README.md
from the canonical per-target summary.md (and optional manifest.json) files under
docs/benchmarks/ci/ and docs/benchmarks/hosts/.

Usage:
  python3 scripts/sync_bench_docs.py          # update docs in place
  python3 scripts/sync_bench_docs.py --check  # exit 1 if any synced block drifted
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START_MARKER = "<!-- BENCH_SYNC:START -->"
END_MARKER = "<!-- BENCH_SYNC:END -->"

CI_TARGETS = [
    ("x86_64-sse42", "runtime AVX2"),
    ("x86_64-avx2-fma-256bit", None),
    ("aarch64-neon-128bit", None),
]

DOCS_CI_ORDER = [
    ("1.1", "aarch64-neon-128bit", None),
    ("1.2", "x86_64-avx2-fma-256bit", "`x86-64-v3`"),
    ("1.3", "x86_64-sse42", "`+sse4.2` Binary + Runtime AVX2 Dispatch"),
]

HOST_TARGETS = [
    ("ryzen-2300u-zen1-avx2", "Zen 1, core 2"),
    ("cortex-a78-neon-128bit", "Dimensity 7030, `cpu7`"),
]

HEADER_RE = re.compile(r"^###\s+Architecture:\s+`([^`]+)`\s+\((.+)\)\s*$")
ROW_RE = re.compile(
    r"^\|\s*`([^`]+)`\s*\|\s*([0-9.]+)\s+GFLOPS\s*\|"
    r"\s*(?:\*\*([0-9.]+)×\*\*|—)\s*\|"
    r"\s*(?:\*\*([0-9.]+)×\*\*|—)\s*\|"
    r"\s*(?:\*\*([0-9.]+)×\*\*|—)\s*\|"
    r"\s*(?:\*\*([0-9.]+)×\*\*|—)\s*\|$"
)


@dataclass(frozen=True)
class MetricRow:
    peak_gflops: float
    vs_zldsp: float | None
    vs_pffft: float | None
    vs_rust: float | None
    vs_phast: float | None


@dataclass(frozen=True)
class TargetSummary:
    label: str
    cpu: str
    rows: dict[str, MetricRow]
    aa_note: str | None
    manifest: dict | None


def parse_summary(target_dir: Path) -> TargetSummary:
    summary_path = target_dir / "summary.md"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    label = target_dir.name
    cpu = "Unknown CPU"
    rows: dict[str, MetricRow] = {}
    aa_note: str | None = None

    for raw_line in summary_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        m_hdr = HEADER_RE.match(line)
        if m_hdr:
            label = m_hdr.group(1)
            cpu = m_hdr.group(2)
            continue
        m_row = ROW_RE.match(line)
        if m_row:
            key = m_row.group(1)
            rows[key] = MetricRow(
                peak_gflops=float(m_row.group(2)),
                vs_zldsp=float(m_row.group(3)) if m_row.group(3) else None,
                vs_pffft=float(m_row.group(4)) if m_row.group(4) else None,
                vs_rust=float(m_row.group(5)) if m_row.group(5) else None,
                vs_phast=float(m_row.group(6)) if m_row.group(6) else None,
            )
            continue
        if line.startswith("> **A/A Noise-Floor Band**"):
            aa_note = line

    manifest_path = target_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    return TargetSummary(label=label, cpu=cpu, rows=rows, aa_note=aa_note, manifest=manifest)


def short_cpu_name(cpu: str) -> str:
    for token in (
        "EPYC 9V45",
        "EPYC 9V74",
        "EPYC 7763",
        "Xeon(R) 6975P-C",
        "Xeon(R) 6973P-C",
        "Neoverse-V3",
        "Neoverse-N2",
    ):
        if token in cpu:
            return token.replace("(R)", "")
    return cpu


def fmt_ratio_2dp(val: float | None) -> str:
    if val is None:
        return "—"
    rounded = round(val, 2)
    text = f"`{rounded:.2f}×`"
    return f"**{text}**" if rounded >= 1.00 else text


def fmt_ratio_3dp(val: float | None) -> str:
    if val is None:
        return "—"
    return f"**{val:.3f}×**"


def fmt_quad(row: MetricRow) -> str:
    return " / ".join([
        fmt_ratio_2dp(row.vs_zldsp),
        fmt_ratio_2dp(row.vs_pffft),
        fmt_ratio_2dp(row.vs_rust),
        fmt_ratio_2dp(row.vs_phast),
    ])


def build_readme_block(
    ci_map: dict[str, TargetSummary],
    host_map: dict[str, TargetSummary],
) -> str:
    lines = [
        "| Target (Hardware) | Peak `RFFT f32` | `CFFT f32` (C++ / PFFFT / RustFFT / PhastFT) | `CFFT f64` (C++ / PFFFT / RustFFT / PhastFT) | `RFFT f32` (C++ / PFFFT / realfft / PhastFT) | `RFFT f64` (C++ / PFFFT / realfft / PhastFT) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: |",
    ]
    for label, note in CI_TARGETS:
        s = ci_map[label]
        hw = short_cpu_name(s.cpu)
        hw_desc = f"{hw}, {note}" if note else hw
        peak = s.rows["RFFT f32"].peak_gflops
        lines.append(
            f"| **CI `{label}`** ({hw_desc}) | **{peak:.2f} GFLOPS** | "
            f"{fmt_quad(s.rows['CFFT f32'])} | {fmt_quad(s.rows['CFFT f64'])} | "
            f"{fmt_quad(s.rows['RFFT f32'])} | {fmt_quad(s.rows['RFFT f64'])} |"
        )
    for label, hw_desc in HOST_TARGETS:
        s = host_map[label]
        peak = s.rows["RFFT f32"].peak_gflops
        lines.append(
            f"| **Host `{label}`** ({hw_desc}) | **{peak:.2f} GFLOPS** | "
            f"{fmt_quad(s.rows['CFFT f32'])} | {fmt_quad(s.rows['CFFT f64'])} | "
            f"{fmt_quad(s.rows['RFFT f32'])} | {fmt_quad(s.rows['RFFT f64'])} |"
        )
    return "\n".join(lines)


def build_docs_ci_block(ci_map: dict[str, TargetSummary]) -> str:
    run_ids = sorted({
        str(s.manifest["github_run_id"])
        for s in ci_map.values()
        if s.manifest and s.manifest.get("github_run_id")
    })
    run_note = (
        f" (CI run `{', '.join(run_ids)}`)"
        if run_ids
        else " (synced directly from `docs/benchmarks/ci/*/summary.md`)"
    )
    lines = [
        f"Generated automatically by [`.github/workflows/bench.yml`](../../.github/workflows/bench.yml){run_note}.",
        "",
    ]
    for sec, label, suffix in DOCS_CI_ORDER:
        s = ci_map[label]
        title_cpu = f"{s.cpu} ({suffix})" if suffix else s.cpu
        lines.extend([
            f"### {sec} `{label}` — {title_cpu}",
            "",
            f"- Raw CSV: [`ci/{label}/bench_{label}.csv`](./ci/{label}/bench_{label}.csv)",
            f"- Summary: [`ci/{label}/summary.md`](./ci/{label}/summary.md)",
        ])
        if s.manifest is not None:
            lines.append(f"- Manifest: [`ci/{label}/manifest.json`](./ci/{label}/manifest.json)")
        lines.extend([
            "",
            "| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for key in ("CFFT f32", "CFFT f64", "RFFT f32", "RFFT f64"):
            r = s.rows[key]
            lines.append(
                f"| `{key}` | {r.peak_gflops:.2f} GFLOPS | "
                f"{fmt_ratio_3dp(r.vs_zldsp)} | {fmt_ratio_3dp(r.vs_pffft)} | "
                f"{fmt_ratio_3dp(r.vs_rust)} | {fmt_ratio_3dp(r.vs_phast)} |"
            )
        if s.aa_note:
            lines.extend(["", s.aa_note])
        lines.extend([
            "",
            f"![Throughput — {label}](./ci/{label}/throughput_{label}.png)",
            "",
            f"![Speedup — {label}](./ci/{label}/speedup_{label}.png)",
            "",
        ])
    return "\n".join(lines).rstrip()


def replace_synced_block(text: str, new_body: str, path: Path) -> str:
    pattern = re.compile(
        rf"({re.escape(START_MARKER)}\n)(.*?)(\n{re.escape(END_MARKER)})",
        re.DOTALL,
    )
    if not pattern.search(text):
        raise ValueError(
            f"Markers {START_MARKER} / {END_MARKER} not found in {path}"
        )
    return pattern.sub(rf"\g<1>{new_body}\g<3>", text, count=1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync benchmark tables from canonical CI summaries.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify docs are in sync without writing; exit non-zero on drift.",
    )
    args = parser.parse_args()

    ci_map = {
        label: parse_summary(ROOT / "docs" / "benchmarks" / "ci" / label)
        for label, _ in CI_TARGETS
    }
    host_map = {
        label: parse_summary(ROOT / "docs" / "benchmarks" / "hosts" / label)
        for label, _ in HOST_TARGETS
    }

    targets = [
        (ROOT / "README.md", build_readme_block(ci_map, host_map)),
        (ROOT / "docs" / "benchmarks" / "README.md", build_docs_ci_block(ci_map)),
    ]

    drifted = False
    sse42_cpu = ci_map["x86_64-sse42"].cpu
    raw_chart_url = "https://raw.githubusercontent.com/SalatielBM22/TimeLessFFT/main/docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42.png"
    chart_re = re.compile(
        r"!\[Throughput — x86_64-sse42 \([^)]*\)\]\((?:\./docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42\.png|https://raw\.githubusercontent\.com/SalatielBM22/TimeLessFFT/main/docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42\.png)\)"
    )
    chart_repl = f"![Throughput — x86_64-sse42 ({sse42_cpu}, +sse4.2 binary with runtime AVX2)]({raw_chart_url})"

    for path, new_body in targets:
        old_text = path.read_text(encoding="utf-8")
        new_text = replace_synced_block(old_text, new_body, path)
        if path.name == "README.md" and path.parent == ROOT:
            new_text = chart_re.sub(chart_repl, new_text, count=1)
        if old_text != new_text:
            if args.check:
                drifted = True
                rel = path.relative_to(ROOT)
                sys.stderr.write(f"DRIFT DETECTED in {rel} (run `python3 scripts/sync_bench_docs.py`):\n")
                diff = difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
                sys.stderr.writelines(list(diff)[:80])
            else:
                path.write_text(new_text, encoding="utf-8")
                print(f"Updated {path.relative_to(ROOT)}")
        else:
            if not args.check:
                print(f"Already in sync: {path.relative_to(ROOT)}")

    if args.check:
        if drifted:
            return 1
        print("Benchmark docs sync check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
