#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Verify mandatory SPDX-License-Identifier and copyright headers on Rust sources."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPDX_LINE = "// SPDX-License-Identifier: Apache-2.0"
COPYRIGHT_RE = re.compile(r"^// Copyright \(c\) 2026(?:-20\d\d)? SalatielBM22$")


def collect_rust_files() -> list[Path]:
    files: list[Path] = []
    build_rs = ROOT / "build.rs"
    if build_rs.exists():
        files.append(build_rs)
    for directory in ("src", "examples", "tests"):
        base = ROOT / directory
        if base.exists():
            files.extend(sorted(base.rglob("*.rs")))
    return files


def main() -> int:
    files = collect_rust_files()
    failures: list[str] = []
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()[:6]
        has_spdx = any(line.strip() == SPDX_LINE for line in lines)
        has_copy = any(COPYRIGHT_RE.match(line.strip()) for line in lines)
        if not has_spdx or not has_copy:
            rel = path.relative_to(ROOT)
            missing = []
            if not has_spdx:
                missing.append("SPDX-License-Identifier: Apache-2.0")
            if not has_copy:
                missing.append("Copyright (c) 2026 SalatielBM22")
            failures.append(f"  - {rel}: missing {', '.join(missing)}")

    if failures:
        sys.stderr.write("Header audit FAILED:\n" + "\n".join(failures) + "\n")
        return 1

    print(f"Header audit PASS: {len(files)} Rust files verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
