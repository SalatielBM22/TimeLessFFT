# Contributing to TimeLessFFT (`timeless-fft`)

Thank you for considering contributing to **TimeLessFFT**! Before opening a Pull Request, please review the legal and engineering requirements below so your contribution can be merged smoothly.

## 1. Contributor License Agreement (CLA)

All external Pull Requests require accepting the [TimeLessFFT Contributor License Agreement (`CLA.md`)](./CLA.md). When you open a PR, the automated CLA check will prompt you to comment:

```text
I have read the CLA Document and I hereby sign the CLA
```

You only need to sign once across all future Pull Requests to this repository.

## 2. Strict Clean-Room Policy & License Hygiene

`TimeLessFFT` is licensed under **Apache-2.0** (`Copyright (c) 2026 SalatielBM22`).

- **No GPL / Copyleft Contamination:** Do **not** copy, translate, or inspect GPL/LGPL/AGPL source code (for example, FFTW3 source code). Implementing algorithms from peer-reviewed literature (e.g., Cooley-Tukey, Bailey 1990, Sorensen 1987, Frigo & Johnson 2005 *paper*, Takahashi 2019) is welcome.
- **Mandatory File Headers:** Every Rust source file under `src/`, `examples/`, `tests/`, and `build.rs` must begin with:

```rust
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
```

  Do not remove or overwrite existing copyright or SPDX headers. Contributors are credited via Git commit history and release notes. Header compliance is enforced automatically in CI by `scripts/check_headers.py`.

## 3. Core Engineering Invariants

Every change to the library crate (`src/`) must preserve:

1. **`#![no_std]` (`alloc`)** and **`#![forbid(unsafe_code)]`** — zero `unsafe` blocks anywhere in `src/` or `examples/`.
2. **Zero Execution Allocations** — all `forward_*`, `backward_*`, `convolve_*`, `zconvolve_accumulate*`, and `UnorderedSpectrum` bridge methods must perform zero heap allocations and contain zero inner-loop panics.
3. **Modularity** — keep logic modules cohesive and `<= 800 LOC`.
4. **Zero New Runtime Dependencies** — keep `Cargo.toml` lean (`fearless_simd` only).
5. **Cross-ISA Isolation** — x86-64 optimizations must not regress AArch64 NEON, and vice versa (`src/plan/tuning.rs`).

## 4. Verification Checklist Before Submitting a PR

Run these checks locally before pushing:

```bash
cargo fmt --all -- --check
cargo clippy --no-default-features -- -D warnings
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo test --no-default-features
cargo test --release --all-features
python3 scripts/check_headers.py
python3 scripts/sync_bench_docs.py --check
python3 scripts/verify_oracle_mpmath.py --level auto
```

For changes touching SIMD kernels (`src/kernels/`, `src/simd/`, `build.rs`), also run the loop-scoped assembly audit (`scripts/check_asm.py`) and include A/A-gated benchmark evidence (`benches/compare_rs/`) in your PR description.
