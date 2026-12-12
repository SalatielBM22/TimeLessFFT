## Summary

<!-- Briefly describe what this PR changes and which issue it addresses (e.g., Closes #34). -->

## Legal & Licensing Checklist

- [ ] I have read [`CLA.md`](../CLA.md) and will sign via the PR comment if prompted by the CLA check.
- [ ] **Clean-Room Guarantee:** This contribution contains no code copied, translated, or adapted from GPL/LGPL/AGPL sources (e.g., FFTW3) or unauthorized proprietary code.
- [ ] All new/edited `.rs` files preserve the required `// SPDX-License-Identifier: Apache-2.0` and `// Copyright (c) 2026 SalatielBM22` headers (`python3 scripts/check_headers.py`).

## Technical & Verification Checklist

- [ ] Preserves `#![no_std]` (`alloc`), `#![forbid(unsafe_code)]`, and zero allocations on execution paths.
- [ ] `cargo fmt --all -- --check` and `cargo clippy --all-targets --all-features -- -D warnings` pass.
- [ ] `cargo test --no-default-features` and `cargo test --release --all-features` pass.
- [ ] If kernels/benchmarks changed: 169-bit `mpmath` oracle (`scripts/verify_oracle_mpmath.py`), `scripts/check_asm.py`, and A/A-gated benchmarks pass with zero regression on other ISAs.
