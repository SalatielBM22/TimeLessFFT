# TimeLessFFT Agent Guidelines

Operational guide for contributors and coding agents working on **TimeLessFFT** (`timeless-fft`): build and test commands, accuracy and metrology rules, multi-ISA assembly audits, CPU-dependent tuning, benchmarking methodology, and repository invariants.

Every change must preserve the crate's non-negotiable contracts: `#![no_std]` (`alloc`), `#![forbid(unsafe_code)]`, Rust `2024` edition, **MSRV `1.93`**, Apache-2.0 clean-room licensing, zero heap allocations on execution paths, and `fearless_simd` as the sole default runtime dependency.

## Build, Lint, Doc & Packaging Commands

```bash
# Formatting and Clippy across all feature matrices
cargo fmt --all -- --check
cargo clippy --no-default-features -- -D warnings
cargo clippy --no-default-features --features num-complex -- -D warnings
cargo clippy --all-targets --all-features -- -D warnings

# Rustdoc with warnings denied (std and no_std)
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features

# Embedded no_std cross-checks (no_std + alloc, with and without num-complex)
cargo check --no-default-features --target aarch64-unknown-none
cargo check --no-default-features --target thumbv7em-none-eabihf
cargo check --no-default-features --target riscv32imac-unknown-none-elf
cargo check --no-default-features --features num-complex --target aarch64-unknown-none
cargo check --no-default-features --features num-complex --target thumbv7em-none-eabihf
cargo check --no-default-features --features num-complex --target riscv32imac-unknown-none-elf

# Header, benchmark-doc sync, and crate packaging verification
python3 scripts/check_headers.py
python3 scripts/sync_bench_docs.py --check
cargo publish --dry-run
```

## Test Commands

```bash
# Unit, integration, and doc tests across feature sets
cargo test --no-default-features
cargo test --no-default-features --features num-complex
cargo test --release --all-features
cargo test --doc

# Focused integration suites
cargo test --release --all-features --test fft_tests
cargo test --release --all-features --test ergun_verify
cargo test --release --all-features --test planner_wisdom
cargo test --release --all-features --test normalized_and_bridge
cargo test --release --all-features --test num_complex_interop
cargo test --release --all-features --test cmac_fdl
cargo test --release --all-features --test api_errors

# Runnable examples (smoke checks)
cargo run --release --example basic_fft
cargo run --release --example partitioned_convolution
cargo run --release --example spectrum_analyzer

# 169-bit mpmath / gmpy2 golden oracle (70/70 cases)
python3 scripts/verify_oracle_mpmath.py --level auto
python3 scripts/verify_oracle_mpmath.py --level sse42      # x86-64 forced 128-bit tier
```

## Accuracy & Metrology Checks

Never validate `f64` kernels against another `f64` FFT library (`RustFFT`, `PFFFT`, `FFTW3`, `zldsp_fft`): their rounding error is comparable to and correlated with `timeless-fft`'s, which rewards resembling another implementation rather than matching the exact DFT. Ground truth is the 169-bit (`mp.dps = 50`, exceeding IEEE 754 `binary128`) oracle in `scripts/verify_oracle_mpmath.py`, which evaluates the exact DFT over the quantized input $x_q$ dumped as raw IEEE 754 bytes by `examples/oracle_dump.rs`.

Which accuracy check a change requires:

- **Every change:** `cargo test --no-default-features`, `cargo test --no-default-features --features num-complex`, `cargo test --release --all-features`, and `cargo test --doc`. This runs `fft_tests` (including true IEEE 754 `f32` subnormals without mutating FTZ/DAZ), `ergun_verify` (Ergün 1995 $O(N \log N)$ algebraic linearity, shift modulation, impulse, unordered convolution, and bit-exact dyadic checks through `order = 20` across 5 BMOA stress families), `planner_wisdom`, `normalized_and_bridge`, `num_complex_interop`, `cmac_fdl`, and `api_errors`.
- **Changes that move data, refactor layouts, or eliminate bounds checks without changing arithmetic** (slicing, `ComplexSlot<F>`, `InLayout`/`OutLayout`, loop structure, schedule selection between identical paths): outputs must be **bit-identical** to `main` across `order = 0..=20` (`Cfft` forward/backward, `Rfft` forward/backward, `AoS`/`SoA`/`Interleaved`/`num-complex`, `f32`/`f64`). For interleaved and `num-complex` entrypoints, `tests/num_complex_interop.rs` enforces bit-exact parity with `*_aos` across `order = 0..=16` (`Cfft`) and `1..=16` (`Rfft`).
- **Changes to arithmetic, butterflies, twiddles, scaling, or stage schedules:** run the full 70-case 169-bit oracle (`python3 scripts/verify_oracle_mpmath.py --level auto`, plus `--level sse42` on x86-64 and NEON on AArch64). Judge forward, backward, convolution, and Parseval errors directly — do not rely on round-trip SNR alone, because conjugate twiddle errors partially cancel in a round-trip. Keep `CFFT`/`RFFT` SNR at `>= 133 dB` (`f32`) / `>= 307 dB` (`f64`) and bit-exact dyadic `b-dyad` checks at zero Parseval error.
- **Boundary & NaN/Inf invariants:** RFFT `DC` (`bin 0`) and `Nyquist` (`bin N/2`) imaginary slots must be written as `0.0` on forward transforms and **ignored on read** (never multiplied by `0.0`, which turns `NaN`/`±Inf` into `NaN`) in `backward_*`, `spec_mul`, `zconvolve_accumulate_soa`, and `ordered_*_to_unordered` bridges.
- **Exact dyadic normalization:** `*_normalized` backward variants (`Cfft`: `1 / N`, `Rfft`: `2 / N`) apply a separate branchless SIMD scaling pass (`src/api/scale.rs`) so unnormalized hot kernels and twiddle tables remain untouched and power-of-two scaling incurs 0 extra ULP outside subnormals.

## Assembly & Codegen Audit (`scripts/check_asm.py`)

Hot-loop codegen guarantees are enforced in CI across three targets (`aarch64-neon`, `x86_64-sse42`, `x86_64-avx2-fma`) using the official stable Rust toolchain (LLVM 23). A `rustc` linked against a different LLVM (such as a distribution build on LLVM 21) can schedule, spill, and size stack frames differently — always verify final assembly audits on the official toolchain matching CI.

```bash
# Verify the auditor's own synthetic regression suite first
python3 scripts/check_asm.py --self-test

# Disassemble the release bench binary (always pass -R on x86-64 PIE for GOT resolution)
cargo build --release --example bench
host="$(rustc -vV | sed -n 's/^host: //p')"
llvm_objdump="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-objdump"
"$llvm_objdump" -d -R --demangle target/release/examples/bench > target/bench.asm

# AArch64 NEON audit (peak_stack <= 1024 B; baseline: 944 B)
python3 scripts/check_asm.py \
  --arch aarch64 --max-stack 1024 \
  --check-hot-panics --check-no-alloc --check-hot-calls --forbid-neon-fneg \
  target/bench.asm

# x86-64 portable +sse4.2 multi-tier audit (peak_stack <= 2048 B; baseline: 1624 B)
RUSTFLAGS="-C target-feature=+sse4.2" cargo build --release --example bench
"$llvm_objdump" -d -R --demangle target/release/examples/bench > target/bench.asm
python3 scripts/check_asm.py \
  --arch x86_64 --max-stack 2048 \
  --check-hot-panics --check-no-alloc --check-hot-calls \
  target/bench.asm

# x86-64 AVX2+FMA (x86-64-v3) audit (peak_stack <= 2048 B; baseline: 2024 B)
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --example bench
"$llvm_objdump" -d -R --demangle target/release/examples/bench > target/bench.asm
python3 scripts/check_asm.py \
  --arch x86_64 --max-stack 2048 \
  --check-hot-panics --check-no-alloc --check-hot-calls --forbid-x86-vinsertps \
  target/bench.asm
```

Key audit semantics to preserve:

- **`--check-hot-panics`:** Fails if any instruction on a genuine CFG cycle (`_cycle_body`) calls a panic/bounds-check stub or branches (taken or fall-through) into a must-panic cold block (`find_cold_panic_insns` fixpoint). On x86-64 PIE binaries, `resolve_got_calls()` decodes dynamic relocations (`-R`, non-relaxable `R_X86_64_GOTPCREL` slots) so GOT-routed `panic_bounds_check` / `slice_index_fail` calls are never invisible. Entry checks outside the loop cycle remain allowed.
- **`--check-hot-calls`:** Fails on any unexpected non-panic `call`/`callq` (x86-64) or `bl`/`blr`/`blra*` (AArch64), direct or indirect, on a hot-loop CFG cycle. Outlined closures (`::{closure#`), iterator adapters (`core::iter::`), `memcpy`/`memset`/`memmove`, outlined `fearless_simd` op kernels, and indirect calls are forbidden everywhere, including orchestrators. Outer orchestrators may only call audited `#[inline(never)]` stage kernels listed in `HOT_CALL_ALLOWLIST` (each callee must itself match `HOT_KERNEL_RE`).
- **`--check-no-alloc`:** Zero heap allocator calls (`__rust_alloc`, `malloc`, `alloc::raw_vec`, etc.) anywhere inside matched hot kernels.
- **ISA-specific guards:** `--forbid-neon-fneg` on AArch64 (use `nmadd` / `mls` / sign-folded twiddles instead of `fneg` in complex multiplies); loop-scoped `--forbid-x86-vinsertps` on 256-bit x86-64 kernels.
- **Keeping new code paths audited:** When adding a new hot kernel or public layout entrypoint, make sure `examples/bench.rs` instantiates it (see `--interleaved-audit` and `--unordered-audit`) and `HOT_KERNEL_RE` in `scripts/check_asm.py` matches it. Add synthetic regression tests to `scripts/check_asm_selftest.py`.
- **Bounds-check elimination without `unsafe`:** Prefer `chunks_exact` / `as_chunks` zips (`TrustedRandomAccess`) for inner element loops, total buffer partitioning helpers in `src/kernels/split.rs` (`tail`, `seg`, `parts`, `strided_parts` and `_mut` variants) for per-stage/per-block slicing, `FixedIn<F, N>` / `InLayout` / `OutLayout` in `src/kernels/layout.rs` for monomorphized layout bodies, and `#[inline(never)]` per-layout stage functions when a multi-layout body risks exhausting LLVM's inliner and outlining `Zip::next`.

## Runtime SIMD Dispatch, Memory Layouts & Zero-`unsafe` Rules

- **SIMD tiers (`fearless_simd 1.3`):**
  - 128-bit (`f32x4`, `f64x2`): ARM64 NEON, x86-64 SSE4.2/SSE2, WASM SIMD128, scalar fallback (`Level::baseline()`).
  - 256-bit (`f32x8`, `f64x4`): x86-64 AVX2+FMA and AVX-512 (intentionally capped at 256-bit in `v0.1.x` to use EVEX 32 registers without 512-bit clock downclocking).
  - Never write raw platform intrinsics or `unsafe` blocks in `src/` or `examples/` (`#![forbid(unsafe_code)]`).
- **Recursive and `#[inline(never)]` kernels on x86-64:** A function that cannot inline into its caller's `simd.vectorize` closure compiles without target features on x86-64 and outlines every `fearless_simd` operation as a call. Re-enter `simd.vectorize(#[inline(always)] || ...)` inside `#[inline(never)]` stage kernels (see `radix4_dif_aosoa_depth_first`, `execute_stockham_micro`, `radix256/{first_pass,last_pass}.rs`).
- **Register pressure and stack ceilings:**
  - x86-64 AVX2 has 16 YMM registers (`KB = 1`, zero-spill `Radix4` vertical Bailey schedule, no 32-YMM `Radix16` stages).
  - AArch64 NEON has 32 vector registers (`KB = 2` in `radix4_aosoa`, `allow_128_radix16_first = true`, sub-pass `neon_subpass_fence()` in `l1_codelets/order7_neon.rs` to keep the LLVM 23 frame at `256 B` and overall peak `<= 1024 B`).
- **Array-of-pairs and optional `num-complex` interop:**
  - `Complex<F>` (`#[repr(C)]`) and interleaved `[re, im]` (`&[F]` viewed via `as_chunks::<2>()`) share one kernel implementation through `ComplexSlot<F>` (`src/simd/complex_slot.rs`).
  - Behind opt-in `feature = "num-complex"` (disabled by default; `num-complex 0.4` with `features = ["bytemuck"]`, `bytemuck 1`, both `default-features = false`), slice reinterpretation uses **`bytemuck::try_cast_slice` / `try_cast_slice_mut`** inside the sealed `Float` trait (`src/types.rs`).
  - **Forbidden:** `#[derive(bytemuck::Pod)]` on `timeless_fft::Complex<F>`, enabling `bytemuck/derive` (expands to `unsafe impl`), calling panicking `bytemuck::cast_slice` on `try_*` paths, or exposing `bytemuck` in any public type signature.
- **Unordered spectra (`UnorderedSpectrum<F>`):** Plan-tagged with `(order, layout_id)` in `src/spectrum.rs`; mismatches return `FftError::IncompatibleSpectrum`. `zconvolve_accumulate` and `zconvolve_accumulate_soa` branch once on `scaling == 1.0` to take the 4-FMA / 0-FMUL fast path (pre-scale IR partitions by `2.0 / N` at load time).

## CPU-Dependent Thresholds, `ArchTuning` & `Wisdom`

Microarchitecture-dependent parameters live in `src/plan/tuning.rs` (`ArchTuning`), populated from safe host/cache detection in `src/plan/microarch.rs` (`/proc/cpuinfo` + sysfs under `std`, static `target_arch` fallback in `no_std`):

- Profiles: `AmdZen1`, `AmdZen3Plus`, `IntelModern`, `Aarch64Neon`, `GenericX86_64`, `Generic`.
- Key parameters: `stockham_256_limit_{f32,f64}`, `bailey_128_start`, `bailey_256_batch`, `allow_128_radix16_first`, `use_x86_interleaved_order6`, `use_stockham_quad_pad`, `native_rfft_max_order`.
- **Cross-ISA isolation rule:** Never change a default threshold to help one CPU if it regresses another architecture. Record both accepted and rejected ablations honestly in `docs/ADR_X86_64_CACHE_AND_MICROKERNELS.md` (for example, `bailey_128_start = 15` gained `+30.6%` on Cortex-A78 `CFFT f64 32k` but regressed Neoverse-N2 by `-12..-20%`, so the deterministic default stayed `16` and host-adaptive selection belongs in `PlanMode::Measure` / `Wisdom`).
- **Adaptive planning (`PlanMode::Measure` & `Wisdom`):** `PlanMode::Deterministic` (default) performs zero measurement. `PlanMode::Measure` (`feature = "std"`) runs interleaved warmup + timed rounds within a `< 20 ms` wall-clock budget (`src/plan/measure.rs`) and caches winners in `Wisdom` (`timeless-fft-wisdom-v1`, `src/plan/wisdom.rs`). Foreign CPU fingerprints parse cleanly and are safely ignored; `Wisdom::from_text` must strictly reject semantically invalid `(domain, scalar, order, width_bits, schedule)` tuples with `FftError::InvalidWisdom`.

## Benchmarking Methodology & CI Runners

All performance claims must follow the repository's statistical and provenance protocol (see `docs/benchmarks/README.md` and `docs/ADR_X86_64_CACHE_AND_MICROKERNELS.md`):

- **Unified harness:** `benches/compare_rs` + `benches/compare_cpp/cpp_bench_ffi.cpp` run all libraries in a **single process** with **31 Fisher-Yates globally interleaved rounds**, BCa 95% bootstrap confidence intervals, pre-timing numerical SNR equivalence gates, pinned external C/C++ SHAs, and `manifest.json` provenance.
- **A/A noise-floor gating:** Every comparison must include an independent A/A control (`timeless_fft` vs. `timeless_fft_aa`). Never treat a shift inside the A/A noise band as a real gain or regression.
- **Code-layout and allocation-placement discipline:**
  - Short transforms can move several percent purely from code/buffer placement, and large native RFFTs (`N = 8k..64k`) can vary with heap allocation placement (`4K-aliasing`).
  - Only attribute a regression to code layout with concrete evidence: identical instruction counts/disassembly diff, sign flips across independent processes/seeds, or matched-layout controls.
  - On physical Linux/Android hosts, pin execution to a single performance core (`taskset`) and run multiple independent processes before drawing conclusions.
- **Cloud CI runners vs. physical hosts:** `.github/workflows/bench.yml` runs on shared VMs (`x86_64-avx2-fma-256bit`, `x86_64-sse42`, `aarch64-neon-128bit`) whose A/A noise floor is `±11–26%` and whose exact EPYC/Xeon/Neoverse SKU can vary across runs. When comparing across CI runs, normalize against unchanged size controls and competing engines (`PFFFT`, `zldsp_fft`) rather than raw GFLOPS alone.
- **Docs synchronization:** Whenever committed benchmark CSVs or summaries in `docs/benchmarks/` are updated, regenerate plots via `scripts/plot_ci_benchmarks.py` and verify `python3 scripts/sync_bench_docs.py --check` passes.

## Repository Layout & Code Conventions

```text
src/
├── lib.rs                 # Crate root (#![no_std], #![forbid(unsafe_code)], public re-exports)
├── error.rs               # FftError (core::error::Error), MAX_FFT_ORDER = 26, check_len
├── spectrum.rs            # Plan-tagged UnorderedSpectrum<F>
├── types.rs               # Float (sealed), Complex<F> + helpers, ComplexIn/ComplexOut views
├── api/                   # Public Cfft, Rfft, interleaved, num-complex, FDL CMAC, unordered, scale, dispatch
├── plan/                  # Constants, double-double twiddles, microarch, ArchTuning, Wisdom, Measure
├── simd/                  # SimdVec, FloatSimd, SimdPreferredWidth (128/256-bit), ComplexSlot
└── kernels/
    ├── small.rs           # Hard-coded small-order CFFT kernels (orders 0..=5)
    ├── l1_codelets/       # L1-resident N = 64..512 codelets (incl. order6_interleaved, order7_neon)
    ├── rfft_codelets.rs   # Fused L1 RFFT N = 128 codelets
    ├── rfft_native/       # Native real-data RFFT (radf4/8, radb4/8, L1, unordered, CMAC, bridge)
    ├── radix128/          # 128-bit AoSoA Stockham & depth-first DIF
    ├── radix256/          # 256-bit AoSoA Stockham, first/last passes, fused RFFT unpack
    ├── bailey/            # 2-pass Bailey 4-Step Batched AoSoA (scalar orchestrator + pass{1,2}_group)
    ├── execute/           # Top-level Stockham, Hybrid DIF + transpose_hybrid_tile, RFFT post/conv
    ├── layout.rs          # InLayout, OutLayout, Planes/PlanesMut, FixedIn<F, N>
    └── split.rs           # Total (never-panicking) slice partitioning helpers
build.rs                   # Build-time symbolic pending-phase (-i)^k R8/R16 codelet generator
tests/                     # Integration, Ergün, wisdom, bridge, num-complex, CMAC & error suites
examples/                  # basic_fft, partitioned_convolution, spectrum_analyzer, bench, oracle_dump
benches/                   # compare_rs, compare_cpp, fdl_cmac, rfft_schedule_ab
scripts/                   # check_asm.py, check_asm_selftest.py, verify_oracle_mpmath.py, check_headers.py, plots/sync
docs/                      # ARCHITECTURE_AND_LIMITATIONS.md, ADR_X86_64_CACHE_AND_MICROKERNELS.md, benchmarks/
```

Conventions:

- **Modularity:** Keep every logic source module `<= 800 LOC` (static LUT files like `src/plan/constants.rs` excepted).
- **Fallible-first API:** Every public fallible operation is `try_*` returning `Result<_, FftError>`, with a thin panicking wrapper delegating to it via `panic_fft_error`. Never introduce panic paths inside `try_*` methods or inner loops.
- **No silent stubs or placeholders:** Never commit stubbed kernels, `todo!()`, `unimplemented!()`, or `unreachable!()` on reachable layout arms.
- **Dependencies:** Keep `fearless_simd` as the sole default dependency. Any ecosystem interop (like `num-complex`) must be opt-in behind a `no_std`-compatible feature flag. Do not add heavy crates (such as `nalgebra`) to `[dev-dependencies]` or `[build-dependencies]`.
- **Scope boundaries (by design):** Power-of-two lengths (`2^k`, `order <= 26`) only; single-threaded kernels with per-plan owned scratch (no global mutable state); zero-`alloc` static bare-metal targets belong in the companion crate `rtfft-rs` rather than inflating `timeless-fft`.

## Licensing, Clean-Room & Git Hygiene

- **Mandatory file headers:** Every `.rs` file under `src/`, `examples/`, `tests/`, and `build.rs` must begin with:
  ```rust
  // SPDX-License-Identifier: Apache-2.0
  // Copyright (c) 2026 SalatielBM22
  ```
  Verify with `python3 scripts/check_headers.py`. Preserve existing `NOTICE` and derived-file attribution lines.
- **Strict clean-room compliance (`CLA.md`, `CONTRIBUTING.md`):** Never copy, translate, or inspect GPL/LGPL/AGPL source code (for example, FFTW3 C source) or unauthorized proprietary code. Implementing algorithms from published peer-reviewed papers (Cooley-Tukey, Sorensen 1987, Bailey 1990, Frigo & Johnson 2005 paper, Takahashi 2019) is encouraged.
- **Commit and PR hygiene:**
  - Keep commits scoped, verifiable, and free of temporary artifacts (`__pycache__/`, `*.pyc`, scratch CSVs, or build logs).
  - Do not add AI tool attribution trailers (`Co-Authored-By:` for bots/models, session URLs, or model banners) to commit messages, PR descriptions, or source files.
  - External contributors must sign the CLA in `CLA.md` when prompted by the CLA check.
  - Report verification results honestly with clear provenance (host-tested vs. CI-verified, exact toolchain version, and any unrun checks).
