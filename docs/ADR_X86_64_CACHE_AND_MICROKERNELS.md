# ADR-001: x86-64 Cache Blocking, 16-YMM Microkernels, and Library-Level Anti-4K-Aliasing

- **Status:** Accepted
- **Date:** 2026-12-11
- **Branch:** `perf/x86-64-cache-and-microkernels` (base `main` @ `1d6aa0f`)
- **Scope:** `x86_64` (SSE4.2 128-bit and AVX2+FMA 256-bit). **Golden Invariant:** zero behavioral or performance regression on `aarch64` NEON.

## 1. Context & Forensic Findings (Phase 0)

Forensic benchmarking and disassembly on `main` (`1d6aa0f`) across Intel Xeon 6973P-C/6975P-C (CI), AMD Ryzen 3 PRO 2300U Zen 1 (physical host, core 2 pinned), and ARM Cortex-A78 (physical host, `cpu7` pinned) exposed five root causes specific to `x86_64`:

1. **Out-of-L1d Stockham Valley (`CFFT f32 8k–16k`, `CFFT f64 4k–32k`)**:
   - `src/plan/mod.rs` fixes `stockham_limit = 15` (`f32`) and `16` (`f64`) on 256-bit targets, keeping `CFFT f32 8k/16k` (128–256 KiB ping-pong) and `CFFT f64 4k..32k` (128 KiB–1 MiB ping-pong) in 6–7 full Stockham passes instead of 2-pass Bailey 4-Step.
2. **Bailey 256-bit L1d Overflow on Zen 1 (`src/kernels/bailey.rs:226, 888–935`)**:
   - On 256-bit targets, `BaileyState` allocates `5` scratch buffers (`B = 4` gather batching = `5 × 16 KiB = 80 KiB` at `N = 65536`), overflowing Zen 1's 32 KiB L1d (and Xeon's 48 KiB L1d) while also executing `VertStage::Radix8` with YMM spills. Consequently, Bailey regressed on Zen 1 (`CFFT f32`: `18.2 → 14.9 → 13.5 GFLOPS`; `CFFT f64`: `9.7 → 5.9 GFLOPS`).
3. **16-YMM Register Saturation, GPR Spills (9-way `.zip()`), and `vzeroupper` Bloat**:
   - `llvm-objdump` / `check_asm.py` on `SalatielPC` measured `562–602` spills (`103` YMM spills in `execute_stockham_cfft_256<f64>`), `1048–1080 B` frames, and `122–150` `vzeroupper` instructions (including non-inlined `Zip::new` calls and cold panic pads).
   - `radix8_first_256` / `radix8_last_256` hold 8 complex vectors (`16 YMM`) plus twiddles and constants, exceeding x86-64's 16 YMM registers.
   - `l1_codelets.rs` (`order = 7`, `N = 128`) loads 16 complex vectors (`32 YMM`) simultaneously.
   - `execute_stockham_cfft_256` and `execute_stockham_cfft_256_rfft_fused` only dispatch `radix4_stage_256` in their intermediate loops, silently ignoring `StageType::Radix8`.
4. **4K-Aliasing Sensitivity Driving Reproducible `A/A` Drift (`±26–36%` CI, `±16–19%` Zen 1)**:
   - `CfftState` lacks workspace cache-coloring (`split_colored_workspace` only exists in `rfft_native.rs`), and Stockham quadrant strides (`n/2`, `n/4`) are exact multiples of `4096 B` for `N >= 4k` (`f64`) and `N >= 8k` (`f32`). Independent heap allocations for `timeless_fft` and `timeless_fft_aa` in `compare_rs` therefore land at different `addr mod 4096` offsets, exposing genuine library 4K-aliasing sensitivity.
5. **RFFT Post-2k Cliff (`RFFT f64 4k–64k`, `RFFT f32 32k–64k`)**:
   - `rfft_native` runs out-of-L1d Stockham up to `order = 15` (`f32`) / `13` (`f64`), and larger sizes fall back to slow `Cfft(N/2)` + separate post-pass when Bailey is active.

## 2. Literature Foundation (Verified References)

1. **Bailey, D. H. (1990).** *"FFTs in External or Hierarchical Memory."* *The Journal of Supercomputing*, 4(1), 23–35. DOI: `10.1007/BF00162341`.
   - Decomposes $N = R \times C$ into 2 full-array passes with cache-resident vertical/horizontal sub-FFTs, replacing $O(\log_r N)$ out-of-L1d Stockham passes with 2 passes plus fused twiddles and micro-transposes.
2. **Takahashi, D. (2019).** *Fast Fourier Transform Algorithms for Parallel Computers.* High-Performance Computing Series 2, Springer. DOI: `10.1007/978-981-13-9965-7`.
   - Blocked six-step/four-step FFT with $O(\sqrt{N})$ L1-resident scratch and transposed output eliminating the redundant final global transpose.
3. **Frigo, M. & Johnson, S. G. (2005).** *"The Design and Implementation of FFTW3."* *Proceedings of the IEEE*, 93(2), 216–231. DOI: `10.1109/JPROC.2004.840301`.
   - Demonstrates why per-architecture planning (matching register count and L1d associativity) and straight-line baselets outperform one-size-fits-all schedules.
4. **Sorensen, H. V., Jones, D. L., Heideman, M. T., & Burrus, C. S. (1987).** *"Real-Valued Fast Fourier Transform Algorithms."* *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 35(6), 849–863.
   - Establishes the trade-off between direct real-valued Stockham FFT (optimal while L1d-resident) and length-$N/2$ complex FFT + symmetric Hermitian unpack (optimal when combined with cache-blocked $N/2$ CFFT).
5. **Fog, A. (2024).** *The Microarchitecture of Intel, AMD, and VIA CPUs* & *Instruction Tables*. Technical University of Denmark.
   - Documents x86-64 16-YMM register budget, 4K-aliasing store-to-load forwarding stalls (`±128 B mod 4096 B`), Port 5 shuffle saturation (`vperm2f128`/`vshufps`), and Zen 1 double-pumped 128-bit AVX2 execution vs. native 256-bit Intel Xeon.

## 3. Architectural Decisions

1. **Isolated Per-Architecture Tuning (`src/plan/tuning.rs` — Phase 2)**:
   - Centralize architecture-specific thresholds and kernel policies (`#[cfg(target_arch = "x86_64")]` vs. `#[cfg(target_arch = "aarch64")]`): Stockham/Bailey byte-footprint cutoffs, vertical Bailey radix policy, 256-bit Bailey batch size `B`, and `native_rfft_max_order`.
   - Guarantee `aarch64` NEON paths remain bit-identical and untouched.
2. **Codegen Hygiene & Extended Assembly Audit (Phase 3.1)**:
   - Extend `scripts/check_asm.py` to cover `rfft_native`, `l1_codelets`, and `bailey`, and report inner-loop spills and `vzeroupper` counts (`lo <= addr <= hi`) separately from cold panic pads/prologues.
   - Fix `StageType::Radix8` dispatch in `execute_stockham_cfft_256` and `execute_stockham_cfft_256_rfft_fused`.
   - Replace 9-way `.chunks_exact().zip()` chains with low-GPR-pressure slice loops; use `#[inline(never)]` stage boundaries where needed to curb frame bloat.
   - Eliminate simultaneous 16-complex (`32 YMM`) live sets in `l1_codelets.rs` (`order = 7`) and audit `f32x8::store_aos_slice`.
   - Add library-level 4K-aliasing workspace cache-coloring (`split_colored_cfft_workspace`) in `CfftState` (never masking A/A drift in the benchmark harness).
3. **Fix `bailey.rs` Before Threshold Ablation (Phase 3.2)**:
   - Under `x86_64`, reduce 256-bit Bailey batching from `B = 4` (`5` scratch buffers, `80 KiB`) to `B = 1` or `B = 2` (`<= 24 KiB` fitting inside 32 KiB L1d) and switch `plan_vert_stages` on `x86_64` to zero-spill `Radix4` stages (`Radix4First` + `Radix4*`, with at most one `Radix8First` on odd orders).
   - Ablate `order = 12..15` (`f32` and `f64`) on `SalatielPC` (Zen 1) comparing cache-colored Stockham vs. fixed Bailey 4-Step, selecting thresholds that improve Zen 1 without regressing Xeon CI.
4. **RFFT Post-2k & Small-`N` `CFFT f32` (Phases 3.3–3.4)**:
   - Tune `x86_64` `native_rfft_max_order` and combine Bailey `Cfft(N/2)` with L1-tiled symmetric unpack (or Pass-2 fusion).
   - Verify pure 128-bit `Level::Sse4_2` explicitly on `SalatielPC` in addition to runtime-AVX2 `+sse4.2` and `x86-64-v3`.
5. **Honest Benchmarking & Release Hygiene (Phases 4–5)**:
   - Keep independent heap allocations in `compare_rs` so A/A drift remains an honest detector (`<= 5%` gate for local publication runs; cloud CI runs explicitly labeled).
   - Update `README.md` and `docs/` with ISA-separated tables and verify all `crates.io` gates (`cargo test`, `clippy -D warnings`, doctests, `no_std`, `cargo package --list`, 169-bit `mpmath` oracle, NEON zero-regression).
