# Changelog

All notable changes to `timeless-fft` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Ordered Hermitian SoA FDL multiply-accumulate (#52)**: `Rfft::try_zconvolve_accumulate_soa` / `zconvolve_accumulate_soa` accumulate `acc[k] += a[k] * b[k] * scaling` over `size / 2 + 1` bins with zero allocations, treating DC and Nyquist as purely real (`NaN`/`Inf` in `im[0]` / `im[size / 2]` never reach the output).

### Changed
- **4-FMA unit-scale CMAC fast path (#52)**: `zconvolve_accumulate` (native and fallback layouts) and the new ordered SoA CMAC branch once on `scaling == 1.0` and run 4 FMAs per complex vector instead of 4 FMA + 2 MUL (pre-scale IR partitions by `2.0 / size` at load time). Cortex-A78: `1.04-1.20x` on cache-resident FDLs (`N = 512`), neutral when memory-bound; Zen 1: `1.05-1.12x` (19/32 cases above the A/A band). General `scaling` unchanged vs. `main` in in-process A/B: A78 32/32 inside the A/A band; Zen 1 32/32 under layout-normalized codegen (the default-layout build shows a deterministic `~10 ns`/call code-layout effect at small `N`, see `docs/benchmarks/hosts/ryzen-2300u-zen1-avx2/fdl_cmac_ab_*_issue52.csv`).
- **AArch64 native RFFT up to `N = 65536` (#37, H-D3b)**: `ArchTuning::native_rfft_max_order` on `aarch64` rises from `14` (`f32`) / `13` (`f64`) to `16`, replacing the `Cfft(N/2)` + unpack path at `N = 16384..65536`. Cortex-A78 (31 interleaved rounds, BCa 95% CI outside the A/A band): forward `1.08-1.28x`, backward `1.10-1.30x`; 169-bit oracle at `N = 16384/65536`: `f64` `>= 311 dB`, `f32` `>= 136 dB`.
- **NEON CFFT f32 small-N (#37, H-D2a/H-D2c)**: `f32x4` `load_aos_slice`/`store_aos_slice` now load/store in memory order and `unzip`/`zip` (they were lowered to per-lane `ld1 {v.s}[k]` gathers), and CFFT f32 `N = 128` AoS on `aarch64` runs the `16x8` L1 codelet's 4-lane path (sub-pass `compiler_fence`s keep LLVM from forwarding its `mid` round trip through registers: frame 1184 -> 256 B). Cortex-A78, rustc 1.100.1 (LLVM 23), in-process A/B vs. `0.1.0`: `N = 64` `1.13x`, `N = 128` `1.15x`, `N = 256..2048` `+0.5..1.5%`; f64 unchanged.
- CMAC and `spec_mul` kernels moved from `rfft_native/unordered.rs` (826 LOC) to `rfft_native/cmac.rs`; every logic module is now `<= 800 LOC`.

### Fixed
- `scripts/check_asm.py` now audits the `dispatch_zconvolve_accumulate*` bodies (the CMAC kernels are inlined there on AArch64 and were never covered); this exposed and fixed an inner-loop bounds check in the SoA CMAC scalar remainder, present since `0.1.0`.
- `small::execute_cfft_order_5` SoA store path no longer depends on LLVM inlining a 22-iterator `Zip::next` (it was outlined under a different codegen-unit split, growing the frame to 1840 B).

## [0.1.0] - 2026-12-12

### Added
- **100% Safe `#![no_std]` (`alloc`) Power-of-Two FFT/RFFT Engine**: Zero `unsafe` (`#![forbid(unsafe_code)]`), portable runtime 128-bit and 256-bit SIMD dispatch via `fearless_simd 1.3` (ARM64 NEON, x86-64 SSE4.2 / AVX2+FMA / AVX-512, WASM SIMD128, scalar fallback), organized into cohesive internal modules (logic modules `<= 800 LOC`, except `rfft_native/unordered.rs` at `823 LOC`, `simd/mod.rs`, and `plan/constants.rs`).
- **Complex FFT (`Cfft<f32>` / `Cfft<f64>`)**: AoS, SoA, and mixed AoS/SoA forward/backward transforms backed by L1-resident small-`N` (`N = 64..512`, including a dedicated safe x86-64 interleaved `f32x8` `N = 64` codelet and specialized 2-pass `N = 256` `16×16` codelet) kernels, build-time `FFTL.jl`-inspired symbolic `R8`/`R16` codelets, 128-bit (`KB = 2` on AArch64) & 256-bit AoSoA Stockham with `±256 B` 4K-aliasing workspace coloring and `+64 B` quadrant stride padding, Hybrid DIF, and L1d-bounded 2-pass Bailey 4-Step Batched AoSoA (`N >= 32768/65536`).
- **Native Real FFT (`Rfft<f32>` / `Rfft<f64>`)**: Native real-data `radf4`/`radf8` forward and `radb4`/`radb8` backward pipelines up to `ArchTuning::native_rfft_max_order` (`f32`: `order <= 14` on `aarch64` / `<= 15` on `x86_64`; `f64`: `order <= 13`, routing larger orders through cache-blocked `N/2` `Cfft<F>` + fused real unpack/pack) with L1-resident stack paths (`N = 64, 256, 512`) and fused `N = 128` codelets, supporting `forward_aos`, zero-copy `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, and native-pipeline `convolve_aos` / `convolve_soa` / `convolve_real`.
- **Exact Dyadic `*_normalized` Backward Variants**: Added `try_backward_*_normalized` / `backward_*_normalized` across `Cfft<F>` (AoS, SoA, AoS-to-SoA, SoA-to-AoS, scaling by `1/N`) and `Rfft<F>` (AoS, SoA, unordered, and typed `try_backward_unordered_from_normalized`, scaling by `2/N`) via a branchless zero-alloc `fearless_simd` pass (zero extra rounding error outside subnormals).
- **Fallible `no_std` API (`FftError`)**: Non-panicking `try_new`, `try_with_level`, `try_with_plan`, and `try_*` processing methods across `Cfft<F>` and `Rfft<F>` implementing `core::error::Error` with `InvalidOrder`, `LengthMismatch`, `IncompatibleSpectrum`, and `InvalidWisdom`.
- **Plan-Tagged `UnorderedSpectrum<F>` Wrapper & Ordered Bridge**: Zero-allocation-in-callback typed spectrum buffer (`alloc_unordered_spectrum`, `clear`, `try_forward_unordered_into`, `try_zconvolve_accumulate_typed`, `try_backward_unordered_from`) plus bidirectional conversion helpers (`try_unordered_to_ordered_{aos,soa}`, `try_ordered_{aos,soa}_to_unordered`) across both native `radf4_last_unordered` and fallback layouts.
- **Unordered Frequency-Domain Convolution API**: `Rfft::forward_unordered`, `Rfft::backward_unordered`, and `Rfft::zconvolve_accumulate` operating directly on contiguous per-plan SoA blocks for high-throughput circular and partitioned (Overlap-Save / UPOLS) convolution.
- **Microarchitecture-Aware Planner & Optional `Wisdom`**: 100% safe host/cache geometry detection (`src/plan/microarch.rs`, `no_std` + optional `std`), `PlanMode::{Deterministic, Measure}`, host-scoped `Wisdom` text format (`timeless-fft-wisdom-v1`) with FFTW3-style cross-CPU isolation, `Cfft::try_with_plan` / `Rfft::try_with_plan` (`with_plan`, `selected_schedule_name`).
- **Metrological, Tail-Latency & Assembly Verification Suite**:
  - $O(N \log N)$ algebraic Ergün (1995) verifier and bit-exact dyadic checks (`k in {0, N/4, N/2, 3N/4}`) across `order = 1..=20` (`N = 2..1,048,576`, `f32`/`f64`, 5 BMOA stress families).
  - Full-ISA 169-bit `mpmath` (`gmpy2`) golden oracle in CI covering 32 `CFFT`, `RFFT`, Bailey (including 2 exact dyadic `b-dyad` checks), and `rfft_uconv` cases across AVX2+FMA, forced 128-bit `Level::Sse4_2`, and AArch64 NEON (`ubuntu-24.04-arm`).
  - Multi-ISA assembly audit (`scripts/check_asm.py`) enforcing zero inner-loop panics/allocs, zero NEON `fneg`, zero AVX2 `vinsertps`, and bounded stack frames.
  - Per-call tail-latency profiles (10,000 samples on AMD Ryzen 3 PRO 2300U Zen 1 AVX2+FMA; 2,000 samples on Cortex-A78 NEON) and `--mode both` API-vs-native separation with `manifest.json` provenance.
- **Runnable Examples**: `basic_fft`, `partitioned_convolution` (Overlap-Save / UPOLS FDL), and `spectrum_analyzer` (Hann + `forward_sqr_mag` in dBFS).
