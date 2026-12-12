# Changelog

All notable changes to `timeless-fft` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

### Added
- **100% Safe `#![no_std]` (`alloc`) Power-of-Two FFT/RFFT Engine**: Zero `unsafe` (`#![forbid(unsafe_code)]`), portable runtime 128-bit and 256-bit SIMD dispatch via `fearless_simd 1.3` (ARM64 NEON, x86-64 SSE4.2 / AVX2+FMA / AVX-512, WASM SIMD128, scalar fallback).
- **Complex FFT (`Cfft<f32>` / `Cfft<f64>`)**: AoS, SoA, and mixed AoS/SoA forward/backward transforms backed by L1-resident small-`N` (`N = 64..512`, including a zero-spill `N = 256` `16×16` codelet) kernels, build-time `FFTL.jl`-inspired symbolic `R8`/`R16` codelets, 128-bit (`KB = 2` on AArch64) & 256-bit AoSoA Stockham with 4K-aliasing workspace coloring, Hybrid DIF, and L1d-bounded 2-pass Bailey 4-Step Batched AoSoA (`N >= 32768/65536`).
- **Native Real FFT (`Rfft<f32>` / `Rfft<f64>`)**: Native real-data `radf4`/`radf8` forward and `radb4`/`radb8` backward pipelines up to `ArchTuning::native_rfft_max_order` (`f32`: `order <= 14` on `aarch64` / `<= 15` on `x86_64`; `f64`: `order <= 13`, routing larger orders through cache-blocked `N/2` `Cfft<F>` + fused real unpack/pack) with L1-resident stack paths (`N = 64, 256, 512`) and fused `N = 128` codelets, supporting `forward_aos`, zero-copy `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, and native-pipeline `convolve_aos` / `convolve_soa` / `convolve_real`.
- **Fallible `no_std` API (`FftError`)**: Non-panicking `try_new`, `try_with_level`, and `try_*` processing methods across `Cfft<F>` and `Rfft<F>` implementing `core::error::Error` with `InvalidOrder`, `LengthMismatch`, and `IncompatibleSpectrum`.
- **Plan-Tagged `UnorderedSpectrum<F>` Wrapper**: Zero-allocation-in-callback typed spectrum buffer (`alloc_unordered_spectrum`, `clear`, `try_forward_unordered_into`, `try_zconvolve_accumulate_typed`, `try_backward_unordered_from`) preventing accidental mixing across incompatible orders or SIMD layouts.
- **Unordered Frequency-Domain Convolution API**: `Rfft::forward_unordered`, `Rfft::backward_unordered`, and `Rfft::zconvolve_accumulate` operating directly on contiguous per-plan SoA blocks for high-throughput circular and partitioned (Overlap-Save / UPOLS) convolution.
- **Metrological & Assembly Verification Suite**:
  - $O(N \log N)$ algebraic Ergün (1995) verifier across `order = 1..=16` (`f32`/`f64`, 5 BMOA stress families).
  - 169-bit `mpmath` (`gmpy2`) golden oracle covering 32 `CFFT`, `RFFT`, Bailey (including 2 exact dyadic `b-dyad` checks), and `rfft_uconv` cases.
  - Multi-ISA assembly audit (`scripts/check_asm.py`) enforcing zero inner-loop panics/allocs, zero NEON `fneg`, zero AVX2 `vinsertps`, and bounded stack frames.
- **Runnable Examples**: `basic_fft`, `partitioned_convolution` (Overlap-Save / UPOLS FDL), and `spectrum_analyzer` (Hann + `forward_sqr_mag` in dBFS).
