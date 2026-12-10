# TimeLessFFT (`timeless-fft`)

[![CI](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml)
[![Safe Rust](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#verification)
[![no_std](https://img.shields.io/badge/no__std-compatible-blue.svg)](#highlights)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` (`alloc`) power-of-two FFT crate for real-time audio DSP and scientific computing. Originally ported from [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft) on [`fearless_simd 1.3`](https://github.com/linebender/fearless_simd), enhanced with build-time symbolic `R8`/`R16` codelets, closed L1 small-`N` (`64..512`) and fused `RFFT N = 128` codelets, native 256-bit AVX2 deinterleave, and 2-pass Bailey 4-Step Batched AoSoA.

## Highlights

- **100% Safe & `#![no_std]`**: Zero `unsafe`, zero inner-loop panics or heap allocations, cross-checked on `aarch64-unknown-none`, `thumbv7em-none-eabihf`, and `riscv32imac-unknown-none-elf`.
- **Portable 128-bit & 256-bit SIMD**: Native NEON (`KB = 2` radix-4 unroll), x86-64 SSE4.2, WASM128, and automatic 256-bit YMM widening on AVX2+FMA / AVX-512.
- **Architecture-Aware Execution**: Closed L1 small-`N` (`64..512`) & fused `RFFT 128` codelets -> build-time symbolic `{R16, R8, R4}` Stockham -> Hybrid DIF (128-bit) -> 2-pass Bailey 4-Step Batched AoSoA (`N >= 32768/65536`).
- **Complete `f32` / `f64` API**: `Cfft` (`AoS`, interleaved, `SoA`) and `Rfft` (`forward_aos`, zero-copy `forward_soa`, `backward_*`, `forward_sqr_mag`, `convolve_*`, `convolve_real`), with double-double sub-ULP twiddles.

## Benchmarks (`N = 64..65536`, 11 Interleaved Rounds)

All CI runners and physical hosts use the **same unified harness** (`benches/compare_cpp/` + `benches/compare_rs/`, ordered out-of-place single-threaded contract, geometric-mean speedup across `N = 64..65536`) against C++ `zldsp_fft`, C `PFFFT` (ordered), `RustFFT 6.4.1`, `realfft 3.5.1`, and `PhastFT 0.4.1`.

### Multi-ISA CI & Physical Host Overview (`CFFT` / `RFFT` Geo Mean)

| Target (Hardware) | Peak `f32` CFFT | `CFFT f32` (C++ / PFFFT / RustFFT / PhastFT) | `CFFT f64` (C++ / PFFFT / RustFFT / PhastFT) | `RFFT f32` (C++ / PFFFT / realfft / PhastFT) | `RFFT f64` (C++ / PFFFT / realfft / PhastFT) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **CI `aarch64-neon-128bit`** (Neoverse-V3) | **24.90 GFLOPS** | `0.92×` / `1.00×` / **`1.43×`** / **`1.35×`** | **`1.07×`** / **`1.07×`** / **`1.55×`** / **`1.58×`** | **`1.07×`** / `0.84×` / **`1.93×`** / **`1.49×`** | **`1.11×`** / `0.82×` / **`1.63×`** / **`1.52×`** |
| **CI `x86_64-avx2-fma-256bit`** (EPYC 7763) | **44.43 GFLOPS** | **`1.08×`** / **`1.16×`** / **`1.03×`** / **`1.52×`** | `1.00×` / `0.79×` / `0.96×` / **`1.39×`** | **`1.06×`** / `0.92×` / **`1.35×`** / **`1.56×`** | **`1.04×`** / `0.63×` / **`1.06×`** / **`1.44×`** |
| **CI `x86_64-sse42`** (EPYC 9V74, runtime AVX2) | **56.27 GFLOPS** | **`1.00×`** / **`1.10×`** / **`1.02×`** / **`1.44×`** | **`1.09×`** / `0.84×` / **`1.07×`** / **`1.42×`** | **`1.06×`** / `0.93×` / **`1.49×`** / **`1.56×`** | **`1.14×`** / `0.69×` / **`1.25×`** / **`1.51×`** |
| **Host `cortex-a78-neon-128bit`** (Dimensity 7030, `cpu7`) | **17.99 GFLOPS** | `0.98×` / `0.98×` / **`1.34×`** / **`1.29×`** | `0.99×` / `0.94×` / **`1.35×`** / **`1.43×`** | `0.95×` / `0.89×` / **`1.79×`** / **`1.44×`** | `0.97×` / `0.78×` / **`1.46×`** / **`1.40×`** |
| **Host `ryzen-2300u-zen1-avx2`** (Zen 1 mobile, core 2) | **22.61 GFLOPS** | `0.68×` / `0.72×` / **`1.04×`** / **`1.28×`** | `0.71×` / `0.78×` / `0.96×` / **`1.27×`** | `0.65×` / `0.61×` / **`1.15×`** / **`1.27×`** | `0.72×` / `0.67×` / **`1.01×`** / **`1.30×`** |

See [`docs/benchmarks/README.md`](docs/benchmarks/README.md) for all 300 DPI throughput & speedup charts, per-size CSVs, and methodology notes (including Zen 1 double-pumped AVX2/DVFS details), and [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](docs/ARCHITECTURE_AND_LIMITATIONS.md) for architecture, crossover data, and known limitations.

## Quick Start

```rust
use timeless_fft::{Cfft, Complex, Rfft};

let mut cfft = Cfft::<f32>::new(10); // N = 1024
let input = vec![Complex::new(1.0, 0.0); 1024];
let mut output = vec![Complex::default(); 1024];
cfft.forward_aos(&input, &mut output);

let mut rfft = Rfft::<f32>::new(10); // N = 1024 -> 513 Hermitian bins
let real_in = vec![0.0f32; 1024];
let mut spectrum = vec![Complex::default(); rfft.spectrum_size()];
rfft.forward_aos(&real_in, &mut spectrum);
```

## Verification

Every PR runs:
- **169-bit `mpmath` Oracle (`scripts/verify_oracle_mpmath.py`)**: `CFFT f64` `311.5–317.1 dB` (Parseval `<= 2.25e-16`), `CFFT f32` `138.1–141.1 dB` (Parseval `<= 8.0e-8`), including Bailey `N = 65536`.
- **Adversarial Subnormal & Algebraic Invariants (`tests/fft_tests.rs`)**: Genuine IEEE 754 `f32` subnormals without mutating FTZ/DAZ, linearity, Parseval energy, and round-trip checks.
- **Multi-ISA Assembly Audit (`scripts/check_asm.py`)**: Zero inner-loop panics/allocs, zero NEON `fneg` (`aarch64`), zero AVX2 `vinsertps` (`x86_64`), and bounded stack frames (`<= 1024 B` AArch64 / `<= 2048 B` x86-64).

```bash
cargo test --release --all-features
python3 scripts/verify_oracle_mpmath.py
python3 scripts/check_asm.py --self-test
```

## License

Apache-2.0 (matching upstream [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft)). Build-time symbolic IR concepts are inspired by [JuliaMath/FFTL.jl](https://github.com/JuliaMath/FFTL.jl) (MIT License).
