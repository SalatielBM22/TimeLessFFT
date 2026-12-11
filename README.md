# TimeLessFFT (`timeless-fft`)

[![Crates.io](https://img.shields.io/crates/v/timeless-fft.svg)](https://crates.io/crates/timeless-fft)
[![Docs.rs](https://docs.rs/timeless-fft/badge.svg)](https://docs.rs/timeless-fft)
[![CI](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml)
[![Safe Rust](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#verification--metrology)
[![no_std](https://img.shields.io/badge/no__std-alloc-blue.svg)](#quick-start)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/SalatielBM22/TimeLessFFT/blob/main/LICENSE)

100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` (`alloc`) power-of-two FFT & Real-FFT library in Rust powered by [`fearless_simd`](https://github.com/linebender/fearless_simd). Built for real-time audio DSP and scientific computing, it outperforms `RustFFT`, `realfft`, and `PhastFT` by up to **2.1×** while matching or beating C `PFFFT` — including unordered frequency-domain convolution (`zconvolve_accumulate`).

## Feature Comparison

| Feature | `timeless-fft` | `RustFFT` + `realfft` | `PhastFT` | `PFFFT` (C) | `FFTW3` (C) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `#![forbid(unsafe_code)]` | **Yes** | No (`unsafe` SIMD) | Partial | No (C) | No (C) |
| `#![no_std]` (`alloc`) | **Yes** | `RustFFT` only | No | C freestanding | No |
| `f32` + `f64` | **Yes** | Yes | Yes | Fork-dependent | Yes |
| Native Real-FFT (`RFFT`) | **Yes** (`radf4/8`, `radb4/8`) | Wrapper (`realfft`) | Wrapper | Yes | Yes |
| Unordered `zconvolve_accumulate` | **Yes** | No | No | Yes | No |
| Arbitrary non-power-of-two `N` | No (`2^k` only) | Yes | No (`2^k` only) | `2^a 3^b 5^c` | Yes |
| License | **Apache-2.0** | MIT / Apache-2.0 | MIT | BSD-like | GPL-2.0 / Commercial |

## Benchmarks (`N = 64..65536`, 31 Fisher-Yates Randomized Interleaved Rounds)

All CI runners and physical hosts run the **same unified v2 single-process FFI harness** (`benches/compare_cpp/cpp_bench_ffi.cpp` linked statically into `benches/compare_rs/`, ordered out-of-place single-threaded contract, 31 Fisher-Yates randomized interleaved rounds, A/A noise-floor band, BCa 95% bootstrap CI, pre-timing SNR equivalence gate, and `manifest.json` provenance) against C++ `zldsp_fft`, C `PFFFT` (ordered), `RustFFT 6.4.1`, `realfft 3.5.1`, and `PhastFT 0.4.1`.

### Multi-ISA CI & Physical Host Overview (`CFFT` / `RFFT` Geo Mean)

<!-- BENCH_SYNC:START -->
| Target (Hardware) | Peak `RFFT f32` | `CFFT f32` (C++ / PFFFT / RustFFT / PhastFT) | `CFFT f64` (C++ / PFFFT / RustFFT / PhastFT) | `RFFT f32` (C++ / PFFFT / realfft / PhastFT) | `RFFT f64` (C++ / PFFFT / realfft / PhastFT) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **CI `x86_64-sse42`** (AMD EPYC 9V74 80-Core Processor, runtime AVX2) | **56.03 GFLOPS** | **`1.06×`** / **`1.15×`** / **`1.09×`** / **`1.45×`** | **`1.22×`** / `0.92×` / **`1.38×`** / **`1.60×`** | **`1.10×`** / **`1.02×`** / **`1.59×`** / **`1.70×`** | **`1.27×`** / `0.81×` / **`1.44×`** / **`1.70×`** |
| **CI `x86_64-avx2-fma-256bit`** (AMD EPYC 9V74 80-Core Processor) | **56.24 GFLOPS** | **`1.04×`** / **`1.14×`** / **`1.05×`** / **`1.46×`** | **`1.23×`** / `0.94×` / **`1.35×`** / **`1.56×`** | **`1.11×`** / **`1.05×`** / **`1.60×`** / **`1.64×`** | **`1.27×`** / `0.79×` / **`1.46×`** / **`1.68×`** |
| **CI `aarch64-neon-128bit`** (Neoverse-V3) | **26.37 GFLOPS** | `0.92×` / `0.99×` / **`1.43×`** / **`1.35×`** | **`1.07×`** / **`1.06×`** / **`1.54×`** / **`1.58×`** | **`1.18×`** / `0.92×` / **`2.12×`** / **`1.64×`** | **`1.24×`** / `0.91×` / **`1.81×`** / **`1.69×`** |
| **Host `ryzen-2300u-zen1-avx2`** (Zen 1, core 2) | **22.82 GFLOPS** | `0.83×` / `0.87×` / **`1.12×`** / **`1.37×`** | `0.91×` / `0.99×` / **`1.12×`** / **`1.49×`** | `0.94×` / `0.88×` / **`1.61×`** / **`1.72×`** | **`1.06×`** / `0.99×` / **`1.44×`** / **`1.84×`** |
| **Host `cortex-a78-neon-128bit`** (Dimensity 7030, `cpu7`) | **19.72 GFLOPS** | `0.94×` / `0.89×` / **`1.35×`** / **`1.32×`** | **`1.02×`** / `0.91×` / **`1.37×`** / **`1.44×`** | **`1.08×`** / `0.94×` / **`2.02×`** / **`1.61×`** | **`1.10×`** / `0.83×` / **`1.66×`** / **`1.58×`** |
<!-- BENCH_SYNC:END -->

### Frequency-Domain Convolution (`zconvolve_accumulate` vs. PFFFT Unordered)

Full `forward_unordered` + `zconvolve_accumulate` + `backward_unordered` pipeline (`N = 64..65536`, geometric mean on Zen 1 AVX2 `perf stat`, core 2 pinned, 5 interleaved rounds):

| Dtype | vs. `TimeLessFFT` Ordered | vs. C `PFFFT` Unordered | Peak Speedup vs. Ordered |
| :--- | :---: | :---: | :---: |
| **`f32`** | **`1.119×`** (`+11.9%`) | **`1.079×`** (`1.08×`) | `1.229×` (`N = 512`) / `1.459×` on Cortex-A78 NEON |
| **`f64`** | **`1.148×`** (`+14.8%`) | **`1.104×`** (`1.10×`, 9/9 wins) | `1.242×` (`N = 512`) / `1.159×` on Cortex-A78 NEON |

![Throughput — x86_64-sse42 (AMD EPYC 9V74 80-Core Processor, runtime AVX2)](./docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42.png)

See [`docs/benchmarks/README.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/benchmarks/README.md) for all 300 DPI throughput & speedup charts, raw CSVs, and per-size unordered convolution tables, and [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/ARCHITECTURE_AND_LIMITATIONS.md) for architecture details and known limitations.

## Quick Start

### 1. Add to `Cargo.toml`

```toml
[dependencies]
timeless-fft = "0.1"
```

For `#![no_std]` targets (still requires `alloc` for plan construction):

```toml
[dependencies]
timeless-fft = { version = "0.1", default-features = false }
```

### 2. Ordered `Cfft` and `Rfft`

```rust
use timeless_fft::{Cfft, Complex, Rfft};

let mut cfft = Cfft::<f32>::new(10); // N = 1024
let input = vec![Complex::new(1.0, 0.0); cfft.size()];
let mut spectrum = vec![Complex::default(); cfft.size()];
cfft.forward_aos(&input, &mut spectrum);

let mut rfft = Rfft::<f64>::new(10); // N = 1024 -> 513 Hermitian bins
let signal = vec![0.0f64; rfft.size()];
let mut rfft_spec = vec![Complex::default(); rfft.spectrum_size()];
rfft.forward_aos(&signal, &mut rfft_spec);
```

### 3. Fast Circular / Partitioned Convolution (`UnorderedSpectrum` + Fallible API)

```rust
use timeless_fft::{FftError, Rfft};

fn convolve_block() -> Result<(), FftError> {
    let mut rfft = Rfft::<f32>::try_new(9)?; // N = 512
    let n = rfft.size();
    let (a, b) = (vec![1.0f32; n], vec![0.5f32; n]);

    // Pre-allocate plan-tagged unordered spectra outside audio callbacks
    let mut dft_a = rfft.alloc_unordered_spectrum();
    let mut dft_b = rfft.alloc_unordered_spectrum();
    let mut acc = rfft.alloc_unordered_spectrum();
    let mut out = vec![0.0f32; n];

    rfft.try_forward_unordered_into(&a, &mut dft_a)?;
    rfft.try_forward_unordered_into(&b, &mut dft_b)?;
    // backward_unordered(forward_unordered(x)) == (N / 2) * x -> scaling = 2.0 / N
    rfft.try_zconvolve_accumulate_typed(&dft_a, &dft_b, &mut acc, 2.0 / n as f32)?;
    rfft.try_backward_unordered_from(&acc, &mut out)?;
    Ok(())
}
```

### Runnable Examples

- `cargo run --example basic_fft` — `Cfft<f32>` (AoS & SoA) and `Rfft<f64>` on a `997 Hz` prime tone at `48 kHz` with peak detection, round-trip error, and Parseval check.
- `cargo run --example partitioned_convolution` — Real-time zero-allocation **Overlap-Save / UPOLS (FDL)** convolution using `forward_unordered` + `zconvolve_accumulate` + `backward_unordered` verified against direct time-domain convolution.
- `cargo run --example spectrum_analyzer` — Periodic Hann window + `Rfft::forward_sqr_mag` (`f32`) with coherent-gain dBFS calibration and multi-tone peak reporting.

## Verification & Metrology

Every PR runs:
- **Ergün (1995) Algebraic `O(N log N)` Verifier (`tests/ergun_verify.rs`)**: Linearity, circular-shift modulation, impulse response, and round-trip checks across every `order = 1..=16` (`N = 2..65536`), `f32`/`f64`, and 5 BMOA stress families.
- **169-Bit `mpmath` / `gmpy2` Golden Oracle (`scripts/verify_oracle_mpmath.py`)**: 30/30 cases (`CFFT`, `RFFT`, Bailey `N = 65536`, and 8 `rfft_uconv` circular convolution cases): `CFFT f64` `312.5–316.6 dB` (Parseval `<= 2.25e-16`), `CFFT f32` `138.2–141.1 dB`, `rfft_uconv f32` `132.4–136.3 dB`, `rfft_uconv f64` `306.2–314.7 dB`.
- **Multi-ISA Assembly Audit (`scripts/check_asm.py`)**: Zero inner-loop panics/allocs, zero NEON `fneg` (`aarch64`), zero AVX2 `vinsertps` (`x86_64`), and bounded stack frames (`peak_stack = 960 B <= 1024 B` on AArch64; `1448 B <= 2048 B` on x86-64).

```bash
cargo test --release --all-features
cargo test --doc
python3 scripts/verify_oracle_mpmath.py
python3 scripts/check_asm.py --self-test
```

## License & Acknowledgments

Licensed under **Apache-2.0** ([`LICENSE`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/LICENSE)), matching upstream [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft). Portable SIMD dispatch is powered by [`fearless_simd`](https://github.com/linebender/fearless_simd), and build-time symbolic codelet generation is inspired by [JuliaMath/FFTL.jl](https://github.com/JuliaMath/FFTL.jl) (MIT License).
