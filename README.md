# TimeLessFFT (`timeless-fft`)

[![Crates.io](https://img.shields.io/crates/v/timeless-fft.svg)](https://crates.io/crates/timeless-fft)
[![Docs.rs](https://docs.rs/timeless-fft/badge.svg)](https://docs.rs/timeless-fft)
[![CI](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml)
[![Safe Rust](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#verification--metrology)
[![no_std](https://img.shields.io/badge/no__std-alloc-blue.svg)](#quick-start)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/SalatielBM22/TimeLessFFT/blob/main/LICENSE)

> **Why *TimeLessFFT*?** Because when your audio callback or real-time DSP pipeline is on the clock, you want your FFT done in **less time**. Fast, deterministic, and straight to the point — no `unsafe` shortcuts, no runtime allocations, and no bloated setup. Just power-of-two transforms built for speed that get out of your way and let you ship.

`timeless-fft` is a `#![forbid(unsafe_code)]`, `#![no_std]` (`alloc`) power-of-two FFT, Real-FFT, and spectral convolution crate in Rust powered by [`fearless_simd`](https://github.com/linebender/fearless_simd). Built for real-time audio DSP (STFT, Overlap-Save / UPOLS partitioned convolution, low-latency spectral processing) and scientific computing, `v0.1.0` is strongest on **native `RFFT f32`** (up to **100 GFLOPS** on x86-64 AVX2+FMA), **unordered frequency-domain convolution** (`zconvolve_accumulate`, beating C `PFFFT` unordered by **+8–10%**), and **AArch64 NEON** (**1.35–1.52×** faster than `RustFFT`, **1.66–2.06×** faster than `realfft`, and **1.32–1.71×** faster than `PhastFT`). Across x86-64 and AArch64 it outperforms `realfft` by **1.26–2.06×** and `PhastFT 0.4.1` by **1.32–1.96×**; on modern x86-64 AVX2/AVX-512 CPUs, `v0.1.0` currently caps execution at 256-bit vectors, so `CFFT` vs. `RustFFT` and large/Intel-Xeon `f64` sizes remain open optimization targets (tracked in Issues #34–#38 for `v0.1.1`/`v0.2.0`).

## Feature Comparison

| Feature | `timeless-fft` | `RustFFT` + `realfft` | `PhastFT` | `PFFFT` (C) | `FFTW3` (C) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `#![forbid(unsafe_code)]` | **Yes** | No (`unsafe` SIMD) | **Yes** | No (C) | No (C) |
| `#![no_std]` (`alloc`) | **Yes** | No | No | C freestanding | No |
| `f32` + `f64` | **Yes** | Yes | Yes | Fork-dependent | Yes |
| Real-FFT (`RFFT`) | **Native** (`radf4/8`, `radb4/8`) | `N/2` CFFT + unpack | `N/2` CFFT + unpack | Native | Native |
| Unordered `zconvolve_accumulate` + Ordered Bridge | **Yes** (`UnorderedSpectrum<F>`) | No | No | Unordered only | No |
| Unnormalized + Normalized Backward | **Both** (`raw` + exact `1/N`, `2/N`) | Unnormalized | Normalized (`1/N`) | Unnormalized | Unnormalized |
| Optional `Measure` Planner + `Wisdom` | **Yes** (`timeless-fft-wisdom-v1`) | No | No | No | Yes |
| Arbitrary non-power-of-two `N` | No (`2^k` only) | Yes | Yes (`Bluestein` on `main`; `2^k` in `0.4.1`) | `2^a 3^b 5^c` | Yes |
| License | **Apache-2.0** | MIT / Apache-2.0 | MIT / Apache-2.0 | BSD-like | GPL-2.0 / Commercial |

## Benchmarks (`N = 64..65536`, 31 Fisher-Yates Randomized Interleaved Rounds)

All CI runners and physical hosts run the **same unified v2 single-process FFI harness** (`benches/compare_cpp/cpp_bench_ffi.cpp` linked statically into `benches/compare_rs/`, ordered out-of-place single-threaded contract, 31 Fisher-Yates randomized interleaved rounds, A/A noise-floor band, BCa 95% bootstrap CI, pre-timing SNR equivalence gate, and `manifest.json` provenance) against C++ `zldsp_fft`, C `PFFFT` (ordered), `RustFFT 6.4.1`, `realfft 3.5.1`, and `PhastFT 0.4.1`.

> **Benchmarking & Hardware Notes:**
> - **`x86_64-sse42` vs. Pure 128-bit `Level::Sse4_2`**: The default `x86_64-sse42` CI target compiles a portable `+sse4.2` binary (`crates.io` default) that dynamically dispatches to **256-bit AVX2+FMA at runtime** via `fearless_simd` when the host CPU supports it. On CPUs without AVX2 (or when forcing `Level::Sse4_2`), `TimeLessFFT` executes its 128-bit AoSoA Stockham/RFFT kernels (`allow_128_radix16_first = false` on x86-64 to avoid XMM register spills).
> - **Cloud VM A/A Jitter vs. Pinned Physical Hosts**: Shared GitHub Actions cloud VMs can exhibit `±11–26%` A/A noise-floor jitter due to virtualized host scheduling and turbo variance (reported transparently on every plot and `summary.md`), whereas single-core pinned physical hosts (`taskset`) stay much tighter (`±7.9%` on Cortex-A78 NEON; `<= ±2.7%` in focused Zen 1 ablations, `±4.8%` in short pinned multi-library Zen 1 runs, and `±14.7%` across full 31-round mobile 15 W Zen 1 runs due to laptop thermal/DVFS drift).
> - **AMD Zen 4/5 vs. Intel Granite/Emerald Rapids (`CFFT f64 4k..32k`)**: On AMD Zen 4/5 (`EPYC 9V45`/`9V74`), 256-bit Stockham achieves `50.6 GFLOPS` (`1.23×` `zldsp_fft`, `0.95–1.04×` `RustFFT`). On Intel Xeon (`6975P-C` / `8573C`), power-of-two 4-quadrant Stockham write strides in `CFFT f64` (`4k..32k`) remain more sensitive to Intel L1d set-associativity/4K-aliasing pressure than `PFFFT`/`RustFFT`'s mixed-radix or four-step schedules.

### Multi-ISA CI & Physical Host Overview (`CFFT` / `RFFT` Geo Mean)

<!-- BENCH_SYNC:START -->
| Target (Hardware) | Peak `RFFT f32` | `CFFT f32` (C++ / PFFFT / RustFFT / PhastFT) | `CFFT f64` (C++ / PFFFT / RustFFT / PhastFT) | `RFFT f32` (C++ / PFFFT / realfft / PhastFT) | `RFFT f64` (C++ / PFFFT / realfft / PhastFT) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **CI `x86_64-sse42`** (EPYC 7763, runtime AVX2) | **49.53 GFLOPS** | `0.94×` / **`1.02×`** / `0.96×` / **`1.32×`** | **`1.00×`** / `0.79×` / **`1.01×`** / **`1.46×`** | **`1.09×`** / `0.98×` / **`1.56×`** / **`1.71×`** | **`1.16×`** / `0.73×` / **`1.26×`** / **`1.73×`** |
| **CI `x86_64-avx2-fma-256bit`** (EPYC 9V45) | **99.97 GFLOPS** | **`1.09×`** / **`1.17×`** / `0.85×` / **`1.42×`** | **`1.23×`** / `0.87×` / `0.95×` / **`1.39×`** | **`1.23×`** / **`1.13×`** / **`1.72×`** / **`1.73×`** | **`1.59×`** / `0.93×` / **`1.66×`** / **`1.96×`** |
| **CI `aarch64-neon-128bit`** (Neoverse-N2) | **27.20 GFLOPS** | `0.90×` / `0.93×` / **`1.42×`** / **`1.38×`** | **`1.04×`** / **`1.00×`** / **`1.52×`** / **`1.60×`** | **`1.14×`** / `0.91×` / **`2.06×`** / **`1.67×`** | **`1.18×`** / `0.86×` / **`1.76×`** / **`1.71×`** |
| **Host `ryzen-2300u-zen1-avx2`** (Zen 1, core 2) | **27.58 GFLOPS** | `0.81×` / `0.84×` / **`1.10×`** / **`1.36×`** | `0.84×` / `0.93×` / **`1.07×`** / **`1.41×`** | `0.90×` / `0.85×` / **`1.51×`** / **`1.67×`** | **`1.01×`** / `0.93×` / **`1.39×`** / **`1.77×`** |
| **Host `cortex-a78-neon-128bit`** (Dimensity 7030, `cpu7`) | **19.72 GFLOPS** | `0.94×` / `0.89×` / **`1.35×`** / **`1.32×`** | **`1.02×`** / `0.91×` / **`1.37×`** / **`1.44×`** | **`1.08×`** / `0.94×` / **`2.02×`** / **`1.61×`** | **`1.10×`** / `0.83×` / **`1.66×`** / **`1.58×`** |
<!-- BENCH_SYNC:END -->

### Frequency-Domain Convolution (`zconvolve_accumulate` vs. PFFFT Unordered)

Full `forward_unordered` + `zconvolve_accumulate` + `backward_unordered` pipeline (`N = 64..65536`, geometric mean on Zen 1 AVX2 `perf stat`, core 2 pinned, 5 interleaved rounds):

| Dtype | vs. `TimeLessFFT` Ordered | vs. C `PFFFT` Unordered | Peak Speedup vs. Ordered |
| :--- | :---: | :---: | :---: |
| **`f32`** | **`1.119×`** (`+11.9%`) | **`1.079×`** (`1.08×`) | `1.229×` (`N = 512`) / `1.459×` on Cortex-A78 NEON |
| **`f64`** | **`1.148×`** (`+14.8%`) | **`1.104×`** (`1.10×`, 9/9 wins) | `1.242×` (`N = 512`) / `1.159×` on Cortex-A78 NEON |

![Throughput — x86_64-sse42 (AMD EPYC 7763 64-Core Processor, +sse4.2 binary with runtime AVX2)](https://raw.githubusercontent.com/SalatielBM22/TimeLessFFT/main/docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42.png)

**Deep-Dive Documentation:**
- [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/ARCHITECTURE_AND_LIMITATIONS.md) — Modular `src/` layout, execution tiers, microarch planner & `Wisdom`, exact dyadic scaling, `UnorderedSpectrum` bridge, metrology, and known limitations.
- [`docs/ADR_X86_64_CACHE_AND_MICROKERNELS.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/ADR_X86_64_CACHE_AND_MICROKERNELS.md) — Forensic x86-64 cache-blocking ADR, H1–H5b ablation ledger, and `PlanMode::Measure` evolution.
- [`docs/benchmarks/README.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/benchmarks/README.md) — All 300 DPI throughput & speedup charts, raw CSVs, per-size unordered convolution tables, Zen 1 / Cortex-A78 tail-latency profiles, and `Measure` vs. `Deterministic` gains.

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

### 2. Ordered `Cfft` and `Rfft` (Raw or Exact Dyadic Normalized)

Default `backward_*` transforms are unnormalized (`Cfft`: `N * x`, `Rfft`: `(N / 2) * x`) so convolution pipelines can fuse scaling for free. For direct unit round-trips, use the exact dyadic `*_normalized` variants (`1 / N` and `2 / N` are exact IEEE-754 powers of two — zero extra rounding error outside subnormals):

```rust
use timeless_fft::{Cfft, Complex, Rfft};

let mut cfft = Cfft::<f32>::new(10); // N = 1024
let input = vec![Complex::new(1.0, 0.0); cfft.size()];
let mut spectrum = vec![Complex::default(); cfft.size()];
let mut roundtrip = vec![Complex::default(); cfft.size()];
cfft.forward_aos(&input, &mut spectrum);
cfft.backward_aos_normalized(&spectrum, &mut roundtrip); // == input

let mut rfft = Rfft::<f64>::new(10); // N = 1024 -> 513 Hermitian bins
let signal = vec![0.25f64; rfft.size()];
let mut rfft_spec = vec![Complex::default(); rfft.spectrum_size()];
let mut rfft_rt = vec![0.0f64; rfft.size()];
rfft.forward_aos(&signal, &mut rfft_spec);
rfft.backward_aos_normalized(&rfft_spec, &mut rfft_rt); // == signal
```

### 3. Interleaved `[re, im]` Buffers & Optional Zero-Copy `num-complex`

Raw interleaved `&[F]` buffers (`[re0, im0, re1, im1, ...]`, e.g. from C/FFI) run the same kernels as the AoS methods with zero copies: `Cfft` / `Rfft` `{try_,}{forward,backward}_interleaved{,_normalized}`. An interleaved `Rfft` spectrum holds `2 * (N / 2 + 1)` scalars; the imaginary slots of DC (`[1]`) and Nyquist (`[N + 1]`) are written as `0` and ignored on input.

The opt-in `num-complex` feature (off by default; adds `num-complex 0.4` and `bytemuck 1`, both `no_std`) accepts `&[num_complex::Complex<f32 | f64>]` directly through `bytemuck::try_cast_slice` (no copy, no `unsafe` in this crate, no panic path), plus `From` conversions between both `Complex` types:

```toml
[dependencies]
timeless-fft = { version = "0.1", features = ["num-complex"] }
```

```rust,ignore
use num_complex::Complex;
use timeless_fft::{Cfft, Rfft};

let mut cfft = Cfft::<f64>::new(10);
let x = vec![Complex::new(1.0, 0.0); cfft.size()];
let mut y = vec![Complex::new(0.0, 0.0); cfft.size()];
cfft.forward_num_complex(&x, &mut y);

let mut rfft = Rfft::<f32>::new(10);
let mut bins = vec![Complex::new(0.0f32, 0.0); rfft.spectrum_size()];
rfft.forward_num_complex(&vec![0.5f32; rfft.size()], &mut bins);
```

`Complex<F>` also gains `conj`, `mul_i`, `mul_neg_i`, `norm_sqr` and `From` conversions to and from `[F; 2]` and `(F, F)`, with no extra dependency.

### 4. Fast Circular / Partitioned Convolution (`UnorderedSpectrum` + Ordered Bridge)

Use the fast opaque unordered API (`try_forward_unordered_into`, `try_zconvolve_accumulate_typed`, `try_backward_unordered_from`) in real-time callbacks, and convert to or from canonical Hermitian bins whenever you need to inspect or inject an EQ/FIR spectrum (`try_unordered_to_ordered_{aos,soa,num_complex}`, `try_ordered_{aos,soa,num_complex}_to_unordered`):

```rust
use timeless_fft::{Complex, FftError, Rfft};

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

    // Optional: inspect canonical Hermitian bins (N / 2 + 1) with zero allocations
    let mut ordered = vec![Complex::default(); rfft.spectrum_size()];
    rfft.try_unordered_to_ordered_aos(&acc, &mut ordered)?;
    Ok(())
}
```

### 5. Microarchitecture-Aware Planner & Optional `Wisdom`

By default, `Cfft::new` / `Rfft::new` use `PlanMode::Deterministic` (zero measurement overhead, host-profile aware). Under `feature = "std"`, you can opt into `PlanMode::Measure` (`< 20 ms` budget/plan) and persist the measured schedules in a host-scoped `Wisdom` text cache (`timeless-fft-wisdom-v1`; foreign CPU fingerprints parse cleanly and are safely ignored):

```rust
use timeless_fft::{Cfft, PlanMode, Wisdom, detect_level};

let mut wisdom = Wisdom::new();
let level = detect_level();
let fft = Cfft::<f32>::try_with_plan(15, level, PlanMode::Measure, Some(&mut wisdom))?;
let saved = wisdom.to_text();

// Later (works in no_std + alloc too):
let mut loaded = Wisdom::from_text(&saved)?;
let fft_cached = Cfft::<f32>::try_with_plan(15, level, PlanMode::Deterministic, Some(&mut loaded))?;
assert_eq!(fft.selected_schedule_name(), fft_cached.selected_schedule_name());
```

### Runnable Examples

- `cargo run --example basic_fft` — `Cfft<f32>` (AoS & SoA) and `Rfft<f64>` on a `997 Hz` prime tone at `48 kHz` with peak detection, round-trip error, and Parseval check.
- `cargo run --example partitioned_convolution` — Real-time zero-allocation **Overlap-Save / UPOLS (FDL)** convolution using `forward_unordered` + `zconvolve_accumulate` + `backward_unordered` verified against direct time-domain convolution.
- `cargo run --example spectrum_analyzer` — Periodic Hann window + `Rfft::forward_sqr_mag` (`f32`) with coherent-gain dBFS calibration and multi-tone peak reporting.

### Per-Call Tail Latency (`p50` / `p99`, `10,000` samples Zen 1 vs. `2,000` samples Cortex-A78, Out-of-Place Ordered)

| Transform | `N` | Zen 1 AVX2 `p50` / `p99` (ns) | Cortex-A78 NEON `p50` / `p99` (ns) |
| :--- | ---: | ---: | ---: |
| `CFFT f32` | 64 | `100.0` / `111.0` (`1.11×`) | `539.0` / `616.0` (`1.14×`) |
| `CFFT f32` | 256 | `501.0` / `512.0` (`1.02×`) | `2,461.0` / `2,462.0` (`1.00×`) |
| `CFFT f32` | 1024 | `2,466.0` / `2,657.2` (`1.08×`) | `11,385.0` / `11,693.0` (`1.03×`) |
| `CFFT f32` | 4096 | `11,432.0` / `31,824.7` (`2.78×`) | `83,000.0` / `100,539.5` (`1.21×`) |
| `RFFT f32` | 64 | `90.0` / `91.0` (`1.01×`) | `308.0` / `308.0` (`1.00×`) |
| `RFFT f32` | 1024 | `1,016.0` / `1,027.0` (`1.01×`) | `5,461.0` / `5,539.0` (`1.01×`) |
| `RFFT f64` | 1024 | `1,648.0` / `2,033.0` (`1.23×`) | `11,308.0` / `11,615.0` (`1.03×`) |

Full `N = 64..4096` tables & API-vs-native separation: [Ryzen 2300U Zen 1 (`latency_and_native_mode.md`)](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/benchmarks/hosts/ryzen-2300u-zen1-avx2/latency_and_native_mode.md) and [Cortex-A78 NEON (`latency_and_native_mode.md`)](https://github.com/SalatielBM22/TimeLessFFT/blob/main/docs/benchmarks/hosts/cortex-a78-neon-128bit/latency_and_native_mode.md).

## Verification & Metrology

Every PR runs:
- **Ergün (1995) Algebraic `O(N log N)` Verifier (`tests/ergun_verify.rs`)**: Linearity, circular-shift modulation, impulse response, unordered convolution, and bit-exact dyadic stimuli (`k ∈ {0, N/4, N/2, 3N/4}`) across `order = 1..=20` (`N = 2..1,048,576`), `f32`/`f64`, and 5 BMOA stress families.
- **Full-ISA 169-Bit `mpmath` / `gmpy2` Golden Oracle (`scripts/verify_oracle_mpmath.py`)**: **70/70** cases (`CFFT` `N = 1..4096` plus `N = 32768`, `RFFT` `N = 2..2048` including `cfft-backed` `N = 128` plus `N = 16384/65536`, Bailey `N = 65536` + 2 exact dyadic `b-dyad` checks, and 12 `rfft_uconv` circular convolution cases across `N = 16..2048`) verified in CI across AVX2+FMA (`--level auto`), forced 128-bit `Level::Sse4_2` (`--level sse42`), and AArch64 NEON (`ubuntu-24.04-arm`): `CFFT f64` `312.46–316.64 dB` (Parseval `<= 2.25e-16`), `CFFT f32` `138.20–141.11 dB`, `rfft_uconv f32` `133.19–139.34 dB`, `rfft_uconv f64` `307.13–315.53 dB`.
- **Planner, Normalized & Bridge Suites (`tests/planner_wisdom.rs`, `tests/normalized_and_bridge.rs`)**: Round-trip `Wisdom` serialization, cross-CPU isolation, schedule equivalence across all candidates, dyadic `*_normalized` round-trips, and bidirectional `UnorderedSpectrum<F>` bridge parity across `order = 1..=16` and multiple SIMD levels.
- **Multi-ISA Assembly Audit (`scripts/check_asm.py`)**: Zero inner-loop panics/allocs, zero NEON `fneg` (`aarch64`), zero AVX2 `vinsertps` (`x86_64`), and bounded stack frames (`peak_stack = 944 B <= 1024 B` on AArch64; `<= 2048 B` on x86-64 across both `+sse4.2` and `x86-64-v3`).

```bash
cargo test --release --all-features
cargo test --doc
python3 scripts/verify_oracle_mpmath.py --level auto
python3 scripts/check_asm.py --self-test
```

## License & Acknowledgments

**TimeLessFFT** (`timeless-fft`) is authored and maintained by **SalatielBM22** (`Copyright (c) 2026 SalatielBM22`) and licensed under the **Apache License, Version 2.0** ([`LICENSE`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/LICENSE), [`NOTICE`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/NOTICE)).

You are free to use, modify, redistribute, and sell software incorporating `timeless-fft` in both open-source and closed-source commercial products, provided you comply with the Apache-2.0 conditions — including preserving existing `SPDX-License-Identifier` / copyright headers and redistributing the attribution notice in [`NOTICE`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/NOTICE).

- **Contributing:** See [`CONTRIBUTING.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/CONTRIBUTING.md) and [`CLA.md`](https://github.com/SalatielBM22/TimeLessFFT/blob/main/CLA.md) before opening a Pull Request.
- **Third-Party Credits:** Portable SIMD dispatch is powered by [`fearless_simd`](https://github.com/linebender/fearless_simd) (MIT/Apache-2.0). Selected early foundational components (`constants.rs`, `twiddle.rs`, `small.rs`, and 128-bit Stockham/Hybrid scaffolding) were derived and reimplemented in safe Rust from [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft) (Apache-2.0; see `NOTICE` for exact scope). The independent Rust symbolic codelet generator in `build.rs` is conceptually inspired by [JuliaMath/FFTL.jl](https://github.com/JuliaMath/FFTL.jl) (MIT).
