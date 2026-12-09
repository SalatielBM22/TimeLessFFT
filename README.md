# TimeLessFFT (`timeless-fft`)

[![CI](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml)
[![Safe Rust](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#assembly-metrology--safety-verification)
[![no_std](https://img.shields.io/badge/no__std-compatible-blue.svg)](#highlights)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

High-performance, 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` Rust port of [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft) powered by [`fearless_simd`](https://github.com/linebender/fearless_simd) and enhanced with build-time **`FFTL.jl`-inspired pending-phase symbolic `R8`/`R16` codelets**, **256-bit AVX2/AVX-512 Stockham**, **AArch64 NEON `KB = 2` radix-4 unrolling**, and **2-pass Bailey 4-Step Batched AoSoA**.

Designed for real-time audio DSP and scientific computing — beating or matching original C++ Highway `zldsp_fft` across ARM64 NEON (`Neoverse-V3` / `Cortex-A78`) and large-size x86-64 AVX2 (`N = 32768..65536`), while outperforming `realfft 3.5` (`rustfft` NEON) by **1.62–1.90×** on ARM64 and scalar `microfft 0.6` by **3.2–4.1×** without a single line of `unsafe`.

## Highlights

- **100% Safe Rust (`#![forbid(unsafe_code)]`)**: Disjoint slice splitting (`split_at`/`split_at_mut`) + `chunks_exact`/`zip` eliminates inner-loop bounds checks and panic branches across all SIMD kernels, continuously enforced in CI via `llvm-objdump` disassembly auditing.
- **Build-Time Symbolic Codelet Generator (`build.rs`)**: Zero-dependency pending-phase `(-i)^k` IR (inspired by [`JuliaMath/FFTL.jl`](https://github.com/JuliaMath/FFTL.jl), MIT) emitting `R8 = 4×2` (52 adds, 4 muls, **0 `fneg`**) and `R16 = 4×4` (136 adds, 16 muls, 8 FMAs, **0 `fneg`**) butterflies.
- **Portable 128-bit & 256-bit SIMD via `fearless_simd 1.3`**: Runs native 128-bit (`f32x4`/`f64x2`, with `KB = 2` NEON radix-4 unrolling on `aarch64`) on ARM64 NEON, x86-64 SSE4.2, and WASM128, and widens automatically to **256-bit YMM (`f32x8`/`f64x4`)** on x86-64 AVX2+FMA and AVX-512.
- **Architecture-Aware Scaling (`Stockham` / `Hybrid DIF` / `Bailey 4-Step AoSoA`)**:
  - **256-bit x86-64 (AVX2/AVX-512)**: Unified 256-bit Stockham `{R16, R8, R4}` through `N = 32768` (`f32`) / `N = 16384` (`f64`), transitioning directly to 2-pass 256-bit **Bailey 4-Step Batched AoSoA** (`N >= 65536` `f32`, `N >= 32768` `f64`).
  - **128-bit ARM64 NEON / SSE4.2**: Stockham `{R16, R8, R4}` (`N <= 16384` `f32`, `N <= 4096` `f64`) -> Hybrid DIF + tiled transpose (`N = 32768` `f32`, `N = 8192..32768` `f64`) -> **Bailey 4-Step Batched AoSoA** (`N >= 65536`) with zero-copy Pass 2 and full 64 B cache-line gather/scatter.
  - See [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](docs/ARCHITECTURE_AND_LIMITATIONS.md) for the full design, A/B crossover data, and limitations audit.
- **`#![no_std]` + `alloc`**: Cross-checked in CI on `aarch64-unknown-none`, `thumbv7em-none-eabihf`, and `riscv32imac-unknown-none-elf`.
- **Sub-ULP Twiddles**: Double-double first-octant anchor + Taylor residual generation with 8-octant symmetry (zero runtime `sin`/`cos` calls).
- **Complete CFFT & RFFT API (`f32` / `f64`)**:
  - `Cfft<F>`: forward/backward in AoS, interleaved, and SoA layouts.
  - `Rfft<F>`: `forward_aos`, `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, `convolve_aos`, `convolve_soa`, and `convolve_real`.

## Comparative Benchmarks (Separated by Architecture & ISA)

Every push runs head-to-head benchmarks (`N = 64..65536`) against original C++ `ZL-Audio/zldsp_fft` (Google Highway), [`realfft 3.5`](https://docs.rs/realfft/latest/realfft/) (`rustfft` SIMD), and `microfft 0.6` (`f32`, `N <= 4096`), exporting separate CSVs and PNG charts per target in [`docs/benchmarks/`](docs/benchmarks/README.md).

### 1. ARM64 NEON 128-bit — Neoverse-V3 (`aarch64-neon-128bit`)

![Throughput — ARM64 Neoverse-V3](docs/benchmarks/ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| **CFFT `f32`** | **26.81 GFLOPS** | **0.966×** | — | **3.545×** |
| **CFFT `f64`** | **14.69 GFLOPS** | **1.074×** (`1.041×` at `N=65536`) | — | — |
| **RFFT `f32`** | **24.34 GFLOPS** | **1.059×** | **1.904×** | **3.484×** |
| **RFFT `f64`** | **13.05 GFLOPS** | **1.106×** (`1.111×` at `N=65536`) | **1.617×** | — |

### 2. x86-64 AVX2 + FMA 256-bit — Intel Xeon 6975P-C (`x86_64-avx2-fma-256bit`)

![Throughput — x86-64 AVX2+FMA 256-bit](docs/benchmarks/ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| **CFFT `f32`** | **46.91 GFLOPS** | **0.788×** (`1.068×` at `N=65536`) | — | **4.142×** |
| **CFFT `f64`** | **26.99 GFLOPS** | **0.918×** (`1.060×` at `N=32768`) | — | — |
| **RFFT `f32`** | **43.19 GFLOPS** | **0.792×** | **1.022×** | **3.326×** |
| **RFFT `f64`** | **26.43 GFLOPS** | **1.039×** (`1.025×` at `N=65536`) | **0.977×** | — |

### 3. x86-64 SSE4.2 Binary + Runtime Dispatch — Intel Xeon 6973P-C (`x86_64-sse42`)

![Throughput — x86-64 SSE4.2 Runtime Dispatch](docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42.png)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| **CFFT `f32`** | **46.10 GFLOPS** | **0.760×** (`1.026×` at `N=65536`) | — | **3.551×** |
| **CFFT `f64`** | **29.57 GFLOPS** | **0.923×** (`1.085×` at `N=32768`) | — | — |
| **RFFT `f32`** | **43.08 GFLOPS** | **0.785×** | **1.031×** | **3.179×** |
| **RFFT `f64`** | **26.32 GFLOPS** | **1.036×** (`1.118×` at `N=65536`) | **0.983×** | — |

### 4. Mobile ARM64 Cortex-A78 (Pinned `taskset 80`, NEON 128-bit)

Paired 11-round median measurements on Motorola Edge 40 Neo (MediaTek Dimensity 7030, Cortex-A78): **CFFT `f64` `1.10×`**, **RFFT `f64` `0.99–1.02×` (`1.53×` vs `realfft`)**, **RFFT `f32` `0.97×` (`1.75×` vs `realfft`, `2.96×` vs `microfft`)**, **CFFT `f32` `0.97×` (`3.10×` vs `microfft`)**.

Full per-architecture CSVs, speedup charts, and Cortex-A78 historical data are available in [`docs/benchmarks/README.md`](docs/benchmarks/README.md).

## Quick Start

```rust
use timeless_fft::{Cfft, Complex, Rfft};

// Complex FFT (N = 1024)
let mut cfft = Cfft::<f32>::new(10);
let input = vec![Complex::new(1.0, 0.0); 1024];
let mut output = vec![Complex::default(); 1024];
cfft.forward_aos(&input, &mut output);

// Real FFT (N = 1024 -> 513 Hermitian bins)
let mut rfft = Rfft::<f32>::new(10);
let real_in = vec![0.0f32; 1024];
let mut spectrum = vec![Complex::default(); rfft.spectrum_size()];
rfft.forward_aos(&real_in, &mut spectrum);
```

## Assembly, Metrology & Safety Verification

Every push and pull request runs:
- **169-bit (`> 128-bit`) Python `mpmath` Metrological Oracle (`scripts/verify_oracle_mpmath.py`)**: Validates `Cfft` and `Rfft` (`f32` & `f64`, including Bailey `N = 65536`) over raw IEEE 754 binary I/O (`CFFT f64`: `312.5–316.6 dB`, `CFFT f32`: `138.2–141.1 dB`, `Bailey f32`: `140.5 dB`, `Bailey f64`: `314.7 dB`).
- **Multi-ISA Disassembly Audit (`scripts/check_asm.py`)** across `aarch64-neon`, `x86_64-sse42`, and `x86_64-avx2-fma`:
  - **Zero panic calls** inside hot backward-branching loops
  - **Zero heap allocations** inside execution kernels
  - **Zero NEON `fneg`** instructions in hot vector paths (`aarch64`)
  - **Bounded stack frames** (`<= 1024 B` on `aarch64`, measured **`144 B`** across 36 hot kernels; `<= 2048 B` on `x86_64`)

```bash
cargo test --release --all-features
cargo run --release --example bench -- --csv
python3 scripts/verify_oracle_mpmath.py
python3 scripts/check_asm.py --self-test
```

## License

Apache-2.0 (matching upstream [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft)). Build-time symbolic IR concepts are inspired by [JuliaMath/FFTL.jl](https://github.com/JuliaMath/FFTL.jl) (MIT License).
