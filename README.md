# TimeLessFFT (`timeless-fft`)

[![CI](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml/badge.svg)](https://github.com/SalatielBM22/TimeLessFFT/actions/workflows/bench.yml)
[![Safe Rust](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#assembly-metrology--safety-verification)
[![no_std](https://img.shields.io/badge/no__std-compatible-blue.svg)](#highlights)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

High-performance, 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` Rust port of [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft) powered by [`fearless_simd`](https://github.com/linebender/fearless_simd) and enhanced with build-time **`FFTL.jl`-inspired pending-phase symbolic `R8`/`R16` codelets**, **closed L1-resident small-`N` (`64..512`) & fused RFFT `N = 128` codelets**, **native 256-bit AVX2 deinterleave/interleave**, **AArch64 NEON `KB = 2` radix-4 unrolling**, and **2-pass Bailey 4-Step Batched AoSoA**.

Designed for real-time audio DSP and scientific computing — winning **88/88** `f32` real-time audio cells (`N = 64..8192`) against all tested Rust crates (`RustFFT 6.4.1`, `realfft 3.5.1`, `PhastFT 0.4.1`) on ARM64 Cortex-A78, outperforming C `PFFFT` across SoA CFFT (`1.26×` geo mean on A78, `1.21×` on Zen 1) and ordered real convolution (`1.10–1.11×`), and matching or beating C++ Highway `zldsp_fft` without a single line of `unsafe`.

## Highlights

- **100% Safe Rust (`#![forbid(unsafe_code)]`)**: Disjoint slice splitting (`split_at`/`split_at_mut`) + `chunks_exact`/`zip` eliminates inner-loop bounds checks and panic branches across all SIMD kernels, continuously enforced in CI via `llvm-objdump` disassembly auditing.
- **Build-Time Symbolic Codelet Generator (`build.rs`)**: Zero-dependency pending-phase `(-i)^k` IR (inspired by [`JuliaMath/FFTL.jl`](https://github.com/JuliaMath/FFTL.jl), MIT) emitting `R8 = 4×2` (52 adds, 4 muls, **0 `fneg`**) and `R16 = 4×4` (136 adds, 16 muls, 8 FMAs, **0 `fneg`**) butterflies.
- **Portable 128-bit & 256-bit SIMD via `fearless_simd 1.3`**: Runs native 128-bit (`f32x4`/`f64x2`, with `KB = 2` NEON radix-4 unrolling on `aarch64`) on ARM64 NEON, x86-64 SSE4.2, and WASM128, and widens automatically to **256-bit YMM (`f32x8`/`f64x4`)** on x86-64 AVX2+FMA and AVX-512.
- **L1-Resident Small-`N` & Fused RFFT Codelets (`src/kernels/l1_codelets.rs`, `rfft_codelets.rs`)**:
  - **Closed `N = 64` (`8×8`) CFFT codelets** monomorphized by layout (`SoA` / `AoS`) for both 128-bit NEON and 256-bit AVX2 (zero workspace traffic, zero inner branches, zero `vzeroupper` spills in Win64 AVX2).
  - **Specialized L1 `N = 128..512` engines**: Unrolled `8×4×4`, `8×8×4`, and `8×8×8` stages on 256-bit AVX2 plus `8×8×8` NEON `N = 512`.
  - **Fused L1 RFFT `N = 128` codelets & zero-copy `forward_soa`**: Single-dispatch `N = 128` RFFT (NEON & AVX2, `SoA` and `AoS`) plus in-place SoA forward post-processing eliminating the `8N`-byte copy for `N = 64..32768`.
  - **Native 256-bit `f32x8` AVX2 deinterleave/interleave**: Vectorized `load_aos_slice` / `store_aos_slice` eliminating scalar `vinsertps` across hot AVX2 kernels.
- **Architecture-Aware Scaling (`L1 Codelets` / `Stockham` / `Hybrid DIF` / `Bailey 4-Step AoSoA`)**:
  - **256-bit x86-64 (AVX2/AVX-512)**: Closed L1 codelets (`N = 64..512` `f32`) -> Unified 256-bit Stockham `{R16, R8, R4}` through `N = 32768` (`f32`) / `N = 16384` (`f64`) -> 2-pass 256-bit **Bailey 4-Step Batched AoSoA** (`N >= 65536` `f32`, `N >= 32768` `f64`).
  - **128-bit ARM64 NEON / SSE4.2**: Closed L1 codelets (`N = 64`, `RFFT 128`, `N = 512` `8×8×8`) -> Stockham `{R16, R8, R4}` (`N <= 16384` `f32`, `N <= 4096` `f64`) -> Hybrid DIF + tiled transpose (`N = 32768` `f32`, `N = 8192..32768` `f64`) -> **Bailey 4-Step Batched AoSoA** (`N >= 65536`) with zero-copy Pass 2 and full 64 B cache-line gather/scatter.
  - See [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](docs/ARCHITECTURE_AND_LIMITATIONS.md) for the full design, A/B crossover data, and limitations audit.
- **`#![no_std]` + `alloc`**: Cross-checked in CI on `aarch64-unknown-none`, `thumbv7em-none-eabihf`, and `riscv32imac-unknown-none-elf`.
- **Sub-ULP Twiddles**: Double-double first-octant anchor + Taylor residual generation with 8-octant symmetry (zero runtime `sin`/`cos` calls).
- **Complete CFFT & RFFT API (`f32` / `f64`)**:
  - `Cfft<F>`: forward/backward in AoS, interleaved, and SoA layouts.
  - `Rfft<F>`: `forward_aos`, `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, `convolve_aos`, `convolve_soa`, and `convolve_real`.

## Comparative Benchmarks (Separated by Architecture & ISA)

Every push runs **round-robin interleaved** head-to-head benchmarks (`N = 64..65536`, 11 rounds, median + IQR + p95, single-threaded, ordered out-of-place contract) against the full SIMD FFT ecosystem: C++ [`ZL-Audio/zldsp_fft`](https://github.com/ZL-Audio/zldsp_fft) (Google Highway), C [`PFFFT`](https://github.com/marton78/pffft) (`PFFFT_ORDERED`, `f32` & `f64`), [`RustFFT 6.4.1`](https://docs.rs/rustfft/latest/rustfft/) (`process_immutable_with_scratch`), [`realfft 3.5.1`](https://docs.rs/realfft/latest/realfft/), and [`PhastFT 0.4.1`](https://docs.rs/phastft/latest/phastft/) (`default-features = false`), exporting per-target CSVs and 300 DPI Okabe-Ito charts in [`docs/benchmarks/`](docs/benchmarks/README.md).

### 1. ARM64 NEON 128-bit — Neoverse-V3 (`aarch64-neon-128bit`)

![Throughput — ARM64 Neoverse-V3](docs/benchmarks/ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CFFT `f32`** | **24.90 GFLOPS** | **0.922×** | **0.995×** | **1.432×** | **1.347×** |
| **CFFT `f64`** | **14.72 GFLOPS** | **1.068×** | **1.068×** | **1.550×** | **1.583×** |
| **RFFT `f32`** | **24.51 GFLOPS** | **1.071×** | **0.837×** | **1.933×** | **1.494×** |
| **RFFT `f64`** | **13.07 GFLOPS** | **1.108×** | **0.819×** | **1.625×** | **1.522×** |

### 2. x86-64 AVX2 + FMA 256-bit — AMD EPYC 7763 (`x86_64-avx2-fma-256bit`)

![Throughput — x86-64 AVX2+FMA 256-bit](docs/benchmarks/ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CFFT `f32`** | **44.43 GFLOPS** | **1.081×** | **1.156×** | **1.030×** | **1.515×** |
| **CFFT `f64`** | **22.91 GFLOPS** | **0.998×** | **0.793×** | **0.962×** | **1.390×** |
| **RFFT `f32`** | **36.35 GFLOPS** | **1.063×** | **0.918×** | **1.353×** | **1.561×** |
| **RFFT `f64`** | **19.88 GFLOPS** | **1.039×** | **0.634×** | **1.064×** | **1.440×** |

### 3. x86-64 SSE4.2 Binary + Runtime Dispatch — AMD EPYC 9V74 (`x86_64-sse42`)

![Throughput — x86-64 SSE4.2 Runtime Dispatch](docs/benchmarks/ci/x86_64-sse42/throughput_x86_64-sse42.png)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CFFT `f32`** | **56.27 GFLOPS** | **1.004×** | **1.097×** | **1.018×** | **1.438×** |
| **CFFT `f64`** | **32.63 GFLOPS** | **1.085×** | **0.841×** | **1.072×** | **1.415×** |
| **RFFT `f32`** | **49.35 GFLOPS** | **1.057×** | **0.927×** | **1.492×** | **1.561×** |
| **RFFT `f64`** | **27.25 GFLOPS** | **1.142×** | **0.685×** | **1.246×** | **1.510×** |

### 4. Real-Time Audio `f32` Head-to-Head (`N = 64..8192`: vs `RustFFT`, `realfft`, `PhastFT`, `PFFFT`)

Physical bare-metal measurements (5-run median, pinned single performance core, end-to-end `f32` audio contract across `N = 64..8192`) comparing `TimeLessFFT` against `RustFFT 6.4.1`, `realfft 3.5.1`, `PhastFT 0.4.1`, and C `PFFFT` (SIMD).

#### 4.1 ARM64 Cortex-A78 (NEON 128-bit, `cpu7` @ `2.50 GHz`)

Scoreboard across 88 `f32` cells (strict min-of-contracts): **88/88** vs all Rust crates, **32/88** `>= 1.00×` vs C `PFFFT`, **24/88** `>= 1.05×` vs all libraries (up from `8/88`).

![Real-Time Audio f32 Speedup — ARM64 Cortex-A78](docs/benchmarks/audio_f32_head_to_head_a78.png)

| Workload (`f32`, `N = 64..8192`) | Geo Mean vs `RustFFT` / `realfft` | Geo Mean vs `PhastFT` | Geo Mean vs C `PFFFT` | Highlight (`TimeLessFFT` vs `PFFFT`) |
| :--- | ---: | ---: | ---: | :--- |
| **CFFT AoS (fwd)** | **1.37×** | **1.42×** | **0.92×** | `N=64`: **1.07×** (`121.4 ns` vs `129.5 ns`) |
| **CFFT SoA (fwd)** | **1.85×** | **1.59×** | **1.26×** | `N=64`: **1.47×** (`105.8 ns` vs `155.1 ns`) |
| **RFFT SoA (fwd)** | **1.95×** | **1.49×** | **0.94×** | `N=64`: **1.10×**; `inv N=128`: **1.10×** (`146.6 ns`) |
| **Real Convolution** | **2.12×** | **1.83×** | **1.10×** (ord) / **0.96×** (unord) | `N=64` (unord): **1.14×** |

#### 4.2 x86-64 AMD Ryzen 3 2300U Zen 1 (AVX2+FMA 256-bit, Core 2 Pinned, Windows 11)

Scoreboard across 88 `f32` cells: **72/88** vs all Rust crates (up from `54/88`), **26/88** `>= 1.00×` vs C `PFFFT` (up from `6/88`, **4.3×** more), **18/88** `>= 1.05×` vs all libraries (up from `2/88`, **9×** more); **+14.1%** geometric-mean speedup over baseline.

![Real-Time Audio f32 Speedup — x86-64 AMD Ryzen 3 2300U Zen 1](docs/benchmarks/audio_f32_head_to_head_zen1.png)

| Workload (`f32`, `N = 64..8192`) | Geo Mean vs `RustFFT` / `realfft` | Geo Mean vs `PhastFT` | Geo Mean vs C `PFFFT` | Highlight (`TimeLessFFT` vs `PFFFT`) |
| :--- | ---: | ---: | ---: | :--- |
| **CFFT AoS (fwd)** | **0.91×** | **1.48×** | **0.88×** | `N=64`: **1.53×** (`150.8 ns` vs `230.5 ns`), `N=128`: **1.09×** |
| **CFFT SoA (fwd)** | **1.23×** | **1.46×** | **1.21×** | `N=64`: **2.08×** (`103.1 ns` vs `214.5 ns`) |
| **RFFT SoA (fwd)** | **1.37×** | **1.56×** | **1.01×** | `N=128`: **1.27×**, `N=256`: **1.17×** |
| **Real Convolution** | **1.52×** | **1.90×** | **1.11×** (ord) / **0.99×** (unord) | `N=128` (unord): **1.31×** |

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
- **169-bit (`> 128-bit`) Python `mpmath` Metrological Oracle (`scripts/verify_oracle_mpmath.py`)**: Validates `Cfft` and `Rfft` (`f32` & `f64`, including L1 codelets and Bailey `N = 65536`) over raw IEEE 754 binary I/O (`CFFT f64`: `311.5–317.1 dB`, Parseval `<= 2.25e-16`; `CFFT f32`: `138.1–141.1 dB`, Parseval `<= 8.0e-8`; `RFFT f32 128`: `139.9 dB`).
- **Adversarial True-Subnormal & Algebraic-Invariant Suite (`tests/fft_tests.rs`)**: Tests genuine IEEE 754 `f32` subnormals (`f32::from_bits(1)`, `1e-40`, `0x7fff`, `0x007f_ffff`) without mutating FTZ/DAZ alongside linearity, Parseval energy conservation, and round-trip invariants.
- **Multi-ISA Disassembly Audit (`scripts/check_asm.py`)** across `aarch64-neon`, `x86_64-sse42`, and `x86_64-avx2-fma`:
  - **Zero panic calls** inside hot backward-branching loops
  - **Zero heap allocations** inside execution kernels
  - **Zero NEON `fneg`** instructions in hot vector paths (`aarch64`) and **zero `vinsertps`** scalar lane inserts in hot 256-bit AVX2 kernels (`x86_64`)
  - **Bounded stack frames** (`<= 1024 B` on `aarch64`, measured **`960 B`** peak across hot kernels including L1 stack codelets; `<= 2048 B` on `x86_64`, `936–968 B` in `order_6_256_aos`)

```bash
cargo test --release --all-features
cargo run --release --example bench -- --csv
python3 scripts/verify_oracle_mpmath.py
python3 scripts/check_asm.py --self-test
```

## License

Apache-2.0 (matching upstream [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft)). Build-time symbolic IR concepts are inspired by [JuliaMath/FFTL.jl](https://github.com/JuliaMath/FFTL.jl) (MIT License).
