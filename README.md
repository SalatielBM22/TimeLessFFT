# zldsp-fft

[![CI](https://github.com/SalatielBM22/zldsp-fft-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/zldsp-fft-rs/actions/workflows/ci.yml)
[![Safe Rust](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#assembly--safety-verification)
[![no_std](https://img.shields.io/badge/no__std-compatible-blue.svg)](#highlights)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

High-performance, 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` Rust port of [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft) powered by [`fearless_simd`](https://github.com/linebender/fearless_simd) and enhanced with build-time **`FFTL.jl`-inspired pending-phase symbolic `R8`/`R16` codelets**.

Designed for real-time audio DSP and scientific computing, matching or beating the original C++ Highway implementation on ARM64 NEON (`Cortex-A78`) and outperforming `realfft` (`rustfft` NEON) by **1.5–1.9×** and scalar `microfft` by **~3.0×** — without a single line of `unsafe`.

---

## Highlights

- **100% Safe Rust (`#![forbid(unsafe_code)]`)**: Disjoint slice splitting (`split_at`/`split_at_mut`) + `chunks_exact`/`zip` eliminates inner-loop bounds checks and panic branches across all SIMD kernels, continuously enforced in CI via `llvm-objdump` disassembly auditing.
- **Build-Time Symbolic Codelet Generator (`build.rs`)**: Zero-dependency pending-phase `(-i)^k` IR (inspired by [`JuliaMath/FFTL.jl`](https://github.com/JuliaMath/FFTL.jl), MIT) emitting `R8 = 4×2` (52 adds, 4 muls, **0 `fneg`**) and `R16 = 4×4` (136 adds, 16 muls, 8 FMAs, **0 `fneg`**) butterflies.
- **Pass-Minimizing `{R16, R8, R4}` Stockham Schedule**: Cuts full-array ping-pong passes vs pure radix-4 (`N=64`: 3→2, `N=1024`: 5→3, `N=4096`: 6→4, `N=8192`: 6→4), paired with L1-resident hybrid Cooley-Tukey DIF + tiled SIMD transpose for large sizes.
- **Portable 128-bit & 256-bit SIMD via `fearless_simd 1.3`**: Runs native 128-bit (`f32x4`/`f64x2`) on ARM64 NEON, x86-64 SSE4.2, and WASM128, and widens automatically to **256-bit YMM (`f32x8`/`f64x4`)** on x86-64 AVX2+FMA and AVX-512.
- **Three-Tier Scaling (`Stockham` / `Hybrid DIF` / `Bailey 4-Step AoSoA`)**: Stockham `{R16, R8, R4}` for L1/L2 sizes, Hybrid DIF + tiled transpose for `N = 8192..32768`, and 2-pass **Bailey 4-Step Batched AoSoA** for `N >= 65536`. See [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](docs/ARCHITECTURE_AND_LIMITATIONS.md) for the measured A/B crossover and full limitations audit.
- **`#![no_std]` + `alloc`**: Cross-checked in CI on `aarch64-unknown-none`, `thumbv7em-none-eabihf`, and `riscv32imac-unknown-none-elf`.
- **Sub-ULP Twiddles**: Double-double first-octant anchor + Taylor residual generation with 8-octant symmetry (zero runtime `sin`/`cos` calls).
- **Complete CFFT & RFFT API (`f32` / `f64`)**:
  - `Cfft<F>`: forward/backward in AoS, interleaved, and SoA layouts.
  - `Rfft<F>`: `forward_aos`, `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, `convolve_aos`, `convolve_soa`, and `convolve_real`.

## Benchmarks (ARM64 Cortex-A78, NEON 128-bit)

Paired 11-round median measurements pinned to a Cortex-A78 core (`taskset 80`) comparing `zldsp-fft-rs` against original C++ `ZL-Audio/zldsp_fft` (Highway), [`realfft 3.5.1`](https://docs.rs/realfft/latest/realfft/) (`rustfft 6.4.1` NEON), and `microfft 0.6.0` (scalar `f32`, `N <= 4096`).

![Throughput Comparison on ARM64 Cortex-A78](docs/benchmarks/cortex_a78_throughput.png)

![Relative Speedup on ARM64 Cortex-A78](docs/benchmarks/cortex_a78_speedup.png)

| Domain / Dtype | Peak Throughput (Cortex-A78) | vs C++ `zldsp_fft` (Highway) | vs `realfft 3.5.1` (`rustfft` NEON) | vs `microfft 0.6.0` (`N <= 4096`) |
|---|---:|---:|---:|---:|
| **CFFT `f64`** | **11.17 GFLOPS** (`N=512`) | **1.10× faster** (`0.94×..1.63×`) | — | — |
| **RFFT `f64`** | **9.52 GFLOPS** (`N=1024`) | **0.99×–1.02×** (`1.13×` at `N=64`) | **1.53× faster** (`1.24×..1.67×`) | — |
| **RFFT `f32`** | **17.61 GFLOPS** (`N=8192`) | **0.97×** (`1.26×` at `N=64`, `1.02×` at `N=32768`) | **1.75× faster** (`1.33×..1.92×`) | **2.96× faster** (`2.44×..3.59×`) |
| **CFFT `f32`** | **19.84 GFLOPS** (`N=1024`) | **0.97×** (`1.19×` at `N=128`, `1.06×` at `N=8192`, `1.05×` at `N=16384`) | — | **3.10× faster** (`2.64×..3.29×`) |

**Multi-ISA CI Peak Throughput ([`bench.yml`](.github/workflows/bench.yml)):**
- **AMD EPYC 9V45 (`x86_64`, 256-bit `radix256`)**: `RFFT f32` **70.20 GFLOPS** (`N=8192`, `3.79 µs`), `CFFT f32` **69.41 GFLOPS** (`N=4096`, `3.54 µs`), `CFFT f64` **40.67 GFLOPS** (`N=4096`, `6.04 µs`).
- **Intel Xeon 6975P-C (`x86_64` baseline + runtime dispatch)**: `CFFT f32` **44.94 GFLOPS** (`N=1024`, `1.14 µs`), `RFFT f32` **42.78 GFLOPS** (`N=2048`, `1.32 µs`).
- **ARM64 Neoverse-N2 (`aarch64-neon-128bit`)**: `CFFT f32` **27.12 GFLOPS** (`N=1024`, `1.89 µs`), `CFFT f64` **15.35 GFLOPS** (`N=4096`, `16.02 µs`).

Full raw CSVs (`phase2_r8`, `phase3_r16`, `phase4_final`), tables, and plotting script are available in [`docs/benchmarks/`](docs/benchmarks/README.md).

## Quick Start

```rust
use zldsp_fft::{Cfft, Complex, Rfft};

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
- **169-bit (`> 128-bit`) Python `mpmath` Metrological Oracle (`scripts/verify_oracle_mpmath.py`)**: Validates `Cfft` and `Rfft` (`f32` & `f64`, including Bailey `N = 65536`) over raw IEEE 754 binary I/O (`CFFT f64`: `312.5–316.6 dB`, `CFFT f32`: `138.6–141.1 dB`, `Bailey f64`: `314.8 dB`).
- **Multi-ISA Disassembly Audit (`scripts/check_asm.py`)** across `aarch64-neon`, `x86_64-sse42`, and `x86_64-avx2-fma`:
  - **Zero panic calls** inside hot backward-branching loops
  - **Zero heap allocations** inside execution kernels
  - **Zero NEON `fneg`** instructions in hot vector paths (`aarch64`)
  - **Bounded stack frames** (`<= 1024 B` on `aarch64`, measured `416 B`; `<= 2048 B` on `x86_64`)

```bash
cargo test --release --all-features
cargo run --release --example bench
python3 scripts/verify_oracle_mpmath.py
python3 scripts/check_asm.py --self-test
```

## License

Apache-2.0 (matching upstream [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft)). Build-time symbolic IR concepts are inspired by [JuliaMath/FFTL.jl](https://github.com/JuliaMath/FFTL.jl) (MIT License).
