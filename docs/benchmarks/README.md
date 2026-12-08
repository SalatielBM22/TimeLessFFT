# Cortex-A78 Paired Benchmarks (`zldsp-fft-rs` vs C++ `zldsp_fft`, `realfft`, `microfft`)

## Environment & Protocol
- **Hardware**: Motorola Edge 40 Neo (MediaTek Dimensity 7030, ARM64 Cortex-A78 pinned via `taskset 80`, NEON 128-bit)
- **Toolchain**: `rustc 1.100.1` (LLVM 21.1.8), `--release`; C++ `ZL-Audio/zldsp_fft` (`8e9b4c15`, Highway NEON)
- **Competitors**:
  - `zldsp-fft-rs` (this crate, Phase 2: build-time FFTL.jl pending-phase symbolic `R8 = 4×2` codelet + `{R8, R4}` Stockham pass minimization, `#![no_std]` + `#![forbid(unsafe_code)]`)
  - `zldsp_fft` (original C++ Highway reference)
  - `realfft 3.5.1` (wrapping `rustfft 6.4.1` with NEON, `process_with_scratch` + input copy to match non-destructive input semantics)
  - `microfft 0.6.0` (scalar Rust `f32`, `N <= 4096`)
- **Methodology**: 11-round median latency (`median_us`), p95 (`p95_us`), and effective throughput (`MFLOPS = c * N * log2(N) / t`, with `c = 5.0` for CFFT and `c = 2.5` for RFFT). Raw data: [`cortex_a78_phase2_r8.csv`](./cortex_a78_phase2_r8.csv).

## Geometric Mean Speedup (`t(competitor) / t(zldsp-fft-rs)`, Higher = `zldsp-fft-rs` Faster)

| Domain / Dtype | Range | vs C++ `zldsp_fft` | vs `realfft 3.5.1` | vs `microfft 0.6.0` (`N <= 4096`) |
|---|---|---:|---:|---:|
| **CFFT `f64`** | `64..32768` | **1.0790×** (`0.97×..1.56×`) | — | — |
| **RFFT `f64`** | `64..32768` | **1.0173×** (`0.94×..1.29×`) | **1.5301×** (`1.24×..1.67×`) | — |
| **RFFT `f32`** | `64..32768` | **0.9553×** (`0.85×..1.15×`) | **1.7538×** (`1.33×..1.92×`) | **2.9607×** (`2.44×..3.59×`) |
| **CFFT `f32`** | `64..32768` | **0.9294×** (`0.83×..1.34×`) | — | **3.0995×** (`2.64×..3.29×`) |

## Selected Sizes (Median Latency in µs)

| N | `zldsp-fft-rs` CFFT f64 | C++ CFFT f64 | `zldsp-fft-rs` RFFT f32 | C++ RFFT f32 | `realfft` RFFT f32 | `microfft` RFFT f32 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | **0.198** | 0.309 | **0.091** | 0.105 | 0.122 | 0.223 |
| 256 | **0.971** | 0.977 | 0.356 | **0.323** | 0.656 | 1.025 |
| 512 | **2.063** | 2.166 | 0.745 | **0.688** | 1.404 | 2.279 |
| 1024 | **4.908** | 4.976 | 1.550 | **1.512** | 2.965 | 4.963 |
| 2048 | **10.692** | 11.036 | 3.335 | **3.190** | 6.412 | 10.823 |
| 4096 | **23.077** | 25.317 | 7.231 | **7.087** | 13.567 | 25.965 |
| 8192 | 63.115 | **62.269** | 15.414 | **14.846** | 29.539 | — |
| 16384 | **140.654** | 141.692 | 34.183 | **33.471** | 62.702 | — |
