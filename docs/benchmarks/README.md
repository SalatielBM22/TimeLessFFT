# Cortex-A78 Paired Benchmarks (`zldsp-fft-rs` vs C++ `zldsp_fft`, `realfft`, `microfft`)

![Throughput Comparison on ARM64 Cortex-A78](./cortex_a78_throughput.png)

![Relative Speedup on ARM64 Cortex-A78](./cortex_a78_speedup.png)

## Environment & Protocol
- **Hardware**: Motorola Edge 40 Neo (MediaTek Dimensity 7030, ARM64 Cortex-A78 pinned via `taskset 80`, NEON 128-bit)
- **Toolchain**: `rustc 1.100.1` (LLVM 21.1.8), `--release`; C++ `ZL-Audio/zldsp_fft` (`8e9b4c15`, Highway NEON)
- **Competitors**:
  - `zldsp-fft-rs` (this crate: build-time `FFTL.jl`-inspired pending-phase symbolic `R8 = 4×2` & `R16 = 4×4` codelets + `{R16, R8, R4}` Stockham schedule, `#![no_std]` + `#![forbid(unsafe_code)]`)
  - `zldsp_fft` (original C++ Highway reference)
  - `realfft 3.5.1` (wrapping `rustfft 6.4.1` with NEON, `process_with_scratch` + input copy to match non-destructive input semantics)
  - `microfft 0.6.0` (scalar Rust `f32`, `N <= 4096`)
- **Methodology**: 11-round median latency (`median_us`), p95 (`p95_us`), and effective throughput (`MFLOPS = c * N * log2(N) / t`, with `c = 5.0` for CFFT and `c = 2.5` for RFFT).
- **Raw Data & Plot Script**:
  - [`cortex_a78_phase3_r16.csv`](./cortex_a78_phase3_r16.csv) (Phase 3: symbolic `R16 + R8`)
  - [`cortex_a78_phase2_r8.csv`](./cortex_a78_phase2_r8.csv) (Phase 2: symbolic `R8`)
  - [`plot_benchmarks.py`](./plot_benchmarks.py)

## Selected Sizes (Phase 3 `R16 + R8`, Median Latency in µs)

| N | `zldsp-fft-rs` CFFT `f32` | C++ CFFT `f32` | `zldsp-fft-rs` CFFT `f64` | C++ CFFT `f64` | `zldsp-fft-rs` RFFT `f32` | C++ RFFT `f32` | `realfft` RFFT `f32` | `microfft` RFFT `f32` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | **0.146** | 0.169 | **0.197** | 0.329 | 0.215 | **0.105** | 0.122 | 0.223 |
| 128 | **0.265** | 0.304 | **0.449** | 0.566 | 0.295 | **0.187** | 0.312 | 0.472 |
| 256 | 0.626 | **0.531** | **0.971** | 0.977 | 0.368 | **0.323** | 0.656 | 1.025 |
| 512 | 1.339 | **1.169** | **2.105** | 2.166 | 0.757 | **0.685** | 1.404 | 2.279 |
| 1024 | 2.602 | **2.547** | 5.062 | **4.985** | 1.556 | **1.512** | 2.965 | 4.963 |
| 2048 | 6.403 | **5.774** | **10.710** | 11.063 | 3.258 | **3.186** | 6.412 | 10.823 |
| 4096 | 13.606 | **12.346** | **23.087** | 25.077 | 7.125 | **7.077** | 13.567 | 25.965 |
| 8192 | **27.414** | 28.510 | 64.548 | **64.539** | 15.115 | **14.885** | 29.539 | — |
| 16384 | 88.856 | **70.317** | 142.885 | **141.269** | **33.385** | 33.664 | 62.702 | — |
| 32768 | 177.885 | **176.029** | **406.962** | 448.192 | 102.962 | **87.577** | 143.990 | — |

> Note: In the final merged `main` (`f36fb3c`), `Radix16FirstPass` is compile-time gated to `F::IS_F32` so `f64` retains the Phase 2 `{R8, R4}` schedule (1.08× geometric mean speedup over C++ `zldsp_fft` across `N = 64..32768`).
