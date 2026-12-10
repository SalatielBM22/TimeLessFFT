# Comparative Benchmarks

All CI and physical host benchmarks in this directory follow **one unified specification**:

- **Harness**: `benches/compare_cpp/cpp_bench.cpp` (C++ [`ZL-Audio/zldsp_fft`](https://github.com/ZL-Audio/zldsp_fft) + Google Highway, C [`PFFFT`](https://github.com/marton78/pffft) ordered `f32`/`f64`) and `benches/compare_rs/` (`TimeLessFFT`, [`RustFFT 6.4.1`](https://docs.rs/rustfft/latest/rustfft/) `process_immutable_with_scratch`, [`realfft 3.5.1`](https://docs.rs/realfft/latest/realfft/), [`PhastFT 0.4.1`](https://docs.rs/phastft/latest/phastft/) single-threaded).
- **Contract**: Ordered out-of-place `CFFT` & `RFFT` (`f32` and `f64`), `N = 64..65536` (`2^6..2^16`), single-threaded, 11 round-robin interleaved rounds per library, reporting `median_us`, `iqr_us`, `p95_us`, and effective throughput `MFLOPS = c * N * log2(N) / t` (`c = 5.0` for CFFT, `c = 2.5` for RFFT).
- **Rendering**: `scripts/plot_ci_benchmarks.py` (300 DPI, Okabe-Ito colorblind-safe palette, geometric-mean speedup ratios).

## 1. Multi-ISA Comparative CI (`docs/benchmarks/ci/`)

Generated automatically by [`.github/workflows/bench.yml`](../../.github/workflows/bench.yml) on every push to `main`.

### 1.1 `aarch64-neon-128bit` — ARM Neoverse-V3

- Raw CSV: [`ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv`](./ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv)
- Summary: [`ci/aarch64-neon-128bit/summary.md`](./ci/aarch64-neon-128bit/summary.md)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.90 GFLOPS | **0.922×** | **0.995×** | **1.432×** | **1.347×** |
| `CFFT f64` | 14.72 GFLOPS | **1.068×** | **1.068×** | **1.550×** | **1.583×** |
| `RFFT f32` | 24.51 GFLOPS | **1.071×** | **0.837×** | **1.933×** | **1.494×** |
| `RFFT f64` | 13.07 GFLOPS | **1.108×** | **0.819×** | **1.625×** | **1.522×** |

![Throughput — aarch64-neon-128bit](./ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

![Speedup — aarch64-neon-128bit](./ci/aarch64-neon-128bit/speedup_aarch64-neon-128bit.png)

### 1.2 `x86_64-avx2-fma-256bit` — AMD EPYC 7763 (`x86-64-v3`)

- Raw CSV: [`ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv`](./ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv)
- Summary: [`ci/x86_64-avx2-fma-256bit/summary.md`](./ci/x86_64-avx2-fma-256bit/summary.md)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 44.43 GFLOPS | **1.081×** | **1.156×** | **1.030×** | **1.515×** |
| `CFFT f64` | 22.91 GFLOPS | **0.998×** | **0.793×** | **0.962×** | **1.390×** |
| `RFFT f32` | 36.35 GFLOPS | **1.063×** | **0.918×** | **1.353×** | **1.561×** |
| `RFFT f64` | 19.88 GFLOPS | **1.039×** | **0.634×** | **1.064×** | **1.440×** |

![Throughput — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

![Speedup — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/speedup_x86_64-avx2-fma-256bit.png)

### 1.3 `x86_64-sse42` — AMD EPYC 9V74 (`+sse4.2` Binary + Runtime AVX2 Dispatch)

- Raw CSV: [`ci/x86_64-sse42/bench_x86_64-sse42.csv`](./ci/x86_64-sse42/bench_x86_64-sse42.csv)
- Summary: [`ci/x86_64-sse42/summary.md`](./ci/x86_64-sse42/summary.md)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 56.27 GFLOPS | **1.004×** | **1.097×** | **1.018×** | **1.438×** |
| `CFFT f64` | 32.63 GFLOPS | **1.085×** | **0.841×** | **1.072×** | **1.415×** |
| `RFFT f32` | 49.35 GFLOPS | **1.057×** | **0.927×** | **1.492×** | **1.561×** |
| `RFFT f64` | 27.25 GFLOPS | **1.142×** | **0.685×** | **1.246×** | **1.510×** |

![Throughput — x86_64-sse42](./ci/x86_64-sse42/throughput_x86_64-sse42.png)

![Speedup — x86_64-sse42](./ci/x86_64-sse42/speedup_x86_64-sse42.png)

## 2. Physical Host Benchmarks (`docs/benchmarks/hosts/`)

Measured directly on physical hardware using the **exact same CI harness** (`benches/compare_cpp/cpp_bench.cpp` + `benches/compare_rs/` + `scripts/plot_ci_benchmarks.py`) with single-core CPU pinning (`taskset`).

### 2.1 `cortex-a78-neon-128bit` — ARM Cortex-A78 (MediaTek Dimensity 7030, `cpu7` pinned)

- Raw CSV: [`hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv`](./hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv)
- Summary: [`hosts/cortex-a78-neon-128bit/summary.md`](./hosts/cortex-a78-neon-128bit/summary.md)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.99 GFLOPS | **0.980×** | **0.979×** | **1.338×** | **1.291×** |
| `CFFT f64` | 11.15 GFLOPS | **0.988×** | **0.939×** | **1.349×** | **1.426×** |
| `RFFT f32` | 17.38 GFLOPS | **0.946×** | **0.889×** | **1.793×** | **1.437×** |
| `RFFT f64` | 9.55 GFLOPS | **0.966×** | **0.781×** | **1.463×** | **1.401×** |

![Throughput — cortex-a78-neon-128bit](./hosts/cortex-a78-neon-128bit/throughput_cortex-a78-neon-128bit.png)

![Speedup — cortex-a78-neon-128bit](./hosts/cortex-a78-neon-128bit/speedup_cortex-a78-neon-128bit.png)

### 2.2 `ryzen-2300u-zen1-avx2` — AMD Ryzen 3 PRO 2300U Zen 1 (core 2 pinned, `x86-64-v3`)

- Raw CSV: [`hosts/ryzen-2300u-zen1-avx2/bench_ryzen-2300u-zen1-avx2.csv`](./hosts/ryzen-2300u-zen1-avx2/bench_ryzen-2300u-zen1-avx2.csv)
- Summary: [`hosts/ryzen-2300u-zen1-avx2/summary.md`](./hosts/ryzen-2300u-zen1-avx2/summary.md)
- **Microarchitectural & DVFS Note**: AMD Zen 1 executes 256-bit AVX2 via double-pumped 128-bit execution units (unlike native 256-bit Zen 3/4 in CI), and the mobile 15 W U-series processor exhibits thermal/DVFS drift between the separate C++ (`cpp_bench`) and Rust (`compare_rs`) processes (reflected in `iqr_us` in the raw CSV).

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 22.61 GFLOPS | **0.680×** | **0.715×** | **1.040×** | **1.275×** |
| `CFFT f64` | 11.36 GFLOPS | **0.714×** | **0.784×** | **0.960×** | **1.270×** |
| `RFFT f32` | 18.15 GFLOPS | **0.650×** | **0.608×** | **1.149×** | **1.267×** |
| `RFFT f64` | 10.73 GFLOPS | **0.721×** | **0.671×** | **1.005×** | **1.297×** |

![Throughput — ryzen-2300u-zen1-avx2](./hosts/ryzen-2300u-zen1-avx2/throughput_ryzen-2300u-zen1-avx2.png)

![Speedup — ryzen-2300u-zen1-avx2](./hosts/ryzen-2300u-zen1-avx2/speedup_ryzen-2300u-zen1-avx2.png)
