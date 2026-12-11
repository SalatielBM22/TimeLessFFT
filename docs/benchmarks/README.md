# Comparative Benchmarks

All CI and physical host benchmarks in this directory follow **one unified specification**:

- **Harness**: `benches/compare_cpp/cpp_bench.cpp` (C++ [`ZL-Audio/zldsp_fft`](https://github.com/ZL-Audio/zldsp_fft) + Google Highway, C [`PFFFT`](https://github.com/marton78/pffft) ordered `f32`/`f64`) and `benches/compare_rs/` (`TimeLessFFT`, [`RustFFT 6.4.1`](https://docs.rs/rustfft/latest/rustfft/) `process_immutable_with_scratch`, [`realfft 3.5.1`](https://docs.rs/realfft/latest/realfft/), [`PhastFT 0.4.1`](https://docs.rs/phastft/latest/phastft/) single-threaded).
- **Contract**: Ordered out-of-place `CFFT` & `RFFT` (`f32` and `f64`), `N = 64..65536` (`2^6..2^16`), single-threaded, 11 round-robin interleaved rounds per library, reporting `median_us`, `iqr_us`, `p95_us`, and effective throughput `MFLOPS = c * N * log2(N) / t` (`c = 5.0` for CFFT, `c = 2.5` for RFFT).
- **Rendering**: `scripts/plot_ci_benchmarks.py` (300 DPI, Okabe-Ito colorblind-safe palette, geometric-mean speedup ratios).

## 1. Multi-ISA Comparative CI (`docs/benchmarks/ci/`)

<!-- BENCH_SYNC:START -->
Generated automatically by [`.github/workflows/bench.yml`](../../.github/workflows/bench.yml) (CI run `48734335827`).

### 1.1 `aarch64-neon-128bit` — Neoverse-N2

- Raw CSV: [`ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv`](./ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv)
- Summary: [`ci/aarch64-neon-128bit/summary.md`](./ci/aarch64-neon-128bit/summary.md)
- Manifest: [`ci/aarch64-neon-128bit/manifest.json`](./ci/aarch64-neon-128bit/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.94 GFLOPS | **0.900×** | **0.932×** | **1.414×** | **1.368×** |
| `CFFT f64` | 15.20 GFLOPS | **1.051×** | **1.011×** | **1.534×** | **1.606×** |
| `RFFT f32` | 27.34 GFLOPS | **1.176×** | **0.946×** | **2.131×** | **1.734×** |
| `RFFT f64` | 15.92 GFLOPS | **1.240×** | **0.904×** | **1.856×** | **1.785×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `1.003×`, range `[0.971×, 1.040×]` (max drift `±4.0%`). All numerical SNR gates: **PASS**.

![Throughput — aarch64-neon-128bit](./ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

![Speedup — aarch64-neon-128bit](./ci/aarch64-neon-128bit/speedup_aarch64-neon-128bit.png)

### 1.2 `x86_64-avx2-fma-256bit` — AMD EPYC 7763 64-Core Processor (`x86-64-v3`)

- Raw CSV: [`ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv`](./ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv)
- Summary: [`ci/x86_64-avx2-fma-256bit/summary.md`](./ci/x86_64-avx2-fma-256bit/summary.md)
- Manifest: [`ci/x86_64-avx2-fma-256bit/manifest.json`](./ci/x86_64-avx2-fma-256bit/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 47.51 GFLOPS | **1.112×** | **1.194×** | **1.063×** | **1.532×** |
| `CFFT f64` | 26.15 GFLOPS | **1.160×** | **0.917×** | **1.125×** | **1.611×** |
| `RFFT f32` | 42.15 GFLOPS | **1.051×** | **0.940×** | **1.391×** | **1.597×** |
| `RFFT f64` | 28.98 GFLOPS | **1.142×** | **0.709×** | **1.200×** | **1.607×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `1.002×`, range `[0.770×, 1.309×]` (max drift `±30.9%`). All numerical SNR gates: **PASS**.

![Throughput — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

![Speedup — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/speedup_x86_64-avx2-fma-256bit.png)

### 1.3 `x86_64-sse42` — AMD EPYC 9V74 80-Core Processor (`+sse4.2` Binary + Runtime AVX2 Dispatch)

- Raw CSV: [`ci/x86_64-sse42/bench_x86_64-sse42.csv`](./ci/x86_64-sse42/bench_x86_64-sse42.csv)
- Summary: [`ci/x86_64-sse42/summary.md`](./ci/x86_64-sse42/summary.md)
- Manifest: [`ci/x86_64-sse42/manifest.json`](./ci/x86_64-sse42/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 55.51 GFLOPS | **1.040×** | **1.140×** | **1.037×** | **1.448×** |
| `CFFT f64` | 35.61 GFLOPS | **1.218×** | **0.930×** | **1.235×** | **1.628×** |
| `RFFT f32` | 56.05 GFLOPS | **1.040×** | **0.946×** | **1.511×** | **1.603×** |
| `RFFT f64` | 45.08 GFLOPS | **1.247×** | **0.775×** | **1.436×** | **1.694×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `0.993×`, range `[0.672×, 1.420×]` (max drift `±42.0%`). All numerical SNR gates: **PASS**.

![Throughput — x86_64-sse42](./ci/x86_64-sse42/throughput_x86_64-sse42.png)

![Speedup — x86_64-sse42](./ci/x86_64-sse42/speedup_x86_64-sse42.png)
<!-- BENCH_SYNC:END -->

## 2. Physical Host Benchmarks (`docs/benchmarks/hosts/`)

Measured directly on physical hardware (post-Phase 7) using the **exact same CI harness** (`benches/compare_cpp/cpp_bench.cpp` + `benches/compare_rs/` + `scripts/plot_ci_benchmarks.py`) with single-core CPU pinning (`taskset`).

### 2.1 `cortex-a78-neon-128bit` — ARM Cortex-A78 (MediaTek Dimensity 7030, `cpu7` pinned)

- Raw CSV: [`hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv`](./hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv)
- Summary: [`hosts/cortex-a78-neon-128bit/summary.md`](./hosts/cortex-a78-neon-128bit/summary.md)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.83 GFLOPS | **0.914×** | **0.877×** | **1.354×** | **1.305×** |
| `CFFT f64` | 11.03 GFLOPS | **1.006×** | **0.908×** | **1.357×** | **1.425×** |
| `RFFT f32` | 19.79 GFLOPS | **1.083×** | **0.938×** | **2.036×** | **1.634×** |
| `RFFT f64` | 11.25 GFLOPS | **1.086×** | **0.836×** | **1.655×** | **1.575×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `0.996×`, range `[0.891×, 1.055×]` (max drift `±10.9%`). All numerical SNR gates: **PASS**.

![Throughput — cortex-a78-neon-128bit](./hosts/cortex-a78-neon-128bit/throughput_cortex-a78-neon-128bit.png)

![Speedup — cortex-a78-neon-128bit](./hosts/cortex-a78-neon-128bit/speedup_cortex-a78-neon-128bit.png)

### 2.2 `ryzen-2300u-zen1-avx2` — AMD Ryzen 3 PRO 2300U Zen 1 (core 2 pinned, `x86-64-v3`)

- Raw CSV: [`hosts/ryzen-2300u-zen1-avx2/bench_ryzen-2300u-zen1-avx2.csv`](./hosts/ryzen-2300u-zen1-avx2/bench_ryzen-2300u-zen1-avx2.csv)
- Summary: [`hosts/ryzen-2300u-zen1-avx2/summary.md`](./hosts/ryzen-2300u-zen1-avx2/summary.md)
- **Microarchitectural & DVFS Note**: AMD Zen 1 executes 256-bit AVX2 via double-pumped 128-bit execution units (unlike native 256-bit Zen 3/4/5 in CI), and the mobile 15 W U-series processor can exhibit thermal/DVFS drift between separate C++ and Rust runs (captured in `iqr_us`).

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 26.77 GFLOPS | **0.858×** | **0.901×** | **1.115×** | **1.391×** |
| `CFFT f64` | 14.11 GFLOPS | **0.923×** | **1.014×** | **1.137×** | **1.481×** |
| `RFFT f32` | 28.24 GFLOPS | **1.072×** | **1.003×** | **1.645×** | **1.823×** |
| `RFFT f64` | 16.46 GFLOPS | **1.223×** | **1.138×** | **1.466×** | **1.898×** |

![Throughput — ryzen-2300u-zen1-avx2](./hosts/ryzen-2300u-zen1-avx2/throughput_ryzen-2300u-zen1-avx2.png)

![Speedup — ryzen-2300u-zen1-avx2](./hosts/ryzen-2300u-zen1-avx2/speedup_ryzen-2300u-zen1-avx2.png)

## 3. Unordered Frequency-Domain Convolution (`zconvolve_accumulate` vs. PFFFT Unordered)

Full circular convolution pipeline (`forward_unordered` → `zconvolve_accumulate` → `backward_unordered`) measured against both `TimeLessFFT` ordered convolution and C `PFFFT` (`pffft_transform(..., PFFFT_UNORDERED)` + `pffft_zconvolve_accumulate`).

### 3.1 AMD Ryzen 3 PRO 2300U Zen 1 AVX2 (`perf stat`, core 2 pinned, 5 interleaved rounds median)

| `N` | `f32` Ord / Unord (cycles) | `f32` Unord / Ord | `f32` TL / PFFFT Unord | `f64` Ord / Unord (cycles) | `f64` Unord / Ord | `f64` TL / PFFFT Unord |
| ---: | :---: | ---: | ---: | :---: | ---: | ---: |
| 64 | 493.1 / 544.2 | 0.906× | **1.021×** | 758.5 / 769.0 | 0.986× | **1.104×** |
| 256 | 2 015.2 / 1 830.0 | **1.101×** | 0.979× | 3 286.6 / 2 666.8 | **1.232×** | **1.134×** |
| 512 | 3 974.4 / 3 233.0 | **1.229×** | **1.102×** | 6 753.4 / 5 435.9 | **1.242×** | **1.184×** |
| 1024 | 8 086.5 / 6 819.6 | **1.186×** | 0.995× | 15 031.4 / 12 297.6 | **1.222×** | **1.063×** |
| 4096 | 35 026.8 / 30 032.7 | **1.166×** | **1.038×** | 71 001.9 / 60 412.4 | **1.175×** | **1.116×** |
| 8192 | 75 465.4 / 65 395.6 | **1.154×** | **1.215×** | 153 732.5 / 131 936.4 | **1.165×** | **1.169×** |
| 16384 | 168 749.4 / 148 900.0 | **1.133×** | **1.134×** | 343 989.1 / 298 956.3 | **1.151×** | **1.121×** |
| 32768 | 379 804.2 / 339 745.9 | **1.118×** | **1.156×** | 897 498.5 / 798 724.3 | **1.124×** | **1.022×** |
| 65536 | 903 915.8 / 814 898.4 | **1.109×** | **1.098×** | 2 257 649.3 / 2 130 884.5 | **1.059×** | **1.033×** |
| **Geomean** | — | **1.119×** | **1.079×** | — | **1.148×** | **1.104×** |

### 3.2 ARM Cortex-A78 NEON (`cpu7` pinned, 11 rounds median, `µs`)

| `N` | `f32` Ord / Unord (µs) | `f32` Unord / Ord | `f64` Ord / Unord (µs) | `f64` Unord / Ord |
| ---: | :---: | ---: | :---: | ---: |
| 64 | 0.192 / 0.180 | **1.070×** | 0.232 / 0.242 | 0.958× |
| 256 | 0.833 / 0.641 | **1.299×** | 1.223 / 1.060 | **1.154×** |
| 512 | 1.867 / 1.279 | **1.459×** | 2.610 / 2.252 | **1.159×** |
| 1024 | 3.814 / 2.786 | **1.369×** | 5.814 / 5.270 | **1.103×** |
| 4096 | 17.018 / 13.504 | **1.260×** | 27.952 / 26.131 | **1.070×** |
| 8192 | 35.668 / 28.825 | **1.237×** | 62.083 / 61.572 | **1.008×** |
| 16384 | 81.646 / 70.237 | **1.162×** | 158.096 / 155.615 | **1.016×** |
| 32768 | 191.186 / 174.994 | **1.093×** | 414.782 / 425.487 | 0.975× |
| 65536 | 472.603 / 433.192 | **1.091×** | 1 255.942 / 1 236.077 | **1.016×** |
## 4. API Out-of-Place vs. Native In-Place Kernel & Per-Call Tail Latency

To separate uniform out-of-place API comparisons from native in-place kernel throughput and measure real-time audio tail latency, `compare_rs` supports `--mode <out-of-place|native|both>` and `--latency-samples <K>` (summarized by `scripts/summarize_latency.py`).

### 4.1 `cortex-a78-neon-128bit` — ARM Cortex-A78 (`N = 64..4096`, 31 rounds, 2 000 per-call latency samples)

- Raw CSV: [`hosts/cortex-a78-neon-128bit/latency_and_native_mode.csv`](./hosts/cortex-a78-neon-128bit/latency_and_native_mode.csv)
- Full Summary: [`hosts/cortex-a78-neon-128bit/latency_and_native_mode.md`](./hosts/cortex-a78-neon-128bit/latency_and_native_mode.md)
- **Copy-Overhead Isolation (`N = 64..4096` geomean)**:
  - `realfft` (`RFFT f32` / `f64`): removing `copy_from_slice` saves `6.3%` / `8.3%`; `TimeLessFFT` remains **1.900×** (`f32`) and **1.470×** (`f64`) faster than native in-place `realfft`.
  - `PhastFT` (`CFFT f32` / `f64`): removing SoA input copy saves `8.4%` / `9.3%`; `TimeLessFFT` remains **1.370×** (`f32`) and **1.414×** (`f64`) faster than native in-place `PhastFT`.
  - `RustFFT` (`CFFT f32` / `f64`): `process_outofplace_with_scratch` is `6.3%`–`7.2%` faster than `process_with_scratch` on Cortex-A78; `TimeLessFFT` is **1.320×** / **1.146×** vs. out-of-place and **1.411×** / **1.237×** vs. in-place native.
- **Real-Time Per-Call Tail Latency (`TimeLessFFT` `RFFT f32`, 2 000 calls, Android `cntvct_el0` ~77 ns tick)**:
  - `N = 512`: `p50 = 2 461 ns`, `p99 = 2 462 ns` (`p99/p50 = 1.00×`).
  - `N = 1024`: `p50 = 5 461 ns`, `p99 = 5 539 ns` (`p99/p50 = 1.01×`).
  - `N = 4096`: `p50 = 35 077 ns`, `p99 = 36 396.5 ns` (`p99/p50 = 1.04×`).
