# Comparative Benchmarks

All CI and physical host benchmarks in this directory follow **one unified specification**:

- **Harness (v2 single-process FFI)**: `benches/compare_cpp/cpp_bench_ffi.cpp` (C++ [`ZL-Audio/zldsp_fft`](https://github.com/ZL-Audio/zldsp_fft) + Google Highway, C [`PFFFT`](https://github.com/marton78/pffft) ordered `f32`/`f64`) statically linked into `benches/compare_rs/` (`TimeLessFFT`, `TimeLessFFT` A/A control, [`RustFFT 6.4.1`](https://docs.rs/rustfft/latest/rustfft/) `process_immutable_with_scratch`, [`realfft 3.5.1`](https://docs.rs/realfft/latest/realfft/), [`PhastFT 0.4.1`](https://docs.rs/phastft/latest/phastft/) single-threaded) inside one process with shared thermal/DVFS state and `manifest.json` provenance.
- **Contract**: Ordered out-of-place `CFFT` & `RFFT` (`f32` and `f64`), `N = 64..65536` (`2^6..2^16`), single-threaded, 31 Fisher-Yates randomized interleaved rounds per library with A/A noise-floor band (`timeless_fft_aa / timeless_fft`), BCa 95% bootstrap CI (`B = 2000`), and pre-timing numerical SNR gate (`>= 115 dB` `f32`, `>= 290 dB` `f64`), reporting `median_s`, `iqr_s`, `ci95_low_s`/`ci95_high_s`, and effective throughput `GFLOPS = c * N * log2(N) / (t * 1e9)` (`c = 5.0` for CFFT, `c = 2.5` for RFFT).
- **Rendering**: `scripts/plot_ci_benchmarks.py` (300 DPI, Okabe-Ito colorblind-safe palette, BCa 95% CI envelopes, A/A noise-floor band, standardized v2 footer, geometric-mean speedup ratios).

## 1. Multi-ISA Comparative CI (`docs/benchmarks/ci/`)

<!-- BENCH_SYNC:START -->
Generated automatically by [`.github/workflows/bench.yml`](../../.github/workflows/bench.yml) (CI run `48814603951`).

### 1.1 `aarch64-neon-128bit` — Neoverse-V3

- Raw CSV: [`ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv`](./ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv)
- Summary: [`ci/aarch64-neon-128bit/summary.md`](./ci/aarch64-neon-128bit/summary.md)
- Manifest: [`ci/aarch64-neon-128bit/manifest.json`](./ci/aarch64-neon-128bit/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.96 GFLOPS | **0.922×** | **0.995×** | **1.431×** | **1.347×** |
| `CFFT f64` | 14.71 GFLOPS | **1.066×** | **1.063×** | **1.539×** | **1.577×** |
| `RFFT f32` | 26.37 GFLOPS | **1.184×** | **0.923×** | **2.117×** | **1.641×** |
| `RFFT f64` | 14.87 GFLOPS | **1.238×** | **0.912×** | **1.807×** | **1.688×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.000×`, range `[0.994×, 1.007×]` (max drift `±0.7%`). All numerical SNR gates: **PASS**.

![Throughput — aarch64-neon-128bit](./ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

![Speedup — aarch64-neon-128bit](./ci/aarch64-neon-128bit/speedup_aarch64-neon-128bit.png)

### 1.2 `x86_64-avx2-fma-256bit` — AMD EPYC 9V74 80-Core Processor (`x86-64-v3`)

- Raw CSV: [`ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv`](./ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv)
- Summary: [`ci/x86_64-avx2-fma-256bit/summary.md`](./ci/x86_64-avx2-fma-256bit/summary.md)
- Manifest: [`ci/x86_64-avx2-fma-256bit/manifest.json`](./ci/x86_64-avx2-fma-256bit/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 52.34 GFLOPS | **1.045×** | **1.138×** | **1.049×** | **1.462×** |
| `CFFT f64` | 34.95 GFLOPS | **1.225×** | **0.938×** | **1.347×** | **1.562×** |
| `RFFT f32` | 56.24 GFLOPS | **1.110×** | **1.054×** | **1.598×** | **1.644×** |
| `RFFT f64` | 33.99 GFLOPS | **1.270×** | **0.791×** | **1.458×** | **1.679×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.987×`, range `[0.793×, 1.143×]` (max drift `±20.7%`). All numerical SNR gates: **PASS**.

![Throughput — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

![Speedup — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/speedup_x86_64-avx2-fma-256bit.png)

### 1.3 `x86_64-sse42` — AMD EPYC 9V74 80-Core Processor (`+sse4.2` Binary + Runtime AVX2 Dispatch)

- Raw CSV: [`ci/x86_64-sse42/bench_x86_64-sse42.csv`](./ci/x86_64-sse42/bench_x86_64-sse42.csv)
- Summary: [`ci/x86_64-sse42/summary.md`](./ci/x86_64-sse42/summary.md)
- Manifest: [`ci/x86_64-sse42/manifest.json`](./ci/x86_64-sse42/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 54.41 GFLOPS | **1.058×** | **1.146×** | **1.088×** | **1.448×** |
| `CFFT f64` | 33.79 GFLOPS | **1.217×** | **0.923×** | **1.379×** | **1.596×** |
| `RFFT f32` | 56.03 GFLOPS | **1.099×** | **1.021×** | **1.588×** | **1.700×** |
| `RFFT f64` | 33.28 GFLOPS | **1.273×** | **0.806×** | **1.436×** | **1.695×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.983×`, range `[0.780×, 1.136×]` (max drift `±22.0%`). All numerical SNR gates: **PASS**.

![Throughput — x86_64-sse42](./ci/x86_64-sse42/throughput_x86_64-sse42.png)

![Speedup — x86_64-sse42](./ci/x86_64-sse42/speedup_x86_64-sse42.png)
<!-- BENCH_SYNC:END -->

## 2. Physical Host Benchmarks (`docs/benchmarks/hosts/`)

Measured directly on physical hardware using the **exact same v2 single-process FFI CI harness** (`benches/compare_cpp/cpp_bench_ffi.cpp` + `benches/compare_rs/` + `scripts/plot_ci_benchmarks.py`) with single-core CPU pinning (`taskset`) and warm-up before `N = 64`.

### 2.1 `cortex-a78-neon-128bit` — ARM Cortex-A78 (MediaTek Dimensity 7030, `cpu7` pinned)

- Raw CSV: [`hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv`](./hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv)
- Summary: [`hosts/cortex-a78-neon-128bit/summary.md`](./hosts/cortex-a78-neon-128bit/summary.md)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.95 GFLOPS | **0.935×** | **0.889×** | **1.354×** | **1.321×** |
| `CFFT f64` | 11.08 GFLOPS | **1.024×** | **0.909×** | **1.368×** | **1.441×** |
| `RFFT f32` | 19.72 GFLOPS | **1.084×** | **0.936×** | **2.022×** | **1.615×** |
| `RFFT f64` | 10.71 GFLOPS | **1.096×** | **0.835×** | **1.659×** | **1.577×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.001×`, range `[0.921×, 1.061×]` (max drift `±7.9%`). All numerical SNR gates: **PASS**.

![Throughput — cortex-a78-neon-128bit](./hosts/cortex-a78-neon-128bit/throughput_cortex-a78-neon-128bit.png)

![Speedup — cortex-a78-neon-128bit](./hosts/cortex-a78-neon-128bit/speedup_cortex-a78-neon-128bit.png)

### 2.2 `ryzen-2300u-zen1-avx2` — AMD Ryzen 3 PRO 2300U Zen 1 (core 2 pinned, `x86-64-v3`)

- Raw CSV: [`hosts/ryzen-2300u-zen1-avx2/bench_ryzen-2300u-zen1-avx2.csv`](./hosts/ryzen-2300u-zen1-avx2/bench_ryzen-2300u-zen1-avx2.csv)
- Summary: [`hosts/ryzen-2300u-zen1-avx2/summary.md`](./hosts/ryzen-2300u-zen1-avx2/summary.md)
- **Microarchitectural & DVFS Note**: AMD Zen 1 executes 256-bit AVX2 via double-pumped 128-bit execution units (unlike native 256-bit Zen 3/4/5 in CI), and the mobile 15 W U-series processor can exhibit thermal/DVFS drift across rounds (captured in `iqr_s`, BCa 95% CI, and the A/A noise-floor band).

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.88 GFLOPS | **0.831×** | **0.873×** | **1.122×** | **1.374×** |
| `CFFT f64` | 11.87 GFLOPS | **0.911×** | **0.986×** | **1.120×** | **1.490×** |
| `RFFT f32` | 22.82 GFLOPS | **0.941×** | **0.882×** | **1.607×** | **1.722×** |
| `RFFT f64` | 15.38 GFLOPS | **1.065×** | **0.986×** | **1.441×** | **1.845×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.003×`, range `[0.857×, 1.194×]` (max drift `±19.4%`). All numerical SNR gates: **PASS**.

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
