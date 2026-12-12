# Comparative Benchmarks

All CI and physical host benchmarks in this directory follow **one unified specification**:

- **Harness (v2 single-process FFI)**: `benches/compare_cpp/cpp_bench_ffi.cpp` (C++ [`ZL-Audio/zldsp_fft`](https://github.com/ZL-Audio/zldsp_fft) + Google Highway, C [`PFFFT`](https://github.com/marton78/pffft) ordered `f32`/`f64`) statically linked into `benches/compare_rs/` (`TimeLessFFT`, `TimeLessFFT` A/A control, [`RustFFT 6.4.1`](https://docs.rs/rustfft/latest/rustfft/) `process_immutable_with_scratch`, [`realfft 3.5.1`](https://docs.rs/realfft/latest/realfft/), [`PhastFT 0.4.1`](https://docs.rs/phastft/latest/phastft/) single-threaded) inside one process with shared thermal/DVFS state and `manifest.json` provenance.
- **Contract**: Ordered out-of-place `CFFT` & `RFFT` (`f32` and `f64`), `N = 64..65536` (`2^6..2^16`), single-threaded, 31 Fisher-Yates randomized interleaved rounds per library with A/A noise-floor band (`timeless_fft_aa / timeless_fft`), BCa 95% bootstrap CI (`B = 2000`), and pre-timing numerical SNR gate (`>= 115 dB` `f32`, `>= 290 dB` `f64`), reporting `median_s`, `iqr_s`, `ci95_low_s`/`ci95_high_s`, and effective throughput `GFLOPS = c * N * log2(N) / (t * 1e9)` (`c = 5.0` for CFFT, `c = 2.5` for RFFT).
- **Rendering**: `scripts/plot_ci_benchmarks.py` (300 DPI, Okabe-Ito colorblind-safe palette, BCa 95% CI envelopes, A/A noise-floor band, standardized v2 footer, geometric-mean speedup ratios).

## 1. Multi-ISA Comparative CI (`docs/benchmarks/ci/`)

<!-- BENCH_SYNC:START -->
Generated automatically by [`.github/workflows/bench.yml`](../../.github/workflows/bench.yml) (CI run `48926885043`).

### 1.1 `aarch64-neon-128bit` — Neoverse-N2

- Raw CSV: [`ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv`](./ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv)
- Summary: [`ci/aarch64-neon-128bit/summary.md`](./ci/aarch64-neon-128bit/summary.md)
- Manifest: [`ci/aarch64-neon-128bit/manifest.json`](./ci/aarch64-neon-128bit/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.91 GFLOPS | **0.903×** | **0.932×** | **1.418×** | **1.378×** |
| `CFFT f64` | 15.20 GFLOPS | **1.041×** | **1.000×** | **1.520×** | **1.596×** |
| `RFFT f32` | 27.20 GFLOPS | **1.138×** | **0.905×** | **2.060×** | **1.671×** |
| `RFFT f64` | 14.71 GFLOPS | **1.177×** | **0.860×** | **1.764×** | **1.710×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.004×`, range `[0.980×, 1.111×]` (max drift `±11.1%`). All numerical SNR gates: **PASS**.

![Throughput — aarch64-neon-128bit](./ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

![Speedup — aarch64-neon-128bit](./ci/aarch64-neon-128bit/speedup_aarch64-neon-128bit.png)

### 1.2 `x86_64-avx2-fma-256bit` — AMD EPYC 9V45 96-Core Processor (`x86-64-v3`)

- Raw CSV: [`ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv`](./ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv)
- Summary: [`ci/x86_64-avx2-fma-256bit/summary.md`](./ci/x86_64-avx2-fma-256bit/summary.md)
- Manifest: [`ci/x86_64-avx2-fma-256bit/manifest.json`](./ci/x86_64-avx2-fma-256bit/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 73.45 GFLOPS | **1.089×** | **1.174×** | **0.852×** | **1.421×** |
| `CFFT f64` | 50.62 GFLOPS | **1.228×** | **0.869×** | **0.954×** | **1.392×** |
| `RFFT f32` | 99.97 GFLOPS | **1.233×** | **1.133×** | **1.718×** | **1.729×** |
| `RFFT f64` | 62.51 GFLOPS | **1.593×** | **0.933×** | **1.655×** | **1.959×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.995×`, range `[0.792×, 1.193×]` (max drift `±20.8%`). All numerical SNR gates: **PASS**.

![Throughput — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

![Speedup — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/speedup_x86_64-avx2-fma-256bit.png)

### 1.3 `x86_64-sse42` — AMD EPYC 7763 64-Core Processor (`+sse4.2` Binary + Runtime AVX2 Dispatch)

- Raw CSV: [`ci/x86_64-sse42/bench_x86_64-sse42.csv`](./ci/x86_64-sse42/bench_x86_64-sse42.csv)
- Summary: [`ci/x86_64-sse42/summary.md`](./ci/x86_64-sse42/summary.md)
- Manifest: [`ci/x86_64-sse42/manifest.json`](./ci/x86_64-sse42/manifest.json)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.44 GFLOPS | **0.943×** | **1.024×** | **0.958×** | **1.321×** |
| `CFFT f64` | 24.52 GFLOPS | **0.997×** | **0.788×** | **1.014×** | **1.463×** |
| `RFFT f32` | 49.53 GFLOPS | **1.093×** | **0.985×** | **1.564×** | **1.714×** |
| `RFFT f64` | 27.67 GFLOPS | **1.158×** | **0.726×** | **1.261×** | **1.725×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.987×`, range `[0.737×, 1.256×]` (max drift `±26.3%`). All numerical SNR gates: **PASS**.

![Throughput — x86_64-sse42](./ci/x86_64-sse42/throughput_x86_64-sse42.png)

![Speedup — x86_64-sse42](./ci/x86_64-sse42/speedup_x86_64-sse42.png)
<!-- BENCH_SYNC:END -->

## 2. Physical Host Benchmarks (`docs/benchmarks/hosts/`)

Measured directly on physical hardware using the **exact same v2 single-process FFI CI harness** (`benches/compare_cpp/cpp_bench_ffi.cpp` + `benches/compare_rs/` + `scripts/plot_ci_benchmarks.py`) with single-core CPU pinning (`taskset`) and warm-up before `N = 64`.

### 2.1 `cortex-a78-neon-128bit` — ARM Cortex-A78 (MediaTek Dimensity 7030, `cpu7` pinned)

- Raw CSV: [`hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv`](./hosts/cortex-a78-neon-128bit/bench_cortex-a78-neon-128bit.csv)
- Summary: [`hosts/cortex-a78-neon-128bit/summary.md`](./hosts/cortex-a78-neon-128bit/summary.md), [`latency_and_native_mode.md`](./hosts/cortex-a78-neon-128bit/latency_and_native_mode.md)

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
- Summary: [`hosts/ryzen-2300u-zen1-avx2/summary.md`](./hosts/ryzen-2300u-zen1-avx2/summary.md), [`latency_and_native_mode.md`](./hosts/ryzen-2300u-zen1-avx2/latency_and_native_mode.md), [`manifest.json`](./hosts/ryzen-2300u-zen1-avx2/manifest.json)
- **Microarchitectural & DVFS Note**: AMD Zen 1 executes 256-bit AVX2 via double-pumped 128-bit execution units (unlike native 256-bit Zen 3/4/5 in CI), and the mobile 15 W U-series processor can exhibit thermal/DVFS drift across rounds (captured in `iqr_s`, BCa 95% CI, and the A/A noise-floor band).

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 25.92 GFLOPS | **0.809×** | **0.845×** | **1.099×** | **1.364×** |
| `CFFT f64` | 13.48 GFLOPS | **0.839×** | **0.925×** | **1.072×** | **1.405×** |
| `RFFT f32` | 27.58 GFLOPS | **0.895×** | **0.846×** | **1.509×** | **1.671×** |
| `RFFT f64` | 15.86 GFLOPS | **1.011×** | **0.932×** | **1.386×** | **1.767×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.998×`, range `[0.853×, 1.033×]` (max drift `±14.7%`). All numerical SNR gates: **PASS**.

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

### 4.2 `ryzen-2300u-zen1-avx2` — AMD Ryzen 3 PRO 2300U Zen 1 (`N = 64..65536`, 31 rounds, 10 000 per-call latency samples)

- Raw CSV: [`hosts/ryzen-2300u-zen1-avx2/latency_and_native_mode.csv`](./hosts/ryzen-2300u-zen1-avx2/latency_and_native_mode.csv)
- Full Summary: [`hosts/ryzen-2300u-zen1-avx2/latency_and_native_mode.md`](./hosts/ryzen-2300u-zen1-avx2/latency_and_native_mode.md)
- Provenance Manifest: [`hosts/ryzen-2300u-zen1-avx2/manifest.json`](./hosts/ryzen-2300u-zen1-avx2/manifest.json) *(recorded on WSL2 with `taskset -c 2`; `frequency_lock: false`, Windows power plan / DVFS active)*
- **Copy-Overhead Isolation (`N = 64..65536` geomean)**:
  - `realfft` (`RFFT f32` / `f64`): copy overhead `+8.3%` / `+5.5%`; `TimeLessFFT` achieves **1.518×** / **1.345×** vs. out-of-place and **1.409×** / **1.252×** vs. native in-place `realfft`.
  - `PhastFT` (`CFFT f32` / `f64`): copy overhead `+4.7%` / `+6.4%`; `TimeLessFFT` achieves **1.360×** / **1.415×** vs. out-of-place and **1.275×** / **1.318×** vs. native in-place `PhastFT`.
  - `RustFFT` (`CFFT f32` / `f64`): copy overhead `+9.9%` / `+7.8%`; `TimeLessFFT` achieves **1.103×** / **1.062×** vs. out-of-place and **0.985×** / **0.976×** vs. native in-place `RustFFT`.
- **Real-Time Per-Call Tail Latency (`TimeLessFFT` Out-of-Place Ordered, 10 000 calls)**:
  - `CFFT f32`: `N = 64` `100.0 / 111.0 ns` (`1.11×`), `N = 256` `501.0 / 512.0 ns` (`1.02×`), `N = 1024` `2 466.0 / 2 657.2 ns` (`1.08×`), `N = 4096` `11 432.0 / 31 824.7 ns` (`2.78×`).
  - `RFFT f32`: `N = 64` `90.0 / 91.0 ns` (`1.01×`), `N = 512` `521.0 / 522.0 ns` (`1.00×`), `N = 1024` `1 016.0 / 1 027.0 ns` (`1.01×`), `N = 4096` `5 331.0 / 6 562.1 ns` (`1.23×`).
  - `RFFT f64`: `N = 1024` `1 648.0 / 2 033.0 ns` (`1.23×`), `N = 4096` `9 024.0 / 22 759.4 ns` (`2.52×`).

## 5. Adaptive Planner (`PlanMode::Deterministic` vs. `PlanMode::Measure` + `Wisdom`)

Measured on AMD Ryzen 3 PRO 2300U Zen 1 (`x86_64:amd-zen1:l1=32k:l2=512k`, `RUSTFLAGS="-C target-cpu=x86-64-v3"`, `taskset -c 2`, 31 Fisher-Yates randomized interleaved rounds + A/A control):

| Domain / Type | `N` | `Deterministic` Schedule | `Measure` Schedule | `Det` (GF/s) | `Mea` (GF/s) | Ratio `M/D` | A/A Band |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 64 | `order6-interleaved` | `order6-interleaved` | 18.56 | 18.63 | 1.004× | `0.00%` |
| `CFFT f32` | 16384 | `stockham256-pad` | `stockham256-pad` | 20.50 | 20.56 | 1.003× | `0.36%` |
| `CFFT f32` | 32768 | `bailey256-b1` | `stockham256-pad` | 17.83 | 21.39 | **1.200×** | `0.69%` |
| `CFFT f32` | 65536 | `bailey256-b1` | `bailey256-b2` | 17.54 | 18.01 | 1.027× | `2.44%` |
| `CFFT f64` | 4096 | `stockham256-pad` | `stockham256-pad` | 10.46 | 10.63 | 1.016× | `2.25%` |
| `RFFT f64` | 16384 | `cfft-backed` | `native-rfft` | 9.57 | 12.19 | **1.273×** | `0.89%` |
| `RFFT f64` | 32768 | `cfft-backed` | `native-rfft` | 8.94 | 11.35 | **1.270×** | `0.34%` |
| `RFFT f64` | 65536 | `cfft-backed` | `native-rfft` | 8.55 | 11.65 | **1.362×** | `1.63%` |

Outside the A/A noise floor, `PlanMode::Measure` + `Wisdom` delivers **`+20.0%`** on `CFFT f32 N = 32768` and **`+27.0%..+36.2%`** on `RFFT f64 N = 16384..65536` on Zen 1 while keeping `PlanMode::Deterministic` zero-overhead by default.
