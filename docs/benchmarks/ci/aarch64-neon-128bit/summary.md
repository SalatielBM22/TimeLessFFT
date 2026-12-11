### Architecture: `aarch64-neon-128bit` (Neoverse-V3)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.88 GFLOPS | **0.922×** | **0.994×** | **1.425×** | **1.340×** |
| `CFFT f64` | 14.72 GFLOPS | **1.072×** | **1.065×** | **1.537×** | **1.576×** |
| `RFFT f32` | 26.34 GFLOPS | **1.186×** | **0.925×** | **2.115×** | **1.636×** |
| `RFFT f64` | 14.49 GFLOPS | **1.230×** | **0.907×** | **1.792×** | **1.678×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.000×`, range `[0.989×, 1.028×]` (max drift `±2.8%`). All numerical SNR gates: **PASS**.
