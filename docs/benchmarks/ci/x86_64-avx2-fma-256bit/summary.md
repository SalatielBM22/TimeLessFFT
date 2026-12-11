### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 52.34 GFLOPS | **1.045×** | **1.138×** | **1.049×** | **1.462×** |
| `CFFT f64` | 34.95 GFLOPS | **1.225×** | **0.938×** | **1.347×** | **1.562×** |
| `RFFT f32` | 56.24 GFLOPS | **1.110×** | **1.054×** | **1.598×** | **1.644×** |
| `RFFT f64` | 33.99 GFLOPS | **1.270×** | **0.791×** | **1.458×** | **1.679×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.987×`, range `[0.793×, 1.143×]` (max drift `±20.7%`). All numerical SNR gates: **PASS**.
