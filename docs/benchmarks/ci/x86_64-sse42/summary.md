### Architecture: `x86_64-sse42` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 42.89 GFLOPS | **1.064×** | **1.156×** | **1.088×** | **1.523×** |
| `CFFT f64` | 23.12 GFLOPS | **1.080×** | **0.838×** | **1.073×** | **1.478×** |
| `RFFT f32` | 50.95 GFLOPS | **1.050×** | **0.957×** | **1.546×** | **1.600×** |
| `RFFT f64` | 28.15 GFLOPS | **1.325×** | **0.836×** | **1.551×** | **1.844×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.022×`, range `[0.695×, 1.445×]` (max drift `±44.5%`). All numerical SNR gates: **PASS**.
