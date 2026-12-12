### Architecture: `x86_64-sse42` (AMD EPYC 7763 64-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.44 GFLOPS | **0.943×** | **1.024×** | **0.958×** | **1.321×** |
| `CFFT f64` | 24.52 GFLOPS | **0.997×** | **0.788×** | **1.014×** | **1.463×** |
| `RFFT f32` | 49.53 GFLOPS | **1.093×** | **0.985×** | **1.564×** | **1.714×** |
| `RFFT f64` | 27.67 GFLOPS | **1.158×** | **0.726×** | **1.261×** | **1.725×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.987×`, range `[0.737×, 1.256×]` (max drift `±26.3%`). All numerical SNR gates: **PASS**.
