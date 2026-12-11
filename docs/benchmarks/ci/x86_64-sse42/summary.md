### Architecture: `x86_64-sse42` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 55.51 GFLOPS | **1.040×** | **1.140×** | **1.037×** | **1.448×** |
| `CFFT f64` | 35.61 GFLOPS | **1.218×** | **0.930×** | **1.235×** | **1.628×** |
| `RFFT f32` | 56.05 GFLOPS | **1.040×** | **0.946×** | **1.511×** | **1.603×** |
| `RFFT f64` | 45.08 GFLOPS | **1.247×** | **0.775×** | **1.436×** | **1.694×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `0.993×`, range `[0.672×, 1.420×]` (max drift `±42.0%`). All numerical SNR gates: **PASS**.
