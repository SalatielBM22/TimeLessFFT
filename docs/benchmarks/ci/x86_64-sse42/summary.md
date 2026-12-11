### Architecture: `x86_64-sse42` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 54.41 GFLOPS | **1.058×** | **1.146×** | **1.088×** | **1.448×** |
| `CFFT f64` | 33.79 GFLOPS | **1.217×** | **0.923×** | **1.379×** | **1.596×** |
| `RFFT f32` | 56.03 GFLOPS | **1.099×** | **1.021×** | **1.588×** | **1.700×** |
| `RFFT f64` | 33.28 GFLOPS | **1.273×** | **0.806×** | **1.436×** | **1.695×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.983×`, range `[0.780×, 1.136×]` (max drift `±22.0%`). All numerical SNR gates: **PASS**.
