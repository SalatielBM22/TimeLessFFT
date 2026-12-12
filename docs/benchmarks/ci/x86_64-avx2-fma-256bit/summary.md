### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 9V45 96-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 73.45 GFLOPS | **1.089×** | **1.174×** | **0.852×** | **1.421×** |
| `CFFT f64` | 50.62 GFLOPS | **1.228×** | **0.869×** | **0.954×** | **1.392×** |
| `RFFT f32` | 99.97 GFLOPS | **1.233×** | **1.133×** | **1.718×** | **1.729×** |
| `RFFT f64` | 62.51 GFLOPS | **1.593×** | **0.933×** | **1.655×** | **1.959×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.995×`, range `[0.792×, 1.193×]` (max drift `±20.8%`). All numerical SNR gates: **PASS**.
