### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 7763 64-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 47.51 GFLOPS | **1.112×** | **1.194×** | **1.063×** | **1.532×** |
| `CFFT f64` | 26.15 GFLOPS | **1.160×** | **0.917×** | **1.125×** | **1.611×** |
| `RFFT f32` | 42.15 GFLOPS | **1.051×** | **0.940×** | **1.391×** | **1.597×** |
| `RFFT f64` | 28.98 GFLOPS | **1.142×** | **0.709×** | **1.200×** | **1.607×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `1.002×`, range `[0.770×, 1.309×]` (max drift `±30.9%`). All numerical SNR gates: **PASS**.
