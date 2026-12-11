### Architecture: `aarch64-neon-128bit` (Neoverse-V3)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.96 GFLOPS | **0.922×** | **0.995×** | **1.431×** | **1.347×** |
| `CFFT f64` | 14.71 GFLOPS | **1.066×** | **1.063×** | **1.539×** | **1.577×** |
| `RFFT f32` | 26.37 GFLOPS | **1.184×** | **0.923×** | **2.117×** | **1.641×** |
| `RFFT f64` | 14.87 GFLOPS | **1.238×** | **0.912×** | **1.807×** | **1.688×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.000×`, range `[0.994×, 1.007×]` (max drift `±0.7%`). All numerical SNR gates: **PASS**.
