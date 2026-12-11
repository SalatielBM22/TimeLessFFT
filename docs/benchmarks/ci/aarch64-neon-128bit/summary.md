### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.94 GFLOPS | **0.900×** | **0.932×** | **1.414×** | **1.368×** |
| `CFFT f64` | 15.20 GFLOPS | **1.051×** | **1.011×** | **1.534×** | **1.606×** |
| `RFFT f32` | 27.34 GFLOPS | **1.176×** | **0.946×** | **2.131×** | **1.734×** |
| `RFFT f64` | 15.92 GFLOPS | **1.240×** | **0.904×** | **1.856×** | **1.785×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `1.003×`, range `[0.971×, 1.040×]` (max drift `±4.0%`). All numerical SNR gates: **PASS**.
