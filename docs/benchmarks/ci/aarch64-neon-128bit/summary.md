### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.91 GFLOPS | **0.903×** | **0.932×** | **1.418×** | **1.378×** |
| `CFFT f64` | 15.20 GFLOPS | **1.041×** | **1.000×** | **1.520×** | **1.596×** |
| `RFFT f32` | 27.20 GFLOPS | **1.138×** | **0.905×** | **2.060×** | **1.671×** |
| `RFFT f64` | 14.71 GFLOPS | **1.177×** | **0.860×** | **1.764×** | **1.710×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.004×`, range `[0.980×, 1.111×]` (max drift `±11.1%`). All numerical SNR gates: **PASS**.
