### Architecture: `x86_64-avx2-fma-256bit` (Intel(R) Xeon(R) 6973P-C)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 45.91 GFLOPS | **0.910×** | **0.955×** | **0.766×** | **1.386×** |
| `CFFT f64` | 33.30 GFLOPS | **0.961×** | **0.680×** | **0.787×** | **1.183×** |
| `RFFT f32` | 65.38 GFLOPS | **1.099×** | **1.042×** | **1.425×** | **1.777×** |
| `RFFT f64` | 38.53 GFLOPS | **1.358×** | **0.797×** | **1.288×** | **1.698×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.011×`, range `[0.774×, 1.362×]` (max drift `±36.2%`). All numerical SNR gates: **PASS**.
