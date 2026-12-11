### Architecture: `x86_64-sse42` (Intel(R) Xeon(R) 6975P-C)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 43.29 GFLOPS | **0.898×** | **0.950×** | **0.756×** | **1.407×** |
| `CFFT f64` | 31.67 GFLOPS | **0.988×** | **0.681×** | **0.796×** | **1.207×** |
| `RFFT f32` | 61.89 GFLOPS | **1.123×** | **1.068×** | **1.433×** | **1.801×** |
| `RFFT f64` | 37.41 GFLOPS | **1.372×** | **0.790×** | **1.307×** | **1.680×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.011×`, range `[0.735×, 1.354×]` (max drift `±35.4%`). All numerical SNR gates: **PASS**.
