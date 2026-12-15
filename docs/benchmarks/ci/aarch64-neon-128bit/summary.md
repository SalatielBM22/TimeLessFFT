### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.95 GFLOPS | **0.925×** | **0.956×** | **1.450×** | **1.388×** |
| `CFFT f64` | 15.21 GFLOPS | **1.037×** | **0.991×** | **1.508×** | **1.557×** |
| `RFFT f32` | 27.38 GFLOPS | **1.166×** | **0.926×** | **2.106×** | **1.709×** |
| `RFFT f64` | 14.82 GFLOPS | **1.232×** | **0.895×** | **1.834×** | **1.756×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.998×`, range `[0.936×, 1.034×]` (max drift `±6.4%`). All numerical SNR gates: **PASS**.
