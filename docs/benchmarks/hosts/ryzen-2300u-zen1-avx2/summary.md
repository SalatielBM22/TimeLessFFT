### Architecture: `ryzen-2300u-zen1-avx2` (AMD Ryzen 3 PRO 2300U Zen 1, core 2)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.88 GFLOPS | **0.831×** | **0.873×** | **1.122×** | **1.374×** |
| `CFFT f64` | 11.87 GFLOPS | **0.911×** | **0.986×** | **1.120×** | **1.490×** |
| `RFFT f32` | 22.82 GFLOPS | **0.941×** | **0.882×** | **1.607×** | **1.722×** |
| `RFFT f64` | 15.38 GFLOPS | **1.065×** | **0.986×** | **1.441×** | **1.845×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.003×`, range `[0.857×, 1.194×]` (max drift `±19.4%`). All numerical SNR gates: **PASS**.
