### Architecture: `ryzen-2300u-zen1-avx2` (AMD Ryzen 3 PRO 2300U (Zen 1, core 2))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 25.92 GFLOPS | **0.809×** | **0.845×** | **1.099×** | **1.364×** |
| `CFFT f64` | 13.48 GFLOPS | **0.839×** | **0.925×** | **1.072×** | **1.405×** |
| `RFFT f32` | 27.58 GFLOPS | **0.895×** | **0.846×** | **1.509×** | **1.671×** |
| `RFFT f64` | 15.86 GFLOPS | **1.011×** | **0.932×** | **1.386×** | **1.767×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `0.998×`, range `[0.853×, 1.033×]` (max drift `±14.7%`). All numerical SNR gates: **PASS**.
