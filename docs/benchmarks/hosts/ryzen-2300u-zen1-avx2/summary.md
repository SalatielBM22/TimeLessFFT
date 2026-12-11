### Architecture: `ryzen-2300u-zen1-avx2` (AMD Ryzen 3 PRO 2300U Zen 1 (core 2 pinned, AVX2+FMA))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.27 GFLOPS | **0.835×** | **0.872×** | **1.126×** | **1.399×** |
| `CFFT f64` | 12.40 GFLOPS | **0.890×** | **0.984×** | **1.138×** | **1.496×** |
| `RFFT f32` | 25.61 GFLOPS | **0.910×** | **0.853×** | **1.521×** | **1.675×** |
| `RFFT f64` | 14.75 GFLOPS | **0.989×** | **0.911×** | **1.339×** | **1.727×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `1.004×`, range `[0.925×, 1.177×]` (max drift `±17.7%`). All numerical SNR gates: **PASS**.
