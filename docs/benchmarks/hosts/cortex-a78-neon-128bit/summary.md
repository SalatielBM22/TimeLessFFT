### Architecture: `cortex-a78-neon-128bit` (ARM Cortex-A78 (MediaTek Dimensity 7030))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.83 GFLOPS | **0.914×** | **0.877×** | **1.354×** | **1.305×** |
| `CFFT f64` | 11.03 GFLOPS | **1.006×** | **0.908×** | **1.357×** | **1.425×** |
| `RFFT f32` | 19.79 GFLOPS | **1.083×** | **0.938×** | **2.036×** | **1.634×** |
| `RFFT f64` | 11.25 GFLOPS | **1.086×** | **0.836×** | **1.655×** | **1.575×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 randomized interleaved rounds, median + BCa 95% CI): geomean `0.996×`, range `[0.891×, 1.055×]` (max drift `±10.9%`). All numerical SNR gates: **PASS**.
