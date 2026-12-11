### Architecture: `cortex-a78-neon-128bit` (ARM Cortex-A78 (MediaTek Dimensity 7030, cpu7 pinned))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.95 GFLOPS | **0.935×** | **0.889×** | **1.354×** | **1.321×** |
| `CFFT f64` | 11.08 GFLOPS | **1.024×** | **0.909×** | **1.368×** | **1.441×** |
| `RFFT f32` | 19.72 GFLOPS | **1.084×** | **0.936×** | **2.022×** | **1.615×** |
| `RFFT f64` | 10.71 GFLOPS | **1.096×** | **0.835×** | **1.659×** | **1.577×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.001×`, range `[0.921×, 1.061×]` (max drift `±7.9%`). All numerical SNR gates: **PASS**.
