### Architecture: `x86_64-avx2-fma-256bit` (Intel(R) Xeon(R) 6973P-C)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 49.52 GFLOPS | **0.902×** | **0.944×** | **0.769×** | **1.382×** |
| `CFFT f64` | 30.21 GFLOPS | **0.994×** | **0.695×** | **0.797×** | **1.229×** |
| `RFFT f32` | 68.35 GFLOPS | **1.059×** | **0.996×** | **1.350×** | **1.717×** |
| `RFFT f64` | 40.19 GFLOPS | **1.446×** | **0.850×** | **1.367×** | **1.789×** |

> **A/A Noise-Floor Band** (`timeless_fft_aa` / `timeless_fft`, 31 Fisher-Yates randomized interleaved rounds, median + BCa 95% CI): geomean `1.015×`, range `[0.712×, 1.319×]` (max drift `±31.9%`). All numerical SNR gates: **PASS**.
