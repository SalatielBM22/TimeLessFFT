### Architecture: `ryzen-2300u-zen1-avx2` (AMD Ryzen 3 PRO 2300U Zen 1 (core 2 pinned, AVX2+FMA))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 26.77 GFLOPS | **0.858×** | **0.901×** | **1.115×** | **1.391×** |
| `CFFT f64` | 14.11 GFLOPS | **0.923×** | **1.014×** | **1.137×** | **1.481×** |
| `RFFT f32` | 28.24 GFLOPS | **1.072×** | **1.003×** | **1.645×** | **1.823×** |
| `RFFT f64` | 16.46 GFLOPS | **1.223×** | **1.138×** | **1.466×** | **1.898×** |

