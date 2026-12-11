### Architecture: `cortex-a78-neon-128bit` (ARM Cortex-A78 (Dimensity 7030, cpu7 pinned))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.99 GFLOPS | **0.961×** | **0.960×** | **1.325×** | **1.286×** |
| `CFFT f64` | 11.13 GFLOPS | **0.959×** | **0.912×** | **1.342×** | **1.420×** |
| `RFFT f32` | 19.55 GFLOPS | **1.062×** | **0.998×** | **2.043×** | **1.643×** |
| `RFFT f64` | 11.60 GFLOPS | **1.081×** | **0.874×** | **1.690×** | **1.608×** |

