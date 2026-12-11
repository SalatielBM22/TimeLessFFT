### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 9V45 96-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 83.97 GFLOPS | **1.200×** | **1.285×** | **0.941×** | **1.551×** |
| `CFFT f64` | 53.07 GFLOPS | **1.371×** | **0.974×** | **1.078×** | **1.557×** |
| `RFFT f32` | 96.51 GFLOPS | **1.387×** | **1.291×** | **1.931×** | **1.921×** |
| `RFFT f64` | 65.66 GFLOPS | **1.685×** | **0.969×** | **1.742×** | **2.012×** |
