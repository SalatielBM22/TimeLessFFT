### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 7763 64-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 44.11 GFLOPS | **1.049×** | — | **5.528×** |
| `CFFT f64` | 21.20 GFLOPS | **1.005×** | — | — |
| `RFFT f32` | 36.99 GFLOPS | **1.001×** | **1.307×** | **4.543×** |
| `RFFT f64` | 20.29 GFLOPS | **0.998×** | **1.047×** | — |
