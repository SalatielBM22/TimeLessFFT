### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 9V45 96-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 64.83 GFLOPS | **1.084x** | — | **5.609x** |
| `CFFT f64` | 37.27 GFLOPS | **1.100x** | — | — |
| `RFFT f32` | 61.12 GFLOPS | **1.048x** | **1.439x** | **4.566x** |
| `RFFT f64` | 33.91 GFLOPS | **1.203x** | **1.260x** | — |
