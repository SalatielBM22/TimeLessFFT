### Architecture: `x86_64-sse42` (Intel(R) Xeon(R) 6975P-C)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.96 GFLOPS | **0.842×** | — | **4.027×** |
| `CFFT f64` | 27.38 GFLOPS | **0.902×** | — | — |
| `RFFT f32` | 47.98 GFLOPS | **0.926×** | **1.204×** | **3.918×** |
| `RFFT f64` | 28.55 GFLOPS | **1.020×** | **0.980×** | — |
