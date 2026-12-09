### Architecture: `x86_64-sse42` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.62 GFLOPS | **0.958x** | — | **4.778x** |
| `CFFT f64` | 30.25 GFLOPS | **1.045x** | — | — |
| `RFFT f32` | 48.24 GFLOPS | **0.880x** | **1.280x** | **3.831x** |
| `RFFT f64` | 27.24 GFLOPS | **1.051x** | **1.163x** | — |
