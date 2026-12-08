### Architecture: `x86_64-sse42` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `zldsp-fft-rs` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 31.87 GFLOPS | **0.747x** | — | **3.646x** |
| `CFFT f64` | 18.41 GFLOPS | **0.858x** | — | — |
| `RFFT f32` | 32.78 GFLOPS | **0.788x** | **1.148x** | **3.408x** |
| `RFFT f64` | 18.37 GFLOPS | **0.880x** | **1.002x** | — |
