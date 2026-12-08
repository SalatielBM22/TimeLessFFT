### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `zldsp-fft-rs` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 47.98 GFLOPS | **0.928x** | — | **4.552x** |
| `CFFT f64` | 29.92 GFLOPS | **0.997x** | — | — |
| `RFFT f32` | 41.17 GFLOPS | **0.809x** | **1.206x** | **3.595x** |
| `RFFT f64` | 25.96 GFLOPS | **0.949x** | **1.134x** | — |
