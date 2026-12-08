### Architecture: `x86_64-sse42` (Intel(R) Xeon(R) 6973P-C)

| Domain / Type | Peak `zldsp-fft-rs` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.10 GFLOPS | **0.760x** | — | **3.551x** |
| `CFFT f64` | 29.57 GFLOPS | **0.923x** | — | — |
| `RFFT f32` | 43.08 GFLOPS | **0.785x** | **1.031x** | **3.179x** |
| `RFFT f64` | 26.32 GFLOPS | **1.036x** | **0.983x** | — |
