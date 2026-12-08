### Architecture: `x86_64-avx2-fma-256bit` (Intel(R) Xeon(R) 6975P-C)

| Domain / Type | Peak `zldsp-fft-rs` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.91 GFLOPS | **0.788x** | — | **4.142x** |
| `CFFT f64` | 26.99 GFLOPS | **0.918x** | — | — |
| `RFFT f32` | 43.19 GFLOPS | **0.792x** | **1.022x** | **3.326x** |
| `RFFT f64` | 26.43 GFLOPS | **1.039x** | **0.977x** | — |
