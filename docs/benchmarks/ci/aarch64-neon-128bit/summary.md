### Architecture: `aarch64-neon-128bit` (Neoverse-V3)

| Domain / Type | Peak `zldsp-fft-rs` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.88 GFLOPS | **0.916x** | — | **3.337x** |
| `CFFT f64` | 14.72 GFLOPS | **1.076x** | — | — |
| `RFFT f32` | 24.49 GFLOPS | **1.067x** | **1.917x** | **3.504x** |
| `RFFT f64` | 13.10 GFLOPS | **1.111x** | **1.625x** | — |
