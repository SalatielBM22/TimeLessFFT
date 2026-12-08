### Architecture: `aarch64-neon-128bit` (Neoverse-V3)

| Domain / Type | Peak `zldsp-fft-rs` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 26.81 GFLOPS | **0.966x** | — | **3.545x** |
| `CFFT f64` | 14.69 GFLOPS | **1.074x** | — | — |
| `RFFT f32` | 24.34 GFLOPS | **1.059x** | **1.904x** | **3.484x** |
| `RFFT f64` | 13.05 GFLOPS | **1.106x** | **1.617x** | — |
