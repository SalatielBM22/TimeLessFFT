### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.67 GFLOPS | **0.898×** | — | **3.350×** |
| `CFFT f64` | 15.38 GFLOPS | **1.043×** | — | — |
| `RFFT f32` | 25.10 GFLOPS | **1.025×** | **1.857×** | **3.330×** |
| `RFFT f64` | 13.48 GFLOPS | **1.070×** | **1.604×** | — |
