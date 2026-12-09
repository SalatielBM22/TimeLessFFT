### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | Geo Mean vs C++ `zldsp_fft` | Geo Mean vs `realfft 3.5` | Geo Mean vs `microfft 0.6` |
| :--- | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.65 GFLOPS | **0.887x** | — | **3.259x** |
| `CFFT f64` | 15.37 GFLOPS | **1.047x** | — | — |
| `RFFT f32` | 25.13 GFLOPS | **1.014x** | **1.833x** | **3.287x** |
| `RFFT f64` | 13.55 GFLOPS | **1.074x** | **1.607x** | — |
