### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.61 GFLOPS | **0.897×** | **0.927×** | **1.413×** | **1.356×** |
| `CFFT f64` | 15.25 GFLOPS | **1.031×** | **0.994×** | **1.527×** | **1.589×** |
| `RFFT f32` | 27.11 GFLOPS | **1.157×** | **0.922×** | **2.094×** | **1.710×** |
| `RFFT f64` | 14.91 GFLOPS | **1.195×** | **0.872×** | **1.790×** | **1.742×** |
