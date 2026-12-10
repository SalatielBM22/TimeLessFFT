### Architecture: `aarch64-neon-128bit` (Neoverse-V3)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.90 GFLOPS | **0.922×** | **0.995×** | **1.432×** | **1.347×** |
| `CFFT f64` | 14.72 GFLOPS | **1.068×** | **1.068×** | **1.550×** | **1.583×** |
| `RFFT f32` | 24.51 GFLOPS | **1.071×** | **0.837×** | **1.933×** | **1.494×** |
| `RFFT f64` | 13.07 GFLOPS | **1.108×** | **0.819×** | **1.625×** | **1.522×** |
