### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 7763 64-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 46.70 GFLOPS | **1.068×** | **1.142×** | **1.062×** | **1.510×** |
| `CFFT f64` | 26.39 GFLOPS | **1.119×** | **0.873×** | **1.117×** | **1.720×** |
| `RFFT f32` | 42.90 GFLOPS | **1.135×** | **0.979×** | **1.462×** | **1.677×** |
| `RFFT f64` | 28.74 GFLOPS | **1.191×** | **0.708×** | **1.234×** | **1.644×** |
