### Architecture: `x86_64-sse42` (AMD EPYC 9V45 96-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 74.04 GFLOPS | **1.141×** | **1.223×** | **0.906×** | **1.461×** |
| `CFFT f64` | 50.07 GFLOPS | **1.354×** | **0.987×** | **1.056×** | **1.664×** |
| `RFFT f32` | 92.01 GFLOPS | **1.392×** | **1.285×** | **2.033×** | **1.925×** |
| `RFFT f64` | 60.97 GFLOPS | **1.677×** | **1.000×** | **1.831×** | **1.966×** |
