### Architecture: `x86_64-sse42` (AMD EPYC 9V45 96-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 74.17 GFLOPS | **1.053×** | **1.132×** | **0.868×** | **1.420×** |
| `CFFT f64` | 48.76 GFLOPS | **1.254×** | **0.905×** | **1.027×** | **1.468×** |
| `RFFT f32` | 90.80 GFLOPS | **1.387×** | **1.254×** | **2.006×** | **1.948×** |
| `RFFT f64` | 65.18 GFLOPS | **1.611×** | **0.935×** | **1.784×** | **2.008×** |
