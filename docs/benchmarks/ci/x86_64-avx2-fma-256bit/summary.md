### Architecture: `x86_64-avx2-fma-256bit` (AMD EPYC 7763 64-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 44.43 GFLOPS | **1.081×** | **1.156×** | **1.030×** | **1.515×** |
| `CFFT f64` | 22.91 GFLOPS | **0.998×** | **0.793×** | **0.962×** | **1.390×** |
| `RFFT f32` | 36.35 GFLOPS | **1.063×** | **0.918×** | **1.353×** | **1.561×** |
| `RFFT f64` | 19.88 GFLOPS | **1.039×** | **0.634×** | **1.064×** | **1.440×** |
