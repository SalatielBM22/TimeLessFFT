### Architecture: `x86_64-sse42` (AMD EPYC 9V74 80-Core Processor)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 56.27 GFLOPS | **1.004×** | **1.097×** | **1.018×** | **1.438×** |
| `CFFT f64` | 32.63 GFLOPS | **1.085×** | **0.841×** | **1.072×** | **1.415×** |
| `RFFT f32` | 49.35 GFLOPS | **1.057×** | **0.927×** | **1.492×** | **1.561×** |
| `RFFT f64` | 27.25 GFLOPS | **1.142×** | **0.685×** | **1.246×** | **1.510×** |
