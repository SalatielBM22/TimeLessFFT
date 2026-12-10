### Architecture: `ryzen-2300u-zen1-avx2` (AMD Ryzen 3 PRO 2300U Zen 1 (core 2 pinned, AVX2+FMA))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 22.61 GFLOPS | **0.680×** | **0.715×** | **1.040×** | **1.275×** |
| `CFFT f64` | 11.36 GFLOPS | **0.714×** | **0.784×** | **0.960×** | **1.270×** |
| `RFFT f32` | 18.15 GFLOPS | **0.650×** | **0.608×** | **1.149×** | **1.267×** |
| `RFFT f64` | 10.73 GFLOPS | **0.721×** | **0.671×** | **1.005×** | **1.297×** |
