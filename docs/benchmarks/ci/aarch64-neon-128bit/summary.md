### Architecture: `aarch64-neon-128bit` (Neoverse-N2)

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 24.64 GFLOPS | **0.901×** | **0.930×** | **1.410×** | **1.354×** |
| `CFFT f64` | 15.22 GFLOPS | **1.040×** | **1.005×** | **1.521×** | **1.578×** |
| `RFFT f32` | 27.62 GFLOPS | **1.186×** | **0.942×** | **2.141×** | **1.747×** |
| `RFFT f64` | 16.03 GFLOPS | **1.238×** | **0.901×** | **1.850×** | **1.779×** |
