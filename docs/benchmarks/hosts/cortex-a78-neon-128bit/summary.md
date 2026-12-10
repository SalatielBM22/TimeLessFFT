### Architecture: `cortex-a78-neon-128bit` (ARM Cortex-A78 (Dimensity 7030, cpu7 pinned))

| Domain / Type | Peak `TimeLessFFT` | vs C++ `zldsp_fft` | vs C `PFFFT` (ordered) | vs `RustFFT` / `realfft` | vs `PhastFT 0.4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 17.99 GFLOPS | **0.980×** | **0.979×** | **1.338×** | **1.291×** |
| `CFFT f64` | 11.15 GFLOPS | **0.988×** | **0.939×** | **1.349×** | **1.426×** |
| `RFFT f32` | 17.38 GFLOPS | **0.946×** | **0.889×** | **1.793×** | **1.437×** |
| `RFFT f64` | 9.55 GFLOPS | **0.966×** | **0.781×** | **1.463×** | **1.401×** |
