# zldsp-fft

Safe (`#![forbid(unsafe_code)]`), `#![no_std]` Rust port of [ZL-Audio/zldsp_fft](https://github.com/ZL-Audio/zldsp_fft) powered by [`fearless_simd`](https://github.com/linebender/fearless_simd).

## Highlights

- **100% Safe Rust**: `#![forbid(unsafe_code)]` across the entire crate.
- **`#![no_std]` + `alloc`**: works without `std` (`default-features = false`, using `fearless_simd/libm`); enable the default `std` feature for runtime SIMD detection.
- **Portable SIMD via `fearless_simd`**: 128-bit `f32x4` and `f64x2` kernels dispatched across NEON, SSE2/SSE4/AVX2/AVX-512, WASM SIMD128, and scalar fallback.
- **Sub-ULP Twiddle Generation**: bit-for-bit port of `zldsp_fft`'s double-double first-octant anchor + Taylor residual generator (zero runtime `sin`/`cos` calls).
- **Full CFFT & RFFT API**:
  - `Cfft<f32>` / `Cfft<f64>`: forward/backward with AoS and SoA layouts, hard-coded kernels for orders `0..=5`, Stockham DIT AoSoA, and hybrid Cooley-Tukey DIF + L1-resident micro-FFTs + tiled SIMD transpose for large orders.
  - `Rfft<f32>` / `Rfft<f64>`: `forward_aos`, `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, `convolve_aos`, `convolve_soa`, and `convolve_real`.

## Quick Start

```rust
use zldsp_fft::{Cfft, Complex, Rfft};

let mut cfft = Cfft::<f32>::new(10); // N = 1024
let input = vec![Complex::new(1.0, 0.0); 1024];
let mut output = vec![Complex::default(); 1024];
cfft.forward_aos(&input, &mut output);

let mut rfft = Rfft::<f32>::new(10); // N = 1024, spectrum = 513 bins
let real_in = vec![0.0f32; 1024];
let mut spectrum = vec![Complex::default(); rfft.spectrum_size()];
rfft.forward_aos(&real_in, &mut spectrum);
```

## Verification & Benchmark

```bash
cargo check --no-default-features
cargo test --release
cargo run --release --example bench
```

Measured on Android ARM64 (Motorola Edge 40 Neo, Termux, `rustc 1.100.1`, `fearless_simd` NEON):

| N | CFFT `f32` | CFFT `f64` | RFFT `f32` | RFFT `f64` |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.68 µs (2,840 MF) | 0.26 µs (7,265 MF) | 0.10 µs (9,873 MF) | 0.14 µs (6,846 MF) |
| 256 | 0.97 µs (10,570 MF) | 1.36 µs (7,522 MF) | 0.51 µs (10,113 MF) | 0.77 µs (6,646 MF) |
| 1024 | 4.47 µs (11,460 MF) | 6.98 µs (7,338 MF) | 2.34 µs (10,924 MF) | 3.54 µs (7,234 MF) |
| 4096 | 21.25 µs (11,566 MF) | 35.24 µs (6,973 MF) | 10.73 µs (11,453 MF) | 17.59 µs (6,985 MF) |
| 16384 | 99.03 µs (11,581 MF) | 170.02 µs (6,745 MF) | 49.94 µs (11,482 MF) | 91.34 µs (6,278 MF) |
| 32768 | 211.16 µs (11,639 MF) | 522.16 µs (4,707 MF) | 112.16 µs (10,955 MF) | 227.45 µs (5,403 MF) |

## License

Apache-2.0, matching upstream `ZL-Audio/zldsp_fft`. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
