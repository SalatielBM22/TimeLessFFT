// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! **TimeLessFFT** (`timeless-fft`) is a 100% safe (`#![forbid(unsafe_code)]`),
//! `#![no_std]` (`alloc`) power-of-two FFT and Real-FFT library accelerated via
//! portable 128-bit and 256-bit SIMD ([`fearless_simd`]).
//!
//! # Overview
//!
//! - [`Cfft<F>`]: Complex-to-complex power-of-two FFT (`f32` and `f64`) across AoS,
//!   SoA, and mixed AoS/SoA layouts, backed by L1-resident small-`N` (`64..=512`)
//!   codelets, build-time symbolic `R8`/`R16` kernels, AoSoA Stockham, Hybrid DIF,
//!   and 2-pass Bailey 4-Step Batched AoSoA for large sizes.
//! - [`Rfft<F>`]: Native real-to-complex / complex-to-real power-of-two FFT
//!   (`radf4`/`radf8` forward and `radb4`/`radb8` backward), squared magnitude
//!   (`forward_sqr_mag`), ordered frequency-domain convolution (`convolve_aos`,
//!   `convolve_soa`, `convolve_real`), and unordered frequency-domain convolution
//!   (`forward_unordered`, `zconvolve_accumulate`, `backward_unordered`).
//! - Interleaved `[re, im]` `&[F]` entrypoints (`*_interleaved`) on both plans, and with the
//!   opt-in `num-complex` feature zero-copy `num_complex::Complex<f32/f64>` entrypoints
//!   (`*_num_complex`, via `bytemuck::try_cast_slice`) and `From` conversions.
//!
//! # Scaling Conventions
//!
//! Matching upstream `ZL-Audio/zldsp_fft`, transforms are **unnormalized**:
//! - **`Cfft`**: `backward(forward(x)) == N * x` (multiply by `1.0 / N` for unitary round-trip).
//! - **`Rfft` (ordered & unordered)**: `backward(forward(x)) == (N / 2) * x`
//!   (multiply by `2.0 / N` for unitary round-trip; pass `scaling = 2.0 / N` to
//!   [`Rfft::zconvolve_accumulate`] for unitary circular convolution).
//!
//! # `std` vs. `no_std`
//!
//! The default `std` feature enables runtime SIMD CPU feature detection via
//! [`detect_level`]. In `#![no_std]` environments (which still require `alloc`
//! for plan construction), disable default features:
//!
//! ```toml
//! [dependencies]
//! timeless-fft = { version = "0.1", default-features = false }
//! ```
//!
//! # Examples
//!
//! ## Complex FFT (`Cfft`)
//!
//! ```rust
//! use timeless_fft::{Cfft, Complex};
//!
//! let mut cfft = Cfft::<f32>::new(6); // N = 64
//! let n = cfft.size();
//! let input: Vec<Complex<f32>> = (0..n)
//!     .map(|i| Complex::new((i as f32 * 0.1).cos(), (i as f32 * 0.1).sin()))
//!     .collect();
//! let mut spectrum = vec![Complex::default(); n];
//! let mut roundtrip = vec![Complex::default(); n];
//!
//! cfft.forward_aos(&input, &mut spectrum);
//! cfft.backward_aos(&spectrum, &mut roundtrip);
//!
//! let inv_n = 1.0 / n as f32;
//! for (a, b) in input.iter().zip(roundtrip.iter()) {
//!     assert!((a.re - b.re * inv_n).abs() < 1e-5);
//!     assert!((a.im - b.im * inv_n).abs() < 1e-5);
//! }
//! ```
//!
//! ## Ordered Real FFT (`Rfft`)
//!
//! ```rust
//! use timeless_fft::{Complex, Rfft};
//!
//! let mut rfft = Rfft::<f64>::new(8); // N = 256 -> 129 Hermitian bins
//! let n = rfft.size();
//! let signal: Vec<f64> = (0..n).map(|i| (i as f64 * 0.25).sin()).collect();
//! let mut spectrum = vec![Complex::default(); rfft.spectrum_size()];
//! let mut roundtrip = vec![0.0f64; n];
//!
//! rfft.forward_aos(&signal, &mut spectrum);
//! rfft.backward_aos(&spectrum, &mut roundtrip);
//!
//! let scale = 2.0 / n as f64;
//! for (&x, &y) in signal.iter().zip(roundtrip.iter()) {
//!     assert!((x - y * scale).abs() < 1e-12);
//! }
//! ```
//!
//! ## Fast Circular Convolution (`UnorderedSpectrum` + Fallible API)
//!
//! ```rust
//! use timeless_fft::{FftError, Rfft};
//!
//! fn run() -> Result<(), FftError> {
//!     let mut rfft = Rfft::<f32>::try_new(8)?; // N = 256
//!     let n = rfft.size();
//!     let a: Vec<f32> = (0..n).map(|i| if i < 16 { 1.0 } else { 0.0 }).collect();
//!     let mut b = vec![0.0f32; n];
//!     b[0] = 0.5;
//!     b[4] = 0.5;
//!
//!     let mut dft_a = rfft.alloc_unordered_spectrum();
//!     let mut dft_b = rfft.alloc_unordered_spectrum();
//!     let mut dft_ab = rfft.alloc_unordered_spectrum();
//!     let mut out = vec![0.0f32; n];
//!
//!     rfft.try_forward_unordered_into(&a, &mut dft_a)?;
//!     rfft.try_forward_unordered_into(&b, &mut dft_b)?;
//!     rfft.try_zconvolve_accumulate_typed(&dft_a, &dft_b, &mut dft_ab, 2.0 / n as f32)?;
//!     rfft.try_backward_unordered_from(&dft_ab, &mut out)?;
//!
//!     // Circular convolution of a 16-sample box with 0.5*delta[0] + 0.5*delta[4]:
//!     assert!((out[0] - 0.5).abs() < 1e-5);
//!     assert!((out[4] - 1.0).abs() < 1e-5);
//!     assert!((out[16] - 0.5).abs() < 1e-5);
//!     assert!(out[20].abs() < 1e-5);
//!     Ok(())
//! }
//! run().unwrap();
//! ```

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub use fearless_simd::Level;

mod api;
mod error;
mod kernels;
mod plan;
mod simd;
mod spectrum;
mod types;

pub use api::{Cfft, FloatSimdSealed, Rfft, detect_level};
pub use error::{FftError, MAX_FFT_ORDER};
pub use plan::wisdom::{PlanMode, Wisdom};
pub use spectrum::UnorderedSpectrum;
pub use types::{Complex, Float};
