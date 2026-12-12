// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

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

use alloc::vec;
use alloc::vec::Vec;

pub use fearless_simd::Level;
use fearless_simd::dispatch;

mod error;
mod kernels;
use crate::kernels::rfft_native::{
    NativeRfftPlan, NativeRfftVec, execute_rfft_native_backward,
    execute_rfft_native_backward_order6, execute_rfft_native_backward_order7,
    execute_rfft_native_backward_order10, execute_rfft_native_backward_order11,
    execute_rfft_native_backward_unordered, execute_rfft_native_backward_unordered_order6,
    execute_rfft_native_forward, execute_rfft_native_forward_order6,
    execute_rfft_native_forward_order7, execute_rfft_native_forward_order8,
    execute_rfft_native_forward_order9, execute_rfft_native_forward_order10,
    execute_rfft_native_forward_order11, execute_rfft_native_forward_unordered,
    execute_rfft_native_forward_unordered_order6, execute_rfft_native_forward_unordered_order8,
    execute_rfft_native_forward_unordered_order9, execute_rfft_native_spec_mul,
    execute_zconvolve_accumulate_native, execute_zconvolve_accumulate_soa_fallback,
};
mod plan;
mod simd;
mod spectrum;
mod types;

pub use error::{FftError, MAX_FFT_ORDER};
pub use spectrum::UnorderedSpectrum;
pub use types::{Complex, Float};

use error::{check_len, check_order, panic_fft_error};

use kernels::execute::{
    SpectrumIn, execute_cfft, execute_rfft_backward_pre, execute_rfft_convolve,
    execute_rfft_forward_post, execute_rfft_forward_post_inplace,
    execute_rfft_forward_sqr_mag_post,
};
use plan::twiddle::{generate_rfft_fused_w, generate_rfft_pre_post_w};
use plan::{CfftState, get_cache_color_padding};
use simd::{FloatSimd, SimdPreferredWidth, level_uses_256};
use types::{ComplexIn, ComplexOut};

/// Detect the best available SIMD [`Level`] (`std` runtime detection, or compile-time baseline in `no_std`).
#[inline]
pub fn detect_level() -> Level {
    Level::try_detect().unwrap_or_else(Level::baseline)
}

/// Complex-to-complex power-of-two FFT (`Cfft<f32>` or `Cfft<f64>`).
///
/// Unnormalized convention matching `ZL-Audio/zldsp_fft`:
/// - Forward: `X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi * k * n / N)`
/// - Backward: `x[n] = sum_{k=0}^{N-1} X[k] * exp(+i * 2*pi * k * n / N)` (`backward(forward(x)) == N * x`)
pub struct Cfft<F: Float> {
    state: CfftState<F>,
    level: Level,
}

impl<F: Float> Cfft<F>
where
    F: FloatSimdSealed,
{
    /// Create a new `Cfft` plan of size `1 << order` using the best detected SIMD level.
    ///
    /// # Panics
    /// Panics if `order > MAX_FFT_ORDER`. Prefer [`Cfft::try_new`] for fallible construction.
    pub fn new(order: usize) -> Self {
        Self::try_new(order).unwrap_or_else(|e| panic_fft_error(e))
    }

    /// Create a new `Cfft` plan of size `1 << order` with an explicit SIMD [`Level`].
    ///
    /// # Panics
    /// Panics if `order > MAX_FFT_ORDER`. Prefer [`Cfft::try_with_level`] for fallible construction.
    pub fn with_level(order: usize, level: Level) -> Self {
        Self::try_with_level(order, level).unwrap_or_else(|e| panic_fft_error(e))
    }

    /// Fallibly create a new `Cfft` plan of size `1 << order` using the best detected SIMD level.
    pub fn try_new(order: usize) -> Result<Self, FftError> {
        Self::try_with_level(order, detect_level())
    }

    /// Fallibly create a new `Cfft` plan of size `1 << order` with an explicit SIMD [`Level`].
    pub fn try_with_level(order: usize, level: Level) -> Result<Self, FftError> {
        check_order(order, 0)?;
        Ok(Self {
            state: CfftState::new(order, level),
            level,
        })
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.state.cfft_size
    }

    #[inline]
    pub fn order(&self) -> usize {
        self.state.cfft_order
    }

    #[inline]
    pub fn level(&self) -> Level {
        self.level
    }

    /// Fallible forward CFFT: AoS -> AoS.
    pub fn try_forward_aos(
        &mut self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("input", input.len(), n)?;
        check_len("output", output.len(), n)?;
        self.run::<true>(ComplexIn::AoS(input), ComplexOut::AoS(output));
        Ok(())
    }

    /// Forward CFFT: AoS -> AoS.
    pub fn forward_aos(&mut self, input: &[Complex<F>], output: &mut [Complex<F>]) {
        self.try_forward_aos(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward CFFT: AoS -> AoS.
    pub fn try_backward_aos(
        &mut self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("input", input.len(), n)?;
        check_len("output", output.len(), n)?;
        self.run::<false>(ComplexIn::AoS(input), ComplexOut::AoS(output));
        Ok(())
    }

    /// Backward CFFT: AoS -> AoS.
    pub fn backward_aos(&mut self, input: &[Complex<F>], output: &mut [Complex<F>]) {
        self.try_backward_aos(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible forward CFFT: AoS -> SoA.
    pub fn try_forward_aos_to_soa(
        &mut self,
        input: &[Complex<F>],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("input", input.len(), n)?;
        check_len("out_re", out_re.len(), n)?;
        check_len("out_im", out_im.len(), n)?;
        self.run::<true>(ComplexIn::AoS(input), ComplexOut::SoA(out_re, out_im));
        Ok(())
    }

    /// Forward CFFT: AoS -> SoA.
    pub fn forward_aos_to_soa(&mut self, input: &[Complex<F>], out_re: &mut [F], out_im: &mut [F]) {
        self.try_forward_aos_to_soa(input, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward CFFT: AoS -> SoA.
    pub fn try_backward_aos_to_soa(
        &mut self,
        input: &[Complex<F>],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("input", input.len(), n)?;
        check_len("out_re", out_re.len(), n)?;
        check_len("out_im", out_im.len(), n)?;
        self.run::<false>(ComplexIn::AoS(input), ComplexOut::SoA(out_re, out_im));
        Ok(())
    }

    /// Backward CFFT: AoS -> SoA.
    pub fn backward_aos_to_soa(
        &mut self,
        input: &[Complex<F>],
        out_re: &mut [F],
        out_im: &mut [F],
    ) {
        self.try_backward_aos_to_soa(input, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible forward CFFT: SoA -> AoS.
    pub fn try_forward_soa_to_aos(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("in_re", in_re.len(), n)?;
        check_len("in_im", in_im.len(), n)?;
        check_len("output", output.len(), n)?;
        self.run::<true>(ComplexIn::SoA(in_re, in_im), ComplexOut::AoS(output));
        Ok(())
    }

    /// Forward CFFT: SoA -> AoS.
    pub fn forward_soa_to_aos(&mut self, in_re: &[F], in_im: &[F], output: &mut [Complex<F>]) {
        self.try_forward_soa_to_aos(in_re, in_im, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward CFFT: SoA -> AoS.
    pub fn try_backward_soa_to_aos(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("in_re", in_re.len(), n)?;
        check_len("in_im", in_im.len(), n)?;
        check_len("output", output.len(), n)?;
        self.run::<false>(ComplexIn::SoA(in_re, in_im), ComplexOut::AoS(output));
        Ok(())
    }

    /// Backward CFFT: SoA -> AoS.
    pub fn backward_soa_to_aos(&mut self, in_re: &[F], in_im: &[F], output: &mut [Complex<F>]) {
        self.try_backward_soa_to_aos(in_re, in_im, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible forward CFFT: SoA -> SoA.
    pub fn try_forward_soa(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("in_re", in_re.len(), n)?;
        check_len("in_im", in_im.len(), n)?;
        check_len("out_re", out_re.len(), n)?;
        check_len("out_im", out_im.len(), n)?;
        self.run::<true>(
            ComplexIn::SoA(in_re, in_im),
            ComplexOut::SoA(out_re, out_im),
        );
        Ok(())
    }

    /// Forward CFFT: SoA -> SoA.
    pub fn forward_soa(&mut self, in_re: &[F], in_im: &[F], out_re: &mut [F], out_im: &mut [F]) {
        self.try_forward_soa(in_re, in_im, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward CFFT: SoA -> SoA.
    pub fn try_backward_soa(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        let n = self.size();
        check_len("in_re", in_re.len(), n)?;
        check_len("in_im", in_im.len(), n)?;
        check_len("out_re", out_re.len(), n)?;
        check_len("out_im", out_im.len(), n)?;
        self.run::<false>(
            ComplexIn::SoA(in_re, in_im),
            ComplexOut::SoA(out_re, out_im),
        );
        Ok(())
    }

    /// Backward CFFT: SoA -> SoA.
    pub fn backward_soa(&mut self, in_re: &[F], in_im: &[F], out_re: &mut [F], out_im: &mut [F]) {
        self.try_backward_soa(in_re, in_im, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    #[inline(always)]
    fn run<const IS_FORWARD: bool>(
        &mut self,
        input: ComplexIn<'_, F>,
        mut output: ComplexOut<'_, F>,
    ) {
        let level = self.level;
        let state = &mut self.state;
        F::dispatch_cfft::<IS_FORWARD>(level, state, &input, &mut output);
    }
}

/// Real-to-complex / complex-to-real power-of-two FFT (`Rfft<f32>` or `Rfft<f64>`).
///
/// Requires `order >= 1` (`size = 1 << order >= 2`). Spectrum length is `size / 2 + 1`.
/// Unnormalized convention matching `ZL-Audio/zldsp_fft`:
/// `backward(forward(x)) == (size / 2) * x` (and `convolve` scales by `size / 2`).
pub struct Rfft<F: Float> {
    state: CfftState<F>,
    rfft_size: usize,
    rfft_w: Vec<F>,
    rfft_w_k0: Vec<F>,
    rfft_buf_re: Vec<F>,
    rfft_buf_im: Vec<F>,
    unordered_re: Vec<F>,
    unordered_im: Vec<F>,
    native_plan: Option<NativeRfftPlan<F>>,
    level: Level,
}

impl<F: Float> Rfft<F>
where
    F: FloatSimdSealed,
{
    /// Create a new `Rfft` plan of size `1 << order` (`order >= 1`) using the best detected SIMD level.
    ///
    /// # Panics
    /// Panics if `order < 1` or `order > MAX_FFT_ORDER`. Prefer [`Rfft::try_new`] for fallible construction.
    pub fn new(order: usize) -> Self {
        Self::try_new(order).unwrap_or_else(|e| panic_fft_error(e))
    }

    /// Create a new `Rfft` plan of size `1 << order` (`order >= 1`) with an explicit SIMD [`Level`].
    ///
    /// # Panics
    /// Panics if `order < 1` or `order > MAX_FFT_ORDER`. Prefer [`Rfft::try_with_level`] for fallible construction.
    pub fn with_level(order: usize, level: Level) -> Self {
        Self::try_with_level(order, level).unwrap_or_else(|e| panic_fft_error(e))
    }

    /// Fallibly create a new `Rfft` plan of size `1 << order` (`1..=MAX_FFT_ORDER`)
    /// using the best detected SIMD level.
    pub fn try_new(order: usize) -> Result<Self, FftError> {
        Self::try_with_level(order, detect_level())
    }

    /// Fallibly create a new `Rfft` plan of size `1 << order` (`1..=MAX_FFT_ORDER`)
    /// with an explicit SIMD [`Level`].
    pub fn try_with_level(order: usize, level: Level) -> Result<Self, FftError> {
        check_order(order, 1)?;
        let rfft_size = 1usize << order;
        let cfft_order = order - 1;
        let mut state = CfftState::new(cfft_order, level);
        let pad = get_cache_color_padding::<F>();
        let buf_len = state.cfft_size + pad;
        let max_lanes = if level_uses_256(level) {
            F::LANES * 2
        } else {
            F::LANES
        };
        let rfft_w = generate_rfft_pre_post_w::<F>(cfft_order, max_lanes);
        let native_plan = NativeRfftPlan::new(order, max_lanes);
        let rfft_w_k0 = if native_plan.is_none()
            && state.num_macro_stages == 0
            && state.bailey.is_none()
            && cfft_order >= 9
        {
            generate_rfft_fused_w::<F>(cfft_order, max_lanes)
        } else {
            Vec::new()
        };
        if native_plan.is_some() && order >= crate::kernels::rfft_native::NATIVE_RFFT_MIN_ORDER {
            let need = crate::kernels::rfft_native::native_rfft_workspace_len::<F>(rfft_size);
            if state.workspace.len() < need {
                state.workspace.resize(need, F::ZERO);
            }
        }
        let (unordered_re, unordered_im) = if native_plan.is_none() {
            let spec_len = state.cfft_size + 1;
            (vec![F::ZERO; spec_len], vec![F::ZERO; spec_len])
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            state,
            rfft_size,
            rfft_w,
            rfft_w_k0,
            rfft_buf_re: vec![F::ZERO; buf_len],
            rfft_buf_im: vec![F::ZERO; buf_len],
            unordered_re,
            unordered_im,
            native_plan,
            level,
        })
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.rfft_size
    }

    #[inline]
    pub fn order(&self) -> usize {
        self.state.cfft_order + 1
    }

    #[inline]
    pub fn spectrum_size(&self) -> usize {
        self.state.cfft_size + 1
    }

    #[inline]
    pub fn level(&self) -> Level {
        self.level
    }

    /// Fallible forward RFFT: real input (`size`) -> AoS complex spectrum (`size / 2 + 1`).
    pub fn try_forward_aos(
        &mut self,
        input: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("output", output.len(), self.spectrum_size())?;
        let cfft_size = self.state.cfft_size;
        let mut out = ComplexOut::AoS(output);
        if let Some(ref plan) = self.native_plan
            && F::dispatch_rfft_native_forward(
                self.level,
                self.state.cfft_order + 1,
                plan,
                &mut self.state.workspace,
                input,
                &mut out,
            )
        {
            return Ok(());
        }
        F::dispatch_rfft_forward(
            self.level,
            &mut self.state,
            input,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            &mut out,
            &self.rfft_w,
            &self.rfft_w_k0,
        );
        Ok(())
    }

    /// Forward RFFT: real input (`size`) -> AoS complex spectrum (`size / 2 + 1`).
    pub fn forward_aos(&mut self, input: &[F], output: &mut [Complex<F>]) {
        self.try_forward_aos(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible forward RFFT: real input (`size`) -> SoA complex spectrum (`size / 2 + 1` each).
    pub fn try_forward_soa(
        &mut self,
        input: &[F],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("out_re", out_re.len(), self.spectrum_size())?;
        check_len("out_im", out_im.len(), self.spectrum_size())?;
        let cfft_size = self.state.cfft_size;
        let mut out = ComplexOut::SoA(out_re, out_im);
        if let Some(ref plan) = self.native_plan
            && F::dispatch_rfft_native_forward(
                self.level,
                self.state.cfft_order + 1,
                plan,
                &mut self.state.workspace,
                input,
                &mut out,
            )
        {
            return Ok(());
        }
        F::dispatch_rfft_forward(
            self.level,
            &mut self.state,
            input,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            &mut out,
            &self.rfft_w,
            &self.rfft_w_k0,
        );
        Ok(())
    }

    /// Forward RFFT: real input (`size`) -> SoA complex spectrum (`size / 2 + 1` each).
    pub fn forward_soa(&mut self, input: &[F], out_re: &mut [F], out_im: &mut [F]) {
        self.try_forward_soa(input, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward RFFT: AoS complex spectrum (`size / 2 + 1`) -> real output (`size`).
    pub fn try_backward_aos(
        &mut self,
        input: &[Complex<F>],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.spectrum_size())?;
        check_len("output", output.len(), self.rfft_size)?;
        let inp = ComplexIn::AoS(input);
        if let Some(ref native) = self.native_plan
            && F::dispatch_rfft_native_backward(
                self.level,
                self.state.cfft_order + 1,
                native,
                &mut self.state.workspace,
                &inp,
                output,
            )
        {
            return Ok(());
        }
        let cfft_size = self.state.cfft_size;
        F::dispatch_rfft_backward(
            self.level,
            &mut self.state,
            &inp,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            output,
            &self.rfft_w,
        );
        Ok(())
    }

    /// Backward RFFT: AoS complex spectrum (`size / 2 + 1`) -> real output (`size`).
    pub fn backward_aos(&mut self, input: &[Complex<F>], output: &mut [F]) {
        self.try_backward_aos(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward RFFT: SoA complex spectrum (`size / 2 + 1` each) -> real output (`size`).
    pub fn try_backward_soa(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("in_re", in_re.len(), self.spectrum_size())?;
        check_len("in_im", in_im.len(), self.spectrum_size())?;
        check_len("output", output.len(), self.rfft_size)?;
        let inp = ComplexIn::SoA(in_re, in_im);
        if let Some(ref native) = self.native_plan
            && F::dispatch_rfft_native_backward(
                self.level,
                self.state.cfft_order + 1,
                native,
                &mut self.state.workspace,
                &inp,
                output,
            )
        {
            return Ok(());
        }
        let cfft_size = self.state.cfft_size;
        F::dispatch_rfft_backward(
            self.level,
            &mut self.state,
            &inp,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            output,
            &self.rfft_w,
        );
        Ok(())
    }

    /// Backward RFFT: SoA complex spectrum (`size / 2 + 1` each) -> real output (`size`).
    pub fn backward_soa(&mut self, in_re: &[F], in_im: &[F], output: &mut [F]) {
        self.try_backward_soa(in_re, in_im, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible forward RFFT computing squared magnitudes (`|X[k]|^2`) for `size / 2 + 1` bins.
    pub fn try_forward_sqr_mag(&mut self, input: &[F], output: &mut [F]) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("output", output.len(), self.spectrum_size())?;
        let cfft_size = self.state.cfft_size;
        F::dispatch_rfft_sqr_mag(
            self.level,
            &mut self.state,
            input,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            output,
            &self.rfft_w,
        );
        Ok(())
    }

    /// Forward RFFT computing squared magnitudes (`|X[k]|^2`) for `size / 2 + 1` bins.
    pub fn forward_sqr_mag(&mut self, input: &[F], output: &mut [F]) {
        self.try_forward_sqr_mag(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    #[inline]
    fn convolve_impl(&mut self, input: &[F], spec: &SpectrumIn<'_, F>, output: &mut [F]) {
        let cfft_size = self.state.cfft_size;
        let spec_len = cfft_size + 1;
        if let Some(ref plan) = self.native_plan {
            let order = self.state.cfft_order + 1;
            let mut out = ComplexOut::SoA(
                &mut self.rfft_buf_re[..spec_len],
                &mut self.rfft_buf_im[..spec_len],
            );
            if F::dispatch_rfft_native_forward(
                self.level,
                order,
                plan,
                &mut self.state.workspace,
                input,
                &mut out,
            ) {
                F::dispatch_rfft_native_spec_mul(
                    self.level,
                    cfft_size,
                    &mut self.rfft_buf_re[..spec_len],
                    &mut self.rfft_buf_im[..spec_len],
                    spec,
                );
                let inp =
                    ComplexIn::SoA(&self.rfft_buf_re[..spec_len], &self.rfft_buf_im[..spec_len]);
                if F::dispatch_rfft_native_backward(
                    self.level,
                    order,
                    plan,
                    &mut self.state.workspace,
                    &inp,
                    output,
                ) {
                    return;
                }
            }
        }
        F::dispatch_rfft_convolve(
            self.level,
            &mut self.state,
            input,
            spec,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            output,
            &self.rfft_w,
        );
    }

    /// Fallible fused RFFT circular convolution with an AoS complex spectrum (`size / 2 + 1`).
    pub fn try_convolve_aos(
        &mut self,
        input: &[F],
        spectrum: &[Complex<F>],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("spectrum", spectrum.len(), self.spectrum_size())?;
        check_len("output", output.len(), self.rfft_size)?;
        let spec = SpectrumIn::Complex(ComplexIn::AoS(spectrum));
        self.convolve_impl(input, &spec, output);
        Ok(())
    }

    /// Fused RFFT circular convolution with an AoS complex spectrum (`size / 2 + 1`).
    pub fn convolve_aos(&mut self, input: &[F], spectrum: &[Complex<F>], output: &mut [F]) {
        self.try_convolve_aos(input, spectrum, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible fused RFFT circular convolution with a SoA complex spectrum (`size / 2 + 1` each).
    pub fn try_convolve_soa(
        &mut self,
        input: &[F],
        spec_re: &[F],
        spec_im: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("spec_re", spec_re.len(), self.spectrum_size())?;
        check_len("spec_im", spec_im.len(), self.spectrum_size())?;
        check_len("output", output.len(), self.rfft_size)?;
        let spec = SpectrumIn::Complex(ComplexIn::SoA(spec_re, spec_im));
        self.convolve_impl(input, &spec, output);
        Ok(())
    }

    /// Fused RFFT circular convolution with a SoA complex spectrum (`size / 2 + 1` each).
    pub fn convolve_soa(&mut self, input: &[F], spec_re: &[F], spec_im: &[F], output: &mut [F]) {
        self.try_convolve_soa(input, spec_re, spec_im, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible fused RFFT circular convolution with a purely real spectrum (`size / 2 + 1`).
    pub fn try_convolve_real(
        &mut self,
        input: &[F],
        spectrum: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("spectrum", spectrum.len(), self.spectrum_size())?;
        check_len("output", output.len(), self.rfft_size)?;
        let spec = SpectrumIn::Real(spectrum);
        self.convolve_impl(input, &spec, output);
        Ok(())
    }

    /// Fused RFFT circular convolution with a purely real spectrum (`size / 2 + 1`).
    pub fn convolve_real(&mut self, input: &[F], spectrum: &[F], output: &mut [F]) {
        self.try_convolve_real(input, spectrum, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible forward RFFT into an opaque, plan-specific unordered frequency-domain layout (`size` floats).
    pub fn try_forward_unordered(&mut self, input: &[F], output: &mut [F]) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("output", output.len(), self.rfft_size)?;
        let order = self.state.cfft_order + 1;
        if let Some(ref plan) = self.native_plan
            && F::dispatch_rfft_native_forward_unordered(
                self.level,
                order,
                plan,
                &mut self.state.workspace,
                input,
                output,
            )
        {
            return Ok(());
        }
        let cfft_size = self.state.cfft_size;
        {
            let mut out = ComplexOut::SoA(&mut self.unordered_re, &mut self.unordered_im);
            F::dispatch_rfft_forward(
                self.level,
                &mut self.state,
                input,
                &mut self.rfft_buf_re[..cfft_size],
                &mut self.rfft_buf_im[..cfft_size],
                &mut out,
                &self.rfft_w,
                &self.rfft_w_k0,
            );
        }
        let half = cfft_size - 1;
        output[0] = self.unordered_re[0];
        output[1] = self.unordered_re[cfft_size];
        if half > 0 {
            output[2..2 + half].copy_from_slice(&self.unordered_re[1..cfft_size]);
            output[2 + half..self.rfft_size].copy_from_slice(&self.unordered_im[1..cfft_size]);
        }
        Ok(())
    }

    /// Forward RFFT into an opaque, plan-specific unordered frequency-domain layout (`size` floats).
    ///
    /// Intended for fast frequency-domain convolution pipelines paired with
    /// [`Rfft::zconvolve_accumulate`] and [`Rfft::backward_unordered`].
    ///
    /// # Scaling & Layout
    /// - `backward_unordered(forward_unordered(x)) == (size / 2) * x`, so passing
    ///   `scaling = 2.0 / (size as F)` to [`Rfft::zconvolve_accumulate`] produces unitary
    ///   circular convolution.
    /// - The layout of `output[..size]` is opaque and specific to this `Rfft<F>` plan
    ///   (order and SIMD [`Level`]). Do not mix unordered buffers across different plans.
    pub fn forward_unordered(&mut self, input: &[F], output: &mut [F]) {
        self.try_forward_unordered(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward RFFT from the opaque unordered frequency-domain layout (`size` floats)
    /// to real output (`size`).
    pub fn try_backward_unordered(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.rfft_size)?;
        check_len("output", output.len(), self.rfft_size)?;
        let order = self.state.cfft_order + 1;
        if let Some(ref plan) = self.native_plan
            && F::dispatch_rfft_native_backward_unordered(
                self.level,
                order,
                plan,
                &mut self.state.workspace,
                input,
                output,
            )
        {
            return Ok(());
        }
        let cfft_size = self.state.cfft_size;
        let half = cfft_size - 1;
        self.unordered_re[0] = input[0];
        self.unordered_im[0] = F::ZERO;
        self.unordered_re[cfft_size] = input[1];
        self.unordered_im[cfft_size] = F::ZERO;
        if half > 0 {
            self.unordered_re[1..cfft_size].copy_from_slice(&input[2..2 + half]);
            self.unordered_im[1..cfft_size].copy_from_slice(&input[2 + half..self.rfft_size]);
        }
        let inp = ComplexIn::SoA(&self.unordered_re, &self.unordered_im);
        F::dispatch_rfft_backward(
            self.level,
            &mut self.state,
            &inp,
            &mut self.rfft_buf_re[..cfft_size],
            &mut self.rfft_buf_im[..cfft_size],
            output,
            &self.rfft_w,
        );
        Ok(())
    }

    /// Backward RFFT from the opaque unordered frequency-domain layout (`size` floats)
    /// produced by [`Rfft::forward_unordered`] / [`Rfft::zconvolve_accumulate`] to real output (`size`).
    ///
    /// Unnormalized convention: `backward_unordered(forward_unordered(x)) == (size / 2) * x`.
    pub fn backward_unordered(&mut self, input: &[F], output: &mut [F]) {
        self.try_backward_unordered(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible frequency-domain complex multiply-accumulate on opaque unordered spectra:
    /// `dft_ab[..size] += (dft_a[..size] * dft_b[..size]) * scaling`.
    pub fn try_zconvolve_accumulate(
        &self,
        dft_a: &[F],
        dft_b: &[F],
        dft_ab: &mut [F],
        scaling: F,
    ) -> Result<(), FftError> {
        check_len("dft_a", dft_a.len(), self.rfft_size)?;
        check_len("dft_b", dft_b.len(), self.rfft_size)?;
        check_len("dft_ab", dft_ab.len(), self.rfft_size)?;
        let order = self.state.cfft_order + 1;
        let native_lanes = self.native_plan.as_ref().map(|p| p.last_lanes);
        F::dispatch_zconvolve_accumulate(
            self.level,
            order,
            native_lanes,
            dft_a,
            dft_b,
            dft_ab,
            scaling,
        );
        Ok(())
    }

    /// Frequency-domain complex multiply-accumulate on opaque unordered spectra:
    /// `dft_ab[..size] += (dft_a[..size] * dft_b[..size]) * scaling`.
    ///
    /// All three slices must have length `>= self.size()` and must originate from
    /// [`Rfft::forward_unordered`] (or zero-initialized accumulators) using the same plan
    /// configuration. With `scaling = 2.0 / (self.size() as F)`, calling
    /// [`Rfft::backward_unordered`] on `dft_ab` yields exact unitary circular convolution
    /// (supporting multi-partition UPOLS/FDL accumulation).
    pub fn zconvolve_accumulate(&self, dft_a: &[F], dft_b: &[F], dft_ab: &mut [F], scaling: F) {
        self.try_zconvolve_accumulate(dft_a, dft_b, dft_ab, scaling)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    #[inline]
    fn unordered_layout_id(&self) -> u8 {
        match self.native_plan {
            None => 0,
            Some(ref plan) => {
                let lanes_bits = (plan.last_lanes as u8) & 0x1F;
                let wide_bit = u8::from(level_uses_256(self.level)) << 5;
                let fallback_bit = u8::from(self.level.is_fallback()) << 6;
                0x80 | fallback_bit | wide_bit | lanes_bits
            }
        }
    }

    #[inline(always)]
    fn check_spectrum(&self, spec: &UnorderedSpectrum<F>) -> Result<(), FftError> {
        let expected_order = self.order();
        let expected_layout = self.unordered_layout_id();
        if spec.order != expected_order || spec.layout_id != expected_layout {
            return Err(FftError::IncompatibleSpectrum {
                expected_order,
                actual_order: spec.order,
                expected_layout,
                actual_layout: spec.layout_id,
            });
        }
        Ok(())
    }

    /// Pre-allocate a plan-tagged [`UnorderedSpectrum<F>`] zeroed to length `self.size()`.
    ///
    /// Call outside real-time audio callbacks and reuse across blocks via
    /// [`UnorderedSpectrum::clear`].
    pub fn alloc_unordered_spectrum(&self) -> UnorderedSpectrum<F> {
        UnorderedSpectrum::new(self.order(), self.unordered_layout_id())
    }

    /// Plan-checked forward unordered RFFT into a typed [`UnorderedSpectrum<F>`].
    pub fn try_forward_unordered_into(
        &mut self,
        input: &[F],
        spectrum: &mut UnorderedSpectrum<F>,
    ) -> Result<(), FftError> {
        self.check_spectrum(spectrum)?;
        self.try_forward_unordered(input, &mut spectrum.data)
    }

    /// Plan-checked backward unordered RFFT from a typed [`UnorderedSpectrum<F>`].
    pub fn try_backward_unordered_from(
        &mut self,
        spectrum: &UnorderedSpectrum<F>,
        output: &mut [F],
    ) -> Result<(), FftError> {
        self.check_spectrum(spectrum)?;
        self.try_backward_unordered(&spectrum.data, output)
    }

    /// Plan-checked unordered frequency-domain complex multiply-accumulate:
    /// `acc += (a * b) * scaling`.
    pub fn try_zconvolve_accumulate_typed(
        &self,
        a: &UnorderedSpectrum<F>,
        b: &UnorderedSpectrum<F>,
        acc: &mut UnorderedSpectrum<F>,
        scaling: F,
    ) -> Result<(), FftError> {
        self.check_spectrum(a)?;
        self.check_spectrum(b)?;
        self.check_spectrum(acc)?;
        self.try_zconvolve_accumulate(&a.data, &b.data, &mut acc.data, scaling)
    }
}

/// Internal dispatch bridge connecting `Float` (`f32`/`f64`) to `fearless_simd::dispatch!`.
#[doc(hidden)]
#[allow(private_interfaces)]
pub trait FloatSimdSealed: Float {
    fn dispatch_cfft<const IS_FORWARD: bool>(
        level: Level,
        state: &mut CfftState<Self>,
        input: &ComplexIn<'_, Self>,
        output: &mut ComplexOut<'_, Self>,
    );

    fn dispatch_rfft_native_forward(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &[Self],
        output: &mut ComplexOut<'_, Self>,
    ) -> bool;
    fn dispatch_rfft_native_backward(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &ComplexIn<'_, Self>,
        output: &mut [Self],
    ) -> bool;
    fn dispatch_rfft_native_forward_unordered(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &[Self],
        output: &mut [Self],
    ) -> bool;
    fn dispatch_rfft_native_backward_unordered(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &[Self],
        output: &mut [Self],
    ) -> bool;
    fn dispatch_zconvolve_accumulate(
        level: Level,
        order: usize,
        native_lanes: Option<usize>,
        dft_a: &[Self],
        dft_b: &[Self],
        dft_ab: &mut [Self],
        scaling: Self,
    );
    #[allow(clippy::too_many_arguments)]
    fn dispatch_rfft_forward(
        level: Level,
        state: &mut CfftState<Self>,
        input: &[Self],
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut ComplexOut<'_, Self>,
        rfft_w: &[Self],
        rfft_w_k0: &[Self],
    );

    fn dispatch_rfft_backward(
        level: Level,
        state: &mut CfftState<Self>,
        input: &ComplexIn<'_, Self>,
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut [Self],
        rfft_w: &[Self],
    );

    fn dispatch_rfft_sqr_mag(
        level: Level,
        state: &mut CfftState<Self>,
        input: &[Self],
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut [Self],
        rfft_w: &[Self],
    );

    fn dispatch_rfft_native_spec_mul(
        level: Level,
        half: usize,
        re: &mut [Self],
        im: &mut [Self],
        spectrum: &SpectrumIn<'_, Self>,
    );

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rfft_convolve(
        level: Level,
        state: &mut CfftState<Self>,
        input: &[Self],
        spectrum: &SpectrumIn<'_, Self>,
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut [Self],
        rfft_w: &[Self],
    );
}

#[inline(always)]
fn run_rfft_native_forward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward::<S, F, F::Vec256>(simd, order, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward::<S, F, F::Vec>(simd, order, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_order6_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_forward_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_order7_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order7::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order7::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_order8_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order8::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order8::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_order9_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order9::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order9::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_order10_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order10::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order10::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_order11_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order11::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order11::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_backward_order7_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order7::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_backward_order7::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_backward_order10_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order10::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_backward_order10::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_backward_order11_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order11::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_backward_order11::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_backward_order6_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_backward_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_backward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward::<S, F, F::Vec256>(simd, order, plan, workspace, input, output)
    } else {
        execute_rfft_native_backward::<S, F, F::Vec>(simd, order, plan, workspace, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_unordered_order6_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_forward_unordered_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_forward_unordered_order8_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered_order8::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_forward_unordered_order8::<S, F, F::Vec>(
            simd, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
fn run_rfft_native_forward_unordered_order9_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered_order9::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_forward_unordered_order9::<S, F, F::Vec>(
            simd, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
fn run_rfft_native_forward_unordered_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered::<S, F, F::Vec256>(
            simd, order, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_forward_unordered::<S, F, F::Vec>(
            simd, order, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
fn run_rfft_native_backward_unordered_order6_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_unordered_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_backward_unordered_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
fn run_rfft_native_backward_unordered_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_unordered::<S, F, F::Vec256>(
            simd, order, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_backward_unordered::<S, F, F::Vec>(
            simd, order, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
fn run_zconvolve_accumulate_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    native_lanes: Option<usize>,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) {
    match native_lanes {
        Some(lanes) => {
            if S::USE_256 && lanes == <F::Vec256 as crate::simd::SimdVec<S, F>>::LANES {
                execute_zconvolve_accumulate_native::<S, F, F::Vec256>(
                    simd, order, dft_a, dft_b, dft_ab, scaling,
                );
            } else {
                execute_zconvolve_accumulate_native::<S, F, F::Vec>(
                    simd, order, dft_a, dft_b, dft_ab, scaling,
                );
            }
        }
        None => {
            let n = 1usize << order;
            if S::USE_256 {
                execute_zconvolve_accumulate_soa_fallback::<S, F, F::Vec256>(
                    simd, n, dft_a, dft_b, dft_ab, scaling,
                );
            } else {
                execute_zconvolve_accumulate_soa_fallback::<S, F, F::Vec>(
                    simd, n, dft_a, dft_b, dft_ab, scaling,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_rfft_forward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut ComplexOut<'_, F>,
    rfft_w: &[F],
    rfft_w_k0: &[F],
) {
    if state.cfft_order == 6
        && crate::kernels::rfft_codelets::try_rfft_order_7_fwd(
            simd,
            S::USE_256,
            &state.micro_w,
            rfft_w,
            input,
            buf_re,
            buf_im,
            output,
        )
    {
        return;
    }
    let inp = ComplexIn::Interleaved(input);
    if S::USE_256
        && state.num_macro_stages == 0
        && state.bailey.is_none()
        && state.cfft_order >= 9
        && !rfft_w_k0.is_empty()
        && let ComplexOut::AoS(out_aos) = output
    {
        crate::kernels::radix256::execute_stockham_cfft_256_rfft_fused::<S, F, F::Vec256>(
            simd, state, &inp, buf_re, buf_im, out_aos, rfft_w, rfft_w_k0,
        );
        return;
    }
    let use_inplace = state.num_macro_stages != 0
        || state.bailey.is_some()
        || matches!(output, ComplexOut::SoA(..));
    if use_inplace {
        execute_cfft::<true, S, F>(simd, state, &inp, output);
        if S::USE_256 {
            execute_rfft_forward_post_inplace::<S, F, F::Vec256>(
                simd,
                output,
                state.cfft_order,
                rfft_w,
            );
        } else {
            execute_rfft_forward_post_inplace::<S, F, F::Vec>(
                simd,
                output,
                state.cfft_order,
                rfft_w,
            );
        }
    } else {
        {
            let mut mid = ComplexOut::SoA(buf_re, buf_im);
            execute_cfft::<true, S, F>(simd, state, &inp, &mut mid);
        }
        if S::USE_256 {
            execute_rfft_forward_post::<S, F, F::Vec256>(
                simd,
                buf_re,
                buf_im,
                output,
                state.cfft_order,
                rfft_w,
            );
        } else {
            execute_rfft_forward_post::<S, F, F::Vec>(
                simd,
                buf_re,
                buf_im,
                output,
                state.cfft_order,
                rfft_w,
            );
        }
    }
}

#[inline(always)]
fn run_rfft_backward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
    rfft_w: &[F],
) {
    if state.cfft_order == 6
        && crate::kernels::rfft_codelets::try_rfft_order_7_inv(
            simd,
            S::USE_256,
            &state.micro_w,
            rfft_w,
            input,
            buf_re,
            buf_im,
            output,
        )
    {
        return;
    }
    if S::USE_256 {
        execute_rfft_backward_pre::<S, F, F::Vec256>(
            simd,
            input,
            buf_re,
            buf_im,
            state.cfft_order,
            rfft_w,
        );
    } else {
        execute_rfft_backward_pre::<S, F, F::Vec>(
            simd,
            input,
            buf_re,
            buf_im,
            state.cfft_order,
            rfft_w,
        );
    }
    let mid = ComplexIn::SoA(buf_re, buf_im);
    let mut out = ComplexOut::Interleaved(output);
    execute_cfft::<false, S, F>(simd, state, &mid, &mut out);
}

#[inline(always)]
fn run_rfft_sqr_mag_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
    rfft_w: &[F],
) {
    let inp = ComplexIn::Interleaved(input);
    {
        let mut mid = ComplexOut::SoA(buf_re, buf_im);
        execute_cfft::<true, S, F>(simd, state, &inp, &mut mid);
    }
    if S::USE_256 {
        execute_rfft_forward_sqr_mag_post::<S, F, F::Vec256>(
            simd,
            buf_re,
            buf_im,
            output,
            state.cfft_order,
            rfft_w,
        );
    } else {
        execute_rfft_forward_sqr_mag_post::<S, F, F::Vec>(
            simd,
            buf_re,
            buf_im,
            output,
            state.cfft_order,
            rfft_w,
        );
    }
}

#[inline(always)]
fn run_rfft_native_spec_mul_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    half: usize,
    re: &mut [F],
    im: &mut [F],
    spectrum: &SpectrumIn<'_, F>,
) {
    if S::USE_256 {
        execute_rfft_native_spec_mul::<S, F, F::Vec256>(simd, half, re, im, spectrum);
    } else {
        execute_rfft_native_spec_mul::<S, F, F::Vec>(simd, half, re, im, spectrum);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_rfft_convolve_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &[F],
    spectrum: &SpectrumIn<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
    rfft_w: &[F],
) {
    let inp = ComplexIn::Interleaved(input);
    {
        let mut mid = ComplexOut::SoA(buf_re, buf_im);
        execute_cfft::<true, S, F>(simd, state, &inp, &mut mid);
    }
    if S::USE_256 {
        execute_rfft_convolve::<S, F, F::Vec256>(
            simd,
            buf_re,
            buf_im,
            spectrum,
            state.cfft_order,
            rfft_w,
        );
    } else {
        execute_rfft_convolve::<S, F, F::Vec>(
            simd,
            buf_re,
            buf_im,
            spectrum,
            state.cfft_order,
            rfft_w,
        );
    }
    let mid = ComplexIn::SoA(buf_re, buf_im);
    let mut out = ComplexOut::Interleaved(output);
    execute_cfft::<false, S, F>(simd, state, &mid, &mut out);
}

macro_rules! impl_float_simd_dispatch {
    ($ty:ty) => {
        #[allow(private_interfaces)]
        impl FloatSimdSealed for $ty {
            fn dispatch_cfft<const IS_FORWARD: bool>(
                level: Level,
                state: &mut CfftState<Self>,
                input: &ComplexIn<'_, Self>,
                output: &mut ComplexOut<'_, Self>,
            ) {
                dispatch!(level, simd => execute_cfft::<IS_FORWARD, _, $ty>(simd, state, input, output));
            }

            fn dispatch_rfft_native_forward(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &[Self],
                output: &mut ComplexOut<'_, Self>,
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_order7(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order7_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order8(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order8_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order9(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order9_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order10(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order10_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order11(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order11_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                match order {
                    6 => run_order6(level, plan, input, output),
                    7 => run_order7(level, plan, workspace, input, output),
                    8 => run_order8(level, plan, workspace, input, output),
                    9 => run_order9(level, plan, workspace, input, output),
                    10 => run_order10(level, plan, workspace, input, output),
                    11 => run_order11(level, plan, workspace, input, output),
                    _ => run_generic(level, order, plan, workspace, input, output),
                }
            }

            fn dispatch_rfft_native_backward(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &ComplexIn<'_, Self>,
                output: &mut [Self],
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order7(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order7_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order10(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order10_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order11(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order11_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                match order {
                    6 => run_order6(level, plan, input, output),
                    7 => run_order7(level, plan, workspace, input, output),
                    10 => run_order10(level, plan, workspace, input, output),
                    11 => run_order11(level, plan, workspace, input, output),
                    _ => run_generic(level, order, plan, workspace, input, output),
                }
            }

            fn dispatch_rfft_native_forward_unordered(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &[Self],
                output: &mut [Self],
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_order8(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_order8_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order9(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_order9_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                match order {
                    6 => run_order6(level, plan, input, output),
                    8 => run_order8(level, plan, workspace, input, output),
                    9 => run_order9(level, plan, workspace, input, output),
                    _ => run_generic(level, order, plan, workspace, input, output),
                }
            }

            fn dispatch_rfft_native_backward_unordered(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &[Self],
                output: &mut [Self],
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_unordered_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_unordered_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                if order == 6 {
                    run_order6(level, plan, input, output)
                } else {
                    run_generic(level, order, plan, workspace, input, output)
                }
            }

            fn dispatch_zconvolve_accumulate(
                level: Level,
                order: usize,
                native_lanes: Option<usize>,
                dft_a: &[Self],
                dft_b: &[Self],
                dft_ab: &mut [Self],
                scaling: Self,
            ) {
                dispatch!(level, simd => run_zconvolve_accumulate_simd::<_, $ty>(simd, order, native_lanes, dft_a, dft_b, dft_ab, scaling));
            }

            fn dispatch_rfft_forward(
                level: Level,
                state: &mut CfftState<Self>,
                input: &[Self],
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut ComplexOut<'_, Self>,
                rfft_w: &[Self],
                rfft_w_k0: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_forward_simd::<_, $ty>(simd, state, input, buf_re, buf_im, output, rfft_w, rfft_w_k0));
            }

            fn dispatch_rfft_backward(
                level: Level,
                state: &mut CfftState<Self>,
                input: &ComplexIn<'_, Self>,
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut [Self],
                rfft_w: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_backward_simd::<_, $ty>(simd, state, input, buf_re, buf_im, output, rfft_w));
            }

            fn dispatch_rfft_sqr_mag(
                level: Level,
                state: &mut CfftState<Self>,
                input: &[Self],
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut [Self],
                rfft_w: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_sqr_mag_simd::<_, $ty>(simd, state, input, buf_re, buf_im, output, rfft_w));
            }

            fn dispatch_rfft_native_spec_mul(
                level: Level,
                half: usize,
                re: &mut [Self],
                im: &mut [Self],
                spectrum: &SpectrumIn<'_, Self>,
            ) {
                dispatch!(level, simd => run_rfft_native_spec_mul_simd::<_, $ty>(simd, half, re, im, spectrum));
            }

            fn dispatch_rfft_convolve(
                level: Level,
                state: &mut CfftState<Self>,
                input: &[Self],
                spectrum: &SpectrumIn<'_, Self>,
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut [Self],
                rfft_w: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_convolve_simd::<_, $ty>(simd, state, input, spectrum, buf_re, buf_im, output, rfft_w));
            }
        }
    };
}

impl_float_simd_dispatch!(f32);
impl_float_simd_dispatch!(f64);
