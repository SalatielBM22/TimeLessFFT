// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Level;

use super::{FloatSimdSealed, detect_level};
use crate::error::{FftError, check_len, check_order, panic_fft_error};
use crate::plan::CfftState;
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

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
