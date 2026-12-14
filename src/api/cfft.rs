// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Level;

use super::{FloatSimdSealed, detect_level};
use crate::error::{FftError, check_len, check_order, panic_fft_error};
use crate::plan::CfftState;
#[cfg(feature = "std")]
use crate::plan::measure::measure_cfft_schedule;
use crate::plan::tuning::{ArchTuning, detected_tuning};
use crate::plan::wisdom::{CfftSchedule, PlanMode, Wisdom, WisdomKey};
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
        Self::try_with_plan(order, level, PlanMode::Deterministic, None)
    }

    /// Create a new `Cfft` plan with an explicit SIMD [`Level`], [`PlanMode`], and optional [`Wisdom`].
    ///
    /// # Panics
    /// Panics if `order > MAX_FFT_ORDER`. Prefer [`Cfft::try_with_plan`] for fallible construction.
    pub fn with_plan(
        order: usize,
        level: Level,
        mode: PlanMode,
        wisdom: Option<&mut Wisdom>,
    ) -> Self {
        Self::try_with_plan(order, level, mode, wisdom).unwrap_or_else(|e| panic_fft_error(e))
    }

    /// Fallibly create a new `Cfft` plan with an explicit SIMD [`Level`], [`PlanMode`],
    /// and optional host-scoped [`Wisdom`] cache.
    pub fn try_with_plan(
        order: usize,
        level: Level,
        mode: PlanMode,
        wisdom: Option<&mut Wisdom>,
    ) -> Result<Self, FftError> {
        check_order(order, 0)?;
        let base_tuning = detected_tuning();
        let key = WisdomKey::for_cfft::<F>(order, level);

        if let Some(cached) = wisdom.as_deref().and_then(|w| w.get_cfft(key)) {
            let tuning = cached.apply_to_tuning::<F>(order, base_tuning);
            return Self::try_from_tuning(order, level, tuning, cached);
        }

        let chosen = match mode {
            PlanMode::Deterministic => CfftSchedule::Default,
            #[cfg(feature = "std")]
            PlanMode::Measure => {
                let measured = measure_cfft_schedule::<F>(order, level, base_tuning);
                if let Some(w) = wisdom {
                    w.insert_cfft(key, measured);
                }
                measured
            }
        };
        let tuning = chosen.apply_to_tuning::<F>(order, base_tuning);
        Self::try_from_tuning(order, level, tuning, chosen)
    }

    pub(crate) fn try_from_tuning(
        order: usize,
        level: Level,
        tuning: ArchTuning,
        _schedule: CfftSchedule,
    ) -> Result<Self, FftError> {
        check_order(order, 0)?;
        Ok(Self {
            state: CfftState::new_with_tuning(order, level, tuning),
            level,
        })
    }

    /// Returns the human-readable identifier of the internal execution schedule selected for this plan.
    #[inline]
    pub fn selected_schedule_name(&self) -> &'static str {
        self.state.schedule_name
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

    /// Fallible normalized backward CFFT: AoS -> AoS (`output *= 1 / size`).
    ///
    /// Because `size = 2^order`, `1 / size` is an exact IEEE-754 dyadic power of two
    /// (zero extra rounding error outside subnormals).
    pub fn try_backward_aos_normalized(
        &mut self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        self.try_backward_aos(input, output)?;
        let n = self.size();
        if n > 1 {
            let scale = F::from_f64(1.0 / (n as f64));
            F::dispatch_scale_complex_slice(self.level, &mut output[..n], scale);
        }
        Ok(())
    }

    /// Normalized backward CFFT: AoS -> AoS (`output *= 1 / size`).
    pub fn backward_aos_normalized(&mut self, input: &[Complex<F>], output: &mut [Complex<F>]) {
        self.try_backward_aos_normalized(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward CFFT: AoS -> SoA (`out_re, out_im *= 1 / size`).
    pub fn try_backward_aos_to_soa_normalized(
        &mut self,
        input: &[Complex<F>],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        self.try_backward_aos_to_soa(input, out_re, out_im)?;
        let n = self.size();
        if n > 1 {
            let scale = F::from_f64(1.0 / (n as f64));
            F::dispatch_scale_slice(self.level, &mut out_re[..n], scale);
            F::dispatch_scale_slice(self.level, &mut out_im[..n], scale);
        }
        Ok(())
    }

    /// Normalized backward CFFT: AoS -> SoA (`out_re, out_im *= 1 / size`).
    pub fn backward_aos_to_soa_normalized(
        &mut self,
        input: &[Complex<F>],
        out_re: &mut [F],
        out_im: &mut [F],
    ) {
        self.try_backward_aos_to_soa_normalized(input, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward CFFT: SoA -> AoS (`output *= 1 / size`).
    pub fn try_backward_soa_to_aos_normalized(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        self.try_backward_soa_to_aos(in_re, in_im, output)?;
        let n = self.size();
        if n > 1 {
            let scale = F::from_f64(1.0 / (n as f64));
            F::dispatch_scale_complex_slice(self.level, &mut output[..n], scale);
        }
        Ok(())
    }

    /// Normalized backward CFFT: SoA -> AoS (`output *= 1 / size`).
    pub fn backward_soa_to_aos_normalized(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        output: &mut [Complex<F>],
    ) {
        self.try_backward_soa_to_aos_normalized(in_re, in_im, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward CFFT: SoA -> SoA (`out_re, out_im *= 1 / size`).
    pub fn try_backward_soa_normalized(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        self.try_backward_soa(in_re, in_im, out_re, out_im)?;
        let n = self.size();
        if n > 1 {
            let scale = F::from_f64(1.0 / (n as f64));
            F::dispatch_scale_slice(self.level, &mut out_re[..n], scale);
            F::dispatch_scale_slice(self.level, &mut out_im[..n], scale);
        }
        Ok(())
    }

    /// Normalized backward CFFT: SoA -> SoA (`out_re, out_im *= 1 / size`).
    pub fn backward_soa_normalized(
        &mut self,
        in_re: &[F],
        in_im: &[F],
        out_re: &mut [F],
        out_im: &mut [F],
    ) {
        self.try_backward_soa_normalized(in_re, in_im, out_re, out_im)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    #[inline(always)]
    pub(super) fn run<const IS_FORWARD: bool>(
        &mut self,
        input: ComplexIn<'_, F>,
        mut output: ComplexOut<'_, F>,
    ) {
        let level = self.level;
        let state = &mut self.state;
        F::dispatch_cfft::<IS_FORWARD>(level, state, &input, &mut output);
    }
}
