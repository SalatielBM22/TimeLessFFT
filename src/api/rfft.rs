// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::Level;

use super::{FloatSimdSealed, detect_level};
use crate::error::{FftError, check_len, check_order, panic_fft_error};
use crate::kernels::execute::SpectrumIn;
use crate::kernels::rfft_native::NativeRfftPlan;
#[cfg(feature = "std")]
use crate::plan::measure::measure_rfft_schedule;
use crate::plan::tuning::{ArchTuning, detected_tuning};
use crate::plan::twiddle::{generate_rfft_fused_w, generate_rfft_pre_post_w};
use crate::plan::wisdom::{PlanMode, RfftSchedule, Wisdom, WisdomKey};
use crate::plan::{CfftState, get_cache_color_padding};
use crate::simd::level_uses_256;
use crate::spectrum::UnorderedSpectrum;
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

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
    schedule_name: &'static str,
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
        Self::try_with_plan(order, level, PlanMode::Deterministic, None)
    }

    /// Create a new `Rfft` plan with an explicit SIMD [`Level`], [`PlanMode`], and optional [`Wisdom`].
    ///
    /// # Panics
    /// Panics if `order < 1` or `order > MAX_FFT_ORDER`. Prefer [`Rfft::try_with_plan`] for fallible construction.
    pub fn with_plan(
        order: usize,
        level: Level,
        mode: PlanMode,
        wisdom: Option<&mut Wisdom>,
    ) -> Self {
        Self::try_with_plan(order, level, mode, wisdom).unwrap_or_else(|e| panic_fft_error(e))
    }

    /// Fallibly create a new `Rfft` plan with an explicit SIMD [`Level`], [`PlanMode`],
    /// and optional host-scoped [`Wisdom`] cache.
    pub fn try_with_plan(
        order: usize,
        level: Level,
        mode: PlanMode,
        wisdom: Option<&mut Wisdom>,
    ) -> Result<Self, FftError> {
        check_order(order, 1)?;
        let base_tuning = detected_tuning();
        let key = WisdomKey::for_rfft::<F>(order, level);

        if let Some(cached) = wisdom.as_deref().and_then(|w| w.get_rfft(key)) {
            return Self::try_from_schedule(order, level, base_tuning, cached);
        }

        let chosen = match mode {
            PlanMode::Deterministic => RfftSchedule::Default,
            #[cfg(feature = "std")]
            PlanMode::Measure => {
                let measured = measure_rfft_schedule::<F>(order, level, base_tuning);
                if let Some(w) = wisdom {
                    w.insert_rfft(key, measured);
                }
                measured
            }
        };
        Self::try_from_schedule(order, level, base_tuning, chosen)
    }

    pub(crate) fn try_from_schedule(
        order: usize,
        level: Level,
        tuning: ArchTuning,
        schedule: RfftSchedule,
    ) -> Result<Self, FftError> {
        check_order(order, 1)?;
        let rfft_size = 1usize << order;
        let cfft_order = order - 1;
        let mut state = CfftState::new_with_tuning(cfft_order, level, tuning);
        let pad = get_cache_color_padding::<F>();
        let buf_len = state.cfft_size + pad;
        let max_lanes = if level_uses_256(level) {
            F::LANES * 2
        } else {
            F::LANES
        };
        let rfft_w = generate_rfft_pre_post_w::<F>(cfft_order, max_lanes);
        let native_plan = match schedule {
            RfftSchedule::Default => NativeRfftPlan::new_with_max_order(
                order,
                max_lanes,
                tuning.native_rfft_max_order::<F>(),
            ),
            RfftSchedule::NativeRfft => NativeRfftPlan::new_with_max_order(order, max_lanes, 16),
            RfftSchedule::CfftBacked => None,
        };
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
        let schedule_name = if native_plan.is_some() {
            "native-rfft"
        } else {
            "cfft-backed"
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
            schedule_name,
        })
    }

    /// Returns the human-readable identifier of the internal execution schedule selected for this plan.
    #[inline]
    pub fn selected_schedule_name(&self) -> &'static str {
        self.schedule_name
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
