// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Unordered frequency-domain `Rfft` operations, normalized backward variants,
//! and bidirectional `UnorderedSpectrum<F>` <-> ordered Hermitian spectrum bridges.

use super::{FloatSimdSealed, Rfft};
use crate::error::{FftError, check_len, panic_fft_error};
use crate::kernels::rfft_native::{
    fallback_ordered_aos_to_unordered, fallback_ordered_soa_to_unordered,
    fallback_unordered_to_ordered_aos, fallback_unordered_to_ordered_soa,
    native_ordered_aos_to_unordered, native_ordered_soa_to_unordered,
    native_unordered_to_ordered_aos, native_unordered_to_ordered_soa,
};
use crate::simd::{ComplexSlot, level_uses_256};
use crate::spectrum::UnorderedSpectrum;
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

impl<F: Float> Rfft<F>
where
    F: FloatSimdSealed,
{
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
    ///   (order and SIMD [`fearless_simd::Level`]). Do not mix unordered buffers across different plans.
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
    ///
    /// The unnormalized round trip is `backward_unordered(forward_unordered(x)) == (size / 2) * x`,
    /// so `scaling = 1.0` on raw spectra gives output `size / 2` times too large (not a
    /// `-6.02 dB` error). Fastest FDL pattern: pre-scale each IR partition spectrum once at load
    /// time by `2.0 / size` (an exact power of two) and pass `scaling = 1.0`, which selects a
    /// 4-FMA kernel per complex vector instead of 4 FMA + 2 MUL.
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

    /// Fallible normalized backward RFFT from the opaque unordered layout (`size` floats)
    /// to real output (`size`), scaling by `2 / size` (exact dyadic power of two) so
    /// `backward_unordered_normalized(forward_unordered(x)) == x`.
    pub fn try_backward_unordered_normalized(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        self.try_backward_unordered(input, output)?;
        let n = self.rfft_size;
        if n > 2 {
            let scale = F::from_f64(2.0 / (n as f64));
            F::dispatch_scale_slice(self.level, &mut output[..n], scale);
        }
        Ok(())
    }

    /// Normalized backward RFFT from the opaque unordered layout (`size` floats) to real output (`size`).
    pub fn backward_unordered_normalized(&mut self, input: &[F], output: &mut [F]) {
        self.try_backward_unordered_normalized(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Plan-checked normalized backward unordered RFFT from a typed [`UnorderedSpectrum<F>`]
    /// (`output *= 2 / size`, exact dyadic power of two).
    pub fn try_backward_unordered_from_normalized(
        &mut self,
        spectrum: &UnorderedSpectrum<F>,
        output: &mut [F],
    ) -> Result<(), FftError> {
        self.check_spectrum(spectrum)?;
        self.try_backward_unordered_normalized(&spectrum.data, output)
    }

    /// Convert a plan-tagged [`UnorderedSpectrum<F>`] into an ordered Hermitian AoS spectrum
    /// (`size / 2 + 1` complex bins, matching [`Rfft::forward_aos`]).
    ///
    /// Validates plan `(order, layout_id)` via [`FftError::IncompatibleSpectrum`] and output
    /// length via [`FftError::LengthMismatch`]. Zero allocations.
    pub fn try_unordered_to_ordered_aos(
        &self,
        spec: &UnorderedSpectrum<F>,
        output: &mut [Complex<F>],
    ) -> Result<(), FftError> {
        self.unordered_to_ordered_pairs(spec, output)
    }

    /// [`Rfft::try_unordered_to_ordered_aos`] for any array-of-pairs bin type (`Complex<F>`,
    /// interleaved `[F; 2]`); `output.len()` counts bins.
    pub(super) fn unordered_to_ordered_pairs<T: ComplexSlot<F>>(
        &self,
        spec: &UnorderedSpectrum<F>,
        output: &mut [T],
    ) -> Result<(), FftError> {
        self.check_spectrum(spec)?;
        check_len("spectrum", spec.data.len(), self.rfft_size)?;
        check_len("output", output.len(), self.spectrum_size())?;
        if let Some(ref plan) = self.native_plan {
            native_unordered_to_ordered_aos(self.order(), plan.last_lanes, &spec.data, output);
        } else {
            fallback_unordered_to_ordered_aos(self.rfft_size, &spec.data, output);
        }
        Ok(())
    }

    /// Convert an ordered Hermitian AoS spectrum (`size / 2 + 1` complex bins) into a
    /// plan-tagged [`UnorderedSpectrum<F>`] for fast unordered convolution or inverse RFFT.
    ///
    /// DC (`input[0]`) and Nyquist (`input[size / 2]`) are purely real in Hermitian RFFT
    /// spectra; their imaginary parts are ignored. Zero allocations.
    pub fn try_ordered_aos_to_unordered(
        &self,
        input: &[Complex<F>],
        spec: &mut UnorderedSpectrum<F>,
    ) -> Result<(), FftError> {
        self.ordered_pairs_to_unordered(input, spec)
    }

    /// [`Rfft::try_ordered_aos_to_unordered`] for any array-of-pairs bin type; `input.len()`
    /// counts bins and the imaginary parts of DC and Nyquist are ignored.
    pub(super) fn ordered_pairs_to_unordered<T: ComplexSlot<F>>(
        &self,
        input: &[T],
        spec: &mut UnorderedSpectrum<F>,
    ) -> Result<(), FftError> {
        self.check_spectrum(spec)?;
        check_len("input", input.len(), self.spectrum_size())?;
        check_len("spectrum", spec.data.len(), self.rfft_size)?;
        if let Some(ref plan) = self.native_plan {
            native_ordered_aos_to_unordered(self.order(), plan.last_lanes, input, &mut spec.data);
        } else {
            fallback_ordered_aos_to_unordered(self.rfft_size, input, &mut spec.data);
        }
        Ok(())
    }

    /// Convert a plan-tagged [`UnorderedSpectrum<F>`] into an ordered Hermitian SoA spectrum
    /// (`size / 2 + 1` bins each in `out_re` and `out_im`, matching [`Rfft::forward_soa`]).
    /// Zero allocations.
    pub fn try_unordered_to_ordered_soa(
        &self,
        spec: &UnorderedSpectrum<F>,
        out_re: &mut [F],
        out_im: &mut [F],
    ) -> Result<(), FftError> {
        self.check_spectrum(spec)?;
        check_len("spectrum", spec.data.len(), self.rfft_size)?;
        check_len("out_re", out_re.len(), self.spectrum_size())?;
        check_len("out_im", out_im.len(), self.spectrum_size())?;
        if let Some(ref plan) = self.native_plan {
            native_unordered_to_ordered_soa(
                self.order(),
                plan.last_lanes,
                &spec.data,
                out_re,
                out_im,
            );
        } else {
            fallback_unordered_to_ordered_soa(self.rfft_size, &spec.data, out_re, out_im);
        }
        Ok(())
    }

    /// Convert an ordered Hermitian SoA spectrum (`size / 2 + 1` bins each) into a
    /// plan-tagged [`UnorderedSpectrum<F>`]. Zero allocations.
    pub fn try_ordered_soa_to_unordered(
        &self,
        in_re: &[F],
        in_im: &[F],
        spec: &mut UnorderedSpectrum<F>,
    ) -> Result<(), FftError> {
        self.check_spectrum(spec)?;
        check_len("in_re", in_re.len(), self.spectrum_size())?;
        check_len("in_im", in_im.len(), self.spectrum_size())?;
        check_len("spectrum", spec.data.len(), self.rfft_size)?;
        if let Some(ref plan) = self.native_plan {
            native_ordered_soa_to_unordered(
                self.order(),
                plan.last_lanes,
                in_re,
                in_im,
                &mut spec.data,
            );
        } else {
            fallback_ordered_soa_to_unordered(self.rfft_size, in_re, in_im, &mut spec.data);
        }
        Ok(())
    }
}
