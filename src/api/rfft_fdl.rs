// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Ordered Hermitian frequency-domain multiply-accumulate on [`Rfft`] for multi-partition
//! FDL / UPOLS convolution engines that keep the `size / 2 + 1` bin layout.

use super::{FloatSimdSealed, Rfft};
use crate::error::{FftError, check_len, panic_fft_error};
use crate::types::Float;

impl<F: Float> Rfft<F>
where
    F: FloatSimdSealed,
{
    /// Fallible ordered Hermitian SoA multiply-accumulate for multi-partition FDL / UPOLS:
    /// `acc[k] += a[k] * b[k] * scaling` for `k = 0..=size / 2`.
    ///
    /// All six slices must hold at least [`Rfft::spectrum_size`] (`size / 2 + 1`) elements.
    /// DC (`k = 0`) and Nyquist (`k = size / 2`) are treated as purely real: `a_im` / `b_im`
    /// are never read there and `acc_im[0]`, `acc_im[size / 2]` are set to `0`, so `NaN` or
    /// `Inf` in those unused slots never reach the output. Zero allocations.
    ///
    /// Scaling convention: [`Rfft::backward_soa`] is unnormalized
    /// (`backward_soa(forward_soa(x)) == (size / 2) * x`), so `scaling = 2.0 / size` yields
    /// unitary circular convolution; passing `1.0` instead gives output `size / 2` times too
    /// large, not `-6.02 dB` off. For the fastest FDL loop, pre-scale each IR partition
    /// spectrum `b` once at load time by `2.0 / size` (exact power of two) and pass
    /// `scaling = 1.0`: that selects a 4-FMA kernel per complex vector instead of 4 FMA + 2 MUL.
    #[allow(clippy::too_many_arguments)]
    pub fn try_zconvolve_accumulate_soa(
        &self,
        a_re: &[F],
        a_im: &[F],
        b_re: &[F],
        b_im: &[F],
        acc_re: &mut [F],
        acc_im: &mut [F],
        scaling: F,
    ) -> Result<(), FftError> {
        let len = self.spectrum_size();
        check_len("a_re", a_re.len(), len)?;
        check_len("a_im", a_im.len(), len)?;
        check_len("b_re", b_re.len(), len)?;
        check_len("b_im", b_im.len(), len)?;
        check_len("acc_re", acc_re.len(), len)?;
        check_len("acc_im", acc_im.len(), len)?;
        F::dispatch_zconvolve_accumulate_ordered_soa(
            self.level,
            len - 1,
            (a_re, a_im),
            (b_re, b_im),
            acc_re,
            acc_im,
            scaling,
        );
        Ok(())
    }

    /// Ordered Hermitian SoA multiply-accumulate (see [`Rfft::try_zconvolve_accumulate_soa`]).
    #[allow(clippy::too_many_arguments)]
    pub fn zconvolve_accumulate_soa(
        &self,
        a_re: &[F],
        a_im: &[F],
        b_re: &[F],
        b_im: &[F],
        acc_re: &mut [F],
        acc_im: &mut [F],
        scaling: F,
    ) {
        self.try_zconvolve_accumulate_soa(a_re, a_im, b_re, b_im, acc_re, acc_im, scaling)
            .unwrap_or_else(|e| panic_fft_error(e));
    }
}
