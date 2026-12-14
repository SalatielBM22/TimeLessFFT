// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Interleaved `[re0, im0, re1, im1, ...]` (`&[F]`) entrypoints for `Cfft` and `Rfft` (#42).
//!
//! The interleaved layout is bit-for-bit the memory image of `&[Complex<F>]`, so these run the
//! same kernels as the `*_aos` methods (zero copies) for C/FFI buffers and raw `[re, im]` pairs.

use super::{Cfft, FloatSimdSealed, Rfft};
use crate::error::{FftError, check_len, panic_fft_error};
use crate::types::{ComplexIn, ComplexOut, Float};

impl<F: Float + FloatSimdSealed> Cfft<F> {
    /// Fallible forward CFFT on interleaved buffers (`2 * size` scalars each).
    pub fn try_forward_interleaved(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        let len = 2 * self.size();
        check_len("input", input.len(), len)?;
        check_len("output", output.len(), len)?;
        self.run::<true>(
            ComplexIn::Interleaved(&input[..len]),
            ComplexOut::Interleaved(&mut output[..len]),
        );
        Ok(())
    }

    /// Forward CFFT on interleaved buffers (`2 * size` scalars each).
    pub fn forward_interleaved(&mut self, input: &[F], output: &mut [F]) {
        self.try_forward_interleaved(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward CFFT on interleaved buffers (`2 * size` scalars each, unnormalized).
    pub fn try_backward_interleaved(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        let len = 2 * self.size();
        check_len("input", input.len(), len)?;
        check_len("output", output.len(), len)?;
        self.run::<false>(
            ComplexIn::Interleaved(&input[..len]),
            ComplexOut::Interleaved(&mut output[..len]),
        );
        Ok(())
    }

    /// Backward CFFT on interleaved buffers (`2 * size` scalars each, unnormalized).
    pub fn backward_interleaved(&mut self, input: &[F], output: &mut [F]) {
        self.try_backward_interleaved(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward CFFT on interleaved buffers (`output *= 1 / size`, an exact
    /// dyadic scale).
    pub fn try_backward_interleaved_normalized(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        self.try_backward_interleaved(input, output)?;
        let n = self.size();
        if n > 1 {
            let scale = F::from_f64(1.0 / (n as f64));
            F::dispatch_scale_slice(self.level(), &mut output[..2 * n], scale);
        }
        Ok(())
    }

    /// Normalized backward CFFT on interleaved buffers (`output *= 1 / size`).
    pub fn backward_interleaved_normalized(&mut self, input: &[F], output: &mut [F]) {
        self.try_backward_interleaved_normalized(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }
}

impl<F: Float + FloatSimdSealed> Rfft<F> {
    /// Fallible forward RFFT: real input (`size`) -> interleaved spectrum (`2 * (size / 2 + 1)`
    /// scalars). The imaginary slots of DC (`[1]`) and Nyquist (`[size + 1]`) are written as `0`.
    pub fn try_forward_interleaved(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        let len = 2 * self.spectrum_size();
        check_len("input", input.len(), self.size())?;
        check_len("output", output.len(), len)?;
        self.forward_layout(input, ComplexOut::Interleaved(&mut output[..len]));
        Ok(())
    }

    /// Forward RFFT: real input (`size`) -> interleaved spectrum (`2 * (size / 2 + 1)` scalars).
    pub fn forward_interleaved(&mut self, input: &[F], output: &mut [F]) {
        self.try_forward_interleaved(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward RFFT: interleaved spectrum (`2 * (size / 2 + 1)` scalars) -> real
    /// output (`size`, unnormalized). The imaginary slots of DC and Nyquist are ignored.
    pub fn try_backward_interleaved(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        let len = 2 * self.spectrum_size();
        check_len("input", input.len(), len)?;
        check_len("output", output.len(), self.size())?;
        self.backward_layout(ComplexIn::Interleaved(&input[..len]), output);
        Ok(())
    }

    /// Backward RFFT: interleaved spectrum (`2 * (size / 2 + 1)` scalars) -> real output (`size`).
    pub fn backward_interleaved(&mut self, input: &[F], output: &mut [F]) {
        self.try_backward_interleaved(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward RFFT on an interleaved spectrum (`output *= 2 / size`, exact
    /// dyadic), so `backward_interleaved_normalized(forward_interleaved(x)) == x`.
    pub fn try_backward_interleaved_normalized(
        &mut self,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), FftError> {
        self.try_backward_interleaved(input, output)?;
        self.scale_backward_output(output);
        Ok(())
    }

    /// Normalized backward RFFT on an interleaved spectrum (`output *= 2 / size`).
    pub fn backward_interleaved_normalized(&mut self, input: &[F], output: &mut [F]) {
        self.try_backward_interleaved_normalized(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }
}
