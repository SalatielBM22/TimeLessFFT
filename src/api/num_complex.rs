// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Zero-copy `num_complex::Complex<f32/f64>` entrypoints (feature `num-complex`, #42).
//!
//! `&[num_complex::Complex<F>]` is reinterpreted as interleaved `&[F]` with
//! `bytemuck::try_cast_slice` (no copy, no `unsafe` in this crate, no panic path) and runs the
//! interleaved kernels. Lengths are validated in complex elements, like the `*_aos` methods.

use num_complex::Complex as NumComplex;

use super::{Cfft, FloatSimdSealed, Rfft};
use crate::error::{FftError, check_len, panic_fft_error};
use crate::spectrum::UnorderedSpectrum;
use crate::types::Float;

impl<F: Float + FloatSimdSealed> Cfft<F> {
    /// Fallible forward CFFT on `num_complex` buffers (`size` elements each), zero-copy.
    pub fn try_forward_num_complex(
        &mut self,
        input: &[NumComplex<F>],
        output: &mut [NumComplex<F>],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.size())?;
        check_len("output", output.len(), self.size())?;
        self.try_forward_interleaved(
            F::num_complex_as_flat(input),
            F::num_complex_as_flat_mut(output),
        )
    }

    /// Forward CFFT on `num_complex` buffers (`size` elements each), zero-copy.
    pub fn forward_num_complex(&mut self, input: &[NumComplex<F>], output: &mut [NumComplex<F>]) {
        self.try_forward_num_complex(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward CFFT on `num_complex` buffers (`size` elements each, unnormalized).
    pub fn try_backward_num_complex(
        &mut self,
        input: &[NumComplex<F>],
        output: &mut [NumComplex<F>],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.size())?;
        check_len("output", output.len(), self.size())?;
        self.try_backward_interleaved(
            F::num_complex_as_flat(input),
            F::num_complex_as_flat_mut(output),
        )
    }

    /// Backward CFFT on `num_complex` buffers (`size` elements each, unnormalized).
    pub fn backward_num_complex(&mut self, input: &[NumComplex<F>], output: &mut [NumComplex<F>]) {
        self.try_backward_num_complex(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward CFFT on `num_complex` buffers (`output *= 1 / size`).
    pub fn try_backward_num_complex_normalized(
        &mut self,
        input: &[NumComplex<F>],
        output: &mut [NumComplex<F>],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.size())?;
        check_len("output", output.len(), self.size())?;
        self.try_backward_interleaved_normalized(
            F::num_complex_as_flat(input),
            F::num_complex_as_flat_mut(output),
        )
    }

    /// Normalized backward CFFT on `num_complex` buffers (`output *= 1 / size`).
    pub fn backward_num_complex_normalized(
        &mut self,
        input: &[NumComplex<F>],
        output: &mut [NumComplex<F>],
    ) {
        self.try_backward_num_complex_normalized(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }
}

impl<F: Float + FloatSimdSealed> Rfft<F> {
    /// Fallible forward RFFT: real input (`size`) -> `num_complex` spectrum (`size / 2 + 1`),
    /// zero-copy. DC and Nyquist are written with a zero imaginary part.
    pub fn try_forward_num_complex(
        &mut self,
        input: &[F],
        output: &mut [NumComplex<F>],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.size())?;
        check_len("output", output.len(), self.spectrum_size())?;
        self.try_forward_interleaved(input, F::num_complex_as_flat_mut(output))
    }

    /// Forward RFFT: real input (`size`) -> `num_complex` spectrum (`size / 2 + 1`), zero-copy.
    pub fn forward_num_complex(&mut self, input: &[F], output: &mut [NumComplex<F>]) {
        self.try_forward_num_complex(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible backward RFFT: `num_complex` spectrum (`size / 2 + 1`) -> real output (`size`,
    /// unnormalized). The imaginary parts of DC and Nyquist are ignored.
    pub fn try_backward_num_complex(
        &mut self,
        input: &[NumComplex<F>],
        output: &mut [F],
    ) -> Result<(), FftError> {
        check_len("input", input.len(), self.spectrum_size())?;
        check_len("output", output.len(), self.size())?;
        self.try_backward_interleaved(F::num_complex_as_flat(input), output)
    }

    /// Backward RFFT: `num_complex` spectrum (`size / 2 + 1`) -> real output (`size`).
    pub fn backward_num_complex(&mut self, input: &[NumComplex<F>], output: &mut [F]) {
        self.try_backward_num_complex(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Fallible normalized backward RFFT from a `num_complex` spectrum (`output *= 2 / size`).
    pub fn try_backward_num_complex_normalized(
        &mut self,
        input: &[NumComplex<F>],
        output: &mut [F],
    ) -> Result<(), FftError> {
        self.try_backward_num_complex(input, output)?;
        self.scale_backward_output(output);
        Ok(())
    }

    /// Normalized backward RFFT from a `num_complex` spectrum (`output *= 2 / size`).
    pub fn backward_num_complex_normalized(&mut self, input: &[NumComplex<F>], output: &mut [F]) {
        self.try_backward_num_complex_normalized(input, output)
            .unwrap_or_else(|e| panic_fft_error(e));
    }

    /// Convert a plan-tagged [`UnorderedSpectrum<F>`] into an ordered Hermitian `num_complex`
    /// spectrum (`size / 2 + 1` bins, matching [`Rfft::forward_num_complex`]). Zero allocations.
    pub fn try_unordered_to_ordered_num_complex(
        &self,
        spec: &UnorderedSpectrum<F>,
        output: &mut [NumComplex<F>],
    ) -> Result<(), FftError> {
        let pairs = F::num_complex_as_flat_mut(output).as_chunks_mut::<2>().0;
        self.unordered_to_ordered_pairs(spec, pairs)
    }

    /// Convert an ordered Hermitian `num_complex` spectrum (`size / 2 + 1` bins) into a
    /// plan-tagged [`UnorderedSpectrum<F>`]; the imaginary parts of DC and Nyquist are ignored.
    pub fn try_ordered_num_complex_to_unordered(
        &self,
        input: &[NumComplex<F>],
        spec: &mut UnorderedSpectrum<F>,
    ) -> Result<(), FftError> {
        let pairs = F::num_complex_as_flat(input).as_chunks::<2>().0;
        self.ordered_pairs_to_unordered(pairs, spec)
    }
}
