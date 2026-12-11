// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Plan-tagged wrapper for opaque unordered RFFT frequency-domain buffers.

use alloc::vec;
use alloc::vec::Vec;

use crate::types::Float;

/// Opaque, plan-tagged frequency-domain buffer for unordered [`crate::Rfft`] convolution.
///
/// Allocate outside real-time audio callbacks via [`crate::Rfft::alloc_unordered_spectrum`]
/// and reuse across blocks with [`UnorderedSpectrum::clear`],
/// [`crate::Rfft::try_forward_unordered_into`],
/// [`crate::Rfft::try_zconvolve_accumulate_typed`], and
/// [`crate::Rfft::try_backward_unordered_from`].
///
/// Tagging each buffer with `(order, layout_id)` prevents silent corruption from
/// accidentally mixing unordered spectra produced by incompatible transform orders
/// or SIMD backends.
#[derive(Debug, Clone)]
pub struct UnorderedSpectrum<F: Float> {
    pub(crate) data: Vec<F>,
    pub(crate) order: usize,
    pub(crate) layout_id: u8,
}

impl<F: Float> UnorderedSpectrum<F> {
    pub(crate) fn new(order: usize, layout_id: u8) -> Self {
        let len = 1usize << order;
        Self {
            data: vec![F::ZERO; len],
            order,
            layout_id,
        }
    }

    /// Transform order (`size == 1 << order`).
    #[inline]
    pub fn order(&self) -> usize {
        self.order
    }

    /// Transform size (`1 << order`), matching the number of stored scalar elements.
    #[inline]
    pub fn size(&self) -> usize {
        1usize << self.order
    }

    /// Number of scalar elements stored in the underlying buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the underlying buffer has length zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Zeroes all elements in place without deallocating (real-time safe).
    #[inline]
    pub fn clear(&mut self) {
        self.data.fill(F::ZERO);
    }

    /// Shared view of the underlying opaque frequency-domain buffer.
    #[inline]
    pub fn as_slice(&self) -> &[F] {
        &self.data
    }

    /// Mutable view of the underlying opaque frequency-domain buffer.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [F] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use crate::{FftError, Rfft};

    #[test]
    fn test_incompatible_layout_id_same_order() {
        let mut rfft = Rfft::<f32>::try_new(8).unwrap();
        let mut spec = rfft.alloc_unordered_spectrum();
        let expected_layout = spec.layout_id;
        spec.layout_id ^= 0x01;
        let bad_layout = spec.layout_id;
        let mut out = alloc::vec![0.0f32; rfft.size()];
        assert_eq!(
            rfft.try_backward_unordered_from(&spec, &mut out),
            Err(FftError::IncompatibleSpectrum {
                expected_order: 8,
                actual_order: 8,
                expected_layout,
                actual_layout: bad_layout,
            })
        );
    }
}
