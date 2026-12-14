// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! One complex bin of an ordered spectrum in either array-of-pairs layout: `Complex<F>` (`AoS`)
//! or `[F; 2]` (an interleaved `&[F]` viewed through `as_chunks::<2>()`), so a single kernel
//! body serves both `ComplexIn`/`ComplexOut::AoS` and `::Interleaved` with zero copies (#42).

use fearless_simd::Simd;

use super::SimdVec;
use crate::types::{Complex, Float};

pub(crate) trait ComplexSlot<F: Float>: Copy {
    fn to_complex(self) -> Complex<F>;
    fn from_complex(c: Complex<F>) -> Self;
    /// `(re, im)` vectors of `V::LANES` consecutive bins (`(im, re)` when `!IS_FORWARD`).
    fn load_vec<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(simd: S, s: &[Self]) -> (V, V);
    /// Store `V::LANES` consecutive bins from `(re, im)` vectors (`(im, re)` when `!IS_FORWARD`).
    fn store_vec<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(re: V, im: V, s: &mut [Self]);
}

impl<F: Float> ComplexSlot<F> for Complex<F> {
    #[inline(always)]
    fn to_complex(self) -> Complex<F> {
        self
    }

    #[inline(always)]
    fn from_complex(c: Complex<F>) -> Self {
        c
    }

    #[inline(always)]
    fn load_vec<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(simd: S, s: &[Self]) -> (V, V) {
        V::load_aos_slice::<IS_FORWARD>(simd, s)
    }

    #[inline(always)]
    fn store_vec<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(re: V, im: V, s: &mut [Self]) {
        re.store_aos_slice::<IS_FORWARD>(im, s);
    }
}

impl<F: Float> ComplexSlot<F> for [F; 2] {
    #[inline(always)]
    fn to_complex(self) -> Complex<F> {
        Complex::new(self[0], self[1])
    }

    #[inline(always)]
    fn from_complex(c: Complex<F>) -> Self {
        [c.re, c.im]
    }

    #[inline(always)]
    fn load_vec<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(simd: S, s: &[Self]) -> (V, V) {
        V::load_interleaved_slice::<IS_FORWARD>(simd, s.as_flattened())
    }

    #[inline(always)]
    fn store_vec<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(re: V, im: V, s: &mut [Self]) {
        re.store_interleaved_slice::<IS_FORWARD>(im, s.as_flattened_mut());
    }
}

/// `V::load_slots` / `v.store_slots` for any [`ComplexSlot`] slice (forward order).
pub(crate) trait SlotVec<S: Simd, F: Float>: SimdVec<S, F> {
    #[inline(always)]
    fn load_slots<T: ComplexSlot<F>>(simd: S, s: &[T]) -> (Self, Self) {
        T::load_vec::<true, S, Self>(simd, s)
    }

    #[inline(always)]
    fn store_slots<T: ComplexSlot<F>>(self, im: Self, s: &mut [T]) {
        T::store_vec::<true, S, Self>(self, im, s);
    }

    /// [`SimdVec::load_aos_slice`] for any [`ComplexSlot`] slice.
    #[inline(always)]
    fn load_slots_dir<const IS_FORWARD: bool, T: ComplexSlot<F>>(simd: S, s: &[T]) -> (Self, Self) {
        T::load_vec::<IS_FORWARD, S, Self>(simd, s)
    }

    /// [`SimdVec::store_aos_slice`] for any [`ComplexSlot`] slice.
    #[inline(always)]
    fn store_slots_dir<const IS_FORWARD: bool, T: ComplexSlot<F>>(self, im: Self, s: &mut [T]) {
        T::store_vec::<IS_FORWARD, S, Self>(self, im, s);
    }
}

impl<S: Simd, F: Float, V: SimdVec<S, F>> SlotVec<S, F> for V {}
