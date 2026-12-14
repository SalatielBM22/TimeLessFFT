// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Core scalar, complex, and layout types for `timeless-fft`.

use core::ops::{Add, Mul, Neg, Sub};

/// Complex number in Array-of-Structures (AoS) layout (`[re, im]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex<F> {
    pub re: F,
    pub im: F,
}

impl<F> Complex<F> {
    #[inline(always)]
    pub const fn new(re: F, im: F) -> Self {
        Self { re, im }
    }
}

impl<F: Float> Complex<F> {
    /// Complex conjugate `re - i * im`.
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Multiplication by `i`: `(re + i * im) * i = -im + i * re` (exact: swap and negate).
    #[inline(always)]
    pub fn mul_i(self) -> Self {
        Self::new(-self.im, self.re)
    }

    /// Multiplication by `-i`: `(re + i * im) * (-i) = im - i * re` (exact: swap and negate).
    #[inline(always)]
    pub fn mul_neg_i(self) -> Self {
        Self::new(self.im, -self.re)
    }

    /// Squared magnitude `re * re + im * im` (no square root, no overflow scaling).
    #[inline(always)]
    pub fn norm_sqr(self) -> F {
        self.re * self.re + self.im * self.im
    }
}

impl<F> From<[F; 2]> for Complex<F> {
    #[inline(always)]
    fn from([re, im]: [F; 2]) -> Self {
        Self { re, im }
    }
}

impl<F> From<(F, F)> for Complex<F> {
    #[inline(always)]
    fn from((re, im): (F, F)) -> Self {
        Self { re, im }
    }
}

// Concrete impls: a generic `impl<F> From<Complex<F>> for [F; 2]` leaves `F` uncovered (E0210).
macro_rules! impl_complex_into {
    ($($f:ty),*) => {$(
        impl From<Complex<$f>> for [$f; 2] {
            #[inline(always)]
            fn from(c: Complex<$f>) -> Self {
                [c.re, c.im]
            }
        }

        impl From<Complex<$f>> for ($f, $f) {
            #[inline(always)]
            fn from(c: Complex<$f>) -> Self {
                (c.re, c.im)
            }
        }

        #[cfg(feature = "num-complex")]
        impl From<num_complex::Complex<$f>> for Complex<$f> {
            #[inline(always)]
            fn from(c: num_complex::Complex<$f>) -> Self {
                Self::new(c.re, c.im)
            }
        }

        #[cfg(feature = "num-complex")]
        impl From<Complex<$f>> for num_complex::Complex<$f> {
            #[inline(always)]
            fn from(c: Complex<$f>) -> Self {
                Self::new(c.re, c.im)
            }
        }
    )*};
}
impl_complex_into!(f32, f64);

/// Read-only complex buffer view supporting both AoS and SoA layouts.
#[derive(Copy, Clone)]
pub enum ComplexIn<'a, F> {
    /// Interleaved complex samples (`&[Complex<F>]`).
    AoS(&'a [Complex<F>]),
    /// Split real and imaginary planes (`(&[F], &[F])`).
    SoA(&'a [F], &'a [F]),
    /// Interleaved raw real/imag pairs (`&[F]` of length `2 * n`), used by RFFT.
    Interleaved(&'a [F]),
}

impl<'a, F: Copy> ComplexIn<'a, F> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::AoS(s) => s.len(),
            Self::SoA(re, im) => re.len().min(im.len()),
            Self::Interleaved(s) => s.len() / 2,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn load_scalar<const IS_FORWARD: bool>(&self, idx: usize) -> (F, F) {
        match self {
            Self::AoS(s) => {
                let c = s[idx];
                if IS_FORWARD {
                    (c.re, c.im)
                } else {
                    (c.im, c.re)
                }
            }
            Self::SoA(re, im) => {
                if IS_FORWARD {
                    (re[idx], im[idx])
                } else {
                    (im[idx], re[idx])
                }
            }
            Self::Interleaved(s) => {
                let base = idx * 2;
                if IS_FORWARD {
                    (s[base], s[base + 1])
                } else {
                    (s[base + 1], s[base])
                }
            }
        }
    }
}

/// Mutable complex buffer view supporting both AoS and SoA layouts.
pub enum ComplexOut<'a, F> {
    /// Interleaved complex samples (`&mut [Complex<F>]`).
    AoS(&'a mut [Complex<F>]),
    /// Split real and imaginary planes (`(&mut [F], &mut [F])`).
    SoA(&'a mut [F], &'a mut [F]),
    /// Interleaved raw real/imag pairs (`&mut [F]` of length `2 * n`), used by RFFT.
    Interleaved(&'a mut [F]),
}

impl<'a, F: Copy> ComplexOut<'a, F> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::AoS(s) => s.len(),
            Self::SoA(re, im) => re.len().min(im.len()),
            Self::Interleaved(s) => s.len() / 2,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn load_scalar<const IS_FORWARD: bool>(&self, idx: usize) -> (F, F) {
        match self {
            Self::AoS(s) => {
                let c = s[idx];
                if IS_FORWARD {
                    (c.re, c.im)
                } else {
                    (c.im, c.re)
                }
            }
            Self::SoA(re, im) => {
                if IS_FORWARD {
                    (re[idx], im[idx])
                } else {
                    (im[idx], re[idx])
                }
            }
            Self::Interleaved(s) => {
                let base = idx * 2;
                if IS_FORWARD {
                    (s[base], s[base + 1])
                } else {
                    (s[base + 1], s[base])
                }
            }
        }
    }

    #[inline(always)]
    pub fn store_scalar<const IS_FORWARD: bool>(&mut self, idx: usize, r: F, i: F) {
        let (o0, o1) = if IS_FORWARD { (r, i) } else { (i, r) };
        match self {
            Self::AoS(s) => {
                s[idx] = Complex::new(o0, o1);
            }
            Self::SoA(re, im) => {
                re[idx] = o0;
                im[idx] = o1;
            }
            Self::Interleaved(s) => {
                let base = idx * 2;
                s[base] = o0;
                s[base + 1] = o1;
            }
        }
    }
}

impl<'a, F> ComplexOut<'a, F> {
    /// `len` bins from bin `start` as a sub-view, or `None` if out of range (never panics).
    #[inline(always)]
    pub(crate) fn sub_mut(&mut self, start: usize, len: usize) -> Option<ComplexOut<'_, F>> {
        let end = start.checked_add(len)?;
        Some(match self {
            Self::AoS(s) => ComplexOut::AoS(s.get_mut(start..end)?),
            Self::SoA(re, im) => ComplexOut::SoA(re.get_mut(start..end)?, im.get_mut(start..end)?),
            Self::Interleaved(s) => {
                ComplexOut::Interleaved(s.get_mut(start.checked_mul(2)?..end.checked_mul(2)?)?)
            }
        })
    }

    /// Reborrows the view for a shorter lifetime.
    #[inline(always)]
    pub(crate) fn reborrow(&mut self) -> ComplexOut<'_, F> {
        match self {
            Self::AoS(s) => ComplexOut::AoS(s),
            Self::SoA(re, im) => ComplexOut::SoA(re, im),
            Self::Interleaved(s) => ComplexOut::Interleaved(s),
        }
    }

    /// Disjoint sub-views of exactly `bins` bins each (remainder dropped), like `chunks_exact_mut`.
    /// `bins` is clamped to at least 1, so this never panics.
    #[inline(always)]
    pub(crate) fn into_chunks_exact(self, bins: usize) -> ComplexOutChunks<'a, F> {
        let bins = bins.max(1);
        match self {
            Self::AoS(s) => ComplexOutChunks::AoS(s.chunks_exact_mut(bins)),
            Self::SoA(re, im) => {
                ComplexOutChunks::SoA(re.chunks_exact_mut(bins), im.chunks_exact_mut(bins))
            }
            Self::Interleaved(s) => {
                ComplexOutChunks::Interleaved(s.chunks_exact_mut((2 * bins).max(2)))
            }
        }
    }

    /// [`Self::into_chunks_exact`] on a reborrow.
    #[inline(always)]
    pub(crate) fn chunks_exact_mut(&mut self, bins: usize) -> ComplexOutChunks<'_, F> {
        self.reborrow().into_chunks_exact(bins)
    }
}

/// Iterator of [`ComplexOut::into_chunks_exact`].
pub(crate) enum ComplexOutChunks<'a, F> {
    AoS(core::slice::ChunksExactMut<'a, Complex<F>>),
    SoA(
        core::slice::ChunksExactMut<'a, F>,
        core::slice::ChunksExactMut<'a, F>,
    ),
    Interleaved(core::slice::ChunksExactMut<'a, F>),
}

impl<'a, F> Iterator for ComplexOutChunks<'a, F> {
    type Item = ComplexOut<'a, F>;

    #[inline(always)]
    fn next(&mut self) -> Option<ComplexOut<'a, F>> {
        match self {
            Self::AoS(it) => it.next().map(ComplexOut::AoS),
            Self::SoA(re, im) => Some(ComplexOut::SoA(re.next()?, im.next()?)),
            Self::Interleaved(it) => it.next().map(ComplexOut::Interleaved),
        }
    }
}

pub(crate) mod sealed {
    use super::Complex;

    pub trait Sealed: Sized {
        #[inline(always)]
        fn as_complex_f32_slice(_s: &[Complex<Self>]) -> Option<&[Complex<f32>]> {
            None
        }

        #[inline(always)]
        fn as_complex_f32_slice_mut(_s: &mut [Complex<Self>]) -> Option<&mut [Complex<f32>]> {
            None
        }

        #[inline(always)]
        fn as_f32_slice(_s: &[Self]) -> Option<&[f32]> {
            None
        }

        #[inline(always)]
        fn as_f32_slice_mut(_s: &mut [Self]) -> Option<&mut [f32]> {
            None
        }

        /// Zero-copy interleaved `[re, im, ...]` view of a `num_complex` slice.
        #[cfg(feature = "num-complex")]
        fn num_complex_as_flat(s: &[num_complex::Complex<Self>]) -> &[Self];

        /// Zero-copy mutable interleaved view of a `num_complex` slice.
        #[cfg(feature = "num-complex")]
        fn num_complex_as_flat_mut(s: &mut [num_complex::Complex<Self>]) -> &mut [Self];
    }

    // `Complex<F> -> F` never fails (`align_of::<F>()` and `size_of::<F>()` divide those of
    // `Complex<F>`); an impossible error degrades to an empty view, i.e. a `LengthMismatch`.
    macro_rules! impl_num_complex_views {
        () => {
            #[cfg(feature = "num-complex")]
            #[inline(always)]
            fn num_complex_as_flat(s: &[num_complex::Complex<Self>]) -> &[Self] {
                bytemuck::try_cast_slice(s).unwrap_or_default()
            }

            #[cfg(feature = "num-complex")]
            #[inline(always)]
            fn num_complex_as_flat_mut(s: &mut [num_complex::Complex<Self>]) -> &mut [Self] {
                bytemuck::try_cast_slice_mut(s).unwrap_or_default()
            }
        };
    }

    impl Sealed for f32 {
        impl_num_complex_views!();

        #[inline(always)]
        fn as_f32_slice(s: &[Self]) -> Option<&[f32]> {
            Some(s)
        }

        #[inline(always)]
        fn as_f32_slice_mut(s: &mut [Self]) -> Option<&mut [f32]> {
            Some(s)
        }

        #[inline(always)]
        fn as_complex_f32_slice(s: &[Complex<Self>]) -> Option<&[Complex<f32>]> {
            Some(s)
        }

        #[inline(always)]
        fn as_complex_f32_slice_mut(s: &mut [Complex<Self>]) -> Option<&mut [Complex<f32>]> {
            Some(s)
        }
    }

    impl Sealed for f64 {
        impl_num_complex_views!();
    }
}

/// Sealed trait for floating-point sample types supported by `timeless-fft` (`f32` and `f64`).
pub trait Float:
    sealed::Sealed
    + Copy
    + Default
    + PartialEq
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    /// Number of scalar lanes in a 128-bit SIMD vector (4 for `f32`, 2 for `f64`).
    const LANES: usize;
    /// Byte size of one scalar element.
    const BYTE_SIZE: usize;
    /// Zero constant.
    const ZERO: Self;
    /// 0.5 constant.
    const HALF: Self;
    /// `1 / sqrt(2)` constant.
    const INV_SQRT2: Self;
    /// Whether this type is `f32` (used for twiddle table precision selection).
    const IS_F32: bool;

    /// Convert from `f64`.
    fn from_f64(v: f64) -> Self;
    /// Convert to `f64`.
    fn to_f64(self) -> f64;
}

impl Float for f32 {
    const LANES: usize = 4;
    const BYTE_SIZE: usize = 4;
    const ZERO: Self = 0.0;
    const HALF: Self = 0.5;
    const INV_SQRT2: Self = crate::plan::constants::K_INV_SQRT2 as f32;
    const IS_F32: bool = true;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Float for f64 {
    const LANES: usize = 2;
    const BYTE_SIZE: usize = 8;
    const ZERO: Self = 0.0;
    const HALF: Self = 0.5;
    const INV_SQRT2: Self = crate::plan::constants::K_INV_SQRT2;
    const IS_F32: bool = false;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}
