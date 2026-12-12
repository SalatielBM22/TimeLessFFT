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
    }

    impl Sealed for f32 {
        #[inline(always)]
        fn as_complex_f32_slice(s: &[Complex<Self>]) -> Option<&[Complex<f32>]> {
            Some(s)
        }

        #[inline(always)]
        fn as_complex_f32_slice_mut(s: &mut [Complex<Self>]) -> Option<&mut [Complex<f32>]> {
            Some(s)
        }
    }

    impl Sealed for f64 {}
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
