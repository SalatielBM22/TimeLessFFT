//! Safe 128-bit SIMD operations built on `fearless_simd` (`f32x4` and `f64x2`).

use core::ops::{Add, Mul, Neg, Sub};
use fearless_simd::{Simd, SimdBase, SimdFloat, f32x4, f64x2};

use crate::types::{Complex, ComplexIn, ComplexOut, Float};

/// 128-bit SIMD vector abstraction over `f32` (`f32x4`) and `f64` (`f64x2`).
pub(crate) trait SimdVec<S: Simd, F: Float>:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    fn splat(simd: S, value: F) -> Self;
    fn load(simd: S, slice: &[F], offset: usize) -> Self;
    fn store(self, slice: &mut [F], offset: usize);
    /// `self * a + b`
    fn madd(self, a: Self, b: Self) -> Self;
    /// `b - self * a` (equivalent to Highway `NegMulAdd(self, a, b)`)
    fn nmadd(self, a: Self, b: Self) -> Self;
    fn interleave_low(self, rhs: Self) -> Self;
    fn interleave_high(self, rhs: Self) -> Self;
    fn reverse(self, simd: S) -> Self;
    fn transpose_4x4(simd: S, v0: Self, v1: Self, v2: Self, v3: Self) -> (Self, Self, Self, Self);
    fn store_interleaved4(
        simd: S,
        v0: Self,
        v1: Self,
        v2: Self,
        v3: Self,
        dst: &mut [F],
        offset: usize,
    );
    fn load_complex<const IS_FORWARD: bool>(
        simd: S,
        input: &ComplexIn<'_, F>,
        idx: usize,
    ) -> (Self, Self);
    fn store_complex<const IS_FORWARD: bool>(
        simd: S,
        output: &mut ComplexOut<'_, F>,
        idx: usize,
        r: Self,
        i: Self,
    );
}

/// Associates a `Float` scalar type with its 128-bit `fearless_simd` vector type.
pub(crate) trait FloatSimd<S: Simd>: Float {
    type Vec: SimdVec<S, Self>;
}

impl<S: Simd> FloatSimd<S> for f32 {
    type Vec = f32x4<S>;
}

impl<S: Simd> FloatSimd<S> for f64 {
    type Vec = f64x2<S>;
}

impl<S: Simd> SimdVec<S, f32> for f32x4<S> {
    #[inline(always)]
    fn splat(simd: S, value: f32) -> Self {
        <f32x4<S> as SimdBase<S>>::splat(simd, value)
    }

    #[inline(always)]
    fn load(simd: S, slice: &[f32], offset: usize) -> Self {
        f32x4::from_slice(simd, &slice[offset..offset + 4])
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32], offset: usize) {
        self.store_slice(&mut slice[offset..offset + 4]);
    }

    #[inline(always)]
    fn madd(self, a: Self, b: Self) -> Self {
        self.mul_add(a, b)
    }

    #[inline(always)]
    fn nmadd(self, a: Self, b: Self) -> Self {
        (-self).mul_add(a, b)
    }

    #[inline(always)]
    fn interleave_low(self, rhs: Self) -> Self {
        self.zip_low(rhs)
    }

    #[inline(always)]
    fn interleave_high(self, rhs: Self) -> Self {
        self.zip_high(rhs)
    }

    #[inline(always)]
    fn reverse(self, simd: S) -> Self {
        let [a, b, c, d] = self.to_array();
        f32x4::from_slice(simd, &[d, c, b, a])
    }

    #[inline(always)]
    fn transpose_4x4(simd: S, v0: Self, v1: Self, v2: Self, v3: Self) -> (Self, Self, Self, Self) {
        let t0 = v0.zip_low(v1).to_array();
        let t1 = v2.zip_low(v3).to_array();
        let t2 = v0.zip_high(v1).to_array();
        let t3 = v2.zip_high(v3).to_array();
        (
            f32x4::from_slice(simd, &[t0[0], t0[1], t1[0], t1[1]]),
            f32x4::from_slice(simd, &[t0[2], t0[3], t1[2], t1[3]]),
            f32x4::from_slice(simd, &[t2[0], t2[1], t3[0], t3[1]]),
            f32x4::from_slice(simd, &[t2[2], t2[3], t3[2], t3[3]]),
        )
    }

    #[inline(always)]
    fn store_interleaved4(
        simd: S,
        v0: Self,
        v1: Self,
        v2: Self,
        v3: Self,
        dst: &mut [f32],
        offset: usize,
    ) {
        let (r0, r1, r2, r3) = Self::transpose_4x4(simd, v0, v1, v2, v3);
        r0.store(dst, offset);
        r1.store(dst, offset + 4);
        r2.store(dst, offset + 8);
        r3.store(dst, offset + 12);
    }

    #[inline(always)]
    fn load_complex<const IS_FORWARD: bool>(
        simd: S,
        input: &ComplexIn<'_, f32>,
        idx: usize,
    ) -> (Self, Self) {
        match input {
            ComplexIn::SoA(re, im) => {
                let a = Self::load(simd, re, idx);
                let b = Self::load(simd, im, idx);
                if IS_FORWARD { (a, b) } else { (b, a) }
            }
            ComplexIn::AoS(s) => {
                let c0 = s[idx];
                let c1 = s[idx + 1];
                let c2 = s[idx + 2];
                let c3 = s[idx + 3];
                let lo = f32x4::from_slice(simd, &[c0.re, c0.im, c1.re, c1.im]);
                let hi = f32x4::from_slice(simd, &[c2.re, c2.im, c3.re, c3.im]);
                let re = lo.unzip_low(hi);
                let im = lo.unzip_high(hi);
                if IS_FORWARD { (re, im) } else { (im, re) }
            }
            ComplexIn::Interleaved(s) => {
                let base = idx * 2;
                let lo = Self::load(simd, s, base);
                let hi = Self::load(simd, s, base + 4);
                let re = lo.unzip_low(hi);
                let im = lo.unzip_high(hi);
                if IS_FORWARD { (re, im) } else { (im, re) }
            }
        }
    }

    #[inline(always)]
    fn store_complex<const IS_FORWARD: bool>(
        _simd: S,
        output: &mut ComplexOut<'_, f32>,
        idx: usize,
        r: Self,
        i: Self,
    ) {
        let (a, b) = if IS_FORWARD { (r, i) } else { (i, r) };
        match output {
            ComplexOut::SoA(re, im) => {
                a.store(re, idx);
                b.store(im, idx);
            }
            ComplexOut::AoS(s) => {
                let lo = a.zip_low(b).to_array();
                let hi = a.zip_high(b).to_array();
                s[idx] = Complex::new(lo[0], lo[1]);
                s[idx + 1] = Complex::new(lo[2], lo[3]);
                s[idx + 2] = Complex::new(hi[0], hi[1]);
                s[idx + 3] = Complex::new(hi[2], hi[3]);
            }
            ComplexOut::Interleaved(s) => {
                let base = idx * 2;
                a.zip_low(b).store(s, base);
                a.zip_high(b).store(s, base + 4);
            }
        }
    }
}

impl<S: Simd> SimdVec<S, f64> for f64x2<S> {
    #[inline(always)]
    fn splat(simd: S, value: f64) -> Self {
        <f64x2<S> as SimdBase<S>>::splat(simd, value)
    }

    #[inline(always)]
    fn load(simd: S, slice: &[f64], offset: usize) -> Self {
        f64x2::from_slice(simd, &slice[offset..offset + 2])
    }

    #[inline(always)]
    fn store(self, slice: &mut [f64], offset: usize) {
        self.store_slice(&mut slice[offset..offset + 2]);
    }

    #[inline(always)]
    fn madd(self, a: Self, b: Self) -> Self {
        self.mul_add(a, b)
    }

    #[inline(always)]
    fn nmadd(self, a: Self, b: Self) -> Self {
        (-self).mul_add(a, b)
    }

    #[inline(always)]
    fn interleave_low(self, rhs: Self) -> Self {
        self.zip_low(rhs)
    }

    #[inline(always)]
    fn interleave_high(self, rhs: Self) -> Self {
        self.zip_high(rhs)
    }

    #[inline(always)]
    fn reverse(self, simd: S) -> Self {
        let [a, b] = self.to_array();
        f64x2::from_slice(simd, &[b, a])
    }

    #[inline(always)]
    fn transpose_4x4(_simd: S, v0: Self, v1: Self, v2: Self, v3: Self) -> (Self, Self, Self, Self) {
        (
            v0.zip_low(v1),
            v2.zip_low(v3),
            v0.zip_high(v1),
            v2.zip_high(v3),
        )
    }

    #[inline(always)]
    fn store_interleaved4(
        simd: S,
        v0: Self,
        v1: Self,
        v2: Self,
        v3: Self,
        dst: &mut [f64],
        offset: usize,
    ) {
        let (r0, r1, r2, r3) = Self::transpose_4x4(simd, v0, v1, v2, v3);
        r0.store(dst, offset);
        r1.store(dst, offset + 2);
        r2.store(dst, offset + 4);
        r3.store(dst, offset + 6);
    }

    #[inline(always)]
    fn load_complex<const IS_FORWARD: bool>(
        simd: S,
        input: &ComplexIn<'_, f64>,
        idx: usize,
    ) -> (Self, Self) {
        match input {
            ComplexIn::SoA(re, im) => {
                let a = Self::load(simd, re, idx);
                let b = Self::load(simd, im, idx);
                if IS_FORWARD { (a, b) } else { (b, a) }
            }
            ComplexIn::AoS(s) => {
                let c0 = s[idx];
                let c1 = s[idx + 1];
                let lo = f64x2::from_slice(simd, &[c0.re, c0.im]);
                let hi = f64x2::from_slice(simd, &[c1.re, c1.im]);
                let re = lo.unzip_low(hi);
                let im = lo.unzip_high(hi);
                if IS_FORWARD { (re, im) } else { (im, re) }
            }
            ComplexIn::Interleaved(s) => {
                let base = idx * 2;
                let lo = Self::load(simd, s, base);
                let hi = Self::load(simd, s, base + 2);
                let re = lo.unzip_low(hi);
                let im = lo.unzip_high(hi);
                if IS_FORWARD { (re, im) } else { (im, re) }
            }
        }
    }

    #[inline(always)]
    fn store_complex<const IS_FORWARD: bool>(
        _simd: S,
        output: &mut ComplexOut<'_, f64>,
        idx: usize,
        r: Self,
        i: Self,
    ) {
        let (a, b) = if IS_FORWARD { (r, i) } else { (i, r) };
        match output {
            ComplexOut::SoA(re, im) => {
                a.store(re, idx);
                b.store(im, idx);
            }
            ComplexOut::AoS(s) => {
                let lo = a.zip_low(b).to_array();
                let hi = a.zip_high(b).to_array();
                s[idx] = Complex::new(lo[0], lo[1]);
                s[idx + 1] = Complex::new(hi[0], hi[1]);
            }
            ComplexOut::Interleaved(s) => {
                let base = idx * 2;
                a.zip_low(b).store(s, base);
                a.zip_high(b).store(s, base + 2);
            }
        }
    }
}
