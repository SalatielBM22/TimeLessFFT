//! Safe 128-bit SIMD operations built on `fearless_simd` (`f32x4` and `f64x2`).

use core::ops::{Add, Mul, Neg, Sub};
use fearless_simd::{Bytes, Simd, SimdBase, SimdFloat, SimdInterleaved, f32x4, f64x2};

use crate::types::{Complex, ComplexIn, ComplexOut, Float};

/// 128-bit SIMD vector abstraction over `f32` (`f32x4`) and `f64` (`f64x2`).
pub(crate) trait SimdVec<S: Simd, F: Float>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    fn splat(simd: S, value: F) -> Self;
    fn load(simd: S, slice: &[F], offset: usize) -> Self;
    fn load_slice(simd: S, slice: &[F]) -> Self;
    fn store(self, slice: &mut [F], offset: usize);
    fn store_slice_at(self, slice: &mut [F]);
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
    fn load_complex_out<const IS_FORWARD: bool>(
        simd: S,
        output: &ComplexOut<'_, F>,
        idx: usize,
    ) -> (Self, Self);
    fn load_aos_slice<const IS_FORWARD: bool>(simd: S, slice: &[Complex<F>]) -> (Self, Self);
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, slice: &mut [Complex<F>]);
    fn load_interleaved_slice<const IS_FORWARD: bool>(simd: S, slice: &[F]) -> (Self, Self);
    fn store_interleaved_slice<const IS_FORWARD: bool>(self, i: Self, slice: &mut [F]);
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
    fn load_slice(simd: S, slice: &[f32]) -> Self {
        f32x4::from_slice(simd, slice)
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32], offset: usize) {
        self.store_slice(&mut slice[offset..offset + 4]);
    }

    #[inline(always)]
    fn store_slice_at(self, slice: &mut [f32]) {
        self.store_slice(slice);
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
    fn transpose_4x4(_simd: S, v0: Self, v1: Self, v2: Self, v3: Self) -> (Self, Self, Self, Self) {
        let t0 = f64x2::from_bytes(v0.zip_low(v1).to_bytes());
        let t1 = f64x2::from_bytes(v2.zip_low(v3).to_bytes());
        let t2 = f64x2::from_bytes(v0.zip_high(v1).to_bytes());
        let t3 = f64x2::from_bytes(v2.zip_high(v3).to_bytes());
        (
            f32x4::from_bytes(t0.zip_low(t1).to_bytes()),
            f32x4::from_bytes(t0.zip_high(t1).to_bytes()),
            f32x4::from_bytes(t2.zip_low(t3).to_bytes()),
            f32x4::from_bytes(t2.zip_high(t3).to_bytes()),
        )
    }

    #[inline(always)]
    fn store_interleaved4(
        _simd: S,
        v0: Self,
        v1: Self,
        v2: Self,
        v3: Self,
        dst: &mut [f32],
        offset: usize,
    ) {
        f32x4::store_four_interleaved([v0, v1, v2, v3], &mut dst[offset..offset + 16]);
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
    fn load_complex_out<const IS_FORWARD: bool>(
        simd: S,
        output: &ComplexOut<'_, f32>,
        idx: usize,
    ) -> (Self, Self) {
        match output {
            ComplexOut::SoA(re, im) => {
                let a = Self::load(simd, re, idx);
                let b = Self::load(simd, im, idx);
                if IS_FORWARD { (a, b) } else { (b, a) }
            }
            ComplexOut::AoS(s) => Self::load_aos_slice::<IS_FORWARD>(simd, &s[idx..idx + 4]),
            ComplexOut::Interleaved(s) => {
                Self::load_interleaved_slice::<IS_FORWARD>(simd, &s[idx * 2..idx * 2 + 8])
            }
        }
    }

    #[inline(always)]
    fn load_aos_slice<const IS_FORWARD: bool>(simd: S, s: &[Complex<f32>]) -> (Self, Self) {
        let [c0, c1, c2, c3] = [s[0], s[1], s[2], s[3]];
        let re = f32x4::from_slice(simd, &[c0.re, c1.re, c2.re, c3.re]);
        let im = f32x4::from_slice(simd, &[c0.im, c1.im, c2.im, c3.im]);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [Complex<f32>]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let ra = a.to_array();
        let rb = b.to_array();
        s[0] = Complex::new(ra[0], rb[0]);
        s[1] = Complex::new(ra[1], rb[1]);
        s[2] = Complex::new(ra[2], rb[2]);
        s[3] = Complex::new(ra[3], rb[3]);
    }

    #[inline(always)]
    fn load_interleaved_slice<const IS_FORWARD: bool>(simd: S, s: &[f32]) -> (Self, Self) {
        let (lo_s, hi_s) = s.split_at(4);
        let lo = f32x4::from_slice(simd, lo_s);
        let hi = f32x4::from_slice(simd, hi_s);
        let re = lo.unzip_low(hi);
        let im = lo.unzip_high(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_interleaved_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [f32]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let (lo_s, hi_s) = s.split_at_mut(4);
        a.zip_low(b).store_slice(lo_s);
        a.zip_high(b).store_slice(hi_s);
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
    fn load_slice(simd: S, slice: &[f64]) -> Self {
        f64x2::from_slice(simd, slice)
    }

    #[inline(always)]
    fn store(self, slice: &mut [f64], offset: usize) {
        self.store_slice(&mut slice[offset..offset + 2]);
    }

    #[inline(always)]
    fn store_slice_at(self, slice: &mut [f64]) {
        self.store_slice(slice);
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
    fn load_complex_out<const IS_FORWARD: bool>(
        simd: S,
        output: &ComplexOut<'_, f64>,
        idx: usize,
    ) -> (Self, Self) {
        match output {
            ComplexOut::SoA(re, im) => {
                let a = Self::load(simd, re, idx);
                let b = Self::load(simd, im, idx);
                if IS_FORWARD { (a, b) } else { (b, a) }
            }
            ComplexOut::AoS(s) => Self::load_aos_slice::<IS_FORWARD>(simd, &s[idx..idx + 2]),
            ComplexOut::Interleaved(s) => {
                Self::load_interleaved_slice::<IS_FORWARD>(simd, &s[idx * 2..idx * 2 + 4])
            }
        }
    }

    #[inline(always)]
    fn load_aos_slice<const IS_FORWARD: bool>(simd: S, s: &[Complex<f64>]) -> (Self, Self) {
        let [c0, c1] = [s[0], s[1]];
        let re = f64x2::from_slice(simd, &[c0.re, c1.re]);
        let im = f64x2::from_slice(simd, &[c0.im, c1.im]);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [Complex<f64>]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let ra = a.to_array();
        let rb = b.to_array();
        s[0] = Complex::new(ra[0], rb[0]);
        s[1] = Complex::new(ra[1], rb[1]);
    }

    #[inline(always)]
    fn load_interleaved_slice<const IS_FORWARD: bool>(simd: S, s: &[f64]) -> (Self, Self) {
        let (lo_s, hi_s) = s.split_at(2);
        let lo = f64x2::from_slice(simd, lo_s);
        let hi = f64x2::from_slice(simd, hi_s);
        let re = lo.unzip_low(hi);
        let im = lo.unzip_high(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_interleaved_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [f64]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let (lo_s, hi_s) = s.split_at_mut(2);
        a.zip_low(b).store_slice(lo_s);
        a.zip_high(b).store_slice(hi_s);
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
