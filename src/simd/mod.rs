// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Safe 128-bit & 256-bit SIMD operations built on `fearless_simd`
//! (`f32x4`/`f64x2` for 128-bit backends, `f32x8`/`f64x4` for AVX2/AVX-512).

use core::ops::{Add, Mul, Neg, Sub};
use fearless_simd::{
    Bytes, Level, Simd, SimdBase, SimdCombine, SimdFloat, SimdInterleaved, SimdSplit, f32x4, f32x8,
    f64x2, f64x4,
};

use crate::types::{Complex, ComplexIn, ComplexOut, Float};

mod complex_slot;
pub(crate) use complex_slot::{ComplexSlot, SlotVec};

/// Compile-time preferred SIMD width selector (`true` on 256-bit+ backends like AVX2/AVX-512).
pub(crate) trait SimdPreferredWidth: Simd {
    const USE_256: bool;
}

impl<S: Simd> SimdPreferredWidth for S {
    const USE_256: bool = core::mem::size_of::<S::f32s>() >= 32;
}

/// Returns `true` when `level` supports native 256-bit YMM vectors (`Avx2` / `Avx512`).
#[inline(always)]
pub(crate) fn level_uses_256(level: Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        level.as_avx2().is_some() || level.as_avx512().is_some()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = level;
        false
    }
}

/// SIMD vector abstraction over 128-bit (`f32x4`, `f64x2`) and 256-bit (`f32x8`, `f64x4`).
pub(crate) trait SimdVec<S: Simd, F: Float>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    const LANES: usize;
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
    /// In-place `LANES x LANES` square transpose of `rows[..LANES]`.
    fn transpose_square(simd: S, rows: &mut [Self]);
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

/// Associates a `Float` scalar type with its 128-bit and 256-bit `fearless_simd` vector types.
pub(crate) trait FloatSimd<S: Simd>: Float {
    type Vec: SimdVec<S, Self>;
    type Vec256: SimdVec<S, Self>;
}

impl<S: Simd> FloatSimd<S> for f32 {
    type Vec = f32x4<S>;
    type Vec256 = f32x8<S>;
}

impl<S: Simd> FloatSimd<S> for f64 {
    type Vec = f64x2<S>;
    type Vec256 = f64x4<S>;
}

impl<S: Simd> SimdVec<S, f32> for f32x4<S> {
    const LANES: usize = 4;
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
    fn transpose_square(simd: S, rows: &mut [Self]) {
        let (r0, r1, r2, r3) = Self::transpose_4x4(simd, rows[0], rows[1], rows[2], rows[3]);
        rows[0] = r0;
        rows[1] = r1;
        rows[2] = r2;
        rows[3] = r3;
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
        // Memory-order loads + unzip: field-by-field gathers lowered to per-lane `ld1 {v.s}[k]`.
        let s = &s[..4];
        let lo = f32x4::from_slice(simd, &[s[0].re, s[0].im, s[1].re, s[1].im]);
        let hi = f32x4::from_slice(simd, &[s[2].re, s[2].im, s[3].re, s[3].im]);
        let (re, im) = (lo.unzip_low(hi), lo.unzip_high(hi));
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [Complex<f32>]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let lo = a.zip_low(b).to_array();
        let hi = a.zip_high(b).to_array();
        let s = &mut s[..4];
        s[0] = Complex::new(lo[0], lo[1]);
        s[1] = Complex::new(lo[2], lo[3]);
        s[2] = Complex::new(hi[0], hi[1]);
        s[3] = Complex::new(hi[2], hi[3]);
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
    const LANES: usize = 2;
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
    fn transpose_square(_simd: S, rows: &mut [Self]) {
        let r0 = rows[0].zip_low(rows[1]);
        let r1 = rows[0].zip_high(rows[1]);
        rows[0] = r0;
        rows[1] = r1;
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
        let lo = f64x2::from_slice(simd, &[c0.re, c0.im]);
        let hi = f64x2::from_slice(simd, &[c1.re, c1.im]);
        let re = lo.unzip_low(hi);
        let im = lo.unzip_high(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [Complex<f64>]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let lo = a.zip_low(b).to_array();
        let hi = a.zip_high(b).to_array();
        s[0] = Complex::new(lo[0], lo[1]);
        s[1] = Complex::new(hi[0], hi[1]);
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

impl<S: Simd> SimdVec<S, f32> for f32x8<S> {
    const LANES: usize = 8;

    #[inline(always)]
    fn splat(simd: S, value: f32) -> Self {
        <f32x8<S> as SimdBase<S>>::splat(simd, value)
    }

    #[inline(always)]
    fn load(simd: S, slice: &[f32], offset: usize) -> Self {
        f32x8::from_slice(simd, &slice[offset..offset + 8])
    }

    #[inline(always)]
    fn load_slice(simd: S, slice: &[f32]) -> Self {
        f32x8::from_slice(simd, slice)
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32], offset: usize) {
        self.store_slice(&mut slice[offset..offset + 8]);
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
        let (lo, hi) = self.split();
        SimdVec::reverse(hi, simd).combine(SimdVec::reverse(lo, simd))
    }

    #[inline(always)]
    fn transpose_4x4(simd: S, v0: Self, v1: Self, v2: Self, v3: Self) -> (Self, Self, Self, Self) {
        let (l0, h0) = v0.split();
        let (l1, h1) = v1.split();
        let (l2, h2) = v2.split();
        let (l3, h3) = v3.split();
        let (tl0, tl1, tl2, tl3) = f32x4::transpose_4x4(simd, l0, l1, l2, l3);
        let (th0, th1, th2, th3) = f32x4::transpose_4x4(simd, h0, h1, h2, h3);
        (
            tl0.combine(th0),
            tl1.combine(th1),
            tl2.combine(th2),
            tl3.combine(th3),
        )
    }

    #[inline(always)]
    fn transpose_square(simd: S, rows: &mut [Self]) {
        let (l0, h0) = rows[0].split();
        let (l1, h1) = rows[1].split();
        let (l2, h2) = rows[2].split();
        let (l3, h3) = rows[3].split();
        let (l4, h4) = rows[4].split();
        let (l5, h5) = rows[5].split();
        let (l6, h6) = rows[6].split();
        let (l7, h7) = rows[7].split();

        let (a0, a1, a2, a3) = f32x4::transpose_4x4(simd, l0, l1, l2, l3);
        let (b0, b1, b2, b3) = f32x4::transpose_4x4(simd, l4, l5, l6, l7);
        let (c0, c1, c2, c3) = f32x4::transpose_4x4(simd, h0, h1, h2, h3);
        let (d0, d1, d2, d3) = f32x4::transpose_4x4(simd, h4, h5, h6, h7);

        rows[0] = a0.combine(b0);
        rows[1] = a1.combine(b1);
        rows[2] = a2.combine(b2);
        rows[3] = a3.combine(b3);
        rows[4] = c0.combine(d0);
        rows[5] = c1.combine(d1);
        rows[6] = c2.combine(d2);
        rows[7] = c3.combine(d3);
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
        let (l0, h0) = v0.split();
        let (l1, h1) = v1.split();
        let (l2, h2) = v2.split();
        let (l3, h3) = v3.split();
        f32x4::store_interleaved4(simd, l0, l1, l2, l3, dst, offset);
        f32x4::store_interleaved4(simd, h0, h1, h2, h3, dst, offset + 16);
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
            ComplexIn::AoS(s) => Self::load_aos_slice::<IS_FORWARD>(simd, &s[idx..idx + 8]),
            ComplexIn::Interleaved(s) => {
                let base = idx * 2;
                Self::load_interleaved_slice::<IS_FORWARD>(simd, &s[base..base + 16])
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
            ComplexOut::AoS(s) => Self::load_aos_slice::<IS_FORWARD>(simd, &s[idx..idx + 8]),
            ComplexOut::Interleaved(s) => {
                let base = idx * 2;
                Self::load_interleaved_slice::<IS_FORWARD>(simd, &s[base..base + 16])
            }
        }
    }

    #[inline(always)]
    fn load_aos_slice<const IS_FORWARD: bool>(simd: S, s: &[Complex<f32>]) -> (Self, Self) {
        let s = &s[..8];
        let lo = f32x8::from_slice(
            simd,
            &[
                s[0].re, s[0].im, s[1].re, s[1].im, s[2].re, s[2].im, s[3].re, s[3].im,
            ],
        );
        let hi = f32x8::from_slice(
            simd,
            &[
                s[4].re, s[4].im, s[5].re, s[5].im, s[6].re, s[6].im, s[7].re, s[7].im,
            ],
        );
        let (re, im) = lo.deinterleave(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [Complex<f32>]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let (lo, hi) = a.interleave(b);
        let lo = lo.to_array();
        let hi = hi.to_array();
        s[0] = Complex::new(lo[0], lo[1]);
        s[1] = Complex::new(lo[2], lo[3]);
        s[2] = Complex::new(lo[4], lo[5]);
        s[3] = Complex::new(lo[6], lo[7]);
        s[4] = Complex::new(hi[0], hi[1]);
        s[5] = Complex::new(hi[2], hi[3]);
        s[6] = Complex::new(hi[4], hi[5]);
        s[7] = Complex::new(hi[6], hi[7]);
    }

    #[inline(always)]
    fn load_interleaved_slice<const IS_FORWARD: bool>(simd: S, s: &[f32]) -> (Self, Self) {
        let (lo_s, hi_s) = s.split_at(8);
        let lo = f32x8::from_slice(simd, lo_s);
        let hi = f32x8::from_slice(simd, hi_s);
        let (re, im) = lo.deinterleave(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_interleaved_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [f32]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let (lo, hi) = a.interleave(b);
        let (lo_s, hi_s) = s.split_at_mut(8);
        lo.store_slice(lo_s);
        hi.store_slice(hi_s);
    }

    #[inline(always)]
    fn store_complex<const IS_FORWARD: bool>(
        _simd: S,
        output: &mut ComplexOut<'_, f32>,
        idx: usize,
        r: Self,
        i: Self,
    ) {
        match output {
            ComplexOut::SoA(re, im) => {
                let (a, b) = if IS_FORWARD { (r, i) } else { (i, r) };
                a.store(re, idx);
                b.store(im, idx);
            }
            ComplexOut::AoS(s) => r.store_aos_slice::<IS_FORWARD>(i, &mut s[idx..idx + 8]),
            ComplexOut::Interleaved(s) => {
                let base = idx * 2;
                r.store_interleaved_slice::<IS_FORWARD>(i, &mut s[base..base + 16]);
            }
        }
    }
}

impl<S: Simd> SimdVec<S, f64> for f64x4<S> {
    const LANES: usize = 4;

    #[inline(always)]
    fn splat(simd: S, value: f64) -> Self {
        <f64x4<S> as SimdBase<S>>::splat(simd, value)
    }

    #[inline(always)]
    fn load(simd: S, slice: &[f64], offset: usize) -> Self {
        f64x4::from_slice(simd, &slice[offset..offset + 4])
    }

    #[inline(always)]
    fn load_slice(simd: S, slice: &[f64]) -> Self {
        f64x4::from_slice(simd, slice)
    }

    #[inline(always)]
    fn store(self, slice: &mut [f64], offset: usize) {
        self.store_slice(&mut slice[offset..offset + 4]);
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
        let (lo, hi) = self.split();
        SimdVec::reverse(hi, simd).combine(SimdVec::reverse(lo, simd))
    }

    #[inline(always)]
    fn transpose_4x4(_simd: S, v0: Self, v1: Self, v2: Self, v3: Self) -> (Self, Self, Self, Self) {
        let (l0, h0) = v0.split();
        let (l1, h1) = v1.split();
        let (l2, h2) = v2.split();
        let (l3, h3) = v3.split();
        (
            l0.zip_low(l1).combine(l2.zip_low(l3)),
            l0.zip_high(l1).combine(l2.zip_high(l3)),
            h0.zip_low(h1).combine(h2.zip_low(h3)),
            h0.zip_high(h1).combine(h2.zip_high(h3)),
        )
    }

    #[inline(always)]
    fn transpose_square(simd: S, rows: &mut [Self]) {
        let (r0, r1, r2, r3) = Self::transpose_4x4(simd, rows[0], rows[1], rows[2], rows[3]);
        rows[0] = r0;
        rows[1] = r1;
        rows[2] = r2;
        rows[3] = r3;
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
        let (l0, h0) = v0.split();
        let (l1, h1) = v1.split();
        let (l2, h2) = v2.split();
        let (l3, h3) = v3.split();
        f64x2::store_interleaved4(simd, l0, l1, l2, l3, dst, offset);
        f64x2::store_interleaved4(simd, h0, h1, h2, h3, dst, offset + 8);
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
            ComplexIn::AoS(s) => Self::load_aos_slice::<IS_FORWARD>(simd, &s[idx..idx + 4]),
            ComplexIn::Interleaved(s) => {
                let base = idx * 2;
                Self::load_interleaved_slice::<IS_FORWARD>(simd, &s[base..base + 8])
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
            ComplexOut::AoS(s) => Self::load_aos_slice::<IS_FORWARD>(simd, &s[idx..idx + 4]),
            ComplexOut::Interleaved(s) => {
                let base = idx * 2;
                Self::load_interleaved_slice::<IS_FORWARD>(simd, &s[base..base + 8])
            }
        }
    }

    #[inline(always)]
    fn load_aos_slice<const IS_FORWARD: bool>(simd: S, s: &[Complex<f64>]) -> (Self, Self) {
        let s = &s[..4];
        let lo = f64x4::from_slice(simd, &[s[0].re, s[0].im, s[1].re, s[1].im]);
        let hi = f64x4::from_slice(simd, &[s[2].re, s[2].im, s[3].re, s[3].im]);
        let (re, im) = lo.deinterleave(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_aos_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [Complex<f64>]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let (lo, hi) = a.interleave(b);
        let lo = lo.to_array();
        let hi = hi.to_array();
        s[0] = Complex::new(lo[0], lo[1]);
        s[1] = Complex::new(lo[2], lo[3]);
        s[2] = Complex::new(hi[0], hi[1]);
        s[3] = Complex::new(hi[2], hi[3]);
    }

    #[inline(always)]
    fn load_interleaved_slice<const IS_FORWARD: bool>(simd: S, s: &[f64]) -> (Self, Self) {
        let (lo_s, hi_s) = s.split_at(4);
        let lo = f64x4::from_slice(simd, lo_s);
        let hi = f64x4::from_slice(simd, hi_s);
        let (re, im) = lo.deinterleave(hi);
        if IS_FORWARD { (re, im) } else { (im, re) }
    }

    #[inline(always)]
    fn store_interleaved_slice<const IS_FORWARD: bool>(self, i: Self, s: &mut [f64]) {
        let (a, b) = if IS_FORWARD { (self, i) } else { (i, self) };
        let (lo, hi) = a.interleave(b);
        let (lo_s, hi_s) = s.split_at_mut(4);
        lo.store_slice(lo_s);
        hi.store_slice(hi_s);
    }

    #[inline(always)]
    fn store_complex<const IS_FORWARD: bool>(
        _simd: S,
        output: &mut ComplexOut<'_, f64>,
        idx: usize,
        r: Self,
        i: Self,
    ) {
        match output {
            ComplexOut::SoA(re, im) => {
                let (a, b) = if IS_FORWARD { (r, i) } else { (i, r) };
                a.store(re, idx);
                b.store(im, idx);
            }
            ComplexOut::AoS(s) => r.store_aos_slice::<IS_FORWARD>(i, &mut s[idx..idx + 4]),
            ComplexOut::Interleaved(s) => {
                let base = idx * 2;
                r.store_interleaved_slice::<IS_FORWARD>(i, &mut s[base..base + 8]);
            }
        }
    }
}
