// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Concrete complex layouts for the 256-bit first/last passes (#63).
//!
//! `ComplexIn` / `ComplexOut` are matched once per kernel call; the kernel body is then generic
//! over plain-slice layouts (AoS / interleaved slots or SoA planes): inputs iterate exact slice
//! chunks (`TrustedRandomAccess` zips), outputs are split into exact-length parts written at a
//! guarded offset (the `radix8_last_soa` pattern), so no access keeps a bounds check.

use core::iter::Zip;
use core::slice::ChunksExact;

use fearless_simd::Simd;

use crate::kernels::split::parts_mut;
use crate::simd::{ComplexSlot, SimdVec};
use crate::types::{Complex, ComplexIn, Float};

/// SoA input planes (`re`, `im`) of equal length.
#[derive(Copy, Clone)]
pub(crate) struct Planes<'a, F>(pub(crate) &'a [F], pub(crate) &'a [F]);

/// SoA output planes (`re`, `im`) of equal length.
pub(crate) struct PlanesMut<'a, F>(pub(crate) &'a mut [F], pub(crate) &'a mut [F]);

/// A read-only complex stream in one concrete layout.
pub(crate) trait InLayout<F: Float>: Copy {
    /// One exact `bins`-bin chunk.
    type Chunk: Copy;
    /// Exact chunks; plain slice `ChunksExact` (or a zip of two), so wide zips stay indexed.
    type Chunks: Iterator<Item = Self::Chunk>;
    /// `len` bins from bin `start`, or `None` if out of range.
    fn sub(self, start: usize, len: usize) -> Option<Self>;
    /// Exact `bins`-bin chunks (remainder dropped).
    fn chunks(self, bins: usize) -> Self::Chunks;
    /// Loads one `V::LANES`-bin chunk as `(re, im)` (`(im, re)` when `!IS_FORWARD`).
    fn load<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(simd: S, c: Self::Chunk) -> (V, V);
}

/// A writable complex stream in one concrete layout.
pub(crate) trait OutLayout<F: Float>: Sized {
    /// `K` consecutive `len`-bin parts, or `None` if out of range.
    fn split<const K: usize>(self, len: usize) -> Option<[Self; K]>;
    /// Stores bins `off..off + V::LANES` from `(re, im)` (`(im, re)` when `!IS_FORWARD`); skips
    /// an out-of-range `off` (plan-invariant violation) instead of panicking.
    fn store_at<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(
        &mut self,
        off: usize,
        re: V,
        im: V,
    );
}

impl<'a, F: Float, T: ComplexSlot<F>> InLayout<F> for &'a [T] {
    type Chunk = &'a [T];
    type Chunks = ChunksExact<'a, T>;

    #[inline(always)]
    fn sub(self, start: usize, len: usize) -> Option<Self> {
        self.get(start..start.checked_add(len)?)
    }

    #[inline(always)]
    fn chunks(self, bins: usize) -> Self::Chunks {
        self.chunks_exact(bins.max(1))
    }

    #[inline(always)]
    fn load<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(simd: S, c: &'a [T]) -> (V, V) {
        T::load_vec::<IS_FORWARD, S, V>(simd, c)
    }
}

impl<'a, F: Float> InLayout<F> for Planes<'a, F> {
    type Chunk = (&'a [F], &'a [F]);
    type Chunks = Zip<ChunksExact<'a, F>, ChunksExact<'a, F>>;

    #[inline(always)]
    fn sub(self, start: usize, len: usize) -> Option<Self> {
        let end = start.checked_add(len)?;
        Some(Planes(self.0.get(start..end)?, self.1.get(start..end)?))
    }

    #[inline(always)]
    fn chunks(self, bins: usize) -> Self::Chunks {
        let bins = bins.max(1);
        self.0.chunks_exact(bins).zip(self.1.chunks_exact(bins))
    }

    #[inline(always)]
    fn load<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(
        simd: S,
        (re, im): (&'a [F], &'a [F]),
    ) -> (V, V) {
        let (a, b) = (V::load_slice(simd, re), V::load_slice(simd, im));
        if IS_FORWARD { (a, b) } else { (b, a) }
    }
}

impl<F: Float, T: ComplexSlot<F>> OutLayout<F> for &mut [T] {
    #[inline(always)]
    fn split<const K: usize>(self, len: usize) -> Option<[Self; K]> {
        parts_mut::<K, T>(self, len)
    }

    #[inline(always)]
    fn store_at<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(
        &mut self,
        off: usize,
        re: V,
        im: V,
    ) {
        // Total store (#63): a plan-invariant violation skips instead of keeping a panic edge
        // that LLVM may or may not fold into the caller's `off` guard (it varies with the CGU).
        if let Some(c) = self.get_mut(off..off.wrapping_add(V::LANES)) {
            T::store_vec::<IS_FORWARD, S, V>(re, im, c);
        }
    }
}

impl<F: Float> OutLayout<F> for PlanesMut<'_, F> {
    #[inline(always)]
    fn split<const K: usize>(self, len: usize) -> Option<[Self; K]> {
        let (mut re, mut im) = (
            parts_mut::<K, F>(self.0, len)?,
            parts_mut::<K, F>(self.1, len)?,
        );
        // Index-wise `take` (not an iterator's `unwrap_or_default`): every part keeps its
        // exact `len`, so LLVM can fold `store_at`'s range test into the caller's `off` guard.
        Some(core::array::from_fn(|k| {
            PlanesMut(core::mem::take(&mut re[k]), core::mem::take(&mut im[k]))
        }))
    }

    #[inline(always)]
    fn store_at<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(
        &mut self,
        off: usize,
        re: V,
        im: V,
    ) {
        let (a, b) = if IS_FORWARD { (re, im) } else { (im, re) };
        let end = off.wrapping_add(V::LANES);
        if let (Some(r), Some(i)) = (self.0.get_mut(off..end), self.1.get_mut(off..end)) {
            a.store_slice_at(r);
            b.store_slice_at(i);
        }
    }
}

/// A `ComplexIn` of exactly `N` bins with the length in the type, for codelets that load rows
/// through a closure inside an out-of-line pass (#63): `off + V::LANES <= N` is then static.
#[derive(Copy, Clone)]
pub(crate) enum FixedIn<'a, F, const N: usize> {
    AoS(&'a [Complex<F>; N]),
    Interleaved(&'a [[F; 2]; N]),
    SoA(&'a [F; N], &'a [F; N]),
}

impl<'a, F: Float, const N: usize> FixedIn<'a, F, N> {
    /// The first `N` bins of `input`, or `None` if it is shorter.
    #[inline(always)]
    pub(crate) fn new(input: &ComplexIn<'a, F>) -> Option<Self> {
        Some(match *input {
            ComplexIn::AoS(s) => Self::AoS(s.first_chunk::<N>()?),
            ComplexIn::Interleaved(s) => {
                Self::Interleaved(s.as_chunks::<2>().0.first_chunk::<N>()?)
            }
            ComplexIn::SoA(re, im) => Self::SoA(re.first_chunk::<N>()?, im.first_chunk::<N>()?),
        })
    }

    /// Loads bins `off..off + V::LANES` like `SimdVec::load_complex`.
    #[inline(always)]
    pub(crate) fn load<const IS_FORWARD: bool, S: Simd, V: SimdVec<S, F>>(
        &self,
        simd: S,
        off: usize,
    ) -> (V, V) {
        match self {
            Self::AoS(s) => {
                Complex::<F>::load_vec::<IS_FORWARD, S, V>(simd, &s[off..off + V::LANES])
            }
            Self::Interleaved(s) => {
                <[F; 2]>::load_vec::<IS_FORWARD, S, V>(simd, &s[off..off + V::LANES])
            }
            Self::SoA(re, im) => {
                let (a, b) = (V::load(simd, &re[..], off), V::load(simd, &im[..], off));
                if IS_FORWARD { (a, b) } else { (b, a) }
            }
        }
    }
}
