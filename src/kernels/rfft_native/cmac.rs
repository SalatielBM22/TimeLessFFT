// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Frequency-domain complex multiply-accumulate (CMAC) and spectral multiplication kernels
//! for multi-partition FDL / UPOLS convolution (Wefers 2015; Garcia 2002).
//!
//! Every CMAC kernel branches once, outside the loops, on `scaling == 1`: the unit-scale
//! path computes `c += a * b` with 4 FMAs per complex vector instead of 4 FMAs + 2 FMULs.
//! Its rounding error stays within the `2u` FMA complex-product bound of
//! Jeannerod, Kornerup, Louvet & Muller (2017, *Math. Comp.* 86:881-898) plus `u` per
//! accumulation.

use fearless_simd::Simd;

use crate::kernels::execute::SpectrumIn;
use crate::simd::{ComplexSlot, SimdVec, SlotVec};
use crate::types::{ComplexIn, Float};

/// `(cr, ci) + (ar + i ai) * (br + i bi) * scaling` for one SoA vector block.
/// `UNIT` drops the scaling multiply: 4 FMAs (`fmla`/`fmls`, zero `fneg`).
#[inline(always)]
fn cmac_vec<S: Simd, F: Float, V: SimdVec<S, F>, const UNIT: bool>(
    (ar, ai, br, bi): (V, V, V, V),
    cr: V,
    ci: V,
    vs: V,
) -> (V, V) {
    if UNIT {
        (ai.nmadd(bi, ar.madd(br, cr)), ai.madd(br, ar.madd(bi, ci)))
    } else {
        let pr = ai.nmadd(bi, ar * br);
        let pi = ar.madd(bi, ai * br);
        (pr.madd(vs, cr), pi.madd(vs, ci))
    }
}

#[inline(always)]
fn scaled<F: Float, const UNIT: bool>(x: F, scaling: F) -> F {
    if UNIT { x } else { x * scaling }
}

/// Scalar complex multiply-accumulate (same `UNIT` contract as [`cmac_vec`]).
#[inline(always)]
fn cmac_scalar<F: Float, const UNIT: bool>(
    (ar, ai, br, bi): (F, F, F, F),
    cr: F,
    ci: F,
    scaling: F,
) -> (F, F) {
    (
        cr + scaled::<F, UNIT>(ar * br - ai * bi, scaling),
        ci + scaled::<F, UNIT>(ar * bi + ai * br, scaling),
    )
}

#[inline(always)]
fn is_unit<F: Float>(scaling: F) -> bool {
    scaling.to_f64() == 1.0
}

/// Frequency-domain complex multiply-accumulate on the native unordered layout:
/// `dft_ab += (dft_a * dft_b) * scaling`.
/// Peak live SIMD registers: 7. Zero `fneg`, zero spills, zero inner-loop bounds checks.
#[inline(always)]
pub(crate) fn execute_zconvolve_accumulate_native<S, F, V>(
    simd: S,
    order: usize,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    if is_unit(scaling) {
        zconv_native::<S, F, V, true>(simd, order, dft_a, dft_b, dft_ab, scaling);
    } else {
        zconv_native::<S, F, V, false>(simd, order, dft_a, dft_b, dft_ab, scaling);
    }
}

#[inline(always)]
fn zconv_native<S, F, V, const UNIT: bool>(
    simd: S,
    order: usize,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let n = 1usize << order;
    let half_m = n / 8;
    let w = V::LANES;
    let n_vec = (half_m - 1) / w;
    let vec_end = 4 + n_vec * 8 * w;

    let a = &dft_a[..n];
    let b = &dft_b[..n];
    let ab = &mut dft_ab[..n];

    // DC & Nyquist (real)
    ab[0] = ab[0] + scaled::<F, UNIT>(a[0] * b[0], scaling);
    ab[1] = ab[1] + scaled::<F, UNIT>(a[1] * b[1], scaling);
    // X[N/4] (scalar complex)
    (ab[2], ab[3]) = cmac_scalar::<F, UNIT>((a[2], a[3], b[2], b[3]), ab[2], ab[3], scaling);

    // Vectorized SoA blocks: [re[0..w], im[0..w]]
    let vs = V::splat(simd, scaling);
    for ((ac, bc), abc) in a[4..vec_end]
        .chunks_exact(2 * w)
        .zip(b[4..vec_end].chunks_exact(2 * w))
        .zip(ab[4..vec_end].chunks_exact_mut(2 * w))
    {
        let (ar_s, ai_s) = ac.split_at(w);
        let (br_s, bi_s) = bc.split_at(w);
        let (cr_s, ci_s) = abc.split_at_mut(w);
        let abv = (
            V::load_slice(simd, ar_s),
            V::load_slice(simd, ai_s),
            V::load_slice(simd, br_s),
            V::load_slice(simd, bi_s),
        );
        let cr = V::load_slice(simd, cr_s);
        let ci = V::load_slice(simd, ci_s);
        let (cr, ci) = cmac_vec::<S, F, V, UNIT>(abv, cr, ci, vs);
        cr.store_slice_at(cr_s);
        ci.store_slice_at(ci_s);
    }

    // Scalar AoS tail (mid0, mid1, and remaining tail bins)
    for ((ac, bc), abc) in a[vec_end..n]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(b[vec_end..n].as_chunks::<2>().0.iter())
        .zip(ab[vec_end..n].as_chunks_mut::<2>().0.iter_mut())
    {
        (abc[0], abc[1]) =
            cmac_scalar::<F, UNIT>((ac[0], ac[1], bc[0], bc[1]), abc[0], abc[1], scaling);
    }
}

/// Frequency-domain complex multiply-accumulate on the fallback contiguous SoA layout:
/// `[DC, Nyq, re[1..N/2], im[1..N/2]]`.
#[inline(always)]
pub(crate) fn execute_zconvolve_accumulate_soa_fallback<S, F, V>(
    simd: S,
    n: usize,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let a = &dft_a[..n];
    let b = &dft_b[..n];
    let ab = &mut dft_ab[..n];
    let unit = is_unit(scaling);

    let s = |x: F| if unit { x } else { x * scaling };
    ab[0] = ab[0] + s(a[0] * b[0]);
    ab[1] = ab[1] + s(a[1] * b[1]);
    if n <= 2 {
        return;
    }

    let half = n / 2 - 1;
    let (a_re, a_im) = a[2..n].split_at(half);
    let (b_re, b_im) = b[2..n].split_at(half);
    let (ab_re, ab_im) = ab[2..n].split_at_mut(half);
    let planes = ((a_re, a_im), (b_re, b_im), (ab_re, ab_im));
    if unit {
        cmac_planes::<S, F, V, true>(simd, planes, scaling);
    } else {
        cmac_planes::<S, F, V, false>(simd, planes, scaling);
    }
}

/// `(a_re, a_im)`, `(b_re, b_im)`, `(acc_re, acc_im)` SoA planes of one common length.
type Planes<'a, F> = (
    (&'a [F], &'a [F]),
    (&'a [F], &'a [F]),
    (&'a mut [F], &'a mut [F]),
);

/// SoA complex multiply-accumulate over equal-length planes (vector body + scalar remainder).
#[inline(always)]
fn cmac_planes<'a, S, F, V, const UNIT: bool>(simd: S, planes: Planes<'a, F>, scaling: F)
where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let ((a_re, a_im), (b_re, b_im), (ab_re, ab_im)) = planes;
    let len = a_re.len();
    let w = V::LANES;
    let vs = V::splat(simd, scaling);
    for (((((ar_s, ai_s), br_s), bi_s), cr_s), ci_s) in a_re
        .chunks_exact(w)
        .zip(a_im.chunks_exact(w))
        .zip(b_re.chunks_exact(w))
        .zip(b_im.chunks_exact(w))
        .zip(ab_re.chunks_exact_mut(w))
        .zip(ab_im.chunks_exact_mut(w))
    {
        let abv = (
            V::load_slice(simd, ar_s),
            V::load_slice(simd, ai_s),
            V::load_slice(simd, br_s),
            V::load_slice(simd, bi_s),
        );
        let cr = V::load_slice(simd, cr_s);
        let ci = V::load_slice(simd, ci_s);
        let (cr, ci) = cmac_vec::<S, F, V, UNIT>(abv, cr, ci, vs);
        cr.store_slice_at(cr_s);
        ci.store_slice_at(ci_s);
    }

    // Scalar remainder via iterators: indexing here left a bounds check inside the loop.
    let rem = (len / w) * w;
    let tail = |s: &'a [F]| s.get(rem..).unwrap_or(&[]);
    for ((((&ar, &ai), (&br, &bi)), cr), ci) in tail(a_re)
        .iter()
        .zip(tail(a_im))
        .zip(tail(b_re).iter().zip(tail(b_im)))
        .zip(ab_re.get_mut(rem..).unwrap_or(&mut []))
        .zip(ab_im.get_mut(rem..).unwrap_or(&mut []))
    {
        (*cr, *ci) = cmac_scalar::<F, UNIT>((ar, ai, br, bi), *cr, *ci, scaling);
    }
}

/// Ordered Hermitian SoA multiply-accumulate over `half + 1` bins (`half = N / 2`):
/// `acc[k] += a[k] * b[k] * scaling`.
///
/// DC (`k = 0`) and Nyquist (`k = half`) are purely real: their imaginary inputs are never
/// read and `acc_im[0]`, `acc_im[half]` are forced to `0`, so `NaN`/`Inf` there cannot leak.
/// All six slices must hold at least `half + 1` elements (checked by the caller).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn execute_zconvolve_accumulate_ordered_soa<S, F, V>(
    simd: S,
    half: usize,
    (a_re, a_im): (&[F], &[F]),
    (b_re, b_im): (&[F], &[F]),
    acc_re: &mut [F],
    acc_im: &mut [F],
    scaling: F,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let unit = is_unit(scaling);
    let s = |x: F| if unit { x } else { x * scaling };
    acc_re[0] = acc_re[0] + s(a_re[0] * b_re[0]);
    acc_im[0] = F::ZERO;
    acc_re[half] = acc_re[half] + s(a_re[half] * b_re[half]);
    acc_im[half] = F::ZERO;

    let planes = (
        (&a_re[1..half], &a_im[1..half]),
        (&b_re[1..half], &b_im[1..half]),
        (&mut acc_re[1..half], &mut acc_im[1..half]),
    );
    if unit {
        cmac_planes::<S, F, V, true>(simd, planes, scaling);
    } else {
        cmac_planes::<S, F, V, false>(simd, planes, scaling);
    }
}

/// In-place spectral multiplication on SoA complex spectrum (`re[0..=half]`, `im[0..=half]`):
/// `X[k] *= H[k]` with purely real DC (`k = 0`) and Nyquist (`k = half`).
#[inline(always)]
pub(crate) fn execute_rfft_native_spec_mul<S, F, V>(
    simd: S,
    half: usize,
    re: &mut [F],
    im: &mut [F],
    spectrum: &SpectrumIn<'_, F>,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let w = V::LANES;
    let dc_re = re[0];
    let re_body = &mut re[..half];
    let im_body = &mut im[..half];

    // One body for both array-of-pairs layouts (`Complex<F>` / interleaved `[F; 2]`, #42);
    // DC and Nyquist read only `.re`, so their imaginary slots never reach the output.
    macro_rules! pairs_arm {
        ($pairs:expr) => {{
            let h = $pairs;
            for ((rc, ic), hc) in re_body
                .chunks_exact_mut(w)
                .zip(im_body.chunks_exact_mut(w))
                .zip(h[..half].chunks_exact(w))
            {
                let xr = V::load_slice(simd, rc);
                let xi = V::load_slice(simd, ic);
                let (br, bi) = V::load_slots(simd, hc);
                xi.nmadd(bi, xr * br).store_slice_at(rc);
                xi.madd(br, xr * bi).store_slice_at(ic);
            }
            re[0] = dc_re * h[0].to_complex().re;
            im[0] = F::ZERO;
            re[half] = re[half] * h[half].to_complex().re;
            im[half] = F::ZERO;
        }};
    }
    match spectrum {
        SpectrumIn::Real(h) => {
            for ((rc, ic), hc) in re_body
                .chunks_exact_mut(w)
                .zip(im_body.chunks_exact_mut(w))
                .zip(h[..half].chunks_exact(w))
            {
                let vr = V::load_slice(simd, rc);
                let vi = V::load_slice(simd, ic);
                let vh = V::load_slice(simd, hc);
                (vr * vh).store_slice_at(rc);
                (vi * vh).store_slice_at(ic);
            }
            im[0] = F::ZERO;
            re[half] = re[half] * h[half];
            im[half] = F::ZERO;
        }
        SpectrumIn::Complex(ComplexIn::SoA(hr, hi)) => {
            for (((rc, ic), hrc), hic) in re_body
                .chunks_exact_mut(w)
                .zip(im_body.chunks_exact_mut(w))
                .zip(hr[..half].chunks_exact(w))
                .zip(hi[..half].chunks_exact(w))
            {
                let xr = V::load_slice(simd, rc);
                let xi = V::load_slice(simd, ic);
                let br = V::load_slice(simd, hrc);
                let bi = V::load_slice(simd, hic);
                xi.nmadd(bi, xr * br).store_slice_at(rc);
                xi.madd(br, xr * bi).store_slice_at(ic);
            }
            re[0] = dc_re * hr[0];
            im[0] = F::ZERO;
            re[half] = re[half] * hr[half];
            im[half] = F::ZERO;
        }
        SpectrumIn::Complex(ComplexIn::AoS(h)) => pairs_arm!(h),
        SpectrumIn::Complex(ComplexIn::Interleaved(s)) => pairs_arm!(s.as_chunks::<2>().0),
    }
}
