// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::plan::twiddle::rfft_lanes_for_order;
use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut};

/// Spectrum input for fused RFFT convolution.
pub(crate) enum SpectrumIn<'a, F> {
    Complex(ComplexIn<'a, F>),
    Real(&'a [F]),
}

/// Fused RFFT forward post-processing + spectral multiplication + backward pre-processing.
#[inline(always)]
pub(crate) fn execute_rfft_convolve<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
    simd: S,
    buf_re: &mut [F],
    buf_im: &mut [F],
    spectrum: &SpectrumIn<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    let m = 1usize << cfft_order;
    let spec_real_at = |k: usize| -> F {
        match spectrum {
            SpectrumIn::Real(s) => s[k],
            SpectrumIn::Complex(c) => c.load_scalar::<true>(k).0,
        }
    };

    let r0 = buf_re[0];
    let i0 = buf_im[0];
    let dc = (r0 + i0) * spec_real_at(0);
    let nyq = (r0 - i0) * spec_real_at(m);
    buf_re[0] = (dc + nyq) * F::HALF;
    buf_im[0] = (dc - nyq) * F::HALF;

    let num_elements = m >> 1;
    if num_elements == 0 {
        return;
    }

    let step = rfft_lanes_for_order(cfft_order, V::LANES);
    let lanes = V::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        let pair = lanes << 1;
        let disjoint_blocks = num_blocks.saturating_sub(1);
        let disjoint_elems = disjoint_blocks * lanes;

        if disjoint_blocks > 0 {
            let (re_lo, re_hi) = buf_re.split_at_mut(m - disjoint_elems);
            let (im_lo, im_hi) = buf_im.split_at_mut(m - disjoint_elems);
            let re_l = &mut re_lo[1..1 + disjoint_elems];
            let re_r = &mut re_hi[..disjoint_elems];
            let im_l = &mut im_lo[1..1 + disjoint_elems];
            let im_r = &mut im_hi[..disjoint_elems];
            let w_all = &w[..disjoint_blocks * pair];

            match spectrum {
                SpectrumIn::Real(spec) => {
                    let s_l = &spec[1..1 + disjoint_elems];
                    let s_r = &spec[m - disjoint_elems..m];
                    for ((((((r1_s, i1_s), r2_s), i2_s), wb), h1_s), h2_s) in re_l
                        .chunks_exact_mut(lanes)
                        .zip(im_l.chunks_exact_mut(lanes))
                        .zip(re_r.chunks_exact_mut(lanes).rev())
                        .zip(im_r.chunks_exact_mut(lanes).rev())
                        .zip(w_all.chunks_exact(pair))
                        .zip(s_l.chunks_exact(lanes))
                        .zip(s_r.chunks_exact(lanes).rev())
                    {
                        let (wc_s, ws_s) = wb.split_at(lanes);
                        let r1 = V::load_slice(simd, r1_s);
                        let i1 = V::load_slice(simd, i1_s);
                        let r2 = V::load_slice(simd, r2_s).reverse(simd);
                        let i2 = V::load_slice(simd, i2_s).reverse(simd);
                        let wc = V::load_slice(simd, wc_s);
                        let ws = V::load_slice(simd, ws_s);
                        let h1r = V::load_slice(simd, h1_s);
                        let h2r = V::load_slice(simd, h2_s).reverse(simd);

                        let dr = h1r - h2r;
                        let ar = ws.nmadd(dr, h1r);
                        let br = ws.madd(dr, h2r);
                        let cr = wc * dr;

                        let o1r = cr.madd(i2, ar * r1);
                        let o1i = cr.madd(r2, ar * i1);
                        let o2r = cr.madd(i1, br * r2);
                        let o2i = cr.madd(r1, br * i2);

                        o1r.store_slice_at(r1_s);
                        o1i.store_slice_at(i1_s);
                        o2r.reverse(simd).store_slice_at(r2_s);
                        o2i.reverse(simd).store_slice_at(i2_s);
                    }
                }
                SpectrumIn::Complex(spec) => {
                    for (b, ((((r1_s, i1_s), r2_s), i2_s), wb)) in re_l
                        .chunks_exact_mut(lanes)
                        .zip(im_l.chunks_exact_mut(lanes))
                        .zip(re_r.chunks_exact_mut(lanes).rev())
                        .zip(im_r.chunks_exact_mut(lanes).rev())
                        .zip(w_all.chunks_exact(pair))
                        .enumerate()
                    {
                        let k = b * lanes + 1;
                        let mirror = m - k - lanes + 1;
                        let (wc_s, ws_s) = wb.split_at(lanes);
                        let r1 = V::load_slice(simd, r1_s);
                        let i1 = V::load_slice(simd, i1_s);
                        let r2 = V::load_slice(simd, r2_s).reverse(simd);
                        let i2 = V::load_slice(simd, i2_s).reverse(simd);
                        let wc = V::load_slice(simd, wc_s);
                        let ws = V::load_slice(simd, ws_s);
                        let (h1r, h1i) = V::load_complex::<true>(simd, spec, k);
                        let (h2r_raw, h2i_raw) = V::load_complex::<true>(simd, spec, mirror);
                        let h2r = h2r_raw.reverse(simd);
                        let h2i = h2i_raw.reverse(simd);

                        let dr = h1r - h2r;
                        let ar = ws.nmadd(dr, h1r);
                        let br = ws.madd(dr, h2r);
                        let cr = wc * dr;

                        let mut o1r = cr.madd(i2, ar * r1);
                        let mut o1i = cr.madd(r2, ar * i1);
                        let mut o2r = cr.madd(i1, br * r2);
                        let mut o2i = cr.madd(r1, br * i2);

                        let di = h1i + h2i;
                        let ai = ws.nmadd(di, h1i);
                        let bi = (ws * di) - h2i;
                        let ci = wc * di;

                        o1r = ai.nmadd(i1, ci.nmadd(r2, o1r));
                        o1i = ai.madd(r1, ci.madd(i2, o1i));
                        o2r = bi.madd(i2, ci.madd(r1, o2r));
                        o2i = bi.nmadd(r2, ci.nmadd(i1, o2i));

                        o1r.store_slice_at(r1_s);
                        o1i.store_slice_at(i1_s);
                        o2r.reverse(simd).store_slice_at(r2_s);
                        o2i.reverse(simd).store_slice_at(i2_s);
                    }
                }
            }
        }

        // Single center block overlapping at `num_elements` (`m / 2`).
        let b = disjoint_blocks;
        let k = b * lanes + 1;
        let mirror = m - k - lanes + 1;

        let r1 = V::load(simd, buf_re, k);
        let i1 = V::load(simd, buf_im, k);
        let r2 = V::load(simd, buf_re, mirror).reverse(simd);
        let i2 = V::load(simd, buf_im, mirror).reverse(simd);

        let wc = V::load(simd, w, b * pair);
        let ws = V::load(simd, w, b * pair + lanes);

        match spectrum {
            SpectrumIn::Real(spec) => {
                let h1r = V::load(simd, spec, k);
                let h2r = V::load(simd, spec, mirror).reverse(simd);

                let dr = h1r - h2r;
                let ar = ws.nmadd(dr, h1r);
                let br = ws.madd(dr, h2r);
                let cr = wc * dr;

                let o1r = cr.madd(i2, ar * r1);
                let o1i = cr.madd(r2, ar * i1);
                let o2r = cr.madd(i1, br * r2);
                let o2i = cr.madd(r1, br * i2);

                o1r.store(buf_re, k);
                o1i.store(buf_im, k);
                o2r.reverse(simd).store(buf_re, mirror);
                o2i.reverse(simd).store(buf_im, mirror);
            }
            SpectrumIn::Complex(spec) => {
                let (h1r, h1i) = V::load_complex::<true>(simd, spec, k);
                let (h2r_raw, h2i_raw) = V::load_complex::<true>(simd, spec, mirror);
                let h2r = h2r_raw.reverse(simd);
                let h2i = h2i_raw.reverse(simd);

                let dr = h1r - h2r;
                let ar = ws.nmadd(dr, h1r);
                let br = ws.madd(dr, h2r);
                let cr = wc * dr;

                let mut o1r = cr.madd(i2, ar * r1);
                let mut o1i = cr.madd(r2, ar * i1);
                let mut o2r = cr.madd(i1, br * r2);
                let mut o2i = cr.madd(r1, br * i2);

                let di = h1i + h2i;
                let ai = ws.nmadd(di, h1i);
                let bi = (ws * di) - h2i;
                let ci = wc * di;

                o1r = ai.nmadd(i1, ci.nmadd(r2, o1r));
                o1i = ai.madd(r1, ci.madd(i2, o1i));
                o2r = bi.madd(i2, ci.madd(r1, o2r));
                o2i = bi.nmadd(r2, ci.nmadd(i1, o2i));

                o1r.store(buf_re, k);
                o1i.store(buf_im, k);
                o2r.reverse(simd).store(buf_re, mirror);
                o2i.reverse(simd).store(buf_im, mirror);
            }
        }
    } else {
        let num_blocks = num_elements.div_ceil(step);
        for b in 0..num_blocks {
            for l in 0..step {
                let k = b * step + l + 1;
                if k > num_elements {
                    continue;
                }
                let mirror = m - k;
                let r1 = buf_re[k];
                let i1 = buf_im[k];
                let r2 = buf_re[mirror];
                let i2 = buf_im[mirror];
                let wc = w[b * step * 2 + l];
                let ws = w[b * step * 2 + step + l];

                let (h1r, h1i, h2r, h2i, is_complex) = match spectrum {
                    SpectrumIn::Real(s) => (s[k], F::ZERO, s[mirror], F::ZERO, false),
                    SpectrumIn::Complex(c) => {
                        let (a, b) = c.load_scalar::<true>(k);
                        let (d, e) = c.load_scalar::<true>(mirror);
                        (a, b, d, e, true)
                    }
                };

                let dr = h1r - h2r;
                let ar = h1r - ws * dr;
                let br = h2r + ws * dr;
                let cr = wc * dr;

                let mut o1r = ar * r1 + cr * i2;
                let mut o1i = ar * i1 + cr * r2;
                let mut o2r = br * r2 + cr * i1;
                let mut o2i = br * i2 + cr * r1;

                if is_complex {
                    let di = h1i + h2i;
                    let ai = h1i - ws * di;
                    let bi = -h2i + ws * di;
                    let ci = wc * di;

                    o1r = o1r - ci * r2 - ai * i1;
                    o1i = o1i + ci * i2 + ai * r1;
                    o2r = o2r + ci * r1 + bi * i2;
                    o2i = o2i - ci * i1 - bi * r2;
                }

                buf_re[k] = o1r;
                buf_im[k] = o1i;
                buf_re[mirror] = o2r;
                buf_im[mirror] = o2i;
            }
        }
    }
}

#[cold]
#[inline(never)]
pub(super) fn rfft_forward_post_inplace_small<F: crate::types::Float>(
    output: &mut ComplexOut<'_, F>,
    cfft_size: usize,
    num_elements: usize,
    step: usize,
    w: &[F],
) {
    let num_blocks = num_elements.div_ceil(step);
    for b in 0..num_blocks {
        for l in 0..step {
            let k = b * step + l + 1;
            if k > num_elements {
                continue;
            }
            let mirror = cfft_size - k;
            let (r1, i1) = output.load_scalar::<true>(k);
            let (r2, i2) = output.load_scalar::<true>(mirror);
            let wc = w[b * step * 2 + l];
            let ws = w[b * step * 2 + step + l];

            let si = i1 + i2;
            let dr = r1 - r2;

            let xr_k = (r1 + si * wc) - dr * ws;
            let xi_k = (i1 - si * ws) - dr * wc;
            let xr_m = (r2 - si * wc) + dr * ws;
            let xi_m = (i2 - si * ws) - dr * wc;

            output.store_scalar::<true>(k, xr_k, xi_k);
            output.store_scalar::<true>(mirror, xr_m, xi_m);
        }
    }
}

#[cold]
#[inline(never)]
pub(super) fn rfft_forward_post_small<F: crate::types::Float>(
    in_re: &[F],
    in_im: &[F],
    output: &mut ComplexOut<'_, F>,
    cfft_size: usize,
    num_elements: usize,
    step: usize,
    w: &[F],
) {
    let num_blocks = num_elements.div_ceil(step);
    for b in 0..num_blocks {
        for l in 0..step {
            let k = b * step + l + 1;
            if k > num_elements {
                continue;
            }
            let mirror = cfft_size - k;
            let r1 = in_re[k];
            let i1 = in_im[k];
            let r2 = in_re[mirror];
            let i2 = in_im[mirror];
            let wc = w[b * step * 2 + l];
            let ws = w[b * step * 2 + step + l];

            let si = i1 + i2;
            let dr = r1 - r2;

            let xr_k = (r1 + si * wc) - dr * ws;
            let xi_k = (i1 - si * ws) - dr * wc;
            let xr_m = (r2 - si * wc) + dr * ws;
            let xi_m = (i2 - si * ws) - dr * wc;

            output.store_scalar::<true>(k, xr_k, xi_k);
            output.store_scalar::<true>(mirror, xr_m, xi_m);
        }
    }
}

#[cold]
#[inline(never)]
pub(super) fn rfft_backward_pre_small<F: crate::types::Float>(
    input: &ComplexIn<'_, F>,
    out_re: &mut [F],
    out_im: &mut [F],
    cfft_size: usize,
    num_elements: usize,
    step: usize,
    w: &[F],
) {
    let num_blocks = num_elements.div_ceil(step);
    for b in 0..num_blocks {
        for l in 0..step {
            let k = b * step + l + 1;
            if k > num_elements {
                continue;
            }
            let mirror = cfft_size - k;
            let (r1, i1) = input.load_scalar::<true>(k);
            let (r2, i2) = input.load_scalar::<true>(mirror);
            let wc = w[b * step * 2 + l];
            let ws = w[b * step * 2 + step + l];

            let si = i1 + i2;
            let dr = r1 - r2;

            let zr_k = (r1 - si * wc) - dr * ws;
            let zi_k = (i1 - si * ws) + dr * wc;
            let zr_m = (r2 + si * wc) + dr * ws;
            let zi_m = (i2 - si * ws) + dr * wc;

            out_re[k] = zr_k;
            out_im[k] = zi_k;
            out_re[mirror] = zr_m;
            out_im[mirror] = zi_m;
        }
    }
}
