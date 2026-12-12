// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::plan::twiddle::rfft_lanes_for_order;
use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut};

use super::rfft_conv::{
    rfft_backward_pre_small, rfft_forward_post_inplace_small, rfft_forward_post_small,
};

/// In-place RFFT forward post-processing directly on the `N/2 + 1` complex output buffer.
/// Eliminates the separate `rfft_buf_re`/`rfft_buf_im` copy (matching `execute_rfft_forward_post_inplace`).
#[inline(never)]
pub(crate) fn execute_rfft_forward_post_inplace<
    S: Simd,
    F: crate::types::Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    output: &mut ComplexOut<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cfft_size = 1usize << cfft_order;
            let (r0, i0) = output.load_scalar::<true>(0);
            output.store_scalar::<true>(0, r0 + i0, F::ZERO);
            output.store_scalar::<true>(cfft_size, r0 - i0, F::ZERO);

            let num_elements = cfft_size >> 1;
            if num_elements == 0 {
                return;
            }

            let step = rfft_lanes_for_order(cfft_order, V::LANES);
            let lanes = V::LANES;

            if step == lanes {
                let num_blocks = num_elements / lanes;
                let pair = lanes << 1;

                #[inline(always)]
                fn rfft_inplace_butterfly<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
                    simd: S,
                    r1: V,
                    i1: V,
                    r2_raw: V,
                    i2_raw: V,
                    wb: &[F],
                ) -> ((V, V), (V, V)) {
                    let lanes = V::LANES;
                    let r2 = r2_raw.reverse(simd);
                    let i2 = i2_raw.reverse(simd);
                    let (wc_s, ws_s) = wb.split_at(lanes);
                    let wc = V::load_slice(simd, wc_s);
                    let ws = V::load_slice(simd, ws_s);
                    let si = i1 + i2;
                    let dr = r1 - r2;
                    let xr_k = dr.nmadd(ws, si.madd(wc, r1));
                    let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
                    let xr_m = dr.madd(ws, si.nmadd(wc, r2));
                    let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));
                    ((xr_k, xi_k), (xr_m.reverse(simd), xi_m.reverse(simd)))
                }

                let disjoint_blocks = num_blocks - 1;
                let disjoint_elems = disjoint_blocks * lanes;
                if disjoint_blocks > 0 {
                    let w_all = &w[..disjoint_blocks * pair];
                    match output {
                        ComplexOut::AoS(s) => {
                            let (left_part, right_part) = s[..cfft_size].split_at_mut(num_elements);
                            let out_l = &mut left_part[1..1 + disjoint_elems];
                            let out_r = &mut right_part[num_elements - disjoint_elems..];
                            for ((dl, dr), wb) in out_l
                                .chunks_exact_mut(lanes)
                                .zip(out_r.chunks_exact_mut(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                            {
                                let (r1, i1) = V::load_aos_slice::<true>(simd, dl);
                                let (r2, i2) = V::load_aos_slice::<true>(simd, dr);
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_inplace_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                xr_k.store_aos_slice::<true>(xi_k, dl);
                                xr_m.store_aos_slice::<true>(xi_m, dr);
                            }
                        }
                        ComplexOut::SoA(out_re, out_im) => {
                            let (re_l_part, re_r_part) =
                                out_re[..cfft_size].split_at_mut(num_elements);
                            let (im_l_part, im_r_part) =
                                out_im[..cfft_size].split_at_mut(num_elements);
                            let re_l = &mut re_l_part[1..1 + disjoint_elems];
                            let re_r = &mut re_r_part[num_elements - disjoint_elems..];
                            let im_l = &mut im_l_part[1..1 + disjoint_elems];
                            let im_r = &mut im_r_part[num_elements - disjoint_elems..];
                            for ((((dr_l, di_l), dr_r), di_r), wb) in re_l
                                .chunks_exact_mut(lanes)
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                            {
                                let r1 = V::load_slice(simd, dr_l);
                                let i1 = V::load_slice(simd, di_l);
                                let r2 = V::load_slice(simd, dr_r);
                                let i2 = V::load_slice(simd, di_r);
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_inplace_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                xr_k.store_slice_at(dr_l);
                                xi_k.store_slice_at(di_l);
                                xr_m.store_slice_at(dr_r);
                                xi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexOut::Interleaved(s) => {
                            let (left_part, right_part) =
                                s[..cfft_size << 1].split_at_mut(num_elements << 1);
                            let out_l = &mut left_part[2..2 + (disjoint_elems << 1)];
                            let out_r = &mut right_part[(num_elements - disjoint_elems) << 1..];
                            for ((dl, dr), wb) in out_l
                                .chunks_exact_mut(pair)
                                .zip(out_r.chunks_exact_mut(pair).rev())
                                .zip(w_all.chunks_exact(pair))
                            {
                                let (r1, i1) = V::load_interleaved_slice::<true>(simd, dl);
                                let (r2, i2) = V::load_interleaved_slice::<true>(simd, dr);
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_inplace_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                xr_k.store_interleaved_slice::<true>(xi_k, dl);
                                xr_m.store_interleaved_slice::<true>(xi_m, dr);
                            }
                        }
                    }
                }

                // Single center block overlapping at `num_elements` (`cfft_size / 2`).
                let b = disjoint_blocks;
                let k = b * lanes + 1;
                let mirror = cfft_size - k - lanes + 1;
                let (r1, i1) = V::load_complex_out::<true>(simd, output, k);
                let (r2, i2) = V::load_complex_out::<true>(simd, output, mirror);
                let ((xr_k, xi_k), (xr_m, xi_m)) = rfft_inplace_butterfly::<S, F, V>(
                    simd,
                    r1,
                    i1,
                    r2,
                    i2,
                    &w[b * pair..(b + 1) * pair],
                );
                V::store_complex::<true>(simd, output, k, xr_k, xi_k);
                V::store_complex::<true>(simd, output, mirror, xr_m, xi_m);
            } else {
                rfft_forward_post_inplace_small(output, cfft_size, num_elements, step, w);
            }
        },
    )
}

/// RFFT forward post-processing: SoA half-size CFFT output -> `N/2 + 1` complex bins.
#[inline(never)]
pub(crate) fn execute_rfft_forward_post<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
    simd: S,
    in_re: &[F],
    in_im: &[F],
    output: &mut ComplexOut<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cfft_size = 1usize << cfft_order;
            let r0 = in_re[0];
            let i0 = in_im[0];
            output.store_scalar::<true>(0, r0 + i0, F::ZERO);
            output.store_scalar::<true>(cfft_size, r0 - i0, F::ZERO);

            let num_elements = cfft_size >> 1;
            if num_elements == 0 {
                return;
            }

            let step = rfft_lanes_for_order(cfft_order, V::LANES);
            let lanes = V::LANES;

            if step == lanes {
                let num_blocks = num_elements / lanes;
                let pair = lanes << 1;

                #[inline(always)]
                fn rfft_fwd_butterfly<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
                    simd: S,
                    r1_s: &[F],
                    i1_s: &[F],
                    r2_s: &[F],
                    i2_s: &[F],
                    wb: &[F],
                ) -> ((V, V), (V, V)) {
                    let lanes = V::LANES;
                    let r1 = V::load_slice(simd, r1_s);
                    let i1 = V::load_slice(simd, i1_s);
                    let r2 = V::load_slice(simd, r2_s).reverse(simd);
                    let i2 = V::load_slice(simd, i2_s).reverse(simd);
                    let (wc_s, ws_s) = wb.split_at(lanes);
                    let wc = V::load_slice(simd, wc_s);
                    let ws = V::load_slice(simd, ws_s);
                    let si = i1 + i2;
                    let dr = r1 - r2;
                    let xr_k = dr.nmadd(ws, si.madd(wc, r1));
                    let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
                    let xr_m = dr.madd(ws, si.nmadd(wc, r2));
                    let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));
                    ((xr_k, xi_k), (xr_m.reverse(simd), xi_m.reverse(simd)))
                }

                // Disjoint prefix/suffix blocks (0..num_blocks - 1): zero bounds checks!
                let disjoint_blocks = num_blocks - 1;
                let disjoint_elems = disjoint_blocks * lanes;
                if disjoint_blocks > 0 {
                    let r1_all = &in_re[1..1 + disjoint_elems];
                    let i1_all = &in_im[1..1 + disjoint_elems];
                    let r2_all = &in_re[cfft_size - disjoint_elems..cfft_size];
                    let i2_all = &in_im[cfft_size - disjoint_elems..cfft_size];
                    let w_all = &w[..disjoint_blocks * pair];

                    match output {
                        ComplexOut::AoS(s) => {
                            let (left_part, right_part) = s[..cfft_size].split_at_mut(num_elements);
                            let out_l = &mut left_part[1..1 + disjoint_elems];
                            let out_r = &mut right_part[num_elements - disjoint_elems..];
                            for ((((((r1_s, i1_s), r2_s), i2_s), wb), dl), dr) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(out_l.chunks_exact_mut(lanes))
                                .zip(out_r.chunks_exact_mut(lanes).rev())
                            {
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_fwd_butterfly::<S, F, V>(simd, r1_s, i1_s, r2_s, i2_s, wb);
                                xr_k.store_aos_slice::<true>(xi_k, dl);
                                xr_m.store_aos_slice::<true>(xi_m, dr);
                            }
                        }
                        ComplexOut::SoA(out_re, out_im) => {
                            let (re_l_part, re_r_part) =
                                out_re[..cfft_size].split_at_mut(num_elements);
                            let (im_l_part, im_r_part) =
                                out_im[..cfft_size].split_at_mut(num_elements);
                            let re_l = &mut re_l_part[1..1 + disjoint_elems];
                            let re_r = &mut re_r_part[num_elements - disjoint_elems..];
                            let im_l = &mut im_l_part[1..1 + disjoint_elems];
                            let im_r = &mut im_r_part[num_elements - disjoint_elems..];
                            for (
                                (((((((r1_s, i1_s), r2_s), i2_s), wb), dr_l), di_l), dr_r),
                                di_r,
                            ) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_fwd_butterfly::<S, F, V>(simd, r1_s, i1_s, r2_s, i2_s, wb);
                                xr_k.store_slice_at(dr_l);
                                xi_k.store_slice_at(di_l);
                                xr_m.store_slice_at(dr_r);
                                xi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexOut::Interleaved(s) => {
                            let (left_part, right_part) =
                                s[..cfft_size << 1].split_at_mut(num_elements << 1);
                            let out_l = &mut left_part[2..2 + (disjoint_elems << 1)];
                            let out_r = &mut right_part[(num_elements - disjoint_elems) << 1..];
                            for ((((((r1_s, i1_s), r2_s), i2_s), wb), dl), dr) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(out_l.chunks_exact_mut(pair))
                                .zip(out_r.chunks_exact_mut(pair).rev())
                            {
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_fwd_butterfly::<S, F, V>(simd, r1_s, i1_s, r2_s, i2_s, wb);
                                xr_k.store_interleaved_slice::<true>(xi_k, dl);
                                xr_m.store_interleaved_slice::<true>(xi_m, dr);
                            }
                        }
                    }
                }

                // Single center block overlapping at `num_elements` (`cfft_size / 2`).
                let b = disjoint_blocks;
                let k = b * lanes + 1;
                let mirror = cfft_size - k - lanes + 1;
                let ((xr_k, xi_k), (xr_m, xi_m)) = rfft_fwd_butterfly::<S, F, V>(
                    simd,
                    &in_re[k..k + lanes],
                    &in_im[k..k + lanes],
                    &in_re[mirror..mirror + lanes],
                    &in_im[mirror..mirror + lanes],
                    &w[b * pair..(b + 1) * pair],
                );
                V::store_complex::<true>(simd, output, k, xr_k, xi_k);
                V::store_complex::<true>(simd, output, mirror, xr_m, xi_m);
            } else {
                rfft_forward_post_small(in_re, in_im, output, cfft_size, num_elements, step, w);
            }
        },
    )
}

/// RFFT backward pre-processing: `N/2 + 1` complex bins -> SoA half-size CFFT input.
#[inline(never)]
pub(crate) fn execute_rfft_backward_pre<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_re: &mut [F],
    out_im: &mut [F],
    cfft_order: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cfft_size = 1usize << cfft_order;
            let (r0, _) = input.load_scalar::<true>(0);
            let (r_nyq, _) = input.load_scalar::<true>(cfft_size);
            out_re[0] = (r0 + r_nyq) * F::HALF;
            out_im[0] = (r0 - r_nyq) * F::HALF;

            let num_elements = cfft_size >> 1;
            if num_elements == 0 {
                return;
            }

            let step = rfft_lanes_for_order(cfft_order, V::LANES);
            let lanes = V::LANES;

            if step == lanes {
                let num_blocks = num_elements / lanes;
                let pair = lanes << 1;

                #[inline(always)]
                fn rfft_bwd_butterfly<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
                    simd: S,
                    r1: V,
                    i1: V,
                    r2_raw: V,
                    i2_raw: V,
                    wb: &[F],
                ) -> ((V, V), (V, V)) {
                    let lanes = V::LANES;
                    let r2 = r2_raw.reverse(simd);
                    let i2 = i2_raw.reverse(simd);
                    let (wc_s, ws_s) = wb.split_at(lanes);
                    let wc = V::load_slice(simd, wc_s);
                    let ws = V::load_slice(simd, ws_s);
                    let si = i1 + i2;
                    let dr = r1 - r2;
                    let zr_k = dr.nmadd(ws, si.nmadd(wc, r1));
                    let zi_k = dr.madd(wc, si.nmadd(ws, i1));
                    let zr_m = dr.madd(ws, si.madd(wc, r2));
                    let zi_m = dr.madd(wc, si.nmadd(ws, i2));
                    ((zr_k, zi_k), (zr_m.reverse(simd), zi_m.reverse(simd)))
                }

                let disjoint_blocks = num_blocks - 1;
                let disjoint_elems = disjoint_blocks * lanes;
                if disjoint_blocks > 0 {
                    let (re_l_part, re_r_part) = out_re[..cfft_size].split_at_mut(num_elements);
                    let (im_l_part, im_r_part) = out_im[..cfft_size].split_at_mut(num_elements);
                    let re_l = &mut re_l_part[1..1 + disjoint_elems];
                    let re_r = &mut re_r_part[num_elements - disjoint_elems..];
                    let im_l = &mut im_l_part[1..1 + disjoint_elems];
                    let im_r = &mut im_r_part[num_elements - disjoint_elems..];
                    let w_all = &w[..disjoint_blocks * pair];

                    match input {
                        ComplexIn::AoS(s) => {
                            let in_l = &s[1..1 + disjoint_elems];
                            let in_r = &s[cfft_size - disjoint_elems..cfft_size];
                            for ((((((sl, sr), wb), dr_l), di_l), dr_r), di_r) in in_l
                                .chunks_exact(lanes)
                                .zip(in_r.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let (r1, i1) = V::load_aos_slice::<true>(simd, sl);
                                let (r2, i2) = V::load_aos_slice::<true>(simd, sr);
                                let ((zr_k, zi_k), (zr_m, zi_m)) =
                                    rfft_bwd_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                zr_k.store_slice_at(dr_l);
                                zi_k.store_slice_at(di_l);
                                zr_m.store_slice_at(dr_r);
                                zi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexIn::SoA(in_re, in_im) => {
                            let r1_all = &in_re[1..1 + disjoint_elems];
                            let i1_all = &in_im[1..1 + disjoint_elems];
                            let r2_all = &in_re[cfft_size - disjoint_elems..cfft_size];
                            let i2_all = &in_im[cfft_size - disjoint_elems..cfft_size];
                            for (
                                (((((((r1_s, i1_s), r2_s), i2_s), wb), dr_l), di_l), dr_r),
                                di_r,
                            ) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let r1 = V::load_slice(simd, r1_s);
                                let i1 = V::load_slice(simd, i1_s);
                                let r2 = V::load_slice(simd, r2_s);
                                let i2 = V::load_slice(simd, i2_s);
                                let ((zr_k, zi_k), (zr_m, zi_m)) =
                                    rfft_bwd_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                zr_k.store_slice_at(dr_l);
                                zi_k.store_slice_at(di_l);
                                zr_m.store_slice_at(dr_r);
                                zi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexIn::Interleaved(s) => {
                            let in_l = &s[2..2 + (disjoint_elems << 1)];
                            let in_r = &s[(cfft_size - disjoint_elems) << 1..cfft_size << 1];
                            for ((((((sl, sr), wb), dr_l), di_l), dr_r), di_r) in in_l
                                .chunks_exact(pair)
                                .zip(in_r.chunks_exact(pair).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let (r1, i1) = V::load_interleaved_slice::<true>(simd, sl);
                                let (r2, i2) = V::load_interleaved_slice::<true>(simd, sr);
                                let ((zr_k, zi_k), (zr_m, zi_m)) =
                                    rfft_bwd_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                zr_k.store_slice_at(dr_l);
                                zi_k.store_slice_at(di_l);
                                zr_m.store_slice_at(dr_r);
                                zi_m.store_slice_at(di_r);
                            }
                        }
                    }
                }

                // Single center block overlapping at `num_elements` (`cfft_size / 2`).
                let b = disjoint_blocks;
                let k = b * lanes + 1;
                let mirror = cfft_size - k - lanes + 1;
                let (r1, i1) = V::load_complex::<true>(simd, input, k);
                let (r2, i2) = V::load_complex::<true>(simd, input, mirror);
                let ((zr_k, zi_k), (zr_m, zi_m)) = rfft_bwd_butterfly::<S, F, V>(
                    simd,
                    r1,
                    i1,
                    r2,
                    i2,
                    &w[b * pair..(b + 1) * pair],
                );
                zr_k.store(out_re, k);
                zi_k.store(out_im, k);
                zr_m.store(out_re, mirror);
                zi_m.store(out_im, mirror);
            } else {
                rfft_backward_pre_small(input, out_re, out_im, cfft_size, num_elements, step, w);
            }
        },
    )
}

/// RFFT forward squared-magnitude post-processing: SoA CFFT output -> `N/2 + 1` real magnitudes^2.
#[inline(always)]
pub(crate) fn execute_rfft_forward_sqr_mag_post<
    S: Simd,
    F: crate::types::Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    in_re: &[F],
    in_im: &[F],
    output: &mut [F],
    cfft_order: usize,
    w: &[F],
) {
    let cfft_size = 1usize << cfft_order;
    let r0 = in_re[0];
    let i0 = in_im[0];
    let dc = r0 + i0;
    let nyq = r0 - i0;
    output[0] = dc * dc;
    output[cfft_size] = nyq * nyq;

    let num_elements = cfft_size >> 1;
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
            let r1_all = &in_re[1..1 + disjoint_elems];
            let i1_all = &in_im[1..1 + disjoint_elems];
            let r2_all = &in_re[cfft_size - disjoint_elems..cfft_size];
            let i2_all = &in_im[cfft_size - disjoint_elems..cfft_size];
            let w_all = &w[..disjoint_blocks * pair];
            let (out_lo, out_hi) = output.split_at_mut(cfft_size - disjoint_elems);
            let dst_l = &mut out_lo[1..1 + disjoint_elems];
            let dst_r = &mut out_hi[..disjoint_elems];

            for ((((((r1_s, i1_s), r2_s), i2_s), wb), dl), dr_out) in r1_all
                .chunks_exact(lanes)
                .zip(i1_all.chunks_exact(lanes))
                .zip(r2_all.chunks_exact(lanes).rev())
                .zip(i2_all.chunks_exact(lanes).rev())
                .zip(w_all.chunks_exact(pair))
                .zip(dst_l.chunks_exact_mut(lanes))
                .zip(dst_r.chunks_exact_mut(lanes).rev())
            {
                let (wc_s, ws_s) = wb.split_at(lanes);
                let r1 = V::load_slice(simd, r1_s);
                let i1 = V::load_slice(simd, i1_s);
                let r2 = V::load_slice(simd, r2_s).reverse(simd);
                let i2 = V::load_slice(simd, i2_s).reverse(simd);
                let wc = V::load_slice(simd, wc_s);
                let ws = V::load_slice(simd, ws_s);

                let si = i1 + i2;
                let dr = r1 - r2;

                let xr_k = dr.nmadd(ws, si.madd(wc, r1));
                let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
                let xr_m = dr.madd(ws, si.nmadd(wc, r2));
                let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));

                let mag2_k = xr_k.madd(xr_k, xi_k * xi_k);
                let mag2_m = xr_m.madd(xr_m, xi_m * xi_m);

                mag2_k.store_slice_at(dl);
                mag2_m.reverse(simd).store_slice_at(dr_out);
            }
        }

        // Single center block overlapping at `num_elements` (`cfft_size / 2`).
        let b = disjoint_blocks;
        let k = b * lanes + 1;
        let mirror = cfft_size - k - lanes + 1;

        let r1 = V::load(simd, in_re, k);
        let i1 = V::load(simd, in_im, k);
        let r2 = V::load(simd, in_re, mirror).reverse(simd);
        let i2 = V::load(simd, in_im, mirror).reverse(simd);

        let wc = V::load(simd, w, b * pair);
        let ws = V::load(simd, w, b * pair + lanes);

        let si = i1 + i2;
        let dr = r1 - r2;

        let xr_k = dr.nmadd(ws, si.madd(wc, r1));
        let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
        let xr_m = dr.madd(ws, si.nmadd(wc, r2));
        let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));

        let mag2_k = xr_k.madd(xr_k, xi_k * xi_k);
        let mag2_m = xr_m.madd(xr_m, xi_m * xi_m);

        mag2_k.store(output, k);
        mag2_m.reverse(simd).store(output, mirror);
    } else {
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

                output[k] = xr_k * xr_k + xi_k * xi_k;
                output[mirror] = xr_m * xr_m + xi_m * xi_m;
            }
        }
    }
}
