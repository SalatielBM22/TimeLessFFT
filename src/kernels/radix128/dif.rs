// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::split::parts_mut;
use crate::plan::MacroTwiddleStage;
use crate::simd::{FloatSimd, SimdVec};
use crate::types::ComplexIn;

/// Cooley-Tukey DIF radix-4 first pass (AoS/SoA -> AoSoA).
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
pub(crate) fn radix4_first_pass_dif_fused_aosoa<
    const IS_FORWARD: bool,
    S: Simd,
    F: FloatSimd<S>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (o0, rest) = out_aosoa[..n << 1].split_at_mut(half_n);
    let (o1, rest) = rest.split_at_mut(half_n);
    let (o2, o3) = rest.split_at_mut(half_n);
    let w_slice = &w[..(quarter_n / lanes) * w_step];

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn dif_store<S: Simd, F: FloatSimd<S>>(
        simd: S,
        x0: (F::Vec, F::Vec),
        x1: (F::Vec, F::Vec),
        x2: (F::Vec, F::Vec),
        x3: (F::Vec, F::Vec),
        wb: &[F],
        d0: &mut [F],
        d1: &mut [F],
        d2: &mut [F],
        d3: &mut [F],
    ) {
        let lanes = F::LANES;
        let t0_r = x0.0 + x2.0;
        let t0_i = x0.1 + x2.1;
        let t1_r = x0.0 - x2.0;
        let t1_i = x0.1 - x2.1;
        let t2_r = x1.0 + x3.0;
        let t2_i = x1.1 + x3.1;
        let t3_r = x1.0 - x3.0;
        let t3_i = x1.1 - x3.1;

        let (d0_r, d0_i) = d0.split_at_mut(lanes);
        (t0_r + t2_r).store_slice_at(d0_r);
        (t0_i + t2_i).store_slice_at(d0_i);

        let (w1_rs, w_rest) = wb.split_at(lanes);
        let (w1_is, w_rest) = w_rest.split_at(lanes);
        let (w2_rs, w_rest) = w_rest.split_at(lanes);
        let (w2_is, w_rest) = w_rest.split_at(lanes);
        let (w3_rs, w3_is) = w_rest.split_at(lanes);

        let y2_r = t0_r - t2_r;
        let y2_i = t0_i - t2_i;
        let w2_r = F::Vec::load_slice(simd, w2_rs);
        let w2_i = F::Vec::load_slice(simd, w2_is);
        let (d2_r, d2_i) = d2.split_at_mut(lanes);
        y2_i.nmadd(w2_i, y2_r * w2_r).store_slice_at(d2_r);
        y2_i.madd(w2_r, y2_r * w2_i).store_slice_at(d2_i);

        let y1_r = t1_r + t3_i;
        let y1_i = t1_i - t3_r;
        let w1_r = F::Vec::load_slice(simd, w1_rs);
        let w1_i = F::Vec::load_slice(simd, w1_is);
        let (d1_r, d1_i) = d1.split_at_mut(lanes);
        y1_i.nmadd(w1_i, y1_r * w1_r).store_slice_at(d1_r);
        y1_i.madd(w1_r, y1_r * w1_i).store_slice_at(d1_i);

        let y3_r = t1_r - t3_i;
        let y3_i = t1_i + t3_r;
        let w3_r = F::Vec::load_slice(simd, w3_rs);
        let w3_i = F::Vec::load_slice(simd, w3_is);
        let (d3_r, d3_i) = d3.split_at_mut(lanes);
        y3_i.nmadd(w3_i, y3_r * w3_r).store_slice_at(d3_r);
        y3_i.madd(w3_r, y3_r * w3_i).store_slice_at(d3_i);
    }

    match input {
        ComplexIn::AoS(s) => {
            let (q0, rest) = s[..n].split_at(quarter_n);
            let (q1, rest) = rest.split_at(quarter_n);
            let (q2, q3) = rest.split_at(quarter_n);
            for ((((((((c0, c1), c2), c3), wb), d0), d1), d2), d3) in q0
                .chunks_exact(lanes)
                .zip(q1.chunks_exact(lanes))
                .zip(q2.chunks_exact(lanes))
                .zip(q3.chunks_exact(lanes))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair))
            {
                dif_store::<S, F>(
                    simd,
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c3),
                    wb,
                    d0,
                    d1,
                    d2,
                    d3,
                );
            }
        }
        ComplexIn::Interleaved(s) => {
            let qlen = quarter_n << 1;
            let (q0, rest) = s[..n << 1].split_at(qlen);
            let (q1, rest) = rest.split_at(qlen);
            let (q2, q3) = rest.split_at(qlen);
            for ((((((((c0, c1), c2), c3), wb), d0), d1), d2), d3) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair))
            {
                dif_store::<S, F>(
                    simd,
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c3),
                    wb,
                    d0,
                    d1,
                    d2,
                    d3,
                );
            }
        }
        ComplexIn::SoA(re, im) => {
            let (r0s, rest) = re[..n].split_at(quarter_n);
            let (r1s, rest) = rest.split_at(quarter_n);
            let (r2s, r3s) = rest.split_at(quarter_n);
            let (i0s, rest) = im[..n].split_at(quarter_n);
            let (i1s, rest) = rest.split_at(quarter_n);
            let (i2s, i3s) = rest.split_at(quarter_n);
            let it_in = r0s
                .chunks_exact(lanes)
                .zip(r1s.chunks_exact(lanes))
                .zip(r2s.chunks_exact(lanes))
                .zip(r3s.chunks_exact(lanes))
                .zip(i0s.chunks_exact(lanes))
                .zip(i1s.chunks_exact(lanes))
                .zip(i2s.chunks_exact(lanes))
                .zip(i3s.chunks_exact(lanes));
            let it_out = w_slice
                .chunks_exact(w_step)
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair));
            for ((((((((a0, a1), a2), a3), b0), b1), b2), b3), ((((wb, d0), d1), d2), d3)) in
                it_in.zip(it_out)
            {
                let lp = |rs: &[F], is: &[F]| {
                    let a = F::Vec::load_slice(simd, rs);
                    let b = F::Vec::load_slice(simd, is);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                };
                dif_store::<S, F>(
                    simd,
                    lp(a0, b0),
                    lp(a1, b1),
                    lp(a2, b2),
                    lp(a3, b3),
                    wb,
                    d0,
                    d1,
                    d2,
                    d3,
                );
            }
        }
    }
}

/// One in-place Cooley-Tukey DIF radix-4 block on AoSoA data.
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn radix4_dif_aosoa_block<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    width: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quad = width << 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    // Total splits (#63): this block runs once per depth-first block, i.e. on a loop cycle.
    let (Some([q0, q1, q2, q3]), Some(w_slice)) = (
        parts_mut::<4, _>(workspace, quad),
        w.get(..(width / lanes) * w_step),
    ) else {
        return;
    };

    for ((((c0, c1), c2), c3), wb) in q0
        .chunks_exact_mut(pair)
        .zip(q1.chunks_exact_mut(pair))
        .zip(q2.chunks_exact_mut(pair))
        .zip(q3.chunks_exact_mut(pair))
        .zip(w_slice.chunks_exact(w_step))
    {
        let (c0_r, c0_i) = c0.split_at_mut(lanes);
        let (c2_r, c2_i) = c2.split_at_mut(lanes);
        let r0 = F::Vec::load_slice(simd, c0_r);
        let i0 = F::Vec::load_slice(simd, c0_i);
        let r2 = F::Vec::load_slice(simd, c2_r);
        let i2 = F::Vec::load_slice(simd, c2_i);
        let t0_r = r0 + r2;
        let t0_i = i0 + i2;
        let t1_r = r0 - r2;
        let t1_i = i0 - i2;

        let (c1_r, c1_i) = c1.split_at_mut(lanes);
        let (c3_r, c3_i) = c3.split_at_mut(lanes);
        let r1 = F::Vec::load_slice(simd, c1_r);
        let i1 = F::Vec::load_slice(simd, c1_i);
        let r3 = F::Vec::load_slice(simd, c3_r);
        let i3 = F::Vec::load_slice(simd, c3_i);
        let t2_r = r1 + r3;
        let t2_i = i1 + i3;
        let t3_r = r1 - r3;
        let t3_i = i1 - i3;

        (t0_r + t2_r).store_slice_at(c0_r);
        (t0_i + t2_i).store_slice_at(c0_i);

        let (w1_rs, w_rest) = wb.split_at(lanes);
        let (w1_is, w_rest) = w_rest.split_at(lanes);
        let (w2_rs, w_rest) = w_rest.split_at(lanes);
        let (w2_is, w_rest) = w_rest.split_at(lanes);
        let (w3_rs, w3_is) = w_rest.split_at(lanes);

        let y2_r = t0_r - t2_r;
        let y2_i = t0_i - t2_i;
        let w2_r = F::Vec::load_slice(simd, w2_rs);
        let w2_i = F::Vec::load_slice(simd, w2_is);
        y2_i.nmadd(w2_i, y2_r * w2_r).store_slice_at(c2_r);
        y2_i.madd(w2_r, y2_r * w2_i).store_slice_at(c2_i);

        let y1_r = t1_r + t3_i;
        let y1_i = t1_i - t3_r;
        let w1_r = F::Vec::load_slice(simd, w1_rs);
        let w1_i = F::Vec::load_slice(simd, w1_is);
        y1_i.nmadd(w1_i, y1_r * w1_r).store_slice_at(c1_r);
        y1_i.madd(w1_r, y1_r * w1_i).store_slice_at(c1_i);

        let y3_r = t1_r - t3_i;
        let y3_i = t1_i + t3_r;
        let w3_r = F::Vec::load_slice(simd, w3_rs);
        let w3_i = F::Vec::load_slice(simd, w3_is);
        y3_i.nmadd(w3_i, y3_r * w3_r).store_slice_at(c3_r);
        y3_i.madd(w3_r, y3_r * w3_i).store_slice_at(c3_i);
    }
}

/// Depth-first macro Cooley-Tukey DIF traversal (keeps descendants cache-resident).
pub(crate) fn radix4_dif_aosoa_depth_first<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    stages: &[MacroTwiddleStage],
) {
    // x86-64: the recursion cannot inline into the caller's `vectorize`, so re-enter it or every
    // fearless_simd op of the body becomes an outlined call (#56). Neon needs no re-entry.
    if cfg!(target_arch = "x86_64") {
        simd.vectorize(
            #[inline(always)]
            || radix4_dif_aosoa_depth_first_body(simd, workspace, n, width, w, stages),
        )
    } else {
        radix4_dif_aosoa_depth_first_body(simd, workspace, n, width, w, stages)
    }
}

#[inline(always)]
fn radix4_dif_aosoa_depth_first_body<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    stages: &[MacroTwiddleStage],
) {
    let sub_n = width << 2;
    // `n / sub_n` blocks of `sub_n` complex bins (`2 * sub_n` AoSoA scalars) each.
    let Some(ws) = workspace.get_mut(..n << 1) else {
        return;
    };
    let blocks = ws.chunks_exact_mut((sub_n << 1).max(1));
    let Some((stage, rest_stages)) = stages.split_first() else {
        return;
    };
    if rest_stages.is_empty() {
        for block_ws in blocks {
            radix4_dif_aosoa_block(simd, block_ws, width, w);
        }
        return;
    }

    let next_width = width >> 2;
    let Some(next_w) = w.get(stage.w_stride..) else {
        return;
    };
    for block_ws in blocks {
        radix4_dif_aosoa_block(simd, block_ws, width, w);
        radix4_dif_aosoa_depth_first(simd, block_ws, sub_n, next_width, next_w, rest_stages);
    }
}
