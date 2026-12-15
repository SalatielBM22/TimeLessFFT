// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::split::{parts, parts_mut, strided_parts, strided_parts_mut, tail};

use super::first_pass::{radix4_first_256, radix8_first_256};
use super::last_pass::{radix4_last_256, radix8_last_256};
use crate::plan::{CFFT_COLOR_SLOTS, CfftState, StageType};

#[inline(always)]
fn aliases_4k(a: usize, b: usize) -> bool {
    let d = a.wrapping_sub(b) & 4095;
    !(256..=4096 - 256).contains(&d)
}

#[inline(always)]
pub(crate) fn complex_in_addr<F: Float>(inp: &ComplexIn<'_, F>) -> usize {
    match inp {
        ComplexIn::AoS(s) => s.as_ptr() as usize,
        ComplexIn::SoA(re, _) => re.as_ptr() as usize,
        ComplexIn::Interleaved(s) => s.as_ptr() as usize,
    }
}

#[inline(always)]
pub(crate) fn complex_out_addr<F: Float>(out: &ComplexOut<'_, F>) -> usize {
    match out {
        ComplexOut::AoS(s) => s.as_ptr() as usize,
        ComplexOut::SoA(re, _) => re.as_ptr() as usize,
        ComplexOut::Interleaved(s) => s.as_ptr() as usize,
    }
}

/// Split `workspace` into `(buf0, buf1)` of length `two_stride` each, selecting a
/// 64-byte-aligned cache-color slot that avoids 4K-aliasing (`±256 B mod 4096 B`)
/// against `input_addr` and `output_addr`.
#[inline(always)]
pub(crate) fn split_colored_cfft_workspace<F: Float>(
    workspace: &mut [F],
    two_stride: usize,
    input_addr: usize,
    output_addr: usize,
) -> (&mut [F], &mut [F]) {
    let cl_elems = 64 / F::BYTE_SIZE;
    let max_slot = workspace.len().saturating_sub(2 * two_stride) / cl_elems;
    let slots = max_slot.min(CFFT_COLOR_SLOTS);
    let base_addr = workspace.as_ptr() as usize;
    let buf1_delta = two_stride * F::BYTE_SIZE;
    let mut best_slot = 0usize;
    for slot in 0..=slots {
        let a0 = base_addr + slot * 64;
        let a1 = a0 + buf1_delta;
        if !aliases_4k(a0, input_addr)
            && !aliases_4k(a0, output_addr)
            && !aliases_4k(a0 + 192, input_addr)
            && !aliases_4k(a0 + 192, output_addr)
            && !aliases_4k(a1, input_addr)
            && !aliases_4k(a1, output_addr)
            && !aliases_4k(a1 + 192, input_addr)
            && !aliases_4k(a1 + 192, output_addr)
        {
            best_slot = slot;
            break;
        }
    }
    let off = best_slot * cl_elems;
    let (b0, rest) = workspace[off..].split_at_mut(two_stride);
    (b0, &mut rest[..two_stride])
}
use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

#[inline(always)]
pub(super) fn store_pair_256<S: Simd, F: Float, V: SimdVec<S, F>>(yi: (V, V), dst: &mut [F]) {
    let (dr, di) = dst.split_at_mut(V::LANES);
    yi.0.store_slice_at(dr);
    yi.1.store_slice_at(di);
}

#[inline(always)]
pub(super) fn cmul_load_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    c: &[F],
    wr_s: &[F],
    wi_s: &[F],
) -> (V, V) {
    let (rs, is) = c.split_at(V::LANES);
    let r = V::load_slice(simd, rs);
    let i = V::load_slice(simd, is);
    let wr = V::load_slice(simd, wr_s);
    let wi = V::load_slice(simd, wi_s);
    (i.nmadd(wi, r * wr), i.madd(wr, r * wi))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn r8_tw_bfly_256_streaming<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    c0: &[F],
    c1: &[F],
    c2: &[F],
    c3: &[F],
    c4: &[F],
    c5: &[F],
    c6: &[F],
    c7: &[F],
    wb: &[F],
    mut emit: impl FnMut(usize, V, V),
) {
    let lanes = V::LANES;
    let (w1_r, rest) = wb.split_at(lanes);
    let (w1_i, rest) = rest.split_at(lanes);
    let (w2_r, rest) = rest.split_at(lanes);
    let (w2_i, rest) = rest.split_at(lanes);
    let (w3_r, rest) = rest.split_at(lanes);
    let (w3_i, rest) = rest.split_at(lanes);
    let (w4_r, rest) = rest.split_at(lanes);
    let (w4_i, rest) = rest.split_at(lanes);
    let (w5_r, rest) = rest.split_at(lanes);
    let (w5_i, rest) = rest.split_at(lanes);
    let (w6_r, rest) = rest.split_at(lanes);
    let (w6_i, rest) = rest.split_at(lanes);
    let (w7_r, w7_i) = rest.split_at(lanes);

    // Even R4 sub-butterfly (c0, c2, c4, c6) with JIT twiddle loads.
    let (r0_s, i0_s) = c0.split_at(lanes);
    let (x0_r, x0_i) = (V::load_slice(simd, r0_s), V::load_slice(simd, i0_s));
    let (x4_r, x4_i) = cmul_load_256::<S, F, V>(simd, c4, w4_r, w4_i);
    let (a0_r, a0_i) = (x0_r + x4_r, x0_i + x4_i);
    let (a1_r, a1_i) = (x0_r - x4_r, x0_i - x4_i);

    let (x2_r, x2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
    let (x6_r, x6_i) = cmul_load_256::<S, F, V>(simd, c6, w6_r, w6_i);
    let (a2_r, a2_i) = (x2_r + x6_r, x2_i + x6_i);
    let (a3_r, a3_i) = (x2_r - x6_r, x2_i - x6_i);

    let (e0_r, e0_i) = (a0_r + a2_r, a0_i + a2_i);
    let (e2_r, e2_i) = (a0_r - a2_r, a0_i - a2_i);
    let (e1_r, e1_i) = (a1_r + a3_i, a1_i - a3_r);
    let (e3_r, e3_i) = (a1_r - a3_i, a1_i + a3_r);

    // Odd R4 sub-butterfly (c1, c3, c5, c7) with JIT twiddle loads.
    let (x1_r, x1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
    let (x5_r, x5_i) = cmul_load_256::<S, F, V>(simd, c5, w5_r, w5_i);
    let (b0_r, b0_i) = (x1_r + x5_r, x1_i + x5_i);
    let (b1_r, b1_i) = (x1_r - x5_r, x1_i - x5_i);

    let (x3_r, x3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);
    let (x7_r, x7_i) = cmul_load_256::<S, F, V>(simd, c7, w7_r, w7_i);
    let (b2_r, b2_i) = (x3_r + x7_r, x3_i + x7_i);
    let (b3_r, b3_i) = (x3_r - x7_r, x3_i - x7_i);

    // Stream even-index outputs (0, 4, 2, 6) immediately to shorten live ranges.
    let (o0_r, o0_i) = (b0_r + b2_r, b0_i + b2_i);
    emit(0, e0_r + o0_r, e0_i + o0_i);
    emit(4, e0_r - o0_r, e0_i - o0_i);

    let (o2_r, o2_i) = (b0_r - b2_r, b0_i - b2_i);
    emit(2, e2_r + o2_i, e2_i - o2_r);
    emit(6, e2_r - o2_i, e2_i + o2_r);

    // Stream odd-index outputs (1, 5, 3, 7) with W_8 = INV_SQRT2 * (1 - i).
    let sq = V::splat(simd, F::INV_SQRT2);
    let (o1_r, o1_i) = (b1_r + b3_i, b1_i - b3_r);
    let t1_r = (o1_r + o1_i) * sq;
    let t1_i = (o1_i - o1_r) * sq;
    emit(1, e1_r + t1_r, e1_i + t1_i);
    emit(5, e1_r - t1_r, e1_i - t1_i);

    let (o3_r, o3_i) = (b1_r - b3_i, b1_i + b3_r);
    let u3_r = (o3_r - o3_i) * sq;
    let u3_i = (o3_r + o3_i) * sq;
    emit(3, e3_r - u3_r, e3_i - u3_i);
    emit(7, e3_r + u3_r, e3_i + u3_i);
}

#[inline(never)]
pub(crate) fn radix8_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let double_width = width << 1;
            let pair = lanes << 1;
            let w_step = lanes * 14;
            // Octant `k` block `blk` (`double_width` scalars) feeds output block `blk`
            // (`8 * double_width`), whose row `m` takes butterfly output `m`.
            let (Some([q0, q1, q2, q3, q4, q5, q6, q7]), Some(out_s), Some(w_slice)) = (
                parts::<8, _>(in_aosoa, n >> 2),
                out_aosoa.get_mut(..n << 1),
                w.get(..(width / lanes) * w_step),
            ) else {
                return;
            };
            let dw = double_width.max(1);
            for ((((((((b0, b1), b2), b3), b4), b5), b6), b7), out_blk) in q0
                .chunks_exact(dw)
                .zip(q1.chunks_exact(dw))
                .zip(q2.chunks_exact(dw))
                .zip(q3.chunks_exact(dw))
                .zip(q4.chunks_exact(dw))
                .zip(q5.chunks_exact(dw))
                .zip(q6.chunks_exact(dw))
                .zip(q7.chunks_exact(dw))
                .zip(out_s.chunks_exact_mut((width << 4).max(1)))
            {
                let Some([o0, o1, o2, o3, o4, o5, o6, o7]) =
                    parts_mut::<8, _>(out_blk, double_width)
                else {
                    return;
                };
                for (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                ((((((((c0, c1), c2), c3), c4), c5), c6), c7), d0),
                                                d1,
                                            ),
                                            d2,
                                        ),
                                        d3,
                                    ),
                                    d4,
                                ),
                                d5,
                            ),
                            d6,
                        ),
                        d7,
                    ),
                    wb,
                ) in b0
                    .chunks_exact(pair)
                    .zip(b1.chunks_exact(pair))
                    .zip(b2.chunks_exact(pair))
                    .zip(b3.chunks_exact(pair))
                    .zip(b4.chunks_exact(pair))
                    .zip(b5.chunks_exact(pair))
                    .zip(b6.chunks_exact(pair))
                    .zip(b7.chunks_exact(pair))
                    .zip(o0.chunks_exact_mut(pair))
                    .zip(o1.chunks_exact_mut(pair))
                    .zip(o2.chunks_exact_mut(pair))
                    .zip(o3.chunks_exact_mut(pair))
                    .zip(o4.chunks_exact_mut(pair))
                    .zip(o5.chunks_exact_mut(pair))
                    .zip(o6.chunks_exact_mut(pair))
                    .zip(o7.chunks_exact_mut(pair))
                    .zip(w_slice.chunks_exact(w_step))
                {
                    r8_tw_bfly_256_streaming::<S, F, V>(
                        simd,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        c6,
                        c7,
                        wb,
                        #[inline(always)]
                        |m, yr, yi| {
                            let dst = match m {
                                0 => &mut *d0,
                                1 => &mut *d1,
                                2 => &mut *d2,
                                3 => &mut *d3,
                                4 => &mut *d4,
                                5 => &mut *d5,
                                6 => &mut *d6,
                                _ => &mut *d7,
                            };
                            store_pair_256::<S, F, V>((yr, yi), dst);
                        },
                    );
                }
            }
        },
    )
}

#[inline(always)]
pub(crate) fn radix4_stage_256_inner<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    q_stride: usize,
) {
    let lanes = V::LANES;
    let half_n = n >> 1;
    let double_width = width << 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;
    // Input/output quarters are `q_stride` apart; input quarter `k` block `blk`
    // (`double_width` scalars) feeds row `k` of output block `blk` (`4 * double_width`).
    let (Some(ins), Some([o0, o1, o2, o3]), Some(w_slice)) = (
        strided_parts::<4, _>(in_aosoa, q_stride, half_n),
        strided_parts_mut::<4, _>(out_aosoa, q_stride, half_n),
        w.get(..(width / lanes) * w_step),
    ) else {
        return;
    };
    let [x0, x1, x2, x3] = ins.map(|x| x.chunks_exact(double_width.max(1)));
    let ob = (width << 3).max(1);
    let outs = o0.chunks_exact_mut(ob).chain(o1.chunks_exact_mut(ob));
    let outs = outs
        .chain(o2.chunks_exact_mut(ob))
        .chain(o3.chunks_exact_mut(ob));
    for ((((b0, b1), b2), b3), out_blk) in x0.zip(x1).zip(x2).zip(x3).zip(outs) {
        let Some(rows) = parts_mut::<4, _>(out_blk, double_width) else {
            return;
        };
        let [d0, d1, d2, d3] = rows.map(|r| r.chunks_exact_mut(pair));
        let ins = b0.chunks_exact(pair).zip(b1.chunks_exact(pair));
        let ins = ins.zip(b2.chunks_exact(pair)).zip(b3.chunks_exact(pair));
        for (((((c0, c1), c2), c3), wb), (((e0, e1), e2), e3)) in ins
            .zip(w_slice.chunks_exact(w_step))
            .zip(d0.zip(d1).zip(d2).zip(d3))
        {
            let (w1_r, rest) = wb.split_at(lanes);
            let (w1_i, rest) = rest.split_at(lanes);
            let (w2_r, rest) = rest.split_at(lanes);
            let (w2_i, rest) = rest.split_at(lanes);
            let (w3_r, w3_i) = rest.split_at(lanes);

            let (r0_s, i0_s) = c0.split_at(lanes);
            let r0 = V::load_slice(simd, r0_s);
            let i0_v = V::load_slice(simd, i0_s);
            let (t1_r, t1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
            let (t2_r, t2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
            let (t3_r, t3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);

            let s0_r = r0 + t2_r;
            let s0_i = i0_v + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0_v - t2_i;
            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

            store_pair_256::<S, F, V>((s0_r + s2_r, s0_i + s2_i), e0);
            store_pair_256::<S, F, V>((s1_r + s3_i, s1_i - s3_r), e1);
            store_pair_256::<S, F, V>((s0_r - s2_r, s0_i - s2_i), e2);
            store_pair_256::<S, F, V>((s1_r - s3_i, s1_i + s3_r), e3);
        }
    }
}

#[inline(never)]
pub(crate) fn radix4_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix4_stage_256_inner::<S, F, V>(simd, in_aosoa, out_aosoa, n, width, w, q_stride),
    )
}

/// Execute a 256-bit Stockham DIT CFFT (`order >= 6`) on AVX2 / AVX-512.
#[inline(never)]
pub(crate) fn execute_stockham_cfft_256<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let n = 1usize << state.micro_order;
    let two_stride = 2 * state.micro_stride;
    let (buf0, buf1) = split_colored_cfft_workspace(
        &mut state.workspace,
        two_stride,
        complex_in_addr(input),
        complex_out_addr(output),
    );
    let stages = &state.micro_stages;
    let w = &state.micro_w;
    let w_strides = &state.micro_w_strides;
    let half_n = n >> 1;
    let all_r4_after_first = stages[1..]
        .iter()
        .all(|s| matches!(s, StageType::Radix4 | StageType::Radix4LastPass));
    let q_pad =
        if state.use_stockham_quad_pad && all_r4_after_first && half_n * F::BYTE_SIZE >= 4096 {
            64 / F::BYTE_SIZE
        } else {
            0
        };
    let q_stride = half_n + q_pad;

    let mut width = match stages[0] {
        StageType::Radix4FirstPass if V::LANES == 4 => {
            radix4_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n, q_stride);
            4usize
        }
        _ => {
            radix8_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n, q_stride);
            8usize
        }
    };
    let mut w_off = 0usize;
    let mut in_is_buf0 = false;

    for (stage, &stride) in stages[1..stages.len() - 1].iter().zip(&w_strides[1..]) {
        match *stage {
            StageType::Radix8 => {
                if in_is_buf0 {
                    radix8_stage_256::<S, F, V>(simd, buf0, buf1, n, width, tail(w, w_off));
                } else {
                    radix8_stage_256::<S, F, V>(simd, buf1, buf0, n, width, tail(w, w_off));
                }
                width <<= 3;
            }
            _ => {
                if in_is_buf0 {
                    radix4_stage_256::<S, F, V>(
                        simd,
                        buf0,
                        buf1,
                        n,
                        width,
                        tail(w, w_off),
                        q_stride,
                    );
                } else {
                    radix4_stage_256::<S, F, V>(
                        simd,
                        buf1,
                        buf0,
                        n,
                        width,
                        tail(w, w_off),
                        q_stride,
                    );
                }
                width <<= 2;
            }
        }
        w_off += stride;
        in_is_buf0 = !in_is_buf0;
    }

    let last = *stages.last().unwrap();
    match last {
        StageType::Radix8LastPass => {
            if in_is_buf0 {
                radix8_last_256::<IS_FORWARD, S, F, V>(simd, buf0, output, n, tail(w, w_off));
            } else {
                radix8_last_256::<IS_FORWARD, S, F, V>(simd, buf1, output, n, tail(w, w_off));
            }
        }
        _ => {
            if in_is_buf0 {
                radix4_last_256::<IS_FORWARD, S, F, V>(
                    simd,
                    buf0,
                    output,
                    n,
                    tail(w, w_off),
                    q_stride,
                );
            } else {
                radix4_last_256::<IS_FORWARD, S, F, V>(
                    simd,
                    buf1,
                    output,
                    n,
                    tail(w, w_off),
                    q_stride,
                );
            }
        }
    }
}
