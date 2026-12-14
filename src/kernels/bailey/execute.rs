// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

use super::state::BaileyState;
use super::transpose::{load_complex_checked, store_complex_checked, twiddle_transpose_scatter};
use super::vertical::{load_pair, run_vert_fft, run_vert_fft_from_slice, store_pair};

/// Execute Bailey's 4-Step Batched AoSoA CFFT (`N = R * C`, 2 full-array memory passes).
///
/// The orchestrator holds only loop counters and two pointers, and runs no SIMD code itself:
/// every block-group call starts from clean upper-YMM state, so x86 needs no in-loop
/// `vzeroupper`, and nothing besides the counters stays live across calls (#35 H-B1).
#[inline(never)]
pub(crate) fn execute_bailey_cfft<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    state: &mut BaileyState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    // 128-bit vectors pair two column blocks so each gathered row fills a 64 B line.
    let pair_blocks = (V::LANES * 2 * F::BYTE_SIZE) < 64;
    if pair_blocks || state.batch_256 == 2 {
        bailey_passes::<IS_FORWARD, 2, S, F, V>(simd, state, input, output);
    } else if state.batch_256 == 1 {
        bailey_passes::<IS_FORWARD, 1, S, F, V>(simd, state, input, output);
    } else {
        bailey_passes::<IS_FORWARD, 4, S, F, V>(simd, state, input, output);
    }
}

/// Pass 1 over all `C / W` column blocks and pass 2 over all `R / W` row blocks, `B` blocks per
/// call (`1` per call when the block count is not a multiple of `B`).
#[inline(always)]
fn bailey_passes<const IS_FORWARD: bool, const B: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    state: &mut BaileyState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let c_blks = (1usize << state.c_order) / V::LANES;
    let r_blks = (1usize << state.r_order) / V::LANES;
    if c_blks.is_multiple_of(B) {
        for blk in (0..c_blks).step_by(B) {
            pass1_group::<IS_FORWARD, B, S, F, V>(simd, state, input, blk);
        }
    } else {
        for blk in 0..c_blks {
            pass1_group::<IS_FORWARD, 1, S, F, V>(simd, state, input, blk);
        }
    }
    if r_blks.is_multiple_of(B) {
        for blk in (0..r_blks).step_by(B) {
            pass2_group::<IS_FORWARD, B, S, F, V>(simd, state, output, blk);
        }
    } else {
        for blk in 0..r_blks {
            pass2_group::<IS_FORWARD, 1, S, F, V>(simd, state, output, blk);
        }
    }
}

/// `(l1 column buffers [B * buf_len], ping-pong scratch [buf_len])`.
#[inline(always)]
fn split_l1<const B: usize, F: Float>(
    l1: &mut [F],
    buf_len: usize,
) -> Option<(&mut [F], &mut [F])> {
    let (cols, rest) = l1.split_at_mut_checked(B * buf_len)?;
    Some((cols, rest.get_mut(..buf_len)?))
}

/// Pass 1 for column blocks `blk0..blk0 + B`: one row sweep gathers all `B` blocks into L1
/// buffers, then per block a vertical `R`-point FFT and the twiddled `W x W` transpose scatter.
#[inline(never)]
fn pass1_group<const IS_FORWARD: bool, const B: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    state: &mut BaileyState<F>,
    input: &ComplexIn<'_, F>,
    blk0: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let r = 1usize << state.r_order;
            let c = 1usize << state.c_order;
            let r_len = r * pair;
            let r_blks = r / lanes;
            let tw_lo_bits = state.tw_lo_bits;
            let tw_hi_blk_len = (r >> tw_lo_bits) * pair;
            let tw_lo_blk_len = (1usize << tw_lo_bits) * pair;
            let row_group_stride = state.row_group_stride;
            let buf_len = r.max(c) * pair;
            let Some((cols, l1_b)) = split_l1::<B, F>(&mut state.l1_scratch, buf_len) else {
                return;
            };

            // Layout match hoisted out of the row loop (one specialized loop per layout).
            let g = (r, c, blk0, buf_len);
            match *input {
                ComplexIn::AoS(x) => {
                    gather::<IS_FORWARD, B, S, F, V>(simd, &ComplexIn::AoS(x), cols, g)
                }
                ComplexIn::SoA(x, y) => {
                    gather::<IS_FORWARD, B, S, F, V>(simd, &ComplexIn::SoA(x, y), cols, g)
                }
                ComplexIn::Interleaved(x) => {
                    gather::<IS_FORWARD, B, S, F, V>(simd, &ComplexIn::Interleaved(x), cols, g)
                }
            }

            for (bi, col_buf) in cols.chunks_exact_mut(buf_len).enumerate() {
                let blk = blk0 + bi;
                let in_a = run_vert_fft::<S, F, V>(
                    simd,
                    &state.r_stages,
                    &state.r_w,
                    &state.r_w_strides,
                    col_buf,
                    l1_b,
                    r,
                );
                let col = if in_a { &col_buf[..] } else { &l1_b[..] };
                let (Some(col), Some(whi), Some(wlo)) = (
                    col.get(..r_len),
                    state
                        .bailey_w_hi
                        .get(blk * tw_hi_blk_len..(blk + 1) * tw_hi_blk_len),
                    state
                        .bailey_w_lo
                        .get(blk * tw_lo_blk_len..(blk + 1) * tw_lo_blk_len),
                ) else {
                    return;
                };
                twiddle_transpose_scatter::<S, F, V>(
                    simd,
                    col,
                    whi,
                    wlo,
                    tw_lo_bits,
                    &mut state.bailey_buf,
                    row_group_stride,
                    r_blks,
                    blk * lanes,
                );
            }
        },
    )
}

/// Pass 2 for row blocks `blk0..blk0 + B`: per block a horizontal `C`-point FFT from
/// `bailey_buf` into an L1 buffer, then one sweep stores all `B` blocks to the output.
#[inline(never)]
fn pass2_group<const IS_FORWARD: bool, const B: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    state: &mut BaileyState<F>,
    output: &mut ComplexOut<'_, F>,
    blk0: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let r = 1usize << state.r_order;
            let c = 1usize << state.c_order;
            let c_len = c * pair;
            let row_group_stride = state.row_group_stride;
            let buf_len = r.max(c) * pair;
            let Some((cols, l1_b)) = split_l1::<B, F>(&mut state.l1_scratch, buf_len) else {
                return;
            };

            for (bi, row_buf) in cols.chunks_exact_mut(buf_len).enumerate() {
                let src_off = (blk0 + bi) * row_group_stride;
                let Some(row) = state.bailey_buf.get(src_off..src_off + c_len) else {
                    return;
                };
                run_vert_fft_from_slice::<S, F, V>(
                    simd,
                    &state.c_stages,
                    &state.c_w,
                    &state.c_w_strides,
                    row,
                    row_buf,
                    l1_b,
                    c,
                );
            }

            let g = (r, c, blk0, buf_len);
            match output {
                ComplexOut::AoS(x) => {
                    scatter::<IS_FORWARD, B, S, F, V>(simd, &mut ComplexOut::AoS(x), cols, g)
                }
                ComplexOut::SoA(x, y) => {
                    scatter::<IS_FORWARD, B, S, F, V>(simd, &mut ComplexOut::SoA(x, y), cols, g)
                }
                ComplexOut::Interleaved(x) => scatter::<IS_FORWARD, B, S, F, V>(
                    simd,
                    &mut ComplexOut::Interleaved(x),
                    cols,
                    g,
                ),
            }
        },
    )
}

/// Pass-1 row sweep: row `n1` of column blocks `blk0..blk0 + B` into the `B` L1 buffers.
/// `g = (R, C, blk0, buf_len)`; `input` is a known variant, so its `match` folds away.
#[inline(always)]
fn gather<const IS_FORWARD: bool, const B: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    cols: &mut [F],
    (r, c, blk0, buf_len): (usize, usize, usize, usize),
) {
    let (lanes, pair) = (V::LANES, V::LANES << 1);
    for n1 in 0..r {
        let base = n1 * c + blk0 * lanes;
        for bi in 0..B {
            let off = bi * buf_len + n1 * pair;
            let (Some(v), Some(dst)) = (
                load_complex_checked::<IS_FORWARD, S, F, V>(simd, input, base + bi * lanes),
                cols.get_mut(off..off + pair),
            ) else {
                return;
            };
            store_pair::<S, F, V>(v, dst);
        }
    }
}

/// Pass-2 sweep: row `k2` of the `B` L1 buffers to output columns `blk0 * W..(blk0 + B) * W`.
/// Per-`B` `chunks_exact` zips (<= 4) keep the loop free of per-element bounds checks.
#[inline(always)]
fn scatter<const IS_FORWARD: bool, const B: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    output: &mut ComplexOut<'_, F>,
    cols: &[F],
    (r, c, blk0, buf_len): (usize, usize, usize, usize),
) {
    let (lanes, pair) = (V::LANES, V::LANES << 1);
    let col0 = blk0 * lanes;
    let buf = |bi: usize| cols.get(bi * buf_len..bi * buf_len + c * pair);
    match B {
        1 => {
            let Some(b0) = buf(0) else { return };
            for (k2, s0) in b0.chunks_exact(pair).enumerate() {
                if !put_pair::<IS_FORWARD, S, F, V>(simd, output, k2 * r + col0, s0) {
                    return;
                }
            }
        }
        2 => {
            let (Some(b0), Some(b1)) = (buf(0), buf(1)) else {
                return;
            };
            for (k2, (s0, s1)) in b0.chunks_exact(pair).zip(b1.chunks_exact(pair)).enumerate() {
                let base = k2 * r + col0;
                if !put_pair::<IS_FORWARD, S, F, V>(simd, output, base, s0)
                    || !put_pair::<IS_FORWARD, S, F, V>(simd, output, base + lanes, s1)
                {
                    return;
                }
            }
        }
        _ => {
            let (Some(b0), Some(b1), Some(b2), Some(b3)) = (buf(0), buf(1), buf(2), buf(3)) else {
                return;
            };
            for (k2, (((s0, s1), s2), s3)) in b0
                .chunks_exact(pair)
                .zip(b1.chunks_exact(pair))
                .zip(b2.chunks_exact(pair))
                .zip(b3.chunks_exact(pair))
                .enumerate()
            {
                let base = k2 * r + col0;
                if !put_pair::<IS_FORWARD, S, F, V>(simd, output, base, s0)
                    || !put_pair::<IS_FORWARD, S, F, V>(simd, output, base + lanes, s1)
                    || !put_pair::<IS_FORWARD, S, F, V>(simd, output, base + 2 * lanes, s2)
                    || !put_pair::<IS_FORWARD, S, F, V>(simd, output, base + 3 * lanes, s3)
                {
                    return;
                }
            }
        }
    }
}

/// One output row segment; a free `#[inline(always)]` fn because the `+sse4.2` build outlined
/// the equivalent closure (2 calls per scatter row).
#[inline(always)]
fn put_pair<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    output: &mut ComplexOut<'_, F>,
    idx: usize,
    src: &[F],
) -> bool {
    let (vr, vi) = load_pair::<S, F, V>(simd, src);
    store_complex_checked::<IS_FORWARD, S, F, V>(output, idx, vr, vi)
}
