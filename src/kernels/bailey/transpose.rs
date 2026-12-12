// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

use super::vertical::{load_pair, store_pair};

/// Apply Bailey twiddles `W_N^(k1 * (n2 + l))`, micro-transpose `W x W` tiles,
/// and scatter into `bailey_buf`.
#[inline(never)]
pub(super) fn twiddle_transpose_scatter<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    col_out: &[F],
    tw_hi_blk: &[F],
    tw_lo_blk: &[F],
    tw_lo_bits: usize,
    bailey_buf: &mut [F],
    row_group_stride: usize,
    r_blks: usize,
    n2: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let lo_mask = (1usize << tw_lo_bits) - 1;
            let mut tr = [V::splat(simd, F::ZERO); 8];
            let mut ti = [V::splat(simd, F::ZERO); 8];

            if lanes > 8 {
                return;
            }
            for k1_blk in 0..r_blks {
                let k1_base = k1_blk * lanes;
                let k_hi = k1_base >> tw_lo_bits;
                let k_lo_base = k1_base & lo_mask;
                let Some(whi_s) = tw_hi_blk.get(k_hi * pair..(k_hi + 1) * pair) else {
                    break;
                };
                let (whi_r, whi_i) = load_pair::<S, F, V>(simd, whi_s);

                let tile_off = k1_base * pair;
                let Some(tile_src) = col_out.get(tile_off..tile_off + lanes * pair) else {
                    break;
                };
                let Some(tile_tw_lo) = tw_lo_blk.get(k_lo_base * pair..(k_lo_base + lanes) * pair)
                else {
                    break;
                };
                for (l, (c_pair, wlo_pair)) in tile_src
                    .chunks_exact(pair)
                    .zip(tile_tw_lo.chunks_exact(pair))
                    .enumerate()
                    .take(8)
                {
                    let (cr, ci) = load_pair::<S, F, V>(simd, c_pair);
                    let (wlo_r, wlo_i) = load_pair::<S, F, V>(simd, wlo_pair);
                    // W = W_hi * W_lo (single complex product, <= 1 ULP, zero recurrence drift)
                    let wr = whi_i.nmadd(wlo_i, whi_r * wlo_r);
                    let wi = whi_i.madd(wlo_r, whi_r * wlo_i);
                    tr[l] = ci.nmadd(wi, cr * wr);
                    ti[l] = ci.madd(wr, cr * wi);
                }
                V::transpose_square(simd, &mut tr[..lanes]);
                V::transpose_square(simd, &mut ti[..lanes]);

                let dst_base = k1_blk * row_group_stride + n2 * pair;
                let Some(dst_tile) = bailey_buf.get_mut(dst_base..dst_base + lanes * pair) else {
                    break;
                };
                for (l, dst) in dst_tile.chunks_exact_mut(pair).enumerate().take(8) {
                    store_pair::<S, F, V>((tr[l], ti[l]), dst);
                }
            }
        },
    )
}

#[inline(always)]
pub(super) fn load_complex_checked<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    idx: usize,
) -> Option<(V, V)> {
    let lanes = V::LANES;
    match input {
        ComplexIn::SoA(re, im) => {
            let r_s = re.get(idx..idx + lanes)?;
            let i_s = im.get(idx..idx + lanes)?;
            let a = V::load_slice(simd, r_s);
            let b = V::load_slice(simd, i_s);
            Some(if IS_FORWARD { (a, b) } else { (b, a) })
        }
        ComplexIn::AoS(s) => {
            let sl = s.get(idx..idx + lanes)?;
            Some(V::load_aos_slice::<IS_FORWARD>(simd, sl))
        }
        ComplexIn::Interleaved(s) => {
            let base = idx * 2;
            let sl = s.get(base..base + lanes * 2)?;
            Some(V::load_interleaved_slice::<IS_FORWARD>(simd, sl))
        }
    }
}

#[inline(always)]
pub(super) fn store_complex_checked<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    output: &mut ComplexOut<'_, F>,
    idx: usize,
    r: V,
    i: V,
) -> bool {
    let lanes = V::LANES;
    match output {
        ComplexOut::SoA(re, im) => {
            let (Some(r_s), Some(i_s)) =
                (re.get_mut(idx..idx + lanes), im.get_mut(idx..idx + lanes))
            else {
                return false;
            };
            if IS_FORWARD {
                r.store_slice_at(r_s);
                i.store_slice_at(i_s);
            } else {
                i.store_slice_at(r_s);
                r.store_slice_at(i_s);
            }
            true
        }
        ComplexOut::AoS(s) => {
            let Some(sl) = s.get_mut(idx..idx + lanes) else {
                return false;
            };
            r.store_aos_slice::<IS_FORWARD>(i, sl);
            true
        }
        ComplexOut::Interleaved(s) => {
            let base = idx * 2;
            let Some(sl) = s.get_mut(base..base + lanes * 2) else {
                return false;
            };
            r.store_interleaved_slice::<IS_FORWARD>(i, sl);
            true
        }
    }
}
