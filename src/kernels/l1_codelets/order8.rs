// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::layout::FixedIn;
use crate::plan::CfftState;
use crate::simd::{ComplexSlot, SimdVec, SlotVec};
use crate::types::{ComplexIn, ComplexOut, Float};

use super::order7::{bfly4_fwd, cmul_w16};

#[inline(always)]
fn order8_ld_mid<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    mid_r: &[F; 128],
    mid_i: &[F; 128],
    k0: usize,
    r0: usize,
) -> (V, V) {
    let off = (k0 * 4 + r0) * 8;
    (
        V::load_slice(simd, &mid_r[off..off + 8]),
        V::load_slice(simd, &mid_i[off..off + 8]),
    )
}

#[inline(always)]
fn order8_load_tw<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    k1_block: usize,
    tmp_r: &[F; 256],
    tmp_i: &[F; 256],
    w: &[F; 480],
    n2: usize,
) -> (V, V) {
    let p0 = k1_block * 8;
    let off = n2 * 16 + p0;
    let r = V::load_slice(simd, &tmp_r[off..off + 8]);
    let i = V::load_slice(simd, &tmp_i[off..off + 8]);
    if n2 == 0 {
        (r, i)
    } else {
        let wo = (k1_block * 15 + (n2 - 1)) * 16;
        let wr = V::load_slice(simd, &w[wo..wo + 8]);
        let wi = V::load_slice(simd, &w[wo + 8..wo + 16]);
        (i.nmadd(wi, r * wr), i.madd(wr, r * wi))
    }
}

/// Zero-spill 4x4 Radix-4 Pass 1 for `order = 8` (`N = 256`, `V::LANES == 8`, `f32x8`),
/// computing 16-pt vertical FFT on 8 columns `c0..c0+8` and transposing into `tmp[n2 * 16 + k1]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn order8_lane8_pass1_block<S: Simd, F: Float, V: SimdVec<S, F>, L: Fn(usize) -> (V, V)>(
    simd: S,
    c0: usize,
    load_row: L,
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    scr_r: &mut [F; 128],
    scr_i: &mut [F; 128],
    tmp_r: &mut [F; 256],
    tmp_i: &mut [F; 256],
) {
    for r0 in 0..4 {
        let t = bfly4_fwd::<S, F, V>(
            load_row(r0),
            load_row(r0 + 4),
            load_row(r0 + 8),
            load_row(r0 + 12),
        );
        for (k0, &(tr, ti)) in t.iter().enumerate() {
            let off = (k0 * 4 + r0) * 8;
            tr.store_slice_at(&mut mid_r[off..off + 8]);
            ti.store_slice_at(&mut mid_i[off..off + 8]);
        }
    }
    for k0 in 0..4 {
        let x0 = order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 0);
        let x1 = cmul_w16::<S, F, V>(
            simd,
            order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 1),
            k0,
        );
        let x2 = cmul_w16::<S, F, V>(
            simd,
            order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 2),
            2 * k0,
        );
        let x3 = cmul_w16::<S, F, V>(
            simd,
            order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 3),
            3 * k0,
        );
        let y = bfly4_fwd::<S, F, V>(x0, x1, x2, x3);
        for (k1, &(yr, yi)) in y.iter().enumerate() {
            let off = (k1 * 4 + k0) * 8;
            yr.store_slice_at(&mut scr_r[off..off + 8]);
            yi.store_slice_at(&mut scr_i[off..off + 8]);
        }
    }
    let mut r_lo = [
        V::load_slice(simd, &scr_r[0..8]),
        V::load_slice(simd, &scr_r[8..16]),
        V::load_slice(simd, &scr_r[16..24]),
        V::load_slice(simd, &scr_r[24..32]),
        V::load_slice(simd, &scr_r[32..40]),
        V::load_slice(simd, &scr_r[40..48]),
        V::load_slice(simd, &scr_r[48..56]),
        V::load_slice(simd, &scr_r[56..64]),
    ];
    V::transpose_square(simd, &mut r_lo);
    for (j, v) in r_lo.iter().enumerate() {
        let off = (c0 + j) * 16;
        v.store_slice_at(&mut tmp_r[off..off + 8]);
    }
    let mut r_hi = [
        V::load_slice(simd, &scr_r[64..72]),
        V::load_slice(simd, &scr_r[72..80]),
        V::load_slice(simd, &scr_r[80..88]),
        V::load_slice(simd, &scr_r[88..96]),
        V::load_slice(simd, &scr_r[96..104]),
        V::load_slice(simd, &scr_r[104..112]),
        V::load_slice(simd, &scr_r[112..120]),
        V::load_slice(simd, &scr_r[120..128]),
    ];
    V::transpose_square(simd, &mut r_hi);
    for (j, v) in r_hi.iter().enumerate() {
        let off = (c0 + j) * 16 + 8;
        v.store_slice_at(&mut tmp_r[off..off + 8]);
    }
    let mut i_lo = [
        V::load_slice(simd, &scr_i[0..8]),
        V::load_slice(simd, &scr_i[8..16]),
        V::load_slice(simd, &scr_i[16..24]),
        V::load_slice(simd, &scr_i[24..32]),
        V::load_slice(simd, &scr_i[32..40]),
        V::load_slice(simd, &scr_i[40..48]),
        V::load_slice(simd, &scr_i[48..56]),
        V::load_slice(simd, &scr_i[56..64]),
    ];
    V::transpose_square(simd, &mut i_lo);
    for (j, v) in i_lo.iter().enumerate() {
        let off = (c0 + j) * 16;
        v.store_slice_at(&mut tmp_i[off..off + 8]);
    }
    let mut i_hi = [
        V::load_slice(simd, &scr_i[64..72]),
        V::load_slice(simd, &scr_i[72..80]),
        V::load_slice(simd, &scr_i[80..88]),
        V::load_slice(simd, &scr_i[88..96]),
        V::load_slice(simd, &scr_i[96..104]),
        V::load_slice(simd, &scr_i[104..112]),
        V::load_slice(simd, &scr_i[112..120]),
        V::load_slice(simd, &scr_i[120..128]),
    ];
    V::transpose_square(simd, &mut i_hi);
    for (j, v) in i_hi.iter().enumerate() {
        let off = (c0 + j) * 16 + 8;
        v.store_slice_at(&mut tmp_i[off..off + 8]);
    }
}

/// Zero-spill 4x4 Radix-4 Pass 2 for `order = 8` (`N = 256`, `V::LANES == 8`, `f32x8`),
/// applying JIT `W_256^(n2 * k1)` twiddles and streaming natural-order outputs directly to `store_row`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn order8_lane8_pass2_block<S: Simd, F: Float, V: SimdVec<S, F>, St: FnMut(usize, V, V)>(
    simd: S,
    k1_block: usize,
    tmp_r: &[F; 256],
    tmp_i: &[F; 256],
    w: &[F; 480],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    mut store_row: St,
) {
    for r0 in 0..4 {
        let t = bfly4_fwd::<S, F, V>(
            order8_load_tw::<S, F, V>(simd, k1_block, tmp_r, tmp_i, w, r0),
            order8_load_tw::<S, F, V>(simd, k1_block, tmp_r, tmp_i, w, r0 + 4),
            order8_load_tw::<S, F, V>(simd, k1_block, tmp_r, tmp_i, w, r0 + 8),
            order8_load_tw::<S, F, V>(simd, k1_block, tmp_r, tmp_i, w, r0 + 12),
        );
        for (k0, &(tr, ti)) in t.iter().enumerate() {
            let off = (k0 * 4 + r0) * 8;
            tr.store_slice_at(&mut mid_r[off..off + 8]);
            ti.store_slice_at(&mut mid_i[off..off + 8]);
        }
    }
    for k0 in 0..4 {
        let x0 = order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 0);
        let x1 = cmul_w16::<S, F, V>(
            simd,
            order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 1),
            k0,
        );
        let x2 = cmul_w16::<S, F, V>(
            simd,
            order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 2),
            2 * k0,
        );
        let x3 = cmul_w16::<S, F, V>(
            simd,
            order8_ld_mid::<S, F, V>(simd, mid_r, mid_i, k0, 3),
            3 * k0,
        );
        let y = bfly4_fwd::<S, F, V>(x0, x1, x2, x3);
        for (k1_out, &(yr, yi)) in y.iter().enumerate() {
            store_row(k1_out * 4 + k0, yr, yi);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_cfft_order_8_256_aos<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 480],
    tmp_r: &mut [F; 256],
    tmp_i: &mut [F; 256],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    scr_r: &mut [F; 128],
    scr_i: &mut [F; 128],
    inp: &[impl ComplexSlot<F>; 256],
    out: &mut [impl ComplexSlot<F>; 256],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            for col_block in 0..2usize {
                let c0 = col_block * 8;
                order8_lane8_pass1_block::<S, F, V, _>(
                    simd,
                    c0,
                    #[inline(always)]
                    |r| {
                        V::load_slots_dir::<IS_FORWARD, _>(simd, &inp[r * 16 + c0..r * 16 + c0 + 8])
                    },
                    mid_r,
                    mid_i,
                    scr_r,
                    scr_i,
                    tmp_r,
                    tmp_i,
                );
            }
            for k1_block in 0..2usize {
                let p0 = k1_block * 8;
                order8_lane8_pass2_block::<S, F, V, _>(
                    simd,
                    k1_block,
                    tmp_r,
                    tmp_i,
                    w,
                    mid_r,
                    mid_i,
                    |row, yr, yi| {
                        yr.store_slots_dir::<IS_FORWARD, _>(
                            yi,
                            &mut out[row * 16 + p0..row * 16 + p0 + 8],
                        );
                    },
                );
            }
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_cfft_order_8_256_soa<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 480],
    tmp_r: &mut [F; 256],
    tmp_i: &mut [F; 256],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    scr_r: &mut [F; 128],
    scr_i: &mut [F; 128],
    re_in: &[F; 256],
    im_in: &[F; 256],
    re_out: &mut [F; 256],
    im_out: &mut [F; 256],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            for col_block in 0..2usize {
                let c0 = col_block * 8;
                order8_lane8_pass1_block::<S, F, V, _>(
                    simd,
                    c0,
                    #[inline(always)]
                    |r| {
                        let a = V::load_slice(simd, &re_in[r * 16 + c0..r * 16 + c0 + 8]);
                        let b = V::load_slice(simd, &im_in[r * 16 + c0..r * 16 + c0 + 8]);
                        if IS_FORWARD { (a, b) } else { (b, a) }
                    },
                    mid_r,
                    mid_i,
                    scr_r,
                    scr_i,
                    tmp_r,
                    tmp_i,
                );
            }
            for k1_block in 0..2usize {
                let p0 = k1_block * 8;
                order8_lane8_pass2_block::<S, F, V, _>(
                    simd,
                    k1_block,
                    tmp_r,
                    tmp_i,
                    w,
                    mid_r,
                    mid_i,
                    |row, yr, yi| {
                        let (a, b) = if IS_FORWARD { (yr, yi) } else { (yi, yr) };
                        a.store_slice_at(&mut re_out[row * 16 + p0..row * 16 + p0 + 8]);
                        b.store_slice_at(&mut im_out[row * 16 + p0..row * 16 + p0 + 8]);
                    },
                );
            }
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_cfft_order_8_256_generic<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 480],
    tmp_r: &mut [F; 256],
    tmp_i: &mut [F; 256],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    scr_r: &mut [F; 128],
    scr_i: &mut [F; 128],
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            // Fixed 256-bin view (#63): the out-of-line pass-1 row loads are statically in range.
            let Some(fin) = FixedIn::<F, 256>::new(input) else {
                return;
            };
            for col_block in 0..2usize {
                let c0 = col_block * 8;
                order8_lane8_pass1_block::<S, F, V, _>(
                    simd,
                    c0,
                    #[inline(always)]
                    |r| fin.load::<IS_FORWARD, S, V>(simd, r * 16 + c0),
                    mid_r,
                    mid_i,
                    scr_r,
                    scr_i,
                    tmp_r,
                    tmp_i,
                );
            }
            for k1_block in 0..2usize {
                let p0 = k1_block * 8;
                order8_lane8_pass2_block::<S, F, V, _>(
                    simd,
                    k1_block,
                    tmp_r,
                    tmp_i,
                    w,
                    mid_r,
                    mid_i,
                    |row, yr, yi| {
                        let base = row * 16 + p0;
                        match output {
                            ComplexOut::AoS(s) => {
                                yr.store_slots_dir::<IS_FORWARD, _>(yi, &mut s[base..base + 8]);
                            }
                            ComplexOut::SoA(re, im) => {
                                let (a, b) = if IS_FORWARD { (yr, yi) } else { (yi, yr) };
                                a.store_slice_at(&mut re[base..base + 8]);
                                b.store_slice_at(&mut im[base..base + 8]);
                            }
                            ComplexOut::Interleaved(s) => {
                                yr.store_interleaved_slice::<IS_FORWARD>(
                                    yi,
                                    &mut s[base * 2..base * 2 + 16],
                                );
                            }
                        }
                    },
                );
            }
        },
    )
}

/// Zero-spill 2-pass 16x16 (`4x4` Radix-4 decomposed) L1 codelet for `order = 8` (`N = 256`, `f32x8`).
#[inline(never)]
pub(crate) fn execute_cfft_order_8_256<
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
    let w: &[F; 480] = (&state.micro_w[..480]).try_into().unwrap();
    let (tmp_r_s, rest) = state.workspace[..1024].split_at_mut(256);
    let (tmp_i_s, rest) = rest.split_at_mut(256);
    let (mid_r_s, rest) = rest.split_at_mut(128);
    let (mid_i_s, rest) = rest.split_at_mut(128);
    let (scr_r_s, scr_i_s) = rest.split_at_mut(128);
    let tmp_r: &mut [F; 256] = tmp_r_s.try_into().unwrap();
    let tmp_i: &mut [F; 256] = tmp_i_s.try_into().unwrap();
    let mid_r: &mut [F; 128] = mid_r_s.try_into().unwrap();
    let mid_i: &mut [F; 128] = mid_i_s.try_into().unwrap();
    let scr_r: &mut [F; 128] = scr_r_s.try_into().unwrap();
    let scr_i: &mut [F; 128] = scr_i_s.try_into().unwrap();

    match (input, output) {
        (ComplexIn::AoS(inp), ComplexOut::AoS(out)) => {
            let inp: &[crate::Complex<F>; 256] = (&inp[..256]).try_into().unwrap();
            let out: &mut [crate::Complex<F>; 256] = (&mut out[..256]).try_into().unwrap();
            execute_cfft_order_8_256_aos::<IS_FORWARD, S, F, V>(
                simd, w, tmp_r, tmp_i, mid_r, mid_i, scr_r, scr_i, inp, out,
            );
        }
        (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) => {
            // Same kernel on `[F; 2]` bins: bit-identical to AoS (#42).
            let inp: &[[F; 2]; 256] = (&inp.as_chunks::<2>().0[..256]).try_into().unwrap();
            let out: &mut [[F; 2]; 256] =
                (&mut out.as_chunks_mut::<2>().0[..256]).try_into().unwrap();
            execute_cfft_order_8_256_aos::<IS_FORWARD, S, F, V>(
                simd, w, tmp_r, tmp_i, mid_r, mid_i, scr_r, scr_i, inp, out,
            );
        }
        (ComplexIn::SoA(ri, ii), ComplexOut::SoA(ro, io)) => {
            let ri: &[F; 256] = (&ri[..256]).try_into().unwrap();
            let ii: &[F; 256] = (&ii[..256]).try_into().unwrap();
            let ro: &mut [F; 256] = (&mut ro[..256]).try_into().unwrap();
            let io: &mut [F; 256] = (&mut io[..256]).try_into().unwrap();
            execute_cfft_order_8_256_soa::<IS_FORWARD, S, F, V>(
                simd, w, tmp_r, tmp_i, mid_r, mid_i, scr_r, scr_i, ri, ii, ro, io,
            );
        }
        (inp, out) => {
            execute_cfft_order_8_256_generic::<IS_FORWARD, S, F, V>(
                simd, w, tmp_r, tmp_i, mid_r, mid_i, scr_r, scr_i, inp, out,
            );
        }
    }
}
