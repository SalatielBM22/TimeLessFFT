// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use crate::kernels::codelets::radix8_butterfly_fwd_symbolic;
use crate::kernels::layout::FixedIn;

use super::*;

#[inline(always)]
pub(super) fn bfly4_fwd<S: Simd, F: Float, V: SimdVec<S, F>>(
    x0: (V, V),
    x1: (V, V),
    x2: (V, V),
    x3: (V, V),
) -> [(V, V); 4] {
    let a0_r = x0.0 + x2.0;
    let a0_i = x0.1 + x2.1;
    let a1_r = x0.0 - x2.0;
    let a1_i = x0.1 - x2.1;
    let a2_r = x1.0 + x3.0;
    let a2_i = x1.1 + x3.1;
    let a3_r = x1.0 - x3.0;
    let a3_i = x1.1 - x3.1;
    [
        (a0_r + a2_r, a0_i + a2_i),
        (a1_r + a3_i, a1_i - a3_r),
        (a0_r - a2_r, a0_i - a2_i),
        (a1_r - a3_i, a1_i + a3_r),
    ]
}

#[inline(always)]
pub(super) fn cmul_w16<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    x: (V, V),
    exp: usize,
) -> (V, V) {
    const C1: f64 = 0.9238795325112867561281831893967882868224; // cos(pi/8)
    const S1: f64 = 0.3826834323650897717284599840303988667613; // sin(pi/8)
    const SQRT_HALF: f64 = core::f64::consts::FRAC_1_SQRT_2;
    let (wr, wi) = match exp & 15 {
        0 => return x,
        4 => return (x.1, -x.0),
        8 => return (-x.0, -x.1),
        12 => return (-x.1, x.0),
        1 => (C1, -S1),
        2 => (SQRT_HALF, -SQRT_HALF),
        3 => (S1, -C1),
        5 => (-S1, -C1),
        6 => (-SQRT_HALF, -SQRT_HALF),
        7 => (-C1, -S1),
        9 => (-C1, S1),
        10 => (-SQRT_HALF, SQRT_HALF),
        11 => (-S1, C1),
        13 => (S1, C1),
        14 => (SQRT_HALF, SQRT_HALF),
        _ => (C1, S1),
    };
    let c = V::splat(simd, F::from_f64(wr));
    let s = V::splat(simd, F::from_f64(wi));
    // (xr + i xi) * (c + i s) = (xr*c - xi*s) + i*(xr*s + xi*c)
    (x.1.nmadd(s, x.0 * c), x.0.madd(s, x.1 * c))
}

#[inline(always)]
fn store_soa_r8_o7<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    re: &mut [F; 128],
    im: &mut [F; 128],
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    for (k, &(zr, zi)) in z.iter().enumerate() {
        let base = k * 16 + OFFSET;
        if IS_FORWARD {
            zr.store_slice_at(&mut re[base..base + lanes]);
            zi.store_slice_at(&mut im[base..base + lanes]);
        } else {
            zi.store_slice_at(&mut re[base..base + lanes]);
            zr.store_slice_at(&mut im[base..base + lanes]);
        }
    }
}

#[inline(always)]
pub(super) fn store_aos_r8_o7<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    T: crate::simd::ComplexSlot<F>,
>(
    s: &mut [T; 128],
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    for (k, &(zr, zi)) in z.iter().enumerate() {
        let base = k * 16 + OFFSET;
        T::store_vec::<IS_FORWARD, S, V>(zr, zi, &mut s[base..base + lanes]);
    }
}

#[inline(always)]
fn store_any_r8_o7<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    output: &mut ComplexOut<'_, F>,
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    match output {
        ComplexOut::SoA(re, im) => {
            let re: &mut [F; 128] = (&mut re[..128]).try_into().unwrap();
            let im: &mut [F; 128] = (&mut im[..128]).try_into().unwrap();
            store_soa_r8_o7::<IS_FORWARD, OFFSET, S, F, V>(re, im, z);
        }
        ComplexOut::AoS(s) => {
            let s: &mut [crate::Complex<F>; 128] = (&mut s[..128]).try_into().unwrap();
            store_aos_r8_o7::<IS_FORWARD, OFFSET, S, F, V, _>(s, z);
        }
        ComplexOut::Interleaved(s) => {
            let s = &mut s[..256];
            let two_l = lanes * 2;
            for (k, &(zr, zi)) in z.iter().enumerate() {
                let base = (k * 16 + OFFSET) * 2;
                zr.store_interleaved_slice::<IS_FORWARD>(zi, &mut s[base..base + two_l]);
            }
        }
    }
}

/// Zero-spill 4x4 Radix-4 decomposition of the 16-point first pass for `order = 7` (`N = 128`,
/// `V::LANES == 8`), holding at most 8-10 YMM registers live instead of 32 YMM.
/// Sub-pass boundary on the 128-bit NEON route (#37): stops LLVM forwarding the `mid` round trip
/// through registers (LLVM 23: 32 live vectors, 1184 B frame). Emits no instruction; x86 unchanged.
#[inline(always)]
pub(super) fn neon_subpass_fence() {
    #[cfg(target_arch = "aarch64")]
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline(always)]
fn order7_lane8_pass1_r4x4<S: Simd, F: Float, V: SimdVec<S, F>, L: Fn(usize) -> (V, V)>(
    simd: S,
    load_row: L,
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
) {
    // Sub-pass 1a: 4 independent radix-4 butterflies across r = r0 + 4*r1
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
    // Sub-pass 1b: W_16^{k0*r0} twiddle + 4 radix-4 butterflies -> store Y[k] in tmp
    for k0 in 0..4 {
        let ld_mid = |r0: usize| {
            let off = (k0 * 4 + r0) * 8;
            (
                V::load_slice(simd, &mid_r[off..off + 8]),
                V::load_slice(simd, &mid_i[off..off + 8]),
            )
        };
        let x0 = ld_mid(0);
        let x1 = cmul_w16::<S, F, V>(simd, ld_mid(1), k0);
        let x2 = cmul_w16::<S, F, V>(simd, ld_mid(2), 2 * k0);
        let x3 = cmul_w16::<S, F, V>(simd, ld_mid(3), 3 * k0);
        let y = bfly4_fwd::<S, F, V>(x0, x1, x2, x3);
        for (k1, &(yr, yi)) in y.iter().enumerate() {
            let off = (k1 * 4 + k0) * 8;
            yr.store_slice_at(&mut tmp_r[off..off + 8]);
            yi.store_slice_at(&mut tmp_i[off..off + 8]);
        }
    }
    // Transpose 8x8 real lo, real hi, imag lo, imag hi (only 8 YMM live per transpose!)
    let mut r_lo = [
        V::load_slice(simd, &tmp_r[0..8]),
        V::load_slice(simd, &tmp_r[8..16]),
        V::load_slice(simd, &tmp_r[16..24]),
        V::load_slice(simd, &tmp_r[24..32]),
        V::load_slice(simd, &tmp_r[32..40]),
        V::load_slice(simd, &tmp_r[40..48]),
        V::load_slice(simd, &tmp_r[48..56]),
        V::load_slice(simd, &tmp_r[56..64]),
    ];
    V::transpose_square(simd, &mut r_lo);
    for j in 0..8 {
        r_lo[j].store_slice_at(&mut mid_r[j * 16..j * 16 + 8]);
    }
    let mut r_hi = [
        V::load_slice(simd, &tmp_r[64..72]),
        V::load_slice(simd, &tmp_r[72..80]),
        V::load_slice(simd, &tmp_r[80..88]),
        V::load_slice(simd, &tmp_r[88..96]),
        V::load_slice(simd, &tmp_r[96..104]),
        V::load_slice(simd, &tmp_r[104..112]),
        V::load_slice(simd, &tmp_r[112..120]),
        V::load_slice(simd, &tmp_r[120..128]),
    ];
    V::transpose_square(simd, &mut r_hi);
    for j in 0..8 {
        r_hi[j].store_slice_at(&mut mid_r[j * 16 + 8..j * 16 + 16]);
    }
    let mut i_lo = [
        V::load_slice(simd, &tmp_i[0..8]),
        V::load_slice(simd, &tmp_i[8..16]),
        V::load_slice(simd, &tmp_i[16..24]),
        V::load_slice(simd, &tmp_i[24..32]),
        V::load_slice(simd, &tmp_i[32..40]),
        V::load_slice(simd, &tmp_i[40..48]),
        V::load_slice(simd, &tmp_i[48..56]),
        V::load_slice(simd, &tmp_i[56..64]),
    ];
    V::transpose_square(simd, &mut i_lo);
    for j in 0..8 {
        i_lo[j].store_slice_at(&mut mid_i[j * 16..j * 16 + 8]);
    }
    let mut i_hi = [
        V::load_slice(simd, &tmp_i[64..72]),
        V::load_slice(simd, &tmp_i[72..80]),
        V::load_slice(simd, &tmp_i[80..88]),
        V::load_slice(simd, &tmp_i[88..96]),
        V::load_slice(simd, &tmp_i[96..104]),
        V::load_slice(simd, &tmp_i[104..112]),
        V::load_slice(simd, &tmp_i[112..120]),
        V::load_slice(simd, &tmp_i[120..128]),
    ];
    V::transpose_square(simd, &mut i_hi);
    for j in 0..8 {
        i_hi[j].store_slice_at(&mut mid_i[j * 16 + 8..j * 16 + 16]);
    }
}

/// Zero-spill 4x4 Radix-4 decomposition of the 16-point first pass for `order = 7` (`N = 128`,
/// `V::LANES == 4`, `f64x4`), holding at most 8-10 YMM registers live instead of 32 YMM.
#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(super) fn order7_lane4_pass1_r4x4<
    const J: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    L: Fn(usize) -> (V, V),
>(
    simd: S,
    load_row: L,
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            // Sub-pass 1a: store 16x4 complex intermediate in mid[0..64]
            for r0 in 0..4 {
                let t = bfly4_fwd::<S, F, V>(
                    load_row(r0),
                    load_row(r0 + 4),
                    load_row(r0 + 8),
                    load_row(r0 + 12),
                );
                for (k0, &(tr, ti)) in t.iter().enumerate() {
                    let off = (k0 * 4 + r0) * 4;
                    tr.store_slice_at(&mut mid_r[off..off + 4]);
                    ti.store_slice_at(&mut mid_i[off..off + 4]);
                }
            }
            neon_subpass_fence();
            // Sub-pass 1b: store Y[0..16] into mid[64..128]
            for k0 in 0..4 {
                let ld_mid = |r0: usize| {
                    let off = (k0 * 4 + r0) * 4;
                    (
                        V::load_slice(simd, &mid_r[off..off + 4]),
                        V::load_slice(simd, &mid_i[off..off + 4]),
                    )
                };
                let x0 = ld_mid(0);
                let x1 = cmul_w16::<S, F, V>(simd, ld_mid(1), k0);
                let x2 = cmul_w16::<S, F, V>(simd, ld_mid(2), 2 * k0);
                let x3 = cmul_w16::<S, F, V>(simd, ld_mid(3), 3 * k0);
                let y = bfly4_fwd::<S, F, V>(x0, x1, x2, x3);
                for (k1, &(yr, yi)) in y.iter().enumerate() {
                    let off = 64 + (k1 * 4 + k0) * 4;
                    yr.store_slice_at(&mut mid_r[off..off + 4]);
                    yi.store_slice_at(&mut mid_i[off..off + 4]);
                }
            }
            neon_subpass_fence();
            // 4x4 transpose each block b in 0..4 from mid[64..] -> tmp
            for b in 0..4 {
                let p = b * 4;
                let moff = 64 + p * 4;
                let (r0, r1, r2, r3) = V::transpose_4x4(
                    simd,
                    V::load_slice(simd, &mid_r[moff..moff + 4]),
                    V::load_slice(simd, &mid_r[moff + 4..moff + 8]),
                    V::load_slice(simd, &mid_r[moff + 8..moff + 12]),
                    V::load_slice(simd, &mid_r[moff + 12..moff + 16]),
                );
                let (i0, i1, i2, i3) = V::transpose_4x4(
                    simd,
                    V::load_slice(simd, &mid_i[moff..moff + 4]),
                    V::load_slice(simd, &mid_i[moff + 4..moff + 8]),
                    V::load_slice(simd, &mid_i[moff + 8..moff + 12]),
                    V::load_slice(simd, &mid_i[moff + 12..moff + 16]),
                );
                let base = J * 16 + p;
                r0.store_slice_at(&mut tmp_r[base..base + 4]);
                r1.store_slice_at(&mut tmp_r[base + 16..base + 20]);
                r2.store_slice_at(&mut tmp_r[base + 32..base + 36]);
                r3.store_slice_at(&mut tmp_r[base + 48..base + 52]);

                i0.store_slice_at(&mut tmp_i[base..base + 4]);
                i1.store_slice_at(&mut tmp_i[base + 16..base + 20]);
                i2.store_slice_at(&mut tmp_i[base + 32..base + 36]);
                i3.store_slice_at(&mut tmp_i[base + 48..base + 52]);
            }
        },
    )
}

#[inline(always)]
fn order7_lane8_pass2_compute<
    const P: usize,
    const W_OFF: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    tmp_r: &[F; 128],
    tmp_i: &[F; 128],
    w: &[F; 224],
) -> [(V, V); 8] {
    let yr = [
        V::load_slice(simd, &tmp_r[P..P + 8]),
        V::load_slice(simd, &tmp_r[16 + P..24 + P]),
        V::load_slice(simd, &tmp_r[32 + P..40 + P]),
        V::load_slice(simd, &tmp_r[48 + P..56 + P]),
        V::load_slice(simd, &tmp_r[64 + P..72 + P]),
        V::load_slice(simd, &tmp_r[80 + P..88 + P]),
        V::load_slice(simd, &tmp_r[96 + P..104 + P]),
        V::load_slice(simd, &tmp_r[112 + P..120 + P]),
    ];
    let yi = [
        V::load_slice(simd, &tmp_i[P..P + 8]),
        V::load_slice(simd, &tmp_i[16 + P..24 + P]),
        V::load_slice(simd, &tmp_i[32 + P..40 + P]),
        V::load_slice(simd, &tmp_i[48 + P..56 + P]),
        V::load_slice(simd, &tmp_i[64 + P..72 + P]),
        V::load_slice(simd, &tmp_i[80 + P..88 + P]),
        V::load_slice(simd, &tmp_i[96 + P..104 + P]),
        V::load_slice(simd, &tmp_i[112 + P..120 + P]),
    ];
    let t = twiddle_mul_r8::<S, F, V>(simd, yr, yi, &w[W_OFF..W_OFF + 112]);
    radix8_butterfly_fwd_symbolic::<S, F, V>(simd, t)
}

#[inline(always)]
pub(super) fn order7_lane4_pass2_compute<
    const P: usize,
    const W_OFF: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    tmp_r: &[F; 128],
    tmp_i: &[F; 128],
    w: &[F; 224],
) -> [(V, V); 8] {
    let yr = [
        V::load_slice(simd, &tmp_r[P..P + 4]),
        V::load_slice(simd, &tmp_r[16 + P..20 + P]),
        V::load_slice(simd, &tmp_r[32 + P..36 + P]),
        V::load_slice(simd, &tmp_r[48 + P..52 + P]),
        V::load_slice(simd, &tmp_r[64 + P..68 + P]),
        V::load_slice(simd, &tmp_r[80 + P..84 + P]),
        V::load_slice(simd, &tmp_r[96 + P..100 + P]),
        V::load_slice(simd, &tmp_r[112 + P..116 + P]),
    ];
    let yi = [
        V::load_slice(simd, &tmp_i[P..P + 4]),
        V::load_slice(simd, &tmp_i[16 + P..20 + P]),
        V::load_slice(simd, &tmp_i[32 + P..36 + P]),
        V::load_slice(simd, &tmp_i[48 + P..52 + P]),
        V::load_slice(simd, &tmp_i[64 + P..68 + P]),
        V::load_slice(simd, &tmp_i[80 + P..84 + P]),
        V::load_slice(simd, &tmp_i[96 + P..100 + P]),
        V::load_slice(simd, &tmp_i[112 + P..116 + P]),
    ];
    let t = twiddle_mul_r8::<S, F, V>(simd, yr, yi, &w[W_OFF..W_OFF + 56]);
    radix8_butterfly_fwd_symbolic::<S, F, V>(simd, t)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_cfft_order_7_256_lane8_soa<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    re_in: &[F; 128],
    im_in: &[F; 128],
    re_out: &mut [F; 128],
    im_out: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane8_pass1_r4x4::<S, F, V, _>(
                simd,
                |r| {
                    let a = V::load_slice(simd, &re_in[r * 8..r * 8 + 8]);
                    let b = V::load_slice(simd, &im_in[r * 8..r * 8 + 8]);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                },
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane8_pass2_compute::<0, 0, S, F, V>(simd, mid_r, mid_i, w);
            store_soa_r8_o7::<IS_FORWARD, 0, S, F, V>(re_out, im_out, z0);
            let z1 = order7_lane8_pass2_compute::<8, 112, S, F, V>(simd, mid_r, mid_i, w);
            store_soa_r8_o7::<IS_FORWARD, 8, S, F, V>(re_out, im_out, z1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_cfft_order_7_256_lane8_aos<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    input: &[impl ComplexSlot<F>; 128],
    output: &mut [impl ComplexSlot<F>; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane8_pass1_r4x4::<S, F, V, _>(
                simd,
                |r| V::load_slots_dir::<IS_FORWARD, _>(simd, &input[r * 8..r * 8 + 8]),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane8_pass2_compute::<0, 0, S, F, V>(simd, mid_r, mid_i, w);
            store_aos_r8_o7::<IS_FORWARD, 0, S, F, V, _>(output, z0);
            let z1 = order7_lane8_pass2_compute::<8, 112, S, F, V>(simd, mid_r, mid_i, w);
            store_aos_r8_o7::<IS_FORWARD, 8, S, F, V, _>(output, z1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_cfft_order_7_256_lane8_generic<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    fin: FixedIn<'_, F, 128>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane8_pass1_r4x4::<S, F, V, _>(
                simd,
                |r| fin.load::<IS_FORWARD, S, V>(simd, r * 8),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane8_pass2_compute::<0, 0, S, F, V>(simd, mid_r, mid_i, w);
            store_any_r8_o7::<IS_FORWARD, 0, S, F, V>(output, z0);
            let z1 = order7_lane8_pass2_compute::<8, 112, S, F, V>(simd, mid_r, mid_i, w);
            store_any_r8_o7::<IS_FORWARD, 8, S, F, V>(output, z1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_cfft_order_7_256_lane4_soa<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    re_in: &[F; 128],
    im_in: &[F; 128],
    re_out: &mut [F; 128],
    im_out: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane4_pass1_r4x4::<0, S, F, V, _>(
                simd,
                |r| {
                    let a = V::load_slice(simd, &re_in[r * 8..r * 8 + 4]);
                    let b = V::load_slice(simd, &im_in[r * 8..r * 8 + 4]);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                },
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            order7_lane4_pass1_r4x4::<4, S, F, V, _>(
                simd,
                |r| {
                    let a = V::load_slice(simd, &re_in[r * 8 + 4..r * 8 + 8]);
                    let b = V::load_slice(simd, &im_in[r * 8 + 4..r * 8 + 8]);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                },
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane4_pass2_compute::<0, 0, S, F, V>(simd, tmp_r, tmp_i, w);
            store_soa_r8_o7::<IS_FORWARD, 0, S, F, V>(re_out, im_out, z0);
            let z1 = order7_lane4_pass2_compute::<4, 56, S, F, V>(simd, tmp_r, tmp_i, w);
            store_soa_r8_o7::<IS_FORWARD, 4, S, F, V>(re_out, im_out, z1);
            let z2 = order7_lane4_pass2_compute::<8, 112, S, F, V>(simd, tmp_r, tmp_i, w);
            store_soa_r8_o7::<IS_FORWARD, 8, S, F, V>(re_out, im_out, z2);
            let z3 = order7_lane4_pass2_compute::<12, 168, S, F, V>(simd, tmp_r, tmp_i, w);
            store_soa_r8_o7::<IS_FORWARD, 12, S, F, V>(re_out, im_out, z3);
        },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_cfft_order_7_256_lane4_aos<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    input: &[impl ComplexSlot<F>; 128],
    output: &mut [impl ComplexSlot<F>; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane4_pass1_r4x4::<0, S, F, V, _>(
                simd,
                |r| V::load_slots_dir::<IS_FORWARD, _>(simd, &input[r * 8..r * 8 + 4]),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            order7_lane4_pass1_r4x4::<4, S, F, V, _>(
                simd,
                |r| V::load_slots_dir::<IS_FORWARD, _>(simd, &input[r * 8 + 4..r * 8 + 8]),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane4_pass2_compute::<0, 0, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 0, S, F, V, _>(output, z0);
            let z1 = order7_lane4_pass2_compute::<4, 56, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 4, S, F, V, _>(output, z1);
            let z2 = order7_lane4_pass2_compute::<8, 112, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 8, S, F, V, _>(output, z2);
            let z3 = order7_lane4_pass2_compute::<12, 168, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 12, S, F, V, _>(output, z3);
        },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_cfft_order_7_256_lane4_generic<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    fin: FixedIn<'_, F, 128>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane4_pass1_r4x4::<0, S, F, V, _>(
                simd,
                |r| fin.load::<IS_FORWARD, S, V>(simd, r * 8),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            order7_lane4_pass1_r4x4::<4, S, F, V, _>(
                simd,
                |r| fin.load::<IS_FORWARD, S, V>(simd, r * 8 + 4),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane4_pass2_compute::<0, 0, S, F, V>(simd, tmp_r, tmp_i, w);
            store_any_r8_o7::<IS_FORWARD, 0, S, F, V>(output, z0);
            let z1 = order7_lane4_pass2_compute::<4, 56, S, F, V>(simd, tmp_r, tmp_i, w);
            store_any_r8_o7::<IS_FORWARD, 4, S, F, V>(output, z1);
            let z2 = order7_lane4_pass2_compute::<8, 112, S, F, V>(simd, tmp_r, tmp_i, w);
            store_any_r8_o7::<IS_FORWARD, 8, S, F, V>(output, z2);
            let z3 = order7_lane4_pass2_compute::<12, 168, S, F, V>(simd, tmp_r, tmp_i, w);
            store_any_r8_o7::<IS_FORWARD, 12, S, F, V>(output, z3);
        },
    )
}

pub(super) type O7Scratch<'a, F> = (
    &'a [F; 224],
    &'a mut [F; 128],
    &'a mut [F; 128],
    &'a mut [F; 128],
    &'a mut [F; 128],
);

/// Twiddles (`R16First + R8Last` table) and the four 128-float workspace planes.
#[inline(always)]
pub(super) fn o7_scratch<F: Float>(state: &mut CfftState<F>) -> O7Scratch<'_, F> {
    let w: &[F; 224] = (&state.micro_w[..224]).try_into().unwrap();
    let (ws0, rest) = state.workspace.split_at_mut(128);
    let (ws1, rest) = rest.split_at_mut(128);
    let (ws2, ws3) = rest.split_at_mut(128);
    (
        w,
        ws2.try_into().unwrap(),
        (&mut ws3[..128]).try_into().unwrap(),
        ws0.try_into().unwrap(),
        ws1.try_into().unwrap(),
    )
}

/// 2-pass `N = 128` (`16x8`) L1-resident CFFT codelet for 256-bit `f32x8` (`V::LANES == 8`)
/// and `f64x4` (`V::LANES == 4`). Uses `state.workspace` as the intermediate buffer
/// (zero stack buffer allocation, cutting 1 full memory pass vs. 3-pass `8x4x4`) with a
/// zero-spill 4x4 Radix-4 decomposition of the 16-point pass.
#[inline(always)]
pub(crate) fn execute_cfft_order_7_256<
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
    let (w, mid_r, mid_i, tmp_r, tmp_i) = o7_scratch(state);

    if V::LANES == 8 {
        match (input, output) {
            (ComplexIn::SoA(ri, ii), ComplexOut::SoA(ro, io)) => {
                let ri: &[F; 128] = (&ri[..128]).try_into().unwrap();
                let ii: &[F; 128] = (&ii[..128]).try_into().unwrap();
                let ro: &mut [F; 128] = (&mut ro[..128]).try_into().unwrap();
                let io: &mut [F; 128] = (&mut io[..128]).try_into().unwrap();
                execute_cfft_order_7_256_lane8_soa::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, ri, ii, ro, io,
                );
            }
            (ComplexIn::AoS(inp), ComplexOut::AoS(out)) => {
                let inp: &[crate::Complex<F>; 128] = (&inp[..128]).try_into().unwrap();
                let out: &mut [crate::Complex<F>; 128] = (&mut out[..128]).try_into().unwrap();
                execute_cfft_order_7_256_lane8_aos::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
            (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) => {
                // Same kernel on `[F; 2]` bins: bit-identical to AoS (#42).
                let inp: &[[F; 2]; 128] = (&inp.as_chunks::<2>().0[..128]).try_into().unwrap();
                let out: &mut [[F; 2]; 128] =
                    (&mut out.as_chunks_mut::<2>().0[..128]).try_into().unwrap();
                execute_cfft_order_7_256_lane8_aos::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
            (inp, out) => {
                // Fixed 128-bin view (#63): the out-of-line pass-1 row loads are in range.
                let Some(inp) = FixedIn::new(inp) else { return };
                execute_cfft_order_7_256_lane8_generic::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
        }
    } else {
        match (input, output) {
            (ComplexIn::SoA(ri, ii), ComplexOut::SoA(ro, io)) => {
                let ri: &[F; 128] = (&ri[..128]).try_into().unwrap();
                let ii: &[F; 128] = (&ii[..128]).try_into().unwrap();
                let ro: &mut [F; 128] = (&mut ro[..128]).try_into().unwrap();
                let io: &mut [F; 128] = (&mut io[..128]).try_into().unwrap();
                execute_cfft_order_7_256_lane4_soa::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, ri, ii, ro, io,
                );
            }
            (ComplexIn::AoS(inp), ComplexOut::AoS(out)) => {
                let inp: &[crate::Complex<F>; 128] = (&inp[..128]).try_into().unwrap();
                let out: &mut [crate::Complex<F>; 128] = (&mut out[..128]).try_into().unwrap();
                execute_cfft_order_7_256_lane4_aos::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
            (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) => {
                // Same kernel on `[F; 2]` bins: bit-identical to AoS (#42).
                let inp: &[[F; 2]; 128] = (&inp.as_chunks::<2>().0[..128]).try_into().unwrap();
                let out: &mut [[F; 2]; 128] =
                    (&mut out.as_chunks_mut::<2>().0[..128]).try_into().unwrap();
                execute_cfft_order_7_256_lane4_aos::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
            (inp, out) => {
                let Some(inp) = FixedIn::new(inp) else { return };
                execute_cfft_order_7_256_lane4_generic::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
        }
    }
}
