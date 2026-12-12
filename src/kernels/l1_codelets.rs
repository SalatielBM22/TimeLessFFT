// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Closed L1-resident CFFT codelets for `N = 64` (`8x8`) and compile-time
//! specialized L1-resident 256-bit engines for `N = 128, 256, 512`.
//!
//! Designed strictly within `#![no_std]` and `#![forbid(unsafe_code)]`, honoring
//! the 16-YMM register budget on x86-64 AVX2/Zen 1 and the 1024 B stack cap on
//! AArch64 NEON (zero `fneg`, zero inner-loop panics, zero allocations).

use fearless_simd::Simd;

use crate::kernels::codelets::radix8_butterfly_fwd_symbolic;
use crate::kernels::radix256::{
    radix4_first_256_inner, radix4_last_256_inner, radix4_stage_256_inner, radix8_first_256_inner,
    radix8_stage_256,
};
use crate::plan::CfftState;
use crate::simd::{FloatSimd, SimdVec};
use crate::types::{ComplexIn, ComplexOut, Float};

#[inline(always)]
fn twiddle_mul_r8<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    yr: [V; 8],
    yi: [V; 8],
    wb: &[F],
) -> [(V, V); 8] {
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

    #[inline(always)]
    fn cmul<S: Simd, F: Float, V: SimdVec<S, F>>(
        simd: S,
        r: V,
        i: V,
        wr_s: &[F],
        wi_s: &[F],
    ) -> (V, V) {
        let wr = V::load_slice(simd, wr_s);
        let wi = V::load_slice(simd, wi_s);
        (i.nmadd(wi, r * wr), i.madd(wr, r * wi))
    }

    [
        (yr[0], yi[0]),
        cmul(simd, yr[1], yi[1], w1_r, w1_i),
        cmul(simd, yr[2], yi[2], w2_r, w2_i),
        cmul(simd, yr[3], yi[3], w3_r, w3_i),
        cmul(simd, yr[4], yi[4], w4_r, w4_i),
        cmul(simd, yr[5], yi[5], w5_r, w5_i),
        cmul(simd, yr[6], yi[6], w6_r, w6_i),
        cmul(simd, yr[7], yi[7], w7_r, w7_i),
    ]
}

#[inline(always)]
pub(super) fn load_soa_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    re: &[F; 64],
    im: &[F; 64],
) -> [(V, V); 8] {
    let lanes = V::LANES;
    let ld = |k: usize| {
        let a = V::load_slice(simd, &re[k * 8 + OFFSET..k * 8 + OFFSET + lanes]);
        let b = V::load_slice(simd, &im[k * 8 + OFFSET..k * 8 + OFFSET + lanes]);
        if IS_FORWARD { (a, b) } else { (b, a) }
    };
    [ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6), ld(7)]
}

#[inline(always)]
pub(super) fn store_soa_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    re: &mut [F; 64],
    im: &mut [F; 64],
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    let mut st = |k: usize, r: V, i: V| {
        let (a, b) = if IS_FORWARD { (r, i) } else { (i, r) };
        a.store_slice_at(&mut re[k * 8 + OFFSET..k * 8 + OFFSET + lanes]);
        b.store_slice_at(&mut im[k * 8 + OFFSET..k * 8 + OFFSET + lanes]);
    };
    st(0, z[0].0, z[0].1);
    st(1, z[1].0, z[1].1);
    st(2, z[2].0, z[2].1);
    st(3, z[3].0, z[3].1);
    st(4, z[4].0, z[4].1);
    st(5, z[5].0, z[5].1);
    st(6, z[6].0, z[6].1);
    st(7, z[7].0, z[7].1);
}

#[inline(always)]
fn load_aos_r8<const IS_FORWARD: bool, const OFFSET: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    s: &[crate::Complex<F>; 64],
) -> [(V, V); 8] {
    let lanes = V::LANES;
    [
        V::load_aos_slice::<IS_FORWARD>(simd, &s[OFFSET..OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[8 + OFFSET..8 + OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[16 + OFFSET..16 + OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[24 + OFFSET..24 + OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[32 + OFFSET..32 + OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[40 + OFFSET..40 + OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[48 + OFFSET..48 + OFFSET + lanes]),
        V::load_aos_slice::<IS_FORWARD>(simd, &s[56 + OFFSET..56 + OFFSET + lanes]),
    ]
}

#[inline(always)]
fn store_aos_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    s: &mut [crate::Complex<F>; 64],
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    z[0].0
        .store_aos_slice::<IS_FORWARD>(z[0].1, &mut s[OFFSET..OFFSET + lanes]);
    z[1].0
        .store_aos_slice::<IS_FORWARD>(z[1].1, &mut s[8 + OFFSET..8 + OFFSET + lanes]);
    z[2].0
        .store_aos_slice::<IS_FORWARD>(z[2].1, &mut s[16 + OFFSET..16 + OFFSET + lanes]);
    z[3].0
        .store_aos_slice::<IS_FORWARD>(z[3].1, &mut s[24 + OFFSET..24 + OFFSET + lanes]);
    z[4].0
        .store_aos_slice::<IS_FORWARD>(z[4].1, &mut s[32 + OFFSET..32 + OFFSET + lanes]);
    z[5].0
        .store_aos_slice::<IS_FORWARD>(z[5].1, &mut s[40 + OFFSET..40 + OFFSET + lanes]);
    z[6].0
        .store_aos_slice::<IS_FORWARD>(z[6].1, &mut s[48 + OFFSET..48 + OFFSET + lanes]);
    z[7].0
        .store_aos_slice::<IS_FORWARD>(z[7].1, &mut s[56 + OFFSET..56 + OFFSET + lanes]);
}

#[inline(always)]
fn load_any_r8<const IS_FORWARD: bool, const OFFSET: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
) -> [(V, V); 8] {
    let lanes = V::LANES;
    match input {
        ComplexIn::SoA(re, im) => {
            let re: &[F; 64] = (&re[..64]).try_into().unwrap();
            let im: &[F; 64] = (&im[..64]).try_into().unwrap();
            load_soa_r8::<IS_FORWARD, OFFSET, S, F, V>(simd, re, im)
        }
        ComplexIn::AoS(s) => {
            let s: &[crate::Complex<F>; 64] = (&s[..64]).try_into().unwrap();
            load_aos_r8::<IS_FORWARD, OFFSET, S, F, V>(simd, s)
        }
        ComplexIn::Interleaved(s) => {
            let s = &s[..128];
            let two_l = lanes * 2;
            let ld = |k: usize| {
                let base = (k * 8 + OFFSET) * 2;
                V::load_interleaved_slice::<IS_FORWARD>(simd, &s[base..base + two_l])
            };
            [ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6), ld(7)]
        }
    }
}

#[inline(always)]
fn store_any_r8<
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
            let re: &mut [F; 64] = (&mut re[..64]).try_into().unwrap();
            let im: &mut [F; 64] = (&mut im[..64]).try_into().unwrap();
            store_soa_r8::<IS_FORWARD, OFFSET, S, F, V>(re, im, z);
        }
        ComplexOut::AoS(s) => {
            let s: &mut [crate::Complex<F>; 64] = (&mut s[..64]).try_into().unwrap();
            store_aos_r8::<IS_FORWARD, OFFSET, S, F, V>(s, z);
        }
        ComplexOut::Interleaved(s) => {
            let s = &mut s[..128];
            let two_l = lanes * 2;
            let mut st = |k: usize, r: V, i: V| {
                let base = (k * 8 + OFFSET) * 2;
                r.store_interleaved_slice::<IS_FORWARD>(i, &mut s[base..base + two_l]);
            };
            st(0, z[0].0, z[0].1);
            st(1, z[1].0, z[1].1);
            st(2, z[2].0, z[2].1);
            st(3, z[3].0, z[3].1);
            st(4, z[4].0, z[4].1);
            st(5, z[5].0, z[5].1);
            st(6, z[6].0, z[6].1);
            st(7, z[7].0, z[7].1);
        }
    }
}

#[inline(always)]
pub(super) fn order6_256_core<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 112],
    x: [(V, V); 8],
) -> [(V, V); 8] {
    let y = radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);
    let mut yr = [
        y[0].0, y[1].0, y[2].0, y[3].0, y[4].0, y[5].0, y[6].0, y[7].0,
    ];
    let mut yi = [
        y[0].1, y[1].1, y[2].1, y[3].1, y[4].1, y[5].1, y[6].1, y[7].1,
    ];
    V::transpose_square(simd, &mut yr);
    V::transpose_square(simd, &mut yi);
    let t = twiddle_mul_r8::<S, F, V>(simd, yr, yi, w);
    radix8_butterfly_fwd_symbolic::<S, F, V>(simd, t)
}

#[inline(never)]
fn execute_cfft_order_6_256_soa<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 112],
    re_in: &[F; 64],
    im_in: &[F; 64],
    re_out: &mut [F; 64],
    im_out: &mut [F; 64],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let x = load_soa_r8::<IS_FORWARD, 0, S, F, V>(simd, re_in, im_in);
            let z = order6_256_core::<S, F, V>(simd, w, x);
            store_soa_r8::<IS_FORWARD, 0, S, F, V>(re_out, im_out, z);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_256_aos<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 112],
    input: &[crate::Complex<F>; 64],
    output: &mut [crate::Complex<F>; 64],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let x = load_aos_r8::<IS_FORWARD, 0, S, F, V>(simd, input);
            let z = order6_256_core::<S, F, V>(simd, w, x);
            store_aos_r8::<IS_FORWARD, 0, S, F, V>(output, z);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_256_generic<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 112],
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let x = load_any_r8::<IS_FORWARD, 0, S, F, V>(simd, input);
            let z = order6_256_core::<S, F, V>(simd, w, x);
            store_any_r8::<IS_FORWARD, 0, S, F, V>(output, z);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_256_lane4_soa<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 112],
    re_in: &[F; 64],
    im_in: &[F; 64],
    re_out: &mut [F; 64],
    im_out: &mut [F; 64],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_soa_r8::<IS_FORWARD, 0, S, F, V>(simd, re_in, im_in);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_soa_r8::<IS_FORWARD, 4, S, F, V>(simd, re_in, im_in);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, w);
            store_soa_r8::<IS_FORWARD, 0, S, F, V>(re_out, im_out, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, w);
            store_soa_r8::<IS_FORWARD, 4, S, F, V>(re_out, im_out, z1);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_256_lane4_aos<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 112],
    input: &[crate::Complex<F>; 64],
    output: &mut [crate::Complex<F>; 64],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_aos_r8::<IS_FORWARD, 0, S, F, V>(simd, input);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_aos_r8::<IS_FORWARD, 4, S, F, V>(simd, input);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, w);
            store_aos_r8::<IS_FORWARD, 0, S, F, V>(output, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, w);
            store_aos_r8::<IS_FORWARD, 4, S, F, V>(output, z1);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_256_lane4_generic<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F; 112],
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_any_r8::<IS_FORWARD, 0, S, F, V>(simd, input);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_any_r8::<IS_FORWARD, 4, S, F, V>(simd, input);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, w);
            store_any_r8::<IS_FORWARD, 0, S, F, V>(output, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, w);
            store_any_r8::<IS_FORWARD, 4, S, F, V>(output, z1);
        },
    )
}

/// Closed `N = 64` (`8x8`) CFFT codelet for 256-bit `f32x8` (`V::LANES == 8`)
/// and 256-bit `f64x4` (`V::LANES == 4`).
///
/// Dispatches directly to branchless `SoA->SoA` and `AoS->AoS` kernels with
/// zero `state.workspace` traffic and zero inner layout switches.
#[inline(always)]
pub(crate) fn execute_cfft_order_6_256<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    w: &[F],
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let w: &[F; 112] = (&w[..112]).try_into().unwrap();
    if V::LANES == 8 {
        match (input, output) {
            (ComplexIn::SoA(ri, ii), ComplexOut::SoA(ro, io)) => {
                let ri: &[F; 64] = (&ri[..64]).try_into().unwrap();
                let ii: &[F; 64] = (&ii[..64]).try_into().unwrap();
                let ro: &mut [F; 64] = (&mut ro[..64]).try_into().unwrap();
                let io: &mut [F; 64] = (&mut io[..64]).try_into().unwrap();
                execute_cfft_order_6_256_soa::<IS_FORWARD, S, F, V>(simd, w, ri, ii, ro, io);
            }
            (ComplexIn::AoS(inp), ComplexOut::AoS(out)) => {
                let inp: &[crate::Complex<F>; 64] = (&inp[..64]).try_into().unwrap();
                let out: &mut [crate::Complex<F>; 64] = (&mut out[..64]).try_into().unwrap();
                execute_cfft_order_6_256_aos::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
            (inp, out) => {
                execute_cfft_order_6_256_generic::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
        }
    } else {
        match (input, output) {
            (ComplexIn::SoA(ri, ii), ComplexOut::SoA(ro, io)) => {
                let ri: &[F; 64] = (&ri[..64]).try_into().unwrap();
                let ii: &[F; 64] = (&ii[..64]).try_into().unwrap();
                let ro: &mut [F; 64] = (&mut ro[..64]).try_into().unwrap();
                let io: &mut [F; 64] = (&mut io[..64]).try_into().unwrap();
                execute_cfft_order_6_256_lane4_soa::<IS_FORWARD, S, F, V>(simd, w, ri, ii, ro, io);
            }
            (ComplexIn::AoS(inp), ComplexOut::AoS(out)) => {
                let inp: &[crate::Complex<F>; 64] = (&inp[..64]).try_into().unwrap();
                let out: &mut [crate::Complex<F>; 64] = (&mut out[..64]).try_into().unwrap();
                execute_cfft_order_6_256_lane4_aos::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
            (inp, out) => {
                execute_cfft_order_6_256_lane4_generic::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
        }
    }
}

#[inline(always)]
pub(super) fn order6_lane4_pass1_store<const J: usize, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    x: [(V, V); 8],
    tmp_r: &mut [F; 64],
    tmp_i: &mut [F; 64],
) {
    let y = radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);

    let (r0, r1, r2, r3) = V::transpose_4x4(simd, y[0].0, y[1].0, y[2].0, y[3].0);
    let (r4, r5, r6, r7) = V::transpose_4x4(simd, y[4].0, y[5].0, y[6].0, y[7].0);
    let (i0, i1, i2, i3) = V::transpose_4x4(simd, y[0].1, y[1].1, y[2].1, y[3].1);
    let (i4, i5, i6, i7) = V::transpose_4x4(simd, y[4].1, y[5].1, y[6].1, y[7].1);

    let base = J * 8;
    r0.store_slice_at(&mut tmp_r[base..base + 4]);
    r4.store_slice_at(&mut tmp_r[base + 4..base + 8]);
    r1.store_slice_at(&mut tmp_r[base + 8..base + 12]);
    r5.store_slice_at(&mut tmp_r[base + 12..base + 16]);
    r2.store_slice_at(&mut tmp_r[base + 16..base + 20]);
    r6.store_slice_at(&mut tmp_r[base + 20..base + 24]);
    r3.store_slice_at(&mut tmp_r[base + 24..base + 28]);
    r7.store_slice_at(&mut tmp_r[base + 28..base + 32]);

    i0.store_slice_at(&mut tmp_i[base..base + 4]);
    i4.store_slice_at(&mut tmp_i[base + 4..base + 8]);
    i1.store_slice_at(&mut tmp_i[base + 8..base + 12]);
    i5.store_slice_at(&mut tmp_i[base + 12..base + 16]);
    i2.store_slice_at(&mut tmp_i[base + 16..base + 20]);
    i6.store_slice_at(&mut tmp_i[base + 20..base + 24]);
    i3.store_slice_at(&mut tmp_i[base + 24..base + 28]);
    i7.store_slice_at(&mut tmp_i[base + 28..base + 32]);
}

#[inline(always)]
pub(super) fn order6_lane4_pass2_compute<
    const Q: usize,
    const W_OFF: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    tmp_r: &[F; 64],
    tmp_i: &[F; 64],
    w: &[F; 112],
) -> [(V, V); 8] {
    let yr = [
        V::load_slice(simd, &tmp_r[Q..Q + 4]),
        V::load_slice(simd, &tmp_r[8 + Q..12 + Q]),
        V::load_slice(simd, &tmp_r[16 + Q..20 + Q]),
        V::load_slice(simd, &tmp_r[24 + Q..28 + Q]),
        V::load_slice(simd, &tmp_r[32 + Q..36 + Q]),
        V::load_slice(simd, &tmp_r[40 + Q..44 + Q]),
        V::load_slice(simd, &tmp_r[48 + Q..52 + Q]),
        V::load_slice(simd, &tmp_r[56 + Q..60 + Q]),
    ];
    let yi = [
        V::load_slice(simd, &tmp_i[Q..Q + 4]),
        V::load_slice(simd, &tmp_i[8 + Q..12 + Q]),
        V::load_slice(simd, &tmp_i[16 + Q..20 + Q]),
        V::load_slice(simd, &tmp_i[24 + Q..28 + Q]),
        V::load_slice(simd, &tmp_i[32 + Q..36 + Q]),
        V::load_slice(simd, &tmp_i[40 + Q..44 + Q]),
        V::load_slice(simd, &tmp_i[48 + Q..52 + Q]),
        V::load_slice(simd, &tmp_i[56 + Q..60 + Q]),
    ];
    let t = twiddle_mul_r8::<S, F, V>(simd, yr, yi, &w[W_OFF..W_OFF + 56]);
    radix8_butterfly_fwd_symbolic::<S, F, V>(simd, t)
}

#[inline(always)]
pub(super) fn order6_128_pass1_store<const J: usize, S: Simd, F: FloatSimd<S>>(
    simd: S,
    x: [(F::Vec, F::Vec); 8],
    tmp_r: &mut [F; 64],
    tmp_i: &mut [F; 64],
) {
    order6_lane4_pass1_store::<J, S, F, F::Vec>(simd, x, tmp_r, tmp_i);
}

#[inline(always)]
pub(super) fn order6_128_pass2_compute<
    const Q: usize,
    const W_OFF: usize,
    S: Simd,
    F: FloatSimd<S>,
>(
    simd: S,
    tmp_r: &[F; 64],
    tmp_i: &[F; 64],
    w: &[F; 112],
) -> [(F::Vec, F::Vec); 8] {
    order6_lane4_pass2_compute::<Q, W_OFF, S, F, F::Vec>(simd, tmp_r, tmp_i, w)
}

#[inline(never)]
fn execute_cfft_order_6_128_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    w: &[F; 112],
    re_in: &[F; 64],
    im_in: &[F; 64],
    re_out: &mut [F; 64],
    im_out: &mut [F; 64],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_soa_r8::<IS_FORWARD, 0, S, F, F::Vec>(simd, re_in, im_in);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_soa_r8::<IS_FORWARD, 4, S, F, F::Vec>(simd, re_in, im_in);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, w);
            store_soa_r8::<IS_FORWARD, 0, S, F, F::Vec>(re_out, im_out, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, w);
            store_soa_r8::<IS_FORWARD, 4, S, F, F::Vec>(re_out, im_out, z1);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_128_aos<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    w: &[F; 112],
    input: &[crate::Complex<F>; 64],
    output: &mut [crate::Complex<F>; 64],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_aos_r8::<IS_FORWARD, 0, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_aos_r8::<IS_FORWARD, 4, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, w);
            store_aos_r8::<IS_FORWARD, 0, S, F, F::Vec>(output, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, w);
            store_aos_r8::<IS_FORWARD, 4, S, F, F::Vec>(output, z1);
        },
    )
}

#[inline(never)]
fn execute_cfft_order_6_128_generic<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    w: &[F; 112],
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_any_r8::<IS_FORWARD, 0, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_any_r8::<IS_FORWARD, 4, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, w);
            store_any_r8::<IS_FORWARD, 0, S, F, F::Vec>(output, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, w);
            store_any_r8::<IS_FORWARD, 4, S, F, F::Vec>(output, z1);
        },
    )
}

/// Closed `N = 64` (`8x8`) stack-resident CFFT codelet for 128-bit `f32x4` (`F::LANES == 4`).
///
/// Dispatches directly to branchless `SoA->SoA` and `AoS->AoS` kernels using
/// `512 B` of L1-resident SoA stack buffers (`tmp_r`, `tmp_i`), eliminating
/// all inner layout switches, bounds checks, and zero-init stores.
#[inline(always)]
pub(crate) fn execute_cfft_order_6_128<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    w: &[F],
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let w: &[F; 112] = (&w[..112]).try_into().unwrap();
    match (input, output) {
        (ComplexIn::SoA(ri, ii), ComplexOut::SoA(ro, io)) => {
            let ri: &[F; 64] = (&ri[..64]).try_into().unwrap();
            let ii: &[F; 64] = (&ii[..64]).try_into().unwrap();
            let ro: &mut [F; 64] = (&mut ro[..64]).try_into().unwrap();
            let io: &mut [F; 64] = (&mut io[..64]).try_into().unwrap();
            execute_cfft_order_6_128_soa::<IS_FORWARD, S, F>(simd, w, ri, ii, ro, io);
        }
        (ComplexIn::AoS(inp), ComplexOut::AoS(out)) => {
            let inp: &[crate::Complex<F>; 64] = (&inp[..64]).try_into().unwrap();
            let out: &mut [crate::Complex<F>; 64] = (&mut out[..64]).try_into().unwrap();
            execute_cfft_order_6_128_aos::<IS_FORWARD, S, F>(simd, w, inp, out);
        }
        (inp, out) => {
            execute_cfft_order_6_128_generic::<IS_FORWARD, S, F>(simd, w, inp, out);
        }
    }
}

// ---------------------------------------------------------------------------
// Order 7 (N = 128): 2-pass 16x8 L1-resident CFFT for 256-bit (f32x8 / f64x4)
// Uses pre-allocated state.workspace[..256] (zero stack buffer, zero alloc).
// ---------------------------------------------------------------------------

#[inline(always)]
fn bfly4_fwd<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn cmul_w16<S: Simd, F: Float, V: SimdVec<S, F>>(simd: S, x: (V, V), exp: usize) -> (V, V) {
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
fn store_aos_r8_o7<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    s: &mut [crate::Complex<F>; 128],
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    for (k, &(zr, zi)) in z.iter().enumerate() {
        let base = k * 16 + OFFSET;
        zr.store_aos_slice::<IS_FORWARD>(zi, &mut s[base..base + lanes]);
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
            store_aos_r8_o7::<IS_FORWARD, OFFSET, S, F, V>(s, z);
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
#[inline(always)]
fn order7_lane4_pass1_r4x4<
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
fn order7_lane4_pass2_compute<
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
    input: &[crate::Complex<F>; 128],
    output: &mut [crate::Complex<F>; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane8_pass1_r4x4::<S, F, V, _>(
                simd,
                |r| V::load_aos_slice::<IS_FORWARD>(simd, &input[r * 8..r * 8 + 8]),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane8_pass2_compute::<0, 0, S, F, V>(simd, mid_r, mid_i, w);
            store_aos_r8_o7::<IS_FORWARD, 0, S, F, V>(output, z0);
            let z1 = order7_lane8_pass2_compute::<8, 112, S, F, V>(simd, mid_r, mid_i, w);
            store_aos_r8_o7::<IS_FORWARD, 8, S, F, V>(output, z1);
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
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane8_pass1_r4x4::<S, F, V, _>(
                simd,
                |r| V::load_complex::<IS_FORWARD>(simd, input, r * 8),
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
    input: &[crate::Complex<F>; 128],
    output: &mut [crate::Complex<F>; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane4_pass1_r4x4::<0, S, F, V, _>(
                simd,
                |r| V::load_aos_slice::<IS_FORWARD>(simd, &input[r * 8..r * 8 + 4]),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            order7_lane4_pass1_r4x4::<4, S, F, V, _>(
                simd,
                |r| V::load_aos_slice::<IS_FORWARD>(simd, &input[r * 8 + 4..r * 8 + 8]),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            let z0 = order7_lane4_pass2_compute::<0, 0, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 0, S, F, V>(output, z0);
            let z1 = order7_lane4_pass2_compute::<4, 56, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 4, S, F, V>(output, z1);
            let z2 = order7_lane4_pass2_compute::<8, 112, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 8, S, F, V>(output, z2);
            let z3 = order7_lane4_pass2_compute::<12, 168, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 12, S, F, V>(output, z3);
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
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            order7_lane4_pass1_r4x4::<0, S, F, V, _>(
                simd,
                |r| V::load_complex::<IS_FORWARD>(simd, input, r * 8),
                mid_r,
                mid_i,
                tmp_r,
                tmp_i,
            );
            order7_lane4_pass1_r4x4::<4, S, F, V, _>(
                simd,
                |r| V::load_complex::<IS_FORWARD>(simd, input, r * 8 + 4),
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
    let w: &[F; 224] = (&state.micro_w[..224]).try_into().unwrap();
    let (ws0, rest) = state.workspace.split_at_mut(128);
    let (ws1, rest) = rest.split_at_mut(128);
    let (ws2, ws3) = rest.split_at_mut(128);
    let tmp_r: &mut [F; 128] = ws0.try_into().unwrap();
    let tmp_i: &mut [F; 128] = ws1.try_into().unwrap();
    let mid_r: &mut [F; 128] = ws2.try_into().unwrap();
    let mid_i: &mut [F; 128] = (&mut ws3[..128]).try_into().unwrap();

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
            (inp, out) => {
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
            (inp, out) => {
                execute_cfft_order_7_256_lane4_generic::<IS_FORWARD, S, F, V>(
                    simd, w, mid_r, mid_i, tmp_r, tmp_i, inp, out,
                );
            }
        }
    }
}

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
    inp: &[crate::Complex<F>; 256],
    out: &mut [crate::Complex<F>; 256],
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
                    |r| V::load_aos_slice::<IS_FORWARD>(simd, &inp[r * 16 + c0..r * 16 + c0 + 8]),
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
                        yr.store_aos_slice::<IS_FORWARD>(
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
            for col_block in 0..2usize {
                let c0 = col_block * 8;
                order8_lane8_pass1_block::<S, F, V, _>(
                    simd,
                    c0,
                    #[inline(always)]
                    |r| V::load_complex::<IS_FORWARD>(simd, input, r * 16 + c0),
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
                                yr.store_aos_slice::<IS_FORWARD>(yi, &mut s[base..base + 8]);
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

/// Compile-time specialized L1-resident 256-bit Stockham CFFT for `ORDER in {7, 8, 9}`
/// (`N = 128, 256, 512`), isolating register allocation from the dynamic `radix256` engine.
#[inline(never)]
pub(crate) fn execute_cfft_l1_256<
    const ORDER: usize,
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
    simd.vectorize(
        #[inline(always)]
        || {
            let n = 1usize << ORDER;
            let two_stride = 2 * state.micro_stride;
            let (buf0, buf1) = crate::kernels::radix256::split_colored_cfft_workspace(
                &mut state.workspace,
                two_stride,
                crate::kernels::radix256::complex_in_addr(input),
                crate::kernels::radix256::complex_out_addr(output),
            );
            let w = &state.micro_w;
            let w1_stride = state.micro_w_strides[1];

            if ORDER == 7 {
                radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, buf1, n);
                radix4_stage_256_inner::<S, F, V>(simd, buf1, buf0, 128, 8, w);
                radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                    simd,
                    buf0,
                    output,
                    128,
                    &w[w1_stride..],
                );
            } else if ORDER == 8 {
                if V::LANES == 4 {
                    let w2_off = w1_stride + state.micro_w_strides[2];
                    radix4_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, buf1, 256);
                    radix4_stage_256_inner::<S, F, V>(simd, buf1, buf0, 256, 4, w);
                    radix4_stage_256_inner::<S, F, V>(simd, buf0, buf1, 256, 16, &w[w1_stride..]);
                    radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                        simd,
                        buf1,
                        output,
                        256,
                        &w[w2_off..],
                    );
                } else {
                    radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, buf1, 256);
                    radix8_stage_256::<S, F, V>(simd, buf1, buf0, 256, 8, w);
                    radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                        simd,
                        buf0,
                        output,
                        256,
                        &w[w1_stride..],
                    );
                }
            } else {
                let w2_off = w1_stride + state.micro_w_strides[2];
                radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, buf1, 512);
                radix4_stage_256_inner::<S, F, V>(simd, buf1, buf0, 512, 8, w);
                radix4_stage_256_inner::<S, F, V>(simd, buf0, buf1, 512, 32, &w[w1_stride..]);
                radix4_last_256_inner::<IS_FORWARD, S, F, V>(simd, buf1, output, 512, &w[w2_off..]);
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::CfftState;
    use crate::types::Complex;
    use alloc::vec;
    use fearless_simd::{Level, dispatch};

    macro_rules! check_order7_256_impl {
        ($fn_name:ident, $ty:ty, $tol:expr) => {
            #[test]
            fn $fn_name() {
                let n = 128usize;
                let level = Level::baseline();
                let mut state = CfftState::<$ty>::new(7, level);
                let lanes256 = <$ty as Float>::LANES * 2;
                let mut w256 = vec![<$ty as Float>::ZERO; 224];
                crate::plan::twiddle::generate_dense_radix8_w::<$ty>(16, lanes256, &mut w256);
                state.micro_w = w256;

                let inp_aos: alloc::vec::Vec<Complex<$ty>> = (0..n)
                    .map(|i| {
                        let re = <$ty as Float>::from_f64(((i * 37 + 13) % 97) as f64 / 48.0 - 1.0);
                        let im = <$ty as Float>::from_f64(((i * 53 + 7) % 89) as f64 / 44.0 - 1.0);
                        Complex { re, im }
                    })
                    .collect();
                let inp_re: alloc::vec::Vec<$ty> = inp_aos.iter().map(|c| c.re).collect();
                let inp_im: alloc::vec::Vec<$ty> = inp_aos.iter().map(|c| c.im).collect();

                let mut ref_fft = crate::Cfft::<$ty>::new(7);
                let mut ref_fwd = vec![Complex { re: 0.0, im: 0.0 }; n];
                ref_fft.forward_aos(&inp_aos, &mut ref_fwd);

                let mut out_aos = vec![Complex { re: 0.0, im: 0.0 }; n];
                let mut out_re = vec![0.0; n];
                let mut out_im = vec![0.0; n];
                let mut back_aos = vec![Complex { re: 0.0, im: 0.0 }; n];

                dispatch!(level, simd => {
                    let inp = ComplexIn::AoS(&inp_aos);
                    let mut out = ComplexOut::AoS(&mut out_aos);
                    execute_cfft_order_7_256::<true, _, $ty, <$ty as FloatSimd<_>>::Vec256>(
                        simd, &mut state, &inp, &mut out,
                    );

                    let inp_s = ComplexIn::SoA(&inp_re, &inp_im);
                    let mut out_s = ComplexOut::SoA(&mut out_re, &mut out_im);
                    execute_cfft_order_7_256::<true, _, $ty, <$ty as FloatSimd<_>>::Vec256>(
                        simd, &mut state, &inp_s, &mut out_s,
                    );

                    let inp_b = ComplexIn::AoS(&out_aos);
                    let mut out_b = ComplexOut::AoS(&mut back_aos);
                    execute_cfft_order_7_256::<false, _, $ty, <$ty as FloatSimd<_>>::Vec256>(
                        simd, &mut state, &inp_b, &mut out_b,
                    );
                });

                for i in 0..n {
                    let dr_a = (out_aos[i].re as f64 - ref_fwd[i].re as f64).abs();
                    let di_a = (out_aos[i].im as f64 - ref_fwd[i].im as f64).abs();
                    assert!(dr_a < $tol && di_a < $tol, "AoS fwd mismatch at {i}: {dr_a}, {di_a}");

                    let dr_s = (out_re[i] as f64 - ref_fwd[i].re as f64).abs();
                    let di_s = (out_im[i] as f64 - ref_fwd[i].im as f64).abs();
                    assert!(dr_s < $tol && di_s < $tol, "SoA fwd mismatch at {i}: {dr_s}, {di_s}");

                    let dr_b = (back_aos[i].re as f64 / n as f64 - inp_aos[i].re as f64).abs();
                    let di_b = (back_aos[i].im as f64 / n as f64 - inp_aos[i].im as f64).abs();
                    assert!(dr_b < $tol && di_b < $tol, "AoS bwd mismatch at {i}: {dr_b}, {di_b}");
                }
            }
        };
    }

    check_order7_256_impl!(test_order7_256_f32, f32, 1e-4);
    check_order7_256_impl!(test_order7_256_f64, f64, 1e-12);

    #[test]
    fn test_order8_256_f32() {
        let n = 256usize;
        let level = crate::detect_level();
        let mut fft = crate::Cfft::<f32>::with_level(8, level);
        let inp_aos: alloc::vec::Vec<Complex<f32>> = (0..n)
            .map(|i| Complex {
                re: ((i * 37 + 13) % 97) as f32 / 48.0 - 1.0,
                im: ((i * 53 + 7) % 89) as f32 / 44.0 - 1.0,
            })
            .collect();
        let inp_re: alloc::vec::Vec<f32> = inp_aos.iter().map(|c| c.re).collect();
        let inp_im: alloc::vec::Vec<f32> = inp_aos.iter().map(|c| c.im).collect();

        // Reference via 128-bit baseline level
        let mut ref_fft = crate::Cfft::<f32>::with_level(8, Level::baseline());
        let mut ref_fwd = vec![Complex { re: 0.0, im: 0.0 }; n];
        ref_fft.forward_aos(&inp_aos, &mut ref_fwd);

        let mut out_aos = vec![Complex { re: 0.0, im: 0.0 }; n];
        let mut out_re = vec![0.0f32; n];
        let mut out_im = vec![0.0f32; n];
        let mut back_aos = vec![Complex { re: 0.0, im: 0.0 }; n];
        fft.forward_aos(&inp_aos, &mut out_aos);
        fft.forward_soa(&inp_re, &inp_im, &mut out_re, &mut out_im);
        fft.backward_aos(&out_aos, &mut back_aos);

        for i in 0..n {
            assert!(
                (out_aos[i].re - ref_fwd[i].re).abs() < 2e-4,
                "AoS fwd mismatch at {i}"
            );
            assert!(
                (out_aos[i].im - ref_fwd[i].im).abs() < 2e-4,
                "AoS fwd mismatch at {i}"
            );
            assert!(
                (out_re[i] - ref_fwd[i].re).abs() < 2e-4,
                "SoA fwd mismatch at {i}"
            );
            assert!(
                (out_im[i] - ref_fwd[i].im).abs() < 2e-4,
                "SoA fwd mismatch at {i}"
            );
            assert!(
                (back_aos[i].re / n as f32 - inp_aos[i].re).abs() < 2e-4,
                "AoS bwd mismatch at {i}"
            );
            assert!(
                (back_aos[i].im / n as f32 - inp_aos[i].im).abs() < 2e-4,
                "AoS bwd mismatch at {i}"
            );
        }
    }
}
