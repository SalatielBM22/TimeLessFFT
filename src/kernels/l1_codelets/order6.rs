// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::codelets::radix8_butterfly_fwd_symbolic;
use crate::simd::{ComplexSlot, FloatSimd, SimdVec};
use crate::types::{ComplexIn, ComplexOut, Float};

use super::*;

#[inline(always)]
pub(in crate::kernels) fn order6_256_core<S: Simd, F: Float, V: SimdVec<S, F>>(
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
    input: &[impl ComplexSlot<F>; 64],
    output: &mut [impl ComplexSlot<F>; 64],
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
    input: &[impl ComplexSlot<F>; 64],
    output: &mut [impl ComplexSlot<F>; 64],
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
    #[allow(unused_variables)] use_interleaved: bool,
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
                #[cfg(target_arch = "x86_64")]
                if F::IS_F32
                    && use_interleaved
                    && let (Some(inp32), Some(out32)) = (
                        F::as_complex_f32_slice(inp),
                        F::as_complex_f32_slice_mut(out),
                    )
                {
                    let inp32: &[crate::Complex<f32>; 64] = (&inp32[..64]).try_into().unwrap();
                    let out32: &mut [crate::Complex<f32>; 64] =
                        (&mut out32[..64]).try_into().unwrap();
                    super::order6_interleaved::execute_cfft_order_6_256_interleaved_aos::<
                        IS_FORWARD,
                        S,
                    >(simd, inp32, out32);
                    return;
                }
                let inp: &[crate::Complex<F>; 64] = (&inp[..64]).try_into().unwrap();
                let out: &mut [crate::Complex<F>; 64] = (&mut out[..64]).try_into().unwrap();
                execute_cfft_order_6_256_aos::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
            (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) => {
                // Same kernels on `[F; 2]` bins: bit-identical to AoS (#42).
                #[cfg(target_arch = "x86_64")]
                if F::IS_F32
                    && use_interleaved
                    && let (Some(inp32), Some(out32)) =
                        (F::as_f32_slice(inp), F::as_f32_slice_mut(out))
                {
                    let inp32: &[[f32; 2]; 64] =
                        (&inp32.as_chunks::<2>().0[..64]).try_into().unwrap();
                    let out32: &mut [[f32; 2]; 64] = (&mut out32.as_chunks_mut::<2>().0[..64])
                        .try_into()
                        .unwrap();
                    super::order6_interleaved::execute_cfft_order_6_256_interleaved_aos::<
                        IS_FORWARD,
                        S,
                    >(simd, inp32, out32);
                    return;
                }
                let inp: &[[F; 2]; 64] = (&inp.as_chunks::<2>().0[..64]).try_into().unwrap();
                let out: &mut [[F; 2]; 64] =
                    (&mut out.as_chunks_mut::<2>().0[..64]).try_into().unwrap();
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
            (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) => {
                // Same kernel on `[F; 2]` bins: bit-identical to AoS (#42).
                let inp: &[[F; 2]; 64] = (&inp.as_chunks::<2>().0[..64]).try_into().unwrap();
                let out: &mut [[F; 2]; 64] =
                    (&mut out.as_chunks_mut::<2>().0[..64]).try_into().unwrap();
                execute_cfft_order_6_256_lane4_aos::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
            (inp, out) => {
                execute_cfft_order_6_256_lane4_generic::<IS_FORWARD, S, F, V>(simd, w, inp, out);
            }
        }
    }
}

#[inline(always)]
pub(in crate::kernels) fn order6_lane4_pass1_store<
    const J: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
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
pub(in crate::kernels) fn order6_lane4_pass2_compute<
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
pub(in crate::kernels) fn order6_128_pass1_store<const J: usize, S: Simd, F: FloatSimd<S>>(
    simd: S,
    x: [(F::Vec, F::Vec); 8],
    tmp_r: &mut [F; 64],
    tmp_i: &mut [F; 64],
) {
    order6_lane4_pass1_store::<J, S, F, F::Vec>(simd, x, tmp_r, tmp_i);
}

#[inline(always)]
pub(in crate::kernels) fn order6_128_pass2_compute<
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
    input: &[impl ComplexSlot<F>; 64],
    output: &mut [impl ComplexSlot<F>; 64],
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
        (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) => {
            // Same kernel on `[F; 2]` bins: bit-identical to AoS (#42).
            let inp: &[[F; 2]; 64] = (&inp.as_chunks::<2>().0[..64]).try_into().unwrap();
            let out: &mut [[F; 2]; 64] =
                (&mut out.as_chunks_mut::<2>().0[..64]).try_into().unwrap();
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
