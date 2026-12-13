// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! 128-bit `f32x4` (`V::LANES == 4`) AoS -> AoS entry of the `N = 128` (`16x8`) L1 codelet for
//! `aarch64` NEON (#37 H-D2c). Only AoS is routed here: the 4-lane SoA variant exceeds the
//! 1024 B NEON frame budget, so other layouts keep the 128-bit Stockham path.

use core::sync::atomic::{Ordering, compiler_fence};

use fearless_simd::Simd;

use crate::plan::CfftState;
use crate::simd::SimdVec;
use crate::types::{Complex, Float};

use super::order7::{
    o7_scratch, order7_lane4_pass1_r4x4, order7_lane4_pass2_compute, store_aos_r8_o7,
};

#[inline(always)]
pub(crate) fn execute_cfft_order_7_128_aos<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    state: &mut CfftState<F>,
    inp: &[Complex<F>],
    out: &mut [Complex<F>],
) {
    let (w, mid_r, mid_i, tmp_r, tmp_i) = o7_scratch(state);
    let input: &[Complex<F>; 128] = (&inp[..128]).try_into().unwrap();
    let output: &mut [Complex<F>; 128] = (&mut out[..128]).try_into().unwrap();
    order7_128_aos_kernel::<IS_FORWARD, S, F, V>(
        simd, w, mid_r, mid_i, tmp_r, tmp_i, input, output,
    );
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn order7_128_aos_kernel<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    w: &[F; 224],
    mid_r: &mut [F; 128],
    mid_i: &mut [F; 128],
    tmp_r: &mut [F; 128],
    tmp_i: &mut [F; 128],
    input: &[Complex<F>; 128],
    output: &mut [Complex<F>; 128],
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
            // Fences keep each 8-point block's loads after the previous block's stores, bounding
            // live vectors (without them the aarch64-linux-gnu frame grew to 1056 B > 1024 B).
            compiler_fence(Ordering::SeqCst);
            let z0 = order7_lane4_pass2_compute::<0, 0, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 0, S, F, V>(output, z0);
            compiler_fence(Ordering::SeqCst);
            let z1 = order7_lane4_pass2_compute::<4, 56, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 4, S, F, V>(output, z1);
            compiler_fence(Ordering::SeqCst);
            let z2 = order7_lane4_pass2_compute::<8, 112, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 8, S, F, V>(output, z2);
            compiler_fence(Ordering::SeqCst);
            let z3 = order7_lane4_pass2_compute::<12, 168, S, F, V>(simd, tmp_r, tmp_i, w);
            store_aos_r8_o7::<IS_FORWARD, 12, S, F, V>(output, z3);
        },
    )
}
