// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Closed L1-resident CFFT codelets for `N = 64` (`8x8`) and compile-time
//! specialized L1-resident 256-bit engines for `N = 128, 256, 512`.
//!
//! Designed strictly within `#![no_std]` and `#![forbid(unsafe_code)]`, honoring
//! the 16-YMM register budget on x86-64 AVX2/Zen 1 and the 1024 B stack cap on
//! AArch64 NEON (zero `fneg`, zero inner-loop panics, zero allocations).

mod order6;
#[cfg(target_arch = "x86_64")]
mod order6_interleaved;
mod order7;
mod order7_neon;
mod order8;

use fearless_simd::Simd;

use crate::kernels::radix256::{
    radix4_first_256_inner, radix4_last_256_inner, radix4_stage_256_inner, radix8_first_256_inner,
    radix8_stage_256,
};
use crate::plan::CfftState;
use crate::simd::{ComplexSlot, SimdVec, SlotVec};
use crate::types::{ComplexIn, ComplexOut, Float};

pub(crate) use order6::{execute_cfft_order_6_128, execute_cfft_order_6_256};
pub(super) use order6::{
    order6_128_pass1_store, order6_128_pass2_compute, order6_256_core, order6_lane4_pass1_store,
    order6_lane4_pass2_compute,
};
pub(crate) use order7::execute_cfft_order_7_256;
pub(crate) use order7_neon::execute_cfft_order_7_128_aos;
pub(crate) use order8::execute_cfft_order_8_256;

#[inline(always)]
pub(super) fn twiddle_mul_r8<S: Simd, F: Float, V: SimdVec<S, F>>(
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
pub(super) fn load_aos_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    s: &[impl ComplexSlot<F>; 64],
) -> [(V, V); 8] {
    let lanes = V::LANES;
    [
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[OFFSET..OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[8 + OFFSET..8 + OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[16 + OFFSET..16 + OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[24 + OFFSET..24 + OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[32 + OFFSET..32 + OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[40 + OFFSET..40 + OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[48 + OFFSET..48 + OFFSET + lanes]),
        V::load_slots_dir::<IS_FORWARD, _>(simd, &s[56 + OFFSET..56 + OFFSET + lanes]),
    ]
}

#[inline(always)]
pub(super) fn store_aos_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    s: &mut [impl ComplexSlot<F>; 64],
    z: [(V, V); 8],
) {
    let lanes = V::LANES;
    z[0].0
        .store_slots_dir::<IS_FORWARD, _>(z[0].1, &mut s[OFFSET..OFFSET + lanes]);
    z[1].0
        .store_slots_dir::<IS_FORWARD, _>(z[1].1, &mut s[8 + OFFSET..8 + OFFSET + lanes]);
    z[2].0
        .store_slots_dir::<IS_FORWARD, _>(z[2].1, &mut s[16 + OFFSET..16 + OFFSET + lanes]);
    z[3].0
        .store_slots_dir::<IS_FORWARD, _>(z[3].1, &mut s[24 + OFFSET..24 + OFFSET + lanes]);
    z[4].0
        .store_slots_dir::<IS_FORWARD, _>(z[4].1, &mut s[32 + OFFSET..32 + OFFSET + lanes]);
    z[5].0
        .store_slots_dir::<IS_FORWARD, _>(z[5].1, &mut s[40 + OFFSET..40 + OFFSET + lanes]);
    z[6].0
        .store_slots_dir::<IS_FORWARD, _>(z[6].1, &mut s[48 + OFFSET..48 + OFFSET + lanes]);
    z[7].0
        .store_slots_dir::<IS_FORWARD, _>(z[7].1, &mut s[56 + OFFSET..56 + OFFSET + lanes]);
}

#[inline(always)]
pub(super) fn load_any_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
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
pub(super) fn store_any_r8<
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
                radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, buf1, n, (n) >> 1);
                radix4_stage_256_inner::<S, F, V>(simd, buf1, buf0, 128, 8, w, (128) >> 1);
                radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                    simd,
                    buf0,
                    output,
                    128,
                    &w[w1_stride..],
                    64,
                );
            } else if ORDER == 8 {
                if V::LANES == 4 {
                    let w2_off = w1_stride + state.micro_w_strides[2];
                    radix4_first_256_inner::<IS_FORWARD, S, F, V>(
                        simd,
                        input,
                        buf1,
                        256,
                        (256) >> 1,
                    );
                    radix4_stage_256_inner::<S, F, V>(simd, buf1, buf0, 256, 4, w, (256) >> 1);
                    radix4_stage_256_inner::<S, F, V>(
                        simd,
                        buf0,
                        buf1,
                        256,
                        16,
                        &w[w1_stride..],
                        (256) >> 1,
                    );
                    radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                        simd,
                        buf1,
                        output,
                        256,
                        &w[w2_off..],
                        128,
                    );
                } else {
                    radix8_first_256_inner::<IS_FORWARD, S, F, V>(
                        simd,
                        input,
                        buf1,
                        256,
                        (256) >> 1,
                    );
                    radix8_stage_256::<S, F, V>(simd, buf1, buf0, 256, 8, w);
                    radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                        simd,
                        buf0,
                        output,
                        256,
                        &w[w1_stride..],
                        128,
                    );
                }
            } else {
                let w2_off = w1_stride + state.micro_w_strides[2];
                radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, buf1, 512, (512) >> 1);
                radix4_stage_256_inner::<S, F, V>(simd, buf1, buf0, 512, 8, w, (512) >> 1);
                radix4_stage_256_inner::<S, F, V>(
                    simd,
                    buf0,
                    buf1,
                    512,
                    32,
                    &w[w1_stride..],
                    (512) >> 1,
                );
                radix4_last_256_inner::<IS_FORWARD, S, F, V>(
                    simd,
                    buf1,
                    output,
                    512,
                    &w[w2_off..],
                    (512) >> 1,
                );
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::CfftState;
    use crate::simd::FloatSimd;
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
