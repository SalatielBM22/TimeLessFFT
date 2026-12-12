// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::{FloatSimd, SimdVec};
use crate::types::ComplexIn;

/// Shared radix-16 butterfly (`R16 = 4x4` from build.rs FFTL.jl symbolic IR) +
/// 128-bit AoSoA scatter (`32 * lanes` output block = `lanes` 16-pt DFT blocks).
#[inline(always)]
fn radix16_butterfly_store_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    x: [(F::Vec, F::Vec); 16],
    out_blk: &mut [F],
) {
    let lanes = F::LANES;
    let y = crate::kernels::codelets::radix16_butterfly_fwd_symbolic::<S, F, F::Vec>(simd, x);

    if lanes == 4 {
        // 4 DFT blocks of 32 scalars (4 AoSoA pairs of 8 scalars each).
        let (b0, rest) = out_blk.split_at_mut(32);
        let (b1, rest) = rest.split_at_mut(32);
        let (b2, b3) = rest.split_at_mut(32);

        let mut g = 0usize;
        while g < 4 {
            let base = g * 4;
            let off = g * 8;
            let (r0, r1, r2, r3) =
                F::Vec::transpose_4x4(simd, y[base].0, y[base + 1].0, y[base + 2].0, y[base + 3].0);
            let (i0, i1, i2, i3) =
                F::Vec::transpose_4x4(simd, y[base].1, y[base + 1].1, y[base + 2].1, y[base + 3].1);
            r0.store_slice_at(&mut b0[off..off + 4]);
            i0.store_slice_at(&mut b0[off + 4..off + 8]);
            r1.store_slice_at(&mut b1[off..off + 4]);
            i1.store_slice_at(&mut b1[off + 4..off + 8]);
            r2.store_slice_at(&mut b2[off..off + 4]);
            i2.store_slice_at(&mut b2[off + 4..off + 8]);
            r3.store_slice_at(&mut b3[off..off + 4]);
            i3.store_slice_at(&mut b3[off + 4..off + 8]);
            g += 1;
        }
    } else {
        // lanes == 2 (f64): 2 DFT blocks of 32 scalars (8 AoSoA pairs of 4 scalars each).
        let (b0, b1) = out_blk.split_at_mut(32);
        let mut g = 0usize;
        while g < 8 {
            let base = g * 2;
            let off = g * 4;
            let r0 = y[base].0.interleave_low(y[base + 1].0);
            let r1 = y[base].0.interleave_high(y[base + 1].0);
            let i0 = y[base].1.interleave_low(y[base + 1].1);
            let i1 = y[base].1.interleave_high(y[base + 1].1);
            r0.store_slice_at(&mut b0[off..off + 2]);
            i0.store_slice_at(&mut b0[off + 2..off + 4]);
            r1.store_slice_at(&mut b1[off..off + 2]);
            i1.store_slice_at(&mut b1[off + 2..off + 4]);
            g += 1;
        }
    }
}

/// Stockham DIT radix-16 first pass (AoSoA -> AoSoA, forward, `n >= 64`).
#[inline(never)]
pub(crate) fn radix16_first_pass_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 3; // n/16 complex = n/8 scalars
            let pair = lanes << 1;
            let out_step = lanes << 5; // 32 * lanes scalars

            let (s0, rest) = in_aosoa[..n << 1].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];

            #[inline(always)]
            fn load_aosoa<S: Simd, F: FloatSimd<S>>(simd: S, s: &[F]) -> (F::Vec, F::Vec) {
                let (rs, is) = s.split_at(F::LANES);
                (F::Vec::load_slice(simd, rs), F::Vec::load_slice(simd, is))
            }

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + pair;
                if end <= step {
                    let x = [
                        load_aosoa::<S, F>(simd, &s0[off..end]),
                        load_aosoa::<S, F>(simd, &s1[off..end]),
                        load_aosoa::<S, F>(simd, &s2[off..end]),
                        load_aosoa::<S, F>(simd, &s3[off..end]),
                        load_aosoa::<S, F>(simd, &s4[off..end]),
                        load_aosoa::<S, F>(simd, &s5[off..end]),
                        load_aosoa::<S, F>(simd, &s6[off..end]),
                        load_aosoa::<S, F>(simd, &s7[off..end]),
                        load_aosoa::<S, F>(simd, &s8[off..end]),
                        load_aosoa::<S, F>(simd, &s9[off..end]),
                        load_aosoa::<S, F>(simd, &s10[off..end]),
                        load_aosoa::<S, F>(simd, &s11[off..end]),
                        load_aosoa::<S, F>(simd, &s12[off..end]),
                        load_aosoa::<S, F>(simd, &s13[off..end]),
                        load_aosoa::<S, F>(simd, &s14[off..end]),
                        load_aosoa::<S, F>(simd, &s15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

#[inline(never)]
fn radix16_first_aos<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aos: &[crate::types::Complex<F>],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 4; // n/16 complex samples
            let out_step = lanes << 5;

            let (s0, rest) = in_aos[..n].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + lanes;
                if end <= step {
                    let x = [
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s0[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s1[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s2[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s3[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s4[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s5[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s6[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s7[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s8[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s9[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s10[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s11[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s12[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s13[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s14[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

#[inline(never)]
fn radix16_first_interleaved<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_interleaved: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 3;
            let pair = lanes << 1;
            let out_step = lanes << 5;

            let (s0, rest) = in_interleaved[..n << 1].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + pair;
                if end <= step {
                    let x = [
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s0[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s1[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s2[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s3[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s4[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s5[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s6[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s7[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s8[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s9[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s10[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s11[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s12[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s13[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s14[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

#[inline(never)]
fn radix16_first_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    re: &[F],
    im: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 4;
            let out_step = lanes << 5;

            let (r0, rest) = re[..n].split_at(step);
            let (r1, rest) = rest.split_at(step);
            let (r2, rest) = rest.split_at(step);
            let (r3, rest) = rest.split_at(step);
            let (r4, rest) = rest.split_at(step);
            let (r5, rest) = rest.split_at(step);
            let (r6, rest) = rest.split_at(step);
            let (r7, rest) = rest.split_at(step);
            let (r8, rest) = rest.split_at(step);
            let (r9, rest) = rest.split_at(step);
            let (r10, rest) = rest.split_at(step);
            let (r11, rest) = rest.split_at(step);
            let (r12, rest) = rest.split_at(step);
            let (r13, rest) = rest.split_at(step);
            let (r14, r15) = rest.split_at(step);
            let r15 = &r15[..step];

            let (i0, rest) = im[..n].split_at(step);
            let (i1, rest) = rest.split_at(step);
            let (i2, rest) = rest.split_at(step);
            let (i3, rest) = rest.split_at(step);
            let (i4, rest) = rest.split_at(step);
            let (i5, rest) = rest.split_at(step);
            let (i6, rest) = rest.split_at(step);
            let (i7, rest) = rest.split_at(step);
            let (i8, rest) = rest.split_at(step);
            let (i9, rest) = rest.split_at(step);
            let (i10, rest) = rest.split_at(step);
            let (i11, rest) = rest.split_at(step);
            let (i12, rest) = rest.split_at(step);
            let (i13, rest) = rest.split_at(step);
            let (i14, i15) = rest.split_at(step);
            let i15 = &i15[..step];

            #[inline(always)]
            fn load_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
                simd: S,
                rs: &[F],
                is: &[F],
            ) -> (F::Vec, F::Vec) {
                let rv = F::Vec::load_slice(simd, rs);
                let iv = F::Vec::load_slice(simd, is);
                if IS_FORWARD { (rv, iv) } else { (iv, rv) }
            }

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + lanes;
                if end <= step {
                    let x = [
                        load_soa::<IS_FORWARD, S, F>(simd, &r0[off..end], &i0[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r1[off..end], &i1[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r2[off..end], &i2[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r3[off..end], &i3[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r4[off..end], &i4[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r5[off..end], &i5[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r6[off..end], &i6[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r7[off..end], &i7[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r8[off..end], &i8[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r9[off..end], &i9[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r10[off..end], &i10[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r11[off..end], &i11[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r12[off..end], &i12[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r13[off..end], &i13[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r14[off..end], &i14[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r15[off..end], &i15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

/// Stockham DIT radix-16 first pass (AoS/Interleaved/SoA -> AoSoA, `n >= 64`).
#[inline(always)]
pub(crate) fn radix16_first_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    match input {
        ComplexIn::AoS(s) => radix16_first_aos::<IS_FORWARD, S, F>(simd, s, out_aosoa, n),
        ComplexIn::Interleaved(s) => {
            radix16_first_interleaved::<IS_FORWARD, S, F>(simd, s, out_aosoa, n)
        }
        ComplexIn::SoA(re, im) => radix16_first_soa::<IS_FORWARD, S, F>(simd, re, im, out_aosoa, n),
    }
}
