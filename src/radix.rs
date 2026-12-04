//! Stockham DIT and Cooley-Tukey DIF AoSoA radix-4 and radix-8 SIMD passes.
//! Direct 128-bit port of `zldsp_fft_common_radix.hpp`.

use fearless_simd::Simd;

use crate::plan::MacroTwiddleStage;
use crate::simd_ops::{FloatSimd, SimdVec};
use crate::types::{ComplexIn, ComplexOut};

/// Stockham DIT radix-4 pass for `width >= 8` (AoSoA -> AoSoA).
#[inline(always)]
pub(crate) fn radix4_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let three_quarter_n = quarter_n + half_n;
    let three_over_two_n = three_quarter_n << 1;

    let double_width = width << 1;
    let triple_width = width * 3;
    let quad_width = width << 2;
    let sextuple_width = triple_width << 1;

    let in_end = quarter_n << 1;
    let mut in_block = 0usize;
    let mut out_block = 0usize;
    while in_block < in_end {
        let mut offset = 0usize;
        let mut w_off = 0usize;
        while offset < double_width {
            let in_shift = in_block + offset;

            let w1_r = F::Vec::load(simd, w, w_off);
            let w1_i = F::Vec::load(simd, w, w_off + lanes);
            let r1 = F::Vec::load(simd, in_aosoa, in_shift + half_n);
            let i1 = F::Vec::load(simd, in_aosoa, in_shift + half_n + lanes);
            let t1_r = i1.nmadd(w1_i, r1 * w1_r);
            let t1_i = i1.madd(w1_r, r1 * w1_i);

            let w3_r = F::Vec::load(simd, w, w_off + lanes * 4);
            let w3_i = F::Vec::load(simd, w, w_off + lanes * 5);
            let r3 = F::Vec::load(simd, in_aosoa, in_shift + three_over_two_n);
            let i3 = F::Vec::load(simd, in_aosoa, in_shift + three_over_two_n + lanes);
            let t3_r = i3.nmadd(w3_i, r3 * w3_r);
            let t3_i = i3.madd(w3_r, r3 * w3_i);

            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

            let w2_r = F::Vec::load(simd, w, w_off + lanes * 2);
            let w2_i = F::Vec::load(simd, w, w_off + lanes * 3);
            let r2 = F::Vec::load(simd, in_aosoa, in_shift + n);
            let i2 = F::Vec::load(simd, in_aosoa, in_shift + n + lanes);
            let t2_r = i2.nmadd(w2_i, r2 * w2_r);
            let t2_i = i2.madd(w2_r, r2 * w2_i);

            let r0 = F::Vec::load(simd, in_aosoa, in_shift);
            let i0 = F::Vec::load(simd, in_aosoa, in_shift + lanes);

            let s0_r = r0 + t2_r;
            let s0_i = i0 + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0 - t2_i;

            let out_shift = out_block + offset;
            (s0_r + s2_r).store(out_aosoa, out_shift);
            (s0_i + s2_i).store(out_aosoa, out_shift + lanes);
            (s1_r + s3_i).store(out_aosoa, out_shift + double_width);
            (s1_i - s3_r).store(out_aosoa, out_shift + double_width + lanes);
            (s0_r - s2_r).store(out_aosoa, out_shift + quad_width);
            (s0_i - s2_i).store(out_aosoa, out_shift + quad_width + lanes);
            (s1_r - s3_i).store(out_aosoa, out_shift + sextuple_width);
            (s1_i + s3_r).store(out_aosoa, out_shift + sextuple_width + lanes);

            offset += lanes << 1;
            w_off += lanes * 6;
        }
        in_block += double_width;
        out_block += width << 3;
    }
}

/// Stockham DIT radix-4 first pass (AoS/SoA -> AoSoA).
#[inline(always)]
pub(crate) fn radix4_first_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let three_quarter_n = quarter_n + half_n;

    let mut j = 0usize;
    while j < quarter_n {
        let (x0_r, x0_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, j);
        let (x2_r, x2_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + half_n);
        let t0_r = x0_r + x2_r;
        let t0_i = x0_i + x2_i;
        let t1_r = x0_r - x2_r;
        let t1_i = x0_i - x2_i;

        let (x1_r, x1_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + quarter_n);
        let (x3_r, x3_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + three_quarter_n);
        let t2_r = x1_r + x3_r;
        let t2_i = x1_i + x3_i;
        let t3_r = x1_r - x3_r;
        let t3_i = x1_i - x3_i;

        let out_shift = j << 3;
        let (r0, r1, r2, r3) =
            F::Vec::transpose_4x4(simd, t0_r + t2_r, t1_r + t3_i, t0_r - t2_r, t1_r - t3_i);
        r0.store(out_aosoa, out_shift);
        r1.store(out_aosoa, out_shift + 2 * lanes);
        r2.store(out_aosoa, out_shift + 4 * lanes);
        r3.store(out_aosoa, out_shift + 6 * lanes);

        let (i0, i1, i2, i3) =
            F::Vec::transpose_4x4(simd, t0_i + t2_i, t1_i - t3_r, t0_i - t2_i, t1_i + t3_r);
        i0.store(out_aosoa, out_shift + lanes);
        i1.store(out_aosoa, out_shift + 3 * lanes);
        i2.store(out_aosoa, out_shift + 5 * lanes);
        i3.store(out_aosoa, out_shift + 7 * lanes);

        j += lanes;
    }
}

/// Stockham DIT radix-4 first pass (AoSoA -> AoSoA, forward only, for hybrid micro-FFTs).
#[inline(always)]
pub(crate) fn radix4_first_pass_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let off1 = quarter_n << 1;
    let off2 = n;
    let off3 = off1 + off2;

    let mut j = 0usize;
    while j < quarter_n {
        let base = j << 1;
        let x0_r = F::Vec::load(simd, in_aosoa, base);
        let x0_i = F::Vec::load(simd, in_aosoa, base + lanes);
        let x2_r = F::Vec::load(simd, in_aosoa, base + off2);
        let x2_i = F::Vec::load(simd, in_aosoa, base + off2 + lanes);
        let t0_r = x0_r + x2_r;
        let t0_i = x0_i + x2_i;
        let t1_r = x0_r - x2_r;
        let t1_i = x0_i - x2_i;

        let x1_r = F::Vec::load(simd, in_aosoa, base + off1);
        let x1_i = F::Vec::load(simd, in_aosoa, base + off1 + lanes);
        let x3_r = F::Vec::load(simd, in_aosoa, base + off3);
        let x3_i = F::Vec::load(simd, in_aosoa, base + off3 + lanes);
        let t2_r = x1_r + x3_r;
        let t2_i = x1_i + x3_i;
        let t3_r = x1_r - x3_r;
        let t3_i = x1_i - x3_i;

        let out_shift = j << 3;
        let (r0, r1, r2, r3) =
            F::Vec::transpose_4x4(simd, t0_r + t2_r, t1_r + t3_i, t0_r - t2_r, t1_r - t3_i);
        r0.store(out_aosoa, out_shift);
        r1.store(out_aosoa, out_shift + 2 * lanes);
        r2.store(out_aosoa, out_shift + 4 * lanes);
        r3.store(out_aosoa, out_shift + 6 * lanes);

        let (i0, i1, i2, i3) =
            F::Vec::transpose_4x4(simd, t0_i + t2_i, t1_i - t3_r, t0_i - t2_i, t1_i + t3_r);
        i0.store(out_aosoa, out_shift + lanes);
        i1.store(out_aosoa, out_shift + 3 * lanes);
        i2.store(out_aosoa, out_shift + 5 * lanes);
        i3.store(out_aosoa, out_shift + 7 * lanes);

        j += lanes;
    }
}

/// Stockham DIT radix-4 pass for `width == 4` (AoSoA -> AoSoA, 128-bit lanes <= 4).
#[inline(always)]
pub(crate) fn radix4_width4_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let step = 4usize;
    let vectors_per_step = step / lanes;
    let width4_size = step;

    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let three_quarter_n = quarter_n * 3;
    let three_over_two_n = three_quarter_n << 1;

    let mut i = 0usize;
    while i < quarter_n {
        for v in 0..vectors_per_step {
            let vector_index = i + v * lanes;
            let in_shift = vector_index << 1;
            let k = (v * lanes) & 3;

            let w1_r = F::Vec::load(simd, w, k);
            let w1_i = F::Vec::load(simd, w, k + width4_size);
            let w2_r = F::Vec::load(simd, w, k + width4_size * 2);
            let w2_i = F::Vec::load(simd, w, k + width4_size * 3);
            let w3_r = F::Vec::load(simd, w, k + width4_size * 4);
            let w3_i = F::Vec::load(simd, w, k + width4_size * 5);

            let r1 = F::Vec::load(simd, in_aosoa, in_shift + half_n);
            let i1 = F::Vec::load(simd, in_aosoa, in_shift + half_n + lanes);
            let t1_r = i1.nmadd(w1_i, r1 * w1_r);
            let t1_i = i1.madd(w1_r, r1 * w1_i);

            let r3 = F::Vec::load(simd, in_aosoa, in_shift + three_over_two_n);
            let i3 = F::Vec::load(simd, in_aosoa, in_shift + three_over_two_n + lanes);
            let t3_r = i3.nmadd(w3_i, r3 * w3_r);
            let t3_i = i3.madd(w3_r, r3 * w3_i);

            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

            let r2 = F::Vec::load(simd, in_aosoa, in_shift + n);
            let i2 = F::Vec::load(simd, in_aosoa, in_shift + n + lanes);
            let t2_r = i2.nmadd(w2_i, r2 * w2_r);
            let t2_i = i2.madd(w2_r, r2 * w2_i);

            let r0 = F::Vec::load(simd, in_aosoa, in_shift);
            let i0 = F::Vec::load(simd, in_aosoa, in_shift + lanes);

            let s0_r = r0 + t2_r;
            let s0_i = i0 + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0 - t2_i;

            let out_shift = (i << 3) + k * 2;
            (s0_r + s2_r).store(out_aosoa, out_shift);
            (s0_i + s2_i).store(out_aosoa, out_shift + lanes);
            (s1_r + s3_i).store(out_aosoa, out_shift + 8);
            (s1_i - s3_r).store(out_aosoa, out_shift + 8 + lanes);
            (s0_r - s2_r).store(out_aosoa, out_shift + 16);
            (s0_i - s2_i).store(out_aosoa, out_shift + 16 + lanes);
            (s1_r - s3_i).store(out_aosoa, out_shift + 24);
            (s1_i + s3_r).store(out_aosoa, out_shift + 24 + lanes);
        }
        i += step;
    }
}

/// Stockham DIT radix-4 final pass (AoSoA -> AoS/SoA).
#[inline(always)]
pub(crate) fn radix4_last_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let three_quarter_n = quarter_n * 3;

    let in_offset1 = quarter_n << 1;
    let in_offset2 = half_n << 1;
    let in_offset3 = three_quarter_n << 1;

    let mut j = 0usize;
    let mut w_off = 0usize;
    while j < quarter_n {
        let in_shift = j << 1;

        let w1_r = F::Vec::load(simd, w, w_off);
        let w1_i = F::Vec::load(simd, w, w_off + lanes);
        let r1 = F::Vec::load(simd, in_aosoa, in_shift + in_offset1);
        let i1 = F::Vec::load(simd, in_aosoa, in_shift + in_offset1 + lanes);
        let t1_r = i1.nmadd(w1_i, r1 * w1_r);
        let t1_i = i1.madd(w1_r, r1 * w1_i);

        let w3_r = F::Vec::load(simd, w, w_off + lanes * 4);
        let w3_i = F::Vec::load(simd, w, w_off + lanes * 5);
        let r3 = F::Vec::load(simd, in_aosoa, in_shift + in_offset3);
        let i3 = F::Vec::load(simd, in_aosoa, in_shift + in_offset3 + lanes);
        let t3_r = i3.nmadd(w3_i, r3 * w3_r);
        let t3_i = i3.madd(w3_r, r3 * w3_i);

        let s2_r = t1_r + t3_r;
        let s2_i = t1_i + t3_i;
        let s3_r = t1_r - t3_r;
        let s3_i = t1_i - t3_i;

        let w2_r = F::Vec::load(simd, w, w_off + lanes * 2);
        let w2_i = F::Vec::load(simd, w, w_off + lanes * 3);
        let r2 = F::Vec::load(simd, in_aosoa, in_shift + in_offset2);
        let i2 = F::Vec::load(simd, in_aosoa, in_shift + in_offset2 + lanes);
        let t2_r = i2.nmadd(w2_i, r2 * w2_r);
        let t2_i = i2.madd(w2_r, r2 * w2_i);

        let r0 = F::Vec::load(simd, in_aosoa, in_shift);
        let i0 = F::Vec::load(simd, in_aosoa, in_shift + lanes);
        let s0_r = r0 + t2_r;
        let s0_i = i0 + t2_i;
        let s1_r = r0 - t2_r;
        let s1_i = i0 - t2_i;

        F::Vec::store_complex::<IS_FORWARD>(simd, output, j, s0_r + s2_r, s0_i + s2_i);
        F::Vec::store_complex::<IS_FORWARD>(simd, output, j + half_n, s0_r - s2_r, s0_i - s2_i);
        F::Vec::store_complex::<IS_FORWARD>(simd, output, j + quarter_n, s1_r + s3_i, s1_i - s3_r);
        F::Vec::store_complex::<IS_FORWARD>(
            simd,
            output,
            j + three_quarter_n,
            s1_r - s3_i,
            s1_i + s3_r,
        );

        j += lanes;
        w_off += lanes * 6;
    }
}

/// Shared radix-8 butterfly + 128-bit AoSoA scatter body.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn radix8_butterfly_store_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    x0: (F::Vec, F::Vec),
    x1: (F::Vec, F::Vec),
    x2: (F::Vec, F::Vec),
    x3: (F::Vec, F::Vec),
    x4: (F::Vec, F::Vec),
    x5: (F::Vec, F::Vec),
    x6: (F::Vec, F::Vec),
    x7: (F::Vec, F::Vec),
    inv_sqrt2: F::Vec,
    out_aosoa: &mut [F],
    out_shift: usize,
) {
    let lanes = F::LANES;

    let t0_r = x0.0 + x4.0;
    let t0_i = x0.1 + x4.1;
    let t1_r = x0.0 - x4.0;
    let t1_i = x0.1 - x4.1;

    let t2_r = x2.0 + x6.0;
    let t2_i = x2.1 + x6.1;
    let t3_r = x2.0 - x6.0;
    let t3_i = x2.1 - x6.1;

    let y00_r = t0_r + t2_r;
    let y00_i = t0_i + t2_i;
    let y02_r = t0_r - t2_r;
    let y02_i = t0_i - t2_i;
    let y01_r = t1_r + t3_i;
    let y01_i = t1_i - t3_r;
    let y03_r = t1_r - t3_i;
    let y03_i = t1_i + t3_r;

    let u0_r = x1.0 + x5.0;
    let u0_i = x1.1 + x5.1;
    let u1_r = x1.0 - x5.0;
    let u1_i = x1.1 - x5.1;

    let u2_r = x3.0 + x7.0;
    let u2_i = x3.1 + x7.1;
    let u3_r = x3.0 - x7.0;
    let u3_i = x3.1 - x7.1;

    let y10_r = u0_r + u2_r;
    let y10_i = u0_i + u2_i;
    let y12_r_raw = u0_r - u2_r;
    let y12_i_raw = u0_i - u2_i;
    let y11_r_raw = u1_r + u3_i;
    let y11_i_raw = u1_i - u3_r;
    let y13_r_raw = u1_r - u3_i;
    let y13_i_raw = u1_i + u3_r;

    let y11_r = (y11_r_raw + y11_i_raw) * inv_sqrt2;
    let y11_i = (y11_i_raw - y11_r_raw) * inv_sqrt2;
    let y12_r = y12_i_raw;
    let y12_i = -y12_r_raw;
    let y13_r = (y13_i_raw - y13_r_raw) * inv_sqrt2;
    let y13_i = -(y13_r_raw + y13_i_raw) * inv_sqrt2;

    {
        let il_00 = (y00_r + y10_r).interleave_low(y00_r - y10_r);
        let il_01 = (y01_r + y11_r).interleave_low(y01_r - y11_r);
        let il_02 = (y02_r + y12_r).interleave_low(y02_r - y12_r);
        let il_03 = (y03_r + y13_r).interleave_low(y03_r - y13_r);
        let (r0, r1, r2, r3) = F::Vec::transpose_4x4(simd, il_00, il_01, il_02, il_03);
        r0.store(out_aosoa, out_shift);
        r1.store(out_aosoa, out_shift + 2 * lanes);
        r2.store(out_aosoa, out_shift + 4 * lanes);
        r3.store(out_aosoa, out_shift + 6 * lanes);
    }
    {
        let iu_00 = (y00_r + y10_r).interleave_high(y00_r - y10_r);
        let iu_01 = (y01_r + y11_r).interleave_high(y01_r - y11_r);
        let iu_02 = (y02_r + y12_r).interleave_high(y02_r - y12_r);
        let iu_03 = (y03_r + y13_r).interleave_high(y03_r - y13_r);
        let (r0, r1, r2, r3) = F::Vec::transpose_4x4(simd, iu_00, iu_01, iu_02, iu_03);
        r0.store(out_aosoa, out_shift + 8 * lanes);
        r1.store(out_aosoa, out_shift + 10 * lanes);
        r2.store(out_aosoa, out_shift + 12 * lanes);
        r3.store(out_aosoa, out_shift + 14 * lanes);
    }
    {
        let il_00 = (y00_i + y10_i).interleave_low(y00_i - y10_i);
        let il_01 = (y01_i + y11_i).interleave_low(y01_i - y11_i);
        let il_02 = (y02_i + y12_i).interleave_low(y02_i - y12_i);
        let il_03 = (y03_i + y13_i).interleave_low(y03_i - y13_i);
        let (i0, i1, i2, i3) = F::Vec::transpose_4x4(simd, il_00, il_01, il_02, il_03);
        i0.store(out_aosoa, out_shift + lanes);
        i1.store(out_aosoa, out_shift + 3 * lanes);
        i2.store(out_aosoa, out_shift + 5 * lanes);
        i3.store(out_aosoa, out_shift + 7 * lanes);
    }
    {
        let iu_00 = (y00_i + y10_i).interleave_high(y00_i - y10_i);
        let iu_01 = (y01_i + y11_i).interleave_high(y01_i - y11_i);
        let iu_02 = (y02_i + y12_i).interleave_high(y02_i - y12_i);
        let iu_03 = (y03_i + y13_i).interleave_high(y03_i - y13_i);
        let (i0, i1, i2, i3) = F::Vec::transpose_4x4(simd, iu_00, iu_01, iu_02, iu_03);
        i0.store(out_aosoa, out_shift + 9 * lanes);
        i1.store(out_aosoa, out_shift + 11 * lanes);
        i2.store(out_aosoa, out_shift + 13 * lanes);
        i3.store(out_aosoa, out_shift + 15 * lanes);
    }
}

/// Stockham DIT radix-8 first pass (AoS/SoA -> AoSoA).
#[inline(always)]
pub(crate) fn radix8_first_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let eighth_n = n >> 3;
    let inv_sqrt2 = F::Vec::splat(simd, F::INV_SQRT2);

    let mut j = 0usize;
    while j < eighth_n {
        let x0 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j);
        let x1 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + eighth_n);
        let x2 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + 2 * eighth_n);
        let x3 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + 3 * eighth_n);
        let x4 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + 4 * eighth_n);
        let x5 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + 5 * eighth_n);
        let x6 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + 6 * eighth_n);
        let x7 = F::Vec::load_complex::<IS_FORWARD>(simd, input, j + 7 * eighth_n);

        radix8_butterfly_store_aosoa(
            simd,
            x0,
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            inv_sqrt2,
            out_aosoa,
            j << 4,
        );
        j += lanes;
    }
}

/// Stockham DIT radix-8 first pass (AoSoA -> AoSoA, forward only, for hybrid micro-FFTs).
#[inline(always)]
pub(crate) fn radix8_first_pass_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let eighth_n = n >> 3;
    let step = eighth_n << 1;
    let inv_sqrt2 = F::Vec::splat(simd, F::INV_SQRT2);

    let mut j = 0usize;
    while j < eighth_n {
        let b = j << 1;
        let load = |arm: usize| -> (F::Vec, F::Vec) {
            let off = b + arm * step;
            (
                F::Vec::load(simd, in_aosoa, off),
                F::Vec::load(simd, in_aosoa, off + lanes),
            )
        };
        radix8_butterfly_store_aosoa(
            simd,
            load(0),
            load(1),
            load(2),
            load(3),
            load(4),
            load(5),
            load(6),
            load(7),
            inv_sqrt2,
            out_aosoa,
            j << 4,
        );
        j += lanes;
    }
}

/// Cooley-Tukey DIF radix-4 first pass (AoS/SoA -> AoSoA).
#[inline(always)]
pub(crate) fn radix4_first_pass_dif_fused_aosoa<
    const IS_FORWARD: bool,
    S: Simd,
    F: FloatSimd<S>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let three_quarter_n = quarter_n + half_n;

    let out_offset1 = quarter_n << 1;
    let out_offset2 = n;
    let out_offset3 = out_offset1 + out_offset2;

    let mut i = 0usize;
    while i < quarter_n {
        let w_shift = i * 6;
        let out_shift = i << 1;

        let (r0, i0) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i);
        let (r2, i2) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i + half_n);
        let t0_r = r0 + r2;
        let t0_i = i0 + i2;
        let t1_r = r0 - r2;
        let t1_i = i0 - i2;

        let (r1, i1) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i + quarter_n);
        let (r3, i3) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i + three_quarter_n);
        let t2_r = r1 + r3;
        let t2_i = i1 + i3;
        let t3_r = r1 - r3;
        let t3_i = i1 - i3;

        (t0_r + t2_r).store(out_aosoa, out_shift);
        (t0_i + t2_i).store(out_aosoa, out_shift + lanes);

        let y2_r = t0_r - t2_r;
        let y2_i = t0_i - t2_i;
        let w2_r = F::Vec::load(simd, w, w_shift + lanes * 2);
        let w2_i = F::Vec::load(simd, w, w_shift + lanes * 3);
        y2_i.nmadd(w2_i, y2_r * w2_r)
            .store(out_aosoa, out_shift + out_offset2);
        y2_i.madd(w2_r, y2_r * w2_i)
            .store(out_aosoa, out_shift + out_offset2 + lanes);

        let y1_r = t1_r + t3_i;
        let y1_i = t1_i - t3_r;
        let w1_r = F::Vec::load(simd, w, w_shift);
        let w1_i = F::Vec::load(simd, w, w_shift + lanes);
        y1_i.nmadd(w1_i, y1_r * w1_r)
            .store(out_aosoa, out_shift + out_offset1);
        y1_i.madd(w1_r, y1_r * w1_i)
            .store(out_aosoa, out_shift + out_offset1 + lanes);

        let y3_r = t1_r - t3_i;
        let y3_i = t1_i + t3_r;
        let w3_r = F::Vec::load(simd, w, w_shift + lanes * 4);
        let w3_i = F::Vec::load(simd, w, w_shift + lanes * 5);
        y3_i.nmadd(w3_i, y3_r * w3_r)
            .store(out_aosoa, out_shift + out_offset3);
        y3_i.madd(w3_r, y3_r * w3_i)
            .store(out_aosoa, out_shift + out_offset3 + lanes);

        i += lanes;
    }
}

/// One in-place Cooley-Tukey DIF radix-4 block on AoSoA data.
#[inline(always)]
fn radix4_dif_aosoa_block<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    width: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let offset1 = width << 1;
    let offset2 = width << 2;
    let offset3 = offset1 + offset2;

    let mut i = 0usize;
    while i < width {
        let w_shift = i * 6;
        let data_shift = i << 1;

        let r0 = F::Vec::load(simd, workspace, data_shift);
        let i0 = F::Vec::load(simd, workspace, data_shift + lanes);
        let r2 = F::Vec::load(simd, workspace, data_shift + offset2);
        let i2 = F::Vec::load(simd, workspace, data_shift + offset2 + lanes);
        let t0_r = r0 + r2;
        let t0_i = i0 + i2;
        let t1_r = r0 - r2;
        let t1_i = i0 - i2;

        let r1 = F::Vec::load(simd, workspace, data_shift + offset1);
        let i1 = F::Vec::load(simd, workspace, data_shift + offset1 + lanes);
        let r3 = F::Vec::load(simd, workspace, data_shift + offset3);
        let i3 = F::Vec::load(simd, workspace, data_shift + offset3 + lanes);
        let t2_r = r1 + r3;
        let t2_i = i1 + i3;
        let t3_r = r1 - r3;
        let t3_i = i1 - i3;

        (t0_r + t2_r).store(workspace, data_shift);
        (t0_i + t2_i).store(workspace, data_shift + lanes);

        let y2_r = t0_r - t2_r;
        let y2_i = t0_i - t2_i;
        let w2_r = F::Vec::load(simd, w, w_shift + lanes * 2);
        let w2_i = F::Vec::load(simd, w, w_shift + lanes * 3);
        y2_i.nmadd(w2_i, y2_r * w2_r)
            .store(workspace, data_shift + offset2);
        y2_i.madd(w2_r, y2_r * w2_i)
            .store(workspace, data_shift + offset2 + lanes);

        let y1_r = t1_r + t3_i;
        let y1_i = t1_i - t3_r;
        let w1_r = F::Vec::load(simd, w, w_shift);
        let w1_i = F::Vec::load(simd, w, w_shift + lanes);
        y1_i.nmadd(w1_i, y1_r * w1_r)
            .store(workspace, data_shift + offset1);
        y1_i.madd(w1_r, y1_r * w1_i)
            .store(workspace, data_shift + offset1 + lanes);

        let y3_r = t1_r - t3_i;
        let y3_i = t1_i + t3_r;
        let w3_r = F::Vec::load(simd, w, w_shift + lanes * 4);
        let w3_i = F::Vec::load(simd, w, w_shift + lanes * 5);
        y3_i.nmadd(w3_i, y3_r * w3_r)
            .store(workspace, data_shift + offset3);
        y3_i.madd(w3_r, y3_r * w3_i)
            .store(workspace, data_shift + offset3 + lanes);

        i += lanes;
    }
}

/// Depth-first macro Cooley-Tukey DIF traversal (keeps descendants cache-resident).
pub(crate) fn radix4_dif_aosoa_depth_first<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    stages: &[MacroTwiddleStage],
) {
    let sub_n = width << 2;
    if stages.len() == 1 {
        let mut block = 0usize;
        while block < n {
            radix4_dif_aosoa_block(simd, &mut workspace[(block << 1)..], width, w);
            block += sub_n;
        }
        return;
    }

    let next_width = width >> 2;
    let next_w = &w[stages[0].w_stride..];
    let mut block = 0usize;
    while block < n {
        let block_ws = &mut workspace[(block << 1)..((block + sub_n) << 1)];
        radix4_dif_aosoa_block(simd, block_ws, width, w);
        radix4_dif_aosoa_depth_first(simd, block_ws, sub_n, next_width, next_w, &stages[1..]);
        block += sub_n;
    }
}
