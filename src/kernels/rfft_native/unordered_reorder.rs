// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Exact bidirectional conversion between `Rfft` opaque unordered spectra (`N` floats)
//! and ordered Hermitian spectra (`N / 2 + 1` complex bins, AoS or SoA).
//!
//! Handles both:
//! - Native `radf4_last_unordered` layout (`last_lanes = V::LANES`, `order >= 4`)
//! - Fallback contiguous SoA layout (`[DC, Nyq, re[1..N/2], im[1..N/2]]`, `layout_id == 0`)

use crate::simd::ComplexSlot;
use crate::types::{Complex, Float};

/// Convert native unordered spectrum (`1 << order` floats) to ordered Hermitian AoS (`N / 2 + 1`).
pub(crate) fn native_unordered_to_ordered_aos<F: Float, T: ComplexSlot<F>>(
    order: usize,
    last_lanes: usize,
    unordered: &[F],
    output: &mut [T],
) {
    let n = 1usize << order;
    let m = n / 4;
    let half_m = m / 2;
    let w = last_lanes;
    let n_vec = (half_m - 1) / w;
    let vec_end = 4 + n_vec * 8 * w;

    let u = &unordered[..n];
    let out = &mut output[..=2 * m];

    // k = 0 -> DC, Nyquist, X[N/4]
    out[0] = T::from_complex(Complex::new(u[0], F::ZERO));
    out[2 * m] = T::from_complex(Complex::new(u[1], F::ZERO));
    out[m] = T::from_complex(Complex::new(u[2], u[3]));

    // Vectorized bulk: blocks of 8 * w floats [o0r, o0i, o3r, o3i, o1r, o1i, o2r, o2i]
    for (b, ub) in u[4..vec_end].chunks_exact(8 * w).enumerate() {
        let k = 1 + b * w;
        let (o0r, rest) = ub.split_at(w);
        let (o0i, rest) = rest.split_at(w);
        let (o3r, rest) = rest.split_at(w);
        let (o3i, rest) = rest.split_at(w);
        let (o1r, rest) = rest.split_at(w);
        let (o1i, rest) = rest.split_at(w);
        let (o2r, o2i) = rest.split_at(w);

        for j in 0..w {
            let kj = k + j;
            out[kj] = T::from_complex(Complex::new(o0r[j], o0i[j]));
            out[2 * m - kj] = T::from_complex(Complex::new(o3r[j], o3i[j]));
            out[m - kj] = T::from_complex(Complex::new(o1r[j], o1i[j]));
            out[m + kj] = T::from_complex(Complex::new(o2r[j], o2i[j]));
        }
    }

    // Scalar tail: k = half_m followed by (y0, y1, y2, y3) AoS quadruples
    let tail = &u[vec_end..n];
    out[half_m] = T::from_complex(Complex::new(tail[0], tail[1]));
    out[m + half_m] = T::from_complex(Complex::new(tail[2], tail[3]));
    for (k, src8) in (1 + n_vec * w..half_m).zip(tail[4..].as_chunks::<8>().0.iter()) {
        out[k] = T::from_complex(Complex::new(src8[0], src8[1]));
        out[m - k] = T::from_complex(Complex::new(src8[2], src8[3]));
        out[m + k] = T::from_complex(Complex::new(src8[4], src8[5]));
        out[2 * m - k] = T::from_complex(Complex::new(src8[6], src8[7]));
    }
}

/// Convert ordered Hermitian AoS spectrum (`N / 2 + 1`) to native unordered layout (`1 << order`).
pub(crate) fn native_ordered_aos_to_unordered<F: Float, T: ComplexSlot<F>>(
    order: usize,
    last_lanes: usize,
    input: &[T],
    unordered: &mut [F],
) {
    let n = 1usize << order;
    let m = n / 4;
    let half_m = m / 2;
    let w = last_lanes;
    let n_vec = (half_m - 1) / w;
    let vec_end = 4 + n_vec * 8 * w;

    let inp = &input[..=2 * m];
    let u = &mut unordered[..n];

    // k = 0 -> DC, Nyquist, X[N/4]
    u[0] = inp[0].to_complex().re;
    u[1] = inp[2 * m].to_complex().re;
    u[2] = inp[m].to_complex().re;
    u[3] = inp[m].to_complex().im;

    // Vectorized bulk
    for (b, ub) in u[4..vec_end].chunks_exact_mut(8 * w).enumerate() {
        let k = 1 + b * w;
        let (o0r, rest) = ub.split_at_mut(w);
        let (o0i, rest) = rest.split_at_mut(w);
        let (o3r, rest) = rest.split_at_mut(w);
        let (o3i, rest) = rest.split_at_mut(w);
        let (o1r, rest) = rest.split_at_mut(w);
        let (o1i, rest) = rest.split_at_mut(w);
        let (o2r, o2i) = rest.split_at_mut(w);

        for j in 0..w {
            let kj = k + j;
            let y0 = inp[kj].to_complex();
            let y3 = inp[2 * m - kj].to_complex();
            let y1 = inp[m - kj].to_complex();
            let y2 = inp[m + kj].to_complex();
            o0r[j] = y0.re;
            o0i[j] = y0.im;
            o3r[j] = y3.re;
            o3i[j] = y3.im;
            o1r[j] = y1.re;
            o1i[j] = y1.im;
            o2r[j] = y2.re;
            o2i[j] = y2.im;
        }
    }

    // Scalar tail
    let tail = &mut u[vec_end..n];
    tail[0] = inp[half_m].to_complex().re;
    tail[1] = inp[half_m].to_complex().im;
    tail[2] = inp[m + half_m].to_complex().re;
    tail[3] = inp[m + half_m].to_complex().im;
    for (k, dst8) in (1 + n_vec * w..half_m).zip(tail[4..].as_chunks_mut::<8>().0.iter_mut()) {
        let y0 = inp[k].to_complex();
        let y1 = inp[m - k].to_complex();
        let y2 = inp[m + k].to_complex();
        let y3 = inp[2 * m - k].to_complex();
        dst8[0] = y0.re;
        dst8[1] = y0.im;
        dst8[2] = y1.re;
        dst8[3] = y1.im;
        dst8[4] = y2.re;
        dst8[5] = y2.im;
        dst8[6] = y3.re;
        dst8[7] = y3.im;
    }
}

/// Convert native unordered spectrum (`1 << order` floats) to ordered Hermitian SoA (`N / 2 + 1`).
pub(crate) fn native_unordered_to_ordered_soa<F: Float>(
    order: usize,
    last_lanes: usize,
    unordered: &[F],
    out_re: &mut [F],
    out_im: &mut [F],
) {
    let n = 1usize << order;
    let m = n / 4;
    let half_m = m / 2;
    let w = last_lanes;
    let n_vec = (half_m - 1) / w;
    let vec_end = 4 + n_vec * 8 * w;

    let u = &unordered[..n];
    let ore = &mut out_re[..=2 * m];
    let oim = &mut out_im[..=2 * m];

    ore[0] = u[0];
    oim[0] = F::ZERO;
    ore[2 * m] = u[1];
    oim[2 * m] = F::ZERO;
    ore[m] = u[2];
    oim[m] = u[3];

    for (b, ub) in u[4..vec_end].chunks_exact(8 * w).enumerate() {
        let k = 1 + b * w;
        let (o0r, rest) = ub.split_at(w);
        let (o0i, rest) = rest.split_at(w);
        let (o3r, rest) = rest.split_at(w);
        let (o3i, rest) = rest.split_at(w);
        let (o1r, rest) = rest.split_at(w);
        let (o1i, rest) = rest.split_at(w);
        let (o2r, o2i) = rest.split_at(w);

        for j in 0..w {
            let kj = k + j;
            ore[kj] = o0r[j];
            oim[kj] = o0i[j];
            ore[2 * m - kj] = o3r[j];
            oim[2 * m - kj] = o3i[j];
            ore[m - kj] = o1r[j];
            oim[m - kj] = o1i[j];
            ore[m + kj] = o2r[j];
            oim[m + kj] = o2i[j];
        }
    }

    let tail = &u[vec_end..n];
    ore[half_m] = tail[0];
    oim[half_m] = tail[1];
    ore[m + half_m] = tail[2];
    oim[m + half_m] = tail[3];
    for (k, src8) in (1 + n_vec * w..half_m).zip(tail[4..].as_chunks::<8>().0.iter()) {
        ore[k] = src8[0];
        oim[k] = src8[1];
        ore[m - k] = src8[2];
        oim[m - k] = src8[3];
        ore[m + k] = src8[4];
        oim[m + k] = src8[5];
        ore[2 * m - k] = src8[6];
        oim[2 * m - k] = src8[7];
    }
}

/// Convert ordered Hermitian SoA spectrum (`N / 2 + 1`) to native unordered layout (`1 << order`).
pub(crate) fn native_ordered_soa_to_unordered<F: Float>(
    order: usize,
    last_lanes: usize,
    in_re: &[F],
    in_im: &[F],
    unordered: &mut [F],
) {
    let n = 1usize << order;
    let m = n / 4;
    let half_m = m / 2;
    let w = last_lanes;
    let n_vec = (half_m - 1) / w;
    let vec_end = 4 + n_vec * 8 * w;

    let ire = &in_re[..=2 * m];
    let iim = &in_im[..=2 * m];
    let u = &mut unordered[..n];

    u[0] = ire[0];
    u[1] = ire[2 * m];
    u[2] = ire[m];
    u[3] = iim[m];

    for (b, ub) in u[4..vec_end].chunks_exact_mut(8 * w).enumerate() {
        let k = 1 + b * w;
        let (o0r, rest) = ub.split_at_mut(w);
        let (o0i, rest) = rest.split_at_mut(w);
        let (o3r, rest) = rest.split_at_mut(w);
        let (o3i, rest) = rest.split_at_mut(w);
        let (o1r, rest) = rest.split_at_mut(w);
        let (o1i, rest) = rest.split_at_mut(w);
        let (o2r, o2i) = rest.split_at_mut(w);

        for j in 0..w {
            let kj = k + j;
            o0r[j] = ire[kj];
            o0i[j] = iim[kj];
            o3r[j] = ire[2 * m - kj];
            o3i[j] = iim[2 * m - kj];
            o1r[j] = ire[m - kj];
            o1i[j] = iim[m - kj];
            o2r[j] = ire[m + kj];
            o2i[j] = iim[m + kj];
        }
    }

    let tail = &mut u[vec_end..n];
    tail[0] = ire[half_m];
    tail[1] = iim[half_m];
    tail[2] = ire[m + half_m];
    tail[3] = iim[m + half_m];
    for (k, dst8) in (1 + n_vec * w..half_m).zip(tail[4..].as_chunks_mut::<8>().0.iter_mut()) {
        dst8[0] = ire[k];
        dst8[1] = iim[k];
        dst8[2] = ire[m - k];
        dst8[3] = iim[m - k];
        dst8[4] = ire[m + k];
        dst8[5] = iim[m + k];
        dst8[6] = ire[2 * m - k];
        dst8[7] = iim[2 * m - k];
    }
}

/// Convert fallback unordered layout `[DC, Nyq, re[1..N/2], im[1..N/2]]` to ordered AoS (`N/2+1`).
pub(crate) fn fallback_unordered_to_ordered_aos<F: Float, T: ComplexSlot<F>>(
    n: usize,
    unordered: &[F],
    output: &mut [T],
) {
    let cfft_size = n / 2;
    let half = cfft_size - 1;
    let u = &unordered[..n];
    let out = &mut output[..=cfft_size];
    out[0] = T::from_complex(Complex::new(u[0], F::ZERO));
    out[cfft_size] = T::from_complex(Complex::new(u[1], F::ZERO));
    if half > 0 {
        let (ure, uim) = u[2..n].split_at(half);
        for ((dst, &r), &i) in out[1..cfft_size].iter_mut().zip(ure).zip(uim) {
            *dst = T::from_complex(Complex::new(r, i));
        }
    }
}

/// Convert ordered AoS (`N/2+1`) to fallback unordered layout `[DC, Nyq, re[1..N/2], im[1..N/2]]`.
pub(crate) fn fallback_ordered_aos_to_unordered<F: Float, T: ComplexSlot<F>>(
    n: usize,
    input: &[T],
    unordered: &mut [F],
) {
    let cfft_size = n / 2;
    let half = cfft_size - 1;
    let inp = &input[..=cfft_size];
    let u = &mut unordered[..n];
    u[0] = inp[0].to_complex().re;
    u[1] = inp[cfft_size].to_complex().re;
    if half > 0 {
        let (ure, uim) = u[2..n].split_at_mut(half);
        for ((c, r), i) in inp[1..cfft_size].iter().zip(ure).zip(uim) {
            let c = c.to_complex();
            *r = c.re;
            *i = c.im;
        }
    }
}

/// Convert fallback unordered layout `[DC, Nyq, re[1..N/2], im[1..N/2]]` to ordered SoA (`N/2+1`).
pub(crate) fn fallback_unordered_to_ordered_soa<F: Float>(
    n: usize,
    unordered: &[F],
    out_re: &mut [F],
    out_im: &mut [F],
) {
    let cfft_size = n / 2;
    let half = cfft_size - 1;
    let u = &unordered[..n];
    out_re[0] = u[0];
    out_im[0] = F::ZERO;
    out_re[cfft_size] = u[1];
    out_im[cfft_size] = F::ZERO;
    if half > 0 {
        out_re[1..cfft_size].copy_from_slice(&u[2..2 + half]);
        out_im[1..cfft_size].copy_from_slice(&u[2 + half..n]);
    }
}

/// Convert ordered SoA (`N/2+1`) to fallback unordered layout `[DC, Nyq, re[1..N/2], im[1..N/2]]`.
pub(crate) fn fallback_ordered_soa_to_unordered<F: Float>(
    n: usize,
    in_re: &[F],
    in_im: &[F],
    unordered: &mut [F],
) {
    let cfft_size = n / 2;
    let half = cfft_size - 1;
    let u = &mut unordered[..n];
    u[0] = in_re[0];
    u[1] = in_re[cfft_size];
    if half > 0 {
        u[2..2 + half].copy_from_slice(&in_re[1..cfft_size]);
        u[2 + half..n].copy_from_slice(&in_im[1..cfft_size]);
    }
}
