// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

//! Sub-ULP twiddle factor generation using double-double arithmetic and first-octant anchors.
//! Direct port of `zldsp_fft_common_twiddle.hpp`.

use alloc::vec;
use alloc::vec::Vec;

use crate::plan::constants::{
    Anchor, DoubleDouble, K_ANCHORS, K_COS_RESIDUAL, K_SIN_RESIDUAL, K_TAU,
};
use crate::types::Float;

#[derive(Copy, Clone, Debug)]
pub(crate) struct Pair<F> {
    pub c: F,
    pub s: F,
}

/// Exact TwoSum (Ogita, Rump & Oishi, 2005).
#[inline(always)]
fn two_sum(a: f64, b: f64) -> DoubleDouble {
    let hi = a + b;
    let v = hi - a;
    DoubleDouble::new(hi, (a - (hi - v)) + (b - v))
}

/// FastTwoSum; requires `|hi| >= |lo|`.
#[inline(always)]
fn normalize(hi: f64, lo: f64) -> DoubleDouble {
    let sum = hi + lo;
    DoubleDouble::new(sum, lo - (sum - hi))
}

#[inline(always)]
fn dd_add(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    let sum = two_sum(a.hi, b.hi);
    normalize(sum.hi, sum.lo + (a.lo + b.lo))
}

#[inline(always)]
fn dd_neg(a: DoubleDouble) -> DoubleDouble {
    DoubleDouble::new(-a.hi, -a.lo)
}

/// Exact TwoProduct using Dekker split (`2^27 + 1`) — pure safe IEEE-754, no FMA needed.
#[inline(always)]
fn dd_product(a: f64, b: f64) -> DoubleDouble {
    let hi = a * b;
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1 = 0x1.0000002p+27
    let ac = SPLITTER * a;
    let bc = SPLITTER * b;
    let ah = ac - (ac - a);
    let bh = bc - (bc - b);
    let al = a - ah;
    let bl = b - bh;
    let lo = ((ah * bh - hi) + ah * bl + al * bh) + al * bl;
    DoubleDouble::new(hi, lo)
}

#[inline(always)]
fn dd_mul(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    let p = dd_product(a.hi, b.hi);
    let tail = ((a.lo * b.lo + a.hi * b.lo) + a.lo * b.hi) + p.lo;
    normalize(p.hi, tail)
}

/// Exact `ldexp(1.0, exp)` for negative/non-positive powers of two in `no_std`.
#[inline(always)]
fn pow2_neg(order: u32) -> f64 {
    // IEEE-754 f64 exponent bias is 1023.
    let exp_bits = (1023i64 - order as i64) as u64;
    f64::from_bits(exp_bits << 52)
}

#[inline(always)]
pub(crate) fn rfft_weights_anchor<F: Float>(a: Anchor) -> Pair<F> {
    if F::IS_F32 {
        Pair {
            c: F::from_f64(0.5 * a.c.hi),
            s: F::from_f64(0.5 * (1.0 + a.s.hi)),
        }
    } else {
        let sum = normalize(1.0, a.s.hi);
        let shifted = normalize(sum.hi, sum.lo + a.s.lo);
        Pair {
            c: F::from_f64(0.5 * a.c.hi),
            s: F::from_f64(0.5 * shifted.hi),
        }
    }
}

pub(crate) struct SplitTable {
    order: u32,
    shift: u32,
    mask: usize,
    fine_offset: usize,
    turns_scale: f64,
    anchors: Vec<Anchor>,
}

impl SplitTable {
    /// `n` is a power of two >= 4; `last <= n / 8`.
    pub(crate) fn new(n: usize, last: usize, float_lookup: bool) -> Self {
        debug_assert!(n >= 4 && n.is_power_of_two() && last <= n / 8);
        let order = n.trailing_zeros();
        let shift = if order > 3 { (order - 3) / 2 } else { 0 };
        let mask = (1usize << shift) - 1;
        let fine_offset = (last >> shift) + 1;
        let turns_scale = pow2_neg(order);

        let mut table = Self {
            order,
            shift,
            mask,
            fine_offset,
            turns_scale,
            anchors: Vec::new(),
        };

        if float_lookup && order <= 10 {
            return table;
        }

        let fine_count = mask.min(last) + 1;
        let mut anchors = Vec::with_capacity(fine_offset + fine_count);
        for q in 0..fine_offset {
            anchors.push(table.compute_anchor(q << shift));
        }
        for r in 0..fine_count {
            anchors.push(table.compute_anchor(r));
        }
        table.anchors = anchors;
        table
    }

    #[inline(always)]
    fn compute_anchor(&self, index: usize) -> Anchor {
        let coarse_shift = self.order.saturating_sub(10);
        let expand_shift = 10u32.saturating_sub(self.order);
        let a = K_ANCHORS[(index >> coarse_shift) << expand_shift];
        let residual = index & ((1usize << coarse_shift) - 1);
        if residual == 0 {
            return a;
        }
        let u = (residual as f64) * self.turns_scale;
        let t = dd_mul(DoubleDouble::new(u, 0.0), K_TAU);
        let z = dd_mul(t, t);
        let mut ps = K_SIN_RESIDUAL[4];
        let mut pc = K_COS_RESIDUAL[4];
        for j in (0..4).rev() {
            ps = dd_add(dd_mul(z, ps), K_SIN_RESIDUAL[j]);
            pc = dd_add(dd_mul(z, pc), K_COS_RESIDUAL[j]);
        }
        let s = dd_add(t, dd_mul(dd_mul(t, z), ps));
        let c = dd_add(DoubleDouble::new(1.0, 0.0), dd_mul(z, pc));
        Anchor {
            c: dd_add(dd_mul(a.c, c), dd_neg(dd_mul(a.s, s))),
            s: dd_add(dd_mul(a.s, c), dd_mul(a.c, s)),
        }
    }

    #[inline(always)]
    pub(crate) fn octant_anchor<F: Float>(&self, index: usize) -> Anchor {
        if F::IS_F32 {
            if self.order <= 10 {
                let a = K_ANCHORS[index << (10 - self.order)];
                return Anchor {
                    c: DoubleDouble::new(a.c.hi, 0.0),
                    s: DoubleDouble::new(a.s.hi, 0.0),
                };
            }
            let a = self.anchors[index >> self.shift];
            let b = self.anchors[self.fine_offset + (index & self.mask)];
            Anchor {
                c: DoubleDouble::new(a.c.hi * b.c.hi - a.s.hi * b.s.hi, 0.0),
                s: DoubleDouble::new(a.s.hi * b.c.hi + a.c.hi * b.s.hi, 0.0),
            }
        } else {
            let a = self.anchors[index >> self.shift];
            let b = self.anchors[self.fine_offset + (index & self.mask)];
            if (index & self.mask) == 0 {
                return a;
            }
            if (index >> self.shift) == 0 {
                return b;
            }
            Anchor {
                c: dd_add(dd_mul(a.c, b.c), dd_neg(dd_mul(a.s, b.s))),
                s: dd_add(dd_mul(a.s, b.c), dd_mul(a.c, b.s)),
            }
        }
    }
}

/// Call `write(m, k, p)` for forward radix-4 root at `(m + 1) * k`, `m in 0..3`.
pub(crate) fn generate_radix4<F: Float, W: FnMut(usize, usize, Pair<F>)>(n: usize, mut write: W) {
    let quarter = n / 4;
    let half_n = n / 2;
    let last = n / 8;
    let table = SplitTable::new(n, last, F::IS_F32);

    let mut emit = |index: usize, p: Pair<F>| {
        if index < quarter {
            write(0, index, p);
        }
        if index < half_n && (index & 1) == 0 {
            write(1, index / 2, p);
        }
        if index.is_multiple_of(3) {
            write(2, index / 3, p);
        }
    };

    for k in 0..=last {
        let a = table.octant_anchor::<F>(k);
        let p = Pair {
            c: F::from_f64(a.c.hi),
            s: F::from_f64(a.s.hi),
        };
        emit(k, Pair { c: p.c, s: -p.s });
        emit(quarter + k, Pair { c: -p.s, s: -p.c });
        emit(half_n + k, Pair { c: -p.c, s: p.s });
        if k != 0 && k != last {
            emit(quarter - k, Pair { c: p.s, s: -p.c });
            emit(half_n - k, Pair { c: -p.c, s: -p.s });
            emit(3 * quarter - k, Pair { c: -p.s, s: p.c });
        }
    }
}

/// Generate twiddle factors for hard-coded order 4 (60+60) or order 5 (120+120).
pub(crate) fn generate_order_4_5_w<F: Float>(order: usize) -> Vec<F> {
    let w_size = if order == 4 { 60 } else { 120 };
    let mut w = vec![F::ZERO; w_size * 2];
    let mut offset = 0usize;
    let mut width = if order == 4 { 4 } else { 8 };
    for _ in 0..2 {
        generate_radix4::<F, _>(width << 2, |m, k, p| {
            w[offset + m * width + k] = p.c;
            w[w_size + offset + m * width + k] = p.s;
        });
        offset += 3 * width;
        width <<= 2;
    }
    w
}

/// Emit dense radix-4 twiddles directly into SIMD-lane blocks.
pub(crate) fn generate_dense_radix4_w<F: Float>(width: usize, lanes: usize, w: &mut [F]) {
    generate_radix4::<F, _>(width << 2, |m, k, p| {
        let offset = (k / lanes) * 6 * lanes + 2 * m * lanes + (k % lanes);
        w[offset] = p.c;
        w[offset + lanes] = p.s;
    });
    // Repeat small stages to fill SIMD lanes.
    for k in width..lanes {
        for m in 0..3 {
            let src_k = k & (width - 1);
            w[2 * m * lanes + k] = w[2 * m * lanes + src_k];
            w[(2 * m + 1) * lanes + k] = w[(2 * m + 1) * lanes + src_k];
        }
    }
}

/// Exact forward unit root `exp(-2*pi*i * idx / n)` via 8-octant symmetry of `SplitTable`.
#[inline(always)]
pub(crate) fn octant_root_pub<F: Float>(table: &SplitTable, n: usize, idx: usize) -> Pair<F> {
    octant_root::<F>(table, n, idx)
}

/// Exact forward unit root `exp(-2*pi*i * idx / n)` via 8-octant symmetry of `SplitTable`.
#[inline(always)]
fn octant_root<F: Float>(table: &SplitTable, n: usize, idx: usize) -> Pair<F> {
    let idx = idx & (n - 1);
    let oct = n >> 3;
    let q = idx / oct;
    let r = idx - q * oct;
    let a = if (q & 1) == 0 {
        table.octant_anchor::<F>(r)
    } else {
        table.octant_anchor::<F>(oct - r)
    };
    let c = F::from_f64(a.c.hi);
    let s = F::from_f64(a.s.hi);
    match q {
        0 => Pair { c, s: -s },
        1 => Pair { c: s, s: -c },
        2 => Pair { c: -s, s: -c },
        3 => Pair { c: -c, s: -s },
        4 => Pair { c: -c, s },
        5 => Pair { c: -s, s: c },
        6 => Pair { c: s, s: c },
        _ => Pair { c, s },
    }
}

/// Emit dense radix-8 twiddles (`W_1..W_7`) directly into SIMD-lane blocks (`14 * lanes` per block).
/// Requires `width >= lanes` and `width.is_power_of_two()`.
pub(crate) fn generate_dense_radix8_w<F: Float>(width: usize, lanes: usize, w: &mut [F]) {
    let n = width << 3;
    let table = SplitTable::new(n, width, F::IS_F32);
    for k in 0..width {
        let base = (k / lanes) * 14 * lanes + (k % lanes);
        for m in 0..7 {
            let p = octant_root::<F>(&table, n, (m + 1) * k);
            let off = base + 2 * m * lanes;
            w[off] = p.c;
            w[off + lanes] = p.s;
        }
    }
}

/// Generate RFFT pre/post-processing twiddle weights packed by SIMD block width.
pub(crate) fn generate_rfft_pre_post_w<F: Float>(cfft_order: usize, max_lanes: usize) -> Vec<F> {
    let lanes = rfft_lanes_for_order(cfft_order, max_lanes);
    let cfft_size = 1usize << cfft_order;
    let rfft_size = cfft_size << 1;
    let num_elements = cfft_size / 2;
    if num_elements == 0 {
        return Vec::new();
    }
    let num_blocks = num_elements.div_ceil(lanes);
    let mut w = vec![F::ZERO; num_blocks * lanes * 2];

    let mut write = |index: usize, p: Pair<F>| {
        let i = index - 1;
        let offset = i + (i & 0usize.wrapping_sub(lanes));
        w[offset] = p.c;
        w[offset + lanes] = p.s;
    };

    let roots = SplitTable::new(rfft_size, num_elements / 2, F::IS_F32);
    for k in 0..=(num_elements / 2) {
        let a = roots.octant_anchor::<F>(k);
        if k != 0 {
            write(k, rfft_weights_anchor::<F>(a));
        }
        if k != num_elements - k {
            write(
                num_elements - k,
                rfft_weights_anchor::<F>(Anchor { c: a.s, s: a.c }),
            );
        }
    }
    for k in (num_elements + 1)..=(num_blocks * lanes) {
        write(
            k,
            Pair {
                c: F::ZERO,
                s: F::HALF,
            },
        );
    }
    w
}

/// Generate `k = 0`-aligned RFFT post-processing twiddles packed by SIMD block width
/// (`k in 0..cfft_size/2`) for fused Stockham last-pass RFFT unpack.
pub(crate) fn generate_rfft_fused_w<F: Float>(cfft_order: usize, lanes: usize) -> Vec<F> {
    let cfft_size = 1usize << cfft_order;
    let rfft_size = cfft_size << 1;
    let num_elements = cfft_size / 2;
    if num_elements < lanes {
        return Vec::new();
    }
    let mut w = vec![F::ZERO; num_elements * 2];

    let mut write = |k: usize, p: Pair<F>| {
        let block = k / lanes;
        let lane = k % lanes;
        let offset = block * 2 * lanes + lane;
        w[offset] = p.c;
        w[offset + lanes] = p.s;
    };

    let roots = SplitTable::new(rfft_size, num_elements / 2, F::IS_F32);
    for k in 1..=(num_elements / 2) {
        let a = roots.octant_anchor::<F>(k);
        write(k, rfft_weights_anchor::<F>(a));
        if k != num_elements - k {
            write(
                num_elements - k,
                rfft_weights_anchor::<F>(Anchor { c: a.s, s: a.c }),
            );
        }
    }
    w
}

/// Active SIMD lane width for RFFT pre/post loops (matches `dispatch_rfft_tag`).
#[inline(always)]
pub(crate) fn rfft_lanes_for_order(cfft_order: usize, max_lanes: usize) -> usize {
    match cfft_order {
        0 | 1 => 1,
        2 => 2.min(max_lanes),
        3 => 4.min(max_lanes),
        _ => max_lanes,
    }
}

/// Generate 16x16 twiddle table (`W_256^(n2 * k1)`, `k1_block in 0..2`, `n2 in 1..16`, 8 lanes)
/// for the zero-spill 256-bit `order = 8` (`N = 256`, `f32x8`) L1 codelet (`480` scalars).
pub(crate) fn generate_order8_16x16_w<F: Float>() -> Vec<F> {
    let mut w = vec![F::ZERO; 2 * 15 * 16];
    for k1_block in 0..2usize {
        let p0 = k1_block * 8;
        for n2 in 1..16usize {
            let base = (k1_block * 15 + (n2 - 1)) * 16;
            for j in 0..8usize {
                let idx = (n2 * (p0 + j)) & 255;
                let q = idx >> 6;
                let r = idx & 63;
                let (ca, sa) = if r <= 32 {
                    let a = K_ANCHORS[r << 2];
                    (a.c.hi, a.s.hi)
                } else {
                    let a = K_ANCHORS[(64 - r) << 2];
                    (a.s.hi, a.c.hi)
                };
                let (c, s) = match q {
                    0 => (ca, sa),
                    1 => (-sa, ca),
                    2 => (-ca, -sa),
                    _ => (sa, -ca),
                };
                w[base + j] = F::from_f64(c);
                w[base + 8 + j] = F::from_f64(-s);
            }
        }
    }
    w
}
