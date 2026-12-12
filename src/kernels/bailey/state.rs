// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use alloc::vec;
use alloc::vec::Vec;

use crate::plan::twiddle::{SplitTable, octant_root_pub};
use crate::types::Float;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum VertStage {
    Radix16First,
    Radix8First,
    Radix4First,
    Radix8,
    Radix4,
}

fn plan_vert_stages(order: usize, policy: crate::plan::tuning::BaileyVertPolicy) -> Vec<VertStage> {
    let mut stages = Vec::new();
    if matches!(
        policy,
        crate::plan::tuning::BaileyVertPolicy::X86ZeroSpillRadix4
    ) {
        // 16-YMM zero-spill schedule: pure Radix4 on even orders, Radix8First + Radix4* on odd orders.
        let mut rem = if order.is_multiple_of(2) {
            stages.push(VertStage::Radix4First);
            order - 2
        } else {
            stages.push(VertStage::Radix8First);
            order - 3
        };
        while rem > 0 {
            stages.push(VertStage::Radix4);
            rem -= 2;
        }
        return stages;
    }
    // On 32-register AArch64 NEON, Radix16First fits with 0 spills and saves a memory pass.
    let use_r16_first = matches!(policy, crate::plan::tuning::BaileyVertPolicy::Wide32Reg)
        && order >= 7
        && (order % 3) == 1;
    let mut rem = if use_r16_first {
        stages.push(VertStage::Radix16First);
        order - 4
    } else {
        stages.push(VertStage::Radix8First);
        order - 3
    };
    while rem > 0 {
        match rem {
            2 => {
                stages.push(VertStage::Radix4);
                rem = 0;
            }
            3 => {
                stages.push(VertStage::Radix8);
                rem = 0;
            }
            4 => {
                stages.push(VertStage::Radix4);
                stages.push(VertStage::Radix4);
                rem = 0;
            }
            _ => {
                stages.push(VertStage::Radix8);
                rem -= 3;
            }
        }
    }
    stages
}

fn build_vert_twiddles<F: Float>(stages: &[VertStage]) -> (Vec<F>, Vec<usize>) {
    let mut strides = vec![0usize; stages.len()];
    let mut width = match stages[0] {
        VertStage::Radix16First => 16,
        VertStage::Radix4First => 4,
        _ => 8,
    };
    for i in 1..stages.len() {
        match stages[i] {
            VertStage::Radix8 => {
                strides[i] = 14 * width;
                width <<= 3;
            }
            VertStage::Radix4 => {
                strides[i] = 6 * width;
                width <<= 2;
            }
            _ => {}
        }
    }
    let total: usize = strides.iter().sum();
    let mut w = vec![F::ZERO; total];
    let mut off = 0usize;
    let mut width = match stages[0] {
        VertStage::Radix16First => 16,
        VertStage::Radix4First => 4,
        _ => 8,
    };
    for i in 1..stages.len() {
        match stages[i] {
            VertStage::Radix8 => {
                let n = width << 3;
                let table = SplitTable::new(n, width, F::IS_F32);
                for k in 0..width {
                    for m in 0..7 {
                        let p = octant_root_pub::<F>(&table, n, (m + 1) * k);
                        w[off + k * 14 + 2 * m] = p.c;
                        w[off + k * 14 + 2 * m + 1] = p.s;
                    }
                }
                off += strides[i];
                width <<= 3;
            }
            VertStage::Radix4 => {
                let n = width << 2;
                let table = SplitTable::new(n, n >> 3, F::IS_F32);
                for k in 0..width {
                    for m in 0..3 {
                        let p = octant_root_pub::<F>(&table, n, (m + 1) * k);
                        w[off + k * 6 + 2 * m] = p.c;
                        w[off + k * 6 + 2 * m + 1] = p.s;
                    }
                }
                off += strides[i];
                width <<= 2;
            }
            _ => {}
        }
    }
    (w, strides)
}

pub(crate) struct BaileyState<F: Float> {
    pub r_order: usize,
    pub c_order: usize,
    pub(super) r_stages: Vec<VertStage>,
    pub(super) r_w: Vec<F>,
    pub(super) r_w_strides: Vec<usize>,
    pub(super) c_stages: Vec<VertStage>,
    pub(super) c_w: Vec<F>,
    pub(super) c_w_strides: Vec<usize>,
    /// Split-twiddle radix: `k1 = (k_hi << tw_lo_bits) | k_lo` (`lo_size = 1 << tw_lo_bits >= lanes`).
    pub(super) tw_lo_bits: usize,
    /// High-part Bailey twiddles `W_N^((k_hi << tw_lo_bits) * (n2 + l))` packed as `[n2_blk][k_hi][2 * lanes]`.
    pub(super) bailey_w_hi: Vec<F>,
    /// Low-part Bailey twiddles `W_N^(k_lo * (n2 + l))` packed as `[n2_blk][k_lo][2 * lanes]`.
    pub(super) bailey_w_lo: Vec<F>,
    /// Padded stride (in scalars) per `W`-row group in `bailey_buf` to prevent 4K/L1 set conflicts.
    pub(super) row_group_stride: usize,
    /// Intermediate transposed buffer of size `(R / lanes) * row_group_stride`.
    pub(super) bailey_buf: Vec<F>,
    /// Effective 256-bit column batch factor (`1`, `2`, or `4`), clamped to fit L1d.
    pub(crate) batch_256: usize,
    /// L1-resident scratch buffers, each `2 * max(R, C) * lanes`.
    pub(super) l1_scratch: Vec<F>,
}

impl<F: Float> BaileyState<F> {
    #[allow(dead_code)]
    pub(crate) fn new(order: usize, lanes: usize) -> Self {
        Self::new_with_tuning(order, lanes, crate::plan::tuning::detected_tuning())
    }

    pub(crate) fn new_with_tuning(
        order: usize,
        lanes: usize,
        tuning: crate::plan::tuning::ArchTuning,
    ) -> Self {
        let r_order = order / 2;
        let c_order = order - r_order;
        let r = 1usize << r_order;
        let c = 1usize << c_order;
        let n = 1usize << order;

        let r_stages = plan_vert_stages(r_order, tuning.bailey_vert_policy);
        let (r_w, r_w_strides) = build_vert_twiddles::<F>(&r_stages);
        let c_stages = plan_vert_stages(c_order, tuning.bailey_vert_policy);
        let (c_w, c_w_strides) = build_vert_twiddles::<F>(&c_stages);

        let table = SplitTable::new(n, n >> 3, F::IS_F32);
        let pair = 2 * lanes;
        let c_blks = c / lanes;
        let lanes_bits = lanes.trailing_zeros() as usize;
        let tw_lo_bits = (r_order / 2).max(lanes_bits);
        let lo_size = 1usize << tw_lo_bits;
        let hi_size = r >> tw_lo_bits;
        let mut bailey_w_hi = vec![F::ZERO; c_blks * hi_size * pair];
        let mut bailey_w_lo = vec![F::ZERO; c_blks * lo_size * pair];
        for n2_blk in 0..c_blks {
            let n2_base = n2_blk * lanes;
            let hi_blk_off = n2_blk * hi_size * pair;
            for k_hi in 0..hi_size {
                let row_off = hi_blk_off + k_hi * pair;
                let k1_hi = k_hi << tw_lo_bits;
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k1_hi * (n2_base + l));
                    bailey_w_hi[row_off + l] = p.c;
                    bailey_w_hi[row_off + lanes + l] = p.s;
                }
            }
            let lo_blk_off = n2_blk * lo_size * pair;
            for k_lo in 0..lo_size {
                let row_off = lo_blk_off + k_lo * pair;
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k_lo * (n2_base + l));
                    bailey_w_lo[row_off + l] = p.c;
                    bailey_w_lo[row_off + lanes + l] = p.s;
                }
            }
        }

        let max_rc = r.max(c);
        let pad = 64 / F::BYTE_SIZE;
        let row_group_stride = c * pair + pad;
        let r_blks = r / lanes;
        let pair_blocks = (lanes * 2 * F::BYTE_SIZE) < 64;
        let buf_bytes = max_rc * pair * F::BYTE_SIZE;
        // Clamp 256-bit batch size so `(B + 1)` scratch buffers fit in 32 KiB L1d,
        // unless `bailey_256_batch_force` is set by an explicit/measured schedule.
        let batch_256 = if tuning.bailey_256_batch_force {
            tuning.bailey_256_batch.clamp(1, 4)
        } else if tuning.bailey_256_batch <= 2 {
            if 3 * buf_bytes <= 24_576 {
                tuning.bailey_256_batch
            } else {
                1
            }
        } else {
            tuning.bailey_256_batch
        };
        let scratch_bufs = if pair_blocks { 3 } else { batch_256 + 1 };
        Self {
            r_order,
            c_order,
            r_stages,
            r_w,
            r_w_strides,
            c_stages,
            c_w,
            c_w_strides,
            tw_lo_bits,
            bailey_w_hi,
            bailey_w_lo,
            row_group_stride,
            bailey_buf: vec![F::ZERO; r_blks * row_group_stride],
            batch_256,
            l1_scratch: vec![F::ZERO; scratch_bufs * max_rc * pair],
        }
    }
}
