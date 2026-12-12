// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Architecture-isolated planner and microkernel tuning parameters.
//!
//! Keeps `aarch64` NEON parameters strictly frozen and decoupled from `x86_64`
//! cache-blocking, register-pressure, and batching heuristics.

use crate::types::Float;

/// Policy for Bailey 4-step vertical sub-FFT radix scheduling.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BaileyVertPolicy {
    /// 32-register NEON / non-x86: allows `Radix16First` + `Radix8` stages.
    #[allow(dead_code)]
    Wide32Reg,
    /// 16-register x86-64 (XMM/YMM): avoids `Radix16First`; uses `Radix8First` + `Radix8`/`Radix4`.
    #[allow(dead_code)]
    X86Legacy,
    /// 16-register x86-64 zero-spill: prefers `Radix4First` + `Radix4` (at most one `Radix8First` on odd orders).
    #[allow(dead_code)]
    X86ZeroSpillRadix4,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct ArchTuning {
    /// First order where 256-bit Stockham yields to Bailey (`f32`).
    pub stockham_256_limit_f32: usize,
    /// First order where 256-bit Stockham yields to Bailey (`f64`).
    pub stockham_256_limit_f64: usize,
    /// First order where 128-bit Hybrid yields to Bailey.
    pub bailey_128_start: usize,
    /// Native RFFT max order cutoff (`f32`).
    pub native_rfft_max_order_f32: usize,
    /// Native RFFT max order cutoff (`f64`).
    pub native_rfft_max_order_f64: usize,
    /// Bailey vertical FFT stage scheduling policy.
    pub bailey_vert_policy: BaileyVertPolicy,
    /// Bailey 256-bit column batch factor (`1`, `2`, or `4`; allocates `B + 1` L1 scratch buffers).
    #[allow(dead_code)]
    pub bailey_256_batch: usize,
    /// Allow 128-bit `Radix16FirstPass` (`true` on 32-reg AArch64 NEON, `false` on 16-XMM x86-64).
    pub allow_128_radix16_first: bool,
    #[allow(dead_code)]
    pub use_x86_interleaved_order6: bool,
}

impl ArchTuning {
    #[inline(always)]
    pub(crate) const fn stockham_256_limit<F: Float>(&self) -> usize {
        if F::IS_F32 {
            self.stockham_256_limit_f32
        } else {
            self.stockham_256_limit_f64
        }
    }

    #[inline(always)]
    pub(crate) const fn native_rfft_max_order<F: Float>(&self) -> usize {
        if F::IS_F32 {
            self.native_rfft_max_order_f32
        } else {
            self.native_rfft_max_order_f64
        }
    }
}

/// Active compile-time architecture tuning.
#[inline(always)]
pub(crate) const fn current_tuning() -> ArchTuning {
    #[cfg(target_arch = "aarch64")]
    {
        ArchTuning {
            stockham_256_limit_f32: 15,
            stockham_256_limit_f64: 16,
            bailey_128_start: 16,
            native_rfft_max_order_f32: 14,
            native_rfft_max_order_f64: 13,
            bailey_vert_policy: BaileyVertPolicy::Wide32Reg,
            bailey_256_batch: 4,
            allow_128_radix16_first: true,
            use_x86_interleaved_order6: false,
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        ArchTuning {
            stockham_256_limit_f32: 15,
            stockham_256_limit_f64: 16,
            bailey_128_start: 16,
            native_rfft_max_order_f32: 15,
            native_rfft_max_order_f64: 13,
            bailey_vert_policy: BaileyVertPolicy::X86ZeroSpillRadix4,
            bailey_256_batch: 2,
            allow_128_radix16_first: false,
            use_x86_interleaved_order6: true,
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ArchTuning {
            stockham_256_limit_f32: 15,
            stockham_256_limit_f64: 16,
            bailey_128_start: 16,
            native_rfft_max_order_f32: 15,
            native_rfft_max_order_f64: 13,
            bailey_vert_policy: if cfg!(target_arch = "x86") {
                BaileyVertPolicy::X86Legacy
            } else {
                BaileyVertPolicy::Wide32Reg
            },
            bailey_256_batch: 4,
            allow_128_radix16_first: true,
            use_x86_interleaved_order6: false,
        }
    }
}
