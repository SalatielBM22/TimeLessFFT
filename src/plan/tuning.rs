// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Architecture-isolated planner and microkernel tuning parameters.
//!
//! Keeps `aarch64` NEON parameters strictly frozen and decoupled from `x86_64`
//! cache-blocking, register-pressure, and batching heuristics.

use crate::plan::microarch::{MicroarchProfile, detect_host_profile};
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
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
    /// When `true`, honor `bailey_256_batch` without clamping down to `1` on L1 budget heuristic.
    #[allow(dead_code)]
    pub bailey_256_batch_force: bool,
    /// Allow 128-bit `Radix16FirstPass` (`true` on 32-reg AArch64 NEON, `false` on 16-XMM x86-64).
    pub allow_128_radix16_first: bool,
    /// Use interleaved `f32x8` L1 codelet for 256-bit `Cfft<f32>` order 6 (`N = 64`).
    #[allow(dead_code)]
    pub use_x86_interleaved_order6: bool,
    /// Apply `+64 B` quadrant padding inside 256-bit Stockham to mitigate 4 KiB set-aliasing.
    #[allow(dead_code)]
    pub use_stockham_quad_pad: bool,
}

impl ArchTuning {
    /// Returns the deterministic tuning table for a specific [`MicroarchProfile`].
    #[inline]
    pub(crate) const fn for_profile(profile: MicroarchProfile) -> Self {
        match profile {
            MicroarchProfile::Aarch64Neon => Self {
                stockham_256_limit_f32: 15,
                stockham_256_limit_f64: 16,
                // #35 H-B3: Bailey from N = 32768 won on Cortex-A78 (f64 +31%) but lost on
                // Neoverse-N2 (CI, f64 -12..-20%; 1 MiB L2 keeps the hybrid resident): keep 16.
                bailey_128_start: 16,
                // H-D3b (#37): native RFFT beat cfft-backed at N = 16k..64k on Cortex-A78
                // (forward 1.08-1.28x, backward 1.10-1.30x, outside the A/A band).
                native_rfft_max_order_f32: 16,
                native_rfft_max_order_f64: 16,
                bailey_vert_policy: BaileyVertPolicy::Wide32Reg,
                bailey_256_batch: 4,
                bailey_256_batch_force: false,
                allow_128_radix16_first: true,
                use_x86_interleaved_order6: false,
                use_stockham_quad_pad: true,
            },
            MicroarchProfile::AmdZen1
            | MicroarchProfile::AmdZen3Plus
            | MicroarchProfile::GenericX86_64 => Self {
                stockham_256_limit_f32: 15,
                stockham_256_limit_f64: 16,
                bailey_128_start: 16,
                // #35 H-B2a: native RFFT over cfft-backed Bailey(N/2) + unpack at N = 16k..64k
                // (Zen 1 `PlanMode::Measure`: f64 +27-36%); EPYC verified via CI Compare Bench.
                native_rfft_max_order_f32: 16,
                native_rfft_max_order_f64: 16,
                bailey_vert_policy: BaileyVertPolicy::X86ZeroSpillRadix4,
                bailey_256_batch: 2,
                bailey_256_batch_force: false,
                allow_128_radix16_first: false,
                use_x86_interleaved_order6: true,
                use_stockham_quad_pad: true,
            },
            MicroarchProfile::IntelModern => Self {
                stockham_256_limit_f32: 15,
                stockham_256_limit_f64: 16,
                bailey_128_start: 16,
                native_rfft_max_order_f32: 16,
                native_rfft_max_order_f64: 16,
                bailey_vert_policy: BaileyVertPolicy::X86ZeroSpillRadix4,
                bailey_256_batch: 2,
                bailey_256_batch_force: false,
                allow_128_radix16_first: false,
                use_x86_interleaved_order6: true,
                use_stockham_quad_pad: false,
            },
            MicroarchProfile::Generic => Self {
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
                bailey_256_batch_force: false,
                allow_128_radix16_first: true,
                use_x86_interleaved_order6: false,
                use_stockham_quad_pad: true,
            },
        }
    }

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

/// Active compile-time architecture tuning (used as static baseline).
#[inline(always)]
pub(crate) const fn current_tuning() -> ArchTuning {
    #[cfg(target_arch = "aarch64")]
    {
        ArchTuning::for_profile(MicroarchProfile::Aarch64Neon)
    }
    #[cfg(target_arch = "x86_64")]
    {
        ArchTuning::for_profile(MicroarchProfile::GenericX86_64)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ArchTuning::for_profile(MicroarchProfile::Generic)
    }
}

/// Runtime-detected microarchitecture tuning (cached once per process under `std`;
/// identical to [`current_tuning`] in `no_std`).
#[inline]
pub(crate) fn detected_tuning() -> ArchTuning {
    ArchTuning::for_profile(detect_host_profile().profile)
}
