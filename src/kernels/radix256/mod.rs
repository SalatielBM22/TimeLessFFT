// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

#![allow(
    unknown_lints,
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

//! 256-bit Stockham DIT AoSoA engine (`f32x8` with `W = 8` and `f64x4` with `W = 4`)
//! for x86-64 AVX2+FMA and AVX-512 backends via `fearless_simd`.
//!
//! Reuses the build-time `FFTL.jl` pending-phase symbolic `R8` and `R16` butterflies
//! (`crate::codelets`) with zero `unsafe` and zero inner-loop bounds checks.

mod first_pass;
mod last_pass;
mod rfft_fused;
mod stockham;

pub(crate) use first_pass::{radix4_first_256_inner, radix8_first_256_inner};
pub(crate) use last_pass::radix4_last_256_inner;
pub(crate) use rfft_fused::execute_stockham_cfft_256_rfft_fused;
pub(crate) use stockham::{
    complex_in_addr, complex_out_addr, execute_stockham_cfft_256, radix4_stage_256_inner,
    radix8_stage_256, split_colored_cfft_workspace,
};
