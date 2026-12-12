// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

//! Stockham DIT and Cooley-Tukey DIF AoSoA radix-4 and radix-8 SIMD passes.
//! Direct 128-bit port of `zldsp_fft_common_radix.hpp`.

mod dif;
mod radix16;
mod radix4;
mod radix8;
mod radix8_last;

pub(crate) use dif::{radix4_dif_aosoa_depth_first, radix4_first_pass_dif_fused_aosoa};
pub(crate) use radix4::{
    radix4_aosoa, radix4_first_pass_aosoa, radix4_first_pass_fused_aosoa,
    radix4_last_pass_fused_aosoa, radix4_width4_aosoa,
};
pub(crate) use radix8::{radix8_aosoa, radix8_first_pass_aosoa, radix8_first_pass_fused_aosoa};
pub(crate) use radix8_last::radix8_last_pass_fused_aosoa;
pub(crate) use radix16::{radix16_first_pass_aosoa, radix16_first_pass_fused_aosoa};
