// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

//! CFFT (Stockham & Hybrid DIF+Micro+Transpose) and RFFT execution engines.
//! Direct port of `zldsp_fft_common_execute.hpp`.

mod hybrid;
mod rfft_conv;
mod rfft_post;
mod stockham;

pub(crate) use hybrid::execute_cfft;
pub(crate) use rfft_conv::{SpectrumIn, execute_rfft_convolve};
pub(crate) use rfft_post::{
    execute_rfft_backward_pre, execute_rfft_forward_post, execute_rfft_forward_post_inplace,
    execute_rfft_forward_sqr_mag_post,
};
