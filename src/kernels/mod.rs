// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! FFT execution kernels and build-time symbolic butterfly codelets.

pub(crate) mod bailey;
pub(crate) mod execute;
pub(crate) mod l1_codelets;
pub(crate) mod layout;
pub(crate) mod radix128;
pub(crate) mod radix256;
pub(crate) mod rfft_codelets;
pub(crate) mod rfft_native;
pub(crate) mod small;
pub(crate) mod split;

#[allow(clippy::excessive_precision, clippy::too_many_arguments, dead_code)]
pub(crate) mod codelets {
    include!(concat!(env!("OUT_DIR"), "/codelets.rs"));
}
