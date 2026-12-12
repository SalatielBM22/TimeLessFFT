// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

//! Plan initialization, stage scheduling, and workspace sizing.
//! Architecture-aware Stockham, Hybrid DIF, and Bailey 4-Step planning with 4K-colored workspace sizing.

pub(crate) mod constants;
#[cfg(feature = "std")]
pub(crate) mod measure;
pub(crate) mod microarch;
pub(crate) mod tuning;
pub(crate) mod twiddle;
pub(crate) mod wisdom;

use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::Level;

use crate::kernels::bailey::BaileyState;
use crate::plan::twiddle::{
    generate_dense_radix4_w, generate_dense_radix8_w, generate_order_4_5_w, generate_order8_16x16_w,
};
use crate::simd::level_uses_256;
use crate::types::Float;

pub(crate) const K_HYBRID_TRANSPOSE_TILE_ROWS: usize = 64;
const DEFAULT_L1D_CACHE_BYTES: usize = 32_768;
const CACHE_LINE_BYTES: usize = 64;
pub(crate) const CFFT_COLOR_SLOTS: usize = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum StageType {
    Radix16FirstPass,
    Radix8FirstPass,
    Radix4FirstPass,
    #[allow(dead_code)]
    Radix4Width4,
    Radix4,
    Radix8,
    Radix4LastPass,
    Radix8LastPass,
}

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct MacroTwiddleStage {
    pub w_stride: usize,
}

/// Padded workspace stride for one CFFT component (in scalar elements).
#[inline(always)]
pub(crate) fn get_cfft_stride<F: Float>(cfft_size: usize) -> usize {
    cfft_size + (64 / F::BYTE_SIZE) + 16
}

/// Padding for each terminal-transpose row (in scalar elements).
#[inline(always)]
pub(crate) fn get_transpose_padding<F: Float>() -> usize {
    64 / (2 * F::BYTE_SIZE)
}

/// Cache-line color padding (in scalar elements).
#[inline(always)]
pub(crate) fn get_cache_color_padding<F: Float>() -> usize {
    CACHE_LINE_BYTES / F::BYTE_SIZE
}

/// `(max_l1_order, hybrid_switch_order)` tuned for modern 64 KiB L1D / 512 KiB L2 CPUs.
/// For `f32`, order 14 (`N = 16384`, 128 KiB complex) stays in 4-pass `{R16, R16, R8, R8}` Stockham
/// rather than incurring premature Hybrid DIF transpose overhead.
#[inline(always)]
pub(crate) fn get_hybrid_order_thresholds<F: Float>() -> (usize, usize) {
    let max_l1_elements = DEFAULT_L1D_CACHE_BYTES / (8 * F::BYTE_SIZE);
    let max_l1_order = if max_l1_elements == 0 {
        0
    } else {
        (usize::BITS - max_l1_elements.leading_zeros() - 1) as usize
    };
    let hybrid_switch = if F::IS_F32 {
        max_l1_order + 5
    } else {
        max_l1_order + 4
    };
    (max_l1_order, hybrid_switch)
}

pub(crate) struct CfftState<F: Float> {
    pub cfft_size: usize,
    pub cfft_order: usize,
    pub workspace: Vec<F>,

    pub micro_order: usize,
    pub micro_stages: Vec<StageType>,
    pub micro_w: Vec<F>,
    pub micro_w_strides: Vec<usize>,
    pub micro_stride: usize,

    pub num_macro_stages: usize,
    pub macro_w: Vec<F>,
    pub macro_stages: Vec<MacroTwiddleStage>,
    pub macro_stride: usize,

    pub num_micro_ffts: usize,
    pub transpose_tile_stride: usize,
    pub radix4_digit_reversal: Vec<usize>,
    pub bailey: Option<BaileyState<F>>,
    pub use_x86_interleaved_order6: bool,
    pub use_stockham_quad_pad: bool,
    pub schedule_name: &'static str,
}

fn generate_stockham_w<F: Float>(stages: &[StageType], lanes: usize) -> (Vec<F>, Vec<usize>) {
    let width4_size = 4usize.max(lanes);
    let mut w_strides = vec![0usize; stages.len()];

    let first_width = match stages[0] {
        StageType::Radix4FirstPass => 4,
        StageType::Radix16FirstPass => 16,
        _ => 8,
    };
    let mut width = first_width;
    for i in 1..stages.len() {
        match stages[i] {
            StageType::Radix4Width4 => {
                w_strides[i] = 6 * width4_size;
                width <<= 2;
            }
            StageType::Radix4 | StageType::Radix4LastPass => {
                let num_blocks = 1usize.max(width / lanes);
                w_strides[i] = num_blocks * 6 * lanes;
                width <<= 2;
            }
            StageType::Radix8 | StageType::Radix8LastPass => {
                let num_blocks = 1usize.max(width / lanes);
                w_strides[i] = num_blocks * 14 * lanes;
                width <<= 3;
            }
            _ => {}
        }
    }

    let w_size: usize = w_strides.iter().sum();
    let mut w = vec![F::ZERO; w_size];

    let mut offset = 0usize;
    let mut width = first_width;
    for i in 1..stages.len() {
        match stages[i] {
            StageType::Radix4Width4 => {
                generate_dense_radix4_w::<F>(
                    width,
                    width4_size,
                    &mut w[offset..offset + w_strides[i]],
                );
                offset += w_strides[i];
                width <<= 2;
            }
            StageType::Radix4 | StageType::Radix4LastPass => {
                generate_dense_radix4_w::<F>(width, lanes, &mut w[offset..offset + w_strides[i]]);
                offset += w_strides[i];
                width <<= 2;
            }
            StageType::Radix8 | StageType::Radix8LastPass => {
                generate_dense_radix8_w::<F>(width, lanes, &mut w[offset..offset + w_strides[i]]);
                offset += w_strides[i];
                width <<= 3;
            }
            _ => {}
        }
    }

    (w, w_strides)
}

fn init_stockham_cfft_state<F: Float>(
    order: usize,
    lanes: usize,
    use_256: bool,
    allow_r16: bool,
) -> (Vec<StageType>, Vec<F>, Vec<usize>, usize) {
    if order < 4 {
        (Vec::new(), Vec::new(), Vec::new(), 0)
    } else if order < 6 {
        let w = generate_order_4_5_w::<F>(order);
        (Vec::new(), w, Vec::new(), 0)
    } else if use_256 && F::IS_F32 && order == 8 {
        let w = generate_order8_16x16_w::<F>();
        let stride = get_cfft_stride::<F>(256);
        (Vec::new(), w, Vec::new(), stride)
    } else {
        // Register- & cache-optimal Stockham schedule:
        // - 128-bit f32 (AArch64 NEON 32-reg / 4-way L1D, SSE4.2, WASM128):
        //   * Even orders >= 8 (8, 12, 14): R16First + pure R4* (zero intermediate R8 L1D conflicts).
        //   * Orders 7, 10, 13 (order % 3 == 1): R16First + R8*.
        //   * Order 6: R8First + R8Last (2 passes).
        //   * Orders 9, 11: R8First + pure R4*.
        // - 256-bit (x86-64 AVX2/AVX-512, 16 YMM / 12-way L1D) & f64:
        //   * {R8, R4} schedule (avoids 32-YMM Radix16FirstPass spills and eliminates extra R4
        //     memory passes on orders 9, 11, 12, 14).
        let _ = allow_r16;
        let mut stages = Vec::new();
        if (use_256 && order == 7) || (!use_256 && allow_r16 && F::IS_F32 && order == 7) {
            stages.push(StageType::Radix16FirstPass);
            stages.push(StageType::Radix8LastPass);
        } else if !use_256 && allow_r16 && F::IS_F32 && order >= 7 && order != 9 {
            if order % 3 == 1 {
                stages.push(StageType::Radix16FirstPass);
                let mut rem = order - 4;
                while rem > 3 {
                    stages.push(StageType::Radix8);
                    rem -= 3;
                }
                stages.push(StageType::Radix8LastPass);
            } else if order.is_multiple_of(2) {
                stages.push(StageType::Radix16FirstPass);
                let mut rem = order - 4;
                while rem > 2 {
                    stages.push(StageType::Radix4);
                    rem -= 2;
                }
                stages.push(StageType::Radix4LastPass);
            } else {
                stages.push(StageType::Radix8FirstPass);
                let mut rem = order - 3;
                while rem > 2 {
                    stages.push(StageType::Radix4);
                    rem -= 2;
                }
                stages.push(StageType::Radix4LastPass);
            }
        } else if use_256 {
            // 256-bit x86-64 (16 YMM): prefer zero-spill Radix4 intermediate/last stages
            // over 16-YMM-exhausting Radix8 stages.
            if !F::IS_F32 && order >= 8 && order.is_multiple_of(2) {
                stages.push(StageType::Radix4FirstPass);
                let mut rem = order - 2;
                while rem > 2 {
                    stages.push(StageType::Radix4);
                    rem -= 2;
                }
                stages.push(StageType::Radix4LastPass);
            } else {
                stages.push(StageType::Radix8FirstPass);
                let mut rem = order - 3;
                if rem == 3 || (order >= 10 && !rem.is_multiple_of(2)) {
                    while rem > 3 {
                        stages.push(StageType::Radix4);
                        rem -= 2;
                    }
                    stages.push(StageType::Radix8LastPass);
                } else {
                    if !rem.is_multiple_of(2) {
                        stages.push(StageType::Radix8);
                        rem -= 3;
                    }
                    while rem > 2 {
                        stages.push(StageType::Radix4);
                        rem -= 2;
                    }
                    stages.push(StageType::Radix4LastPass);
                }
            }
        } else {
            stages.push(StageType::Radix8FirstPass);
            let mut rem = order - 3;
            while rem > 0 {
                match rem {
                    2 => {
                        stages.push(StageType::Radix4LastPass);
                        rem = 0;
                    }
                    3 => {
                        stages.push(StageType::Radix8LastPass);
                        rem = 0;
                    }
                    4 => {
                        stages.push(StageType::Radix4);
                        stages.push(StageType::Radix4LastPass);
                        rem = 0;
                    }
                    _ => {
                        stages.push(StageType::Radix8);
                        rem -= 3;
                    }
                }
            }
        }

        let (w, w_strides) = generate_stockham_w::<F>(&stages, lanes);
        let stride = get_cfft_stride::<F>(1usize << order);
        (stages, w, w_strides, stride)
    }
}

fn init_cooley_tukey_cfft_state<F: Float>(
    order: usize,
    num_stages: usize,
) -> (Vec<F>, Vec<MacroTwiddleStage>, usize) {
    let lanes = F::LANES;
    let n = 1usize << order;
    let mut stages = vec![MacroTwiddleStage::default(); num_stages];

    for (i, stage) in stages.iter_mut().enumerate() {
        let sub_n = n >> (2 * i);
        let width = sub_n >> 2;
        let num_blocks = 1usize.max(width / lanes);
        stage.w_stride = num_blocks * 6 * lanes;
    }

    let w_size: usize = stages.iter().map(|s| s.w_stride).sum();
    let mut w = vec![F::ZERO; w_size];

    let mut offset = 0usize;
    for (i, stage) in stages.iter().enumerate() {
        let sub_n = n >> (2 * i);
        let width = sub_n >> 2;
        generate_dense_radix4_w::<F>(width, lanes, &mut w[offset..offset + stage.w_stride]);
        offset += stage.w_stride;
    }

    (w, stages, get_cfft_stride::<F>(n))
}

fn init_radix4_digit_reversal(num_micro_ffts: usize, num_macro_stages: usize) -> Vec<usize> {
    let mut table = vec![0usize; num_micro_ffts];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut reversed = 0usize;
        let mut idx = i;
        for _ in 0..num_macro_stages {
            let digit = idx & 3;
            idx >>= 2;
            reversed = (reversed << 2) | digit;
        }
        *slot = reversed;
    }
    table
}

impl<F: Float> CfftState<F> {
    #[allow(dead_code)]
    pub(crate) fn new(cfft_order: usize, level: Level) -> Self {
        Self::new_with_tuning(cfft_order, level, tuning::detected_tuning())
    }

    pub(crate) fn new_with_tuning(
        cfft_order: usize,
        level: Level,
        tuning: tuning::ArchTuning,
    ) -> Self {
        let cfft_size = 1usize << cfft_order;
        let use_256 = level_uses_256(level);
        let (max_l1_order, hybrid_switch_order) = get_hybrid_order_thresholds::<F>();
        let simd_lanes = if use_256 { F::LANES * 2 } else { F::LANES };

        // On 256-bit x86-64 (AVX2/AVX-512), use Stockham through the tuned cutoff
        // (default: order < 15 for f32, order < 16 for f64 so N = 32768 stays in L2-resident
        // Stockham), then transition directly to 256-bit Bailey 4-Step (2 memory passes).
        let _ = &tuning;
        let stockham_limit = if use_256 {
            tuning.stockham_256_limit::<F>()
        } else {
            hybrid_switch_order
        };
        let bailey_start = if use_256 {
            stockham_limit
        } else {
            tuning.bailey_128_start
        };

        if cfft_order < stockham_limit {
            let (micro_stages, micro_w, micro_w_strides, micro_stride) =
                init_stockham_cfft_state::<F>(
                    cfft_order,
                    simd_lanes,
                    use_256,
                    tuning.allow_128_radix16_first,
                );
            let color_pad = if use_256 {
                CFFT_COLOR_SLOTS * (CACHE_LINE_BYTES / F::BYTE_SIZE)
            } else {
                0
            };
            let workspace = if micro_stride > 0 {
                vec![F::ZERO; 4 * micro_stride + color_pad]
            } else {
                Vec::new()
            };
            Self {
                cfft_size,
                cfft_order,
                workspace,
                micro_order: cfft_order,
                micro_stages,
                micro_w,
                micro_w_strides,
                micro_stride,
                num_macro_stages: 0,
                macro_w: Vec::new(),
                macro_stages: Vec::new(),
                macro_stride: 0,
                num_micro_ffts: 0,
                transpose_tile_stride: 0,
                radix4_digit_reversal: Vec::new(),
                bailey: None,
                use_x86_interleaved_order6: tuning.use_x86_interleaved_order6,
                use_stockham_quad_pad: tuning.use_stockham_quad_pad,
                schedule_name: if use_256 && F::IS_F32 && cfft_order == 6 {
                    if cfg!(target_arch = "x86_64") && tuning.use_x86_interleaved_order6 {
                        "order6-interleaved"
                    } else {
                        "order6-aosoa"
                    }
                } else if use_256 {
                    if tuning.use_stockham_quad_pad {
                        "stockham256-pad"
                    } else {
                        "stockham256-nopad"
                    }
                } else {
                    "stockham128"
                },
            }
        } else if cfft_order < bailey_start {
            // Hybrid Cooley-Tukey DIF + L1-resident micro-FFTs + 64-row tiled SIMD transpose:
            // Empirically 1.14x–1.39x faster than 4-step Bailey at N = 8192..32768 on 4-way L1D.
            let micro_order = if !(cfft_order - max_l1_order).is_multiple_of(2) {
                max_l1_order - 1
            } else {
                max_l1_order
            };
            let num_macro_stages = (cfft_order - micro_order) / 2;

            let (micro_stages, micro_w, micro_w_strides, micro_stride) =
                init_stockham_cfft_state::<F>(
                    micro_order,
                    F::LANES,
                    false,
                    tuning.allow_128_radix16_first,
                );
            let (macro_w, macro_stages, macro_stride) =
                init_cooley_tukey_cfft_state::<F>(cfft_order, num_macro_stages);

            let num_micro_ffts = 1usize << (cfft_order - micro_order);
            let micro_fft_size = 1usize << micro_order;
            let transpose_tile_rows = K_HYBRID_TRANSPOSE_TILE_ROWS.min(num_micro_ffts);
            let transpose_tile_stride = transpose_tile_rows
                * (micro_fft_size + get_transpose_padding::<F>())
                + get_cache_color_padding::<F>();

            let workspace_size = 2 * macro_stride + 2 * transpose_tile_stride + 2 * micro_stride;
            let workspace = vec![F::ZERO; workspace_size];
            let radix4_digit_reversal =
                init_radix4_digit_reversal(num_micro_ffts, num_macro_stages);

            Self {
                cfft_size,
                cfft_order,
                workspace,
                micro_order,
                micro_stages,
                micro_w,
                micro_w_strides,
                micro_stride,
                num_macro_stages,
                macro_w,
                macro_stages,
                macro_stride,
                num_micro_ffts,
                transpose_tile_stride,
                radix4_digit_reversal,
                bailey: None,
                use_x86_interleaved_order6: tuning.use_x86_interleaved_order6,
                use_stockham_quad_pad: tuning.use_stockham_quad_pad,
                schedule_name: "hybrid128",
            }
        } else {
            // Out-of-L2 regime (N >= 65536): Bailey's 4-step batched AoSoA FFT (2 full passes).
            let bailey = BaileyState::new_with_tuning(cfft_order, simd_lanes, tuning);
            let b256 = bailey.batch_256;
            Self {
                cfft_size,
                cfft_order,
                workspace: Vec::new(),
                micro_order: 0,
                micro_stages: Vec::new(),
                micro_w: Vec::new(),
                micro_w_strides: Vec::new(),
                micro_stride: 0,
                num_macro_stages: 1,
                macro_w: Vec::new(),
                macro_stages: Vec::new(),
                macro_stride: 0,
                num_micro_ffts: 0,
                transpose_tile_stride: 0,
                radix4_digit_reversal: Vec::new(),
                bailey: Some(bailey),
                use_x86_interleaved_order6: tuning.use_x86_interleaved_order6,
                use_stockham_quad_pad: tuning.use_stockham_quad_pad,
                schedule_name: if use_256 {
                    match b256 {
                        1 => "bailey256-b1",
                        2 => "bailey256-b2",
                        _ => "bailey256-b4",
                    }
                } else {
                    "bailey128"
                },
            }
        }
    }
}
