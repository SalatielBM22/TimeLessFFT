// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Planner execution modes and serializable per-host [`Wisdom`] cache.
//!
//! `Wisdom` works in `#![no_std]` (`alloc`) environments for loading and replaying
//! pre-measured schedules, while [`PlanMode::Measure`] is gated on `feature = "std"`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use fearless_simd::Level;

use crate::error::{FftError, MAX_FFT_ORDER};
use crate::plan::microarch::arch_fingerprint;
use crate::plan::tuning::ArchTuning;
use crate::simd::level_uses_256;
use crate::types::Float;

const WISDOM_HEADER: &str = "timeless-fft-wisdom-v1";

/// Strategy used to select an internal FFT execution schedule at plan construction time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum PlanMode {
    /// Zero-measurement deterministic selection driven by static/detected host heuristics.
    #[default]
    Deterministic,
    /// Brief runtime microbenchmark (`< ~20 ms` budget) selecting the fastest candidate
    /// schedule on the current CPU and optionally caching the winner in [`Wisdom`].
    #[cfg(feature = "std")]
    Measure,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    Cfft,
    Rfft,
}

impl Domain {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Cfft => "cfft",
            Self::Rfft => "rfft",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "cfft" => Some(Self::Cfft),
            "rfft" => Some(Self::Rfft),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ScalarKind {
    F32,
    F64,
}

impl ScalarKind {
    #[inline]
    pub(crate) const fn of<F: Float>() -> Self {
        if F::IS_F32 { Self::F32 } else { Self::F64 }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WisdomKey {
    pub domain: Domain,
    pub scalar: ScalarKind,
    pub order: usize,
    pub width_bits: u16,
}

impl WisdomKey {
    #[inline]
    pub(crate) fn for_cfft<F: Float>(order: usize, level: Level) -> Self {
        Self {
            domain: Domain::Cfft,
            scalar: ScalarKind::of::<F>(),
            order,
            width_bits: level_width_bits(level),
        }
    }

    #[inline]
    pub(crate) fn for_rfft<F: Float>(order: usize, level: Level) -> Self {
        Self {
            domain: Domain::Rfft,
            scalar: ScalarKind::of::<F>(),
            order,
            width_bits: level_width_bits(level),
        }
    }
}

#[inline]
pub(crate) fn level_width_bits(level: Level) -> u16 {
    if level_uses_256(level) {
        256
    } else if level.is_fallback() {
        64
    } else {
        128
    }
}

/// Candidate schedule for complex-to-complex FFT plans.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CfftSchedule {
    Default,
    Order6Interleaved,
    Order6AoSoA,
    Stockham256 { quad_pad: bool },
    Bailey256 { batch: u8 },
}

impl CfftSchedule {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Order6Interleaved => "order6-interleaved",
            Self::Order6AoSoA => "order6-aosoa",
            Self::Stockham256 { quad_pad: true } => "stockham256-pad",
            Self::Stockham256 { quad_pad: false } => "stockham256-nopad",
            Self::Bailey256 { batch: 1 } => "bailey256-b1",
            Self::Bailey256 { batch: 2 } => "bailey256-b2",
            Self::Bailey256 { .. } => "bailey256-b4",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "default" => Some(Self::Default),
            "order6-interleaved" => Some(Self::Order6Interleaved),
            "order6-aosoa" => Some(Self::Order6AoSoA),
            "stockham256-pad" => Some(Self::Stockham256 { quad_pad: true }),
            "stockham256-nopad" => Some(Self::Stockham256 { quad_pad: false }),
            "bailey256-b1" => Some(Self::Bailey256 { batch: 1 }),
            "bailey256-b2" => Some(Self::Bailey256 { batch: 2 }),
            "bailey256-b4" => Some(Self::Bailey256 { batch: 4 }),
            _ => None,
        }
    }

    pub(crate) fn apply_to_tuning<F: Float>(
        self,
        order: usize,
        mut base: ArchTuning,
    ) -> ArchTuning {
        match self {
            Self::Default => base,
            Self::Order6Interleaved => {
                base.use_x86_interleaved_order6 = true;
                base
            }
            Self::Order6AoSoA => {
                base.use_x86_interleaved_order6 = false;
                base
            }
            Self::Stockham256 { quad_pad } => {
                if F::IS_F32 {
                    base.stockham_256_limit_f32 = base.stockham_256_limit_f32.max(order + 1);
                } else {
                    base.stockham_256_limit_f64 = base.stockham_256_limit_f64.max(order + 1);
                }
                base.use_stockham_quad_pad = quad_pad;
                base
            }
            Self::Bailey256 { batch } => {
                if order < 8 {
                    return base;
                }
                if F::IS_F32 {
                    base.stockham_256_limit_f32 = base.stockham_256_limit_f32.min(order);
                } else {
                    base.stockham_256_limit_f64 = base.stockham_256_limit_f64.min(order);
                }
                base.bailey_256_batch = usize::from(batch).clamp(1, 4);
                base.bailey_256_batch_force = true;
                base
            }
        }
    }
}

/// Candidate schedule for real-to-complex / complex-to-real FFT plans.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RfftSchedule {
    Default,
    NativeRfft,
    CfftBacked,
}

impl RfftSchedule {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NativeRfft => "native-rfft",
            Self::CfftBacked => "cfft-backed",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "default" => Some(Self::Default),
            "native-rfft" => Some(Self::NativeRfft),
            "cfft-backed" => Some(Self::CfftBacked),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ScheduleChoice {
    Cfft(CfftSchedule),
    Rfft(RfftSchedule),
}

impl ScheduleChoice {
    const fn name(self) -> &'static str {
        match self {
            Self::Cfft(s) => s.name(),
            Self::Rfft(s) => s.name(),
        }
    }
}

/// Host-scoped cache of measured FFT execution schedules.
///
/// Follows the FFTW3 cross-CPU safety rule: a `Wisdom` serialized on one CPU
/// microarchitecture parses cleanly on any other host, but its entries are
/// silently ignored if the host fingerprint does not match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wisdom {
    arch: String,
    entries: BTreeMap<WisdomKey, ScheduleChoice>,
}

impl Default for Wisdom {
    fn default() -> Self {
        Self::new()
    }
}

impl Wisdom {
    /// Creates an empty `Wisdom` tagged with the current host's fingerprint.
    #[must_use]
    pub fn new() -> Self {
        Self {
            arch: arch_fingerprint(),
            entries: BTreeMap::new(),
        }
    }

    /// Returns the host fingerprint recorded in this `Wisdom`.
    #[must_use]
    pub fn arch_fingerprint(&self) -> &str {
        &self.arch
    }

    /// Returns the number of cached schedule entries (regardless of host match).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this `Wisdom` contains no schedule entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if this `Wisdom` matches the current host fingerprint.
    #[must_use]
    pub fn matches_current_host(&self) -> bool {
        self.arch == arch_fingerprint()
    }

    pub(crate) fn get_cfft(&self, key: WisdomKey) -> Option<CfftSchedule> {
        if !self.matches_current_host() {
            return None;
        }
        match self.entries.get(&key) {
            Some(ScheduleChoice::Cfft(s)) => Some(*s),
            _ => None,
        }
    }

    pub(crate) fn get_rfft(&self, key: WisdomKey) -> Option<RfftSchedule> {
        if !self.matches_current_host() {
            return None;
        }
        match self.entries.get(&key) {
            Some(ScheduleChoice::Rfft(s)) => Some(*s),
            _ => None,
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn insert_cfft(&mut self, key: WisdomKey, schedule: CfftSchedule) {
        let current = arch_fingerprint();
        if self.arch != current {
            self.arch = current;
            self.entries.clear();
        }
        self.entries.insert(key, ScheduleChoice::Cfft(schedule));
    }

    #[cfg(feature = "std")]
    pub(crate) fn insert_rfft(&mut self, key: WisdomKey, schedule: RfftSchedule) {
        let current = arch_fingerprint();
        if self.arch != current {
            self.arch = current;
            self.entries.clear();
        }
        self.entries.insert(key, ScheduleChoice::Rfft(schedule));
    }

    /// Serializes this `Wisdom` into the deterministic `timeless-fft-wisdom-v1` text format.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(WISDOM_HEADER);
        out.push('\n');
        out.push_str("arch ");
        out.push_str(&self.arch);
        out.push('\n');
        for (k, v) in &self.entries {
            out.push_str(&format!(
                "{} {} {} {} {}\n",
                k.domain.as_str(),
                k.scalar.as_str(),
                k.order,
                k.width_bits,
                v.name()
            ));
        }
        out
    }

    /// Parses a `timeless-fft-wisdom-v1` text payload.
    ///
    /// Returns [`FftError::InvalidWisdom`] on any syntax or value error.
    /// Valid wisdom from a different CPU fingerprint parses cleanly (`Ok`) and
    /// is safely ignored at lookup time.
    pub fn from_text(s: &str) -> Result<Self, FftError> {
        let mut saw_header = false;
        let mut arch: Option<String> = None;
        let mut entries = BTreeMap::new();

        for (idx, raw_line) in s.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if !saw_header {
                if line != WISDOM_HEADER {
                    return Err(FftError::InvalidWisdom {
                        line: line_no,
                        reason: "missing or unsupported wisdom header",
                    });
                }
                saw_header = true;
                continue;
            }
            if let Some(rest) = line.strip_prefix("arch ") {
                if arch.is_some() {
                    return Err(FftError::InvalidWisdom {
                        line: line_no,
                        reason: "duplicate arch directive",
                    });
                }
                let fp = rest.trim();
                if fp.is_empty() || fp.contains(char::is_whitespace) {
                    return Err(FftError::InvalidWisdom {
                        line: line_no,
                        reason: "invalid arch fingerprint",
                    });
                }
                arch = Some(fp.to_string());
                continue;
            }
            if arch.is_none() {
                return Err(FftError::InvalidWisdom {
                    line: line_no,
                    reason: "entry encountered before arch directive",
                });
            }
            let mut parts = line.split_whitespace();
            let (Some(dom_s), Some(dtype_s), Some(ord_s), Some(w_s), Some(sched_s), None) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                return Err(FftError::InvalidWisdom {
                    line: line_no,
                    reason: "expected 5 fields: <domain> <dtype> <order> <width> <schedule>",
                });
            };
            let domain = Domain::parse(dom_s).ok_or(FftError::InvalidWisdom {
                line: line_no,
                reason: "unknown domain (expected cfft or rfft)",
            })?;
            let scalar = ScalarKind::parse(dtype_s).ok_or(FftError::InvalidWisdom {
                line: line_no,
                reason: "unknown scalar dtype (expected f32 or f64)",
            })?;
            let order = ord_s
                .parse::<usize>()
                .map_err(|_| FftError::InvalidWisdom {
                    line: line_no,
                    reason: "invalid order integer",
                })?;
            let min_order = if domain == Domain::Rfft { 1 } else { 0 };
            if order < min_order || order > MAX_FFT_ORDER {
                return Err(FftError::InvalidWisdom {
                    line: line_no,
                    reason: "order out of supported range",
                });
            }
            let width_bits = w_s.parse::<u16>().map_err(|_| FftError::InvalidWisdom {
                line: line_no,
                reason: "invalid SIMD width integer",
            })?;
            if !matches!(width_bits, 64 | 128 | 256 | 512) {
                return Err(FftError::InvalidWisdom {
                    line: line_no,
                    reason: "unsupported SIMD width (expected 64, 128, 256, or 512)",
                });
            }
            let choice = match domain {
                Domain::Cfft => {
                    let sched = CfftSchedule::parse(sched_s).ok_or(FftError::InvalidWisdom {
                        line: line_no,
                        reason: "unknown CFFT schedule name",
                    })?;
                    match sched {
                        CfftSchedule::Bailey256 { .. } if width_bits < 256 => {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "bailey256 schedule requires SIMD width >= 256",
                            });
                        }
                        CfftSchedule::Bailey256 { .. } if order < 8 => {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "bailey256 schedule requires order >= 8",
                            });
                        }
                        CfftSchedule::Stockham256 { .. } if width_bits < 256 => {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "stockham256 schedule requires SIMD width >= 256",
                            });
                        }
                        CfftSchedule::Stockham256 { .. } if order < 6 => {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "stockham256 schedule requires order >= 6",
                            });
                        }
                        CfftSchedule::Order6Interleaved if scalar != ScalarKind::F32 => {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "order6-interleaved schedule requires f32",
                            });
                        }
                        CfftSchedule::Order6Interleaved | CfftSchedule::Order6AoSoA
                            if width_bits < 256 =>
                        {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "order6 schedule requires SIMD width >= 256",
                            });
                        }
                        CfftSchedule::Order6Interleaved | CfftSchedule::Order6AoSoA
                            if order != 6 =>
                        {
                            return Err(FftError::InvalidWisdom {
                                line: line_no,
                                reason: "order6 schedule requires order == 6",
                            });
                        }
                        _ => {}
                    }
                    ScheduleChoice::Cfft(sched)
                }
                Domain::Rfft => {
                    let sched = RfftSchedule::parse(sched_s).ok_or(FftError::InvalidWisdom {
                        line: line_no,
                        reason: "unknown RFFT schedule name",
                    })?;
                    if matches!(sched, RfftSchedule::NativeRfft)
                        && order < crate::kernels::rfft_native::NATIVE_RFFT_MIN_ORDER
                    {
                        return Err(FftError::InvalidWisdom {
                            line: line_no,
                            reason: "native-rfft schedule requires order >= 6",
                        });
                    }
                    ScheduleChoice::Rfft(sched)
                }
            };
            let key = WisdomKey {
                domain,
                scalar,
                order,
                width_bits,
            };
            entries.insert(key, choice);
        }

        if !saw_header {
            return Err(FftError::InvalidWisdom {
                line: 0,
                reason: "empty wisdom payload",
            });
        }
        let Some(arch) = arch else {
            return Err(FftError::InvalidWisdom {
                line: 0,
                reason: "missing arch directive",
            });
        };
        Ok(Self { arch, entries })
    }
}
