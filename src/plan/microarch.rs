// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Safe, `#![forbid(unsafe_code)]` microarchitecture and cache geometry detection.
//!
//! In `no_std` builds, profiles and cache sizes resolve statically from `target_arch`.
//! When the `std` feature is enabled on Linux/Android, `/proc/cpuinfo` and
//! `/sys/devices/system/cpu/cpu0/cache/index*` are inspected safely with panic-free
//! fallbacks on Windows, macOS, or restricted sandboxes.

use alloc::format;
use alloc::string::String;

/// Coarse CPU microarchitecture family used by deterministic planner heuristics.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[allow(dead_code)]
pub(crate) enum MicroarchProfile {
    /// AMD Zen 1 / Zen+ / Zen 2 (Family 23 / 0x17; 128-bit or double-pumped 256-bit FP).
    AmdZen1,
    /// AMD Zen 3 / Zen 4 / Zen 5 (Family >= 25 / 0x19; native 256-bit+ AVX2/FMA).
    AmdZen3Plus,
    /// Modern Intel x86-64 (Core / Xeon).
    IntelModern,
    /// AArch64 NEON (32x 128-bit vector registers).
    Aarch64Neon,
    /// Unclassified x86-64 host (e.g. non-Linux OS or masked `/proc/cpuinfo`).
    GenericX86_64,
    /// Non-x86-64, non-AArch64 target (e.g. WASM32, RISC-V, x86).
    Generic,
}

impl MicroarchProfile {
    /// Stable lowercase identifier embedded in [`crate::Wisdom`] fingerprints.
    #[inline]
    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Self::AmdZen1 => "amd-zen1",
            Self::AmdZen3Plus => "amd-zen3plus",
            Self::IntelModern => "intel-modern",
            Self::Aarch64Neon => "neon",
            Self::GenericX86_64 => "generic-x86_64",
            Self::Generic => "generic",
        }
    }
}

/// Detected or default per-core L1 data and L2 cache capacities (in bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CacheGeometry {
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
}

/// Combined host microarchitecture and cache geometry snapshot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HostProfile {
    pub profile: MicroarchProfile,
    pub cache: CacheGeometry,
}

impl HostProfile {
    /// Stable ASCII host fingerprint used to scope [`crate::Wisdom`] entries.
    ///
    /// Example: `x86_64:amd-zen1:l1=32k:l2=512k`.
    pub(crate) fn fingerprint(self) -> String {
        let arch = if cfg!(target_arch = "x86_64") {
            "x86_64"
        } else if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else if cfg!(target_arch = "wasm32") {
            "wasm32"
        } else if cfg!(target_arch = "x86") {
            "x86"
        } else {
            "other"
        };
        let l1k = self.cache.l1d_bytes / 1024;
        let l2k = self.cache.l2_bytes / 1024;
        format!("{arch}:{}:l1={l1k}k:l2={l2k}k", self.profile.tag())
    }
}

/// Static default profile and cache geometry for the compiled target architecture.
#[inline]
pub(crate) const fn static_host_profile() -> HostProfile {
    #[cfg(target_arch = "aarch64")]
    {
        HostProfile {
            profile: MicroarchProfile::Aarch64Neon,
            cache: CacheGeometry {
                l1d_bytes: 64 * 1024,
                l2_bytes: 512 * 1024,
            },
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        HostProfile {
            profile: MicroarchProfile::GenericX86_64,
            cache: CacheGeometry {
                l1d_bytes: 32 * 1024,
                l2_bytes: 512 * 1024,
            },
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        HostProfile {
            profile: MicroarchProfile::Generic,
            cache: CacheGeometry {
                l1d_bytes: 32 * 1024,
                l2_bytes: 256 * 1024,
            },
        }
    }
}

/// Detects the current host profile (cached once per process when `std` is enabled).
pub(crate) fn detect_host_profile() -> HostProfile {
    #[cfg(feature = "std")]
    {
        use std::sync::OnceLock;
        static CACHED: OnceLock<HostProfile> = OnceLock::new();
        *CACHED.get_or_init(detect_host_profile_uncached)
    }
    #[cfg(not(feature = "std"))]
    {
        static_host_profile()
    }
}

/// Returns the deterministic host fingerprint string for wisdom scoping.
pub(crate) fn arch_fingerprint() -> String {
    detect_host_profile().fingerprint()
}

#[cfg(feature = "std")]
fn detect_host_profile_uncached() -> HostProfile {
    let mut host = static_host_profile();
    if let Some((l1d, l2)) = read_sysfs_cache_geometry() {
        if let Some(v) = l1d {
            host.cache.l1d_bytes = v;
        }
        if let Some(v) = l2 {
            host.cache.l2_bytes = v;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(prof) = detect_x86_profile_from_proc_cpuinfo() {
            host.profile = prof;
        } else if std::arch::is_x86_feature_detected!("avx512f") {
            host.profile = MicroarchProfile::IntelModern;
        }
    }
    host
}

#[cfg(feature = "std")]
fn parse_size_bytes(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let last = s.as_bytes()[s.len() - 1];
    let (digits, mult) = match last {
        b'K' | b'k' => (&s[..s.len() - 1], 1024usize),
        b'M' | b'm' => (&s[..s.len() - 1], 1024 * 1024),
        _ => (s, 1usize),
    };
    digits.trim().parse::<usize>().ok()?.checked_mul(mult)
}

#[cfg(feature = "std")]
fn read_sysfs_cache_geometry() -> Option<(Option<usize>, Option<usize>)> {
    let mut l1d: Option<usize> = None;
    let mut l2: Option<usize> = None;
    for idx in 0..8usize {
        let base = format!("/sys/devices/system/cpu/cpu0/cache/index{idx}");
        let Ok(level_s) = std::fs::read_to_string(format!("{base}/level")) else {
            continue;
        };
        let Ok(type_s) = std::fs::read_to_string(format!("{base}/type")) else {
            continue;
        };
        let Ok(size_s) = std::fs::read_to_string(format!("{base}/size")) else {
            continue;
        };
        let level = level_s.trim();
        let kind = type_s.trim();
        let Some(bytes) = parse_size_bytes(&size_s) else {
            continue;
        };
        if level == "1" && kind.eq_ignore_ascii_case("Data") {
            l1d = Some(bytes);
        } else if level == "2"
            && (kind.eq_ignore_ascii_case("Unified") || kind.eq_ignore_ascii_case("Data"))
        {
            l2 = Some(bytes);
        }
    }
    if l1d.is_some() || l2.is_some() {
        Some((l1d, l2))
    } else {
        None
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn detect_x86_profile_from_proc_cpuinfo() -> Option<MicroarchProfile> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut vendor: Option<&str> = None;
    let mut family: Option<u32> = None;
    for line in text.lines() {
        let Some((key, val)) = line.split_once(':') else {
            if vendor.is_some() && family.is_some() {
                break;
            }
            continue;
        };
        let k = key.trim();
        let v = val.trim();
        if k == "vendor_id" && vendor.is_none() {
            vendor = Some(v);
        } else if k == "cpu family" && family.is_none() {
            family = v.parse::<u32>().ok();
        }
        if vendor.is_some() && family.is_some() {
            break;
        }
    }
    match vendor? {
        "AuthenticAMD" => match family.unwrap_or(0) {
            23 => Some(MicroarchProfile::AmdZen1),
            f if f >= 25 => Some(MicroarchProfile::AmdZen3Plus),
            _ => Some(MicroarchProfile::GenericX86_64),
        },
        "GenuineIntel" => Some(MicroarchProfile::IntelModern),
        _ => Some(MicroarchProfile::GenericX86_64),
    }
}
