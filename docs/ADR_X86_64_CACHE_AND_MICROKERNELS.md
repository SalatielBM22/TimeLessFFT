# ADR-001: x86-64 Cache Blocking, 16-YMM Microkernels, and Library-Level Anti-4K-Aliasing

- **Status:** Accepted & Implemented (PR #29, evolved through PRs #30–#31 for `v0.1.0` and PRs #53–#55 for `v0.1.1`)
- **Date:** 2026-12-11 (updated 2026-12-12)
- **Initial Branch:** `perf/x86-64-cache-and-microkernels` (base `main` @ `1d6aa0f`)
- **Scope:** `x86_64` (SSE4.2 128-bit and AVX2+FMA 256-bit). **Golden Invariant:** zero behavioral or performance regression on `aarch64` NEON.

## 1. Context & Forensic Findings (Phase 0)

Forensic benchmarking and disassembly on `main` (`1d6aa0f`) across Intel Xeon 6973P-C/6975P-C (CI), AMD Ryzen 3 PRO 2300U Zen 1 (physical host, core 2 pinned), and ARM Cortex-A78 (physical host, `cpu7` pinned) exposed five root causes specific to `x86_64`:

1. **Out-of-L1d Stockham Valley (`CFFT f32 8k–16k`, `CFFT f64 4k–32k`)**:
   - `src/plan/mod.rs` fixed `stockham_limit = 15` (`f32`) and `16` (`f64`) on 256-bit targets, keeping `CFFT f32 8k/16k` (128–256 KiB ping-pong) and `CFFT f64 4k..32k` (128 KiB–1 MiB ping-pong) in 6–7 full Stockham passes instead of 2-pass Bailey 4-Step.
2. **Bailey 256-bit L1d Overflow on Zen 1 (originally `src/kernels/bailey.rs`, now `src/kernels/bailey/`)**:
   - On 256-bit targets, `BaileyState` allocated `5` scratch buffers (`B = 4` gather batching = `5 × 16 KiB = 80 KiB` at `N = 65536`), overflowing Zen 1's 32 KiB L1d (and Xeon's 48 KiB L1d) while also executing `VertStage::Radix8` with YMM spills. Consequently, Bailey regressed on Zen 1 (`CFFT f32`: `18.2 → 14.9 → 13.5 GFLOPS`; `CFFT f64`: `9.7 → 5.9 GFLOPS`).
3. **16-YMM Register Saturation, GPR Spills (9-way `.zip()`), and `vzeroupper` Bloat**:
   - `llvm-objdump` / `check_asm.py` on the pinned Zen 1 host measured `562–602` spills (`103` YMM spills in `execute_stockham_cfft_256<f64>`), `1048–1080 B` frames, and `122–150` `vzeroupper` instructions (including non-inlined `Zip::new` calls and cold panic pads).
   - `radix8_first_256` / `radix8_last_256` held 8 complex vectors (`16 YMM`) plus twiddles and constants, exceeding x86-64's 16 YMM registers.
   - `l1_codelets` (`order = 7`, `N = 128`) loaded 16 complex vectors (`32 YMM`) simultaneously.
   - `execute_stockham_cfft_256` and `execute_stockham_cfft_256_rfft_fused` only dispatched `radix4_stage_256` in their intermediate loops, silently ignoring `StageType::Radix8`.
4. **4K-Aliasing Sensitivity Driving Reproducible `A/A` Drift (`±26–36%` CI, `±16–19%` Zen 1)**:
   - `CfftState` lacked workspace cache-coloring (`split_colored_workspace` only existed in `rfft_native`), and Stockham quadrant strides (`n/2`, `n/4`) were exact multiples of `4096 B` for `N >= 4k` (`f64`) and `N >= 8k` (`f32`). Independent heap allocations for `timeless_fft` and `timeless_fft_aa` in `compare_rs` therefore landed at different `addr mod 4096` offsets, exposing genuine library 4K-aliasing sensitivity.
5. **RFFT Post-2k Cliff (`RFFT f64 4k–64k`, `RFFT f32 32k–64k`)**:
   - `rfft_native` ran out-of-L1d Stockham up to `order = 15` (`f32`) / `13` (`f64`), and larger sizes fell back to slower `Cfft(N/2)` + separate post-pass when Bailey was active.

## 2. Literature Foundation (Verified References)

1. **Bailey, D. H. (1990).** *"FFTs in External or Hierarchical Memory."* *The Journal of Supercomputing*, 4(1), 23–35. DOI: `10.1007/BF00162341`.
   - Decomposes $N = R \times C$ into 2 full-array passes with cache-resident vertical/horizontal sub-FFTs, replacing $O(\log_r N)$ out-of-L1d Stockham passes with 2 passes plus fused twiddles and micro-transposes.
2. **Takahashi, D. (2019).** *Fast Fourier Transform Algorithms for Parallel Computers.* High-Performance Computing Series, Springer. DOI: `10.1007/978-981-13-9965-7`.
   - Blocked six-step/four-step FFT with $O(\sqrt{N})$ L1-resident scratch and transposed output eliminating the redundant final global transpose.
3. **Frigo, M. & Johnson, S. G. (2005).** *"The Design and Implementation of FFTW3."* *Proceedings of the IEEE*, 93(2), 216–231. DOI: `10.1109/JPROC.2004.840301`.
   - Demonstrates why per-architecture planning (matching register count and L1d associativity), host-scoped wisdom, and straight-line baselets outperform one-size-fits-all schedules.
4. **Sorensen, H. V., Jones, D. L., Heideman, M. T., & Burrus, C. S. (1987).** *"Real-Valued Fast Fourier Transform Algorithms."* *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 35(6), 849–863.
   - Establishes the trade-off between direct real-valued Stockham FFT (optimal while L1d-resident) and length-$N/2$ complex FFT + symmetric Hermitian unpack (optimal when combined with cache-blocked $N/2$ CFFT).
5. **Fog, A. (2024).** *The Microarchitecture of Intel, AMD, and VIA CPUs* & *Instruction Tables*. Technical University of Denmark.
   - Documents x86-64 16-YMM register budget, 4K-aliasing store-to-load forwarding stalls (`±128 B..±256 B mod 4096 B`), Port 5 shuffle saturation (`vperm2f128`/`vshufps`), and Zen 1 double-pumped 128-bit AVX2 execution vs. native 256-bit AMD Zen 3–5 / Intel Xeon.

## 3. Initial Architectural Decisions (PR #29)

1. **Isolated Per-Architecture Tuning (`src/plan/tuning.rs`)**:
   - Centralized architecture-specific thresholds and kernel policies (`aarch64` vs. `x86_64`): Stockham/Bailey cutoffs, vertical Bailey radix policy, 256-bit Bailey batch size `B`, and `native_rfft_max_order`, keeping `aarch64` NEON paths bit-identical.
2. **Codegen Hygiene & Extended Assembly Audit**:
   - Expanded `scripts/check_asm.py` to cover `rfft_native`, `l1_codelets`, and `bailey`, reporting inner-loop spills and `vzeroupper` counts (`lo <= addr <= hi`) separately from cold panic pads/prologues.
   - Fixed `StageType::Radix8` dispatch, eliminated 9-way `.zip()` spills, added specialized 2-pass L1 codelets (`l1_codelets/order7.rs` `16×8` with zero-spill `4×4` `f64x4` decomposition and `order8.rs` `16×16` within the `2048 B` stack budget; eliminating remaining `order8` YMM spills is tracked in Issue #36), and added library-level 4K-aliasing workspace coloring (`split_colored_cfft_workspace`) in `CfftState`.
3. **L1d-Bounded Bailey 4-Step (`src/kernels/bailey/`)**:
   - Set default 256-bit `x86_64` Bailey batching to `bailey_256_batch = 2` (`src/plan/tuning.rs`), automatically clamped down to `1` whenever `3 * buf_bytes > 24_576` (`24 KiB`, fitting inside 32 KiB L1d; `src/kernels/bailey/state.rs`) unless overridden via `bailey_256_batch_force` under `PlanMode::Measure` / `Wisdom`, and switched `plan_vert_stages` on `x86_64` to zero-spill `X86ZeroSpillRadix4` (`Radix4First` + `Radix4*`, with at most one `Radix8First` on odd orders).

## 4. Follow-Up Evolution & Empirical Ablation Ledger (PRs #30–#31, `v0.1.0`)

Building directly on PR #29, PR #30 and PR #31 completed modular decomposition, controlled x86-64 ablations (A/A-gated on pinned Zen 1 + multi-ISA CI), runtime microarchitecture-aware planning with `Wisdom`, and full-ISA 169-bit verification:

### 4.1 Internal Modular Decomposition (Zero Regression)
- Decomposed all 7 oversized source files (`> 1,100 LOC`) into cohesive submodules (`src/api/`, `src/plan/`, `src/kernels/{bailey,execute,l1_codelets,radix128,radix256,rfft_native}/`) and updated `HOT_KERNEL_RE` in `scripts/check_asm.py` (expanding audited hot kernels across all 3 CI targets with zero throughput or SNR regression).
- Isolated `order7_lane4_pass1_r4x4` with `#[cfg_attr(target_arch = "x86_64", inline(never))]` + `simd.vectorize(...)` to eliminate a latent `5,448 B` spill frame exposed by CGU splitting on `x86-64-v3`.

### 4.2 Controlled x86-64 Ablation Ledger (Zen 1 Pinned 31-Round A/A Band `0.980×..1.021×` + Multi-ISA CI)

| Hypothesis | Change Tested | Outcome & Disassembly / Benchmark Evidence | Verdict |
| :--- | :--- | :--- | :--- |
| **H1** | Lower `stockham_256_limit_f64`: `16 → 14` | Regressed Zen 1 outside A/A band (`16k`: `-7.3%`, `32k`: `-9.3%`) | Rejected & reverted |
| **H2** | Harden 4K-aliasing (`±256 B`, `CFFT_COLOR_SLOTS = 16`, `+192 B` quadrant guards) + `+64 B` quadrant read-stride padding in `radix256/stockham.rs` | Improved `CFFT f64 4k..32k` by `+3.7%..+7.9%` vs. `PFFFT`/`zldsp_fft` on AMD Zen 1 and EPYC 7763 | **Accepted** (gated by `use_stockham_quad_pad`) |
| **H3** | Split `execute_bailey_b1`/`b2` + inline `_inner` helpers | Reduced `b1` (`f64`) spills, but inflated `b2` (`f32`) to `2995` insns / `221` YMM spills and regressed `64k` (`0.731×` PFFFT) | Rejected & reverted |
| **H4** | Outline `order8_lane8_pass{1,2}_block` (`inline(never)` + `simd.vectorize`) | Cut stack `2024 B → 992 B`, but `4×` call + `vzeroupper` regressed `N = 256` by `~-7.5%` on `v3` and `+sse4.2` | Rejected & reverted |
| **H4b** | `order = 9` (`N = 512`, `radix8_first_256` `eta = 0.37`) | 256-bit Stockham lacks Radix-2; `order = 9` structurally requires one Radix-8 stage (`3+2+2+2`), and untwiddled `Radix8FirstPass` is strictly lightest | Documented |
| **H5** | Safe interleaved `f32x8` (`4×4×4` DIF) L1 codelet (`l1_codelets/order6_interleaved.rs`) for `CFFT f32 N = 64` | Raised `eta_vec` `0.530 → 0.619`, cut `vperm2f128`/shuffles (`32 → 24`, `122 → 96`); **`+35.3%..+38.0%`** on Zen 1, **`1.922×`** PFFFT on EPYC 7763 *(PR #30 CI run; archived CSVs in `docs/benchmarks/ci/` reflect PR #29 run `48926885043`)* | **Accepted** (`use_x86_interleaved_order6`) |
| **H5b** | Expand interleaved codelet to `2×64` (`N = 128`) and `4×64` (`N = 256`) | Zeroed stack at `N = 256`, but extra L1 passes + 98 cross-lane permutes regressed `N = 128` (`-6.9%`) and `N = 256` (`-5.6%`) vs. 2-pass AoSoA | Rejected & reverted |

### 4.3 Evolution to Runtime Microarchitecture Planning & `Wisdom`
- Because AMD Zen (`AmdZen1`: Family 23 / `0x17` covering Zen 1, Zen+, and Zen 2; `AmdZen3Plus`: Family `>= 25` / `0x19+` covering Zen 3–5) and Intel x86-64 (`IntelModern`: `"GenuineIntel"`, e.g., Emerald/Granite Rapids with 48 KiB 12-way L1d) exhibit distinct optimal schedules, static `target_arch` heuristics were superseded by safe runtime `HostProfile` detection (`src/plan/microarch.rs`, `#![forbid(unsafe_code)]`) and explicit per-plan `ArchTuning` plumbing.
- In deterministic `ArchTuning::for_profile` (`src/plan/tuning.rs`), `AmdZen1`, `AmdZen3Plus`, and `GenericX86_64` currently share `use_stockham_quad_pad = true`, while `IntelModern` conservatively sets `use_stockham_quad_pad = false`; finer per-host specialization (including Zen 1 vs. Zen 3–5 differences) is handled via opt-in `PlanMode::Measure` + host-scoped `Wisdom` (`timeless-fft-wisdom-v1`).
- On pinned AMD Zen 1 (`x86_64:amd-zen1:l1=32k:l2=512k`, 31 interleaved rounds, A/A band `<= 2.74%`), `PlanMode::Measure` discovered real speedups of **`+20.0%`** on `CFFT f32 N = 32768` (`stockham256-pad` over `bailey256-b1`) and **`+27.0%..+36.2%`** on `RFFT f64 N = 16384..65536` (`native-rfft` over `cfft-backed`), while keeping `PlanMode::Deterministic` zero-overhead by default.

### 4.4 Remaining Post-`v0.1.0` Follow-Ups (Issues #25, #34–#38)
- **Intel Xeon & AMD EPYC `CFFT f64 1k..32k` write-side stride conflicts & Six-Step path (Issues #25 / #34):** H2 broke 4K-aliasing on the 4 read quadrants (`in_q0..in_q3`), while the 4 write destinations in `radix4_stage_256_inner` still step by power-of-two multiples of `4096 B` for `f64` `width = 256..2048`. Addressing write-side strides and adding an L1-tiled Six-Step path without regressing AMD Zen or AArch64 NEON is tracked in Issue #34.
- **Zero-spill Bailey 4-Step rewrite & fused Pass-2 `RFFT` unpack for `N = 32k..64k` (Issue #35):** Eliminating remaining GPR spills / internal `vzeroupper` in `bailey/execute.rs` and fusing Hermitian unpack into Bailey Pass 2 across both `x86_64` and `aarch64`.
- **Zero-spill small-`N` `CFFT f32` (`N = 128..1024`) on `x86_64` (Issue #36):** Eliminating `order8.rs` (`2024 B` stack / `160–259` YMM spills) and replacing the `eta = 0.37` `Radix8` stage in `order = 9` (`N = 512`).
- **AArch64 NEON tuning & `v0.2.0` targets (Issues #37 & #38):** NEON 32-register L1 codelets (`N = 128/256`) and `KB = 2` native `RFFT` tuning (#37), plus native 512-bit AVX-512 (`32-ZMM`), `wasm32` (`+simd128`) / `RVV 1.0` CI audits, and isolated FFTW3/PocketFFT/FFTL.jl comparative baselines (#38).

## 5. `v0.1.1` Empirical Ablation Ledger (PRs #53–#55; Issues #52, #37, #35)

**Toolchain provenance.** The Termux `rustc 1.100.1` used for on-device iteration links LLVM 21.1.8, while the official `rustc 1.100.1` (CI, rustup) links LLVM 23.1.5. The two generate materially different code: the NEON order-7 codelet had a 672 B frame under LLVM 21 and 1184 B under LLVM 23. Every `v0.1.1` asm metric and Cortex-A78 A/B below therefore comes from the official toolchain run on-device (glibc loader). Its `check_asm` output matches CI exactly for `aarch64`, `x86_64-sse42` and `x86_64-v3`. Unless noted otherwise, A/B = in-process, 31 Fisher-Yates rounds, median BCa 95% CI, A/A band from independent allocations. Large-`N` A78 cases repeat this in 6 separate processes and use a sign test.

### 5.1 Issue #52: CMAC / FDL (PR #53)

| Hypothesis | Change | Evidence | Verdict |
| :--- | :--- | :--- | :--- |
| **CMAC-1** | 4-FMA unit-scale fast path (`scaling == 1.0`, IR pre-scaled by `2 / N` at load time) | A78 `1.04–1.20×` on cache-resident FDLs (`N = 512`), neutral when memory-bound; Zen 1 `1.05–1.12×` (19/32 above the A/A band). General `scaling` unchanged (A78 32/32 SAME; Zen 1 32/32 SAME under layout-normalized codegen) | **Accepted** |
| **CMAC-2** | Ordered Hermitian SoA FDL accumulate (`zconvolve_accumulate_soa`) | Zero-allocation, DC/Nyquist purely real; `check_asm` now audits the `dispatch_zconvolve_*` bodies (this exposed and fixed one inner-loop bounds check) | **Accepted** |
| **Layout** | Zen 1 "regression" at small `N` | Deterministic `~10 ns`/call code-layout effect; disappears under `-align-all-functions=6 -align-all-nofallthru-blocks=5` | Documented |

### 5.2 Issue #37: AArch64 NEON (PR #54; issue kept open)

| Hypothesis | Change | Evidence (Cortex-A78) | Verdict |
| :--- | :--- | :--- | :--- |
| **H-D3b** | `native_rfft_max_order` on `aarch64`: `14`/`13` → `16` | RFFT forward `1.08–1.28×`, backward `1.10–1.30×` (`N = 16k..64k`); 169-bit oracle f64 `>= 311 dB`, f32 `>= 136 dB` | **Accepted** |
| **H-D2a** | `f32x4` `load_aos_slice`/`store_aos_slice` in memory order + `unzip`/`zip` (they were per-lane `ld1 {v.s}[k]` gathers) | CFFT f32 `N = 64` `1.135×`, `N = 128..2048` `+0.7..1.6%`; bit-identical | **Accepted** |
| **H-D2b** | `allow_128_radix16_first = false` on `aarch64` | Mixed: `N = 128` `+1.7%`, `N = 1024` `−1.1%`, `N = 4096` `+2.4%` | Rejected & reverted |
| **H-D2c** | CFFT f32 `N = 128` AoS → 4-lane path of the `16×8` codelet (`l1_codelets/order7_neon.rs`) with `aarch64`-only `compiler_fence` sub-pass boundaries; without them LLVM 23 forwards the `mid` round trip through registers | `1.119×` [1.119, 1.120] (A/A 0.2%); frame `1184 → 256 B`. SoA excluded (4-lane SoA frame `1328 B` > `1024 B`) | **Accepted** |
| **H-D3 (KB = 2)** | Runtime unroll ×2 of `radf4`/`radb4` loops (whole-binary probe) | `0.982–1.031×` with mixed signs | Rejected (neutral) |
| **Target** | CFFT f32 `>= 1.02×` `zldsp_fft` | Not met: `0.85–0.95×` (A78, `N = 64..4096`); CI Neoverse-V3 peak `0.937×`. Remaining cost: AoS deinterleave (no safe `ld2` for `f32x4` in `fearless_simd`) | **Open** (#37) |

### 5.3 Issue #35: Bailey & large RFFT (PR #55)

| Hypothesis | Change | Evidence | Verdict |
| :--- | :--- | :--- | :--- |
| **H-B1** | Scalar Bailey orchestrator + `pass1_group`/`pass2_group<const B>` (layout `match` hoisted out of the gather; `chunks_exact` scatter zips `<= 4`; row store `#[inline(always)]`, because the closure form was outlined on `+sse4.2`) | `x86-64-v3` orchestrator: in-loop stack accesses `514–526 → 0`, in-loop `vzeroupper` `10 → 0`, insns `2622 → 192`. **H3 guard** (f32 `b2`): `0` YMM spills, 855 insns (H3: 2995 / 221). A78 f64 `N = 64k/128k` `1.073×`/`1.049×` (11/12 processes, sign test p ≈ 0.003), f32 neutral. CI `x86-64-v3` (EPYC 9V74 vs. 9V45 baseline, normalized by PFFFT/zldsp): CFFT f64 `N = 65536` `1.24–1.35×`, f32 `1.05–1.11×`. Neoverse-N2 `0.99–1.03×`. Bit-identical | **Accepted** |
| **H-B2a** | `native_rfft_max_order` on x86 profiles: `15`/`13` → `16` | CI `x86-64-v3`: RFFT f32 `N = 65536` `1.29–1.33×`; f64 `N = 32768` `1.05–1.28×`, `16384`/`65536` `0.88–1.02×`. Unchanged-size controls sit at `0.72–0.82×` (runner change), so every changed cell is a gain or tie | **Accepted** |
| **H-B2** | Hermitian unpack fused into Bailey pass 2 (`N = 32k..64k`) | Superseded: no default profile routes `RFFT N <= 65536` through cfft-backed Bailey any more | Superseded (follow-up for `N >= 131072`) |
| **H-B3** | `bailey_128_start` on `aarch64`: `16` → `15`/`14`/`17` | A78: start 15 wins at `N = 32768` (f32 `1.029×`, f64 `1.306×`, 6/6); start 14 loses at f64 `16k` (`0.913×`); start 17 loses at `64k` (`0.70×`/`0.86×`). **Neoverse-N2 (CI): start 15 regresses f64 `N = 32768` to `0.80–0.88×`** (A/A `1.01`). The planner cannot tell the two cores apart | **Rejected** (keep `16`) |

### 5.4 Post-`v0.1.1` Follow-Ups

- **#37 (open):** CFFT f32 vs. `zldsp_fft` on NEON. Candidates: a safe `ld2` primitive upstream in `fearless_simd`, and a 4-lane `order8` (`N = 256`) codelet.
- **128-bit schedule candidates in `PlanMode::Measure` / `Wisdom` (Issue #59):** would let hosts like the Cortex-A78 opt into Bailey from `N = 32768` (H-B3 split by microarchitecture).
- **Fused Bailey RFFT unpack for `N >= 131072` (Issue #60):** H-B2 remainder.
- **`twiddle_transpose_scatter` f32x8:** 73 in-loop spills from 16 live YMM (8×8 re/im tile). Needs x86 hardware to evaluate a re/im split.
- **RFFT allocation sensitivity (Issue #58):** CI A/A for `RFFT N = 8k..64k` spans `0.70–1.43×` between independently allocated plans (CFFT stays within about `±3%`), pointing to 4K-aliasing in the native RFFT stages.
- **`check_asm` gap (Issue #56, closed):** non-panicking calls inside hot loops were not flagged (the outlined `+sse4.2` scatter closure in H-B1 passed CI); `--check-hot-calls` now fails on them in all three asm-audit jobs.
- **Headroom:** `order8` f32x8 on `x86-64-v3` sits at `2024 B` of the `2048 B` frame budget. `IntelModern` uses native RFFT up to `16` without Intel-runner evidence in the `v0.1.1` runs.
