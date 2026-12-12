# ADR-001: x86-64 Cache Blocking, 16-YMM Microkernels, and Library-Level Anti-4K-Aliasing

- **Status:** Accepted & Implemented (PR #29, PR #30, PR #31)
- **Date:** 2026-12-11 (amended 2026-12-12 through `main` @ `ff24b22`)
- **Scope:** `x86_64` (SSE4.2 128-bit and AVX2+FMA 256-bit). **Golden Invariant:** zero behavioral or performance regression on `aarch64` NEON.

## 1. Context & Forensic Findings (Phase 0)

Forensic benchmarking and disassembly on `main` (`1d6aa0f`) across Intel Xeon 6973P-C/6975P-C (CI), AMD Ryzen 3 PRO 2300U Zen 1 (physical host, core 2 pinned), and ARM Cortex-A78 (physical host, `cpu7` pinned) exposed five root causes specific to `x86_64`:

1. **Out-of-L1d Stockham Valley (`CFFT f32 8k–16k`, `CFFT f64 4k–32k`)**:
   - `src/plan/mod.rs` fixed `stockham_limit = 15` (`f32`) and `16` (`f64`) on 256-bit targets, keeping `CFFT f32 8k/16k` (128–256 KiB ping-pong) and `CFFT f64 4k..32k` (128 KiB–1 MiB ping-pong) in 6–7 full Stockham passes instead of 2-pass Bailey 4-Step.
2. **Bailey 256-bit L1d Overflow on Zen 1 (`src/kernels/bailey/`)**:
   - On 256-bit targets, `BaileyState` allocated `5` scratch buffers (`B = 4` gather batching = `5 × 16 KiB = 80 KiB` at `N = 65536`), overflowing Zen 1's 32 KiB L1d (and Xeon's 48 KiB L1d) while also executing `VertStage::Radix8` with YMM spills. Consequently, Bailey regressed on Zen 1 (`CFFT f32`: `18.2 → 14.9 → 13.5 GFLOPS`; `CFFT f64`: `9.7 → 5.9 GFLOPS`).
3. **16-YMM Register Saturation, GPR Spills (9-way `.zip()`), and `vzeroupper` Bloat**:
   - `llvm-objdump` / `check_asm.py` on `SalatielPC` measured `562–602` spills (`103` YMM spills in `execute_stockham_cfft_256<f64>`), `1048–1080 B` frames, and `122–150` `vzeroupper` instructions (including non-inlined `Zip::new` calls and cold panic pads).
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
2. **Takahashi, D. (2019).** *Fast Fourier Transform Algorithms for Parallel Computers.* High-Performance Computing Series 2, Springer. DOI: `10.1007/978-981-13-9965-7`.
   - Blocked six-step/four-step FFT with $O(\sqrt{N})$ L1-resident scratch and transposed output eliminating the redundant final global transpose.
3. **Frigo, M. & Johnson, S. G. (2005).** *"The Design and Implementation of FFTW3."* *Proceedings of the IEEE*, 93(2), 216–231. DOI: `10.1109/JPROC.2004.840301`.
   - Demonstrates why per-architecture planning (matching register count and L1d associativity), runtime empirical measurement, and host-scoped wisdom outperform one-size-fits-all schedules.
4. **Sorensen, H. V., Jones, D. L., Heideman, M. T., & Burrus, C. S. (1987).** *"Real-Valued Fast Fourier Transform Algorithms."* *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 35(6), 849–863.
   - Establishes the trade-off between direct real-valued Stockham FFT (optimal while L1d-resident) and length-$N/2$ complex FFT + symmetric Hermitian unpack (optimal when combined with cache-blocked $N/2$ CFFT).
5. **Fog, A. (2024).** *The Microarchitecture of Intel, AMD, and VIA CPUs* & *Instruction Tables*. Technical University of Denmark.
   - Documents x86-64 16-YMM register budget, 4K-aliasing store-to-load forwarding stalls (`±128–256 B mod 4096 B`), Port 5 shuffle saturation (`vperm2f128`/`vshufps`), and Zen 1 double-pumped 128-bit AVX2 execution vs. native 256-bit Zen 3–5 / Intel Xeon.

## 3. Architectural Decisions (PR #29 Foundation)

1. **Isolated Per-Architecture Tuning (`src/plan/tuning.rs`)**:
   - Centralize architecture-specific thresholds and kernel policies (`#[cfg(target_arch = "x86_64")]` vs. `#[cfg(target_arch = "aarch64")]`): Stockham/Bailey byte-footprint cutoffs, vertical Bailey radix policy, 256-bit Bailey batch size `B`, and `native_rfft_max_order`.
   - Guarantee `aarch64` NEON paths remain bit-identical and untouched.
2. **Codegen Hygiene & Extended Assembly Audit**:
   - Extend `scripts/check_asm.py` to cover `rfft_native`, `l1_codelets`, and `bailey`, enforcing zero inner-loop panics/allocs, bounded stack frames, and reporting inner-loop spills and `vzeroupper` counts (`lo <= addr <= hi`) separately from cold pads.
   - Fix `StageType::Radix8` dispatch in `execute_stockham_cfft_256` and `execute_stockham_cfft_256_rfft_fused`.
   - Replace 9-way `.chunks_exact().zip()` chains with low-GPR-pressure slice loops; eliminate simultaneous 16-complex (`32 YMM`) live sets in `order7` and add a zero-spill `16×16` L1 codelet for `order8` (`N = 256`).
   - Add library-level 4K-aliasing workspace cache-coloring (`split_colored_cfft_workspace`) in `CfftState` without masking A/A drift in the benchmark harness.
3. **L1d-Bounded Bailey 4-Step on `x86_64`**:
   - Reduce 256-bit Bailey batching from `B = 4` (`5` scratch buffers, `80 KiB`) to `B = 1` or `B = 2` (`<= 24 KiB` fitting inside 32 KiB L1d) and switch `plan_vert_stages` on `x86_64` to zero-spill `Radix4` stages (`X86ZeroSpillRadix4`).

## 4. Implementation Outcomes, Empirical Ablations & Post-PR #29 Amendments (PR #30–#31)

Following PR #29 (`5fd4dbe`), PR #30 (`0d77310`) and PR #31 (`ff24b22`) decomposed the codebase into modular files (`<= 800 LOC`), executed strict 1-hypothesis-per-commit x86-64 ablations gated against the real A/A noise floor on `SalatielPC` (AMD Ryzen 3 PRO 2300U Zen 1, `taskset -c 2`, 31 Fisher-Yates rounds) and multi-ISA CI runners, and upgraded the static planner into a microarchitecture-aware adaptive planner:

### 4.1 Phase 2 Isolated x86-64 Ablations (PR #30)

| Hypothesis | Target / Change | Empirical Result (Zen 1 A/A Band `0.980×..1.021×` + CI + Disassembly) | Verdict |
| :--- | :--- | :--- | :--- |
| **H1** | Lower `stockham_256_limit_f64: 16 → 14` | Regressed Zen 1 `CFFT f64`: `16k` `-7.3%`, `32k` `-9.3%` outside A/A band | **Rejected & reverted** |
| **H2** | Harden 4K-aliasing (`±256 B`, `CFFT_COLOR_SLOTS = 16`, `+0..+192 B` quadrant guards) + `+64 B` quadrant read-stride padding in `radix256/stockham.rs` | Lifted Zen 1 & EPYC 7763 `CFFT f64 4k..32k` (`+3.7%` to `+7.9%` vs. PFFFT/zldsp; `32k: 10.23 → 10.61 GF/s`) | **Accepted** (gated by `use_stockham_quad_pad`) |
| **H3** | Split `execute_bailey_b1/b2` + inline `_inner` helpers | Reduced `b1` (`f64`) spills, but inflated `b2` (`f32`) to 2,995 insns / 221 YMM spills and regressed `64k` (`0.731× PFFFT`) | **Rejected & reverted** |
| **H4** | Outline `order8_lane8_pass{1,2}_block` (`inline(never)` + `simd.vectorize`) | Cut `order8` stack `2024 B → 992 B`, but 4× `call` + `vzeroupper` regressed `N = 256` by `~-7.5%` on both `x86-64-v3` and `+sse4.2` | **Rejected & reverted** |
| **H4b** | `order = 9` (`N = 512`, `radix8_first_256` $\eta_{\text{vec}} = 0.37$) | 256-bit Stockham has no `Radix2`; `order = 9` structurally requires one odd `Radix8` stage (`3+2+2+2`), where untwiddled `Radix8FirstPass` is strictly lightest | **Documented (no edit)** |
| **H5** | Safe interleaved-complex `f32x8` L1 codelet (`order6_interleaved.rs`, 4×4×4 DIF, canonicalized `0.0` twiddles) for `CFFT f32 N = 64` | Raised $\eta_{\text{vec}}$ `0.530 → 0.619`, cut `vperm2f128` `32 → 24` and shuffles `122 → 96`; Zen 1 `+35.3%..+38.0%` (`17.61 → 23.84..24.30 GF/s`), EPYC 7763 `1.922× PFFFT` | **Accepted** (x86-64 only via `ArchTuning`) |
| **H5b** | Expand interleaved `f32x8` to `2×64` (`N = 128`) and `4×64` (`N = 256`) | Zeroed `N = 256` stack, but extra L1 passes + 98 cross-lane permutes regressed `N = 128` (`-6.9%`) and `N = 256` (`-5.6%`) vs. 2-pass AoSoA | **Rejected & reverted** |

### 4.2 Microarchitecture-Aware Planner & `Wisdom` (PR #30 Phase 3)

The Phase 2 data proved that no single static x86-64 heuristic is optimal across AMD Zen 1 (`32 KiB L1d / 512 KiB L2`), AMD Zen 3–5 (`1–2 MiB L2`), and Intel Emerald/Granite Rapids (`48 KiB 12-way L1d`):

- Added 100% safe host detection (`src/plan/microarch.rs`, `/proc/cpuinfo` + sysfs under `std`, static `target_arch` under `no_std`, no unsafe `__cpuid`, no `avx512f → Intel` misattribution for Zen 4/5).
- Plumbed `ArchTuning` explicitly into every plan (`CfftState`, `BaileyState`, `radix256`, `order6`, `rfft_native`) with `use_stockham_quad_pad = false` conservatively on `IntelModern`.
- Added `PlanMode::{Deterministic, Measure}` (`< ~20 ms` bounded measurement under `std`) and host-scoped `Wisdom` (`timeless-fft-wisdom-v1`, strict `(domain, order, schedule)` validation, FFTW3-style cross-CPU fingerprint isolation). On `SalatielPC` (Zen 1), `PlanMode::Measure` discovered `+20.0%` in `CFFT f32 N = 32768` (`stockham256-pad` over `bailey256-b1`, A/A `0.69%`) and `+27.0%..+36.2%` in `RFFT f64 N = 16384..65536` (`native-rfft` over `cfft-backed`, A/A `<= 1.63%`) while keeping `PlanMode::Deterministic` zero-overhead.

### 4.3 Full-ISA Metrology & Post-PR #30 Ergonomics (PR #30 Phase 4 & PR #31)

- Extended the 169-bit `mpmath` oracle (`examples/oracle_dump.rs` with `#![forbid(unsafe_code)]`) across AVX2+FMA, forced 128-bit `Level::Sse4_2`, and `aarch64-neon` (`ubuntu-24.04-arm`) in CI, plus Ergün + bit-exact dyadic verification up to `order = 20` (`N = 1,048,576`).
- Added branchless dyadic `*_normalized` backward variants (`src/api/scale.rs`) and the bidirectional `UnorderedSpectrum<F>` ↔ ordered Hermitian bridge (`src/kernels/rfft_native/unordered_reorder.rs`) with zero modification to existing unnormalized hot kernels.

### 4.4 Remaining Open Follow-Ups (Tracked in Issue #25)

- **Intel Xeon Emerald/Granite Rapids `CFFT f64 4k..32k`**: H2 padded read quadrants (`in_q0..in_q3`), while `radix4_stage_256_inner` write offsets (`double_width * {0,1,2,3}`) remain exact multiples of `4096 B` in `f64` (`width = 256..2048`), correlating with the `~0.41× PFFFT` cliff observed on Xeon 8573C CI. Evaluating write-side stride padding or a cache-oblivious Six-Step path is tracked for post-`v0.1.0`.
- **Native 512-bit AVX-512 & WASM/RVV Audits**: Tracked under Milestone 3 (`v0.2.0`).
