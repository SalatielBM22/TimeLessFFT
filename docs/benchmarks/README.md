# Comparative Benchmarks (`zldsp-fft-rs` vs C++ `zldsp_fft`, `realfft 3.5`, `microfft 0.6`)

All comparative benchmarks are separated by **architecture**, **instruction set**, and **reference library** (`N = 64..65536`, 11-round median latency in `µs`, p95 latency, and effective throughput `MFLOPS = c * N * log2(N) / t`, with `c = 5.0` for CFFT and `c = 2.5` for RFFT).

## 1. Multi-ISA Comparative CI Artifacts (`docs/benchmarks/ci/`)

Generated automatically by [`.github/workflows/bench.yml`](../../.github/workflows/bench.yml) using `benches/compare_cpp/cpp_bench.cpp` (upstream `ZL-Audio/zldsp_fft` + Google Highway), `benches/compare_rs/` (`zldsp-fft-rs`, `realfft 3.5`, `microfft 0.6`), and `scripts/plot_ci_benchmarks.py`.

### 1.1 `aarch64-neon-128bit` (ARM Neoverse-V3)

- Raw CSV: [`ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv`](./ci/aarch64-neon-128bit/bench_aarch64-neon-128bit.csv)
- Summary: [`ci/aarch64-neon-128bit/summary.md`](./ci/aarch64-neon-128bit/summary.md)

![Throughput — aarch64-neon-128bit](./ci/aarch64-neon-128bit/throughput_aarch64-neon-128bit.png)

![Speedup — aarch64-neon-128bit](./ci/aarch64-neon-128bit/speedup_aarch64-neon-128bit.png)

### 1.2 `x86_64-avx2-fma-256bit` (Intel Xeon 6975P-C, `x86-64-v3`)

- Raw CSV: [`ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv`](./ci/x86_64-avx2-fma-256bit/bench_x86_64-avx2-fma-256bit.csv)
- Summary: [`ci/x86_64-avx2-fma-256bit/summary.md`](./ci/x86_64-avx2-fma-256bit/summary.md)

![Throughput — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/throughput_x86_64-avx2-fma-256bit.png)

![Speedup — x86_64-avx2-fma-256bit](./ci/x86_64-avx2-fma-256bit/speedup_x86_64-avx2-fma-256bit.png)

### 1.3 `x86_64-sse42` (Intel Xeon 6973P-C, `+sse4.2` Binary + Runtime AVX2 Dispatch)

- Raw CSV: [`ci/x86_64-sse42/bench_x86_64-sse42.csv`](./ci/x86_64-sse42/bench_x86_64-sse42.csv)
- Summary: [`ci/x86_64-sse42/summary.md`](./ci/x86_64-sse42/summary.md)

![Throughput — x86_64-sse42](./ci/x86_64-sse42/throughput_x86_64-sse42.png)

![Speedup — x86_64-sse42](./ci/x86_64-sse42/speedup_x86_64-sse42.png)

## 2. Mobile ARM64 Cortex-A78 Paired Benchmarks (Pinned `taskset 80`, NEON 128-bit)

- **Hardware**: Motorola Edge 40 Neo (MediaTek Dimensity 7030, ARM64 Cortex-A78 pinned via `taskset 80`, NEON 128-bit)
- **Raw Data & Plot Script**:
  - [`cortex_a78_phase4_final.csv`](./cortex_a78_phase4_final.csv) (Phase 4: `R16First + R4*` valley elimination)
  - [`cortex_a78_phase3_r16.csv`](./cortex_a78_phase3_r16.csv) (Phase 3: symbolic `R16 + R8`)
  - [`cortex_a78_phase2_r8.csv`](./cortex_a78_phase2_r8.csv) (Phase 2: symbolic `R8`)
  - [`plot_benchmarks.py`](./plot_benchmarks.py)

![Throughput Comparison on ARM64 Cortex-A78](./cortex_a78_throughput.png)

![Relative Speedup on ARM64 Cortex-A78](./cortex_a78_speedup.png)
