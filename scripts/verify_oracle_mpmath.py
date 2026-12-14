#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Metrological >=128-bit Python `mpmath` oracle for `TimeLessFFT` (Gates G1 & G2).

Validates `Cfft` and `Rfft` (`f32` and `f64`) against an independent >=128-bit
(`mp.dps = 50`, 169-bit significand) `mpmath` ground-truth DFT/FFT

Usage:
  python3 scripts/verify_oracle_mpmath.py
  python3 scripts/verify_oracle_mpmath.py --emit-golden tests/mpmath_golden.rs
"""

from __future__ import annotations

import argparse
import math
import struct
import subprocess
import sys
from pathlib import Path

import mpmath as mp

try:
    import gmpy2  # type: ignore[import-not-found]
except ImportError:
    gmpy2 = None

# 50 decimal digits ~= 166-169 bits of significand (strictly > IEEE-754 binary128).
mp.mp.dps = 50
GMPY2_PREC_BITS = 169


def deterministic_complex_input(n: int, dtype: str) -> list[tuple[float, float]]:
    """Deterministic broadband pseudo-random stimulus quantized to target IEEE-754 dtype."""
    fmt = "<f" if dtype == "f32" else "<d"
    out: list[tuple[float, float]] = []
    for i in range(n):
        re_raw = math.sin(i * 0.137 + 0.3) + 0.5 * math.cos(i * 0.419 - 0.7)
        im_raw = math.cos(i * 0.271 - 0.2) - 0.3 * math.sin(i * 0.613 + 0.5)
        re = struct.unpack(fmt, struct.pack(fmt, re_raw))[0]
        im = struct.unpack(fmt, struct.pack(fmt, im_raw))[0]
        out.append((re, im))
    return out


def deterministic_real_input(n: int, dtype: str) -> list[float]:
    fmt = "<f" if dtype == "f32" else "<d"
    out: list[float] = []
    for i in range(n):
        raw = math.sin(i * 0.173 + 0.2) + 0.4 * math.cos(i * 0.521 - 0.4)
        out.append(struct.unpack(fmt, struct.pack(fmt, raw))[0])
    return out


def mpmath_dft_naive(x: list[mp.mpc]) -> list[mp.mpc]:
    """Direct O(N^2) definition DFT in >=128-bit mpmath (used to self-test Cooley-Tukey)."""
    n = len(x)
    two_pi_over_n = -2 * mp.pi / n
    out = []
    for k in range(n):
        acc = mp.mpc(0, 0)
        for m in range(n):
            angle = two_pi_over_n * (m * k % n)
            acc += x[m] * mp.mpc(mp.cos(angle), mp.sin(angle))
        out.append(acc)
    return out


def mpmath_fft_128(x: list[mp.mpc]) -> list[mp.mpc]:
    """Exact iterative radix-2 Cooley-Tukey forward FFT in >=128-bit mpmath."""
    n = len(x)
    assert n > 0 and (n & (n - 1)) == 0
    bits = n.bit_length() - 1
    a = [mp.mpc(0, 0)] * n
    for i in range(n):
        rev = int(f"{i:0{bits}b}"[::-1], 2) if bits > 0 else 0
        a[rev] = x[i]

    size = 2
    while size <= n:
        half = size >> 1
        step = -2 * mp.pi / size
        w_table = [mp.mpc(mp.cos(step * j), mp.sin(step * j)) for j in range(half)]
        for start in range(0, n, size):
            for j in range(half):
                u = a[start + j]
                v = a[start + j + half] * w_table[j]
                a[start + j] = u + v
                a[start + j + half] = u - v
        size <<= 1
    return a


def gmpy2_fft_169(x_pairs: list[tuple[float, float]]) -> list[mp.mpc]:
    """Exact iterative radix-2 Cooley-Tukey forward FFT in 169-bit gmpy2.mpc."""
    assert gmpy2 is not None
    n = len(x_pairs)
    assert n > 0 and (n & (n - 1)) == 0
    bits = n.bit_length() - 1
    with gmpy2.local_context(precision=GMPY2_PREC_BITS):
        a = [gmpy2.mpc(0, 0)] * n
        for i, (re, im) in enumerate(x_pairs):
            rev = int(f"{i:0{bits}b}"[::-1], 2) if bits > 0 else 0
            a[rev] = gmpy2.mpc(gmpy2.mpfr(re), gmpy2.mpfr(im))

        two_pi = 2 * gmpy2.const_pi()
        size = 2
        while size <= n:
            half = size >> 1
            step = -two_pi / size
            w_table = [gmpy2.mpc(gmpy2.cos(step * j), gmpy2.sin(step * j)) for j in range(half)]
            for start in range(0, n, size):
                for j in range(half):
                    u = a[start + j]
                    v = a[start + j + half] * w_table[j]
                    a[start + j] = u + v
                    a[start + j + half] = u - v
            size <<= 1
        return [mp.mpc(mp.mpf(str(z.real)), mp.mpf(str(z.imag))) for z in a]


def fft_169bit(x_pairs: list[tuple[float, float]]) -> list[mp.mpc]:
    """169-bit exact DFT via gmpy2 (fast C MPFR/MPC) with mpmath radix-2 fallback."""
    if gmpy2 is not None:
        return gmpy2_fft_169(x_pairs)
    x_mp = [mp.mpc(mp.mpf(re), mp.mpf(im)) for re, im in x_pairs]
    return mpmath_fft_128(x_mp)


def self_test_mpmath_oracle() -> None:
    """Verify 169-bit Cooley-Tukey (gmpy2/mpmath) against direct O(N^2) mpmath DFT at N=64."""
    inp_pairs = deterministic_complex_input(64, "f64")
    inp = [mp.mpc(mp.mpf(re), mp.mpf(im)) for re, im in inp_pairs]
    ref_naive = mpmath_dft_naive(inp)
    ref_fft = fft_169bit(inp_pairs)
    max_err = max(abs(a - b) for a, b in zip(ref_naive, ref_fft))
    assert max_err < mp.mpf("1e-45"), f"169-bit oracle self-test failed: max_err={max_err}"


def snr_db_mp(dut: list[mp.mpc], ref: list[mp.mpc]) -> float:
    sig = mp.mpf(0)
    err = mp.mpf(0)
    for d, r in zip(dut, ref):
        sig += abs(r) ** 2
        err += abs(d - r) ** 2
    if err == 0:
        return 999.0
    return float(10 * mp.log10(sig / err))


def parseval_rel_err_mp(x_time: list[mp.mpc], x_freq: list[mp.mpc], is_rfft: bool) -> float:
    n = len(x_time)
    e_time = sum(abs(v) ** 2 for v in x_time)
    if is_rfft:
        # Half-spectrum: DC and Nyquist once, interior bins twice.
        e_freq = abs(x_freq[0]) ** 2 + abs(x_freq[-1]) ** 2
        for v in x_freq[1:-1]:
            e_freq += 2 * (abs(v) ** 2)
        e_freq /= n
    else:
        e_freq = sum(abs(v) ** 2 for v in x_freq) / n
    return float(abs(e_freq - e_time) / e_time)


def run_rust_oracle_dump(bin_path: Path, kind: str, dtype: str, order: int, raw_in: bytes, level: str = "auto") -> bytes:
    proc = subprocess.run(
        [str(bin_path), kind, dtype, str(order), level],
        input=raw_in,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def audit_case(bin_path: Path, kind: str, dtype: str, order: int, level: str = "auto") -> tuple[float, float, float]:
    n = 1 << order
    fmt = "<f" if dtype == "f32" else "<d"
    elem_bytes = 4 if dtype == "f32" else 8

    if kind == "cfft":
        inp = deterministic_complex_input(n, dtype)
        raw_in = b"".join(struct.pack(fmt, re) + struct.pack(fmt, im) for re, im in inp)
        raw_out = run_rust_oracle_dump(bin_path, kind, dtype, order, raw_in, level=level)
        fwd_bytes = n * 2 * elem_bytes
        fwd_raw = raw_out[:fwd_bytes]
        rt_raw = raw_out[fwd_bytes : 2 * fwd_bytes]

        dut_fwd = [
            mp.mpc(
                mp.mpf(struct.unpack_from(fmt, fwd_raw, i * 2 * elem_bytes)[0]),
                mp.mpf(struct.unpack_from(fmt, fwd_raw, i * 2 * elem_bytes + elem_bytes)[0]),
            )
            for i in range(n)
        ]
        dut_rt = [
            mp.mpc(
                mp.mpf(struct.unpack_from(fmt, rt_raw, i * 2 * elem_bytes)[0]) / n,
                mp.mpf(struct.unpack_from(fmt, rt_raw, i * 2 * elem_bytes + elem_bytes)[0]) / n,
            )
            for i in range(n)
        ]
        x_mp = [mp.mpc(mp.mpf(re), mp.mpf(im)) for re, im in inp]
        ref_fwd = mpmath_fft_128(x_mp)
        snr_fwd = snr_db_mp(dut_fwd, ref_fwd)
        snr_rt = snr_db_mp(dut_rt, x_mp)
        pars = parseval_rel_err_mp(x_mp, dut_fwd, is_rfft=False)
        return snr_fwd, snr_rt, pars
    else:
        inp_r = deterministic_real_input(n, dtype)
        raw_in = b"".join(struct.pack(fmt, x) for x in inp_r)
        raw_out = run_rust_oracle_dump(bin_path, kind, dtype, order, raw_in, level=level)
        spec_len = n // 2 + 1
        fwd_bytes = spec_len * 2 * elem_bytes
        fwd_raw = raw_out[:fwd_bytes]
        rt_raw = raw_out[fwd_bytes : fwd_bytes + n * elem_bytes]

        dut_fwd = [
            mp.mpc(
                mp.mpf(struct.unpack_from(fmt, fwd_raw, i * 2 * elem_bytes)[0]),
                mp.mpf(struct.unpack_from(fmt, fwd_raw, i * 2 * elem_bytes + elem_bytes)[0]),
            )
            for i in range(spec_len)
        ]
        rfft_scale = n // 2
        dut_rt = [
            mp.mpc(mp.mpf(struct.unpack_from(fmt, rt_raw, i * elem_bytes)[0]) / rfft_scale, mp.mpf(0))
            for i in range(n)
        ]
        x_mp = [mp.mpc(mp.mpf(x), mp.mpf(0)) for x in inp_r]
        ref_fwd = mpmath_fft_128(x_mp)[:spec_len]
        snr_fwd = snr_db_mp(dut_fwd, ref_fwd)
        snr_rt = snr_db_mp(dut_rt, x_mp)
        pars = parseval_rel_err_mp(x_mp, dut_fwd, is_rfft=True)
        return snr_fwd, snr_rt, pars


def deterministic_real_kernel(n: int, dtype: str) -> list[float]:
    fmt = "<f" if dtype == "f32" else "<d"
    out: list[float] = []
    for i in range(n):
        raw = 0.6 * math.cos(i * 0.239 - 0.5) - 0.35 * math.sin(i * 0.677 + 0.8)
        out.append(struct.unpack(fmt, struct.pack(fmt, raw))[0])
    return out


def mpmath_ifft_128(x: list[mp.mpc]) -> list[mp.mpc]:
    """Exact normalized inverse FFT via conjugation in >=128-bit mpmath."""
    n = len(x)
    conj = [mp.conj(z) for z in x]
    fwd = mpmath_fft_128(conj)
    return [mp.conj(z) / n for z in fwd]


def audit_rfft_uconv(bin_path: Path, dtype: str, order: int, level: str = "auto") -> float:
    """Validate forward_unordered + zconvolve_accumulate + backward_unordered vs 169-bit circular convolution."""
    n = 1 << order
    fmt = "<f" if dtype == "f32" else "<d"
    elem_bytes = 4 if dtype == "f32" else 8
    x_r = deterministic_real_input(n, dtype)
    h_r = deterministic_real_kernel(n, dtype)
    raw_in = b"".join(struct.pack(fmt, v) for v in x_r) + b"".join(struct.pack(fmt, v) for v in h_r)
    raw_out = run_rust_oracle_dump(bin_path, "rfft_uconv", dtype, order, raw_in, level=level)
    dut = [mp.mpc(mp.mpf(struct.unpack_from(fmt, raw_out, i * elem_bytes)[0]), mp.mpf(0)) for i in range(n)]

    x_mp = [mp.mpc(mp.mpf(v), mp.mpf(0)) for v in x_r]
    h_mp = [mp.mpc(mp.mpf(v), mp.mpf(0)) for v in h_r]
    fx = mpmath_fft_128(x_mp)
    fh = mpmath_fft_128(h_mp)
    ref = mpmath_ifft_128([a * b for a, b in zip(fx, fh)])
    return snr_db_mp(dut, ref)


def audit_bailey_65536(bin_path: Path, dtype: str, stimulus: str = "multitone", level: str = "auto") -> tuple[float, float, float]:
    """Validate Bailey 4-Step (N=65536) against exact 169-bit DFT of the quantized input x_q."""
    order = 16
    n = 1 << order
    fmt = "<f" if dtype == "f32" else "<d"
    elem_bytes = 4 if dtype == "f32" else 8

    inp_q: list[tuple[float, float]] = []
    x_mp: list[mp.mpc] = []
    if stimulus == "dyadic":
        # Bit-exact dyadic tones: k in {0, N/4, N/2, 3N/4} where exp(2*pi*i*n*k/N) in {1, i, -1, -i}.
        # Every sample is exact in IEEE-754 f32 and f64 (zero input quantization error).
        c0, c1, c2, c3 = 0.5, 1.0, -0.75, 0.25
        for idx in range(n):
            m4 = idx & 3
            # k=0: +c0; k=N/2: +c2*(-1)^idx
            re = c0 + (c2 if (idx & 1) == 0 else -c2)
            im = 0.0
            # k=N/4: +c1 * i^idx; k=3N/4: +c3 * (-i)^idx
            if m4 == 0:
                re += c1 + c3
            elif m4 == 1:
                im += c1 - c3
            elif m4 == 2:
                re -= c1 + c3
            else:
                im -= c1 - c3
            re_q = struct.unpack(fmt, struct.pack(fmt, re))[0]
            im_q = struct.unpack(fmt, struct.pack(fmt, im))[0]
            inp_q.append((re_q, im_q))
            x_mp.append(mp.mpc(mp.mpf(re_q), mp.mpf(im_q)))
    else:
        # General multi-tone stimulus quantized to target IEEE-754 dtype;
        # ref_fwd is computed as exact 169-bit DFT(x_q) so SNR measures purely FFT rounding error.
        tones = [(7, 1.0), (53117, -0.5)]
        two_pi_over_n = 2.0 * math.pi / n
        for idx in range(n):
            re_raw = 0.0
            im_raw = 0.0
            for k, amp in tones:
                ang = two_pi_over_n * ((idx * k) % n)
                re_raw += amp * math.cos(ang)
                im_raw += amp * math.sin(ang)
            re_q = struct.unpack(fmt, struct.pack(fmt, re_raw))[0]
            im_q = struct.unpack(fmt, struct.pack(fmt, im_raw))[0]
            inp_q.append((re_q, im_q))
            x_mp.append(mp.mpc(mp.mpf(re_q), mp.mpf(im_q)))

    raw_in = b"".join(struct.pack(fmt, re) + struct.pack(fmt, im) for re, im in inp_q)
    raw_out = run_rust_oracle_dump(bin_path, "cfft", dtype, order, raw_in, level=level)
    fwd_bytes = n * 2 * elem_bytes
    fwd_raw = raw_out[:fwd_bytes]
    rt_raw = raw_out[fwd_bytes : 2 * fwd_bytes]

    dut_fwd = [
        mp.mpc(
            mp.mpf(struct.unpack_from(fmt, fwd_raw, i * 2 * elem_bytes)[0]),
            mp.mpf(struct.unpack_from(fmt, fwd_raw, i * 2 * elem_bytes + elem_bytes)[0]),
        )
        for i in range(n)
    ]
    dut_rt = [
        mp.mpc(
            mp.mpf(struct.unpack_from(fmt, rt_raw, i * 2 * elem_bytes)[0]) / n,
            mp.mpf(struct.unpack_from(fmt, rt_raw, i * 2 * elem_bytes + elem_bytes)[0]) / n,
        )
        for i in range(n)
    ]

    ref_fwd = fft_169bit(inp_q)
    snr_fwd = snr_db_mp(dut_fwd, ref_fwd)
    snr_rt = snr_db_mp(dut_rt, x_mp)
    pars = parseval_rel_err_mp(x_mp, dut_fwd, is_rfft=False)
    return snr_fwd, snr_rt, pars


def emit_golden_rust(out_path: Path) -> None:
    """Emit exact 169-bit mpmath golden vectors as bit-exact f64 constants for `tests/fft_tests.rs`."""
    lines = [
        "// Licensed under the Apache License, Version 2.0.",
        "// AUTO-GENERATED by `scripts/verify_oracle_mpmath.py --emit-golden`.",
        "// Reference spectra computed in >=128-bit `mpmath` (`mp.dps = 50`, 169-bit significand).",
        "",
    ]
    for order in (6, 7, 8, 9, 10):
        n = 1 << order
        inp = deterministic_complex_input(n, "f64")
        x_mp = [mp.mpc(mp.mpf(re), mp.mpf(im)) for re, im in inp]
        ref = mpmath_fft_128(x_mp)
        lines.append(f"pub const CFFT_F64_N{n}_IN_BITS: &[(u64, u64)] = &[")
        for re, im in inp:
            rb = struct.unpack("<Q", struct.pack("<d", re))[0]
            ib = struct.unpack("<Q", struct.pack("<d", im))[0]
            lines.append(f"    (0x{rb:016x}, 0x{ib:016x}),")
        lines.append("];")
        lines.append(f"pub const CFFT_F64_N{n}_REF_BITS: &[(u64, u64)] = &[")
        for z in ref:
            rb = struct.unpack("<Q", struct.pack("<d", float(z.real)))[0]
            ib = struct.unpack("<Q", struct.pack("<d", float(z.imag)))[0]
            lines.append(f"    (0x{rb:016x}, 0x{ib:016x}),")
        lines.append("];")
        lines.append("")
    out_path.write_text("\n".join(lines))
    print(f"Emitted 169-bit mpmath golden vectors -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["auto", "sse42", "fallback"], default="auto", help="SIMD level passed to oracle_dump")
    parser.add_argument("--emit-golden", type=Path, default=None)
    args = parser.parse_args()

    self_test_mpmath_oracle()
    print(f"mpmath oracle self-test PASS (dps={mp.mp.dps}, prec={mp.mp.prec} bits > 128-bit)")

    if args.emit_golden is not None:
        emit_golden_rust(args.emit_golden)
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    import json
    build_proc = subprocess.run(
        ["cargo", "build", "--release", "--example", "oracle_dump", "--message-format=json"],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        check=True,
        text=True,
    )
    bin_path = None
    for line in build_proc.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "oracle_dump" and msg.get("executable"):
            bin_path = Path(msg["executable"])
    if bin_path is None:
        bin_path = repo_root / "target" / "release" / "examples" / "oracle_dump"

    cases = [
        ("cfft", "f32", 0),
        ("cfft", "f32", 1),
        ("cfft", "f32", 2),
        ("cfft", "f32", 3),
        ("cfft", "f32", 4),
        ("cfft", "f32", 5),
        ("cfft", "f32", 6),
        ("cfft", "f32", 7),
        ("cfft", "f32", 8),
        ("cfft", "f32", 9),
        ("cfft", "f32", 10),
        ("cfft", "f32", 12),
        ("cfft", "f64", 0),
        ("cfft", "f64", 1),
        ("cfft", "f64", 2),
        ("cfft", "f64", 3),
        ("cfft", "f64", 4),
        ("cfft", "f64", 5),
        ("cfft", "f64", 6),
        ("cfft", "f64", 7),
        ("cfft", "f64", 8),
        ("cfft", "f64", 9),
        ("cfft", "f64", 10),
        ("cfft", "f64", 12),
        ("rfft", "f32", 1),
        ("rfft", "f32", 2),
        ("rfft", "f32", 3),
        ("rfft", "f32", 4),
        ("rfft", "f32", 5),
        ("rfft", "f32", 6),
        ("rfft", "f32", 7),
        ("rfft_cb", "f32", 7),
        ("rfft", "f32", 8),
        ("rfft", "f32", 9),
        ("rfft", "f32", 10),
        ("rfft", "f32", 11),
        ("rfft", "f64", 1),
        ("rfft", "f64", 2),
        ("rfft", "f64", 3),
        ("rfft", "f64", 4),
        ("rfft", "f64", 5),
        ("rfft", "f64", 6),
        ("rfft", "f64", 7),
        ("rfft_cb", "f64", 7),
        ("rfft", "f64", 8),
        ("rfft", "f64", 9),
        ("rfft", "f64", 10),
        ("rfft", "f64", 11),
        # Large native RFFT (`native_rfft_max_order = 16`, aarch64 #37, x86 #35); cfft-backed elsewhere
        ("rfft", "f32", 14),
        ("rfft", "f64", 14),
        ("rfft", "f32", 16),
        ("rfft", "f64", 16),
        # N = 32768: 256-bit Bailey (x86 f32) / 128-bit hybrid DIF (#35 H-B1/H-B3)
        ("cfft", "f32", 15),
        ("cfft", "f64", 15),
    ]

    print(f"# verify_oracle_mpmath: level={args.level}")
    print(f"{'Kind':<8} {'Type':<4} {'N':>6} | {'SNR_fwd (dB)':>13} | {'SNR_rt (dB)':>12} | {'Parseval err':>13} | Status")
    print("-" * 80)
    failed = False
    for kind, dtype, order in cases:
        snr_fwd, snr_rt, pars = audit_case(bin_path, kind, dtype, order, level=args.level)
        min_fwd = 125.0 if dtype == "f32" else 300.0
        min_rt = 123.0 if dtype == "f32" else 295.0
        max_pars = 5e-6 if dtype == "f32" else 1e-14
        ok = (snr_fwd >= min_fwd) and (snr_rt >= min_rt) and (pars < max_pars)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed = True
        print(f"{kind:<8} {dtype:<4} {1 << order:>6} | {snr_fwd:>13.2f} | {snr_rt:>12.2f} | {pars:>13.3e} | {status}")

    # Bailey 4-Step N=65536 (f32 & f64): exact 169-bit DFT over quantized input (multi-tone + bit-exact dyadic)
    backend = "gmpy2" if gmpy2 is not None else "mpmath"
    print(f"# Bailey N=65536 exact 169-bit DFT(x_q) backend: {backend}")
    for stimulus, label in (("multitone", "bailey"), ("dyadic", "b-dyad")):
        for dtype in ("f32", "f64"):
            snr_fwd, snr_rt, pars = audit_bailey_65536(bin_path, dtype, stimulus=stimulus, level=args.level)
            min_fwd = 115.0 if dtype == "f32" else 280.0
            min_rt = 115.0 if dtype == "f32" else 280.0
            max_pars = 1e-5 if dtype == "f32" else 1e-13
            ok = (snr_fwd >= min_fwd) and (snr_rt >= min_rt) and (pars < max_pars)
            status = "PASS" if ok else "FAIL"
            if not ok:
                failed = True
            print(f"{label:<8} {dtype:<4} {65536:>6} | {snr_fwd:>13.2f} | {snr_rt:>12.2f} | {pars:>13.3e} | {status}")

    # Unordered RFFT + zconvolve_accumulate circular convolution against 169-bit mpmath
    for dtype in ("f32", "f64"):
        min_conv = 120.0 if dtype == "f32" else 290.0
        for order in (4, 6, 7, 8, 10, 11):
            snr_conv = audit_rfft_uconv(bin_path, dtype, order, level=args.level)
            ok = snr_conv >= min_conv
            status = "PASS" if ok else "FAIL"
            if not ok:
                failed = True
            print(f"{'uconv':<8} {dtype:<4} {1 << order:>6} | {snr_conv:>13.2f} | {'--':>12} | {'--':>13} | {status}")

    if failed:
        print("ERROR: 128-bit mpmath metrological oracle FAILED", file=sys.stderr)
        return 1
    print(f"verify_oracle_mpmath: ALL GATES PASS (level={args.level}, prec=169 bits > 128-bit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
