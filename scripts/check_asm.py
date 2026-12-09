#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Automated multi-ISA assembly & hot-loop panic audit for TimeLessFFT (Gates G3 & G4).

Audits `llvm-objdump -d --demangle` disassembly of hot FFT kernels on AArch64 and x86-64:
1. Zero inner-loop panic / bounds-check edges (`--check-hot-panics`):
   Detects every backward-branching loop body `[target_addr..branch_addr]` and fails if any
   instruction inside a loop body branches to a panic/bounds-check stub or cold panic block.
2. Zero heap allocation calls (`--check-no-alloc`) inside hot FFT execution kernels.
3. Zero NEON `fneg` regressions (`--forbid-neon-fneg`) on AArch64 complex multiplications.
4. Bounded stack frames (`--max-stack`, default 1024 B) on prologue allocations.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2}\s+|[0-9a-fA-F]{8}\s+)+(.+)$")
BRANCH_TARGET_RE = re.compile(r"\b(?:b(?:\.[a-z]+)?|cbn?z|tbn?z|j[a-z]+)\b.*?\b0x([0-9a-fA-F]+)\b")
X86_JMP_TARGET_RE = re.compile(r"\b(?:j[a-z]+)\s+(?:0x)?([0-9a-fA-F]+)\b")

HOT_KERNEL_RE = re.compile(
    r"(?:timeless_fft::kernels::(?:execute::execute_stockham_cfft_fixed"
    r"|radix128::radix(?:4|8|16)_(?:aosoa|width4_aosoa|first_|last_|dif_aosoa_depth_first)"
    r"|radix256::(?:execute_stockham_cfft_256|radix(?:4|8|16)_(?:first|stage|last)_256)"
    r"|bailey::vert_(?:r8_first|r16_first|r8_stage|r4_stage))"
    r"|vectorize(?:_[a-z0-9_]+)?::?<(?:<[^>]+as timeless_fft::FloatSimdSealed>::dispatch_|timeless_fft::(?:kernels::execute|lib)::)[^>]+>)"
)

PANIC_SYM_RE = re.compile(
    r"(core::panicking|panic_bounds_check|slice_index_fail|slice_end_index_len_fail"
    r"|slice_start_index_len_fail|index_len_fail)"
)

ALLOC_SYM_RE = re.compile(
    r"(__rust_alloc|alloc::raw_vec|handle_alloc_error|alloc::alloc::alloc)"
)

AARCH64_FNEG_RE = re.compile(r"\bfneg\b")
AARCH64_SUB_SP_RE = re.compile(r"\bsub\s+sp,\s*sp,\s*#(?:0x([0-9a-fA-F]+)|(\d+))")
AARCH64_STP_PRE_RE = re.compile(r"\bstp\s+[^,]+,\s*[^,]+,\s*\[sp,\s*#-(?:0x([0-9a-fA-F]+)|(\d+))\]!")
X86_SUB_RSP_RE = re.compile(r"\bsubq?\s+\$(?:0x([0-9a-fA-F]+)|(\d+)),\s*%rsp")
X86_SPILL_RE = re.compile(r"\(%rsp\)|\[rsp")
X86_SCALAR_FP_RE = re.compile(r"\bv?(?:add|sub|mul|div|fmadd\d*|fmsub\d*|fnmadd\d*|fnmsub\d*)s[sd]\b")
X86_VZEROUPPER_RE = re.compile(r"\bvzeroupper\b")


def parse_objdump(text: str) -> list[tuple[str, list[tuple[int, str]]]]:
    funcs: list[tuple[str, list[tuple[int, str]]]] = []
    cur_name: str | None = None
    cur_insns: list[tuple[int, str]] = []

    for line in text.splitlines():
        m_hdr = FUNC_HDR_RE.match(line)
        if m_hdr:
            if cur_name is not None:
                funcs.append((cur_name, cur_insns))
            cur_name = m_hdr.group(2)
            cur_insns = []
            continue
        if cur_name is None:
            continue
        if not line.strip():
            funcs.append((cur_name, cur_insns))
            cur_name = None
            cur_insns = []
            continue
        m_insn = INSN_LINE_RE.match(line)
        if m_insn:
            cur_insns.append((int(m_insn.group(1), 16), m_insn.group(2).strip()))

    if cur_name is not None:
        funcs.append((cur_name, cur_insns))
    return funcs


def _extract_branch_target(arch: str, insn: str) -> int | None:
    if arch == "aarch64":
        m = BRANCH_TARGET_RE.search(insn)
        return int(m.group(1), 16) if m else None
    m = X86_JMP_TARGET_RE.search(insn)
    return int(m.group(1), 16) if m else None


def find_panic_block_starts(insns: list[tuple[int, str]]) -> set[int]:
    """Identify cold panic block start addresses inside a function."""
    panic_addrs: set[int] = set()
    # A cold panic block is typically a short sequence ending in `bl/call <panic>`
    for idx, (addr, insn) in enumerate(insns):
        if PANIC_SYM_RE.search(insn):
            panic_addrs.add(addr)
            # Walk back up to 4 setup instructions (adrp/add/mov/lea) inside the cold stub
            for back in range(1, min(5, idx + 1)):
                prev_addr, prev_insn = insns[idx - back]
                if re.search(r"\b(ret|b\b|b\.[a-z]+|bl\b|jmp|j[a-z]+|callq?|ud2|brk)\b", prev_insn):
                    break
                panic_addrs.add(prev_addr)
    return panic_addrs


def find_loop_panic_edges(arch: str, insns: list[tuple[int, str]]) -> list[str]:
    """Return any panic/bounds-check edges reachable from inside a backward-branching loop."""
    if not insns:
        return []
    loops: list[tuple[int, int]] = []
    for addr, insn in insns:
        tgt = _extract_branch_target(arch, insn)
        if tgt is not None and tgt < addr:
            loops.append((tgt, addr))

    if not loops:
        return []

    panic_addrs = find_panic_block_starts(insns)
    violations: list[str] = []
    for addr, insn in insns:
        in_loop = any(lo <= addr <= hi for lo, hi in loops)
        if not in_loop:
            continue
        if PANIC_SYM_RE.search(insn):
            violations.append(f"0x{addr:x}: {insn}")
            continue
        tgt = _extract_branch_target(arch, insn)
        if tgt is not None and tgt in panic_addrs:
            violations.append(f"0x{addr:x}: {insn} -> cold panic block 0x{tgt:x}")
    return violations


def measure_stack_bytes(arch: str, insns: list[tuple[int, str]]) -> int:
    total = 0
    for _, insn in insns[:24]:
        if arch == "aarch64":
            m = AARCH64_SUB_SP_RE.search(insn)
            if m:
                total += int(m.group(1), 16) if m.group(1) else int(m.group(2))
            m2 = AARCH64_STP_PRE_RE.search(insn)
            if m2:
                total += int(m2.group(1), 16) if m2.group(1) else int(m2.group(2))
        else:
            m = X86_SUB_RSP_RE.search(insn)
            if m:
                total += int(m.group(1), 16) if m.group(1) else int(m.group(2))
    return total


def audit_disassembly(
    text: str,
    arch: str,
    max_stack: int,
    check_hot_panics: bool,
    check_no_alloc: bool,
    forbid_neon_fneg: bool,
) -> tuple[list[str], int, int, str]:
    errors: list[str] = []
    checked = 0
    peak_stack = 0
    peak_fn = "<none>"

    for name, insns in parse_objdump(text):
        if not HOT_KERNEL_RE.search(name):
            continue
        checked += 1

        stack = measure_stack_bytes(arch, insns)
        if stack > peak_stack:
            peak_stack = stack
            peak_fn = name
        if stack > max_stack:
            errors.append(f"hot kernel `{name}` stack frame {stack} B > {max_stack} B")

        if check_no_alloc:
            for addr, insn in insns:
                if ALLOC_SYM_RE.search(insn):
                    errors.append(f"hot kernel `{name}` calls allocator at 0x{addr:x}: {insn}")
                    break

        if forbid_neon_fneg and arch == "aarch64":
            for addr, insn in insns:
                if AARCH64_FNEG_RE.search(insn):
                    errors.append(f"hot kernel `{name}` emits NEON fneg at 0x{addr:x}: {insn}")
                    break

        if check_hot_panics:
            loop_panics = find_loop_panic_edges(arch, insns)
            if loop_panics:
                errors.append(
                    f"hot kernel `{name}` has {len(loop_panics)} inner-loop panic edge(s): {loop_panics[0]}"
                )

    if checked == 0:
        errors.append("no hot timeless_fft kernels matched in disassembly (check symbol filter / build)")

    return errors, checked, peak_stack, peak_fn


def run_self_test() -> int:
    # 1. Clean AArch64 hot kernel with entry-only panic check outside the loop
    clean_arm = (
        "0000000000010000 <timeless_fft::kernels::execute::execute_stockham_cfft_fixed::<10, true, Neon, f32>>:\n"
        "   10000: d10103ff     sub sp, sp, #0x40\n"
        "   10004: eb01001f     cmp x0, x1\n"
        "   10008: 540000c3     b.lo 0x10020\n"
        "   1000c: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   10010: f1000442     subs x2, x2, #0x1\n"
        "   10014: 54ffffc1     b.ne 0x1000c\n"
        "   10018: 910103ff     add sp, sp, #0x40\n"
        "   1001c: d65f03c0     ret\n"
        "   10020: 94000010     bl 0x10060 <core::slice::index::slice_index_fail>\n"
    )
    errs, n, stk, _ = audit_disassembly(clean_arm, "aarch64", 1024, True, True, True)
    assert not errs and n == 1 and stk == 64, f"clean arm failed: {errs}, n={n}, stk={stk}"

    # 2. Inner-loop panic edge MUST fail
    bad_loop = (
        "0000000000010000 <timeless_fft::kernels::radix128::radix4_dif_aosoa_depth_first::<Neon, f32>>:\n"
        "   10000: d10103ff     sub sp, sp, #0x40\n"
        "   10004: eb01001f     cmp x0, x1\n"
        "   10008: 540000a2     b.hs 0x1001c\n"
        "   1000c: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   10010: f1000442     subs x2, x2, #0x1\n"
        "   10014: 54ffff81     b.ne 0x10004\n"
        "   10018: d65f03c0     ret\n"
        "   1001c: 94000010     bl 0x10060 <core::panicking::panic_bounds_check>\n"
    )
    errs, _, _, _ = audit_disassembly(bad_loop, "aarch64", 1024, True, True, True)
    assert errs and "inner-loop panic" in errs[0], f"bad loop should fail: {errs}"

    # 3. NEON fneg MUST fail
    bad_fneg = (
        "0000000000010000 <timeless_fft::kernels::radix128::radix4_aosoa::<Neon, f32>>:\n"
        "   10000: 6ea0f800     fneg v0.4s, v0.4s\n"
        "   10004: d65f03c0     ret\n"
    )
    errs, _, _, _ = audit_disassembly(bad_fneg, "aarch64", 1024, True, True, True)
    assert errs and "fneg" in errs[0], f"fneg should fail: {errs}"

    # 4. Clean x86-64 kernel
    clean_x86 = (
        "0000000000020000 <timeless_fft::kernels::radix128::radix4_aosoa::<Avx2, f32>>:\n"
        "   20000: 48 83 ec 40  subq $0x40, %rsp\n"
        "   20004: c4 e2 75 b8  vfmadd231ps %ymm1, %ymm2, %ymm0\n"
        "   20008: 48 ff c8     decq %rax\n"
        "   2000b: 75 f7        jne 20004\n"
        "   2000d: 48 83 c4 40  addq $0x40, %rsp\n"
        "   20011: c3           retq\n"
    )
    errs, n, stk, _ = audit_disassembly(clean_x86, "x86_64", 1024, True, True, False)
    assert not errs and n == 1 and stk == 64, f"clean x86 failed: {errs}, n={n}, stk={stk}"

    print("check_asm: self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit hot-loop assembly for TimeLessFFT.")
    ap.add_argument("--self-test", action="store_true", help="Run internal unit tests and exit.")
    ap.add_argument("--arch", choices=("aarch64", "x86_64"), help="Target architecture.")
    ap.add_argument("--max-stack", type=int, default=1024, help="Max allowed stack frame in bytes.")
    ap.add_argument("--check-hot-panics", action="store_true", help="Fail on inner-loop panic edges.")
    ap.add_argument("--check-no-alloc", action="store_true", help="Fail on heap allocation calls in hot kernels.")
    ap.add_argument("--forbid-neon-fneg", action="store_true", help="Fail on NEON fneg in hot kernels.")
    ap.add_argument("input", nargs="?", help="Disassembly file path or '-' for stdin.")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.arch or not args.input:
        ap.error("--arch and input ('-' or path) are required unless --self-test is given")

    text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8", errors="replace")
    errs, checked, peak_stack, peak_fn = audit_disassembly(
        text,
        args.arch,
        args.max_stack,
        args.check_hot_panics,
        args.check_no_alloc,
        args.forbid_neon_fneg,
    )
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"check_asm: PASS ({checked} hot kernel(s), arch={args.arch}, "
        f"peak_stack={peak_stack} B <= {args.max_stack} B in `{peak_fn}`)"
    )
    if args.arch == "x86_64":
        rows = []
        for name, insns in parse_objdump(text):
            if not HOT_KERNEL_RE.search(name):
                continue
            stk = extract_stack_bytes("x86_64", insns)
            spills = sum(1 for _, insn in insns if X86_SPILL_RE.search(insn))
            scalar_fp = sum(1 for _, insn in insns if X86_SCALAR_FP_RE.search(insn))
            vzu = sum(1 for _, insn in insns if X86_VZEROUPPER_RE.search(insn))
            rows.append((spills, stk, scalar_fp, vzu, len(insns), name))
        rows.sort(reverse=True)
        print("check_asm: x86_64 top hot kernels (spills, stack_B, scalar_fp, vzeroupper, insns):")
        for spills, stk, scalar_fp, vzu, n_insns, name in rows[:15]:
            print(f"  spills={spills:4d} stack={stk:4d}B scalar_fp={scalar_fp:3d} vzu={vzu:2d} insns={n_insns:5d} | {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
