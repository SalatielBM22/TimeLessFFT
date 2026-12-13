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
5. On x86-64, reports inner-loop spills and inner-loop `vzeroupper` strictly inside
   backward-branching hot loops (`lo <= addr <= hi`), separated from prologue/cold-block totals.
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
AARCH64_UNCOND_TERM_RE = re.compile(r"^\s*(?:ret\b|b\s|br\s|brk\b|udf\b)")
X86_UNCOND_TERM_RE = re.compile(r"^\s*(?:retq?\b|jmpq?\s|ud2\b)")

HOT_KERNEL_RE = re.compile(
    r"(?:timeless_fft::(?:kernels::(?:execute::(?:(?:[a-z0-9_]+::)?execute_stockham_cfft_fixed"
    r"|rfft_post::(?:[a-z0-9_]+::)?execute_rfft_"
    r"|rfft_conv::(?:[a-z0-9_]+::)?execute_rfft_)"
    r"|radix128::(?:[a-z0-9_]+::)?radix(?:4|8|16)_(?:aosoa|width4_aosoa|first_|last_|dif_aosoa_depth_first)"
    r"|radix256::(?:[a-z0-9_]+::)?(?:execute_stockham_cfft_256|radix(?:4|8|16)_(?:first|stage|last)_256)"
    r"|bailey::(?:[a-z0-9_]+::)?(?:execute_bailey_cfft|vert_(?:r4|r8|r16)_(?:first|stage)|run_vert_fft|twiddle_transpose_scatter)"
    r"|rfft_native::(?:[a-z0-9_]+::)?(?:execute_rfft_native_|rad[fb](?:2|4|8)_|execute_zconvolve_accumulate_|ordered_to_unordered|unordered_to_ordered)"
    r"|rfft_codelets::(?:[a-z0-9_]+::)?(?:rfft_order_7_|try_rfft_order_7_)"
    r"|small::(?:[a-z0-9_]+::)?execute_cfft_order_"
    r"|l1_codelets::(?:[a-z0-9_]+::)?(?:execute_cfft_|order[678]_))"
    r"|api::scale::(?:[a-z0-9_]+::)?scale_"
    r"|api::dispatch_sealed::FloatSimdSealed>::dispatch_zconvolve_accumulate)"
    r"|vectorize(?:_[a-z0-9_]+)?::?<(?:<[^>]+as timeless_fft::(?:api::(?:[a-z0-9_]+::)?)?FloatSimdSealed>::dispatch_|timeless_fft::(?:kernels::execute(?:::[a-z0-9_]+)?|lib|api(?:::[a-z0-9_]+)?)::)[^>]+>)"
)

PANIC_SYM_RE = re.compile(
    r"(core::panicking|panic_bounds_check|slice_index_fail|slice_end_index_len_fail"
    r"|slice_start_index_len_fail|index_len_fail)"
)

ALLOC_SYM_RE = re.compile(
    r"(__rust_alloc|alloc::raw_vec|handle_alloc_error|alloc::alloc::alloc)"
)

AARCH64_FNEG_RE = re.compile(r"\bfneg\b")
AARCH64_SUB_SP_RE = re.compile(
    r"\bsub\s+sp,\s*sp,\s*#(?:0x([0-9a-fA-F]+)|(\d+))(?:\s*,\s*lsl\s*#(?:0x([0-9a-fA-F]+)|(\d+)))?"
)
AARCH64_STP_PRE_RE = re.compile(r"\bstp\s+[^,]+,\s*[^,]+,\s*\[sp,\s*#-(?:0x([0-9a-fA-F]+)|(\d+))\]!")
X86_SUB_RSP_RE = re.compile(r"\bsubq?\s+\$(?:0x([0-9a-fA-F]+)|(\d+)),\s*%rsp")
X86_SPILL_RE = re.compile(r"\(%rsp\)|\[rsp")
X86_SCALAR_FP_RE = re.compile(r"\bv?(?:add|sub|mul|div|fmadd\d*|fmsub\d*|fnmadd\d*|fnmsub\d*)s[sd]\b")
X86_VZEROUPPER_RE = re.compile(r"\bvzeroupper\b")
X86_VINSERTPS_RE = re.compile(r"\bvinsertps\b")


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


def _is_unconditional_term(arch: str, insn: str) -> bool:
    if PANIC_SYM_RE.search(insn):
        return True
    if arch == "aarch64":
        return bool(AARCH64_UNCOND_TERM_RE.match(insn))
    return bool(X86_UNCOND_TERM_RE.match(insn))


def find_backward_loops(arch: str, insns: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """Return all `(target_addr, branch_addr)` genuine cyclic backward-branching loop ranges.

    Verifies CFG reachability from `target_addr` back to `branch_addr` so non-cyclic
    tail-merge jumps (`b <shared_epilogue>` placed above the loop by LLVM) are not
    misclassified as loops.
    """
    n = len(insns)
    if n == 0:
        return []
    addr_to_idx = {addr: idx for idx, (addr, _) in enumerate(insns)}
    succ: list[list[int]] = [[] for _ in range(n)]
    back_candidates: list[tuple[int, int, int, int]] = []

    for idx, (addr, insn) in enumerate(insns):
        if idx + 1 < n and not _is_unconditional_term(arch, insn):
            succ[idx].append(idx + 1)
        tgt = _extract_branch_target(arch, insn)
        if tgt is not None:
            tgt_idx = addr_to_idx.get(tgt)
            if tgt_idx is not None:
                succ[idx].append(tgt_idx)
                if tgt < addr:
                    back_candidates.append((tgt, addr, tgt_idx, idx))

    loops: list[tuple[int, int]] = []
    for tgt, addr, tgt_idx, br_idx in back_candidates:
        # BFS from tgt_idx to verify br_idx is reachable (genuine cycle).
        visited = {tgt_idx}
        stack = [tgt_idx]
        is_cycle = False
        while stack:
            cur = stack.pop()
            if cur == br_idx:
                is_cycle = True
                break
            for nxt in succ[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        if is_cycle:
            loops.append((tgt, addr))
    return loops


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
    loops = find_backward_loops(arch, insns)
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


def measure_x86_loop_metrics(insns: list[tuple[int, str]]) -> tuple[int, int, int, int, int]:
    """Return `(loop_spills, total_spills, loop_vzu, total_vzu, scalar_fp)` for an x86-64 kernel."""
    loops = find_backward_loops("x86_64", insns)
    loop_spills = 0
    total_spills = 0
    loop_vzu = 0
    total_vzu = 0
    scalar_fp = 0
    for addr, insn in insns:
        in_loop = any(lo <= addr <= hi for lo, hi in loops)
        if X86_SPILL_RE.search(insn):
            total_spills += 1
            if in_loop:
                loop_spills += 1
        if X86_VZEROUPPER_RE.search(insn):
            total_vzu += 1
            if in_loop:
                loop_vzu += 1
        if X86_SCALAR_FP_RE.search(insn):
            scalar_fp += 1
    return loop_spills, total_spills, loop_vzu, total_vzu, scalar_fp


def measure_stack_bytes(arch: str, insns: list[tuple[int, str]]) -> int:
    total = 0
    for _, insn in insns[:24]:
        if arch == "aarch64":
            m = AARCH64_SUB_SP_RE.search(insn)
            if m:
                val = int(m.group(1), 16) if m.group(1) else int(m.group(2))
                shift = int(m.group(3), 16) if m.group(3) else (int(m.group(4)) if m.group(4) else 0)
                total += val << shift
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
    forbid_x86_vinsertps: bool = False,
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

        if forbid_x86_vinsertps and arch == "x86_64":
            # Audit inner loops of 256-bit kernels for `vinsertps` lane inserts;
            # exclude 128-bit small/hybrid kernels and prologue/epilogue scalar packing.
            is_256_kernel = (
                "::radix256::" in name
                or "::bailey::" in name
                or "::l1_codelets::" in name
                or "::rfft_native::" in name
                or "::rfft_codelets::" in name
                or "f32x8" in name
                or "f64x4" in name
            )
            if is_256_kernel:
                loops = find_backward_loops("x86_64", insns)
                for addr, insn in insns:
                    if any(lo <= addr <= hi for lo, hi in loops) and X86_VINSERTPS_RE.search(insn):
                        errors.append(
                            f"hot kernel `{name}` emits AVX2 vinsertps inside loop at 0x{addr:x}: {insn}"
                        )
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

    # 4. Clean x86-64 kernel + loop-only spill & vzeroupper separation + rfft_native/l1_codelets/bailey match
    clean_x86 = (
        "0000000000020000 <timeless_fft::kernels::rfft_native::radf4_stage::<Avx2, f32, f32x8>>:\n"
        "   20000: 48 83 ec 40  subq $0x40, %rsp\n"
        "   20004: 48 89 44 24  movq %rax, 0x10(%rsp)\n"
        "   20008: c4 e2 75 b8  vfmadd231ps %ymm1, %ymm2, %ymm0\n"
        "   2000c: c5 fc 11 44  vmovups %ymm0, 0x20(%rsp)\n"
        "   20010: 48 ff c8     decq %rax\n"
        "   20013: 75 f3        jne 20008\n"
        "   20015: c5 f8 77     vzeroupper\n"
        "   20018: 48 83 c4 40  addq $0x40, %rsp\n"
        "   2001c: c3           retq\n"
    )
    errs, n, stk, _ = audit_disassembly(clean_x86, "x86_64", 1024, True, True, False)
    assert not errs and n == 1 and stk == 64, f"clean x86 failed: {errs}, n={n}, stk={stk}"
    parsed = parse_objdump(clean_x86)
    loop_spills, total_spills, loop_vzu, total_vzu, _ = measure_x86_loop_metrics(parsed[0][1])
    assert (loop_spills, total_spills, loop_vzu, total_vzu) == (1, 2, 0, 1), (
        f"unexpected loop metrics: {(loop_spills, total_spills, loop_vzu, total_vzu)}"
    )

    # 5. Match l1_codelets, bailey, rfft_codelets, rfft_post, small, and api::scale symbols
    extra_syms = (
        "0000000000030000 <timeless_fft::kernels::l1_codelets::execute_cfft_order_7_256::<true, Avx2, f32, f32x8>>:\n"
        "   30000: c3           retq\n"
        "0000000000030010 <timeless_fft::kernels::bailey::execute_bailey_cfft::<true, Avx2, f32, f32x8>>:\n"
        "   30010: c3           retq\n"
        "0000000000030020 <timeless_fft::kernels::rfft_codelets::rfft_order_7_fwd_128_aos::<Neon, f32>>:\n"
        "   30020: d65f03c0     ret\n"
        "0000000000030030 <timeless_fft::kernels::execute::rfft_post::execute_rfft_forward_post::<Neon, f32, f32x4>>:\n"
        "   30030: d65f03c0     ret\n"
        "0000000000030040 <timeless_fft::api::scale::scale_slice_in_place::<Neon, f32>>:\n"
        "   30040: d65f03c0     ret\n"
    )
    errs, n, _, _ = audit_disassembly(extra_syms, "x86_64", 1024, True, True, False)
    assert not errs and n == 5, f"extra hot symbols match failed: errs={errs}, n={n}"

    # 6. AArch64 `sub sp, sp, #0x1, lsl #12` MUST decode as 4096 B (not 1 B)
    big_stack_arm = (
        "0000000000040000 <timeless_fft::kernels::radix128::radix4_aosoa::<Neon, f32>>:\n"
        "   40000: d14007ff     sub sp, sp, #0x1, lsl #12\n"
        "   40004: d10103ff     sub sp, sp, #0x40\n"
        "   40008: d65f03c0     ret\n"
    )
    errs, _, stk, _ = audit_disassembly(big_stack_arm, "aarch64", 1024, True, True, True)
    assert stk == 4160 and errs and "stack frame 4160 B" in errs[0], (
        f"lsl #12 stack frame decode failed: stk={stk}, errs={errs}"
    )

    # 7. Non-cyclic backward tail-merge jump to shared epilogue MUST NOT trigger false loop panic
    tail_merge_arm = (
        "0000000000050000 <timeless_fft::kernels::execute::rfft_post::execute_rfft_forward_post::<Neon, f32, f32x4>>:\n"
        "   50000: d10103ff     sub sp, sp, #0x40\n"
        "   50004: 540000c0     b.eq 0x5001c\n"
        "   50008: eb01001f     cmp x0, x1\n"
        "   5000c: 54000102     b.hs 0x5002c\n"
        "   50010: 910103ff     add sp, sp, #0x40\n"
        "   50014: d65f03c0     ret\n"
        "   5001c: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   50020: f1000442     subs x2, x2, #0x1\n"
        "   50024: 54ffffc1     b.ne 0x5001c\n"
        "   50028: 17fffff8     b 0x50008\n"
        "   5002c: 94000010     bl 0x50060 <core::panicking::panic_bounds_check>\n"
    )
    errs, n, _, _ = audit_disassembly(tail_merge_arm, "aarch64", 1024, True, True, True)
    assert not errs and n == 1, f"tail-merge non-loop backward jump false positive: {errs}"

    # 8. x86-64 AVX2 vinsertps inside a 256-bit kernel loop MUST fail when --forbid-x86-vinsertps is enabled
    bad_vinsertps = (
        "0000000000060000 <timeless_fft::kernels::radix256::radix4_stage_256::<Avx2, f32, f32x8>>:\n"
        "   60000: c4 e3 79 21  vinsertps $0x10, %xmm1, %xmm0, %xmm0\n"
        "   60004: 48 ff c8     decq %rax\n"
        "   60007: 75 f7        jne 0x60000\n"
        "   60009: c3           retq\n"
    )
    errs, _, _, _ = audit_disassembly(bad_vinsertps, "x86_64", 1024, True, True, False, True)
    assert errs and "vinsertps" in errs[0], f"vinsertps loop check failed: {errs}"

    # 9. x86-64 AVX2 vinsertps outside loops (prologue/epilogue) or in 128-bit order_4 MUST NOT fail
    non_loop_vinsertps = (
        "0000000000070000 <timeless_fft::kernels::rfft_native::radf4_stage::<Avx2, f32, f32x8>>:\n"
        "   70000: c4 e3 79 21  vinsertps $0x10, %xmm1, %xmm0, %xmm0\n"
        "   70004: c3           retq\n"
        "0000000000070010 <timeless_fft::kernels::small::execute_cfft_order_4::<true, Avx2, f32>>:\n"
        "   70010: c4 e3 79 21  vinsertps $0x10, %xmm1, %xmm0, %xmm0\n"
        "   70014: 48 ff c8     decq %rax\n"
        "   70017: 75 f7        jne 0x70010\n"
        "   70019: c3           retq\n"
    )
    errs, _, _, _ = audit_disassembly(non_loop_vinsertps, "x86_64", 1024, True, True, False, True)
    assert not errs, f"non-loop/128-bit vinsertps false positive: {errs}"

    # CMAC dispatch bodies (kernels inlined there on aarch64) must be audited
    for sym in ("<f32 as timeless_fft::api::dispatch_sealed::FloatSimdSealed>::dispatch_zconvolve_accumulate",
                "<f64 as timeless_fft::api::dispatch_sealed::FloatSimdSealed>::dispatch_zconvolve_accumulate_ordered_soa"):
        assert HOT_KERNEL_RE.search(sym), f"CMAC dispatch not covered: {sym}"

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
    ap.add_argument(
        "--forbid-x86-vinsertps",
        action="store_true",
        help="Fail on x86-64 vinsertps scalar lane inserts in hot kernels.",
    )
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
        args.forbid_x86_vinsertps,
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
            stk = measure_stack_bytes("x86_64", insns)
            loop_spills, total_spills, loop_vzu, total_vzu, scalar_fp = measure_x86_loop_metrics(insns)
            rows.append((loop_spills, total_spills, stk, scalar_fp, loop_vzu, total_vzu, len(insns), name))
        rows.sort(reverse=True)
        print(
            "check_asm: x86_64 top hot kernels "
            "(loop_spills/total_spills, stack_B, scalar_fp, loop_vzu/total_vzu, insns):"
        )
        for loop_spills, total_spills, stk, scalar_fp, loop_vzu, total_vzu, n_insns, name in rows[:20]:
            print(
                f"  spills={loop_spills:4d}/{total_spills:4d} stack={stk:4d}B "
                f"scalar_fp={scalar_fp:3d} vzu={loop_vzu:2d}/{total_vzu:3d} insns={n_insns:5d} | {name}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
