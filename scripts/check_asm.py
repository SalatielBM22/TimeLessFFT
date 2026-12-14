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
6. Zero unexpected non-panic calls inside hot loops (`--check-hot-calls`): every `call`/`callq`
   (x86-64) and `bl`/`blr` (AArch64), direct or indirect, on a genuine CFG cycle (reachable from
   a back-edge target and reaching its branch) fails unless the function is an outer
   orchestrator and the callee matches its audited `HOT_CALL_ALLOWLIST` entry (an intentional
   `#[inline(never)]` stage kernel, itself matched by `HOT_KERNEL_RE`). Outlined closures
   (`::{closure#`), iterator adapters (`core::iter::`), `memcpy`/`memset`/`memmove`, outlined
   `fearless_simd` op kernels and indirect calls are never allowed. Calls outside loops are not
   reported here (allocator calls stay covered by `--check-no-alloc`).
   x86-64 PIE binaries route cross-crate calls through non-relaxable `R_X86_64_GOTPCREL` GOT
   slots (`callq *X(%rip)`); disassemble with `llvm-objdump -d -R --demangle` so the dynamic
   relocations name each slot's real callee (unresolved slots fail as indirect calls).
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
    r"(?:timeless_fft::(?:kernels::(?:execute::(?:(?:[a-z0-9_]+::)?execute_stockham_(?:cfft_fixed|micro\b)"
    r"|rfft_post::(?:[a-z0-9_]+::)?execute_rfft_"
    r"|rfft_conv::(?:[a-z0-9_]+::)?execute_rfft_)"
    r"|radix128::(?:[a-z0-9_]+::)?radix(?:4|8|16)_(?:aosoa|width4_aosoa|first_|last_|dif_aosoa_depth_first|dif_aosoa_block)"
    r"|radix256::(?:[a-z0-9_]+::)?(?:execute_stockham_cfft_256|radix(?:4|8|16)_(?:first|stage|last)_256)"
    r"|bailey::(?:[a-z0-9_]+::)?(?:execute_bailey_cfft|pass[12]_group|vert_(?:r4|r8|r16)_(?:first|stage)|run_vert_fft|twiddle_transpose_scatter)"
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

# `call`/`callq` (x86-64) and `bl`/`blr` (+ PAuth `blraa`/`blrab[z]`) on AArch64; group 1 = operand.
X86_CALL_RE = re.compile(r"^\s*callq?\s+(.*)$")
AARCH64_CALL_RE = re.compile(r"^\s*(?:bl|blr|blra[ab]z?)\s+(.*)$")
CALL_SYM_RE = re.compile(r"<(.+)>\s*$")
DYN_RELOC_RE = re.compile(
    r"^([0-9a-fA-F]+)\s+R_X86_64_(?:RELATIVE\s+\*ABS\*\+0x([0-9a-fA-F]+)|(?:GLOB_DAT|JUMP_SLOT)\s+([^\s+]+))"
)
X86_GOT_LOAD_RE = re.compile(r"\bmovq?\s+-?(?:0x)?[0-9a-fA-F]*\(%rip\),\s*(%r\w+)\s*#\s*0x([0-9a-fA-F]+)")
X86_REG_CALL_RE = re.compile(r"\bcallq?\s+\*(%r\w+)\s*$")
X86_DEST_REG_RE = re.compile(r",\s*(%r\w+)\s*(?:#.*)?$")
X86_CALLER_SAVED = ("%rax", "%rcx", "%rdx", "%rsi", "%rdi", "%r8", "%r9", "%r10", "%r11")
X86_GOT_CALL_RE = re.compile(r"\bcallq?\s+\*-?(?:0x)?[0-9a-fA-F]*\(%rip\)\s*#\s*0x([0-9a-fA-F]+)")
# Never acceptable inside a hot loop, even from an orchestrator.
FORBIDDEN_LOOP_CALLEE_RE = re.compile(r"::\{closure#|core::iter::|\bmem(?:cpy|set|move)\b")
# Outer orchestrator -> audited `#[inline(never)]` stage kernels it may call once per outer
# iteration. Callees must also match `HOT_KERNEL_RE`, so every allowed callee is audited itself.
HOT_CALL_ALLOWLIST = (
    (r"::bailey::execute::execute_bailey_cfft\b", r"::bailey::execute::pass[12]_group\b"),
    (
        # Bailey column/row groups: per block one vertical FFT (+ twiddled transpose scatter in Pass 1).
        r"::bailey::execute::pass1_group\b",
        r"::bailey::(?:vertical::run_vert_fft|transpose::twiddle_transpose_scatter)\b",
    ),
    (r"::bailey::execute::pass2_group\b", r"::bailey::vertical::run_vert_fft_from_slice\b"),
    (r"::bailey::vertical::run_vert_fft(?:_from_slice)?\b", r"::bailey::vertical::vert_(?:r4|r8|r16)_(?:first|stage)\b"),
    (
        # Native RFFT stage loops: one radix-4 stage kernel per stage.
        r"FloatSimdSealed>::dispatch_rfft_native_(?:forward|backward)\w*\b",
        r"::rfft_native::(?:forward_stages::radf4_stage_generic|backward_stages::radb4_stage"
        r"|backward_last::radb4_stage_k_const)\b",
    ),
    (
        # Hybrid / Stockham stage loops: one `#[inline(never)]` radix stage (or tile transpose) per pass.
        r"::execute::hybrid::execute_hybrid_cfft\b",
        r"::(?:execute::hybrid::transpose_hybrid_tile|execute::stockham::execute_stockham_micro"
        r"|radix128::radix16::radix16_first_pass_aosoa"
        r"|radix128::radix8::radix8_aosoa|radix128::radix8_last::radix8_last_soa)\b",
    ),
    (
        r"::execute::stockham::execute_stockham_(?:cfft_fixed|cfft_dynamic|micro)\b",
        r"::radix128::radix8::radix8_aosoa\b",
    ),
    (
        r"::radix256::(?:stockham::execute_stockham_cfft_256|rfft_fused::execute_stockham_cfft_256_rfft_fused)\b",
        r"::radix256::stockham::radix[48]_stage_256\b",
    ),
    (
        # Depth-first macro DIF recursion: one block kernel + one recursive call per macro block.
        r"::radix128::dif::radix4_dif_aosoa_depth_first\b",
        r"::radix128::dif::radix4_dif_aosoa_(?:block|depth_first)\b",
    ),
)
# Allowlisted stage callees not yet in `HOT_KERNEL_RE` because of known pre-existing in-loop
# bounds checks (aarch64: 6-8 edges per instantiation). Debt: audit once those are removed.
UNAUDITED_STAGE_CALLEE_RE = re.compile(r"::execute::hybrid::transpose_hybrid_tile\b")
HOT_CALL_ALLOWLIST_RE = tuple((re.compile(o), re.compile(c)) for o, c in HOT_CALL_ALLOWLIST)
# `simd.vectorize(|| ..)` trampoline of a stage kernel: its own closure is the kernel body.
VECTORIZE_TRAMPOLINE_RE = re.compile(r"Simd>::vectorize(?:::vectorize_\w+)?::<timeless_fft::")
VECTORIZE_CLOSURE_TAIL_RE = re.compile(r"::\{closure#\d+\}, [^<>]*>(?: \(\.llvm\.\d+\))?$")


def resolve_got_calls(text: str) -> str:
    """Name the real target of x86-64 PIE GOT calls (`callq *X(%rip)  # 0x<slot> <...>`).

    rustc emits non-relaxable `R_X86_64_GOTPCREL` calls for cross-crate callees (panic stubs,
    allocator), so objdump's comment names whatever symbol precedes the GOT slot. The slot's
    dynamic relocation (`llvm-objdump -d -R`) plus the function headers give the true callee.
    Unresolved slots keep their `<sym+0x..>` comment and are treated as indirect calls.
    """
    funcs: dict[int, str] = {}
    slots: dict[int, int | str] = {}
    for line in text.splitlines():
        m_hdr = FUNC_HDR_RE.match(line)
        if m_hdr:
            funcs[int(m_hdr.group(1), 16)] = m_hdr.group(2)
            continue
        m_rel = DYN_RELOC_RE.match(line)
        if m_rel:
            slots[int(m_rel.group(1), 16)] = int(m_rel.group(2), 16) if m_rel.group(2) else m_rel.group(3)
    if not slots:
        return text

    def slot_name(slot: str) -> str | None:
        tgt = slots.get(int(slot, 16))
        return funcs.get(tgt) if isinstance(tgt, int) else tgt

    # shortcut: register tracking is linear in address order (no dataflow); it only names
    # `call *%reg` after a hoisted `mov GOT(%rip), %reg`, upgrade to a CFG walk if it misfires.
    regs: dict[str, str] = {}
    out = []
    for line in text.splitlines():
        if FUNC_HDR_RE.match(line):
            regs = {}
        m_call = X86_GOT_CALL_RE.search(line)
        m_reg = X86_REG_CALL_RE.search(line)
        if m_call or m_reg:
            name = slot_name(m_call.group(1)) if m_call else regs.get(m_reg.group(1))
            if name:
                line = f"{line[: m_call.end()]} <{name}>" if m_call else f"{line.rstrip()}  # <{name}>"
            for reg in X86_CALLER_SAVED:
                regs.pop(reg, None)
        elif m_ld := X86_GOT_LOAD_RE.search(line):
            name = slot_name(m_ld.group(2))
            if name:
                regs[m_ld.group(1)] = name
            else:
                regs.pop(m_ld.group(1), None)
        elif m_dst := X86_DEST_REG_RE.search(line):
            regs.pop(m_dst.group(1), None)
        out.append(line)
    return "\n".join(out)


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


def _build_cfg(arch: str, insns: list[tuple[int, str]]) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Return `(successors, back_edges)`; back edges are `(target_idx, branch_idx)` with target <= branch."""
    n = len(insns)
    addr_to_idx = {addr: idx for idx, (addr, _) in enumerate(insns)}
    succ: list[list[int]] = [[] for _ in range(n)]
    back: list[tuple[int, int]] = []
    for idx, (addr, insn) in enumerate(insns):
        if idx + 1 < n and not _is_unconditional_term(arch, insn):
            succ[idx].append(idx + 1)
        tgt = _extract_branch_target(arch, insn)
        tgt_idx = addr_to_idx.get(tgt) if tgt is not None else None
        if tgt_idx is not None:
            succ[idx].append(tgt_idx)
            if tgt < addr:
                back.append((tgt_idx, idx))
    return succ, back


def _reachable(start: int, edges: list[list[int]]) -> set[int]:
    seen = {start}
    stack = [start]
    while stack:
        for nxt in edges[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def find_backward_loops(arch: str, insns: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """Return all `(target_addr, branch_addr)` genuine cyclic backward-branching loop ranges.

    Verifies CFG reachability from `target_addr` back to `branch_addr` so non-cyclic
    tail-merge jumps (`b <shared_epilogue>` placed above the loop by LLVM) are not
    misclassified as loops.
    """
    if not insns:
        return []
    succ, back = _build_cfg(arch, insns)
    return [
        (insns[tgt][0], insns[br][0]) for tgt, br in back if br in _reachable(tgt, succ)
    ]


def find_loop_body(arch: str, insns: list[tuple[int, str]]) -> set[int]:
    """Indices of instructions on a genuine CFG cycle: reachable from a back-edge target AND
    able to reach its back-edge branch (excludes cold blocks laid out inside `[lo, hi]`)."""
    if not insns:
        return set()
    succ, back = _build_cfg(arch, insns)
    pred: list[list[int]] = [[] for _ in insns]
    for idx, nxts in enumerate(succ):
        for nxt in nxts:
            pred[nxt].append(idx)
    body: set[int] = set()
    for tgt, br in back:
        fwd = _reachable(tgt, succ)
        if br in fwd:
            body |= fwd & _reachable(br, pred)
    return body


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


def _call_operand(arch: str, insn: str) -> str | None:
    m = (AARCH64_CALL_RE if arch == "aarch64" else X86_CALL_RE).match(insn)
    return m.group(1).strip() if m else None


def _allowed_loop_callee(name: str, callee: str) -> bool:
    body = VECTORIZE_CLOSURE_TAIL_RE.sub(">", callee) if VECTORIZE_TRAMPOLINE_RE.search(callee) else callee
    audited = HOT_KERNEL_RE.search(callee) or UNAUDITED_STAGE_CALLEE_RE.search(callee)
    if FORBIDDEN_LOOP_CALLEE_RE.search(body) or not audited:
        return False
    return any(orch.search(name) and ok.search(callee) for orch, ok in HOT_CALL_ALLOWLIST_RE)


def find_loop_call_edges(arch: str, name: str, insns: list[tuple[int, str]]) -> list[str]:
    """Return every unexpected call (direct or indirect) inside a backward-branching loop.

    Panic stubs and allocator calls are skipped (`--check-hot-panics` / `--check-no-alloc`).
    """
    body = find_loop_body(arch, insns)
    violations: list[str] = []
    for idx in sorted(body):
        addr, insn = insns[idx]
        operand = _call_operand(arch, insn)
        if operand is None:
            continue
        if PANIC_SYM_RE.search(operand) or ALLOC_SYM_RE.search(operand):
            continue
        sym = CALL_SYM_RE.search(operand)
        # Indirect (`call *%reg`, `blr xN`) or an unresolved GOT slot (`<sym+0x..>`): no auditable callee.
        if sym is None or "+0x" in sym.group(1) or not _allowed_loop_callee(name, sym.group(1)):
            violations.append(f"0x{addr:x}: {insn}")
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
    check_hot_calls: bool = False,
) -> tuple[list[str], int, int, str]:
    errors: list[str] = []
    checked = 0
    peak_stack = 0
    peak_fn = "<none>"

    funcs = parse_objdump(text)
    # Only the call audit sees resolved GOT targets: `--check-hot-panics` keeps its historical
    # x86-64 view (GOT-routed panic stubs are invisible to it; see ARCHITECTURE_AND_LIMITATIONS).
    call_funcs = (
        parse_objdump(resolve_got_calls(text)) if check_hot_calls and arch == "x86_64" else funcs
    )
    for (name, insns), (_, call_insns) in zip(funcs, call_funcs):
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

        if check_hot_calls:
            for edge in find_loop_call_edges(arch, name, call_insns):
                errors.append(f"hot kernel `{name}` emits unexpected in-loop call at {edge}")

    if checked == 0:
        errors.append("no hot timeless_fft kernels matched in disassembly (check symbol filter / build)")

    return errors, checked, peak_stack, peak_fn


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
    ap.add_argument(
        "--check-hot-calls",
        action="store_true",
        help="Fail on unexpected non-panic calls (call/bl/blr) inside hot loops.",
    )
    ap.add_argument("input", nargs="?", help="Disassembly file path or '-' for stdin.")
    args = ap.parse_args()

    if args.self_test:
        from check_asm_selftest import run_self_test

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
        args.check_hot_calls,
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
