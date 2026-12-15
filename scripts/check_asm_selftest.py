#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SalatielBM22
"""Synthetic-disassembly self-tests for `scripts/check_asm.py` (`check_asm.py --self-test`)."""

from __future__ import annotations

from check_asm import HOT_KERNEL_RE, audit_disassembly, measure_x86_loop_metrics, parse_objdump


def _hot_call_errors(asm: str, arch: str) -> list[str]:
    errs, _, _, _ = audit_disassembly(asm, arch, 4096, True, True, False, False, True)
    return [e for e in errs if "in-loop call" in e]


def run_hot_call_self_test() -> None:
    bailey = "timeless_fft::kernels::bailey::execute"
    # PR #55 `8531c00` reproducer: `+sse4.2` LLVM outlined the `scatter` row-store closure
    # into the B = 2 Pass-2 loop (2 calls per output row) -> MUST FAIL.
    scatter_closure = (
        f"0000000000080000 <{bailey}::pass2_group::<true, 2, Sse4_2, f32, f32x4<Sse4_2>>>:\n"
        "   80000: 48 83 ec 40              subq $0x40, %rsp\n"
        "   80004: 0f 28 04 07              movaps (%rdi,%rax), %xmm0\n"
        f"   80008: e8 f3 0f 00 00           callq 0x81000 <{bailey}::scatter::<true, 2, Sse4_2, f32,"
        " f32x4<Sse4_2>>::{closure#0}>\n"
        f"   8000d: e8 ee 0f 00 00           callq 0x81000 <{bailey}::scatter::<true, 2, Sse4_2, f32,"
        " f32x4<Sse4_2>>::{closure#0}>\n"
        "   80012: 48 ff c9                 decq %rcx\n"
        "   80015: 75 ed                    jne 0x80004\n"
        "   80017: c3                       retq\n"
    )
    errs = _hot_call_errors(scatter_closure, "x86_64")
    assert len(errs) == 2 and "{closure#0}" in errs[0] and "at 0x80008: callq" in errs[0], (
        f"scatter closure outlining must fail: {errs}"
    )
    # Closures are forbidden even inside an orchestrator loop.
    orch_closure = scatter_closure.replace(
        f"{bailey}::pass2_group::<true, 2,", f"{bailey}::execute_bailey_cfft::<true,"
    )
    assert len(_hot_call_errors(orch_closure, "x86_64")) == 2, "orchestrator closure must fail"

    # PR #53 reproducer: outlined `Zip::next` in an AArch64 SoA store loop -> MUST FAIL.
    zip_next = (
        "0000000000090000 <timeless_fft::kernels::small::execute_cfft_order_5::<true, Neon, f32>>:\n"
        "   90000: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   90004: 94000400     bl 0x91004 <<core::iter::adapters::zip::Zip<A, B> as"
        " core::iter::traits::iterator::Iterator>::next>\n"
        "   90008: f1000442     subs x2, x2, #0x1\n"
        "   9000c: 54ffffa1     b.ne 0x90000\n"
        "   90010: d65f03c0     ret\n"
    )
    errs = _hot_call_errors(zip_next, "aarch64")
    assert len(errs) == 1 and "Zip" in errs[0], f"Zip::next outlining must fail: {errs}"

    # Indirect calls in a leaf loop (no auditable callee) -> MUST FAIL on both ISAs.
    indirect_x86 = (
        "00000000000a0000 <timeless_fft::kernels::radix256::radix4_stage_256::<Avx2, f32, f32x8>>:\n"
        "   a0000: ff d0                    callq *%rax\n"
        "   a0002: ff 15 00 10 00 00        callq *0x1000(%rip)  # 0xa1008 <memcpy@GLIBC_2.14>\n"
        "   a0008: 48 ff c9                 decq %rcx\n"
        "   a000b: 75 f3                    jne 0xa0000\n"
        "   a000d: c3                       retq\n"
    )
    assert len(_hot_call_errors(indirect_x86, "x86_64")) == 2, "x86 indirect calls must fail"
    indirect_arm = (
        "00000000000b0000 <timeless_fft::kernels::radix128::radix4_aosoa::<Neon, f32>>:\n"
        "   b0000: d63f0100     blr x8\n"
        "   b0004: f1000442     subs x2, x2, #0x1\n"
        "   b0008: 54ffffc1     b.ne 0xb0000\n"
        "   b000c: d65f03c0     ret\n"
    )
    assert len(_hot_call_errors(indirect_arm, "aarch64")) == 1, "aarch64 blr must fail"

    # Orchestrator -> audited stage kernel (`execute_bailey_cfft` -> `pass1_group`) -> MUST PASS,
    # including LLVM's `(.llvm.<hash>)` local-symbol suffix; the same callee from a leaf -> MUST FAIL.
    orch_ok = (
        f"00000000000c0000 <{bailey}::execute_bailey_cfft::<true, Neon, f32, f32x4<Neon>>>:\n"
        f"   c0000: 94000400     bl 0xc1000 <{bailey}::pass1_group::<true, 2, Neon, f32, f32x4<Neon>>>\n"
        f"   c0004: 94000400     bl 0xc1004 <{bailey}::pass2_group::<true, 1, Neon, f32, f32x4<Neon>>"
        " (.llvm.10521894880098494255)>\n"
        "   c0008: f1000442     subs x2, x2, #0x1\n"
        "   c000c: 54ffffa1     b.ne 0xc0000\n"
        "   c0010: d65f03c0     ret\n"
    )
    assert not _hot_call_errors(orch_ok, "aarch64"), "allowlisted orchestrator call must pass"
    leaf_bad = orch_ok.replace(
        f"{bailey}::execute_bailey_cfft::<", "timeless_fft::kernels::radix128::radix4_aosoa::<"
    )
    assert len(_hot_call_errors(leaf_bad, "aarch64")) == 2, "leaf kernel stage call must fail"
    # `memcpy` is never allowed, even from an orchestrator loop.
    orch_memcpy = orch_ok.replace(f"<{bailey}::pass1_group::<true, 2, Neon, f32, f32x4<Neon>>>", "<memcpy>")
    assert len(_hot_call_errors(orch_memcpy, "aarch64")) == 1, "orchestrator memcpy must fail"

    # Calls outside any loop (prologue/epilogue) -> MUST PASS `--check-hot-calls`.
    outside = (
        "00000000000d0000 <timeless_fft::kernels::radix128::radix4_aosoa::<Neon, f32>>:\n"
        "   d0000: 94000400     bl 0xd1000 <timeless_fft::kernels::radix128::radix4::helper::<Neon, f32>>\n"
        "   d0004: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   d0008: f1000442     subs x2, x2, #0x1\n"
        "   d000c: 54ffffc1     b.ne 0xd0004\n"
        "   d0010: 94000400     bl 0xd1004 <memcpy>\n"
        "   d0014: d65f03c0     ret\n"
    )
    assert not _hot_call_errors(outside, "aarch64"), "calls outside loops must pass"
    run_got_call_self_test()


def run_got_call_self_test() -> None:
    # x86-64 PIE: rustc's non-relaxable GOTPCREL calls print an unrelated `<writev+..>` comment.
    # The dynamic relocations (`llvm-objdump -d -R`) name the real callee.
    relocs = (
        "DYNAMIC RELOCATION RECORDS\n"
        "OFFSET           TYPE                     VALUE\n"
        "00000000000f1000 R_X86_64_RELATIVE        *ABS*+0xf0000\n"
        "00000000000f1008 R_X86_64_GLOB_DAT        memcpy@GLIBC_2.14\n"
        "00000000000f1010 R_X86_64_RELATIVE        *ABS*+0xf0010\n\n"
        "00000000000f0000 <core::panicking::panic_bounds_check>:\n"
        "   f0000: 0f 0b                    ud2\n\n"
        "00000000000f0010 <timeless_fft::kernels::bailey::execute::pass1_group::<true, 2, Avx2, f32, f32x8<Avx2>>>:\n"
        "   f0010: c3                       retq\n\n"
    )
    leaf = "timeless_fft::kernels::radix256::stockham::radix4_stage_256::<Avx2, f32, f32x8<Avx2>>"
    got_loop = (
        f"00000000000e0000 <{leaf}>:\n"
        "   e0000: 48 ff c9                 decq %rcx\n"
        "   e0003: 74 08                    je 0xe000d\n"
        "   e0005: c5 fc 58 c1              vaddps %ymm1, %ymm0, %ymm0\n"
        "   e0009: eb f5                    jmp 0xe0000\n"
        "   e000b: 90                       nop\n"
        "   e000c: c3                       retq\n"
        "   e000d: ff 15 ed 0f 01 00        callq *0x10fed(%rip)  # 0xf1000 <writev+0xf1000>\n"
    )
    # Panic stub outside the cycle via GOT: resolved, not an in-loop call.
    assert not _hot_call_errors(relocs + got_loop, "x86_64"), "GOT panic stub misreported"
    memcpy_loop = got_loop.replace(
        "   e0005: c5 fc 58 c1              vaddps %ymm1, %ymm0, %ymm0\n",
        "   e0005: ff 15 fd 0f 01 00        callq *0x10ffd(%rip)  # 0xf1008 <writev+0xf1008>\n",
    )
    errs = _hot_call_errors(relocs + memcpy_loop, "x86_64")
    assert len(errs) == 1 and "<memcpy@GLIBC_2.14>" in errs[0], f"GOT memcpy must fail: {errs}"
    # Without relocation records the slot stays `<writev+0x..>` (unresolved) -> MUST FAIL.
    assert len(_hot_call_errors(memcpy_loop, "x86_64")) == 1, "unresolved GOT call must fail"

    # GOT pointer hoisted into a callee-saved register (`callq *%r15`) from an orchestrator.
    orch = "timeless_fft::kernels::bailey::execute::execute_bailey_cfft::<true, Avx2, f32, f32x8<Avx2>>"
    hoisted = (
        f"00000000000d0000 <{orch}>:\n"
        "   d0000: 4c 8b 3d 09 10 02 00     movq 0x21009(%rip), %r15  # 0xf1010 <writev+0xf1010>\n"
        "   d0007: 41 ff d7                 callq *%r15\n"
        "   d000a: 48 ff c9                 decq %rcx\n"
        "   d000d: 75 f8                    jne 0xd0007\n"
        "   d000f: c3                       retq\n"
    )
    assert not _hot_call_errors(relocs + hoisted, "x86_64"), "hoisted GOT stage call must pass"
    clobbered = hoisted.replace(
        "   d0007: 41 ff d7                 callq *%r15\n",
        "   d0007: 4d 89 c7                 movq %r8, %r15\n   d000a: 41 ff d7                 callq *%r15\n",
    ).replace("d000a: 48 ff c9", "d000b: 48 ff c9")
    assert len(_hot_call_errors(relocs + clobbered, "x86_64")) == 1, "clobbered %r15 must fail"

    # `simd.vectorize` trampoline of an allowlisted stage kernel: its `{closure#0}` is the body.
    trampoline = (
        "00000000000c0000 <timeless_fft::kernels::bailey::vertical::run_vert_fft::<Sse4_2, f32, f32x4<Sse4_2>>>:\n"
        "   c0000: e8 fb 0f 00 00           callq 0xc1000 <<Sse4_2 as Simd>::vectorize::vectorize_sse4_2::"
        "<timeless_fft::kernels::bailey::vertical::vert_r4_stage<Sse4_2, f32, f32x4<Sse4_2>>::{closure#0}, ()>>\n"
        "   c0005: 48 ff c9                 decq %rcx\n"
        "   c0008: 75 f6                    jne 0xc0000\n"
        "   c000a: c3                       retq\n"
    )
    assert not _hot_call_errors(trampoline, "x86_64"), "stage-kernel vectorize trampoline must pass"
    # Recursive trampoline (`(.llvm.<hash>)` local suffix) of the depth-first DIF orchestrator.
    dif = (
        "<Avx2 as Simd>::vectorize::vectorize_avx2::<timeless_fft::kernels::radix128::dif::"
        "radix4_dif_aosoa_depth_first<Avx2, f64>::{closure#0}, ()> (.llvm.4206745834357292376)"
    )
    recursive = (
        f"00000000000b0000 <{dif}>:\n"
        f"   b0000: e8 fb 0f 00 00           callq 0xb0000 <{dif}>\n"
        "   b0005: 48 ff c9                 decq %rcx\n"
        "   b0008: 75 f6                    jne 0xb0000\n"
        "   b000a: c3                       retq\n"
    )
    assert not _hot_call_errors(recursive, "x86_64"), "recursive DIF trampoline must pass"
    # ... but an outlined helper closure inside a trampoline name is still forbidden.
    nested = recursive.replace("{closure#0}, ()> (.llvm", "{closure#0}::{closure#1}, ()> (.llvm", 2)
    assert len(_hot_call_errors(nested, "x86_64")) == 1, "nested outlined closure must fail"


def _panic_errors(asm: str, arch: str) -> list[str]:
    errs, _, _, _ = audit_disassembly(asm, arch, 4096, True, True, False)
    return [e for e in errs if "inner-loop panic" in e]


def run_panic_self_test() -> None:
    relocs = (
        "DYNAMIC RELOCATION RECORDS\n"
        "OFFSET           TYPE                     VALUE\n"
        "00000000000f1000 R_X86_64_RELATIVE        *ABS*+0xf0000\n\n"
        "00000000000f0000 <core::panicking::panic_bounds_check>:\n"
        "   f0000: 0f 0b                    ud2\n\n"
    )
    tile = "timeless_fft::kernels::execute::hybrid::transpose_hybrid_tile::<true, Avx2, f32>"
    assert HOT_KERNEL_RE.search(tile), "transpose_hybrid_tile must be a hot kernel"
    # Issue #63: a GOT-routed `panic_bounds_check` (`callq *X(%rip)  # <writev+..>`) taken from
    # inside a genuine CFG cycle -> MUST FAIL `--check-hot-panics` once the slot is resolved.
    got_in_loop = (
        f"00000000000e0000 <{tile}>:\n"
        "   e0000: 48 39 c8                 cmpq %rcx, %rax\n"
        "   e0003: 73 0c                    jae 0xe0011\n"
        "   e0005: c5 fc 58 c1              vaddps %ymm1, %ymm0, %ymm0\n"
        "   e0009: 48 ff c9                 decq %rcx\n"
        "   e000c: 75 f2                    jne 0xe0000\n"
        "   e000e: c3                       retq\n"
        "   e000f: 90                       nop\n"
        "   e0010: 90                       nop\n"
        "   e0011: 48 89 c7                 movq %rax, %rdi\n"
        "   e0014: ff 15 e6 0f 01 00        callq *0x10fe6(%rip)  # 0xf1000 <writev+0xf1000>\n"
    )
    errs = _panic_errors(relocs + got_in_loop, "x86_64")
    assert len(errs) == 1 and "0xe0003: jae" in errs[0], f"GOT panic in loop must fail: {errs}"
    # Same stub reached only from an entry check outside the cycle (cold landing pad) -> PASS.
    got_entry = got_in_loop.replace(
        "   e0000: 48 39 c8                 cmpq %rcx, %rax\n   e0003: 73 0c                    jae 0xe0011\n",
        "   e0000: 48 39 c8                 cmpq %rcx, %rax\n   e0003: 73 0c                    jae 0xe0005\n",
    ).replace("jne 0xe0000", "jne 0xe0005")
    got_entry = got_entry.replace(
        "   e000e: c3                       retq\n",
        "   e000e: c3                       retq\n   e000f: 72 00                    jb 0xe0011\n",
    ).replace("   e000f: 90                       nop\n", "", 1)
    assert not _panic_errors(relocs + got_entry, "x86_64"), "GOT panic landing pad outside cycle"
    # Cold panic block with > 4 argument-setup instructions (missed by a short walk-back).
    long_setup = (
        "0000000000010000 <timeless_fft::kernels::radix128::dif::radix4_dif_aosoa_depth_first::<Neon, f32>>:\n"
        "   10000: eb01001f     cmp x0, x1\n"
        "   10004: 540000c8     b.hi 0x1001c\n"
        "   10008: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   1000c: f1000442     subs x2, x2, #0x1\n"
        "   10010: 54ffff81     b.ne 0x10000\n"
        "   10014: d65f03c0     ret\n"
        "   10018: d503201f     nop\n"
        "   1001c: aa0003e2     mov x2, x0\n"
        "   10020: aa0103e3     mov x3, x1\n"
        "   10024: 90000000     adrp x0, 0x10000\n"
        "   10028: 91000000     add x0, x0, #0x0\n"
        "   1002c: aa0203e1     mov x1, x2\n"
        "   10030: 94000010     bl 0x10070 <core::slice::index::slice_index_fail>\n"
    )
    errs = _panic_errors(long_setup, "aarch64")
    assert len(errs) == 1 and "0x10004: b.hi" in errs[0], f"long-setup panic block must fail: {errs}"
    # Fall-through layout: the loop skips forward over a cold block laid out inside `[lo, hi]`.
    fallthrough = (
        "0000000000020000 <timeless_fft::kernels::radix128::radix4::radix4_aosoa::<Neon, f32>>:\n"
        "   20000: eb01001f     cmp x0, x1\n"
        "   20004: 54000063     b.lo 0x20010\n"
        "   20008: aa0003e0     mov x0, x0\n"
        "   2000c: 94000010     bl 0x20060 <core::panicking::panic_bounds_check>\n"
        "   20010: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   20014: f1000442     subs x2, x2, #0x1\n"
        "   20018: 54ffff41     b.ne 0x20000\n"
        "   2001c: d65f03c0     ret\n"
    )
    errs = _panic_errors(fallthrough, "aarch64")
    assert len(errs) == 1 and "0x20004: b.lo" in errs[0], f"fall-through panic must fail: {errs}"
    # Cold block inside `[lo, hi]` reached only by the entry check: not loop code -> PASS.
    entry_only = (
        "0000000000030000 <timeless_fft::kernels::radix128::radix4::radix4_aosoa::<Neon, f64>>:\n"
        "   30000: eb01001f     cmp x0, x1\n"
        "   30004: 54000042     b.hs 0x3000c\n"
        "   30008: 14000002     b 0x30010\n"
        "   3000c: 94000010     bl 0x30060 <core::panicking::panic_bounds_check>\n"
        "   30010: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   30014: f1000442     subs x2, x2, #0x1\n"
        "   30018: 54ffff81     b.ne 0x30008\n"
        "   3001c: d65f03c0     ret\n"
    )
    assert not _panic_errors(entry_only, "aarch64"), "entry-only cold block must not be loop code"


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

    run_hot_call_self_test()
    run_panic_self_test()
    print("check_asm: self-test PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
