// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Pending-phase symbolic codelet IR inspired by JuliaMath/FFTL.jl (MIT).

//! Symbolic FFT codelet generator (build-time, zero external dependencies).
//!
//! Inspired by the pending-phase `(-i)^k` symbolic IR and composite register
//! factorization of `JuliaMath/FFTL.jl` (`src/codegen.jl`, MIT License,
//! commit `c645d16e848a41776f12e8cb52d12872166308b4`).
//!
//! Emits safe, `#![no_std]`, `#![forbid(unsafe_code)]` generic `fearless_simd`
//! butterflies into `$OUT_DIR/codelets.rs` with zero trivial multiplications
//! and zero `fneg` instructions in hot vector loops.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Copy, Clone, Debug)]
struct Term {
    vid: usize,
    /// Pending multiplication by `(-i)^rot`, where `rot in 0..4`.
    rot: u8,
}

#[derive(Copy, Clone, Debug)]
enum Op {
    Load(usize),
    Add(usize, usize),
    Sub(usize, usize),
    /// `a + (-i) * b = (ar + bi, ai - br)`
    AddNegI(usize, usize),
    /// `a + (+i) * b = (ar - bi, ai + br)`
    AddPosI(usize, usize),
    /// `exp(-i * pi / 4) * a = sqrt(1/2) * (ar + ai, ai - ar)`
    MulW8MinusI(usize),
    /// `exp(-i * pi / 8) * a = (ar * c8 + ai * s8, ai * c8 - ar * s8)`
    MulW16_1(usize),
    /// `exp(-i * 3 * pi / 8) * a = (ar * s8 + ai * c8, ai * s8 - ar * c8)`
    MulW16_3(usize),
    /// Materialize pending rotation (never needed for R4/R8/R16 forward).
    #[allow(dead_code)]
    Materialize(usize, u8),
}

struct IrBuilder {
    ops: Vec<(usize, Op)>,
    next_id: usize,
}

impl IrBuilder {
    fn new() -> Self {
        Self {
            ops: Vec::new(),
            next_id: 0,
        }
    }

    fn emit(&mut self, op: Op) -> usize {
        let vid = self.next_id;
        self.next_id += 1;
        self.ops.push((vid, op));
        vid
    }

    fn load(&mut self, idx: usize) -> Term {
        let vid = self.emit(Op::Load(idx));
        Term { vid, rot: 0 }
    }

    #[inline]
    fn rot(t: Term, dk: u8) -> Term {
        Term {
            vid: t.vid,
            rot: (t.rot + dk) & 3,
        }
    }

    fn add(&mut self, a: Term, b: Term) -> Term {
        let delta = (b.rot.wrapping_sub(a.rot)) & 3;
        let op = match delta {
            0 => Op::Add(a.vid, b.vid),
            1 => Op::AddNegI(a.vid, b.vid),
            2 => Op::Sub(a.vid, b.vid),
            _ => Op::AddPosI(a.vid, b.vid),
        };
        let vid = self.emit(op);
        Term { vid, rot: a.rot }
    }

    fn sub(&mut self, a: Term, b: Term) -> Term {
        self.add(a, Self::rot(b, 2))
    }

    /// Exact forward twiddle `W_den^num = exp(-2*pi*i * num / den)` for `den = 8`.
    fn mul_w8(&mut self, t: Term, num: usize) -> Term {
        let r = num & 7;
        let q = (r / 2) as u8; // quarter-turns
        let t = Self::rot(t, q);
        if (r & 1) == 0 {
            t
        } else {
            let vid = self.emit(Op::MulW8MinusI(t.vid));
            Term { vid, rot: t.rot }
        }
    }

    fn dft2(&mut self, x: [Term; 2]) -> [Term; 2] {
        [self.add(x[0], x[1]), self.sub(x[0], x[1])]
    }

    fn dft4(&mut self, x: [Term; 4]) -> [Term; 4] {
        let t0 = self.add(x[0], x[2]);
        let t1 = self.sub(x[0], x[2]);
        let t2 = self.add(x[1], x[3]);
        let t3 = Self::rot(self.sub(x[1], x[3]), 1); // * (-i)
        [
            self.add(t0, t2),
            self.add(t1, t3),
            self.sub(t0, t2),
            self.sub(t1, t3),
        ]
    }

    /// Cooley-Tukey register factorization `R8 = 4 x 2`:
    /// Stage 1: two 4-point DFTs (even indices `0,2,4,6` and odd indices `1,3,5,7`).
    /// Twiddles: `W_8^(j2 * k1)` applied to odd half (`j2 = 1`).
    /// Stage 2: four 2-point DFTs combining even and odd halves.
    fn build_radix8_fwd(&mut self) -> [usize; 8] {
        let x: [Term; 8] = core::array::from_fn(|i| self.load(i));
        let even = self.dft4([x[0], x[2], x[4], x[6]]);
        let odd_raw = self.dft4([x[1], x[3], x[5], x[7]]);
        let mut out = [0usize; 8];
        for k1 in 0..4 {
            let tw = self.mul_w8(odd_raw[k1], k1);
            let pair = self.dft2([even[k1], tw]);
            out[k1] = self.materialize(pair[0]);
            out[k1 + 4] = self.materialize(pair[1]);
        }
        out
    }

    /// Exact forward twiddle `W_16^num = exp(-2*pi*i * num / 16)`.
    fn mul_w16(&mut self, t: Term, num: usize) -> Term {
        let r = num & 15;
        let q = (r / 4) as u8; // quarter-turns
        let t = Self::rot(t, q);
        match r & 3 {
            0 => t,
            1 => {
                let vid = self.emit(Op::MulW16_1(t.vid));
                Term { vid, rot: t.rot }
            }
            2 => {
                let vid = self.emit(Op::MulW8MinusI(t.vid));
                Term { vid, rot: t.rot }
            }
            _ => {
                let vid = self.emit(Op::MulW16_3(t.vid));
                Term { vid, rot: t.rot }
            }
        }
    }

    /// Cooley-Tukey register factorization `R16 = 4 x 4`:
    /// Stage 1: four 4-point DFTs (`j = 4*j1 + j2`), followed by `W_16^(j2 * k1)`.
    /// Stage 2: four 4-point DFTs across `j2` for each `k1`, output at `k = k1 + 4*k2`.
    fn build_radix16_fwd(&mut self) -> [usize; 16] {
        let x: [Term; 16] = core::array::from_fn(|i| self.load(i));
        let mut stage1 = [[Term { vid: 0, rot: 0 }; 4]; 4];
        for j2 in 0..4 {
            let sub = self.dft4([x[j2], x[4 + j2], x[8 + j2], x[12 + j2]]);
            for k1 in 0..4 {
                stage1[j2][k1] = self.mul_w16(sub[k1], j2 * k1);
            }
        }
        let mut out = [0usize; 16];
        for k1 in 0..4 {
            let sub = self.dft4([stage1[0][k1], stage1[1][k1], stage1[2][k1], stage1[3][k1]]);
            for k2 in 0..4 {
                out[k1 + 4 * k2] = self.materialize(sub[k2]);
            }
        }
        out
    }

    fn materialize(&mut self, t: Term) -> usize {
        if t.rot == 0 {
            t.vid
        } else {
            self.emit(Op::Materialize(t.vid, t.rot))
        }
    }
}

fn emit_ops(s: &mut String, ops: &[(usize, Op)]) {
    for &(vid, op) in ops {
        match op {
            Op::Load(idx) => {
                writeln!(s, "    let (v{vid}_r, v{vid}_i) = x[{idx}];").unwrap();
            }
            Op::Add(a, b) => {
                writeln!(s, "    let v{vid}_r = v{a}_r + v{b}_r;").unwrap();
                writeln!(s, "    let v{vid}_i = v{a}_i + v{b}_i;").unwrap();
            }
            Op::Sub(a, b) => {
                writeln!(s, "    let v{vid}_r = v{a}_r - v{b}_r;").unwrap();
                writeln!(s, "    let v{vid}_i = v{a}_i - v{b}_i;").unwrap();
            }
            Op::AddNegI(a, b) => {
                writeln!(s, "    let v{vid}_r = v{a}_r + v{b}_i;").unwrap();
                writeln!(s, "    let v{vid}_i = v{a}_i - v{b}_r;").unwrap();
            }
            Op::AddPosI(a, b) => {
                writeln!(s, "    let v{vid}_r = v{a}_r - v{b}_i;").unwrap();
                writeln!(s, "    let v{vid}_i = v{a}_i + v{b}_r;").unwrap();
            }
            Op::MulW8MinusI(a) => {
                writeln!(s, "    let v{vid}_r = (v{a}_r + v{a}_i) * sqrt1_2;").unwrap();
                writeln!(s, "    let v{vid}_i = (v{a}_i - v{a}_r) * sqrt1_2;").unwrap();
            }
            Op::MulW16_1(a) => {
                writeln!(s, "    let v{vid}_r = v{a}_i.madd(s8, v{a}_r * c8);").unwrap();
                writeln!(s, "    let v{vid}_i = v{a}_r.nmadd(s8, v{a}_i * c8);").unwrap();
            }
            Op::MulW16_3(a) => {
                writeln!(s, "    let v{vid}_r = v{a}_i.madd(c8, v{a}_r * s8);").unwrap();
                writeln!(s, "    let v{vid}_i = v{a}_r.nmadd(c8, v{a}_i * s8);").unwrap();
            }
            Op::Materialize(..) => unreachable!(),
        }
    }
}

fn emit_all_codelets() -> String {
    let mut b8 = IrBuilder::new();
    let outs8 = b8.build_radix8_fwd();
    assert!(
        !b8.ops
            .iter()
            .any(|(_, op)| matches!(op, Op::Materialize(..))),
        "R8 forward codelet must absorb all (-i)^k phases with zero fneg"
    );

    let mut b16 = IrBuilder::new();
    let outs16 = b16.build_radix16_fwd();
    assert!(
        !b16.ops
            .iter()
            .any(|(_, op)| matches!(op, Op::Materialize(..))),
        "R16 forward codelet must absorb all (-i)^k phases with zero fneg"
    );

    let mut s = String::new();
    writeln!(
        s,
        "// Auto-generated by build.rs (FFTL.jl pending-phase symbolic IR: R8 = 4x2, R16 = 4x4)."
    )
    .unwrap();
    writeln!(s, "use fearless_simd::Simd;").unwrap();
    writeln!(s, "use crate::simd::SimdVec;").unwrap();
    writeln!(s, "use crate::types::Float;\n").unwrap();

    writeln!(
        s,
        "/// Forward radix-8 butterfly generated from pending-phase `(-i)^k` IR."
    )
    .unwrap();
    writeln!(s, "/// 52 real adds, 4 real muls (`INV_SQRT2`), 0 `fneg`.").unwrap();
    writeln!(s, "#[inline(always)]").unwrap();
    writeln!(
        s,
        "pub(crate) fn radix8_butterfly_fwd_symbolic<S: Simd, F: Float, V: SimdVec<S, F>>("
    )
    .unwrap();
    writeln!(s, "    simd: S,").unwrap();
    writeln!(s, "    x: [(V, V); 8],").unwrap();
    writeln!(s, ") -> [(V, V); 8] {{").unwrap();
    writeln!(s, "    let sqrt1_2 = V::splat(simd, F::INV_SQRT2);").unwrap();
    emit_ops(&mut s, &b8.ops);
    writeln!(s, "    [").unwrap();
    for &o in &outs8 {
        writeln!(s, "        (v{o}_r, v{o}_i),").unwrap();
    }
    writeln!(s, "    ]").unwrap();
    writeln!(s, "}}\n").unwrap();

    writeln!(
        s,
        "/// Forward radix-16 butterfly (`4x4`) generated from pending-phase `(-i)^k` IR."
    )
    .unwrap();
    writeln!(s, "/// 136 real adds, 16 real muls, 8 real FMAs, 0 `fneg`.").unwrap();
    writeln!(s, "#[inline(always)]").unwrap();
    writeln!(
        s,
        "pub(crate) fn radix16_butterfly_fwd_symbolic<S: Simd, F: Float, V: SimdVec<S, F>>("
    )
    .unwrap();
    writeln!(s, "    simd: S,").unwrap();
    writeln!(s, "    x: [(V, V); 16],").unwrap();
    writeln!(s, ") -> [(V, V); 16] {{").unwrap();
    writeln!(s, "    let sqrt1_2 = V::splat(simd, F::INV_SQRT2);").unwrap();
    writeln!(
        s,
        "    let c8 = V::splat(simd, F::from_f64(0.923_879_532_511_286_7));"
    )
    .unwrap();
    writeln!(
        s,
        "    let s8 = V::splat(simd, F::from_f64(0.382_683_432_365_089_8));"
    )
    .unwrap();
    emit_ops(&mut s, &b16.ops);
    writeln!(s, "    [").unwrap();
    for &o in &outs16 {
        writeln!(s, "        (v{o}_r, v{o}_i),").unwrap();
    }
    writeln!(s, "    ]").unwrap();
    writeln!(s, "}}").unwrap();
    s
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let dest = Path::new(&out_dir).join("codelets.rs");
    let code = emit_all_codelets();
    fs::write(&dest, code).expect("failed to write generated codelets.rs");
}
