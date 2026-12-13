//! `FEAT_FP16`, `FEAT_FHM` and `FEAT_BF16`: the encodings only half
//! precision and BFloat16 have.
//!
//! The scalar half-precision instructions that share their encodings with
//! single and double precision (`FADD Hd, Hn, Hm` is `FADD`'s `ftype ==
//! 0b11`) are the base interpreter's, which asks `FEAT_FP16` when it meets
//! that `ftype`. What is here is every row whose feature is `Fp16`, `Fhm` or
//! `Bf16`: the Advanced SIMD "FP16" groups, the half-precision by-element
//! forms, the widening multiply-accumulates, and the BFloat16 instructions.
//! The arithmetic is [`rsemu_float`] through [`fp`], as everywhere else, plus
//! the handful of Arm functions that are not an IEEE operation — `FPMulX`,
//! `FPRecipStepFused`, `FPRSqrtStepFused`, `FPRecipEstimate`,
//! `FPRSqrtEstimate`, `FPRecpX`, `FPMulAddH` and the BFloat16 dot product's
//! round-to-odd — each written from its DDI 0487 shared pseudocode and
//! cited where it is.
//!
//! Nothing here is reached on a part without the feature: [`isa::decode`]
//! filters the row out first.

use rsemu_float::{B16, B32, B64, Category, Env, Flags, Format, Round};

use super::super::fp::{self, Prec};
use super::super::isa::{self, Fmt, Insn, Op};
use super::super::simd::{self, Arrangement, FpCmp};
use super::{Exec, Trap};

/// Half precision, which every operation in the `FEAT_FP16` half of this
/// module is at.
const H: Prec = Prec::Half;

/// BFloat16 as an interchange-shaped format: binary32's exponent with seven
/// stored fraction bits. Only `BFCVT`/`BFCVTN` round to it — `FPRoundBF`
/// is `FPRoundBase` at `F = 7` with single precision's exponent range — so
/// `rsemu_float::convert` into it is that rounding exactly, flags, `FZ` and `DN`
/// included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bf16;

impl Format for Bf16 {
    const SIG_BITS: u32 = 7;
    const EXP_BITS: u32 = 8;
}

impl Exec<'_> {
    /// Execute one `FEAT_FP16`, `FEAT_FHM` or `FEAT_BF16` row. The caller,
    /// `Exec::ext_execute`, has taken the `CPACR_EL1` trap already.
    pub(super) fn fp16_execute(&mut self, word: u32, insn: &Insn) -> Result<(), Trap> {
        let op = insn.op;
        match insn.fmt {
            Fmt::Fp16Same => self.h_same(word, op, false),
            Fmt::Fp16ScalarSame => self.h_same(word, op, true),
            Fmt::Fp16Misc => self.h_misc(word, op, false),
            Fmt::Fp16ScalarMisc => self.h_misc(word, op, true),
            Fmt::Fp16Pair => self.h_pair(word, op),
            Fmt::Fp16Across => self.h_across(word, op),
            Fmt::Fp16Elem => self.h_elem(word, op, false),
            Fmt::Fp16ScalarElem => self.h_elem(word, op, true),
            Fmt::Fp16Imm => {
                // DDI 0487 C7.2 "FMOV (vector, immediate)", half-precision:
                // `imm16 = imm8<7>:NOT(imm8<6>):Replicate(imm8<6>,2):
                // imm8<5:0>:Zeros(6)`, which is `VFPExpandImm` at N = 16.
                let imm8 = (isa::field(word, 18, 16) << 5) | isa::field(word, 9, 5);
                let imm = fp::expand_imm(imm8, H);
                let arr = half_arr(word);
                let mut out = 0u128;
                for lane in 0..arr.lanes {
                    out = simd::set_elem(out, 1, lane, imm);
                }
                self.vset(isa::rd(word), arr, out);
                Ok(())
            }
            Fmt::FhmVec | Fmt::FhmElem => {
                self.fhm(word, op);
                Ok(())
            }
            Fmt::Bf16Vec | Fmt::Bf16DotElem | Fmt::Bf16MlalElem => {
                self.bf16_arith(word, op);
                Ok(())
            }
            Fmt::Bf16Cvt => {
                // DDI 0487 C7.2 "BFCVT": `FPConvertBF(V[n], FPCR)` into the
                // bottom halfword, the rest zero (no `FEAT_AFP`, so
                // `IsMerging` is false).
                let (r, flags) = bf16_convert(self.st.v.read(isa::rn(word), 4), self.st.sys.fpcr);
                self.set_fp_flags(flags);
                self.st.v.write(isa::rd(word), 2, r);
                Ok(())
            }
            Fmt::Bf16Cvtn => {
                // "BFCVTN, BFCVTN2": four singles to four BFloat16 values,
                // written with `Vpart[d, part]` — the low half with the top
                // cleared, or the top half with the low half kept.
                let a = self.st.v.q(isa::rn(word));
                let mut half = 0u128;
                let mut flags = Flags::NONE;
                for e in 0..4 {
                    let (r, f) = bf16_convert(simd::elem(a, 2, e), self.st.sys.fpcr);
                    flags |= f;
                    half = simd::set_elem(half, 1, e, r);
                }
                self.set_fp_flags(flags);
                let d = isa::rd(word);
                let value = if op == Op::Bfcvtn2 {
                    (self.st.v.q(d) & u128::from(u64::MAX)) | (half << 64)
                } else {
                    half
                };
                self.st.v.set_q(d, value);
                Ok(())
            }
            _ => Err(Trap::undefined()),
        }
    }

    /// Write `out` as a scalar half (one lane, the rest zero) or as a vector
    /// of the arrangement `Q` names.
    fn h_write(&mut self, word: u32, scalar: bool, out: u128) {
        let d = isa::rd(word);
        if scalar {
            self.st.v.write(d, 2, simd::elem(out, 1, 0));
        } else {
            self.vset(d, half_arr(word), out);
        }
    }

    /// The three-same groups, vector and scalar (DDI 0487 C4.1 "Advanced
    /// SIMD three same (FP16)" and "scalar three same FP16").
    fn h_same(&mut self, word: u32, op: Op, scalar: bool) -> Result<(), Trap> {
        let lanes = if scalar { 1 } else { half_arr(word).lanes };
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));
        let acc = self.st.v.q(d);
        let env = fp::env(self.st.sys.fpcr, H);
        let kind = same_kind(op).ok_or_else(Trap::undefined)?;
        let pairwise = matches!(
            op,
            Op::FaddpH | Op::FmaxpH | Op::FminpH | Op::FmaxnmpH | Op::FminnmpH
        );
        let mut flags = Flags::NONE;
        let mut out = 0u128;
        for lane in 0..lanes {
            // A pairwise operation reads the concatenation `Vm:Vn` in
            // adjacent pairs, the low half of the result from `Vn`.
            let (x, y) = if pairwise {
                let half = lanes / 2;
                let (src, k) = if lane < half {
                    (a, lane)
                } else {
                    (b, lane - half)
                };
                (simd::elem(src, 1, 2 * k), simd::elem(src, 1, 2 * k + 1))
            } else {
                (simd::elem(a, 1, lane), simd::elem(b, 1, lane))
            };
            let (value, f) = binary(kind, x, y, simd::elem(acc, 1, lane), env);
            flags |= f;
            out = simd::set_elem(out, 1, lane, value);
        }
        self.set_fp_flags(flags);
        self.h_write(word, scalar, out);
        Ok(())
    }

    /// The two-register miscellaneous groups, vector and scalar.
    fn h_misc(&mut self, word: u32, op: Op, scalar: bool) -> Result<(), Trap> {
        let lanes = if scalar { 1 } else { half_arr(word).lanes };
        let a = self.st.v.q(isa::rn(word));
        let fpcr = self.st.sys.fpcr;
        let op = vector_op(op);
        let mut flags = Flags::NONE;
        let mut out = 0u128;
        for lane in 0..lanes {
            let (value, f) = unary(op, simd::elem(a, 1, lane), fpcr)?;
            flags |= f;
            out = simd::set_elem(out, 1, lane, value);
        }
        self.set_fp_flags(flags);
        self.h_write(word, scalar, out);
        Ok(())
    }

    /// `FADDP`/`FMAXP`/`FMINP`/`FMAXNMP`/`FMINNMP Hd, Vn.2H`: the operation
    /// on the two bottom lanes.
    fn h_pair(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let a = self.st.v.q(isa::rn(word));
        let env = fp::env(self.st.sys.fpcr, H);
        let kind = match op {
            Op::FaddpHs => Kind::Add,
            Op::FmaxpHs => Kind::Max,
            Op::FminpHs => Kind::Min,
            Op::FmaxnmpHs => Kind::MaxNum,
            Op::FminnmpHs => Kind::MinNum,
            _ => return Err(Trap::undefined()),
        };
        let (value, flags) = binary(kind, simd::elem(a, 1, 0), simd::elem(a, 1, 1), 0, env);
        self.set_fp_flags(flags);
        self.st.v.write(isa::rd(word), 2, value);
        Ok(())
    }

    /// `FMAXV`/`FMINV`/`FMAXNMV`/`FMINNMV Hd, Vn.<T>` (DDI 0487 shared
    /// pseudocode `FPReduce`): a balanced tree, `op(lo, hi)` at every level,
    /// which is not a left fold for `FPMax`'s choice between equal zeros.
    fn h_across(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let a = self.st.v.q(isa::rn(word));
        let env = fp::env(self.st.sys.fpcr, H);
        let kind = match op {
            Op::FmaxvH => Kind::Max,
            Op::FminvH => Kind::Min,
            Op::FmaxnmvH => Kind::MaxNum,
            Op::FminnmvH => Kind::MinNum,
            _ => return Err(Trap::undefined()),
        };
        let lanes = half_arr(word).lanes;
        let mut level: [u64; 8] = [0; 8];
        for (lane, slot) in level.iter_mut().enumerate().take(lanes as usize) {
            *slot = simd::elem(a, 1, lane as u32);
        }
        let mut width = lanes as usize;
        let mut flags = Flags::NONE;
        while width > 1 {
            for i in 0..width / 2 {
                let (value, f) = binary(kind, level[2 * i], level[2 * i + 1], 0, env);
                flags |= f;
                level[i] = value;
            }
            width /= 2;
        }
        self.set_fp_flags(flags);
        self.st.v.write(isa::rd(word), 2, level[0]);
        Ok(())
    }

    /// `FMLA`/`FMLS`/`FMUL`/`FMULX` by one halfword, vector and scalar
    /// (DDI 0487 C7.2, the `_RH_H` encodings): `Vm` is four bits and the
    /// index is `H:L:M`.
    fn h_elem(&mut self, word: u32, op: Op, scalar: bool) -> Result<(), Trap> {
        let lanes = if scalar { 1 } else { half_arr(word).lanes };
        let index = elem_index_hlm(word);
        let fixed = simd::elem(self.st.v.q(isa::field(word, 19, 16)), 1, index);
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let acc = self.st.v.q(d);
        let env = fp::env(self.st.sys.fpcr, H);
        let kind = match op {
            Op::FmlaElemH | Op::FmlaElemHs => Kind::Mla,
            Op::FmlsElemH | Op::FmlsElemHs => Kind::Mls,
            Op::FmulElemH | Op::FmulElemHs => Kind::Mul,
            Op::FmulxElemH | Op::FmulxElemHs => Kind::Mulx,
            _ => return Err(Trap::undefined()),
        };
        let mut flags = Flags::NONE;
        let mut out = 0u128;
        for lane in 0..lanes {
            let (value, f) = binary(
                kind,
                simd::elem(a, 1, lane),
                fixed,
                simd::elem(acc, 1, lane),
                env,
            );
            flags |= f;
            out = simd::set_elem(out, 1, lane, value);
        }
        self.set_fp_flags(flags);
        self.h_write(word, scalar, out);
        Ok(())
    }

    /// `FMLAL`, `FMLAL2`, `FMLSL`, `FMLSL2`, vector and by element (DDI 0487
    /// C7.2): each single-precision lane of `Vd` accumulates the product of
    /// the half-precision lanes beneath it, from the bottom half of the
    /// sources (`Vpart[n, 0]`) or, for the `2` forms, the top half
    /// (`Vpart[n, 1]`), fused (`FPMulAddH`). The subtracting forms negate
    /// the `Vn` element first. By element, `Vm` is four bits and the index
    /// `H:L:M`.
    fn fhm(&mut self, word: u32, op: Op) {
        let q = isa::q(word);
        let lanes: u32 = if q { 4 } else { 2 };
        let part = u32::from(matches!(
            op,
            Op::Fmlal2Vec | Op::Fmlsl2Vec | Op::Fmlal2Elem | Op::Fmlsl2Elem
        ));
        let sub = matches!(
            op,
            Op::FmlslVec | Op::Fmlsl2Vec | Op::FmlslElem | Op::Fmlsl2Elem
        );
        let by_elem = matches!(
            op,
            Op::FmlalElem | Op::FmlslElem | Op::Fmlal2Elem | Op::Fmlsl2Elem
        );
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let acc = self.st.v.q(d);
        let (b, fixed) = if by_elem {
            let m = self.st.v.q(isa::field(word, 19, 16));
            (0, Some(simd::elem(m, 1, elem_index_hlm(word))))
        } else {
            (self.st.v.q(isa::rm(word)), None)
        };
        let fpcr = self.st.sys.fpcr;
        let mut flags = Flags::NONE;
        let mut out = 0u128;
        for e in 0..lanes {
            let x = simd::elem(a, 1, e + part * lanes);
            let x = if sub { fp::neg(H, x) } else { x };
            let y = fixed.unwrap_or_else(|| simd::elem(b, 1, e + part * lanes));
            let (value, f) = mul_add_h(simd::elem(acc, 2, e), x, y, fpcr);
            flags |= f;
            out = simd::set_elem(out, 2, e, value);
        }
        self.set_fp_flags(flags);
        let arr = Arrangement { esize: 2, lanes };
        self.vset(d, arr, out);
    }

    /// `BFDOT`, `BFMMLA`, `BFMLALB`/`BFMLALT`, vector and by element.
    fn bf16_arith(&mut self, word: u32, op: Op) {
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let acc = self.st.v.q(d);
        let fpcr = self.st.sys.fpcr;
        match op {
            Op::BfdotVec | Op::BfdotElem => {
                // DDI 0487 C7.2 "BFDOT (vector)", "BFDOT (by element)":
                // each word lane adds the dot product of a pair of
                // BFloat16 lanes, `BFDotAdd`. By element the `Vm` pair is
                // `H:L` and `Vm` is `M:Rm`.
                let lanes: u32 = if isa::q(word) { 4 } else { 2 };
                let b = self.st.v.q(isa::rm(word));
                let pair = if op == Op::BfdotElem {
                    Some((u32::from(isa::bit(word, 11)) << 1) | u32::from(isa::bit(word, 21)))
                } else {
                    None
                };
                let mut out = 0u128;
                for e in 0..lanes {
                    let p = pair.unwrap_or(e);
                    let sum = bf_dot_add(
                        simd::elem(acc, 2, e),
                        simd::elem(a, 1, 2 * e),
                        simd::elem(a, 1, 2 * e + 1),
                        simd::elem(b, 1, 2 * p),
                        simd::elem(b, 1, 2 * p + 1),
                    );
                    out = simd::set_elem(out, 2, e, sum);
                }
                self.vset(d, Arrangement { esize: 2, lanes }, out);
            }
            Op::Bfmmla => {
                // "BFMMLA" and `BFMatMulAddH`: `Vn` a 2x4 matrix by rows,
                // `Vm` a 4x2 one by columns, accumulated into the 2x2
                // single-precision `Vd` by two `BFDotAdd`s per element.
                let b = self.st.v.q(isa::rm(word));
                let mut out = 0u128;
                for i in 0..2 {
                    for j in 0..2 {
                        let mut sum = simd::elem(acc, 2, 2 * i + j);
                        for k in 0..2 {
                            sum = bf_dot_add(
                                sum,
                                simd::elem(a, 1, 4 * i + 2 * k),
                                simd::elem(a, 1, 4 * i + 2 * k + 1),
                                simd::elem(b, 1, 4 * j + 2 * k),
                                simd::elem(b, 1, 4 * j + 2 * k + 1),
                            );
                        }
                        out = simd::set_elem(out, 2, 2 * i + j, sum);
                    }
                }
                self.st.v.set_q(d, out);
            }
            _ => {
                // "BFMLALB, BFMLALT" (vector and by element) and
                // `BFMulAddH`: the even (`B`) or odd (`T`) BFloat16 lanes,
                // widened by appending sixteen zero bits, through an
                // ordinary single-precision `FPMulAdd` under `FPCR` — flags,
                // `FZ`, `DN` and the rounding mode all apply. By element
                // `Vm` is four bits and the index `H:L:M`.
                let sel = u32::from(matches!(op, Op::Bfmlalt | Op::BfmlaltElem));
                let fixed = if matches!(op, Op::BfmlalbElem | Op::BfmlaltElem) {
                    let m = self.st.v.q(isa::field(word, 19, 16));
                    Some(simd::elem(m, 1, elem_index_hlm(word)))
                } else {
                    None
                };
                let b = self.st.v.q(isa::rm(word));
                let env = fp::env(fpcr, Prec::Single);
                let mut flags = Flags::NONE;
                let mut out = 0u128;
                for e in 0..4 {
                    let x = simd::elem(a, 1, 2 * e + sel) << 16;
                    let y = fixed.unwrap_or_else(|| simd::elem(b, 1, 2 * e + sel)) << 16;
                    let (value, f) = fp::mul_add(Prec::Single, simd::elem(acc, 2, e), x, y, env);
                    flags |= f;
                    out = simd::set_elem(out, 2, e, value);
                }
                self.set_fp_flags(flags);
                self.st.v.set_q(d, out);
            }
        }
    }
}

/// The arrangement of a half-precision vector: `4H`, or `8H` with `Q`.
fn half_arr(word: u32) -> Arrangement {
    Arrangement {
        esize: 1,
        lanes: if isa::q(word) { 8 } else { 4 },
    }
}

/// `H:L:M`, the halfword index of every by-element form whose `Vm` is four
/// bits wide.
fn elem_index_hlm(word: u32) -> u32 {
    (u32::from(isa::bit(word, 11)) << 2)
        | (u32::from(isa::bit(word, 21)) << 1)
        | u32::from(isa::bit(word, 20))
}

/// The two-operand half-precision operations, named once for every encoding
/// that reaches them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Add,
    Sub,
    Mul,
    Div,
    Mulx,
    Max,
    Min,
    MaxNum,
    MinNum,
    Abd,
    Recps,
    Rsqrts,
    Cmp(FpCmp),
    Mla,
    Mls,
}

/// Which operation a three-same row is.
fn same_kind(op: Op) -> Option<Kind> {
    Some(match op {
        Op::FaddH | Op::FaddpH => Kind::Add,
        Op::FsubH => Kind::Sub,
        Op::FmulH => Kind::Mul,
        Op::FdivH => Kind::Div,
        Op::FmulxH | Op::FmulxHs => Kind::Mulx,
        Op::FmaxH | Op::FmaxpH => Kind::Max,
        Op::FminH | Op::FminpH => Kind::Min,
        Op::FmaxnmH | Op::FmaxnmpH => Kind::MaxNum,
        Op::FminnmH | Op::FminnmpH => Kind::MinNum,
        Op::FabdH | Op::FabdHs => Kind::Abd,
        Op::FrecpsH | Op::FrecpsHs => Kind::Recps,
        Op::FrsqrtsH | Op::FrsqrtsHs => Kind::Rsqrts,
        Op::FcmeqH | Op::FcmeqHs => Kind::Cmp(FpCmp::Eq),
        Op::FcmgeH | Op::FcmgeHs => Kind::Cmp(FpCmp::Ge),
        Op::FcmgtH | Op::FcmgtHs => Kind::Cmp(FpCmp::Gt),
        Op::FacgeH | Op::FacgeHs => Kind::Cmp(FpCmp::AbsGe),
        Op::FacgtH | Op::FacgtHs => Kind::Cmp(FpCmp::AbsGt),
        Op::FmlaH => Kind::Mla,
        Op::FmlsH => Kind::Mls,
        _ => return None,
    })
}

/// One lane of a two-operand operation; `acc` is the destination's lane,
/// which only the multiply-accumulates read.
fn binary(kind: Kind, x: u64, y: u64, acc: u64, env: Env) -> (u64, Flags) {
    match kind {
        Kind::Add => fp::add(H, x, y, env),
        Kind::Sub => fp::sub(H, x, y, env),
        Kind::Mul => fp::mul(H, x, y, env),
        Kind::Div => fp::div(H, x, y, env),
        Kind::Mulx => mulx(H, x, y, env),
        Kind::Max => fp::max_min(H, x, y, false, env),
        Kind::Min => fp::max_min(H, x, y, true, env),
        Kind::MaxNum => fp::max_min_num(H, x, y, false, env),
        Kind::MinNum => fp::max_min_num(H, x, y, true, env),
        Kind::Abd => simd::fabd(H, x, y, env),
        Kind::Recps => step_fused(x, y, false, env),
        Kind::Rsqrts => step_fused(x, y, true, env),
        Kind::Cmp(c) => {
            let (held, f) = simd::fcompare(H, x, y, c, env);
            (simd::mask_of(held, 1), f)
        }
        Kind::Mla => fp::mul_add(H, acc, x, y, env),
        Kind::Mls => fp::mul_add(H, acc, fp::neg(H, x), y, env),
    }
}

/// The vector operation a scalar two-register row is the one-lane form of,
/// so that [`unary`] names each operation once.
fn vector_op(op: Op) -> Op {
    match op {
        Op::FcvtnsHs => Op::FcvtnsH,
        Op::FcvtmsHs => Op::FcvtmsH,
        Op::FcvtasHs => Op::FcvtasH,
        Op::ScvtfHs => Op::ScvtfH,
        Op::FcmgtZeroHs => Op::FcmgtZeroH,
        Op::FcmeqZeroHs => Op::FcmeqZeroH,
        Op::FcmltZeroHs => Op::FcmltZeroH,
        Op::FcvtpsHs => Op::FcvtpsH,
        Op::FcvtzsHs => Op::FcvtzsH,
        Op::FrecpeHs => Op::FrecpeH,
        Op::FcvtnuHs => Op::FcvtnuH,
        Op::FcvtmuHs => Op::FcvtmuH,
        Op::FcvtauHs => Op::FcvtauH,
        Op::UcvtfHs => Op::UcvtfH,
        Op::FcmgeZeroHs => Op::FcmgeZeroH,
        Op::FcmleZeroHs => Op::FcmleZeroH,
        Op::FcvtpuHs => Op::FcvtpuH,
        Op::FcvtzuHs => Op::FcvtzuH,
        Op::FrsqrteHs => Op::FrsqrteH,
        other => other,
    }
}

/// One lane of a two-register operation on a half.
fn unary(op: Op, x: u64, fpcr: u64) -> Result<(u64, Flags), Trap> {
    let env = fp::env(fpcr, H);
    let rint = |mode: Option<Round>, exact: bool| {
        fp::round_int(H, x, mode.map_or(env, |r| env.round(r)), exact)
    };
    // The integer is a halfword: `FCVTZS Vd.8H` gives eight 16-bit lanes.
    let to_int = |mode: Round, signed: bool| fp::to_int(H, x, 16, signed, env.round(mode));
    let cmp = |a: u64, b: u64, c: FpCmp| {
        let (held, f) = simd::fcompare(H, a, b, c, env);
        (simd::mask_of(held, 1), f)
    };
    Ok(match op {
        Op::FrintnH => rint(Some(Round::TiesEven), false),
        Op::FrintmH => rint(Some(Round::TowardNegative), false),
        Op::FrintpH => rint(Some(Round::TowardPositive), false),
        Op::FrintzH => rint(Some(Round::TowardZero), false),
        Op::FrintaH => rint(Some(Round::TiesAway), false),
        Op::FrintxH => rint(None, true),
        Op::FrintiH => rint(None, false),
        Op::FcvtnsH => to_int(Round::TiesEven, true),
        Op::FcvtnuH => to_int(Round::TiesEven, false),
        Op::FcvtmsH => to_int(Round::TowardNegative, true),
        Op::FcvtmuH => to_int(Round::TowardNegative, false),
        Op::FcvtpsH => to_int(Round::TowardPositive, true),
        Op::FcvtpuH => to_int(Round::TowardPositive, false),
        Op::FcvtzsH => to_int(Round::TowardZero, true),
        Op::FcvtzuH => to_int(Round::TowardZero, false),
        Op::FcvtasH => to_int(Round::TiesAway, true),
        Op::FcvtauH => to_int(Round::TiesAway, false),
        Op::ScvtfH => fp::from_int(H, x, 16, true, env),
        Op::UcvtfH => fp::from_int(H, x, 16, false, env),
        Op::FcmeqZeroH => cmp(x, 0, FpCmp::Eq),
        Op::FcmgeZeroH => cmp(x, 0, FpCmp::Ge),
        Op::FcmgtZeroH => cmp(x, 0, FpCmp::Gt),
        // `FCMLT #0` and `FCMLE #0` are `0 > x` and `0 >= x`, which is not
        // the negation of `x >= 0` once a NaN is involved.
        Op::FcmltZeroH => cmp(0, x, FpCmp::Gt),
        Op::FcmleZeroH => cmp(0, x, FpCmp::Ge),
        Op::FabsH => (fp::abs(H, x), Flags::NONE),
        Op::FnegH => (fp::neg(H, x), Flags::NONE),
        Op::FsqrtH => fp::sqrt(H, x, env),
        Op::FrecpeH => recip_estimate(x, fpcr),
        Op::FrsqrteH => rsqrt_estimate(x, env),
        Op::FrecpxHs => recpx(x, env),
        _ => return Err(Trap::undefined()),
    })
}

// ---------------------------------------------------------------------------
// The Arm functions that are not one IEEE operation
// ---------------------------------------------------------------------------

/// `FPUnpack`'s flush of a subnormal operand, as a bit operation: a zero of
/// the same sign under the environment's rule, reported where it says so
/// (never, for half precision under `FZ16`).
fn flush(prec: Prec, value: u64, env: Env) -> (u64, Flags) {
    let subnormal = matches!(
        fp::classify(prec, value),
        Category::NegativeSubnormal | Category::PositiveSubnormal
    );
    if !subnormal || !env.subnormal_inputs.flushes() {
        return (value, Flags::NONE);
    }
    let flags = if env.subnormal_inputs.reports() {
        Flags::DENORMAL
    } else {
        Flags::NONE
    };
    (value & fp::sign_bit(prec), flags)
}

fn is_nan(prec: Prec, v: u64) -> bool {
    matches!(
        fp::classify(prec, v),
        Category::SignalingNan | Category::QuietNan
    )
}

fn is_inf(prec: Prec, v: u64) -> bool {
    matches!(
        fp::classify(prec, v),
        Category::PositiveInfinity | Category::NegativeInfinity
    )
}

fn is_zero(prec: Prec, v: u64) -> bool {
    matches!(
        fp::classify(prec, v),
        Category::PositiveZero | Category::NegativeZero
    )
}

/// The default NaN of an environment at a precision.
fn default_nan(prec: Prec, env: Env) -> u64 {
    let quiet = match prec {
        Prec::Half => B16::QUIET_NAN,
        Prec::Single => B32::QUIET_NAN,
        Prec::Double => B64::QUIET_NAN,
    };
    if env.nan.default_sign {
        quiet | fp::sign_bit(prec)
    } else {
        quiet
    }
}

/// The quiet bit of a NaN at a precision.
const fn quiet_bit(prec: Prec) -> u64 {
    match prec {
        Prec::Half => 1 << 9,
        Prec::Single => 1 << 22,
        Prec::Double => 1 << 51,
    }
}

/// `FPProcessNaN`: the operand quietened, or the default NaN under `DN`,
/// raising Invalid Operation for a signaling one.
fn process_nan(prec: Prec, v: u64, env: Env) -> (u64, Flags) {
    let flags = if fp::classify(prec, v) == Category::SignalingNan {
        Flags::INVALID
    } else {
        Flags::NONE
    };
    if env.nan.propagate == rsemu_float::Propagate::Default {
        (default_nan(prec, env), flags)
    } else {
        (v | quiet_bit(prec), flags)
    }
}

/// `FPProcessNaNs`: a signaling NaN in operand order, then a quiet one.
/// `None` when neither operand is a NaN.
fn process_nans(prec: Prec, a: u64, b: u64, env: Env) -> Option<(u64, Flags)> {
    let snan = |v: u64| fp::classify(prec, v) == Category::SignalingNan;
    let pick = if snan(a) {
        a
    } else if snan(b) {
        b
    } else if is_nan(prec, a) {
        a
    } else if is_nan(prec, b) {
        b
    } else {
        return None;
    };
    let (r, _) = process_nan(prec, pick, env);
    let flags = if snan(a) || snan(b) {
        Flags::INVALID
    } else {
        Flags::NONE
    };
    Some((r, flags))
}

/// `FPTwo`, `FPOnePointFive` and friends: a constant at a precision with a
/// sign.
fn signed(prec: Prec, magnitude: u64, negative: bool) -> u64 {
    if negative {
        magnitude | fp::sign_bit(prec)
    } else {
        magnitude
    }
}

/// `FPMulX` (DDI 0487 shared pseudocode): a multiply whose `0 × ∞` is `±2.0`
/// rather than the default NaN, with no exception — which is what makes
/// `FMULX` the step a reciprocal (square root) iteration can use on a zero
/// or infinite input. The operands are flushed first, so a subnormal times
/// infinity is `±2.0` under `FZ16` too.
fn mulx(prec: Prec, x: u64, y: u64, env: Env) -> (u64, Flags) {
    let (fx, ix) = flush(prec, x, env);
    let (fy, iy) = flush(prec, y, env);
    if !is_nan(prec, fx) && !is_nan(prec, fy) {
        let zero_inf =
            (is_inf(prec, fx) && is_zero(prec, fy)) || (is_zero(prec, fx) && is_inf(prec, fy));
        if zero_inf {
            let negative = (x ^ y) & fp::sign_bit(prec) != 0;
            let two = fp::expand_imm(0x00, prec);
            return (signed(prec, two, negative), ix | iy);
        }
    }
    fp::mul(prec, x, y, env)
}

/// `FPRecipStepFused` (`FRECPS`, `2 - x·y`) and `FPRSqrtStepFused`
/// (`FRSQRTS`, `(3 - x·y) / 2`), at half precision.
///
/// `op1` is negated *before* anything else, `FPNeg` being a bit operation,
/// so a NaN in it comes back with its sign flipped. `0 × ∞` is `+2.0` and
/// `+1.5` respectively with no exception; an infinite product is an
/// infinity; everything else is "fully fused" — computed exactly and
/// rounded once. Here that is done in binary64, where it *is* exact: both
/// operands are binary16, so the product has at most 22 significant bits
/// and lies between 2^-48 and 2^32, and adding 2 or 3 to it spans at most
/// 50 bits; halving is exact too. The one rounding is the conversion back
/// to half, which carries the flags, `FZ16` and the rounding mode — and the
/// sign of an exact zero, `+0` but `-0` toward minus infinity, is IEEE's
/// rule for the binary64 sum, which `FPRecipStepFused` states the same way.
fn step_fused(x: u64, y: u64, rsqrt: bool, env: Env) -> (u64, Flags) {
    let x = fp::neg(H, x);
    let (fx, _) = flush(H, x, env);
    let (fy, _) = flush(H, y, env);
    if let Some(nan) = process_nans(H, fx, fy, env) {
        return nan;
    }
    let (inf_x, inf_y) = (is_inf(H, fx), is_inf(H, fy));
    if (inf_x && is_zero(H, fy)) || (is_zero(H, fx) && inf_y) {
        // `FPTwo('0')` and `FPOnePointFive('0')`.
        return (if rsqrt { 0x3e00 } else { 0x4000 }, Flags::NONE);
    }
    if inf_x || inf_y {
        return (fp::inf(H, (fx ^ fy) & 0x8000 != 0), Flags::NONE);
    }
    let exact = Env::ARM.round(env.round);
    let wide = |v: u64| rsemu_float::convert::<B16, B64>(v, exact).0;
    let constant = if rsqrt {
        0x4008_0000_0000_0000
    } else {
        0x4000_0000_0000_0000
    };
    let (mut r, _) = rsemu_float::fma::<B64>(wide(fx), wide(fy), constant, exact);
    if rsqrt {
        r = rsemu_float::mul::<B64>(r, 0x3fe0_0000_0000_0000, exact).0;
    }
    rsemu_float::convert::<B64, B16>(r, env)
}

/// The exponent field and the 52-bit fraction register the estimate
/// pseudocode works on, from a half.
fn estimate_parts(x: u64) -> (i32, u64) {
    (((x >> 10) & 0x1f) as i32, (x & 0x3ff) << 42)
}

/// `RecipEstimate` (DDI 0487 shared pseudocode), the 8-bit form: the
/// reciprocal of a 9-bit fixed-point `a` in [0.5, 1), to 9 bits, rounded to
/// nearest — integer arithmetic only.
fn recip_estimate_int(a: u64) -> u64 {
    let a = a * 2 + 1;
    let b = (1u64 << 19) / a;
    // `(b + 1) DIVRM 2`, which for a non-negative `b` is its ceiling half.
    b.div_ceil(2)
}

/// `RecipSqrtEstimate`, the 8-bit form: the reciprocal square root of a
/// fixed-point `a` in [0.25, 1), as the pseudocode's search for the largest
/// `b` with `a·(b+1)² < 2^28`.
fn rsqrt_estimate_int(a: u64) -> u64 {
    let a = if a < 256 {
        // [0.25, 0.5): promote to the 9-bit range in units of 1/512.
        a * 2 + 1
    } else {
        // [0.5, 1): drop the bottom bit, round up to the nearest 1/256.
        (((a >> 1) << 1) + 1) * 2
    };
    let mut b: u64 = 512;
    while a * (b + 1) * (b + 1) < (1 << 28) {
        b += 1;
    }
    b.div_ceil(2)
}

/// `FPRecipEstimate` at N = 16 (`FRECPE`).
fn recip_estimate(x: u64, fpcr: u64) -> (u64, Flags) {
    let env = fp::env(fpcr, H);
    let (v, _) = flush(H, x, env);
    let negative = v & 0x8000 != 0;
    match fp::classify(H, v) {
        Category::SignalingNan | Category::QuietNan => return process_nan(H, v, env),
        Category::PositiveInfinity | Category::NegativeInfinity => {
            return (signed(H, 0, negative), Flags::NONE);
        }
        Category::PositiveZero | Category::NegativeZero => {
            return (fp::inf(H, negative), Flags::DIV_BY_ZERO);
        }
        _ => {}
    }
    let magnitude = v & 0x7fff;
    // `Abs(value) < 2.0^-16`: a subnormal below 256 × 2^-24. Its reciprocal
    // overflows, to infinity or the largest normal as the rounding mode
    // says, with Overflow and Inexact.
    if magnitude < 0x0100 {
        let to_inf = match env.round {
            Round::TiesEven | Round::TiesAway => true,
            Round::TowardPositive => !negative,
            Round::TowardNegative => negative,
            Round::TowardZero => false,
        };
        let r = if to_inf {
            fp::inf(H, negative)
        } else {
            signed(H, B16::MAX_FINITE, negative)
        };
        return (r, Flags::OVERFLOW | Flags::INEXACT);
    }
    // `FZ16` and `Abs(value) >= 2.0^14`: the result would be subnormal, and
    // is flushed to a zero with `UFC` alone.
    if fpcr & fp::fpcr::FZ16 != 0 && magnitude >= 0x7400 {
        return (signed(H, 0, negative), Flags::UNDERFLOW);
    }
    let (mut exp, mut fraction) = estimate_parts(v);
    if exp == 0 {
        if fraction >> 51 == 0 {
            exp = -1;
            fraction = (fraction << 2) & ((1 << 52) - 1);
        } else {
            fraction = (fraction << 1) & ((1 << 52) - 1);
        }
    }
    let scaled = (1 << 8) | (fraction >> 44);
    let mut result_exp = 29 - exp;
    let estimate = recip_estimate_int(scaled);
    let mut fraction = (estimate & 0xff) << 44;
    if result_exp == 0 {
        fraction = (1 << 51) | (fraction >> 1);
    } else if result_exp == -1 {
        fraction = (1 << 50) | (fraction >> 2);
        result_exp = 0;
    }
    let sign = if negative { 0x8000 } else { 0 };
    (
        sign | ((result_exp as u64 & 0x1f) << 10) | (fraction >> 42),
        Flags::NONE,
    )
}

/// `FPRSqrtEstimate` at N = 16 (`FRSQRTE`).
fn rsqrt_estimate(x: u64, env: Env) -> (u64, Flags) {
    let (v, _) = flush(H, x, env);
    let negative = v & 0x8000 != 0;
    match fp::classify(H, v) {
        Category::SignalingNan | Category::QuietNan => return process_nan(H, v, env),
        Category::PositiveZero | Category::NegativeZero => {
            return (fp::inf(H, negative), Flags::DIV_BY_ZERO);
        }
        _ if negative => return (default_nan(H, env), Flags::INVALID),
        Category::PositiveInfinity => return (0, Flags::NONE),
        _ => {}
    }
    let (mut exp, mut fraction) = estimate_parts(v);
    if exp == 0 {
        while fraction >> 51 == 0 {
            fraction = (fraction << 1) & ((1 << 52) - 1);
            exp -= 1;
        }
        fraction = (fraction << 1) & ((1 << 52) - 1);
    }
    let scaled = if exp & 1 == 0 {
        (1 << 8) | (fraction >> 44)
    } else {
        (1 << 7) | (fraction >> 45)
    };
    // `(44 - exp) DIVRM 2`: `exp` is at least -9 here, so the dividend is
    // positive and rounding down is plain division.
    let result_exp = ((44 - exp) / 2) as u64;
    let estimate = rsqrt_estimate_int(scaled);
    (
        (result_exp & 0x1f) << 10 | (estimate & 0xff) << 2,
        Flags::NONE,
    )
}

/// `FPRecpX` at N = 16 (`FRECPX`): the sign, the exponent field inverted
/// (or the largest normal exponent for a zero or subnormal), and a zero
/// fraction — an exact power of two near the reciprocal, for scaling.
fn recpx(x: u64, env: Env) -> (u64, Flags) {
    let (v, _) = flush(H, x, env);
    if is_nan(H, v) {
        return process_nan(H, v, env);
    }
    let sign = x & 0x8000;
    let exp = (x >> 10) & 0x1f;
    let out = if exp == 0 { 0x1e } else { !exp & 0x1f };
    (sign | (out << 10), Flags::NONE)
}

/// `FPMulAddH` (DDI 0487 shared pseudocode): `addend + op1·op2` with a
/// single-precision addend and result and half-precision factors, fused.
///
/// The operands are unpacked each under its own format — the addend under
/// `FZ` (reporting `IDC`), the halves under `FZ16` (silently) — and the NaN
/// order is `FPProcessNaNs3H`'s: a signaling NaN in the addend, then either
/// factor, then a quiet one in the same order, a half one converted to
/// single by `FPConvertNaN`. A quiet-NaN addend with `0 × ∞` gives the
/// default NaN and Invalid Operation, as `FPMulAdd`'s does. Otherwise the
/// factors are widened to single — exact: every half, subnormals included,
/// is a normal single — and the multiply-add is binary32's, which rounds once
/// under `FPCR`.
fn mul_add_h(addend: u64, x: u64, y: u64, fpcr: u64) -> (u64, Flags) {
    let env_s = fp::env(fpcr, Prec::Single);
    let env_h = fp::env(fpcr, H);
    let (a, ia) = flush(Prec::Single, addend, env_s);
    let (x, _) = flush(H, x, env_h);
    let (y, _) = flush(H, y, env_h);
    let snan = |p: Prec, v: u64| fp::classify(p, v) == Category::SignalingNan;
    let any_snan = snan(Prec::Single, a) || snan(H, x) || snan(H, y);
    // `FPConvertNaN{32, 16}` of a processed half NaN: its sign, the quiet
    // single exponent and top fraction bit, and its low nine fraction bits.
    let widen_nan = |h: u64| {
        let (q, _) = process_nan(H, h, env_s);
        ((q & 0x8000) << 16) | 0x7fc0_0000 | ((q & 0x1ff) << 13)
    };
    let nan = if snan(Prec::Single, a) {
        Some(process_nan(Prec::Single, a, env_s).0)
    } else if snan(H, x) {
        Some(widen_nan(x))
    } else if snan(H, y) {
        Some(widen_nan(y))
    } else if is_nan(Prec::Single, a) {
        Some(process_nan(Prec::Single, a, env_s).0)
    } else if is_nan(H, x) {
        Some(widen_nan(x))
    } else if is_nan(H, y) {
        Some(widen_nan(y))
    } else {
        None
    };
    let invalid = if any_snan {
        Flags::INVALID
    } else {
        Flags::NONE
    };
    let zero_inf = (is_inf(H, x) && is_zero(H, y)) || (is_zero(H, x) && is_inf(H, y));
    if fp::classify(Prec::Single, a) == Category::QuietNan && zero_inf {
        return (default_nan(Prec::Single, env_s), Flags::INVALID | ia);
    }
    if let Some(r) = nan {
        // With `DN`, `FPProcessNaN` already gave the default NaN — of half
        // precision for a factor, which widens to the single default NaN.
        return (r, invalid | ia);
    }
    let widen = |h: u64| rsemu_float::convert::<B16, B32>(h, Env::ARM).0;
    let (r, f) = fp::mul_add(Prec::Single, a, widen(x), widen(y), env_s);
    (r, f | ia)
}

/// The environment of the BFloat16 dot product's arithmetic (`BFMulH`,
/// `FPAdd_BF16`, `BFRound`): `FPCR` is not consulted at all. Every
/// subnormal input is a zero (`BFUnpack`'s "Fixed Flush to Zero"), every
/// tiny result is a zero (`BFRound`), every NaN gives the default NaN, and
/// the rounding is to odd — which is truncation, with the last bit set when
/// anything was dropped, so it is computed as round-toward-zero and fixed up
/// in [`bf_round_odd`]. No exception is ever recorded.
const BF_ENV: Env = Env {
    round: Round::TowardZero,
    subnormal_inputs: rsemu_float::InputSubnormal::Flushed,
    flush_outputs: true,
    ..Env::ARM_DEFAULT_NAN
};

/// `BFRound`'s round-to-odd from a round-toward-zero result and its flags.
///
/// Truncation, then the last bit forced to one if the value was inexact: an
/// even truncation becomes the odd number above it, an odd one stays. An
/// overflow is an infinity — `BFRound` checks the exponent before it rounds,
/// so a value of 2^128 or more is infinite whatever the direction — where
/// toward zero would give the largest finite value. A flushed result is a
/// zero and stays one.
fn bf_round_odd(r: u64, flags: Flags) -> u64 {
    if flags.contains(Flags::OVERFLOW) {
        return (r & 0x8000_0000) | 0x7f80_0000;
    }
    if flags.contains(Flags::INEXACT) && r & 0x7fff_ffff != 0 {
        return r | 1;
    }
    r
}

/// `BFDotAdd` without `FEAT_EBF16` (DDI 0487 shared pseudocode): `addend +
/// a1·b1 + a2·b2` as `FPAdd_BF16(addend, FPAdd_BF16(BFMulH(a1, b1),
/// BFMulH(a2, b2)))`, each step rounded to odd in single precision.
fn bf_dot_add(addend: u64, a1: u64, a2: u64, b1: u64, b2: u64) -> u64 {
    let mul = |x: u64, y: u64| {
        let (r, f) = rsemu_float::mul::<B32>(x << 16, y << 16, BF_ENV);
        bf_round_odd(r, f)
    };
    let add = |x: u64, y: u64| {
        let (r, f) = rsemu_float::add::<B32>(x, y, BF_ENV);
        bf_round_odd(r, f)
    };
    let prod = add(mul(a1, b1), mul(a2, b2));
    add(addend, prod)
}

/// `FPConvertBF` (DDI 0487 shared pseudocode): a single to BFloat16 under
/// `FPCR` — `FPUnpack` with `FZ`, the NaN quietened (or the default one
/// under `DN`) keeping its top payload bits, and `FPRoundBF`, which is
/// `FPRoundBase` at seven fraction bits with single precision's exponent
/// range, so overflow, underflow, inexact and `FZ`'s flush all apply.
fn bf16_convert(value: u64, fpcr: u64) -> (u64, Flags) {
    rsemu_float::convert::<B32, Bf16>(value, fp::env(fpcr, Prec::Single))
}

/// `FixedToFP` and `FPToFixed` on a half, for the fixed-point conversions
/// the base interpreter reaches with `ftype == 0b11` or halfword lanes:
/// `float`'s fixed-point conversions, which scale on the exponent and round
/// once.
pub(super) fn fixed(
    to_float: bool,
    signed: bool,
    value: u64,
    int_bits: u32,
    fbits: u32,
    env: Env,
) -> (u64, Flags) {
    if to_float {
        if signed {
            rsemu_float::from_signed_fixed::<B16>(value as i64, int_bits, fbits, env)
        } else {
            rsemu_float::from_unsigned_fixed::<B16>(value, int_bits, fbits, env)
        }
    } else {
        let env = env.round(Round::TowardZero);
        if signed {
            let (v, f) = rsemu_float::to_signed_fixed::<B16>(value, int_bits, fbits, env);
            (v as u64, f)
        } else {
            rsemu_float::to_unsigned_fixed::<B16>(value, int_bits, fbits, env)
        }
    }
}
