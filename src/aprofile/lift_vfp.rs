//! VFP in blocks: the transfers, the moves, and the arithmetic through pure
//! IR helpers that are the interpreter's own functions (`vfp.rs`, which is
//! `rsemu-float` under ARM's rules). See DDI 0406C A7.5 and A8.8, and
//! `exec/vfp.rs` for what the interpreter does with each.
//!
//! # State
//!
//! `D0`–`D31` occupy slots 24–55 as sixty-four bits each, and a single is
//! half of one (`S[2n]` the low word of `D[n]`). Slot 56 is `FPSCR`
//! (`lift::D0`, `lift::FPSCR`). A
//! helper is handed the operands and `FPSCR` and answers the result and the
//! `FPSCR` that follows: the rounding mode, default-NaN and flush-to-zero go
//! in, the cumulative exception bits come out, and the comparison's flags
//! with them. Nothing else of the unit is read or written by a block.
//!
//! # When
//!
//! Only in a run that began with the unit **on for both coprocessors at the
//! run's privilege and `FPSCR.Len` and `Stride` zero** (`engine.rs` samples
//! it and lifts for it): the checks every one of these instructions makes
//! first (`Exec::vfp_permitted`, steps 1, 3 and 5) then pass for every
//! instruction of the run, since nothing a block does changes `CPACR`,
//! `FPEXC`, the privilege or those fields of `FPSCR`. The checks that are
//! the part's — a VFPv3 instruction on VFPv2, a register past `D15` on a
//! D16 unit — are made here, and what fails one is the interpreter's.
//!
//! # What
//!
//! `VLDR`/`VSTR` and `VLDM`/`VSTM`/`VPUSH`/`VPOP`, as the word accesses the
//! interpreter makes of them, in its order, with its cycles; `VMOV` between
//! registers, of an immediate, and to and from core registers; `VABS`,
//! `VNEG`; `VADD`, `VSUB`, `VMUL`, `VNMUL`, `VDIV`, the four multiply
//! accumulates, `VSQRT`; `VCMP`/`VCMPE`; the conversions between the
//! precisions and to and from integers; and `VMRS` of `FPSCR`, to a register
//! or to the flags.
//!
//! Left to the interpreter: `VMSR` and the other system registers (they
//! change what a run was lifted for, or are privileged), the fixed-point
//! and half-precision conversions, the word-of-a-double moves, the Armv8
//! additions, and Advanced SIMD apart from whole-register VLD1/VST1.

use super::{D0, FPSCR, Lifter, Opcode, RegSlot, Temp, Type, Width};
use crate::aprofile::Arch;
use crate::aprofile::vfp::{self, fpscr, sysreg};
use crate::aprofile::vfpisa::{self, DataOp, UnaryOp, VfpInsn};
use crate::lift32::IntegerIr;
use rsemu_float::Round;
use rsemu_ir::Const;

/// `Dn`'s slot.
const fn d_slot(n: usize) -> RegSlot {
    RegSlot(D0 + n as u16)
}

// The high bits name the operation, the low byte holds its static
// arguments. Above every packed-arithmetic id (`lift_media.rs`).
const DATA: u32 = 0x1000;
const SQRT: u32 = 0x1100;
const CMP: u32 = 0x1200;
const PREC: u32 = 0x1300;
const TO_INT: u32 = 0x1400;
const FROM_INT: u32 = 0x1500;

const OPS: [DataOp; 9] = [
    DataOp::Mla,
    DataOp::Mls,
    DataOp::Nmla,
    DataOp::Nmls,
    DataOp::Mul,
    DataOp::Nmul,
    DataOp::Add,
    DataOp::Sub,
    DataOp::Div,
];

/// The VFP instruction `raw` is, if it is one a block holds on this part.
pub(super) fn decode(arch: &Arch, raw: u32) -> Option<VfpInsn> {
    let unit = arch.ext.vfp?;
    let insn = vfpisa::decode(raw)?;
    // Steps 4 of `Exec::vfp_permitted`.
    if (unit.version < 3 && insn.needs_v3())
        || (!unit.d32 && insn.max_double().is_some_and(|d| d >= 16))
    {
        return None;
    }
    let held = match insn {
        VfpInsn::Data { .. }
        | VfpInsn::Unary { .. }
        | VfpInsn::MovImm { .. }
        | VfpInsn::Cmp { .. }
        | VfpInsn::CvtPrec { .. }
        | VfpInsn::CvtToInt { .. }
        | VfpInsn::CvtFromInt { .. }
        | VfpInsn::Mem { .. } => true,
        VfpInsn::MovCore { rt, .. } => rt != 15,
        // The interpreter's refusals, and the pair of singles.
        VfpInsn::MovCore2 {
            to_fp, dp, rt, rt2, ..
        } => dp && rt != 15 && rt2 != 15 && (to_fp || rt != rt2),
        // `VMRS` of `FPSCR`: to a register, or — fifteen — to the flags.
        VfpInsn::Sys { to_core, reg, .. } => to_core && reg == sysreg::FPSCR,
        // Not on the PC with writeback, which is refused; nor on it at
        // all, where the base is not a register a block reads.
        VfpInsn::Multi { rn, .. } => rn != 15,
        _ => false,
    };
    held.then_some(insn)
}

impl Lifter {
    fn k64(&mut self, value: u64) -> Temp {
        self.b.imm(Type::I64, Const::Int(u128::from(value)))
    }

    fn fpscr(&mut self) -> Temp {
        self.fpscr
            .unwrap_or_else(|| self.b.get_slot(Type::I32, FPSCR))
    }

    fn double(&mut self, n: u8) -> Temp {
        self.d[n as usize].unwrap_or_else(|| self.b.get_slot(Type::I64, d_slot(n as usize)))
    }

    /// `Sn`: a half of `D[n / 2]`.
    fn single(&mut self, n: u8) -> Temp {
        let whole = self.double(n >> 1);
        let half = if n & 1 == 0 {
            whole
        } else {
            let by = self.k64(32);
            self.b.binary(Opcode::SHR, Type::I64, whole, by)
        };
        self.b.unary(Opcode::TRUNC, Type::I32, half)
    }

    fn set_single(&mut self, n: u8, value: Temp) {
        let whole = self.double(n >> 1);
        let wide = self.b.unary(Opcode::EXT_Z, Type::I64, value);
        let (keep, put) = if n & 1 == 0 {
            (0xffff_ffff_0000_0000, wide)
        } else {
            let by = self.k64(32);
            (
                0x0000_0000_ffff_ffff,
                self.b.binary(Opcode::SHL, Type::I64, wide, by),
            )
        };
        let keep = self.k64(keep);
        let kept = self.b.binary(Opcode::AND, Type::I64, whole, keep);
        self.d[(n >> 1) as usize] = Some(self.b.binary(Opcode::OR, Type::I64, kept, put));
    }

    /// A register at a precision, as the helpers take it.
    fn fp(&mut self, dp: bool, n: u8) -> Temp {
        if dp { self.double(n) } else { self.single(n) }
    }

    fn set_fp(&mut self, dp: bool, n: u8, value: Temp) {
        if dp {
            self.d[n as usize] = Some(value);
        } else {
            self.set_single(n, value);
        }
    }

    const fn fp_type(dp: bool) -> Type {
        if dp { Type::I64 } else { Type::I32 }
    }

    /// Two words, low first, as a double.
    fn join(&mut self, low: Temp, high: Temp) -> Temp {
        let low = self.b.unary(Opcode::EXT_Z, Type::I64, low);
        let high = self.b.unary(Opcode::EXT_Z, Type::I64, high);
        let by = self.k64(32);
        let high = self.b.binary(Opcode::SHL, Type::I64, high, by);
        self.b.binary(Opcode::OR, Type::I64, high, low)
    }

    /// A double as two words, low first.
    fn split(&mut self, value: Temp) -> (Temp, Temp) {
        let by = self.k64(32);
        let high = self.b.binary(Opcode::SHR, Type::I64, value, by);
        (
            self.b.unary(Opcode::TRUNC, Type::I32, value),
            self.b.unary(Opcode::TRUNC, Type::I32, high),
        )
    }

    /// A helper that answers a value of `ty` and the `FPSCR` that follows.
    fn fp_call(&mut self, ty: Type, id: u32, operands: &[Temp]) -> Temp {
        let mut args = [operands[0]; 4];
        args[..operands.len()].copy_from_slice(operands);
        args[operands.len()] = self.fpscr();
        let (value, after) = self
            .b
            .call_pure(ty, Some(Type::I32), id, &args[..=operands.len()]);
        self.fpscr = after;
        value
    }

    /// One VFP instruction ([`decode`]'s). `visible` is what `R15` reads as.
    #[allow(clippy::too_many_lines)] // One arm per form, as the interpreter has them.
    pub(super) fn float(&mut self, insn: VfpInsn, visible: u32) {
        match insn {
            VfpInsn::Data { op, dp, d, n, m } => {
                let (a, b) = (self.fp(dp, n), self.fp(dp, m));
                let index = OPS.iter().position(|o| *o == op).expect("known operation");
                let id = DATA | ((index as u32) << 1) | u32::from(dp);
                let value = if index < 4 {
                    let acc = self.fp(dp, d);
                    self.fp_call(Self::fp_type(dp), id, &[a, b, acc])
                } else {
                    self.fp_call(Self::fp_type(dp), id, &[a, b])
                };
                self.set_fp(dp, d, value);
            }
            VfpInsn::Unary { op, dp, d, m } => {
                let a = self.fp(dp, m);
                let ty = Self::fp_type(dp);
                let sign = if dp {
                    self.k64(1 << 63)
                } else {
                    self.k32(1 << 31)
                };
                let value = match op {
                    UnaryOp::Mov => a,
                    UnaryOp::Abs => self.b.binary(Opcode::ANDC, ty, a, sign),
                    UnaryOp::Neg => self.b.binary(Opcode::XOR, ty, a, sign),
                    UnaryOp::Sqrt => self.fp_call(ty, SQRT | u32::from(dp), &[a]),
                };
                self.set_fp(dp, d, value);
            }
            VfpInsn::MovImm { dp, d, imm8 } => {
                let bits = vfp::expand_imm(imm8, dp);
                let value = if dp {
                    self.k64(bits)
                } else {
                    self.k32(bits as u32)
                };
                self.set_fp(dp, d, value);
            }
            VfpInsn::Cmp {
                dp,
                d,
                m,
                with_zero,
                signal_all,
            } => {
                let a = self.fp(dp, d);
                let b = match (with_zero, dp) {
                    (false, _) => self.fp(dp, m),
                    (true, true) => self.k64(0),
                    (true, false) => self.k32(0),
                };
                let id = CMP | (u32::from(signal_all) << 1) | u32::from(dp);
                let status = self.fpscr();
                let (after, _) = self.b.call_pure(Type::I32, None, id, &[a, b, status]);
                self.fpscr = Some(after);
            }
            VfpInsn::CvtPrec { to_double, d, m } => {
                let a = self.fp(!to_double, m);
                let value =
                    self.fp_call(Self::fp_type(to_double), PREC | u32::from(to_double), &[a]);
                self.set_fp(to_double, d, value);
            }
            VfpInsn::CvtToInt {
                dp,
                d,
                m,
                signed,
                round_zero,
            } => {
                let a = self.fp(dp, m);
                let id = TO_INT
                    | (u32::from(round_zero) << 2)
                    | (u32::from(signed) << 1)
                    | u32::from(dp);
                let value = self.fp_call(Type::I32, id, &[a]);
                self.set_single(d, value);
            }
            VfpInsn::CvtFromInt { dp, d, m, signed } => {
                let a = self.single(m);
                let id = FROM_INT | (u32::from(signed) << 1) | u32::from(dp);
                let value = self.fp_call(Self::fp_type(dp), id, &[a]);
                self.set_fp(dp, d, value);
            }
            VfpInsn::MovCore { to_fp, rt, n } => {
                if to_fp {
                    let value = self.reg(rt, visible);
                    self.set_single(n, value);
                } else {
                    self.r[rt as usize] = Some(self.single(n));
                }
            }
            VfpInsn::MovCore2 {
                to_fp, rt, rt2, m, ..
            } => {
                if to_fp {
                    let (low, high) = (self.reg(rt, visible), self.reg(rt2, visible));
                    self.d[m as usize] = Some(self.join(low, high));
                } else {
                    let whole = self.double(m);
                    let (low, high) = self.split(whole);
                    self.r[rt as usize] = Some(low);
                    self.r[rt2 as usize] = Some(high);
                }
            }
            VfpInsn::Sys { rt, .. } => {
                let status = self.fpscr();
                if rt == 15 {
                    // `APSR_nzcv`: the top four bits, and no others.
                    for (i, bit) in [31, 30, 29, 28].into_iter().enumerate() {
                        self.flags[i] = Some(self.bit_of(status, bit));
                    }
                } else {
                    self.r[rt as usize] = Some(status);
                }
            }
            VfpInsn::Mem {
                load,
                dp,
                d,
                rn,
                imm,
                add,
            } => {
                // The literal form reads `Align(PC, 4)`.
                let base = if rn == 15 {
                    self.k32(visible & !3)
                } else {
                    self.reg(rn, visible)
                };
                let offset = self.k32(if add { imm } else { imm.wrapping_neg() });
                let address = self.bin(Opcode::ADD, base, offset);
                self.transfer(load, dp, d, 1, address);
            }
            VfpInsn::Multi {
                load,
                dp,
                d,
                rn,
                count,
                add,
                writeback,
                words,
            } => {
                let base = self.reg(rn, visible);
                let span = u32::from(words) * 4;
                let address = if add {
                    base
                } else {
                    let down = self.k32(span.wrapping_neg());
                    self.bin(Opcode::ADD, base, down)
                };
                self.transfer(load, dp, d, count, address);
                // Only once every access has been made: one that is refused
                // leaves the base as the instruction found it.
                if writeback {
                    let by = self.k32(if add { span } else { span.wrapping_neg() });
                    self.r[rn as usize] = Some(self.bin(Opcode::ADD, base, by));
                }
            }
            _ => unreachable!("checked during block selection"),
        }
    }

    /// A8.8.320 and the matching store. In little-endian plain memory
    /// a D register holds two consecutive words whatever the element
    /// size. The normal word access path refuses devices, watches,
    /// non-resident translations and unaligned addresses. Only the
    /// interpreter can split accesses or deliver a Data Abort.
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    pub(super) fn whole(&mut self, op: crate::aprofile::exec::neon::Whole, visible: u32) {
        let base = self.reg(op.rn, visible);
        let address = if op.alignment > 4 {
            // Fold a stricter :64/:128/:256 requirement into the word
            // alignment guard. Bit zero forces a miss in generated code
            // and refusal in lifted_address *before* translation. The
            // interpreter sees the original Rn and faults on that address.
            let low = self.and_k(base, op.alignment - 1);
            let zero = self.k32(0);
            let ok = self.b.setcond(rsemu_ir::Cond::Eq, Type::I32, low, zero);
            let one = self.k32(1);
            let refused = self.bin(Opcode::OR, base, one);
            self.select(Type::I32, ok, base, refused)
        } else {
            base
        };
        self.transfer(op.load, true, op.d, op.regs, address);
        // transfer already charged two words per register plus one
        // for a load. Charge the remaining element accesses, matching
        // Exec::neon_transfer_d (a 64-bit lane is two word accesses).
        let per = 8u64 >> op.size.min(2);
        if per > 2 {
            self.charge(u64::from(op.regs) * (per - 2));
        }
        if op.rm != 15 {
            let delta = if op.rm == 13 {
                self.k32(u32::from(op.regs) * 8)
            } else {
                self.reg(op.rm, visible)
            };
            self.r[op.rn as usize] = Some(self.bin(Opcode::ADD, base, delta));
        }
    }

    /// `count` registers from `d` up, to or from the words at `address` up:
    /// every word an access of its own, in memory order, a cycle each and
    /// one more for a load — and no register written until every word of a
    /// load has been read (`Exec::vfp_mem`, `Exec::vfp_multi`).
    fn transfer(&mut self, load: bool, dp: bool, d: u8, count: u8, address: Temp) {
        let per = if dp { 2 } else { 1 };
        let mut at = 0u32;
        let mut word = |l: &mut Lifter| {
            let offset = l.k32(at);
            at += 4;
            l.bin(Opcode::ADD, address, offset)
        };
        if load {
            let mut loaded = alloc::vec::Vec::with_capacity(usize::from(count));
            for _ in 0..count {
                let to = word(self);
                let low = self.load(to, Width::U32);
                let value = if dp {
                    let to = word(self);
                    let high = self.load(to, Width::U32);
                    self.join(low, high)
                } else {
                    low
                };
                loaded.push(value);
            }
            self.charge(u64::from(count) * per + 1);
            for (i, value) in loaded.into_iter().enumerate() {
                self.set_fp(dp, d + i as u8, value);
            }
        } else {
            for i in 0..count {
                let value = self.fp(dp, d + i);
                let to = word(self);
                if dp {
                    let (low, high) = self.split(value);
                    self.store(to, low, Width::U32);
                    let to = word(self);
                    self.store(to, high, Width::U32);
                } else {
                    self.store(to, value, Width::U32);
                }
            }
            self.charge(u64::from(count) * per);
        }
    }
}

/// The helpers: each the interpreter's own function, on its operands and
/// `FPSCR`, answering the result and the `FPSCR` that follows — the
/// cumulative bits the operation raised folded in, as `VfpRegs::accumulate`
/// folds them.
pub(in crate::aprofile) fn helper(id: u32, args: &[u128]) -> Option<(u128, u128)> {
    let arg = |i: usize| args.get(i).map(|v| *v as u64);
    let dp = id & 1 != 0;
    // The last operand is `FPSCR`.
    let status = *args.last()? as u32;
    let env = vfp::env(status);
    let (value, flags) = match id & !0xff {
        DATA => {
            let (a, b) = (arg(0)?, arg(1)?);
            let op = *OPS.get(((id >> 1) & 0x7f) as usize)?;
            let acc = || arg(2).filter(|_| args.len() == 4);
            match op {
                DataOp::Mla => vfp::mul_acc(dp, acc()?, a, b, false, false, env),
                DataOp::Mls => vfp::mul_acc(dp, acc()?, a, b, true, false, env),
                DataOp::Nmla => vfp::mul_acc(dp, acc()?, a, b, true, true, env),
                DataOp::Nmls => vfp::mul_acc(dp, acc()?, a, b, false, true, env),
                DataOp::Mul => vfp::mul(dp, a, b, env),
                DataOp::Nmul => {
                    let (v, f) = vfp::mul(dp, a, b, env);
                    (vfp::neg(dp, v), f)
                }
                DataOp::Add => vfp::add(dp, a, b, env),
                DataOp::Sub => vfp::sub(dp, a, b, env),
                DataOp::Div => vfp::div(dp, a, b, env),
            }
        }
        SQRT => vfp::sqrt(dp, arg(0)?, env),
        CMP => {
            let (nzcv, flags) = vfp::compare(dp, arg(0)?, arg(1)?, id & 2 != 0, env);
            let after = ((status & !fpscr::FLAGS) | nzcv) | (flags.to_fpsr() & fpscr::CUMULATIVE);
            return Some((after.into(), 0));
        }
        PREC => vfp::convert_precision(dp, arg(0)?, env),
        TO_INT => {
            let env = if id & 4 != 0 {
                env.round(Round::TowardZero)
            } else {
                env
            };
            let (value, flags) = vfp::to_int(dp, arg(0)?, id & 2 != 0, env);
            (u64::from(value), flags)
        }
        FROM_INT => vfp::from_int(dp, arg(0)? as u32, id & 2 != 0, env),
        _ => return None,
    };
    let after = status | (flags.to_fpsr() & fpscr::CUMULATIVE);
    Some((value.into(), after.into()))
}
