//! A32 and Thumb-1 integer blocks. The two decoders here are the interpreter's
//! (`isa::decode_for` and `thumb::decode_for`). A Thumb instruction is reduced
//! to an equivalent operation on the same registers and flags, with a 4-byte
//! PC bias instead of 8. See ARM DDI 0100I A3–A7, and exec.rs for cycle costs.
//!
//! R0–R14 occupy slots 0–14. Slot 15 names the next PC at a block exit.
//! NZCV, Q and GE occupy slots 16–21. Instruction boundaries carry
//! the live register changes so even a one-tick budget can leave mid-block.

use super::Arch;
use super::isa::{self, Cond, DpOp, ExtendSize, Insn, Operand, RevOp, Shift, ShiftType};
use super::thumb::{self, AluOp, HiOp, ImmOp, SmallOperand, Thumb};
use crate::lift32::{IntegerIr, RegShift};
use alloc::vec::Vec;
use rsemu_ir::{
    Block, BlockBuilder, Cond as IrCond, Const, InsnStart, Opcode, RegSlot, Temp, Type,
};

#[path = "lift_media.rs"]
mod packed;
pub(super) use packed::helper;

pub(super) const MAX: usize = 32;
pub(super) const PC: RegSlot = RegSlot(15);
const FLAG_SLOTS: [RegSlot; 6] = [
    RegSlot(16),
    RegSlot(17),
    RegSlot(18),
    RegSlot(19),
    RegSlot(20),
    RegSlot(21),
];
const Q: usize = 4;
const GE: usize = 5;
fn flag_type(i: usize) -> Type {
    if i == GE { Type::I32 } else { Type::I1 }
}

fn reg_slot(n: u8) -> RegSlot {
    RegSlot(u16::from(n))
}

fn reg(rm: u8) -> Operand {
    Operand::Reg {
        rm,
        shift: Shift::Imm {
            ty: ShiftType::Lsl,
            amount: 0,
        },
    }
}

fn imm(value: u32) -> Operand {
    Operand::Const { value, carry: None }
}

fn thumb_op(insn: Thumb, pc: u32) -> Option<(Cond, Insn)> {
    use DpOp::*;
    let dp = |op, s, rd, rn, operand| Insn::DataProc {
        op,
        s,
        rd,
        rn,
        operand,
    };
    let op = match insn {
        Thumb::ShiftImm { ty, rd, rm, imm } => dp(
            Mov,
            true,
            rd,
            0,
            Operand::Reg {
                rm,
                shift: Shift::Imm { ty, amount: imm },
            },
        ),
        Thumb::AddSub {
            sub,
            rd,
            rn,
            operand,
        } => {
            let b = match operand {
                SmallOperand::Reg(r) => reg(r),
                SmallOperand::Imm(k) => imm(u32::from(k)),
            };
            dp(if sub { Sub } else { Add }, true, rd, rn, b)
        }
        Thumb::AluImm { op, rd, imm: k } => {
            let op = match op {
                ImmOp::Mov => Mov,
                ImmOp::Cmp => Cmp,
                ImmOp::Add => Add,
                ImmOp::Sub => Sub,
            };
            dp(op, true, rd, rd, imm(u32::from(k)))
        }
        Thumb::Alu {
            op: AluOp::Neg,
            rd,
            rm,
        } => dp(Rsb, true, rd, rm, imm(0)),
        Thumb::Alu { op, rd, rm } => {
            let op = match op {
                AluOp::And => And,
                AluOp::Eor => Eor,
                AluOp::Adc => Adc,
                AluOp::Sbc => Sbc,
                AluOp::Tst => Tst,
                AluOp::Cmp => Cmp,
                AluOp::Cmn => Cmn,
                AluOp::Orr => Orr,
                AluOp::Bic => Bic,
                AluOp::Mvn => Mvn,
                AluOp::Lsl | AluOp::Lsr | AluOp::Asr | AluOp::Ror => {
                    let ty = match op {
                        AluOp::Lsl => ShiftType::Lsl,
                        AluOp::Lsr => ShiftType::Lsr,
                        AluOp::Asr => ShiftType::Asr,
                        _ => ShiftType::Ror,
                    };
                    let shifted = Operand::Reg {
                        rm: rd,
                        shift: Shift::Reg { ty, rs: rm },
                    };
                    return Some((Cond::AL, dp(Mov, true, rd, 0, shifted)));
                }
                _ => return None,
            };
            dp(op, true, rd, rd, reg(rm))
        }
        Thumb::HiReg { op, rd, rm } => {
            let op = match op {
                HiOp::Add => Add,
                HiOp::Cmp => Cmp,
                HiOp::Mov => Mov,
            };
            dp(op, op == Cmp, rd, rd, reg(rm))
        }
        Thumb::AddPcSp { sp, rd, imm: k } => {
            let off = u32::from(k) * 4;
            if sp {
                dp(Add, false, rd, 13, imm(off))
            } else {
                dp(
                    Mov,
                    false,
                    rd,
                    0,
                    imm((pc.wrapping_add(4) & !3).wrapping_add(off)),
                )
            }
        }
        Thumb::AdjustStack { sub, imm: k } => dp(
            if sub { Sub } else { Add },
            false,
            13,
            13,
            imm(u32::from(k) * 4),
        ),
        Thumb::BranchCond { cond, offset } => {
            return Some((
                cond,
                Insn::Branch {
                    link: false,
                    offset,
                },
            ));
        }
        Thumb::Branch { offset } => Insn::Branch {
            link: false,
            offset,
        },
        Thumb::Common(insn) => insn,
        _ => return None,
    };
    Some((Cond::AL, op))
}

pub(super) fn lift(
    arch: &Arch,
    start: u32,
    thumb: bool,
    key: u64,
    words: &[u32],
) -> Option<(Block, usize)> {
    let mut l = Lifter {
        b: BlockBuilder::new(u64::from(start), key),
        r: [None; 15],
        flags: [None; 6],
        ticks: 0,
        entry: start,
    };
    let width = if thumb { 2 } else { 4 };
    let mut pc = start;
    let mut count = 0;
    for &word in words {
        let (cond, op) = if thumb {
            let Some(op) = thumb_op(thumb::decode_for(arch, word as u16), pc) else {
                break;
            };
            op
        } else {
            let decoded = isa::decode_for(arch, word);
            (decoded.cond, decoded.insn)
        };
        // PC writes may restore a banked SPSR or change execution state.
        // Register shifts charge a cycle only when their condition passes.
        match op {
            Insn::DataProc {
                rd, op, operand, ..
            } if (!op.writes_result() || rd != 15)
                && (cond == Cond::AL || !operand.is_register_shifted()) => {}
            Insn::Clz { rd, .. }
            | Insn::Reverse { rd, .. }
            | Insn::Pack { rd, .. }
            | Insn::Extend {
                rd,
                size: ExtendSize::Byte | ExtendSize::Half,
                ..
            } if rd != 15 => {}
            Insn::Parallel { rd, .. }
            | Insn::Sel { rd, .. }
            | Insn::Saturate { rd, .. }
            | Insn::Saturate16 { rd, .. }
            | Insn::Usad8 { rd, .. }
            | Insn::Extend {
                rd,
                size: ExtendSize::Byte16,
                ..
            } if rd != 15 => {}
            Insn::DualMul { rd, .. } | Insn::MulHigh { rd, .. } if rd != 15 && cond == Cond::AL => {
            }
            Insn::DualMulLong { rdhi, rdlo, .. } | Insn::Umaal { rdhi, rdlo, .. }
                if rdhi != 15 && rdlo != 15 && cond == Cond::AL => {}
            Insn::Branch { .. } => {}
            _ => break,
        }
        let next = pc.wrapping_add(width);
        let visible = pc.wrapping_add(width * 2);
        l.boundary(pc, next, None);
        count += 1;
        l.charge(1);
        let pass = l.cond_holds(cond.0);
        if let Insn::Branch { link, offset } = op {
            // The failed condition falls through after just the fetch.
            // Emit it first so boundary tick counts stay monotone.
            if let Some(test) = pass {
                let taken =
                    l.b.emit_raw(Opcode::BRCOND, Type::I1, None, None, &[test], None, None, 0);
                l.exit(next);
                l.b.patch_aux(taken, l.b.next_index() as u32);
            }
            if link {
                l.r[14] = Some(l.k32(next));
            }
            l.charge(2);
            l.exit(visible.wrapping_add_signed(offset));
            return Some((l.finish(), count));
        }
        let before = (l.r, l.flags);
        l.instruction(op, visible);
        if let Some(pass) = pass {
            l.predicate(pass, before);
        }
        pc = next;
    }
    if count == 0 {
        return None;
    }
    l.exit(pc);
    Some((l.finish(), count))
}

struct Lifter {
    b: BlockBuilder,
    r: [Option<Temp>; 15],
    flags: [Option<Temp>; 6],
    ticks: u64,
    entry: u32,
}

impl From<ShiftType> for RegShift {
    fn from(ty: ShiftType) -> Self {
        match ty {
            ShiftType::Lsl => Self::Lsl,
            ShiftType::Lsr => Self::Lsr,
            ShiftType::Asr => Self::Asr,
            ShiftType::Ror => Self::Ror,
        }
    }
}

impl IntegerIr for Lifter {
    fn ir(&mut self) -> &mut BlockBuilder {
        &mut self.b
    }
    fn flag(&mut self, i: usize) -> Temp {
        self.flags[i].unwrap_or_else(|| self.b.get_slot(flag_type(i), FLAG_SLOTS[i]))
    }
}

impl Lifter {
    fn finish(self) -> Block {
        let b = rsemu_ir::hoist_slot_reads(&self.b.finish());
        debug_assert!(
            rsemu_ir::verify(&b).is_ok(),
            "invalid A-profile IR at {:#x}: {:?}",
            self.entry,
            rsemu_ir::verify(&b)
        );
        b
    }

    fn charge(&mut self, ticks: u64) {
        self.b.charge(ticks);
        self.ticks += ticks;
    }

    fn boundary(&mut self, pc: u32, next: u32, target: Option<Temp>) {
        let mut live = Vec::new();
        for (i, t) in self.r.iter().enumerate() {
            if let Some(t) = t {
                live.push((reg_slot(i as u8), *t));
            }
        }
        if let Some(t) = target {
            live.push((PC, t));
        }
        for (slot, t) in FLAG_SLOTS.into_iter().zip(self.flags) {
            if let Some(t) = t {
                live.push((slot, t));
            }
        }
        self.b.insn_start(InsnStart {
            pc: pc.into(),
            next_pc: next.into(),
            ticks: self.ticks,
            live,
        });
    }

    fn exit(&mut self, pc: u32) {
        let target = self.k32(pc);
        self.boundary(pc, pc, Some(target));
        if pc == self.entry {
            self.b.emit_raw(
                Opcode::GOTO_TB,
                Type::I64,
                None,
                None,
                &[],
                Some(Const::Int(pc.into())),
                None,
                0,
            );
        } else {
            self.b.exit_tb();
        }
    }

    fn predicate(&mut self, pass: Temp, (regs, flags): ([Option<Temp>; 15], [Option<Temp>; 6])) {
        for (n, prior) in regs.into_iter().enumerate() {
            if let Some(now) = self.r[n]
                && Some(now) != prior
            {
                let old = prior.unwrap_or_else(|| self.b.get_slot(Type::I32, reg_slot(n as u8)));
                self.r[n] = Some(self.select(Type::I32, pass, now, old));
            }
        }
        for (i, prior) in flags.into_iter().enumerate() {
            if let Some(now) = self.flags[i]
                && Some(now) != prior
            {
                let old = prior.unwrap_or_else(|| self.b.get_slot(flag_type(i), FLAG_SLOTS[i]));
                self.flags[i] = Some(self.select(flag_type(i), pass, now, old));
            }
        }
    }

    fn reg(&mut self, n: u8, visible: u32) -> Temp {
        if n == 15 {
            return self.k32(visible);
        }
        self.r[n as usize].unwrap_or_else(|| self.b.get_slot(Type::I32, reg_slot(n)))
    }

    fn instruction(&mut self, insn: Insn, visible: u32) {
        let (rd, result) = match insn {
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => {
                let extra = if operand.is_register_shifted() {
                    self.charge(1);
                    4
                } else {
                    0
                };
                let pc = visible.wrapping_add(extra);
                let a = if op.reads_rn() {
                    self.reg(rn, pc)
                } else {
                    self.k32(0)
                };
                let set = s || !op.writes_result();
                let (b, carry) = self.operand(operand, pc, set && op.is_logical());
                let result = self.alu(op, a, b, set, carry);
                if !op.writes_result() {
                    return;
                }
                (rd, result)
            }
            Insn::Clz { rd, rm } => {
                let v = self.reg(rm, visible);
                (rd, self.b.unary(Opcode::CLZ, Type::I32, v))
            }
            Insn::Reverse { op, rd, rm } => {
                let v = self.reg(rm, visible);
                let result = match op {
                    RevOp::Rev => self.rev(v),
                    RevOp::Rev16 => self.rev16(v),
                    RevOp::Revsh => {
                        let reversed = self.rev16(v);
                        self.sign_extend(reversed, 16)
                    }
                    RevOp::Rbit => self.rbit(v),
                };
                (rd, result)
            }
            Insn::Extend {
                size: ExtendSize::Byte16,
                ..
            } => return self.packed(insn, visible),
            Insn::Extend {
                size,
                signed,
                rd,
                rn,
                rm,
                rotate,
            } => {
                let v = self.reg(rm, visible);
                let amount = self.k32(8 * u32::from(rotate));
                let v = self.bin(Opcode::ROTR, v, amount);
                let bits = if size == ExtendSize::Byte { 8 } else { 16 };
                let ext = if signed {
                    self.sign_extend(v, bits)
                } else {
                    self.and_k(v, (1 << bits) - 1)
                };
                let result = if let Some(rn) = rn {
                    let base = self.reg(rn, visible);
                    self.bin(Opcode::ADD, base, ext)
                } else {
                    ext
                };
                (rd, result)
            }
            Insn::Pack {
                tb,
                rd,
                rn,
                rm,
                amount,
            } => {
                let lhs = self.reg(rn, visible);
                let rhs = self.reg(rm, visible);
                let amount = u32::from(amount);
                let (left, right) = if tb {
                    let shifted = self.sar_k(rhs, if amount == 0 { 31 } else { amount });
                    (self.and_k(lhs, 0xffff0000), self.and_k(shifted, 0xffff))
                } else {
                    let shifted = self.shl_k(rhs, amount);
                    (self.and_k(lhs, 0xffff), self.and_k(shifted, 0xffff0000))
                };
                (rd, self.bin(Opcode::OR, left, right))
            }
            _ => return self.packed(insn, visible),
        };
        self.r[rd as usize] = Some(result);
    }

    fn sign_extend(&mut self, v: Temp, bits: u32) -> Temp {
        let high = self.shl_k(v, 32 - bits);
        self.sar_k(high, 32 - bits)
    }
    fn operand(&mut self, operand: Operand, pc: u32, carry: bool) -> (Temp, Option<Temp>) {
        match operand {
            Operand::Imm { imm8, rotate } => {
                let v = u32::from(imm8).rotate_right(u32::from(rotate) * 2);
                (
                    self.k32(v),
                    (carry && rotate != 0).then(|| self.bit(v >> 31 != 0)),
                )
            }
            Operand::Const { value, carry: c } => (self.k32(value), c.map(|v| self.bit(v))),
            Operand::Reg { rm, shift } => {
                let v = self.reg(rm, pc);
                match shift {
                    Shift::Reg { ty, rs } => {
                        // Rs is read in the first cycle, Rm in the second.
                        let amount = self.reg(rs, pc.wrapping_sub(4));
                        let amount = self.and_k(amount, 0xff);
                        let (result, c) = self.shift_reg(ty.into(), v, amount);
                        (result, carry.then_some(c))
                    }
                    Shift::Imm { ty, amount } => {
                        let n = u32::from(amount);
                        let (result, bit) = match (ty, n) {
                            (ShiftType::Lsl, 0) => return (v, None),
                            (ShiftType::Lsl, n) => (self.shl_k(v, n), 32 - n),
                            (ShiftType::Lsr, 0) => (self.k32(0), 31),
                            (ShiftType::Lsr, n) => (self.shr_k(v, n), n - 1),
                            (ShiftType::Asr, 0) => (self.sar_k(v, 31), 31),
                            (ShiftType::Asr, n) => (self.sar_k(v, n), n - 1),
                            (ShiftType::Ror, 0) => {
                                let c = self.flag(2);
                                let high = self.b.unary(Opcode::EXT_Z, Type::I32, c);
                                let high = self.shl_k(high, 31);
                                let low = self.shr_k(v, 1);
                                (self.bin(Opcode::OR, high, low), 0)
                            }
                            (ShiftType::Ror, n) => {
                                let amount = self.k32(n);
                                (self.bin(Opcode::ROTR, v, amount), n - 1)
                            }
                        };
                        (result, carry.then(|| self.bit_of(v, bit)))
                    }
                }
            }
        }
    }

    fn alu(&mut self, op: DpOp, a: Temp, b: Temp, set: bool, carry: Option<Temp>) -> Temp {
        use DpOp::*;
        let result = match op {
            And | Tst => self.bin(Opcode::AND, a, b),
            Eor | Teq => self.bin(Opcode::XOR, a, b),
            Orr => self.bin(Opcode::OR, a, b),
            Mov => b,
            Mvn => self.not(b),
            Bic | Orn => {
                let inverse = self.not(b);
                self.bin(if op == Bic { Opcode::AND } else { Opcode::OR }, a, inverse)
            }
            _ => {
                let (a, b) = if matches!(op, Rsb | Rsc) {
                    (b, a)
                } else {
                    (a, b)
                };
                let (r, c, v) = match op {
                    Add | Cmn => self.add_with_carry(a, b, None),
                    Sub | Cmp | Rsb => self.sub(a, b),
                    _ => {
                        let rhs = if op == Adc { b } else { self.not(b) };
                        let cin = self.flag(2);
                        self.add_with_carry(a, rhs, Some(cin))
                    }
                };
                if set {
                    self.flags[2] = Some(c);
                    self.flags[3] = Some(v);
                }
                r
            }
        };
        if set {
            let zero = self.k32(0);
            self.flags[0] = Some(self.b.setcond(IrCond::LtS, Type::I32, result, zero));
            self.flags[1] = Some(self.b.setcond(IrCond::Eq, Type::I32, result, zero));
            if op.is_logical() && carry.is_some() {
                self.flags[2] = carry;
            }
        }
        result
    }
}
