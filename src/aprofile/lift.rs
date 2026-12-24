//! A32, Thumb-1 and Thumb-2 integer blocks. The three decoders here are the
//! interpreter's (`isa::decode_for`, `thumb::decode_for` and
//! `thumb2::decode_for`). A 16-bit Thumb instruction is reduced to an
//! equivalent operation on the same registers and flags, with a 4-byte PC
//! bias instead of 8; a 32-bit one already decodes to the A32 operation. See
//! ARM DDI 0100I A3–A7 and DDI 0406C A6, and exec.rs for cycle costs.
//!
//! R0–R14 occupy slots 0–14. Slot 15 names the next PC at a block exit.
//! NZCV, Q and GE occupy slots 16–21. Instruction boundaries carry
//! the live register changes so even a one-tick budget can leave mid-block.
//!
//! # `IT` blocks
//!
//! Slot 22 is `ITSTATE`. A block is entered only outside an `IT` block
//! (`engine.rs` declines otherwise), so the state at every instruction of it
//! is known when it is lifted: `IT` sets it, each instruction after advances
//! it, and the value is live at every boundary from the `IT` on. A budget
//! that ends between two instructions of an `IT` block, or an interrupt that
//! is taken there, therefore finds in `CPSR` what the interpreter would have
//! left, and the interpreter finishes the block. An instruction of an `IT`
//! block is the same operation under the block's condition, except that the
//! 16-bit encodings which set the flags outside a block do not inside one
//! (DDI 0406C A8.8, `setflags = !InITBlock()`).
//!
//! # Loads and stores
//!
//! An unconditional load or store is lifted as the accesses it makes when
//! every one of them is naturally aligned and reaches plain memory through a
//! translation the TLB already holds, charged what the interpreter charges
//! for exactly that: a cycle an access, and one more for a load. The host
//! refuses any other access before making it (`engine.rs`), which stops the
//! block in front of the instruction for the interpreter to execute — so the
//! rotated and byte-split unaligned accesses, the aborts and the devices
//! never have to be described here. A conditional one is not lifted: a
//! skipped access must not be made, and a block has no way to skip it.

use super::Arch;
use super::isa::{
    self, BitfieldOp, Cond, DpOp, ExtendSize, ExtraOp, Index, Insn, Offset, Operand, RevOp, Shift,
    ShiftType,
};
use super::thumb::{self, AluOp, HiOp, ImmOp, MemRegOp, MemSize, SmallOperand, Thumb};
use super::thumb2;
use crate::lift32::{IntegerIr, RegShift};
use crate::t32::ItState;
use alloc::vec::Vec;
use rsemu_core::value::Width;
use rsemu_ir::{
    Block, BlockBuilder, Cond as IrCond, Const, InsnStart, MemOp, Opcode, RegSlot, Temp, Type,
};

#[path = "lift_media.rs"]
mod packed;
pub(super) use packed::helper;

pub(super) const MAX: usize = 32;
pub(super) const PC: RegSlot = RegSlot(15);
/// `ITSTATE`, as [`ItState`] holds it.
pub(super) const IT: RegSlot = RegSlot(22);
/// How many slots a host of these blocks keeps.
pub(super) const SLOT_COUNT: usize = 23;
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

/// The A32 operation a 16-bit Thumb instruction is. `in_it` is
/// `InITBlock()`: the encodings that set the flags outside a block do not
/// inside one, and the compares always do.
fn thumb_op(insn: Thumb, pc: u32, in_it: bool) -> Option<(Cond, Insn)> {
    use DpOp::*;
    let flags = !in_it;
    let dp = |op, s, rd, rn, operand| Insn::DataProc {
        op,
        s,
        rd,
        rn,
        operand,
    };
    // The 16-bit loads and stores: an offset added to the base, no writeback.
    let plain = Index::Pre { writeback: false };
    let word = |load, byte, rd, rn, offset| Insn::LoadStore {
        load,
        byte,
        up: true,
        index: plain,
        rn,
        rd,
        offset,
    };
    let extra = |op, rd, rn, offset| Insn::LoadStoreExtra {
        op,
        up: true,
        index: plain,
        rn,
        rd,
        offset,
    };
    let op = match insn {
        Thumb::ShiftImm { ty, rd, rm, imm } => dp(
            Mov,
            flags,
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
            dp(if sub { Sub } else { Add }, flags, rd, rn, b)
        }
        Thumb::AluImm { op, rd, imm: k } => {
            let op = match op {
                ImmOp::Mov => Mov,
                ImmOp::Cmp => Cmp,
                ImmOp::Add => Add,
                ImmOp::Sub => Sub,
            };
            dp(op, flags, rd, rd, imm(u32::from(k)))
        }
        Thumb::Alu {
            op: AluOp::Neg,
            rd,
            rm,
        } => dp(Rsb, flags, rd, rm, imm(0)),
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
                    return Some((Cond::AL, dp(Mov, flags, rd, 0, shifted)));
                }
                _ => return None,
            };
            dp(op, flags, rd, rd, reg(rm))
        }
        // `CMP pc, Rm` is UNPREDICTABLE and reads the PC unaligned, where a
        // 32-bit data-processing read of it is `Align(PC, 4)`.
        Thumb::HiReg {
            op: HiOp::Cmp,
            rd: 15,
            ..
        } => return None,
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
        Thumb::LoadLiteral { rd, imm: k } => {
            word(true, false, rd, 15, Offset::Imm(u16::from(k) * 4))
        }
        Thumb::MemStack { load, rd, imm: k } => {
            word(load, false, rd, 13, Offset::Imm(u16::from(k) * 4))
        }
        Thumb::MemImm {
            load,
            size,
            rd,
            rn,
            imm: k,
        } => {
            let k = u16::from(k);
            match size {
                MemSize::Word => word(load, false, rd, rn, Offset::Imm(k * 4)),
                MemSize::Byte => word(load, true, rd, rn, Offset::Imm(k)),
                MemSize::Half => extra(
                    if load { ExtraOp::Ldrh } else { ExtraOp::Strh },
                    rd,
                    rn,
                    Offset::Imm(k * 2),
                ),
            }
        }
        Thumb::MemReg { op, rd, rn, rm } => {
            let index = Offset::Reg {
                rm,
                shift: Shift::Imm {
                    ty: ShiftType::Lsl,
                    amount: 0,
                },
            };
            match op {
                MemRegOp::Str => word(false, false, rd, rn, index),
                MemRegOp::Strb => word(false, true, rd, rn, index),
                MemRegOp::Ldr => word(true, false, rd, rn, index),
                MemRegOp::Ldrb => word(true, true, rd, rn, index),
                MemRegOp::Strh => extra(ExtraOp::Strh, rd, rn, index),
                MemRegOp::Ldrh => extra(ExtraOp::Ldrh, rd, rn, index),
                MemRegOp::Ldrsb => extra(ExtraOp::Ldrsb, rd, rn, index),
                MemRegOp::Ldrsh => extra(ExtraOp::Ldrsh, rd, rn, index),
            }
        }
        // `PUSH` is `STMDB sp!` and `POP` is `LDMIA sp!`; the extra bit is
        // LR for one and the PC for the other.
        Thumb::PushPop { load, extra, list } => {
            let mut full = u16::from(list);
            if extra {
                full |= if load { 0x8000 } else { 0x4000 };
            }
            Insn::BlockTransfer {
                load,
                before: !load,
                up: load,
                user: false,
                writeback: true,
                rn: 13,
                list: full,
            }
        }
        Thumb::BlockTransfer { load, rn, list } => Insn::BlockTransfer {
            load,
            before: false,
            up: true,
            user: false,
            writeback: true,
            rn,
            list: u16::from(list),
        },
        Thumb::Common(insn) => insn,
        _ => return None,
    };
    Some((Cond::AL, op))
}

/// Whether a load or store with this addressing is one to lift: not the
/// unprivileged forms, no writeback into the PC, no offset from it.
fn addressable(index: Index, rn: u8, offset: Offset) -> bool {
    !index.is_unprivileged()
        && !(index.writes_base() && rn == 15)
        && !matches!(offset, Offset::Reg { rm: 15, .. })
}

/// A block from `words` — A32 words, or Thumb halfwords — at `start`.
///
/// Returns the block, the instructions in it and the words they are, which
/// on a part with Thumb-2 is not the same number. `None` when the first
/// instruction is not one this lifts: the interpreter has it.
pub(super) fn lift(
    arch: &Arch,
    start: u32,
    thumb: bool,
    key: u64,
    words: &[u32],
) -> Option<(Block, usize, usize)> {
    let mut l = Lifter {
        b: BlockBuilder::new(u64::from(start), key),
        r: [None; 15],
        flags: [None; 6],
        it: None,
        thumb,
        ticks: 0,
        entry: start,
    };
    let mut pc = start;
    let mut count = 0;
    let mut used = 0;
    // Outside an `IT` block at the entry: see the module's notes.
    let mut it = ItState::NONE;
    while used < words.len() {
        let word = words[used];
        let in_it = it.in_block();
        // What the instruction is, how many bytes of it there are, and the
        // taken target of a `CBZ`/`CBNZ`, which has no A32 counterpart.
        let mut compare_branch = None;
        let (cond, op, len) = if !thumb {
            let decoded = isa::decode_for(arch, word);
            (decoded.cond, decoded.insn, 4)
        } else if arch.ext.thumb2 && thumb2::is_32bit(word as u16) {
            let Some(&second) = words.get(used + 1) else {
                break;
            };
            let decoded = thumb2::decode_for(arch, word as u16, second as u16);
            (decoded.cond, decoded.insn, 4)
        } else {
            match thumb::decode_for(arch, word as u16) {
                // `IT` inside an `IT` block is UNPREDICTABLE.
                Thumb::It { firstcond, mask } if !in_it => {
                    l.boundary(pc, pc.wrapping_add(2), None);
                    l.charge(1);
                    count += 1;
                    used += 1;
                    pc = pc.wrapping_add(2);
                    it = ItState::from_it(firstcond, mask);
                    l.it = Some(it);
                    continue;
                }
                Thumb::CompareBranch {
                    nonzero,
                    rn,
                    offset,
                } => {
                    compare_branch = Some((nonzero, rn));
                    let offset = offset as i32;
                    (
                        Cond::AL,
                        Insn::Branch {
                            link: false,
                            offset,
                        },
                        2,
                    )
                }
                insn => {
                    let Some((cond, op)) = thumb_op(insn, pc, in_it) else {
                        break;
                    };
                    (cond, op, 2)
                }
            }
        };
        // Inside an `IT` block the block's condition is the instruction's.
        // One that brings a condition of its own there is UNPREDICTABLE, and
        // so is `CBZ`.
        let cond = if in_it {
            if cond != Cond::AL || compare_branch.is_some() {
                break;
            }
            // `0b1111` from `ITSTATE` is "always" too (A8.3.1).
            if it.cond() & 0b1110 == 0b1110 {
                Cond::AL
            } else {
                Cond(it.cond())
            }
        } else {
            cond
        };
        let always = cond == Cond::AL;
        // PC writes may restore a banked SPSR or change execution state.
        // Register shifts charge a cycle only when their condition passes.
        match op {
            Insn::DataProc {
                rd, op, operand, ..
            } if (!op.writes_result() || rd != 15)
                && (always || !operand.is_register_shifted()) => {}
            Insn::Clz { rd, .. }
            | Insn::Reverse { rd, .. }
            | Insn::Pack { rd, .. }
            | Insn::MovWide { rd, .. }
            | Insn::Bitfield { rd, .. }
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
            Insn::DualMul { rd, .. } | Insn::MulHigh { rd, .. } if rd != 15 && always => {}
            Insn::DualMulLong { rdhi, rdlo, .. } | Insn::Umaal { rdhi, rdlo, .. }
                if rdhi != 15 && rdlo != 15 && always => {}
            Insn::Branch { .. } => {}
            Insn::LoadStore {
                index,
                rn,
                rd,
                offset,
                ..
            }
            | Insn::LoadStoreExtra {
                index,
                rn,
                rd,
                offset,
                ..
            } if always && rd != 15 && addressable(index, rn, offset) => {
                // `LDRD` and `STRD` take an even register and its
                // successor, and not LR with the PC.
                if let Insn::LoadStoreExtra {
                    op: ExtraOp::Ldrd | ExtraOp::Strd,
                    ..
                } = op
                    && (rd & 1 != 0 || rd == 14)
                {
                    break;
                }
            }
            Insn::LoadStoreDual {
                rt, rt2, rn, index, ..
            } if always && rt != 15 && rt2 != 15 && addressable(index, rn, Offset::Imm(0)) => {}
            // Not the PC, which is a return or a store of an
            // implementation-defined value; not the user bank; not a base
            // that is also transferred while it is written back.
            Insn::BlockTransfer {
                user: false,
                writeback,
                rn,
                list,
                ..
            } if always
                && rn != 15
                && list != 0
                && list & 0x8000 == 0
                && !(writeback && list & (1 << rn) != 0) => {}
            _ => break,
        }
        let next = pc.wrapping_add(len);
        // What `R15` reads as: two instructions on in ARM state, four bytes
        // in Thumb state whatever the instruction's width.
        let visible = pc.wrapping_add(if thumb { 4 } else { 8 });
        l.boundary(pc, next, None);
        count += 1;
        used += if thumb { len as usize / 2 } else { 1 };
        // One cycle a fetch, and a 32-bit Thumb instruction is two.
        l.charge(if thumb { u64::from(len) / 2 } else { 1 });
        // `ITAdvance()`, whether the instruction runs or is skipped. Every
        // boundary after this one is past it.
        if in_it {
            it = it.advance();
            l.it = Some(it);
        }
        let pass = l.cond_holds(cond.0);
        if let Insn::Branch { link, offset } = op {
            let taken = match compare_branch {
                Some((nonzero, rn)) => {
                    let value = l.reg(rn, visible);
                    let zero = l.k32(0);
                    let cond = if nonzero { IrCond::Ne } else { IrCond::Eq };
                    Some(l.b.setcond(cond, Type::I32, value, zero))
                }
                None => pass,
            };
            // The failed condition falls through after just the fetch.
            // Emit it first so boundary tick counts stay monotone.
            if let Some(test) = taken {
                let taken =
                    l.b.emit_raw(Opcode::BRCOND, Type::I1, None, None, &[test], None, None, 0);
                l.exit(next, it);
                l.b.patch_aux(taken, l.b.next_index() as u32);
            }
            if link {
                // `BL` in Thumb state returns to Thumb state.
                l.r[14] = Some(l.k32(if thumb { next | 1 } else { next }));
            }
            l.charge(2);
            l.exit(
                visible.wrapping_add_signed(offset) & if thumb { !1 } else { !0 },
                it,
            );
            return Some((l.finish(), count, used));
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
    l.exit(pc, it);
    Some((l.finish(), count, used))
}

struct Lifter {
    b: BlockBuilder,
    r: [Option<Temp>; 15],
    flags: [Option<Temp>; 6],
    /// `ITSTATE` where it is no longer the entry's: live from the first `IT`.
    it: Option<ItState>,
    thumb: bool,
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
        if let Some(it) = self.it {
            let t = self.k32(u32::from(it.0));
            live.push((IT, t));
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

    /// Leave for `pc`. `it` is the state there: a block is lifted for an
    /// entry outside an `IT` block, so only then may it link to itself.
    fn exit(&mut self, pc: u32, it: ItState) {
        let target = self.k32(pc);
        self.boundary(pc, pc, Some(target));
        if pc == self.entry && !it.in_block() {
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
                let a = if !op.reads_rn() {
                    self.k32(0)
                } else if rn == 15 && self.thumb {
                    // T32's `ADR`: the one Thumb data-processing read of
                    // the PC as a first operand, and it is `Align(PC, 4)`.
                    self.k32(visible & !3)
                } else {
                    self.reg(rn, pc)
                };
                let set = s || !op.writes_result();
                let (b, carry) = self.operand(operand, pc, set && op.is_logical());
                let result = self.alu(op, a, b, set, carry);
                if !op.writes_result() {
                    return;
                }
                (rd, result)
            }
            Insn::LoadStore {
                load,
                byte,
                up,
                index,
                rn,
                rd,
                offset,
            } => {
                let width = if byte { Width::U8 } else { Width::U32 };
                let (address, adjusted) = self.address(rn, up, index, offset, visible);
                if load {
                    let value = self.load(address, width);
                    self.charge(2);
                    // Writeback first, so a load into the base register wins.
                    if index.writes_base() {
                        self.r[rn as usize] = Some(adjusted);
                    }
                    self.r[rd as usize] = Some(value);
                } else {
                    let value = self.reg(rd, visible);
                    self.store(address, value, width);
                    self.charge(1);
                    if index.writes_base() {
                        self.r[rn as usize] = Some(adjusted);
                    }
                }
                return;
            }
            Insn::LoadStoreExtra {
                op,
                up,
                index,
                rn,
                rd,
                offset,
            } => {
                let (address, adjusted) = self.address(rn, up, index, offset, visible);
                let mut loaded = [None; 2];
                match op {
                    ExtraOp::Strh => {
                        let value = self.reg(rd, visible);
                        self.store(address, value, Width::U16);
                        self.charge(1);
                    }
                    ExtraOp::Ldrh => {
                        loaded[0] = Some(self.load(address, Width::U16));
                        self.charge(2);
                    }
                    ExtraOp::Ldrsb => {
                        let value = self.load(address, Width::U8);
                        loaded[0] = Some(self.sign_extend(value, 8));
                        self.charge(2);
                    }
                    ExtraOp::Ldrsh => {
                        let value = self.load(address, Width::U16);
                        loaded[0] = Some(self.sign_extend(value, 16));
                        self.charge(2);
                    }
                    ExtraOp::Ldrd => {
                        loaded = self.load_pair(address);
                    }
                    ExtraOp::Strd => {
                        let low = self.reg(rd, visible);
                        let high = self.reg(rd + 1, visible);
                        self.store_pair(address, low, high);
                    }
                }
                if index.writes_base() {
                    self.r[rn as usize] = Some(adjusted);
                }
                for (n, value) in loaded.into_iter().enumerate() {
                    if value.is_some() {
                        self.r[rd as usize + n] = value;
                    }
                }
                return;
            }
            Insn::LoadStoreDual {
                load,
                rt,
                rt2,
                rn,
                up,
                index,
                imm,
            } => {
                let (address, adjusted) = self.address(rn, up, index, Offset::Imm(imm), visible);
                if load {
                    let [low, high] = self.load_pair(address);
                    if index.writes_base() {
                        self.r[rn as usize] = Some(adjusted);
                    }
                    self.r[rt as usize] = low;
                    self.r[rt2 as usize] = high;
                } else {
                    let low = self.reg(rt, visible);
                    let high = self.reg(rt2, visible);
                    self.store_pair(address, low, high);
                    if index.writes_base() {
                        self.r[rn as usize] = Some(adjusted);
                    }
                }
                return;
            }
            Insn::BlockTransfer {
                load,
                before,
                up,
                writeback,
                rn,
                list,
                ..
            } => {
                let base = self.reg(rn, visible);
                let span = list.count_ones() * 4;
                // The lowest address transferred, and the base afterwards.
                let (start, end) = match (before, up) {
                    (false, true) => (0, span),
                    (true, true) => (4, span),
                    (false, false) => (4u32.wrapping_sub(span), span.wrapping_neg()),
                    (true, false) => (span.wrapping_neg(), span.wrapping_neg()),
                };
                let mut loaded = [None; 15];
                let mut offset = start;
                for index in 0..15u8 {
                    if list & (1 << index) == 0 {
                        continue;
                    }
                    let delta = self.k32(offset);
                    let address = self.bin(Opcode::ADD, base, delta);
                    if load {
                        loaded[index as usize] = Some(self.load(address, Width::U32));
                    } else {
                        let value = self.reg(index, visible);
                        self.store(address, value, Width::U32);
                    }
                    offset = offset.wrapping_add(4);
                }
                self.charge(u64::from(list.count_ones()) + u64::from(load));
                // Only once every access has been made: one that is refused
                // leaves the registers as the instruction found them.
                if writeback {
                    let delta = self.k32(end);
                    self.r[rn as usize] = Some(self.bin(Opcode::ADD, base, delta));
                }
                for (index, value) in loaded.into_iter().enumerate() {
                    if value.is_some() {
                        self.r[index] = value;
                    }
                }
                return;
            }
            Insn::Clz { rd, rm } => {
                let v = self.reg(rm, visible);
                (rd, self.b.unary(Opcode::CLZ, Type::I32, v))
            }
            Insn::MovWide { top, rd, imm } => {
                let high = self.k32(u32::from(imm) << if top { 16 } else { 0 });
                if top {
                    let old = self.reg(rd, visible);
                    let low = self.and_k(old, 0xffff);
                    (rd, self.bin(Opcode::OR, low, high))
                } else {
                    (rd, high)
                }
            }
            Insn::Bitfield {
                op,
                rd,
                rn,
                lsb,
                width,
            } => {
                // Decode guaranteed `1 <= width` and `lsb + width <= 32`.
                let (lsb, width) = (u32::from(lsb), u32::from(width));
                let low_mask = if width == 32 {
                    u32::MAX
                } else {
                    (1u32 << width) - 1
                };
                let mask = low_mask << lsb;
                let result = match op {
                    BitfieldOp::Bfc => {
                        let old = self.reg(rd, visible);
                        self.and_k(old, !mask)
                    }
                    BitfieldOp::Bfi => {
                        let old = self.reg(rd, visible);
                        let kept = self.and_k(old, !mask);
                        let field = self.reg(rn, visible);
                        let field = self.shl_k(field, lsb);
                        let field = self.and_k(field, mask);
                        self.bin(Opcode::OR, kept, field)
                    }
                    BitfieldOp::Ubfx => {
                        let v = self.reg(rn, visible);
                        let v = self.shr_k(v, lsb);
                        self.and_k(v, low_mask)
                    }
                    BitfieldOp::Sbfx => {
                        let v = self.reg(rn, visible);
                        let v = self.shl_k(v, 32 - lsb - width);
                        self.sar_k(v, 32 - width)
                    }
                };
                (rd, result)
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

    /// The address a load or store uses and the value its base register is
    /// left with (`Exec::load_store`).
    fn address(
        &mut self,
        rn: u8,
        up: bool,
        index: Index,
        offset: Offset,
        visible: u32,
    ) -> (Temp, Temp) {
        // In Thumb state the PC as a base is `Align(PC, 4)`.
        let base = if rn == 15 && self.thumb {
            self.k32(visible & !3)
        } else {
            self.reg(rn, visible)
        };
        let delta = match offset {
            Offset::Imm(k) => self.k32(u32::from(k)),
            // Addressing mode 2 has no register-controlled shift.
            Offset::Reg {
                rm,
                shift: Shift::Reg { .. },
            } => self.reg(rm, visible),
            Offset::Reg { rm, shift } => self.operand(Operand::Reg { rm, shift }, visible, false).0,
        };
        let adjusted = self.bin(if up { Opcode::ADD } else { Opcode::SUB }, base, delta);
        let address = match index {
            Index::Pre { .. } | Index::Unprivileged => adjusted,
            Index::Post { .. } => base,
        };
        (address, adjusted)
    }

    /// One access. Volatile: it spends a cycle and can be refused, and
    /// neither may be removed because the value is unused.
    fn load(&mut self, address: Temp, width: Width) -> Temp {
        let mem = MemOp {
            volatile: true,
            ..MemOp::load(width)
        };
        self.b.load(Type::I32, address, mem)
    }

    fn store(&mut self, address: Temp, value: Temp, width: Width) {
        let mem = MemOp {
            volatile: true,
            ..MemOp::store(width)
        };
        let value = match width {
            Width::U8 => self.and_k(value, 0xff),
            Width::U16 => self.and_k(value, 0xffff),
            _ => value,
        };
        self.b.store(Type::I32, address, value, mem);
    }

    /// `LDRD`: two words and the cycle a load ends with.
    fn load_pair(&mut self, address: Temp) -> [Option<Temp>; 2] {
        let four = self.k32(4);
        let second = self.bin(Opcode::ADD, address, four);
        let low = self.load(address, Width::U32);
        let high = self.load(second, Width::U32);
        self.charge(3);
        [Some(low), Some(high)]
    }

    /// `STRD`.
    fn store_pair(&mut self, address: Temp, low: Temp, high: Temp) {
        let four = self.k32(4);
        let second = self.bin(Opcode::ADD, address, four);
        self.store(address, low, Width::U32);
        self.store(second, high, Width::U32);
        self.charge(2);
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
