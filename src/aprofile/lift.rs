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
//! never have to be described here.
//!
//! # Conditions, and cycles that depend on data
//!
//! An instruction that only writes registers and flags for the cycle its
//! fetch costs is computed whether or not its condition holds, and the
//! result selected: no branch, so the block's bookkeeping stays one region.
//! One that makes an access or spends cycles of its own — a load or store, a
//! multiply, a divide, a register-controlled shift — must do neither when
//! skipped, so under a condition it is branched over, forward, and what it
//! left in registers is selected at the join as for the others. A temporary
//! defined on the path that was skipped is read there only by that select,
//! which discards it.
//!
//! A multiply costs one cycle and one more for each further byte of its
//! multiplier that is not all sign (`Exec::multiply_cycles`; ARM DDI 0100I
//! A4.1.40's "early termination"). A block charges exactly that, with the
//! same forward branches: the first test that holds skips the charges left.
//! The tick count a boundary records is the charges ahead of it in the
//! block's order, an upper bound here as it is past a conditional exit; the
//! count the guest sees is what the host was charged.
//!
//! # Writing the PC
//!
//! `BX`, `BLX`, a load or `LDM`/`POP` of the PC, `TBB`/`TBH`, and the ALU
//! forms that are plain branches end a block as `B` does: under a condition
//! the failed case leaves first, for the next instruction. The target is a
//! value, so the exit names the PC slot and the dispatcher looks the
//! successor up. One that interworks also names slot 23, `CPSR.T`: bit 0 of
//! the value, which is then not part of the address (A2.3.2 `BXWritePC`).
//! The host enters the successor in that state, and publishes it.
//!
//! Left to the interpreter: a write of the PC that may restore `CPSR` (the
//! `S` forms, `LDM` with `^`), one before ARMv7 through the ALU in ARM state
//! (the low bits stay in `R15`), `ADD pc, Rm` in Thumb state, a store of the
//! PC, the user-bank and base-in-list block transfers, the unprivileged and
//! exclusive accesses, and everything that is not integer code — but for
//! VFP and the Advanced SIMD subset in `lift_neon.rs`, lifted with the unit usable
//! (slots 24–56, `D0`–`D31` and `FPSCR`).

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
    Align, Block, BlockBuilder, Cond as IrCond, Const, InsnStart, MemOp, Opcode, RegSlot, Temp,
    Type,
};

#[path = "lift_media.rs"]
mod packed;

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[path = "lift_vfp.rs"]
mod float;

pub(super) use packed::helper;

/// A helper id the packed arithmetic (`lift_media.rs`) does not know: the
/// floating point's (`lift_vfp.rs`), whose ids are above it.
///
/// Asked from the packed helper's last arm rather than ahead of it: a test
/// of the id in front of both measured two host instructions on every
/// packed helper, and what a floating-point helper does is hundreds.
fn helper_beyond(id: u32, args: &[u128]) -> Option<(u128, u128)> {
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    return float::helper(id, args);
    #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
    {
        let _ = (id, args);
        None
    }
}

pub(super) const MAX: usize = 32;
pub(super) const PC: RegSlot = RegSlot(15);
/// `ITSTATE`, as [`ItState`] holds it.
pub(super) const IT: RegSlot = RegSlot(22);
/// `CPSR.T`, as zero or one. Named only by an exit that interworks; every
/// other exit leaves the state the block was lifted for.
pub(super) const T: RegSlot = RegSlot(23);
/// `D0`'s slot, the first of thirty-two of sixty-four bits each, and
/// `FPSCR`'s: read and written only by a block lifted with the
/// floating-point unit on (`lift_vfp.rs`), and a host's to fill only for a
/// run that may hold one.
pub(super) const D0: u16 = 24;
pub(super) const FPSCR: RegSlot = RegSlot(56);
/// How many slots a host of these blocks keeps.
pub(super) const SLOT_COUNT: usize = 57;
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
                // `MULS Rd, Rm`: the multiplier's early termination is on
                // what `Rd` held (`Exec::thumb_alu`).
                AluOp::Mul => {
                    let mul = Insn::Mul {
                        accumulate: false,
                        s: flags,
                        rd,
                        rn: 0,
                        rm,
                        rs: rd,
                    };
                    return Some((Cond::AL, mul));
                }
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
        Thumb::BranchExchange { link: false, rm } => Insn::Bx { rm },
        Thumb::BranchExchange { link: true, rm } => Insn::BlxReg { rm },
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

/// How an instruction sits in a block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Fetch and advance ITSTATE, with no other effect in this core.
    Hint,
    /// Registers and flags only, for the cycle its fetch costs: under a
    /// condition it is computed and selected.
    Plain,
    /// It makes an access or spends cycles of its own, which a failed
    /// condition must not: under one it is branched over.
    Guarded,
    /// It writes the PC, and ends the block.
    Jump,
}

/// Whether `op` is one a block holds, and how. `None` is the interpreter's:
/// a PC written by anything but the forms below may restore a banked `SPSR`
/// or is UNPREDICTABLE.
fn classify(arch: &Arch, thumb: bool, op: Insn) -> Option<Kind> {
    let kind = match op {
        // ARM ARM DDI 0406C A8.8, NOP, YIELD, DBG, PLD(W) and PLI.
        // As in Exec::hint, WFE/WFI and SEV must still reach the
        // interpreter to interact with the event register and scheduler.
        Insn::Hint {
            op: isa::HintOp::Nop | isa::HintOp::Yield | isa::HintOp::Dbg(_) | isa::HintOp::Other(_),
        }
        | Insn::Pld { .. }
        | Insn::Pldw { .. }
        | Insn::Pli { .. }
        // ISB orders the instruction stream. A block changes no
        // system register and already stops on writes to its own code.
        | Insn::Barrier { kind: isa::BarrierKind::Isb, .. } => Kind::Hint,
        // DSB and DMB must be skipped when their IT predicate fails.
        Insn::Barrier { .. } => Kind::Guarded,
        Insn::DataProc {
            rd, op, operand, ..
        } if !op.writes_result() || rd != 15 => {
            // A register-controlled shift spends a cycle.
            if operand.is_register_shifted() {
                Kind::Guarded
            } else {
                Kind::Plain
            }
        }
        // A branch through the ALU: `MOV pc, lr` in Thumb state, where it
        // stays there (A8.8.103 `BranchWritePC`), and any of them in ARM
        // state on ARMv7, where it interworks (A2.3.2 `ALUWritePC`). Before
        // ARMv7 the low bits stay in `R15` and that is the interpreter's.
        Insn::DataProc {
            op: dp,
            s: false,
            operand,
            ..
        } if !operand.is_register_shifted()
            && if thumb {
                dp == DpOp::Mov && matches!(operand, Operand::Reg { rm, .. } if rm != 15)
            } else {
                arch.alu_write_pc_interworks()
            } =>
        {
            Kind::Jump
        }
        Insn::Clz { rd, .. }
        | Insn::Reverse { rd, .. }
        | Insn::Pack { rd, .. }
        | Insn::MovWide { rd, .. }
        | Insn::Bitfield { rd, .. }
        | Insn::Extend {
            rd,
            size: ExtendSize::Byte | ExtendSize::Half,
            ..
        } if rd != 15 => Kind::Plain,
        Insn::Parallel { rd, .. }
        | Insn::Sel { rd, .. }
        | Insn::Saturate { rd, .. }
        | Insn::Saturate16 { rd, .. }
        | Insn::Usad8 { rd, .. }
        | Insn::Extend {
            rd,
            size: ExtendSize::Byte16,
            ..
        } if rd != 15 => Kind::Plain,
        Insn::DualMul { rd, .. } | Insn::MulHigh { rd, .. } if rd != 15 => Kind::Guarded,
        Insn::DualMulLong { rdhi, rdlo, .. } | Insn::Umaal { rdhi, rdlo, .. }
            if rdhi != 15 && rdlo != 15 =>
        {
            Kind::Guarded
        }
        // The multiplies and divides, none of them on the PC: it reads
        // twelve bytes on under a multiply and writing it is a branch.
        Insn::Mul {
            accumulate,
            rd,
            rn,
            rm,
            rs,
            ..
        } if ![rd, rm, rs].contains(&15) && !(accumulate && rn == 15) => Kind::Guarded,
        Insn::MulLong {
            rdhi, rdlo, rm, rs, ..
        } if ![rdhi, rdlo, rm, rs].contains(&15) => Kind::Guarded,
        Insn::Mls { rd, rn, rm, ra } if ![rd, rn, rm, ra].contains(&15) => Kind::Guarded,
        Insn::Divide { rd, rn, rm, .. } if ![rd, rn, rm].contains(&15) => Kind::Guarded,
        Insn::Branch { .. } => Kind::Plain,
        Insn::Bx { .. } | Insn::BlxImm { .. } => Kind::Jump,
        Insn::BlxReg { rm } if rm != 15 => Kind::Jump,
        Insn::TableBranch { rm, .. } if rm != 15 => Kind::Jump,
        // A word loaded into the PC is an interworking branch.
        Insn::LoadStore {
            load: true,
            byte: false,
            index,
            rn,
            rd: 15,
            offset,
            ..
        } if addressable(index, rn, offset) => Kind::Jump,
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
        } if rd != 15 && addressable(index, rn, offset) => {
            // `LDRD` and `STRD` take an even register and its
            // successor, and not LR with the PC.
            if let Insn::LoadStoreExtra {
                op: ExtraOp::Ldrd | ExtraOp::Strd,
                ..
            } = op
                && (rd & 1 != 0 || rd == 14)
            {
                return None;
            }
            Kind::Guarded
        }
        Insn::LoadStoreDual {
            rt, rt2, rn, index, ..
        } if rt != 15 && rt2 != 15 && addressable(index, rn, Offset::Imm(0)) => Kind::Guarded,
        // Not a store of the PC, which is an implementation-defined value;
        // not the user bank or an exception return; not a base that is also
        // transferred while it is written back. A load of the PC is a
        // return.
        Insn::BlockTransfer {
            load,
            user: false,
            writeback,
            rn,
            list,
            ..
        } if rn != 15
            && list != 0
            && (load || list & 0x8000 == 0)
            && !(writeback && list & (1 << rn) != 0) =>
        {
            if list & 0x8000 != 0 {
                Kind::Jump
            } else {
                Kind::Guarded
            }
        }
        _ => return None,
    };
    Some(kind)
}

/// A block from `words` — A32 words, or Thumb halfwords — at `start`.
///
/// Returns the block, the instructions in it and the words they are, which
/// on a part with Thumb-2 is not the same number. `None` when the first
/// instruction is not one this lifts: the interpreter has it.
///
/// `float` says the block is for a run in which every VFP instruction
/// passes its checks of the unit (`lift_vfp.rs`, "When"); without it one
/// ends the block. And whether a word of the VFP space was met — whether
/// `float` had anything to decide — is the second thing returned: a block
/// that met none is the same block either way.
pub(super) fn lift(
    arch: &Arch,
    start: u32,
    thumb: bool,
    float: bool,
    key: u64,
    words: &[u32],
) -> (Option<(Block, usize, usize)>, bool) {
    let mut met = false;
    let lifted = lift_block(arch, start, thumb, float, &mut met, key, words);
    (lifted, met)
}

/// A decoded operation that uses the shared D register file.
enum Unit {
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    Scalar(super::vfpisa::VfpInsn),
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    Vector(super::exec::neon::Lifted),
}

/// Does the fetch window include every arm of this IT, including the
/// second half of any wide instruction? The window starts after IT.
fn it_fits(mut it: ItState, words: &[u32]) -> bool {
    let mut words = words.iter();
    while it.in_block() {
        let Some(&first) = words.next() else {
            return false;
        };
        if thumb2::is_32bit(first as u16) && words.next().is_none() {
            return false;
        }
        it = it.advance();
    }
    true
}

fn lift_block(
    arch: &Arch,
    start: u32,
    thumb: bool,
    float: bool,
    met: &mut bool,
    key: u64,
    words: &[u32],
) -> Option<(Block, usize, usize)> {
    let mut l = Lifter {
        b: BlockBuilder::new(u64::from(start), key),
        r: [None; 15],
        flags: [None; 6],
        d: [None; 32],
        fpscr: None,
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
        let mut raw = 0;
        let (cond, op, len) = if !thumb {
            let decoded = isa::decode_for(arch, word);
            raw = decoded.raw;
            (decoded.cond, decoded.insn, 4)
        } else if arch.ext.thumb2 && thumb2::is_32bit(word as u16) {
            let Some(&second) = words.get(used + 1) else {
                break;
            };
            let decoded = thumb2::decode_for(arch, word as u16, second as u16);
            raw = decoded.raw;
            (decoded.cond, decoded.insn, 4)
        } else {
            match thumb::decode_for(arch, word as u16) {
                // `IT` inside an `IT` block is UNPREDICTABLE.
                Thumb::It { firstcond, mask } if !in_it => {
                    // Entry requires an empty ITSTATE. If a full window
                    // would split the group, restart at IT so its arms
                    // can run together. A page cut cannot be extended.
                    let next = ItState::from_it(firstcond, mask);
                    // IT plus at most four pairs of halfwords.
                    if words.len() == MAX && used + 9 > MAX && !it_fits(next, &words[used + 1..]) {
                        break;
                    }
                    l.boundary(pc, pc.wrapping_add(2), None);
                    l.charge(1);
                    count += 1;
                    used += 1;
                    pc = pc.wrapping_add(2);
                    it = next;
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
        // A7.8 shares the scalar CP11 window. As in execute_vfp,
        // leave scalar forms to VFP before trying VDUP and narrow
        // VMOV. Other SIMD operations occupy the undefined space.
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        let unit = {
            let scalar = arch.ext.vfp.is_some() && super::vfpisa::is_vfp_space(raw);
            if scalar && raw >> 28 == 0xf {
                break;
            }
            let unit = if scalar {
                float::decode(arch, raw).map(Unit::Scalar)
            } else {
                None
            };
            #[cfg(feature = "cpu-arm-aprofile-neon")]
            let unit = unit.or_else(|| {
                if arch.ext.neon && (scalar || matches!(op, Insn::Undefined)) {
                    super::exec::neon::liftable(raw, thumb).map(Unit::Vector)
                } else {
                    None
                }
            });
            if scalar && unit.is_none() {
                break;
            }
            unit
        };
        #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
        let unit: Option<Unit> = {
            let _ = raw;
            None
        };
        // Remember the refusal too. Enabling the unit can turn this
        // instruction into one the same block can now hold.
        if unit.is_some() {
            *met = true;
            if !float {
                break;
            }
        }
        // It makes an access, or a call there is no need to make when its
        // condition fails.
        let kind = if unit.is_some() {
            Kind::Guarded
        } else if let Some(kind) = classify(arch, thumb, op) {
            kind
        } else {
            break;
        };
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
        // The effects above are identical whether the condition
        // passes or fails. A preload hint does not access memory.
        if kind == Kind::Hint {
            pc = next;
            continue;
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
        if kind == Kind::Jump {
            // As a branch: the failed condition falls through first.
            if let Some(test) = pass {
                let taken =
                    l.b.emit_raw(Opcode::BRCOND, Type::I1, None, None, &[test], None, None, 0);
                l.exit(next, it);
                l.b.patch_aux(taken, l.b.next_index() as u32);
            }
            l.jump(op, pc, next, visible);
            return Some((l.finish(), count, used));
        }
        let before = (l.r, l.flags);
        let before_float = (l.d, l.fpscr);
        // What a skipped instruction must not do -- make an access, spend a
        // cycle -- is branched over. Everything else is computed either way
        // and selected below, which costs a block no boundary.
        let over = match pass {
            Some(test) if kind == Kind::Guarded => {
                let fail = l.b.unary(Opcode::NOT, Type::I1, test);
                Some(l.skip_if(fail))
            }
            _ => None,
        };
        match unit {
            #[cfg(feature = "cpu-arm-aprofile-vfp")]
            Some(Unit::Scalar(insn)) => l.float(insn, visible),
            #[cfg(feature = "cpu-arm-aprofile-neon")]
            Some(Unit::Vector(insn)) => l.vector(insn, visible),
            None => l.instruction(op, visible),
        }
        if let Some(over) = over {
            l.land(over);
        }
        if let Some(pass) = pass {
            l.predicate(pass, before);
            l.predicate_float(pass, before_float);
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
    /// `D0`–`D31` and `FPSCR` where a block has written them.
    d: [Option<Temp>; 32],
    fpscr: Option<Temp>,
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
        match target {
            Some(t) => self.boundary_with(pc, next, &[(PC, t)]),
            None => self.boundary_with(pc, next, &[]),
        }
    }

    fn boundary_with(&mut self, pc: u32, next: u32, extra: &[(RegSlot, Temp)]) {
        let mut live = Vec::new();
        for (i, t) in self.r.iter().enumerate() {
            if let Some(t) = t {
                live.push((reg_slot(i as u8), *t));
            }
        }
        live.extend_from_slice(extra);
        if let Some(it) = self.it {
            let t = self.k32(u32::from(it.0));
            live.push((IT, t));
        }
        for (slot, t) in FLAG_SLOTS.into_iter().zip(self.flags) {
            if let Some(t) = t {
                live.push((slot, t));
            }
        }
        for (i, t) in self.d.iter().enumerate() {
            if let Some(t) = t {
                live.push((RegSlot(D0 + i as u16), *t));
            }
        }
        if let Some(t) = self.fpscr {
            live.push((FPSCR, t));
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

    /// Branch over what follows, to [`Lifter::land`], when `test` holds.
    fn skip_if(&mut self, test: Temp) -> usize {
        self.b
            .emit_raw(Opcode::BRCOND, Type::I1, None, None, &[test], None, None, 0)
    }

    fn land(&mut self, branch: usize) {
        let here = self.b.next_index() as u32;
        self.b.patch_aux(branch, here);
    }

    /// Leave for an address in a register. `state` is the new `CPSR.T` where
    /// the branch interworks. `at` is the instruction that branches, which
    /// is all a boundary whose successor is computed can say.
    fn leave(&mut self, at: u32, target: Temp, state: Option<Temp>) {
        let mut extra = Vec::new();
        extra.push((PC, target));
        if let Some(state) = state {
            extra.push((T, state));
        }
        self.boundary_with(at, at, &extra);
        self.b.exit_tb();
    }

    /// `BXWritePC` (A2.3.2): bit 0 selects the instruction set and is not
    /// part of the address (`Exec::branch_exchange`).
    fn exchange(&mut self, at: u32, value: Temp) {
        self.charge(2);
        let state = self.and_k(value, 1);
        let target = self.and_k(value, !1);
        self.leave(at, target, Some(state));
    }

    /// The return address `BL` and `BLX` leave: bit 0 says Thumb.
    fn link(&mut self, next: u32) {
        self.r[14] = Some(self.k32(next | u32::from(self.thumb)));
    }

    /// An instruction that writes the PC, and the exit it takes. `at` is its
    /// address and `next` the one after it.
    fn jump(&mut self, insn: Insn, at: u32, next: u32, visible: u32) {
        match insn {
            Insn::Bx { rm } => {
                let target = self.reg(rm, visible);
                self.exchange(at, target);
            }
            Insn::BlxReg { rm } => {
                let target = self.reg(rm, visible);
                self.link(next);
                self.exchange(at, target);
            }
            // The immediate form always changes state: from Thumb to a word
            // from `Align(PC, 4)`, from ARM to wherever the offset lands
            // (A8.8.25).
            Insn::BlxImm { offset } => {
                self.link(next);
                self.charge(2);
                let target = if self.thumb {
                    (visible & !3).wrapping_add_signed(offset) & !3
                } else {
                    visible.wrapping_add_signed(offset) & !1
                };
                let target = self.k32(target);
                let state = self.k32(u32::from(!self.thumb));
                self.leave(at, target, Some(state));
            }
            Insn::DataProc {
                op, rn, operand, ..
            } => {
                let result = self.data_proc(op, false, rn, operand, visible);
                if self.thumb {
                    self.charge(2);
                    let target = self.and_k(result, !1);
                    self.leave(at, target, None);
                } else {
                    self.exchange(at, result);
                }
            }
            Insn::LoadStore {
                up,
                index,
                rn,
                offset,
                ..
            } => {
                let (address, adjusted) = self.address(rn, up, index, offset, visible);
                let value = self.load(address, Width::U32);
                self.charge(2);
                if index.writes_base() {
                    self.r[rn as usize] = Some(adjusted);
                }
                self.exchange(at, value);
            }
            Insn::BlockTransfer { .. } => {
                let value = self
                    .block_transfer(insn, visible)
                    .expect("classified as loading the PC");
                self.exchange(at, value);
            }
            // `TBB` and `TBH` (A8.8.411): forward by twice a table entry,
            // from the PC as the instruction reads it.
            Insn::TableBranch { half, rn, rm } => {
                let base = self.reg(rn, visible);
                let index = self.reg(rm, visible);
                let index = self.shl_k(index, u32::from(half));
                let address = self.bin(Opcode::ADD, base, index);
                let entry = self.load(address, if half { Width::U16 } else { Width::U8 });
                self.charge(4);
                let twice = self.shl_k(entry, 1);
                let from = self.k32(visible);
                let target = self.bin(Opcode::ADD, from, twice);
                self.leave(at, target, None);
            }
            _ => unreachable!("not a jump"),
        }
    }

    /// The cycles a multiply spends on `rs`, as `Exec::multiply_cycles`: one,
    /// and one more for each further byte of it that is not all sign (or all
    /// zero, unsigned). The three tests nest, so the first that holds skips
    /// the rest.
    fn charge_multiply(&mut self, rs: Temp, signed: bool) {
        self.charge(1);
        let mut done = Vec::new();
        // The bytes above the first are all zero below `1 << bits`, and all
        // ones with the sign of the byte under them from `-1 << (bits - 1)`.
        for bits in [8u32, 16, 24] {
            let limit = self.k32(1 << bits);
            let mut ends = self.b.setcond(IrCond::LtU, Type::I32, rs, limit);
            if signed {
                let from = self.k32(u32::MAX << (bits - 1));
                let negative = self.b.setcond(IrCond::GeU, Type::I32, rs, from);
                ends = self.b.binary(Opcode::OR, Type::I1, ends, negative);
            }
            done.push(self.skip_if(ends));
            self.charge(1);
        }
        for branch in done {
            self.land(branch);
        }
    }

    fn set_nz(&mut self, result: Temp) {
        let zero = self.k32(0);
        self.flags[0] = Some(self.b.setcond(IrCond::LtS, Type::I32, result, zero));
        self.flags[1] = Some(self.b.setcond(IrCond::Eq, Type::I32, result, zero));
    }

    /// `LDM` and `STM`. The word loaded for the PC, where the list has it.
    fn block_transfer(&mut self, insn: Insn, visible: u32) -> Option<Temp> {
        let Insn::BlockTransfer {
            load,
            before,
            up,
            writeback,
            rn,
            list,
            ..
        } = insn
        else {
            return None;
        };
        let base = self.reg(rn, visible);
        let span = list.count_ones() * 4;
        // The lowest address transferred, and the base afterwards.
        let (start, end) = match (before, up) {
            (false, true) => (0, span),
            (true, true) => (4, span),
            (false, false) => (4u32.wrapping_sub(span), span.wrapping_neg()),
            (true, false) => (span.wrapping_neg(), span.wrapping_neg()),
        };
        let mut loaded = [None; 16];
        let mut offset = start;
        for index in 0..16u8 {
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
        for (index, value) in loaded[..15].iter().enumerate() {
            if value.is_some() {
                self.r[index] = *value;
            }
        }
        loaded[15]
    }

    /// A data-processing instruction's result, with the flags it sets.
    fn data_proc(&mut self, op: DpOp, s: bool, rn: u8, operand: Operand, visible: u32) -> Temp {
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
        self.alu(op, a, b, set, carry)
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

    /// [`Lifter::predicate`] for the floating-point registers and `FPSCR`.
    fn predicate_float(&mut self, pass: Temp, (d, fpscr): ([Option<Temp>; 32], Option<Temp>)) {
        for (n, prior) in d.into_iter().enumerate() {
            if let Some(now) = self.d[n]
                && Some(now) != prior
            {
                let old =
                    prior.unwrap_or_else(|| self.b.get_slot(Type::I64, RegSlot(D0 + n as u16)));
                self.d[n] = Some(self.select(Type::I64, pass, now, old));
            }
        }
        if let Some(now) = self.fpscr
            && Some(now) != fpscr
        {
            let old = fpscr.unwrap_or_else(|| self.b.get_slot(Type::I32, FPSCR));
            self.fpscr = Some(self.select(Type::I32, pass, now, old));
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
            Insn::Barrier { .. } => {
                self.b.emit_void(Opcode::FENCE, Type::I64, &[]);
                return;
            }
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => {
                let result = self.data_proc(op, s, rn, operand, visible);
                if !op.writes_result() {
                    return;
                }
                (rd, result)
            }
            Insn::Mul {
                accumulate,
                s,
                rd,
                rn,
                rm,
                rs,
            } => {
                let a = self.reg(rm, visible);
                let b = self.reg(rs, visible);
                self.charge_multiply(b, true);
                let mut result = self.bin(Opcode::MUL, a, b);
                if accumulate {
                    self.charge(1);
                    let acc = self.reg(rn, visible);
                    result = self.bin(Opcode::ADD, result, acc);
                }
                // `C` is left alone from ARMv5 on.
                if s {
                    self.set_nz(result);
                }
                (rd, result)
            }
            Insn::Mls { rd, rn, rm, ra } => {
                let b = self.reg(rm, visible);
                self.charge_multiply(b, true);
                self.charge(1);
                let a = self.reg(rn, visible);
                let product = self.bin(Opcode::MUL, a, b);
                let acc = self.reg(ra, visible);
                (rd, self.bin(Opcode::SUB, acc, product))
            }
            Insn::MulLong {
                signed,
                accumulate,
                s,
                rdhi,
                rdlo,
                rm,
                rs,
            } => {
                let a = self.reg(rm, visible);
                let b = self.reg(rs, visible);
                self.charge_multiply(b, signed);
                self.charge(1);
                let widen = if signed { Opcode::EXT_S } else { Opcode::EXT_Z };
                let a = self.b.unary(widen, Type::I64, a);
                let b = self.b.unary(widen, Type::I64, b);
                let mut result = self.b.binary(Opcode::MUL, Type::I64, a, b);
                let k32 = self.b.imm(Type::I64, Const::Int(32));
                if accumulate {
                    self.charge(1);
                    let high = self.reg(rdhi, visible);
                    let low = self.reg(rdlo, visible);
                    let high = self.b.unary(Opcode::EXT_Z, Type::I64, high);
                    let low = self.b.unary(Opcode::EXT_Z, Type::I64, low);
                    let high = self.b.binary(Opcode::SHL, Type::I64, high, k32);
                    let acc = self.b.binary(Opcode::OR, Type::I64, high, low);
                    result = self.b.binary(Opcode::ADD, Type::I64, result, acc);
                }
                let low = self.b.unary(Opcode::TRUNC, Type::I32, result);
                let high = self.b.binary(Opcode::SHR, Type::I64, result, k32);
                let high = self.b.unary(Opcode::TRUNC, Type::I32, high);
                // The low half first: where the two are one register the
                // high half is what it keeps.
                self.r[rdlo as usize] = Some(low);
                self.r[rdhi as usize] = Some(high);
                if s {
                    let zero = self.b.imm(Type::I64, Const::Int(0));
                    self.flags[0] = Some(self.b.setcond(IrCond::LtS, Type::I64, result, zero));
                    self.flags[1] = Some(self.b.setcond(IrCond::Eq, Type::I64, result, zero));
                }
                return;
            }
            // A8.8.165 and A8.8.248: a zero divisor gives zero in the A
            // profile, and the one signed overflow wraps. The IR's divide
            // defines neither, so it is never asked for either.
            Insn::Divide { signed, rd, rn, rm } => {
                self.charge(4);
                let n = self.reg(rn, visible);
                let m = self.reg(rm, visible);
                let zero = self.k32(0);
                let one = self.k32(1);
                let by_zero = self.b.setcond(IrCond::Eq, Type::I32, m, zero);
                let result = if signed {
                    let minus = self.k32(u32::MAX);
                    let by_minus = self.b.setcond(IrCond::Eq, Type::I32, m, minus);
                    let special = self.b.binary(Opcode::OR, Type::I1, by_zero, by_minus);
                    let divisor = self.select(Type::I32, special, one, m);
                    let quotient = self.bin(Opcode::DIV_S, n, divisor);
                    let negated = self.bin(Opcode::SUB, zero, n);
                    self.select(Type::I32, by_minus, negated, quotient)
                } else {
                    let divisor = self.select(Type::I32, by_zero, one, m);
                    self.bin(Opcode::DIV_U, n, divisor)
                };
                (rd, self.select(Type::I32, by_zero, zero, result))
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
                    let value = self.load_with(address, width, Align::None);
                    self.charge(2);
                    // Writeback first, so a load into the base register wins.
                    if index.writes_base() {
                        self.r[rn as usize] = Some(adjusted);
                    }
                    self.r[rd as usize] = Some(value);
                } else {
                    let value = self.reg(rd, visible);
                    self.store_with(address, value, width, Align::None);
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
                        self.store_with(address, value, Width::U16, Align::None);
                        self.charge(1);
                    }
                    ExtraOp::Ldrh => {
                        loaded[0] = Some(self.load_with(address, Width::U16, Align::None));
                        self.charge(2);
                    }
                    ExtraOp::Ldrsb => {
                        let value = self.load(address, Width::U8);
                        loaded[0] = Some(self.sign_extend(value, 8));
                        self.charge(2);
                    }
                    ExtraOp::Ldrsh => {
                        let value = self.load_with(address, Width::U16, Align::None);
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
            Insn::BlockTransfer { .. } => {
                self.block_transfer(insn, visible);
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
        self.load_with(address, width, Align::Fault)
    }

    // Only ordinary single-register transfers opt into the byte split
    // (DDI 0406C A3.2.1). Pairs, lists and vector accesses have their own
    // alignment rules and must still leave the block on a misalignment.
    fn load_with(&mut self, address: Temp, width: Width, align: Align) -> Temp {
        let mem = MemOp {
            align,
            volatile: true,
            ..MemOp::load(width)
        };
        self.b.load(Type::I32, address, mem)
    }

    fn store(&mut self, address: Temp, value: Temp, width: Width) {
        self.store_with(address, value, width, Align::Fault);
    }

    fn store_with(&mut self, address: Temp, value: Temp, width: Width, align: Align) {
        let mem = MemOp {
            align,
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
