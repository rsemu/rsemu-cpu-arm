//! The ARMv7-M frontend: Thumb and Thumb-2 lifted into
//! [`ir::Block`](crate::ir::Block)s.
//!
//! The **fifth** frontend for the translation IR, after `cpu::riscv::lift`,
//! `cpu::x86::lift`, `cpu::arm::a64::lift` and `cpu::m68k::lift`, and the one
//! for the core whose *step* owes the rest of the machine the most. A Cortex-M
//! step is not just an instruction: SysTick and `DWT_CYCCNT` advance by its
//! cycles, an access that reached a device may have moved where the
//! scheduler's round ends or stalled the core, and an idle-loop tracker is
//! told about it. None of that is in a block. It is all in
//! the engine's host (`engine.rs`), which calls the interpreter's own code
//! for it at every boundary — so this file is only the arithmetic between
//! those points, and the shape of where they are.
//!
//! # The subset, exactly
//!
//! The integer Thumb-2 instruction set a Cortex-M4 firmware spends its time
//! in, read off the same [`Insn`] the interpreter executes and the
//! disassembler prints — one decoder, not a second:
//!
//! * the data-processing family in every operand form, with the flag rules:
//!   logical operations take `C` from the shifter and leave `V`, arithmetic
//!   ones take both from the adder, and a sixteen-bit encoding inside an `IT`
//!   block sets none (`exec::suppress_flags`, the interpreter's own rewrite);
//! * the register-amount shifts, `ADR`, `MOVW`/`MOVT`, `MUL`/`MLA`/`MLS`,
//!   the long multiplies including `UMAAL`, `CLZ`/`RBIT`/`REV`/`REV16`/
//!   `REVSH`, the bitfield instructions and every extend;
//! * `UDIV`/`SDIV` where [`Features::divide`] says the backend lowers a
//!   divide;
//! * every load and store in every addressing mode — immediate, register,
//!   pre- and post-indexed, literal — and `LDRD`/`STRD`, `LDM`/`STM` in both
//!   directions, `PUSH` and `POP`;
//! * `B`, `B<c>`, `BL`, `CBZ`/`CBNZ`, `TBB`/`TBH`, `BX`, `BLX`, and every
//!   load that writes the PC;
//! * `IT` and the blocks it governs;
//! * the hints that do nothing on this core: `NOP`, `YIELD`, `DBG`, `PLD`;
//! * the DSP extension where the part has it — the parallel adds and
//!   subtracts, `SEL`, the saturating adds, the halfword, dual and
//!   most-significant-word multiplies, `USAD8`/`USADA8`, `PKHBT`/`PKHTB`,
//!   the sixteen-bit extends — and `SSAT`/`USAT`, with `Q` and `GE` slots;
//! * the floating-point unit where the part has one and `ExecuteFPCheck`
//!   would do nothing ([`lift`]'s `fp_ready`): every FPv4-SP data-processing
//!   form, `VCMP`/`VCMPE`, every `VCVT` (integer, fixed point, half
//!   precision, `VCVTR`), `VMOV` in all its forms, `VMRS`/`VMSR` of `FPSCR`
//!   and `APSR_nzcv`, `VLDR`/`VSTR`, `VLDM`/`VSTM`/`VPUSH`/`VPOP`, and on an
//!   FPv5 part `VSEL`, `VMAXNM`/`VMINNM`, `VRINT*` and `VCVTA/N/P/M`.
//!
//! Rounding, flushing, NaNs and the cumulative flags are not computed here.
//! They are a pure helper call (`super::helpers`) into the interpreter's own
//! function for the form — `fp::data`, `dsp::half_multiply` — with `FPSCR`,
//! `GE` or `Q` in and out as values, so a result is the interpreter's to the
//! bit on every host and no host float is anywhere near it.
//!
//! Everything else ends the block in front of it and hands it to the
//! interpreter: `MSR`, `MRS`, `CPS`, `WFI`, `WFE`, `SEV`, `SVC`, `BKPT`,
//! `UDF`, the barriers, the exclusives, `LDRT`/`STRT`, every other
//! coprocessor encoding, `VMRS` of an ID register, a DSP or floating-point
//! encoding the part does not have (UNDEFINED), and any floating-point
//! instruction while the unit is disabled (`NOCP`), owes a lazy state
//! preservation or has `CONTROL.FPCA` still to set. A host backend that does
//! not call helpers ([`Features::helpers`]) leaves the arithmetic to the
//! interpreter too, and keeps the moves and transfers.
//!
//! # Ticks
//!
//! `exec`'s timing model is a table of four rows, and three of them are
//! static: one cycle per instruction, charged before its fetch; two more for
//! any write of the PC; one more for a long multiply, a DSP multiply or a
//! `VMOV` of two core registers, two for a divide or a floating-point
//! multiply-accumulate, and thirteen for `VDIV` and `VSQRT`
//! (`fp::extra_cycles`).
//! The fourth — one per data access, plus whatever a device stalls it for —
//! is charged by the access itself, through the host, inside the
//! interpreter's own load and store. So a block charges exactly the static
//! rows, at the points `exec` charges them: the instruction's cycle first,
//! the branch's two at the write of the PC.
//!
//! # Boundaries, and the three kinds of exit
//!
//! Every guest instruction opens with an [`InsnStart`] whose `next_pc` is the
//! next instruction's address. An exit boundary — one a terminator follows —
//! says which of three things the engine has to do next with its `next_pc`:
//!
//! | `next_pc` | the instruction before it | the engine |
//! | --- | --- | --- |
//! | equal to `pc` | complete | carries on at the `PC` slot |
//! | [`deferred`] | has done all but write the PC | finishes it through `BXWritePC` |
//! | [`DECLINED`] | has not started | interprets it |
//!
//! A **deferred** exit is how every interworking branch ends a block it
//! cannot finish itself. `BX`, `BLX`, `POP {…, pc}`, `LDM` with the PC in the
//! list and `LDR pc` all write the PC through `BXWritePC`, which in Handler
//! mode turns an `EXC_RETURN` value into an exception return and anywhere
//! turns a clear bit zero into a clear `EPSR.T`. The block does the
//! instruction's loads and register writes, then branches on the target: an
//! ordinary Thumb address is a branch it makes itself, and anything else is
//! a deferred exit carrying the target in [`TARGET`] — so the exception
//! return is `exec`'s, cycle for cycle, and there is no second copy of it.
//!
//! A **declined** exit is a decision made at run time rather than at lift
//! time: a divide by zero, which `CCR.DIV_0_TRP` decides between a fault and
//! a zero. Nothing of the instruction has happened when the block leaves, so
//! the interpreter executing it is executing all of it.
//!
//! # `IT` blocks
//!
//! `ITSTATE` at every boundary is a lift-time constant, so it is a slot like
//! any other, bound to an immediate: [`IT`]. A block that starts inside an
//! `IT` block has the `ITSTATE` it starts with in its key ([`key`]), and an
//! `IT` inside an `IT` block — UNPREDICTABLE, and the interpreter's answer
//! leaves `ITSTATE` alone when it is skipped — is declined.
//!
//! A conditional instruction is one of two shapes. One that only writes
//! registers and flags — `S0`–`S31`, `FPSCR`, `Q` and `GE` among them — is
//! computed and then *selected*: each slot it wrote takes
//! [`Opcode::MOVCOND`] of the new value and the old, so the block runs
//! straight through. One that accesses memory, writes the PC, or charges a
//! cycle of its own beyond the instruction's (a long or DSP multiply, `VDIV`,
//! which `exec` charges only when they execute) cannot be selected after the
//! fact, so the instruction's cycle is charged and a side exit leaves the
//! block on the skipped path, standing at the next instruction with
//! `ITSTATE` advanced — what `exec` leaves behind for a skipped instruction.
//!
//! # Guest state: the slot numbering
//!
//! | Slot | State |
//! | --- | --- |
//! | `0..=14` | `R0`–`R14`, `R13` being whichever stack pointer is selected |
//! | `15` | the PC, named only at an exit |
//! | `16..=19` | `APSR.N`, `.Z`, `.C`, `.V`, one bit each |
//! | `20` | `ITSTATE` |
//! | `21` | an interworking target a deferred exit leaves |
//! | `22..=53` | `S0`–`S31` |
//! | `54` | `FPSCR` |
//! | `55` | `APSR.Q`, one bit |
//! | `56` | `APSR.GE`, four bits |
//!
//! # Sources
//!
//! *ARMv7-M Architecture Reference Manual*, ARM DDI 0403E.b: A2.3.1 (the
//! PC-writing pseudocode, `BranchWritePC`, `BXWritePC`, `ALUWritePC`,
//! `LoadWritePC`), A7.3 (`IT` and `ConditionPassed`), A7.4.2 (`Shift_C`),
//! A7.7 (per-instruction pseudocode); `exec.rs` for every cycle count. No
//! emulator source of any licence was consulted (`ROADMAP.md` §1).

use alloc::vec::Vec;

use crate::core::value::Width;
use crate::ir::{
    AccessKind, Align, Block, BlockBuilder, Cond as IrCond, Const, Endian, InsnStart, MemOp,
    MemSpace, Opcode, RegSlot, Sign, Temp, Type,
};

use super::Arch;
use super::exec::{needs_dsp, suppress_flags};
#[cfg(feature = "cpu-arm-v7m-fp")]
use super::fpisa::{FpInsn, UnaryOp};
use super::helpers;
use super::isa::{
    BarrierOp, BitfieldOp, Cond, DpOp, DualMulOp, ExtendOp, HalfMulOp, HintOp, Insn, MemOffset,
    MiscOp, Operand, Shift, ShiftType, Size, decode_for, is_32bit,
};

/// The most guest instructions one block covers.
///
/// A bound on how long a safe point can wait, as every frontend's is; and the
/// interrupt latency a block adds is nothing, because the host leaves a block
/// at the first boundary at which the interpreter would have taken one.
pub const MAX_INSNS: usize = 32;

/// The slot `R<n>` lives in.
#[must_use]
pub const fn reg_slot(n: u8) -> RegSlot {
    RegSlot(n as u16)
}

/// The program counter, named at a block's exits.
pub const PC: RegSlot = RegSlot(15);
/// `APSR.N`.
pub const N: RegSlot = RegSlot(16);
/// `APSR.Z`.
pub const Z: RegSlot = RegSlot(17);
/// `APSR.C`.
pub const C: RegSlot = RegSlot(18);
/// `APSR.V`.
pub const V: RegSlot = RegSlot(19);
/// `ITSTATE`, gathered into one byte.
pub const IT: RegSlot = RegSlot(20);
/// The target a deferred exit hands `BXWritePC`.
pub const TARGET: RegSlot = RegSlot(21);
/// The slot of `S0`; `S<n>` is `n` past it.
pub const S0: u16 = 22;
/// `FPSCR`.
pub const FPSCR: RegSlot = RegSlot(54);
/// `APSR.Q`, one bit.
pub const Q: RegSlot = RegSlot(55);
/// `APSR.GE[3:0]`, in the low four bits.
pub const GE: RegSlot = RegSlot(56);
/// How many slots there are.
pub const SLOT_COUNT: u16 = 57;

/// The slot `S<n>` lives in.
#[must_use]
pub const fn s_slot(n: u8) -> RegSlot {
    RegSlot(S0 + (n & 31) as u16)
}

/// The flag slots in `NZCV` order.
const FLAG_SLOTS: [RegSlot; 4] = [N, Z, C, V];

/// The high bits that make a boundary's `next_pc` a marker rather than an
/// address: a guest address is thirty-two bits.
const MARKER: u64 = 1 << 62;

/// The `next_pc` of a deferred exit from an instruction `width` bytes long:
/// the engine owes it `BXWritePC` of the [`TARGET`] slot (module docs).
#[must_use]
pub const fn deferred(width: u32) -> u64 {
    MARKER | width as u64
}

/// The `next_pc` of a declined exit: the instruction at the boundary's `pc`
/// has not started, and the interpreter is to execute it.
pub const DECLINED: u64 = MARKER | (1 << 61);

/// Whether a boundary's `next_pc` is a deferred exit's, and if so the
/// instruction's width.
#[must_use]
pub const fn deferred_width(next_pc: u64) -> Option<u32> {
    if next_pc & MARKER != 0 && next_pc != DECLINED {
        Some((next_pc & 0xff) as u32)
    } else {
        None
    }
}

/// Whether a boundary is an exit at which the instruction before it is
/// complete — the only kind at which a block simply goes on to its
/// successor.
#[must_use]
pub const fn is_exit(mark: &InsnStart) -> bool {
    mark.next_pc == mark.pc
}

/// What [`Lifted::declined`] says of an `ISB`, which the engine follows by
/// emptying its cache: the architecture's point at which code another master
/// wrote becomes what executes (DDI 0403E.b A3.7.3).
pub const ISB: &str = "ISB";

/// The page a block never leaves — four kilobytes, which is what the fetch
/// path's checks (`Exec::fetch_allowed_page`) and the block cache's
/// self-modifying-code filter both count in.
pub const PAGE: u32 = 0x1000;

/// The cache key: `ITSTATE` at entry and whether floating-point
/// instructions may be lifted ([`Lifted`]'s `fp_ready`, which the engine
/// reads off the core's state), beside a version this frontend bumps when
/// what it emits for the same bytes changes shape.
#[must_use]
pub const fn key(itstate: u8, fp_ready: bool) -> u64 {
    (2 << 32) | ((fp_ready as u64) << 8) | itstate as u64
}

/// Whether a block under `key` may lift floating-point instructions.
#[must_use]
pub const fn key_fp_ready(key: u64) -> bool {
    key & (1 << 8) != 0
}

/// What the lifter may assume about where its blocks will run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Features {
    /// The configured architecture: blocks are lifted for ARMv7-M only.
    pub arch: Arch,
    /// The DSP extension is present, so its encodings are lifted; without
    /// it they are the interpreter's UNDEFINED.
    pub dsp: bool,
    /// Whether `UDIV` and `SDIV` are lifted. The IR has a divide and its
    /// interpreter runs one, but a host backend may not lower it, and a block
    /// it refuses runs whole on the IR interpreter — so an engine with such a
    /// backend asks for divides to be left to the instruction interpreter and
    /// keeps the rest of the block native.
    pub divide: bool,
    /// The part has a floating-point unit, so its instructions are lifted
    /// where the state allows ([`key`]).
    pub fp: bool,
    /// And it is an FPv5 unit, so `VSEL`, `VMAXNM`/`VMINNM`, `VCVTA/N/P/M`
    /// and `VRINT*` exist.
    pub fp_v5: bool,
    /// Whether pure helper calls are lifted — the floating-point arithmetic
    /// and most of the DSP extension. For the same reason as
    /// [`Features::divide`]: a host backend that does not lower them would
    /// run every block holding one on the IR interpreter.
    pub helpers: bool,
}

impl Features {
    /// What a part with this architecture and DSP extension lifts, divides
    /// and helpers included, and no floating point.
    #[must_use]
    pub const fn new(arch: Arch, dsp: bool) -> Features {
        Features {
            arch,
            dsp,
            divide: true,
            fp: false,
            fp_v5: false,
            helpers: true,
        }
    }

    /// The same, with divides lifted or not.
    #[must_use]
    pub const fn with_divide(mut self, divide: bool) -> Features {
        self.divide = divide;
        self
    }

    /// The same, with a floating-point unit (`fp`), of FPv5 (`v5`).
    #[must_use]
    pub const fn with_fp(mut self, fp: bool, v5: bool) -> Features {
        self.fp = fp;
        self.fp_v5 = fp && v5;
        self
    }

    /// The same, with pure helper calls lifted or not.
    #[must_use]
    pub const fn with_helpers(mut self, helpers: bool) -> Features {
        self.helpers = helpers;
        self
    }
}

/// Where the lifter reads instruction halfwords from.
pub trait InsnSource {
    /// The halfword at `addr`, as an instruction fetch would read it, or
    /// `None` where there is nothing a fetch could read.
    fn half(&mut self, addr: u32) -> Option<u16>;
}

/// A lifted block, or the reason the first instruction could not be.
#[derive(Debug)]
#[non_exhaustive]
pub struct Lifted {
    /// The block.
    pub block: Block,
    /// Guest instructions covered — zero when the first was declined.
    pub insns: usize,
    /// Why the instruction the block stopped in front of was declined, when
    /// it stopped in front of one: its mnemonic, or what about the state
    /// refused it.
    pub declined: Option<&'static str>,
}

/// Lift the block at `pc`, which starts with `ITSTATE` equal to `itstate`.
///
/// `fp_ready` says the floating-point unit is enabled for the code and owes
/// nothing before its next instruction — no `NOCP`, no lazy state
/// preservation pending, `CONTROL.FPCA` already what `ExecuteFPCheck` would
/// make it — so a floating-point instruction is its arithmetic and nothing
/// else. Where it is not, the block stops in front of the first one and the
/// interpreter does all of that.
pub fn lift<S: InsnSource>(
    features: Features,
    pc: u32,
    itstate: u8,
    fp_ready: bool,
    src: &mut S,
    max: usize,
) -> Lifted {
    let mut l = Lifter::new(features, pc, itstate, fp_ready);
    let mut at = pc;
    let mut insns = 0usize;
    let mut declined = None;
    let page = pc & !(PAGE - 1);
    loop {
        if insns >= max.min(MAX_INSNS) {
            break;
        }
        let Some(first) = src.half(at) else {
            declined = Some("unreadable");
            break;
        };
        let wide = is_32bit(first);
        let width = if wide { 4 } else { 2 };
        // Never across the page: the fetch checks the engine makes at a
        // block's entry are for this page and no other.
        if (at & (PAGE - 1)) + width > PAGE || at & !(PAGE - 1) != page {
            break;
        }
        let second = if wide {
            match src.half(at.wrapping_add(2)) {
                Some(h) => h,
                None => {
                    declined = Some("unreadable");
                    break;
                }
            }
        } else {
            0
        };
        let mut insn = decode_for(features.arch, first, second);
        if !wide && l.it != 0 {
            insn = suppress_flags(insn);
        }
        if let Some(why) = l.refuses(insn) {
            declined = Some(why);
            break;
        }
        insns += 1;
        let flow = l.insn(insn, at, width);
        at = at.wrapping_add(width);
        if flow == Flow::Ended {
            return Lifted {
                block: l.finish_ended(),
                insns,
                declined: None,
            };
        }
    }
    Lifted {
        block: l.finish(at),
        insns,
        declined,
    }
}

/// Whether an instruction left the block running or ended it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    Ended,
}

/// A data access's alignment rule, in the [`Align`] a [`MemOp`] carries.
///
/// * [`Align::None`] — never checked: a byte, or the second word of an
///   access whose first was checked.
/// * [`Align::Split`] — the architecture's unaligned support: made a byte at
///   a time when unaligned, unless `CCR.UNALIGN_TRP` makes it a UsageFault
///   (DDI 0403E.b A3.2.1).
/// * [`Align::Fault`] — always a UsageFault when unaligned: `LDRD`/`STRD`,
///   `LDM`/`STM` and `TBH` (A3.2.1's list).
#[derive(Debug, Clone, Copy)]
enum Check {
    Never,
    Ccr,
    Always,
}

impl Check {
    const fn align(self) -> Align {
        match self {
            Check::Never => Align::None,
            Check::Ccr => Align::Split,
            Check::Always => Align::Fault,
        }
    }
}

/// What a [`MemOp`] says about its alignment check, for the host: `None` for
/// none, `Some(always)` otherwise (`Check`).
#[must_use]
pub const fn alignment_check(mem: &MemOp) -> Option<bool> {
    match mem.align {
        Align::Split => Some(false),
        Align::Fault => Some(true),
        _ => None,
    }
}

/// `ITAdvance()` (DDI 0403E.b A7.3.2), as `State::it_advance` computes it.
const fn it_advance(it: u8) -> u8 {
    if it & 0b111 == 0 {
        0
    } else {
        (it & 0b1110_0000) | ((it << 1) & 0b0001_1111)
    }
}

/// Which temporary holds each of the state the floating-point and DSP
/// instructions add, where one does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ext {
    s: [Option<Temp>; 32],
    fpscr: Option<Temp>,
    q: Option<Temp>,
    ge: Option<Temp>,
}

impl Ext {
    const NONE: Ext = Ext {
        s: [None; 32],
        fpscr: None,
        q: None,
        ge: None,
    };
}

struct Lifter {
    features: Features,
    b: BlockBuilder,
    /// Which temporary holds each of `R0`–`R14`, where one does.
    r: [Option<Temp>; 15],
    /// Which temporary holds each of `N`, `Z`, `C`, `V`.
    flags: [Option<Temp>; 4],
    /// The same for `S0`–`S31`, `FPSCR`, `Q` and `GE`.
    ext: Ext,
    /// Floating-point instructions may be lifted ([`lift`]).
    #[cfg_attr(not(feature = "cpu-arm-v7m-fp"), allow(dead_code))]
    fp_ready: bool,
    /// `ITSTATE` at the boundary being lifted.
    it: u8,
    /// The block's entry, and `ITSTATE` there: the half of its key a block
    /// can move.
    entry_pc: u32,
    entry_it: u8,
    /// The temporary [`IT`] is bound to, once the block has moved it.
    it_temp: Option<Temp>,
    /// Ticks charged so far on the path being lifted.
    ticks: u64,
}

/// What [`Lifter::select`] needs from before a conditional instruction.
struct Saved {
    r: [Option<Temp>; 15],
    flags: [Option<Temp>; 4],
    ext: Ext,
}

impl Lifter {
    fn new(features: Features, pc: u32, itstate: u8, fp_ready: bool) -> Lifter {
        Lifter {
            features,
            b: BlockBuilder::new(u64::from(pc), key(itstate, fp_ready)),
            r: [None; 15],
            flags: [None; 4],
            ext: Ext::NONE,
            fp_ready,
            it: itstate,
            entry_it: itstate,
            entry_pc: pc,
            it_temp: None,
            ticks: 0,
        }
    }

    /// Why `insn` is not lifted at this boundary, or `None` when it is.
    fn refuses(&self, insn: Insn) -> Option<&'static str> {
        if self.features.arch != Arch::V7m {
            return Some("not ARMv7-M");
        }
        // Absent, a DSP encoding is the interpreter's UNDEFINED.
        if needs_dsp(insn) && !self.features.dsp {
            return Some("DSP");
        }
        if !self.features.helpers && Self::calls_helper(insn) {
            return Some("a helper the backend does not call");
        }
        Some(match insn {
            Insn::DataProc { .. }
            | Insn::ShiftReg { .. }
            | Insn::Adr { .. }
            | Insn::MovImm16 { .. }
            | Insn::Branch { .. }
            | Insn::BranchLink { .. }
            | Insn::Bx { .. }
            | Insn::Blx { .. }
            | Insn::Cbz { .. }
            | Insn::TableBranch { .. }
            | Insn::LoadLiteral { .. }
            | Insn::LoadStoreDual { .. }
            | Insn::Mul { .. }
            | Insn::MulLong { .. }
            | Insn::Misc { .. }
            | Insn::Bitfield { .. } => return None,
            Insn::It { .. } if self.it == 0 => return None,
            Insn::It { .. } => "IT inside IT",
            Insn::LoadStore { unpriv: false, .. } => return None,
            Insn::LoadStore { .. } => "LDRT/STRT",
            Insn::LoadStoreMultiple { list, .. } if list != 0 => return None,
            Insn::LoadStoreMultiple { .. } => "LDM/STM with no registers",
            Insn::Div { .. } if self.features.divide => return None,
            Insn::Div { .. } => "UDIV/SDIV",
            Insn::Extend { .. }
            | Insn::Simd { .. }
            | Insn::SatQ { .. }
            | Insn::Sat { .. }
            | Insn::HalfMul { .. }
            | Insn::DualMul { .. }
            | Insn::Sel { .. }
            | Insn::Usad { .. }
            | Insn::Pkh { .. } => return None,
            #[cfg(feature = "cpu-arm-v7m-fp")]
            Insn::Fp(f) => return self.refuses_fp(f),
            Insn::Hint {
                op: HintOp::Nop | HintOp::Yield | HintOp::Dbg(_) | HintOp::Preload,
            } => return None,
            Insn::Hint { .. } => "WFI/WFE/SEV",
            Insn::Mrs { .. } => "MRS",
            Insn::Msr { .. } => "MSR",
            Insn::Cps { .. } => "CPS",
            Insn::Barrier {
                op: BarrierOp::Isb, ..
            } => ISB,
            Insn::Barrier { .. } => "barrier",
            Insn::Bkpt { .. } => "BKPT",
            Insn::Svc { .. } => "SVC",
            Insn::LoadStoreExclusive { .. } | Insn::ClearExclusive => "exclusive",
            Insn::Coproc { .. } => "coprocessor",
            _ => "other",
        })
    }

    /// Whether lifting `insn` calls a helper (`super::helpers`).
    fn calls_helper(insn: Insn) -> bool {
        match insn {
            Insn::Simd { .. }
            | Insn::SatQ { .. }
            | Insn::Sat { .. }
            | Insn::HalfMul { .. }
            | Insn::DualMul { .. }
            | Insn::Sel { .. }
            | Insn::Usad { .. } => true,
            Insn::Extend { op, .. } => matches!(op, ExtendOp::Sxtb16 | ExtendOp::Uxtb16),
            #[cfg(feature = "cpu-arm-v7m-fp")]
            Insn::Fp(f) => fp_calls_helper(f),
            _ => false,
        }
    }

    /// Why a floating-point instruction is not lifted here, or `None`.
    ///
    /// Everything `ExecuteFPCheck` might do is the interpreter's: a block
    /// lifted while the unit is disabled, or a lazy push is owed, or
    /// `CONTROL.FPCA` is still to be set, stops in front of the first one
    /// (`fp_ready`, part of the cache key). An FPv5 encoding on an FPv4 part
    /// is the interpreter's UNDEFINED, and the system registers but `FPSCR`
    /// are its too.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn refuses_fp(&self, f: FpInsn) -> Option<&'static str> {
        if !self.features.fp {
            return Some("floating point absent");
        }
        if !self.fp_ready {
            return Some("floating point not ready");
        }
        if f.needs_v5() && !self.features.fp_v5 {
            return Some("FPv5");
        }
        match f {
            FpInsn::Sys { reg, .. } if reg != 1 => Some("VMRS/VMSR of an ID register"),
            FpInsn::Multi { count: 0, .. } => Some("VLDM/VSTM of nothing"),
            _ => None,
        }
    }

    // -- constants and registers ------------------------------------------

    fn k32(&mut self, value: u32) -> Temp {
        self.b.imm(Type::I32, Const::Int(u128::from(value)))
    }

    fn k64(&mut self, value: u64) -> Temp {
        self.b.imm(Type::I64, Const::Int(u128::from(value)))
    }

    fn bit(&mut self, value: bool) -> Temp {
        self.b.imm(Type::I1, Const::Int(u128::from(value)))
    }

    /// `R<n>` as the instruction at `pc` reads it: the PC reads as the
    /// instruction's address plus four in both widths (DDI 0403E.b A5.1.2).
    fn reg(&mut self, n: u8, pc: u32) -> Temp {
        let n = n & 0xf;
        if n == 15 {
            return self.k32(pc.wrapping_add(4));
        }
        match self.r[usize::from(n)] {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I32, reg_slot(n));
                self.r[usize::from(n)] = Some(t);
                t
            }
        }
    }

    /// Bind `R<n>` (`n` below fifteen) to `t`.
    fn set_reg(&mut self, n: u8, t: Temp) {
        let n = n & 0xf;
        // `Exec::set_reg` drops a write of the PC that reaches it: every PC
        // write this architecture defines goes through a branch instead.
        if n != 15 {
            self.r[usize::from(n)] = Some(t);
        }
    }

    fn flag(&mut self, i: usize) -> Temp {
        match self.flags[i] {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I1, FLAG_SLOTS[i]);
                self.flags[i] = Some(t);
                t
            }
        }
    }

    fn set_nz(&mut self, result: Temp) {
        let zero = self.k32(0);
        let n = self.b.setcond(IrCond::LtS, Type::I32, result, zero);
        let z = self.b.setcond(IrCond::Eq, Type::I32, result, zero);
        self.flags[0] = Some(n);
        self.flags[1] = Some(z);
    }

    /// `S<n>`.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn s(&mut self, n: u8) -> Temp {
        let i = usize::from(n & 31);
        match self.ext.s[i] {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I32, s_slot(n));
                self.ext.s[i] = Some(t);
                t
            }
        }
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn set_s(&mut self, n: u8, t: Temp) {
        self.ext.s[usize::from(n & 31)] = Some(t);
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn fpscr(&mut self) -> Temp {
        match self.ext.fpscr {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I32, FPSCR);
                self.ext.fpscr = Some(t);
                t
            }
        }
    }

    fn q(&mut self) -> Temp {
        match self.ext.q {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I1, Q);
                self.ext.q = Some(t);
                t
            }
        }
    }

    /// `Q` with `saturated` folded in: the flag is sticky.
    fn or_q(&mut self, saturated: Temp) {
        let q = self.q();
        self.ext.q = Some(self.b.binary(Opcode::OR, Type::I1, q, saturated));
    }

    fn ge(&mut self) -> Temp {
        match self.ext.ge {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I32, GE);
                self.ext.ge = Some(t);
                t
            }
        }
    }

    /// Bind [`IT`] to `it`, if that is a change.
    fn set_it(&mut self, it: u8) {
        if it != self.it {
            let t = self.b.imm(Type::I32, Const::Int(u128::from(it)));
            self.it_temp = Some(t);
            self.it = it;
        }
    }

    // -- arithmetic ---------------------------------------------------------

    fn bin(&mut self, op: Opcode, a: Temp, b: Temp) -> Temp {
        self.b.binary(op, Type::I32, a, b)
    }

    fn not(&mut self, a: Temp) -> Temp {
        self.b.unary(Opcode::NOT, Type::I32, a)
    }

    fn shl_k(&mut self, a: Temp, by: u32) -> Temp {
        if by == 0 {
            return a;
        }
        let k = self.k32(by);
        self.bin(Opcode::SHL, a, k)
    }

    fn shr_k(&mut self, a: Temp, by: u32) -> Temp {
        if by == 0 {
            return a;
        }
        let k = self.k32(by);
        self.bin(Opcode::SHR, a, k)
    }

    fn sar_k(&mut self, a: Temp, by: u32) -> Temp {
        if by == 0 {
            return a;
        }
        let k = self.k32(by);
        self.bin(Opcode::SAR, a, k)
    }

    fn and_k(&mut self, a: Temp, mask: u32) -> Temp {
        let k = self.k32(mask);
        self.bin(Opcode::AND, a, k)
    }

    fn add_k(&mut self, a: Temp, k: u32) -> Temp {
        if k == 0 {
            return a;
        }
        let k = self.k32(k);
        self.bin(Opcode::ADD, a, k)
    }

    /// Bit `k` of `v`, as one bit.
    fn bit_of(&mut self, v: Temp, k: u32) -> Temp {
        let m = self.and_k(v, 1 << (k & 31));
        let zero = self.k32(0);
        self.b.setcond(IrCond::Ne, Type::I32, m, zero)
    }

    /// Bit `k` of `v` for a `k` held in a temporary below thirty-two.
    fn bit_at(&mut self, v: Temp, k: Temp) -> Temp {
        let shifted = self.bin(Opcode::SHR, v, k);
        let m = self.and_k(shifted, 1);
        let zero = self.k32(0);
        self.b.setcond(IrCond::Ne, Type::I32, m, zero)
    }

    fn select(&mut self, ty: Type, cond: Temp, then: Temp, other: Temp) -> Temp {
        self.b.emit(Opcode::MOVCOND, ty, &[cond, then, other])
    }

    /// `Shift_C` by a constant (DDI 0403E.b A7.4.2), as `exec::shift_imm`.
    /// The carry is computed only where `carry` asks for it.
    fn shift_imm(&mut self, shift: Shift, v: Temp, carry: bool) -> (Temp, Option<Temp>) {
        let amount = u32::from(shift.amount);
        match shift.ty {
            ShiftType::Rrx => {
                let cin = self.flag(2);
                let wide = self.b.unary(Opcode::EXT_Z, Type::I32, cin);
                let top = self.shl_k(wide, 31);
                let low = self.shr_k(v, 1);
                let result = self.bin(Opcode::OR, top, low);
                let c = carry.then(|| self.bit_of(v, 0));
                (result, c)
            }
            ShiftType::Lsl if amount == 0 => {
                let c = carry.then(|| self.flag(2));
                (v, c)
            }
            ShiftType::Lsl => {
                if amount >= 32 {
                    let zero = self.k32(0);
                    let c = carry.then(|| {
                        if amount == 32 {
                            self.bit_of(v, 0)
                        } else {
                            self.bit(false)
                        }
                    });
                    return (zero, c);
                }
                let c = carry.then(|| self.bit_of(v, 32 - amount));
                (self.shl_k(v, amount), c)
            }
            ShiftType::Lsr => {
                if amount >= 32 {
                    let zero = self.k32(0);
                    let c = carry.then(|| {
                        if amount == 32 {
                            self.bit_of(v, 31)
                        } else {
                            self.bit(false)
                        }
                    });
                    return (zero, c);
                }
                let c = carry.then(|| self.bit_of(v, amount - 1));
                (self.shr_k(v, amount), c)
            }
            ShiftType::Asr => {
                let by = amount.min(32);
                let c = carry.then(|| self.bit_of(v, by - 1));
                (self.sar_k(v, by.min(31)), c)
            }
            ShiftType::Ror => {
                let low = amount & 31;
                if low == 0 {
                    let c = carry.then(|| self.bit_of(v, 31));
                    return (v, c);
                }
                let c = carry.then(|| self.bit_of(v, low - 1));
                let k = self.k32(low);
                (self.bin(Opcode::ROTR, v, k), c)
            }
        }
    }

    /// `Shift_C` by a register's bottom byte, as `exec::shift_reg`.
    ///
    /// Every out-of-range case is selected rather than left to the shift op:
    /// the IR leaves a shift by the width or more undefined, and the
    /// architecture defines all of them.
    fn shift_reg(&mut self, ty: ShiftType, v: Temp, amount: Temp) -> (Temp, Temp) {
        let cin = self.flag(2);
        let zero = self.k32(0);
        let k32 = self.k32(32);
        let low = self.and_k(amount, 31);
        let is_zero = self.b.setcond(IrCond::Eq, Type::I32, amount, zero);
        let (result, c) = match ty {
            ShiftType::Lsl => {
                let shifted = self.bin(Opcode::SHL, v, low);
                let big = self.b.setcond(IrCond::GeU, Type::I32, amount, k32);
                let result = self.select(Type::I32, big, zero, shifted);
                // Bit 32 - amount, for an amount of one to thirty-two.
                let at = self.bin(Opcode::SUB, k32, amount);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                let past = self.b.setcond(IrCond::GtU, Type::I32, amount, k32);
                let no = self.bit(false);
                let c = self.select(Type::I1, past, no, c);
                (result, c)
            }
            ShiftType::Lsr => {
                let shifted = self.bin(Opcode::SHR, v, low);
                let big = self.b.setcond(IrCond::GeU, Type::I32, amount, k32);
                let result = self.select(Type::I32, big, zero, shifted);
                let one = self.k32(1);
                let at = self.bin(Opcode::SUB, amount, one);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                let past = self.b.setcond(IrCond::GtU, Type::I32, amount, k32);
                let no = self.bit(false);
                let c = self.select(Type::I1, past, no, c);
                (result, c)
            }
            ShiftType::Asr => {
                let big = self.b.setcond(IrCond::GeU, Type::I32, amount, k32);
                let k31 = self.k32(31);
                let by = self.select(Type::I32, big, k31, amount);
                let result = self.bin(Opcode::SAR, v, by);
                // Bit amount - 1, which is bit 31 once the amount is past it.
                let one = self.k32(1);
                let at = self.select(Type::I32, big, k32, amount);
                let at = self.bin(Opcode::SUB, at, one);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                (result, c)
            }
            // `RRX` has no register form; `DecodeRegShift` never makes one.
            ShiftType::Ror | ShiftType::Rrx => {
                let result = self.bin(Opcode::ROTR, v, low);
                // Bit (amount - 1) mod 32: bit 31 for a multiple of 32.
                let one = self.k32(1);
                let at = self.bin(Opcode::SUB, low, one);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                (result, c)
            }
        };
        let result = self.select(Type::I32, is_zero, v, result);
        let c = self.select(Type::I1, is_zero, cin, c);
        (result, c)
    }

    /// `AddWithCarry(a, b, carry)` with its carry and overflow, as
    /// `exec::alu`'s `add` — the carry from unsigned comparisons rather than
    /// [`Opcode::ADDC`], which `jit::x86` refuses (`cpu::arm::a64::lift` has
    /// the argument).
    fn add_with_carry(&mut self, a: Temp, b: Temp, carry: Option<Temp>) -> (Temp, Temp, Temp) {
        let t = self.bin(Opcode::ADD, a, b);
        let (sum, c) = match carry {
            None => {
                let c = self.b.setcond(IrCond::LtU, Type::I32, t, a);
                (t, c)
            }
            Some(cin) => {
                let c1 = self.b.setcond(IrCond::LtU, Type::I32, t, a);
                let wide = self.b.unary(Opcode::EXT_Z, Type::I32, cin);
                let s = self.bin(Opcode::ADD, t, wide);
                let c2 = self.b.setcond(IrCond::LtU, Type::I32, s, t);
                let c = self.b.binary(Opcode::OR, Type::I1, c1, c2);
                (s, c)
            }
        };
        // `(a ^ sum) & (b ^ sum)` at the sign bit: both operands differ in
        // sign from the result.
        let x = self.bin(Opcode::XOR, a, sum);
        let y = self.bin(Opcode::XOR, b, sum);
        let both = self.bin(Opcode::AND, x, y);
        let zero = self.k32(0);
        let v = self.b.setcond(IrCond::LtS, Type::I32, both, zero);
        (sum, c, v)
    }

    /// `AddWithCarry(a, NOT(b), 1)`: the carry is "no borrow", `a >=u b`.
    fn sub(&mut self, a: Temp, b: Temp) -> (Temp, Temp, Temp) {
        let r = self.bin(Opcode::SUB, a, b);
        let c = self.b.setcond(IrCond::GeU, Type::I32, a, b);
        let x = self.bin(Opcode::XOR, a, b);
        let y = self.bin(Opcode::XOR, a, r);
        let both = self.bin(Opcode::AND, x, y);
        let zero = self.k32(0);
        let v = self.b.setcond(IrCond::LtS, Type::I32, both, zero);
        (r, c, v)
    }

    /// Whether an ARM condition holds, as one bit; `None` for *always*.
    fn cond_holds(&mut self, cond: Cond) -> Option<Temp> {
        let invert = cond.0 & 1 == 1 && cond.0 != 0b1111;
        let base = match (cond.0 >> 1) & 7 {
            0 => self.flag(1),
            1 => self.flag(2),
            2 => self.flag(0),
            3 => self.flag(3),
            4 => {
                let c = self.flag(2);
                let z = self.flag(1);
                self.b.emit(Opcode::ANDC, Type::I1, &[c, z])
            }
            5 => {
                let n = self.flag(0);
                let v = self.flag(3);
                let differ = self.b.binary(Opcode::XOR, Type::I1, n, v);
                self.b.unary(Opcode::NOT, Type::I1, differ)
            }
            6 => {
                let n = self.flag(0);
                let v = self.flag(3);
                let z = self.flag(1);
                let differ = self.b.binary(Opcode::XOR, Type::I1, n, v);
                let same = self.b.unary(Opcode::NOT, Type::I1, differ);
                self.b.emit(Opcode::ANDC, Type::I1, &[same, z])
            }
            _ => return None,
        };
        Some(if invert {
            self.b.unary(Opcode::NOT, Type::I1, base)
        } else {
            base
        })
    }

    // -- boundaries and exits ---------------------------------------------

    /// The state the temporaries shadow, in slot order.
    fn live(&self) -> Vec<(RegSlot, Temp)> {
        let mut live = Vec::new();
        for (n, t) in self.r.iter().enumerate() {
            if let Some(t) = t {
                live.push((reg_slot(n as u8), *t));
            }
        }
        for (i, t) in self.flags.iter().enumerate() {
            if let Some(t) = t {
                live.push((FLAG_SLOTS[i], *t));
            }
        }
        if let Some(t) = self.it_temp {
            live.push((IT, t));
        }
        for (n, t) in self.ext.s.iter().enumerate() {
            if let Some(t) = t {
                live.push((s_slot(n as u8), *t));
            }
        }
        for (slot, t) in [(FPSCR, self.ext.fpscr), (Q, self.ext.q), (GE, self.ext.ge)] {
            if let Some(t) = t {
                live.push((slot, t));
            }
        }
        live
    }

    fn boundary(&mut self, pc: u64, next_pc: u64, extra: &[(RegSlot, Temp)]) {
        let mut live = self.live();
        live.extend_from_slice(extra);
        live.sort_by_key(|(slot, _)| *slot);
        self.b.insn_start(InsnStart {
            pc,
            next_pc,
            ticks: self.ticks,
            live,
        });
    }

    /// End the path being lifted: the exit boundary, carrying the PC, then
    /// the terminator.
    fn exit(&mut self, pc: Temp, at: u64) {
        self.boundary(at, at, &[(PC, pc)]);
        self.b.exit_tb();
    }

    /// End the path at a constant PC.
    ///
    /// Back to the block's own entry with the `ITSTATE` it was lifted under
    /// — which, `fp_ready` being the run's, is the key it was lifted under —
    /// the terminator is a `goto_tb` naming the entry rather than an
    /// `exit_tb`: the one exit whose successor is known to be this block,
    /// which a host backend may then take without a call
    /// (`jit::FastMem::links`). The exit boundary still carries the PC, so
    /// what reaches the slots is the same either way.
    fn exit_to(&mut self, target: u32) {
        let pc = self.k32(target);
        if target == self.entry_pc && self.it == self.entry_it {
            self.boundary(u64::from(target), u64::from(target), &[(PC, pc)]);
            self.b.emit_raw(
                Opcode::GOTO_TB,
                Type::I64,
                None,
                None,
                &[],
                Some(Const::Int(u128::from(target))),
                None,
                0,
            );
            return;
        }
        self.exit(pc, u64::from(target));
    }

    /// Leave the block, inline, when `cond` is true: `body` lifts the path
    /// that leaves, which must end in an exit, and the block carries on with
    /// what it held before `body` ran.
    fn side_exit(&mut self, cond: Temp, body: impl FnOnce(&mut Lifter)) {
        let stay = self.b.unary(Opcode::NOT, Type::I1, cond);
        let over = self
            .b
            .emit_raw(Opcode::BRCOND, Type::I1, None, None, &[stay], None, None, 0);
        let saved = (self.r, self.flags, self.it, self.it_temp, self.ext);
        body(self);
        // Not `ticks`: the column is the charges *ahead of* a boundary in the
        // block's order (`InsnStart::ticks`), and the verifier holds it
        // monotone along that order, so a charge on the path that left is
        // counted by every boundary after it. It is static bookkeeping; the
        // count the guest sees is the host's.
        (self.r, self.flags, self.it, self.it_temp, self.ext) = saved;
        let after = self.b.next_index() as u32;
        self.b.patch_aux(over, after);
    }

    /// The exit an interworking write of the PC takes: an ordinary Thumb
    /// address is branched to here, anything else — bit zero clear, or an
    /// address in the top sixteenth where `EXC_RETURN` lives — is left to
    /// `BXWritePC` (module docs). `it_before` is `ITSTATE` as the
    /// instruction found it, which is what the deferred exit publishes.
    fn interwork(&mut self, target: Temp, pc: u32, width: u32, it_before: u8) {
        let low = self.and_k(target, 1);
        let zero = self.k32(0);
        let arm = self.b.setcond(IrCond::Eq, Type::I32, low, zero);
        let top = self.k32(0xf000_0000);
        let high = self.b.setcond(IrCond::GeU, Type::I32, target, top);
        let odd = self.b.binary(Opcode::OR, Type::I1, arm, high);
        self.side_exit(odd, |l| {
            l.set_it(it_before);
            let here = l.k32(pc);
            l.boundary(
                u64::from(pc),
                deferred(width),
                &[(PC, here), (TARGET, target)],
            );
            l.b.exit_tb();
        });
        let it_after = it_advance(it_before);
        self.set_it(it_after);
        self.ticks += 2;
        self.b.charge(2);
        let pcv = self.and_k(target, !1);
        self.exit(pcv, u64::from(pc));
    }

    /// A branch to a constant target: `BranchWritePC`'s two cycles, and out.
    fn branch_to(&mut self, target: u32) {
        self.ticks += 2;
        self.b.charge(2);
        self.exit_to(target & !1);
    }

    /// Close a block that ran off its end — the instruction limit, the page,
    /// or an instruction declined — at `pc`.
    fn finish(mut self, pc: u32) -> Block {
        self.exit_to(pc);
        crate::ir::hoist_slot_reads(&self.b.finish())
    }

    /// Close a block whose last instruction ended it.
    fn finish_ended(self) -> Block {
        crate::ir::hoist_slot_reads(&self.b.finish())
    }

    // -- memory -----------------------------------------------------------

    fn memop(size: Size, kind: AccessKind, check: Check) -> MemOp {
        MemOp {
            size: match size {
                Size::Byte => Width::U8,
                Size::Half => Width::U16,
                Size::Word => Width::U32,
            },
            sign: Sign::Unsigned,
            space: MemSpace::MEM,
            seg: None,
            endian: Endian::Little,
            align: check.align(),
            kind,
            // Every access spends a cycle and can fault: neither may be
            // removed because its value is unused.
            volatile: true,
        }
    }

    fn load(&mut self, addr: Temp, size: Size, check: Check) -> Temp {
        let mem = Self::memop(size, AccessKind::Load, check);
        self.b.load(Type::I32, addr, mem)
    }

    fn store(&mut self, addr: Temp, value: Temp, size: Size, check: Check) {
        let mem = Self::memop(size, AccessKind::Store, check);
        self.b.store(Type::I32, addr, value, mem);
    }

    /// Sign-extend a loaded value as `exec::extend` does.
    fn extend(&mut self, raw: Temp, size: Size, signed: bool) -> Temp {
        match (size, signed) {
            (Size::Byte, true) => {
                let up = self.shl_k(raw, 24);
                self.sar_k(up, 24)
            }
            (Size::Half, true) => {
                let up = self.shl_k(raw, 16);
                self.sar_k(up, 16)
            }
            _ => raw,
        }
    }

    // -- one instruction ----------------------------------------------------

    /// Whether `insn` only writes registers and flags and charges nothing
    /// beyond its own cycle, so that a condition can select its results
    /// rather than branch around it. An instruction with a cycle of its own
    /// to charge — a long multiply, the DSP multiplies, `VDIV` — charges it
    /// only when it executes, so it is branched around like an access.
    fn selectable(insn: Insn) -> bool {
        match insn {
            Insn::DataProc { op, rd, .. } => op.is_test() || rd & 0xf != 15,
            Insn::ShiftReg { .. }
            | Insn::Adr { .. }
            | Insn::MovImm16 { .. }
            | Insn::Mul { .. }
            | Insn::Misc { .. }
            | Insn::Bitfield { .. }
            | Insn::Extend { .. }
            | Insn::Simd { .. }
            | Insn::SatQ { .. }
            | Insn::Sat { .. }
            | Insn::Sel { .. }
            | Insn::Usad { .. }
            | Insn::Pkh { .. }
            | Insn::Hint { .. } => true,
            #[cfg(feature = "cpu-arm-v7m-fp")]
            Insn::Fp(f) => {
                !matches!(f, FpInsn::Mem { .. } | FpInsn::Multi { .. })
                    && crate::cpu::arm::v7m::fp::extra_cycles(f) == 0
            }
            _ => false,
        }
    }

    fn insn(&mut self, insn: Insn, pc: u32, width: u32) -> Flow {
        let next = pc.wrapping_add(width);
        self.boundary(u64::from(pc), u64::from(next), &[]);

        // A divide by zero is the one decision this subset cannot make at
        // lift time: `CCR.DIV_0_TRP` chooses between a fault and a zero.
        // Taken before anything of the instruction has happened, so the
        // interpreter executes all of it.
        if let Insn::Div { rm, .. } = insn {
            let b = self.reg(rm, pc);
            let zero = self.k32(0);
            let is_zero = self.b.setcond(IrCond::Eq, Type::I32, b, zero);
            self.side_exit(is_zero, |l| {
                let here = l.k32(pc);
                l.boundary(u64::from(pc), DECLINED, &[(PC, here)]);
                l.b.exit_tb();
            });
        }

        // `exec::execute_one`'s cycle, before anything else.
        self.ticks += 1;
        self.b.charge(1);

        let it_before = self.it;
        // The governing condition, as `execute_one` works it out: `AL`
        // outside an `IT` block but for a branch's own; inside one, the
        // block's, and a conditional branch must also pass its own.
        let it_cond = if it_before == 0 {
            None
        } else {
            self.cond_holds(Cond(it_before >> 4))
        };
        let own = match insn {
            Insn::Branch { cond: Some(c), .. } => self.cond_holds(c),
            _ => None,
        };
        let pass = match (it_cond, own) {
            (Some(a), Some(b)) => Some(self.b.binary(Opcode::AND, Type::I1, a, b)),
            (a, b) => a.or(b),
        };
        // `IT` sets `ITSTATE`; every other instruction advances it, executed
        // or skipped.
        let it_after = if matches!(insn, Insn::It { .. }) {
            it_before
        } else {
            it_advance(it_before)
        };

        let Some(pass) = pass else {
            return self.body(insn, pc, width, it_before, it_after);
        };

        // A conditional branch outside an `IT` block: the taken side leaves,
        // the block carries on along the other.
        if it_before == 0
            && let Insn::Branch { offset, .. } = insn
        {
            let target = pc.wrapping_add(4).wrapping_add(offset as u32);
            self.side_exit(pass, |l| l.branch_to(target));
            return Flow::Next;
        }

        if Self::selectable(insn) {
            let saved = Saved {
                r: self.r,
                flags: self.flags,
                ext: self.ext,
            };
            let flow = self.body(insn, pc, width, it_before, it_after);
            debug_assert_eq!(flow, Flow::Next);
            self.merge(pass, &saved);
            return flow;
        }

        // Skipped: the instruction's cycle is spent and `ITSTATE` moves on.
        let skip = self.b.unary(Opcode::NOT, Type::I1, pass);
        self.side_exit(skip, |l| {
            l.set_it(it_after);
            l.exit_to(next);
        });
        self.body(insn, pc, width, it_before, it_after)
    }

    /// After a selectable instruction under a condition: every slot it
    /// rebound takes the new value where the condition passed and the old one
    /// where it did not.
    fn merge(&mut self, pass: Temp, saved: &Saved) {
        for n in 0..15u8 {
            let i = usize::from(n);
            if self.r[i] != saved.r[i] {
                let new = self.r[i].expect("a rebound register has a binding");
                let old = match saved.r[i] {
                    Some(t) => t,
                    None => self.b.get_slot(Type::I32, reg_slot(n)),
                };
                let t = self.select(Type::I32, pass, new, old);
                self.r[i] = Some(t);
            }
        }
        for i in 0..4 {
            if self.flags[i] != saved.flags[i] {
                let new = self.flags[i].expect("a rebound flag has a binding");
                let old = match saved.flags[i] {
                    Some(t) => t,
                    None => self.b.get_slot(Type::I1, FLAG_SLOTS[i]),
                };
                let t = self.select(Type::I1, pass, new, old);
                self.flags[i] = Some(t);
            }
        }
        if self.ext == saved.ext {
            return;
        }
        for n in 0..32u8 {
            let i = usize::from(n);
            if self.ext.s[i] != saved.ext.s[i] {
                let new = self.ext.s[i].expect("a rebound register has a binding");
                let old = match saved.ext.s[i] {
                    Some(t) => t,
                    None => self.b.get_slot(Type::I32, s_slot(n)),
                };
                self.ext.s[i] = Some(self.select(Type::I32, pass, new, old));
            }
        }
        let pairs: [(RegSlot, Type, Option<Temp>, Option<Temp>); 3] = [
            (FPSCR, Type::I32, self.ext.fpscr, saved.ext.fpscr),
            (Q, Type::I1, self.ext.q, saved.ext.q),
            (GE, Type::I32, self.ext.ge, saved.ext.ge),
        ];
        for (slot, ty, now, before) in pairs {
            if now == before {
                continue;
            }
            let new = now.expect("a rebound slot has a binding");
            let old = match before {
                Some(t) => t,
                None => self.b.get_slot(ty, slot),
            };
            let t = self.select(ty, pass, new, old);
            match slot {
                FPSCR => self.ext.fpscr = Some(t),
                Q => self.ext.q = Some(t),
                _ => self.ext.ge = Some(t),
            }
        }
    }

    /// The instruction itself, once its condition has passed.
    #[allow(clippy::too_many_lines)] // One arm per instruction shape.
    fn body(&mut self, insn: Insn, pc: u32, width: u32, it_before: u8, it_after: u8) -> Flow {
        let next = pc.wrapping_add(width);
        // Everything that does not end the block leaves `ITSTATE` advanced;
        // what does end it decides for itself.
        let flow = match insn {
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => return self.data_proc(op, s, rd, rn, operand, pc, it_after),
            Insn::ShiftReg { ty, s, rd, rn, rm } => {
                let value = self.reg(rn, pc);
                let amount = self.reg(rm, pc);
                let amount = self.and_k(amount, 0xff);
                let (result, c) = self.shift_reg(ty, value, amount);
                self.set_reg(rd, result);
                if s {
                    self.set_nz(result);
                    self.flags[2] = Some(c);
                }
                Flow::Next
            }
            Insn::Adr { rd, imm, add } => {
                let base = pc.wrapping_add(4) & !3;
                let value = if add {
                    base.wrapping_add(imm)
                } else {
                    base.wrapping_sub(imm)
                };
                let t = self.k32(value);
                self.set_reg(rd, t);
                Flow::Next
            }
            Insn::MovImm16 { top, rd, imm } => {
                let t = if top {
                    let old = self.reg(rd, pc);
                    let low = self.and_k(old, 0xffff);
                    let high = self.k32(u32::from(imm) << 16);
                    self.bin(Opcode::OR, low, high)
                } else {
                    self.k32(u32::from(imm))
                };
                self.set_reg(rd, t);
                Flow::Next
            }
            Insn::Branch { offset, .. } => {
                let target = pc.wrapping_add(4).wrapping_add(offset as u32);
                self.set_it(it_after);
                self.branch_to(target);
                return Flow::Ended;
            }
            Insn::BranchLink { offset } => {
                let target = pc.wrapping_add(4).wrapping_add(offset as u32);
                let lr = self.k32(pc.wrapping_add(4) | 1);
                self.set_reg(14, lr);
                self.set_it(it_after);
                self.branch_to(target);
                return Flow::Ended;
            }
            Insn::Bx { rm } => {
                let target = self.reg(rm, pc);
                self.interwork(target, pc, width, it_before);
                return Flow::Ended;
            }
            Insn::Blx { rm } => {
                let target = self.reg(rm, pc);
                let lr = self.k32(pc.wrapping_add(2) | 1);
                self.set_reg(14, lr);
                self.interwork(target, pc, width, it_before);
                return Flow::Ended;
            }
            Insn::Cbz {
                nonzero,
                rn,
                offset,
            } => {
                let v = self.reg(rn, pc);
                let zero = self.k32(0);
                let cond = if nonzero { IrCond::Ne } else { IrCond::Eq };
                let taken = self.b.setcond(cond, Type::I32, v, zero);
                let target = pc.wrapping_add(4).wrapping_add(offset);
                self.set_it(it_after);
                self.side_exit(taken, |l| l.branch_to(target));
                Flow::Next
            }
            Insn::TableBranch { rn, rm, half } => {
                let base = self.reg(rn, pc);
                let index = self.reg(rm, pc);
                let offset = if half {
                    let twice = self.shl_k(index, 1);
                    let at = self.bin(Opcode::ADD, base, twice);
                    self.load(at, Size::Half, Check::Always)
                } else {
                    let at = self.bin(Opcode::ADD, base, index);
                    self.load(at, Size::Byte, Check::Never)
                };
                let twice = self.shl_k(offset, 1);
                let target = self.add_k(twice, pc.wrapping_add(4));
                self.set_it(it_after);
                self.ticks += 2;
                self.b.charge(2);
                let pcv = self.and_k(target, !1);
                self.exit(pcv, u64::from(pc));
                return Flow::Ended;
            }
            Insn::It { cond, mask } => {
                self.set_it((cond.0 << 4) | mask);
                return Flow::Next;
            }
            Insn::LoadStore {
                load,
                size,
                signed,
                rt,
                rn,
                offset,
                index,
                add,
                wback,
                ..
            } => {
                let base = self.reg(rn, pc);
                let delta = match offset {
                    MemOffset::Imm(v) => self.k32(v),
                    MemOffset::Reg { rm, lsl } => {
                        let m = self.reg(rm, pc);
                        self.shl_k(m, u32::from(lsl))
                    }
                };
                let offset_addr = if add {
                    self.bin(Opcode::ADD, base, delta)
                } else {
                    self.bin(Opcode::SUB, base, delta)
                };
                let addr = if index { offset_addr } else { base };
                if load {
                    let raw = self.load(addr, size, Check::Ccr);
                    let value = self.extend(raw, size, signed);
                    if wback {
                        self.set_reg(rn, offset_addr);
                    }
                    if rt & 0xf == 15 {
                        self.interwork(value, pc, width, it_before);
                        return Flow::Ended;
                    }
                    self.set_reg(rt, value);
                } else {
                    let value = self.reg(rt, pc);
                    self.store(addr, value, size, Check::Ccr);
                    if wback {
                        self.set_reg(rn, offset_addr);
                    }
                }
                Flow::Next
            }
            Insn::LoadLiteral {
                size,
                signed,
                rt,
                imm,
                add,
            } => {
                let base = pc.wrapping_add(4) & !3;
                let at = if add {
                    base.wrapping_add(imm)
                } else {
                    base.wrapping_sub(imm)
                };
                let addr = self.k32(at);
                let raw = self.load(addr, size, Check::Ccr);
                let value = self.extend(raw, size, signed);
                if rt & 0xf == 15 {
                    self.interwork(value, pc, width, it_before);
                    return Flow::Ended;
                }
                self.set_reg(rt, value);
                Flow::Next
            }
            Insn::LoadStoreDual {
                load,
                rt,
                rt2,
                rn,
                imm,
                index,
                add,
                wback,
            } => {
                let base = if rn & 0xf == 15 {
                    self.k32(pc.wrapping_add(4) & !3)
                } else {
                    self.reg(rn, pc)
                };
                let k = self.k32(imm);
                let offset = if add {
                    self.bin(Opcode::ADD, base, k)
                } else {
                    self.bin(Opcode::SUB, base, k)
                };
                let addr = if index { offset } else { base };
                let second = self.add_k(addr, 4);
                if load {
                    let a = self.load(addr, Size::Word, Check::Always);
                    let b = self.load(second, Size::Word, Check::Never);
                    self.set_reg(rt, a);
                    self.set_reg(rt2, b);
                } else {
                    let a = self.reg(rt, pc);
                    let b = self.reg(rt2, pc);
                    self.store(addr, a, Size::Word, Check::Always);
                    self.store(second, b, Size::Word, Check::Never);
                }
                if wback && rn & 0xf != 15 {
                    self.set_reg(rn, offset);
                }
                Flow::Next
            }
            Insn::LoadStoreMultiple {
                load,
                rn,
                list,
                wback,
                before,
            } => return self.block_transfer(load, rn, list, wback, before, pc, width, it_before),
            Insn::Mul {
                rd,
                rn,
                rm,
                ra,
                sub,
                s,
            } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let product = self.bin(Opcode::MUL, a, b);
                let result = match ra {
                    None => product,
                    Some(ra) => {
                        let acc = self.reg(ra, pc);
                        if sub {
                            self.bin(Opcode::SUB, acc, product)
                        } else {
                            self.bin(Opcode::ADD, acc, product)
                        }
                    }
                };
                self.set_reg(rd, result);
                if s {
                    self.set_nz(result);
                }
                Flow::Next
            }
            Insn::MulLong {
                signed,
                accumulate,
                rdlo,
                rdhi,
                rn,
                rm,
                umaal,
            } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let lo = self.reg(rdlo, pc);
                let hi = self.reg(rdhi, pc);
                let widen = if signed && !umaal {
                    Opcode::EXT_S
                } else {
                    Opcode::EXT_Z
                };
                let a64 = self.b.unary(widen, Type::I64, a);
                let b64 = self.b.unary(widen, Type::I64, b);
                let product = self.b.binary(Opcode::MUL, Type::I64, a64, b64);
                let lo64 = self.b.unary(Opcode::EXT_Z, Type::I64, lo);
                let hi64 = self.b.unary(Opcode::EXT_Z, Type::I64, hi);
                let result = if umaal {
                    let p = self.b.binary(Opcode::ADD, Type::I64, product, lo64);
                    self.b.binary(Opcode::ADD, Type::I64, p, hi64)
                } else if accumulate {
                    let k = self.k64(32);
                    let up = self.b.binary(Opcode::SHL, Type::I64, hi64, k);
                    let acc = self.b.binary(Opcode::OR, Type::I64, up, lo64);
                    self.b.binary(Opcode::ADD, Type::I64, product, acc)
                } else {
                    product
                };
                let low = self.b.unary(Opcode::TRUNC, Type::I32, result);
                let k = self.k64(32);
                let top = self.b.binary(Opcode::SHR, Type::I64, result, k);
                let high = self.b.unary(Opcode::TRUNC, Type::I32, top);
                self.set_reg(rdlo, low);
                self.set_reg(rdhi, high);
                self.ticks += 1;
                self.b.charge(1);
                Flow::Next
            }
            Insn::Div { signed, rd, rn, rm } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                self.ticks += 2;
                self.b.charge(2);
                // The divisor is not zero here: the boundary left for the
                // interpreter when it was.
                let result = if signed {
                    self.bin(Opcode::DIV_S, a, b)
                } else {
                    self.bin(Opcode::DIV_U, a, b)
                };
                self.set_reg(rd, result);
                Flow::Next
            }
            Insn::Misc { op, rd, rm } => {
                let v = self.reg(rm, pc);
                let result = match op {
                    MiscOp::Clz => self.b.unary(Opcode::CLZ, Type::I32, v),
                    MiscOp::Rbit => self.rbit(v),
                    MiscOp::Rev => self.rev(v),
                    MiscOp::Rev16 => self.rev16(v),
                    MiscOp::Revsh => {
                        let lo = self.shr_k(v, 8);
                        let lo = self.and_k(lo, 0xff);
                        let hi = self.and_k(v, 0xff);
                        let hi = self.shl_k(hi, 24);
                        let hi = self.sar_k(hi, 16);
                        self.bin(Opcode::OR, hi, lo)
                    }
                };
                self.set_reg(rd, result);
                Flow::Next
            }
            Insn::Bitfield {
                op,
                rd,
                rn,
                lsb,
                width: bits,
            } => {
                let lsb = u32::from(lsb) & 31;
                let bits = u32::from(bits).clamp(1, 32);
                let mask = if bits >= 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                };
                let result = match op {
                    BitfieldOp::Ubfx => {
                        let v = self.reg(rn, pc);
                        let v = self.shr_k(v, lsb);
                        self.and_k(v, mask)
                    }
                    BitfieldOp::Sbfx => {
                        let v = self.reg(rn, pc);
                        let v = self.shr_k(v, lsb);
                        let v = self.and_k(v, mask);
                        let v = self.shl_k(v, 32 - bits);
                        self.sar_k(v, 32 - bits)
                    }
                    BitfieldOp::Bfi => {
                        let v = self.reg(rn, pc);
                        let field = self.and_k(v, mask);
                        let field = self.shl_k(field, lsb);
                        let old = self.reg(rd, pc);
                        let kept = self.and_k(old, !(mask << lsb));
                        self.bin(Opcode::OR, kept, field)
                    }
                    BitfieldOp::Bfc => {
                        let old = self.reg(rd, pc);
                        self.and_k(old, !(mask << lsb))
                    }
                };
                self.set_reg(rd, result);
                Flow::Next
            }
            Insn::Extend {
                op,
                rd,
                rn,
                rm,
                rotate,
            } => {
                let v = self.reg(rm, pc);
                let rotated = if rotate & 31 == 0 {
                    v
                } else {
                    let k = self.k32(u32::from(rotate) & 31);
                    self.bin(Opcode::ROTR, v, k)
                };
                let accumulate = rn & 0xf != 15;
                let result = match op {
                    ExtendOp::Sxtb16 | ExtendOp::Uxtb16 => {
                        let acc = if accumulate {
                            self.reg(rn, pc)
                        } else {
                            self.k32(0)
                        };
                        let id = helpers::dsp_extend(op, accumulate);
                        self.b.call_pure(Type::I32, None, id, &[rotated, acc]).0
                    }
                    _ => {
                        let value = match op {
                            ExtendOp::Sxtb => {
                                let up = self.shl_k(rotated, 24);
                                self.sar_k(up, 24)
                            }
                            ExtendOp::Sxth => {
                                let up = self.shl_k(rotated, 16);
                                self.sar_k(up, 16)
                            }
                            ExtendOp::Uxtb => self.and_k(rotated, 0xff),
                            _ => self.and_k(rotated, 0xffff),
                        };
                        if accumulate {
                            let acc = self.reg(rn, pc);
                            self.bin(Opcode::ADD, acc, value)
                        } else {
                            value
                        }
                    }
                };
                self.set_reg(rd, result);
                Flow::Next
            }
            Insn::Simd {
                mode,
                shape,
                rd,
                rn,
                rm,
            } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let ge = self.ge();
                let id = helpers::dsp_simd(mode, shape);
                let (v, ge) = self
                    .b
                    .call_pure(Type::I32, Some(Type::I32), id, &[a, b, ge]);
                self.set_reg(rd, v);
                if mode.sets_ge() {
                    self.ext.ge = ge;
                }
                Flow::Next
            }
            Insn::SatQ { op, rd, rn, rm } => {
                let n = self.reg(rn, pc);
                let m = self.reg(rm, pc);
                let (v, q) =
                    self.b
                        .call_pure(Type::I32, Some(Type::I1), helpers::dsp_satq(op), &[n, m]);
                self.set_reg(rd, v);
                self.or_q(q.expect("two results"));
                Flow::Next
            }
            Insn::Sat {
                unsigned,
                halves,
                rd,
                rn,
                imm,
                shift,
            } => {
                let v = self.reg(rn, pc);
                let value = if halves {
                    v
                } else {
                    self.shift_imm(shift, v, false).0
                };
                let id = helpers::dsp_sat(unsigned, halves, imm);
                let (v, q) = self.b.call_pure(Type::I32, Some(Type::I1), id, &[value]);
                self.set_reg(rd, v);
                self.or_q(q.expect("two results"));
                Flow::Next
            }
            Insn::HalfMul {
                op,
                rd,
                rn,
                rm,
                ra,
                x,
                y,
            } => {
                let id = helpers::dsp_half_mul(op, x, y);
                let long = op == HalfMulOp::Smlal;
                self.multiply(id, long, rd, rn, rm, ra, pc);
                Flow::Next
            }
            Insn::DualMul {
                op,
                rd,
                rn,
                rm,
                ra,
                x,
            } => {
                let id = helpers::dsp_dual_mul(op, x);
                let long = matches!(op, DualMulOp::Smlald | DualMulOp::Smlsld);
                self.multiply(id, long, rd, rn, rm, ra, pc);
                Flow::Next
            }
            Insn::Sel { rd, rn, rm } => {
                let ge = self.ge();
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let v = self
                    .b
                    .call_pure(Type::I32, None, helpers::dsp_sel(), &[ge, a, b])
                    .0;
                self.set_reg(rd, v);
                Flow::Next
            }
            Insn::Usad { rd, rn, rm, ra } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let acc = if ra & 0xf == 15 {
                    self.k32(0)
                } else {
                    self.reg(ra, pc)
                };
                let v = self
                    .b
                    .call_pure(Type::I32, None, helpers::dsp_usad(), &[a, b, acc])
                    .0;
                self.set_reg(rd, v);
                Flow::Next
            }
            Insn::Pkh {
                tb,
                rd,
                rn,
                rm,
                shift,
            } => {
                let a = self.reg(rn, pc);
                let m = self.reg(rm, pc);
                let b = self.shift_imm(shift, m, false).0;
                let (keep_a, keep_b) = if tb {
                    (0xffff_0000, 0x0000_ffff)
                } else {
                    (0x0000_ffff, 0xffff_0000)
                };
                let a = self.and_k(a, keep_a);
                let b = self.and_k(b, keep_b);
                let v = self.bin(Opcode::OR, a, b);
                self.set_reg(rd, v);
                Flow::Next
            }
            #[cfg(feature = "cpu-arm-v7m-fp")]
            Insn::Fp(f) => self.fp(f, pc),
            // `NOP`, `YIELD`, `DBG` and `PLD`: the instruction's cycle, and
            // nothing else (`exec`'s `Hint` arm).
            Insn::Hint { .. } => Flow::Next,
            other => unreachable!("{other:?} was refused before it was lifted"),
        };
        let _ = next;
        self.set_it(it_after);
        flow
    }

    /// The DSP multiplies, through helper `id`: `Rn`, `Rm`, `Ra` (`RdLo` for
    /// a `long` one) and `Rd` (`RdHi`) in, a result and whether `Q` is set
    /// out, and the cycle the interpreter charges them.
    #[allow(clippy::too_many_arguments)]
    fn multiply(&mut self, id: u32, long: bool, rd: u8, rn: u8, rm: u8, ra: u8, pc: u32) {
        let n = self.reg(rn, pc);
        let m = self.reg(rm, pc);
        let a = self.reg(ra, pc);
        let hi = self.reg(rd, pc);
        let (v, q) = self
            .b
            .call_pure(Type::I64, Some(Type::I1), id, &[n, m, a, hi]);
        let low = self.b.unary(Opcode::TRUNC, Type::I32, v);
        if long {
            let k = self.k64(32);
            let top = self.b.binary(Opcode::SHR, Type::I64, v, k);
            let high = self.b.unary(Opcode::TRUNC, Type::I32, top);
            self.set_reg(ra, low);
            self.set_reg(rd, high);
        } else {
            self.set_reg(rd, low);
        }
        self.or_q(q.expect("two results"));
        self.ticks += 1;
        self.b.charge(1);
    }

    #[allow(clippy::too_many_arguments)]
    fn data_proc(
        &mut self,
        op: DpOp,
        s: bool,
        rd: u8,
        rn: u8,
        operand: Operand,
        pc: u32,
        it_after: u8,
    ) -> Flow {
        let logical = !matches!(
            op,
            DpOp::Add | DpOp::Adc | DpOp::Sbc | DpOp::Sub | DpOp::Rsb | DpOp::Cmp | DpOp::Cmn
        );
        let need_carry = s && logical;
        let (b, shifter_carry) = match operand {
            Operand::Imm { value, carry } => {
                let t = self.k32(value);
                let c = need_carry.then(|| match carry {
                    Some(c) => self.bit(c),
                    None => self.flag(2),
                });
                (t, c)
            }
            Operand::Reg { rm, shift } => {
                let v = self.reg(rm, pc);
                self.shift_imm(shift, v, need_carry)
            }
        };
        let a = if op.is_unary() {
            None
        } else {
            Some(self.reg(rn, pc))
        };
        let a0 = |l: &mut Lifter| a.unwrap_or_else(|| l.k32(0));
        let (result, cv) = match op {
            DpOp::And | DpOp::Tst => {
                let a = a0(self);
                (self.bin(Opcode::AND, a, b), None)
            }
            DpOp::Bic => {
                let a = a0(self);
                (self.b.emit(Opcode::ANDC, Type::I32, &[a, b]), None)
            }
            DpOp::Orr => {
                let a = a0(self);
                (self.bin(Opcode::OR, a, b), None)
            }
            DpOp::Orn => {
                let a = a0(self);
                let nb = self.not(b);
                (self.bin(Opcode::OR, a, nb), None)
            }
            DpOp::Eor | DpOp::Teq => {
                let a = a0(self);
                (self.bin(Opcode::XOR, a, b), None)
            }
            DpOp::Mov => (b, None),
            DpOp::Mvn => (self.not(b), None),
            DpOp::Add | DpOp::Cmn => {
                let a = a0(self);
                let (r, c, v) = self.add_with_carry(a, b, None);
                (r, Some((c, v)))
            }
            DpOp::Adc => {
                let a = a0(self);
                let cin = self.flag(2);
                let (r, c, v) = self.add_with_carry(a, b, Some(cin));
                (r, Some((c, v)))
            }
            DpOp::Sbc => {
                let a = a0(self);
                let cin = self.flag(2);
                let nb = self.not(b);
                let (r, c, v) = self.add_with_carry(a, nb, Some(cin));
                (r, Some((c, v)))
            }
            DpOp::Sub | DpOp::Cmp => {
                let a = a0(self);
                let (r, c, v) = self.sub(a, b);
                (r, Some((c, v)))
            }
            DpOp::Rsb => {
                let a = a0(self);
                let (r, c, v) = self.sub(b, a);
                (r, Some((c, v)))
            }
        };
        if s {
            self.set_nz(result);
            match cv {
                Some((c, v)) => {
                    self.flags[2] = Some(c);
                    self.flags[3] = Some(v);
                }
                None => {
                    if let Some(c) = shifter_carry {
                        self.flags[2] = Some(c);
                    }
                }
            }
        }
        if !op.is_test() && rd & 0xf == 15 {
            // `ALUWritePC`: a plain branch that stays in Thumb state.
            self.set_it(it_after);
            self.ticks += 2;
            self.b.charge(2);
            let target = self.and_k(result, !1);
            self.exit(target, u64::from(pc));
            return Flow::Ended;
        }
        if !op.is_test() {
            self.set_reg(rd, result);
        }
        self.set_it(it_after);
        Flow::Next
    }

    #[allow(clippy::too_many_arguments)]
    fn block_transfer(
        &mut self,
        load: bool,
        rn: u8,
        list: u16,
        wback: bool,
        before: bool,
        pc: u32,
        width: u32,
        it_before: u8,
    ) -> Flow {
        let count = list.count_ones();
        let base = self.reg(rn, pc);
        let span = self.k32(count * 4);
        let down = self.bin(Opcode::SUB, base, span);
        let start = if before { down } else { base };
        let end_base = if before {
            down
        } else {
            self.bin(Opcode::ADD, base, span)
        };
        let mut addr = start;
        let mut first = true;
        if load {
            // Every word read before any register is bound: a fault part-way
            // leaves the registers as they were at the boundary, which is
            // the engine's to correct to what `exec::block_transfer` leaves
            // (it binds as it goes and restores the base).
            let mut values = Vec::new();
            for index in 0u8..16 {
                if list & (1 << index) == 0 {
                    continue;
                }
                let check = if first { Check::Always } else { Check::Never };
                first = false;
                let v = self.load(addr, Size::Word, check);
                values.push((index, v));
                addr = self.add_k(addr, 4);
            }
            if wback {
                self.set_reg(rn, end_base);
            }
            let mut pc_value = None;
            for (index, v) in values {
                if index == 15 {
                    pc_value = Some(v);
                } else {
                    self.set_reg(index, v);
                }
            }
            if let Some(target) = pc_value {
                self.interwork(target, pc, width, it_before);
                return Flow::Ended;
            }
        } else {
            for index in 0u8..16 {
                if list & (1 << index) == 0 {
                    continue;
                }
                let check = if first { Check::Always } else { Check::Never };
                first = false;
                let v = self.reg(index, pc);
                self.store(addr, v, Size::Word, check);
                addr = self.add_k(addr, 4);
            }
            if wback {
                self.set_reg(rn, end_base);
            }
        }
        self.set_it(it_advance(it_before));
        Flow::Next
    }

    /// `RBIT`, as halves, bytes, nibbles, pairs and bits swapped in turn.
    fn rbit(&mut self, v: Temp) -> Temp {
        let mut x = v;
        for (shift, mask) in [
            (1, 0x5555_5555u32),
            (2, 0x3333_3333),
            (4, 0x0f0f_0f0f),
            (8, 0x00ff_00ff),
        ] {
            let lo = self.and_k(x, mask);
            let lo = self.shl_k(lo, shift);
            let hi = self.shr_k(x, shift);
            let hi = self.and_k(hi, mask);
            x = self.bin(Opcode::OR, lo, hi);
        }
        let k = self.k32(16);
        self.bin(Opcode::ROTR, x, k)
    }

    /// `REV`: the four bytes reversed.
    fn rev(&mut self, v: Temp) -> Temp {
        let swapped = self.rev16(v);
        let k = self.k32(16);
        self.bin(Opcode::ROTR, swapped, k)
    }

    /// `REV16`: the bytes of each halfword swapped.
    fn rev16(&mut self, v: Temp) -> Temp {
        let lo = self.shr_k(v, 8);
        let lo = self.and_k(lo, 0x00ff_00ff);
        let hi = self.shl_k(v, 8);
        let hi = self.and_k(hi, 0xff00_ff00);
        self.bin(Opcode::OR, lo, hi)
    }
}

// ---------------------------------------------------------------------------
// Floating point
// ---------------------------------------------------------------------------

/// Whether lifting `f` calls a helper: everything that rounds or raises an
/// exception does; the moves, the bit operations and the transfers do not.
#[cfg(feature = "cpu-arm-v7m-fp")]
const fn fp_calls_helper(f: FpInsn) -> bool {
    match f {
        FpInsn::Data { .. }
        | FpInsn::Cmp { .. }
        | FpInsn::CvtInt { .. }
        | FpInsn::CvtMode { .. }
        | FpInsn::RintMode { .. }
        | FpInsn::CvtFixed { .. }
        | FpInsn::CvtHalf { .. } => true,
        FpInsn::Unary { op, .. } => !matches!(op, UnaryOp::Mov | UnaryOp::Abs | UnaryOp::Neg),
        _ => false,
    }
}

#[cfg(feature = "cpu-arm-v7m-fp")]
impl Lifter {
    /// One floating-point instruction, `exec`'s `fp_instruction` with
    /// `ExecuteFPCheck` already known to be a no-op (`fp_ready`).
    ///
    /// The arithmetic is a pure helper calling `fp`'s own function for the
    /// form, with `FPSCR` in and `FPSCR` out — its `RMode`, `FZ` and `DN`
    /// choose the environment and its cumulative bits take the exceptions —
    /// so a result and its flags are the interpreter's on every host. What
    /// only moves bits is lifted inline: the moves, `VABS` and `VNEG` (which
    /// raise nothing and leave a signaling NaN signaling), `VMRS`/`VMSR`, and
    /// the transfers, whose accesses are the ones `exec` makes — a word
    /// each, alignment always checked (DDI 0403E.b A7.7.230, A7.7.231).
    fn fp(&mut self, f: FpInsn, pc: u32) -> Flow {
        let extra = crate::cpu::arm::v7m::fp::extra_cycles(f);
        if extra != 0 {
            self.ticks += extra;
            self.b.charge(extra);
        }
        match f {
            FpInsn::Data { op, d, n, m } => {
                let args = [self.s(d), self.s(n), self.s(m), self.fpscr()];
                self.fp_helper(helpers::fp_data(op), d, &args);
            }
            FpInsn::Unary { op, d, m } => {
                let a = self.s(m);
                match op {
                    UnaryOp::Mov => self.set_s(d, a),
                    UnaryOp::Abs => {
                        let v = self.and_k(a, 0x7fff_ffff);
                        self.set_s(d, v);
                    }
                    UnaryOp::Neg => {
                        let k = self.k32(0x8000_0000);
                        let v = self.bin(Opcode::XOR, a, k);
                        self.set_s(d, v);
                    }
                    _ => {
                        let fpscr = self.fpscr();
                        self.fp_helper(helpers::fp_unary(op), d, &[a, fpscr]);
                    }
                }
            }
            FpInsn::MovImm { d, imm } => {
                let t = self.k32(imm);
                self.set_s(d, t);
            }
            FpInsn::Cmp {
                d,
                m,
                with_zero,
                signal_all,
            } => {
                let a = self.s(d);
                let b = if with_zero { self.k32(0) } else { self.s(m) };
                let fpscr = self.fpscr();
                let id = helpers::fp_cmp(signal_all);
                let out = self.b.call_pure(Type::I32, None, id, &[a, b, fpscr]).0;
                self.ext.fpscr = Some(out);
            }
            FpInsn::CvtInt {
                d,
                m,
                to_int,
                signed,
                round_zero,
            } => {
                let args = [self.s(m), self.fpscr()];
                self.fp_helper(helpers::fp_cvt_int(to_int, signed, round_zero), d, &args);
            }
            FpInsn::CvtMode { mode, d, m, signed } => {
                let args = [self.s(m), self.fpscr()];
                self.fp_helper(helpers::fp_cvt_mode(mode, signed), d, &args);
            }
            FpInsn::RintMode { mode, d, m } => {
                let args = [self.s(m), self.fpscr()];
                self.fp_helper(helpers::fp_rint_mode(mode), d, &args);
            }
            FpInsn::CvtFixed {
                d,
                to_fixed,
                unsigned,
                wide,
                frac,
            } => {
                let args = [self.s(d), self.fpscr()];
                let id = helpers::fp_cvt_fixed(to_fixed, unsigned, wide, frac);
                self.fp_helper(id, d, &args);
            }
            FpInsn::CvtHalf { d, m, to_half, top } => {
                let args = [self.s(m), self.s(d), self.fpscr()];
                self.fp_helper(helpers::fp_cvt_half(to_half, top), d, &args);
            }
            FpInsn::Sel { cond, d, n, m } => {
                // The *integer* flags, not `FPSCR`'s: `VSEL` reads `APSR`.
                let a = self.s(n);
                let v = match self.cond_holds(cond) {
                    Some(holds) => {
                        let b = self.s(m);
                        self.select(Type::I32, holds, a, b)
                    }
                    None => a,
                };
                self.set_s(d, v);
            }
            FpInsn::MovCore { to_fp, rt, n } => {
                if to_fp {
                    let v = self.reg(rt, pc);
                    self.set_s(n, v);
                } else {
                    let v = self.s(n);
                    self.set_reg(rt, v);
                }
            }
            FpInsn::MovCore2 {
                to_fp, rt, rt2, m, ..
            } => {
                let m2 = m.wrapping_add(1);
                if to_fp {
                    let (a, b) = (self.reg(rt, pc), self.reg(rt2, pc));
                    self.set_s(m, a);
                    self.set_s(m2, b);
                } else {
                    let (a, b) = (self.s(m), self.s(m2));
                    self.set_reg(rt, a);
                    self.set_reg(rt2, b);
                }
            }
            FpInsn::Sys { to_core, rt, .. } => {
                // `FPSCR` only; the rest were refused.
                if !to_core {
                    let v = self.reg(rt, pc);
                    let v = self.and_k(v, crate::cpu::arm::v7m::fp::fpscr::WRITABLE);
                    self.ext.fpscr = Some(v);
                } else if rt & 0xf == 15 {
                    // `VMRS APSR_nzcv, FPSCR`: `N`, `Z`, `C`, `V` from its
                    // top four bits, everything else in `APSR` kept.
                    let fpscr = self.fpscr();
                    for i in 0..4 {
                        let b = self.bit_of(fpscr, 31 - i as u32);
                        self.flags[i] = Some(b);
                    }
                } else {
                    let v = self.fpscr();
                    self.set_reg(rt, v);
                }
            }
            FpInsn::Mem {
                load,
                d,
                rn,
                imm,
                add,
                double,
            } => {
                // The literal form's base is `Align(PC, 4)`, the PC reading
                // as the instruction's address plus four.
                let base = if rn & 0xf == 15 {
                    self.k32(pc.wrapping_add(4) & !3)
                } else {
                    self.reg(rn, pc)
                };
                let k = self.k32(imm);
                let addr = if add {
                    self.bin(Opcode::ADD, base, k)
                } else {
                    self.bin(Opcode::SUB, base, k)
                };
                let second = self.add_k(addr, 4);
                let d2 = d.wrapping_add(1);
                if load {
                    // Both words are read before either register is
                    // written, as `exec` reads them.
                    let lo = self.load(addr, Size::Word, Check::Always);
                    let hi = double.then(|| self.load(second, Size::Word, Check::Never));
                    self.set_s(d, lo);
                    if let Some(hi) = hi {
                        self.set_s(d2, hi);
                    }
                } else {
                    let lo = self.s(d);
                    self.store(addr, lo, Size::Word, Check::Always);
                    if double {
                        let hi = self.s(d2);
                        self.store(second, hi, Size::Word, Check::Never);
                    }
                }
            }
            FpInsn::Multi {
                load,
                d,
                rn,
                count,
                add,
                writeback,
                ..
            } => {
                let base = self.reg(rn, pc);
                let bytes = self.k32(u32::from(count) * 4);
                let start = if add {
                    base
                } else {
                    self.bin(Opcode::SUB, base, bytes)
                };
                let mut at = start;
                for k in 0..count {
                    let check = if k == 0 { Check::Always } else { Check::Never };
                    let s = d.wrapping_add(k);
                    if load {
                        // Bound as each is loaded: a fault part-way leaves the
                        // ones before it loaded in `exec`, and the engine
                        // binds those from what the instruction loaded.
                        let v = self.load(at, Size::Word, check);
                        self.set_s(s, v);
                    } else {
                        let v = self.s(s);
                        self.store(at, v, Size::Word, check);
                    }
                    at = self.add_k(at, 4);
                }
                if writeback {
                    let updated = if add {
                        self.bin(Opcode::ADD, base, bytes)
                    } else {
                        start
                    };
                    self.set_reg(rn, updated);
                }
            }
        }
        Flow::Next
    }

    /// A helper of `(…, FPSCR)` to `(Sd, FPSCR)`, bound.
    fn fp_helper(&mut self, id: u32, d: u8, args: &[Temp]) {
        let (v, fpscr) = self.b.call_pure(Type::I32, Some(Type::I32), id, args);
        self.set_s(d, v);
        self.ext.fpscr = fpscr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::verify;

    struct Words<'a> {
        base: u32,
        halves: &'a [u16],
    }

    impl InsnSource for Words<'_> {
        fn half(&mut self, addr: u32) -> Option<u16> {
            let i = addr.checked_sub(self.base)? / 2;
            self.halves.get(i as usize).copied()
        }
    }

    fn lifted(halves: &[u16]) -> Lifted {
        lift(
            Features::new(Arch::V7m, true),
            0x1000,
            0,
            false,
            &mut Words {
                base: 0x1000,
                halves,
            },
            MAX_INSNS,
        )
    }

    fn count(block: &Block, op: Opcode) -> usize {
        block.insts().iter().filter(|i| i.op == op).count()
    }

    #[test]
    fn an_encoding_outside_the_subset_lifts_nothing_and_says_why() {
        // `SVC #0`.
        let out = lifted(&[0xdf00]);
        assert_eq!(out.insns, 0);
        assert_eq!(out.declined, Some("SVC"));
    }

    #[test]
    fn every_instruction_charges_its_cycle_and_a_branch_its_refill() {
        // `MOVS r0, #1; ADDS r0, r0, #2; B .`
        let out = lifted(&[0x2001, 0x3002, 0xe7fe]);
        assert_eq!(out.insns, 3);
        verify(&out.block).expect("a lifted block verifies");
        let charged: u128 = out
            .block
            .insts()
            .iter()
            .filter(|i| i.op == Opcode::CHARGE)
            .map(|i| i.imm.expect("a charge carries its count").bits())
            .sum();
        assert_eq!(charged, 5, "three instructions and one taken branch");
    }

    #[test]
    fn a_block_stops_in_front_of_what_it_declines() {
        // `MOVS r0, #1; CPSID i`.
        let out = lifted(&[0x2001, 0xb672]);
        assert_eq!(out.insns, 1);
        assert_eq!(out.declined, Some("CPS"));
        verify(&out.block).expect("a lifted block verifies");
    }

    #[test]
    fn an_it_block_selects_its_moves_and_branches_around_its_loads() {
        // `IT EQ; MOVEQ r0, #1; ITT NE; LDRNE r1, [r2]; ADDNE r1, #1`.
        let out = lifted(&[0xbf08, 0x2001, 0xbf1c, 0x6811, 0x3101]);
        assert_eq!(out.insns, 5);
        verify(&out.block).expect("a lifted block verifies");
        assert!(count(&out.block, Opcode::MOVCOND) >= 2);
        assert!(count(&out.block, Opcode::BRCOND) >= 1);
    }

    #[test]
    fn an_interworking_branch_has_a_deferred_exit() {
        // `BX lr`.
        let out = lifted(&[0x4770]);
        assert_eq!(out.insns, 1);
        verify(&out.block).expect("a lifted block verifies");
        assert!(
            out.block
                .marks()
                .iter()
                .any(|m| deferred_width(m.next_pc) == Some(2))
        );
    }

    #[test]
    fn a_divide_by_zero_is_left_to_the_interpreter() {
        // `UDIV r0, r1, r2`.
        let out = lifted(&[0xfbb1, 0xf0f2]);
        assert_eq!(out.insns, 1);
        verify(&out.block).expect("a lifted block verifies");
        assert!(out.block.marks().iter().any(|m| m.next_pc == DECLINED));
        let refused = lift(
            Features::new(Arch::V7m, true).with_divide(false),
            0x1000,
            0,
            false,
            &mut Words {
                base: 0x1000,
                halves: &[0xfbb1, 0xf0f2],
            },
            MAX_INSNS,
        );
        assert_eq!(refused.insns, 0);
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn floating_point_is_lifted_only_where_the_unit_owes_nothing() {
        // `VADD.F32 s0, s0, s1; VMOV r0, s0`.
        let code = [0xee30, 0x0a20, 0xee10, 0x0a10];
        let run = |features: Features, ready: bool| {
            lift(
                features,
                0x1000,
                0,
                ready,
                &mut Words {
                    base: 0x1000,
                    halves: &code,
                },
                MAX_INSNS,
            )
        };
        let fpu = Features::new(Arch::V7m, true).with_fp(true, false);
        let out = run(fpu, true);
        assert_eq!(out.insns, 2);
        verify(&out.block).expect("a lifted block verifies");
        assert!(
            out.block
                .insts()
                .iter()
                .any(|i| { i.op == Opcode::CALL_HELPER && crate::ir::helper_is_pure(i.aux) })
        );
        assert_eq!(out.block.key, key(0, true));
        for (features, ready, why) in [
            (fpu, false, "floating point not ready"),
            (
                fpu.with_helpers(false),
                true,
                "a helper the backend does not call",
            ),
            (
                Features::new(Arch::V7m, true),
                true,
                "floating point absent",
            ),
        ] {
            let out = run(features, ready);
            assert_eq!((out.insns, out.declined), (0, Some(why)));
        }
        // Without helpers the move is still lifted, and the block stops in
        // front of the arithmetic.
        let out = lift(
            fpu.with_helpers(false),
            0x1000,
            0,
            true,
            &mut Words {
                base: 0x1000,
                halves: &[0xee10, 0x0a10, 0xee30, 0x0a20],
            },
            MAX_INSNS,
        );
        assert_eq!(out.insns, 1);
    }

    #[test]
    fn nothing_this_frontend_emits_but_a_divide_is_an_op_a_backend_refuses() {
        // A spread of the subset: data processing, shifts, loads, stores,
        // multiple transfers, multiplies, an IT block and a return.
        let out = lifted(&[
            0xb5f0, // push {r4-r7, lr}
            0x4604, // mov r4, r0
            0x0049, // lsls r1, r1, #1
            0xfa04, 0xf305, // lsl.w r3, r4, r5
            0x6808, // ldr r0, [r1]
            0x9001, // str r0, [sp, #4]
            0xfb00, 0xf101, // mul r1, r0, r1
            0xfba0, 0x2301, // umull r2, r3, r0, r1
            0x2800, // cmp r0, #0
            0xbf18, // it ne
            0x3001, // addne r0, #1
            0xfa90, 0xf0a0, // rbit r0, r0
            0xbdf0, // pop {r4-r7, pc}
        ]);
        verify(&out.block).expect("a lifted block verifies");
        assert_eq!(out.insns, 13);
        for inst in out.block.insts() {
            assert!(
                !matches!(
                    inst.op,
                    Opcode::ADDC
                        | Opcode::SUBB
                        | Opcode::CALL_HELPER
                        | Opcode::DIV_S
                        | Opcode::DIV_U
                        | Opcode::PHI
                ),
                "{} is not lowered by every backend",
                inst.op
            );
        }
    }
}
