//! The A-profile 32-bit core — an ARM926EJ-S-class ARMv5TE interpreter that
//! also executes the ARMv7-A **A32** and **T32** (Thumb-2) instruction sets
//! when its part says so.
//!
//! As an ARMv5TE part it covers what an ARM9 SoC needs and nothing it does
//! not: the full 32-bit ARM instruction set including `CLZ`, both forms of
//! `BLX`, `BKPT` and the E extensions (`QADD`, `SMLA<x><y>`, `LDRD`/`STRD`,
//! `PLD`); the full 16-bit Thumb set with interworking; all seven processor
//! modes with their banked registers; the complete exception model; and, when
//! a machine asks for one, a real [`cp15::Cp15`] with the VMSAv5 MMU behind
//! it — or, on a Cortex-A9, a [`cp15v7::Cp15v7`] with the VMSAv7
//! short-descriptor MMU and, with `cpu-arm-aprofile-vfp`, VFPv3-D32. The caches and the TCMs are **not** here — those are the SoC's, and
//! anything else it wants to add attaches through [`cp::Coprocessor`] and
//! [`cp::Mmu`].
//!
//! Configured as a later part ([`Config::arch`], `cpu = "cortex-a9"`), the
//! ARM-state instruction set grows to ARMv7-A's: the ARMv6 media instructions
//! (`REV`, the extends, `SEL`, the parallel add/subtract family with `GE`,
//! `SSAT`/`USAT`, `PKH`, the dual and most-significant-word multiplies,
//! `USAD8`, `UMAAL`), `CPS`, `SRS`/`RFE`, `SETEND` with big-endian data
//! accesses, the load/store exclusives with a local monitor ([`monitor`]),
//! the ARMv6K hints (`WFI`, `WFE`/`SEV` with an event register, `YIELD`), the
//! v6T2 additions (`MOVW`/`MOVT`, the bitfield instructions, `RBIT`, `MLS`,
//! `LDRHT` and friends), and ARMv7's barriers, `PLI`, `PLDW`, `DBG`,
//! interworking data-processing writes to the PC and true unaligned access.
//! The PSR gains `GE`, `E`, `A`, `J` and the IT state, with ARMv6's `MSR`
//! write rules and exception entry.
//!
//! The Cortex-A53 AArch32 option ([`Config::CORTEX_A53_A32`]) runs
//! the ARMv7-A instruction subset, hardware divide, Armv8-A acquire/release
//! loads and stores and a [Generic Timer](timer).
//! Cores sharing a cluster in one machine exchange SEV and broadcast
//! TLB maintenance. With `cpu-arm-aprofile-neon`, the opt-in
//! `cortex-a53-a32-simd` preset adds A32/T32 Advanced SIMD without the
//! Cryptographic Extension, which [`Arm::with_crypto`] (or the part name
//! `cortex-a53-a32-crypto`) adds to it. Every A53 preset has the Armv8
//! `CRC32` instructions. [`Arm::features`] reports what a built core has.
//! AArch64 is a separate CPU class.
//!
//! Between the two sits the ARM1176JZF-S ([`Config::ARM1176JZFS`],
//! `cpu = "arm1176jzf-s"`), the core of the BCM2835: ARMv6KZ — the media
//! instructions, `CPS`/`SRS`/`RFE`/`SETEND`, the exclusives with the v6K
//! byte, halfword and doubleword forms and `CLREX` — but no Thumb-2 and none
//! of ARMv7's additions, unaligned access only when `SCTLR.U` says so, a
//! VFPv2 unit, and hint instructions that are `NOP`s, because the part waits
//! for an interrupt through CP15 instead. Its CP15 is [`cp15v7`]'s register
//! file configured as that part (the VMSAv6 MMU in both page-table formats,
//! the c15 performance monitor), not a third coprocessor.
//!
//! Thumb state grows with it: the ARMv6 16-bit additions (`REV`, the
//! extends, `CPS`, `SETEND`), and on a part with Thumb-2 the whole 32-bit
//! T32 encoding space, `IT` blocks, `CBZ`/`CBNZ` and the 16-bit hints
//! ([`thumb2`]). A 32-bit Thumb instruction decodes to the same
//! [`isa::Insn`] an A32 word does and runs through the same executor — one
//! `ADD`, one `LDREX`, one `SMLAD` — with the Thumb-specific rules (the
//! `IT` state, flag-setting inside a block, `Align(PC, 4)`, the link values)
//! kept where the architecture puts them. Decode is gated on the part, so an
//! ARM926EJ-S is bit-for-bit what it was and a feature probe on it still
//! traps. `tests/conformance/ledgers/cpu-arm-aprofile-a32.txt` lists what is
//! deliberately absent (`SMC` executes as Undefined; Monitor mode, a global
//! exclusive monitor and ThumbEE are outside it).
//!
//! # Translated execution
//!
//! With `cpu-arm-aprofile-lift`, choose `engine = "jit"` for portable IR or
//! `engine = "jit-host"` for hot blocks on the available native backend.
//! Both use the interpreter's ARM and Thumb-1 decoders. Blocks cover integer
//! operations, direct branches and ARMv6 media arithmetic in little-endian
//! executable RAM and ROM. Entry requires a warm instruction TLB when the
//! MMU is enabled. The interpreter handles walks, loads and stores, indirect
//! branches, Thumb-2, exceptions, coprocessors and every unsupported form.
//! Single stepping always uses the interpreter. The engine and its caches
//! are separate from architectural state and excluded from snapshots.
//!
//! # Using it from another crate
//!
//! This core is built to be consumed directly, without a `.machine` file.
//! There are two entry paths and they are equally supported.
//!
//! ## The direct path
//!
//! Construct, hand it an address space, and drive it:
//!
//! ```
//! use std::sync::Arc;
//! use rsemu_core::space::{AddressSpace, RamStore, Region};
//! use rsemu_cpu_arm::aprofile::{Arm, Config};
//!
//! // 64 KiB of RAM with `MOV r0, #0x42` at the reset vector.
//! let ram = Arc::new(RamStore::new(0x1_0000));
//! for (i, byte) in 0xe3a0_0042u32.to_le_bytes().iter().enumerate() {
//!     ram.write_u8(i as u64, *byte).unwrap();
//! }
//!
//! let space = AddressSpace::new("cpu", 32);
//! space.topology().map(Region::ram("ram", ram), 0).unwrap();
//!
//! let cpu = Arm::new(Config::ARM926EJS);
//! cpu.attach_space(Arc::new(space));
//! cpu.step();                       // the reset sequence
//! cpu.step();                       // MOV r0, #0x42
//! assert_eq!(cpu.reg(0), 0x42);
//! ```
//!
//! The rest of that surface: [`Arm::run`] for a cycle budget, [`Arm::regs`]
//! and [`Arm::set_regs`] for the whole file, [`Arm::reg`]/[`Arm::set_reg`] and
//! [`Arm::cpsr`]/[`Arm::set_cpsr`] for one register, [`Arm::set_irq`] and
//! [`Arm::set_fiq`] to drive the interrupt inputs, [`Arm::attach_mmu`] and
//! [`Arm::attach_coprocessor`] for the system seam, and
//! [`Arm::disassemble_virtual`] — or [`Arm::disassemble_physical`], because the
//! caller says which kind of address it means — for a listing.
//!
//! ## The device path
//!
//! [`Arm`] is also a full [`Device`]: it has a [`CLASS`], it can be built from
//! [`Props`] by [`Arm::from_props`] or through the [`Registry`] once
//! [`register`] has run, it reports [`Device::is_runnable`], it takes
//! scheduler budgets through [`Device::run`], and it round-trips its state
//! through [`Device::save`] and [`Device::load`]. A machine that describes its
//! CPU in a `.machine` file gets the same core.
//!
//! ## The level-3 path
//!
//! [`Arm`] is an [`ExitingCore`] too, so a user program can run on it with
//! no guest kernel ([`rsemu_core::exec`], and `crate::usermode` with the
//! `usermode` feature). [`Arm::enter_user_mode`] leaves the core where a
//! Linux kernel leaves a new process — User mode, the reset discarded, the
//! VFP unit on — and [`Arm::set_tpidruro`] is the host's `set_tls`. With
//! [`ExitMask::USER`] armed, `SVC` (A32 or Thumb) leaves the core past
//! itself with its immediate in the exit's `detail`; the aborts and the
//! Undefined Instruction exception leave it *at* the instruction, as a
//! [`FAULT`](rsemu_core::exec::ExitReason::FAULT) whose detail
//! [`fault_detail`] describes; and `BKPT` leaves it as a
//! [`BREAKPOINT`](rsemu_core::exec::ExitReason::BREAKPOINT) when the mask
//! names one, and otherwise as the Prefetch Abort it is, a `FAULT` whose
//! status is [`fault_detail::IFSR_DEBUG`]. With the mask empty — the default — every one of them vectors
//! into the guest exactly as it does on a machine. The Linux EABI's call
//! number (`R7`), arguments (`R0`–`R6`) and result (`R0`) are the
//! consumer's to read and write through [`Arm::reg`] and [`Arm::set_reg`].
//!
//! # Modules
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`isa`] | the ARM decoder, producing one semantic value that both the interpreter and the disassembler read |
//! | [`isa_v6`] | the same decoder's ARMv6-and-later half, gated on the part's [`Extensions`] |
//! | [`media`] | the ARMv6 media arithmetic as pure functions |
//! | [`monitor`] | the local exclusive monitor, and the seam for a global one |
//! | [`thumb`] | the same for 16-bit Thumb, gated on the part as [`isa`] is |
//! | [`thumb2`] | the 32-bit T32 decoder, producing [`isa::Insn`] values, and the UAL printer for either Thumb width |
//! | [`disasm`] | the disassembler built on those two |
//! | [`cp`] | the coprocessor and MMU traits, the software TLB, `FlatMmu`, and a CP15 stub |
//! | [`cp15`] | the ARMv5 system control coprocessor and the VMSAv5 table walk |
//! | `exec` (private) | the interpreter, and the timing model it implements; `exec_v6.rs` is its ARMv6-and-later half |
//! | [`cp15v7`] | the Cortex-A9 system control coprocessor and the VMSAv7 short-descriptor walk |
//! | `vfp` (feature `cpu-arm-aprofile-vfp`) | the VFP register file, `FPSCR`/`FPEXC`/`FPSID`/`MVFR`, and the ARMv7 rules around [`rsemu_float`] |
//! | `vfpisa` (same feature) | the VFP A32 decoder and its disassembly |
//!
//! # Sources
//!
//! *ARM Architecture Reference Manual*, ARM DDI 0100, ARMv5 revisions —
//! chapters A2 (programmer's model), A3 (ARM encodings), A4 (ARM
//! instructions), A5 (addressing modes), A6/A7 (Thumb), A10 (the DSP
//! extensions), B2 (the system control coprocessor) and B4 (fault status);
//! and ARM DDI 0406C (ARMv7-A and ARMv7-R) — A2–A5 and A8 for the A32
//! additions, A6 and A8 for T32, A2.5.2 for `ITSTATE`, B1 for the PSRs, the
//! exception model and the event register.
//! Cycle counts from ARM's own instruction-cycle timing summaries. No emulator
//! source of any licence was consulted (`ROADMAP.md` §1).
//!
//! [`rsemu_float`]: https://docs.rs/rsemu-float/latest/rsemu_float/index.html

pub mod arch;
pub mod cp;
pub mod cp15;
pub mod cp15v7;
pub mod disasm;
pub mod exclusive;
mod exec;
pub mod isa;
pub mod isa_v6;
#[cfg(feature = "cpu-arm-aprofile-lift")]
mod lift;
#[cfg(feature = "cpu-arm-aprofile-lift")]
pub use exec::engine::JitStats;
pub mod media;
pub mod monitor;
pub mod thumb;
pub mod thumb2;
pub mod timer;
#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-aprofile-vfp")))]
pub mod vfp;
#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-aprofile-vfp")))]
pub mod vfpisa;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_derived;
#[cfg(test)]
mod tests_exit;
#[cfg(test)]
mod tests_t32;
#[cfg(test)]
mod tests_v7;
#[cfg(test)]
mod tests_watch;
#[cfg(all(test, feature = "cpu-arm-aprofile-vfp"))]
mod vfptests;

// The conformance runner reads a downloaded corpus off the filesystem, so it
// exists only where there is one (`ROADMAP.md` §12).
#[cfg(all(test, feature = "std"))]
mod conformance;

use ::core::fmt;
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::{
    DebugTranslation, Device, DeviceClass, Export, ExportId, Initiator, PropertySpec, RealizeCtx,
    ResetKind, SinkPin,
};
use rsemu_core::error::{Error, Result};
use rsemu_core::exec::observe::{AccessKinds, AccessWatch};
use rsemu_core::exec::{Exit, ExitMask, ExitReason, ExitingCore, Run};
use rsemu_core::props::{Props, ValueKind};
use rsemu_core::registry::Registry;
use rsemu_core::sched::{Budget, Consumed, TickCursor};
use rsemu_core::space::{AddressSpace, MemAttrs, MonitorSlot, RequesterId};
use rsemu_core::state::{ChunkReader, ChunkWriter, Sink, Source};
use rsemu_core::sync::{self, AtomicBool, AtomicU32, AtomicU64, LockRank, Ordering};
use rsemu_core::value::Endian;
use rsemu_core::wire::{FanIn, Level, Resolve, WireId, WireSink, WireSource};

pub use arch::{Arch, Extensions, Version, Vfp};
use cp::{Coprocessor, FlatMmu, Mmu, Tlb};
use cp15::Cp15;
use cp15v7::Cp15v7;
use exec::{Derived, Exec, State};
use monitor::{GlobalMonitor, LocalMonitor};

pub use exec::Exception;

/// Execution backend selected for an A-profile core. Engine state is
/// derived, so a snapshot can be restored on a different backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Engine {
    /// Execute one decoded instruction at a time.
    #[default]
    Interp,
    /// Translate integer blocks to the portable IR.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    Jit,
    /// Translate to host code where a native backend is available,
    /// otherwise run the same blocks on the portable backend.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    JitHost,
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
const ENGINES: &[&str] = &["interp", "jit", "jit-host"];
#[cfg(not(feature = "cpu-arm-aprofile-lift"))]
const ENGINES: &[&str] = &["interp"];

/// The current program status register's bits (ARM ARM A2.5).
pub mod psr {
    /// Negative — bit 31.
    pub const N: u32 = 1 << 31;
    /// Zero — bit 30.
    pub const Z: u32 = 1 << 30;
    /// Carry, and "not borrow" on a subtract — bit 29.
    pub const C: u32 = 1 << 29;
    /// Signed overflow — bit 28.
    pub const V: u32 = 1 << 28;
    /// Sticky saturation, set by the DSP extensions and cleared only by an
    /// explicit `MSR` — bit 27.
    pub const Q: u32 = 1 << 27;
    /// Jazelle state — bit 24 (ARMv5TEJ and later; always clear here, since
    /// Jazelle is trivial).
    pub const J: u32 = 1 << 24;
    /// The four greater-than-or-equal flags the ARMv6 parallel add/subtract
    /// instructions set and `SEL` reads — bits 19..16.
    pub const GE: u32 = 0xf << 16;
    /// Big-endian data accesses (ARMv6, `SETEND`) — bit 9.
    pub const E: u32 = 1 << 9;
    /// Asynchronous (imprecise) abort mask (ARMv6) — bit 8.
    pub const A: u32 = 1 << 8;
    /// The Thumb-2 `IT` block state, split across bits 26..25 (`IT[1:0]`) and
    /// 15..10 (`IT[7:2]`) (DDI 0406C A2.5.2).
    pub const IT: u32 = 0x0600_fc00;
    /// IRQ disable — bit 7.
    pub const I: u32 = 1 << 7;
    /// FIQ disable — bit 6.
    pub const F: u32 = 1 << 6;
    /// Thumb state — bit 5.
    pub const T: u32 = 1 << 5;
    /// The five-bit mode field.
    pub const MODE: u32 = 0x1f;
}

/// What [`Exit::detail`](rsemu_core::exec::Exit::detail) carries for a
/// [`FAULT`](rsemu_core::exec::ExitReason::FAULT) exit from this core.
///
/// The architecture-independent half — the address and whether it was a
/// read, a write or a fetch — is in the exit's `address` and `access`; this
/// is the AArch32 half, for a consumer that knows it is running one. A
/// [`SYSCALL`](rsemu_core::exec::ExitReason::SYSCALL) exit's detail is the
/// `SVC` immediate and a
/// [`BREAKPOINT`](rsemu_core::exec::ExitReason::BREAKPOINT) exit's the
/// `BKPT` one; neither uses these.
///
/// | Bits | Holds |
/// | --- | --- |
/// | 7..0 | [`VECTOR`](fault_detail::VECTOR): the vector offset of the exception the guest would have taken — [`UNDEFINED`](fault_detail::UNDEFINED), [`PREFETCH_ABORT`](fault_detail::PREFETCH_ABORT) or [`DATA_ABORT`](fault_detail::DATA_ABORT) (DDI 0406C B1.8.1) |
/// | 8 | [`FP_ACCESS`](fault_detail::FP_ACCESS): the Undefined Instruction was a floating-point instruction with the unit switched off |
/// | 63..32 | for an abort, the fault status register CP15 would have latched: `DFSR` with `WnR` in bit 11 (B4.1.52), or `IFSR` (B4.1.96), in the ARMv7 short-descriptor format — [`fsr`](fault_detail::fsr) extracts it |
pub mod fault_detail {
    /// The field holding the vector offset.
    pub const VECTOR: u64 = 0xff;
    /// An Undefined Instruction exception (vector offset `0x04`).
    pub const UNDEFINED: u64 = 0x04;
    /// A Prefetch Abort (vector offset `0x0c`): an instruction fetch failed.
    pub const PREFETCH_ABORT: u64 = 0x0c;
    /// A Data Abort (vector offset `0x10`): a load or a store failed.
    pub const DATA_ABORT: u64 = 0x10;
    /// Set beside [`UNDEFINED`] when the instruction was a VFP one and
    /// `CPACR` denied `cp10`/`cp11` or `FPEXC.EN` was clear (DDI 0406C,
    /// "Enabling Advanced SIMD and floating-point support"). The same
    /// rationale as AArch64's `FP_ACCESS` exit: "this thread touched the
    /// FPU" is the event a lazy context switch is built on.
    pub const FP_ACCESS: u64 = 1 << 8;
    /// Where the fault status register value starts.
    pub const FSR_SHIFT: u32 = 32;
    /// The `IFSR` of a `BKPT` nobody was listening for: a debug event (DDI
    /// 0406C B4.1.96, `FS` 0b00010). With [`PREFETCH_ABORT`] it is how a
    /// mask that names `FAULT` and no `BREAKPOINT` is shown the instruction.
    pub const IFSR_DEBUG: u64 = 0x02;

    /// The fault status register value an abort's `detail` carries.
    #[must_use]
    pub const fn fsr(detail: u64) -> u32 {
        (detail >> FSR_SHIFT) as u32
    }
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

/// One of the processor's seven modes (ARM ARM A2.2).
///
/// A `#[repr(transparent)]` newtype rather than an enum, because the field is
/// five bits and guest code can put any of the thirty-two values in it; an
/// enum would have to have a `Reserved(u8)` arm anyway and would lose the free
/// round trip through `CPSR` (CLAUDE.md, "Type conventions").
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mode(pub u8);

impl Mode {
    /// Unprivileged. The only mode with no `SPSR`, and the only one that
    /// cannot change mode.
    pub const USER: Mode = Mode(0b1_0000);
    /// Fast interrupt. Banks `R8`–`R14` rather than just `R13`–`R14`, which is
    /// the whole reason FIQ is fast.
    pub const FIQ: Mode = Mode(0b1_0001);
    /// Interrupt.
    pub const IRQ: Mode = Mode(0b1_0010);
    /// Supervisor: entered by reset and by `SWI`.
    pub const SUPERVISOR: Mode = Mode(0b1_0011);
    /// Abort: entered by a prefetch or data abort.
    pub const ABORT: Mode = Mode(0b1_0111);
    /// Undefined: entered by an undefined instruction.
    pub const UNDEFINED: Mode = Mode(0b1_1011);
    /// System: privileged, but shares the User register bank and has no
    /// `SPSR`.
    pub const SYSTEM: Mode = Mode(0b1_1111);

    /// Every mode, in the order a debugger should list them.
    pub const ALL: &'static [Mode] = &[
        Mode::USER,
        Mode::FIQ,
        Mode::IRQ,
        Mode::SUPERVISOR,
        Mode::ABORT,
        Mode::UNDEFINED,
        Mode::SYSTEM,
    ];

    /// Which `R13`/`R14` bank this mode uses.
    ///
    /// User and System share bank 0 — that is what System mode is *for*. A
    /// mode value the architecture does not define is UNPREDICTABLE; mapping
    /// it to the User bank keeps the core deterministic instead of panicking
    /// on guest data.
    #[must_use]
    pub const fn bank(self) -> usize {
        match self.0 & 0x1f {
            0b1_0001 => 1,
            0b1_0010 => 2,
            0b1_0011 => 3,
            0b1_0111 => 4,
            0b1_1011 => 5,
            _ => 0,
        }
    }

    /// Which `SPSR` this mode has, if any.
    ///
    /// `None` for User and System, which is why an exception return from
    /// either is UNPREDICTABLE.
    #[must_use]
    pub const fn spsr_index(self) -> Option<usize> {
        match self.bank() {
            0 => None,
            n => Some(n - 1),
        }
    }

    /// Whether the mode is privileged. Everything except User.
    #[must_use]
    pub const fn is_privileged(self) -> bool {
        self.0 & 0x1f != Mode::USER.0
    }

    /// Whether this is one of the seven modes the architecture defines.
    #[must_use]
    pub const fn is_defined(self) -> bool {
        matches!(
            self.0 & 0x1f,
            0b1_0000 | 0b1_0001 | 0b1_0010 | 0b1_0011 | 0b1_0111 | 0b1_1011 | 0b1_1111
        )
    }

    /// The short name a debugger prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self.0 & 0x1f {
            0b1_0000 => "usr",
            0b1_0001 => "fiq",
            0b1_0010 => "irq",
            0b1_0011 => "svc",
            0b1_0111 => "abt",
            0b1_1011 => "und",
            0b1_1111 => "sys",
            _ => "???",
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// Registers
// ---------------------------------------------------------------------------

/// The architectural register file, banked registers and `SPSR`s included.
///
/// Public and `Copy` because a debugger, a tracer, a test and a snapshot all
/// want to read it out and put it back. The sixteen visible registers live in
/// [`Regs::r`]; the shadow banks hold whatever the *current* mode is not
/// using, and [`Regs::set_mode`] is the only thing that moves values between
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Regs {
    /// The sixteen currently visible registers. `r[15]` is the PC.
    pub r: [u32; 16],
    /// The current program status register.
    pub cpsr: u32,
    /// `R13` and `R14` for the bank *not* currently loaded, indexed by
    /// [`Mode::bank`]. The entry for the current mode is stale by
    /// construction.
    pub banked_sp_lr: [[u32; 2]; 6],
    /// `R8`–`R12`, index 0 for every non-FIQ mode and index 1 for FIQ.
    pub banked_r8_r12: [[u32; 5]; 2],
    /// The five `SPSR`s, indexed by [`Mode::spsr_index`].
    pub spsr: [u32; 5],
}

impl Regs {
    /// The state a reset leaves behind: Supervisor mode, both interrupts
    /// masked, ARM state (ARM ARM A2.6.2).
    ///
    /// Every general register is zero. Real hardware leaves them undefined;
    /// zero is the reproducible choice, and determinism is a first-class mode
    /// (`ROADMAP.md` §0).
    #[must_use]
    pub const fn new() -> Regs {
        Regs {
            r: [0; 16],
            cpsr: Mode::SUPERVISOR.0 as u32 | psr::I | psr::F,
            banked_sp_lr: [[0; 2]; 6],
            banked_r8_r12: [[0; 5]; 2],
            spsr: [0; 5],
        }
    }

    /// The current mode.
    #[must_use]
    pub const fn mode(&self) -> Mode {
        Mode((self.cpsr & psr::MODE) as u8)
    }

    /// Whether the core is in Thumb state.
    #[must_use]
    pub const fn is_thumb(&self) -> bool {
        self.cpsr & psr::T != 0
    }

    /// The program counter.
    #[must_use]
    pub const fn pc(&self) -> u32 {
        self.r[15]
    }

    /// The `SPSR` of the current mode, or `None` in User and System.
    #[must_use]
    pub const fn spsr(&self) -> Option<u32> {
        match self.mode().spsr_index() {
            Some(i) => Some(self.spsr[i]),
            None => None,
        }
    }

    /// Write the current mode's `SPSR`. A no-op in User and System.
    pub const fn set_spsr(&mut self, value: u32) {
        if let Some(i) = self.mode().spsr_index() {
            self.spsr[i] = value;
        }
    }

    /// Change mode, moving the banked registers with it.
    ///
    /// This is the only place register banking happens, which is what makes it
    /// possible to reason about at all: everything else — exception entry,
    /// `MSR`, an exception return — funnels through here.
    pub const fn set_mode(&mut self, to: Mode) {
        let from = self.mode();
        if from.0 & 0x1f == to.0 & 0x1f {
            return;
        }
        let (old_bank, new_bank) = (from.bank(), to.bank());
        if old_bank != new_bank {
            self.banked_sp_lr[old_bank][0] = self.r[13];
            self.banked_sp_lr[old_bank][1] = self.r[14];
            self.r[13] = self.banked_sp_lr[new_bank][0];
            self.r[14] = self.banked_sp_lr[new_bank][1];
        }
        // FIQ banks five more registers than anyone else, so the swap only
        // happens when FIQ is on exactly one side of the transition.
        let old_fiq = old_bank == 1;
        let new_fiq = new_bank == 1;
        if old_fiq != new_fiq {
            let (out, into) = if old_fiq { (1, 0) } else { (0, 1) };
            let mut i = 0;
            while i < 5 {
                self.banked_r8_r12[out][i] = self.r[8 + i];
                self.r[8 + i] = self.banked_r8_r12[into][i];
                i += 1;
            }
        }
        self.cpsr = (self.cpsr & !psr::MODE) | ((to.0 as u32) & psr::MODE);
    }

    /// Write the whole `CPSR`, banking registers if the mode changed.
    ///
    /// This is what an exception return does, and what `MSR CPSR_c` does. A
    /// bare assignment to [`Regs::cpsr`] would change the mode field without
    /// moving the registers, which is the classic way to corrupt a stack
    /// pointer.
    ///
    /// `M[4]` — bit 4 of the mode field — is forced set. It is the bit that
    /// distinguishes the 26-bit modes from the 32-bit ones, and no ARMv5 part
    /// implements the 26-bit modes, so on real hardware it reads as one and
    /// cannot be cleared. An `SPSR` has no such constraint, which is why this
    /// is here and not in [`Regs::set_spsr`].
    pub const fn write_cpsr(&mut self, value: u32) {
        let value = value | 0x10;
        self.set_mode(Mode((value & psr::MODE) as u8));
        self.cpsr = value;
    }

    /// Read register `index` as some *other* mode would see it.
    ///
    /// What `LDM`/`STM` with the `S` bit needs, and what a debugger showing
    /// every bank needs.
    #[must_use]
    pub const fn reg_in_mode(&self, mode: Mode, index: u8) -> u32 {
        let index = (index & 0xf) as usize;
        let current = self.mode();
        if mode.0 & 0x1f == current.0 & 0x1f {
            return self.r[index];
        }
        match index {
            8..=12 => {
                let want_fiq = mode.bank() == 1;
                if want_fiq == (current.bank() == 1) {
                    self.r[index]
                } else {
                    self.banked_r8_r12[if want_fiq { 1 } else { 0 }][index - 8]
                }
            }
            13 | 14 => {
                if mode.bank() == current.bank() {
                    self.r[index]
                } else {
                    self.banked_sp_lr[mode.bank()][index - 13]
                }
            }
            _ => self.r[index],
        }
    }

    /// Write register `index` as some *other* mode would see it.
    pub const fn set_reg_in_mode(&mut self, mode: Mode, index: u8, value: u32) {
        let index = (index & 0xf) as usize;
        let current = self.mode();
        if mode.0 & 0x1f == current.0 & 0x1f {
            self.r[index] = value;
            return;
        }
        match index {
            8..=12 => {
                let want_fiq = mode.bank() == 1;
                if want_fiq == (current.bank() == 1) {
                    self.r[index] = value;
                } else {
                    self.banked_r8_r12[if want_fiq { 1 } else { 0 }][index - 8] = value;
                }
            }
            13 | 14 => {
                if mode.bank() == current.bank() {
                    self.r[index] = value;
                } else {
                    self.banked_sp_lr[mode.bank()][index - 13] = value;
                }
            }
            _ => self.r[index] = value,
        }
    }
}

impl Default for Regs {
    fn default() -> Regs {
        Regs::new()
    }
}

impl fmt::Display for Regs {
    /// The one-line form a trace log wants.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, value) in self.r.iter().enumerate() {
            write!(f, "r{i}:{value:08x} ")?;
        }
        write!(
            f,
            "cpsr:{:08x} [{}{}{}{}{}{}{}{} {}]",
            self.cpsr,
            if self.cpsr & psr::N != 0 { 'N' } else { 'n' },
            if self.cpsr & psr::Z != 0 { 'Z' } else { 'z' },
            if self.cpsr & psr::C != 0 { 'C' } else { 'c' },
            if self.cpsr & psr::V != 0 { 'V' } else { 'v' },
            if self.cpsr & psr::Q != 0 { 'Q' } else { 'q' },
            if self.cpsr & psr::I != 0 { 'I' } else { 'i' },
            if self.cpsr & psr::F != 0 { 'F' } else { 'f' },
            if self.cpsr & psr::T != 0 { 'T' } else { 't' },
            self.mode()
        )
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// How this particular part differs from the generic ARMv5TE.
///
/// Construction properties, never `#[cfg]`: one build of rsemu has to be able
/// to run two ARM machines with different vector placement and different
/// endianness at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// This core's identity in `MemAttrs::requester`, for an IOMMU or a
    /// per-master filter.
    pub requester: RequesterId,
    /// Byte order for data accesses.
    ///
    /// ARMv5 supports a big-endian data path. The core presents a
    /// byte-addressed memory and assembles multi-byte values in this order,
    /// swapping only where the region it is talking to declares a different
    /// one (`ROADMAP.md` §4.1's per-region endianness). For word-aligned
    /// accesses that is exactly ARMv5's BE-32; for sub-word accesses it is the
    /// byte-invariant reading, because the byte-lane muxing BE-32 describes is
    /// a property of the memory system rather than of the core.
    pub endian: Endian,
    /// Put the exception vectors at `0xffff0000` from reset.
    ///
    /// This is the `VINITHI` input. It sets the *reset value* of CP15's `V`
    /// bit when the core has a CP15, and is the whole answer when it does not;
    /// either way guest code that clears `V` moves the vectors back down, which
    /// is what hardware does.
    pub high_vectors: bool,
    /// Take a Data Abort on an unaligned access rather than rotating.
    ///
    /// CP15's `A` bit, and the strap that sets its reset value. Off by default,
    /// because that is ARMv5's reset state: with it clear an unaligned `LDR`
    /// rotates the loaded word (ARM ARM A2.8.2).
    pub alignment_faults: bool,
    /// What a store of `R15` writes: the instruction's address plus this.
    ///
    /// The architecture permits eight or twelve and leaves the choice to the
    /// implementation (ARM ARM A4.1.99). ARM926EJ-S stores plus eight;
    /// ARM7TDMI stores plus twelve, which is what the public conformance
    /// corpus was generated against.
    pub store_pc_offset: u8,
    /// Which system control coprocessor to build the core with.
    ///
    /// [`System::None`] is the default and is what every existing board asks
    /// for; [`System::Arm926EjS`] adds CP15 and the VMSAv5 MMU. See [`System`]
    /// for why an MMU is a construction property and not a connection.
    pub system: System,
    /// Which architecture version and extensions the part implements.
    ///
    /// Decode consults this: an instruction the configured part does not have
    /// takes an Undefined Instruction exception rather than executing, because
    /// that is how guests probe for features (`ROADMAP.md` §6.1.1).
    pub arch: Arch,
    /// This core's number within its cluster: `MPIDR.Aff0`, `0..=3` on a
    /// Cortex-A9 MPCore. Read only by an ARMv7 CP15.
    pub cpu_id: u8,
    /// The cluster's number: `MPIDR.Aff1`, the `CLUSTERID` input.
    pub cluster_id: u8,
    /// The MPCore private peripheral base — the `PERIPHBASE` input, which
    /// `CBAR` (`MRC p15, 4, Rd, c15, c0, 0`) reports so software can find the
    /// SCU, the GIC and the private timers (DDI 0407 1.5). Bits 12..0 are not
    /// part of the value.
    pub periphbase: u32,
}

impl Config {
    /// Keep CPACR, VFP storage and execution in agreement even for
    /// hand-assembled configurations passed to the infallible constructor.
    fn supports_integer_simd(&self) -> bool {
        #[cfg(feature = "cpu-arm-aprofile-neon")]
        {
            self.system == System::CortexA53A32 && self.arch == Arch::CORTEX_A53_A32_SIMD
        }
        #[cfg(not(feature = "cpu-arm-aprofile-neon"))]
        {
            false
        }
    }

    /// An ARM926EJ-S **macrocell**: little-endian, low vectors, no alignment
    /// faults, `STR pc` storing the instruction's address plus eight, and no
    /// system coprocessor.
    ///
    /// The part with its CP15 is [`ARM926EJS_MMU`](Config::ARM926EJS_MMU), and
    /// the split is deliberate rather than a naming accident. A real
    /// ARM926EJ-S has CP15, so this constant is the smaller claim — but it is
    /// the one two consumers need: the ARMv4T conformance corpus and the
    /// ARMv7E-M differential tester both use this core as an *oracle*, and an
    /// oracle that answers `MCR p15` instead of taking an Undefined Instruction
    /// exception is answering a different question. Anything modelling a board
    /// should say `ARM926EJS_MMU` or `cp15 = "arm926ejs"`.
    pub const ARM926EJS: Config = Config {
        requester: RequesterId::ANONYMOUS,
        endian: Endian::Little,
        high_vectors: false,
        alignment_faults: false,
        store_pc_offset: 8,
        // The macrocell without its CP15, which is what this core was before
        // one existed and what every board that does not ask still gets.
        system: System::None,
        arch: Arch::V5TE,
        cpu_id: 0,
        cluster_id: 0,
        periphbase: 0,
    };

    /// A whole ARM926EJ-S: the same core with its system control coprocessor,
    /// the VMSAv5 MMU and the part's identification registers.
    ///
    /// The MMU is still *off* — c1's `M` bit is clear out of reset — so a core
    /// built this way executes identically to [`ARM926EJS`](Config::ARM926EJS)
    /// until guest code turns it on.
    pub const ARM926EJS_MMU: Config = Config {
        system: System::Arm926EjS,
        ..Config::ARM926EJS
    };

    /// A Cortex-A9 MPCore core: ARMv7-A with its CP15 and the VMSAv7 MMU,
    /// CPU 0 of cluster 0, private peripherals at zero until the board says
    /// otherwise with [`periphbase`](Config::periphbase).
    ///
    /// The MMU is off out of reset, and so are the caches this model does not
    /// have.
    pub const CORTEX_A9: Config = Config {
        system: System::CortexA9,
        arch: Arch::CORTEX_A9,
        ..Config::ARM926EJS
    };

    /// AArch32 on Cortex-A53. A32/T32, hardware divide, VFPv3, Generic
    /// Timer and the short-descriptor MMU. No AArch64 transitions, EL2,
    /// EL3, LPAE or Advanced SIMD. See [`Arm::with_counter`].
    pub const CORTEX_A53_A32: Config = Config {
        system: System::CortexA53A32,
        arch: Arch::CORTEX_A53_A32,
        ..Config::ARM926EJS
    };

    /// The AArch32 Cortex-A53 with Advanced SIMD.
    /// The normal `CORTEX_A53_A32` preset is unchanged in the same build.
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    pub const CORTEX_A53_A32_SIMD: Config = Config {
        arch: Arch::CORTEX_A53_A32_SIMD,
        ..Self::CORTEX_A53_A32
    };

    /// An ARM1176JZF-S: ARMv6KZ with its CP15 — the VMSAv6 MMU in both its
    /// page-table formats, the part's identification registers, the cache and
    /// TLB maintenance operations, CP15 wait-for-interrupt and the performance
    /// monitor — and, with `cpu-arm-aprofile-vfp`, a VFPv2 unit. The core of a
    /// BCM2835 (Raspberry Pi Zero, A, B, B+).
    ///
    /// The MMU is off out of reset, `SCTLR.U` and `SCTLR.XP` are clear (the
    /// `UBITINIT` strap low), and the core is in the Secure state it never
    /// leaves; see [`cp15v7`]'s notes on the ARM1176.
    pub const ARM1176JZFS: Config = Config {
        system: System::Arm1176,
        arch: Arch::ARM1176JZFS,
        ..Config::ARM926EJS
    };

    /// An ARM7TDMI-shaped configuration: the same core, but storing `R15` as
    /// the instruction plus twelve.
    ///
    /// The instruction set is still ARMv5TE — this only changes the one
    /// implementation-defined value that the ARMv4T conformance corpus
    /// observes.
    pub const ARM7TDMI: Config = Config {
        store_pc_offset: 12,
        ..Config::ARM926EJS
    };

    /// Same configuration, with a different requester id.
    #[must_use]
    pub const fn with_requester(mut self, id: RequesterId) -> Config {
        self.requester = id;
        self
    }

    /// Same configuration, in the given byte order.
    #[must_use]
    pub const fn with_endian(mut self, endian: Endian) -> Config {
        self.endian = endian;
        self
    }

    /// Same configuration, with the vectors at `0xffff0000`.
    #[must_use]
    pub const fn with_high_vectors(mut self, high: bool) -> Config {
        self.high_vectors = high;
        self
    }

    /// Same configuration, with alignment checking on or off.
    #[must_use]
    pub const fn with_alignment_faults(mut self, on: bool) -> Config {
        self.alignment_faults = on;
        self
    }
}

impl Default for Config {
    fn default() -> Config {
        Config::ARM926EJS
    }
}

// ---------------------------------------------------------------------------
// Interrupt inputs
// ---------------------------------------------------------------------------

/// The two interrupt inputs, kept outside the execution lock.
///
/// Atomics rather than fields under the mutex: a device asserting IRQ from
/// inside a write the CPU itself issued would otherwise re-enter the CPU's own
/// critical section, which is a deadlock under `native-std` and a panic under
/// `single`. Both ARM interrupt inputs are level-sensitive, so there is no
/// edge latch to keep either (`ROADMAP.md` §4.7).
#[derive(Debug)]
pub(crate) struct Lines {
    irq: AtomicBool,
    fiq: AtomicBool,
    /// A reset asked for by the `reset` pin, latched until the next step folds
    /// it into the execution state.
    ///
    /// A latch rather than a direct write to `State::reset_pending`, because a
    /// wire is driven from inside whatever device changed it — often from
    /// inside an access this very core issued — and reaching for the session
    /// lock there would re-enter the core's own critical section
    /// (`ROADMAP.md` §4.7).
    reset: AtomicBool,
    /// An event another core's `SEV` sent, latched the same way and for the
    /// same reason as `reset`: whoever sends it must not need this core's
    /// execution lock.
    event: AtomicBool,
    // Weak references keep a detached member from retaining the cluster.
    peers: sync::Mutex<Vec<alloc::sync::Weak<Lines>>>,
    /// Held in reset by the `hold` input: the core executes nothing until it
    /// is released, and the release is a reset.
    hold: AtomicBool,
    /// Exceptions taken, for the `exc` trace channel (read by
    /// [`Lines::exception_report`]).
    ///
    /// Here because this is the wiring the core already keeps outside its
    /// execution lock and outside its architectural state: not serialized,
    /// not in the state hash, and untouched by a reset or a snapshot restore,
    /// which is what the channel's counters must be. `Exec` is lent a
    /// reference at its one construction site and counts in
    /// `Exec::take_exception`, the entry every exception goes through.
    exceptions: rsemu_core::trace::Exceptions,
    /// The part has the Cryptographic Extension: the Cortex-A53's
    /// `CRYPTODISABLE` strap, inverted. Here rather than in [`Config`]
    /// because both the interpreter and the CP15 that reports `ID_ISAR5`
    /// already hold this, and because it is set once, before the core runs
    /// ([`Arm::with_crypto`]).
    crypto: AtomicBool,
}

impl Default for Lines {
    fn default() -> Lines {
        Lines {
            irq: AtomicBool::new(false),
            fiq: AtomicBool::new(false),
            reset: AtomicBool::new(false),
            event: AtomicBool::new(false),
            peers: sync::Mutex::with_rank(LockRank::LEAF, Vec::new()),
            hold: AtomicBool::new(false),
            exceptions: rsemu_core::trace::Exceptions::new(Lines::EXCEPTION_CODES),
            crypto: AtomicBool::new(false),
        }
    }
}

impl Lines {
    /// Whether the part has the Cryptographic Extension.
    #[inline]
    pub(crate) fn crypto(&self) -> bool {
        self.crypto.load(Ordering::Relaxed)
    }

    fn join(&self, other: &Arc<Self>) {
        let mut peers = self.peers.lock();
        let link = Arc::downgrade(other);
        if !peers.iter().any(|p| p.ptr_eq(&link)) {
            peers.push(link);
        }
    }

    fn signal_peers(&self) {
        for peer in self
            .peers
            .lock()
            .iter()
            .filter_map(alloc::sync::Weak::upgrade)
        {
            peer.event.store(true, Ordering::Release);
        }
    }

    /// The `exc` code space: the exception's vector offset divided by four
    /// (ARM ARM A2.6, "Exception vectors"; DDI 0406C B1.8.1), which is the
    /// number the architecture already gives each one. Eight slots cover the
    /// table; reset (0) is never counted — it is not something the guest
    /// took — and 5, the reserved slot (Hyp trap on a part with the
    /// Virtualization Extensions, which this core does not model), is never
    /// raised.
    const EXCEPTION_CODES: u32 = 8;

    /// Every exception taken so far, named by its vector. `BKPT` is counted
    /// under `prefetch-abort`, because that is the exception it takes (ARM ARM
    /// A2.6.5): the row says what the guest's handler saw.
    fn exception_report(&self) -> Vec<rsemu_core::trace::ExceptionCount> {
        self.exceptions.report(|code| {
            let (name, asynchronous) = match code {
                0 => ("reset", false),
                1 => ("undefined", false),
                2 => ("svc", false),
                3 => ("prefetch-abort", false),
                4 => ("data-abort", false),
                5 => ("hyp-trap", false),
                6 => ("irq", true),
                7 => ("fiq", true),
                _ => return (alloc::format!("vector-{code}"), false),
            };
            (String::from(name), asynchronous)
        })
    }

    fn snapshot(&self) -> (bool, bool) {
        (
            self.irq.load(Ordering::Acquire),
            self.fiq.load(Ordering::Acquire),
        )
    }

    fn restore(&self, (irq, fiq): (bool, bool)) {
        self.irq.store(irq, Ordering::Release);
        self.fiq.store(fiq, Ordering::Release);
    }

    /// Latch a reset request. Cleared by whoever folds it into the state.
    fn request_reset(&self) {
        self.reset.store(true, Ordering::Release);
    }

    /// Consume the latch, reporting whether one was owed.
    ///
    /// A load before the read-modify-write, here and in
    /// [`Lines::take_event`]: both are asked once per instruction, the answer
    /// is nearly always "no", and a `swap` is a locked operation on the hosts
    /// that have one even when nothing contends. A request that lands between
    /// the two is taken by the next step, which is where it would have landed
    /// had it arrived a moment later.
    fn take_reset_request(&self) -> bool {
        self.reset.load(Ordering::Acquire) && self.reset.swap(false, Ordering::AcqRel)
    }

    /// Consume a pending event, reporting whether one was sent.
    fn take_event(&self) -> bool {
        self.event.load(Ordering::Acquire) && self.event.swap(false, Ordering::AcqRel)
    }

    /// Hold or release the core. A release latches a reset, so the core
    /// starts from its reset address the way a part leaving reset does.
    fn set_hold(&self, held: bool) {
        let was = self.hold.swap(held, Ordering::AcqRel);
        if was && !held {
            self.request_reset();
        }
    }
}

/// [`ExportId::RESET_ADDRESS`]'s "no address": reset takes the architectural
/// vector.
pub const NO_RESET_ADDRESS: u64 = u64::MAX;

/// Which system control coprocessor the core is built with.
///
/// **This is how a `.machine` file asks for an MMU**, and it is deliberately a
/// construction property rather than a new connection mechanism. `CLAUDE.md`
/// and `ROADMAP.md` §4.4 both push back hard on inventing a fourth way for two
/// things to find each other — `Device::export` absorbed three of them — and
/// none of the existing three fits: CP15 is not a region, not a wire, and not a
/// handle one *device* publishes for another. It is part of the CPU. The ARM
/// ARM says so by specifying it in the architecture manual rather than leaving
/// it to a SoC's, and the RISC-V core here already agrees, carrying its own
/// Sv32/Sv39 MMU inside `cpu::riscv`.
///
/// So a machine file writes `cp15 = "arm926ejs"` on its `cpu.arm` object and
/// gets one, exactly as a 6502 writes `variant = "rp2a03"`. What is left behind
/// [`cp::Coprocessor`] and [`cp::Mmu`] is what those traits were always for: a
/// coprocessor the *SoC* adds, and an MMU that is not this architecture's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum System {
    /// None. Addresses are physical, the vectors are where the straps put them,
    /// and a coprocessor instruction is Undefined — an ARM926EJ-S macrocell
    /// with its CP15 left out, which is what this core was until now.
    None,
    /// An ARM926EJ-S CP15: the VMSAv5 MMU, the domain model, the fault
    /// registers, and the part's identification values.
    Arm926EjS,
    /// A Cortex-A9 CP15: the VMSAv7 short-descriptor MMU with `TTBR0`/`TTBR1`,
    /// execute-never and the access flag, the ARMv7 fault registers, `VBAR`,
    /// `CPACR`, the thread-ID registers, and the part's identification and
    /// MPCore registers. What `cpu = "cortex-a9"` gets unless the machine
    /// says otherwise. See [`cp15v7`].
    CortexA9,
    /// An ARM1176JZF-S CP15: the VMSAv6 MMU — the ARMv6 page-table format
    /// (`SCTLR.XP` set), which is the VMSAv7 short-descriptor format, and the
    /// backwards-compatible one with subpage permissions (`XP` clear) — the
    /// ARMv6 cache, TLB and barrier operations, `c7, c0, 4` wait for
    /// interrupt, the c15 performance monitor with a counting cycle counter,
    /// and the part's identification registers. What
    /// `cpu = "arm1176jzf-s"` gets. Built on [`cp15v7::Cp15v7`].
    Arm1176,
    /// The Cortex-A53 AArch32 subset, including the Generic Timer.
    CortexA53A32,
}

impl System {
    /// The name a `.machine` file writes.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            System::None => "none",
            System::Arm926EjS => "arm926ejs",
            System::CortexA9 => "cortex-a9",
            System::CortexA53A32 => "cortex-a53-a32",
            System::Arm1176 => "arm1176",
        }
    }

    /// Every name the `cp15` property accepts.
    pub const NAMES: &'static [&'static str] = &[
        "none",
        "arm926ejs",
        "cortex-a9",
        "arm1176",
        "cortex-a53-a32",
    ];

    /// Parse one of [`NAMES`](System::NAMES).
    ///
    /// Not `FromStr`: this is infallible-with-`None` rather than an error
    /// type, because the caller that has one — `or_enum` — has already
    /// produced the good error message and only needs the value.
    #[must_use]
    pub fn parse(name: &str) -> Option<System> {
        match name {
            "none" => Some(System::None),
            "arm926ejs" => Some(System::Arm926EjS),
            "cortex-a9" => Some(System::CortexA9),
            "cortex-a53-a32" => Some(System::CortexA53A32),
            "arm1176" => Some(System::Arm1176),
            _ => None,
        }
    }
}

/// The optional instruction-set features of one built core
/// ([`Arm::features`]).
///
/// The names are the ones Linux's 32-bit Arm `HWCAP`/`HWCAP2` bits use, so
/// an embedder maps them one for one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
#[allow(clippy::struct_excessive_bools)] // It is a set of independent flags.
pub struct Features {
    /// Advanced SIMD (`HWCAP_NEON`).
    pub advsimd: bool,
    /// `CRC32*` and `CRC32C*` (`HWCAP2_CRC32`).
    pub crc32: bool,
    /// `AESE`, `AESD`, `AESMC`, `AESIMC` (`HWCAP2_AES`).
    pub aes: bool,
    /// `VMULL.P64` (`HWCAP2_PMULL`).
    pub pmull: bool,
    /// The `SHA1*` instructions (`HWCAP2_SHA1`).
    pub sha1: bool,
    /// The `SHA256*` instructions (`HWCAP2_SHA2`).
    pub sha2: bool,
}

impl Features {
    /// `ID_ISAR5` (DDI 0487 G8.2.86) as these features make it read:
    /// `AES` = 2 (with `VMULL.P64`) in bits 7:4, `SHA1` in 11:8, `SHA2` in
    /// 15:12, `CRC32` in 19:16.
    #[must_use]
    pub const fn id_isar5(self) -> u32 {
        let aes = match (self.aes, self.pmull) {
            (true, true) => 2,
            (true, false) => 1,
            _ => 0,
        };
        aes << 4 | (self.sha1 as u32) << 8 | (self.sha2 as u32) << 12 | (self.crc32 as u32) << 16
    }
}

/// Which interrupt input a pin drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Interrupt {
    /// The maskable input, masked by `CPSR.I`.
    Irq,
    /// The fast input, masked by `CPSR.F`, which banks five extra registers.
    Fiq,
}

// ---------------------------------------------------------------------------
// The core
// ---------------------------------------------------------------------------

/// Everything the interpreter mutates, behind one lock.
struct Session {
    state: State,
    space: Option<Arc<AddressSpace>>,
    mmu: Arc<dyn Mmu>,
    coprocessors: [Option<Arc<dyn Coprocessor>>; 16],
    /// The software TLB. Derived state: never serialized, emptied by reset, by
    /// a snapshot restore, and by either generation counter moving.
    tlb: Tlb,
    /// What the core remembers about the address space. Derived state too,
    /// and its own invalidation: see [`Derived`].
    derived: Derived,
    /// The global exclusive monitor, when the machine has several cores.
    global_monitor: Option<Arc<dyn GlobalMonitor>>,
    /// This core's slot in the attached space's exclusive monitor, claimed
    /// with the space and given back when the core is given another one or
    /// dropped (`MonitorSlot`'s own `Drop`).
    slot: Option<MonitorSlot>,
    /// The access watch a consumer attached (`core::exec::observe`,
    /// [`ExitingCore::set_access_watch`]), and what the interpreter keeps
    /// beside it. Configuration: a reset leaves it attached and a snapshot
    /// does not carry it.
    observe: Option<alloc::boxed::Box<crate::observe32::Observing>>,
    /// The [`ExitReason::WATCH`] exit a scheduled run stopped on, until
    /// [`Device::take_access_stop`] takes it. Wiring, not guest state: never
    /// saved, and a reset leaves it.
    access_stop: Option<Exit>,
    /// The system counter the embedder attached
    /// ([`Arm::attach_counter`]). Wiring: a reset leaves it attached and a
    /// snapshot does not carry it.
    counter: Option<Arc<dyn crate::counter::CounterSource>>,
}

impl Session {
    fn clear_exclusive(&mut self) {
        self.state.clear_exclusive(self.slot.as_ref());
    }

    /// Whether an access pass is armed (`ExitingCore::access_pass`).
    fn access_pass(&self) -> bool {
        self.observe
            .as_deref()
            .is_some_and(crate::observe32::Observing::pass)
    }

    /// Arm the access pass or take it back.
    ///
    /// The pass lives beside the watch, and with no watch attached what
    /// holds it is kept for it alone until it is spent — so the one field
    /// a step tests says whether there is anything to do.
    fn set_access_pass(&mut self, armed: bool) {
        match self.observe.as_deref_mut() {
            Some(observe) => observe.set_pass(armed),
            None => self.observe = crate::observe32::Observing::new(None, armed),
        }
        self.settle_observe();
    }

    /// Drop what was kept for a pass alone once the pass is spent. Asked a
    /// budget at a time and where a pass is armed, never an instruction at
    /// a time: until then a core stepped by hand keeps an empty watch,
    /// which costs it the observed path and changes nothing it does.
    fn settle_observe(&mut self) {
        if self
            .observe
            .as_deref()
            .is_some_and(crate::observe32::Observing::idle)
        {
            self.observe = None;
        }
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("state", &self.state)
            .field("space", &self.space.as_ref().map(|s| s.name()))
            .field("mmu", &self.mmu)
            .field(
                "coprocessors",
                &self.coprocessors.iter().filter(|c| c.is_some()).count(),
            )
            .field("tlb", &self.tlb.stats())
            .field("derived", &self.derived)
            .field("global_monitor", &self.global_monitor.is_some())
            .field("slot", &self.slot.as_ref().map(MonitorSlot::id))
            .finish()
    }
}

/// An A-profile ARM core: ARMv5TE, or the A32 half of ARMv7-A, as its
/// [`Config::arch`] says.
///
/// # Locking
///
/// Execution state sits behind one [`sync::Mutex`] at [`LockRank::BUS`]. That
/// rank rather than `DEVICE`, because a CPU is a bus master: it holds this
/// lock while calling into device models, which take their own `DEVICE`-ranked
/// locks, which drive `WIRE`-ranked lines. The ladder runs in the direction
/// calls travel.
///
/// The interrupt inputs are *not* under that lock — they are atomics, so a
/// device asserting IRQ from inside a write the CPU itself issued cannot
/// re-enter the CPU's own critical section.
#[derive(Debug)]
pub struct Arm {
    cfg: Config,
    /// The system control coprocessor, when [`Config::system`] asked for one.
    ///
    /// Held here as well as inside the session because it is *wiring*, not
    /// guest state: it must survive a reset, it is answerable before the core
    /// has ever run, and a monitor or a test wants the concrete type rather
    /// than a `dyn Mmu`.
    cp15: Option<SystemCp>,
    timers: Option<timer::Outputs>,
    lines: Arc<Lines>,
    /// This core's identity in `MemAttrs::requester`, assigned at bind time.
    ///
    /// Separate from [`Config::requester`] because a machine file names no
    /// requester: the machine layer allocates one per initiator and hands it
    /// over in [`Instance::bind`](rsemu_core::machine::Instance::bind), which is
    /// after `new` (`ROADMAP.md` §4.4).
    requester: AtomicU32,
    session: sync::Mutex<Session>,
    /// Where a reset starts the core, when the board says ([`ExportId::RESET_ADDRESS`]):
    /// a SoC whose secondary cores leave reset at an address software wrote
    /// into a boot-address register rather than at the vector. Published as a
    /// cell, so the board's register can write it without reaching this
    /// core's lock; [`NO_RESET_ADDRESS`] means the architectural vector.
    reset_address: Arc<AtomicU64>,
    /// Whether the core starts held (`held = true`), and goes back to held on
    /// a warm reset of the machine.
    held_at_reset: bool,
    /// Set by [`step`](Arm::step) when the core did nothing and will go on
    /// doing nothing until an input changes, so [`run_budget`](Arm::run_budget)
    /// can hand the rest of its budget back at once instead of a cycle at a
    /// time.
    idle: AtomicBool,
    /// The `arm.exclusive` object this core shares a global exclusive
    /// monitor through (`monitor = …`), attached at bind time.
    monitor_link: Option<String>,
    /// The strong end of every pin this core has handed to a wire.
    ///
    /// A net holds its sinks weakly — the machine owns devices and a wire
    /// merely refers to them (§4.3) — so a pin nothing else kept alive would
    /// die on the way out of [`Device::sink`] and the wire would silently
    /// deliver to nothing.
    pins: sync::Mutex<Pins>,
    /// The cursor the machine layer hands every runnable device: where this
    /// core publishes its position before each instruction, so a
    /// lazily-advanced device it reads mid-budget -- a free-running counter,
    /// the BCM2835's system timer -- reads the tick of the access rather than
    /// the tick the budget began on (`core::sched::TickCursor`). Wiring, not
    /// guest state.
    cursor: sync::Mutex<Option<TickCursor>>,
    /// The [`ExitMask`]'s bits: which traps leave the core rather than
    /// vectoring into the guest. Configuration, not guest state — a reset
    /// keeps it and a snapshot does not carry it (`core::exec`).
    exits: AtomicU32,
}

/// A locked session, ready to step.
///
/// Two shapes because a core may be stepped before it has an address space,
/// and then there is nothing for an interpreter to borrow: the inputs are
/// still sampled and a held core still counts its cycle, but nothing
/// executes.
#[cfg(feature = "cpu-arm-aprofile-lift")]
impl Session {
    /// Give the TLB the tables generated code reads its loads and stores
    /// through (`cp::Shadow`) where there is generated code and a space for
    /// them to be over, and take them away otherwise. New ones are empty,
    /// which is what a change of either asks for.
    fn refresh_shadow(&mut self) {
        let native = self
            .derived
            .jit
            .as_ref()
            .and_then(|jit| jit.inlined())
            .is_some();
        // Keep recording walks while a peer is present. The main TLB
        // can stay warm long after it leaves, with no further fills.
        self.tlb
            .set_shadow(self.space.as_ref().filter(|_| native).cloned());
    }
}

enum Runner<'a> {
    /// The ordinary case: an interpreter over the session.
    Attached(Exec<'a>),
    /// No address space yet. Just what a step touches without one.
    Detached {
        /// The architectural state.
        state: &'a mut State,
        /// The software TLB, which a reset empties.
        tlb: &'a mut Tlb,
        /// The attached system counter, if any.
        counter: timer::Counter<'a>,
    },
}

impl<'a> Runner<'a> {
    /// The attached system counter, with the session's lifetime so it can be
    /// passed beside [`parts`](Runner::parts).
    #[inline]
    fn counter(&self) -> timer::Counter<'a> {
        match self {
            Runner::Attached(exec) => exec.counter(),
            Runner::Detached { counter, .. } => *counter,
        }
    }

    /// The exit the last step produced, if it produced one.
    #[inline]
    fn take_exit(&mut self) -> Option<rsemu_core::exec::Exit> {
        match self {
            Runner::Attached(exec) => exec.take_exit(),
            Runner::Detached { .. } => None,
        }
    }

    /// The state and the TLB, whichever shape holds them.
    #[inline]
    fn parts(&mut self) -> (&mut State, &mut Tlb) {
        match self {
            Runner::Attached(exec) => exec.parts(),
            Runner::Detached { state, tlb, .. } => (state, tlb),
        }
    }
}

/// The system control coprocessor a core was built with, by architecture.
///
/// An enum rather than a trait object because the two are genuinely different
/// register files with different public surfaces — a monitor or a test wants
/// `ttbr1()` on one and `fcse_pid()` on the other — and because the snapshot
/// code must know which one it is writing.
#[derive(Debug, Clone)]
enum SystemCp {
    /// ARMv5: [`Cp15`].
    V5(Arc<Cp15>),
    /// ARMv7: [`Cp15v7`].
    V7(Arc<Cp15v7>),
}

/// The pins [`Device::sink`] has built, kept alive by the core that owns them.
#[derive(Debug, Default)]
struct Pins {
    /// The saved reset is already in the processor state. Wire replay
    /// must not latch another request.
    restoring: bool,
    irq: Option<Arc<InterruptPin>>,
    fiq: Option<Arc<InterruptPin>>,
    reset: Option<Arc<ResetPin>>,
    hold: Option<Arc<HoldPin>>,
}

/// The exclusives granule as a shift, for the space's monitor:
/// [`monitor::GRANULE`] is 32 bytes.
const GRANULE_SHIFT: u32 = monitor::GRANULE.trailing_zeros();

impl Drop for Arm {
    /// A shared monitor keeps a slot per requester for as long as it is
    /// told to, and a core going away is the end of that. The slot in the
    /// space's own monitor goes back by itself, with the session.
    fn drop(&mut self) {
        let requester = RequesterId(*self.requester.get_mut());
        if let Some(global) = &self.session.get_mut().global_monitor {
            global.release(requester);
        }
    }
}

impl Arm {
    /// A core in its power-on state, with no address space and no
    /// coprocessors.
    ///
    /// Two-phase construction (`ROADMAP.md` §4.4): nothing observable happens
    /// until [`attach_space`](Arm::attach_space) and [`Device::realize`]. The
    /// first [`step`](Arm::step) runs the reset sequence, which is what puts
    /// the PC on the reset vector.
    ///
    /// Infallible, so it cannot refuse a part this build cannot model: a
    /// [`Config`] whose `arch.ext.vfp` is set, in a build without the
    /// `cpu-arm-aprofile-vfp` feature, gets a core with **no** VFP — every
    /// coprocessor 10/11 instruction UNDEFINED, and [`config`](Arm::config)
    /// saying so rather than claiming a unit that is not there.
    /// [`try_new`](Arm::try_new) is the constructor that refuses instead, and
    /// is what a machine file reaches (`ROADMAP.md` §6.1.1).
    #[must_use]
    pub fn new(mut cfg: Config) -> Arm {
        #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
        {
            cfg.arch.ext.vfp = None;
        }
        cfg.arch.ext.neon = cfg.supports_integer_simd();
        let lines = Arc::new(Lines::default());
        let cp15 = match cfg.system {
            System::None => None,
            System::Arm926EjS => Some(SystemCp::V5(Arc::new(Cp15::arm926ejs(&cfg)))),
            System::CortexA9 => Some(SystemCp::V7(Arc::new(
                Cp15v7::cortex_a9(&cfg).with_lines(Arc::clone(&lines)),
            ))),
            System::CortexA53A32 => Some(SystemCp::V7(Arc::new(
                Cp15v7::cortex_a53_a32(&cfg).with_lines(Arc::clone(&lines)),
            ))),
            System::Arm1176 => Some(SystemCp::V7(Arc::new(
                Cp15v7::arm1176(&cfg).with_lines(Arc::clone(&lines)),
            ))),
        };
        // `Option<Arc<_>>` is not `Copy`, so the array cannot be written
        // `[None; 16]`.
        let mut coprocessors: [Option<Arc<dyn Coprocessor>>; 16] = [const { None }; 16];
        let mmu: Arc<dyn Mmu> = match &cp15 {
            Some(SystemCp::V5(cp)) => {
                coprocessors[15] = Some(Arc::clone(cp) as Arc<dyn Coprocessor>);
                Arc::clone(cp) as Arc<dyn Mmu>
            }
            Some(SystemCp::V7(cp)) => {
                coprocessors[15] = Some(Arc::clone(cp) as Arc<dyn Coprocessor>);
                // CP14 and CP15 share an object on the parts with debug registers.
                if cp.is_arm1176() || cfg.system == System::CortexA53A32 {
                    coprocessors[14] = Some(Arc::clone(cp) as Arc<dyn Coprocessor>);
                }
                Arc::clone(cp) as Arc<dyn Mmu>
            }
            // With no CP15 the flat map carries the board's straps, because the
            // installed MMU is the one authority on them (see `cp::FlatMmu`).
            None => Arc::new(FlatMmu {
                high_vectors: cfg.high_vectors,
                alignment_faults: cfg.alignment_faults,
            }),
        };
        let timers =
            (cfg.system == System::CortexA53A32).then(|| timer::Outputs::new(1_000_000_000, 1));
        let mut state = State::new();
        state.timer = timers.as_ref().map(timer::Outputs::initial);
        Arm {
            cfg,
            cp15,
            timers,
            lines,
            requester: AtomicU32::new(cfg.requester.0),
            session: sync::Mutex::with_rank(
                LockRank::BUS,
                Session {
                    state,
                    space: None,
                    mmu,
                    coprocessors,
                    tlb: Tlb::new(),
                    derived: Derived::default(),
                    global_monitor: None,
                    slot: None,
                    observe: None,
                    access_stop: None,
                    counter: None,
                },
            ),
            reset_address: Arc::new(AtomicU64::new(NO_RESET_ADDRESS)),
            held_at_reset: false,
            idle: AtomicBool::new(false),
            monitor_link: None,
            pins: sync::Mutex::new(Pins::default()),
            cursor: sync::Mutex::new(None),
            exits: AtomicU32::new(ExitMask::NONE.bits()),
        }
    }

    /// Build the part with or without the Armv8 Cryptographic Extension:
    /// `AESE`/`AESD`/`AESMC`/`AESIMC`, the `SHA1*` and `SHA256*`
    /// instructions and `VMULL.P64`, in A32 and T32, with `ID_ISAR5`
    /// reporting them. Off unless asked for, on every preset.
    ///
    /// A construction choice and not a [`Config`] preset because it is one
    /// on the hardware: the Cortex-A53 is licensed with or without the
    /// extension and has a `CRYPTODISABLE` input besides, and the same
    /// core in a BCM2837 (Raspberry Pi 3, Zero 2 W) lacks it. The CRC32
    /// instructions are not part of it; see [`Arch::has_crc32`].
    ///
    /// # Errors
    ///
    /// [`Error::Property`] when asked to add the extension to a core with
    /// no Advanced SIMD, which it extends: only
    /// `Config::CORTEX_A53_A32_SIMD` (`cpu-arm-aprofile-neon`) can have it.
    pub fn with_crypto(self, on: bool) -> Result<Arm> {
        if on && !self.cfg.arch.ext.neon {
            return Err(Error::Property(
                "the Cryptographic Extension needs Advanced SIMD: cpu-arm-aprofile-neon and \
                 cortex-a53-a32-simd"
                    .into(),
            ));
        }
        self.lines.crypto.store(on, Ordering::Relaxed);
        Ok(self)
    }

    /// Which optional instructions this core executes, as built: what an
    /// embedder with no guest kernel derives `AT_HWCAP`/`AT_HWCAP2` from,
    /// and the same answer `ID_ISAR5` and `MVFR1` give a guest.
    #[must_use]
    pub fn features(&self) -> Features {
        let crypto = self.lines.crypto();
        Features {
            advsimd: self.cfg.arch.ext.neon,
            crc32: self.cfg.arch.has_crc32(),
            aes: crypto,
            pmull: crypto,
            sha1: crypto,
            sha2: crypto,
        }
    }

    /// Start the core held in reset, as a secondary core of a SoC whose boot
    /// ROM never runs it: it executes nothing until its `hold` input falls.
    #[must_use]
    pub fn held(mut self) -> Arm {
        self.held_at_reset = true;
        self.lines.hold.store(true, Ordering::Release);
        self
    }

    /// Whether the core is fetching untranslated after switching its MMU on
    /// (until its next branch).
    #[must_use]
    pub fn state_flat_fetch(&self) -> bool {
        self.session.lock().state.flat_fetch
    }

    /// Whether the core is held in reset.
    #[must_use]
    pub fn is_held(&self) -> bool {
        self.lines.hold.load(Ordering::Acquire)
    }

    /// The cell a reset reads its start address from.
    #[must_use]
    pub fn reset_address(&self) -> &Arc<AtomicU64> {
        &self.reset_address
    }

    /// A core in its power-on state, refusing a part whose extensions this
    /// build did not compile in.
    ///
    /// # Errors
    ///
    /// [`Error::Property`] naming the missing Cargo feature when the part has
    /// VFP and `cpu-arm-aprofile-vfp` is off, or an unsupported request for
    /// Advanced SIMD. A preset that silently
    /// lost its FPU would boot a hard-float guest into an Undefined
    /// Instruction exception on its first `VMSR` (`ROADMAP.md` §6.1.1).
    pub fn try_new(cfg: Config) -> Result<Arm> {
        if cfg.arch.ext.vfp.is_some() && !cfg!(feature = "cpu-arm-aprofile-vfp") {
            return Err(Error::Property(
                "this ARM part has a VFP floating-point unit, which this build does not \
                 include: enable the `cpu-arm-aprofile-vfp` Cargo feature"
                    .into(),
            ));
        }
        if cfg.arch.ext.neon && !cfg.supports_integer_simd() {
            return Err(Error::Property(
                "Advanced SIMD requires cpu-arm-aprofile-neon and cortex-a53-a32-simd with its CP15"
                    .into(),
            ));
        }
        Ok(Arm::new(cfg))
    }

    /// The VFP register file and control registers, or `None` when the part
    /// has no VFP.
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-aprofile-vfp")))]
    #[must_use]
    pub fn vfp(&self) -> Option<vfp::VfpRegs> {
        self.cfg.arch.ext.vfp?;
        Some(self.session.lock().state.vfp)
    }

    /// Replace the VFP register file and control registers. Ignored on a
    /// part with no VFP, which has nowhere to put them.
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-aprofile-vfp")))]
    pub fn set_vfp(&self, regs: vfp::VfpRegs) {
        if self.cfg.arch.ext.vfp.is_some() {
            self.session.lock().state.vfp = regs;
        }
    }

    /// This core's system control coprocessor, if it was built with one.
    ///
    /// The concrete type rather than a trait object: a monitor listing CP15,
    /// a test asserting a fault status, and a SoC that wants to seed the
    /// translation table base all want to read named registers.
    #[must_use]
    ///
    /// `None` on a core built with an ARMv7 CP15, which answers
    /// [`cp15v7`](Arm::cp15v7) instead.
    pub fn cp15(&self) -> Option<&Arc<Cp15>> {
        match &self.cp15 {
            Some(SystemCp::V5(cp)) => Some(cp),
            _ => None,
        }
    }

    /// This core's ARMv7 system control coprocessor, if it was built with
    /// one ([`System::CortexA9`]) — or the ARM1176's ([`System::Arm1176`]),
    /// which is the same register file configured as that part.
    #[must_use]
    pub fn cp15v7(&self) -> Option<&Arc<Cp15v7>> {
        match &self.cp15 {
            Some(SystemCp::V7(cp)) => Some(cp),
            _ => None,
        }
    }

    /// Put this core and `other` in one inner-shareable domain, so a
    /// broadcast TLB operation on either invalidates both TLBs. Two
    /// Cortex-A53 cores also receive one another’s `SEV` events.
    ///
    /// An MPCore machine calls this for every pair of its cores. Without it an
    /// inner-shareable `TLBIALLIS` reaches only the core that executed it —
    /// and a Cortex-A9's `ID_MMFR3` tells the OS that it reaches all of them,
    /// so the OS will not send the IPI that would have covered the gap. A no-op
    /// unless both cores have an ARMv7 CP15. See [`cp15v7`] "Several cores".
    pub fn join_cluster(&self, other: &Arm) {
        if let (Some(mine), Some(theirs)) = (self.cp15v7(), other.cp15v7()) {
            mine.join(theirs);
        }
    }

    /// Build one from machine-description properties.
    ///
    /// # Errors
    ///
    /// If a property has the wrong type or value, or a property nothing here
    /// accepts was given — a typo'd property that was silently ignored is an
    /// afternoon lost.
    pub fn from_props(props: &Props) -> Result<Arm> {
        let mut r = props.reader();
        let big_endian = r.or("big-endian", false)?;
        let high_vectors = r.or("high-vectors", false)?;
        let alignment_faults = r.or("alignment-faults", false)?;
        let entries = r.or_range("tlb-entries", cp::TLB_ENTRIES as u64, 256..=4096)?;
        let store_pc_offset = r.or_range("store-pc-offset", 8u64, 8..=12)?;
        let part = r.or_enum("cpu", "arm926ejs", PARTS)?;
        // A Cortex-A9 or an ARM1176 without its CP15 is not a part anyone
        // built, so naming the part brings the coprocessor; `cp15 = "none"`
        // still removes it.
        let family = match part {
            "cortex-a53-a32-simd" | "cortex-a53-a32-crypto" => "cortex-a53-a32",
            _ => part,
        };
        let default_system = match family {
            "cortex-a9" => "cortex-a9",
            "cortex-a53-a32" => "cortex-a53-a32",
            "arm1176jzf-s" => "arm1176",
            _ => "none",
        };
        let system = r.or_enum("cp15", default_system, System::NAMES)?;
        let counter = if system == "cortex-a53-a32" {
            let hz = r.or_range("cntfrq", 1_000_000_000u64, 1..=u64::from(u32::MAX))?;
            let div = r.or_range("cntdiv", 1u64, 1..=u64::from(u32::MAX))?;
            Some((hz as u32, div as u32))
        } else {
            None
        };
        let cpu_id = r.or_range("cpu-id", 0u64, 0..=3)?;
        let cluster_id = r.or_range("cluster-id", 0u64, 0..=15)?;
        let periphbase = r.or_addr("periphbase", 0)?;
        let held = r.or("held", false)?;
        let monitor_link = r.optional_link("monitor")?.map(|l| l.as_str().to_string());
        let engine = match r.or_enum("engine", "interp", ENGINES)? {
            #[cfg(feature = "cpu-arm-aprofile-lift")]
            "jit" => Engine::Jit,
            #[cfg(feature = "cpu-arm-aprofile-lift")]
            "jit-host" => Engine::JitHost,
            _ => Engine::Interp,
        };
        r.finish()?;
        if store_pc_offset != 8 && store_pc_offset != 12 {
            return Err(Error::Property(
                "store-pc-offset must be 8 (ARM926EJ-S) or 12 (ARM7TDMI)".into(),
            ));
        }
        let periphbase = u32::try_from(periphbase)
            .map_err(|_| Error::Property("periphbase must fit in 32 bits".into()))?;
        // `or_enum` already rejected anything not in `NAMES`.
        let system = System::parse(system).unwrap_or(System::None);
        // Each CP15 describes one architecture's MMU and one part's identity;
        // an ARMv5 core reporting a Cortex-A9's ID registers, or the reverse,
        // is a machine file mistake and not a configuration.
        let own = match system {
            System::None => None,
            System::Arm926EjS => Some("arm926ejs"),
            System::CortexA9 => Some("cortex-a9"),
            System::CortexA53A32 => Some("cortex-a53-a32"),
            System::Arm1176 => Some("arm1176jzf-s"),
        };
        if let Some(own) = own
            && own != family
        {
            return Err(Error::Property(alloc::format!(
                "cp15 = \"{}\" needs cpu = \"{own}\"",
                system.as_str()
            )));
        }
        let core = Arm::try_new(Config {
            requester: RequesterId::ANONYMOUS,
            endian: if big_endian {
                Endian::Big
            } else {
                Endian::Little
            },
            high_vectors,
            alignment_faults,
            store_pc_offset: store_pc_offset as u8,
            system,
            arch: part_arch(part),
            cpu_id: cpu_id as u8,
            cluster_id: cluster_id as u8,
            periphbase,
        })?;
        let core = core.with_tlb_entries(entries as usize)?;
        let core = core.with_crypto(part == "cortex-a53-a32-crypto")?;
        let mut core = if held { core.held() } else { core };
        if let Some((hz, div)) = counter {
            core = core.with_counter(hz, div)?;
            if let Some(SystemCp::V7(cp)) = &core.cp15 {
                // A local cluster must not reach a second build sharing
                // the embedding application's host-object table.
                let cluster = props.machine_host(
                    rsemu_core::hosts::HostKind::rendezvous("arm-a53-a32-cluster"),
                    &alloc::format!("{cluster_id}"),
                    || sync::Mutex::with_rank(LockRank::DEVICE, Vec::new()),
                )?;
                let mut cores = cluster.lock();
                for other in cores.iter().filter_map(alloc::sync::Weak::upgrade) {
                    cp.join(&other);
                }
                cores.push(Arc::downgrade(cp));
            }
        }
        core.monitor_link = monitor_link;
        Ok(core.with_engine(engine))
    }

    /// Set the number of software TLB entries per access kind. The default
    /// is [256](cp::TLB_ENTRIES). Larger tables can reduce the number of
    /// page walks and thus guest cycles. Use the same setting when replaying
    /// a recording. Changing the size discards existing translations and
    /// resets the hit and miss counters.
    ///
    /// # Errors
    ///
    /// Returns an error unless `entries` is a power of two from 256 to 4096.
    pub fn with_tlb_entries(self, entries: usize) -> Result<Arm> {
        {
            let mut session = self.session.lock();
            if session.tlb.entries() != entries {
                session.tlb = Tlb::with_entries(entries).ok_or_else(|| {
                    Error::Property("tlb-entries must be a power of two from 256 to 4096".into())
                })?;
                #[cfg(feature = "cpu-arm-aprofile-lift")]
                session.refresh_shadow();
            }
        }
        Ok(self)
    }

    /// Number of software TLB entries per access kind.
    #[must_use]
    pub fn tlb_entries(&self) -> usize {
        self.session.lock().tlb.entries()
    }

    /// Select a backend. Single stepping always uses the interpreter.
    #[must_use]
    pub fn with_engine(self, engine: Engine) -> Arm {
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        {
            let mut session = self.session.lock();
            session.derived.jit = exec::engine::Runtime::new(engine);
            session.refresh_shadow();
        }
        #[cfg(not(feature = "cpu-arm-aprofile-lift"))]
        let _ = engine;
        self
    }

    /// Counts from the translated engine, or `None` for the interpreter.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[must_use]
    pub fn jit_stats(&self) -> Option<JitStats> {
        self.session.lock().derived.jit.as_ref().map(|j| j.stats())
    }

    /// Blocks entered through the native backend's jump table, or zero
    /// for a core without a native backend. Like [`Arm::jit_stats`], this
    /// is a host diagnostic and is excluded from snapshots.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[must_use]
    pub fn jit_jumped(&self) -> u64 {
        let session = self.session.lock();
        session.derived.jit.as_ref().map_or(0, |j| j.jumped())
    }

    /// Loads and stores served directly by generated code, in that
    /// order. Does not count accesses handed back to the core. A core
    /// without a native backend reports zero for both.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[must_use]
    pub fn jit_inlined(&self) -> (u64, u64) {
        let session = self.session.lock();
        session
            .derived
            .jit
            .as_ref()
            .and_then(|j| j.inlined())
            .unwrap_or_default()
    }

    /// The jump key the translating engine's host gives under `probe`.
    #[cfg(all(test, feature = "std", feature = "cpu-arm-aprofile-lift"))]
    fn jump_key_probe(
        &self,
        probe: exec::engine::JumpProbe,
        between: &mut dyn FnMut(),
    ) -> Option<u64> {
        let cfg = self.config();
        let mut session = self.session.lock();
        let mut runner = self.runner(&mut session, &cfg);
        let Runner::Attached(exec) = &mut runner else {
            panic!("no address space");
        };
        exec.jump_key_probe(&self.lines, probe, between)
    }

    /// This core's configuration, with the bind-time requester folded in.
    #[must_use]
    pub fn config(&self) -> Config {
        Config {
            requester: RequesterId(self.requester.load(Ordering::Relaxed)),
            ..self.cfg
        }
    }

    /// Give the core the identity its accesses travel under.
    ///
    /// The machine layer calls this from `bind`; a crate driving the core
    /// directly usually sets [`Config::requester`] at construction instead.
    pub fn set_requester(&self, id: RequesterId) {
        let old = RequesterId(self.requester.swap(id.0, Ordering::Relaxed));
        // A shared monitor keyed on the old identity would otherwise keep its
        // slot for as long as the monitor lives.
        let global = self.session.lock().global_monitor.clone();
        if old != id
            && let Some(global) = global
        {
            global.release(old);
        }
    }

    /// Give the core the address space it executes from.
    ///
    /// Separate from construction because the space is built by the machine
    /// assembly layer; a crate driving the core directly calls this itself.
    pub fn attach_space(&self, space: Arc<AddressSpace>) {
        let mut session = self.session.lock();
        // Give up both halves of the exclusive pair. Release the old
        // slot first, even on a reattach to the same space. Overlapping
        // registrations would put a single CPU into shared mode.
        session.clear_exclusive();
        drop(session.slot.take());
        session.slot = MonitorSlot::new(Arc::clone(&space), GRANULE_SHIFT);
        session.space = Some(space);
        // Topology generations belong to one space. A different space
        // at the same generation can contain different page tables even
        // when the core's translation registers have not changed.
        session.tlb.flush();
        session.derived.clear();
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        session.refresh_shadow();
    }

    /// The address space this core executes from, if one is attached.
    #[must_use]
    pub fn space(&self) -> Option<Arc<AddressSpace>> {
        self.session.lock().space.clone()
    }

    /// Install the object that translates addresses and owns the control bits
    /// the core reads.
    ///
    /// Rarely needed now: a core built with [`System::Arm926EjS`] already has
    /// a [`Cp15`] installed here and at coprocessor 15. This replaces it, for a
    /// SoC whose memory management is genuinely not the architecture's — and
    /// such a SoC usually passes the same object to
    /// [`attach_coprocessor`](Arm::attach_coprocessor) as well, because one
    /// type implementing both traits is what a real system coprocessor is.
    ///
    /// The MMU installed here becomes the **only** authority on the vector base
    /// and the alignment check, so an implementation that means to honour the
    /// board's `VINITHI` strap has to be told about it; the default
    /// [`FlatMmu`] is constructed from [`Config`] for exactly that reason.
    pub fn attach_mmu(&self, mmu: Arc<dyn Mmu>) {
        let mut session = self.session.lock();
        session.mmu = mmu;
        // Whatever the old one had decided is not this one's answer.
        session.tlb.flush();
    }

    /// How many TLB lookups hit and how many missed since the last flush.
    ///
    /// Derived state and therefore not in a snapshot; this is for `rsemu`'s
    /// statistics and for a benchmark that wants to prove the TLB is working.
    #[must_use]
    pub fn tlb_stats(&self) -> (u64, u64) {
        self.session.lock().tlb.stats()
    }

    /// Forget every translation the core's TLB holds, as a `TLBIALL` would.
    ///
    /// For a host that edits the guest's translation tables itself — a
    /// user-mode embedder playing the kernel — and so has no guest
    /// instruction to do it with. The core already notices a change of
    /// address-space topology and of the MMU's regime on its own; what it
    /// cannot see is a descriptor rewritten in RAM, which on hardware is
    /// exactly what the TLB maintenance operations are for (DDI 0406C B3.10).
    /// The hit and miss counts ([`tlb_stats`](Arm::tlb_stats)) start again.
    pub fn flush_tlb(&self) {
        self.session.lock().tlb.flush();
    }

    /// Install a coprocessor at number `cp` (`0..=15`).
    ///
    /// Numbers above fifteen are impossible in the encoding, so this takes the
    /// low four bits and asks no questions.
    pub fn attach_coprocessor(&self, cp: u8, coprocessor: Arc<dyn Coprocessor>) {
        self.session.lock().coprocessors[(cp & 0xf) as usize] = Some(coprocessor);
    }

    /// Share a global exclusive monitor with the other cores of a machine.
    ///
    /// Only meaningful for a part with `LDREX`/`STREX` and a machine with
    /// more than one core; see [`monitor`] for what it is consulted about.
    /// Without one, a store-exclusive answers to this core's local monitor
    /// alone, which is exactly right for a single core.
    pub fn attach_global_monitor(&self, monitor: Arc<dyn GlobalMonitor>) {
        let requester = self.config().requester;
        let old = self.session.lock().global_monitor.replace(monitor);
        // Outside the session lock: the monitor's own lock, if it has one,
        // is not ordered against it here.
        if let Some(old) = old {
            old.release(requester);
        }
    }

    /// Deliver an event, as another core's `SEV` does (ARMv6K).
    ///
    /// Sets the event register at the next step, which wakes a `WFE` in
    /// progress or lets the next one fall straight through. Lock-free, so a
    /// core executing `SEV` can call it on its siblings from inside its own
    /// step.
    pub fn send_event(&self) {
        self.lines.event.store(true, Ordering::Release);
    }

    /// Whether the event register is set.
    #[must_use]
    pub fn event_pending(&self) -> bool {
        self.lines.event.load(Ordering::Acquire) || self.session.lock().state.event
    }

    /// Abandon this core's exclusive reservation, as `CLREX` would.
    ///
    /// A user-mode host can call this on a context switch or return from
    /// a host-handled system call. It clears the local mark, the expected
    /// bytes and the address space's reservation for this core. No guest
    /// instruction executes, and the clock and other cores are unaffected.
    pub fn clear_exclusive(&self) {
        self.session.lock().clear_exclusive();
    }

    /// The granule the local exclusive monitor has marked, if any.
    #[must_use]
    pub fn exclusive_tag(&self) -> Option<u32> {
        self.session.lock().state.monitor.tag()
    }

    /// Remove the coprocessor at number `cp`, so its instructions become
    /// Undefined again.
    pub fn detach_coprocessor(&self, cp: u8) {
        self.session.lock().coprocessors[(cp & 0xf) as usize] = None;
    }

    /// The whole register file, banked registers included.
    #[must_use]
    pub fn regs(&self) -> Regs {
        self.session.lock().state.regs
    }

    /// Overwrite the whole register file — a debugger, a test vector, a
    /// snapshot.
    pub fn set_regs(&self, regs: Regs) {
        self.session.lock().state.regs = regs;
    }

    /// Read one of the sixteen currently visible registers.
    #[must_use]
    pub fn reg(&self, index: u8) -> u32 {
        self.session.lock().state.regs.r[(index & 0xf) as usize]
    }

    /// Write one of the sixteen currently visible registers.
    ///
    /// Writing `R15` sets the PC directly and does not interwork; use
    /// [`set_cpsr`](Arm::set_cpsr) to change instruction set.
    pub fn set_reg(&self, index: u8, value: u32) {
        self.session.lock().state.regs.r[(index & 0xf) as usize] = value;
    }

    /// The program counter.
    #[must_use]
    pub fn pc(&self) -> u32 {
        self.session.lock().state.regs.r[15]
    }

    /// Set the program counter.
    pub fn set_pc(&self, value: u32) {
        self.session.lock().state.regs.r[15] = value;
    }

    /// The current program status register.
    #[must_use]
    pub fn cpsr(&self) -> u32 {
        self.session.lock().state.regs.cpsr
    }

    /// Write the whole `CPSR`, banking registers if the mode changes.
    pub fn set_cpsr(&self, value: u32) {
        self.session.lock().state.regs.write_cpsr(value);
    }

    /// The current mode.
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.session.lock().state.regs.mode()
    }

    /// Whether the core is in Thumb state.
    #[must_use]
    pub fn is_thumb(&self) -> bool {
        self.session.lock().state.regs.is_thumb()
    }

    /// Bus cycles executed since power-on. See `exec`'s timing model.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.session.lock().state.cycles
    }

    /// Whether the core is waiting for an interrupt.
    ///
    /// Set by a coprocessor returning [`cp::CpEffect::HALT`], which is how
    /// CP15's "wait for interrupt" register is implemented, and on ARMv6K
    /// and later by `WFI` and by a `WFE` with no event pending (which an
    /// event, from [`Arm::send_event`] or `SEV`, also ends). A halted core
    /// still consumes budget — it is idling, not stopped — and wakes on either
    /// interrupt input whether or not that interrupt is masked.
    #[must_use]
    pub fn is_halted(&self) -> bool {
        self.session.lock().state.halted
    }

    /// Whether a reset sequence is still owed.
    #[must_use]
    pub fn reset_pending(&self) -> bool {
        self.session.lock().state.reset_pending
    }

    /// How many accesses the address space refused, and where the last one
    /// was.
    ///
    /// A refused access is an external abort and *does* raise an exception on
    /// ARM, unlike the 6502's open bus — but a machine whose memory map has a
    /// hole will show this climbing long before it works out why its guest is
    /// in the abort handler.
    #[must_use]
    pub fn bus_faults(&self) -> (u64, u32) {
        let s = self.session.lock();
        (s.state.faults, s.state.last_fault)
    }

    /// The comment field of the most recent `SWI`.
    ///
    /// The architecture does not give hardware this value — a handler reads
    /// the instruction back out of memory — but a host that implements
    /// semihosting wants it without doing that.
    #[must_use]
    pub fn last_swi(&self) -> u32 {
        self.session.lock().state.last_swi
    }

    /// The comment field of the most recent `BKPT`.
    ///
    /// With no debug hardware attached, `BKPT` takes a Prefetch Abort
    /// (ARM ARM A4.1.10); this is how a host debugger sees which breakpoint it
    /// was.
    #[must_use]
    pub fn last_bkpt(&self) -> u16 {
        self.session.lock().state.last_bkpt
    }

    /// Drive the IRQ input. Level-sensitive: taken while asserted and `I` is
    /// clear.
    ///
    /// `asserted` is the logical level, not the pin's: a real `nIRQ` is
    /// active-low, and inverting it belongs to whatever models the wire.
    pub fn set_irq(&self, asserted: bool) {
        self.lines.irq.store(asserted, Ordering::Release);
    }

    /// Whether IRQ is currently asserted.
    #[must_use]
    pub fn irq_asserted(&self) -> bool {
        self.lines.irq.load(Ordering::Acquire)
    }

    /// Drive the FIQ input. Level-sensitive, like IRQ.
    pub fn set_fiq(&self, asserted: bool) {
        self.lines.fiq.store(asserted, Ordering::Release);
    }

    /// Whether FIQ is currently asserted.
    #[must_use]
    pub fn fiq_asserted(&self) -> bool {
        self.lines.fiq.load(Ordering::Acquire)
    }

    /// Request a reset sequence without changing any register.
    ///
    /// It runs on the next [`step`](Arm::step), because a reset is a signal
    /// rather than a method call.
    pub fn request_reset(&self) {
        self.session.lock().state.reset_pending = true;
    }

    /// Execute one reset sequence, one exception entry, or one instruction.
    ///
    /// Returns the cycles charged: zero if there is no address space, which
    /// the caller must treat as "stop", not "retry". A core waiting for an
    /// interrupt returns one cycle per call and keeps waiting.
    pub fn step(&self) -> u64 {
        let cfg = self.config();
        let mut session = self.session.lock();
        let cycles = {
            let mut runner = self.runner(&mut session, &cfg);
            let counter = runner.counter();
            self.step_runner(&mut runner, counter)
        };
        let Session { state, counter, .. } = &mut *session;
        if let Some((output, levels)) = self.changed_timer(counter.as_deref(), state) {
            drop(session);
            output.drive(levels);
        }
        cycles
    }

    /// Borrow a locked session for some number of steps.
    ///
    /// [`run_budget`](Arm::run_budget) takes the lock once for a whole budget
    /// and steps through one of these: an uncontended lock is still two
    /// locked operations, and paid per instruction they were a measurable
    /// part of every one. Nothing is lost by holding it — the lock was
    /// already held for the whole of every step, so nothing a step calls can
    /// have been taking it, and between two steps of one budget this thread
    /// runs nothing else. The inputs that *can* change under a running core
    /// are the atomics in [`Lines`], and [`step_runner`](Arm::step_runner)
    /// still samples them at every instruction boundary.
    ///
    /// `cfg` is the caller's because the interpreter borrows it: it is
    /// [`config`](Arm::config), read once per budget.
    fn runner<'a>(&'a self, session: &'a mut Session, cfg: &'a Config) -> Runner<'a> {
        let Session {
            state,
            space,
            mmu,
            coprocessors,
            tlb,
            derived,
            global_monitor,
            slot,
            observe,
            access_stop: _,
            counter,
        } = session;
        let counter = counter.as_deref();
        if counter.is_some()
            && let Some(timer) = state.timer.as_mut()
        {
            // The count is not this core's, so nothing says the outputs
            // held from the last run still hold: every run begins with a
            // look at the source. The same look under every engine, which
            // is what keeps them identical as long as the source stands
            // still while the core runs.
            timer.forget();
        }
        // All borrowed rather than cloned: the session lock is held for as
        // long as the runner lives, so none of them can go away, and each
        // `Arc` clone is two locked operations.
        match space.as_deref() {
            Some(space) => Runner::Attached(
                Exec::new(
                    state,
                    space,
                    &**mmu,
                    tlb,
                    derived,
                    coprocessors,
                    cfg,
                    global_monitor.as_deref(),
                    slot.as_ref(),
                    &self.lines,
                    ExitMask::from_bits(self.exits.load(Ordering::Relaxed)),
                )
                .with_counter(counter)
                .with_watch(observe.as_deref_mut()),
            ),
            None => Runner::Detached {
                state,
                tlb,
                counter,
            },
        }
    }

    /// One reset sequence, one exception entry, or one instruction, on a
    /// session the caller holds: [`step`](Arm::step) without the lock.
    fn step_runner(&self, runner: &mut Runner<'_>, counter: timer::Counter<'_>) -> u64 {
        let (state, tlb) = runner.parts();
        if self.lines.hold.load(Ordering::Acquire) {
            // Held in reset: no fetch, no state change, and the latch a release
            // will set is still to come. A cycle passes all the same, so a
            // caller stepping by hand still sees time move.
            self.idle.store(true, Ordering::Relaxed);
            state.cycles += 1;
            return 1;
        }
        let (irq, fiq) = self.lines.snapshot();
        let reset = self.lines.take_reset_request();
        let event = self.lines.take_event();
        if reset {
            // The reset input resets the whole processor, and CP15 is part
            // of it (DDI 0406C B1.9.10, "Reset"): the MMU comes back off, the
            // vector base back to its strap. Without this a guest that pulls
            // its own reset with the MMU on -- Linux's restart path does --
            // fetches the reset vector through its own page tables.
            match &self.cp15 {
                Some(SystemCp::V5(cp15)) => cp15.reset(),
                Some(SystemCp::V7(cp15)) => cp15.reset(),
                None => {}
            }
        }
        // The `reset` pin latches outside the lock; this is where the latch
        // becomes execution state, and it must happen before the step so an
        // assertion is honoured by the very next instruction boundary. An
        // event from another core's `SEV` is folded in the same way.
        state.reset_pending |= reset;
        if reset {
            tlb.flush();
        }
        state.event |= event;
        let Runner::Attached(exec) = runner else {
            // No address space: the inputs were consumed, and nothing ran.
            return 0;
        };
        let resetting = exec.state().reset_pending;
        let irq = irq || self.direct_timer(counter, exec.state());
        let used = if exec.observed_step() {
            exec.step_observed(irq, fiq)
        } else {
            exec.step(irq, fiq)
        };
        let state = exec.state();
        if resetting {
            // The reset sequence put the PC on the vector; a board that says
            // otherwise moves it, before the first fetch.
            let at = self.reset_address.load(Ordering::Acquire);
            if at != NO_RESET_ADDRESS {
                state.regs.r[15] = at as u32;
            }
        }
        // Still halted after a step means nothing woke it: no interrupt line,
        // no event. Nothing will until an input changes.
        self.idle.store(state.halted, Ordering::Relaxed);
        used
    }

    /// Whether a routed timer output differs from what its wire was last
    /// driven to, on a core with a counter attached.
    ///
    /// A routed output found changed by a look at an attached counter has
    /// changed already: the interpreter executes one instruction and the
    /// caller then drives the wire, so no chain of blocks comes between. A
    /// core counting for itself has its chains cut at the cycle an output
    /// changes on instead, and never asks. Out of line, so that the run
    /// loop of such a core is the code it was.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[cold]
    #[inline(never)]
    fn timer_wire_is_behind(&self, exec: &mut Exec<'_>) -> bool {
        self.changed_timer(exec.counter(), exec.state()).is_some()
    }

    /// Run a chain of translated blocks, or one interpreter step.
    ///
    /// `inline(always)`: this is the body of the run loops, and out of line
    /// each interpreted instruction pays a call for it.
    #[inline(always)]
    fn advance_runner(
        &self,
        runner: &mut Runner<'_>,
        counter: timer::Counter<'_>,
        remaining: u64,
    ) -> u64 {
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        let remaining = self.edge_room(counter, runner.parts().0, remaining);
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        if let Runner::Attached(exec) = runner
            && !(counter.is_some() && self.timer_wire_is_behind(exec))
            && !self.direct_timer(counter, exec.state())
            && let Some(used) = exec.translated(&self.lines, remaining)
        {
            self.idle.store(false, Ordering::Relaxed);
            return used;
        }
        #[cfg(not(feature = "cpu-arm-aprofile-lift"))]
        let _ = remaining;
        self.step_runner(runner, counter)
    }

    /// Execute until at least `budget` cycles have been charged.
    ///
    /// Returns the cycles actually used, which overshoots by at most one
    /// instruction — an ARM cannot be stopped mid-instruction, and pretending
    /// otherwise is how a scheduler ends up with a CPU in an impossible state.
    ///
    /// [`run_budget`](Arm::run_budget) is the same loop with the overshoot
    /// carried forward instead, which is what the scheduler needs.
    pub fn run(&self, budget: u64) -> u64 {
        let cfg = self.config();
        let mut session = self.session.lock();
        let mut runner = self.runner(&mut session, &cfg);
        // Read once a lock scope, not once an instruction.
        let mut counter = runner.counter();
        let mut used = 0;
        while used < budget {
            let n = self.advance_runner(&mut runner, counter, budget - used);
            if n == 0 {
                break;
            }
            used += n;
            if let Some((output, levels)) = self.changed_timer(counter, runner.parts().0) {
                // A routed comparator can synchronously raise an interrupt
                // through another device. Publish outside the session lock.
                drop(session);
                output.drive(levels);
                session = self.session.lock();
                runner = self.runner(&mut session, &cfg);
                counter = runner.counter();
            }
        }
        used
    }

    /// Execute for at most `ticks`, carrying any overshoot into the next call.
    ///
    /// The scheduler hands out a budget and refuses a report larger than it, so
    /// the instruction that ran past the end is paid for by the *following*
    /// budget through `State::debt` — which keeps the core's cycle count exact
    /// while never letting its clock domain run ahead of the timeline.
    ///
    /// A halted core, or one with no address space, consumes only the debt it
    /// owed plus whatever it managed.
    ///
    /// # It can end short of `ticks`, at an event a device took on
    ///
    /// A round's end is fixed before the core runs, from the events the
    /// board's lazily-advanced devices have then. A write that arms a timer
    /// -- a BCM2835 system-timer compare, an MPCore private timer's load --
    /// gives a device an event the round was not bounded by, and a device is
    /// delivered its own events where it is caught up: at an access to it,
    /// or at the round's close. So a core that armed one and then ran out of
    /// RAM took the interrupt wherever the round happened to end. After every
    /// instruction this loop asks the scheduler whether that instruction's
    /// accesses moved the end of the budget in
    /// (`core::sched::TickCursor::settle`); the answer lowers the allowance,
    /// the core stops at the first instruction boundary at or past the event
    /// (or skips a halt only that far), reports the lowered allowance as
    /// consumed and carries the overrun as debt, and the scheduler ends the
    /// round there. `tests/arm_midround_timer.rs` is the reproduction.
    pub fn run_budget(&self, ticks: u64) -> u64 {
        let cfg = self.config();
        // One acquisition for the whole budget; see `runner`.
        let mut session = self.session.lock();
        let owed = session.state.debt;
        if owed >= ticks {
            // The last instruction was longer than this whole budget: charge
            // the budget against the debt and execute nothing.
            session.state.debt = owed - ticks;
            return ticks;
        }
        let mut allowance = ticks - owed;
        // Where this core stands in its own domain: where the forest says the
        // call began, plus the cycles already run that this budget still owes.
        let cursor = self.cursor.lock().clone();
        // What every instruction of this call asks whether it moved the end
        // of the budget in: taken once per call, because it answers for this
        // round alone (`TickCursor::stops`).
        let stops = cursor.as_ref().and_then(TickCursor::stops);
        let live = cursor.map(|c| {
            let offset = c
                .anchor()
                .wrapping_add(owed)
                .wrapping_sub(session.state.cycles);
            (c, offset)
        });
        // Armed only at level 3, which drives the core through
        // `run_to_exit`; a machine budget that meets an exit anyway stops
        // there rather than running on past a trap nobody vectored.
        //
        // An attached access watch raises one exit without the mask being
        // asked (`core::exec::observe`), so with one the exit is collected
        // too: one flag for both, worked out once.
        let exits_armed = self.exits.load(Ordering::Relaxed) != 0 || session.observe.is_some();
        let mut runner = self.runner(&mut session, &cfg);
        // Read once a lock scope, not once an instruction.
        let mut counter = runner.counter();
        let mut used = 0u64;
        let mut stopped = None;
        while used < allowance {
            // The position this instruction's accesses are made at, which is
            // also what a stop is counted from below.
            let mut here = 0;
            if let Some((cursor, offset)) = &live {
                here = offset.wrapping_add(runner.parts().0.cycles);
                cursor.set(here);
            }
            let n = self.advance_runner(&mut runner, counter, allowance - used);
            if n == 0 {
                // No address space, and retrying would spin — or an
                // instruction refused an access, which charges nothing
                // (`core::exec::observe`, "Stopping before an access").
                if exits_armed {
                    let _ = Self::collect_exit(&mut runner, &mut stopped);
                }
                break;
            }
            // A write that armed a timer: the device's new event is where
            // this budget now ends, and from here on it is an end like any
            // other. `at` is in the cursor's ticks and never below `here`,
            // which stands `used` ticks into this call's allowance. Two loads
            // when the instruction touched no lazily-advanced device.
            if let Some(stops) = &stops
                && stops.touched()
                && let Some(at) = stops.settle_touched(here)
            {
                allowance = allowance.min(used.saturating_add(at.saturating_sub(here)));
            }
            used += n;
            if exits_armed && Self::collect_exit(&mut runner, &mut stopped) {
                break;
            }
            if self.idle.load(Ordering::Relaxed) && used < allowance {
                // Sleep until the end of the budget or the first timer
                // comparator edge. A pending IRQ may wake a masked WFI.
                used += self.idle_skip(counter, runner.parts().0, allowance - used);
            }
            if let Some((output, levels)) = self.changed_timer(counter, runner.parts().0) {
                // A routed comparator can synchronously raise an interrupt
                // through another device. Publish outside the session lock.
                drop(session);
                output.drive(levels);
                session = self.session.lock();
                runner = self.runner(&mut session, &cfg);
                counter = runner.counter();
            }
        }
        session.settle_observe();
        if let Some(stop) = stopped {
            // `run_to_exit` would return the exit here. This call keeps it,
            // ends the turn on this instruction boundary and has executed
            // no more; the ticks are reported as for a budget that ends
            // inside an instruction — never more than the budget, the rest
            // carried. A refused instruction is not among what was
            // executed: the turn ends before it.
            let before = stop.reason == ExitReason::WATCH_BEFORE;
            session.access_stop = Some(stop);
            let total = owed + used;
            session.state.debt = total.saturating_sub(ticks);
            let ending = live.map(|(cursor, offset)| {
                let here = offset.wrapping_add(session.state.cycles);
                (cursor, here)
            });
            // The cursor takes leaf locks of its own: asked with the
            // session released.
            drop(session);
            if let Some((cursor, here)) = ending {
                let _ = if before {
                    cursor.end_turn_before(here)
                } else {
                    cursor.end_turn(here)
                };
            }
            return total.min(ticks);
        }
        if used >= allowance {
            session.state.debt = used - allowance;
            // `ticks`, unless an access moved the end of the budget in: then
            // the lowered allowance, which the scheduler ends the round on.
            owed + allowance
        } else {
            session.state.debt = 0;
            owed + used
        }
    }

    /// Whether the step just made raised an exit, for a budget that is
    /// collecting them, and into `stopped` the one a machine-level host is
    /// owed: an observer asked the core to stop after this instruction, or
    /// refused it an access
    /// (`core::exec::observe`, "Stopping a core the machine runs"). Any
    /// other exit ends the budget as it always did.
    #[cold]
    #[inline(never)]
    fn collect_exit(runner: &mut Runner<'_>, stopped: &mut Option<Exit>) -> bool {
        let Some(exit) = runner.take_exit() else {
            return false;
        };
        *stopped = Some(exit).filter(|exit| exit.reason.is_access_stop());
        true
    }

    /// Run for at most `ticks` cycles, or until a trap named in the
    /// [exit mask](ExitingCore::set_exit_mask) leaves the core.
    ///
    /// [`ExitingCore::run_to_exit`] in this core's own units. The same
    /// accounting as [`run_budget`](Arm::run_budget): an instruction that
    /// runs past the end is paid for by the next call, so the cycles
    /// reported never exceed `ticks`.
    pub fn run_to_exit_ticks(&self, ticks: u64) -> Run {
        let cfg = self.config();
        let mut session = self.session.lock();
        let owed = session.state.debt;
        if owed >= ticks {
            session.state.debt = owed - ticks;
            return Run::completed(Consumed::new(ticks));
        }
        let allowance = ticks - owed;
        let mut runner = self.runner(&mut session, &cfg);
        // Read once a lock scope, not once an instruction.
        let mut counter = runner.counter();
        let mut used = 0u64;
        let mut exit = None;
        while used < allowance {
            let n = self.advance_runner(&mut runner, counter, allowance - used);
            used += n;
            // The exit is collected *before* a zero-cycle step is read as
            // "no address space", because a step can exit having charged
            // nothing: a fetch that faults in translation issues no bus
            // access, and this core charges per access (`Exec::fetch`). Read
            // the other way round, a prefetch abort on the first instruction
            // of a budget was dropped and the run came back empty — every
            // time, since resuming re-executes the same fetch.
            exit = runner.take_exit();
            if exit.is_some() {
                break;
            }
            if n == 0 {
                // No address space. Stop — retrying would spin.
                break;
            }
            if self.idle.load(Ordering::Relaxed) && used < allowance {
                // Halted with nothing to wake it: the rest of the budget
                // passes at once, as in `run_budget`.
                used += self.idle_skip(counter, runner.parts().0, allowance - used);
            }
            if let Some((output, levels)) = self.changed_timer(counter, runner.parts().0) {
                // A routed comparator can synchronously raise an interrupt
                // through another device. Publish outside the session lock.
                drop(session);
                output.drive(levels);
                session = self.session.lock();
                runner = self.runner(&mut session, &cfg);
                counter = runner.counter();
            }
        }
        session.settle_observe();
        let total = owed + used;
        session.state.debt = total.saturating_sub(ticks);
        let consumed = Consumed::new(total.min(ticks));
        match exit {
            Some(exit) => Run::exited(consumed, exit),
            None => Run::completed(consumed),
        }
    }

    /// Put the core in the state a Linux kernel leaves a user process in,
    /// for level-3 execution (`crate::usermode`).
    ///
    /// What a kernel's exec has done by the time the first user instruction
    /// runs, and nothing more:
    ///
    /// - the **reset sequence is discarded** — a freshly built core owes
    ///   one, and it would vector to `0x00000000` in Supervisor mode;
    /// - the `CPSR` is **User mode** (`0b10000`, DDI 0406C B1.3) with the
    ///   flags, `GE`, the `IT` state and the `A`/`I`/`F` masks clear. The `T`
    ///   bit and `E` are kept, so a Thumb entry point is
    ///   `set_cpsr(cpsr() | psr::T)` before or after this;
    /// - on a part with VFP, **the unit is on**: `CPACR` grants full access
    ///   to `cp10` and `cp11` (B4.1.40) — and clears `ASEDIS` where the part
    ///   has Advanced SIMD — and `FPEXC.EN` is set (the `FPEXC` description in DDI 0406C). A part without
    ///   a `CPACR` grants everything already.
    ///
    /// Everything else — `R0`–`R15`, the user `SP`, the TLS register — is the
    /// caller's, set after this call: switching to User mode moves the
    /// banked `SP` and `LR`, so a stack pointer written before it is written
    /// to the Supervisor bank. The thread-local-storage register Linux's
    /// `set_tls` writes is [`set_tpidruro`](Arm::set_tpidruro).
    pub fn enter_user_mode(&self) {
        if let Some(cp15) = self.cp15v7() {
            // All of cp10 and cp11, and the two disables cleared: the
            // register's own write mask keeps a disable for an option the
            // part lacks reading as one.
            cp15.set_cpacr(0x00f0_0000);
        }
        let mut session = self.session.lock();
        let state = &mut session.state;
        state.reset_pending = false;
        state.halted = false;
        state.waiting_for_event = false;
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if self.cfg.arch.ext.vfp.is_some() {
            state.vfp.reset_control();
            state.vfp.fpexc |= vfp::fpexc::EN;
        }
        let keep = state.regs.cpsr & (psr::T | psr::E);
        state.regs.write_cpsr(u32::from(Mode::USER.0) | keep);
    }

    /// `TPIDRURO`, the User Read-Only Thread ID register (DDI 0406C B4.1.151),
    /// or `None` on a part without one.
    ///
    /// Only an ARMv6K-or-later CP15 has it ([`Config::CORTEX_A9`],
    /// [`Config::ARM1176JZFS`]).
    #[must_use]
    pub fn tpidruro(&self) -> Option<u32> {
        self.cp15v7().map(|cp| cp.tpidruro())
    }

    /// Write `TPIDRURO` from the host: what Linux's `set_tls` call does for
    /// a user process, which can read the register (`MRC p15, 0, Rt, c13,
    /// c0, 3`) and cannot write it.
    ///
    /// # Errors
    ///
    /// [`Error::Unimplemented`] on a part without the register.
    pub fn set_tpidruro(&self, value: u32) -> Result<()> {
        let cp = self.cp15v7().ok_or(Error::Unimplemented(
            "TPIDRURO needs an ARMv6K-or-later CP15 (cortex-a9, arm1176jzf-s)",
        ))?;
        cp.set_tpidruro(value);
        Ok(())
    }

    /// Cycles owed to the next budget — see [`run_budget`](Arm::run_budget).
    #[must_use]
    pub fn cycle_debt(&self) -> u64 {
        self.session.lock().state.debt
    }

    /// Where a virtual address is mapped, as a debugger asks it.
    ///
    /// `None` is "the tables map nothing there". With the MMU off — and on a
    /// core built with `cp15 = "none"`, where it always is — this is the
    /// identity and cannot fail.
    ///
    /// Side-effect free by construction, which is the whole point of it being a
    /// separate call rather than a flag on the execution path: it does not
    /// consult or fill the core's TLB, it does not charge a cycle, it does not
    /// latch `FSR` or `FAR`, and the descriptor reads it makes carry
    /// [`MemAttrs::DEBUG`] so a page table living under an MMIO region is not
    /// disturbed by being looked at. VMSAv5 has no accessed or dirty bit to set
    /// — and could not set one anyway, because
    /// [`PhysMem`](cp::PhysMem) is read-only.
    ///
    /// It also asks a *permission-free* question: which physical address this
    /// virtual one names, not whether some access to it would be allowed. See
    /// [`Device::debug_translate`].
    #[must_use]
    pub fn translate_debug(&self, va: u32) -> Option<u32> {
        let cfg = self.config();
        let session = self.session.lock();
        let space = session.space.as_ref()?;
        exec::debug_translate(space, session.mmu.as_ref(), &cfg, va)
    }

    /// Disassemble `count` instructions starting at the **virtual** address
    /// `addr`, reading guest memory with debug attributes.
    ///
    /// This is the one to hand [`pc`](Arm::pc), and the reason the two forms
    /// have different names: an ARM program counter is a virtual address, and
    /// with the MMU on a listing that skipped translation would decode whatever
    /// happens to sit at the same number on the bus. Every byte is translated
    /// through [`translate_debug`](Arm::translate_debug), so a listing that runs
    /// off the end of a mapped page carries on into
    /// [`Listed::Unreadable`](disasm::Listed::Unreadable) with
    /// [`Missing::Untranslated`](disasm::Missing::Untranslated) rather than
    /// stopping or inventing bytes — the count is always what was asked for.
    ///
    /// `thumb` picks the instruction set; pass [`Arm::is_thumb`] to follow the
    /// core.
    #[must_use]
    pub fn disassemble_virtual(&self, addr: u32, count: usize, thumb: bool) -> Vec<disasm::Listed> {
        let cfg = self.config();
        let session = self.session.lock();
        let Some(space) = session.space.clone() else {
            return Vec::new();
        };
        let mmu = Arc::clone(&session.mmu);
        drop(session);
        let attrs = MemAttrs::DEBUG.with_requester(cfg.requester);
        disasm::disassemble_run_for(&cfg.arch, addr, count, thumb, |a| {
            let pa = exec::debug_translate(&space, mmu.as_ref(), &cfg, a)
                .ok_or(disasm::Missing::Untranslated)?;
            space
                .read(u64::from(pa), rsemu_core::value::Width::U8, attrs)
                .map(|v| v as u8)
                .map_err(|_| disasm::Missing::Unmapped)
        })
    }

    /// Disassemble `count` instructions starting at the **physical** address
    /// `addr`.
    ///
    /// The untranslated form, and it is not a legacy shim: a monitor inspecting
    /// a ROM image, a board bring-up test and every conformance harness in the
    /// tree genuinely want a bus address, and forcing them through a page table
    /// the guest has not built yet would be the wrong answer, not a safer one.
    /// The caller says which it means — that is why neither of these is called
    /// `disassemble`.
    ///
    /// Debug attributes are the point either way: a monitor listing the code
    /// around the PC must not pop a FIFO or clear a status bit on the way
    /// (`ROADMAP.md` §15, invariant 5).
    #[must_use]
    pub fn disassemble_physical(
        &self,
        addr: u32,
        count: usize,
        thumb: bool,
    ) -> Vec<disasm::Listed> {
        let Some(space) = self.space() else {
            return Vec::new();
        };
        let attrs = MemAttrs::DEBUG.with_requester(self.config().requester);
        disasm::disassemble_run_for(&self.cfg.arch, addr, count, thumb, |a| {
            space
                .read(u64::from(a), rsemu_core::value::Width::U8, attrs)
                .map(|v| v as u8)
                .map_err(|_| disasm::Missing::Unmapped)
        })
    }
}

/// Every name the `cpu` property accepts: the part whose architecture the
/// core implements.
pub const PARTS: &[&str] = &[
    "arm926ejs",
    "cortex-a9",
    "arm1176jzf-s",
    "cortex-a53-a32",
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    "cortex-a53-a32-simd",
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    "cortex-a53-a32-crypto",
];

/// The architecture a part name selects. `or_enum` has already rejected
/// anything not in [`PARTS`].
fn part_arch(part: &str) -> Arch {
    match part {
        "cortex-a9" => Arch::CORTEX_A9,
        "cortex-a53-a32" => Arch::CORTEX_A53_A32,
        #[cfg(feature = "cpu-arm-aprofile-neon")]
        "cortex-a53-a32-simd" | "cortex-a53-a32-crypto" => Arch::CORTEX_A53_A32_SIMD,
        "arm1176jzf-s" => Arch::ARM1176JZFS,
        _ => Arch::V5TE,
    }
}

/// The `cpu.arm` device class.
pub static CLASS: DeviceClass = DeviceClass {
    name: "cpu.arm",
    // 2: the chunk gained the scheduler debt, without which a restored core
    //    runs one instruction free.
    // 3: a core built with `cp15 = "arm926ejs"` appends its CP15 registers. A
    //    core without one writes the same bytes it wrote at v2, but the chunk
    //    is no longer the same shape for every instance of the class, so the
    //    version moves for all of them rather than silently for some.
    // 4: a core built with `cp15 = "cortex-a9"` appends its ARMv7 CP15
    //    registers instead. Every configuration that existed at v3 writes the
    //    same bytes it did, which is why the v3 step in `migrations` is the
    //    identity.
    // 5: a core whose part has VFP appends the register file, FPSCR and
    //    FPEXC after CP15. Same reasoning as 3: a core without writes the v4
    //    bytes, but the class's chunk is no longer one shape.
    // 6: a core whose part has ARMv6 appends the local exclusive monitor and
    //    the event register after everything else. An ARMv5 core's bytes are
    //    unchanged, and a v5 chunk without the trailer means the reset values:
    //    see `migrations`.
    // 7: every core appends its `hold` latch, its reset address and whether
    //    it is fetching untranslated after switching the MMU on -- ten
    //    bytes, last; the v6 step in `migrations` appends what a v6 core
    //    implied (not held, the architectural vector, translated fetches).
    // 8: only the newly introduced Cortex-A53 AArch32 part appends the
    //    Generic Timer registers. Existing payloads are unchanged.
    // 9: the Cortex-A53 part appends its CP14 debug registers after the
    //    timer. Every other part writes the bytes it did, and a v8 chunk of
    //    an A53 simply ends before them: see `migrations`.
    version: 9,
    summary: "A-profile 32-bit ARM CPU core: ARMv5TE (ARM926EJ-S) with Thumb, ARMv6KZ (ARM1176JZF-S), ARMv7-A (Cortex-A9), or the Cortex-A53 AArch32 subset",
    properties: &[
        PropertySpec {
            name: "big-endian",
            kind: ValueKind::Bool,
            required: false,
            summary: "use big-endian byte order for data accesses",
        },
        PropertySpec {
            name: "high-vectors",
            kind: ValueKind::Bool,
            required: false,
            summary: "put the exception vectors at 0xffff0000 from reset (VINITHI)",
        },
        PropertySpec {
            name: "alignment-faults",
            kind: ValueKind::Bool,
            required: false,
            summary: "take a data abort on an unaligned access instead of rotating",
        },
        PropertySpec {
            name: "cp15",
            kind: ValueKind::Str,
            required: false,
            summary: "the system control coprocessor: `none`, `arm926ejs` (VMSAv5), `cortex-a9` (VMSAv7), `arm1176` (VMSAv6) or `cortex-a53-a32`; defaults to the part's own",
        },
        PropertySpec {
            name: "cntfrq",
            kind: ValueKind::Uint,
            required: false,
            summary: "Cortex-A53 AArch32 counter frequency in Hz at reset",
        },
        PropertySpec {
            name: "cntdiv",
            kind: ValueKind::Uint,
            required: false,
            summary: "Cortex-A53 AArch32 core cycles per counter tick",
        },
        PropertySpec {
            name: "cpu-id",
            kind: ValueKind::Uint,
            required: false,
            summary: "this core's number in its cluster, MPIDR.Aff0 (0-3; ARMv7 CP15 only)",
        },
        PropertySpec {
            name: "cluster-id",
            kind: ValueKind::Uint,
            required: false,
            summary: "the cluster's number, MPIDR.Aff1 (0-15; ARMv7 CP15 only)",
        },
        PropertySpec {
            name: "periphbase",
            kind: ValueKind::Addr,
            required: false,
            summary: "the MPCore private peripheral base CBAR reports (ARMv7 CP15 only)",
        },
        PropertySpec {
            name: "cpu",
            kind: ValueKind::Str,
            required: false,
            summary: "which part's architecture: `arm926ejs` (ARMv5TE), `cortex-a9` (ARMv7-A), `arm1176jzf-s` (ARMv6KZ), `cortex-a53-a32`, or with cpu-arm-aprofile-neon `cortex-a53-a32-simd` (Advanced SIMD) or `cortex-a53-a32-crypto` (and the Cryptographic Extension)",
        },
        PropertySpec {
            name: "tlb-entries",
            kind: ValueKind::Uint,
            required: false,
            summary: "software TLB entries per access kind (a power of two from 256 to 4096, default 256)",
        },
        PropertySpec {
            name: "store-pc-offset",
            kind: ValueKind::Uint,
            required: false,
            summary: "what a store of R15 writes: the instruction plus 8 or plus 12",
        },
        PropertySpec {
            name: "engine",
            kind: ValueKind::Str,
            required: false,
            summary: "interp (default), jit or jit-host with cpu-arm-aprofile-lift",
        },
        PropertySpec {
            name: "monitor",
            kind: ValueKind::Link,
            required: false,
            summary: "the `arm.exclusive` object whose global exclusive monitor this core shares",
        },
        PropertySpec {
            name: "held",
            kind: ValueKind::Bool,
            required: false,
            summary: "start held in reset until the `hold` input falls (default false)",
        },
    ],
    construct: |props| Ok(Box::new(Arm::from_props(props)?)),
};

/// This class's snapshot upgrade steps.
///
/// v3 to v4 is the identity: v4 added a byte layout only for a CP15 that did
/// not exist at v3, so every v3 chunk already is a valid v4 chunk. Registered
/// in the commit that bumped the version, because that is `machine::migrate`'s
/// rule — and because without it every v3 snapshot of an ARM926 board would be
/// refused for a change that did not touch it.
///
/// # Errors
///
/// v5 to v6 is the identity too: v6 added a trailer that only an
/// ARMv6-or-later core writes, and `load` reads it only if it is there.
///
/// # Errors
///
/// If a step is already registered for this class.
pub fn migrations(migrations: &mut rsemu_core::state::Migrations) -> Result<()> {
    migrations.register(CLASS.name, 3, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        Ok(())
    })?;
    // v4 -> v5 is the identity for the same reason: only a VFP part appends
    // anything, and no configuration that could be saved at v4 had VFP state.
    migrations.register(CLASS.name, 4, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        Ok(())
    })?;
    migrations.register(CLASS.name, 5, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        Ok(())
    })?;
    // v6 -> v7 appends the trailer a v6 core implied: not held, the
    // architectural vector.
    migrations.register(CLASS.name, 6, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        out.push(0);
        out.extend_from_slice(&NO_RESET_ADDRESS.to_le_bytes());
        out.push(0);
        Ok(())
    })?;
    migrations.register(CLASS.name, 7, |r, out| {
        out.extend_from_slice(r.take(r.remaining())?);
        Ok(())
    })?;
    // v8 -> v9 is the identity: only a Cortex-A53 appends anything, and
    // `load` gives a chunk that ends before the debug registers their reset
    // values, which is what a v8 core's read as.
    migrations.register(CLASS.name, 8, |r, out| {
        out.extend_from_slice(r.take(r.remaining())?);
        Ok(())
    })
}

/// Add this core's class to a registry.
///
/// Registration is explicit per feature rather than link-time magic
/// (`ROADMAP.md` §4.4), so the machine assembly layer calls this from its own
/// `#[cfg(feature = "cpu-arm-aprofile")]` arm.
///
/// # Errors
///
/// If something already claimed the name.
pub fn register(reg: &mut Registry) -> Result<()> {
    reg.add(&CLASS)
}

impl Device for Arm {
    fn diagnostics(&self) -> Vec<rsemu_core::Diagnostic> {
        use rsemu_core::Diagnostic;
        let session = self.session.lock();
        let (hits, misses) = session.tlb.stats();
        let fields = alloc::vec![
            Diagnostic::new("cycles", session.state.cycles),
            Diagnostic::new("cycle_debt", session.state.debt),
            Diagnostic::new("halted", session.state.halted),
            Diagnostic::new("tlb_entries", session.tlb.entries()),
            Diagnostic::new("tlb_hits", hits),
            Diagnostic::new("tlb_misses", misses),
        ];
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        if let Some(jit) = session.derived.jit.as_ref() {
            let mut fields = fields;
            let stats = jit.stats();
            fields.extend([
                Diagnostic::new("jit_blocks", stats.blocks),
                Diagnostic::new("jit_compiled", stats.compiled),
                Diagnostic::new("jit_translated", stats.translated),
                Diagnostic::new("jit_retired", stats.retired),
                Diagnostic::new("jit_interpreted", stats.interpreted),
            ]);
            let (loads, stores) = jit.inlined().unwrap_or_default();
            fields.extend([
                Diagnostic::new("jit_jumped", jit.jumped()),
                Diagnostic::new("jit_fast_loads", loads),
                Diagnostic::new("jit_fast_stores", stores),
            ]);
            return fields;
        }
        fields
    }

    fn class(&self) -> &'static DeviceClass {
        &CLASS
    }

    /// The debug surface's route to the MMU: this is how a gdb `m` packet
    /// naming a virtual address reaches the right physical one.
    ///
    /// A 32-bit core, so the address is truncated on the way in and widened on
    /// the way out. An address above 4 GiB cannot be mapped by anything an
    /// ARMv5 has, so it is refused rather than silently wrapped into the low
    /// four gigabytes and answered as if it were a different address.
    ///
    /// With the MMU off the answer is [`DebugTranslation::Identity`], as the
    /// A64 core's is and every core without an MMU's: nothing translates,
    /// which is not the same statement as "this address maps to itself". A
    /// debugger asks the first to decide whether the bus's own map describes
    /// the addresses the guest uses, and `Mapped(va)` told it that
    /// translation was in force when none was.
    fn debug_translate(&self, va: u64) -> DebugTranslation {
        let Ok(va) = u32::try_from(va) else {
            return DebugTranslation::Unmapped;
        };
        if !self.session.lock().mmu.regime().translating {
            return DebugTranslation::Identity;
        }
        match self.translate_debug(va) {
            Some(pa) => DebugTranslation::Mapped(u64::from(pa)),
            None => DebugTranslation::Unmapped,
        }
    }

    fn export(&self, which: ExportId) -> Option<Export> {
        (which == ExportId::RESET_ADDRESS).then(|| Export::Cell(Arc::clone(&self.reset_address)))
    }

    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        // Nothing outward. A CPU with no address space cannot fetch, but
        // realize runs *before* the machine binds one — that check belongs to
        // `Instance::bind`, which is where the space arrives.
        Ok(())
    }

    fn reset(&self, kind: ResetKind) {
        // CP15 is reset by the same signal the core is, warm or cold, so a
        // reset puts its registers back too — including the MMU enable, which
        // is what makes a rebooted machine fetch its reset vector physically
        // (DDI 0406C B1.9.10). The reset pin path does the same in `step`.
        match &self.cp15 {
            Some(SystemCp::V5(cp15)) => cp15.reset(),
            Some(SystemCp::V7(cp15)) => cp15.reset(),
            None => {}
        }
        {
            let mut session = self.session.lock();
            // Derived state, and the cheapest correct thing to do with it.
            session.tlb.flush();
            // A pass armed for an instruction the reset has overtaken.
            session.set_access_pass(false);
            session.clear_exclusive();
            if kind.is_power_on() {
                session.state = State::new();
                session.state.timer = self.timers.as_ref().map(timer::Outputs::initial);
            } else {
                // A warm reset is a pulse on the reset input: the reset
                // sequence runs, and nothing else is forced.
                session.state.reset_pending = true;
                if let Some(timer) = session.state.timer.as_mut() {
                    timer.reset();
                }
                session.state.halted = false;
                session.state.waiting_for_event = false;
            }
        }
        if kind.is_power_on() {
            // The input levels belong to whatever drives them; only a cold
            // start may assume they are idle.
            self.lines.restore((false, false));
            // An event sent to the machine that was is not owed to this one.
            self.lines.take_event();
        }
        // The latch is internal bookkeeping either way: the sequence the
        // machine just asked for is the one it owed.
        self.lines.take_reset_request();
        // A core the board holds in reset goes back to being held when the
        // board resets; whatever releases it will again.
        if self.held_at_reset {
            self.lines.hold.store(true, Ordering::Release);
        }
        self.publish_timer();
    }

    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        // Fold the pin's latch in first. It is not a separate field in the
        // chunk: `reset_pending` is where it was always going, and a snapshot
        // taken between an assertion and the next step would otherwise lose
        // the reset entirely.
        let reset = self.lines.take_reset_request();
        let state = {
            let mut session = self.session.lock();
            session.state.reset_pending |= reset;
            session.state
        };
        for value in state.regs.r {
            w.write_u32(value)?;
        }
        w.write_u32(state.regs.cpsr)?;
        for bank in state.regs.banked_sp_lr {
            w.write_u32(bank[0])?;
            w.write_u32(bank[1])?;
        }
        for bank in state.regs.banked_r8_r12 {
            for value in bank {
                w.write_u32(value)?;
            }
        }
        for value in state.regs.spsr {
            w.write_u32(value)?;
        }
        w.write_u64(state.cycles)?;
        w.write_bool(state.halted)?;
        w.write_bool(state.reset_pending)?;
        w.write_u64(state.faults)?;
        w.write_u32(state.last_fault)?;
        w.write_u32(state.last_swi)?;
        w.write_u16(state.last_bkpt)?;
        w.write_u64(state.debt)?;
        let (irq, fiq) = self.lines.snapshot();
        w.write_bool(irq)?;
        w.write_bool(fiq)?;
        // CP15 last, so the bytes a core without one writes are exactly the
        // bytes it always wrote. The TLB is not here and never will be: it is
        // derived state, and a snapshot that carried it would be asserting
        // something about the future rather than about the machine.
        match &self.cp15 {
            Some(SystemCp::V5(cp15)) => cp15.save(w)?,
            Some(SystemCp::V7(cp15)) => cp15.save(w)?,
            None => {}
        }
        // VFP after CP15, for the same reason CP15 is last: a part without
        // one writes exactly what it always did. `new` has already cleared
        // `vfp` in a build without the feature, so this is the one test.
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if self.cfg.arch.ext.vfp.is_some() {
            state.vfp.save(w)?;
        }
        // v4: the ARMv6 execution state, only for a part that has it — so an
        // ARMv5 core's chunk is byte-for-byte what it was.
        if self.cfg.arch.ext.v6 {
            let event = state.event || self.lines.event.load(Ordering::Acquire);
            match state.monitor.tag() {
                Some(tag) => {
                    w.write_bool(true)?;
                    w.write_u32(tag)?;
                }
                None => {
                    w.write_bool(false)?;
                    w.write_u32(0)?;
                }
            }
            w.write_bool(event)?;
            w.write_bool(state.waiting_for_event)?;
        }
        // v7, last for every part.
        w.write_bool(self.lines.hold.load(Ordering::Acquire))?;
        w.write_u64(self.reset_address.load(Ordering::Acquire))?;
        w.write_bool(state.flat_fetch)?;
        if let Some(timer) = state.timer {
            timer.save(w)?;
        }
        // v9, last: the Cortex-A53's CP14 debug registers. Nothing for any
        // other part.
        if let Some(SystemCp::V7(cp15)) = &self.cp15 {
            cp15.save_debug(w)?;
        }
        Ok(())
    }

    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        let mut state = State::new();
        for value in &mut state.regs.r {
            *value = r.read_u32()?;
        }
        state.regs.cpsr = r.read_u32()?;
        for bank in &mut state.regs.banked_sp_lr {
            bank[0] = r.read_u32()?;
            bank[1] = r.read_u32()?;
        }
        for bank in &mut state.regs.banked_r8_r12 {
            for value in bank {
                *value = r.read_u32()?;
            }
        }
        for value in &mut state.regs.spsr {
            *value = r.read_u32()?;
        }
        state.cycles = r.read_u64()?;
        state.halted = r.read_bool()?;
        state.reset_pending = r.read_bool()?;
        state.faults = r.read_u64()?;
        state.last_fault = r.read_u32()?;
        state.last_swi = r.read_u32()?;
        state.last_bkpt = r.read_u16()?;
        state.debt = r.read_u64()?;
        let irq = r.read_bool()?;
        let fiq = r.read_bool()?;
        match &self.cp15 {
            Some(SystemCp::V5(cp15)) => cp15.load(r)?,
            Some(SystemCp::V7(cp15)) => cp15.load(r)?,
            None => {}
        }
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if self.cfg.arch.ext.vfp.is_some() {
            state.vfp = vfp::VfpRegs::load(r)?;
        }
        // The v6 trailer, before the v7 one's nine bytes. A v3 chunk (carried forward unchanged by
        // `migrations`) has none, and a v3 build never executed an `LDREX` or
        // a `WFE` — it decoded both as Undefined — so the state it implies is
        // exactly the default: monitor open, no event, not waiting.
        if self.cfg.arch.ext.v6 && r.remaining() > 10 {
            let armed = r.read_bool()?;
            let tag = r.read_u32()?;
            state.monitor = LocalMonitor::from_tag(armed.then_some(tag));
            state.event = r.read_bool()?;
            state.waiting_for_event = r.read_bool()?;
        }
        let held = r.read_bool()?;
        let reset_address = r.read_u64()?;
        state.flat_fetch = r.read_bool()?;
        if let Some(outputs) = &self.timers {
            let mut timer = outputs.initial();
            timer.load(r)?;
            state.timer = Some(timer);
        }
        // The v9 trailer. A v8 chunk has none, and a v8 core's debug
        // registers were not storage: they come back at their reset values.
        if let Some(SystemCp::V7(cp15)) = &self.cp15 {
            cp15.load_debug(r)?;
        }
        // Stored, not set: a restore is not a release.
        self.lines.hold.store(held, Ordering::Release);
        self.reset_address.store(reset_address, Ordering::Release);
        self.lines.take_event();
        {
            let mut session = self.session.lock();
            // Discard the old space reservation before restoring the saved
            // local tag. The expected bytes are derived and cannot be reused.
            session.clear_exclusive();
            session.state = state;
            // Never saved, and not owed to the machine that was restored.
            session.set_access_pass(false);
            // Whatever the TLB held describes the machine we are replacing.
            session.tlb.flush();
        }
        self.lines.take_reset_request();
        self.lines.restore((irq, fiq));
        self.pins.lock().restoring = true;
        self.publish_timer();
        Ok(())
    }

    fn after_load(&self) {
        // RESET announced high or a transient release of HOLD while
        // restoring the nets can both request a second reset. Keep the
        // final levels. The saved pulse is in State::reset_pending.
        if ::core::mem::take(&mut self.pins.lock().restoring) {
            self.lines.take_reset_request();
        }
    }

    fn connect(&self, port: &str, source: WireSource) -> Result<()> {
        self.timers
            .as_ref()
            .ok_or_else(|| Error::Property("timer outputs require cortex-a53-a32".into()))?
            .connect(port, source)
    }
    fn announce(&self, _port: &str) {
        self.publish_timer();
    }

    fn sink(&self, port: &str, sources: &[WireId]) -> Option<SinkPin> {
        // The fan-in can only be built now: it is told its sources at
        // construction and no `WireId` existed when this core was made.
        //
        // Every pin is named the way the package names it, minus the bar:
        // `nIRQ` and `nFIQ` are asserted low on real silicon, and inverting a
        // level belongs to whatever models the wire, not to the core.
        let mut pins = self.pins.lock();
        let sink: Arc<dyn WireSink> = match port {
            "irq" => {
                let pin = Arc::new(InterruptPin::from_lines(
                    Arc::clone(&self.lines),
                    Interrupt::Irq,
                    sources,
                ));
                pins.irq = Some(Arc::clone(&pin));
                pin
            }
            "fiq" => {
                let pin = Arc::new(InterruptPin::from_lines(
                    Arc::clone(&self.lines),
                    Interrupt::Fiq,
                    sources,
                ));
                pins.fiq = Some(Arc::clone(&pin));
                pin
            }
            "reset" => {
                let pin = Arc::new(ResetPin::new(Arc::clone(&self.lines), sources));
                pins.reset = Some(Arc::clone(&pin));
                pin
            }
            "hold" => {
                let pin = Arc::new(HoldPin {
                    lines: Arc::clone(&self.lines),
                    inputs: FanIn::new(sources),
                });
                pins.hold = Some(Arc::clone(&pin));
                pin
            }
            _ => return None,
        };
        Some(SinkPin { sink, line: 0 })
    }

    fn exceptions(&self) -> Option<Vec<rsemu_core::trace::ExceptionCount>> {
        Some(self.lines.exception_report())
    }

    fn is_runnable(&self) -> bool {
        true
    }

    fn run(&self, budget: Budget) -> Consumed {
        Consumed::new(self.run_budget(budget.ticks))
    }

    fn access_watch_kinds(&self) -> AccessKinds {
        ExitingCore::observable_accesses(self)
    }

    fn attach_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        ExitingCore::set_access_watch(self, watch)
    }

    fn take_access_stop(&self) -> Option<Exit> {
        self.session.lock().access_stop.take()
    }

    fn access_refuse_kinds(&self) -> AccessKinds {
        ExitingCore::refusable_accesses(self)
    }

    fn arm_access_pass(&self, armed: bool) -> bool {
        ExitingCore::set_access_pass(self, armed)
    }

    fn attach_cursor(&self, cursor: TickCursor) {
        // Every budget ends at an event a device takes on while this core
        // runs, so the scheduler builds it the means to ask
        // ([`Arm::run_budget`]).
        cursor.stop_at_new_events();
        *self.cursor.lock() = Some(cursor);
    }
}

/// The level-3 seam (`ROADMAP.md` §2.1): a core that can stop *at* an `SVC`
/// and hand control out rather than vectoring to a guest handler.
///
/// Arming [`ExitMask::USER`] after [`Arm::enter_user_mode`] is what turns
/// this from a machine's CPU into a user-mode one. Addresses cross the trait
/// as `u64` and are truncated to the core's 32 bits on the way in.
///
/// [`set_pc`](ExitingCore::set_pc) writes `R15` and does not interwork: the
/// instruction set is the `CPSR`'s `T` bit, which
/// [`Arm::set_cpsr`] changes. [`sp`](ExitingCore::sp) is `R13` of the
/// current mode — the user stack pointer, once in User mode.
impl ExitingCore for Arm {
    fn exit_mask(&self) -> ExitMask {
        ExitMask::from_bits(self.exits.load(Ordering::Relaxed))
    }

    fn set_exit_mask(&self, mask: ExitMask) {
        self.exits.store(mask.bits(), Ordering::Relaxed);
    }

    fn run_to_exit(&self, budget: Budget) -> Run {
        self.run_to_exit_ticks(budget.ticks)
    }

    fn pc(&self) -> u64 {
        u64::from(Arm::pc(self))
    }

    fn set_pc(&self, pc: u64) {
        Arm::set_pc(self, pc as u32);
    }

    fn sp(&self) -> u64 {
        u64::from(self.reg(13))
    }

    fn set_sp(&self, sp: u64) {
        self.set_reg(13, sp as u32);
    }

    /// Loads and stores, on every part — ARMv5TE to ARMv8-A AArch32, in ARM
    /// and Thumb state, with the MMU on or off — and under every engine:
    /// the interpreter reports both, and a translating engine interprets for
    /// as long as a watch is attached. `docs/cpu/arm.md` ("Observing memory
    /// accesses on the 32-bit cores") says exactly what a record is here.
    fn observable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    /// Attach `watch`, or detach. In force afterwards unless it names a
    /// kind this core cannot report or cannot refuse, which nothing here
    /// does.
    fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        if let Some(watch) = &watch
            && !(self.observable_accesses().contains(watch.set().kinds())
                && self
                    .refusable_accesses()
                    .contains(watch.before_set().kinds()))
        {
            return false;
        }
        let mut session = self.session.lock();
        // An armed pass is the consumer's and outlives the watch it was
        // armed under.
        let pass = session.access_pass();
        session.observe = crate::observe32::Observing::new(watch, pass);
        true
    }

    fn access_watch(&self) -> Option<AccessWatch> {
        self.session
            .lock()
            .observe
            .as_deref()
            .and_then(crate::observe32::Observing::watch)
            .cloned()
    }

    /// Loads and stores, on every part and under every engine, as for
    /// [`observable_accesses`](Self::observable_accesses) and for its
    /// reason: a translating engine interprets for as long as a watch is
    /// attached or a pass armed. `docs/cpu/arm.md` ("Stopping before an
    /// access") says what is offered and when. Nothing this core writes is
    /// unrefusable: an exception entry here pushes no frame.
    fn refusable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    fn set_access_pass(&self, armed: bool) -> bool {
        self.session.lock().set_access_pass(armed);
        true
    }

    fn access_pass(&self) -> bool {
        self.session.lock().access_pass()
    }
}

impl Initiator for Arm {
    fn requester(&self) -> RequesterId {
        RequesterId(self.requester.load(Ordering::Relaxed))
    }
}

/// The machine layer's half: a core needs an address space, and this is where
/// the machine gives it one.
///
/// **CP15 does not arrive here either**, and that is the point: it arrived at
/// construction. `cp15 = "arm926ejs"` on the object is read by
/// [`Arm::from_props`], so by the time the machine layer is binding an address
/// space the core already has its MMU (see [`System`]). Binding stayed a
/// two-line function and `Device::export` did not have to grow a shape for a
/// `dyn Coprocessor`.
///
/// What a downstream SoC still does through [`Arm::attach_mmu`] and
/// [`Arm::attach_coprocessor`] is add what is genuinely its own: the caches,
/// the TCMs, a coprocessor 14.
impl rsemu_core::machine::Instance for Arm {
    fn bind(&self, ctx: &rsemu_core::machine::BindCtx<'_>) -> Result<()> {
        // A CPU with no address space cannot fetch, and a machine that runs
        // zero instructions and says nothing is the worst of both worlds.
        let space = ctx.space().ok_or_else(|| Error::Config {
            at: ctx.path().to_string(),
            message: String::from(
                "an ARM core needs an address space to fetch from (`space = mem`)",
            ),
        })?;
        self.attach_space(Arc::clone(space));
        self.set_requester(ctx.requester());
        if let Some(path) = &self.monitor_link {
            let monitor =
                ctx.export_as::<monitor::SharedMonitor>(path, ExportId::EXCLUSIVE_MONITOR)?;
            self.attach_global_monitor(monitor);
        }
        Ok(())
    }
}

/// Bind [`CLASS`] into the machine graph.
///
/// # Errors
///
/// If the class name is already bound.
pub fn bind(bindings: &mut rsemu_core::machine::Bindings) -> Result<()> {
    bindings.bind(CLASS.name, |props| Ok(Arc::new(Arm::from_props(props)?)))
}

/// What the validator should know about `cpu.arm`.
#[must_use]
pub fn schema() -> rsemu_core::machine::validate::ClassSchema {
    use rsemu_core::machine::validate::{ClassSchema, PortDir, PropSchema};
    ClassSchema::new(CLASS.name)
        .prop(PropSchema::new("big-endian", ValueKind::Bool))
        .prop(PropSchema::new("high-vectors", ValueKind::Bool))
        .prop(PropSchema::new("alignment-faults", ValueKind::Bool))
        .prop(PropSchema::new("store-pc-offset", ValueKind::Uint).range(8, 12))
        .prop(PropSchema::new("cp15", ValueKind::Str).values(System::NAMES))
        .prop(PropSchema::new("cpu", ValueKind::Str).values(PARTS))
        .prop(PropSchema::new("cntfrq", ValueKind::Uint).range(1, u64::from(u32::MAX)))
        .prop(PropSchema::new("cntdiv", ValueKind::Uint).range(1, u64::from(u32::MAX)))
        .prop(PropSchema::new("cpu-id", ValueKind::Uint).range(0, 3))
        .prop(PropSchema::new("cluster-id", ValueKind::Uint).range(0, 15))
        .prop(PropSchema::new("periphbase", ValueKind::Addr))
        .prop(PropSchema::new("held", ValueKind::Bool))
        .prop(PropSchema::new("monitor", ValueKind::Link))
        .prop(PropSchema::new("engine", ValueKind::Str).values(ENGINES))
        .port("cntp", PortDir::Out)
        .port("cntv", PortDir::Out)
        .port("irq", PortDir::In)
        .port("fiq", PortDir::In)
        .port("reset", PortDir::In)
        .port("hold", PortDir::In)
}

/// The `hold` input: the core is held in reset while it is high, and leaves
/// reset — from its reset address — when it falls.
///
/// Separate from `reset`, which is a pulse the core answers at once even if
/// the line stays asserted: a board that keeps a secondary core off until
/// software releases it needs the level.
#[derive(Debug)]
pub struct HoldPin {
    lines: Arc<Lines>,
    inputs: FanIn,
}

impl WireSink for HoldPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        self.lines
            .set_hold(self.inputs.resolve(Resolve::Or).is_high());
    }
}

/// One of the core's two interrupt inputs, as something a [`Wire`] can drive.
///
/// A wire hands each sink the level of the *driver that changed*, not the
/// resolved level of the net, because a net with several drivers is resolved
/// by whoever cares. An ARM interrupt line typically has one driver — an
/// interrupt controller — but wire-OR is the right default for the open-drain
/// case, and it is what an SoC without a controller does.
///
/// [`Wire`]: rsemu_core::wire::Wire
#[derive(Debug)]
pub struct InterruptPin {
    lines: Arc<Lines>,
    which: Interrupt,
    inputs: FanIn,
    resolve: Resolve,
}

impl InterruptPin {
    /// Connect `which` input of `cpu` to a net driven by `sources`.
    ///
    /// The pin keeps a handle on the core's *input latches*, not on the core:
    /// the core owns the pin — something must, since a net holds only a weak
    /// reference to its sinks — and a pin that owned the core back would be a
    /// cycle the machine could never drop.
    #[must_use]
    pub fn new(cpu: Arc<Arm>, which: Interrupt, sources: &[WireId]) -> InterruptPin {
        InterruptPin::from_lines(Arc::clone(&cpu.lines), which, sources)
    }

    /// The same, given the latches directly.
    fn from_lines(lines: Arc<Lines>, which: Interrupt, sources: &[WireId]) -> InterruptPin {
        InterruptPin {
            lines,
            which,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The same pin with an explicit resolution rule.
    #[must_use]
    pub fn with_resolve(mut self, resolve: Resolve) -> InterruptPin {
        self.resolve = resolve;
        self
    }

    /// Which input this is.
    #[must_use]
    pub fn which(&self) -> Interrupt {
        self.which
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for InterruptPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        let asserted = self.inputs.resolve(self.resolve).is_high();
        match self.which {
            Interrupt::Irq => self.lines.irq.store(asserted, Ordering::Release),
            Interrupt::Fiq => self.lines.fiq.store(asserted, Ordering::Release),
        }
    }
}

/// The core's reset input, as something a [`Wire`] can drive.
///
/// Separate from [`InterruptPin`] because a reset is not an interrupt: it has
/// no mask, no banked link register and no vector of its own beyond address
/// zero. Asserting the line latches a request; the sequence itself runs on the
/// next [`Arm::step`], which is when the core can fetch from the vector.
///
/// [`Wire`]: rsemu_core::wire::Wire
#[derive(Debug)]
pub struct ResetPin {
    lines: Arc<Lines>,
    inputs: FanIn,
    resolve: Resolve,
}

impl ResetPin {
    /// Connect `cpu`'s reset pin to a net driven by `sources`.
    #[must_use]
    pub fn new_for(cpu: Arc<Arm>, sources: &[WireId]) -> ResetPin {
        ResetPin::new(Arc::clone(&cpu.lines), sources)
    }

    /// The same, given the latches directly.
    fn new(lines: Arc<Lines>, sources: &[WireId]) -> ResetPin {
        ResetPin {
            lines,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for ResetPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        // Latch on assertion rather than on release: a machine whose reset
        // button is still held should still come up, instead of waiting for a
        // release nobody modelled.
        if self.inputs.resolve(self.resolve).is_high() {
            self.lines.request_reset();
        }
    }
}
