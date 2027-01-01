//! The interpreter: ARMv5TE, and — through `exec_v6.rs` and the `ext.v6`
//! branches here — the ARMv6/ARMv7 A32 additions and PSR model.
//!
//! # The timing model, and why it is not a cycle table
//!
//! A 6502 cycle *is* a bus access, so that core needs no cycle counter at all.
//! An ARM9 is not like that: it has a five-stage pipeline, a prefetch unit,
//! Harvard caches and a write buffer, and the cost of an instruction depends on
//! what the two caches were holding — none of which is the core's to know,
//! because the caches and the TCMs live behind CP15 and belong to the SoC
//! (see [`super::cp`]).
//!
//! Inventing a precision we cannot justify would be worse than admitting the
//! model, so the model is stated plainly. It is ARM's own **S/N/I accounting**
//! (the instruction-cycle summary in the ARM7TDMI and ARM9 datasheets),
//! evaluated against **zero-wait-state memory**:
//!
//! | Contribution | Cycles |
//! | --- | --- |
//! | Instruction fetch | 1 (one bus access) |
//! | Each data access | 1 (one bus access) |
//! | Register-controlled shift | +1 internal |
//! | Multiply | +*m* internal, *m* from the early-termination rule |
//! | Any load (`LDR`, `LDM`, `LDRH`, `SWP`, …) | +1 internal, the address-to-data cycle |
//! | Any write to `R15`, including exception entry | +2 internal, the pipeline refill |
//!
//! Each *access* is charged where it happens, so a device on the bus sees the
//! traffic in the order hardware would. The arithmetic then reproduces ARM's
//! published totals exactly: `LDR` is 1 + 1 + 1 = 3 against ARM's 1S + 1N +
//! 1I; `STR` is 2 against 2N; `LDM` of *n* registers is *n* + 2 against
//! *n*S + 1N + 1I; `STM` is *n* + 1 against (*n* − 1)S + 2N; `B` is 3 against
//! 2S + 1N. The one bookkeeping difference is *where* a branch's refill lands:
//! ARM charges the target's fetch to the branch, we charge it to the target.
//! Total elapsed time over any run is the same.
//!
//! What is **not** modelled: the prefetch unit's speculative fetches (we fetch
//! exactly the instruction we execute, once), cache hits and misses, the write
//! buffer, and wait states. A SoC that wants those adds them in its memory
//! system, where they belong.
//!
//! # `R15` reads as the instruction plus eight
//!
//! Kept literally rather than compensated for: after the fetch, `r[15]` holds
//! the instruction's address plus eight in ARM state and plus four in Thumb,
//! so every register read is a plain array index. If the instruction did not
//! write `R15`, the last thing [`Exec::step`] does is set it to the next
//! instruction's address. A register-controlled shift makes `R15` read plus
//! *twelve* instead, which is the extra pipeline cycle showing through; the
//! architecture calls that case UNPREDICTABLE, and this is the ARM7TDMI
//! behaviour every assembler that relies on it expects.
//!
//! # Thumb-2
//!
//! On a part with Thumb-2, Thumb state fetches a second halfword whenever
//! the first starts a 32-bit instruction, decodes the pair with
//! [`super::thumb2`] into the same [`Decoded`] an A32 word produces, and
//! executes it through the same arms — the ALU, the shifter, the load/store
//! helpers with their alignment, exclusive-monitor and `CPSR.E` handling, the
//! coprocessor and VFP seams. Three things are Thumb's own:
//!
//! - **`ITSTATE`** (DDI 0406C A2.5.2), kept where the architecture keeps it,
//!   in `CPSR[26:25]` and `CPSR[15:10]`. Inside a block every instruction of
//!   either width executes under the block's condition, a failed one is
//!   skipped without side effects, and afterwards the state advances
//!   (`ITAdvance`) — unless the instruction replaced the `CPSR` wholesale
//!   (an exception entry, which saves the *unadvanced* state for a restart,
//!   or an exception return, which restores the one it saved) or was `IT`
//!   itself. `SVC` advances first, because its return address is the next
//!   instruction (`TakeSVCException`, B1.9.9).
//! - **16-bit flag setting**: the data-processing encodings that always set
//!   the flags outside an `IT` block set none inside one (`setflags =
//!   !InITBlock()` throughout A8.8's 16-bit encodings).
//! - **the PC**: it reads as the instruction plus four; the literal loads,
//!   `ADR`, `LDRD` (literal) and `LDC` (literal) use `Align(PC, 4)`
//!   ([`Exec::base_reg`]); `BL` leaves the next instruction's address with
//!   bit 0 set; and `BLX` (immediate) switches to ARM state at
//!   `Align(PC, 4) + imm` (A8.8.25).
//!
//! # Sources
//!
//! ARM ARM (DDI 0100): A2.5 (registers and modes), A2.6 (exceptions, their
//! priority, and the `R14` values each one saves), A2.8 (endianness), A3
//! (the encoding tables), A4.1 (per-instruction operation pseudocode), A5
//! (addressing modes), A6/A7 (Thumb), A10 (the DSP extensions). ARM DDI 0406C
//! A2.3.1 (the PC in Thumb state), A2.3.2 (`BXWritePC`, `LoadWritePC`,
//! `ALUWritePC`), A2.5.2 (`ITSTATE`) and B1.9 (exception entry and the link
//! values in each state) for Thumb-2. Cycle counts from the
//! instruction-cycle-timing summaries in ARM's ARM7TDMI and ARM9
//! datasheets. No emulator source of any licence was consulted.

use ::core::cell::Cell;
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::exec::observe::MemAccessKind;
use rsemu_core::exec::{Access as ExitAccess, Exit, ExitMask, ExitReason};
use rsemu_core::space::{
    AccessCache, AccessPurpose, AddressSpace, BusLockGuard, MemAttrs, MonitorSlot,
};
use rsemu_core::sync::{AtomicU64, Ordering};
use rsemu_core::value::{Endian, Width};

use super::cp::{
    AccessKind, Coprocessor, CpEffect, CpFault, CpOp, CpTransfer, Fault, Mmu, Pa, PhysMem, Regime,
    Tlb, Va,
};
use super::isa::{
    Cond, Decoded, DpOp, ExSize, ExtraOp, Half, HalfMulOp, Index, Insn, Offset, Operand, SatOp,
    Shift, ShiftType,
};
use super::monitor::{GlobalMonitor, LocalMonitor};
use super::thumb::{AluOp, HiOp, ImmOp, MemRegOp, MemSize, SmallOperand, Thumb};
use super::{Config, Mode, Regs, fault_detail, psr};
use crate::observe32::Observing;
use crate::t32::ItState;

#[cfg(feature = "cpu-arm-aprofile-lift")]
#[path = "engine.rs"]
pub(super) mod engine;
#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[cfg_attr(not(feature = "cpu-arm-aprofile-neon"), allow(dead_code))]
mod fpops;
#[cfg(feature = "cpu-arm-aprofile-neon")]
pub(super) mod neon;
/// The VFP executor: a child module, so it can reach this one's load/store
/// path rather than growing a second one.
#[cfg(feature = "cpu-arm-aprofile-vfp")]
mod vfp;
mod watch;
// The ARMv6-and-later instructions, split out for length. A child module so
// it can reach `Exec`'s private fields.
#[path = "exec_v6.rs"]
mod v6;

/// The seven ARM exceptions, in the order their vectors appear.
///
/// Ordered by *priority*, highest first, because that is the one property the
/// core has to get right and the vector offsets fall out of the same list
/// (ARM ARM A2.6, tables "Exception priorities" and "Exception vectors").
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Exception {
    /// Priority 1. Enters Supervisor mode with both interrupts masked.
    Reset,
    /// Priority 2. `R14_abt` is the aborting instruction's address plus eight.
    DataAbort,
    /// Priority 3. Enters FIQ mode and masks FIQ as well as IRQ.
    Fiq,
    /// Priority 4.
    Irq,
    /// Priority 5. `R14_abt` is the aborting instruction's address plus four.
    PrefetchAbort,
    /// Priority 6, and mutually exclusive with [`Exception::Swi`] — an
    /// instruction cannot be both.
    Undefined,
    /// Priority 6.
    Swi,
}

impl Exception {
    /// The vector's offset from the vector base.
    #[must_use]
    pub const fn vector(self) -> u32 {
        match self {
            Exception::Reset => 0x00,
            Exception::Undefined => 0x04,
            Exception::Swi => 0x08,
            Exception::PrefetchAbort => 0x0c,
            Exception::DataAbort => 0x10,
            Exception::Irq => 0x18,
            Exception::Fiq => 0x1c,
        }
    }

    /// The mode the core enters.
    #[must_use]
    pub const fn mode(self) -> Mode {
        match self {
            Exception::Reset | Exception::Swi => Mode::SUPERVISOR,
            Exception::Undefined => Mode::UNDEFINED,
            Exception::PrefetchAbort | Exception::DataAbort => Mode::ABORT,
            Exception::Irq => Mode::IRQ,
            Exception::Fiq => Mode::FIQ,
        }
    }

    /// Whether entry masks FIQ as well as IRQ.
    ///
    /// Only reset and FIQ itself do. An IRQ handler that has not saved state
    /// yet must still be interruptible by an FIQ — that is the whole point of
    /// having two interrupt inputs (ARM ARM A2.6.8).
    #[must_use]
    pub const fn masks_fiq(self) -> bool {
        matches!(self, Exception::Reset | Exception::Fiq)
    }

    /// Whether entry on ARMv6 and later masks asynchronous aborts too.
    ///
    /// Every exception that could itself be interrupted by an imprecise
    /// abort before its handler has saved state does: Reset, both aborts,
    /// IRQ and FIQ. Undefined Instruction and SVC leave `CPSR.A` alone
    /// (DDI 0406C B1.8.3–B1.8.8, each exception's `CPSR.A` assignment).
    #[must_use]
    pub const fn masks_async_abort(self) -> bool {
        !matches!(self, Exception::Undefined | Exception::Swi)
    }

    /// A short name, for tracing.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Exception::Reset => "reset",
            Exception::DataAbort => "data abort",
            Exception::Fiq => "fiq",
            Exception::Irq => "irq",
            Exception::PrefetchAbort => "prefetch abort",
            Exception::Undefined => "undefined instruction",
            Exception::Swi => "swi",
        }
    }
}

/// An access that failed, on its way back up to [`Exec::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Abort {
    kind: AccessKind,
    va: u32,
    fault: Fault,
}

/// `Ok` or "an access aborted; abandon this instruction".
type Ex<T = ()> = ::core::result::Result<T, Abort>;

/// A load-exclusive's access, as its store-exclusive needs it: where, how
/// wide, and the register values it returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExclusiveRead {
    /// The physical address read.
    pub pa: u32,
    /// The access size.
    pub size: ExSize,
    /// The first (or only) register's value.
    pub low: u32,
    /// The second register's value, for `LDREXD`; zero otherwise.
    pub high: u32,
}

/// The architectural state one core owns.
///
/// Separate from [`Arm`](super::Arm) because the interrupt *lines* live
/// outside the lock: a device asserting IRQ from inside an MMIO write the CPU
/// itself issued would otherwise re-enter the CPU's own critical section and
/// deadlock (the re-entrancy contract, `ROADMAP.md` §4.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct State {
    /// The register file, including the banked registers and the SPSRs.
    pub regs: Regs,
    /// Bus cycles executed since power-on.
    pub cycles: u64,
    pub timer: Option<super::timer::Timer>,
    /// Waiting for an interrupt, as `MCR p15, 0, Rd, c7, c0, 4` asks.
    pub halted: bool,
    /// A reset was requested and its sequence has not run yet.
    pub reset_pending: bool,
    /// How many accesses the address space refused.
    pub faults: u64,
    /// Address of the most recent refused access.
    pub last_fault: u32,
    /// The comment field of the last `SWI` executed.
    pub last_swi: u32,
    /// The comment field of the last `BKPT` executed.
    pub last_bkpt: u16,
    /// Cycles owed to the next scheduler budget.
    ///
    /// An ARM cannot be stopped mid-instruction, so a budget that runs out
    /// part-way through one is overshot. The scheduler refuses a `Consumed`
    /// larger than the budget it handed out — rightly, since that would put
    /// the domain ahead of the timeline — so the overshoot is carried here and
    /// charged against the next budget instead. Architectural state, because a
    /// restored machine that forgot its debt runs one instruction free.
    pub debt: u64,
    /// The VFP register file and its control registers. Present in every
    /// instance of a build with the feature; only a part whose
    /// `arch.ext.vfp` is set can reach it.
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    pub vfp: super::vfp::VfpRegs,
    /// The local exclusive monitor (ARMv6; see [`super::monitor`]).
    pub monitor: LocalMonitor,
    /// What the last load-exclusive read, for its store-exclusive to compare
    /// memory against (`Exec::commit_exclusive`).
    ///
    /// Derived state. A restored core has `None` here and needs a fresh
    /// load-exclusive before a store-exclusive can succeed.
    pub exclusive_read: Option<ExclusiveRead>,
    /// The event register `SEV` sets and `WFE` consumes (ARMv6K; DDI 0406C
    /// B1.8, "Wait For Event and Send Event").
    pub event: bool,
    /// The halt in progress is a `WFE`, which an event also ends, rather
    /// than a `WFI`, which only an interrupt does.
    pub waiting_for_event: bool,
    /// The MMU was switched on by an instruction since the last branch, and
    /// the instructions after it are still fetched untranslated — see
    /// [`Exec::step`].
    pub flat_fetch: bool,
}

impl State {
    /// Abandon a pair without committing a store. The address space checks
    /// every write while a reservation is live, even after CLREX.
    pub(super) fn clear_exclusive(&mut self, slot: Option<&MonitorSlot>) {
        if self.monitor.tag().is_some()
            && let Some(slot) = slot
        {
            slot.clear();
        }
        self.monitor.clear();
        self.exclusive_read = None;
    }

    /// Power-on state, before the reset sequence has run.
    pub(super) const fn new() -> State {
        State {
            regs: Regs::new(),
            cycles: 0,
            timer: None,
            halted: false,
            reset_pending: true,
            faults: 0,
            last_fault: 0,
            last_swi: 0,
            last_bkpt: 0,
            debt: 0,
            #[cfg(feature = "cpu-arm-aprofile-vfp")]
            vfp: super::vfp::VfpRegs::new(),
            monitor: LocalMonitor::OPEN,
            exclusive_read: None,
            event: false,
            waiting_for_event: false,
            flat_fetch: false,
        }
    }
}

/// A decoder's answers, remembered by the instruction's own bits.
///
/// Decoding is a pure function of the encoding and of the part's
/// [`Arch`](super::arch::Arch), and a core's `Arch` is fixed when it is built
/// — so an answer, once computed, is right for as long as the core exists.
/// That is the whole of the invalidation story, and it is why this is keyed on
/// the **encoding** and not on the address it was fetched from: the fetch
/// still happens, every time, on the bus, and what comes back is looked up
/// here. Self-modifying code, a remap, a context switch, another core's store,
/// a restored snapshot — each changes which bits a fetch returns and none
/// changes what those bits mean. A cache keyed on the PC would have to hear
/// about every one of them.
///
/// Direct-mapped and lossy: a second encoding that lands on an occupied slot
/// replaces it. A wrong answer is impossible because the slot stores the whole
/// key and a lookup compares all of it.
#[derive(Debug)]
pub(super) struct Memo<T> {
    /// Empty until the first lookup, so a core that never runs an instruction
    /// set pays nothing for its table.
    slots: Vec<(u64, T)>,
}

impl<T> Default for Memo<T> {
    fn default() -> Memo<T> {
        Memo { slots: Vec::new() }
    }
}

impl<T: Copy> Memo<T> {
    /// `log2` of the slot count: 4096, a few times the distinct encodings in
    /// the hot paths of a kernel, in a table that still fits in a host's L2.
    const BITS: u32 = 12;
    /// No encoding equals this: a key is at most 32 bits wide.
    const EMPTY: u64 = u64::MAX;

    /// The slot `key` lands in. A multiplicative hash, because the bits that
    /// tell one ARM instruction from its neighbour are spread over the whole
    /// word — the condition at the top, the registers in the middle, an
    /// immediate at the bottom — and no contiguous field of it would do.
    #[inline]
    fn index(key: u32) -> usize {
        (key.wrapping_mul(0x9e37_79b9) >> (32 - Self::BITS)) as usize
    }

    /// What `decode` answers for `key`, computed at most once while the slot
    /// survives.
    #[inline]
    pub(super) fn get(&mut self, key: u32, decode: impl FnOnce() -> T) -> T {
        let index = Self::index(key);
        if let Some(slot) = self.slots.get(index)
            && slot.0 == u64::from(key)
        {
            return slot.1;
        }
        self.fill(index, key, decode())
    }

    /// The miss, out of line: it allocates on first use and is never the
    /// common case.
    #[inline(never)]
    fn fill(&mut self, index: usize, key: u32, value: T) -> T {
        if self.slots.is_empty() {
            self.slots.resize(1 << Self::BITS, (Self::EMPTY, value));
        }
        if let Some(slot) = self.slots.get_mut(index) {
            *slot = (u64::from(key), value);
        }
        value
    }
}

/// What the core remembers between instructions that is not architectural.
///
/// Derived state (`CLAUDE.md`, *Devices*): never serialized, never compared,
/// and safe to throw away at any moment.
///
/// # The address space
///
/// `mem` and `fetch` are each an [`AccessCache`], the core's own way to the
/// space's plain stores: a read through one is [`AddressSpace::read`]
/// exactly and a store to plain RAM is [`AddressSpace::write`] exactly — the
/// same value, the same bytes, the same dirty page, the same two calls to
/// the space's exclusive monitor, the same error — without the topology
/// guard, and an access to anything else *is* that call. Each checks the
/// topology generation and which space it is looking at on every access, and
/// remembers *where* a region's bytes live, never the bytes, so neither a
/// remap nor a store can leave it stale.
///
/// `mem` serves the loads and the stores and `fetch` the fetches, which the
/// one cache would do — it keeps the span each kind of access hit last
/// apart. Two because of what a cache remembers about the addresses it does
/// *not* serve: one stretch of the map that is not plain memory, and only
/// one, so code fetched through a device model and a peripheral polled from
/// it would each forget the other's stretch on every instruction.
///
/// All three kinds of access were on page-keyed `ReadCache`s until the
/// `AccessCache` learned to remember the span an access hit last. Before
/// that a hit in it was a bucket lookup, and every workload measured about
/// forty host instructions an access slower through it; with the memo a
/// read is one compare and a read of the store, written into the caller,
/// where the page cache was a set lookup, two compares and a call
/// (`benches/arm32_dispatch.rs`: 118 host instructions a load to 98, and
/// four to eleven fewer an instruction for the fetch).
///
/// # The decoders
///
/// One [`Memo`] for each of the two 32-bit instruction sets, with nothing to
/// invalidate. 16-bit Thumb has none because it does not pay — see
/// `Exec::step_thumb`.
#[derive(Debug, Default)]
pub(super) struct Derived {
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    pub(super) jit: Option<alloc::boxed::Box<engine::Runtime>>,
    /// The space's plain memory, for instruction fetches.
    fetch: AccessCache,
    /// The space's plain memory, for loads and stores.
    mem: AccessCache,
    /// A32 words.
    arm: Memo<Decoded>,
    /// 32-bit Thumb-2 instructions, keyed `hw1:hw2`.
    thumb2: Memo<Decoded>,
    /// The TLB entries the instruction under way has replaced by walking,
    /// kept only while a watch is attached: an instruction that is refused
    /// an access takes its walks back (`watch`, "Stopping before"). Empty
    /// between instructions.
    walked: Vec<super::cp::Replaced>,
}

impl Derived {
    /// Forget everything resolved against the address space, because the core
    /// is being given another: a generation is a counter each space keeps for
    /// itself, so the new one may stand at the number the old one did.
    ///
    /// The decoders' answers are not about the space and are kept.
    pub(super) fn clear(&mut self) {
        self.fetch.clear();
        self.mem.clear();
    }
}

/// Physical memory, as the MMU's table walk sees it.
///
/// Built fresh for each walk rather than kept on [`Exec`], because it counts
/// the descriptor reads: the walk happens behind a `&dyn Mmu` and cannot charge
/// the core's cycle budget itself, so it counts and the core charges when it
/// gets the answer back. A `Cell` rather than an atomic because this never
/// leaves the stack frame that made it.
struct Walker<'a> {
    space: &'a AddressSpace,
    attrs: MemAttrs,
    endian: Endian,
    reads: Cell<u32>,
}

impl PhysMem for Walker<'_> {
    fn read_u32(&self, at: Pa) -> Option<u32> {
        self.reads.set(self.reads.get() + 1);
        let value = self
            .space
            .read(u64::from(at.0), Width::U32, self.attrs)
            .ok()? as u32;
        // A table walk reads memory the same way the core does, so a
        // big-endian core walks big-endian tables. The comparison against the
        // region's own endianness is `to_cpu_order`'s, kept in step with it.
        Some(
            if self.endian == Endian::Little || self.space.endian_at(u64::from(at.0)) == self.endian
            {
                value
            } else {
                value.swap_bytes()
            },
        )
    }
}

/// Resolve one address the way a debugger asks it: no TLB, no fault latch, no
/// cycles, and every descriptor read carrying [`MemAttrs::DEBUG`].
///
/// A free function rather than a method on [`Exec`] because there is no step in
/// progress: a monitor listing or a `m` packet arrives between instructions, and
/// building an `Exec` for it would sample a [`Regime`] and sync a TLB that the
/// debugger has no business touching. This is the *only* route to
/// [`Mmu::translate_debug`] in the core, which is what keeps the debug walk from
/// being reachable with the guest's own attributes by accident.
///
/// `None` means the tables map nothing there — including the case where the
/// table itself could not be read.
pub(super) fn debug_translate(
    space: &AddressSpace,
    mmu: &dyn Mmu,
    cfg: &Config,
    va: u32,
) -> Option<u32> {
    if !mmu.regime().translating {
        return Some(va);
    }
    let walker = Walker {
        space,
        attrs: MemAttrs::DEBUG.with_requester(cfg.requester),
        endian: cfg.endian,
        reads: Cell::new(0),
    };
    mmu.translate_debug(&walker, Va(va)).ok().map(|pa| pa.0)
}

/// The interpreter, borrowing everything it needs from a locked session.
///
/// Built once per budget rather than once per instruction: nothing it borrows
/// can change while the session lock is held, and assembling it again for
/// every instruction was a dozen stores that said the same thing each time.
/// What *is* per instruction — the [`Regime`], the TLB's view of the two
/// generation counters, the cycle count — is set at the top of
/// [`step`](Exec::step).
pub(super) struct Exec<'a> {
    state: &'a mut State,
    space: &'a AddressSpace,
    mmu: &'a dyn Mmu,
    tlb: &'a mut Tlb,
    derived: &'a mut Derived,
    coprocessors: &'a [Option<Arc<dyn Coprocessor>>; 16],
    cfg: &'a Config,
    /// The shared exclusive monitor, when a machine with several cores has
    /// attached one. `None` is one core and the local monitor alone.
    global: Option<&'a dyn GlobalMonitor>,
    /// This core's slot in the space's own exclusive monitor
    /// (`core::space::ExclusiveMonitor`), which every store to the space —
    /// any core's, any DMA engine's — breaks. `None` only past that
    /// monitor's slot ceiling.
    slot: Option<&'a MonitorSlot>,
    /// The MMU's control bits, as of the top of this instruction.
    regime: Regime,
    /// [`Mmu::regime_stamp`], borrowed once for as long as the MMU is: the
    /// counter that says when `regime` has to be asked for again.
    stamp: Option<&'a AtomicU64>,
    /// The stamp's value just before `regime` was last sampled, or `None`
    /// until it has been.
    sampled: Option<u64>,
    attrs: MemAttrs,
    /// Address of the instruction being executed.
    insn_addr: u32,
    /// Set when the instruction wrote `R15`, so the fall-through advance is
    /// skipped.
    branched: bool,
    /// Set when the instruction has already settled `ITSTATE` — an `IT`, an
    /// exception entry, an exception return — so the end-of-instruction
    /// `ITAdvance` must not run.
    it_done: bool,
    /// Cycles this step has charged.
    used: u64,
    /// The core's `exc` trace counters: wiring lent from `Lines`, not state.
    lines: &'a super::Lines,
    /// Which traps leave the core instead of vectoring into the guest
    /// (`core::exec`). Configuration, read once per budget.
    exits: ExitMask,
    /// Set instead of taking an exception, when the trap is named in
    /// `exits`; taken by the caller after the step.
    exit: Option<Exit>,
    /// The encoded length of the instruction being executed, once it is
    /// known: zero until the fetch succeeds, then 4 in ARM state and 2 or 4
    /// in Thumb. What an [`Exit`] reports as its `len`.
    insn_len: u8,
    /// The access watch a consumer attached (`core::exec::observe`), lent
    /// for as long as the session is (`watch`). `None` on a core nobody
    /// attached anything to, which is the one test an access makes.
    observe: Option<&'a mut Observing>,
    /// The system counter the embedder attached
    /// ([`Arm::attach_counter`](super::Arm::attach_counter)), lent for the
    /// borrow. `None` on a core that counts for itself.
    counter: super::timer::Counter<'a>,
}

impl<'a> Exec<'a> {
    /// Read the generic timer's count from `source`, when there is one.
    #[inline]
    pub(super) fn with_counter(mut self, source: super::timer::Counter<'a>) -> Exec<'a> {
        self.counter = source;
        self
    }

    /// The attached counter, with the session's lifetime rather than this
    /// borrow's.
    #[inline]
    pub(super) fn counter(&self) -> super::timer::Counter<'a> {
        self.counter
    }

    /// Borrow a core for as long as its session stays locked.
    ///
    /// One borrow per piece of the session and the wiring it needs, from a
    /// single call site in `Arm::runner`; bundling them into a struct would
    /// be a second name for that call site's destructuring, not a
    /// simplification.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        state: &'a mut State,
        space: &'a AddressSpace,
        mmu: &'a dyn Mmu,
        tlb: &'a mut Tlb,
        derived: &'a mut Derived,
        coprocessors: &'a [Option<Arc<dyn Coprocessor>>; 16],
        cfg: &'a Config,
        global: Option<&'a dyn GlobalMonitor>,
        slot: Option<&'a MonitorSlot>,
        lines: &'a super::Lines,
        exits: ExitMask,
    ) -> Exec<'a> {
        let attrs = MemAttrs::DEFAULT.with_requester(cfg.requester);
        Exec {
            state,
            space,
            mmu,
            tlb,
            derived,
            coprocessors,
            cfg,
            global,
            slot,
            // Overwritten before anything reads it: see `step`.
            regime: Regime::FLAT,
            stamp: mmu.regime_stamp(),
            sampled: None,
            attrs,
            insn_addr: 0,
            branched: false,
            it_done: false,
            used: 0,
            lines,
            exits,
            exit: None,
            insn_len: 0,
            observe: None,
            counter: None,
        }
    }

    /// Take the exit the last step produced, if it produced one.
    pub(super) fn take_exit(&mut self) -> Option<Exit> {
        self.exit.take()
    }

    /// Take the space's bus lock for the rest of an exclusive.
    ///
    /// The guard borrows the *space* for `'a`, not `self`, so the
    /// instruction can go on borrowing `self` mutably underneath it.
    pub(super) fn lock_bus(&self) -> BusLockGuard<'a> {
        let space: &'a AddressSpace = self.space;
        space.bus_lock().acquire()
    }

    /// Run one reset sequence, one exception entry, or one instruction.
    ///
    /// Returns the cycles charged. The interrupt inputs are sampled once, at
    /// the top: ARM samples them at instruction boundaries, and an instruction
    /// is never interrupted part-way (ARM ARM A2.6.8).
    pub(super) fn step(&mut self, irq: bool, fiq: bool) -> u64 {
        // This is where the MMU is asked what it is doing — once, for the
        // whole instruction. See [`Regime`] for why that is both cheaper and
        // closer to the architecture than asking per access. Settled again
        // for every instruction: a `TTBR` write or a `TLBIALL` on another
        // core moves this core's generation from outside, and so does
        // anything that touches CP15 between two steps.
        self.sample_regime();
        self.tlb
            .sync(self.regime.generation, self.space.generation());
        self.insn_addr = 0;
        self.branched = false;
        self.it_done = false;
        self.used = 0;
        self.insn_len = 0;

        if self.state.reset_pending {
            self.state.reset_pending = false;
            if let Some(timer) = &mut self.state.timer {
                timer.reset();
            }
            self.state.halted = false;
            // Reset disables the FPU (`FPEXC.EN` is 0 out of any reset).
            #[cfg(feature = "cpu-arm-aprofile-vfp")]
            self.state.vfp.reset_control();
            self.state.waiting_for_event = false;
            self.state.flat_fetch = false;
            self.take_exception(Exception::Reset, 0);
            return self.used;
        }

        // An interrupt wakes a halted core whether or not it is masked — the
        // wake-up and the exception are separate things, and `WFI` returns on
        // the line, not on the handler (ARM926EJ-S TRM, "Wait for interrupt").
        //
        // A `WFE` also ends on an event, and consumes it (DDI 0406C B1.8).
        // It ends on an interrupt whether or not that is masked, too: the
        // architecture lets a `WFE` complete spuriously, and a masked
        // interrupt is the event a single core would otherwise never see.
        if self.state.halted {
            let event = self.state.waiting_for_event && self.state.event;
            if !(irq || fiq || event) {
                self.cycle(1);
                return self.used;
            }
            self.state.halted = false;
            if self.state.waiting_for_event {
                self.state.waiting_for_event = false;
                if event {
                    self.state.event = false;
                }
            }
        }

        if fiq && !self.flag(psr::F) {
            let lr = self.state.regs.r[15].wrapping_add(4);
            self.take_exception(Exception::Fiq, lr);
            return self.used;
        }
        if irq && !self.flag(psr::I) {
            let lr = self.state.regs.r[15].wrapping_add(4);
            self.take_exception(Exception::Irq, lr);
            return self.used;
        }

        // The instructions that follow the one switching the MMU on were
        // already in the pipeline, fetched before translation began: they
        // run from the addresses they were fetched at, and the next branch
        // is the first fetch the MMU translates. The architecture leaves
        // which translation those fetches use implementation defined (ARM DDI
        // 0406C, the VMSA's rules for enabling the MMU — software is told to
        // keep an identity mapping), and this is the behaviour a kernel whose
        // identity map is wrong still boots on: the navi's XIP kernel maps
        // its secondary entry's window a mebibyte off, and a Cortex-A9 runs
        // straight through to the branch into virtual addresses.
        let was_translating = self.regime.translating;
        if self.flag(psr::T) {
            self.step_thumb();
        } else {
            self.step_arm();
        }
        if self.branched {
            self.state.flat_fetch = false;
        }
        // Whether that instruction switched translation on. It can only have
        // done so by changing the regime, and where the MMU keeps a stamp a
        // regime that changed moved it — so a stamp standing where the top
        // of this step found it answers "no" without asking.
        if !was_translating && self.regime_may_have_moved() && self.mmu.translating() {
            self.state.flat_fetch = true;
        }
        self.used
    }

    /// Make `self.regime` the MMU's current one.
    ///
    /// With no stamp that is a call to [`Mmu::regime`]. With one, it is that
    /// call only when the stamp is not where it stood before the last sample
    /// — and the stamp is read *before* the regime, so a change that lands
    /// between the two is sampled now and sampled again next time, never
    /// missed (see [`Mmu::regime_stamp`] for the writer's half of that).
    ///
    /// What a matching stamp proves is that the remembered regime is the one
    /// `regime` would return, which is the whole of why skipping the call
    /// changes nothing; under test every skipped call is made anyway and
    /// compared.
    #[inline]
    fn sample_regime(&mut self) {
        let Some(stamp) = self.stamp else {
            self.regime = self.mmu.regime();
            return;
        };
        let now = stamp.load(Ordering::Acquire);
        if self.sampled != Some(now) {
            self.regime = self.mmu.regime();
            self.sampled = Some(now);
        } else {
            #[cfg(test)]
            self.check_regime(stamp, now);
        }
    }

    /// The call [`sample_regime`](Exec::sample_regime) skipped, made anyway:
    /// a regime that differs from the remembered one under a stamp that has
    /// not moved is a broken [`Mmu::regime_stamp`] promise.
    ///
    /// A writer on another thread stores its change and *then* moves the
    /// stamp, so a difference seen in between is not a broken promise yet;
    /// it is given time to become a moved stamp before it is called one.
    #[cfg(test)]
    fn check_regime(&self, stamp: &AtomicU64, seen: u64) {
        let live = self.mmu.regime();
        if live == self.regime {
            return;
        }
        for _ in 0..1_000_000 {
            if stamp.load(Ordering::Acquire) != seen {
                return;
            }
            ::core::hint::spin_loop();
        }
        panic!(
            "the regime changed and its stamp did not move: {:?} -> {live:?}",
            self.regime
        );
    }

    /// Whether the regime could differ from the one this step sampled.
    #[inline]
    fn regime_may_have_moved(&self) -> bool {
        match (self.stamp, self.sampled) {
            (Some(stamp), Some(seen)) => stamp.load(Ordering::Acquire) != seen,
            _ => true,
        }
    }

    /// The architectural state, for the run loop's own bookkeeping between
    /// instructions.
    #[inline]
    pub(super) fn state(&mut self) -> &mut State {
        self.state
    }

    /// The state and the software TLB together, which is what the run loop
    /// needs to fold a reset in.
    #[inline]
    pub(super) fn parts(&mut self) -> (&mut State, &mut Tlb) {
        (self.state, self.tlb)
    }

    // -----------------------------------------------------------------
    // Cycles
    // -----------------------------------------------------------------

    /// Charge `n` cycles.
    fn cycle(&mut self, n: u64) {
        self.used += n;
        self.state.cycles = self.state.cycles.wrapping_add(n);
    }

    // -----------------------------------------------------------------
    // Flags and registers
    // -----------------------------------------------------------------

    fn flag(&self, mask: u32) -> bool {
        self.state.regs.cpsr & mask != 0
    }

    fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.state.regs.cpsr |= mask;
        } else {
            self.state.regs.cpsr &= !mask;
        }
    }

    /// Set `N` and `Z` from a 32-bit result.
    fn set_nz(&mut self, value: u32) {
        self.set_flag(psr::N, value & 0x8000_0000 != 0);
        self.set_flag(psr::Z, value == 0);
    }

    #[inline]
    fn reg(&self, index: u8) -> u32 {
        self.state.regs.r[(index & 0xf) as usize]
    }

    /// Read a register, adding `extra` if it is `R15`.
    ///
    /// `extra` is four exactly when a register-controlled shift is in play.
    #[inline]
    fn reg_plus(&self, index: u8, extra: u32) -> u32 {
        let v = self.reg(index);
        if index & 0xf == 15 {
            v.wrapping_add(extra)
        } else {
            v
        }
    }

    /// The base of an address, or the first operand of `ADR`: a register, or
    /// — for the PC in Thumb state — `Align(PC, 4)`.
    ///
    /// Every T32 instruction that addresses relative to the PC does so from
    /// the word-aligned value (the literal `LDR`s, `LDRD`, `LDC`, `PLD`, and
    /// `ADR`; DDI 0406C A8.8's pages for each), because a Thumb instruction
    /// may sit at an odd halfword. ARM state keeps reading `R15` exactly as
    /// it always did.
    #[inline]
    fn base_reg(&self, index: u8) -> u32 {
        let v = self.reg(index);
        if index & 0xf == 15 && self.flag(psr::T) {
            v & !3
        } else {
            v
        }
    }

    /// Write a register, treating `R15` as a branch.
    ///
    /// Writing `R15` from an instruction that is not a branch is
    /// UNPREDICTABLE, so the question is which legal answer to give. Measured
    /// against the corpus, an ARM7TDMI flushes the prefetch queue for every
    /// such write — `MUL`, `SWP`, a base writeback — with exactly one
    /// exception, [`Exec::write_pc_without_flush`], which `MRS` uses.
    #[inline]
    fn set_reg(&mut self, index: u8, value: u32) {
        if index & 0xf == 15 {
            self.branch_to(value);
            return;
        }
        self.state.regs.r[(index & 0xf) as usize] = value;
    }

    /// The one write to `R15` that does *not* flush the prefetch queue.
    ///
    /// `MRS Rd, <psr>` with `Rd == R15` is UNPREDICTABLE, and an ARM7TDMI
    /// answers it differently from every other write to `R15`: the value lands
    /// in the *pipelined* `R15`, nothing is flushed, and the ordinary
    /// end-of-instruction advance still happens, so execution continues at
    /// `value + 4` in pipelined terms. Measured; there is no rule in the
    /// manual to derive it from.
    fn write_pc_without_flush(&mut self, value: u32) {
        let ahead = if self.flag(psr::T) { 4 } else { 8 };
        self.state.regs.r[15] = value.wrapping_add(4).wrapping_sub(ahead);
        self.branched = true;
    }

    /// The value a store of `R15` writes.
    ///
    /// Implementation-defined: the architecture permits the instruction's
    /// address plus eight or plus twelve, and parts differ. ARM926EJ-S stores
    /// plus eight, ARM7TDMI plus twelve, so it is a construction property
    /// rather than a constant (ARM ARM A4.1.99's note).
    fn store_value(&self, index: u8) -> u32 {
        if index & 0xf == 15 {
            // The offset is "pipeline depth in instructions × instruction
            // width", so it halves in Thumb: an ARM7TDMI stores `PC + 12` in
            // ARM state and `PC + 6` in Thumb, an ARM926EJ-S `PC + 8` and
            // `PC + 4`. Measured against the corpus's empty-register-list
            // vectors, which are the only ones that store `R15` in Thumb.
            let offset = u32::from(self.cfg.store_pc_offset);
            let offset = if self.flag(psr::T) {
                offset / 2
            } else {
                offset
            };
            self.insn_addr.wrapping_add(offset)
        } else {
            self.reg(index)
        }
    }

    /// Write `R15` as a plain branch within the current instruction set.
    ///
    /// ARMv5 data-processing writes to `R15` do *not* interwork: the low bits
    /// are ignored and the core stays in whichever state it was in.
    fn branch_to(&mut self, target: u32) {
        // The manual's pseudocode writes the value to `R15` *unmasked* for an
        // ARM data-processing branch (ARM ARM A4.1.35's `Rd = shifter_operand`
        // with `Rd == R15`) and masks only bit 0 in Thumb (A7.1.6). The low
        // address bits are dropped by the fetch, not by the register — an
        // ARMv4T part observably keeps bit 1 in `R15` here — so masking them
        // away at the write is wrong, however tidy it looks.
        self.state.regs.r[15] = if self.flag(psr::T) {
            target & !1
        } else {
            target
        };
        self.branched = true;
        self.cycle(2);
    }

    /// Write `R15` as an interworking branch: bit 0 selects Thumb.
    ///
    /// `BX`, `BLX`, and — new in ARMv5 — every `LDR` and `LDM` that loads
    /// `R15` (ARM ARM A4.1.23, A4.1.20).
    fn branch_exchange(&mut self, target: u32) {
        let thumb = target & 1 != 0;
        self.set_flag(psr::T, thumb);
        // `PC = Rm AND 0xFFFFFFFE` in both states — the pseudocode masks bit 0
        // and nothing else. Branching to a non-word-aligned ARM address is
        // UNPREDICTABLE, but the value that lands in `R15` is still the one
        // the manual writes there.
        self.state.regs.r[15] = target & !1;
        self.branched = true;
        self.cycle(2);
    }

    /// Restore `CPSR` from `SPSR` and branch — how every exception returns.
    ///
    /// `SUBS pc, lr, #4`, `MOVS pc, lr` and `LDM ... {pc}^` all land here. In
    /// a mode with no `SPSR` the architecture calls it UNPREDICTABLE; taking
    /// the branch and leaving `CPSR` alone is the least surprising reading and
    /// is what the ARM7TDMI does.
    fn return_from_exception(&mut self, target: u32) {
        if let Some(spsr) = self.state.regs.spsr() {
            // The whole `SPSR` comes back, including the ARMv6 fields — `GE`,
            // `E`, `A`, `J` and the IT state — which is what
            // `CPSRWriteByInstr(…, TRUE)` asks for (DDI 0406C B1.3).
            self.state.regs.write_cpsr(spsr);
        }
        // The IT state just came back from the SPSR; advancing it now would
        // skip an instruction of the block the exception interrupted.
        self.it_done = true;
        if self.cfg.arch.ext.v6 {
            self.exception_returned();
        }
        self.state.regs.r[15] = if self.flag(psr::T) {
            target & !1
        } else {
            target
        };
        self.branched = true;
        self.cycle(2);
    }

    // -----------------------------------------------------------------
    // ITSTATE
    // -----------------------------------------------------------------

    /// `ITSTATE`, gathered from the two places `CPSR` keeps it: `IT[7:2]`
    /// in bits 15..10 and `IT[1:0]` in bits 26..25 (DDI 0406C A2.5.2).
    ///
    /// Always empty on a part without Thumb-2, whatever those bits hold: an
    /// ARMv5 `MSR` may write them as ordinary reserved bits, and on that
    /// part they mean nothing.
    fn itstate(&self) -> ItState {
        if !self.cfg.arch.ext.thumb2 {
            return ItState::NONE;
        }
        let c = self.state.regs.cpsr;
        ItState((((c >> 10) & 0x3f) << 2 | ((c >> 25) & 0b11)) as u8)
    }

    /// Write `ITSTATE` back into `CPSR`.
    fn set_itstate(&mut self, it: ItState) {
        let it = u32::from(it.0);
        self.state.regs.cpsr =
            (self.state.regs.cpsr & !psr::IT) | ((it >> 2) << 10) | ((it & 0b11) << 25);
    }

    /// `ConditionPassed()` for a condition taken from `ITSTATE`, where
    /// `0b1111` is "always" rather than "never" (DDI 0406C A8.3.1: a
    /// `cond<3:1>` of `111` always passes).
    fn it_condition_passes(&self, cond: u8) -> bool {
        cond & 0b1110 == 0b1110 || Cond(cond).passes(self.state.regs.cpsr)
    }

    // -----------------------------------------------------------------
    // Exceptions
    // -----------------------------------------------------------------

    /// Where the vector table sits.
    ///
    /// The MMU is the single authority: with no system coprocessor it is a
    /// [`FlatMmu`](super::cp::FlatMmu) carrying the board's `VINITHI` strap,
    /// and with one it is CP15's `V` bit, which that strap set the reset value
    /// of. Guest code that clears the bit moves the vectors back down, which
    /// hardware permits and an ORed-in strap would not (ARM ARM A2.6.11).
    ///
    /// Low vectors are at `Regime::vector_base`: zero on everything before
    /// the Security Extensions, `VBAR` on a part that has them (DDI 0406C
    /// B1.8.1).
    fn vector_base(&self) -> u32 {
        if self.regime.high_vectors {
            0xffff_0000
        } else {
            self.regime.vector_base
        }
    }

    /// Enter an exception: bank `CPSR`, set `R14`, mask, and vector.
    fn take_exception(&mut self, kind: Exception, return_address: u32) {
        // Every exception the guest takes enters here — the interrupts at the
        // top of `step`, `take_abort`'s two, `SVC`, `BKPT` and `UNDEFINED` —
        // and one the exit mask handed to the host instead never gets this
        // far, so this is one count per exception taken
        // (`core::trace::Exceptions`).
        // The code is the vector offset over four; reset is the core coming
        // up rather than an exception the guest took, and is left out.
        if kind != Exception::Reset {
            // An exception the rehearsal of an access group ran into is not
            // taken: the group is about to be run for real (`watch`).
            if self.observe.is_some() && self.observe_rehearsing() {
                return;
            }
            self.lines.exceptions.count(kind.vector() / 4);
        }
        // The SPSR keeps the IT state this instruction ran under, so the
        // handler's return restarts it in the right place of its block.
        self.it_done = true;
        let old_cpsr = self.state.regs.cpsr;
        self.state.regs.set_mode(kind.mode());
        self.state.regs.set_spsr(old_cpsr);
        if kind != Exception::Reset {
            self.state.regs.r[14] = return_address;
        }
        self.state.regs.cpsr |= psr::I;
        if kind.masks_fiq() {
            self.state.regs.cpsr |= psr::F;
        }
        if self.cfg.arch.ext.v6 {
            // DDI 0406C B1.8.3–B1.8.8: the IT state and `J` are cleared, the
            // instruction set is `SCTLR.TE`'s and the data endianness
            // `SCTLR.EE`'s, and all but Undefined and SVC mask asynchronous
            // aborts. The `SPSR` already holds every one of them as they were.
            let mut cpsr = self.state.regs.cpsr & !(psr::IT | psr::J | psr::T | psr::E);
            if kind.masks_async_abort() {
                cpsr |= psr::A;
            }
            if self.regime.thumb_exceptions {
                cpsr |= psr::T;
            }
            if self.regime.big_endian_exceptions {
                cpsr |= psr::E;
            }
            self.state.regs.cpsr = cpsr;
            // See `monitor`: an interrupted exclusive pair retries.
            self.state.clear_exclusive(self.slot);
        } else {
            // Exceptions are always entered in ARM state before ARMv6.
            self.state.regs.cpsr &= !psr::T;
        }
        self.state.regs.r[15] = self.vector_base().wrapping_add(kind.vector());
        self.branched = true;
        // 2S + 1N in ARM's accounting: the refill, plus the cycle the core
        // spends discovering it has to take the exception at all.
        self.cycle(3);
    }

    /// Take the exception an [`Abort`] calls for, and tell CP15 about it.
    ///
    /// Or, when the mask names [`ExitReason::FAULT`], leave the core with
    /// the faulting address instead. CP15's `FSR`/`FAR` are left as they
    /// were then: the guest takes no exception, so it has no handler that
    /// could read them, and the same values travel in the exit's `detail`.
    fn take_abort(&mut self, abort: Abort) {
        // An instruction that aborts did not complete: an observer's stop
        // for what it had already done is dropped (`watch`). And one that
        // was refused an access did not abort at all: what came up as an
        // abort is the refusal, which `Exec::step_observed` unwinds.
        if self.observe.is_some() {
            if self.observe_refused() {
                return;
            }
            self.observe_drop();
        }
        if self.exits.contains(ExitReason::FAULT) {
            // The status register value CP15 would have latched (DDI 0406C
            // B4.1.52 `DFSR`, with `WnR` in bit 11; B4.1.96 `IFSR`, which has
            // no domain field).
            let fsr = abort.fault.to_fsr_v7();
            let (vector, fsr, access) = match abort.kind {
                AccessKind::Fetch => (
                    fault_detail::PREFETCH_ABORT,
                    fsr & !0xf0,
                    ExitAccess::Execute,
                ),
                AccessKind::Read => (fault_detail::DATA_ABORT, fsr, ExitAccess::Read),
                AccessKind::Write => (fault_detail::DATA_ABORT, fsr | (1 << 11), ExitAccess::Write),
            };
            let exit = Exit::new(ExitReason::FAULT, u64::from(self.insn_addr), self.insn_len)
                .with_detail(vector | (u64::from(fsr) << fault_detail::FSR_SHIFT))
                .with_access(u64::from(abort.va), access);
            self.exit_at_instruction(exit);
            return;
        }
        self.mmu.report_abort(Va(abort.va), abort.fault, abort.kind);
        if abort.kind.is_fetch() {
            let lr = self.insn_addr.wrapping_add(4);
            self.take_exception(Exception::PrefetchAbort, lr);
        } else {
            let lr = self.insn_addr.wrapping_add(8);
            self.take_exception(Exception::DataAbort, lr);
        }
    }

    /// Leave the core *at* the current instruction, as a fault or a
    /// breakpoint does (`core::exec`, "Where the program counter is left"):
    /// `R15` back on the instruction, the `IT` state as it ran, nothing
    /// banked, nothing vectored. The caller has checked the mask.
    fn exit_at_instruction(&mut self, exit: Exit) {
        self.state.regs.r[15] = self.insn_addr;
        self.branched = true;
        self.it_done = true;
        self.exit = Some(exit);
    }

    /// `BKPT`, in either instruction set: the Prefetch Abort it takes with
    /// no debug hardware attached (ARM ARM A4.1.10; DDI 0406C A8.8.24), or a
    /// [`ExitReason::BREAKPOINT`] exit when the mask asks for one.
    ///
    /// A mask that names [`ExitReason::FAULT`] and no breakpoint has nobody
    /// to take that abort -- the consumer is the kernel -- so it gets the
    /// abort as an exit: the Prefetch Abort vector, the instruction's own
    /// address, and the `IFSR` a `BKPT` latches, a debug event (DDI 0406C
    /// B4.1.96, `FS` 0b00010).
    fn breakpoint(&mut self, imm: u16) {
        self.state.last_bkpt = imm;
        if self.exits.contains(ExitReason::BREAKPOINT) {
            let exit = Exit::new(
                ExitReason::BREAKPOINT,
                u64::from(self.insn_addr),
                self.insn_len,
            )
            .with_detail(u64::from(imm));
            self.exit_at_instruction(exit);
            return;
        }
        if self.exits.contains(ExitReason::FAULT) {
            let detail = fault_detail::PREFETCH_ABORT
                | (fault_detail::IFSR_DEBUG << fault_detail::FSR_SHIFT);
            let exit = Exit::new(ExitReason::FAULT, u64::from(self.insn_addr), self.insn_len)
                .with_detail(detail)
                .with_access(u64::from(self.insn_addr), ExitAccess::Execute);
            self.exit_at_instruction(exit);
            return;
        }
        let lr = self.insn_addr.wrapping_add(4);
        self.take_exception(Exception::PrefetchAbort, lr);
    }

    /// Whether an `SVC` leaves the core, and if so record it.
    ///
    /// A syscall exit leaves `R15` *past* the instruction (`core::exec`), and
    /// that is what simply finishing the instruction does: nothing branches,
    /// so the step's own fall-through advance moves the PC on by the
    /// instruction's length — four in ARM state, two in Thumb (DDI 0406C
    /// A8.8.228 has only the 16-bit T1 encoding). The immediate rides in the
    /// exit's `detail`; Linux's EABI ignores it and passes the call number in
    /// `R7`, which is the consumer's to read.
    fn svc_exits(&mut self, imm: u32) -> bool {
        if !self.exits.contains(ExitReason::SYSCALL) {
            return false;
        }
        self.exit = Some(
            Exit::new(
                ExitReason::SYSCALL,
                u64::from(self.insn_addr),
                self.insn_len,
            )
            .with_detail(u64::from(imm)),
        );
        true
    }

    // -----------------------------------------------------------------
    // Memory
    // -----------------------------------------------------------------

    /// Whether accesses are privileged right now.
    fn privileged(&self) -> bool {
        self.state.regs.mode().is_privileged()
    }

    /// Virtual to physical, through the TLB.
    ///
    /// Three paths, in the order they cost. With no translation switched on
    /// this is an inlined branch on a bool and nothing else — which is what
    /// keeps a machine whose firmware never enables the MMU exactly as fast as
    /// it was before this existed. With translation on, a TLB hit is a mask, a
    /// compare and an or. Only a miss walks, and only a miss is charged the
    /// descriptor reads the walk made.
    #[inline]
    fn translate(&mut self, va: u32, kind: AccessKind, privileged: bool) -> Ex<u32> {
        if !self.regime.translating {
            return Ok(va);
        }
        if let Some(pa) = self.tlb.lookup(kind, Va(va), privileged) {
            return Ok(pa.0);
        }
        self.translate_walk(va, kind, privileged)
    }

    /// The miss: the half of [`translate`](Exec::translate) that walks, kept
    /// out of line so the two common cases stay small enough to inline.
    #[inline(never)]
    fn translate_walk(&mut self, va: u32, kind: AccessKind, privileged: bool) -> Ex<u32> {
        let va = Va(va);
        // A table walk is the memory system's own access, not the guest's: it
        // is privileged whatever the instruction was, because the MMU makes it
        // rather than the program.
        let walker = Walker {
            space: self.space,
            attrs: self.attrs.with_privileged(true),
            endian: self.cfg.endian,
            reads: Cell::new(0),
        };
        let result = self.mmu.translate(&walker, va, kind, privileged);
        // Charged whether the walk succeeded or not: the reads happened on the
        // bus either way, and a device mapped under a page table sees them.
        self.cycle(u64::from(walker.reads.get()));
        match result {
            Ok(pa) => {
                if self.observe.is_some() {
                    self.derived.walked.push(self.tlb.replaced_by(kind, va));
                }
                self.cache_translation(va, kind, privileged, pa);
                Ok(pa.0)
            }
            Err(fault) => Err(Abort {
                kind,
                va: va.0,
                fault,
            }),
        }
    }

    fn cache_translation(&mut self, va: Va, kind: AccessKind, privileged: bool, pa: Pa) {
        self.tlb.insert(kind, va, privileged, pa);
        // The walk may have completed a page generated code can
        // serve: `cp::Shadow`. Asked here, where a kibibyte becomes
        // resident, and nowhere on the path of a hit.
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        if self.tlb.has_shadow() {
            let ctx = rsemu_jit::Context {
                level: u8::from(privileged),
                translating: true,
            };
            let space = self.space;
            self.tlb
                .shadow_fill(kind, va, pa, ctx, space.generation(), || {
                    engine::serves(space, kind, pa.0)
                });
        }
    }

    /// Reject a misaligned access, when the machine asked us to.
    ///
    /// Off by default because ARMv5's default is off: CP15's `A` bit enables
    /// alignment checking, and with it clear an unaligned word load rotates
    /// instead of faulting (ARM ARM A2.8.2).
    fn check_alignment(&self, va: u32, width: Width, kind: AccessKind) -> Ex {
        if self.regime.alignment_faults && !width.is_aligned(u64::from(va)) {
            return Err(Abort {
                kind,
                va,
                fault: Fault::ALIGNMENT,
            });
        }
        Ok(())
    }

    /// The byte order to present a multi-byte value in.
    ///
    /// The address space carries per-region endianness (`ROADMAP.md` §4.1) and
    /// the CPU carries its own; where they differ, the CPU swaps. In the
    /// ordinary all-little-endian machine this costs one comparison and no
    /// lookup.
    fn to_cpu_order(&self, pa: u32, width: Width, value: u32) -> u32 {
        if self.cfg.endian == Endian::Little
            || self.space.endian_at(u64::from(pa)) == self.cfg.endian
        {
            return value;
        }
        match width {
            Width::U8 => value,
            Width::U16 => u32::from((value as u16).swap_bytes()),
            _ => value.swap_bytes(),
        }
    }

    /// `self.attrs`: what every access of this core's carries before its
    /// privilege and purpose are filled in.
    ///
    /// Built from the constant rather than copied from the field, which
    /// holds exactly this ([`Exec::new`]): the requester is the one thing in
    /// it that is not a constant, and with the purpose and the debug flag
    /// visible the cache's "is this a fetch?" is decided when the access is
    /// compiled rather than each time it is made.
    #[inline(always)]
    fn base_attrs(&self) -> MemAttrs {
        let attrs = MemAttrs::DEFAULT.with_requester(self.attrs.requester);
        debug_assert_eq!(attrs, self.attrs);
        attrs
    }

    /// One load of an operand, or of one piece of it.
    ///
    /// With a watch attached (`core::exec::observe`) it is the same load,
    /// offered before it is made and reported once it is
    /// (`Exec::load_observed`); the test of that field is all a core nobody
    /// watches does for it.
    fn load(&mut self, va: u32, width: Width, privileged: bool) -> Ex<u32> {
        if self.observe.is_some() {
            return self.load_observed(va, width, privileged);
        }
        self.load_at::<false>(va, width, privileged)
    }

    /// [`Exec::load`] itself, written once for its two callers, as
    /// [`Exec::store_at`] is and `inline(always)` for its reason.
    #[inline(always)]
    fn load_at<const REPORT: bool>(&mut self, va: u32, width: Width, privileged: bool) -> Ex<u32> {
        self.check_alignment(va, width, AccessKind::Read)?;
        let pa = self.translate(va, AccessKind::Read, privileged)?;
        if REPORT && self.observe_before(MemAccessKind::Load, va, pa, width, 0)? {
            return Ok(0);
        }
        self.cycle(1);
        let attrs = self.base_attrs().with_privileged(privileged);
        match self
            .derived
            .mem
            .read(self.space, u64::from(pa), width, attrs)
        {
            Ok(v) => {
                let value = self.data_order(width, self.to_cpu_order(pa, width, v as u32));
                if REPORT {
                    self.observed(MemAccessKind::Load, va, pa, width, value);
                }
                Ok(value)
            }
            Err(_) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = va;
                Err(Abort {
                    kind: AccessKind::Read,
                    va,
                    fault: Fault::EXTERNAL,
                })
            }
        }
    }

    /// One store of an operand, or of one piece of it.
    ///
    /// With a watch attached (`core::exec::observe`) it is the same store,
    /// reported once the bytes are in memory (`Exec::store_observed`); the
    /// test of that field is all a core nobody watches does for it.
    fn store(&mut self, va: u32, width: Width, value: u32, privileged: bool) -> Ex {
        if self.observe.is_some() {
            return self.store_observed(va, width, value, privileged);
        }
        self.store_at::<false>(va, width, value, privileged)
    }

    /// [`Exec::store`] itself, written once for its two callers: `REPORT` is
    /// whether the store is reported to the attached watch once it has
    /// happened, and the copy that does not carries nothing for it.
    ///
    /// `inline(always)`, for [`fetch`](Exec::fetch)'s reason: out of line
    /// the common caller would pay a second call frame for a test.
    #[inline(always)]
    fn store_at<const REPORT: bool>(
        &mut self,
        va: u32,
        width: Width,
        value: u32,
        privileged: bool,
    ) -> Ex {
        self.check_alignment(va, width, AccessKind::Write)?;
        let pa = self.translate(va, AccessKind::Write, privileged)?;
        if REPORT && self.observe_before(MemAccessKind::Store, va, pa, width, value)? {
            return Ok(());
        }
        self.cycle(1);
        let attrs = self.base_attrs().with_privileged(privileged);
        let stored = value;
        let value = self.to_cpu_order(pa, width, self.data_order(width, value));
        // Through the cache: see `Derived`. This core keeps nothing keyed on
        // the contents of memory — the decoders are keyed on the encoding
        // (`Memo`) — so a store has no translation of its own to invalidate,
        // and what it owes the machine's other observers is below.
        match self
            .derived
            .mem
            .write(self.space, u64::from(pa), width, u64::from(value), attrs)
        {
            Ok(()) => {
                if let Some(global) = self.global {
                    global.observe_store(self.cfg.requester, u64::from(pa), width.bytes() as u32);
                }
                if REPORT {
                    self.observed(MemAccessKind::Store, va, pa, width, stored);
                }
                Ok(())
            }
            Err(_) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = va;
                Err(Abort {
                    kind: AccessKind::Write,
                    va,
                    fault: Fault::EXTERNAL,
                })
            }
        }
    }

    /// Whether data accesses are big-endian because `CPSR.E` says so.
    ///
    /// ARMv6's mixed-endian support (BE-8): `SETEND` or an exception entry
    /// with `SCTLR.EE` flips the byte order of *data* accesses only;
    /// instruction fetches and translation-table walks keep their own
    /// (DDI 0406C A3.3). Only a v6 part can set the bit, but an ARMv5 `MSR`
    /// can write bit 9 as an ordinary reserved bit, so the version gates it.
    #[inline]
    fn data_big_endian(&self) -> bool {
        self.cfg.arch.ext.v6 && self.flag(psr::E)
    }

    /// Apply `CPSR.E` to a data value of `width`.
    #[inline]
    fn data_order(&self, width: Width, value: u32) -> u32 {
        if self.data_big_endian() {
            swap_width(width, value)
        } else {
            value
        }
    }

    /// Whether an unaligned word or halfword access is performed as one
    /// rather than rotated: ARMv6 with `SCTLR.U`, and every ARMv7, which
    /// dropped the rotation entirely (DDI 0406C A3.2.1, and appendix D on the differences from ARMv6).
    #[inline]
    fn unaligned_mode(&self) -> bool {
        self.cfg.arch.has_unaligned() && (self.regime.unaligned || self.cfg.arch.ext.v7)
    }

    /// Reject an access that is not naturally aligned, whatever `SCTLR.A`
    /// says — the rule for the instructions A3.2.1 lists as always
    /// requiring alignment once unaligned support is on (`LDM`, `LDRD`,
    /// `SWP`, the exclusives, `SRS`/`RFE`).
    fn require_alignment(va: u32, bytes: u32, kind: AccessKind) -> Ex {
        if va & (bytes - 1) != 0 {
            return Err(Abort {
                kind,
                va,
                fault: Fault::ALIGNMENT,
            });
        }
        Ok(())
    }

    /// Byte-order a value assembled from single bytes in address order.
    fn composed_order(&self, width: Width, value: u32) -> u32 {
        if (self.cfg.endian == Endian::Big) != self.data_big_endian() {
            swap_width(width, value)
        } else {
            value
        }
    }

    /// A word or halfword load that may be unaligned (ARMv6 `U` / ARMv7).
    ///
    /// An aligned one is a single access, exactly as before; only an
    /// unaligned one is composed from byte reads. That keeps a device
    /// register — which is always aligned — seeing the one access of the
    /// width it was written for, and it lets each byte translate on its own
    /// so a load straddling a page boundary faults on whichever page is
    /// missing, as the architecture requires.
    fn load_unaligned(&mut self, va: u32, width: Width, privileged: bool) -> Ex<u32> {
        self.check_alignment(va, width, AccessKind::Read)?;
        if width.is_aligned(u64::from(va)) {
            return self.load(va, width, privileged);
        }
        // To an observer the bytes are one access of the operand's width.
        if self.observe.is_some() {
            return self.observe_group(width.bytes() as u8, |exec| {
                exec.load_bytes(va, width, privileged)
            });
        }
        self.load_bytes(va, width, privileged)
    }

    /// An unaligned load, a byte at a time.
    fn load_bytes(&mut self, va: u32, width: Width, privileged: bool) -> Ex<u32> {
        let mut value = 0u32;
        for i in 0..width.bytes() as u32 {
            value |= self.load(va.wrapping_add(i), Width::U8, privileged)? << (8 * i);
        }
        Ok(self.composed_order(width, value))
    }

    /// The store half of [`load_unaligned`](Exec::load_unaligned).
    fn store_unaligned(&mut self, va: u32, width: Width, value: u32, privileged: bool) -> Ex {
        self.check_alignment(va, width, AccessKind::Write)?;
        if width.is_aligned(u64::from(va)) {
            return self.store(va, width, value, privileged);
        }
        let value = self.composed_order(width, value);
        if self.observe.is_some() {
            return self.observe_group(width.bytes() as u8, |exec| {
                exec.store_bytes(va, width, value, privileged)
            });
        }
        self.store_bytes(va, width, value, privileged)
    }

    /// An unaligned store, a byte at a time.
    fn store_bytes(&mut self, va: u32, width: Width, value: u32, privileged: bool) -> Ex {
        for i in 0..width.bytes() as u32 {
            self.store(
                va.wrapping_add(i),
                Width::U8,
                (value >> (8 * i)) & 0xff,
                privileged,
            )?;
        }
        Ok(())
    }

    /// A word store: aligned down on ARMv5, performed unaligned on ARMv7.
    fn store_word(&mut self, va: u32, value: u32, privileged: bool) -> Ex {
        if self.unaligned_mode() {
            self.store_unaligned(va, Width::U32, value, privileged)
        } else {
            self.store(va & !3, Width::U32, value, privileged)
        }
    }

    /// A halfword store: aligned down on ARMv5, performed unaligned on ARMv7.
    fn store_half(&mut self, va: u32, value: u32, privileged: bool) -> Ex {
        if self.unaligned_mode() {
            self.store_unaligned(va, Width::U16, value & 0xffff, privileged)
        } else {
            self.store(va & !1, Width::U16, value & 0xffff, privileged)
        }
    }

    /// A word load, with the unaligned rotate ARMv5 performs.
    ///
    /// The bus access is always word-aligned; the loaded value is rotated
    /// right by eight times the address's low two bits, which puts the
    /// addressed byte in the low lane (ARM ARM A4.1.23). On a part doing
    /// real unaligned accesses there is no rotate.
    fn load_word_rotated(&mut self, va: u32, privileged: bool) -> Ex<u32> {
        if self.unaligned_mode() {
            return self.load_unaligned(va, Width::U32, privileged);
        }
        if self.regime.alignment_faults {
            self.check_alignment(va, Width::U32, AccessKind::Read)?;
        }
        let value = self.load(va & !3, Width::U32, privileged)?;
        Ok(value.rotate_right((va & 3) * 8))
    }

    /// A halfword load, with the rotate an ARM7TDMI applies to an odd address.
    ///
    /// ARMv5 calls an unaligned `LDRH` UNPREDICTABLE (ARM ARM A4.1.21). The
    /// hardware answer is the same one it gives an unaligned `LDR`: the bus
    /// access is aligned and the value comes back rotated so the addressed
    /// byte lands in the low lane. Measured against the corpus.
    fn load_half_rotated(&mut self, va: u32, privileged: bool) -> Ex<u32> {
        if self.unaligned_mode() {
            return self.load_unaligned(va, Width::U16, privileged);
        }
        if self.regime.alignment_faults {
            self.check_alignment(va, Width::U16, AccessKind::Read)?;
        }
        let value = self.load(va & !1, Width::U16, privileged)?;
        Ok(value.rotate_right((va & 1) * 8))
    }

    /// A signed halfword load.
    ///
    /// At an odd address an ARM7TDMI sign-extends the *byte* rather than the
    /// halfword — `LDRSH` degenerates into `LDRSB` — which is one of the
    /// better known consequences of ARMv5 leaving the case UNPREDICTABLE
    /// (ARM ARM A4.1.22). The access on the bus is still a halfword.
    fn load_signed_half(&mut self, va: u32, privileged: bool) -> Ex<u32> {
        if self.unaligned_mode() {
            let value = self.load_unaligned(va, Width::U16, privileged)?;
            return Ok(i32::from(value as u16 as i16) as u32);
        }
        if self.regime.alignment_faults {
            self.check_alignment(va, Width::U16, AccessKind::Read)?;
        }
        let value = self.load(va & !1, Width::U16, privileged)?;
        Ok(if va & 1 != 0 {
            i32::from((value >> 8) as u8 as i8) as u32
        } else {
            i32::from(value as u16 as i16) as u32
        })
    }

    /// An instruction fetch.
    ///
    /// # `inline(always)`
    ///
    /// `CLAUDE.md` allows `#[inline]` on a hot-path accessor and nothing
    /// stronger, so the stronger form owes a reason. This is called from
    /// three places, each with a constant `width`, and out of line that
    /// constant is a run-time value all the way down: the alignment mask,
    /// the bounds check and the byte-assembly loop in the store are computed
    /// and branched on per fetch. With three callers LLVM leaves a plain
    /// `#[inline]` out of line — the build is bit-for-bit the one without the
    /// attribute — and forcing it took 55 host instructions off every guest
    /// instruction (550 to 495 in ARM state, 665 to 572 in Thumb-2, under
    /// callgrind), together with [`execute_arm`](Exec::execute_arm).
    #[inline(always)]
    fn fetch(&mut self, va: u32, width: Width) -> Ex<u32> {
        // A fetch never presents the low address bits: an ARM core reads the
        // word containing `R15` and a Thumb core the halfword. This is where
        // an unaligned `R15` stops mattering, which is why the PC-writing
        // helpers above are free to keep the bits the manual keeps.
        let va = va & !(width.bytes() as u32 - 1);
        let pa = if self.state.flat_fetch {
            va
        } else {
            self.translate(va, AccessKind::Fetch, self.privileged())?
        };
        self.cycle(1);
        // The bus is told this is a fetch, so a mapping without `Perms::EXEC`
        // refuses it and still answers a load of the same bytes.
        let attrs = self.base_attrs().with_purpose(AccessPurpose::FETCH);
        match self
            .derived
            .fetch
            .read(self.space, u64::from(pa), width, attrs)
        {
            Ok(v) => Ok(self.to_cpu_order(pa, width, v as u32)),
            Err(_) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = va;
                Err(Abort {
                    kind: AccessKind::Fetch,
                    va,
                    fault: Fault::EXTERNAL,
                })
            }
        }
    }

    // -----------------------------------------------------------------
    // The barrel shifter
    // -----------------------------------------------------------------

    /// Shift by an immediate, with the three zero-amount special cases
    /// (ARM ARM A5.1.5–A5.1.11).
    fn shift_immediate(ty: ShiftType, value: u32, amount: u8, carry_in: bool) -> (u32, bool) {
        match (ty, amount) {
            (ShiftType::Lsl, 0) => (value, carry_in),
            (ShiftType::Lsl, n) => (value << n, value & (1 << (32 - u32::from(n))) != 0),
            // `LSR #0` encodes `LSR #32`, which is a zero result and bit 31 in
            // the carry.
            (ShiftType::Lsr, 0) => (0, value & 0x8000_0000 != 0),
            (ShiftType::Lsr, n) => (value >> n, value & (1 << (u32::from(n) - 1)) != 0),
            (ShiftType::Asr, 0) => (
                if value & 0x8000_0000 != 0 {
                    u32::MAX
                } else {
                    0
                },
                value & 0x8000_0000 != 0,
            ),
            (ShiftType::Asr, n) => (
                ((value as i32) >> n) as u32,
                value & (1 << (u32::from(n) - 1)) != 0,
            ),
            // `ROR #0` encodes `RRX`: a 33-bit rotate through the carry.
            (ShiftType::Ror, 0) => ((u32::from(carry_in) << 31) | (value >> 1), value & 1 != 0),
            (ShiftType::Ror, n) => (
                value.rotate_right(u32::from(n)),
                value & (1 << (u32::from(n) - 1)) != 0,
            ),
        }
    }

    /// Shift by the low byte of a register (ARM ARM A5.1.6–A5.1.12).
    ///
    /// A shift of 32 or more is not the same as a shift of 31: `LSL` by 32
    /// leaves bit 0 in the carry and by 33 leaves nothing, and Rust's shift
    /// operators would panic or wrap rather than say so.
    fn shift_register(ty: ShiftType, value: u32, amount: u32, carry_in: bool) -> (u32, bool) {
        let amount = amount & 0xff;
        if amount == 0 {
            return (value, carry_in);
        }
        match ty {
            ShiftType::Lsl => match amount {
                1..=31 => (value << amount, value & (1 << (32 - amount)) != 0),
                32 => (0, value & 1 != 0),
                _ => (0, false),
            },
            ShiftType::Lsr => match amount {
                1..=31 => (value >> amount, value & (1 << (amount - 1)) != 0),
                32 => (0, value & 0x8000_0000 != 0),
                _ => (0, false),
            },
            ShiftType::Asr => {
                if amount >= 32 {
                    let sign = value & 0x8000_0000 != 0;
                    (if sign { u32::MAX } else { 0 }, sign)
                } else {
                    (
                        ((value as i32) >> amount) as u32,
                        value & (1 << (amount - 1)) != 0,
                    )
                }
            }
            ShiftType::Ror => {
                let low = amount & 31;
                if low == 0 {
                    // A rotate by a multiple of 32 is the identity, but it
                    // still reports bit 31 as the carry.
                    (value, value & 0x8000_0000 != 0)
                } else {
                    (value.rotate_right(low), value & (1 << (low - 1)) != 0)
                }
            }
        }
    }

    /// Evaluate an addressing-mode-1 operand, returning it and the shifter's
    /// carry-out.
    fn eval_operand(&self, operand: Operand, extra: u32, carry_in: bool) -> (u32, bool) {
        match operand {
            Operand::Imm { imm8, rotate } => {
                let value = u32::from(imm8).rotate_right(u32::from(rotate) * 2);
                // A zero rotate leaves the carry alone; anything else takes it
                // from bit 31 of the result (ARM ARM A5.1.3).
                if rotate == 0 {
                    (value, carry_in)
                } else {
                    (value, value & 0x8000_0000 != 0)
                }
            }
            // T32's expanded immediate carries its own carry-out, or none.
            Operand::Const { value, carry } => (value, carry.unwrap_or(carry_in)),
            Operand::Reg { rm, shift } => {
                let value = self.reg_plus(rm, extra);
                match shift {
                    Shift::Imm { ty, amount } => Exec::shift_immediate(ty, value, amount, carry_in),
                    Shift::Reg { ty, rs } => {
                        // `Rs` is read in the instruction's *first* cycle,
                        // before the extra internal cycle a register-controlled
                        // shift costs, so `R15` here still reads as the
                        // instruction plus eight — while `Rn` and `Rm`, read
                        // one cycle later, read plus twelve. Measured against
                        // `SingleStepTests/ARM7TDMI`, which is the only
                        // authority available for an UNPREDICTABLE case.
                        let amount = self.reg(rs);
                        Exec::shift_register(ty, value, amount, carry_in)
                    }
                }
            }
        }
    }

    /// Evaluate an addressing-mode-2/3 offset. Never register-shifted, so no
    /// carry comes out of it.
    fn eval_offset(&self, offset: Offset) -> u32 {
        match offset {
            Offset::Imm(imm) => u32::from(imm),
            Offset::Reg { rm, shift } => {
                let value = self.reg(rm);
                match shift {
                    Shift::Imm { ty, amount } => {
                        Exec::shift_immediate(ty, value, amount, self.flag(psr::C)).0
                    }
                    // Addressing mode 2 never encodes a register-controlled
                    // shift; the bit that would say so selects mode 3.
                    Shift::Reg { .. } => value,
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // The ALU
    // -----------------------------------------------------------------

    /// One data-processing operation and the flags it would set.
    ///
    /// Returns `(result, n, z, c, v)`. The caller decides whether to write the
    /// result and whether to commit the flags, which is what separates `SUB`
    /// from `CMP` and `S` from no `S`.
    fn alu(
        op: DpOp,
        a: u32,
        b: u32,
        carry_in: bool,
        shifter_carry: bool,
        v_in: bool,
    ) -> (u32, bool, bool) {
        // Every arithmetic operation is `a + b + carry` with one operand
        // possibly inverted, which is how the hardware does it and why the
        // carry flag means "not borrow" on a subtract.
        fn add(a: u32, b: u32, carry: bool) -> (u32, bool, bool) {
            let wide = u64::from(a) + u64::from(b) + u64::from(carry);
            let result = wide as u32;
            let c = wide > u64::from(u32::MAX);
            let v = (a ^ result) & (b ^ result) & 0x8000_0000 != 0;
            (result, c, v)
        }
        match op {
            DpOp::And | DpOp::Tst => (a & b, shifter_carry, v_in),
            DpOp::Eor | DpOp::Teq => (a ^ b, shifter_carry, v_in),
            DpOp::Sub | DpOp::Cmp => add(a, !b, true),
            DpOp::Rsb => add(!a, b, true),
            DpOp::Add | DpOp::Cmn => add(a, b, false),
            DpOp::Adc => add(a, b, carry_in),
            DpOp::Sbc => add(a, !b, carry_in),
            DpOp::Rsc => add(!a, b, carry_in),
            DpOp::Orr => (a | b, shifter_carry, v_in),
            DpOp::Mov => (b, shifter_carry, v_in),
            DpOp::Bic => (a & !b, shifter_carry, v_in),
            DpOp::Mvn => (!b, shifter_carry, v_in),
            // T32's `ORN`: `Rn OR NOT operand`, a logical operation with the
            // shifter's carry (A8.8.111).
            DpOp::Orn => (a | !b, shifter_carry, v_in),
        }
    }

    /// Commit `N`, `Z`, `C` and `V` from an [`Exec::alu`] result.
    fn commit_flags(&mut self, result: u32, c: bool, v: bool) {
        self.set_nz(result);
        self.set_flag(psr::C, c);
        self.set_flag(psr::V, v);
    }

    /// How many internal cycles a multiply costs.
    ///
    /// The multiplier retires eight bits of `Rs` per cycle and stops early
    /// once the remaining bits are all sign (or all zero, for an unsigned
    /// long multiply) — which is why `MUL r0, r1, #1` is cheap and
    /// `MUL r0, r1, #0x01000000` is not.
    fn multiply_cycles(rs: u32, signed: bool) -> u64 {
        let terminates = |mask: u32, top: u32| {
            let high = rs & mask;
            high == 0 || (signed && high == mask && rs & top != 0)
        };
        if terminates(0xffff_ff00, 0x80) {
            1
        } else if terminates(0xffff_0000, 0x8000) {
            2
        } else if terminates(0xff00_0000, 0x0080_0000) {
            3
        } else {
            4
        }
    }

    // -----------------------------------------------------------------
    // ARM state
    // -----------------------------------------------------------------

    fn step_arm(&mut self) {
        let pc = self.state.regs.r[15];
        self.insn_addr = pc;
        self.branched = false;
        // Reading R15 must yield the instruction's address plus eight, so put
        // it there before executing and take it back afterwards.
        self.state.regs.r[15] = pc.wrapping_add(8);

        let word = match self.fetch(pc, Width::U32) {
            Ok(w) => w,
            Err(abort) => {
                self.take_abort(abort);
                return;
            }
        };
        self.insn_len = 4;
        let arch = &self.cfg.arch;
        let decoded = self
            .derived
            .arm
            .get(word, || super::isa::decode_for(arch, word));
        if decoded.passes(self.state.regs.cpsr) && !self.execute_or_abort(decoded, pc) {
            return;
        }
        if !self.branched {
            self.state.regs.r[15] = pc.wrapping_add(4);
        }
    }

    /// Execute an A32 or T32 instruction whose condition passed, taking the
    /// Data Abort if it raised one. `false` is "it aborted": the registers
    /// are back as they were with `R15` at `pc`, and the exception is taken.
    ///
    /// # The base restored abort model
    ///
    /// A data abort leaves the base register as it was (ARM926EJ-S TRM 3.5).
    /// We restore the whole general file, which subsumes it — the registers
    /// an aborted instruction had already written are architecturally
    /// UNPREDICTABLE anyway, and "unchanged" is the reproducible answer.
    ///
    /// Data processing and branches cannot abort. A word or byte
    /// transfer through [`load_store`](Exec::load_store) can abort, but
    /// it commits both writeback and the destination after the access.
    /// Dispatch these before copying the sixteen registers. None can
    /// overlap the VFP encodings that [`execute_arm`](Exec::execute_arm)
    /// tests first (bits 27..25 of `110` or 27..24 of `1110`).
    ///
    /// `inline(always)` for [`fetch`](Exec::fetch)'s reason: two callers.
    #[inline(always)]
    fn execute_or_abort(&mut self, decoded: Decoded, pc: u32) -> bool {
        match decoded.insn {
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => {
                self.data_proc(op, s, rd, rn, operand);
                true
            }
            Insn::Branch { link, offset } => {
                self.branch(link, offset);
                true
            }
            // A mode 2 transfer cannot overlap the coprocessor encodings.
            // Both load and store defer register writes until the access
            // succeeds. Only the faulting PC needs restoring on abort.
            Insn::LoadStore {
                load,
                byte,
                up,
                index,
                rn,
                rd,
                offset,
            } => {
                if let Err(abort) = self.load_store(load, byte, up, index, rn, rd, offset) {
                    self.state.regs.r[15] = pc;
                    self.take_abort(abort);
                    return false;
                }
                true
            }
            _ => {
                let saved = self.state.regs.r;
                match self.execute_arm(decoded) {
                    Ok(()) => true,
                    Err(abort) => {
                        self.state.regs.r = saved;
                        self.state.regs.r[15] = pc;
                        self.take_abort(abort);
                        false
                    }
                }
            }
        }
    }

    /// Execute an A32 word — or a T32 one, which decodes to the same
    /// [`Decoded`] with `hw1:hw2` as its `raw`.
    ///
    /// VFP owns coprocessors 10 and 11 on a part that has it; the
    /// unconditional (`cond == 0b1111`) space there is not VFP and stays
    /// with the ordinary coprocessor path, which leaves it UNDEFINED. The
    /// same test is right for T32: its coprocessor instructions start
    /// `0xEC`–`0xEE` (the A32 condition `AL`, bits 27..0 the A32 encoding)
    /// or `0xFC`–`0xFE` (the `2` forms, A32's `1111` space), and no other T32
    /// word has bits 27..25 of `110` or bits 27..24 of `1110` with a top
    /// nibble of `0xE` (DDI 0406C A6.3.18).
    ///
    /// `inline(always)` for [`fetch`](Exec::fetch)'s reason: two callers, so
    /// a plain `#[inline]` is ignored, and out of line this is a second call
    /// frame and a second copy of the [`Decoded`] in front of every A32 and
    /// Thumb-2 instruction, to make one test.
    #[inline(always)]
    fn execute_arm(&mut self, decoded: Decoded) -> Ex {
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if self.cfg.arch.ext.vfp.is_some() && super::vfpisa::is_vfp_space(decoded.raw) {
            if decoded.raw >> 28 != 0xf {
                return self.execute_vfp(decoded.raw);
            }
            // DDI 0487 F5.1: Armv8 keeps part of its scalar floating
            // point in the unconditional coprocessor space.
            if let Some(done) = self.execute_vfp_unconditional(decoded.raw) {
                return done;
            }
        }
        // The handful of encodings that are most of any program are
        // dispatched from here, each to its own function, and everything else
        // goes to `execute_insn`. That function has an arm for each of them
        // too and they call the same code — this is a shorter road to it, not
        // a second implementation: `execute_insn`'s frame is sized for the
        // largest of its arms and was set up and torn down around every
        // instruction, 28 host instructions of the 497 an `ADD` cost.
        match decoded.insn {
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => {
                self.data_proc(op, s, rd, rn, operand);
                Ok(())
            }
            Insn::Branch { link, offset } => {
                self.branch(link, offset);
                Ok(())
            }
            Insn::LoadStore {
                load,
                byte,
                up,
                index,
                rn,
                rd,
                offset,
            } => self.load_store(load, byte, up, index, rn, rd, offset),
            Insn::LoadStoreExtra {
                op,
                up,
                index,
                rn,
                rd,
                offset,
            } => self.load_store_extra(op, up, index, rn, rd, offset),
            Insn::BlockTransfer {
                load,
                before,
                up,
                user,
                writeback,
                rn,
                list,
            } => self.block_transfer(load, before, up, user, writeback, rn, list),
            _ => self.execute_insn(decoded),
        }
    }

    /// `B` and `BL` (ARM ARM A4.1.5), in either instruction set.
    fn branch(&mut self, link: bool, offset: i32) {
        // The offset is from the PC as read — the instruction plus eight in
        // ARM state, plus four in Thumb — in both encodings.
        let target = self.state.regs.r[15].wrapping_add(offset as u32);
        if link {
            self.state.regs.r[14] = self.link_value();
        }
        self.branch_to(target);
    }

    /// One data-processing instruction (ARM ARM A3.4), which cannot abort.
    ///
    /// Its own function so that [`execute_arm`](Exec::execute_arm) can reach
    /// it without going through [`execute_insn`](Exec::execute_insn).
    fn data_proc(&mut self, op: DpOp, s: bool, rd: u8, rn: u8, operand: Operand) {
        let register_shift = operand.is_register_shifted();
        if register_shift {
            self.cycle(1);
        }
        let extra = if register_shift { 4 } else { 0 };
        let carry_in = self.flag(psr::C);
        let (b, shifter_carry) = self.eval_operand(operand, extra, carry_in);
        let a = if !op.reads_rn() {
            0
        } else if rn & 0xf == 15 && self.flag(psr::T) {
            // T32's `ADR` (`ADDW`/`SUBW` from the PC): the only Thumb
            // data-processing read of the PC, and it is aligned.
            self.base_reg(rn)
        } else {
            self.reg_plus(rn, extra)
        };
        let (result, c, v) = Exec::alu(op, a, b, carry_in, shifter_carry, self.flag(psr::V));
        if !op.writes_result() {
            self.commit_flags(result, c, v);
            return;
        }
        if rd & 0xf == 15 {
            if s && self.state.regs.spsr().is_some() {
                self.return_from_exception(result);
            } else {
                // `S` with `Rd == R15` in User or System mode has no
                // `SPSR` to restore and the architecture calls it
                // UNPREDICTABLE. An ARM7TDMI sets the flags from the
                // result as an ordinary `S` would and branches, which
                // is both measurable and the more useful of the two
                // readings — silently swallowing the flag update is
                // the alternative.
                if s {
                    self.commit_flags(result, c, v);
                }
                // `ALUWritePC` (DDI 0406C A2.3.2): on ARMv7 an ARM
                // data-processing write to the PC interworks.
                if self.cfg.arch.alu_write_pc_interworks() && !self.flag(psr::T) {
                    self.branch_exchange(result);
                } else {
                    self.branch_to(result);
                }
            }
        } else {
            self.set_reg(rd, result);
            if s {
                self.commit_flags(result, c, v);
            }
        }
    }

    /// Execute one decoded instruction, whichever encoding it came from.
    #[allow(clippy::too_many_lines)] // One arm per encoding; splitting it hides the table.
    fn execute_insn(&mut self, decoded: Decoded) -> Ex {
        match decoded.insn {
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => {
                self.data_proc(op, s, rd, rn, operand);
                Ok(())
            }
            Insn::Mrs { rd, spsr } => {
                let value = if spsr {
                    self.state.regs.spsr().unwrap_or(self.state.regs.cpsr)
                } else {
                    self.state.regs.cpsr
                };
                if rd & 0xf == 15 {
                    self.write_pc_without_flush(value);
                } else {
                    self.set_reg(rd, value);
                }
                Ok(())
            }
            Insn::Msr {
                spsr,
                mask,
                operand,
            } => {
                let value = match operand {
                    Operand::Reg { rm, .. } => self.reg(rm),
                    _ => operand.immediate().unwrap_or(0),
                };
                self.write_psr(spsr, mask, value);
                Ok(())
            }
            Insn::Bx { rm } => {
                let target = self.reg(rm);
                self.branch_exchange(target);
                Ok(())
            }
            Insn::BlxReg { rm } => {
                let target = self.reg(rm);
                self.state.regs.r[14] = self.insn_addr.wrapping_add(4);
                self.branch_exchange(target);
                Ok(())
            }
            Insn::Clz { rd, rm } => {
                let value = self.reg(rm);
                self.set_reg(rd, value.leading_zeros());
                Ok(())
            }
            Insn::Bkpt { imm } => {
                self.breakpoint(imm);
                Ok(())
            }
            Insn::Branch { link, offset } => {
                self.branch(link, offset);
                Ok(())
            }
            Insn::BlxImm { offset } => {
                self.state.regs.r[14] = self.link_value();
                if self.flag(psr::T) {
                    // T32's `BLX` (immediate) goes the other way: to ARM state,
                    // from `Align(PC, 4)`, landing on a word (A8.8.25).
                    let target = (self.state.regs.r[15] & !3).wrapping_add(offset as u32);
                    self.set_flag(psr::T, false);
                    self.state.regs.r[15] = target & !3;
                } else {
                    let target = self.state.regs.r[15].wrapping_add(offset as u32);
                    // The immediate form always lands in Thumb state, whatever
                    // the low bit of the computed address says (ARM ARM
                    // A4.1.11).
                    self.set_flag(psr::T, true);
                    self.state.regs.r[15] = target & !1;
                }
                self.branched = true;
                self.cycle(2);
                Ok(())
            }
            Insn::Mul {
                accumulate,
                s,
                rd,
                rn,
                rm,
                rs,
            } => {
                // A multiply spends internal cycles before its operands are
                // latched, so `R15` reads as the instruction plus twelve here
                // just as it does under a register-controlled shift. Using
                // `R15` at all is UNPREDICTABLE; this is what an ARM7TDMI
                // does, measured against the corpus.
                let a = self.reg_plus(rm, 4);
                let b = self.reg_plus(rs, 4);
                self.cycle(Exec::multiply_cycles(b, true));
                let mut result = a.wrapping_mul(b);
                if accumulate {
                    self.cycle(1);
                    result = result.wrapping_add(self.reg_plus(rn, 4));
                }
                if s {
                    // `C` is unaffected in ARMv5 and above (ARM ARM A4.1.40);
                    // only ARMv4 destroyed it.
                    self.set_nz(result);
                }
                // Unlike `MRS`, a multiply into `R15` flushes: the corpus
                // shows the refill.
                if rd & 0xf == 15 {
                    self.branch_to(result);
                } else {
                    self.set_reg(rd, result);
                }
                Ok(())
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
                let a = self.reg_plus(rm, 4);
                let b = self.reg_plus(rs, 4);
                self.cycle(Exec::multiply_cycles(b, signed) + 1);
                let product = if signed {
                    (i64::from(a as i32).wrapping_mul(i64::from(b as i32))) as u64
                } else {
                    u64::from(a) * u64::from(b)
                };
                let result = if accumulate {
                    self.cycle(1);
                    let acc = (u64::from(self.reg_plus(rdhi, 4)) << 32)
                        | u64::from(self.reg_plus(rdlo, 4));
                    product.wrapping_add(acc)
                } else {
                    product
                };
                if rdlo & 0xf == 15 {
                    self.branch_to(result as u32);
                } else {
                    self.set_reg(rdlo, result as u32);
                }
                if rdhi & 0xf == 15 {
                    self.branch_to((result >> 32) as u32);
                } else {
                    self.set_reg(rdhi, (result >> 32) as u32);
                }
                if s {
                    self.set_flag(psr::N, result & 0x8000_0000_0000_0000 != 0);
                    self.set_flag(psr::Z, result == 0);
                }
                Ok(())
            }
            Insn::Saturating { op, rd, rm, rn } => {
                let m = self.reg(rm) as i32;
                let n = self.reg(rn) as i32;
                let result = match op {
                    SatOp::QAdd => self.saturating_add(m, n),
                    SatOp::QSub => self.saturating_sub(m, n),
                    SatOp::QDAdd => {
                        let doubled = self.saturating_add(n, n);
                        self.saturating_add(m, doubled)
                    }
                    SatOp::QDSub => {
                        let doubled = self.saturating_add(n, n);
                        self.saturating_sub(m, doubled)
                    }
                };
                self.set_reg(rd, result as u32);
                Ok(())
            }
            Insn::HalfMul {
                op,
                rd,
                rn,
                rm,
                rs,
                x,
                y,
            } => {
                self.half_multiply(op, rd, rn, rm, rs, x, y);
                Ok(())
            }
            Insn::LoadStore {
                load,
                byte,
                up,
                index,
                rn,
                rd,
                offset,
            } => self.load_store(load, byte, up, index, rn, rd, offset),
            Insn::LoadStoreExtra {
                op,
                up,
                index,
                rn,
                rd,
                offset,
            } => self.load_store_extra(op, up, index, rn, rd, offset),
            Insn::BlockTransfer {
                load,
                before,
                up,
                user,
                writeback,
                rn,
                list,
            } => self.block_transfer(load, before, up, user, writeback, rn, list),
            Insn::Swap { byte, rd, rn, rm } => {
                // `SWP` spends an internal cycle between its read and its
                // write, so `R15` reads as the instruction plus twelve here
                // too — the same rule as a multiply or a register-controlled
                // shift. Using `R15` at all is UNPREDICTABLE.
                let addr = self.reg_plus(rn, 4);
                let privileged = self.privileged();
                if !byte && self.unaligned_mode() {
                    Exec::require_alignment(addr, 4, AccessKind::Read)?;
                }
                let value = if byte {
                    self.load(addr, Width::U8, privileged)?
                } else {
                    self.load_word_rotated(addr, privileged)?
                };
                let source = self.reg_plus(rm, 4);
                if byte {
                    self.store(addr, Width::U8, source & 0xff, privileged)?;
                } else {
                    self.store(addr & !3, Width::U32, source, privileged)?;
                }
                self.cycle(1);
                self.set_reg(rd, value);
                Ok(())
            }
            Insn::Swi { imm } => {
                self.state.last_swi = imm;
                if self.svc_exits(imm) {
                    return Ok(());
                }
                let lr = self.insn_addr.wrapping_add(4);
                self.take_exception(Exception::Swi, lr);
                Ok(())
            }
            // A hint with no architectural effect. It still costs its fetch,
            // which is already charged.
            Insn::Pld { .. } => Ok(()),
            Insn::Cdp {
                cp,
                opc1,
                crd,
                crn,
                crm,
                opc2,
                ..
            } => {
                let op = CpOp {
                    cp,
                    opc1,
                    crd,
                    crn,
                    crm,
                    opc2,
                    privileged: self.privileged(),
                };
                match self.coprocessor(cp).map(|c| c.cdp(op)) {
                    Some(Ok(effect)) => self.apply_effect(effect),
                    _ => self.undefined_instruction(),
                }
                Ok(())
            }
            Insn::CpReg {
                cp,
                load,
                opc1,
                rd,
                crn,
                crm,
                opc2,
                ..
            } => {
                self.coprocessor_register(cp, load, opc1, rd, crn, crm, opc2);
                Ok(())
            }
            Insn::CpRegPair {
                cp: 15,
                load,
                opc,
                rd,
                rn,
                crm: 14,
            } if self.state.timer.is_some() => {
                let privileged = self.privileged();
                let value =
                    (!load).then(|| (u64::from(self.reg(rn)) << 32) | u64::from(self.reg(rd)));
                let timer = self.state.timer.as_mut().expect("timer present");
                match timer.pair(self.state.cycles, self.counter, opc, privileged, value) {
                    Ok(v) if load => {
                        self.set_reg(rd, v as u32);
                        self.set_reg(rn, (v >> 32) as u32);
                    }
                    Ok(_) => {}
                    Err(CpFault::Undefined) => self.undefined_instruction(),
                }
                Ok(())
            }
            Insn::CpRegPair {
                cp,
                load,
                opc,
                rd,
                rn,
                crm,
            } => {
                let Some(coprocessor) = self.coprocessor(cp) else {
                    self.undefined_instruction();
                    return Ok(());
                };
                if load {
                    match coprocessor.mrrc(cp, opc, crm) {
                        Ok(value) => {
                            self.set_reg(rd, value as u32);
                            self.set_reg(rn, (value >> 32) as u32);
                        }
                        Err(CpFault::Undefined) => self.undefined_instruction(),
                    }
                } else {
                    let value = (u64::from(self.reg(rn)) << 32) | u64::from(self.reg(rd));
                    match coprocessor.mcrr(cp, opc, crm, value) {
                        Ok(effect) => self.apply_effect(effect),
                        Err(CpFault::Undefined) => self.undefined_instruction(),
                    }
                }
                Ok(())
            }
            Insn::CpTransfer {
                cp,
                load,
                long,
                crd,
                rn,
                index,
                up,
                offset,
                ..
            } => self.coprocessor_transfer(cp, load, long, crd, rn, index, up, offset),
            Insn::Undefined => {
                // A7.4 and A7.7 occupy spaces reserved by the base A32
                // and T32 decoders. Only the enabled part may claim them.
                #[cfg(feature = "cpu-arm-aprofile-neon")]
                if self.cfg.arch.ext.neon {
                    return self.execute_neon(decoded.raw);
                }
                self.undefined_instruction();
                Ok(())
            }
            _ => self.execute_v6(decoded),
        }
    }

    /// What `BL` and `BLX` leave in `LR`: the next instruction's address,
    /// with bit 0 set in Thumb state so a `BX lr` returns there (A8.8.25).
    ///
    /// Only 32-bit instructions reach here in Thumb state — the 16-bit
    /// `BLX Rm` and the ARMv5T `BL` halves compute their own — so the next
    /// instruction is four bytes on in either state.
    fn link_value(&self) -> u32 {
        let next = self.insn_addr.wrapping_add(4);
        if self.flag(psr::T) { next | 1 } else { next }
    }

    /// Write `CPSR` or the current `SPSR` through an `MSR` field mask.
    fn write_psr(&mut self, spsr: bool, mask: u8, value: u32) {
        if self.cfg.arch.ext.v6 {
            self.write_psr_v6(spsr, mask, value);
            return;
        }
        let mut byte_mask = 0u32;
        if mask & 0b0001 != 0 {
            byte_mask |= 0x0000_00ff;
        }
        if mask & 0b0010 != 0 {
            byte_mask |= 0x0000_ff00;
        }
        if mask & 0b0100 != 0 {
            byte_mask |= 0x00ff_0000;
        }
        if mask & 0b1000 != 0 {
            byte_mask |= 0xff00_0000;
        }
        if spsr {
            if let Some(current) = self.state.regs.spsr() {
                self.state
                    .regs
                    .set_spsr((current & !byte_mask) | (value & byte_mask));
            }
            return;
        }
        // User mode may only touch the flags byte; everything else is silently
        // ignored rather than faulting (ARM ARM A4.1.39).
        if !self.privileged() {
            byte_mask &= 0xff00_0000;
        }
        // The T bit is written like any other bit of the control byte. The
        // architecture warns programmers not to change it this way and calls
        // the result UNPREDICTABLE, but A4.1.39's pseudocode still assigns
        // `CPSR[7:0] = operand[7:0]` wholesale, and hardware takes the write.
        // Filtering it out would be the emulator silently overriding what the
        // guest asked for, which is the worse failure of the two.
        let new = (self.state.regs.cpsr & !byte_mask) | (value & byte_mask);
        self.state.regs.write_cpsr(new);
    }

    /// `MSR` on ARMv6 and later: `CPSRWriteByInstr` and `SPSRWriteByInstr`
    /// with `is_excp_return` false (DDI 0406C B1.3).
    ///
    /// Unlike ARMv5, the mask is no longer whole bytes: the execution-state
    /// bits (`IT`, `J`, `T`) are writable only by an exception return, the
    /// reserved bits 23:20 not at all, and User mode may write `NZCVQ`, `GE`
    /// and `E` and nothing else. The Security Extensions' `SCR.AW`/`SCR.FW`
    /// gates are always open, because this core runs everything Secure.
    fn write_psr_v6(&mut self, spsr: bool, mask: u8, value: u32) {
        if spsr {
            let mut bits = 0u32;
            if mask & 0b1000 != 0 {
                bits |= 0xff00_0000;
            }
            if mask & 0b0100 != 0 {
                bits |= psr::GE;
            }
            if mask & 0b0010 != 0 {
                bits |= 0x0000_ff00;
            }
            if mask & 0b0001 != 0 {
                bits |= 0x0000_00ff;
            }
            if let Some(current) = self.state.regs.spsr() {
                self.state.regs.set_spsr((current & !bits) | (value & bits));
            }
            return;
        }
        let privileged = self.privileged();
        let mut bits = 0u32;
        if mask & 0b1000 != 0 {
            bits |= psr::N | psr::Z | psr::C | psr::V | psr::Q;
        }
        if mask & 0b0100 != 0 {
            bits |= psr::GE;
        }
        if mask & 0b0010 != 0 {
            bits |= psr::E;
            if privileged {
                bits |= psr::A;
            }
        }
        if mask & 0b0001 != 0 && privileged {
            bits |= psr::I | psr::F;
            // A mode the part does not have — including Monitor, which this
            // core does not model — is UNPREDICTABLE; the mode is left as it
            // was rather than banking into nothing.
            if Mode((value & psr::MODE) as u8).is_defined() {
                bits |= psr::MODE;
            }
        }
        let new = (self.state.regs.cpsr & !bits) | (value & bits);
        self.state.regs.write_cpsr(new);
    }

    /// Signed saturating add, setting the sticky `Q` flag on overflow.
    fn saturating_add(&mut self, a: i32, b: i32) -> i32 {
        match a.checked_add(b) {
            Some(v) => v,
            None => {
                self.set_flag(psr::Q, true);
                if a < 0 { i32::MIN } else { i32::MAX }
            }
        }
    }

    /// Signed saturating subtract, setting the sticky `Q` flag on overflow.
    fn saturating_sub(&mut self, a: i32, b: i32) -> i32 {
        match a.checked_sub(b) {
            Some(v) => v,
            None => {
                self.set_flag(psr::Q, true);
                if a < 0 { i32::MIN } else { i32::MAX }
            }
        }
    }

    /// One half of a register, sign-extended.
    fn half_of(value: u32, half: Half) -> i32 {
        match half {
            Half::Bottom => i32::from(value as u16 as i16),
            Half::Top => i32::from((value >> 16) as u16 as i16),
        }
    }

    /// The `SMLA`/`SMUL` family (ARM ARM A10.1).
    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn half_multiply(&mut self, op: HalfMulOp, rd: u8, rn: u8, rm: u8, rs: u8, x: Half, y: Half) {
        let m = self.reg(rm);
        let s = self.reg(rs);
        self.cycle(if op == HalfMulOp::Smlal { 2 } else { 1 });
        match op {
            HalfMulOp::Smul => {
                let product = Exec::half_of(m, x).wrapping_mul(Exec::half_of(s, y));
                self.set_reg(rd, product as u32);
            }
            HalfMulOp::Smla => {
                let product = Exec::half_of(m, x).wrapping_mul(Exec::half_of(s, y));
                let addend = self.reg(rn) as i32;
                // The product cannot overflow; the accumulation can, and that
                // is what Q records. The result still wraps.
                if product.checked_add(addend).is_none() {
                    self.set_flag(psr::Q, true);
                }
                self.set_reg(rd, product.wrapping_add(addend) as u32);
            }
            HalfMulOp::Smulw | HalfMulOp::Smlaw => {
                let wide = i64::from(m as i32) * i64::from(Exec::half_of(s, y));
                let product = (wide >> 16) as i32;
                if op == HalfMulOp::Smulw {
                    self.set_reg(rd, product as u32);
                } else {
                    let addend = self.reg(rn) as i32;
                    if product.checked_add(addend).is_none() {
                        self.set_flag(psr::Q, true);
                    }
                    self.set_reg(rd, product.wrapping_add(addend) as u32);
                }
            }
            HalfMulOp::Smlal => {
                // `rd` is RdHi and `rn` is RdLo for this one encoding.
                let product = i64::from(Exec::half_of(m, x)) * i64::from(Exec::half_of(s, y));
                let acc = ((u64::from(self.reg(rd)) << 32) | u64::from(self.reg(rn))) as i64;
                let result = acc.wrapping_add(product) as u64;
                self.set_reg(rn, result as u32);
                self.set_reg(rd, (result >> 32) as u32);
            }
        }
    }

    /// Addressing mode 2: `LDR`, `STR`, `LDRB`, `STRB`.
    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn load_store(
        &mut self,
        load: bool,
        byte: bool,
        up: bool,
        index: Index,
        rn: u8,
        rd: u8,
        offset: Offset,
    ) -> Ex {
        let base = self.base_reg(rn);
        let delta = self.eval_offset(offset);
        let adjusted = if up {
            base.wrapping_add(delta)
        } else {
            base.wrapping_sub(delta)
        };
        let address = match index {
            Index::Pre { .. } | Index::Unprivileged => adjusted,
            Index::Post { .. } => base,
        };
        // The `T` forms make a privileged access behave as an unprivileged
        // one, which is how a kernel copies from user space safely.
        let privileged = !index.is_unprivileged() && self.privileged();

        if load {
            let value = if byte {
                self.load(address, Width::U8, privileged)?
            } else {
                self.load_word_rotated(address, privileged)?
            };
            self.cycle(1);
            // Writeback first, so a load into the base register wins.
            if index.writes_base() {
                self.set_reg(rn, adjusted);
            }
            if rd & 0xf == 15 {
                // ARMv5: loading the PC is an interworking branch.
                self.branch_exchange(value);
            } else {
                self.set_reg(rd, value);
            }
        } else {
            let value = self.store_value(rd);
            if byte {
                self.store(address, Width::U8, value & 0xff, privileged)?;
            } else {
                self.store_word(address, value, privileged)?;
            }
            if index.writes_base() {
                self.set_reg(rn, adjusted);
            }
        }
        Ok(())
    }

    /// Addressing mode 3: halfword, signed byte and doubleword transfers.
    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn load_store_extra(
        &mut self,
        op: ExtraOp,
        up: bool,
        index: Index,
        rn: u8,
        rd: u8,
        offset: Offset,
    ) -> Ex {
        let base = self.base_reg(rn);
        let delta = self.eval_offset(offset);
        let adjusted = if up {
            base.wrapping_add(delta)
        } else {
            base.wrapping_sub(delta)
        };
        let address = match index {
            Index::Pre { .. } | Index::Unprivileged => adjusted,
            Index::Post { .. } => base,
        };
        // `LDRHT` and friends (v6T2): as for `LDRT`, an unprivileged access
        // from privileged code.
        let privileged = !index.is_unprivileged() && self.privileged();
        match op {
            ExtraOp::Strh => {
                let value = self.store_value(rd);
                self.store_half(address, value, privileged)?;
            }
            ExtraOp::Ldrh => {
                let value = self.load_half_rotated(address, privileged)?;
                self.cycle(1);
                self.finish_extra_load(index, rn, adjusted, rd, value);
                return Ok(());
            }
            ExtraOp::Ldrsb => {
                let value = self.load(address, Width::U8, privileged)?;
                self.cycle(1);
                let value = i32::from(value as u8 as i8) as u32;
                self.finish_extra_load(index, rn, adjusted, rd, value);
                return Ok(());
            }
            ExtraOp::Ldrsh => {
                let value = self.load_signed_half(address, privileged)?;
                self.cycle(1);
                self.finish_extra_load(index, rn, adjusted, rd, value);
                return Ok(());
            }
            ExtraOp::Ldrd => {
                // Rd must be even and must not be R14, whose pair would be the
                // PC; both are UNPREDICTABLE, and refusing is more useful than
                // inventing a meaning.
                if rd & 1 != 0 || rd & 0xf == 14 {
                    self.undefined_instruction();
                    return Ok(());
                }
                let (low, high) = self.load_dual(address, privileged)?;
                if index.writes_base() {
                    self.set_reg(rn, adjusted);
                }
                self.set_reg(rd, low);
                self.set_reg(rd + 1, high);
                return Ok(());
            }
            ExtraOp::Strd => {
                if rd & 1 != 0 || rd & 0xf == 14 {
                    self.undefined_instruction();
                    return Ok(());
                }
                let low = self.reg(rd);
                let high = self.reg(rd + 1);
                self.store_dual(address, low, high, privileged)?;
            }
        }
        if index.writes_base() {
            self.set_reg(rn, adjusted);
        }
        Ok(())
    }

    /// The two word reads of a doubleword load, `LDRD` in either encoding.
    ///
    /// `LDRD` and `STRD` need only word alignment on ARMv7, but they do need
    /// it, whatever `SCTLR.A` says (DDI 0406C A3.2.1): with unaligned support
    /// on, a misaligned address faults here. Without it — ARMv5 — the low
    /// bits are simply not presented to the bus.
    fn load_dual(&mut self, address: u32, privileged: bool) -> Ex<(u32, u32)> {
        if self.unaligned_mode() {
            Exec::require_alignment(address, 4, AccessKind::Read)?;
        }
        let low = self.load(address & !3, Width::U32, privileged)?;
        let high = self.load((address & !3).wrapping_add(4), Width::U32, privileged)?;
        self.cycle(1);
        Ok((low, high))
    }

    /// The store half of [`load_dual`](Exec::load_dual).
    fn store_dual(&mut self, address: u32, low: u32, high: u32, privileged: bool) -> Ex {
        if self.unaligned_mode() {
            Exec::require_alignment(address, 4, AccessKind::Write)?;
        }
        self.store(address & !3, Width::U32, low, privileged)?;
        self.store((address & !3).wrapping_add(4), Width::U32, high, privileged)
    }

    /// The tail every addressing-mode-3 load shares.
    fn finish_extra_load(&mut self, index: Index, rn: u8, adjusted: u32, rd: u8, value: u32) {
        if index.writes_base() {
            self.set_reg(rn, adjusted);
        }
        if rd & 0xf == 15 {
            // Not an interworking branch: ARMv5 made *word* loads into `R15`
            // interwork (ARM ARM A4.1.23), and a halfword or signed byte
            // cannot carry an address, so the case stays UNPREDICTABLE and the
            // hardware simply branches. The corpus agrees.
            self.branch_to(value);
        } else {
            self.set_reg(rd, value);
        }
    }

    /// Addressing mode 4: `LDM` and `STM`.
    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    #[allow(clippy::too_many_lines)]
    fn block_transfer(
        &mut self,
        load: bool,
        before: bool,
        up: bool,
        user: bool,
        writeback: bool,
        rn: u8,
        list: u16,
    ) -> Ex {
        let base = self.reg(rn);
        let count = list.count_ones();
        // An empty register list is UNPREDICTABLE in ARMv5. The ARM7TDMI
        // transfers R15 alone and moves the base by 0x40, which is what the
        // one public conformance corpus expects, so that is what we do.
        let (effective_list, span) = if count == 0 {
            (0x8000u16, 0x40u32)
        } else {
            (list, count * 4)
        };
        let (start, writeback_value) = match (before, up) {
            (false, true) => (base, base.wrapping_add(span)),
            (true, true) => (base.wrapping_add(4), base.wrapping_add(span)),
            (false, false) => (
                base.wrapping_sub(span).wrapping_add(4),
                base.wrapping_sub(span),
            ),
            (true, false) => (base.wrapping_sub(span), base.wrapping_sub(span)),
        };

        // With unaligned support on, a block transfer still needs a word
        // address, and says so with an alignment fault rather than ignoring
        // the low bits as ARMv5 did (DDI 0406C A3.2.1).
        if self.unaligned_mode() {
            let kind = if load {
                AccessKind::Read
            } else {
                AccessKind::Write
            };
            Exec::require_alignment(start, 4, kind)?;
        }

        let loads_pc = load && effective_list & 0x8000 != 0;
        // The S bit means "the user-mode bank" unless this is an LDM that
        // restores the PC, in which case it means "and restore CPSR from
        // SPSR" (ARM ARM A4.1.20, A4.1.21).
        let user_bank = user && !loads_pc;
        let privileged = self.privileged();

        if load && writeback {
            // Writeback before the loads, so a list containing the base ends
            // up holding the loaded value rather than the new base.
            self.write_base(rn, writeback_value, user_bank);
        }
        // Whether the base writeback has already overwritten `R15`. If it
        // has, a store of `R15` writes what the register now *holds* — the new
        // base — rather than the pipelined `PC + 12` that an untouched `R15`
        // would contribute.
        let mut pc_overwritten = false;
        if !load && writeback {
            // For a store, the base is written back after the first transfer
            // unless it is the lowest register in the list — that is the one
            // case where hardware stores the original value.
            let lowest = effective_list.trailing_zeros();
            if effective_list & (1 << (rn & 0xf)) != 0 && u32::from(rn & 0xf) != lowest {
                self.write_base(rn, writeback_value, user_bank);
                pc_overwritten = rn & 0xf == 15;
            }
        }

        let mut address = start;
        for index in 0u8..16 {
            if effective_list & (1 << index) == 0 {
                continue;
            }
            // The base of a block transfer is forced word-aligned: bits
            // [1:0] are ignored on the bus and, unlike `LDR`, no rotation is
            // applied (ARM ARM A5.4.1).
            let word = address & !3;
            if load {
                let value = self.load(word, Width::U32, privileged)?;
                if user_bank {
                    self.state.regs.set_reg_in_mode(Mode::USER, index, value);
                } else if index == 15 {
                    if user {
                        // `LDM ... {pc}^`: the exception return.
                        self.return_from_exception(value);
                    } else {
                        self.branch_exchange(value);
                    }
                } else {
                    self.set_reg(index, value);
                }
            } else {
                // `R15` is not a banked register, so the `S` bit's
                // redirection does not apply to it — and the
                // implementation-defined store-of-`R15` offset still does.
                let value = if index == 15 {
                    if pc_overwritten {
                        self.reg(15)
                    } else {
                        self.store_value(index)
                    }
                } else if user_bank {
                    self.state.regs.reg_in_mode(Mode::USER, index)
                } else {
                    self.reg(index)
                };
                self.store(word, Width::U32, value, privileged)?;
            }
            address = address.wrapping_add(4);
        }
        if load {
            self.cycle(1);
        }
        if !load && writeback {
            self.write_base(rn, writeback_value, user_bank);
        }
        Ok(())
    }

    /// Write a block transfer's base register back.
    ///
    /// With the `S` bit set and `R15` absent from the list, the base is *read*
    /// from the current mode's bank but *written back* to the User one — as if
    /// the S bit forced the register file's write port over and left the read
    /// port alone. Combining `S` with writeback is UNPREDICTABLE (ARM ARM
    /// A5.4.6); this is what an ARM7TDMI does, and every one of the corpus's
    /// vectors for the case agrees.
    fn write_base(&mut self, rn: u8, value: u32, user_bank: bool) {
        // `R15` has no User bank to redirect to, and writing it is a branch
        // however it was reached.
        if user_bank && rn & 0xf != 15 {
            self.state.regs.set_reg_in_mode(Mode::USER, rn, value);
        } else {
            self.set_reg(rn, value);
        }
    }

    // -----------------------------------------------------------------
    // Coprocessors
    // -----------------------------------------------------------------

    fn coprocessor(&self, cp: u8) -> Option<&Arc<dyn Coprocessor>> {
        self.coprocessors.get((cp & 0xf) as usize)?.as_ref()
    }

    fn apply_effect(&mut self, effect: CpEffect) {
        if effect.halt {
            self.state.halted = true;
        }
    }

    fn undefined_instruction(&mut self) {
        self.undefined_with(fault_detail::UNDEFINED);
    }

    /// The Undefined Instruction exception a floating-point instruction
    /// takes because the unit is switched off — `CPACR` denies `cp10`/`cp11`
    /// or `FPEXC.EN` is clear (DDI 0406C, "Enabling Advanced SIMD and
    /// floating-point support"). To the guest it is the same exception; an
    /// exit tells the two apart, because "this thread touched the FPU" is
    /// the event a lazy floating-point context switch is built on.
    #[cfg_attr(not(feature = "cpu-arm-aprofile-vfp"), allow(dead_code))]
    fn fp_access_denied(&mut self) {
        self.undefined_with(fault_detail::UNDEFINED | fault_detail::FP_ACCESS);
    }

    /// Take an Undefined Instruction exception, or leave the core with a
    /// [`ExitReason::FAULT`] carrying `detail` and no address.
    fn undefined_with(&mut self, detail: u64) {
        if self.exits.contains(ExitReason::FAULT) {
            let exit = Exit::new(ExitReason::FAULT, u64::from(self.insn_addr), self.insn_len)
                .with_detail(detail);
            self.exit_at_instruction(exit);
            return;
        }
        let lr = self
            .insn_addr
            .wrapping_add(if self.flag(psr::T) { 2 } else { 4 });
        self.take_exception(Exception::Undefined, lr);
    }

    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn coprocessor_register(
        &mut self,
        cp: u8,
        load: bool,
        opc1: u8,
        rd: u8,
        crn: u8,
        crm: u8,
        opc2: u8,
    ) {
        let op = CpOp {
            cp,
            opc1,
            crd: 0,
            crn,
            crm,
            opc2,
            privileged: self.privileged(),
        };
        if cp == 15 && crn == 14 && self.state.timer.is_some() {
            let value = (!load).then(|| self.reg(rd));
            let timer = self.state.timer.as_mut().expect("timer present");
            match timer.single(self.state.cycles, self.counter, op, value) {
                Ok(v) if load && rd == 15 => {
                    self.state.regs.cpsr = (self.state.regs.cpsr & 0x0fff_ffff) | (v & 0xf000_0000)
                }
                Ok(v) if load => self.set_reg(rd, v),
                Ok(_) => {}
                Err(CpFault::Undefined) => self.undefined_instruction(),
            }
            return;
        }
        let Some(coprocessor) = self.coprocessor(cp).cloned() else {
            self.undefined_instruction();
            return;
        };
        coprocessor.observe_cycles(self.state.cycles);
        if load {
            match coprocessor.mrc(op) {
                Ok(value) => {
                    if rd & 0xf == 15 {
                        // `MRC` to R15 loads the flags, not the PC
                        // (ARM ARM A4.1.32).
                        let flags = value & 0xf000_0000;
                        self.state.regs.cpsr = (self.state.regs.cpsr & 0x0fff_ffff) | flags;
                    } else {
                        self.set_reg(rd, value);
                    }
                }
                Err(CpFault::Undefined) => self.undefined_instruction(),
            }
        } else {
            let value = self.reg(rd);
            // The coprocessor gets the table walker's view of memory, because
            // an ARMv7 CP15's address-translation operations walk the tables
            // from an `MCR`; the reads they make are charged like a walk's.
            let walker = Walker {
                space: self.space,
                attrs: self.attrs.with_privileged(true),
                endian: self.cfg.endian,
                reads: Cell::new(0),
            };
            let result = coprocessor.mcr_with(op, value, &walker);
            self.cycle(u64::from(walker.reads.get()));
            match result {
                Ok(effect) => self.apply_effect(effect),
                Err(CpFault::Undefined) => self.undefined_instruction(),
            }
        }
    }

    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn coprocessor_transfer(
        &mut self,
        cp: u8,
        load: bool,
        long: bool,
        crd: u8,
        rn: u8,
        index: Index,
        up: bool,
        offset: u8,
    ) -> Ex {
        let transfer = CpTransfer {
            cp,
            crd,
            long,
            option: offset,
        };
        let Some(coprocessor) = self.coprocessor(cp).cloned() else {
            self.undefined_instruction();
            return Ok(());
        };
        let Ok(words) = coprocessor.transfer_len(transfer) else {
            self.undefined_instruction();
            return Ok(());
        };
        let base = self.base_reg(rn);
        let delta = u32::from(offset) * 4;
        let adjusted = if up {
            base.wrapping_add(delta)
        } else {
            base.wrapping_sub(delta)
        };
        let mut address = match index {
            Index::Pre { .. } | Index::Unprivileged => adjusted,
            Index::Post { .. } => base,
        };
        let privileged = self.privileged();
        for word in 0..words {
            if load {
                let value = self.load(address, Width::U32, privileged)?;
                if coprocessor.write_word(transfer, word, value).is_err() {
                    self.undefined_instruction();
                    return Ok(());
                }
            } else {
                let Ok(value) = coprocessor.read_word(transfer, word) else {
                    self.undefined_instruction();
                    return Ok(());
                };
                self.store(address, Width::U32, value, privileged)?;
            }
            address = address.wrapping_add(4);
        }
        if index.writes_base() {
            self.set_reg(rn, adjusted);
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Thumb state
    // -----------------------------------------------------------------

    fn step_thumb(&mut self) {
        let pc = self.state.regs.r[15];
        self.insn_addr = pc;
        self.branched = false;
        self.it_done = false;
        // In Thumb state R15 reads as the instruction's address plus four,
        // for either width (DDI 0406C A2.3.1).
        self.state.regs.r[15] = pc.wrapping_add(4);

        let half = match self.fetch(pc, Width::U16) {
            Ok(w) => w as u16,
            Err(abort) => {
                self.take_abort(abort);
                return;
            }
        };
        self.insn_len = 2;
        let arch = self.cfg.arch;
        // Empty on a part without Thumb-2, so everything below is the ARMv5T
        // path there.
        let it = self.itstate();
        let len = if arch.ext.thumb2 && super::thumb2::is_32bit(half) {
            // The second halfword is fetched as part of the same
            // instruction: a fault on it is a Prefetch Abort on this one,
            // with the faulting address in `IFAR` (DDI 0406C B3.12.3).
            self.insn_len = 4;
            let second = match self.fetch(pc.wrapping_add(2), Width::U16) {
                Ok(w) => w as u16,
                Err(abort) => {
                    self.take_abort(abort);
                    return;
                }
            };
            let decoded = self
                .derived
                .thumb2
                .get((u32::from(half) << 16) | u32::from(second), || {
                    super::thumb2::decode_for(&arch, half, second)
                });
            let passes = if it.in_block() {
                self.it_condition_passes(it.cond())
            } else {
                decoded.passes(self.state.regs.cpsr)
            };
            if passes && !self.execute_or_abort(decoded, pc) {
                return;
            }
            4
        } else {
            // Not memoized: a 16-bit Thumb decode is one small match, and
            // looking the halfword up cost more than doing it again
            // (`arm32_dispatch`'s `thumb-alu` ran 11% slower with a memo).
            let insn = super::thumb::decode_for(&arch, half);
            // `BKPT` executes whatever the block's condition (A8.8.24).
            let passes = !it.in_block()
                || matches!(insn, Thumb::Bkpt { .. })
                || self.it_condition_passes(it.cond());
            if passes && let Err(abort) = self.execute_thumb(insn, it.in_block()) {
                self.state.regs.r[15] = pc;
                self.take_abort(abort);
                return;
            }
            2
        };
        // `ITAdvance()` after every instruction of a block, executed or
        // skipped, unless this one settled the state itself.
        if it.in_block() && !self.it_done {
            self.set_itstate(it.advance());
        }
        if !self.branched {
            self.state.regs.r[15] = pc.wrapping_add(len);
        }
    }

    /// Save the general registers where a 16-bit instruction can make a
    /// partial update before an abort (see `execute_or_abort`). A single
    /// load commits after the access, and a single store writes no register.
    /// Keep the common ARM executor covered regardless of the encoding.
    fn thumb_restartable(&mut self, execute: impl FnOnce(&mut Self) -> Ex) -> Ex {
        let saved = self.state.regs.r;
        let result = execute(self);
        if result.is_err() {
            self.state.regs.r = saved;
        }
        result
    }

    /// Execute one 16-bit Thumb instruction whose condition has passed.
    ///
    /// `in_it` is `InITBlock()`: inside a block the encodings that set the
    /// flags outside one do not (A8.8's 16-bit encodings, `setflags =
    /// !InITBlock()`). `CMP`, `CMN` and `TST` exist only for their flags and
    /// set them regardless.
    #[allow(clippy::too_many_lines)] // One arm per format; splitting it hides the table.
    fn execute_thumb(&mut self, insn: Thumb, in_it: bool) -> Ex {
        let carry_in = self.flag(psr::C);
        let setflags = !in_it;
        match insn {
            Thumb::ShiftImm { ty, rd, rm, imm } => {
                let value = self.reg(rm);
                let (result, c) = Exec::shift_immediate(ty, value, imm, carry_in);
                self.set_reg(rd, result);
                if setflags {
                    self.set_nz(result);
                    self.set_flag(psr::C, c);
                }
                Ok(())
            }
            Thumb::AddSub {
                sub,
                rd,
                rn,
                operand,
            } => {
                let a = self.reg(rn);
                let b = match operand {
                    SmallOperand::Reg(r) => self.reg(r),
                    SmallOperand::Imm(i) => u32::from(i),
                };
                let op = if sub { DpOp::Sub } else { DpOp::Add };
                let (result, c, v) = Exec::alu(op, a, b, carry_in, carry_in, self.flag(psr::V));
                self.set_reg(rd, result);
                if setflags {
                    self.commit_flags(result, c, v);
                }
                Ok(())
            }
            Thumb::AluImm { op, rd, imm } => {
                let a = self.reg(rd);
                let b = u32::from(imm);
                let v_in = self.flag(psr::V);
                let (result, c, v) = match op {
                    ImmOp::Mov => Exec::alu(DpOp::Mov, 0, b, carry_in, carry_in, v_in),
                    ImmOp::Cmp => Exec::alu(DpOp::Cmp, a, b, carry_in, carry_in, v_in),
                    ImmOp::Add => Exec::alu(DpOp::Add, a, b, carry_in, carry_in, v_in),
                    ImmOp::Sub => Exec::alu(DpOp::Sub, a, b, carry_in, carry_in, v_in),
                };
                if op != ImmOp::Cmp {
                    self.set_reg(rd, result);
                }
                if op == ImmOp::Mov {
                    // `MOV Rd, #imm8` sets only N and Z; there is no shifter
                    // in this encoding to produce a carry.
                    if setflags {
                        self.set_nz(result);
                    }
                } else if setflags || op == ImmOp::Cmp {
                    self.commit_flags(result, c, v);
                }
                Ok(())
            }
            Thumb::Alu { op, rd, rm } => {
                self.thumb_alu(op, rd, rm, carry_in, setflags);
                Ok(())
            }
            Thumb::HiReg { op, rd, rm } => {
                let a = self.reg(rd);
                let b = self.reg(rm);
                match op {
                    HiOp::Add => {
                        let result = a.wrapping_add(b);
                        if rd & 0xf == 15 {
                            self.branch_to(result);
                        } else {
                            self.set_reg(rd, result);
                        }
                    }
                    HiOp::Cmp => {
                        let (result, c, v) =
                            Exec::alu(DpOp::Cmp, a, b, carry_in, carry_in, self.flag(psr::V));
                        self.commit_flags(result, c, v);
                    }
                    HiOp::Mov => {
                        if rd & 0xf == 15 {
                            self.branch_to(b);
                        } else {
                            self.set_reg(rd, b);
                        }
                    }
                }
                Ok(())
            }
            Thumb::BranchExchange { link, rm } => {
                let target = self.reg(rm);
                if link {
                    // `BLX Rm` returns to the halfword after this one, with
                    // bit 0 set so the return is to Thumb (ARM ARM A7.1.12).
                    self.state.regs.r[14] = self.insn_addr.wrapping_add(2) | 1;
                }
                self.branch_exchange(target);
                Ok(())
            }
            Thumb::LoadLiteral { rd, imm } => {
                // The literal pool is word-aligned relative to PC + 4, which
                // is why bit 1 of the address is dropped.
                let address = (self.state.regs.r[15] & !3).wrapping_add(u32::from(imm) * 4);
                let privileged = self.privileged();
                let value = self.load(address, Width::U32, privileged)?;
                self.cycle(1);
                self.set_reg(rd, value);
                Ok(())
            }
            Thumb::MemReg { op, rd, rn, rm } => {
                let address = self.reg(rn).wrapping_add(self.reg(rm));
                self.thumb_mem_reg(op, rd, address)
            }
            Thumb::MemImm {
                load,
                size,
                rd,
                rn,
                imm,
            } => {
                let address = self.reg(rn).wrapping_add(u32::from(imm) * size.bytes());
                self.thumb_mem_sized(load, size, rd, address)
            }
            Thumb::MemStack { load, rd, imm } => {
                let address = self.reg(13).wrapping_add(u32::from(imm) * 4);
                self.thumb_mem_sized(load, MemSize::Word, rd, address)
            }
            Thumb::AddPcSp { sp, rd, imm } => {
                let base = if sp {
                    self.reg(13)
                } else {
                    self.state.regs.r[15] & !3
                };
                self.set_reg(rd, base.wrapping_add(u32::from(imm) * 4));
                Ok(())
            }
            Thumb::AdjustStack { sub, imm } => {
                let delta = u32::from(imm) * 4;
                let sp = self.reg(13);
                self.set_reg(
                    13,
                    if sub {
                        sp.wrapping_sub(delta)
                    } else {
                        sp.wrapping_add(delta)
                    },
                );
                Ok(())
            }
            Thumb::PushPop { load, extra, list } => {
                let mut full = u16::from(list);
                if extra {
                    full |= if load { 0x8000 } else { 0x4000 };
                }
                // PUSH is STMDB sp!, POP is LDMIA sp!.
                self.thumb_restartable(|cpu| {
                    cpu.block_transfer(load, !load, load, false, true, 13, full)
                })
            }
            Thumb::BlockTransfer { load, rn, list } => self.thumb_restartable(|cpu| {
                cpu.block_transfer(load, false, true, false, true, rn, u16::from(list))
            }),
            Thumb::BranchCond { cond, offset } => {
                if cond.passes(self.state.regs.cpsr) {
                    let target = self.state.regs.r[15].wrapping_add(offset as u32);
                    self.branch_to(target);
                }
                Ok(())
            }
            Thumb::Swi { imm } => {
                self.state.last_swi = u32::from(imm);
                // `TakeSVCException` advances the IT state *before* saving
                // it: the return is to the next instruction, which must run
                // under its own condition (DDI 0406C B1.9.9).
                if in_it {
                    let it = self.itstate().advance();
                    self.set_itstate(it);
                }
                if self.svc_exits(u32::from(imm)) {
                    // Advanced above already; the step must not do it twice.
                    self.it_done = true;
                    return Ok(());
                }
                let lr = self.insn_addr.wrapping_add(2);
                self.take_exception(Exception::Swi, lr);
                Ok(())
            }
            Thumb::Bkpt { imm } => {
                self.breakpoint(u16::from(imm));
                Ok(())
            }
            Thumb::Branch { offset } => {
                let target = self.state.regs.r[15].wrapping_add(offset as u32);
                self.branch_to(target);
                Ok(())
            }
            Thumb::BranchLinkPrefix { offset } => {
                self.state.regs.r[14] = self.state.regs.r[15].wrapping_add(offset as u32);
                Ok(())
            }
            Thumb::BranchLinkSuffix { exchange, offset } => {
                let target = self.state.regs.r[14].wrapping_add(offset);
                self.state.regs.r[14] = self.insn_addr.wrapping_add(2) | 1;
                if exchange {
                    self.set_flag(psr::T, false);
                    self.state.regs.r[15] = target & !3;
                } else {
                    self.state.regs.r[15] = target & !1;
                }
                self.branched = true;
                self.cycle(2);
                Ok(())
            }
            Thumb::Undefined => {
                self.undefined_instruction();
                Ok(())
            }
            Thumb::CompareBranch {
                nonzero,
                rn,
                offset,
            } => {
                if (self.reg(rn) == 0) != nonzero {
                    let target = self.state.regs.r[15].wrapping_add(u32::from(offset));
                    self.branch_to(target);
                }
                Ok(())
            }
            Thumb::It { firstcond, mask } => {
                // `ITSTATE.IT<7:0> = firstcond:mask` (A8.8.54). The next
                // instruction is the block's first, so this one does not
                // advance it.
                self.set_itstate(ItState::from_it(firstcond, mask));
                self.it_done = true;
                Ok(())
            }
            Thumb::Common(insn) => self.thumb_restartable(|cpu| {
                cpu.execute_insn(Decoded {
                    raw: 0,
                    cond: Cond::AL,
                    insn,
                })
            }),
        }
    }

    /// Format 4, the register-to-register ALU. Every operation sets the flags
    /// outside an `IT` block; inside one only the three compares do.
    fn thumb_alu(&mut self, op: AluOp, rd: u8, rm: u8, carry_in: bool, setflags: bool) {
        let a = self.reg(rd);
        let b = self.reg(rm);
        let v_in = self.flag(psr::V);
        let dp = |op| Exec::alu(op, a, b, carry_in, carry_in, v_in);
        let (result, c, v, writes) = match op {
            AluOp::And => (dp(DpOp::And).0, carry_in, v_in, true),
            AluOp::Eor => (dp(DpOp::Eor).0, carry_in, v_in, true),
            AluOp::Adc => {
                let (r, c, v) = dp(DpOp::Adc);
                (r, c, v, true)
            }
            AluOp::Sbc => {
                let (r, c, v) = dp(DpOp::Sbc);
                (r, c, v, true)
            }
            AluOp::Tst => (dp(DpOp::And).0, carry_in, v_in, false),
            AluOp::Cmp => {
                let (r, c, v) = dp(DpOp::Cmp);
                (r, c, v, false)
            }
            AluOp::Cmn => {
                let (r, c, v) = dp(DpOp::Cmn);
                (r, c, v, false)
            }
            AluOp::Orr => (dp(DpOp::Orr).0, carry_in, v_in, true),
            AluOp::Bic => (dp(DpOp::Bic).0, carry_in, v_in, true),
            AluOp::Mvn => (dp(DpOp::Mvn).0, carry_in, v_in, true),
            // `NEG Rd, Rm` is `RSB Rd, Rm, #0` — note the operand order.
            AluOp::Neg => {
                let (r, c, v) = Exec::alu(DpOp::Rsb, b, 0, carry_in, carry_in, v_in);
                (r, c, v, true)
            }
            AluOp::Mul => {
                self.cycle(Exec::multiply_cycles(a, true));
                (a.wrapping_mul(b), carry_in, v_in, true)
            }
            AluOp::Lsl | AluOp::Lsr | AluOp::Asr | AluOp::Ror => {
                self.cycle(1);
                let ty = match op {
                    AluOp::Lsl => ShiftType::Lsl,
                    AluOp::Lsr => ShiftType::Lsr,
                    AluOp::Asr => ShiftType::Asr,
                    _ => ShiftType::Ror,
                };
                let (r, c) = Exec::shift_register(ty, a, b, carry_in);
                (r, c, v_in, true)
            }
        };
        if writes {
            self.set_reg(rd, result);
        }
        if setflags || !writes {
            self.commit_flags(result, c, v);
        }
    }

    /// Thumb formats 7 and 8: the eight register-offset accesses.
    fn thumb_mem_reg(&mut self, op: MemRegOp, rd: u8, address: u32) -> Ex {
        let privileged = self.privileged();
        if op.is_load() {
            let value = match op {
                MemRegOp::Ldr => self.load_word_rotated(address, privileged)?,
                MemRegOp::Ldrb => self.load(address, Width::U8, privileged)?,
                MemRegOp::Ldrh => self.load_half_rotated(address, privileged)?,
                MemRegOp::Ldrsb => {
                    let v = self.load(address, Width::U8, privileged)?;
                    i32::from(v as u8 as i8) as u32
                }
                _ => self.load_signed_half(address, privileged)?,
            };
            self.cycle(1);
            self.set_reg(rd, value);
        } else {
            let value = self.reg(rd);
            match op {
                MemRegOp::Strb => self.store(address, Width::U8, value & 0xff, privileged)?,
                MemRegOp::Strh => self.store_half(address, value, privileged)?,
                _ => self.store_word(address, value, privileged)?,
            }
        }
        Ok(())
    }

    /// Thumb formats 9, 10 and 11: the scaled-immediate accesses.
    fn thumb_mem_sized(&mut self, load: bool, size: MemSize, rd: u8, address: u32) -> Ex {
        let privileged = self.privileged();
        if load {
            let value = match size {
                MemSize::Byte => self.load(address, Width::U8, privileged)?,
                MemSize::Half => self.load_half_rotated(address, privileged)?,
                MemSize::Word => self.load_word_rotated(address, privileged)?,
            };
            self.cycle(1);
            self.set_reg(rd, value);
        } else {
            let value = self.reg(rd);
            match size {
                MemSize::Byte => self.store(address, Width::U8, value & 0xff, privileged)?,
                MemSize::Half => self.store_half(address, value, privileged)?,
                MemSize::Word => self.store_word(address, value, privileged)?,
            }
        }
        Ok(())
    }
}

/// Reverse the bytes of the low `width` of `value`.
#[inline]
const fn swap_width(width: Width, value: u32) -> u32 {
    match width {
        Width::U8 => value,
        Width::U16 => (value as u16).swap_bytes() as u32,
        _ => value.swap_bytes(),
    }
}
