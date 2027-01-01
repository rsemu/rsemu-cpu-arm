//! The A64 interpreter.
//!
//! # One cycle is one bus access
//!
//! Arm does not architecturally define instruction timing — it is a property
//! of a particular implementation's pipeline, not of the ISA — so there is no
//! cycle table here and no counter that ticks independently of the bus. What
//! this interpreter counts is **accesses**: the instruction fetch is one, each
//! translation-table descriptor read during a walk is one, and each load or
//! store is one. That is a fact about the machine being modelled rather than
//! an invention, and it is the accounting `ROADMAP.md` §6 asks for.
//!
//! # Where the interpreter dispatches on a format rather than an operation
//!
//! The load/store families are dispatched by [`isa::Fmt`]: the addressing mode
//! is the format, and what the access *does* comes from
//! [`isa::ls_access`] reading the `size` and `opc` fields. Everything else
//! dispatches on [`isa::Op`]. See `isa.rs` for why the table still names every
//! instruction.
//!
//! # Sources
//!
//! *Arm Architecture Reference Manual for A-profile architecture* (DDI 0487).
//! Citations sit next to the rules they justify — the `SP`/`XZR` distinction,
//! the flag rules, the exception-vector offsets, the `SPSR_EL1` layout, the
//! interrupt-masking rule at a lower exception level, and the divide-by-zero
//! result. No emulator source of any licence was consulted (`ROADMAP.md` §1).

use alloc::sync::Arc;

use rsemu_core::exec::observe::MemAccessKind;
use rsemu_core::exec::{Access as ExitAccess, Exit, ExitMask, ExitReason};
use rsemu_core::sched::{Stops, TickCursor};
use rsemu_core::space::{AccessPurpose, AddressSpace, BusLockGuard, MemAttrs, MonitorSlot};
use rsemu_core::sync;
use rsemu_core::value::Width;
use rsemu_float::{Env, Flags, Round};

use super::fp;
use super::isa::{self, Fmt, LsAccess, Nzcv, Op, ShiftKind};
use super::mmu::{self, Access, Tlb};
use super::pac::{self, Key};
use super::psci;
use super::simd::{self, Arrangement, FpCmp};
use super::sysreg::{self, El, SysReg, SysRegs, VectorKind, cntctl, daif, ec, sctlr};
use super::{Config, Lines, PowerRequest};

/// What a `CNT{P,V}_TVAL_EL0` read reports: the comparator minus the count,
/// truncated to 32 bits.
///
/// DDI 0487 D11.2.5 defines `TimerValue` as a **signed 32-bit** countdown, so
/// a deadline more than 2³¹ counts away reads as a negative number rather than
/// as a large positive one. That is why Linux's `arch_timer` writes `TVAL`
/// with a delta it knows is small and reads `CVAL` when it wants the truth.
#[inline]
const fn tval_of(cval: u64, count: u64) -> u64 {
    cval.wrapping_sub(count) & 0xffff_ffff
}

/// What a `CNT{P,V}_TVAL_EL0` write means: `CVAL = count + SignExtend(TVAL)`.
///
/// The sign extension is the half an implementation forgets. `TVAL = -1` is a
/// deadline one count in the *past* — which a driver writes deliberately, to
/// make a timer fire at once — and zero-extending it instead would put the
/// deadline four billion counts into the future and hang the guest.
#[inline]
const fn cval_of(tval: u64, count: u64) -> u64 {
    count.wrapping_add(((tval as u32) as i32) as i64 as u64)
}

/// An exception the current instruction raised.
///
/// Carries the syndrome the handler will read, because that value is decided
/// where the fault happens — a data abort reports the faulting address and the
/// direction, an `SVC` reports its immediate — and reconstructing it later is
/// how the two drift apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Trap {
    /// `ESR_ELx.EC`.
    ec: u64,
    /// `ESR_ELx.ISS`.
    iss: u64,
    /// The value for `FAR_EL1`, when the exception has a faulting address.
    far: Option<u64>,
    /// Whether the preferred return address is the *next* instruction.
    ///
    /// DDI 0487 D1.10.1: an `SVC` returns past itself, while a fault
    /// re-executes the instruction that took it. `BRK` is the third case and
    /// returns *to* itself, which is what makes a debugger able to step past
    /// it deliberately.
    advance: bool,
}

impl Trap {
    /// An `UNDEFINED` instruction: exception class "unknown reason", no
    /// syndrome, and a return that re-executes.
    const fn undefined() -> Trap {
        Trap {
            ec: ec::UNKNOWN,
            iss: 0,
            far: None,
            advance: false,
        }
    }

    /// A data abort at the current level with no more specific syndrome.
    ///
    /// The fallback the translated engine's fault path needs to be total.
    /// Never reached in practice — `IrHost::load` and `IrHost::store` both
    /// record the trap they raised, and a fault can come from nowhere else —
    /// and it exists so that path has an answer rather than an `unwrap`.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) const fn data_abort_at(far: u64) -> Trap {
        Trap {
            ec: ec::DABT_SAME,
            iss: 0,
            far: Some(far),
            advance: false,
        }
    }
}

/// What the matching store-exclusive must still find in RAM. Pair
/// elements are in address order, independent of their register numbers.
#[derive(Debug, Clone, Copy)]
enum ExclusiveValue {
    Single(u64),
    Pair([u64; 2]),
}

/// The architectural state of one core.
///
/// Split from the device wrapper because the interrupt *lines* live outside
/// the execution lock, and because the TLB beside it is derived state a
/// snapshot must not carry.
#[derive(Debug, Clone)]
pub(super) struct State {
    /// `X0`-`X30`. `X31` is not a register: it is `XZR` or `SP` depending on
    /// the encoding, which is why the file has 31 entries rather than 32 —
    /// a 32nd slot is exactly the place a stray `SP` write would land
    /// unnoticed.
    pub x: [u64; 31],
    /// `V0`-`V31`, the SIMD&FP register file.
    ///
    /// All thirty-two are real registers, unlike the general file: A64 spells
    /// `SP` and `XZR` in the *general* encodings only, so there is no `V31`
    /// that means something else.
    pub v: fp::Vregs,
    /// The program counter.
    pub pc: u64,
    /// `PSTATE` and the system registers.
    pub sys: SysRegs,
    /// The **virtual** address the *local* exclusive monitor is watching, in
    /// 16-byte granules.
    ///
    /// DDI 0487 B2.9 gives a PE two monitors, not one: this is the local one,
    /// and the other is this core's slot in the space's
    /// [`ExclusiveMonitor`](rsemu_core::space::ExclusiveMonitor), which
    /// carries the same reservation keyed by its *physical* granule so that a
    /// store by another observer can clear it. A `STXR` has to pass both.
    ///
    /// Virtual here and physical there on purpose: this field is what the
    /// snapshot carries and what the `STXR` compares, neither of which
    /// involves a translation. See the monitor's module docs for why the
    /// shared half is deliberately not serialized.
    pub exclusive: Option<u64>,
    /// Address, transfer size and unextended data from the load-exclusive.
    /// Derived like the global claim, which is cleared on restore.
    exclusive_value: Option<(u64, u64, ExclusiveValue)>,
    /// Bus accesses since reset.
    pub cycles: u64,
    /// Cycles already executed past the last budget, owed to the next one.
    pub debt: u64,
    /// Whether a `WFI` is stalling the core.
    pub wfi: bool,
    /// How many accesses the address space refused.
    pub faults: u64,
    /// The generic timer's outputs and the cycles they hold for. Derived:
    /// see [`TimerHeld`].
    pub(super) timer_held: ::core::cell::Cell<TimerHeld>,
}

/// Both timer outputs and the cycles they hold for: `levels` is what
/// [`SysRegs::timer_levels`] answers at every cycle count `c` with
/// `c - from < span`.
///
/// The core asks whether a comparator is asserting before every instruction
/// and publishes both outputs after it, and the answer is a division of the
/// cycle count by the board's `cntdiv` and two signed comparisons. Between
/// two register writes it changes only where the count crosses a comparator
/// ([`SysRegs::timer_edge`]), so it is kept with that next event and worked
/// out again only past it or after a write.
///
/// What writes a comparator or its control is an `MSR`
/// (`Exec::write_sysreg`), [`Cpu::set_sysregs`](super::Cpu::set_sysregs)
/// and a state built afresh (reset, a restored snapshot), and each empties
/// this. A debug build also keeps the four registers the levels were worked
/// out from and checks them at every use, so a write added without the
/// emptying fails the tests rather than delaying an interrupt.
///
/// Derived state: never saved.
#[derive(Debug, Clone, Copy)]
pub(super) struct TimerHeld {
    from: u64,
    span: u64,
    levels: u64,
    /// `CNTP_CTL`, `CNTP_CVAL`, `CNTV_CTL`, `CNTV_CVAL` when it was filled.
    #[cfg(debug_assertions)]
    key: [u64; 4],
}

impl TimerHeld {
    /// The outputs at `cycles`, if they are still held there.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn at(&self, cycles: u64) -> Option<u64> {
        (cycles.wrapping_sub(self.from) < self.span).then_some(self.levels)
    }

    /// Holds for no cycle: the next question computes.
    pub(super) const NONE: TimerHeld = TimerHeld {
        from: 0,
        span: 0,
        levels: 0,
        #[cfg(debug_assertions)]
        key: [0; 4],
    };
}

impl State {
    /// Forget the load as well as its address. A new address space can
    /// have no monitor slot available to reject an old local claim.
    pub(super) fn clear_local_reservation(&mut self) {
        self.exclusive = None;
        self.exclusive_value = None;
    }

    /// The reset state for a given configuration.
    pub(super) fn new(cfg: &Config) -> State {
        let mut sys = SysRegs::new();
        // `CNTFRQ_EL0` is architecturally UNKNOWN at reset and firmware writes
        // it. The board says what its firmware would have written, so a guest
        // that skips that step still reads the truth here — which is a
        // kindness real silicon does not extend, and the reason
        // `tests/a64/timer.rs` programs it anyway.
        // Masked, because `CNTFRQ_EL0` is a 32-bit field and a guest writing
        // it back must get the value it read. `Cpu::from_props` refuses a
        // wider one outright; this is the programmatic path, where a `Config`
        // built by hand has nowhere to report an error to.
        sys.cntfrq = cfg.cntfrq & 0xffff_ffff;
        State {
            x: [0; 31],
            v: fp::Vregs::new(),
            pc: cfg.reset_vector,
            sys,
            exclusive: None,
            exclusive_value: None,
            cycles: 0,
            debt: 0,
            wfi: false,
            faults: 0,
            timer_held: ::core::cell::Cell::new(TimerHeld::NONE),
        }
    }
}

/// Physical memory as the translation-table walker sees it.
///
/// A separate borrow of the address space, because the walker runs while
/// [`Exec`] holds its own `&mut` on the state and the two must not alias.
struct Walker<'a> {
    space: &'a AddressSpace,
    /// The core's remembered pages, for a walk the core itself is making.
    ///
    /// A descriptor read is a read of guest-physical memory like any load,
    /// and it used to be the one read in this file that found its page in the
    /// address space from scratch every time: 228 host instructions each, and
    /// 8.4 million of them in the first 200 ms of an arm64 Linux boot — 7% of
    /// everything the translated engine executed there.
    /// [`Tlb::read_descriptor`] makes the same read with the same errors and
    /// remembers where the page was; a table that is not plain memory falls
    /// through to [`AddressSpace::read`] exactly as before, device side
    /// effects and all.
    ///
    /// `None` for a debugger's walk, which must not disturb the cache any more
    /// than it disturbs the TLB.
    reads: Option<&'a mut Tlb>,
    attrs: MemAttrs,
    accesses: u64,
    refused: bool,
}

impl mmu::ReadDescriptor for Walker<'_> {
    fn read_descriptor(&mut self, addr: u64) -> Option<u64> {
        self.accesses += 1;
        let read = match self.reads.as_deref_mut() {
            Some(tlb) => tlb.read_descriptor(self.space, addr, self.attrs),
            None => self.space.read(addr, Width::U64, self.attrs),
        };
        match read {
            Ok(v) => Some(v),
            Err(_) => {
                self.refused = true;
                None
            }
        }
    }
}

/// Resolve an address the way a debugger asks it: no TLB, no permission
/// check, no cycles, and every descriptor read carrying `MemAttrs::DEBUG`.
///
/// A free function rather than a method on [`Exec`] because there is no step
/// in progress: a monitor listing or a gdb `m` packet arrives between
/// instructions.
pub(super) fn debug_translate(
    st: &State,
    space: &AddressSpace,
    cfg: &Config,
    va: u64,
) -> Option<u64> {
    let mut walker = Walker {
        space,
        reads: None,
        attrs: MemAttrs::DEBUG.with_requester(cfg.requester),
        accesses: 0,
        refused: false,
    };
    mmu::translate_debug(&st.sys, &mut walker, va)
}

/// One step's worth of execution, borrowing everything it needs.
pub(super) struct Exec<'a> {
    pub(super) st: &'a mut State,
    tlb: &'a mut Tlb,
    space: &'a AddressSpace,
    pub(super) cfg: &'a Config,
    lines: &'a Lines,
    /// Which architectural traps leave the core instead of vectoring into the
    /// guest (`core::exec`). Empty for a level-1 machine.
    exits: ExitMask,
    /// Set instead of vectoring, when a trap is named in `exits`.
    exit: Option<Exit>,
    attrs: MemAttrs,
    /// Whether the access this instruction makes is checked with **EL0's**
    /// permissions rather than the current level's.
    ///
    /// Set by [`Exec::single`] for the `LDTR`/`STTR` family and by nothing
    /// else. A field rather than an argument threaded through `load`, `store`,
    /// `read_once`, `write_once` and `translate`, because an `Exec` is built
    /// fresh for **one instruction** — so a field here has exactly the
    /// lifetime the flag needs, and five signatures do not grow a parameter
    /// that is false in every other caller.
    unpriv: bool,
    /// Cycles charged by this step.
    pub(super) used: u64,
    /// Where execution continues, unless a branch overrides it.
    pub(super) next_pc: u64,
    /// The address of the instruction being executed.
    pub(super) this_pc: u64,
    /// The guest-**physical** pages this step wrote, de-duplicated.
    ///
    /// The self-modifying-code half of `jit::dispatch`'s contract: a host
    /// accumulates the pages *it* wrote and the dispatcher drains them at the
    /// next block boundary, so a store into a page a translation came from
    /// invalidates that translation. Physical rather than virtual, because a
    /// cached block is matched by the page its bytes came from.
    ///
    /// Four entries is provably enough for one instruction: the widest access
    /// this core makes is a pair of doublewords at adjacent addresses, which
    /// is sixteen contiguous bytes and therefore at most two pages.
    pub(super) wrote: [u64; 4],
    /// How many of [`Exec::wrote`] are live.
    pub(super) wrote_n: u8,
    /// This core's slot in the space's global exclusive monitor, if it has
    /// one.
    ///
    /// `None` on a core whose space had no free slot — a ceiling only
    /// `usermode` can reach — in which case the reservation is core-local
    /// exactly as it was before the monitor existed.
    monitor: Option<&'a MonitorSlot>,
    /// Where this core stands in its clock domain while a scheduled budget
    /// runs, and what can end that budget early ([`Exec::with_position`]).
    /// `None` outside `Cpu::run_budget`.
    pos: Option<Position<'a>>,
    /// The ticks this borrow may charge before its budget ends, counted the
    /// way [`Exec::used`] is: what it was given, or less once an access has
    /// moved the end of the budget in ([`Exec::settle`]).
    room: u64,
    /// The access watch a consumer attached (`core::exec::observe`), lent
    /// for the borrow by [`Exec::with_watch`]. `None` on a core nobody is
    /// watching, which is the one test the load and store paths make.
    observe: Option<&'a mut Observing>,
}

/// A scheduled budget's wiring, lent to an [`Exec`] for the borrow.
#[derive(Debug, Clone, Copy)]
pub(super) struct Position<'a> {
    /// What this core publishes its position into, so that a lazily-advanced
    /// device it reaches reads the tick of the access rather than the tick
    /// the round began on (`core::sched::TickCursor::set`).
    pub(super) cursor: &'a TickCursor,
    /// The position, in the cursor's ticks, at which this borrow's
    /// [`Exec::used`] was zero.
    ///
    /// Counted off `used` rather than off `State::cycles`, because a reset
    /// taken between two steps of one budget puts the cycle counter back to
    /// zero and the domain does not go back with it.
    pub(super) start: u64,
    /// What an access asks whether it moved the end of the budget in
    /// (`core::sched::TickCursor::stops`), when the scheduler answers.
    pub(super) stops: Option<&'a Stops>,
}

impl<'a> Exec<'a> {
    /// Borrow a core for one step.
    pub(super) fn new(
        st: &'a mut State,
        tlb: &'a mut Tlb,
        space: &'a AddressSpace,
        cfg: &'a Config,
        lines: &'a Lines,
        exits: ExitMask,
        monitor: Option<&'a MonitorSlot>,
    ) -> Exec<'a> {
        let attrs = MemAttrs::DEFAULT.with_requester(cfg.requester);
        let this_pc = st.pc;
        Exec {
            st,
            tlb,
            space,
            cfg,
            lines,
            exits,
            exit: None,
            attrs,
            unpriv: false,
            used: 0,
            next_pc: this_pc,
            this_pc,
            wrote: [0; 4],
            wrote_n: 0,
            monitor,
            pos: None,
            room: u64::MAX,
            observe: None,
        }
    }

    /// Lend this borrow a scheduled budget's wiring, with `room` ticks of
    /// that budget left.
    ///
    /// Every data access then publishes the core's position just before it
    /// is made, and asks just after whether it moved the end of the budget
    /// in ([`Exec::settle`]). Both happen at the same accesses whichever
    /// engine runs, because a translated block reaches the bus through
    /// [`Exec::load`] and [`Exec::store`] and an inlined access reports
    /// itself through [`Exec::note_fast_load`] and [`Exec::note_fast_store`].
    pub(super) fn with_position(mut self, pos: Option<Position<'a>>, room: u64) -> Exec<'a> {
        self.pos = pos;
        self.room = room;
        self
    }

    /// The allowance as it now stands: what [`Exec::with_position`] gave, or
    /// less if an access has moved the end of the budget in.
    #[inline]
    pub(super) fn room(&self) -> u64 {
        self.room
    }

    /// Tell the cursor where this core has got to, immediately before a data
    /// access: a lazily-advanced device catches itself up to the position
    /// it reads there, and a timer it arms counts from it.
    ///
    /// Not before a fetch or a translation-table read. A translated block
    /// fetches nothing, so publishing there would put the two engines'
    /// device catch-ups at different points; and neither reaches a device on
    /// any board this core runs on.
    #[inline]
    fn publish(&self) {
        if let Some(pos) = &self.pos {
            pos.cursor.set(pos.start.wrapping_add(self.used));
        }
    }

    /// Ask the scheduler whether the access just made moved where this
    /// budget has to end (`core::sched::TickCursor::settle`): a write that
    /// arms a timer gives the device an event the round was not bounded by.
    /// Two loads and a branch when the access reached plain memory.
    #[inline]
    fn settle(&mut self) {
        if let Some(Position {
            start,
            stops: Some(stops),
            ..
        }) = self.pos
            && stops.touched()
        {
            self.settle_touched(stops, start);
        }
    }

    /// The rare half of [`Exec::settle`]: the access reached a
    /// lazily-advanced device. The answer is in the cursor's ticks and never
    /// below the position published for the access, so it is at least
    /// `used` ticks past `start`.
    #[cold]
    #[inline(never)]
    fn settle_touched(&mut self, stops: &Stops, start: u64) {
        let here = start.wrapping_add(self.used);
        if let Some(at) = stops.settle_touched(here) {
            self.room = self.room.min(at.saturating_sub(start));
        }
    }

    /// Execute one instruction, one exception entry, or one stalled `WFI`.
    ///
    /// Returns the bus accesses charged, which is never zero — a caller can
    /// always make progress, and a stalled core is visible through
    /// `State::wfi` rather than through a zero return — but for an
    /// instruction an access observer refused, which is abandoned at no
    /// cost and leaves an [`ExitReason::WATCH_BEFORE`] exit to say so.
    pub(super) fn step(&mut self) -> u64 {
        let used = self.step_once();
        // Once per step, whatever the step did: a comparator can be reached by
        // the access the instruction itself charged, and the wire out has to
        // follow within the same step or an idle kernel in `WFI` waits for an
        // interrupt its own timer already raised.
        self.publish_timer_levels();
        used
    }

    /// One step, before the outputs are sampled.
    fn step_once(&mut self) -> u64 {
        // The stall is resolved **before** the interrupt, and the order is not
        // cosmetic. DDI 0487 D1 makes `WFI` end on a *wake-up event*, which a
        // pending interrupt is even when `PSTATE.I` would stop it being taken;
        // whether the interrupt is then taken is a separate question with a
        // separate answer.
        //
        // Deciding the interrupt first left `State::wfi` set *through* the
        // exception entry, so between taking a tick and running the first
        // instruction of its handler the core claimed to be stalled when it
        // was not. It usually recovered — the next step found the same
        // condition still asserted and cleared the flag on the way past —
        // which is why the guest in `tests/a64/timer.rs` passes either way and
        // why this is pinned by a unit test instead. It did not recover when
        // the condition was gone by then: a pulsed interrupt line, or a
        // snapshot taken in that window, which restored a core that went back
        // to sleep at the instruction after the `WFI` and stayed there.
        //
        // The timer is a wake-up event too, and it is the one an idle kernel
        // depends on: the core comes out of `WFI` because its own comparator
        // was reached, not because anything outside it moved. The counter gets
        // there because a stalled `WFI` still charges an access, so the stall
        // is bounded by the comparator rather than by the quantum.
        if self.st.wfi {
            if self.lines.pending() == 0 && !self.timer_irq() {
                self.charge();
                return self.used;
            }
            self.st.wfi = false;
        }
        if let Some(kind) = self.pending_interrupt() {
            let pc = self.st.pc;
            self.enter_exception(kind, None, None, pc);
            self.st.pc = self.next_pc;
            // A delivery that comes first takes an armed pass.
            if self.observe.is_some() {
                self.observe_delivery();
            }
            return self.used.max(1);
        }

        self.this_pc = self.st.pc;
        self.next_pc = self.st.pc.wrapping_add(4);
        match self.execute() {
            Ok(()) => {
                self.st.pc = self.next_pc;
                // The one test an unwatched core makes per instruction: an
                // observer that asked for it is owed `ExitReason::WATCH` now
                // that the instruction is complete.
                if self.observe.is_some() {
                    self.observe_finish(true, true);
                }
            }
            Err(trap) => {
                // An observer refused an access of the instruction
                // (`core::exec::observe`, "Stopping before an access"): it
                // is abandoned in place, and it cost nothing.
                if self.observe.is_some() && self.observe_refused() {
                    return 0;
                }
                let (at, next) = (self.this_pc, self.next_pc);
                let left = self.take_trap(trap, at, next).is_some();
                if self.observe.is_some() {
                    // An exit that leaves the core on the instruction
                    // keeps an armed pass; an `SVC` that left retired.
                    self.observe_finish(false, !left || trap.advance);
                }
            }
        }
        self.used.max(1)
    }

    /// Take `trap` as an instruction at `at` whose successor is `next` would:
    /// out of the core when the [`ExitMask`] names it, into the guest's
    /// handler otherwise, leaving `State::pc` where execution resumes.
    ///
    /// Factored out of [`Exec::step_once`] rather than duplicated because the
    /// translated engine takes traps too — one raised by a block's memory
    /// path, and one raised by the entry fetch of a chained block — and two
    /// copies of the exception-entry rules is how the two engines stop
    /// agreeing about `ELR_EL1`.
    pub(super) fn take_trap(&mut self, trap: Trap, at: u64, next: u64) -> Option<Exit> {
        self.this_pc = at;
        self.next_pc = next;
        match self.exit_for(&trap) {
            Some(exit) => {
                self.st.pc = exit.resume_pc();
                self.exit = Some(exit);
                Some(exit)
            }
            None => {
                // DDI 0487 D1.10.1: an `SVC` returns past itself, while a
                // fault re-executes the instruction that took it.
                let ret = if trap.advance { at.wrapping_add(4) } else { at };
                self.enter_exception(
                    VectorKind::Synchronous,
                    Some((trap.ec, trap.iss)),
                    trap.far,
                    ret,
                );
                self.st.pc = self.next_pc;
                None
            }
        }
    }

    /// Take the exit this step produced, if it produced one.
    pub(super) fn take_exit(&mut self) -> Option<Exit> {
        self.exit.take()
    }

    /// Whether `trap` should leave the core rather than vector into the guest,
    /// and as what.
    ///
    /// # The rule
    ///
    /// A mask that names [`ExitReason::FAULT`] says there is nothing at EL1
    /// to take an exception: the consumer is the kernel. So with it armed
    /// **every** synchronous exception leaves the core -- as the more
    /// specific reason when the mask names that one too, and as a `FAULT`
    /// otherwise, with `ESR_ELx`'s `EC:ISS` in the detail to say which. One
    /// that vectored instead would land on `VBAR_EL1 + 0x400` in a process
    /// that has no vector table, and the consumer would be shown an
    /// instruction abort at an address its guest never branched to.
    ///
    /// The one exception class that is not a fault is `SVC`: it leaves only
    /// as a `SYSCALL`, and a mask without that reason asked for it to be
    /// vectored.
    ///
    /// The match ends in a wildcard for that reason, not for brevity: a class
    /// this core learns to raise is covered the day it is added.
    fn exit_for(&self, trap: &Trap) -> Option<Exit> {
        let (reason, access) = match trap.ec {
            ec::SVC64 => (ExitReason::SYSCALL, ExitAccess::None),
            // A debugger's, when it asked; a process's `SIGTRAP` otherwise.
            ec::BRK64 if self.exits.contains(ExitReason::BREAKPOINT) => {
                (ExitReason::BREAKPOINT, ExitAccess::None)
            }
            ec::IABT_LOWER | ec::IABT_SAME | ec::PC_ALIGN => {
                (ExitReason::FAULT, ExitAccess::Execute)
            }
            ec::DABT_LOWER | ec::DABT_SAME => {
                // ISS bit 6 is WnR: set for a write.
                if trap.iss & (1 << 6) != 0 {
                    (ExitReason::FAULT, ExitAccess::Write)
                } else {
                    (ExitReason::FAULT, ExitAccess::Read)
                }
            }
            // A `CPACR_EL1` trap is a fault a supervisor above the core wants
            // to see: for a level-3 consumer it is "this thread touched the
            // FPU", which is exactly the event a lazy context switch is built
            // on, and for a conformance run it is a diagnosis rather than a
            // jump into a vector table the guest never set up.
            ec::UNKNOWN | ec::FP_ACCESS => (ExitReason::FAULT, ExitAccess::None),
            // A failed authentication is the other fault a level-3 consumer
            // has to see rather than have vectored: it is a process's signal
            // (Linux delivers `SIGILL`/`ILL_ILLOPN` for it), and the syndrome
            // in the exit's detail says which key failed.
            ec::PAC_FAIL => (ExitReason::FAULT, ExitAccess::None),
            // A misaligned stack is a process's `SIGBUS` on Linux, and the
            // fault has no address beyond the `SP` the exit's state holds.
            ec::SP_ALIGN => (ExitReason::FAULT, ExitAccess::None),
            // An EL0 instruction `SCTLR_EL1` or `CNTKCTL_EL1` does not
            // enable traps to EL1 for a kernel to emulate or refuse. A
            // level-3 consumer is that kernel: `DC ZVA` with `DZE` clear, or
            // `MRS CTR_EL0` with `UCT` clear, is its to decide, and the
            // syndrome in the detail names the instruction.
            ec::SYSREG => (ExitReason::FAULT, ExitAccess::None),
            // A `WFI` at EL0 that `SCTLR_EL1.nTWI` traps is the same thing:
            // whether a process may idle the processor is its kernel's call.
            ec::WF => (ExitReason::FAULT, ExitAccess::None),
            // `BRK` with no debugger listening, and any class added later.
            _ => (ExitReason::FAULT, ExitAccess::None),
        };
        if !self.exits.contains(reason) {
            return None;
        }
        // Every A64 instruction is four bytes, which is what makes
        // `resume_pc` unambiguous here where it is not on a variable-length
        // architecture.
        let exit = Exit::new(reason, self.this_pc, 4).with_detail((trap.ec << 26) | trap.iss);
        match (access, trap.far) {
            (ExitAccess::None, _) | (_, None) => Some(exit),
            (_, Some(far)) => Some(exit.with_access(far, access)),
        }
    }

    // -----------------------------------------------------------------
    // The clock: one access, one cycle
    // -----------------------------------------------------------------

    /// Charge one bus access.
    #[inline]
    pub(super) fn charge(&mut self) {
        self.charge_n(1);
    }

    /// Charge `ticks` bus accesses at once.
    ///
    /// Every addition here is unconditional, so `ticks` of them is one of them
    /// scaled, and the loop this replaces in
    /// [`IrHost::charge`](rsemu_ir::IrHost::charge) had a **trip count of
    /// one**: `lift::FETCH_TICKS` is the whole static column on this core, so
    /// the scaffolding was the cost and the body was two increments.
    /// `cpu::x86::engine`'s `charge` already had the scaled form and says the
    /// same thing. Guest-visible state is identical by construction: `charge`
    /// is this with `ticks == 1`, so the two cannot drift.
    #[inline]
    pub(super) fn charge_n(&mut self, ticks: u64) {
        self.used += ticks;
        self.st.cycles = self.st.cycles.wrapping_add(ticks);
    }

    // -----------------------------------------------------------------
    // Exceptions
    // -----------------------------------------------------------------

    /// The interrupt to take now, if any.
    ///
    /// DDI 0487 D1.3: `PSTATE.{I,F}` mask an interrupt only when its target
    /// exception level is the level already executing. An IRQ routed to EL1
    /// and taken from EL0 is **not** maskable — getting that wrong gives a
    /// core where a userspace process can never be preempted, and the bug
    /// looks like a scheduler problem rather than a CPU one.
    pub(super) fn pending_interrupt(&self) -> Option<VectorKind> {
        let pending = self.lines.pending();
        let masked_here = self.st.sys.el == El::El1;
        // FIQ before IRQ: the architecture leaves the order to the
        // implementation when both are pending, and every Arm core there has
        // ever been takes the fast interrupt first.
        if pending & Lines::FIQ != 0 && (!masked_here || self.st.sys.daif & daif::F == 0) {
            return Some(VectorKind::Fiq);
        }
        // The generic timer is wire-ORed onto `IRQ` rather than being a line
        // of its own, because that is where it arrives on a real board: the
        // timer drives a private peripheral interrupt into a GIC and the GIC
        // drives `nIRQ`. There is no GIC here, so the OR happens in the core
        // — and it is an OR, not an override, so a board that *does* drive
        // `cpu.irq` keeps working while the timer is running.
        let irq = pending & Lines::IRQ != 0 || self.timer_irq();
        if irq && (!masked_here || self.st.sys.daif & daif::I == 0) {
            return Some(VectorKind::Irq);
        }
        None
    }

    // -----------------------------------------------------------------
    // The generic timer
    // -----------------------------------------------------------------

    /// The system count now.
    ///
    /// `ROADMAP.md` §4.2's rule is that a device never reads a *host* clock,
    /// and this does not: the count is the core's own domain tick counter
    /// divided by an integer, which is virtual time and is exact. Nor does the
    /// timer register a scheduler event, and that is not a shortcut — the only
    /// consumer of its output is the core reading it here, once per
    /// instruction and once per stalled `WFI`, so an event would be a message
    /// this core posted to itself. It also keeps the count a pure function of
    /// instructions executed, which a scheduler-published tick would not be:
    /// `CNTPCT_EL0` would then depend on the quantum size and two runs with
    /// different scheduling would hash differently.
    ///
    /// Unless the embedder attached a counter of its own
    /// ([`CounterSource`]): then the count is that one's, shared with every
    /// other core it was given to, and reproducible exactly when the source
    /// is.
    #[inline]
    fn counter(&self) -> u64 {
        match self.lines.counter_ticks() {
            Some(ticks) => ticks,
            None => self.cfg.counter_at(self.st.cycles),
        }
    }

    /// The count for a system-register access to `reg`: [`Exec::counter`],
    /// but an attached source is asked only for a register that shows the
    /// count. A user-mode guest reads `TPIDR_EL0` far more often than the
    /// time, and a source may be a host clock.
    #[inline]
    fn counter_for(&self, reg: SysReg) -> u64 {
        if self.lines.has_counter()
            && !matches!(
                reg,
                SysReg::Cntpct
                    | SysReg::Cntvct
                    | SysReg::CntpCtl
                    | SysReg::CntpTval
                    | SysReg::CntvCtl
                    | SysReg::CntvTval
            )
        {
            return 0;
        }
        self.counter()
    }

    /// Whether the generic timer is asserting an interrupt the **core itself**
    /// still has to take.
    ///
    /// A timer output the board has taken onto a wire is not one of those: it
    /// goes to an interrupt controller and comes back on `cpu.irq`, and a core
    /// that also raised it internally would give a kernel an interrupt its
    /// controller never saw. That kernel reads `GICC_IAR`, is told 1023, and
    /// takes the interrupt again forever — a live-lock rather than a crash,
    /// and the reason this mask exists.
    ///
    /// Asked before every interpreted instruction and at every block
    /// boundary, so it is worth not computing the count — a division by the
    /// board's `cntdiv` — when the answer cannot depend on it: on a board
    /// that routes both outputs to an interrupt controller there is nothing
    /// left for the core to take, and a timer that is disabled or masked is
    /// not asserting at any count ([`SysRegs::timers_armed`]).
    #[inline]
    fn timer_irq(&self) -> bool {
        let mine = self.st.sys.timers_armed() & !self.lines.routed_timers();
        mine != 0 && self.timer_levels() & mine != 0
    }

    /// Both timer outputs now: [`SysRegs::timer_levels`] at the current
    /// count, remembered until the cycle it next changes on ([`TimerHeld`]).
    #[inline]
    fn timer_levels(&self) -> u64 {
        let held = self.st.timer_held.get();
        if self.st.cycles.wrapping_sub(held.from) < held.span {
            #[cfg(debug_assertions)]
            {
                let s = &self.st.sys;
                debug_assert_eq!(
                    held.key,
                    [s.cntp_ctl, s.cntp_cval, s.cntv_ctl, s.cntv_cval],
                    "a timer register was written without emptying the held levels"
                );
            }
            return held.levels;
        }
        self.refill_timer_levels()
    }

    /// Work the outputs out and how long they hold: until the next edge of
    /// either, which is past the current cycle.
    #[cold]
    #[inline(never)]
    fn refill_timer_levels(&self) -> u64 {
        let s = &self.st.sys;
        let cycles = self.st.cycles;
        let levels = s.timer_levels(self.counter());
        let edge = if !self.lines.has_counter() {
            s.timer_edge(cycles, self.cfg.cntdiv)
        } else if s.timers_armed() != 0 {
            // The next edge of a count this core does not produce is not
            // this core's to know: look again in a while.
            cycles.saturating_add(crate::counter::POLL)
        } else {
            u64::MAX
        };
        self.st.timer_held.set(TimerHeld {
            from: cycles,
            span: edge.saturating_sub(cycles),
            levels,
            #[cfg(debug_assertions)]
            key: [s.cntp_ctl, s.cntp_cval, s.cntv_ctl, s.cntv_cval],
        });
        levels
    }

    /// The address space's topology generation, read live.
    ///
    /// One relaxed atomic load. `engine`'s host takes it at block entry and
    /// again after every store a plan did not cover, because a store that
    /// remaps retires the host pointers the backend took out of the shadow
    /// TLB once at that entry — and under `lift::Smc::HostGuard` a store is no
    /// longer a block boundary, so nothing else would notice before the next
    /// inlined access used one.
    ///
    /// Gated with `mod engine` for the reason [`Exec::timer_edge`] is: the
    /// interpreter reaches the address space through `AddressSpace::read` and
    /// `write`, which take the topology guard themselves.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn topology(&self) -> u64 {
        self.space.generation()
    }

    /// Whether the reset pin has latched a request nobody has folded into
    /// the state yet.
    ///
    /// The interpreter folds it in before every instruction and a translated
    /// run once, before its chain, so an access that pulsed the pin has to
    /// end the run: see `engine`'s `IrHost::store`.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn reset_requested(&self) -> bool {
        self.lines.reset_requested()
    }

    /// The cycle count at which this core's timer outputs would next change,
    /// or [`u64::MAX`] when nothing this run can do will change them.
    ///
    /// # What it is for
    ///
    /// The interpreter asks [`Exec::pending_interrupt`] — and publishes the
    /// timer's outward level — once per instruction, so a comparator reached
    /// by an instruction's own accesses is acted on at the very next
    /// instruction boundary. A translated block asks neither: a chain runs to
    /// its end and only then publishes. That is the difference the engines
    /// cannot have (`ROADMAP.md` §0), because an interrupt taken tens of ticks
    /// late is a different `ELR_EL1`, and on a real guest a different
    /// scheduling decision after it. So the block leaves *here*, at the
    /// instruction boundary the interpreter would have taken the interrupt
    /// after — which is what `engine::Host::spent` compares this against.
    ///
    /// # Why one number is enough
    ///
    /// `CNT{P,V}_CTL_EL0` and `CNT{P,V}_CVAL_EL0` are written by `MSR` and by
    /// nothing else, and no `MSR` is inside the lifted subset, so a block ends
    /// at one: both registers are **constant for the length of a run**. That
    /// leaves the count as the only thing that can move an output, and
    /// [`SysRegs::timer_edge`] is the cycle the next such move happens on —
    /// rising or falling; its own documentation has the argument.
    ///
    /// Gated with `mod engine`, its only caller: the interpreter reaches the
    /// comparator through `Exec::step`'s own per-instruction check and has no
    /// use for a precomputed edge, so an interpreter-only build would carry
    /// this as dead code.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn timer_edge(&self) -> u64 {
        if self.lines.has_counter() {
            // With an attached counter the edge is where the held levels
            // run out and the source is asked again.
            if self.st.sys.timers_armed() == 0 {
                return u64::MAX;
            }
            self.timer_levels();
            let held = self.st.timer_held.get();
            return held.from.saturating_add(held.span);
        }
        self.st.sys.timer_edge(self.st.cycles, self.cfg.cntdiv)
    }

    /// Record what both timer outputs are doing, for the wires the board took
    /// them out on.
    ///
    /// Sampled at the end of every step so [`Cpu::step_to_exit`] can drive the
    /// wires with the execution lock released.
    ///
    /// [`Cpu::step_to_exit`]: super::Cpu::step_to_exit
    #[inline]
    pub(super) fn publish_timer_levels(&self) {
        if self.lines.routed_timers() != 0 {
            // No timer armed, no output high, and no count needed to say so.
            let levels = if self.st.sys.timers_armed() == 0 {
                0
            } else {
                self.timer_levels()
            };
            self.lines.set_timer_level(levels);
        }
    }

    /// Take an exception to EL1.
    ///
    /// DDI 0487 D1.10.2 fixes the vector address: `VBAR_EL1`, plus `0x000` for
    /// a same-level exception taken with `SP_EL0` selected, `0x200` for the
    /// same level with `SP_ELx`, and `0x400` from a lower level in AArch64
    /// state — then `0x00`/`0x80`/`0x100`/`0x180` for synchronous, IRQ, FIQ
    /// and SError within the group.
    fn enter_exception(
        &mut self,
        kind: VectorKind,
        syndrome: Option<(u64, u64)>,
        far: Option<u64>,
        ret: u64,
    ) {
        // Both engines deliver through here — the interpreter's step for an
        // interrupt or a trap, the translated engine's `deliver` through
        // `take_trap` — and a trap the exit mask hands to the host returns
        // from `take_trap` before reaching it, so this is one count per
        // exception the guest saw (`core::trace::Exceptions`).
        self.lines
            .count_exception(kind, syndrome.map(|(class, _)| class));
        let group = if self.st.sys.el == El::El0 {
            0x400
        } else if self.st.sys.spsel {
            0x200
        } else {
            0x000
        };
        self.st.sys.spsr_el1 = self.st.sys.spsr();
        self.st.sys.elr_el1 = ret;
        if let Some((class, iss)) = syndrome {
            // IL is set for a 32-bit instruction, and every A64 instruction
            // is one.
            self.st.sys.esr_el1 = (class << 26) | (1 << 25) | (iss & 0x01ff_ffff);
        }
        if let Some(addr) = far {
            self.st.sys.far_el1 = addr;
        }
        // The exception is taken to EL1 with SP_EL1 selected and every
        // asynchronous exception masked.
        self.st.sys.el = El::El1;
        self.st.sys.spsel = true;
        self.st.sys.daif |= daif::ALL;
        // Taking an exception clears the exclusive monitor, so a
        // load-exclusive interrupted before its store-exclusive fails rather
        // than succeeding against a context that has changed underneath it.
        self.drop_reservation();
        let vector = self
            .st
            .sys
            .vbar_el1
            .wrapping_add(group)
            .wrapping_add(kind.offset());
        // `AArch64.TakeException()` reaches the vector through `BranchTo()`
        // too, so a tagged `VBAR_EL1` loses its tag the same way.
        self.next_pc = self.branch_addr(vector);
    }

    /// The exception class a data abort takes, which depends on whether the
    /// level changed.
    fn dabt_class(&self) -> u64 {
        if self.st.sys.el == El::El0 {
            ec::DABT_LOWER
        } else {
            ec::DABT_SAME
        }
    }

    /// The exception class an instruction abort takes.
    fn iabt_class(&self) -> u64 {
        if self.st.sys.el == El::El0 {
            ec::IABT_LOWER
        } else {
            ec::IABT_SAME
        }
    }

    /// Build a data-abort trap.
    fn data_abort(&self, va: u64, fault: mmu::Fault, kind: Access) -> Trap {
        // ISS for an abort without instruction syndrome: ISV clear, WnR at
        // bit 6, DFSC in bits 5:0.
        let mut iss = fault.dfsc();
        if kind.is_write() {
            iss |= 1 << 6;
        }
        Trap {
            ec: self.dabt_class(),
            iss,
            far: Some(va),
            advance: false,
        }
    }

    /// Build an instruction-abort trap.
    pub(super) fn insn_abort(&self, va: u64, fault: mmu::Fault) -> Trap {
        Trap {
            ec: self.iabt_class(),
            iss: fault.dfsc(),
            far: Some(va),
            advance: false,
        }
    }

    // -----------------------------------------------------------------
    // Registers
    // -----------------------------------------------------------------

    /// Read register `idx` as a `width`-bit value.
    ///
    /// DDI 0487 C1.2.5: register 31 is the zero register in most encodings and
    /// the stack pointer in a handful, and `is_sp` is the format's answer to
    /// which — see [`Fmt::rd_is_sp`] and [`Fmt::rn_is_sp`].
    #[inline]
    fn read_reg(&self, idx: u32, width: u32, is_sp: bool) -> u64 {
        let value = if idx == 31 {
            if is_sp { self.st.sys.sp() } else { 0 }
        } else {
            self.st.x[idx as usize]
        };
        value & isa::ones(width)
    }

    /// Write register `idx` with a `width`-bit value.
    ///
    /// A 32-bit result zero-extends into the 64-bit register, which is the
    /// rule that makes `W`-form arithmetic well defined; a write to `XZR` is
    /// discarded.
    #[inline]
    fn write_reg(&mut self, idx: u32, width: u32, is_sp: bool, value: u64) {
        let value = value & isa::ones(width);
        if idx == 31 {
            if is_sp {
                self.st.sys.set_sp(value);
            }
        } else {
            self.st.x[idx as usize] = value;
        }
    }

    // -----------------------------------------------------------------
    // Memory
    // -----------------------------------------------------------------

    /// Translate one virtual address, consulting and filling the TLB.
    ///
    /// Inline, and only as far as a TLB hit: the hit is a mask, three compares
    /// and an OR, it is the answer for all but one access in several hundred,
    /// and behind a call it cost a frame's worth of saved registers each time
    /// to make room for a walk it was not going to do. Everything else — bare
    /// mode's shadow fill, the walk, the insert — is [`Exec::translate_miss`].
    #[inline]
    pub(super) fn translate(&mut self, tagged: u64, kind: Access) -> Result<u64, mmu::Fault> {
        let va = self.untag(tagged, kind);
        if self.st.sys.mmu_enabled() {
            let (el, generation, asid) = self.tlb_tag();
            if let Some(base) = self
                .tlb
                .lookup(kind, va >> mmu::PAGE_BITS, asid, el, generation)
            {
                return Ok(base | (va & mmu::PAGE_MASK));
            }
        } else if matches!(kind, Access::Fetch) || !self.has_shadow() {
            // Bare mode is the identity. A load or a store may also owe the
            // compiled path's shadow a fill, which is `translate_miss`'s; a
            // fetch never does, a build with no translating engine has no
            // shadow to fill, and neither has a core running the interpreter
            // in a build that has one — where `translate_miss` was being
            // called for every data access to find that out and return.
            return Ok(va);
        }
        self.translate_miss(tagged, va, kind)
    }

    /// `tagged` with its top byte ignored where `TCR_EL1.TBIn` says so —
    /// DDI 0487 `AddrTop()`/`EffectiveTBI()`, applied by [`mmu::untag`].
    ///
    /// `TBIDn` exempts an instruction fetch only on a part with `FEAT_PAuth`:
    /// `EffectiveTBI()` reads it under `IsFeatureImplemented(FEAT_PAuth)`, and
    /// on a part without it the bits are RES0 and a guest's write to them
    /// changes nothing. Passing "data" for such a fetch is that rule.
    #[inline]
    fn untag(&self, tagged: u64, kind: Access) -> u64 {
        let data = !matches!(kind, Access::Fetch) || !self.cfg.features.pauth;
        let tbi = pac::effective_tbi(self.st.sys.tcr, tagged, data);
        mmu::untag(tagged, tbi, self.st.sys.mmu_enabled())
    }

    /// `target` as `BranchTo()` writes it to the PC: DDI 0487
    /// `AArch64.BranchAddr()`, which removes the tag.
    ///
    /// `AddrTop(target, IsInstr = TRUE, el)` is bit 55 when `EffectiveTBI()`
    /// says the top byte of an *instruction* address is ignored — so `TBIDn`
    /// takes it back on a part with `FEAT_PAuth`, as [`Exec::untag`] reads it
    /// for a fetch — and bit 63 otherwise. At EL0 and EL1 the address is then
    /// sign-extended from bit 55, which leaves a canonical address unchanged
    /// and turns a tagged one into the address its fetch translates. Without
    /// this, a tagged `BR` target ran (the fetch ignores the tag) but the tag
    /// stayed in the PC, and a later `BL`, `ADR` or `ADRP` handed it on.
    ///
    /// Every branch goes through here, the immediate forms included: their
    /// targets are `PC`-relative, and a `PC` an embedder set tagged is
    /// stripped by the first one, as the pseudocode's `BranchTo()` does.
    #[inline]
    pub(super) fn branch_addr(&self, target: u64) -> u64 {
        mmu::branch_addr(target, self.st.sys.tcr, self.cfg.features.pauth)
    }

    /// Whether this core's TLB has a shadow for compiled code to read, which
    /// only a translating engine ever attaches.
    #[inline]
    fn has_shadow(&self) -> bool {
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        {
            self.tlb.has_shadow()
        }
        #[cfg(not(all(feature = "cpu-arm-a64-lift", feature = "jit")))]
        {
            false
        }
    }

    /// What a TLB entry made now is tagged with, besides its page: the
    /// exception level whose permissions were checked, the translation
    /// generation, and the ASID.
    #[inline]
    fn tlb_tag(&self) -> (El, u64, u64) {
        // `LDTR`/`STTR` are translated with EL0's permissions whatever level
        // is executing them (DDI 0487 C6.2: the unprivileged load/store
        // family, absent `PSTATE.UAO`, which this core does not implement and
        // reports absent in `ID_AA64MMFR2_EL1`). At EL0 this changes nothing,
        // which is also what the architecture says.
        let el = if self.unpriv { El::El0 } else { self.st.sys.el };
        // The ASID a lookup is tagged with. A global mapping is cached under
        // ASID 0 as well, which is why a `TLBI` bumps the generation rather
        // than trying to evict selectively.
        (el, self.st.sys.translation_gen, self.current_asid())
    }

    /// [`Exec::translate`] for an address the TLB did not answer: the
    /// identity with the MMU off, a walk with it on.
    ///
    /// The lookup that missed has been made and counted by the caller, so
    /// this goes straight to the walk.
    ///
    /// `va` is the address translated, `tagged` the one the instruction
    /// named. The shadow is filled for `tagged`, because that is the address
    /// compiled code looks it up by; the index is bits 19:12 in both tables,
    /// which a tag never reaches, so the lockstep holds — and a `TCR_EL1`
    /// write that changes `TBIn` bumps the generation both are stamped with.
    #[inline(never)]
    fn translate_miss(&mut self, tagged: u64, va: u64, kind: Access) -> Result<u64, mmu::Fault> {
        // Only the shadow reads it, and a build without the engine has none.
        #[cfg(not(all(feature = "cpu-arm-a64-lift", feature = "jit")))]
        let _ = tagged;
        if !self.st.sys.mmu_enabled() {
            // Bare mode reaches this on every access rather than on a miss, so
            // the shadow's flat-view probe is asked for only where there is
            // nothing cached yet — `refresh_shadow`'s own guard. Nothing here
            // fills this core's TLB, and nothing needs to: with the MMU off no
            // walk is owed, so an inlined access owes only its tick.
            #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
            {
                let el = self.st.sys.el;
                self.refresh_shadow(kind, tagged, va, el, false);
            }
            return Ok(va);
        }
        let vpn = va >> mmu::PAGE_BITS;
        let (el, generation, asid) = self.tlb_tag();
        let mut walker = Walker {
            space: self.space,
            reads: Some(&mut *self.tlb),
            attrs: self.attrs,
            accesses: 0,
            refused: false,
        };
        let result = mmu::translate(&self.st.sys, &mut walker, va, kind, el);
        let (accesses, refused) = (walker.accesses, walker.refused);
        self.charge_n(accesses);
        if refused {
            self.st.faults = self.st.faults.wrapping_add(1);
        }
        let t = result?;
        let cached_asid = t.asid.unwrap_or(asid);
        if self.observe.is_some() {
            self.observe_walk(kind, vpn);
        }
        self.tlb.insert(
            kind,
            vpn,
            cached_asid,
            el,
            generation,
            t.pa & !mmu::PAGE_MASK,
        );
        // In lockstep with the insert above, at the same index, for the same
        // virtual page — which is the whole of what makes an inlined access
        // indistinguishable from this one. A hit in the shadow then implies a
        // hit here, so the walk it skips is a walk that has already happened
        // and already been charged.
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        self.refresh_shadow(kind, tagged, t.pa, el, true);
        Ok(t.pa)
    }

    /// Write the shadow's slot for this page, so a compiled access may serve
    /// it without calling back.
    ///
    /// Loads and stores only — the backend inlines nothing else
    /// (`jit::x86::compile`, `Compiler::inlinable`) — and always a *write* on
    /// the paged path, never a skip, because the caller has just replaced the
    /// matching slot of this core's own TLB.
    ///
    /// The two sets are not interchangeable and are filled by the same code
    /// for that reason: a store entry exists only because a walk **for a
    /// store** succeeded, which is what checked the leaf's write permission
    /// and `SCTLR_EL1.WXN`. Filling the store set from a load's walk would
    /// lose both.
    ///
    /// What is *not* here is the part RISC-V needs and this core does not: a
    /// protection check the page tables know nothing about. AArch64 has no
    /// PMP, so a page the walk permits is a page the compiled path may reach,
    /// and there is nothing left to refuse a page over.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    fn refresh_shadow(&mut self, kind: Access, va: u64, phys: u64, el: El, translating: bool) {
        let set = match kind {
            Access::Load => rsemu_ir::AccessKind::Load,
            Access::Store => rsemu_ir::AccessKind::Store,
            // A fetch is never inlined, so a fetch entry would be a fill
            // nothing reads.
            Access::Fetch => return,
        };
        let generation = self.st.sys.translation_gen;
        let Some(shadow) = self.tlb.shadow_mut() else {
            return;
        };
        // Read live rather than remembered: this core is reachable through
        // paths that never enter the dispatcher — `Cpu::step`, a monitor, a
        // debugger — and a fill into a table that is stale in either counter
        // would promise a hit that is not one.
        let epoch = rsemu_jit::Epoch {
            topology: shadow.topology_generation(),
            translation: generation,
        };
        shadow.sync(epoch);
        let ctx = rsemu_jit::Context {
            level: el.bits() as u8,
            translating,
        };
        if !translating && shadow.caches(set, va, ctx) {
            return;
        }
        shadow.fill(set, va, phys, ctx);
    }

    /// The world this core's accesses happen in, as the shadow tags them.
    ///
    /// Read at a block boundary by the engine's [`FastMem`] implementation,
    /// which is also where the shadow is resynchronised — so the tag a block
    /// compares against is the one the table is currently filling with.
    ///
    /// [`FastMem`]: rsemu_jit::FastMem
    ///
    /// The exception level is the **current** one rather than the effective
    /// one [`Exec::unpriv`] selects: `LDTR`/`STTR` are outside the lifted
    /// subset, so no access inside a block can be an unprivileged one, and an
    /// entry filled by an interpreted `LDTR` carries EL0's context and is
    /// invisible to a block running at EL1.
    ///
    /// A second registered CPU requires the RAM commit guard on stores and
    /// paired-write sequence checks on loads. A raw host pointer bypasses
    /// both. Withhold the plans at each block entry because a cached page
    /// can outlive the transition. Native code still runs and calls the
    /// ordinary memory helpers for each access. Recheck even after
    /// sharing ends because a later peer can join the same space.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn mem_plan(&mut self, kind: Access) -> Option<rsemu_jit::MemPlan> {
        if !crate::solo_cpu(self.space, self.monitor) {
            return None;
        }
        let set = match kind {
            Access::Load => rsemu_ir::AccessKind::Load,
            Access::Store => rsemu_ir::AccessKind::Store,
            Access::Fetch => rsemu_ir::AccessKind::Fetch,
        };
        let ctx = rsemu_jit::Context {
            level: self.st.sys.el.bits() as u8,
            translating: self.st.sys.mmu_enabled(),
        };
        let generation = self.st.sys.translation_gen;
        let shadow = self.tlb.shadow_mut()?;
        let epoch = rsemu_jit::Epoch {
            topology: shadow.topology_generation(),
            translation: generation,
        };
        shadow.sync(epoch);
        Some(shadow.plan(set, ctx))
    }

    /// [`Exec::mem_plan`] for a load and for a store, in that order, with the
    /// one resynchronisation the pair needs rather than the two it was
    /// getting: the context and the epoch are the same for both, so the
    /// second `sync` was always the no-op.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn mem_plans(&mut self) -> Option<(rsemu_jit::MemPlan, rsemu_jit::MemPlan)> {
        if !crate::solo_cpu(self.space, self.monitor) {
            return None;
        }
        let ctx = rsemu_jit::Context {
            level: self.st.sys.el.bits() as u8,
            translating: self.st.sys.mmu_enabled(),
        };
        let generation = self.st.sys.translation_gen;
        let shadow = self.tlb.shadow_mut()?;
        let epoch = rsemu_jit::Epoch {
            topology: shadow.topology_generation(),
            translation: generation,
        };
        shadow.sync(epoch);
        Some(shadow.plans(ctx))
    }

    /// What an inlined load owes once the backend has made it:
    /// [`Exec::read_at`] with the translation known cached and the access
    /// itself already done — one bus access is one cycle, the walk was
    /// charged when the entry was filled, and the position is published
    /// where the interpreter publishes it. Plain RAM, so nothing to settle.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    #[inline]
    pub(super) fn note_fast_load(&mut self) {
        self.charge();
        self.publish();
    }

    /// Pay what a store the backend served itself still owes.
    ///
    /// `jit::x86` moved `bytes` bytes into guest RAM through the host address
    /// the shadow's store entry carries, and did nothing else. This is
    /// everything `Exec::write_once` does apart from moving them:
    ///
    /// * **the reservation**, broken by a store into the reserved sixteen-byte
    ///   granule — the rule [`Exec::store`] applies before the write, applied
    ///   after it here, which is unobservable because nothing runs in between
    ///   and a `STXR` is a separate guest instruction that is not in the
    ///   lifted subset anyway;
    /// * **one tick**, because one bus access is one cycle and the walk was
    ///   charged when the entry was filled;
    /// * **the `RamStore`'s own dirty bitmap and the guest-physical dirty
    ///   log**, which `jit::Tlb::note_fast_store` marks and reports — the
    ///   first is the only record a framebuffer refresh or a live snapshot
    ///   has, and the second is what invalidates a translation of a page the
    ///   guest just rewrote.
    ///
    /// # Panics
    ///
    /// Never on a guest condition. A shadow entry that does not resolve to RAM
    /// cannot have been used by generated code, which found a host address in
    /// it one instruction earlier; reaching that arm is a code-generation bug,
    /// and losing the dirty page silently would hide it.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn note_fast_store(&mut self, va: u64, bytes: u64) {
        self.break_reservation(va);
        self.charge();
        // The position [`Exec::write_once`] publishes for the same store, so
        // that a device's catch-up the publication crosses into lands at the
        // same access under both engines. Plain RAM, so nothing to settle.
        self.publish();
        let phys = self
            .tlb
            .shadow_mut()
            .and_then(|shadow| shadow.note_fast_store(va, bytes));
        let Some(phys) = phys else {
            debug_assert!(false, "an inlined store used an entry that holds no RAM");
            return;
        };
        // Even a lone CPU can write its own reservation through a
        // different virtual address. In shared mode the ordinary memory
        // helper covers the whole write under the monitor guard instead.
        self.space.monitor().note_store(phys, bytes);
        self.note_write(phys);
    }

    /// The ASID currently in force, narrowed as `TCR_EL1.AS` says.
    fn current_asid(&self) -> u64 {
        let source = if mmu::tcr::a1(self.st.sys.tcr) {
            self.st.sys.ttbr1
        } else {
            self.st.sys.ttbr0
        };
        let mask = if mmu::tcr::asid16(self.st.sys.tcr) {
            0xffff
        } else {
            0x00ff
        };
        (source >> 48) & mask
    }

    /// One read that does not cross a page boundary.
    fn read_once(&mut self, va: u64, width: Width, kind: Access) -> Result<u64, Trap> {
        let pa = self.translate_for(va, kind)?;
        self.read_at(va, pa, width, kind)
    }

    /// Translate for a data or fetch access, reporting the right kind of
    /// abort.
    ///
    /// Apart from [`Exec::read_once`] the callers are the load-exclusives,
    /// which need the physical address *before* the read issues rather than
    /// alongside its result — [`Exec::reserve_then_read`] is why, and the
    /// global monitor is keyed on the physical address because two cores
    /// contending for one lock reach it through their own translation regimes
    /// and a virtual key would not collide. Doing it here rather than
    /// translating a second time is what stops a TLB miss being charged twice.
    fn translate_for(&mut self, va: u64, kind: Access) -> Result<u64, Trap> {
        self.translate(va, kind).map_err(|f| match kind {
            Access::Fetch => self.insn_abort(va, f),
            _ => self.data_abort(va, f, kind),
        })
    }

    /// `self.attrs`: what every access of this core's carries before a
    /// purpose is filled in.
    ///
    /// Built from the constant rather than copied from the field, which
    /// holds exactly this ([`Exec::new`]): the requester is the one thing in
    /// it that is not a constant, and with the purpose and the debug flag
    /// visible a cache's "is this a fetch?" is decided when the access is
    /// compiled rather than each time it is made.
    #[inline(always)]
    fn base_attrs(&self) -> MemAttrs {
        let attrs = MemAttrs::DEFAULT.with_requester(self.attrs.requester);
        debug_assert_eq!(attrs, self.attrs);
        attrs
    }

    /// The other half: one read of an already translated address.
    fn read_at(&mut self, va: u64, pa: u64, width: Width, kind: Access) -> Result<u64, Trap> {
        self.charge();
        // The bus is told which of the two reasons for reading this is, so a
        // mapping without `Perms::EXEC` refuses a fetch and answers a load —
        // and each has a cache of its own, for `Tlb::fetch_phys`'s reason.
        let read = match kind {
            Access::Fetch => {
                let attrs = self.base_attrs().with_purpose(AccessPurpose::FETCH);
                self.tlb.fetch_phys(self.space, pa, width, attrs)
            }
            _ => {
                self.publish();
                let read = self.tlb.read_phys(self.space, pa, width, self.base_attrs());
                self.settle();
                read
            }
        };
        match read {
            Ok(v) => Ok(v),
            Err(_) => {
                self.st.faults = self.st.faults.wrapping_add(1);
                Err(match kind {
                    Access::Fetch => self.insn_abort(va, mmu::Fault::External),
                    _ => self.data_abort(va, mmu::Fault::External, kind),
                })
            }
        }
    }

    /// One write that does not cross a page boundary.
    fn write_once(&mut self, va: u64, width: Width, value: u64) -> Result<(), Trap> {
        let pa = self
            .translate(va, Access::Store)
            .map_err(|f| self.data_abort(va, f, Access::Store))?;
        self.charge();
        // Before the write rather than after it: what a store reaches is what
        // invalidates a translation of those bytes, and a refused write is
        // still a page the block cache is better off re-lifting than serving
        // stale. Recorded whatever the bus said, for the same reason a split
        // store that faults halfway still wrote its first half.
        self.note_write(pa);
        self.publish();
        let wrote = self
            .tlb
            .write_phys(self.space, pa, width, value, self.base_attrs());
        self.settle();
        match wrote {
            Ok(()) => Ok(()),
            Err(_) => {
                self.st.faults = self.st.faults.wrapping_add(1);
                Err(self.data_abort(va, mmu::Fault::External, Access::Store))
            }
        }
    }

    /// Try the write half of an LSE or single-register exclusive.
    /// A plain `STLRH` can release a Linux spinlock while an LSE instruction
    /// holds the bus. Compare against the unextended word that was read,
    /// using a host compare-exchange where supported. On mismatch the LSE
    /// caller retries and a store-exclusive reports failure.
    ///
    /// A store-exclusive also needs the physical claim to survive through
    /// the commit. The space orders this check against ordinary RAM stores
    /// by other registered CPUs, including ones that restore the original
    /// value. Devices retain the single write with no additional read.
    fn store_exchange(
        &mut self,
        va: u64,
        bytes: u64,
        expected: u64,
        value: u64,
        reservation: Option<&MonitorSlot>,
    ) -> Result<bool, Trap> {
        self.check_align(va, bytes, Access::Store, false)?;
        self.break_reservation(va);
        let width = Width::from_bytes(bytes).ok_or_else(Trap::undefined)?;
        let pa = self
            .translate(va, Access::Store)
            .map_err(|f| self.data_abort(va, f, Access::Store))?;
        self.charge();
        self.note_write(pa);
        self.publish();
        let space = self.space;
        let exchanged = match (space.try_view(), reservation) {
            (Some(view), Some(slot)) => view.store_exclusive_ram(slot, pa, width, expected, value),
            (Some(view), None) => view.compare_exchange_ram(pa, width, expected, value),
            // Losing the mapping during retopology cannot turn an exclusive
            // into an unchecked plain RAM write.
            (None, Some(_)) => Some(Ok(false)),
            (None, None) => None,
        };
        let done = match exchanged {
            Some(done) => done,
            None => self
                .tlb
                .write_phys(self.space, pa, width, value, self.base_attrs())
                .map(|()| true),
        };
        self.settle();
        match done {
            Ok(stored) => Ok(stored),
            Err(_) => {
                self.st.faults = self.st.faults.wrapping_add(1);
                Err(self.data_abort(va, mmu::Fault::External, Access::Store))
            }
        }
    }

    /// Whether an unaligned access of `bytes` bytes at `va` is allowed.
    ///
    /// `SCTLR_EL1.A` turns on alignment checking for normal loads and stores;
    /// exclusives and atomics require alignment regardless, which is why
    /// `always` exists as a separate argument rather than being folded into
    /// the `SCTLR` read.
    fn check_align(&self, va: u64, bytes: u64, kind: Access, always: bool) -> Result<(), Trap> {
        if va.is_multiple_of(bytes) {
            return Ok(());
        }
        if always || self.st.sys.sctlr & sctlr::A != 0 {
            // `kind` decides `ESR_ELx.ISS.WnR`, so an alignment fault on a
            // store reports a write and one on a load reports a read.
            return Err(self.data_abort(va, mmu::Fault::Alignment, kind));
        }
        Ok(())
    }

    /// Load `bytes` bytes, splitting an unaligned access into bytes.
    ///
    /// Each byte is translated separately, so an access straddling a page
    /// boundary faults on the half that is actually unmapped.
    ///
    /// One call is one access as an observer counts them
    /// (`core::exec::observe`): with a watch attached it is reported, at
    /// this width, once it has returned its bytes.
    pub(super) fn load(&mut self, va: u64, bytes: u64) -> Result<u64, Trap> {
        if self.observe.is_some() {
            return self.load_observed(va, bytes);
        }
        self.load_plain(va, bytes)
    }

    /// [`Exec::load`] itself, reporting to nobody.
    #[inline(always)]
    fn load_plain(&mut self, va: u64, bytes: u64) -> Result<u64, Trap> {
        self.check_align(va, bytes, Access::Load, false)?;
        if va.is_multiple_of(bytes) {
            let width = Width::from_bytes(bytes).ok_or_else(Trap::undefined)?;
            return self.read_once(va, width, Access::Load);
        }
        let mut value = 0u64;
        for i in 0..bytes {
            let byte = self.read_once(va.wrapping_add(i), Width::U8, Access::Load)?;
            value |= (byte & 0xff) << (8 * i);
        }
        Ok(value)
    }

    /// Store `bytes` bytes, splitting an unaligned access into bytes.
    ///
    /// One call is one access as an observer counts them: with a watch
    /// attached it is reported, at this width, once the bytes are in memory.
    pub(super) fn store(&mut self, va: u64, bytes: u64, value: u64) -> Result<(), Trap> {
        if self.observe.is_some() {
            return self.store_observed(va, bytes, value);
        }
        self.store_plain(va, bytes, value)
    }

    /// [`Exec::store`] itself, reporting to nobody. `Exec::store_observed`
    /// makes the same writes in the same order.
    #[inline(always)]
    fn store_plain(&mut self, va: u64, bytes: u64, value: u64) -> Result<(), Trap> {
        self.check_align(va, bytes, Access::Store, false)?;
        self.break_reservation(va);
        if va.is_multiple_of(bytes) {
            let width = Width::from_bytes(bytes).ok_or_else(Trap::undefined)?;
            return self.write_once(va, width, value);
        }
        for i in 0..bytes {
            self.write_once(va.wrapping_add(i), Width::U8, value >> (8 * i))?;
        }
        Ok(())
    }

    /// A store into the reserved granule breaks the **local** monitor, which
    /// is what makes a load-exclusive/store-exclusive pair fail when this core
    /// wrote the location in between.
    ///
    /// The global half is broken by `SpaceView::write_span`, on the physical
    /// address, for every observer including this one — so the two agree, and
    /// a store through a *different* virtual address onto the same physical
    /// granule is caught there even though it is invisible here.
    fn break_reservation(&mut self, va: u64) {
        if let Some(reserved) = self.st.exclusive
            && reserved == va >> 4
        {
            self.st.exclusive = None;
        }
    }

    /// Reserve the granule containing virtual `va`, whose translation is `pa`.
    ///
    /// Both monitors at once: DDI 0487 B2.9's local one holds the virtual
    /// granule a `STXR` compares, the global one the physical granule another
    /// observer's store has to clear. Sixteen bytes, because the 64-bit
    /// exclusive *pair* is one 16-byte access and has to fit inside a single
    /// granule.
    fn take_reservation(&mut self, va: u64, pa: u64) {
        self.st.exclusive = Some(va >> 4);
        if let Some(monitor) = self.monitor {
            monitor.reserve(pa);
        }
    }

    /// The load half of a load-exclusive: claim the granule, **then** read it.
    ///
    /// # Why that order, which is not the one this used to be in
    ///
    /// DDI 0487 B2.9 makes the reservation part of the load — one access takes
    /// the granule and returns its contents. Reserving *after* the read leaves
    /// a window one access wide in which another observer's store is invisible
    /// to the monitor, because this core's slot is not live yet and
    /// `ExclusiveMonitor::note_store` walks live slots only:
    ///
    /// ```text
    /// core 0                      core 1
    /// ldxr: read [x0] -> 5
    ///                             stadd [x0]: 5 -> 6   (breaks no slot)
    /// ldxr: reserve
    /// ...
    /// stxr: reservation holds, so it writes 6 — core 1's update is gone
    /// ```
    ///
    /// That is not a lock's problem and no lock fixes it: core 1's store is
    /// architecturally allowed to be there, and the monitor is exactly the
    /// object that is supposed to notice it. `tests/a64_lse_atomicity.rs`
    /// measured this at **46 lost updates of 120 000** with the bus lock
    /// already closing the other window, and at zero once the order was
    /// reversed. Reversing it costs nothing — the same translation, the same
    /// read.
    ///
    /// # It is necessary and it is not sufficient
    ///
    /// Both callers hold the bus lock across this, and an earlier round of
    /// this file argued they did not need to. They do: `write_span` breaks
    /// reservations *before* it transfers, so a sibling's committing store has
    /// a window inside it in which this reservation can be claimed and this
    /// read can return the pre-store value. [`Exec::exclusive`]'s
    /// load-exclusive arm draws that interleaving. Claiming first is what
    /// makes the *monitor* see a store it would otherwise miss; the lock is
    /// what makes the claim and the read one transaction against a sibling in
    /// the act of storing. Neither replaces the other.
    ///
    /// # What it changes on a fault
    ///
    /// A load-exclusive that translates and then takes an external abort now
    /// leaves the monitor **cleared** rather than holding what it held before.
    /// The architecture licenses that directly — B2.9 permits a monitor to be
    /// cleared spuriously, and a guest's retry loop absorbs it — while the
    /// alternative it replaces does not exist: leaving the *new* reservation
    /// standing after a read that never happened would let a later `STXR`
    /// commit against a granule this core never loaded.
    fn reserve_then_read(&mut self, va: u64, width: Width) -> Result<u64, Trap> {
        let pa = self.translate_for(va, Access::Load)?;
        self.take_reservation(va, pa);
        match self.read_at(va, pa, width, Access::Load) {
            Ok(value) => Ok(value),
            Err(trap) => {
                self.drop_reservation();
                Err(trap)
            }
        }
    }

    /// Whether the reservation on `va` still stands in **both** monitors.
    ///
    /// A core with no slot in the space's monitor — the `usermode` core-count
    /// ceiling, and nothing else — falls back to the local half alone, which
    /// is what every core did before the global monitor existed.
    fn reservation_holds(&self, va: u64) -> bool {
        self.st.exclusive == Some(va >> 4) && self.monitor.is_none_or(MonitorSlot::holds)
    }

    /// Give up the reservation, in both monitors.
    fn drop_reservation(&mut self) {
        self.st.clear_local_reservation();
        if let Some(monitor) = self.monitor {
            monitor.clear();
        }
    }

    /// Remember the guest-physical page a write landed on.
    ///
    /// De-duplicated against what is already there, because a split store
    /// makes up to eight writes into at most two pages.
    #[inline]
    fn note_write(&mut self, phys: u64) {
        let page = phys & !mmu::PAGE_MASK;
        if self.wrote[..self.wrote_n as usize].contains(&page) {
            return;
        }
        if (self.wrote_n as usize) < self.wrote.len() {
            self.wrote[self.wrote_n as usize] = page;
            self.wrote_n += 1;
        }
    }

    /// Resolve `va` as an instruction fetch would, charging the walk.
    ///
    /// What the translated engine owes at every block boundary: the entry
    /// translation a block skips but the instruction it replaced made. It is
    /// the *fetch* path — execute permission, the same TLB, the same walk
    /// charge — rather than `debug_translate`, whose whole purpose is to have
    /// none of those effects, and it includes the PC alignment check because
    /// `Exec::fetch` raises that before it translates anything.
    ///
    /// Gated on the same pair as [`engine`](super::engine), its only caller —
    /// the frontend *and* the translation runtime — because a build with the
    /// interpreter alone never compiles that module and `-D warnings` makes
    /// the resulting dead-code warning fatal in the per-feature sweep.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    pub(super) fn translate_fetch(&mut self, va: u64) -> Result<u64, Trap> {
        if va & 3 != 0 {
            return Err(Trap {
                ec: ec::PC_ALIGN,
                iss: 0,
                far: Some(va),
                advance: false,
            });
        }
        self.translate(va, Access::Fetch)
            .map_err(|f| self.insn_abort(va, f))
    }

    /// Fetch the instruction at `pc`.
    fn fetch(&mut self) -> Result<u32, Trap> {
        let pc = self.st.pc;
        if pc & 3 != 0 {
            return Err(Trap {
                ec: ec::PC_ALIGN,
                iss: 0,
                far: Some(pc),
                advance: false,
            });
        }
        // `read_once(pc, Width::U32, Access::Fetch)`, written out — the same
        // translation, the same tick, the same read and the same two aborts
        // — because it is the one read every instruction makes and it was
        // making it through three calls that each took the width and the kind
        // of access as run-time values: `translate_for`, `read_at`, and a
        // `DirectSpan::read_value` that could not be specialised for a word.
        // Here both are constants and the hit is inline, which took 74 host
        // instructions off every guest instruction (550 to 476 on an
        // arithmetic loop, under callgrind).
        let pa = match self.translate(pc, Access::Fetch) {
            Ok(pa) => pa,
            Err(fault) => return Err(self.insn_abort(pc, fault)),
        };
        self.charge();
        let attrs = self.base_attrs().with_purpose(AccessPurpose::FETCH);
        match self.tlb.fetch_phys(self.space, pa, Width::U32, attrs) {
            Ok(word) => Ok(word as u32),
            Err(_) => {
                self.st.faults = self.st.faults.wrapping_add(1);
                Err(self.insn_abort(pc, mmu::Fault::External))
            }
        }
    }

    // -----------------------------------------------------------------
    // Dispatch
    // -----------------------------------------------------------------

    /// Fetch, decode and execute one instruction.
    fn execute(&mut self) -> Result<(), Trap> {
        let word = self.fetch()?;
        let insn = isa::decode(word, self.cfg.features).ok_or_else(Trap::undefined)?;
        // An encoding its decode pseudocode rejects is `UNDEFINED` before its
        // operation runs a line: ahead of the SIMD&FP access trap and of
        // `CheckSPAlignment()`, both of which are operation (DDI 0487, each
        // load/store's "Decode" before its "Operation"). Without this, a
        // reserved encoding with a misaligned `SP` reported an SP alignment
        // fault.
        if insn.fmt.checks_sp_alignment() && isa::ldst_unallocated(word, insn.fmt) {
            return Err(Trap::undefined());
        }
        if insn.is_extension() {
            // `LDAPR` and `LDAPUR`/`STLUR` address memory through `Xn|SP`
            // and owe the same check as the base loads and stores.
            self.check_sp_alignment(word, insn)?;
            return self.ext_execute(word, insn);
        }
        if insn.feat.is_simd_fp() {
            // One check for the whole family, keyed off the table's own
            // feature column: every SIMD&FP encoding traps here and nothing
            // else does, so there is no list to keep in step with the rows.
            // `CPACR_EL1.FPEN` is a trap on the *register file*, which is why
            // it covers Advanced SIMD and scalar floating point alike.
            if self.st.sys.fp_access_trapped() {
                return Err(self.fp_trap());
            }
            // After the access check, as in the SIMD&FP loads' pseudocode:
            // `CheckFPAdvSIMDEnabled64()` comes first.
            self.check_sp_alignment(word, insn)?;
            return if insn.feat == isa::Feat::AdvSimd {
                self.simd_execute(word, insn.op, insn.fmt)
            } else {
                self.fp_execute(word, insn.op, insn.fmt)
            };
        }
        self.check_sp_alignment(word, insn)?;
        if insn.fmt.is_load_store() {
            return self.load_store(word, insn.fmt);
        }
        match insn.fmt {
            Fmt::LdStExclusive | Fmt::StoreExclusive => return self.exclusive(word, insn.fmt),
            Fmt::LoadExclusivePair | Fmt::StoreExclusivePair => {
                return self.exclusive_pair(word, insn.fmt);
            }
            Fmt::Atomic => return self.atomic(word, insn.op),
            Fmt::AtomicPair => return self.atomic_pair(word),
            _ => {}
        }
        self.data_processing(word, insn.op, insn.fmt)
    }

    /// `CheckSPAlignment()` for a memory access based on `SP`.
    ///
    /// DDI 0487 `aarch64/functions/memory/CheckSPAlignment`: when the base
    /// register is `SP` and `SCTLR_EL1.SA0` (at EL0) or `SCTLR_EL1.SA` (at
    /// EL1) is set, an `SP` that is not 16-byte aligned raises an SP alignment
    /// fault — `ESR_ELx.EC == 0x26`, ISS zero, no `FAR`, returning to the
    /// instruction (`AArch64.SPAlignmentFault()`). It is the *base* that is
    /// checked, before any offset or write-back, so `LDR X0, [SP, #8]` with an
    /// aligned `SP` is fine and `STR X0, [SP, #-8]!` with a misaligned one is
    /// not. `PSTATE.EL` decides which bit applies, so an `LDTR` at EL1 is
    /// checked against `SA`. The prefetches are exempt: their pseudocode
    /// skips the check for `MemOp_PREFETCH`.
    #[inline]
    fn check_sp_alignment(&self, word: u32, insn: &isa::Insn) -> Result<(), Trap> {
        if !insn.fmt.checks_sp_alignment()
            || isa::rn(word) != 31
            || matches!(insn.op, Op::PrfmImm | Op::Prfum | Op::PrfmReg)
        {
            return Ok(());
        }
        self.sp_alignment()
    }

    /// The check itself, for the callers that have already decided the base
    /// is `SP` — [`Exec::check_sp_alignment`] and `LDRAA`.
    fn sp_alignment(&self) -> Result<(), Trap> {
        let bit = if self.st.sys.el == El::El0 {
            sctlr::SA0
        } else {
            sctlr::SA
        };
        if self.st.sys.sctlr & bit != 0 && !self.read_reg(31, 64, true).is_multiple_of(16) {
            return Err(Trap {
                ec: ec::SP_ALIGN,
                iss: 0,
                far: None,
                advance: false,
            });
        }
        Ok(())
    }

    /// Everything that is not a load or a store.
    #[allow(clippy::too_many_lines)]
    fn data_processing(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let width = isa::datasize(word);
        let d = isa::rd(word);
        let n = isa::rn(word);
        let m = isa::rm(word);
        let rd_sp = fmt.rd_is_sp();
        let rn_sp = fmt.rn_is_sp();

        match op {
            // -- PC-relative addressing ------------------------------------
            Op::Adr | Op::Adrp => {
                let imm = isa::sext(
                    ((isa::field(word, 23, 5) as u64) << 2) | u64::from(isa::field(word, 30, 29)),
                    21,
                );
                let value = if op == Op::Adrp {
                    (self.this_pc & !0xfff).wrapping_add((imm as u64) << 12)
                } else {
                    self.this_pc.wrapping_add(imm as u64)
                };
                self.write_reg(d, 64, false, value);
            }

            // -- add/subtract (immediate) ----------------------------------
            Op::AddImm | Op::AddsImm | Op::SubImm | Op::SubsImm => {
                let shift = isa::field(word, 23, 22);
                // `sh` is one bit; `0b1x` is unallocated.
                if shift > 1 {
                    return Err(Trap::undefined());
                }
                let imm = u64::from(isa::imm12(word)) << (12 * shift);
                let subtract = matches!(op, Op::SubImm | Op::SubsImm);
                let sets_flags = matches!(op, Op::AddsImm | Op::SubsImm);
                let a = self.read_reg(n, width, rn_sp);
                let (result, flags) = if subtract {
                    isa::add_with_carry(a, !imm, true, width)
                } else {
                    isa::add_with_carry(a, imm, false, width)
                };
                if sets_flags {
                    self.st.sys.nzcv = flags;
                }
                self.write_reg(d, width, rd_sp, result);
            }

            // -- logical (immediate) ---------------------------------------
            Op::AndImm | Op::OrrImm | Op::EorImm | Op::AndsImm => {
                let (imm, _) = isa::decode_bit_masks(
                    isa::n_bit(word),
                    isa::imms(word),
                    isa::immr(word),
                    true,
                    width,
                )
                .ok_or_else(Trap::undefined)?;
                let a = self.read_reg(n, width, false);
                let result = match op {
                    Op::AndImm | Op::AndsImm => a & imm,
                    Op::OrrImm => a | imm,
                    _ => a ^ imm,
                };
                if op == Op::AndsImm {
                    self.set_logical_flags(result, width);
                }
                self.write_reg(d, width, rd_sp, result);
            }

            // -- move wide -------------------------------------------------
            Op::Movn | Op::Movz | Op::Movk => {
                let hw = isa::field(word, 22, 21);
                // A 32-bit move may only shift by 0 or 16.
                if width == 32 && hw > 1 {
                    return Err(Trap::undefined());
                }
                let pos = hw * 16;
                let imm = u64::from(isa::imm16(word)) << pos;
                let result = match op {
                    Op::Movz => imm,
                    Op::Movn => !imm,
                    _ => {
                        let old = self.read_reg(d, width, false);
                        (old & !(0xffffu64 << pos)) | imm
                    }
                };
                self.write_reg(d, width, false, result);
            }

            // -- bitfield --------------------------------------------------
            Op::Sbfm | Op::Bfm | Op::Ubfm => {
                // `N` must match `sf`, and the fields must fit the operand.
                if isa::n_bit(word) != u32::from(isa::sf(word)) {
                    return Err(Trap::undefined());
                }
                let r = isa::immr(word);
                let s = isa::imms(word);
                // DDI 0487 C6: the 32-bit variant requires `immr<5>` and
                // `imms<5>` to be zero. `DecodeBitMasks` does not catch it —
                // it only checks that the *element* fits, and a six-bit field
                // naming bit 55 of a 32-bit register produces an element that
                // fits perfectly well.
                if !isa::sf(word) && (r | s) >= 32 {
                    return Err(Trap::undefined());
                }
                let (wmask, tmask) = isa::decode_bit_masks(isa::n_bit(word), s, r, false, width)
                    .ok_or_else(Trap::undefined)?;
                let src = self.read_reg(n, width, false);
                let rotated = ShiftKind::Ror.apply(src, r, width);
                let result = match op {
                    Op::Ubfm => rotated & wmask & tmask,
                    Op::Sbfm => {
                        // The sign is the source's bit `S`, replicated above
                        // the field.
                        let top = if src & (1u64 << (s % width)) != 0 {
                            isa::ones(width)
                        } else {
                            0
                        };
                        (top & !tmask) | (rotated & wmask & tmask)
                    }
                    _ => {
                        let dst = self.read_reg(d, width, false);
                        let bot = (dst & !wmask) | (rotated & wmask);
                        (dst & !tmask) | (bot & tmask)
                    }
                };
                self.write_reg(d, width, false, result);
            }

            Op::Extr => {
                if isa::n_bit(word) != u32::from(isa::sf(word)) {
                    return Err(Trap::undefined());
                }
                let lsb = isa::imms(word);
                if lsb >= width {
                    return Err(Trap::undefined());
                }
                let hi = self.read_reg(n, width, false);
                let lo = self.read_reg(m, width, false);
                let result = if lsb == 0 {
                    lo
                } else {
                    (lo >> lsb) | (hi << (width - lsb))
                };
                self.write_reg(d, width, false, result);
            }

            // -- branches --------------------------------------------------
            Op::B | Op::Bl => {
                if op == Op::Bl {
                    self.st.x[30] = self.this_pc.wrapping_add(4);
                }
                self.next_pc = self.branch_addr(self.this_pc.wrapping_add(isa::imm26(word) as u64));
            }
            Op::Bcond => {
                if isa::cond_lo(word).holds(self.st.sys.nzcv) {
                    self.next_pc =
                        self.branch_addr(self.this_pc.wrapping_add(isa::imm19(word) as u64));
                }
            }
            Op::Cbz | Op::Cbnz => {
                let value = self.read_reg(isa::rd(word), width, false);
                let taken = if op == Op::Cbz {
                    value == 0
                } else {
                    value != 0
                };
                if taken {
                    self.next_pc =
                        self.branch_addr(self.this_pc.wrapping_add(isa::imm19(word) as u64));
                }
            }
            Op::Tbz | Op::Tbnz => {
                // The bit position is split: bit 31 is its top bit, and it
                // also decides the operand width.
                let pos = (u32::from(isa::sf(word)) << 5) | isa::field(word, 23, 19);
                let value = self.read_reg(isa::rd(word), 64, false);
                let set = value & (1u64 << pos) != 0;
                let taken = if op == Op::Tbz { !set } else { set };
                if taken {
                    self.next_pc =
                        self.branch_addr(self.this_pc.wrapping_add(isa::imm14(word) as u64));
                }
            }
            Op::Br | Op::Blr | Op::Ret => {
                let target = self.read_reg(n, 64, false);
                if op == Op::Blr {
                    self.st.x[30] = self.this_pc.wrapping_add(4);
                }
                self.next_pc = self.branch_addr(target);
            }
            Op::Eret => {
                if self.st.sys.el != El::El1 {
                    return Err(Trap::undefined());
                }
                let spsr = self.st.sys.spsr_el1;
                let elr = self.st.sys.elr_el1;
                if !self.st.sys.restore_pstate(spsr) {
                    return Err(Trap::undefined());
                }
                self.drop_reservation();
                self.next_pc = self.branch_addr(elr);
            }

            // -- branches that authenticate (FEAT_PAuth) -------------------
            //
            // DDI 0487 C6.2 `BRAA`, `BLRAA`, `RETAA`, `ERETAA`: authenticate,
            // then branch exactly as the plain form would. The authenticated
            // address is not written back, and with `FEAT_FPACCOMBINE` a
            // failure faults here — before `X30` is written — rather than
            // branching to a corrupted address.
            Op::Braa | Op::Brab | Op::Blraa | Op::Blrab => {
                let key = if matches!(op, Op::Braa | Op::Blraa) {
                    Key::Ia
                } else {
                    Key::Ib
                };
                // `Rm` is bits 4:0 in this encoding, not 20:16.
                let modifier = self.read_reg(d, 64, true);
                let target = self.pac_auth(key, self.read_reg(n, 64, false), modifier)?;
                if matches!(op, Op::Blraa | Op::Blrab) {
                    self.st.x[30] = self.this_pc.wrapping_add(4);
                }
                self.next_pc = self.branch_addr(target);
            }
            Op::Braaz | Op::Brabz | Op::Blraaz | Op::Blrabz => {
                let key = if matches!(op, Op::Braaz | Op::Blraaz) {
                    Key::Ia
                } else {
                    Key::Ib
                };
                let target = self.pac_auth(key, self.read_reg(n, 64, false), 0)?;
                if matches!(op, Op::Blraaz | Op::Blrabz) {
                    self.st.x[30] = self.this_pc.wrapping_add(4);
                }
                self.next_pc = self.branch_addr(target);
            }
            Op::Retaa | Op::Retab => {
                let key = if op == Op::Retaa { Key::Ia } else { Key::Ib };
                let sp = self.st.sys.sp();
                let target = self.pac_auth(key, self.st.x[30], sp)?;
                self.next_pc = self.branch_addr(target);
            }
            Op::Eretaa | Op::Eretab => {
                // "ERETAA and ERETAB are UNDEFINED at EL0."
                if self.st.sys.el != El::El1 {
                    return Err(Trap::undefined());
                }
                let key = if op == Op::Eretaa { Key::Ia } else { Key::Ib };
                // The modifier is the *current* stack pointer, read before
                // `restore_pstate` can change which one that is.
                let sp = self.st.sys.sp();
                let elr = self.pac_auth(key, self.st.sys.elr_el1, sp)?;
                let spsr = self.st.sys.spsr_el1;
                if !self.st.sys.restore_pstate(spsr) {
                    return Err(Trap::undefined());
                }
                self.drop_reservation();
                self.next_pc = self.branch_addr(elr);
            }
            Op::Ldraa | Op::Ldrab => return self.load_authenticated(word, op),

            // -- exception generation --------------------------------------
            Op::Svc => {
                return Err(Trap {
                    ec: ec::SVC64,
                    iss: u64::from(isa::imm16(word)),
                    far: None,
                    advance: true,
                });
            }
            Op::Brk => {
                return Err(Trap {
                    ec: ec::BRK64,
                    iss: u64::from(isa::imm16(word)),
                    far: None,
                    advance: false,
                });
            }
            // No EL2 and no EL3, so a call to a level this core does not have
            // is UNDEFINED — *unless* the board said it has firmware behind
            // that instruction, in which case the call is serviced here.
            // `psci` argues why that is a board's decision to make and what
            // the honest alternative would have cost.
            Op::Hvc | Op::Smc => {
                let conduit = match op {
                    Op::Hvc => psci::Conduit::Hvc,
                    _ => psci::Conduit::Smc,
                };
                if self.cfg.psci != conduit {
                    return Err(Trap::undefined());
                }
                let args = [self.st.x[0], self.st.x[1], self.st.x[2], self.st.x[3]];
                let outcome = psci::call(
                    self.st.sys.el,
                    psci::Siblings {
                        cluster: self.lines.cluster().map(Arc::as_ref),
                        cpus: self.cfg.cpus,
                        me: self.lines,
                    },
                    args,
                );
                self.st.x[0] = outcome.x0;
                match outcome.effect {
                    psci::Effect::None => {}
                    // Latched rather than acted on: what a board does about a
                    // power request is the board's, and the wire out is driven
                    // once the execution lock is released.
                    psci::Effect::Poweroff => {
                        self.lines.request_power(PowerRequest::Poweroff);
                    }
                    psci::Effect::Reboot => self.lines.request_power(PowerRequest::Reboot),
                }
            }
            Op::Hlt => return Err(Trap::undefined()),

            // -- hints and barriers ----------------------------------------
            Op::Nop | Op::Yield | Op::Sev | Op::Sevl | Op::Hint => {}
            // The pointer-authentication hints. Each is a `NOP` when its key's
            // `SCTLR_EL1` enable is clear — `pac_add` and `pac_auth` return
            // the operand unchanged then, which is `AddPACIA`'s own rule —
            // and `XPACLRI` strips whatever the enables say.
            Op::Pacia1716 | Op::Pacib1716 => {
                let key = if op == Op::Pacia1716 {
                    Key::Ia
                } else {
                    Key::Ib
                };
                self.st.x[17] = self.pac_add(key, self.st.x[17], self.st.x[16]);
            }
            Op::Autia1716 | Op::Autib1716 => {
                let key = if op == Op::Autia1716 {
                    Key::Ia
                } else {
                    Key::Ib
                };
                self.st.x[17] = self.pac_auth(key, self.st.x[17], self.st.x[16])?;
            }
            Op::Paciaz | Op::Pacibz | Op::Paciasp | Op::Pacibsp => {
                let key = if matches!(op, Op::Paciaz | Op::Paciasp) {
                    Key::Ia
                } else {
                    Key::Ib
                };
                let modifier = if matches!(op, Op::Paciasp | Op::Pacibsp) {
                    self.st.sys.sp()
                } else {
                    0
                };
                self.st.x[30] = self.pac_add(key, self.st.x[30], modifier);
            }
            Op::Autiaz | Op::Autibz | Op::Autiasp | Op::Autibsp => {
                let key = if matches!(op, Op::Autiaz | Op::Autiasp) {
                    Key::Ia
                } else {
                    Key::Ib
                };
                let modifier = if matches!(op, Op::Autiasp | Op::Autibsp) {
                    self.st.sys.sp()
                } else {
                    0
                };
                self.st.x[30] = self.pac_auth(key, self.st.x[30], modifier)?;
            }
            Op::Xpaclri => {
                self.st.x[30] = pac::strip(self.st.x[30], false, self.st.sys.tcr);
            }
            // `WFE` waits for an event, and this core models no event
            // register — so it retires rather than stalling, which is always
            // an architecturally legal wake-up and cannot deadlock a guest
            // whose `SEV` would come from a core that does not exist here.
            //
            // Which is also why `SCTLR_EL1.nTWE` has nothing to trap: the
            // control applies "if the instruction would otherwise have caused
            // the PE to enter a low-power state" (DDI 0487C.a D10.2.100), and
            // this one never does — "the traps on WFE of WFI are not
            // guaranteed to be taken ... The only guarantee is that if the
            // instruction does not complete in finite time in the absence of
            // a Wakeup event, the trap will be taken."
            Op::Wfe => {}
            // `WFI` does wait, so EL0's is EL1's to allow. DDI 0487C.a C6.2:
            // "if !InterruptPending() then if PSTATE.EL == EL0 then
            // AArch64.CheckForWFxTrap(EL1, FALSE); ... WaitForInterrupt();",
            // where the trap is taken when "SCTLR[].nTWI == '0'". The
            // syndrome is `AArch64.WFxTrap`'s: "exception.syndrome<24:20> =
            // ConditionSyndrome(); exception.syndrome<0> = if is_wfe then '1'
            // else '0';" — `CV` set and `COND` 0b1110 from AArch64 — and the
            // preferred return is the `WFI` itself.
            Op::Wfi => {
                let pending = self.lines.pending() != 0 || self.timer_irq();
                if !pending && self.st.sys.el == El::El0 && self.st.sys.sctlr & sctlr::NTWI == 0 {
                    return Err(Trap {
                        ec: ec::WF,
                        iss: (1 << 24) | (0b1110 << 20),
                        far: None,
                        advance: false,
                    });
                }
                self.st.wfi = true;
            }
            // A barrier is the guest asking for ordering **stronger than its
            // own baseline**, so "this core completes every access before the
            // next" does not answer it. It answers the emulator's half: the
            // accesses do leave in program order. The other half is the host,
            // which sees each of them as a relaxed atomic and is free to move
            // them — an x86-64 host hands a store-then-load reordering back to
            // a guest whose `DMB` just paid to remove it, and an AArch64 host
            // adds store-store and load-load. So: one host fence, on the one
            // instruction that asked for it.
            //
            // `ISB` is **not** in this arm. Arm DDI 0487 D24.2 (`ISB`) defines
            // it as context synchronization — it orders this PE's own
            // instruction *fetch* against what came before it, and orders no
            // data access against any other observer, which is why the
            // architecture pairs it with a `DSB` whenever data ordering is
            // wanted. That split is worth having rather than tidy: `ISB` is
            // 31% of the barrier stream in an arm64 Linux boot (213 000 against
            // `DSB`/`DMB`'s 479 000 over 876 million instructions), and only
            // the ones in this arm leave the lifted subset — see `lift`.
            Op::Dsb | Op::Dmb => sync::fence(sync::Ordering::SeqCst),
            Op::Isb => {}
            // `CLREX` clears the local monitor, and the architecture allows
            // it to clear the global one too. Clearing both keeps the two
            // halves from disagreeing, and a guest that executes `CLREX` is
            // telling us it does not want the reservation.
            Op::Clrex => self.drop_reservation(),

            // -- PSTATE and system registers -------------------------------
            Op::MsrSpsel => {
                self.require_el1()?;
                self.st.sys.spsel = isa::field(word, 11, 8) & 1 != 0;
            }
            Op::MsrDaifset | Op::MsrDaifclr => {
                // DDI 0487C.a C6.2.174 (`MSR` immediate): "if op1 == '011' &&
                // PSTATE.EL == EL0 && (IsInHost() || SCTLR_EL1.UMA == '0')
                // then AArch64.SystemRegisterTrap(EL1, '00', op2, op1, '0100',
                // '11111', CRm, '0')" — a trap, not UNDEFINED, and no trap at
                // all once the kernel has set `UMA`.
                self.check_el0_gate(sctlr::UMA, word, false)?;
                // The immediate's four bits are D, A, I, F in that order, and
                // `DAIF` holds them at bits 9:6.
                let bits = u64::from(isa::field(word, 11, 8)) << 6;
                if op == Op::MsrDaifset {
                    self.st.sys.daif |= bits;
                } else {
                    self.st.sys.daif &= !bits;
                }
            }
            Op::Mrs => {
                let value = self.read_sysreg(word)?;
                self.write_reg(isa::rd(word), 64, false, value);
            }
            Op::Msr => {
                let value = self.read_reg(isa::rd(word), 64, false);
                self.write_sysreg(word, value)?;
            }
            Op::Sys | Op::Sysl => self.system_op(word)?,

            // -- literal loads ---------------------------------------------
            Op::LdrLitW | Op::LdrLitX | Op::LdrswLit => {
                let addr = self.this_pc.wrapping_add(isa::imm19(word) as u64);
                let (bytes, dest_width, signed) = match op {
                    Op::LdrLitW => (4, 32, false),
                    Op::LdrLitX => (8, 64, false),
                    _ => (4, 64, true),
                };
                let value = self.load(addr, bytes)?;
                let value = if signed {
                    isa::sext(value, 32) as u64
                } else {
                    value
                };
                self.write_reg(isa::rd(word), dest_width, false, value);
            }
            Op::PrfmLit => {}

            // -- logical and arithmetic, shifted register ------------------
            Op::AndShift
            | Op::BicShift
            | Op::OrrShift
            | Op::OrnShift
            | Op::EorShift
            | Op::EonShift
            | Op::AndsShift
            | Op::BicsShift => {
                let amount = isa::shift_amount(word);
                if width == 32 && amount >= 32 {
                    return Err(Trap::undefined());
                }
                let shift = ShiftKind::from_bits(isa::shift_type(word));
                let operand = shift.apply(self.read_reg(m, width, false), amount, width);
                let invert = matches!(
                    op,
                    Op::BicShift | Op::OrnShift | Op::EonShift | Op::BicsShift
                );
                let operand = if invert {
                    !operand & isa::ones(width)
                } else {
                    operand
                };
                let a = self.read_reg(n, width, false);
                let result = match op {
                    Op::AndShift | Op::BicShift | Op::AndsShift | Op::BicsShift => a & operand,
                    Op::OrrShift | Op::OrnShift => a | operand,
                    _ => a ^ operand,
                };
                if matches!(op, Op::AndsShift | Op::BicsShift) {
                    self.set_logical_flags(result, width);
                }
                self.write_reg(d, width, false, result);
            }
            Op::AddShift | Op::AddsShift | Op::SubShift | Op::SubsShift => {
                let amount = isa::shift_amount(word);
                let shift_bits = isa::shift_type(word);
                // `ROR` is not an addressing mode for add and subtract.
                if shift_bits == 3 || (width == 32 && amount >= 32) {
                    return Err(Trap::undefined());
                }
                let shift = ShiftKind::from_bits(shift_bits);
                let operand = shift.apply(self.read_reg(m, width, false), amount, width);
                let subtract = matches!(op, Op::SubShift | Op::SubsShift);
                let a = self.read_reg(n, width, false);
                let (result, flags) = if subtract {
                    isa::add_with_carry(a, !operand, true, width)
                } else {
                    isa::add_with_carry(a, operand, false, width)
                };
                if matches!(op, Op::AddsShift | Op::SubsShift) {
                    self.st.sys.nzcv = flags;
                }
                self.write_reg(d, width, false, result);
            }
            Op::AddExt | Op::AddsExt | Op::SubExt | Op::SubsExt => {
                let option = isa::extend_option(word);
                let amount = isa::field(word, 12, 10);
                if amount > 4 {
                    return Err(Trap::undefined());
                }
                let operand =
                    isa::extend_reg(self.read_reg(m, 64, false), option, amount) & isa::ones(width);
                let subtract = matches!(op, Op::SubExt | Op::SubsExt);
                let a = self.read_reg(n, width, rn_sp);
                let (result, flags) = if subtract {
                    isa::add_with_carry(a, !operand, true, width)
                } else {
                    isa::add_with_carry(a, operand, false, width)
                };
                if matches!(op, Op::AddsExt | Op::SubsExt) {
                    self.st.sys.nzcv = flags;
                }
                self.write_reg(d, width, rd_sp, result);
            }
            Op::Adc | Op::Adcs | Op::Sbc | Op::Sbcs => {
                let a = self.read_reg(n, width, false);
                let b = self.read_reg(m, width, false);
                let subtract = matches!(op, Op::Sbc | Op::Sbcs);
                let carry = self.st.sys.nzcv.c();
                let (result, flags) = if subtract {
                    isa::add_with_carry(a, !b & isa::ones(width), carry, width)
                } else {
                    isa::add_with_carry(a, b, carry, width)
                };
                if matches!(op, Op::Adcs | Op::Sbcs) {
                    self.st.sys.nzcv = flags;
                }
                self.write_reg(d, width, false, result);
            }

            // -- conditional -----------------------------------------------
            Op::CcmnReg | Op::CcmpReg | Op::CcmnImm | Op::CcmpImm => {
                let cond = isa::cond_hi(word);
                if cond.holds(self.st.sys.nzcv) {
                    let a = self.read_reg(n, width, false);
                    let b = if matches!(op, Op::CcmnImm | Op::CcmpImm) {
                        u64::from(isa::rm(word))
                    } else {
                        self.read_reg(m, width, false)
                    };
                    let subtract = matches!(op, Op::CcmpReg | Op::CcmpImm);
                    let (_, flags) = if subtract {
                        isa::add_with_carry(a, !b & isa::ones(width), true, width)
                    } else {
                        isa::add_with_carry(a, b, false, width)
                    };
                    self.st.sys.nzcv = flags;
                } else {
                    self.st.sys.nzcv = Nzcv::from_nibble(word & 0xf);
                }
            }
            Op::Csel | Op::Csinc | Op::Csinv | Op::Csneg => {
                let cond = isa::cond_hi(word);
                let result = if cond.holds(self.st.sys.nzcv) {
                    self.read_reg(n, width, false)
                } else {
                    let b = self.read_reg(m, width, false);
                    match op {
                        Op::Csel => b,
                        Op::Csinc => b.wrapping_add(1),
                        Op::Csinv => !b,
                        _ => (!b).wrapping_add(1),
                    }
                };
                self.write_reg(d, width, false, result);
            }

            // -- two-source ------------------------------------------------
            Op::Udiv | Op::Sdiv => {
                let a = self.read_reg(n, width, false);
                let b = self.read_reg(m, width, false);
                // DDI 0487: a division by zero produces zero, and does not
                // trap. There is no divide-by-zero exception in A64.
                let result = if b == 0 {
                    0
                } else if op == Op::Udiv {
                    a / b
                } else {
                    // Signed, on the operand width, with the most-negative
                    // divided by -1 wrapping rather than trapping.
                    let sa = isa::sext(a, width);
                    let sb = isa::sext(b, width);
                    sa.wrapping_div(sb) as u64
                };
                self.write_reg(d, width, false, result);
            }
            Op::Lslv | Op::Lsrv | Op::Asrv | Op::Rorv => {
                let a = self.read_reg(n, width, false);
                // The shift amount is taken modulo the operand width, which is
                // why an A64 shift by 64 is a no-op rather than a zero.
                let amount = (self.read_reg(m, width, false) % u64::from(width)) as u32;
                let kind = match op {
                    Op::Lslv => ShiftKind::Lsl,
                    Op::Lsrv => ShiftKind::Lsr,
                    Op::Asrv => ShiftKind::Asr,
                    _ => ShiftKind::Ror,
                };
                self.write_reg(d, width, false, kind.apply(a, amount, width));
            }
            Op::Crc32b
            | Op::Crc32h
            | Op::Crc32w
            | Op::Crc32x
            | Op::Crc32cb
            | Op::Crc32ch
            | Op::Crc32cw
            | Op::Crc32cx => {
                let acc = self.read_reg(n, 32, false) as u32;
                let (bytes, castagnoli) = match op {
                    Op::Crc32b => (1, false),
                    Op::Crc32h => (2, false),
                    Op::Crc32w => (4, false),
                    Op::Crc32x => (8, false),
                    Op::Crc32cb => (1, true),
                    Op::Crc32ch => (2, true),
                    Op::Crc32cw => (4, true),
                    _ => (8, true),
                };
                let value = self.read_reg(m, if bytes == 8 { 64 } else { 32 }, false);
                let result = crate::crypto::crc32(acc, value, bytes, castagnoli);
                self.write_reg(d, 32, false, u64::from(result));
            }

            // -- one-source ------------------------------------------------
            Op::Rbit => {
                let a = self.read_reg(n, width, false);
                let result = if width == 32 {
                    u64::from((a as u32).reverse_bits())
                } else {
                    a.reverse_bits()
                };
                self.write_reg(d, width, false, result);
            }
            Op::Rev16 => {
                let a = self.read_reg(n, width, false);
                let mut result = 0u64;
                for i in 0..width / 16 {
                    let half = (a >> (16 * i)) & 0xffff;
                    result |= u64::from((half as u16).swap_bytes()) << (16 * i);
                }
                self.write_reg(d, width, false, result);
            }
            Op::Rev32 => {
                let a = self.read_reg(n, 64, false);
                let lo = u64::from((a as u32).swap_bytes());
                let hi = u64::from(((a >> 32) as u32).swap_bytes());
                self.write_reg(d, 64, false, lo | (hi << 32));
            }
            Op::RevW => {
                let a = self.read_reg(n, 32, false) as u32;
                self.write_reg(d, 32, false, u64::from(a.swap_bytes()));
            }
            Op::RevX => {
                let a = self.read_reg(n, 64, false);
                self.write_reg(d, 64, false, a.swap_bytes());
            }
            // -- pointer authentication, data-processing forms -------------
            //
            // DDI 0487 C6.2 `PACIA` .. `AUTDB` with a modifier in `Xn|SP`,
            // their `Z` forms with a zero modifier, `XPACI`/`XPACD`, and
            // `PACGA`. Always 64-bit: the encodings have `sf` fixed.
            Op::Pacia | Op::Pacib | Op::Pacda | Op::Pacdb => {
                let key = Exec::pac_key(op);
                let modifier = self.read_reg(n, 64, true);
                let value = self.pac_add(key, self.read_reg(d, 64, false), modifier);
                self.write_reg(d, 64, false, value);
            }
            Op::Paciza | Op::Pacizb | Op::Pacdza | Op::Pacdzb => {
                let key = Exec::pac_key(op);
                let value = self.pac_add(key, self.read_reg(d, 64, false), 0);
                self.write_reg(d, 64, false, value);
            }
            Op::Autia | Op::Autib | Op::Autda | Op::Autdb => {
                let key = Exec::pac_key(op);
                let modifier = self.read_reg(n, 64, true);
                let value = self.pac_auth(key, self.read_reg(d, 64, false), modifier)?;
                self.write_reg(d, 64, false, value);
            }
            Op::Autiza | Op::Autizb | Op::Autdza | Op::Autdzb => {
                let key = Exec::pac_key(op);
                let value = self.pac_auth(key, self.read_reg(d, 64, false), 0)?;
                self.write_reg(d, 64, false, value);
            }
            Op::Xpaci | Op::Xpacd => {
                let value = pac::strip(
                    self.read_reg(d, 64, false),
                    op == Op::Xpacd,
                    self.st.sys.tcr,
                );
                self.write_reg(d, 64, false, value);
            }
            Op::Pacga => {
                // `AddPACGA` has no enable: with no EL2 or EL3 to trap it,
                // it always computes.
                let value = pac::pacga(
                    self.read_reg(n, 64, false),
                    self.read_reg(m, 64, true),
                    self.st.sys.keys.ga,
                );
                self.write_reg(d, 64, false, value);
            }

            Op::Clz => {
                let a = self.read_reg(n, width, false);
                let count = if width == 32 {
                    (a as u32).leading_zeros()
                } else {
                    a.leading_zeros()
                };
                self.write_reg(d, width, false, u64::from(count));
            }
            Op::Cls => {
                let a = self.read_reg(n, width, false);
                // Count the sign bits above the top one: the number of
                // leading zeroes of `x XOR (x >> 1)` within `width - 1` bits.
                let folded = (a ^ (a >> 1)) & isa::ones(width - 1);
                let count = if folded == 0 {
                    width - 1
                } else {
                    (width - 1) - (64 - folded.leading_zeros())
                };
                self.write_reg(d, width, false, u64::from(count));
            }

            // -- three-source ----------------------------------------------
            Op::Madd | Op::Msub => {
                let a = self.read_reg(n, width, false);
                let b = self.read_reg(m, width, false);
                let acc = self.read_reg(isa::ra(word), width, false);
                let product = a.wrapping_mul(b);
                let result = if op == Op::Madd {
                    acc.wrapping_add(product)
                } else {
                    acc.wrapping_sub(product)
                };
                self.write_reg(d, width, false, result);
            }
            Op::Smaddl | Op::Smsubl | Op::Umaddl | Op::Umsubl => {
                let signed = matches!(op, Op::Smaddl | Op::Smsubl);
                // The sources are the *word* halves and the accumulator is a
                // doubleword: widening after narrowing, never the reverse.
                let a = self.read_reg(n, 32, false);
                let b = self.read_reg(m, 32, false);
                let product = if signed {
                    (isa::sext(a, 32).wrapping_mul(isa::sext(b, 32))) as u64
                } else {
                    a.wrapping_mul(b)
                };
                let acc = self.read_reg(isa::ra(word), 64, false);
                let result = if matches!(op, Op::Smaddl | Op::Umaddl) {
                    acc.wrapping_add(product)
                } else {
                    acc.wrapping_sub(product)
                };
                self.write_reg(d, 64, false, result);
            }
            Op::Smulh => {
                let a = i128::from(self.read_reg(n, 64, false) as i64);
                let b = i128::from(self.read_reg(m, 64, false) as i64);
                self.write_reg(d, 64, false, ((a * b) >> 64) as u64);
            }
            Op::Umulh => {
                let a = u128::from(self.read_reg(n, 64, false));
                let b = u128::from(self.read_reg(m, 64, false));
                self.write_reg(d, 64, false, ((a * b) >> 64) as u64);
            }

            // The load/store formats are handled before this match, and
            // `PRFM` is a hint with no architectural effect.
            Op::PrfmImm | Op::Prfum | Op::PrfmReg => {}
            _ => return Err(Trap::undefined()),
        }
        Ok(())
    }

    /// `N` and `Z` from the result; `C` and `V` cleared. The logical
    /// instructions never set the arithmetic flags, which is what makes
    /// `TST` followed by `B.CS` a bug rather than an idiom.
    fn set_logical_flags(&mut self, result: u64, width: u32) {
        let sign = 1u64 << (width - 1);
        self.st.sys.nzcv = Nzcv::new(result & sign != 0, result == 0, false, false);
    }

    /// Refuse an operation that EL0 may not perform.
    fn require_el1(&self) -> Result<(), Trap> {
        if self.st.sys.el == El::El1 {
            Ok(())
        } else {
            Err(Trap::undefined())
        }
    }

    // -----------------------------------------------------------------
    // Pointer authentication
    // -----------------------------------------------------------------

    /// The key a data-processing `PAC*`/`AUT*` names: bit 10 is key B and
    /// bit 11 a data key in all four groups, which the operation spells.
    fn pac_key(op: Op) -> Key {
        match op {
            Op::Pacia | Op::Paciza | Op::Autia | Op::Autiza => Key::Ia,
            Op::Pacib | Op::Pacizb | Op::Autib | Op::Autizb => Key::Ib,
            Op::Pacda | Op::Pacdza | Op::Autda | Op::Autdza => Key::Da,
            _ => Key::Db,
        }
    }

    /// `AddPACIA` and its three siblings: `ptr` signed with `key` and
    /// `modifier`, or `ptr` unchanged when `SCTLR_EL1` has the key disabled.
    ///
    /// The one enable serves EL0 and EL1 alike, because both are in the EL1&0
    /// regime and there is no EL2 to route EL0 elsewhere.
    fn pac_add(&self, key: Key, ptr: u64, modifier: u64) -> u64 {
        let s = &self.st.sys;
        if s.sctlr & key.enable() == 0 {
            return ptr;
        }
        pac::add_pac(ptr, modifier, s.keys.get(key), key.is_data(), s.tcr)
    }

    /// `AuthIA` and its three siblings: `ptr` with its code checked and
    /// removed, `ptr` unchanged when the key is disabled, or the PAC Fail
    /// exception.
    ///
    /// `AArch64_PACFailException`: the preferred return is the instruction
    /// itself, and the exception goes to EL1 from EL0 or EL1 alike.
    fn pac_auth(&self, key: Key, ptr: u64, modifier: u64) -> Result<u64, Trap> {
        let s = &self.st.sys;
        if s.sctlr & key.enable() == 0 {
            return Ok(ptr);
        }
        pac::auth(ptr, modifier, s.keys.get(key), key, s.tcr).map_err(|iss| Trap {
            ec: ec::PAC_FAIL,
            iss,
            far: None,
            advance: false,
        })
    }

    /// `LDRAA`/`LDRAB` (DDI 0487 C6.2): authenticate the base with a data key
    /// and a **zero** modifier, add the scaled offset, load a doubleword, and
    /// — in the pre-indexed form — write the authenticated, offset address
    /// back.
    ///
    /// With `FEAT_FPACCOMBINE` a failed authentication faults here rather
    /// than loading from a corrupted address. `Rt == Rn` with write-back is
    /// `CONSTRAINED UNPREDICTABLE`; this takes the same answer as the other
    /// pre-indexed loads, [`Exec::single`]: the write-back lands last.
    fn load_authenticated(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let t = isa::rd(word);
        let n = isa::rn(word);
        let key = if op == Op::Ldraa { Key::Da } else { Key::Db };
        // `S:imm9`, sign-extended and scaled by eight.
        let s10 = (isa::field(word, 22, 22) << 9) | isa::field(word, 20, 12);
        let offset = (isa::sext(u64::from(s10), 10) << 3) as u64;
        let base = self.pac_auth(key, self.read_reg(n, 64, true), 0)?;
        // After the authentication, as the pseudocode orders it.
        if n == 31 {
            self.sp_alignment()?;
        }
        let addr = base.wrapping_add(offset);
        let value = self.load(addr, 8)?;
        self.write_reg(t, 64, false, value);
        if isa::bit(word, 11) {
            self.write_reg(n, 64, true, addr);
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // System registers
    // -----------------------------------------------------------------

    /// Read the system register an `MRS` names.
    fn read_sysreg(&mut self, word: u32) -> Result<u64, Trap> {
        let key = isa::field(word, 20, 5) as u16;
        let Some(spec) = sysreg::lookup(key) else {
            // An identification register no version of the architecture has
            // allocated reads as zero rather than raising UNDEFINED; see
            // `sysreg::is_id_space` for why that is load-bearing.
            if sysreg::is_id_space(key) && self.st.sys.el == El::El1 {
                return Ok(0);
            }
            return Err(Trap::undefined());
        };
        if !spec.access.readable_at(self.st.sys.el) {
            return Err(Trap::undefined());
        }
        if spec.reg.is_pauth_key() && !self.cfg.features.pauth {
            return Err(Trap::undefined());
        }
        self.check_fp_sysreg(spec.reg)?;
        self.check_cnt_gate(spec, word, true)?;
        self.check_sctlr_gate(spec.reg, word, true)?;
        // Read before the borrow below, because it needs `self.cfg` too.
        let count = self.counter_for(spec.reg);
        let source_hz = if matches!(spec.reg, SysReg::Cntfrq) && self.lines.has_counter() {
            self.lines.counter_hz()
        } else {
            None
        };
        let s = &self.st.sys;
        Ok(match spec.reg {
            SysReg::Midr => self.cfg.midr,
            SysReg::Mpidr => self.cfg.mpidr,
            SysReg::Revidr => 0,
            SysReg::IdAa64Pfr0 => self.cfg.id_aa64pfr0(),
            SysReg::IdAa64Pfr1 => 0,
            SysReg::IdAa64Isar0 => self.cfg.id_aa64isar0(),
            SysReg::IdAa64Isar1 => self.cfg.id_aa64isar1(),
            SysReg::IdAa64Mmfr0 => Config::ID_AA64MMFR0,
            SysReg::IdAa64Mmfr1 | SysReg::IdAa64Mmfr2 => 0,
            // `DebugVer` is 0b0110, the Armv8 debug architecture: it is the
            // one field here that must not be zero, because zero means "no
            // debug architecture" and an operating system's debug
            // initialisation reads it before it decides what to do. Everything
            // else is zero — `PMUVer` especially, because there is no
            // performance monitor and a kernel told there was one would
            // program registers this core does not have. `BRPs` and `WRPs` are
            // "one less than the number implemented", so zero is one of each.
            SysReg::IdAa64Dfr0 => 0x6,
            // No cache levels at all, so nothing selects one and the walk that
            // reads these terminates at the first step.
            SysReg::Clidr | SysReg::Ccsidr | SysReg::Aidr | SysReg::Csselr => 0,
            // `F` set: this core does not implement the address translation
            // instructions, so the only honest `PAR_EL1` is one that says the
            // translation faulted. A zero here would claim a successful
            // translation to physical address zero.
            SysReg::Par => 1,
            SysReg::PmuserenrEl0 => 0,
            // The debug block: storage-free, so a guest reads back the zero it
            // did not write and can tell there is nothing behind it.
            SysReg::Dbgbvr0
            | SysReg::Dbgbcr0
            | SysReg::Dbgwvr0
            | SysReg::Dbgwcr0
            | SysReg::Oslar
            | SysReg::Oslsr
            | SysReg::Osdlr
            | SysReg::MdccsrEl0 => 0,
            SysReg::Ctr => Config::CTR,
            // DDI 0487 D13.2 "DCZID_EL0": the block `DC ZVA` zeroes, and
            // `DZP` -- whether the instruction is prohibited *at the level
            // that reads*. With no EL2 that is `SCTLR_EL1.DZE` for EL0 and
            // never for EL1, so a process reads here exactly whether its
            // `DC ZVA` would trap.
            SysReg::Dczid => {
                let prohibited = s.el == El::El0 && s.sctlr & sctlr::DZE == 0;
                sysreg::DCZID_BS | if prohibited { sysreg::DCZID_DZP } else { 0 }
            }
            SysReg::Sctlr => s.sctlr,
            SysReg::ApiaKeyLo => s.keys.ia.lo,
            SysReg::ApiaKeyHi => s.keys.ia.hi,
            SysReg::ApibKeyLo => s.keys.ib.lo,
            SysReg::ApibKeyHi => s.keys.ib.hi,
            SysReg::ApdaKeyLo => s.keys.da.lo,
            SysReg::ApdaKeyHi => s.keys.da.hi,
            SysReg::ApdbKeyLo => s.keys.db.lo,
            SysReg::ApdbKeyHi => s.keys.db.hi,
            SysReg::ApgaKeyLo => s.keys.ga.lo,
            SysReg::ApgaKeyHi => s.keys.ga.hi,
            SysReg::Actlr => s.actlr,
            SysReg::Cpacr => s.cpacr,
            SysReg::Ttbr0 => s.ttbr0,
            SysReg::Ttbr1 => s.ttbr1,
            SysReg::Tcr => s.tcr,
            SysReg::Mair => s.mair,
            SysReg::Amair => s.amair,
            SysReg::Contextidr => s.contextidr,
            SysReg::Spsr => s.spsr_el1,
            SysReg::Elr => s.elr_el1,
            SysReg::SpEl0 => s.sp_el0,
            SysReg::Afsr0 => s.afsr0,
            SysReg::Afsr1 => s.afsr1,
            SysReg::Esr => s.esr_el1,
            SysReg::Far => s.far_el1,
            SysReg::Vbar => s.vbar_el1,
            SysReg::Spsel => u64::from(s.spsel),
            SysReg::CurrentEl => s.el.bits() << 2,
            SysReg::NzcvReg => u64::from(s.nzcv.0),
            SysReg::DaifReg => s.daif,
            SysReg::TpidrEl1 => s.tpidr_el1,
            SysReg::TpidrEl0 => s.tpidr_el0,
            SysReg::TpidrroEl0 => s.tpidrro_el0,
            SysReg::Mdscr => s.mdscr,
            SysReg::Fpcr => s.fpcr,
            SysReg::Fpsr => s.fpsr,
            // An attached counter that knows its rate is the rate: the
            // register is what the guest scales the count by.
            SysReg::Cntfrq => source_hz.map_or(s.cntfrq, u64::from),
            // Without EL2 there is no `CNTVOFF_EL2`, so the virtual count is
            // the physical one. Reporting them as one value rather than
            // keeping a second counter is not a simplification: the offset is
            // architecturally zero when EL2 is not implemented, and a guest
            // that computes `CNTVCT - CNTPCT` must get zero.
            SysReg::Cntpct | SysReg::Cntvct => count,
            SysReg::Cntkctl => s.cntkctl,
            SysReg::CntpCtl => sysreg::timer_ctl(s.cntp_ctl, s.cntp_cval, count),
            SysReg::CntpCval => s.cntp_cval,
            SysReg::CntpTval => tval_of(s.cntp_cval, count),
            SysReg::CntvCtl => sysreg::timer_ctl(s.cntv_ctl, s.cntv_cval, count),
            SysReg::CntvCval => s.cntv_cval,
            SysReg::CntvTval => tval_of(s.cntv_cval, count),
        })
    }

    /// Write the system register an `MSR` names.
    fn write_sysreg(&mut self, word: u32, value: u64) -> Result<(), Trap> {
        let key = isa::field(word, 20, 5) as u16;
        let spec = sysreg::lookup(key).ok_or_else(Trap::undefined)?;
        if !spec.access.writable_at(self.st.sys.el) {
            // A write to a register that exists but is read-only here, or one
            // EL0 may not reach, is UNDEFINED rather than silently ignored:
            // silently ignoring it is how a guest ends up believing it
            // configured something.
            return Err(Trap::undefined());
        }
        if spec.reg.is_pauth_key() && !self.cfg.features.pauth {
            return Err(Trap::undefined());
        }
        self.check_fp_sysreg(spec.reg)?;
        self.check_cnt_gate(spec, word, false)?;
        self.check_sctlr_gate(spec.reg, word, false)?;
        let count = self.counter_for(spec.reg);
        if matches!(
            spec.reg,
            SysReg::CntpCtl
                | SysReg::CntpCval
                | SysReg::CntpTval
                | SysReg::CntvCtl
                | SysReg::CntvCval
                | SysReg::CntvTval
        ) {
            // The outputs are remembered between the cycles they change on,
            // and this is the other thing that changes them.
            self.st.timer_held.set(TimerHeld::NONE);
        }
        // Anything that changes the translation regime invalidates every
        // cached translation. Bumping the generation is the whole
        // invalidation (`ROADMAP.md` §4.5).
        let s = &mut self.st.sys;
        let mut retranslate = || s.translation_gen = s.translation_gen.wrapping_add(1);
        match spec.reg {
            SysReg::Sctlr => {
                s.sctlr = value;
                retranslate();
            }
            SysReg::Ttbr0 => {
                s.ttbr0 = value;
                retranslate();
            }
            SysReg::Ttbr1 => {
                s.ttbr1 = value;
                retranslate();
            }
            SysReg::Tcr => {
                s.tcr = value;
                retranslate();
            }
            SysReg::ApiaKeyLo => s.keys.ia.lo = value,
            SysReg::ApiaKeyHi => s.keys.ia.hi = value,
            SysReg::ApibKeyLo => s.keys.ib.lo = value,
            SysReg::ApibKeyHi => s.keys.ib.hi = value,
            SysReg::ApdaKeyLo => s.keys.da.lo = value,
            SysReg::ApdaKeyHi => s.keys.da.hi = value,
            SysReg::ApdbKeyLo => s.keys.db.lo = value,
            SysReg::ApdbKeyHi => s.keys.db.hi = value,
            SysReg::ApgaKeyLo => s.keys.ga.lo = value,
            SysReg::ApgaKeyHi => s.keys.ga.hi = value,
            SysReg::Mair => s.mair = value,
            SysReg::Amair => s.amair = value,
            SysReg::Actlr => s.actlr = value,
            SysReg::Cpacr => s.cpacr = value,
            SysReg::Contextidr => s.contextidr = value,
            SysReg::Spsr => s.spsr_el1 = value,
            SysReg::Elr => s.elr_el1 = value,
            SysReg::SpEl0 => s.sp_el0 = value,
            SysReg::Afsr0 => s.afsr0 = value,
            SysReg::Afsr1 => s.afsr1 = value,
            SysReg::Esr => s.esr_el1 = value,
            SysReg::Far => s.far_el1 = value,
            SysReg::Vbar => s.vbar_el1 = value,
            SysReg::Spsel => s.spsel = value & 1 != 0,
            SysReg::NzcvReg => s.nzcv = Nzcv((value as u32) & 0xf000_0000),
            SysReg::DaifReg => s.daif = value & daif::ALL,
            SysReg::TpidrEl1 => s.tpidr_el1 = value,
            SysReg::TpidrEl0 => s.tpidr_el0 = value,
            SysReg::TpidrroEl0 => s.tpidrro_el0 = value,
            SysReg::Mdscr => s.mdscr = value,
            // The bits this core does not implement are RES0 rather than
            // storage: a guest that sets `FPCR.AHP` or an exception-enable bit
            // reads back zero and can tell it did not get what it asked for.
            // `fp::fpcr`'s documentation lists which, and why each is absent.
            SysReg::Fpcr => {
                let fz16 = if self.cfg.features.fp16 {
                    fp::fpcr::FZ16
                } else {
                    0
                };
                s.fpcr = value & (fp::fpcr::WRITABLE | fz16);
            }
            SysReg::Fpsr => s.fpsr = value & fp::fpsr::WRITABLE,
            SysReg::Cntfrq => s.cntfrq = value & 0xffff_ffff,
            SysReg::Cntkctl => s.cntkctl = value,
            // `ISTATUS` is dropped on the way in: it is read-only, and a
            // driver that reads the register, sets `ENABLE` and writes it back
            // would otherwise store a status bit that then never changed.
            SysReg::CntpCtl => s.cntp_ctl = value & cntctl::WRITABLE,
            SysReg::CntpCval => s.cntp_cval = value,
            SysReg::CntpTval => s.cntp_cval = cval_of(value, count),
            SysReg::CntvCtl => s.cntv_ctl = value & cntctl::WRITABLE,
            SysReg::CntvCval => s.cntv_cval = value,
            SysReg::CntvTval => s.cntv_cval = cval_of(value, count),
            // Accepted and discarded. Each of these exists so that a guest's
            // initialisation runs to completion; none of them has anything
            // behind it, and each says so by reading back zero.
            SysReg::Csselr
            | SysReg::Par
            | SysReg::PmuserenrEl0
            | SysReg::Dbgbvr0
            | SysReg::Dbgbcr0
            | SysReg::Dbgwvr0
            | SysReg::Dbgwcr0
            | SysReg::Oslar
            | SysReg::Osdlr => {}
            // Everything else in the table is read-only, and `writable_at`
            // already refused it.
            _ => return Err(Trap::undefined()),
        }
        Ok(())
    }

    /// Refuse an `MRS`/`MSR` of `FPCR` or `FPSR` that `CPACR_EL1.FPEN` traps.
    ///
    /// DDI 0487 D: the `FPEN` trap covers *accesses to* the SIMD and
    /// floating-point registers, and that includes `MRS` and `MSR` of `FPCR`
    /// and `FPSR` — reported with the same exception class 0x07. It has to:
    /// a kernel saving a process's floating-point context reads `FPSR` before
    /// it reads a single `V` register, and if that read were allowed while the
    /// registers themselves were not, lazy context switching would silently
    /// see the wrong process's state.
    ///
    /// Keyed on the register rather than on the instruction, because `MRS` and
    /// `MSR` are `Feat::Base` rows in the table — most of what they reach has
    /// nothing to do with floating point.
    fn check_fp_sysreg(&self, reg: SysReg) -> Result<(), Trap> {
        if matches!(reg, SysReg::Fpcr | SysReg::Fpsr) && self.st.sys.fp_access_trapped() {
            return Err(self.fp_trap());
        }
        Ok(())
    }

    /// Refuse an EL0 access to a counter or timer register that
    /// `CNTKCTL_EL1` does not permit.
    ///
    /// **Not UNDEFINED.** DDI 0487 D11.2 makes this a trap to EL1 with
    /// `ESR_EL1.EC` 0x18, and the syndrome carries the whole encoding of the
    /// instruction — `op0`, `op1`, `CRn`, `CRm`, `op2`, the destination
    /// register and the direction. That is not decoration either: a kernel
    /// that leaves `EL0VCTEN` clear so it can virtualise the counter for one
    /// process has to know from the syndrome alone which register was named
    /// and where to put the answer, because the faulting instruction is not
    /// something it is expected to go and fetch.
    ///
    /// This core's first user of `EC 0x18`, and the reason the class was
    /// declared before anything raised it.
    fn check_cnt_gate(&self, spec: &sysreg::SysRegSpec, word: u32, read: bool) -> Result<(), Trap> {
        if self.st.sys.cnt_gate_open(spec) {
            return Ok(());
        }
        Err(Self::sysreg_trap(word, read))
    }

    /// The `EC 0x18` trap for the `MRS`, `MSR` or `SYS` instruction `word`.
    ///
    /// DDI 0487C.a D10.2.36 (`ESR_EL1`), "ISS encoding for an exception from MSR,
    /// MRS, or System instruction execution in AArch64 state": `Op0` at bits
    /// 21:20,
    /// `Op2` at 19:17, `Op1` at 16:14, `CRn` at 13:10, `Rt` at 9:5, `CRm` at
    /// 4:1 and the direction at bit 0, "1: Read access, including MRS
    /// instructions". Every one of those is a field of the instruction, so
    /// the instruction is all this needs — which also makes it right for the
    /// forms that name no register in the table: `MSR DAIFSet` and `DC CVAU`.
    fn sysreg_trap(word: u32, read: bool) -> Trap {
        // The ISS field order is the architecture's and is not the order the
        // instruction spells them in, which is exactly why it is written out.
        let key = u64::from(isa::field(word, 20, 5));
        let op0 = (key >> 14) & 3;
        let op1 = (key >> 11) & 7;
        let crn = (key >> 7) & 0xf;
        let crm = (key >> 3) & 0xf;
        let op2 = key & 7;
        let rt = u64::from(isa::rd(word));
        let iss = (op0 << 20)
            | (op2 << 17)
            | (op1 << 14)
            | (crn << 10)
            | (rt << 5)
            | (crm << 1)
            | u64::from(read);
        Trap {
            ec: ec::SYSREG,
            iss,
            far: None,
            // The preferred return address is the trapped instruction itself:
            // a handler that emulates the access advances `ELR_EL1` by four
            // when it is done, and one that does not wants the guest to fault
            // on the same instruction rather than to skip it.
            advance: false,
        }
    }

    /// Trap an EL0 access that an `SCTLR_EL1` enable bit does not permit.
    ///
    /// DDI 0487C.a D1.15.2 ("EL1 configurable controls") gives EL1 four of these — `UCI` for the cache
    /// maintenance instructions, `UCT` for `CTR_EL0`, `DZE` for `DC ZVA` and
    /// `UMA` for the interrupt masks — and all of them read the same way:
    /// with the bit set the EL0 access "is not trapped to EL1", and with it
    /// clear it "is trapped to EL1", reported as "Trapped AArch64 MSR, MRS,
    /// or system instruction, using EC value 0x18". Neither half is
    /// UNDEFINED, and a kernel relies on both: on the first so that a JIT in
    /// user space can flush the instruction cache, on the second so that it
    /// can emulate the access for a process it has taken the enable away
    /// from.
    fn check_el0_gate(&self, enable: u64, word: u32, read: bool) -> Result<(), Trap> {
        if self.st.sys.el == El::El0 && self.st.sys.sctlr & enable == 0 {
            return Err(Self::sysreg_trap(word, read));
        }
        Ok(())
    }

    /// The two registers [`Exec::check_el0_gate`] guards: `DAIF` behind `UMA`
    /// and `CTR_EL0` behind `UCT`.
    fn check_sctlr_gate(&self, reg: SysReg, word: u32, read: bool) -> Result<(), Trap> {
        match reg {
            SysReg::DaifReg => self.check_el0_gate(sctlr::UMA, word, read),
            SysReg::Ctr => self.check_el0_gate(sctlr::UCT, word, read),
            _ => Ok(()),
        }
    }

    /// `SYS` and `SYSL`: the `TLBI`, `DC` and `IC` aliases.
    fn system_op(&mut self, word: u32) -> Result<(), Trap> {
        // `DC ZVA` first: it is the one cache instruction that is a store,
        // and it has an EL0 enable of its own.
        let op1 = isa::field(word, 18, 16);
        let crn = isa::field(word, 15, 12);
        let crm = isa::field(word, 11, 8);
        let op2 = isa::field(word, 7, 5);
        if isa::field(word, 21, 21) == 0 && op1 == 3 && crn == 7 && crm == 4 && op2 == 1 {
            return self.dc_zva(word);
        }
        if isa::is_persistent_clean(word) {
            // DDI 0487 C5.3 "DC CVAP", "DC CVADP": present with FEAT_DPB and
            // FEAT_DPB2. A part with FEAT_DPB decodes `DC CVAP` as its own
            // row and never gets here, and no part here has FEAT_DPB2, so
            // this is an unallocated `SYS` encoding at every exception level
            // rather than one more cache operation to retire.
            return Err(Trap::undefined());
        }
        if self.st.sys.el == El::El0 {
            // DDI 0487C.a C5.1.4, table C5-1: `IC IVAU` (`op1` 3, `CRn` 7,
            // `CRm` 5, `op2` 1) and `DC CVAC`, `DC CVAU`, `DC CIVAC` (`CRm`
            // 10, 11, 14) are, "When SCTLR_EL1.UCI == 1, accessible from EL0
            // or higher. Otherwise, accessible from EL1 or higher." They are
            // what a user-space JIT executes after
            // writing code, so refusing them as UNDEFINED kills every such
            // process. Everything else in the `SYS` space stays EL1's.
            let user_cache_op = isa::field(word, 21, 21) == 0
                && op1 == 3
                && crn == 7
                && matches!(crm, 5 | 10 | 11 | 14)
                && op2 == 1;
            if !user_cache_op {
                return Err(Trap::undefined());
            }
            // No cache, so the operation itself is nothing — once permitted.
            return self.check_el0_gate(sctlr::UCI, word, false);
        }
        match crn {
            // TLB maintenance. Every variant invalidates at least what this
            // core caches, so bumping the generation is a correct — if
            // generous — answer to all of them, and a generous invalidation
            // can only cost walks, never correctness.
            8 => {
                self.st.sys.translation_gen = self.st.sys.translation_gen.wrapping_add(1);
                Ok(())
            }
            // Cache maintenance on a core with no cache: nothing to do. The
            // `SYSL` spelling of `DC ZVA`'s encoding is unallocated.
            7 if op1 == 3 && crm == 4 && op2 == 1 => Err(Trap::undefined()),
            7 => Ok(()),
            _ => Err(Trap::undefined()),
        }
    }

    /// `DC ZVA, Xt`: zero the [`sysreg::ZVA_BYTES`]-byte block containing
    /// the address in `Xt` (DDI 0487 C5.3 "DC ZVA").
    ///
    /// The address need not be aligned: the block is the naturally aligned
    /// one that holds it. The architecture has the instruction behave "as a
    /// set of stores to each byte within the block", in no stated order and
    /// with no atomicity, so a fault may leave any part of the block zeroed;
    /// here it is eight doubleword stores in ascending order, and a fault
    /// leaves the ones below it written. Being stores they fault like
    /// stores -- a Data Abort with `WnR` set and, unlike the other cache
    /// instructions, `CM` clear -- and they clear an exclusive reservation
    /// on the block.
    ///
    /// At EL0 it is `SCTLR_EL1.DZE`'s to permit; clear, the instruction
    /// traps to EL1 with EC 0x18, and `DCZID_EL0.DZP` reads as one there.
    ///
    /// To an observer (`core::exec::observe`) this is the one access wider
    /// than a record, cut where the contract says: consecutive records of
    /// [`MemAccess::MAX_WIDTH`](rsemu_core::exec::observe::MemAccess::MAX_WIDTH)
    /// bytes in ascending order, and after a fault the bytes that were
    /// written.
    fn dc_zva(&mut self, word: u32) -> Result<(), Trap> {
        self.check_el0_gate(sctlr::DZE, word, false)?;
        let block = self.read_reg(isa::rd(word), 64, false) & !(sysreg::ZVA_BYTES - 1);
        // Wider than a record, so offered as its pieces, in ascending order
        // and all of them before any byte is zeroed.
        if self.offering() {
            for at in (0..sysreg::ZVA_BYTES).step_by(32) {
                self.offer_bytes(block.wrapping_add(at), 8, &[0; 32])?;
            }
        }
        self.grouped(32, |exec| {
            for at in (0..sysreg::ZVA_BYTES).step_by(8) {
                exec.store(block.wrapping_add(at), 8, 0)?;
            }
            Ok(())
        })
    }

    // -----------------------------------------------------------------
    // Loads and stores
    // -----------------------------------------------------------------

    /// The load/store families, dispatched by addressing mode.
    fn load_store(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        match fmt {
            Fmt::LdStPairOff | Fmt::LdStPairPost | Fmt::LdStPairPre => self.pair(word, fmt),
            _ => self.single(word, fmt),
        }
    }

    /// A single-register load or store.
    fn single(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        let size = isa::ls_size(word);
        let access = isa::ls_access(size, isa::ls_opc(word)).ok_or_else(Trap::undefined)?;
        let t = isa::rd(word);
        let n = isa::rn(word);
        let base = self.read_reg(n, 64, true);

        // The one thing the unprivileged forms change, and it is a permission
        // check rather than an address: see `Exec::unpriv`.
        self.unpriv = fmt == Fmt::LdStUnpriv;
        let (addr, writeback) = match fmt {
            Fmt::LdStUImm => (base.wrapping_add(u64::from(isa::imm12(word)) << size), None),
            Fmt::LdStUnscaled | Fmt::LdStUnpriv => {
                (base.wrapping_add(isa::imm9(word) as u64), None)
            }
            Fmt::LdStPost => (base, Some(base.wrapping_add(isa::imm9(word) as u64))),
            Fmt::LdStPre => {
                let a = base.wrapping_add(isa::imm9(word) as u64);
                (a, Some(a))
            }
            Fmt::LdStRegOff => {
                let option = isa::extend_option(word);
                // `option<1>` must be set: the encodings with it clear are
                // unallocated rather than an `LSL` by another name.
                if option & 2 == 0 {
                    return Err(Trap::undefined());
                }
                let amount = if isa::bit(word, 12) { size } else { 0 };
                let index =
                    isa::extend_reg(self.read_reg(isa::rm(word), 64, false), option, amount);
                (base.wrapping_add(index), None)
            }
            _ => return Err(Trap::undefined()),
        };

        match access {
            LsAccess::Prefetch => {}
            LsAccess::Store { bytes } => {
                let value = self.read_reg(t, 64, false);
                self.store(addr, bytes, value)?;
            }
            LsAccess::Load { bytes, wide } => {
                let value = self.load(addr, bytes)?;
                self.write_reg(t, if wide { 64 } else { 32 }, false, value);
            }
            LsAccess::LoadSigned { bytes, wide } => {
                let value = self.load(addr, bytes)?;
                let value = isa::sext(value, (bytes * 8) as u32) as u64;
                self.write_reg(t, if wide { 64 } else { 32 }, false, value);
            }
        }
        // The write-back happens after the access, so a fault leaves the base
        // register untouched and the instruction can be restarted.
        if let Some(value) = writeback {
            self.write_reg(n, 64, true, value);
        }
        Ok(())
    }

    /// A load or store of a register pair.
    fn pair(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        let opc = isa::field(word, 31, 30);
        let load = isa::bit(word, 22);
        // `opc` is not the single-register `size` field: `0b00` is a word,
        // `0b01` is `LDPSW` (word operands, doubleword registers) and `0b10`
        // is a doubleword.
        let (scale, signed, wide) = match opc {
            0b00 => (2u32, false, false),
            0b01 if load => (2u32, true, true),
            0b10 => (3u32, false, true),
            _ => return Err(Trap::undefined()),
        };
        let bytes = 1u64 << scale;
        let t = isa::rd(word);
        let t2 = isa::ra(word);
        let n = isa::rn(word);
        let base = self.read_reg(n, 64, true);
        let offset = (isa::imm7(word) << scale) as u64;

        let (addr, writeback) = match fmt {
            Fmt::LdStPairOff => (base.wrapping_add(offset), None),
            Fmt::LdStPairPost => (base, Some(base.wrapping_add(offset))),
            _ => {
                let a = base.wrapping_add(offset);
                (a, Some(a))
            }
        };

        if load {
            let first = self.load(addr, bytes)?;
            let second = self.load(addr.wrapping_add(bytes), bytes)?;
            let extend = |v: u64| {
                if signed { isa::sext(v, 32) as u64 } else { v }
            };
            let width = if wide { 64 } else { 32 };
            self.write_reg(t, width, false, extend(first));
            self.write_reg(t2, width, false, extend(second));
        } else {
            let first = self.read_reg(t, 64, false);
            let second = self.read_reg(t2, 64, false);
            self.store(addr, bytes, first)?;
            self.store(addr.wrapping_add(bytes), bytes, second)?;
        }
        if let Some(value) = writeback {
            self.write_reg(n, 64, true, value);
        }
        Ok(())
    }

    /// The exclusives and the acquire/release ordinary accesses.
    ///
    /// One function because they share an encoding group: `o2` (bit 23)
    /// chooses between the exclusive pair and the plain `LDAR`/`STLR`, `L`
    /// (bit 22) chooses the direction, and `o0` (bit 15) is the **ordering**
    /// bit that separates `LDXR` from `LDAXR` and `STXR` from `STLXR` —
    /// [`Exec::host_fence`] is what it buys.
    ///
    /// The `plain` half is `LDAR`/`STLR` only: `LDLAR` and `STLLR`, the
    /// limited-ordering-region forms with `o0` clear, need `FEAT_LOR`, which
    /// this core does not report and [`isa`] therefore does not decode — so
    /// the ordering there is unconditional rather than read off the bit.
    fn exclusive(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        let bytes = 1u64 << isa::ls_size(word);
        let plain = isa::bit(word, 23);
        let load = isa::bit(word, 22);
        // `o0` (bit 15) separates `LDAXR`/`STLXR` from `LDXR`/`STXR` and is
        // not read: both of those paths hold the bus lock, whose guard fences
        // at each end of the instruction and so orders strictly more than
        // either suffix asks for. The `plain` path below is the one that
        // fences for itself, because it takes no lock. `Exec::atomic` has the
        // long form of this note and where the bits live in the encodings.
        let t = isa::rd(word);
        let n = isa::rn(word);
        let addr = self.read_reg(n, 64, true);
        let width = if bytes == 8 { 64 } else { 32 };
        // An exclusive or acquire/release access must be aligned whatever
        // `SCTLR_EL1.A` says.
        let kind = if load { Access::Load } else { Access::Store };
        self.check_align(addr, bytes, kind, true)?;

        if plain {
            if load {
                // Load-Acquire. The fence after it is the whole of what
                // acquire means to a host: nothing the guest does later may
                // be performed ahead of this load.
                let value = self.load(addr, bytes)?;
                self.host_fence();
                self.write_reg(t, width, false, value);
            } else {
                // Store-Release, fenced on both sides — see `host_fence`.
                let value = self.read_reg(t, 64, false);
                self.host_fence();
                self.store(addr, bytes, value)?;
                self.host_fence();
            }
            return Ok(());
        }

        if fmt == Fmt::LdStExclusive {
            // The load-exclusive takes the bus too, and the reason is not the
            // one a lock is usually taken for — there is no write here to make
            // indivisible. It is that *claiming the granule and reading it*
            // have to be one transaction against a sibling that is committing,
            // which is what hardware gives by construction: the reservation is
            // taken by the same coherent access that returns the data.
            //
            // Before guarded RAM commits, splitting them lost updates even
            // with the reservation taken first and `STXR` holding the bus.
            // The original interleaving was possible because
            // `SpaceView::write_span` breaks reservations **before** it
            // transfers (`core::space`, and deliberately: a store that then
            // faults has still broken them, which is a licensed spurious
            // clear). That leaves a window inside the sibling's store:
            //
            // ```text
            // core 0: stxr [bus held]        core 1: ldxr [no lock]
            //   reservation holds
            //   note_store: walks live
            //     slots — core 1 has none
            //                                  reserve: slot goes live
            //                                  read [x0] -> 5 (not written yet)
            //   write [x0] <- 6
            // [bus released]
            //                                stxr: nothing broke the
            //                                reservation, so it commits 6 and
            //                                core 0's update is gone
            // ```
            //
            // Measured at 1 to 3 lost of 120 000 by
            // `tests/a64_lse_atomicity.rs`, on 14 runs of 24 on a loaded host
            // and none on an idle one — a window a few host instructions wide,
            // which a preemption between the two widens without limit. An
            // earlier round of this file asserted there was "nothing left for
            // the lock to buy" here. There was.
            //
            // `Exec::exclusive_pair` has held it across both directions from
            // the start, which is why the pair never showed this.
            let _bus = self.lock_bus();
            // Aligned by `check_align` above, so the access never splits and
            // the physical address of the whole of it is this one — which is
            // what the global monitor is keyed on. The reservation is taken
            // before the read issues: `Exec::reserve_then_read` has the other
            // half of the argument.
            let elem = Width::from_bytes(bytes).ok_or_else(Trap::undefined)?;
            // Offered before the granule is claimed: a refused load reserves
            // nothing.
            self.offer_load(addr, bytes, bytes)?;
            let value = self.reserve_then_read(addr, elem)?;
            self.observed(MemAccessKind::Load, addr, bytes, value);
            // What the store-exclusive will compare the word against
            // (`Exec::store_exchange`).
            self.st.exclusive_value = Some((addr, bytes, ExclusiveValue::Single(value)));
            // No fence for `LDAXR`'s `o0`, for the reason the rest of this
            // family gives: the guard closes after the read with a `SeqCst`
            // fence of its own, which is where an acquire's would have gone
            // and orders strictly more.
            self.write_reg(t, width, false, value);
            return Ok(());
        }

        // `STXR Ws, Rt, [Rn]`: `Ws` reports 0 on success and 1 on failure.
        //
        // Both monitors have to agree. The local one says *which* granule was
        // reserved; the global one says whether any observer — this core, a
        // sibling, a DMA engine — has written it since. A `STXR` that ignored
        // the second is the lost update `usermode::proof` reproduces.
        //
        // Consulting them and storing are two acts, and the bus lock is what
        // makes them one. Without it two cores reserve the same granule, both
        // read their monitors as still holding, and only then does either
        // store — so both report success and one increment is lost, which is
        // the same defect the global monitor was built to close, one level
        // down. The store *does* break the sibling's reservation on its way
        // out through `SpaceView::write_span`; it is simply too late for a
        // sibling that has already asked. `tests/a64_lse_atomicity.rs` measured
        // a few hundred lost of 120 000 before this line existed — rarer than
        // the `FEAT_LSE` case because the window is one check and one store
        // rather than a whole read-modify-write, and just as forbidden.
        //
        // The load-exclusive above takes it as well, for a different reason
        // that is written out there. `LDAR`/`STLR` do not: they are plain
        // accesses with no reservation and no read-modify-write, so a lock
        // would buy nothing a plain store does not walk straight past anyway.
        let _bus = self.lock_bus();
        let status_reg = isa::rm(word);
        let matched = self.reservation_holds(addr);
        // No fence for `STLXR`'s `o0` here, and no *un*fenced path either: the
        // guard brackets everything below with a `SeqCst` fence at each end,
        // whether or not the reservation held. That last part was the point of
        // the fences it replaces — a release that fenced only on the successful
        // path would order the guest's earlier accesses on some iterations of a
        // retry loop and not on others.
        // A plain store can still arrive while translating or catching
        // up a device. Recheck the shared claim at the RAM commit itself.
        let stored = match self.st.exclusive_value {
            Some((at, read, ExclusiveValue::Single(expected)))
                if matched && at == addr && read == bytes =>
            {
                let value = self.read_reg(t, 64, false);
                // Offered only now that both monitors say it is going to
                // write: a store-exclusive that fails is not a store. A
                // refusal leaves the reservation standing and the status
                // register unwritten, so the instruction can be let through.
                self.offer_store(addr, bytes, value)?;
                let stored = self.store_exchange(addr, bytes, expected, value, self.monitor);
                // A store-exclusive that fails stores nothing, and reports
                // nothing (`core::exec::observe`).
                if stored == Ok(true) {
                    self.observed(MemAccessKind::Store, addr, bytes, value);
                }
                stored
            }
            _ => Ok(false),
        };
        self.drop_reservation();
        self.write_reg(status_reg, 32, false, u64::from(!stored?));
        Ok(())
    }

    /// The host fence a Load-Acquire, a Store-Release or a barrier owes.
    ///
    /// # Why an acquire/release access needs one at all
    ///
    /// The same reason `Op::Dsb`/`Op::Dmb` do, and the argument is written out
    /// there: this core issues the guest's accesses in program order, but each
    /// of them becomes a **relaxed** host operation, so the host's own memory
    /// model applies underneath. `LDAR` and `STLR` are the guest asking for
    /// ordering its own baseline does not give it, and until this existed they
    /// were compiled to an ordinary load and an ordinary store — the ordering
    /// the instruction is *for* was simply absent, and a second `cpu.arm.a64`
    /// on another host thread could observe it missing.
    ///
    /// # Why `SeqCst` rather than `Acquire` and `Release`
    ///
    /// A64's acquire/release is **RCsc**, not RCpc: DDI 0487 B2.3 orders a
    /// Store-Release before a Load-Acquire that follows it in program order,
    /// which is precisely what a release fence and an acquire fence do *not*
    /// give — neither forbids a store being reordered past a later load.
    /// (`FEAT_LRCPC`'s `LDAPR` is the RCpc form, and this core does not have
    /// it.) The `SeqCst` fences below sit where the published Armv8 mapping of
    /// a sequentially consistent access puts its `DMB ISH`: after an acquiring
    /// load, and on **both** sides of a releasing store. The store's trailing
    /// fence is the one that costs nothing to add and is the whole of the RCsc
    /// property.
    ///
    /// # What this cannot be tested with here
    ///
    /// Nothing on an x86-64 host. A `fence(SeqCst)` there is an `mfence`, and
    /// the only reordering x86-TSO permits is store-then-load. That used to be
    /// masked twice over — `RamStore::mark_dirty`'s relaxed `fetch_or` was a
    /// `lock or` and forbade it by accident; a later round replaced it with a
    /// test-before-set, so guest RAM now shows the outcome. What still hides it
    /// at *this* level is the interpreter itself: roughly forty nanoseconds of
    /// decode between the store and the load closes the window on its own
    /// (`tests/memory_model_costs.rs`), so the guest-instruction rows print
    /// zero here whatever these fences do, and a test written against them on
    /// this machine would pass before this change as well as after it.
    ///
    /// The rows exist and are taken on a host whose model is weak enough to
    /// show them: `tests/memory_model_litmus.rs`'s `guest_a64` module runs two
    /// cores through `STLR`/`LDAR` and through `STR`/`DMB ISH`/`LDR`, with a
    /// plain `STR`/`LDR` control beside them, in the `aarch64 (weak memory)`
    /// CI job.
    #[inline]
    fn host_fence(&self) {
        sync::fence(sync::Ordering::SeqCst);
    }

    /// Take this space's bus lock, to be held until the instruction ends.
    ///
    /// # What is broken without it
    ///
    /// An atomic instruction here is a **load and then a store** through
    /// [`AddressSpace`], and the only lock held across the pair is this core's
    /// own `BUS`-ranked session mutex — which is *per core*, so it excludes
    /// nothing on a sibling. Two cores incrementing one word with `STADD`:
    ///
    /// ```text
    /// core 0                        core 1
    /// ldadd: read  [x0] -> 5
    ///                               ldadd: read  [x0] -> 5
    /// ldadd: write [x0] <- 6
    ///                               ldadd: write [x0] <- 6
    /// ```
    ///
    /// One increment is lost, and DDI 0487 B2.2.1 and B2.9 forbid it outright:
    /// an atomic instruction's read and write are one indivisible access, and
    /// being indivisible is the whole reason a guest reaches for `FEAT_LSE`
    /// instead of an `LDXR`/`STXR` loop. `tests/a64_lse_atomicity.rs` measured
    /// it before this existed — **around 3 000 to 9 000 updates lost of
    /// 120 000**, two cores on two host threads.
    ///
    /// It needs `ThreadingMode::Parallel`, and that is a statement about
    /// reachability rather than an excuse: `Deterministic` runs every runnable
    /// on one host thread, so its finest interleaving is one whole instruction
    /// and nothing at all executes between the two halves. No machine file in
    /// the tree selects `parallel`; `--threading parallel` does.
    ///
    /// # Why the bus lock and not the monitor
    ///
    /// The choice is the one [`BusLock`](rsemu_core::space::BusLock) opens
    /// with, and `FEAT_LSE` lands on x86's side of it. The
    /// [`ExclusiveMonitor`](rsemu_core::space::ExclusiveMonitor) is
    /// *optimistic*: it is licensed to fail spuriously, and that licence is
    /// paid for by the guest's own retry loop. An LSE atomic has no status
    /// register and no retry loop — `LDADD` must simply return the right
    /// answer — so a monitor that cleared spuriously would turn it into a
    /// wrong one, exactly as it would `LOCK XADD`. The pessimistic primitive
    /// is the lock, the space already owns one because a space is one
    /// coherence domain, and a third mechanism would be a second answer to a
    /// question that already has one.
    ///
    /// # The span
    ///
    /// Taken before the instruction issues any access and released when it
    /// ends, which is what `cpu::x86::exec`'s `instruction` does for a `LOCK`
    /// prefix and for the same two reasons: both halves have to be inside the
    /// window, and [`BusLock`](rsemu_core::space::BusLock) fences at each end,
    /// so the guard has to open before the first access and close after the
    /// last one or the barrier lands inside the instruction it brackets. It is
    /// also the invariant [`LockRank::BUS_LOCK`](rsemu_core::sync::LockRank)
    /// rests on — a master waiting for the bus holds no finer-ranked lock —
    /// and it is why every path out of a locked instruction, a trap included,
    /// gives the bus back before anything else happens.
    ///
    /// # What it does not close, and what does
    ///
    /// A **plain** store by a sibling landing between the read and the write:
    /// closing that with the lock would mean every store in the machine taking
    /// it. It is not a data race a guest can be blamed for — a kernel's lock
    /// is taken with an atomic and released with a plain `STLR`, and the
    /// release landing inside a waiter's `SWP` must not be lost (DDI 0487
    /// B2.2.1: the atomic's read and write are one access to every observer).
    /// So the store half of every locked read-modify-write here is a
    /// compare-exchange against what the read returned
    /// ([`Exec::store_exchange`]), and one that finds the word changed goes
    /// round again — the store-exclusive reports failure instead.
    ///
    /// # Cost
    ///
    /// One uncontended mutex and the two fences the guard carries, on the
    /// atomics alone. Nothing on the ordinary load and store path reads it, so
    /// a board that never executes an atomic pays nothing —
    /// `docs/platforms/arm64-virt.md` has the number.
    ///
    /// The return type is `BusLockGuard<'a>` rather than one borrowed from
    /// `&self`: [`Exec::space`](Exec) is a `&'a AddressSpace`, so copying it
    /// out borrows the *space* for `'a` and leaves `self` free to be borrowed
    /// mutably underneath the guard. `cpu::x86::exec` does the same and says
    /// so.
    fn lock_bus(&self) -> BusLockGuard<'a> {
        let space: &'a AddressSpace = self.space;
        space.bus_lock().acquire()
    }

    /// `LDXP`, `LDAXP`, `STXP` and `STLXP`: the exclusive **pair**.
    ///
    /// # What the pair form is for
    ///
    /// The 64-bit form is a 16-byte access, and it is the only way an Armv8.0
    /// part reaches a 128-bit atomic: `CASP` is `FEAT_LSE` and a Cortex-A53
    /// does not have it, so `AtomicU128::compare_exchange` on such a part is
    /// an `LDAXP`/`STLXP` retry loop and nothing else. That is why the pair
    /// belongs beside the single-register exclusives rather than after them.
    ///
    /// # Alignment is to the whole access
    ///
    /// DDI 0487 B2.9: an exclusive access must be aligned to its **total**
    /// size, so 8 bytes for the `W` pair and 16 for the `X` pair — not to the
    /// element. That is stricter than the single-register form at the same
    /// element width, and it is what makes the whole access fit inside one
    /// 16-byte reservation granule, which is in turn what lets one monitor
    /// entry cover it.
    ///
    /// # Ordering the two elements
    ///
    /// The bus lock excludes another pair or `CASP` during either
    /// instruction. An ordinary store may still separate the two reads of
    /// `LDXP`. It breaks the reservation so a later `STXP` cannot commit
    /// that observation. On plain RAM the store rechecks the physical
    /// reservation and both expected elements before writing either.
    /// The space orders ordinary value stores by registered CPUs against
    /// that commit and validates short RAM reads during a paired update.
    ///
    /// Device accesses, separate mappings and native host-pointer writes
    /// outside the space do not provide that RAM guarantee. Two distinct
    /// guest loads may still observe the commit between them.
    fn exclusive_pair(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        // Held across both halves and both directions, before either issues an
        // access: the load's two reads are one 16-byte access to any other
        // master that takes the bus, and the store's check and writes are one
        // transaction. `Exec::lock_bus` has the argument and the span.
        let _bus = self.lock_bus();
        // `size` is 0b10 or 0b11 here; the table admits no other value.
        let elem = 1u64 << isa::ls_size(word);
        let total = elem * 2;
        let width = if elem == 8 { 64 } else { 32 };
        let t = isa::rd(word);
        let t2 = isa::ra(word);
        let n = isa::rn(word);
        let addr = self.read_reg(n, 64, true);
        let load = fmt == Fmt::LoadExclusivePair;
        // `o0` (bit 15) is not read: it separates `LDAXP`/`STLXP` from
        // `LDXP`/`STXP`, and the guard's fences already bracket the whole
        // instruction more strongly than either suffix asks for. `Exec::atomic`
        // has the same note at length.
        let kind = if load { Access::Load } else { Access::Store };
        self.check_align(addr, total, kind, true)?;

        if load {
            // Aligned to the *whole* access by `check_align` above, so neither
            // half splits and both lie in the one granule the reservation
            // below is taken on.
            let each = Width::from_bytes(elem).ok_or_else(Trap::undefined)?;
            // Claimed before either half is read, for the reason
            // `Exec::reserve_then_read` gives — and here it covers the gap
            // *between* the halves as well, which is the one place a plain
            // store can still reach a pair the bus lock is holding.
            self.offer_load(addr, elem, elem)?;
            let first = self.reserve_then_read(addr, each)?;
            // One record a register, as for `LDP`.
            self.observed(MemAccessKind::Load, addr, elem, first);
            // A refusal of the second half leaves what a fault on it does:
            // the first half read, and the monitor cleared.
            if let Err(refused) = self.offer_load(addr.wrapping_add(elem), elem, elem) {
                self.drop_reservation();
                return Err(refused);
            }
            let second = match self.read_once(addr.wrapping_add(elem), each, Access::Load) {
                Ok(value) => value,
                // A fault on the second half leaves the monitor cleared rather
                // than watching a granule only half of which was read: the
                // spurious-clear licence again, and the same choice the single
                // register form makes.
                Err(trap) => {
                    self.drop_reservation();
                    return Err(trap);
                }
            };
            self.observed(MemAccessKind::Load, addr.wrapping_add(elem), elem, second);
            self.st.exclusive_value = Some((addr, total, ExclusiveValue::Pair([first, second])));
            self.write_reg(t, width, false, first);
            self.write_reg(t2, width, false, second);
            return Ok(());
        }

        let status_reg = isa::rm(word);
        let stored = match self.st.exclusive_value {
            Some((at, read, ExclusiveValue::Pair(expected)))
                if at == addr && read == total && self.reservation_holds(addr) =>
            {
                let values = [
                    self.read_reg(t, width, false),
                    self.read_reg(t2, width, false),
                ];
                let each = Width::from_bytes(elem).ok_or_else(Trap::undefined)?;
                // The pair is committed as one, so both records are offered
                // before either register is written: a refusal of either
                // writes neither, and leaves the reservation standing.
                self.offer_store(addr, elem, values[0])?;
                self.offer_store(addr.wrapping_add(elem), elem, values[1])?;
                self.store_exclusive_pair(addr, each, expected, values, None, true)
            }
            _ => Ok(false),
        };
        self.drop_reservation();
        self.write_reg(status_reg, 32, false, u64::from(!stored?));
        Ok(())
    }

    /// DDI 0487 B2.9. A naturally aligned pair lies in one translation
    /// page. Resolve the entire span before modifying RAM so a change to
    /// either element fails the attempt without storing the other one.
    /// Keep two access charges, as for the two reads of LDXP.
    ///
    /// `loads` is `CASP`'s: the pair it read, reported to an observer ahead
    /// of the stores once the commit is known to stand, so an attempt that
    /// goes round again reports nothing. `checked` clear skips the RAM
    /// commit and writes both elements under the bus lock alone, which is
    /// what a device span always gets.
    fn store_exclusive_pair(
        &mut self,
        addr: u64,
        each: Width,
        expected: [u64; 2],
        values: [u64; 2],
        loads: Option<[u64; 2]>,
        checked: bool,
    ) -> Result<bool, Trap> {
        let pa = self.translate_for(addr, Access::Store)?;
        self.charge();
        self.note_write(pa);
        self.publish();
        let exchanged = self.monitor.filter(|_| checked).and_then(|slot| {
            let Some(view) = self.space.try_view() else {
                return Some(Ok(false));
            };
            view.store_exclusive_pair_ram(slot, pa, each, expected, values)
        });
        let first = exchanged.unwrap_or_else(|| {
            // MMIO and split spans retain the original two accesses, with
            // no extra device read or replay of the first write.
            self.tlb
                .write_phys(self.space, pa, each, values[0], self.base_attrs())
                .map(|()| true)
        });
        self.settle();
        let stored = first.map_err(|_| {
            self.st.faults = self.st.faults.wrapping_add(1);
            self.data_abort(addr, mmu::Fault::External, Access::Store)
        })?;
        // One record a register, as for `STP`, and none for a pair that
        // stored nothing.
        let second = addr.wrapping_add(each.bytes());
        if stored {
            if let Some(read) = loads {
                self.observed(MemAccessKind::Load, addr, each.bytes(), read[0]);
                self.observed(MemAccessKind::Load, second, each.bytes(), read[1]);
            }
            self.observed(MemAccessKind::Store, addr, each.bytes(), values[0]);
        }
        if exchanged.is_some() {
            self.charge();
            self.publish();
            self.settle();
        } else {
            self.write_once(second, each, values[1])?;
        }
        if stored {
            self.observed(MemAccessKind::Store, second, each.bytes(), values[1]);
        }
        Ok(stored)
    }

    /// The `FEAT_LSE` atomics.
    ///
    /// # Two widths, not one, and the byte forms are where they differ
    ///
    /// `LDSMAXB W0, W1, [X2]` names `W` registers, so `Rs` and `Rt` are read
    /// and written 32 bits wide — but the maximum is taken between two
    /// **bytes**, because DDI 0487's pseudocode writes every value here at
    /// `datasize`, which is `8 << size`. At the word and doubleword forms the
    /// two widths coincide and one variable was enough; at the byte and the
    /// halfword they do not. `esize` is the value's and `width` is the
    /// register's.
    ///
    /// Where that shows is narrower than it looks, which is why it is worth
    /// naming: `Exec::store` truncates to `bytes`, so `LDADDB`'s carry out of
    /// the byte is thrown away either way and the bug would be invisible
    /// there. It shows in the three places the *value* of the wide bits
    /// decides something — the signed `LDSMAX`/`LDSMIN` comparison, where
    /// `0x80` is `-128` at the element and `+128` at the register; the
    /// unsigned `LDUMAX`/`LDUMIN` comparison, where an operand with a bit
    /// above the element wins a maximum it should have lost; and `CAS`, which
    /// would compare all thirty-two bits of `Rs` against a loaded byte and
    /// never swap.
    fn atomic(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        // Before anything else, and held to the end of the instruction:
        // `Exec::lock_bus` has why the read and the write have to be one
        // indivisible transaction and what a sibling core saw while they were
        // not. Above the alignment check as well, so the one exit that takes
        // no access at all still gives the bus back the same way.
        let _bus = self.lock_bus();
        let bytes = 1u64 << isa::ls_size(word);
        let esize = 8 * bytes as u32;
        let width = if bytes == 8 { 64 } else { 32 };
        // What a register operand contributes: its low `esize` bits. The
        // *loaded* value is already this narrow, so only the register side
        // needs it.
        let elem = |value: u64| value & isa::ones(esize);
        let s = isa::rm(word);
        let t = isa::rd(word);
        let n = isa::rn(word);
        let addr = self.read_reg(n, 64, true);
        // An atomic is a read-modify-*write*, so an alignment fault on one
        // reports a write.
        self.check_align(addr, bytes, Access::Store, true)?;

        // There is no `host_fence` in this function and the ordering suffix is
        // not read, because the guard above already brackets the whole
        // instruction with a `SeqCst` fence at each end (`BusLock`, "A bus
        // lock is a barrier"). Those two subsume every fence the suffix could
        // ask for: the entry fence sits ahead of the read, which is earlier
        // than a release needs, and the exit fence sits after the write, which
        // is later than an acquire needs. What it costs is that a *relaxed*
        // `LDADD` now gets ordering it did not order — the same
        // over-approximation x86 makes for every `LOCK`-prefixed instruction,
        // and the price of using one mechanism for indivisibility rather than
        // two.
        //
        // The ordering bits, written down because reinstating a fence would
        // need them and they are unobvious: [`isa`] deliberately leaves them
        // out of every mask — one row decodes `LDADD`, `LDADDA`, `LDADDL` and
        // `LDADDAL` — and they are not in the same place in the two encodings.
        // `LD<op>` and `SWP` carry `A` at bit 23 and `R` at bit 22, while
        // `CAS<A><L>` carries `L` (the acquire) at bit 22 and `o0` (the
        // release) at bit 15, because bit 23 is fixed in its encoding.
        let cas = matches!(op, Op::CasB | Op::CasH | Op::CasW | Op::CasX);

        // Each form reads, works out its store, and stores only if the word
        // still holds what it read (`Exec::store_exchange`): a sibling's
        // plain store that landed in between sends it round again, with the
        // value that store left. Under the bus lock nothing else can, so on
        // one host thread the first trip is the only one.
        if cas {
            let compare = elem(self.read_reg(s, width, false));
            // Offered once, like the report: the load before it is first
            // made, and the store once the compare has matched.
            self.offer_load(addr, bytes, bytes)?;
            let mut offered = false;
            // `load_plain`, and the report after the loop: an attempt that
            // goes round again did not happen as far as the guest can tell,
            // so an observer is shown the one that stood.
            let (old, stored) = loop {
                let old = self.load_plain(addr, bytes)?;
                if old != compare {
                    break (old, None);
                }
                let new = self.read_reg(t, width, false);
                if !offered {
                    self.offer_store(addr, bytes, new)?;
                    offered = true;
                }
                if self.store_exchange(addr, bytes, old, new, None)? {
                    break (old, Some(new));
                }
            };
            if self.observe.is_some() {
                // A compare that does not match reports its load and no
                // store (`core::exec::observe`).
                self.observed(MemAccessKind::Load, addr, bytes, old);
                if let Some(new) = stored {
                    self.observed(MemAccessKind::Store, addr, bytes, new);
                }
            }
            // `Rs` is both the comparand and the destination, and it is
            // written with the old value whether or not the swap happened —
            // zero-extended from the element to the register.
            self.write_reg(s, width, false, old);
            return Ok(());
        }

        let operand = elem(self.read_reg(s, width, false));
        // `o3` (bit 15) with `opc == 0` is `SWP`; otherwise `opc` (bits 14:12)
        // names the read-modify-write.
        let swap = isa::bit(word, 15) && isa::field(word, 14, 12) == 0;
        // The load is offered before it is first made; the store when its
        // value is known, and again only if a sibling's store in between
        // changed what it is going to write.
        self.offer_load(addr, bytes, bytes)?;
        let mut offered = None;
        let (old, new) = loop {
            let old = self.load_plain(addr, bytes)?;
            let new = if swap {
                operand
            } else {
                match isa::field(word, 14, 12) {
                    0 => old.wrapping_add(operand),
                    1 => old & !operand,
                    2 => old ^ operand,
                    3 => old | operand,
                    4 => {
                        let (a, b) = (isa::sext(old, esize), isa::sext(operand, esize));
                        a.max(b) as u64
                    }
                    5 => {
                        let (a, b) = (isa::sext(old, esize), isa::sext(operand, esize));
                        a.min(b) as u64
                    }
                    6 => old.max(operand),
                    _ => old.min(operand),
                }
            };
            if offered != Some(new) {
                self.offer_store(addr, bytes, new)?;
                offered = Some(new);
            }
            if self.store_exchange(addr, bytes, old, new, None)? {
                break (old, new);
            }
        };
        // The load and then the store, for the attempt that stood.
        self.observed(MemAccessKind::Load, addr, bytes, old);
        self.observed(MemAccessKind::Store, addr, bytes, new);
        // `Rt == 31` is the `ST<op>` spelling, which discards the old value —
        // and `XZR` discarding it is exactly what `write_reg` already does.
        self.write_reg(t, width, false, old);
        Ok(())
    }

    /// `CASP`, `CASPA`, `CASPL` and `CASPAL`: compare and swap a **pair**.
    ///
    /// DDI 0487 C6.2 "CASP". `Rs:R(s+1)` is the comparand and the result,
    /// `Rt:R(t+1)` the new value, and the two elements are one access of
    /// twice the element size: 8 bytes for the `W` form and 16 for the `X`
    /// form, compared as a unit and written as a unit or not at all. The
    /// first register of each pair is the element at the **lower** address,
    /// which is what the pseudocode's `s2:s1` concatenation says for a
    /// little-endian access; big-endian data is not implemented on this core
    /// (`sysreg::sctlr::EE`), and there the same register still names the
    /// lower address, with each element byte-reversed.
    ///
    /// The table refuses an odd `Rs` or `Rt`, so `s + 1` and `t + 1` are at
    /// most 31, and 31 here is `XZR`: `CASP X30, XZR, ...` compares the
    /// second element against zero and discards what it read, as `X[31]`
    /// does everywhere outside a base register.
    ///
    /// # How the pair is made one access
    ///
    /// The way `LDXP`/`STXP` make it one, inside one instruction and under
    /// the bus lock ([`Exec::exclusive_pair`]): claim the granule, read both
    /// elements, and commit both through the space's paired store, which
    /// rechecks the claim and both expected elements before it writes either.
    /// A sibling's plain store that lands in between breaks the claim, and
    /// the instruction goes round again with what that store left -- it has
    /// no status register to report a failure in, so it may not fail
    /// ([`Exec::lock_bus`], "What it does not close, and what does").
    ///
    /// It follows that a `CASP` gives up this core's exclusive reservation,
    /// which DDI 0487 B2.9 licenses for any store.
    ///
    /// # Alignment
    ///
    /// To the whole access, as for the exclusive pair: the architecture
    /// requires an atomic access to be aligned to its size, and the size
    /// here is both elements. Reported as a write, like every atomic.
    fn atomic_pair(&mut self, word: u32) -> Result<(), Trap> {
        // An attempt whose commit keeps failing with the values unchanged is
        // not a race a guest can cause; past this many, the pair is written
        // under the bus lock alone rather than spinning while holding it.
        const CHECKED_ATTEMPTS: u32 = 1 << 10;
        let _bus = self.lock_bus();
        let elem: u64 = if isa::bit(word, 30) { 8 } else { 4 };
        let width = 8 * elem as u32;
        let s = isa::rm(word);
        let t = isa::rd(word);
        let n = isa::rn(word);
        let addr = self.read_reg(n, 64, true);
        self.check_align(addr, 2 * elem, Access::Store, true)?;
        let each = Width::from_bytes(elem).ok_or_else(Trap::undefined)?;
        let second = addr.wrapping_add(elem);
        // The ordering bits (`L` at bit 22, `o0` at bit 15) are not read, for
        // the reason `Exec::atomic` gives: the guard's fences bracket the
        // whole instruction.
        let compare = [
            self.read_reg(s, width, false),
            self.read_reg(s + 1, width, false),
        ];
        let new = [
            self.read_reg(t, width, false),
            self.read_reg(t + 1, width, false),
        ];
        // Both loads are offered before either is made, and both stores —
        // once, when the compare first matches — before the pair is
        // committed: the access is one, and nothing of a refused one moves.
        self.offer_load(addr, elem, elem)?;
        self.offer_load(second, elem, elem)?;
        let mut offered = false;
        let mut attempts = 0u32;
        let old = loop {
            let first = self.reserve_then_read(addr, each)?;
            let old = match self.read_once(second, each, Access::Load) {
                Ok(value) => [first, value],
                Err(trap) => {
                    self.drop_reservation();
                    return Err(trap);
                }
            };
            if old != compare {
                // A compare that does not match reports its loads and no
                // store, and takes no write fault.
                self.observed(MemAccessKind::Load, addr, elem, old[0]);
                self.observed(MemAccessKind::Load, second, elem, old[1]);
                break old;
            }
            if !offered {
                offered = true;
                let refused = self
                    .offer_store(addr, elem, new[0])
                    .and_then(|()| self.offer_store(second, elem, new[1]));
                if let Err(refused) = refused {
                    self.drop_reservation();
                    return Err(refused);
                }
            }
            attempts = attempts.saturating_add(1);
            let checked = attempts <= CHECKED_ATTEMPTS;
            match self.store_exclusive_pair(addr, each, old, new, Some(old), checked) {
                Ok(true) => break old,
                Ok(false) => {}
                Err(trap) => {
                    self.drop_reservation();
                    return Err(trap);
                }
            }
        };
        self.drop_reservation();
        // Written whether or not the swap happened, each zero-extended from
        // the element to the register.
        self.write_reg(s, width, false, old[0]);
        self.write_reg(s + 1, width, false, old[1]);
        Ok(())
    }

    // -----------------------------------------------------------------
    // Scalar floating point
    // -----------------------------------------------------------------

    /// The trap a floating-point instruction takes when `CPACR_EL1.FPEN`
    /// forbids it.
    ///
    /// DDI 0487 D17.2.37: for exception class `0x07` taken from AArch64 state
    /// the syndrome is `CV == 0` with `COND` RES0 — that is, a zero ISS. The
    /// non-zero forms exist for AArch32, where a conditional instruction has a
    /// condition worth reporting; A64 has four conditional instructions and
    /// none of them is this.
    fn fp_trap(&self) -> Trap {
        Trap {
            ec: ec::FP_ACCESS,
            iss: 0,
            far: None,
            advance: false,
        }
    }

    /// The precision an *arithmetic* floating-point encoding names.
    ///
    /// Two rejections, and they are different in kind. `0b10` is unallocated
    /// in every arithmetic encoding, so it is `UNDEFINED` by the architecture.
    /// `0b11` is half precision, which is allocated but needs `FEAT_FP16` — a
    /// part without it raises `UNDEFINED` and `ID_AA64PFR0_EL1.FP` says so.
    /// Half is still reachable there through `FCVT` and through a load or
    /// store, because Armv8.0-A has the *format* without having arithmetic in
    /// it.
    fn arith_prec(&self, word: u32) -> Result<fp::Prec, Trap> {
        match fp::Prec::from_ptype(isa::ptype(word)) {
            Some(fp::Prec::Half) if self.cfg.features.fp16 => Ok(fp::Prec::Half),
            Some(fp::Prec::Half) | None => Err(Trap::undefined()),
            Some(prec) => Ok(prec),
        }
    }

    /// Fold an operation's exceptions into `FPSR`.
    #[inline]
    fn set_fp_flags(&mut self, flags: Flags) {
        fp::accumulate(&mut self.st.sys.fpsr, flags);
    }

    /// Record a saturation in `FPSR.QC`.
    ///
    /// One bit for the whole instruction, not one per lane: DDI 0487 says
    /// `FPSR.QC` is set if *any* element saturated, and that is the only thing
    /// a guest can learn about a lane whose clamped result is indistinguishable
    /// from an honest one. Sticky like the exception flags, so it survives
    /// until the guest writes `FPSR`.
    #[inline]
    fn set_qc(&mut self, saturated: bool) {
        if saturated {
            self.st.sys.fpsr |= fp::fpsr::QC;
        }
    }

    /// Everything with `Feat::Fp` in the table, once the access check passed.
    fn fp_execute(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        if fmt.is_fp_load_store() {
            return self.fp_load_store(word, fmt);
        }
        if fmt == Fmt::LoadFpLiteral {
            return self.fp_literal(word);
        }
        self.fp_data_processing(word, op, fmt)
    }

    /// The scalar floating-point data-processing instructions.
    #[allow(clippy::too_many_lines)]
    fn fp_data_processing(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let d = isa::rd(word);
        let n = isa::rn(word);
        let m = isa::rm(word);
        match fmt {
            Fmt::FpOneSrc => {
                let prec = self.arith_prec(word)?;
                let bytes = prec.bytes();
                let a = self.st.v.read(n, bytes);
                let env = fp::env(self.st.sys.fpcr, prec);
                // `FRINTN` and friends name their direction in the mnemonic;
                // `FRINTI` and `FRINTX` take it from `FPCR`. `FRINTX` is the
                // only one that reports inexact.
                let rint = |mode: Option<Round>, signal| {
                    let env = match mode {
                        Some(r) => env.round(r),
                        None => env,
                    };
                    fp::round_int(prec, a, env, signal)
                };
                let (result, flags) = match op {
                    Op::Fmov => (a, Flags::NONE),
                    Op::Fabs => (fp::abs(prec, a), Flags::NONE),
                    Op::Fneg => (fp::neg(prec, a), Flags::NONE),
                    Op::Fsqrt => fp::sqrt(prec, a, env),
                    Op::Frintn => rint(Some(Round::TiesEven), false),
                    Op::Frintp => rint(Some(Round::TowardPositive), false),
                    Op::Frintm => rint(Some(Round::TowardNegative), false),
                    Op::Frintz => rint(Some(Round::TowardZero), false),
                    Op::Frinta => rint(Some(Round::TiesAway), false),
                    Op::Frintx => rint(None, true),
                    _ => rint(None, false),
                };
                self.set_fp_flags(flags);
                self.st.v.write(d, bytes, result);
            }

            Fmt::FpCvt => {
                let from = self.cvt_prec(isa::ptype(word))?;
                // The destination's type is `opc`, bits 16:15, on the same
                // three-value encoding — and a conversion to the format it
                // came from is unallocated rather than a no-op.
                let to = self.cvt_prec(isa::field(word, 16, 15))?;
                if from == to {
                    return Err(Trap::undefined());
                }
                let value = self.st.v.read(n, from.bytes());
                let (result, flags) = fp::convert(from, to, value, self.st.sys.fpcr);
                self.set_fp_flags(flags);
                self.st.v.write(d, to.bytes(), result);
            }

            Fmt::FpTwoSrc => {
                let prec = self.arith_prec(word)?;
                let bytes = prec.bytes();
                let a = self.st.v.read(n, bytes);
                let b = self.st.v.read(m, bytes);
                let env = fp::env(self.st.sys.fpcr, prec);
                let (result, flags) = match op {
                    Op::Fmul => fp::mul(prec, a, b, env),
                    Op::Fdiv => fp::div(prec, a, b, env),
                    Op::Fadd => fp::add(prec, a, b, env),
                    Op::Fsub => fp::sub(prec, a, b, env),
                    Op::Fmax => fp::max_min(prec, a, b, false, env),
                    Op::Fmin => fp::max_min(prec, a, b, true, env),
                    Op::Fmaxnm => fp::max_min_num(prec, a, b, false, env),
                    Op::Fminnm => fp::max_min_num(prec, a, b, true, env),
                    _ => {
                        // `FNMUL` negates the *result*, so a NaN product comes
                        // out with its sign flipped rather than untouched.
                        let (value, flags) = fp::mul(prec, a, b, env);
                        (fp::neg(prec, value), flags)
                    }
                };
                self.set_fp_flags(flags);
                self.st.v.write(d, bytes, result);
            }

            Fmt::FpThreeSrc => {
                let prec = self.arith_prec(word)?;
                let bytes = prec.bytes();
                let op1 = self.st.v.read(n, bytes);
                let op2 = self.st.v.read(m, bytes);
                let addend = self.st.v.read(isa::ra(word), bytes);
                let env = fp::env(self.st.sys.fpcr, prec);
                // DDI 0487 C7: all four are `FPMulAdd(addend, op1, op2)` with
                // one or both of `addend` and `op1` negated first. The
                // negation is on the *operands*, not on the result, which is
                // why `FNMADD` is not `-(a*b+c)` — the two differ in the sign
                // of a zero and in which NaN survives.
                let (op1, addend) = match op {
                    Op::Fmadd => (op1, addend),
                    Op::Fmsub => (fp::neg(prec, op1), addend),
                    Op::Fnmadd => (fp::neg(prec, op1), fp::neg(prec, addend)),
                    _ => (op1, fp::neg(prec, addend)),
                };
                let (result, flags) = fp::mul_add(prec, addend, op1, op2, env);
                self.set_fp_flags(flags);
                self.st.v.write(d, bytes, result);
            }

            Fmt::FpCmp => {
                let prec = self.arith_prec(word)?;
                let bytes = prec.bytes();
                let zero_form = matches!(op, Op::FcmpZero | Op::FcmpeZero);
                // The compare-with-zero encodings put nothing in `Rm`, and a
                // non-zero value there is unallocated rather than ignored.
                if zero_form && m != 0 {
                    return Err(Trap::undefined());
                }
                let a = self.st.v.read(n, bytes);
                let b = if zero_form {
                    0
                } else {
                    self.st.v.read(m, bytes)
                };
                let signal_all = matches!(op, Op::Fcmpe | Op::FcmpeZero);
                let env = fp::env(self.st.sys.fpcr, prec);
                let (nzcv, flags) = fp::compare(prec, a, b, signal_all, env);
                self.set_fp_flags(flags);
                self.st.sys.nzcv = nzcv;
            }

            Fmt::FpCondCmp => {
                let prec = self.arith_prec(word)?;
                if isa::cond_hi(word).holds(self.st.sys.nzcv) {
                    let bytes = prec.bytes();
                    let a = self.st.v.read(n, bytes);
                    let b = self.st.v.read(m, bytes);
                    let env = fp::env(self.st.sys.fpcr, prec);
                    let (nzcv, flags) = fp::compare(prec, a, b, op == Op::Fccmpe, env);
                    self.set_fp_flags(flags);
                    self.st.sys.nzcv = nzcv;
                } else {
                    // The alternative flags come from the encoding, and no
                    // comparison happens — so no exception is raised either,
                    // even for a signaling NaN sitting in the operands.
                    self.st.sys.nzcv = Nzcv::from_nibble(word & 0xf);
                }
            }

            Fmt::FpCondSel => {
                let prec = self.arith_prec(word)?;
                let bytes = prec.bytes();
                let source = if isa::cond_hi(word).holds(self.st.sys.nzcv) {
                    n
                } else {
                    m
                };
                let value = self.st.v.read(source, bytes);
                self.st.v.write(d, bytes, value);
            }

            Fmt::FpImm => {
                let prec = self.arith_prec(word)?;
                let value = fp::expand_imm(isa::fp_imm8(word), prec);
                self.st.v.write(d, prec.bytes(), value);
            }

            Fmt::FpIntCvt => self.fp_int_convert(word)?,
            Fmt::FpFixCvt => self.fp_fixed_convert(word)?,

            // Every `Feat::Fp` row is one of the formats above; a new row with
            // a format nothing here handles is a build-time gap rather than a
            // silent no-op.
            _ => return Err(Trap::undefined()),
        }
        Ok(())
    }

    /// The precision a *conversion* encoding names, where half is allowed.
    ///
    /// `FCVT` to and from half precision is Armv8.0-A and does not need
    /// `FEAT_FP16`: the feature adds half-precision *arithmetic*, and the
    /// format existed as a storage and interchange type before it.
    fn cvt_prec(&self, ptype: u32) -> Result<fp::Prec, Trap> {
        fp::Prec::from_ptype(ptype).ok_or_else(Trap::undefined)
    }

    /// Conversion between a SIMD&FP register and a general one.
    fn fp_int_convert(&mut self, word: u32) -> Result<(), Trap> {
        let d = isa::rd(word);
        let n = isa::rn(word);
        let opcode = isa::cvt_opcode(word);
        let rmode = isa::cvt_rmode(word);
        let sixty_four = isa::sf(word);
        let int_bits = if sixty_four { 64 } else { 32 };

        // `rmode == 0b01` with `opcode` 110 or 111 is the pair that reaches
        // the *top half* of a vector register, and it is spelled with
        // `ptype == 0b10` — an encoding that is unallocated everywhere else.
        // It is the only SIMD&FP register write in this core that merges
        // rather than replacing.
        //
        // The `opcode` half of that condition is load-bearing: on
        // `FCVTPS`/`FCVTPU` the very same `rmode` means "round toward
        // +infinity", so keying on `rmode` alone would make every `FCVTP`
        // UNDEFINED.
        if rmode == 0b01 && matches!(opcode, 0b110 | 0b111) {
            if !sixty_four || isa::ptype(word) != 0b10 {
                return Err(Trap::undefined());
            }
            match opcode {
                0b110 => {
                    let value = self.st.v.high(n);
                    self.write_reg(d, 64, false, value);
                }
                0b111 => {
                    let value = self.read_reg(n, 64, false);
                    self.st.v.set_high(d, value);
                }
                _ => return Err(Trap::undefined()),
            }
            return Ok(());
        }

        let prec = self.arith_prec(word)?;
        let bytes = prec.bytes();
        let env = fp::env(self.st.sys.fpcr, prec);
        match opcode {
            // `FMOV` between the files moves bits and rounds nothing, so the
            // two widths must agree exactly: `W`↔`S` and `X`↔`D`. `X`↔`S`
            // would be a conversion, and the architecture does not allocate
            // it. A half (`FEAT_FP16`, which `arith_prec` asked for) moves
            // to and from either, zero-extended one way and the low sixteen
            // bits the other.
            0b110 | 0b111 => {
                let matched = match prec {
                    fp::Prec::Single => !sixty_four,
                    fp::Prec::Double => sixty_four,
                    fp::Prec::Half => true,
                };
                if rmode != 0 || !matched {
                    return Err(Trap::undefined());
                }
                if opcode == 0b110 {
                    let value = self.st.v.read(n, bytes);
                    self.write_reg(d, int_bits, false, value);
                } else {
                    let value = self.read_reg(n, int_bits, false);
                    self.st.v.write(d, bytes, value);
                }
            }
            // `SCVTF`/`UCVTF`: integer to floating point, rounded in the
            // direction `FPCR` names — these are the only conversions in the
            // group that do not carry their own.
            0b010 | 0b011 => {
                if rmode != 0 {
                    return Err(Trap::undefined());
                }
                let value = self.read_reg(n, int_bits, false);
                let (result, flags) = fp::from_int(prec, value, int_bits, opcode == 0b010, env);
                self.set_fp_flags(flags);
                self.st.v.write(d, bytes, result);
            }
            // `FCVT{N,P,M,Z}{S,U}`: the direction is in `rmode`, on the same
            // encoding `FPCR.RMode` uses — which is why this reads it through
            // the same function rather than a second table.
            0b000 | 0b001 => {
                let env = env.round(fp::rounding(u64::from(rmode) << fp::fpcr::RMODE_SHIFT));
                let value = self.st.v.read(n, bytes);
                let (result, flags) = fp::to_int(prec, value, int_bits, opcode == 0b000, env);
                self.set_fp_flags(flags);
                self.write_reg(d, int_bits, false, result);
            }
            // `FCVTA{S,U}`: ties away from zero, which `FPCR.RMode` cannot
            // name at all — the reason it is a separate opcode rather than a
            // fifth `rmode`.
            0b100 | 0b101 => {
                if rmode != 0 {
                    return Err(Trap::undefined());
                }
                let env = env.round(Round::TiesAway);
                let value = self.st.v.read(n, bytes);
                let (result, flags) = fp::to_int(prec, value, int_bits, opcode == 0b100, env);
                self.set_fp_flags(flags);
                self.write_reg(d, int_bits, false, result);
            }
            _ => return Err(Trap::undefined()),
        }
        Ok(())
    }

    /// Conversion between a SIMD&FP register and a fixed-point value in a
    /// general one.
    fn fp_fixed_convert(&mut self, word: u32) -> Result<(), Trap> {
        let d = isa::rd(word);
        let n = isa::rn(word);
        let prec = self.arith_prec(word)?;
        let bytes = prec.bytes();
        let sixty_four = isa::sf(word);
        let int_bits = if sixty_four { 64 } else { 32 };
        // DDI 0487: with `sf == 0` the top bit of `scale` must be set, which
        // is exactly the statement that a 32-bit form may not name more than
        // 32 fraction bits.
        if !sixty_four && isa::field(word, 15, 10) < 32 {
            return Err(Trap::undefined());
        }
        let fbits = isa::fbits(word);
        let env = fp::env(self.st.sys.fpcr, prec);
        match isa::cvt_opcode(word) {
            opcode @ (0b010 | 0b011) => {
                let value = self.read_reg(n, int_bits, false);
                let (result, flags) =
                    fp::from_fixed(prec, value, int_bits, fbits, opcode == 0b010, env);
                self.set_fp_flags(flags);
                self.st.v.write(d, bytes, result);
            }
            opcode @ (0b000 | 0b001) => {
                let value = self.st.v.read(n, bytes);
                let env = env.round(Round::TowardZero);
                let (result, flags) =
                    fp::to_fixed(prec, value, int_bits, fbits, opcode == 0b000, env);
                self.set_fp_flags(flags);
                self.write_reg(d, int_bits, false, result);
            }
            _ => return Err(Trap::undefined()),
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // SIMD&FP loads and stores
    // -----------------------------------------------------------------

    /// A SIMD&FP load or store, dispatched by addressing mode.
    fn fp_load_store(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        match fmt {
            Fmt::LdStFpPairOff | Fmt::LdStFpPairPost | Fmt::LdStFpPairPre => {
                self.fp_pair(word, fmt)
            }
            _ => self.fp_single(word, fmt),
        }
    }

    /// Move `bytes` bytes between memory at `addr` and SIMD&FP register `t`.
    ///
    /// The 128-bit width is two 64-bit accesses, because that is the widest
    /// value the bus carries — but the *alignment* it is checked against is
    /// sixteen, which is the access the guest asked for.
    fn fp_access(&mut self, addr: u64, bytes: u64, t: u32, load: bool) -> Result<(), Trap> {
        if bytes < 16 {
            if load {
                let value = self.load(addr, bytes)?;
                self.st.v.write(t, bytes, value);
            } else {
                let value = self.st.v.read(t, bytes);
                self.store(addr, bytes, value)?;
            }
            return Ok(());
        }
        let kind = if load { Access::Load } else { Access::Store };
        self.check_align(addr, 16, kind, false)?;
        // Two transfers and one access: an observer is shown sixteen bytes,
        // and is offered the sixteen before the first eight move.
        if self.offering() {
            if load {
                self.offer_load(addr, 16, 8)?;
            } else {
                let value = self.st.v.q(t).to_le_bytes();
                self.offer_bytes(addr, 8, &value)?;
            }
        }
        self.grouped(16, |exec| {
            if load {
                let lo = exec.load(addr, 8)?;
                let hi = exec.load(addr.wrapping_add(8), 8)?;
                exec.st.v.set_q(t, u128::from(lo) | (u128::from(hi) << 64));
            } else {
                let value = exec.st.v.q(t);
                exec.store(addr, 8, value as u64)?;
                exec.store(addr.wrapping_add(8), 8, (value >> 64) as u64)?;
            }
            Ok(())
        })
    }

    /// A single-register SIMD&FP load or store.
    fn fp_single(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        let scale = isa::fp_ls_scale(word).ok_or_else(Trap::undefined)?;
        let bytes = 1u64 << scale;
        let load = isa::bit(word, 22);
        let t = isa::rd(word);
        let n = isa::rn(word);
        let base = self.read_reg(n, 64, true);

        let (addr, writeback) = match fmt {
            Fmt::LdStFpUImm => (
                base.wrapping_add(u64::from(isa::imm12(word)) << scale),
                None,
            ),
            Fmt::LdStFpUnscaled => (base.wrapping_add(isa::imm9(word) as u64), None),
            Fmt::LdStFpPost => (base, Some(base.wrapping_add(isa::imm9(word) as u64))),
            Fmt::LdStFpPre => {
                let a = base.wrapping_add(isa::imm9(word) as u64);
                (a, Some(a))
            }
            _ => {
                let option = isa::extend_option(word);
                if option & 2 == 0 {
                    return Err(Trap::undefined());
                }
                let amount = if isa::bit(word, 12) { scale } else { 0 };
                let index =
                    isa::extend_reg(self.read_reg(isa::rm(word), 64, false), option, amount);
                (base.wrapping_add(index), None)
            }
        };
        self.fp_access(addr, bytes, t, load)?;
        // As on the integer side, the write-back happens after the access so a
        // fault leaves the base register restartable.
        if let Some(value) = writeback {
            self.write_reg(n, 64, true, value);
        }
        Ok(())
    }

    /// A SIMD&FP load or store of a register pair.
    fn fp_pair(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        let scale = isa::fp_opc_scale(word).ok_or_else(Trap::undefined)?;
        let bytes = 1u64 << scale;
        let load = isa::bit(word, 22);
        let t = isa::rd(word);
        let t2 = isa::ra(word);
        let n = isa::rn(word);
        let base = self.read_reg(n, 64, true);
        let offset = (isa::imm7(word) << scale) as u64;

        let (addr, writeback) = match fmt {
            Fmt::LdStFpPairOff => (base.wrapping_add(offset), None),
            Fmt::LdStFpPairPost => (base, Some(base.wrapping_add(offset))),
            _ => {
                let a = base.wrapping_add(offset);
                (a, Some(a))
            }
        };
        self.fp_access(addr, bytes, t, load)?;
        self.fp_access(addr.wrapping_add(bytes), bytes, t2, load)?;
        if let Some(value) = writeback {
            self.write_reg(n, 64, true, value);
        }
        Ok(())
    }

    /// `LDR <Vt>, #label`: a SIMD&FP load from a PC-relative literal.
    fn fp_literal(&mut self, word: u32) -> Result<(), Trap> {
        let scale = isa::fp_opc_scale(word).ok_or_else(Trap::undefined)?;
        let addr = self.this_pc.wrapping_add(isa::imm19(word) as u64);
        self.fp_access(addr, 1u64 << scale, isa::rd(word), true)
    }

    // -----------------------------------------------------------------
    // Advanced SIMD
    // -----------------------------------------------------------------

    /// The arrangement a `size`:`Q` pair names, or `UNDEFINED`.
    fn arr_size(&self, word: u32) -> Result<Arrangement, Trap> {
        Arrangement::from_size(isa::simd_size(word), isa::q(word)).ok_or_else(Trap::undefined)
    }

    /// The arrangement a floating-point `sz`:`Q` pair names, or `UNDEFINED`.
    fn arr_sz(&self, word: u32) -> Result<Arrangement, Trap> {
        Arrangement::from_sz(isa::simd_sz(word), isa::q(word)).ok_or_else(Trap::undefined)
    }

    /// Write a vector result, zeroing everything above the operand width.
    ///
    /// DDI 0487 C1.2.2 again: a 64-bit vector operation clears the top half of
    /// its destination. Doing it here rather than in each operation is what
    /// stops one of forty lanewise loops forgetting.
    fn vset(&mut self, index: u32, arr: Arrangement, value: u128) {
        let masked = if arr.is_q() {
            value
        } else {
            value & u128::from(u64::MAX)
        };
        self.st.v.set_q(index, masked);
    }

    /// Everything with `Feat::AdvSimd` in the table, once the access check
    /// passed.
    fn simd_execute(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        if fmt.is_struct_load_store() {
            return self.simd_struct(word, fmt);
        }
        match fmt {
            Fmt::VecModImm => self.simd_mod_imm(word, op),
            Fmt::VecDupElem | Fmt::VecDupGen | Fmt::VecToGp | Fmt::VecInsGen | Fmt::VecInsElem => {
                self.simd_copy(word, op, fmt)
            }
            Fmt::VecThreeSame => self.simd_three_same(word, op),
            Fmt::VecThreeSameLog => self.simd_three_same_log(word, op),
            Fmt::VecThreeSameFp => self.simd_three_same_fp(word, op),
            Fmt::VecTwoMisc | Fmt::VecCmpZero => self.simd_two_misc(word, op),
            Fmt::VecTwoMiscFp | Fmt::VecCmpZeroFp => self.simd_two_misc_fp(word, op),
            Fmt::VecNarrow => self.simd_narrow(word, op),
            Fmt::VecWiden => self.simd_widen(word),
            Fmt::VecPairLong => self.simd_pair_long(word, op),
            Fmt::VecAcross => self.simd_across(word, op),
            Fmt::VecAcrossFp => self.simd_across_fp(word, op),
            Fmt::VecExt => self.simd_ext(word),
            Fmt::VecTable => self.simd_table(word, op),
            Fmt::VecShiftImm => self.simd_shift_imm(word, op, false),
            Fmt::SimdScalarShiftD | Fmt::SimdScalarFix => self.simd_shift_imm(word, op, true),
            Fmt::VecShiftLong | Fmt::VecShiftLongFixed => self.simd_shift_long(word, op),
            Fmt::VecShiftNarrow => self.simd_shift_narrow(word, op),
            Fmt::VecThreeDiff | Fmt::VecThreeWide => self.simd_three_diff(word, op, fmt),
            Fmt::VecThreeNarrow => self.simd_three_narrow(word, op),
            Fmt::VecByElem => self.simd_by_elem(word, op),
            Fmt::VecByElemLong => self.simd_by_elem_long(word, op),
            Fmt::SimdScalarByElem | Fmt::SimdScalarByElemLong => {
                self.simd_scalar_by_elem(word, op, fmt)
            }
            Fmt::SimdScalarByElemFp => self.simd_scalar_by_elem_fp(word, op),
            Fmt::SimdScalarThree
            | Fmt::SimdScalarTwo
            | Fmt::SimdScalarCmpZero
            | Fmt::SimdScalarPair => self.simd_scalar(word, op, fmt),
            Fmt::SimdScalarCvtFp => self.simd_scalar_cvt(word, op),
            Fmt::SimdScalarThreeSz
            | Fmt::SimdScalarTwoSz
            | Fmt::SimdScalarNarrow
            | Fmt::SimdScalarDiff
            | Fmt::SimdScalarShift
            | Fmt::SimdScalarShiftNarrow => self.simd_scalar_sat(word, op, fmt),
            // Every `Feat::AdvSimd` row is one of the formats above; a new row
            // with a format nothing here handles is a gap rather than a
            // silent no-op.
            _ => Err(Trap::undefined()),
        }
    }

    /// The modified-immediate family: `MOVI`, `MVNI`, `FMOV`, and the
    /// immediate forms of `ORR` and `BIC`.
    fn simd_mod_imm(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let q = isa::q(word);
        // `FMOV Vd.2D, #imm` has no 64-bit spelling: one double fills half a
        // register, and the encoding with `Q == 0` is unallocated rather than
        // meaning `FMOV Dd, #imm` (which is the *scalar* `FMOV`, elsewhere).
        if op == Op::FmovVecD && !q {
            return Err(Trap::undefined());
        }
        let imm = simd::expand_imm(
            isa::bit(word, 29),
            isa::simd_cmode(word),
            isa::simd_imm8(word),
        )
        .ok_or_else(Trap::undefined)?;
        let wide = if q {
            u128::from(imm) | (u128::from(imm) << 64)
        } else {
            u128::from(imm)
        };
        let d = isa::rd(word);
        let value = match op {
            Op::MvniShift | Op::MvniShiftH | Op::MvniMsl => !wide,
            Op::OrrVecImm | Op::OrrVecImmH => self.st.v.q(d) | wide,
            Op::BicVecImm | Op::BicVecImmH => self.st.v.q(d) & !wide,
            _ => wide,
        };
        let arr = Arrangement {
            esize: 0,
            lanes: if q { 16 } else { 8 },
        };
        self.vset(d, arr, value);
        Ok(())
    }

    /// The element width and lane index an `imm5` field names.
    ///
    /// DDI 0487 spells both in one field by the position of its lowest set
    /// bit — `xxxx1` is a byte, `xxx10` a halfword, and so on — so a zero low
    /// nibble names no width at all and is `UNDEFINED`.
    fn imm5_lane(word: u32) -> Result<(u32, u32), Trap> {
        let imm5 = isa::simd_imm5(word);
        if imm5 & 0xf == 0 {
            return Err(Trap::undefined());
        }
        let esize = imm5.trailing_zeros();
        Ok((esize, imm5 >> (esize + 1)))
    }

    /// `DUP`, `INS`, `UMOV` and `SMOV`: the moves between a lane and either a
    /// general register or every other lane.
    fn simd_copy(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let (esize, index) = Self::imm5_lane(word)?;
        let q = isa::q(word);
        let d = isa::rd(word);
        let n = isa::rn(word);
        match fmt {
            Fmt::VecDupElem | Fmt::VecDupGen => {
                let arr = Arrangement::from_size(esize, q).ok_or_else(Trap::undefined)?;
                let source = if fmt == Fmt::VecDupGen {
                    self.read_reg(n, if esize == 3 { 64 } else { 32 }, false)
                } else {
                    simd::elem(self.st.v.q(n), esize, index)
                };
                let mut out = 0u128;
                for lane in 0..arr.lanes {
                    out = simd::set_elem(out, esize, lane, source);
                }
                self.vset(d, arr, out);
            }
            Fmt::VecToGp => {
                let value = simd::elem(self.st.v.q(n), esize, index);
                let width = if q { 64 } else { 32 };
                if op == Op::Umov {
                    // `UMOV` moves a whole lane, so the destination width and
                    // the element width must agree: only `D` reaches an `X`
                    // register and nothing narrower may.
                    if (esize == 3) != q {
                        return Err(Trap::undefined());
                    }
                    self.write_reg(d, width, false, value);
                } else {
                    // `SMOV` sign-extends, so a *narrower* element into a
                    // wider register is the whole point — but there is
                    // nothing above a doubleword to extend into, and a word
                    // only extends into an `X`.
                    if esize == 3 || (esize == 2 && !q) {
                        return Err(Trap::undefined());
                    }
                    self.write_reg(d, width, false, simd::sext(value, esize) as u64);
                }
            }
            // `INS` is the one vector write that merges: it names a lane, and
            // the rest of the register keeps what it had.
            Fmt::VecInsGen => {
                let value = self.read_reg(n, if esize == 3 { 64 } else { 32 }, false);
                let current = self.st.v.q(d);
                self.st
                    .v
                    .set_q(d, simd::set_elem(current, esize, index, value));
            }
            _ => {
                let index2 = isa::simd_imm4(word) >> esize;
                let value = simd::elem(self.st.v.q(n), esize, index2);
                let current = self.st.v.q(d);
                self.st
                    .v
                    .set_q(d, simd::set_elem(current, esize, index, value));
            }
        }
        Ok(())
    }

    /// Three registers of the same shape, integer.
    #[allow(clippy::too_many_lines)]
    fn simd_three_same(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let arr = self.arr_size(word)?;
        // Not every lanewise operation has a doubleword form. The ones that
        // do are the ones a 64-bit general register could also do — add,
        // subtract, compare, shift — and the ones that do not are exactly the
        // ones A64 never gave a scalar spelling: there is no `SMAX X0, X1,
        // X2`, and `SMAX V0.2D` is reserved rather than an oversight.
        if arr.esize == 3
            && matches!(
                op,
                Op::MulVec
                    | Op::MlaVec
                    | Op::MlsVec
                    | Op::SmaxVec
                    | Op::SminVec
                    | Op::UmaxVec
                    | Op::UminVec
                    | Op::SabdVec
                    | Op::UabdVec
                    | Op::SabaVec
                    | Op::UabaVec
                    | Op::SmaxpVec
                    | Op::SminpVec
                    | Op::UmaxpVec
                    | Op::UminpVec
            )
        {
            return Err(Trap::undefined());
        }

        let e = arr.esize;
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));

        // The saturating and halving rows first, because they are the ones
        // that return two things: a value and whether it was clamped.
        if let Some(kind) = sat_op(op) {
            if sat_width_reserved(kind, e) {
                return Err(Trap::undefined());
            }
            let mut saturated = false;
            let mut out = 0u128;
            for lane in 0..arr.lanes {
                let (value, q) =
                    sat_eval(kind, e, simd::elem(a, e, lane), simd::elem(b, e, lane), 0);
                saturated |= q;
                out = simd::set_elem(out, e, lane, value);
            }
            self.set_qc(saturated);
            self.vset(d, arr, out);
            return Ok(());
        }

        // The permutes read their two sources as a shape rather than
        // lanewise, so they cannot be a lane function.
        if let Some(out) = simd_permute(op, arr, a, b) {
            self.vset(d, arr, out);
            return Ok(());
        }

        // A pairwise operation folds *adjacent* lanes of one source, so it is
        // the same lane function over a different pairing — which is why the
        // function is chosen once and the loop twice.
        let pairwise: Option<fn(u32, u64, u64) -> u64> = match op {
            Op::AddpVec => Some(simd::add),
            Op::SmaxpVec => Some(simd::smax),
            Op::SminpVec => Some(simd::smin),
            Op::UmaxpVec => Some(simd::umax),
            Op::UminpVec => Some(simd::umin),
            _ => None,
        };
        if let Some(f) = pairwise {
            let half = arr.lanes / 2;
            let mut out = 0u128;
            for lane in 0..arr.lanes {
                let (source, k) = if lane < half {
                    (a, lane)
                } else {
                    (b, lane - half)
                };
                let x = simd::elem(source, e, 2 * k);
                let y = simd::elem(source, e, 2 * k + 1);
                out = simd::set_elem(out, e, lane, f(e, x, y));
            }
            self.vset(d, arr, out);
            return Ok(());
        }

        let accumulate = matches!(op, Op::MlaVec | Op::MlsVec | Op::SabaVec | Op::UabaVec);
        let current = self.st.v.q(d);
        let f: fn(u32, u64, u64) -> u64 = match op {
            Op::AddVec => simd::add,
            Op::SubVec => simd::sub,
            Op::MulVec | Op::MlaVec | Op::MlsVec => simd::mul,
            Op::SmaxVec => simd::smax,
            Op::SminVec => simd::smin,
            Op::UmaxVec => simd::umax,
            Op::UminVec => simd::umin,
            Op::SabdVec | Op::SabaVec => simd::sabd,
            Op::UabdVec | Op::UabaVec => simd::uabd,
            // PMUL fixes size=00 in the table. set_elem keeps the low byte.
            Op::PmulVec => |_, a, b| crate::crypto::clmul::<8>(a, b) as u64,
            Op::CmgtVec => simd::cmgt,
            Op::CmgeVec => simd::cmge,
            Op::CmhiVec => simd::cmhi,
            Op::CmhsVec => simd::cmhs,
            Op::CmeqVec => simd::cmeq,
            Op::CmtstVec => simd::cmtst,
            Op::SshlVec => |e, a, b| simd::shl_reg(e, a, b, true),
            Op::UshlVec => |e, a, b| simd::shl_reg(e, a, b, false),
            _ => return Err(Trap::undefined()),
        };
        let mut out = 0u128;
        for lane in 0..arr.lanes {
            let x = simd::elem(a, e, lane);
            let y = simd::elem(b, e, lane);
            let mut value = f(e, x, y);
            if accumulate {
                let acc = simd::elem(current, e, lane);
                value = if op == Op::MlsVec {
                    simd::sub(e, acc, value)
                } else {
                    simd::add(e, acc, value)
                };
            }
            out = simd::set_elem(out, e, lane, value);
        }
        self.vset(d, arr, out);
        Ok(())
    }

    /// The bitwise three-register operations, which have no element width at
    /// all — `size` selects the *operation*, not a shape.
    fn simd_three_same_log(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let q = isa::q(word);
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));
        let c = self.st.v.q(d);
        // DDI 0487 C7: the three insert forms differ only in where the mask
        // comes from and whether it is inverted, so they are one expression
        // with two parameters rather than three near-identical lines.
        let value = match op {
            Op::AndVec => a & b,
            Op::BicVec => a & !b,
            Op::OrrVec => a | b,
            Op::OrnVec => a | !b,
            Op::EorVec => a ^ b,
            Op::BslVec => b ^ ((b ^ a) & c),
            Op::BitVec => c ^ ((c ^ a) & b),
            Op::BifVec => c ^ ((c ^ a) & !b),
            _ => return Err(Trap::undefined()),
        };
        let arr = Arrangement {
            esize: 0,
            lanes: if q { 16 } else { 8 },
        };
        self.vset(d, arr, value);
        Ok(())
    }

    /// Three registers of the same shape, floating point.
    fn simd_three_same_fp(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let arr = self.arr_sz(word)?;
        let prec = arr.prec().ok_or_else(Trap::undefined)?;
        let e = arr.esize;
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));
        let current = self.st.v.q(d);
        let env = fp::env(self.st.sys.fpcr, prec);
        let mut flags = Flags::NONE;
        let mut out = 0u128;

        let pairwise = matches!(
            op,
            Op::FaddpVec | Op::FmaxpVec | Op::FminpVec | Op::FmaxnmpVec | Op::FminnmpVec
        );
        for lane in 0..arr.lanes {
            let (x, y) = if pairwise {
                let half = arr.lanes / 2;
                let (source, k) = if lane < half {
                    (a, lane)
                } else {
                    (b, lane - half)
                };
                (
                    simd::elem(source, e, 2 * k),
                    simd::elem(source, e, 2 * k + 1),
                )
            } else {
                (simd::elem(a, e, lane), simd::elem(b, e, lane))
            };
            let (value, f) = match op {
                Op::FaddVec | Op::FaddpVec => fp::add(prec, x, y, env),
                Op::FsubVec => fp::sub(prec, x, y, env),
                Op::FmulVec => fp::mul(prec, x, y, env),
                Op::FmulxVec => fp::mulx(prec, x, y, env),
                Op::FdivVec => fp::div(prec, x, y, env),
                Op::FrecpsVec => fp::recip_step(prec, x, y, false, env),
                Op::FrsqrtsVec => fp::recip_step(prec, x, y, true, env),
                Op::FmaxVec | Op::FmaxpVec => fp::max_min(prec, x, y, false, env),
                Op::FminVec | Op::FminpVec => fp::max_min(prec, x, y, true, env),
                Op::FmaxnmVec | Op::FmaxnmpVec => fp::max_min_num(prec, x, y, false, env),
                Op::FminnmVec | Op::FminnmpVec => fp::max_min_num(prec, x, y, true, env),
                Op::FabdVec => simd::fabd(prec, x, y, env),
                Op::FmlaVec | Op::FmlsVec => {
                    let addend = simd::elem(current, e, lane);
                    let op1 = if op == Op::FmlaVec {
                        x
                    } else {
                        fp::neg(prec, x)
                    };
                    fp::mul_add(prec, addend, op1, y, env)
                }
                Op::FcmeqVec | Op::FcmgeVec | Op::FcmgtVec | Op::FacgeVec | Op::FacgtVec => {
                    let kind = match op {
                        Op::FcmeqVec => FpCmp::Eq,
                        Op::FcmgeVec => FpCmp::Ge,
                        Op::FcmgtVec => FpCmp::Gt,
                        Op::FacgeVec => FpCmp::AbsGe,
                        _ => FpCmp::AbsGt,
                    };
                    let (held, f) = simd::fcompare(prec, x, y, kind, env);
                    (simd::mask_of(held, e), f)
                }
                _ => return Err(Trap::undefined()),
            };
            flags |= f;
            out = simd::set_elem(out, e, lane, value);
        }
        self.set_fp_flags(flags);
        self.vset(d, arr, out);
        Ok(())
    }

    /// Two registers, integer: the reversals, the bit counters and the
    /// compares against zero.
    #[allow(clippy::too_many_lines)]
    fn simd_two_misc(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let arr = self.arr_size(word)?;
        let e = arr.esize;
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));

        // `SUQADD`, `USQADD`, `SQABS` and `SQNEG` are two-register forms of the
        // same lane rules the three-same group uses, and the first two read
        // the destination as their accumulator — which is the operand a
        // reading that treats `Vn` as "the source" puts in the wrong place.
        if let Some(kind) = sat_op(op) {
            let current = self.st.v.q(d);
            let mut saturated = false;
            let mut out = 0u128;
            for lane in 0..arr.lanes {
                let (value, q) = sat_eval(
                    kind,
                    e,
                    simd::elem(a, e, lane),
                    0,
                    simd::elem(current, e, lane),
                );
                saturated |= q;
                out = simd::set_elem(out, e, lane, value);
            }
            self.set_qc(saturated);
            self.vset(d, arr, out);
            return Ok(());
        }

        // `REV64`, `REV32` and `REV16` reverse the elements inside a
        // container, and the element must be narrower than the container —
        // `REV16 V0.4S` reverses nothing and is unallocated rather than a
        // move.
        let container = match op {
            Op::Rev64Vec => Some(3),
            Op::Rev32Vec => Some(2),
            Op::Rev16Vec => Some(1),
            _ => None,
        };
        if let Some(group) = container {
            if e >= group {
                return Err(Trap::undefined());
            }
            let lo = simd::rev_within(a as u64, e, group);
            let hi = simd::rev_within((a >> 64) as u64, e, group);
            let out = u128::from(lo) | (u128::from(hi) << 64);
            self.vset(d, arr, out);
            return Ok(());
        }

        // `NOT`, `RBIT` and `CNT` operate on **bytes** whatever `size` says,
        // and `size` is part of what selects them: `NOT` is `00` and `RBIT` is
        // `01` on the same opcode, so reading it as an element width would
        // make `RBIT` a halfword operation and reject it. `CNT` is the one of
        // the three whose row leaves `size` free, so it is the one that has
        // to check it.
        let bytes = Arrangement {
            esize: 0,
            lanes: arr.lanes << e,
        };
        let bytewise = match op {
            Op::NotVec => Some(!a),
            Op::RbitVec => Some(
                u128::from(simd::rbit_bytes(a as u64))
                    | (u128::from(simd::rbit_bytes((a >> 64) as u64)) << 64),
            ),
            Op::CntVec => Some(
                u128::from(simd::cnt_bytes(a as u64))
                    | (u128::from(simd::cnt_bytes((a >> 64) as u64)) << 64),
            ),
            _ => None,
        };
        if let Some(out) = bytewise {
            if op == Op::CntVec && e != 0 {
                return Err(Trap::undefined());
            }
            self.vset(d, bytes, out);
            return Ok(());
        }

        let f: fn(u32, u64) -> u64 = match op {
            Op::AbsVec => simd::abs,
            Op::NegVec => simd::neg,
            Op::ClsVec => simd::cls,
            Op::ClzVec => simd::clz,
            Op::CmgtZeroVec => |e, x| simd::cmgt(e, x, 0),
            Op::CmgeZeroVec => |e, x| simd::cmge(e, x, 0),
            Op::CmeqZeroVec => |e, x| simd::cmeq(e, x, 0),
            Op::CmltZeroVec => |e, x| simd::cmgt(e, 0, x),
            Op::CmleZeroVec => |e, x| simd::cmge(e, 0, x),
            _ => return Err(Trap::undefined()),
        };
        // `CLS` and `CLZ` have no doubleword form: there is no `V0.1D`
        // arrangement for them and `V0.2D` is unallocated.
        if matches!(op, Op::ClsVec | Op::ClzVec) && e == 3 {
            return Err(Trap::undefined());
        }
        let mut out = 0u128;
        for lane in 0..arr.lanes {
            out = simd::set_elem(out, e, lane, f(e, simd::elem(a, e, lane)));
        }
        self.vset(d, arr, out);
        Ok(())
    }

    /// Two registers, floating point: the sign operations, the roundings, the
    /// conversions and the compares against zero.
    #[allow(clippy::too_many_lines)]
    fn simd_two_misc_fp(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let arr = self.arr_sz(word)?;
        let prec = arr.prec().ok_or_else(Trap::undefined)?;
        let e = arr.esize;
        let bits = arr.bits();
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let env = fp::env(self.st.sys.fpcr, prec);
        let mut flags = Flags::NONE;
        let mut out = 0u128;

        for lane in 0..arr.lanes {
            let x = simd::elem(a, e, lane);
            let rint = |mode: Option<Round>, signal| {
                let env = match mode {
                    Some(r) => env.round(r),
                    None => env,
                };
                fp::round_int(prec, x, env, signal)
            };
            let to_int = |mode: Option<Round>, signed| {
                let env = match mode {
                    Some(r) => env.round(r),
                    None => env,
                };
                fp::to_int(prec, x, bits, signed, env)
            };
            let compare = |kind| {
                let (held, f) = simd::fcompare(prec, x, 0, kind, env);
                (simd::mask_of(held, e), f)
            };
            let (value, f) = match op {
                Op::FabsVec => (fp::abs(prec, x), Flags::NONE),
                Op::FnegVec => (fp::neg(prec, x), Flags::NONE),
                Op::FsqrtVec => fp::sqrt(prec, x, env),
                Op::FrecpeVec => fp::recip_estimate(prec, x, env),
                Op::FrsqrteVec => fp::rsqrt_estimate(prec, x, env),
                // DDI 0487 C7.2 "URECPE", "URSQRTE": integer lanes, so no
                // exception and nothing of `FPCR`.
                Op::UrecpeVec => (simd::unsigned_recip_estimate(x), Flags::NONE),
                Op::UrsqrteVec => (simd::unsigned_rsqrt_estimate(x), Flags::NONE),
                Op::FrintnVec => rint(Some(Round::TiesEven), false),
                Op::FrintmVec => rint(Some(Round::TowardNegative), false),
                Op::FrintpVec => rint(Some(Round::TowardPositive), false),
                Op::FrintzVec => rint(Some(Round::TowardZero), false),
                Op::FrintaVec => rint(Some(Round::TiesAway), false),
                Op::FrintxVec => rint(None, true),
                Op::FrintiVec => rint(None, false),
                Op::FcvtnsVec => to_int(Some(Round::TiesEven), true),
                Op::FcvtnuVec => to_int(Some(Round::TiesEven), false),
                Op::FcvtmsVec => to_int(Some(Round::TowardNegative), true),
                Op::FcvtmuVec => to_int(Some(Round::TowardNegative), false),
                Op::FcvtpsVec => to_int(Some(Round::TowardPositive), true),
                Op::FcvtpuVec => to_int(Some(Round::TowardPositive), false),
                Op::FcvtzsVec => to_int(Some(Round::TowardZero), true),
                Op::FcvtzuVec => to_int(Some(Round::TowardZero), false),
                Op::FcvtasVec => to_int(Some(Round::TiesAway), true),
                Op::FcvtauVec => to_int(Some(Round::TiesAway), false),
                Op::ScvtfVec => fp::from_int(prec, x, bits, true, env),
                Op::UcvtfVec => fp::from_int(prec, x, bits, false, env),
                Op::FcmeqZeroVec => compare(FpCmp::Eq),
                Op::FcmgeZeroVec => compare(FpCmp::Ge),
                Op::FcmgtZeroVec => compare(FpCmp::Gt),
                // `FCMLT`/`FCMLE` against zero are the same comparison with
                // the operands the other way round; zero is its own negation
                // for this purpose, so no sign flip is needed.
                Op::FcmltZeroVec => {
                    let (held, f) = simd::fcompare(prec, 0, x, FpCmp::Gt, env);
                    (simd::mask_of(held, e), f)
                }
                Op::FcmleZeroVec => {
                    let (held, f) = simd::fcompare(prec, 0, x, FpCmp::Ge, env);
                    (simd::mask_of(held, e), f)
                }
                _ => return Err(Trap::undefined()),
            };
            flags |= f;
            out = simd::set_elem(out, e, lane, value);
        }
        self.set_fp_flags(flags);
        self.vset(d, arr, out);
        Ok(())
    }

    /// A result half as wide as its source, written into the half of the
    /// destination `Q` selects: `XTN`, the three saturating extract-narrows,
    /// and `FCVTN`.
    fn simd_narrow(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        // `FCVTN` takes its destination width from `sz`; the four integer
        // narrows — `XTN` and the three saturating extracts — take it from
        // `size`, one field wider.
        let integer = !matches!(op, Op::FcvtnVec | Op::FcvtxnVec);
        let (dst, src) = if integer {
            let size = isa::simd_size(word);
            if size > 2 {
                return Err(Trap::undefined());
            }
            (size, size + 1)
        } else {
            let sz = u32::from(isa::simd_sz(word));
            (1 + sz, 2 + sz)
        };
        let rule = narrow_rule(op);
        let lanes = 64 / (8 << dst);
        let a = self.st.v.q(isa::rn(word));
        let mut half = 0u128;
        let mut flags = Flags::NONE;
        let mut saturated = false;
        for lane in 0..lanes {
            let x = simd::elem(a, src, lane);
            let value = if let Some((signed, rounding, to)) = rule {
                // An extract-narrow is a narrowing shift by nothing, which is
                // why it is the same function: the only thing `SQXTN` adds to
                // `XTN` is the bound, and the bound is a parameter.
                let (value, q) = simd::shift_narrow(dst, x, 0, signed, rounding, to);
                saturated |= q;
                value
            } else if op == Op::FcvtxnVec {
                let (value, f) = fp::convert_round_odd(x, self.st.sys.fpcr);
                flags |= f;
                value
            } else {
                let (from, to) = (prec_of(src)?, prec_of(dst)?);
                let (value, f) = fp::convert(from, to, x, self.st.sys.fpcr);
                flags |= f;
                value
            };
            half = simd::set_elem(half, dst, lane, value);
        }
        self.set_fp_flags(flags);
        self.set_qc(saturated);
        self.write_half(isa::rd(word), isa::q(word), half);
        Ok(())
    }

    /// Write a 64-bit result into the low or high half of a vector register.
    ///
    /// The low half zeroes the top — it is an ordinary 64-bit vector write —
    /// while the high half *merges*, because that is what the `2` in `XTN2`
    /// means: the instruction exists to fill the other half of a register the
    /// unsuffixed form already wrote.
    fn write_half(&mut self, index: u32, high: bool, value: u128) {
        if high {
            let current = self.st.v.q(index) & u128::from(u64::MAX);
            self.st.v.set_q(index, current | (value << 64));
        } else {
            self.st.v.set_q(index, value & u128::from(u64::MAX));
        }
    }

    /// `FCVTL`/`FCVTL2`: a result twice as wide as its source, read from the
    /// half of the source `Q` selects.
    fn simd_widen(&mut self, word: u32) -> Result<(), Trap> {
        let sz = u32::from(isa::simd_sz(word));
        let (src, dst) = (1 + sz, 2 + sz);
        let lanes = 64 / (8 << src);
        let whole = self.st.v.q(isa::rn(word));
        let source = if isa::q(word) { whole >> 64 } else { whole };
        let (from, to) = (prec_of(src)?, prec_of(dst)?);
        let mut out = 0u128;
        let mut flags = Flags::NONE;
        for lane in 0..lanes {
            let x = simd::elem(source, src, lane);
            let (value, f) = fp::convert(from, to, x, self.st.sys.fpcr);
            flags |= f;
            out = simd::set_elem(out, dst, lane, value);
        }
        self.set_fp_flags(flags);
        self.st.v.set_q(isa::rd(word), out);
        Ok(())
    }

    /// A reduction across the lanes, integer.
    fn simd_across(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let arr = self.arr_size(word)?;
        let e = arr.esize;
        // A reduction over a doubleword is one lane wide or two, and Arm
        // allocates neither: `size == 0b11` is reserved and `0b10` needs
        // `Q == 1` because `2S` would fold a pair, which `ADDP` already does.
        if e == 3 || (e == 2 && !isa::q(word)) {
            return Err(Trap::undefined());
        }
        let a = self.st.v.q(isa::rn(word));
        let widening = matches!(op, Op::SaddlvVec | Op::UaddlvVec);
        let dst = if widening { e + 1 } else { e };
        let mut acc = if widening { 0 } else { simd::elem(a, e, 0) };
        let start = u32::from(!widening);
        for lane in start..arr.lanes {
            let x = simd::elem(a, e, lane);
            acc = match op {
                Op::AddvVec => simd::add(e, acc, x),
                Op::SmaxvVec => simd::smax(e, acc, x),
                Op::SminvVec => simd::smin(e, acc, x),
                Op::UmaxvVec => simd::umax(e, acc, x),
                Op::UminvVec => simd::umin(e, acc, x),
                Op::SaddlvVec => simd::add(dst, acc, simd::trunc(simd::sext(x, e) as u64, dst)),
                Op::UaddlvVec => simd::add(dst, acc, x),
                _ => return Err(Trap::undefined()),
            };
        }
        self.st.v.write(isa::rd(word), 1u64 << dst, acc);
        Ok(())
    }

    /// A reduction across the lanes, floating point.
    ///
    /// Only `4S` is allocated: a two-lane reduction is what the scalar
    /// pairwise `FADDP` is for, and there is no 128-bit `2D` form.
    fn simd_across_fp(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        if isa::simd_sz(word) || !isa::q(word) {
            return Err(Trap::undefined());
        }
        let prec = fp::Prec::Single;
        let env = fp::env(self.st.sys.fpcr, prec);
        let a = self.st.v.q(isa::rn(word));
        let mut flags = Flags::NONE;
        let mut fold = |x: u64, y: u64| -> Result<u64, Trap> {
            let (value, f) = match op {
                Op::FmaxvVec => fp::max_min(prec, x, y, false, env),
                Op::FminvVec => fp::max_min(prec, x, y, true, env),
                Op::FmaxnmvVec => fp::max_min_num(prec, x, y, false, env),
                Op::FminnmvVec => fp::max_min_num(prec, x, y, true, env),
                _ => return Err(Trap::undefined()),
            };
            flags |= f;
            Ok(value)
        };
        // DDI 0487's `Reduce` is a *balanced tree*, not a left fold, and for
        // floating point the two differ: `FPMax` returns its second operand
        // when the two compare equal, so `+0.0` against `-0.0` — and which of
        // several NaNs survives — depends on the pairing.
        let lo = fold(simd::elem(a, 2, 0), simd::elem(a, 2, 1))?;
        let hi = fold(simd::elem(a, 2, 2), simd::elem(a, 2, 3))?;
        let acc = fold(lo, hi)?;
        self.set_fp_flags(flags);
        self.st.v.write(isa::rd(word), 4, acc);
        Ok(())
    }

    /// `EXT`: a register-width window sliding across the pair `Vn`:`Vm`.
    fn simd_ext(&mut self, word: u32) -> Result<(), Trap> {
        let q = isa::q(word);
        let position = u64::from(isa::simd_imm4(word));
        let bytes = if q { 16 } else { 8 };
        // With `Q == 0` the window is eight bytes wide, so bit 3 of the
        // position would index past the pair: the architecture leaves it
        // unallocated rather than wrapping.
        if position >= bytes {
            return Err(Trap::undefined());
        }
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));
        let mut out = 0u128;
        for i in 0..bytes {
            let source = position + i;
            let byte = if source < bytes {
                (a >> (8 * source)) & 0xff
            } else {
                (b >> (8 * (source - bytes))) & 0xff
            };
            out |= byte << (8 * i);
        }
        let arr = Arrangement {
            esize: 0,
            lanes: u32::try_from(bytes).unwrap_or(8),
        };
        self.vset(isa::rd(word), arr, out);
        Ok(())
    }

    /// `TBL`/`TBX`: a byte-wise table lookup across up to four registers.
    fn simd_table(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let q = isa::q(word);
        let len = isa::field(word, 14, 13) + 1;
        let bytes = if q { 16u64 } else { 8 };
        let base = isa::rn(word);
        let index = self.st.v.q(isa::rm(word));
        let current = self.st.v.q(isa::rd(word));
        let mut out = 0u128;
        for i in 0..bytes {
            let selector = u32::try_from((index >> (8 * i)) & 0xff).unwrap_or(u32::MAX);
            let value = if selector < 16 * len {
                // The table wraps at `V31`, which is what lets `TBL` name a
                // window ending at `V0`.
                let reg = (base + selector / 16) % 32;
                (self.st.v.q(reg) >> (8 * (selector % 16))) & 0xff
            } else if op == Op::TbxVec {
                (current >> (8 * i)) & 0xff
            } else {
                0
            };
            out |= value << (8 * i);
        }
        let arr = Arrangement {
            esize: 0,
            lanes: u32::try_from(bytes).unwrap_or(8),
        };
        self.vset(isa::rd(word), arr, out);
        Ok(())
    }

    /// The element width an `immh` field names, and the whole `immh:immb`
    /// value the shift amount is computed from.
    ///
    /// `immh == 0b0000` is not a shift at all — it is the modified-immediate
    /// encoding, which the table matches first — so reaching here with it is
    /// a decode bug rather than a guest one, and it is still rejected.
    fn shift_width(word: u32) -> Result<(u32, u32), Trap> {
        let immhb = isa::simd_immhb(word);
        let immh = immhb >> 3;
        if immh == 0 {
            return Err(Trap::undefined());
        }
        Ok((31 - immh.leading_zeros(), immhb))
    }

    /// Same-width shifts and fixed-point conversions. The scalar forms
    /// use one lane. The shift rows pin `immh<3>` to select D, while the
    /// conversions take H, S or D from the highest set bit of `immh`.
    fn simd_shift_imm(&mut self, word: u32, op: Op, scalar: bool) -> Result<(), Trap> {
        let (e, immhb) = Self::shift_width(word)?;
        let arr = if scalar {
            Arrangement { esize: e, lanes: 1 }
        } else {
            Arrangement::from_size(e, isa::q(word)).ok_or_else(Trap::undefined)?
        };
        let bits = arr.bits();
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let current = self.st.v.q(d);
        // Halfword lanes are a floating-point format only with `FEAT_FP16`,
        // and only the fixed-point conversions below ask.
        let lane_prec = match arr.prec() {
            None if e == 1 && self.cfg.features.fp16 => Some(fp::Prec::Half),
            prec => prec,
        };
        let env = lane_prec.map(|prec| (prec, fp::env(self.st.sys.fpcr, prec)));
        let mut flags = Flags::NONE;
        let mut saturated = false;
        let mut out = 0u128;
        for lane in 0..arr.lanes {
            let x = simd::elem(a, e, lane);
            let acc = simd::elem(current, e, lane);
            let value = match op {
                Op::ShlVec | Op::ShlScalar => simd::trunc(x << (immhb - bits), e),
                Op::SqshlImmVec | Op::UqshlImmVec | Op::SqshluImmVec => {
                    let (signed, to) = shift_left_rule(op).ok_or_else(Trap::undefined)?;
                    let (value, q) = simd::shift_by(e, x, (immhb - bits) as i32, signed, false, to);
                    saturated |= q;
                    value
                }
                Op::SrshrVec
                | Op::UrshrVec
                | Op::SrsraVec
                | Op::UrsraVec
                | Op::SrshrScalar
                | Op::UrshrScalar
                | Op::SrsraScalar
                | Op::UrsraScalar => {
                    // The rounding constant is added before the shift, so this
                    // is not `SSHR` with a `+1` afterwards: at a shift of the
                    // whole element width the constant is the only thing left.
                    let shift = 2 * bits - immhb;
                    let signed = matches!(
                        op,
                        Op::SrshrVec | Op::SrsraVec | Op::SrshrScalar | Op::SrsraScalar
                    );
                    let (shifted, _) =
                        simd::shift_by(e, x, -(shift as i32), signed, true, simd::SatTo::Wrap);
                    if matches!(
                        op,
                        Op::SrsraVec | Op::UrsraVec | Op::SrsraScalar | Op::UrsraScalar
                    ) {
                        simd::add(e, acc, shifted)
                    } else {
                        shifted
                    }
                }
                Op::SliVec | Op::SliScalar => {
                    let shift = immhb - bits;
                    let kept = simd::trunc(u64::MAX << shift, e);
                    simd::trunc((x << shift) | (acc & !kept), e)
                }
                Op::SshrVec
                | Op::SsraVec
                | Op::UshrVec
                | Op::UsraVec
                | Op::SriVec
                | Op::SshrScalar
                | Op::SsraScalar
                | Op::UshrScalar
                | Op::UsraScalar
                | Op::SriScalar => {
                    let shift = 2 * bits - immhb;
                    let signed = matches!(
                        op,
                        Op::SshrVec | Op::SsraVec | Op::SshrScalar | Op::SsraScalar
                    );
                    let shifted = shift_element(x, e, shift, signed);
                    match op {
                        Op::SsraVec | Op::UsraVec | Op::SsraScalar | Op::UsraScalar => {
                            simd::add(e, acc, shifted)
                        }
                        Op::SriVec | Op::SriScalar => {
                            // `SRI Vd.2D, Vn.2D, #64` is a real instruction,
                            // so the mask is computed by the same shift the
                            // value went through rather than by `>>`, which
                            // has no answer at the operand width.
                            let kept = shift_element(u64::MAX, e, shift, false);
                            simd::trunc(shifted | (acc & !kept), e)
                        }
                        _ => shifted,
                    }
                }
                _ => {
                    // The fixed-point conversions: `immh:immb` names the
                    // number of fraction bits. A byte is always reserved.
                    let Some((prec, env)) = env else {
                        return Err(Trap::undefined());
                    };
                    let fbits = 2 * bits - immhb;
                    let (value, f) = fixed_convert(prec, op, x, bits, fbits, env)?;
                    flags |= f;
                    value
                }
            };
            out = simd::set_elem(out, e, lane, value);
        }
        self.set_fp_flags(flags);
        self.set_qc(saturated);
        self.vset(d, arr, out);
        Ok(())
    }

    /// `SSHLL`/`USHLL`: a shift left into elements twice as wide, reading the
    /// half of the source `Q` selects.
    fn simd_shift_long(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        // `SHLL` reads the element width out of `size` and its shift amount
        // *is* that width — the architecture allocates no other amount for
        // it, because shifting a source element left by its own width is
        // exactly "put it in the top half of the wider one". Everything else
        // in this family reads `immh`:`immb`.
        let (src, shift) = if op == Op::ShllVec {
            let size = isa::simd_size(word);
            if size == 3 {
                return Err(Trap::undefined());
            }
            (size, 8u32 << size)
        } else {
            let (src, immhb) = Self::shift_width(word)?;
            if src == 3 {
                return Err(Trap::undefined());
            }
            (src, immhb - (8 << src))
        };
        let dst = src + 1;
        let bits = 8 << src;
        let lanes = 64 / bits;
        let whole = self.st.v.q(isa::rn(word));
        let source = if isa::q(word) { whole >> 64 } else { whole };
        let mut out = 0u128;
        for lane in 0..lanes {
            let x = simd::elem(source, src, lane);
            // `SSHLL` sign-extends before the shift; `USHLL` and `SHLL` do
            // not. For `SHLL` the distinction cannot show, because the shift
            // is the whole source width and every bit a sign extension would
            // have set is shifted straight back out.
            let widened = if op == Op::SshllVec {
                simd::trunc(simd::sext(x, src) as u64, dst)
            } else {
                x
            };
            out = simd::set_elem(out, dst, lane, simd::trunc(widened << shift, dst));
        }
        self.st.v.set_q(isa::rd(word), out);
        Ok(())
    }

    /// `SHRN`/`SHRN2` and the seven other shift-right-and-narrow spellings.
    ///
    /// `immh` naming a doubleword is reserved throughout: the destination
    /// would be a doubleword and the source a quadword, and there is no
    /// 128-bit element.
    fn simd_shift_narrow(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let (dst, immhb) = Self::shift_width(word)?;
        if dst == 3 {
            return Err(Trap::undefined());
        }
        let (signed, rounding, to) = narrow_rule(op).ok_or_else(Trap::undefined)?;
        let src = dst + 1;
        let bits = 8 << dst;
        let shift = 2 * bits - immhb;
        let lanes = 64 / bits;
        let a = self.st.v.q(isa::rn(word));
        let mut half = 0u128;
        let mut saturated = false;
        for lane in 0..lanes {
            let x = simd::elem(a, src, lane);
            let (value, q) = simd::shift_narrow(dst, x, shift, signed, rounding, to);
            saturated |= q;
            half = simd::set_elem(half, dst, lane, value);
        }
        self.set_qc(saturated);
        self.write_half(isa::rd(word), isa::q(word), half);
        Ok(())
    }

    /// DDI 0487 C7.2, SADDLP/UADDLP and SADALP/UADALP. Each pair
    /// contributes to one wider lane, including 2S → 1D at Q=0.
    fn simd_pair_long(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let src = isa::simd_size(word);
        let dst = src + 1;
        let arr = Arrangement::whole(dst, isa::q(word)).ok_or_else(Trap::undefined)?;
        let signed = matches!(op, Op::SaddlpVec | Op::SadalpVec);
        let d = isa::rd(word);
        let acc = if matches!(op, Op::SadalpVec | Op::UadalpVec) {
            self.st.v.q(d)
        } else {
            0
        };
        let a = self.st.v.q(isa::rn(word));
        let widen = |i| {
            let x = simd::elem(a, src, i);
            if signed { simd::sext(x, src) as u64 } else { x }
        };
        let mut out = 0;
        for lane in 0..arr.lanes {
            let sum = widen(2 * lane).wrapping_add(widen(2 * lane + 1));
            let value = simd::add(dst, simd::elem(acc, dst, lane), sum);
            out = simd::set_elem(out, dst, lane, value);
        }
        self.vset(d, arr, out);
        Ok(())
    }

    /// The widening three-register operations: `Vd` is twice the width of the
    /// narrow sources, and `Q` selects which half of them to read.
    fn simd_three_diff(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let src = isa::simd_size(word);
        if src > 2 {
            return Err(Trap::undefined());
        }
        let doubling = matches!(op, Op::SqdmullVec | Op::SqdmlalVec | Op::SqdmlslVec);
        // A doubled product of two bytes needs seventeen bits, so the byte
        // source has no doubling form: `size == 0b00` is reserved for these
        // three and allocated for every other row in the group.
        if doubling && src == 0 {
            return Err(Trap::undefined());
        }
        let dst = src + 1;
        let lanes = 64 / (8 << src);
        let offset = if isa::q(word) { lanes } else { 0 };
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));
        let current = self.st.v.q(d);
        let signed = matches!(
            op,
            Op::SaddlVec
                | Op::SaddwVec
                | Op::SsublVec
                | Op::SsubwVec
                | Op::SmullVec
                | Op::SmlalVec
                | Op::SmlslVec
        );
        let widen = |x: u64| {
            if signed {
                simd::trunc(simd::sext(x, src) as u64, dst)
            } else {
                x
            }
        };
        let mut out = 0u128;
        let mut saturated = false;
        for lane in 0..lanes {
            let raw_x = simd::elem(a, src, lane + offset);
            let raw_y = simd::elem(b, src, lane + offset);
            // The wide form reads `Vn` at the destination width and `Vm` at
            // the source width, which is the whole difference between
            // `UADDL` and `UADDW`.
            let x = if fmt == Fmt::VecThreeWide {
                simd::elem(a, dst, lane)
            } else {
                widen(raw_x)
            };
            let y = widen(raw_y);
            let value = match op {
                Op::SqdmullVec | Op::SqdmlalVec | Op::SqdmlslVec => {
                    // Two saturations, in this order: the doubled product is
                    // clamped first, and the accumulation into `Vd` is clamped
                    // again. Either one sets `QC`.
                    let (product, q) = simd::sqdmull(src, raw_x, raw_y);
                    saturated |= q;
                    if op == Op::SqdmullVec {
                        product
                    } else {
                        let acc = simd::value_of(simd::elem(current, dst, lane), dst, true);
                        let p = simd::value_of(product, dst, true);
                        let exact = if op == Op::SqdmlalVec {
                            acc + p
                        } else {
                            acc - p
                        };
                        let (value, q) = simd::SatTo::Signed.apply(exact, dst);
                        saturated |= q;
                        value
                    }
                }
                Op::SaddlVec | Op::UaddlVec | Op::SaddwVec | Op::UaddwVec => simd::add(dst, x, y),
                Op::SsublVec | Op::UsublVec | Op::SsubwVec | Op::UsubwVec => simd::sub(dst, x, y),
                Op::SabdlVec | Op::UabdlVec | Op::SabalVec | Op::UabalVec => {
                    // The magnitude always fits in the narrow width. Zero-extend
                    // it even when the input pair is signed.
                    let diff = if matches!(op, Op::SabdlVec | Op::SabalVec) {
                        simd::sabd(src, raw_x, raw_y)
                    } else {
                        simd::uabd(src, raw_x, raw_y)
                    };
                    if matches!(op, Op::SabalVec | Op::UabalVec) {
                        simd::add(dst, simd::elem(current, dst, lane), diff)
                    } else {
                        diff
                    }
                }
                Op::SmullVec | Op::UmullVec => simd::mul(dst, x, y),
                Op::SmlalVec | Op::UmlalVec => {
                    simd::add(dst, simd::elem(current, dst, lane), simd::mul(dst, x, y))
                }
                Op::SmlslVec | Op::UmlslVec => {
                    simd::sub(dst, simd::elem(current, dst, lane), simd::mul(dst, x, y))
                }
                _ => return Err(Trap::undefined()),
            };
            out = simd::set_elem(out, dst, lane, value);
        }
        self.set_qc(saturated);
        self.st.v.set_q(d, out);
        Ok(())
    }

    /// The halving narrows: two sources twice the destination's width, of
    /// which the top half of each sum or difference is kept.
    ///
    /// `size` names the **destination** here, which is the opposite of what it
    /// names three rows up in the same encoding group — so this reads it as
    /// `dst` and widens, where [`Exec::simd_three_diff`] reads it as `src` and
    /// narrows. `Q` selects the half of `Vd` that is written and leaves the
    /// other alone, exactly as it does for `XTN2`.
    fn simd_three_narrow(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let dst = isa::simd_size(word);
        // `size == 0b11` would make the sources 128-bit elements, which the
        // register file does not have; DDI 0487 leaves it unallocated.
        if dst > 2 {
            return Err(Trap::undefined());
        }
        let src = dst + 1;
        let lanes = 64 / (8 << dst);
        let a = self.st.v.q(isa::rn(word));
        let b = self.st.v.q(isa::rm(word));
        let rounding = matches!(op, Op::RaddhnVec | Op::RsubhnVec);
        let subtract = matches!(op, Op::SubhnVec | Op::RsubhnVec);
        let mut half = 0u128;
        for lane in 0..lanes {
            let x = simd::elem(a, src, lane);
            let y = simd::elem(b, src, lane);
            let value = simd::add_narrow(dst, x, y, rounding, subtract);
            half = simd::set_elem(half, dst, lane, value);
        }
        self.write_half(isa::rd(word), isa::q(word), half);
        Ok(())
    }

    /// An operation whose second source is one element of a register, chosen
    /// by an index the encoding spells across three separate bits.
    fn simd_by_elem(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let floating = matches!(
            op,
            Op::FmulElem | Op::FmlaElem | Op::FmlsElem | Op::FmulxElem
        );
        let l = u32::from(isa::bit(word, 21));
        let h = u32::from(isa::bit(word, 11));
        let (arr, index, m) = if floating {
            let arr = self.arr_sz(word)?;
            if isa::simd_sz(word) {
                // A doubleword element leaves only two of them to index, so
                // `L` has nothing to say and must be zero.
                if l != 0 {
                    return Err(Trap::undefined());
                }
                (arr, h, isa::rm(word))
            } else {
                (arr, (h << 1) | l, isa::rm(word))
            }
        } else {
            let (index, m) = int_elem_index(word)?;
            (self.arr_size(word)?, index, m)
        };
        let e = arr.esize;
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let current = self.st.v.q(d);
        let y = simd::elem(self.st.v.q(m), e, index);
        let mut flags = Flags::NONE;
        let mut saturated = false;
        let mut out = 0u128;
        for lane in 0..arr.lanes {
            let x = simd::elem(a, e, lane);
            let acc = simd::elem(current, e, lane);
            let value = match op {
                Op::MulElem => simd::mul(e, x, y),
                Op::MlaElem => simd::add(e, acc, simd::mul(e, x, y)),
                Op::MlsElem => simd::sub(e, acc, simd::mul(e, x, y)),
                Op::SqdmulhElem | Op::SqrdmulhElem => {
                    let (value, q) = simd::sqdmulh(e, x, y, op == Op::SqrdmulhElem);
                    saturated |= q;
                    value
                }
                _ => {
                    let prec = arr.prec().ok_or_else(Trap::undefined)?;
                    let env = fp::env(self.st.sys.fpcr, prec);
                    let (value, f) = match op {
                        Op::FmulElem => fp::mul(prec, x, y, env),
                        Op::FmulxElem => fp::mulx(prec, x, y, env),
                        Op::FmlaElem => fp::mul_add(prec, acc, x, y, env),
                        _ => fp::mul_add(prec, acc, fp::neg(prec, x), y, env),
                    };
                    flags |= f;
                    value
                }
            };
            out = simd::set_elem(out, e, lane, value);
        }
        self.set_fp_flags(flags);
        self.set_qc(saturated);
        self.vset(d, arr, out);
        Ok(())
    }

    /// The widening multiplies by element: [`Exec::simd_three_diff`]'s
    /// `SMULL` family with the second operand one lane of `Vm`, broadcast.
    ///
    /// DDI 0487 C7.2 (`SMLAL`/`UMLAL`/`SMLSL`/`UMLSL`/`SMULL`/`UMULL` and
    /// `SQDMLAL`/`SQDMLSL`/`SQDMULL`, by element): `size` is the source width,
    /// only `0b01` and `0b10` are allocated, and `Q` (the `2` suffix) selects
    /// the upper half of `Vn`. The destination is always a full 128 bits.
    fn simd_by_elem_long(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let src = isa::simd_size(word);
        let (index, m) = int_elem_index(word)?;
        let dst = src + 1;
        let lanes = 64 / (8 << src);
        let offset = if isa::q(word) { lanes } else { 0 };
        let d = isa::rd(word);
        let a = self.st.v.q(isa::rn(word));
        let raw_y = simd::elem(self.st.v.q(m), src, index);
        let current = self.st.v.q(d);
        let signed = matches!(op, Op::SmlalElem | Op::SmlslElem | Op::SmullElem);
        let widen = |x: u64| {
            if signed {
                simd::trunc(simd::sext(x, src) as u64, dst)
            } else {
                x
            }
        };
        let y = widen(raw_y);
        let mut out = 0u128;
        let mut saturated = false;
        for lane in 0..lanes {
            let raw_x = simd::elem(a, src, lane + offset);
            let x = widen(raw_x);
            let acc = simd::elem(current, dst, lane);
            let value = match op {
                Op::SmullElem | Op::UmullElem => simd::mul(dst, x, y),
                Op::SmlalElem | Op::UmlalElem => simd::add(dst, acc, simd::mul(dst, x, y)),
                Op::SmlslElem | Op::UmlslElem => simd::sub(dst, acc, simd::mul(dst, x, y)),
                Op::SqdmullElem | Op::SqdmlalElem | Op::SqdmlslElem => {
                    let (value, q) = sqdmlal_lane(op, src, raw_x, raw_y, acc);
                    saturated |= q;
                    value
                }
                _ => return Err(Trap::undefined()),
            };
            out = simd::set_elem(out, dst, lane, value);
        }
        self.set_qc(saturated);
        self.st.v.set_q(d, out);
        Ok(())
    }

    /// The scalar saturating multiplies by element: one lane of `Vn` against
    /// one lane of `Vm`, and a destination that zeroes the rest of its
    /// register.
    ///
    /// DDI 0487 C7.2, the scalar encodings of `SQDMULH`, `SQRDMULH`,
    /// `SQDMULL`, `SQDMLAL` and `SQDMLSL` (by element): `size` names the
    /// source width, and only `0b01` and `0b10` are allocated.
    fn simd_scalar_by_elem(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let e = isa::simd_size(word);
        let (index, m) = int_elem_index(word)?;
        let d = isa::rd(word);
        let x = self.st.v.read(isa::rn(word), 1u64 << e);
        let y = simd::elem(self.st.v.q(m), e, index);
        let (dst, (value, saturated)) = if fmt == Fmt::SimdScalarByElemLong {
            let acc = self.st.v.read(d, 1u64 << (e + 1));
            let op = match op {
                Op::SqdmullElemScalar => Op::SqdmullElem,
                Op::SqdmlalElemScalar => Op::SqdmlalElem,
                Op::SqdmlslElemScalar => Op::SqdmlslElem,
                _ => return Err(Trap::undefined()),
            };
            (e + 1, sqdmlal_lane(op, e, x, y, acc))
        } else {
            let rounding = match op {
                Op::SqdmulhElemScalar => false,
                Op::SqrdmulhElemScalar => true,
                _ => return Err(Trap::undefined()),
            };
            (e, simd::sqdmulh(e, x, y, rounding))
        };
        self.set_qc(saturated);
        self.st.v.write(d, 1u64 << dst, value);
        Ok(())
    }

    /// The scalar SIMD forms: one lane, and a destination that zeroes the
    /// rest of its register.
    fn simd_scalar(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let d = isa::rd(word);
        let n = isa::rn(word);
        if op == Op::DupElemScalar {
            let (esize, index) = Self::imm5_lane(word)?;
            let value = simd::elem(self.st.v.q(n), esize, index);
            self.st.v.write(d, 1u64 << esize, value);
            return Ok(());
        }
        // Every remaining scalar form is either a doubleword integer
        // operation — `size` is fixed at `0b11` in the table — or a
        // floating-point one whose precision is `sz`.
        let floating = matches!(
            op,
            Op::FcmeqScalar
                | Op::FcmgeScalar
                | Op::FcmgtScalar
                | Op::FacgeScalar
                | Op::FacgtScalar
                | Op::FabdScalar
                | Op::FmulxScalar
                | Op::FcmeqZeroScalar
                | Op::FcmgeZeroScalar
                | Op::FcmgtZeroScalar
                | Op::FcmleZeroScalar
                | Op::FcmltZeroScalar
                | Op::FaddpScalar
                | Op::FmaxpScalar
                | Op::FminpScalar
                | Op::FmaxnmpScalar
                | Op::FminnmpScalar
                | Op::FrecpsScalar
                | Op::FrsqrtsScalar
        );
        let (e, prec) = if floating {
            let e = 2 + u32::from(isa::simd_sz(word));
            (e, Some(prec_of(e)?))
        } else {
            (3, None)
        };
        let bytes = 1u64 << e;
        let env = prec.map(|p| fp::env(self.st.sys.fpcr, p));
        let (x, y) = match fmt {
            Fmt::SimdScalarPair => {
                let a = self.st.v.q(n);
                (simd::elem(a, e, 0), simd::elem(a, e, 1))
            }
            Fmt::SimdScalarCmpZero => (self.st.v.read(n, bytes), 0),
            _ => (
                self.st.v.read(n, bytes),
                self.st.v.read(isa::rm(word), bytes),
            ),
        };
        let mut flags = Flags::NONE;
        let value = match op {
            Op::AddScalar | Op::AddpScalar => simd::add(e, x, y),
            Op::SubScalar => simd::sub(e, x, y),
            Op::CmeqScalar | Op::CmeqZeroScalar => simd::cmeq(e, x, y),
            Op::CmgtScalar | Op::CmgtZeroScalar => simd::cmgt(e, x, y),
            Op::CmgeScalar | Op::CmgeZeroScalar => simd::cmge(e, x, y),
            Op::CmhiScalar => simd::cmhi(e, x, y),
            Op::CmhsScalar => simd::cmhs(e, x, y),
            Op::CmtstScalar => simd::cmtst(e, x, y),
            Op::CmltZeroScalar => simd::cmgt(e, y, x),
            Op::CmleZeroScalar => simd::cmge(e, y, x),
            Op::AbsScalar => simd::abs(e, x),
            Op::NegScalar => simd::neg(e, x),
            _ => {
                let (Some(prec), Some(env)) = (prec, env) else {
                    return Err(Trap::undefined());
                };
                let (value, f) = match op {
                    Op::FabdScalar => simd::fabd(prec, x, y, env),
                    Op::FmulxScalar => fp::mulx(prec, x, y, env),
                    Op::FaddpScalar => fp::add(prec, x, y, env),
                    Op::FmaxpScalar => fp::max_min(prec, x, y, false, env),
                    Op::FminpScalar => fp::max_min(prec, x, y, true, env),
                    Op::FmaxnmpScalar => fp::max_min_num(prec, x, y, false, env),
                    Op::FminnmpScalar => fp::max_min_num(prec, x, y, true, env),
                    Op::FrecpsScalar => fp::recip_step(prec, x, y, false, env),
                    Op::FrsqrtsScalar => fp::recip_step(prec, x, y, true, env),
                    _ => {
                        let (kind, swap) = match op {
                            Op::FcmeqScalar | Op::FcmeqZeroScalar => (FpCmp::Eq, false),
                            Op::FcmgeScalar | Op::FcmgeZeroScalar => (FpCmp::Ge, false),
                            Op::FcmgtScalar | Op::FcmgtZeroScalar => (FpCmp::Gt, false),
                            Op::FacgeScalar => (FpCmp::AbsGe, false),
                            Op::FacgtScalar => (FpCmp::AbsGt, false),
                            Op::FcmleZeroScalar => (FpCmp::Ge, true),
                            Op::FcmltZeroScalar => (FpCmp::Gt, true),
                            _ => return Err(Trap::undefined()),
                        };
                        let (a, b) = if swap { (y, x) } else { (x, y) };
                        let (held, f) = simd::fcompare(prec, a, b, kind, env);
                        (simd::mask_of(held, e), f)
                    }
                };
                flags |= f;
                value
            }
        };
        self.set_fp_flags(flags);
        self.st.v.write(d, bytes, value);
        Ok(())
    }

    /// The scalar two-register-misc **floating-point** conversions: the
    /// lanewise rule of [`Exec::simd_two_misc_fp`] applied to one lane.
    ///
    /// Deliberately not a branch inside that function. The vector form's
    /// width comes from an arrangement and this one's from `sz` alone, there
    /// is no lane loop, and the destination is written at the element width
    /// rather than as a whole register — three differences that would each
    /// have been an `if` in the hot path of the vector version.
    ///
    /// The conversions are the whole of what is here. `FABS`, `FNEG`,
    /// `FSQRT` and the `FRINT` family have scalar spellings in the *scalar
    /// floating-point* encoding, which this core already has, so a second row
    /// here would be a second encoding for one instruction.
    fn simd_scalar_cvt(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        if op == Op::FcvtxnScalar {
            // DDI 0487 C7.2 "FCVTXN": a double in, a single out, the rest of
            // the destination zero.
            let x = self.st.v.read(isa::rn(word), 8);
            let (value, flags) = fp::convert_round_odd(x, self.st.sys.fpcr);
            self.set_fp_flags(flags);
            self.st.v.write(isa::rd(word), 4, value);
            return Ok(());
        }
        let e = 2 + u32::from(isa::simd_sz(word));
        let prec = prec_of(e)?;
        let bits = 8 << e;
        let bytes = 1u64 << e;
        let x = self.st.v.read(isa::rn(word), bytes);
        let env = fp::env(self.st.sys.fpcr, prec);
        let to_int = |mode: Round, signed| fp::to_int(prec, x, bits, signed, env.round(mode));
        let (value, flags) = match op {
            Op::ScvtfScalar => fp::from_int(prec, x, bits, true, env),
            Op::UcvtfScalar => fp::from_int(prec, x, bits, false, env),
            Op::FcvtzsScalar => to_int(Round::TowardZero, true),
            Op::FcvtzuScalar => to_int(Round::TowardZero, false),
            Op::FcvtnsScalar => to_int(Round::TiesEven, true),
            Op::FcvtnuScalar => to_int(Round::TiesEven, false),
            Op::FcvtmsScalar => to_int(Round::TowardNegative, true),
            Op::FcvtmuScalar => to_int(Round::TowardNegative, false),
            Op::FcvtpsScalar => to_int(Round::TowardPositive, true),
            Op::FcvtpuScalar => to_int(Round::TowardPositive, false),
            Op::FcvtasScalar => to_int(Round::TiesAway, true),
            Op::FcvtauScalar => to_int(Round::TiesAway, false),
            Op::FrecpeScalar => fp::recip_estimate(prec, x, env),
            Op::FrsqrteScalar => fp::rsqrt_estimate(prec, x, env),
            Op::FrecpxScalar => fp::recpx(prec, x, env),
            _ => return Err(Trap::undefined()),
        };
        self.set_fp_flags(flags);
        self.st.v.write(isa::rd(word), bytes, value);
        Ok(())
    }

    /// The scalar saturating forms: one lane, a width the *encoding* names,
    /// and a destination that zeroes the rest of its register.
    ///
    /// Separate from [`Self::simd_scalar`] because those rows pin `size` at
    /// `0b11` — the architecture gives `ADD`, `CMGT` and the rest a doubleword
    /// scalar and nothing narrower — while every row here has four widths, and
    /// the byte is the interesting one: `SQADD B0, B1, B2` clamping at 127 is
    /// the whole reason the encoding exists.
    fn simd_scalar_sat(&mut self, word: u32, op: Op, fmt: Fmt) -> Result<(), Trap> {
        let d = isa::rd(word);
        let n = isa::rn(word);
        match fmt {
            Fmt::SimdScalarThreeSz | Fmt::SimdScalarTwoSz => {
                let e = isa::simd_size(word);
                let kind = sat_op(op).ok_or_else(Trap::undefined)?;
                if sat_width_reserved(kind, e) {
                    return Err(Trap::undefined());
                }
                let bytes = 1u64 << e;
                let x = self.st.v.read(n, bytes);
                let y = if fmt == Fmt::SimdScalarThreeSz {
                    self.st.v.read(isa::rm(word), bytes)
                } else {
                    0
                };
                let acc = self.st.v.read(d, bytes);
                let (value, saturated) = sat_eval(kind, e, x, y, acc);
                self.set_qc(saturated);
                self.st.v.write(d, bytes, value);
            }
            Fmt::SimdScalarNarrow | Fmt::SimdScalarShiftNarrow => {
                // The two differ only in where the destination width and the
                // shift come from: `size` and nothing for an extract-narrow,
                // `immh`:`immb` for a shift.
                let (dst, shift) = if fmt == Fmt::SimdScalarNarrow {
                    (isa::simd_size(word), 0)
                } else {
                    let (dst, immhb) = Self::shift_width(word)?;
                    (dst, (16u32 << dst) - immhb)
                };
                if dst > 2 {
                    return Err(Trap::undefined());
                }
                let (signed, rounding, to) = narrow_rule(op).ok_or_else(Trap::undefined)?;
                let x = self.st.v.read(n, 1u64 << (dst + 1));
                let (value, saturated) = simd::shift_narrow(dst, x, shift, signed, rounding, to);
                self.set_qc(saturated);
                self.st.v.write(d, 1u64 << dst, value);
            }
            Fmt::SimdScalarShift => {
                let (e, immhb) = Self::shift_width(word)?;
                let (signed, to) = shift_left_rule(op).ok_or_else(Trap::undefined)?;
                let bits = 8u32 << e;
                let x = self.st.v.read(n, 1u64 << e);
                let (value, saturated) =
                    simd::shift_by(e, x, (immhb - bits) as i32, signed, false, to);
                self.set_qc(saturated);
                self.st.v.write(d, 1u64 << e, value);
            }
            _ => {
                // `SQDMULL`, `SQDMLAL`, `SQDMLSL`: a doubled product one width
                // wider than its sources, with the same two saturations in the
                // same order as the vector form.
                let src = isa::simd_size(word);
                if src == 0 || src > 2 {
                    return Err(Trap::undefined());
                }
                let dst = src + 1;
                let x = self.st.v.read(n, 1u64 << src);
                let y = self.st.v.read(isa::rm(word), 1u64 << src);
                let (product, mut saturated) = simd::sqdmull(src, x, y);
                let value = if op == Op::SqdmullScalar {
                    product
                } else {
                    let acc = simd::value_of(self.st.v.read(d, 1u64 << dst), dst, true);
                    let p = simd::value_of(product, dst, true);
                    let exact = if op == Op::SqdmlalScalar {
                        acc + p
                    } else {
                        acc - p
                    };
                    let (value, q) = simd::SatTo::Signed.apply(exact, dst);
                    saturated |= q;
                    value
                };
                self.set_qc(saturated);
                self.st.v.write(d, 1u64 << dst, value);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Advanced SIMD structure loads and stores
    // -----------------------------------------------------------------

    /// `LD1`–`LD4` and their stores.
    fn simd_struct(&mut self, word: u32, fmt: Fmt) -> Result<(), Trap> {
        let single = matches!(fmt, Fmt::LdStStructSingle | Fmt::LdStStructSinglePost);
        let post = matches!(fmt, Fmt::LdStStructPost | Fmt::LdStStructSinglePost);
        let n = isa::rn(word);
        let base = self.read_reg(n, 64, true);
        let moved = if single {
            self.simd_struct_single(word, base)?
        } else {
            self.simd_struct_multiple(word, base)?
        };
        if post {
            // `Rm == 0b11111` is the immediate form, and the immediate is
            // *always* the number of bytes the instruction moved — there is
            // no encoding for any other value, which is why it is computed
            // rather than decoded.
            let m = isa::rm(word);
            let offset = if m == 31 {
                moved
            } else {
                self.read_reg(m, 64, false)
            };
            self.write_reg(n, 64, true, base.wrapping_add(offset));
        }
        Ok(())
    }

    /// The multiple-structures form, returning how many bytes it moved.
    fn simd_struct_multiple(&mut self, word: u32, base: u64) -> Result<u64, Trap> {
        let (repeats, selem) =
            isa::struct_shape(isa::field(word, 15, 12)).ok_or_else(Trap::undefined)?;
        let size = isa::field(word, 11, 10);
        let q = isa::q(word);
        // `V0.1D` is a legal *arrangement* here — one doubleword in a 64-bit
        // register — but only when the structure is one register wide;
        // interleaving single lanes has nothing to interleave.
        if size == 3 && !q && selem != 1 {
            return Err(Trap::undefined());
        }
        let ebytes = 1u64 << size;
        let elements = (if q { 16u64 } else { 8 }) / ebytes;
        let load = isa::bit(word, 22);
        let t = isa::rd(word);
        let mut addr = base;
        let cut: u64 = if q { 16 } else { 8 };
        // Each record is offered as its first element is about to move. A
        // store's bytes are what the elements will make of that stretch of
        // memory, gathered here before any of them is written: at most four
        // registers of sixteen bytes.
        let offering = self.offering();
        let mut image = [0u8; 64];
        if offering && !load {
            let mut at = 0usize;
            for r in 0..repeats {
                for e in 0..elements {
                    for s in 0..selem {
                        let reg = (t + r * selem + s) % 32;
                        let lane = u32::try_from(e).unwrap_or(0);
                        let value = simd::elem(self.st.v.q(reg), size, lane).to_le_bytes();
                        let end = (at + ebytes as usize).min(image.len());
                        image[at..end].copy_from_slice(&value[..end - at]);
                        at = end;
                    }
                }
            }
        }
        // An element at a time on the bus, and to an observer one record a
        // register's width of memory: one a register for `LD1`/`ST1`, and
        // for the interleaving forms as many records as registers, each
        // holding the bytes as memory has them.
        self.grouped(cut as u8, |exec| {
            for r in 0..repeats {
                for e in 0..elements {
                    for s in 0..selem {
                        let moved = addr.wrapping_sub(base);
                        if offering && moved.is_multiple_of(cut) {
                            if load {
                                exec.offer_load(addr, cut, ebytes)?;
                            } else {
                                let from = (moved as usize).min(image.len() - cut as usize);
                                exec.offer_bytes(addr, ebytes, &image[from..from + cut as usize])?;
                            }
                        }
                        let reg = (t + r * selem + s) % 32;
                        let lane = u32::try_from(e).unwrap_or(0);
                        if load {
                            let value = exec.load(addr, ebytes)?;
                            let current = exec.st.v.q(reg);
                            exec.st
                                .v
                                .set_q(reg, simd::set_elem(current, size, lane, value));
                        } else {
                            let value = simd::elem(exec.st.v.q(reg), size, lane);
                            exec.store(addr, ebytes, value)?;
                        }
                        addr = addr.wrapping_add(ebytes);
                    }
                }
            }
            Ok(())
        })?;
        // A 64-bit load leaves the top half of each destination zero, and
        // that has to happen *after* the lanes are written rather than
        // before: the same register may be written twice by one instruction.
        if load && !q {
            for r in 0..repeats {
                for s in 0..selem {
                    let reg = (t + r * selem + s) % 32;
                    let low = self.st.v.q(reg) & u128::from(u64::MAX);
                    self.st.v.set_q(reg, low);
                }
            }
        }
        Ok(addr.wrapping_sub(base))
    }

    /// The single-element form, and the replicating loads.
    fn simd_struct_single(&mut self, word: u32, base: u64) -> Result<u64, Trap> {
        let t = isa::rd(word);
        let selem = isa::struct_single_selem(word);
        let mut addr = base;

        // `opcode<2:1> == 0b11` is the replicating load: one element per
        // register, spread across every lane of it.
        if isa::field(word, 15, 14) == 0b11 {
            let size = isa::field(word, 11, 10);
            // `1D` is a legal arrangement for a *load*, unlike for every
            // lanewise operation, so this is not `from_size`.
            let arr = Arrangement::whole(size, isa::q(word)).ok_or_else(Trap::undefined)?;
            let ebytes = 1u64 << size;
            for s in 0..selem {
                let value = self.load(addr, ebytes)?;
                let mut out = 0u128;
                for lane in 0..arr.lanes {
                    out = simd::set_elem(out, size, lane, value);
                }
                self.vset((t + s) % 32, arr, out);
                addr = addr.wrapping_add(ebytes);
            }
            return Ok(addr.wrapping_sub(base));
        }

        let (esize, index) = isa::struct_single_shape(word).ok_or_else(Trap::undefined)?;
        let ebytes = 1u64 << esize;
        let load = isa::bit(word, 22);
        for s in 0..selem {
            let reg = (t + s) % 32;
            if load {
                let value = self.load(addr, ebytes)?;
                let current = self.st.v.q(reg);
                self.st
                    .v
                    .set_q(reg, simd::set_elem(current, esize, index, value));
            } else {
                let value = simd::elem(self.st.v.q(reg), esize, index);
                self.store(addr, ebytes, value)?;
            }
            addr = addr.wrapping_add(ebytes);
        }
        Ok(addr.wrapping_sub(base))
    }
}

/// The three permute pairs, which read their sources as a shape rather than
/// lanewise.
///
/// `None` means the operation is not a permute, which is how
/// `simd_three_same` tells the two families apart without a second table.
fn simd_permute(op: Op, arr: Arrangement, a: u128, b: u128) -> Option<u128> {
    let e = arr.esize;
    let lanes = arr.lanes;
    let half = lanes / 2;
    let mut out = 0u128;
    match op {
        Op::Zip1Vec | Op::Zip2Vec => {
            let base = if op == Op::Zip2Vec { half } else { 0 };
            for i in 0..half {
                out = simd::set_elem(out, e, 2 * i, simd::elem(a, e, i + base));
                out = simd::set_elem(out, e, 2 * i + 1, simd::elem(b, e, i + base));
            }
        }
        Op::Uzp1Vec | Op::Uzp2Vec => {
            let start = u32::from(op == Op::Uzp2Vec);
            for i in 0..lanes {
                let index = 2 * i + start;
                let value = if index < lanes {
                    simd::elem(a, e, index)
                } else {
                    simd::elem(b, e, index - lanes)
                };
                out = simd::set_elem(out, e, i, value);
            }
        }
        Op::Trn1Vec | Op::Trn2Vec => {
            let offset = u32::from(op == Op::Trn2Vec);
            for i in 0..half {
                out = simd::set_elem(out, e, 2 * i, simd::elem(a, e, 2 * i + offset));
                out = simd::set_elem(out, e, 2 * i + 1, simd::elem(b, e, 2 * i + offset));
            }
        }
        _ => return None,
    }
    Some(out)
}

/// The floating-point format an element width names.
///
/// A byte is not one, and a halfword is one here only as a conversion target:
/// the callers that reach half precision are exactly the two conversions,
/// which Armv8.0-A has without `FEAT_FP16`. Half-precision vector arithmetic
/// has encodings of its own, executed by `exec::fp16`.
fn prec_of(esize: u32) -> Result<fp::Prec, Trap> {
    match esize {
        1 => Ok(fp::Prec::Half),
        2 => Ok(fp::Prec::Single),
        3 => Ok(fp::Prec::Double),
        _ => Err(Trap::undefined()),
    }
}

/// The saturating and rounding lane operations, named independently of the
/// encoding that produced one.
///
/// `SQADD V0.16B, V1.16B, V2.16B` and `SQADD B0, B1, B2` are the same
/// arithmetic over a different number of lanes, and the table gives them
/// different [`Op`]s because a row describes an *encoding*. Collapsing the two
/// here is what keeps one rule from being written twice — the same reason
/// `isa.rs` refuses to state the instruction set once for decode and again for
/// disassembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SatOp {
    /// `SQADD`, `UQADD`, `SQSUB`, `UQSUB`.
    AddSub {
        /// Read both operands and bound the result unsigned.
        unsigned: bool,
        /// Subtract rather than add.
        subtract: bool,
    },
    /// `SUQADD`, `USQADD`: the destination is the accumulator, and the two
    /// operands are read with *different* signednesses.
    Accumulate {
        /// `USQADD`: an unsigned accumulator taking a signed value.
        unsigned: bool,
    },
    /// `SQABS`, `SQNEG`.
    AbsNeg {
        /// `SQNEG` rather than `SQABS`.
        negate: bool,
    },
    /// The eight shift-by-a-register forms, from `SSHL` to `UQRSHL`.
    Shift {
        /// Read the value unsigned.
        unsigned: bool,
        /// Add the rounding constant before shifting right.
        rounding: bool,
        /// How a left shift's result is bounded.
        to: simd::SatTo,
    },
    /// The six halving adds and subtracts, which cannot saturate.
    Halve {
        /// Read both operands unsigned.
        unsigned: bool,
        /// `SRHADD`/`URHADD`.
        rounding: bool,
        /// `SHSUB`/`UHSUB`.
        subtract: bool,
    },
    /// `SQDMULH`, `SQRDMULH`.
    MulHigh {
        /// `SQRDMULH`.
        rounding: bool,
    },
}

/// Which lane rule a three-same or two-misc row names, vector or scalar.
fn sat_op(op: Op) -> Option<SatOp> {
    use simd::SatTo::{Signed, Unsigned};
    Some(match op {
        Op::SqaddVec | Op::SqaddScalar => SatOp::AddSub {
            unsigned: false,
            subtract: false,
        },
        Op::UqaddVec | Op::UqaddScalar => SatOp::AddSub {
            unsigned: true,
            subtract: false,
        },
        Op::SqsubVec | Op::SqsubScalar => SatOp::AddSub {
            unsigned: false,
            subtract: true,
        },
        Op::UqsubVec | Op::UqsubScalar => SatOp::AddSub {
            unsigned: true,
            subtract: true,
        },
        Op::SuqaddVec | Op::SuqaddScalar => SatOp::Accumulate { unsigned: false },
        Op::UsqaddVec | Op::UsqaddScalar => SatOp::Accumulate { unsigned: true },
        Op::SqabsVec | Op::SqabsScalar => SatOp::AbsNeg { negate: false },
        Op::SqnegVec | Op::SqnegScalar => SatOp::AbsNeg { negate: true },
        Op::SqshlVec | Op::SqshlScalar => SatOp::Shift {
            unsigned: false,
            rounding: false,
            to: Signed,
        },
        Op::UqshlVec | Op::UqshlScalar => SatOp::Shift {
            unsigned: true,
            rounding: false,
            to: Unsigned,
        },
        Op::SqrshlVec | Op::SqrshlScalar => SatOp::Shift {
            unsigned: false,
            rounding: true,
            to: Signed,
        },
        Op::UqrshlVec | Op::UqrshlScalar => SatOp::Shift {
            unsigned: true,
            rounding: true,
            to: Unsigned,
        },
        Op::SrshlVec | Op::SrshlScalar => SatOp::Shift {
            unsigned: false,
            rounding: true,
            to: simd::SatTo::Wrap,
        },
        Op::UrshlVec | Op::UrshlScalar => SatOp::Shift {
            unsigned: true,
            rounding: true,
            to: simd::SatTo::Wrap,
        },
        Op::SshlScalar => SatOp::Shift {
            unsigned: false,
            rounding: false,
            to: simd::SatTo::Wrap,
        },
        Op::UshlScalar => SatOp::Shift {
            unsigned: true,
            rounding: false,
            to: simd::SatTo::Wrap,
        },
        Op::ShaddVec => SatOp::Halve {
            unsigned: false,
            rounding: false,
            subtract: false,
        },
        Op::UhaddVec => SatOp::Halve {
            unsigned: true,
            rounding: false,
            subtract: false,
        },
        Op::SrhaddVec => SatOp::Halve {
            unsigned: false,
            rounding: true,
            subtract: false,
        },
        Op::UrhaddVec => SatOp::Halve {
            unsigned: true,
            rounding: true,
            subtract: false,
        },
        Op::ShsubVec => SatOp::Halve {
            unsigned: false,
            rounding: false,
            subtract: true,
        },
        Op::UhsubVec => SatOp::Halve {
            unsigned: true,
            rounding: false,
            subtract: true,
        },
        Op::SqdmulhVec | Op::SqdmulhScalar => SatOp::MulHigh { rounding: false },
        Op::SqrdmulhVec | Op::SqrdmulhScalar => SatOp::MulHigh { rounding: true },
        _ => return None,
    })
}

/// One lane, given the source elements and the destination's current one.
///
/// `x` is `Vn`'s element, `y` is `Vm`'s (zero where the operation has one
/// source) and `acc` is `Vd`'s — which only the accumulating forms read, and
/// which is where `SUQADD` gets the operand a naive reading puts in `x`.
fn sat_eval(kind: SatOp, esize: u32, x: u64, y: u64, acc: u64) -> (u64, bool) {
    match kind {
        SatOp::AddSub { unsigned, subtract } => match (unsigned, subtract) {
            (false, false) => simd::sqadd(esize, x, y),
            (true, false) => simd::uqadd(esize, x, y),
            (false, true) => simd::sqsub(esize, x, y),
            (true, true) => simd::uqsub(esize, x, y),
        },
        SatOp::Accumulate { unsigned } => {
            if unsigned {
                simd::usqadd(esize, acc, x)
            } else {
                simd::suqadd(esize, acc, x)
            }
        }
        SatOp::AbsNeg { negate } => {
            if negate {
                simd::sqneg(esize, x)
            } else {
                simd::sqabs(esize, x)
            }
        }
        SatOp::Shift {
            unsigned,
            rounding,
            to,
        } => simd::shift_reg(esize, x, y, !unsigned, rounding, to),
        SatOp::Halve {
            unsigned,
            rounding,
            subtract,
        } => (
            simd::halve(esize, x, y, !unsigned, rounding, subtract),
            false,
        ),
        SatOp::MulHigh { rounding } => simd::sqdmulh(esize, x, y, rounding),
    }
}

/// Which element widths an operation does not have.
///
/// Two rules, not a list of thirty rows. The halving adds have no doubleword
/// form for the same reason `SMAX` does not — A64 never gave them one — and
/// the doubling multiply-highs exist only at the two widths whose doubled
/// product still fits a lane pair, so a byte and a doubleword are both
/// reserved.
fn sat_width_reserved(kind: SatOp, esize: u32) -> bool {
    match kind {
        SatOp::Halve { .. } => esize == 3,
        SatOp::MulHigh { .. } => esize == 0 || esize == 3,
        _ => false,
    }
}

/// The lane index and `Vm` of an **integer** by-element encoding.
///
/// DDI 0487 C4.1 ("Advanced SIMD vector x indexed element"): a halfword
/// element has eight lanes, so the index is `H:L:M` and `Vm` loses its top
/// bit to `M` — which is why `MUL Vd.8H, Vn.8H, V16.H[0]` does not exist; a
/// word element has four, indexed by `H:L`, with `M:Rm` naming `Vm`. A byte
/// or a doubleword element has no integer by-element form at all, so `size`
/// `0b00` and `0b11` are unallocated.
fn int_elem_index(word: u32) -> Result<(u32, u32), Trap> {
    let l = u32::from(isa::bit(word, 21));
    let m_bit = u32::from(isa::bit(word, 20));
    let h = u32::from(isa::bit(word, 11));
    match isa::simd_size(word) {
        0b01 => Ok(((h << 2) | (l << 1) | m_bit, isa::field(word, 19, 16))),
        0b10 => Ok(((h << 1) | l, isa::rm(word))),
        _ => Err(Trap::undefined()),
    }
}

/// One lane of `SQDMULL`, `SQDMLAL` or `SQDMLSL` by element (the scalar forms
/// map onto these three ops): `x` and `y` are `src`-wide raw elements, `acc`
/// is the `src + 1`-wide destination lane.
///
/// Two saturations, in the order of DDI 0487's pseudocode: the doubled
/// product is clamped to the wide element first (`SignedSatQ(2 * e1 * e2,
/// 2 * esize)`), and the accumulation is clamped again. Either sets `QC`.
fn sqdmlal_lane(op: Op, src: u32, x: u64, y: u64, acc: u64) -> (u64, bool) {
    let dst = src + 1;
    let (product, q) = simd::sqdmull(src, x, y);
    if op == Op::SqdmullElem {
        return (product, q);
    }
    let acc = simd::value_of(acc, dst, true);
    let p = simd::value_of(product, dst, true);
    // Exact in `i128`: two 64-bit values cannot overflow it.
    let exact = if op == Op::SqdmlalElem {
        acc + p
    } else {
        acc - p
    };
    let (value, q2) = simd::SatTo::Signed.apply(exact, dst);
    (value, q | q2)
}

/// How a narrowing operation reads its source, whether it rounds, and how its
/// result is bounded.
///
/// One table for three encoding groups — the extract-narrows, the narrowing
/// shifts and their scalar twins — because the only thing that varies across
/// all of them is this triple. `SQSHRUN` is why the source's signedness and
/// the destination's bound are separate: it reads signed and writes unsigned,
/// which a single `unsigned` flag cannot say.
fn narrow_rule(op: Op) -> Option<(bool, bool, simd::SatTo)> {
    use simd::SatTo::{Signed, Unsigned, Wrap};
    Some(match op {
        Op::XtnVec | Op::ShrnVec => (false, false, Wrap),
        Op::RshrnVec => (false, true, Wrap),
        Op::SqxtnVec | Op::SqxtnScalar | Op::SqshrnVec | Op::SqshrnScalar => (true, false, Signed),
        Op::SqrshrnVec | Op::SqrshrnScalar => (true, true, Signed),
        Op::UqxtnVec | Op::UqxtnScalar | Op::UqshrnVec | Op::UqshrnScalar => {
            (false, false, Unsigned)
        }
        Op::UqrshrnVec | Op::UqrshrnScalar => (false, true, Unsigned),
        Op::SqxtunVec | Op::SqxtunScalar | Op::SqshrunVec | Op::SqshrunScalar => {
            (true, false, Unsigned)
        }
        Op::SqrshrunVec | Op::SqrshrunScalar => (true, true, Unsigned),
        _ => return None,
    })
}

/// How a saturating shift *left* by an immediate reads its source and bounds
/// its result.
///
/// `SQSHLU` is the reason this is a pair rather than one flag, and it is the
/// same asymmetry as `SQSHRUN`'s: a signed source, an unsigned destination.
fn shift_left_rule(op: Op) -> Option<(bool, simd::SatTo)> {
    Some(match op {
        Op::SqshlImmVec | Op::SqshlImmScalar => (true, simd::SatTo::Signed),
        Op::UqshlImmVec | Op::UqshlImmScalar => (false, simd::SatTo::Unsigned),
        Op::SqshluImmVec | Op::SqshluImmScalar => (true, simd::SatTo::Unsigned),
        _ => return None,
    })
}

/// A right shift of one element by an amount that may equal its width.
///
/// The architecture allows `USHR Vd.16B, Vn.16B, #8` — a shift by the whole
/// element — and Rust's shift operators do not, so the saturating case is
/// written out rather than left to overflow-checking to catch in debug and
/// wrap in release (CLAUDE.md, "Arithmetic").
fn shift_element(value: u64, esize: u32, shift: u32, signed: bool) -> u64 {
    let bits = 8u32 << esize;
    if signed {
        let clamped = if shift >= bits { bits - 1 } else { shift };
        simd::trunc((simd::sext(value, esize) >> clamped) as u64, esize)
    } else if shift >= bits {
        0
    } else {
        simd::trunc(value, esize) >> shift
    }
}

/// The lanewise fixed-point conversions, which are the scalar ones with the
/// scale coming from `immh`:`immb` instead of a `scale` field.
fn fixed_convert(
    prec: fp::Prec,
    op: Op,
    value: u64,
    bits: u32,
    fbits: u32,
    env: Env,
) -> Result<(u64, Flags), Trap> {
    match op {
        Op::ScvtfFixScalar | Op::ScvtfFixVec | Op::UcvtfFixScalar | Op::UcvtfFixVec => {
            let signed = matches!(op, Op::ScvtfFixScalar | Op::ScvtfFixVec);
            Ok(fp::from_fixed(prec, value, bits, fbits, signed, env))
        }
        Op::FcvtzsFixScalar | Op::FcvtzsFixVec | Op::FcvtzuFixScalar | Op::FcvtzuFixVec => {
            let signed = matches!(op, Op::FcvtzsFixScalar | Op::FcvtzsFixVec);
            let env = env.round(Round::TowardZero);
            Ok(fp::to_fixed(prec, value, bits, fbits, signed, env))
        }
        _ => Err(Trap::undefined()),
    }
}

mod ext;
mod fp16;
mod fp_elem;
mod observe;

pub(super) use observe::Observing;

#[cfg(test)]
mod tests;
