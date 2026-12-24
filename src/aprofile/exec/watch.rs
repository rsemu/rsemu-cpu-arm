//! Showing an observer the guest's own memory accesses (`core::exec::observe`)
//! on the AArch32 A profile, in ARM and Thumb state alike.
//!
//! The contract is `rsemu_core::exec::observe`'s; this file is how the
//! A-profile interpreter keeps it, and `docs/cpu/arm.md` ("Observing memory
//! accesses on the 32-bit cores") says what a consumer sees.
//!
//! # Where the report is made
//!
//! Every data access comes through [`Exec::load`] or [`Exec::store`] — the
//! two places the interpreter reaches the address space for an operand —
//! and neither an instruction fetch nor a translation-table walk does. Each
//! tests one field, `Exec::observe`, a `None` on a core nobody attached
//! anything to, once the access has succeeded, and with a watch attached
//! hands it to [`Exec::observed`]. The one store that does not come that
//! way, a store-exclusive committed by a compare-exchange on RAM
//! (`Exec::commit_exclusive`), reports for itself.
//!
//! # One record for one operand
//!
//! The bus carries four bytes and an unaligned access is issued a byte at
//! a time, so an operand the interpreter moves in several transfers wraps
//! them in a group ([`Exec::observe_open`], [`Exec::observe_close`]): an
//! unaligned word or halfword is one record of its own width, a
//! double-precision register one of eight bytes, and `VLD1`–`VLD4` and
//! `VST1`–`VST4` on whole registers a record for each register's width of
//! memory. Everything else is a record a register: `LDM`/`STM`,
//! `PUSH`/`POP`, `LDRD`/`STRD`, `LDREXD`/`STREXD`, `SRS`/`RFE`, and the
//! load and the store of a `SWP`.
//!
//! * `MemAccess::address` is the virtual address of the access as it was
//!   issued. On a part without unaligned support (ARMv5, or ARMv6 with
//!   `SCTLR.U` clear) a word or halfword access is issued at the address
//!   rounded down, and that is the address and the bytes reported.
//! * `MemAccess::physical` is what the stage-1 walk made of it, or the same
//!   address with the MMU off.
//! * The bytes are memory's, whatever `CPSR.E` and the part's own byte
//!   order make of the register's value.
//! * A store that faults is not reported. One issued a byte at a time
//!   reports the bytes written before the fault; a load that faults reports
//!   nothing.
//!
//! # Stopping
//!
//! The first access of an instruction whose observer answers
//! [`Verdict::Stop`](rsemu_core::exec::observe::Verdict::Stop) puts an
//! [`ExitReason::WATCH`] exit where a step leaves the exit it raises
//! (`Exec::exit`), there and then: the instruction runs to its end, its
//! other accesses are reported, and the loop that collects exits finds this
//! one when it is over. Nothing is tested between instructions for it. An
//! exit the instruction raises afterwards — a fault or a system call the
//! mask names — replaces it, and an instruction that aborts into the guest
//! drops it (`Exec::take_abort`), as on A64: the instruction did not
//! complete.
//!
//! # Stopping before
//!
//! A watch with a before-set has each access it covers offered to the
//! observer first ([`Exec::observe_before`]): in [`Exec::load`] and
//! [`Exec::store`], after the alignment check and the translation, before
//! a cycle is charged for it or the bus is asked anything. An access one
//! of those checks aborts is not offered; it takes its abort as it always
//! did. An external abort is the bus's answer to the access itself, so an
//! access that is going to take one is offered first.
//!
//! **One offer for one record.** An operand the interpreter moves in
//! pieces is **rehearsed** ([`Exec::observe_group`]): the group's
//! transfers are run once with nothing made, which gives the records the
//! group will be reported as — a store's bytes included — and says whether
//! any piece would abort. The core is put back exactly as it stood, and
//! the records are offered, all of them before the first byte moves. So an
//! unaligned word, an extension register, every register of a
//! `VLDM`/`VSTM` list and every record of a `VLD`/`VST` is refused with
//! nothing of the instruction done. A store-exclusive is offered
//! (`Exec::offer_exclusive`) when this core's monitors say it is going to
//! store, before either is asked anything it cannot be asked twice.
//!
//! **Unwinding.** A refusal comes back up the instruction as an `Err`, the
//! way an abort does, and [`Exec::take_abort`] asks the watch before it
//! looks at what came up. [`Exec::step_observed`], which is the step a
//! core with anything attached makes, then puts the whole of the core's
//! state back as it found it — the registers of every mode, the `CPSR` and
//! its `IT` state, the extension registers, the exclusive monitor, the
//! cycle count — and takes back the TLB entries the instruction's walks
//! made (`Derived::walked`), so that the instruction let through later walks
//! again and is charged as a core nobody watched would be. The step
//! charges nothing and leaves
//! [`ExitReason::WATCH_BEFORE`](rsemu_core::exec::ExitReason::WATCH_BEFORE).
//! What stands is what reached the bus: the words an `STM`, a `PUSH` or an
//! `STRD` stored before the refused one, and whatever a device made of a
//! load. Nothing here is unrefusable: an exception entry on this profile
//! pushes no frame.
//!
//! **The pass** suspends the offers for one step, and is spent by it
//! unless nothing retired and nothing was delivered: the instruction left
//! the core on a `FAULT` or a `BREAKPOINT` exit, or the core sat halted.

use rsemu_core::exec::ExitReason;
use rsemu_core::exec::observe::{MemAccessKind, PendingAccess};
use rsemu_core::value::{Endian, Width};

use super::super::cp::{AccessKind, Fault};
use super::{Abort, Ex, Exec};
use crate::observe32::{Observing, Offered};

/// What a refused access hands up the instruction in an abort's place. It
/// is never taken as one: [`Exec::take_abort`] asks the watch first.
const REFUSED: Abort = Abort {
    kind: AccessKind::Read,
    va: 0,
    fault: Fault::EXTERNAL,
};

impl<'a> Exec<'a> {
    /// Lend this borrow the access watch a consumer attached, if there is
    /// one.
    #[inline(always)]
    pub(in super::super) fn with_watch(mut self, observe: Option<&'a mut Observing>) -> Exec<'a> {
        self.observe = observe;
        self
    }
}

impl Exec<'_> {
    /// Whether a watch is attached: the translated engine's cue to decline
    /// (`core::exec::observe`, "What an engine has to do").
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn observing(&self) -> bool {
        self.observe.is_some()
    }

    /// A data access of `width` at `va`, which translation put at `pa`, has
    /// happened and moved `value` as the instruction sees it: report it, or
    /// gather it into the open group.
    #[cold]
    #[inline(never)]
    pub(super) fn observed(
        &mut self,
        kind: MemAccessKind,
        va: u32,
        pa: u32,
        width: Width,
        value: u32,
    ) {
        // A register's value is memory's bytes read in the order the part
        // and `CPSR.E` together give data (`Exec::composed_order`).
        let big = (self.cfg.endian == Endian::Big) != self.data_big_endian();
        let pc = u64::from(self.insn_addr);
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        let bytes = (width.bytes() as usize).clamp(1, 4);
        let le = value.to_le_bytes();
        let be = value.to_be_bytes();
        let held = if big { &be[4 - bytes..] } else { &le[..bytes] };
        if observe.transfer(kind, pc, va, Some(u64::from(pa)), held) {
            self.observe_stop();
        }
    }

    /// A data access of `width` at `va`, which translation put at `pa`, is
    /// about to be made — a store of `value` as the instruction holds it,
    /// or a load: offer it to the observer if the before-set covers it.
    /// `Err` is a refusal, to be handed up the instruction as an abort's
    /// would be; `Ok(true)` is a rehearsal's piece, which is not to be
    /// made at all ([`Exec::observe_group`]).
    ///
    /// Also `Err`, without asking anybody, once an access of this
    /// instruction has been refused: nothing more of it reaches the bus.
    /// Inside a group nothing is offered here; its records were, before
    /// the group began.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_before(
        &mut self,
        kind: MemAccessKind,
        va: u32,
        pa: u32,
        width: Width,
        value: u32,
    ) -> Ex<bool> {
        let big = (self.cfg.endian == Endian::Big) != self.data_big_endian();
        let pc = u64::from(self.insn_addr);
        let Some(observe) = self.observe.as_deref_mut() else {
            return Ok(false);
        };
        if observe.refused() {
            return Err(REFUSED);
        }
        let bytes = (width.bytes() as usize).clamp(1, 4);
        let le = value.to_le_bytes();
        let be = value.to_be_bytes();
        let held = if big { &be[4 - bytes..] } else { &le[..bytes] };
        if observe.rehearsing() {
            let _ = observe.transfer(kind, pc, va, Some(u64::from(pa)), held);
            return Ok(true);
        }
        if observe.grouped() || !observe.wants_before(kind, va, bytes as u32) {
            return Ok(false);
        }
        let at = u64::from(va);
        let pending = match kind {
            MemAccessKind::Store => PendingAccess::store(pc, at, held),
            _ => PendingAccess::load(pc, at, bytes as u8),
        };
        match observe.offer(pending.with_physical(u64::from(pa))) {
            Offered::Refused => Err(REFUSED),
            Offered::Make | Offered::StopAfter => Ok(false),
        }
    }

    /// Run `body`, whose transfers make records of up to `cut` bytes
    /// ([`Exec::observe_open`]), with a watch attached.
    ///
    /// When an access could be refused the group is first **rehearsed**:
    /// `body` runs with every transfer handed to the watch's bookkeeping
    /// and none made, which gives the records — a store's bytes included —
    /// and says whether any piece would fault. The core is then put back
    /// exactly as it stood, and the records are offered, all of them before
    /// the first byte moves. A group that would fault is offered nothing
    /// and runs into its fault as it always did.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_group<T>(
        &mut self,
        cut: u8,
        mut body: impl FnMut(&mut Self) -> Ex<T>,
    ) -> Ex<T> {
        let pc = u64::from(self.insn_addr);
        let rehearse = self
            .observe
            .as_deref()
            .is_some_and(|o| o.refusing() && !o.grouped() && !o.refused());
        if rehearse {
            let state = *self.state;
            let kept = (self.used, self.branched, self.it_done, self.exit);
            let walked = self.derived.walked.len();
            if let Some(observe) = self.observe.as_deref_mut() {
                observe.rehearse(cut);
            }
            let dry = body(self);
            *self.state = state;
            (self.used, self.branched, self.it_done, self.exit) = kept;
            self.unwalk(walked);
            let offered = self
                .observe
                .as_deref_mut()
                .map_or(Offered::Make, |o| o.rehearsed(pc, dry.is_ok()));
            if offered == Offered::Refused {
                return Err(REFUSED);
            }
        }
        self.observe_open(cut);
        let done = body(self);
        self.observe_close(done.is_ok());
        done
    }

    /// Whether a group is being rehearsed ([`Exec::observe_group`]).
    #[cold]
    #[inline(never)]
    pub(super) fn observe_rehearsing(&self) -> bool {
        self.observe.as_deref().is_some_and(Observing::rehearsing)
    }

    /// Whether an access of the instruction under way has been refused.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_refused(&self) -> bool {
        self.observe.as_deref().is_some_and(Observing::refused)
    }

    /// Take back the translations walked since the journal was `keep`
    /// entries long, latest first: the TLB is what it was, so the walks are
    /// made — and charged — again by whoever needs them next.
    fn unwalk(&mut self, keep: usize) {
        while self.derived.walked.len() > keep {
            if let Some(replaced) = self.derived.walked.pop() {
                self.tlb.put_back(replaced);
            }
        }
    }

    /// [`Exec::step`] with a watch attached or a pass armed.
    ///
    /// An instruction that is refused an access is abandoned as one that
    /// took a Data Abort is, and then further: the whole of the core's
    /// state is put back as the step found it — registers of every mode,
    /// the `CPSR`, the floating-point registers, the exclusive monitor and
    /// the cycle count — and so are the translations it walked, so that
    /// running it again costs what running it the first time would have.
    /// The step charges nothing and leaves
    /// [`ExitReason::WATCH_BEFORE`]. A wake from `WFI` the same step made
    /// stands.
    ///
    /// The pass is spent by the step unless nothing retired and nothing
    /// was delivered: the instruction left the core on a fault or a
    /// breakpoint, or the core sat halted.
    #[cold]
    #[inline(never)]
    pub(in super::super) fn step_observed(&mut self, irq: bool, fiq: bool) -> u64 {
        let Some(observe) = self.observe.as_deref() else {
            return self.step(irq, fiq);
        };
        let passing = observe.pass();
        let before = observe.refusing().then_some(*self.state);
        let halted = self.state.halted;
        self.derived.walked.clear();
        let used = self.step(irq, fiq);
        let refused = self
            .observe
            .as_deref_mut()
            .and_then(Observing::take_refused);
        if let (Some(stop), Some(before)) = (refused, before) {
            let woken = (
                self.state.halted,
                self.state.waiting_for_event,
                self.state.event,
            );
            *self.state = before;
            (
                self.state.halted,
                self.state.waiting_for_event,
                self.state.event,
            ) = woken;
            self.unwalk(0);
            self.used = 0;
            self.exit = Some(stop.exit_before(self.insn_len));
            return 0;
        }
        self.derived.walked.clear();
        if passing {
            let standing = self.exit.is_some_and(|exit| {
                exit.reason == ExitReason::FAULT || exit.reason == ExitReason::BREAKPOINT
            });
            let idle = halted && self.state.halted;
            if !(standing || idle)
                && let Some(observe) = self.observe.as_deref_mut()
            {
                observe.set_pass(false);
            }
        }
        used
    }

    /// [`Exec::load`] with a watch attached: the same load, offered before
    /// it is made and reported once the operand is read. One that faults
    /// is neither.
    #[cold]
    #[inline(never)]
    pub(super) fn load_observed(&mut self, va: u32, width: Width, privileged: bool) -> Ex<u32> {
        self.load_at::<true>(va, width, privileged)
    }

    /// Whether a watch is attached or a pass armed: whether
    /// [`Exec::step_observed`] is the step to make.
    #[inline]
    pub(in super::super) fn observed_step(&self) -> bool {
        self.observe.is_some()
    }

    /// [`Exec::store`] with a watch attached: the same store, offered
    /// before it is made and reported once the bytes are in memory. One
    /// that faults is neither.
    #[cold]
    #[inline(never)]
    pub(super) fn store_observed(
        &mut self,
        va: u32,
        width: Width,
        value: u32,
        privileged: bool,
    ) -> Ex {
        self.store_at::<true>(va, width, value, privileged)
    }

    /// Make the transfers that follow records of up to `cut` bytes
    /// (`Observing::open`). The caller has tested for a watch.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_open(&mut self, cut: u8) {
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.open(cut);
        }
    }

    /// Close the group [`Exec::observe_open`] opened; after a fault
    /// (`completed` false) what it holds of a store is reported and of a
    /// load is not.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_close(&mut self, completed: bool) {
        let pc = u64::from(self.insn_addr);
        if let Some(observe) = self.observe.as_deref_mut()
            && observe.close(pc, completed)
        {
            self.observe_stop();
        }
    }

    /// An observer asked the core to stop for an access of the instruction
    /// under way: leave with [`ExitReason::WATCH`] once it is over, unless
    /// something is already leaving the core.
    ///
    /// The exit names the instruction and its length, the access is the
    /// first one that asked, and the detail is its width. The core is left
    /// wherever the instruction leaves it.
    fn observe_stop(&mut self) {
        let stop = self.observe.as_deref_mut().and_then(|o| o.take_stop());
        if let Some(stop) = stop
            && self.exit.is_none()
        {
            self.exit = Some(stop.exit(self.insn_len));
        }
    }

    /// The instruction did not complete: nothing is owed for it.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_drop(&mut self) {
        let _ = self.exit.take_if(|exit| exit.reason == ExitReason::WATCH);
    }
}
