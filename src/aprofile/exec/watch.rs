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

use rsemu_core::exec::ExitReason;
use rsemu_core::exec::observe::MemAccessKind;
use rsemu_core::value::{Endian, Width};

use super::{Ex, Exec};
use crate::observe32::Observing;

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

    /// [`Exec::store`] with a watch attached: the same store, reported once
    /// the bytes are in memory. One that faults is not reported.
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
