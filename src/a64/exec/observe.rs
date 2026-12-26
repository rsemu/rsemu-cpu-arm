//! Showing an observer the guest's own memory accesses (`core::exec::observe`,
//! rsemu issue #326).
//!
//! The contract is `rsemu_core::exec::observe`'s; this file is how the A64
//! interpreter keeps it, and `docs/cpu/arm.md` ("Observing memory accesses on
//! A64") says what a consumer sees.
//!
//! # Where the report is made
//!
//! Every ordinary data access comes through [`Exec::load`] or
//! [`Exec::store`], and neither an instruction fetch nor a translation-table
//! descriptor read does. So those two are the seam: each tests one field —
//! `Exec::observe`, a `None` on a core nobody attached anything to — before
//! it does anything else, and with a watch attached hands the access to
//! [`Exec::load_observed`] or [`Exec::store_observed`], which make the same
//! access through the same layers and then report it. One call is one
//! record whatever it becomes on the bus: an unaligned access is issued a
//! byte at a time, across a page boundary or not, and is still the
//! instruction's width.
//!
//! The accesses that do not come that way report for themselves, where they
//! are made: the load-exclusives (which reserve and then read), the
//! store-exclusives and the `FEAT_LSE` atomics (whose store is a
//! compare-exchange).
//!
//! # One record for one register
//!
//! The bus carries eight bytes, so a `Q` register moves as two transfers, and
//! a structure load or store moves an element at a time. The helpers that do
//! that wrap themselves in [`Exec::grouped`]: the transfers made inside it
//! are gathered, and those that continue one another are reported as one
//! record, cut where the helper says — sixteen bytes for a `Q` register,
//! the register's width for `LD1`–`LD4` and `ST1`–`ST4`.
//!
//! # A store that faults part-way
//!
//! A store this core issues in pieces can fault after some of them have been
//! written: an unaligned store whose second page is unmapped, a `Q` store
//! across the same boundary. Memory holds those bytes, so they are reported
//! — one record, as wide as what was written — and the rest is not. A load
//! that faults part-way reports nothing: the operand was never loaded.
//!
//! # Stopping
//!
//! The first access of an instruction whose observer answers
//! [`Verdict::Stop`](rsemu_core::exec::observe::Verdict::Stop) is remembered,
//! and `Exec::step_once` raises [`ExitReason::WATCH`] for it once the
//! instruction is complete — unless the instruction took an exception or
//! left the core some other way, in which case the request is dropped.
//!
//! # Stopping before
//!
//! A watch with a before-set (`core::exec::observe`, "Stopping before an
//! access") has each access it covers offered to the observer at the moment
//! the access would be made: after the alignment check and the translation
//! of every page it touches, before a byte moves, the reservation is taken
//! or broken, or a tick is charged for it ([`Exec::offer_load`],
//! [`Exec::offer_store`], [`Exec::offer_bytes`]). An access that is going to
//! fault on one of those checks is not offered: the access is then made as
//! it always was and takes its fault. One offer is one record: the helpers
//! that move an operand in several transfers offer it whole, ahead of the
//! first of them, and what is wider than a record (`DC ZVA`) is offered as
//! its pieces before any of it is written.
//!
//! A refusal is remembered here and comes back up the instruction as an
//! `Err`, the way a data abort does, so the instruction is abandoned exactly
//! where a data abort abandons it: no write-back, no destination register,
//! the reservation as a fault would leave it. `Exec::step_once` then takes
//! the ticks the attempt charged back — and with them the TLB entries its
//! walks made, so that the attempt let through later walks and is charged
//! as a core nobody watched would be — leaves the program counter on the
//! instruction and raises [`ExitReason::WATCH_BEFORE`]. A64 pushes no frame
//! when it takes an exception, so nothing here is ever unrefusable.
//!
//! The **pass** ([`Observing::set_pass`]) suspends the offers until the
//! next instruction retires or an exception is taken.

use alloc::boxed::Box;

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::exec::observe::{
    AccessObserver, AccessWatch, MemAccess, MemAccessKind, PendingAccess, Verdict, WatchSet,
};
use rsemu_core::exec::{Exit, ExitReason};
use rsemu_core::value::Width;

use super::super::mmu::{self, Access};
use super::{Exec, Trap, debug_translate};

/// The watch a consumer attached, and what the interpreter keeps beside it
/// while an instruction is under way.
///
/// Configuration, like the exit mask: it lives in the core's session, a reset
/// leaves it attached and a snapshot does not carry it. The scratch fields
/// are all back to their resting values between instructions.
#[derive(Debug)]
pub(crate) struct Observing {
    /// The observer and the addresses it is called for. Empty only while
    /// this is kept for an armed pass alone ([`Observing::idle`]).
    watch: AccessWatch,
    /// Whether accesses are offered before they are made: a before-set is
    /// attached and no pass is armed. The one test the access path makes.
    offering: bool,
    /// The pass (`ExitingCore::set_access_pass`): nothing is offered until
    /// the next instruction retires or an exception is taken. Never saved.
    pass: bool,
    /// The access the observer refused, until `Exec::step_once` turns it
    /// into the exit: its address, kind and width.
    refused: Option<(u64, MemAccessKind, u8)>,
    /// What the TLB slots this instruction's walks filled held before,
    /// oldest first, kept while accesses are offered: a refused instruction
    /// is not charged for its walks, so it must not leave their entries.
    walked: Vec<mmu::Replaced>,
    /// The first access of this instruction whose observer asked the core to
    /// stop: its address, kind and width.
    stop: Option<(u64, MemAccessKind, u8)>,
    /// How many [`Exec::grouped`] calls are open.
    grouping: u8,
    /// The widest record the open group makes.
    cut: u8,
    /// The transfers gathered so far that have not made a record yet.
    open: Option<Group>,
}

/// The observer of a watch nobody attached: what [`Observing`] holds while
/// it is kept for an armed pass alone.
#[derive(Debug)]
struct Nobody;

impl AccessObserver for Nobody {
    fn access(&self, _: &MemAccess) -> Verdict {
        Verdict::Continue
    }
}

impl Observing {
    /// `watch` and whether a pass is armed, with nothing under way; `None`
    /// when there is neither a watch that arms something nor a pass, which
    /// is nothing to keep.
    pub(crate) fn new(watch: Option<AccessWatch>, pass: bool) -> Option<Box<Observing>> {
        let watch = watch.filter(|watch| !watch.is_empty());
        if watch.is_none() && !pass {
            return None;
        }
        let watch = watch.unwrap_or_else(|| AccessWatch::new(WatchSet::new(), Arc::new(Nobody)));
        let offering = !pass && !watch.before_set().is_empty();
        Some(Box::new(Observing {
            watch,
            offering,
            pass,
            refused: None,
            walked: Vec::new(),
            stop: None,
            grouping: 0,
            cut: MemAccess::MAX_WIDTH as u8,
            open: None,
        }))
    }

    /// The attached watch, if one is.
    pub(crate) fn watch(&self) -> Option<&AccessWatch> {
        Some(&self.watch).filter(|watch| !watch.is_empty())
    }

    /// Whether a pass is armed.
    pub(crate) fn pass(&self) -> bool {
        self.pass
    }

    /// Arm the pass, or take it back.
    pub(crate) fn set_pass(&mut self, armed: bool) {
        self.pass = armed;
        self.offering = !armed && !self.watch.before_set().is_empty();
    }

    /// Whether this holds neither a watch nor a pass any more, and the
    /// session can drop it.
    pub(crate) fn idle(&self) -> bool {
        !self.pass && self.watch.is_empty()
    }

    /// Show the observer one record the set covers, and remember the first
    /// one it wants the core to stop for.
    fn deliver(&mut self, access: &MemAccess) {
        if self.watch.report_wanted(access).is_stop() && self.stop.is_none() {
            self.stop = Some((access.address(), access.kind(), access.width()));
        }
    }

    /// Add one transfer to the open group. Returns the records that became
    /// complete: the one this transfer did not continue, and the one it
    /// filled.
    fn gather(
        &mut self,
        kind: MemAccessKind,
        address: u64,
        size: u8,
        value: u64,
    ) -> [Option<Group>; 2] {
        let cut = self.cut;
        let mut before = None;
        match self.open.as_mut() {
            Some(group) if group.takes(kind, address, size, cut) => group.push(size, value),
            _ => before = self.open.replace(Group::start(kind, address, size, value)),
        }
        let full = self.open.as_ref().is_some_and(|group| group.len >= cut);
        let after = if full { self.open.take() } else { None };
        [before, after]
    }
}

/// Consecutive transfers of one kind, being gathered into one record.
#[derive(Debug, Clone, Copy)]
struct Group {
    kind: MemAccessKind,
    /// The address of the first byte.
    address: u64,
    /// How many of `bytes` are held.
    len: u8,
    bytes: [u8; MemAccess::MAX_WIDTH],
}

impl Group {
    /// A group holding one transfer.
    fn start(kind: MemAccessKind, address: u64, size: u8, value: u64) -> Group {
        let mut group = Group {
            kind,
            address,
            len: 0,
            bytes: [0; MemAccess::MAX_WIDTH],
        };
        group.push(size, value);
        group
    }

    /// Whether a transfer is the next bytes of this record and fits in one
    /// of `cut` bytes.
    fn takes(&self, kind: MemAccessKind, address: u64, size: u8, cut: u8) -> bool {
        self.kind == kind
            && self.address.wrapping_add(u64::from(self.len)) == address
            && self.len.saturating_add(size) <= cut
    }

    /// Append the low `size` bytes of `value`, lowest address first.
    fn push(&mut self, size: u8, value: u64) {
        let size = usize::from(size.min(8));
        let at = usize::from(self.len);
        self.bytes[at..at + size].copy_from_slice(&value.to_le_bytes()[..size]);
        self.len += size as u8;
    }

    /// The record this group makes for the instruction at `pc`.
    fn record(&self, pc: u64) -> MemAccess {
        MemAccess::new(
            self.kind,
            pc,
            self.address,
            &self.bytes[..usize::from(self.len)],
        )
    }
}

impl<'a> Exec<'a> {
    /// Lend this borrow the access watch a consumer attached, if there is
    /// one.
    pub(in super::super) fn with_watch(mut self, observe: Option<&'a mut Observing>) -> Exec<'a> {
        self.observe = observe;
        self
    }
}

impl Exec<'_> {
    /// [`Exec::load`] with a watch attached: the same access, reported once
    /// it has returned its bytes.
    #[cold]
    #[inline(never)]
    pub(super) fn load_observed(&mut self, va: u64, bytes: u64) -> Result<u64, Trap> {
        if self.offering_singly() {
            self.offer_load(va, bytes, bytes)?;
        }
        let value = self.load_plain(va, bytes)?;
        self.observe_transfer(MemAccessKind::Load, va, bytes, value);
        Ok(value)
    }

    /// [`Exec::store`] with a watch attached: the same access — the same
    /// checks and the same writes in the same order as `Exec::store_plain`
    /// — reported once the bytes are in memory.
    ///
    /// Written out rather than wrapped around `store_plain` because of the
    /// one thing that function does not say: how far a store issued a byte
    /// at a time got before it faulted. Those bytes are in memory and are
    /// reported; the module docs have why.
    #[cold]
    #[inline(never)]
    pub(super) fn store_observed(&mut self, va: u64, bytes: u64, value: u64) -> Result<(), Trap> {
        if self.offering_singly() {
            self.offer_store(va, bytes, value)?;
        }
        self.check_align(va, bytes, Access::Store, false)?;
        self.break_reservation(va);
        if va.is_multiple_of(bytes) {
            let width = Width::from_bytes(bytes).ok_or_else(Trap::undefined)?;
            self.write_once(va, width, value)?;
            self.observe_transfer(MemAccessKind::Store, va, bytes, value);
            return Ok(());
        }
        for i in 0..bytes {
            if let Err(trap) = self.write_once(va.wrapping_add(i), Width::U8, value >> (8 * i)) {
                if i > 0 {
                    self.observe_transfer(MemAccessKind::Store, va, i, value);
                }
                return Err(trap);
            }
        }
        self.observe_transfer(MemAccessKind::Store, va, bytes, value);
        Ok(())
    }

    /// Whether accesses are offered before they are made: a before-set is
    /// attached and no pass is armed. What a helper that offers for itself
    /// asks before it goes to the trouble of gathering a store's bytes.
    #[inline]
    pub(super) fn offering(&self) -> bool {
        self.observe
            .as_deref()
            .is_some_and(|observe| observe.offering)
    }

    /// [`Exec::offering`], outside a group: inside one the helper that
    /// opened it has offered the whole record, and its transfers are not
    /// offered again a piece at a time.
    fn offering_singly(&self) -> bool {
        self.observe
            .as_deref()
            .is_some_and(|observe| observe.offering && observe.grouping == 0)
    }

    /// A load of `len` bytes at `va` is about to be made, in transfers
    /// checked for alignment against `unit` bytes: offer it to the observer
    /// if the before-set covers it. `Err` is a refusal, to be handed up the
    /// instruction as a data abort's would be.
    pub(super) fn offer_load(&mut self, va: u64, len: u64, unit: u64) -> Result<(), Trap> {
        if !self.offer_covers(MemAccessKind::Load, va, len) {
            return Ok(());
        }
        let pending = PendingAccess::load(self.this_pc, va, len.clamp(1, 32) as u8);
        self.offer_pending(pending, unit)
    }

    /// A store of the low `bytes` bytes (at most eight) of `value` at `va`
    /// is about to be made: offer it as [`Exec::offer_load`] offers a load.
    pub(super) fn offer_store(&mut self, va: u64, bytes: u64, value: u64) -> Result<(), Trap> {
        if !self.offer_covers(MemAccessKind::Store, va, bytes) {
            return Ok(());
        }
        let size = bytes.clamp(1, 8) as u8;
        let pending = PendingAccess::store_scalar(self.this_pc, va, size, value);
        self.offer_pending(pending, bytes)
    }

    /// A store of `data` at `va`, lowest address first, is about to be made
    /// in transfers checked for alignment against `unit` bytes: offer it.
    /// For an operand wider than the bus — at most a record's width.
    pub(super) fn offer_bytes(&mut self, va: u64, unit: u64, data: &[u8]) -> Result<(), Trap> {
        if !self.offer_covers(MemAccessKind::Store, va, data.len() as u64) {
            return Ok(());
        }
        let pending = PendingAccess::store(self.this_pc, va, data);
        self.offer_pending(pending, unit)
    }

    /// Whether an access of `len` bytes at `va` is one to offer.
    fn offer_covers(&self, kind: MemAccessKind, va: u64, len: u64) -> bool {
        self.observe
            .as_deref()
            .is_some_and(|observe| observe.offering && observe.watch.wants_before(kind, va, len))
    }

    /// A walk is about to record the translation of `vpn`: remember what
    /// its slot held, if this instruction can still be refused.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_walk(&mut self, kind: Access, vpn: u64) {
        if let Some(observe) = self.observe.as_deref_mut()
            && observe.offering
        {
            observe.walked.push(self.tlb.replaced_by(kind, vpn));
        }
    }

    /// Take the walks this instruction made since it had made `keep` of
    /// them back out of the TLB, newest first.
    fn unwalk(&mut self, keep: usize) {
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        while observe.walked.len() > keep {
            if let Some(was) = observe.walked.pop() {
                self.tlb.put_back(was);
            }
        }
    }

    /// Offer `pending`, which the before-set covers, once every check the
    /// access makes before it moves a byte has passed.
    ///
    /// Those checks are made here the way the access makes them — the
    /// alignment `SCTLR_EL1.A` asks of each transfer, and the translation
    /// of the first byte's page and the last's — and the access makes them
    /// again, to the same answers: a translation that succeeded is in the
    /// TLB. One that fails is not this function's to report: the access is
    /// not offered, what the attempt charged and cached is taken back, and
    /// the access takes its fault where it always did, after the transfers
    /// below the faulting one have been made. An external abort is the
    /// bus's answer to the access itself, so an access that is going to
    /// take one is offered first.
    #[cold]
    #[inline(never)]
    fn offer_pending(&mut self, pending: PendingAccess, unit: u64) -> Result<(), Trap> {
        let (kind, va) = (pending.kind(), pending.address());
        let access = if kind.is_store() {
            Access::Store
        } else {
            Access::Load
        };
        if self.check_align(va, unit.max(1), access, false).is_err() {
            return Ok(());
        }
        let before = (self.st.cycles, self.used, self.st.faults);
        let walked = self
            .observe
            .as_deref()
            .map_or(0, |observe| observe.walked.len());
        let last = va.wrapping_add(u64::from(pending.width()) - 1);
        let physical = self.translate(va, access).and_then(|physical| {
            if (last ^ va) >> mmu::PAGE_BITS != 0 {
                self.translate(last, access)?;
            }
            Ok(physical)
        });
        let Ok(physical) = physical else {
            (self.st.cycles, self.used, self.st.faults) = before;
            self.unwalk(walked);
            return Ok(());
        };
        let pending = pending.with_physical(physical);
        let Some(observe) = self.observe.as_deref_mut() else {
            return Ok(());
        };
        if observe.watch.offer_wanted(&pending).is_stop() {
            observe.refused = Some((va, kind, pending.width()));
            // Any trap: `Exec::step_once` asks `observe_refused` before it
            // looks at what came up.
            return Err(Trap::undefined());
        }
        Ok(())
    }

    /// The instruction came back with an `Err`: whether that was a refusal,
    /// and if it was, the whole of what a refusal does.
    ///
    /// The instruction is abandoned as for a data abort that leaves the
    /// core — the program counter was never moved off it — and the ticks
    /// the attempt charged are taken back, so the core stands on the
    /// boundary before the instruction in time as well. A stop an earlier
    /// access of the instruction asked for goes with it.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_refused(&mut self) -> bool {
        let Some(observe) = self.observe.as_deref_mut() else {
            return false;
        };
        let Some((address, kind, width)) = observe.refused.take() else {
            return false;
        };
        observe.grouping = 0;
        observe.open = None;
        observe.stop = None;
        self.st.cycles = self.st.cycles.wrapping_sub(self.used);
        self.used = 0;
        self.unwalk(0);
        self.exit = Some(
            Exit::new(ExitReason::WATCH_BEFORE, self.this_pc, 4)
                .with_detail(u64::from(width))
                .with_access(address, kind.access()),
        );
        true
    }

    /// An exception is being taken between two instructions: it spends the
    /// pass, which never reaches the handler.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_delivery(&mut self) {
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.set_pass(false);
        }
    }

    /// An access that did not come through [`Exec::load`] or [`Exec::store`]
    /// has happened: report it, if anybody is watching.
    #[inline]
    pub(super) fn observed(&mut self, kind: MemAccessKind, va: u64, bytes: u64, value: u64) {
        if self.observe.is_some() {
            self.observe_transfer(kind, va, bytes, value);
        }
    }

    /// One transfer of `bytes` bytes (at most eight) at `va` has happened:
    /// report it, or gather it into the open group.
    #[cold]
    #[inline(never)]
    fn observe_transfer(&mut self, kind: MemAccessKind, va: u64, bytes: u64, value: u64) {
        let pc = self.this_pc;
        let size = bytes.clamp(1, 8) as u8;
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        if observe.grouping == 0 {
            self.observe_emit(MemAccess::scalar(kind, pc, va, size, value));
            return;
        }
        for group in observe.gather(kind, va, size, value).into_iter().flatten() {
            self.observe_emit(group.record(pc));
        }
    }

    /// Where translation put `va`, asked without changing anything a guest
    /// could see.
    ///
    /// The access has just been made, so with the MMU on the TLB nearly
    /// always answers — read here without counting a hit. Where it cannot,
    /// the tables are read the way a debugger reads them: no TLB fill, no
    /// charge.
    fn observe_physical(&self, va: u64, kind: MemAccessKind) -> Option<u64> {
        let access = if kind.is_store() {
            Access::Store
        } else {
            Access::Load
        };
        let untagged = self.untag(va, access);
        if !self.st.sys.mmu_enabled() {
            return Some(untagged);
        }
        let (el, generation, asid) = self.tlb_tag();
        if let Some(base) = self
            .tlb
            .peek(access, untagged >> mmu::PAGE_BITS, asid, el, generation)
        {
            return Some(base | (untagged & mmu::PAGE_MASK));
        }
        debug_translate(self.st, self.space, self.cfg, va)
    }

    /// Hand one finished record to the observer, if the watch covers it.
    fn observe_emit(&mut self, access: MemAccess) {
        let wanted = self.observe.as_deref().is_some_and(|observe| {
            observe
                .watch
                .wants(access.kind(), access.address(), u64::from(access.width()))
        });
        if !wanted {
            return;
        }
        let access = match self.observe_physical(access.address(), access.kind()) {
            Some(physical) => access.with_physical(physical),
            None => access,
        };
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.deliver(&access);
        }
    }

    /// Make the transfers `access` issues records of up to `cut` bytes:
    /// those that continue one another are reported together, a new record
    /// starting at `cut` bytes, at a gap and at another kind.
    ///
    /// For an operand the interpreter moves in several transfers — a `Q`
    /// register, the registers of a structure load or store. Without a watch
    /// it is the closure and two tests of a `None`.
    ///
    /// When `access` faults part-way, the stores it had gathered are
    /// reported, because memory holds them; the loads are not, because the
    /// operand was never loaded.
    #[inline]
    pub(super) fn grouped<T>(
        &mut self,
        cut: u8,
        access: impl FnOnce(&mut Self) -> Result<T, Trap>,
    ) -> Result<T, Trap> {
        if self.observe.is_some() {
            self.observe_group_open(cut);
        }
        let out = access(self);
        if self.observe.is_some() {
            self.observe_group_close(out.is_ok());
        }
        out
    }

    /// Open a group, or nest inside the one that is open.
    #[cold]
    #[inline(never)]
    fn observe_group_open(&mut self, cut: u8) {
        if let Some(observe) = self.observe.as_deref_mut() {
            if observe.grouping == 0 {
                observe.cut = cut.clamp(8, MemAccess::MAX_WIDTH as u8);
            }
            observe.grouping = observe.grouping.saturating_add(1);
        }
    }

    /// Close a group, and report what it still holds when it was the
    /// outermost.
    #[cold]
    #[inline(never)]
    fn observe_group_close(&mut self, completed: bool) {
        let pc = self.this_pc;
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        observe.grouping = observe.grouping.saturating_sub(1);
        if observe.grouping != 0 {
            return;
        }
        if let Some(group) = observe.open.take()
            && (completed || group.kind.is_store())
        {
            self.observe_emit(group.record(pc));
        }
    }

    /// The step is over: raise [`ExitReason::WATCH`] if an observer asked
    /// for it, the instruction `completed`, and nothing else is leaving the
    /// core.
    ///
    /// `spent` is whether the step used up an armed pass: the instruction
    /// retired, or its exception was taken inside the guest. One that left
    /// the core still on the instruction keeps it.
    ///
    /// [`Exit::pc`] and [`Exit::len`] name the instruction, the access is the
    /// first one that asked, and the detail is its width. The core is left
    /// wherever the instruction left it.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_finish(&mut self, completed: bool, spent: bool) {
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        observe.walked.clear();
        if spent && observe.pass {
            observe.set_pass(false);
        }
        debug_assert!(
            observe.open.is_none() && observe.grouping == 0,
            "an access group outlived its instruction"
        );
        observe.grouping = 0;
        observe.open = None;
        let Some((address, kind, width)) = observe.stop.take() else {
            return;
        };
        if !completed || self.exit.is_some() {
            return;
        }
        // Every A64 instruction is four bytes.
        self.exit = Some(
            Exit::new(ExitReason::WATCH, self.this_pc, 4)
                .with_detail(u64::from(width))
                .with_access(address, kind.access()),
        );
    }
}

#[cfg(test)]
mod tests;
