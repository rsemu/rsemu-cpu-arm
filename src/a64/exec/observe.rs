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

use alloc::boxed::Box;

use rsemu_core::exec::observe::{AccessWatch, MemAccess, MemAccessKind};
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
    /// The observer and the addresses it is called for. Never an empty set:
    /// attaching one detaches.
    watch: AccessWatch,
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

impl Observing {
    /// `watch`, with nothing under way.
    pub(crate) fn new(watch: AccessWatch) -> Box<Observing> {
        Box::new(Observing {
            watch,
            stop: None,
            grouping: 0,
            cut: MemAccess::MAX_WIDTH as u8,
            open: None,
        })
    }

    /// The attached watch.
    pub(crate) fn watch(&self) -> &AccessWatch {
        &self.watch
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
    /// [`Exit::pc`] and [`Exit::len`] name the instruction, the access is the
    /// first one that asked, and the detail is its width. The core is left
    /// wherever the instruction left it.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_finish(&mut self, completed: bool) {
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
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
