//! What the two 32-bit interpreters keep beside an attached access watch
//! (`core::exec::observe`): the M-profile core's and the AArch32 A-profile
//! core's.
//!
//! The contract is `rsemu_core::exec::observe`'s, and the A64 interpreter's
//! half of it is `a64::exec::observe`. This is the same bookkeeping for a
//! core whose addresses are thirty-two bits wide and whose bus carries four
//! bytes: the watch, the first access of the instruction under way whose
//! observer asked the core to stop, and the transfers of an operand the
//! interpreter moves in several pieces, gathered into the one record the
//! contract asks for. Where a core makes its reports, and what counts as an
//! access there, is that core's own (`v7m::exec`, `aprofile::exec`).
//!
//! # Stopping before
//!
//! The before-set's half of the contract ("Stopping before an access") is
//! here too: [`Observing::wants_before`] and [`Observing::offer`] are what a
//! core asks at the moment it is about to make an access, the refusal is
//! kept until the core has unwound the instruction
//! ([`Observing::take_refused`]), and the **pass** that suspends the offers
//! for one instruction lives beside the watch ([`Observing::set_pass`]) —
//! with nothing attached, in an `Observing` kept for it alone. What a core
//! checks before it offers, and how it unwinds, is again that core's own.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::exec::observe::{
    AccessObserver, AccessWatch, MemAccess, MemAccessKind, PendingAccess, Verdict, WatchSet,
};
use rsemu_core::exec::{Exit, ExitReason};

/// The access an observer asked the core to stop for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stop {
    /// The instruction that made it: [`MemAccess::pc`].
    pub(crate) pc: u64,
    /// The address of its first byte.
    address: u64,
    kind: MemAccessKind,
    /// Its width in bytes.
    width: u8,
}

impl Stop {
    /// The [`ExitReason::WATCH`] exit this stop leaves the core with, for an
    /// instruction `len` bytes long: the instruction, the access, and its
    /// width as the detail.
    pub(crate) fn exit(&self, len: u8) -> Exit {
        Exit::new(ExitReason::WATCH, self.pc, len)
            .with_detail(u64::from(self.width))
            .with_access(self.address, self.kind.access())
    }

    /// The [`ExitReason::WATCH_BEFORE`] exit for an access that was refused:
    /// the same fields, for an instruction the core is still on.
    pub(crate) fn exit_before(&self, len: u8) -> Exit {
        Exit::new(ExitReason::WATCH_BEFORE, self.pc, len)
            .with_detail(u64::from(self.width))
            .with_access(self.address, self.kind.access())
    }
}

/// What an observer said of an access it was offered
/// ([`Observing::offer`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Offered {
    /// Make it.
    Make,
    /// Do not: abandon the instruction. [`Observing::take_refused`] has the
    /// access.
    Refused,
    /// It could not be refused and the observer wants the core stopped
    /// once it is made: the stop is kept as one asked for after the fact.
    StopAfter,
}

/// The observer of a watch nobody attached: what an [`Observing`] holds
/// while it is kept for an armed pass alone.
#[derive(Debug)]
struct Nobody;

impl AccessObserver for Nobody {
    fn access(&self, _: &MemAccess) -> Verdict {
        Verdict::Continue
    }
}

/// The watch a consumer attached, and what an interpreter keeps beside it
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
    /// Whether the watch has a before-set: whether anything is ever
    /// offered.
    offers: bool,
    /// The pass (`ExitingCore::set_access_pass`): nothing that can be
    /// refused is offered until the next instruction retires or an
    /// exception is taken. Never saved.
    pass: bool,
    /// How many deliveries are under way ([`Observing::unrefusable`]): what
    /// is offered meanwhile cannot be refused.
    delivering: u8,
    /// The access the observer refused, until the core has unwound the
    /// instruction and raised the exit.
    refused: Option<Stop>,
    /// The first access of this instruction whose observer asked the core to
    /// stop.
    stop: Option<Stop>,
    /// The instruction the accesses being made belong to, when it is not the
    /// one the core is executing: the one an exception entry made between
    /// two instructions interrupted.
    frame_pc: Option<u64>,
    /// How many groups are open ([`Observing::open`]).
    grouping: u8,
    /// The widest record the open group makes.
    cut: u8,
    /// The transfers gathered so far that have not made a record yet.
    held: Option<Group>,
    /// The records a rehearsal has made so far
    /// ([`Observing::rehearse`]): while it is `Some` nothing is reported,
    /// and what would be is kept here to be offered.
    rehearsal: Option<Vec<Group>>,
    /// A base register an instruction has written back and the value it
    /// held before, under a key that names the instruction
    /// ([`Observing::keep_base`]).
    base: Option<(u64, u8, u32)>,
    /// What a core put aside to give an armed pass a stretch of its own
    /// ([`Observing::keep_room`]).
    room: Option<(u64, u8)>,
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
        Some(Box::new(Observing {
            offers: !watch.before_set().is_empty(),
            watch,
            pass,
            delivering: 0,
            refused: None,
            stop: None,
            frame_pc: None,
            grouping: 0,
            cut: MemAccess::MAX_WIDTH as u8,
            held: None,
            rehearsal: None,
            base: None,
            room: None,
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
    }

    /// Whether this holds neither a watch nor a pass any more, and the
    /// session can drop it.
    pub(crate) fn idle(&self) -> bool {
        !self.pass && self.watch.is_empty()
    }

    /// Whether an access the instruction makes now could be refused: a
    /// before-set is attached, no pass is armed and no delivery is under
    /// way. What a core asks before it goes to any trouble on behalf of a
    /// refusal that cannot come.
    pub(crate) fn refusing(&self) -> bool {
        self.offers && !self.pass && self.delivering == 0
    }

    /// Whether a group is open: its transfers are offered by whoever opened
    /// it, a record at a time, and not one by one.
    pub(crate) fn grouped(&self) -> bool {
        self.grouping != 0
    }

    /// A delivery starts (`true`) or ends: an exception entry's frame, or
    /// anything else the core writes that no instruction can be abandoned
    /// to prevent. What is offered meanwhile is offered as unrefusable,
    /// whatever the pass says. Nests.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn unrefusable(&mut self, on: bool) {
        self.delivering = if on {
            self.delivering.saturating_add(1)
        } else {
            self.delivering.saturating_sub(1)
        };
    }

    /// Whether an access of `len` bytes at `address` is one to offer now:
    /// the before-set covers it, and it is either unrefusable or not under
    /// a pass.
    pub(crate) fn wants_before(&self, kind: MemAccessKind, address: u32, len: u32) -> bool {
        if !self.offers || (self.pass && self.delivering == 0) {
            return false;
        }
        // As `emit`: an access that runs off the top is asked about as its
        // two pieces.
        let (first, len) = (u64::from(address), u64::from(len));
        let room = (1u64 << 32) - first;
        if len > room {
            self.watch.wants_before(kind, first, room)
                || self.watch.wants_before(kind, 0, len - room)
        } else {
            self.watch.wants_before(kind, first, len)
        }
    }

    /// Offer `pending`, which [`wants_before`](Observing::wants_before)
    /// said to, and keep what the observer answers.
    pub(crate) fn offer(&mut self, pending: PendingAccess) -> Offered {
        let pending = if self.delivering != 0 {
            pending.unrefusable()
        } else {
            pending
        };
        if !self.watch.offer_wanted(&pending).is_stop() {
            return Offered::Make;
        }
        let stop = Stop {
            pc: pending.pc(),
            address: pending.address(),
            kind: pending.kind(),
            width: pending.width(),
        };
        if pending.can_refuse() {
            self.refused = Some(stop);
            return Offered::Refused;
        }
        if self.stop.is_none() {
            self.stop = Some(stop);
        }
        Offered::StopAfter
    }

    /// Whether an access of the instruction under way has been refused and
    /// the instruction not yet unwound: nothing more of it is to be made.
    pub(crate) fn refused(&self) -> bool {
        self.refused.is_some()
    }

    /// The refused access, taken, with the scratch state back at rest: the
    /// instruction is abandoned, and a stop an earlier access of it asked
    /// for goes with it.
    pub(crate) fn take_refused(&mut self) -> Option<Stop> {
        let refused = self.refused.take()?;
        self.grouping = 0;
        self.held = None;
        self.rehearsal = None;
        self.frame_pc = None;
        self.stop = None;
        Some(refused)
    }

    /// An instruction, which `key` names, has written its base register
    /// `rn` back over `base` and is about to do something an observer may
    /// refuse: keep what it takes to put the register back
    /// ([`Observing::take_base`]). The key is the core's to choose; it has
    /// to differ between two instructions that both complete.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn keep_base(&mut self, key: u64, rn: u8, base: u32) {
        self.base = Some((key, rn, base));
    }

    /// The base register kept for the instruction `key` names and the
    /// value to put back in it, taken; nothing if what is kept was another
    /// instruction's.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn take_base(&mut self, key: u64) -> Option<(u8, u32)> {
        self.base
            .take()
            .and_then(|(kept, rn, base)| (kept == key).then_some((rn, base)))
    }

    /// Put aside the allowance `room` of a stretch a core is cutting to
    /// the one step an armed pass is for, with `flags` of its own about
    /// how the stretch began.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn keep_room(&mut self, room: u64, flags: u8) {
        self.room = Some((room, flags));
    }

    /// The allowance put aside comes down to `bound`, as the stretch's own
    /// would have.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn lower_room(&mut self, bound: u64) {
        if let Some((room, _)) = self.room.as_mut() {
            *room = (*room).min(bound);
        }
    }

    /// The allowance put aside, if one is.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn kept_room(&self) -> Option<u64> {
        self.room.map(|(room, _)| room)
    }

    /// The allowance put aside and its flags, taken.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn take_room(&mut self) -> Option<(u64, u8)> {
        self.room.take()
    }

    /// Begin a rehearsal of a group of records of up to `cut` bytes: the
    /// core runs the group's transfers without making them, handing each to
    /// [`transfer`](Observing::transfer) as it would have, and the records
    /// they make are kept instead of reported. It is how a core whose
    /// operand moves in pieces learns the records — a store's bytes
    /// included — before the first piece moves.
    #[cfg_attr(not(feature = "cpu-arm-aprofile"), allow(dead_code))]
    pub(crate) fn rehearse(&mut self, cut: u8) {
        debug_assert!(self.grouping == 0 && self.held.is_none());
        self.rehearsal = Some(Vec::new());
        self.open(cut);
    }

    /// Whether a rehearsal is under way: a transfer is to be handed over
    /// and not made.
    #[cfg_attr(not(feature = "cpu-arm-aprofile"), allow(dead_code))]
    pub(crate) fn rehearsing(&self) -> bool {
        self.rehearsal.is_some()
    }

    /// End the rehearsal. When it `completed` — no transfer of it would
    /// fault — offer the records it made, in the order they would be made,
    /// until one is refused; one that would fault offers nothing, and the
    /// fault is the core's to take.
    #[cfg_attr(not(feature = "cpu-arm-aprofile"), allow(dead_code))]
    pub(crate) fn rehearsed(&mut self, pc: u64, completed: bool) -> Offered {
        let mut records = self.rehearsal.take().unwrap_or_default();
        records.extend(self.held.take());
        self.grouping = 0;
        if !completed {
            return Offered::Make;
        }
        let mut answer = Offered::Make;
        for group in &records {
            if !self.wants_before(group.kind, group.address, u32::from(group.len)) {
                continue;
            }
            let (at, held) = (
                u64::from(group.address),
                &group.bytes[..usize::from(group.len)],
            );
            let pending = match group.kind {
                MemAccessKind::Store => PendingAccess::store(pc, at, held),
                _ => PendingAccess::load(pc, at, group.len),
            };
            let pending = match group.physical {
                Some(physical) => pending.with_physical(physical),
                None => pending,
            };
            match self.offer(pending) {
                Offered::Make => {}
                Offered::Refused => return Offered::Refused,
                Offered::StopAfter => answer = Offered::StopAfter,
            }
        }
        answer
    }

    /// Attribute the accesses that follow to the instruction at `pc` rather
    /// than to the one being executed, or with `None` stop doing so.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn set_frame_pc(&mut self, pc: Option<u64>) {
        self.frame_pc = pc;
    }

    /// The instruction an access made now belongs to: the interrupted one
    /// while an exception frame is being pushed between two instructions,
    /// and otherwise `executing`.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn pc(&self, executing: u64) -> u64 {
        self.frame_pc.unwrap_or(executing)
    }

    /// One transfer has happened: `bytes`, lowest address first, at
    /// `address`, by the instruction at `pc`. `physical` is where the first
    /// byte went, when the core knows.
    ///
    /// Reported at once outside a group and gathered inside one. Returns
    /// whether an observer has asked the core to stop.
    pub(crate) fn transfer(
        &mut self,
        kind: MemAccessKind,
        pc: u64,
        address: u32,
        physical: Option<u64>,
        bytes: &[u8],
    ) -> bool {
        if self.grouping == 0 {
            let group = Group::start(kind, address, physical, bytes);
            self.emit(&group, pc);
            return self.stop.is_some();
        }
        let cut = self.cut;
        match self.held.as_mut() {
            Some(group) if group.takes(kind, address, bytes.len(), cut) => group.push(bytes),
            _ => {
                if let Some(before) = self
                    .held
                    .replace(Group::start(kind, address, physical, bytes))
                {
                    self.emit(&before, pc);
                }
            }
        }
        if self.held.as_ref().is_some_and(|group| group.len >= cut)
            && let Some(full) = self.held.take()
        {
            self.emit(&full, pc);
        }
        self.stop.is_some()
    }

    /// Make the transfers that follow records of up to `cut` bytes: those
    /// that continue one another are reported together, a new record
    /// starting at `cut` bytes, at a gap and at another kind. Nests inside a
    /// group already open, whose `cut` stands.
    #[cfg_attr(
        not(any(feature = "cpu-arm-aprofile", feature = "cpu-arm-v7m-fp")),
        allow(dead_code)
    )]
    pub(crate) fn open(&mut self, cut: u8) {
        if self.grouping == 0 {
            self.cut = cut.clamp(1, MemAccess::MAX_WIDTH as u8);
        }
        self.grouping = self.grouping.saturating_add(1);
    }

    /// Close a group, and report what it still holds when it was the
    /// outermost: everything when the accesses `completed`, and after a
    /// fault the stores, because memory holds them, and not the loads,
    /// because the operand was never loaded. Returns whether an observer has
    /// asked the core to stop.
    #[cfg_attr(
        not(any(feature = "cpu-arm-aprofile", feature = "cpu-arm-v7m-fp")),
        allow(dead_code)
    )]
    pub(crate) fn close(&mut self, pc: u64, completed: bool) -> bool {
        self.grouping = self.grouping.saturating_sub(1);
        if self.grouping == 0
            && let Some(group) = self.held.take()
            && (completed || group.kind.is_store())
        {
            self.emit(&group, pc);
        }
        self.stop.is_some()
    }

    /// The instruction is over: the stop an observer asked for during it, if
    /// one did, with the scratch state back at rest.
    #[cfg_attr(not(feature = "cpu-arm-v7m"), allow(dead_code))]
    pub(crate) fn finish(&mut self) -> Option<Stop> {
        debug_assert!(
            self.held.is_none() && self.grouping == 0,
            "an access group outlived its instruction"
        );
        self.grouping = 0;
        self.held = None;
        self.frame_pc = None;
        self.stop.take()
    }

    /// The stop an observer has asked for, taken: for a core that acts on it
    /// where it is asked for rather than when the instruction is over.
    #[cfg_attr(not(feature = "cpu-arm-aprofile"), allow(dead_code))]
    pub(crate) fn take_stop(&mut self) -> Option<Stop> {
        self.stop.take()
    }

    /// Hand one finished record to the observer, if the watch covers it,
    /// and remember the first one it wants the core to stop for.
    fn emit(&mut self, group: &Group, pc: u64) {
        if let Some(records) = self.rehearsal.as_mut() {
            records.push(*group);
            return;
        }
        let len = u64::from(group.len);
        let first = u64::from(group.address);
        // Addresses wrap at four gibibytes and the set's do not: an access
        // that runs off the top is asked about as its two pieces.
        let room = (1u64 << 32) - first;
        let wanted = if len > room {
            self.watch.wants(group.kind, first, room) || self.watch.wants(group.kind, 0, len - room)
        } else {
            self.watch.wants(group.kind, first, len)
        };
        if !wanted {
            return;
        }
        let access = MemAccess::new(
            group.kind,
            pc,
            first,
            &group.bytes[..usize::from(group.len)],
        );
        let access = match group.physical {
            Some(physical) => access.with_physical(physical),
            None => access,
        };
        if self.watch.report_wanted(&access).is_stop() && self.stop.is_none() {
            self.stop = Some(Stop {
                pc,
                address: first,
                kind: group.kind,
                width: group.len,
            });
        }
    }
}

/// Consecutive transfers of one kind, being gathered into one record.
#[derive(Debug, Clone, Copy)]
struct Group {
    kind: MemAccessKind,
    /// The address of the first byte.
    address: u32,
    /// Where translation put the first byte.
    physical: Option<u64>,
    /// How many of `bytes` are held.
    len: u8,
    bytes: [u8; MemAccess::MAX_WIDTH],
}

impl Group {
    /// A group holding one transfer.
    fn start(kind: MemAccessKind, address: u32, physical: Option<u64>, bytes: &[u8]) -> Group {
        let mut group = Group {
            kind,
            address,
            physical,
            len: 0,
            bytes: [0; MemAccess::MAX_WIDTH],
        };
        group.push(bytes);
        group
    }

    /// Whether a transfer of `size` bytes is the next bytes of this record
    /// and fits in one of `cut` bytes.
    fn takes(&self, kind: MemAccessKind, address: u32, size: usize, cut: u8) -> bool {
        self.kind == kind
            && self.address.wrapping_add(u32::from(self.len)) == address
            && usize::from(self.len) + size <= usize::from(cut)
    }

    /// Append `bytes`, lowest address first; what does not fit in a record
    /// is a core's bug and is dropped.
    fn push(&mut self, bytes: &[u8]) {
        let at = usize::from(self.len);
        let size = bytes.len().min(MemAccess::MAX_WIDTH - at);
        debug_assert!(
            size == bytes.len() && size > 0,
            "a transfer of 1..=32 bytes"
        );
        self.bytes[at..at + size].copy_from_slice(&bytes[..size]);
        self.len += size as u8;
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use rsemu_core::exec::observe::{AccessKinds, AccessLog, WatchSet};

    use super::*;

    fn watching(set: WatchSet) -> (Box<Observing>, Arc<AccessLog>) {
        let log = Arc::new(AccessLog::new());
        let observing = Observing::new(Some(AccessWatch::new(set, log.clone())), false);
        (observing.expect("the set arms something"), log)
    }

    #[test]
    fn an_empty_set_is_no_watch() {
        let log = Arc::new(AccessLog::new());
        assert!(Observing::new(Some(AccessWatch::new(WatchSet::new(), log)), false).is_none());
        assert!(Observing::new(None, false).is_none());
    }

    #[test]
    fn a_pass_is_kept_with_nothing_attached_and_is_no_watch() {
        let mut o = Observing::new(None, true).expect("kept for the pass");
        assert!(o.pass() && !o.idle());
        assert!(o.watch().is_none());
        assert!(!o.wants_before(MemAccessKind::Store, 0, 4));
        o.set_pass(false);
        assert!(o.idle());
    }

    /// Refuses everything: `AccessObserver::before`'s default.
    #[derive(Debug)]
    struct Never;

    impl AccessObserver for Never {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
    }

    #[test]
    fn an_offer_is_refused_unless_passed_and_a_delivery_cannot_be() {
        let mut first = WatchSet::new();
        first.watch(AccessKinds::STORE, 0u64..2);
        let watch = AccessWatch::new(WatchSet::new(), Arc::new(Never)).with_before_set(first);
        let mut o = Observing::new(Some(watch), false).expect("a before-set is a watch");
        assert!(o.watch().is_some() && o.refusing());
        assert!(!o.wants_before(MemAccessKind::Load, 0, 4), "stores only");
        assert!(!o.wants_before(MemAccessKind::Store, 4, 4));
        // Off the top and round to the bottom, as a record is.
        assert!(o.wants_before(MemAccessKind::Store, 0xffff_fffe, 4));
        let pending = PendingAccess::store(0x20, 0, &[1, 2]);
        assert_eq!(o.offer(pending), Offered::Refused);
        assert!(o.refused());
        let stop = o.take_refused().expect("kept");
        assert_eq!(stop.exit_before(2).reason, ExitReason::WATCH_BEFORE);
        assert_eq!(stop.exit_before(2).pc, 0x20);
        assert!(!o.refused() && o.finish().is_none());

        // A pass suspends the offers, but not what cannot be refused: that
        // is offered regardless and stops the core after the fact.
        o.set_pass(true);
        assert!(!o.refusing());
        assert!(!o.wants_before(MemAccessKind::Store, 0, 4));
        o.unrefusable(true);
        assert!(o.wants_before(MemAccessKind::Store, 0, 4));
        assert_eq!(o.offer(pending), Offered::StopAfter);
        o.unrefusable(false);
        assert!(!o.refused());
        assert_eq!(o.finish().expect("asked").exit(2).reason, ExitReason::WATCH);
    }

    #[test]
    fn a_group_joins_what_continues_and_cuts_at_its_width_a_gap_and_a_kind() {
        let (mut o, log) = watching(WatchSet::everything(AccessKinds::ALL));
        o.open(8);
        o.transfer(MemAccessKind::Store, 0x10, 0x100, None, &[1, 2, 3, 4]);
        assert!(log.is_empty(), "half a record is not a record");
        o.transfer(MemAccessKind::Store, 0x10, 0x104, None, &[5, 6, 7, 8]);
        o.transfer(MemAccessKind::Store, 0x10, 0x108, None, &[9, 9, 9, 9]);
        o.transfer(MemAccessKind::Store, 0x10, 0x200, None, &[7; 4]);
        o.transfer(MemAccessKind::Load, 0x10, 0x204, None, &[6; 4]);
        o.close(0x10, true);
        let seen: Vec<_> = log
            .take()
            .iter()
            .map(|a| (a.kind(), a.address(), a.bytes().to_vec()))
            .collect();
        assert_eq!(
            seen,
            [
                (
                    MemAccessKind::Store,
                    0x100,
                    [1, 2, 3, 4, 5, 6, 7, 8].to_vec()
                ),
                (MemAccessKind::Store, 0x108, [9; 4].to_vec()),
                (MemAccessKind::Store, 0x200, [7; 4].to_vec()),
                (MemAccessKind::Load, 0x204, [6; 4].to_vec()),
            ]
        );
        assert!(o.finish().is_none());
    }

    #[test]
    fn a_group_that_faults_reports_its_stores_and_not_its_loads() {
        let (mut o, log) = watching(WatchSet::everything(AccessKinds::ALL));
        o.open(8);
        o.transfer(MemAccessKind::Load, 0, 0x100, None, &[1; 4]);
        o.close(0, false);
        assert!(log.is_empty());
        o.open(8);
        o.transfer(MemAccessKind::Store, 0, 0x100, None, &[1; 4]);
        o.close(0, false);
        assert_eq!(log.take().len(), 1);
    }

    #[test]
    fn an_access_that_wraps_is_asked_about_as_two_pieces() {
        let mut set = WatchSet::new();
        set.watch(AccessKinds::STORE, 0u64..2);
        let (mut o, log) = watching(set);
        o.transfer(MemAccessKind::Store, 0, 0xffff_fffe, None, &[1, 2, 3, 4]);
        assert_eq!(log.take().len(), 1, "its last two bytes are at 0 and 1");
        o.transfer(MemAccessKind::Store, 0, 0xffff_fffc, None, &[1, 2, 3, 4]);
        assert!(log.is_empty(), "this one ends at the top");
    }
}
