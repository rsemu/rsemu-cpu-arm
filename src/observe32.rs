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

use alloc::boxed::Box;

use rsemu_core::exec::observe::{AccessWatch, MemAccess, MemAccessKind};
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
}

/// The watch a consumer attached, and what an interpreter keeps beside it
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
}

impl Observing {
    /// `watch`, with nothing under way; `None` for a set that arms nothing,
    /// which is no watch at all.
    pub(crate) fn new(watch: Option<AccessWatch>) -> Option<Box<Observing>> {
        let watch = watch.filter(|watch| !watch.set().is_empty())?;
        Some(Box::new(Observing {
            watch,
            stop: None,
            frame_pc: None,
            grouping: 0,
            cut: MemAccess::MAX_WIDTH as u8,
            held: None,
        }))
    }

    /// The attached watch.
    pub(crate) fn watch(&self) -> &AccessWatch {
        &self.watch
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
        let observing = Observing::new(Some(AccessWatch::new(set, log.clone())));
        (observing.expect("the set arms something"), log)
    }

    #[test]
    fn an_empty_set_is_no_watch() {
        let log = Arc::new(AccessLog::new());
        assert!(Observing::new(Some(AccessWatch::new(WatchSet::new(), log))).is_none());
        assert!(Observing::new(None).is_none());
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
