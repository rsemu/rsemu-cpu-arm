//! Showing an observer the guest's own memory accesses (`core::exec::observe`)
//! on the M profile.
//!
//! The contract is `rsemu_core::exec::observe`'s; this file is how the
//! M-profile interpreter keeps it, and `docs/cpu/arm.md` ("Observing memory
//! accesses on the 32-bit cores") says what a consumer sees.
//!
//! # Where the report is made, and what it costs with nothing attached
//!
//! Every data access of this core — an instruction's operands, the frame an
//! exception entry pushes and the one its return pops, the lazily preserved
//! floating-point context, `VLSTM` and `VLLDM` — comes through
//! `Exec::load_value` or `Exec::store_value`, and neither an instruction
//! fetch nor a vector read does. Those two already split into the short
//! access nearly every load and store is and the long one
//! (`Exec::read_mem_checked`, `Exec::write_mem_checked`) for everything the
//! core has something of its own to say about, and they choose with
//! `Exec::plain`.
//!
//! An attached watch widens the window `plain` already tests — the one the
//! security attribution and the Cortex-M7 data cache keep for the long path
//! (`Exec::slow_window`) — to the whole address space, so every access takes
//! the long path, and the long path is where the report is made. **The short
//! path is the code it was**: a core nothing is attached to executes no
//! instruction it did not execute before, and the long path gains one test
//! of a field. The two paths charge the same cycles and issue the same bus
//! accesses, so a watch changes nothing the guest can see.
//!
//! # What a record is here
//!
//! * One per register: a word for each register of `PUSH`, `POP`, `LDM` and
//!   `STM`, of `LDRD` and `STRD`, of an exception frame, and of each
//!   single-precision register of `VPUSH`/`VLDM`/`VSTM` and of the
//!   floating-point context; eight bytes for a double-precision one, which
//!   the interpreter moves as two words (`Exec::access_grouped`).
//! * `MemAccess::address` is the address the instruction issued. A store
//!   to a bit-band alias is a store to the alias, which is also what the
//!   hardware's own comparators see: the bit-band wrapper is downstream of
//!   them. An access to the System Control Space is reported like any other.
//! * `MemAccess::physical` is the same address: there is no translation.
//! * `MemAccess::pc` is the instruction executing. For the frame an
//!   exception pushes between two instructions it is the instruction that
//!   was interrupted — the return address; for a fault's, an `SVC`'s and the
//!   frame an exception return pops it is the instruction that did it.
//! * The bytes are memory's: big-endian order on a part built big-endian,
//!   except in the Private Peripheral Bus, which is little-endian on every
//!   part (DDI 0403E.e A3.2).
//! * An unaligned store that faults after some of its bytes are written is
//!   reported as wide as what was written; a load that faults is not
//!   reported.
//!
//! There is no place in a `MemAccess` for the security state an access was
//! made in. The watch is matched on the address alone, in both states.
//!
//! # Stopping
//!
//! The first access of a step whose observer answers
//! [`Verdict::Stop`](rsemu_core::exec::observe::Verdict::Stop) is remembered
//! and the stretch's allowance is lowered to nothing, which is the test the
//! loop already makes at every boundary (`Exec::raise_exit`); the step runs
//! to its end and [`Exec::take_exit`] then raises
//! [`ExitReason::WATCH`](rsemu_core::exec::ExitReason::WATCH) — unless the
//! step left the core some other way (a fault the exit mask names), in which
//! case that exit stands and the request is dropped.
//!
//! An exception this core delivers inside the guest is not "some other way":
//! the frame it pushes is itself the access, so a step that ends in an
//! exception entry — a fault's, an interrupt's — still stops, with the
//! handler's first instruction next.

use rsemu_core::exec::observe::MemAccessKind;
use rsemu_core::value::Endian;

use super::super::sys::in_ppb;
#[cfg(feature = "cpu-arm-v7m-fp")]
use super::Ex;
use super::Exec;
use crate::observe32::Observing;

impl<'a> Exec<'a> {
    /// Lend this borrow the access watch a consumer attached, if there is
    /// one, and with one put every data access on the long path.
    #[inline(always)]
    pub(in super::super) fn set_access_watch(&mut self, access: Option<&'a mut Observing>) {
        if access.is_some() {
            self.sec_window = (0, 1 << 32);
            self.access = access;
        }
    }
}

impl Exec<'_> {
    /// The data addresses, as `(first, length)`, that cannot take the short
    /// load and store paths (`Exec::plain`): every one of them while a watch
    /// is attached, and otherwise what the state says
    /// (`State::slow_window`).
    pub(super) fn slow_window(&mut self) -> (u32, u64) {
        if self.access.is_some() {
            return (0, 1 << 32);
        }
        self.state.slow_window()
    }

    /// A data access of `bytes` bytes at `addr` has happened, and moved
    /// `value` in the core's byte order: report it.
    #[cold]
    #[inline(never)]
    pub(super) fn access_report(&mut self, kind: MemAccessKind, addr: u32, bytes: u32, value: u32) {
        let executing = u64::from(self.insn_addr);
        let little = self.cfg.endian == Endian::Little || in_ppb(addr);
        let Some(access) = self.access.as_deref_mut() else {
            return;
        };
        let bytes = bytes.clamp(1, 4) as usize;
        // Lowest address first: the low `bytes` bytes of the value, in the
        // order the part keeps them in memory.
        let le = value.to_le_bytes();
        let be = value.to_be_bytes();
        let held = if little {
            &le[..bytes]
        } else {
            &be[4 - bytes..]
        };
        let pc = access.pc(executing);
        if access.transfer(kind, pc, addr, Some(u64::from(addr)), held) {
            self.room = 0;
        }
    }

    /// The first `written` bytes of a store of `value` at `addr`, made a
    /// byte at a time, are in memory and the next one faulted: report what
    /// memory holds.
    #[cold]
    #[inline(never)]
    pub(super) fn access_report_partial(
        &mut self,
        addr: u32,
        bytes: u32,
        written: u32,
        value: u32,
    ) {
        let executing = u64::from(self.insn_addr);
        let little = self.cfg.endian == Endian::Little;
        let Some(access) = self.access.as_deref_mut() else {
            return;
        };
        let bytes = bytes.clamp(1, 4) as usize;
        let written = (written as usize).min(bytes);
        if written == 0 {
            return;
        }
        let le = value.to_le_bytes();
        let be = value.to_be_bytes();
        let held = if little {
            &le[..written]
        } else {
            &be[4 - bytes..4 - bytes + written]
        };
        let pc = access.pc(executing);
        if access.transfer(MemAccessKind::Store, pc, addr, Some(u64::from(addr)), held) {
            self.room = 0;
        }
    }

    /// Make the word transfers `access` issues records of up to `cut`
    /// bytes: a double-precision register, which this core moves as two
    /// words, is one record of eight.
    ///
    /// Only called with a watch attached — the caller tests, so that a core
    /// with none runs the transfers and nothing else. When `access` faults
    /// part-way the stores it had gathered are reported, because memory
    /// holds them, and the loads are not.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[cold]
    #[inline(never)]
    pub(super) fn access_grouped(&mut self, cut: u8, access: impl FnOnce(&mut Self) -> Ex) -> Ex {
        if let Some(observing) = self.access.as_deref_mut() {
            observing.open(cut);
        }
        let out = access(self);
        self.access_group_close(out.is_ok());
        out
    }

    /// Close the group [`Exec::access_grouped`] opened.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn access_group_close(&mut self, completed: bool) {
        let executing = u64::from(self.insn_addr);
        if let Some(access) = self.access.as_deref_mut() {
            let pc = access.pc(executing);
            if access.close(pc, completed) {
                self.room = 0;
            }
        }
    }

    /// The exception entry about to be made happens between two
    /// instructions, with the one at `pc` next: its frame's records name
    /// that instruction. `None` once the entry is over.
    #[inline]
    pub(super) fn access_between(&mut self, pc: Option<u32>) {
        if let Some(access) = self.access.as_deref_mut() {
            access.set_frame_pc(pc.map(u64::from));
        }
    }

    /// The stretch is over: make the exit it ends on
    /// [`ExitReason::WATCH`](rsemu_core::exec::ExitReason::WATCH) when an
    /// observer asked for it and nothing else is leaving the core.
    ///
    /// A stop ends the stretch on the step that asked
    /// (`Exec::access_report`), so the step this is called after is that
    /// one. [`Exit::pc`](rsemu_core::exec::Exit::pc) and its `len` name the
    /// instruction the access was reported for, and the core is wherever the
    /// step left it.
    #[cold]
    #[inline(never)]
    pub(super) fn access_finish(&mut self) {
        let stop = self
            .access
            .as_deref_mut()
            .and_then(|access| access.finish());
        if let Some(stop) = stop
            && self.exit.is_none()
        {
            self.exit = Some(stop.exit(self.insn_len(stop.pc as u32)));
        }
    }
}
