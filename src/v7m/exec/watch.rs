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

//!
//! # Stopping before
//!
//! A watch with a before-set has each access it covers offered to the
//! observer first ([`Exec::access_offer`]): on the long path, after the
//! instruction's alignment check and after the checks the core itself makes
//! of the address — the PPB's privilege rule, the security attribution, the
//! MPU — and before the bus is asked anything. An access one of those is
//! going to fault is not offered; it is made as it always was and takes its
//! fault. A bus error is the bus's answer to the access itself, so an
//! access that is going to take one is offered first.
//!
//! A refusal comes back up the instruction as an `Err`, the way a fault
//! does, and `Exec::take_trap` asks [`Exec::access_refusal`] before it
//! looks at what came up: the program counter goes back on the
//! instruction, `ITSTATE` has not advanced, the cycles the step charged
//! are taken back, and the stretch ends on
//! [`ExitReason::WATCH_BEFORE`](rsemu_core::exec::ExitReason::WATCH_BEFORE).
//! Until then every further access of the instruction fails the same way
//! without reaching the bus, so the forms that gather their faults and
//! carry on come to a stop as well.
//!
//! **What stands.** The accesses the instruction made before the refused
//! one, as on a fault part-way: the words `PUSH`, `STM`, `STRD` and `VSTM`
//! had stored, and the registers `POP`, `LDM` and `VLDM` had loaded. Every
//! form can be run again from there: a base register is written back after
//! the last access or restored (`Exec::block_transfer`,
//! [`Exec::access_written`]), `LDRD` writes its registers after both
//! loads, a store-exclusive is offered only when it is going to store and
//! leaves the monitor alone until it has.
//!
//! **An exception return** pops its frame as part of the instruction that
//! returns, and by then has deactivated the exception and changed stacks.
//! With a refusal possible the state is kept across it and put back
//! ([`Exec::exception_return_offered`]), so a refused return leaves the
//! handler exactly where it was, about to return.
//!
//! **What cannot be refused.** The frame an exception entry pushes — an
//! interrupt's between two instructions, a fault's, an `SVC`'s — and the
//! floating-point context a later instruction pushes for it lazily, whose
//! `LSPACT` is cleared before the first word. These are offered with
//! `PendingAccess::can_refuse` false, whatever the pass says, and a `Stop`
//! for one is a [`WATCH`](rsemu_core::exec::ExitReason::WATCH) exit once
//! the step is over.
//!
//! # The pass
//!
//! `ExitingCore::set_access_pass` suspends the refusable offers for one
//! instruction. A stretch that begins with one armed is cut to one step
//! ([`Exec::access_begin`]) by lowering its allowance, the rest put aside
//! and handed back when the stretch is over ([`Exec::access_finish`]) —
//! which is also where the pass is spent, when the step was an instruction
//! that retired or took its exception inside the guest. A `FAULT` or
//! `BREAKPOINT` exit, which leaves the core on the instruction, keeps it,
//! and so does a cycle asleep, locked up or held. An exception entry
//! spends it wherever it comes from, and so does the reset sequence.
//! Neither the step loop nor the step is asked anything for it.

use rsemu_core::exec::ExitReason;
use rsemu_core::exec::observe::{MemAccessKind, PendingAccess};
use rsemu_core::value::Endian;

use super::super::sys::in_ppb;
use super::{Access, Ex, Exec, Trap};
use crate::observe32::{Observing, Offered};

impl<'a> Exec<'a> {
    /// Lend this borrow the access watch a consumer attached, if there is
    /// one, and with one put every data access on the long path.
    #[inline(always)]
    pub(in super::super) fn set_access_watch(&mut self, access: Option<&'a mut Observing>) {
        if access.is_some() {
            self.sec_window = (0, 1 << 32);
            self.access = access;
            self.access_begin();
        }
    }
}

impl Exec<'_> {
    /// A stretch begins with something attached. With an access pass armed
    /// it is cut to one step, the rest of its allowance put aside until
    /// [`Exec::access_finish`] — which is how the pass comes to cover one
    /// instruction without the step loop or the step being asked about it
    /// ("The pass").
    #[cold]
    #[inline(never)]
    fn access_begin(&mut self) {
        let used = self.spent.wrapping_add(self.state.cycles);
        let flags = u8::from(self.state.asleep) | (u8::from(self.state.locked_up) << 1);
        let Some(access) = self.access.as_deref_mut() else {
            return;
        };
        if access.pass() {
            access.keep_room(self.room, flags);
            self.room = self.room.min(used.saturating_add(1));
        }
    }

    /// The key [`Observing::keep_base`] knows the instruction under way
    /// by: the cycle count it started on, which a step that completes
    /// moves on from.
    fn access_key(&self) -> u64 {
        self.state.cycles.wrapping_sub(self.used)
    }

    /// A load into the `PC` that has written `rn` back over `base` turned
    /// out to be an exception return's magic value: keep the base, so that
    /// a return refused one of its frame's words puts it back
    /// ([`Exec::exception_return_offered`]) and the instruction runs again
    /// from where it started. Called before the branch, so that the branch
    /// stays the tail call it is with nothing attached.
    #[cold]
    #[inline(never)]
    pub(super) fn access_written(&mut self, rn: u8, base: u32) {
        let key = self.access_key();
        if let Some(access) = self.access.as_deref_mut() {
            access.keep_base(key, rn & 0xf, base);
        }
    }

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

    /// A data access of `bytes` bytes at `addr` is about to be made —
    /// a store of `value`, in the core's byte order, or a load: offer it to
    /// the observer if the before-set covers it. `Err` is a refusal, to be
    /// handed up the instruction as a fault's would be.
    ///
    /// Also `Err`, without asking anybody, once an access of this
    /// instruction has been refused: nothing more of it reaches the bus.
    /// Inside a group nothing is offered here; whoever opened the group
    /// offers its records ([`Exec::access_offer_fp`]).
    #[cold]
    #[inline(never)]
    pub(super) fn access_offer(
        &mut self,
        kind: MemAccessKind,
        addr: u32,
        bytes: u32,
        value: u32,
        privileged: bool,
    ) -> Ex {
        let Some(access) = self.access.as_deref() else {
            return Ok(());
        };
        if access.refused() {
            return Err(Trap::UNDEFINED);
        }
        let bytes = bytes.clamp(1, 4);
        if access.grouped()
            || !access.wants_before(kind, addr, bytes)
            || !self.access_allowed(kind, addr, bytes, privileged)
        {
            return Ok(());
        }
        let little = self.cfg.endian == Endian::Little || in_ppb(addr);
        let (le, be) = (value.to_le_bytes(), value.to_be_bytes());
        let held = if little {
            &le[..bytes as usize]
        } else {
            &be[4 - bytes as usize..]
        };
        self.access_offer_record(kind, addr, held)
    }

    /// Whether the checks this core makes of a data access before it goes
    /// to the bus allow one of `bytes` bytes at `addr`: the PPB's privilege
    /// rule, the security attribution and the MPU, asked as
    /// `Exec::read_data` and `Exec::write_data` ask them and leaving no
    /// trace of having been asked.
    fn access_allowed(
        &mut self,
        kind: MemAccessKind,
        addr: u32,
        bytes: u32,
        privileged: bool,
    ) -> bool {
        let access = match kind {
            MemAccessKind::Store => Access::Write,
            _ => Access::Read,
        };
        if in_ppb(addr) {
            // A refusal there counts a bus fault; this one did not happen.
            let kept = (self.state.faults, self.state.last_fault);
            let allowed = self.check_ppb_privilege(addr, access, privileged).is_ok();
            (self.state.faults, self.state.last_fault) = kept;
            return allowed;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.sec_data(addr, bytes).is_err() {
            return false;
        }
        self.check_mpu(addr, bytes, access, privileged).is_ok()
    }

    /// Offer one record: `held` at `addr`, lowest address first — the bytes
    /// a store is about to write, or as many as a load is about to read.
    fn access_offer_record(&mut self, kind: MemAccessKind, addr: u32, held: &[u8]) -> Ex {
        let executing = u64::from(self.insn_addr);
        let Some(access) = self.access.as_deref_mut() else {
            return Ok(());
        };
        let pc = access.pc(executing);
        let at = u64::from(addr);
        let pending = match kind {
            MemAccessKind::Store => PendingAccess::store(pc, at, held),
            _ => PendingAccess::load(pc, at, held.len() as u8),
        };
        match access.offer(pending.with_physical(at)) {
            Offered::Make => Ok(()),
            // Unrefusable, and the observer wants the core stopped: the
            // stretch ends on this step, as for a stop asked after the fact.
            Offered::StopAfter => {
                self.room = 0;
                Ok(())
            }
            Offered::Refused => {
                // The stretch ends here whatever becomes of the `Err`.
                self.room = 0;
                Err(Trap::UNDEFINED)
            }
        }
    }

    /// Offer the record a group is about to make of `words` (one or two)
    /// single-precision registers from `s` at `addr`: a load of them, or
    /// the store of what they hold.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[cold]
    #[inline(never)]
    pub(super) fn access_offer_fp(
        &mut self,
        load: bool,
        s: u8,
        addr: u32,
        words: u8,
        privileged: bool,
    ) -> Ex {
        let kind = if load {
            MemAccessKind::Load
        } else {
            MemAccessKind::Store
        };
        let Some(access) = self.access.as_deref() else {
            return Ok(());
        };
        if access.refused() {
            return Err(Trap::UNDEFINED);
        }
        let words = words.clamp(1, 2);
        if !access.wants_before(kind, addr, u32::from(words) * 4) {
            return Ok(());
        }
        let mut held = [0u8; 8];
        for k in 0..words {
            let at = addr.wrapping_add(u32::from(k) * 4);
            if !self.access_allowed(kind, at, 4, privileged) {
                return Ok(());
            }
            let value = self.state.fp.s(s.wrapping_add(k));
            let word = if self.cfg.endian == Endian::Little || in_ppb(at) {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            };
            held[usize::from(k) * 4..][..4].copy_from_slice(&word);
        }
        self.access_offer_record(kind, addr, &held[..usize::from(words) * 4])
    }

    /// The instruction came back with a fault: whether that was a refusal,
    /// and if it was, the whole of what a refusal does.
    ///
    /// The program counter goes back on the instruction, as for a fault
    /// that leaves the core; the cycles the step charged are taken back,
    /// so the core stands on the boundary before the instruction in time as
    /// well; and the stretch ends on
    /// [`WATCH_BEFORE`](rsemu_core::exec::ExitReason::WATCH_BEFORE). The
    /// cycles a SysTick register read of the instruction has already shown
    /// the counter are the one thing kept: that read was made, and stands.
    #[cold]
    #[inline(never)]
    pub(super) fn access_refusal(&mut self, return_address: u32) -> bool {
        let Some(stop) = self.access.as_deref_mut().and_then(Observing::take_refused) else {
            return false;
        };
        self.state.r[15] = return_address;
        self.branched = true;
        let back = self.used - self.counted;
        self.state.cycles = self.state.cycles.wrapping_sub(back);
        self.used = self.counted;
        let exit = stop.exit_before(self.insn_len(stop.pc as u32));
        self.raise_exit(exit);
        true
    }

    /// [`Exec::exception_return_from`] with a watch attached: when an access of
    /// it can be refused, keep the state and put it back if one is.
    ///
    /// The return mutates before it reads and gathers what it cannot read
    /// into a fault on the frame, so a refused word leaves it part-way
    /// through or on its way into a handler. Both are undone here, with
    /// the cycles the return charged, and the refusal handed up.
    #[cold]
    #[inline(never)]
    pub(super) fn exception_return_offered(&mut self, magic: u32) -> Ex {
        if !self.access.as_deref().is_some_and(Observing::refusing) {
            return self.exception_return_made(magic);
        }
        // The base a `POP` or a load into the PC wrote back before it got
        // here goes back on top of the state kept: that state is from after
        // the write-back.
        let key = self.access_key();
        let written = self
            .access
            .as_deref_mut()
            .and_then(|access| access.take_base(key));
        let kept = (self.state.clone(), self.used, self.counted);
        let out = self.exception_return_made(magic);
        if self.access.as_deref().is_some_and(Observing::refused) {
            *self.state = kept.0;
            (self.used, self.counted) = (kept.1, kept.2);
            if let Some((rn, base)) = written {
                self.state.r[usize::from(rn)] = base;
            }
            return Err(Trap::UNDEFINED);
        }
        out
    }

    /// What is offered from here on cannot be refused (`true`), or can
    /// again: around a frame the core pushes for itself.
    #[cold]
    #[inline(never)]
    pub(super) fn access_unrefusable(&mut self, on: bool) {
        if let Some(access) = self.access.as_deref_mut() {
            access.unrefusable(on);
        }
    }

    /// An exception entry is over: its frame is pushed, and it has spent an
    /// armed pass.
    #[cold]
    #[inline(never)]
    pub(super) fn access_delivered(&mut self) {
        if let Some(access) = self.access.as_deref_mut() {
            access.unrefusable(false);
            access.set_pass(false);
        }
    }

    /// The pass is spent, if one was armed.
    #[cold]
    #[inline(never)]
    pub(super) fn access_pass_spent(&mut self) {
        if let Some(access) = self.access.as_deref_mut() {
            access.set_pass(false);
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
        // The one step of a stretch an access pass cut short has been
        // made, or was not: a cycle held. The pass is spent by an
        // instruction that retired or took its exception in the guest, and
        // kept by one that left the core standing on it and by a cycle
        // asleep or locked up; an exception entry and the reset sequence
        // spent it themselves. And the stretch has its allowance back,
        // unless something has ended it for good.
        if let Some((room, flags)) = self.access.as_deref_mut().and_then(Observing::take_room) {
            let stayed = self.exit.as_ref().is_some_and(|exit| {
                exit.reason == ExitReason::FAULT || exit.reason == ExitReason::BREAKPOINT
            });
            let idle =
                (flags & 1 != 0 && self.state.asleep) || (flags & 2 != 0 && self.state.locked_up);
            if self.used > 0 && !stayed && !idle {
                self.access_pass_spent();
            }
            if self.room != 0 {
                self.room = room;
            }
        }
        // A refusal nothing unwound would be a form that swallowed the
        // `Err`: none does, and if one ever did, the core at least stops.
        let swallowed = self.access.as_deref_mut().and_then(Observing::take_refused);
        debug_assert!(swallowed.is_none(), "a refused access was not unwound");
        let stop = self
            .access
            .as_deref_mut()
            .and_then(|access| access.finish())
            .or(swallowed);
        if let Some(stop) = stop
            && self.exit.is_none()
        {
            self.exit = Some(stop.exit(self.insn_len(stop.pc as u32)));
        }
    }
}
