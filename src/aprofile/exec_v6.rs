//! The interpreter for the A32 instructions ARMv6, ARMv6K, v6T2 and ARMv7
//! added.
//!
//! A child of `exec` so it can reach [`Exec`]'s private state; split out only
//! because the parent was long enough already. Only [`super::super::isa_v6`]
//! produces the variants handled here, and it produces them only for a part
//! that has them, so nothing in this file asks which architecture it is on.
//!
//! # Sources
//!
//! ARM DDI 0406C: A8.8's per-instruction pseudocode for every operation
//! here; A3.4 for the exclusive monitors; B1.3 for the `CPSR` writes `CPS`
//! and `RFE` make; B1.8's "Wait For Event and Send Event" for `WFE`, `SEV`
//! and the event register; B9.3's `CPS`, `RFE` and `SRS` pages. No emulator source of any licence was
//! consulted (`ROADMAP.md` §1).

use rsemu_core::space::MonitorSlot;
use rsemu_core::value::{Endian, Width};

use super::super::cp::{AccessKind, Fault};
use super::super::isa::{BarrierKind, BitfieldOp, Decoded, ExSize, HintOp, Index, Insn};
use super::super::media;
use super::super::{Mode, psr};
use super::{Abort, Ex, ExclusiveRead, Exec};

impl Exec<'_> {
    /// Execute one of the instructions this module owns.
    #[allow(clippy::too_many_lines)] // One arm per variant, as in `execute_arm`.
    pub(super) fn execute_v6(&mut self, decoded: Decoded) -> Ex {
        match decoded.insn {
            Insn::Parallel { op, rd, rn, rm } => {
                let (value, ge) = media::parallel(op, self.reg(rn), self.reg(rm));
                self.set_reg(rd, value);
                if let Some(ge) = ge {
                    self.set_ge(ge);
                }
            }
            Insn::Extend {
                signed,
                size,
                rd,
                rn,
                rm,
                rotate,
            } => {
                let addend = rn.map_or(0, |rn| self.reg(rn));
                let value =
                    media::extend(size, signed, addend, self.reg(rm), u32::from(rotate) * 8);
                self.set_reg(rd, value);
            }
            Insn::Crc32 {
                castagnoli,
                size,
                rd,
                rn,
                rm,
            } => {
                let value = crate::crypto::crc32(
                    self.reg(rn),
                    u64::from(self.reg(rm)),
                    1 << size,
                    castagnoli,
                );
                self.set_reg(rd, value);
            }
            Insn::Sel { rd, rn, rm } => {
                let ge = ((self.state.regs.cpsr & psr::GE) >> 16) as u8;
                let value = media::select(ge, self.reg(rn), self.reg(rm));
                self.set_reg(rd, value);
            }
            Insn::Saturate {
                unsigned,
                bits,
                rd,
                rn,
                asr,
                amount,
            } => {
                let source = self.reg(rn);
                // `ASR #0` encodes `ASR #32`; an arithmetic shift by 31 fills
                // with the sign exactly as 32 would.
                let operand = match (asr, amount) {
                    (false, n) => (source << n) as i32,
                    (true, 0) => (source as i32) >> 31,
                    (true, n) => (source as i32) >> n,
                };
                let (value, saturated) = if unsigned {
                    media::unsigned_sat(i64::from(operand), u32::from(bits))
                } else {
                    let (v, q) = media::signed_sat(i64::from(operand), u32::from(bits));
                    (v as u32, q)
                };
                self.set_reg(rd, value);
                if saturated {
                    self.set_flag(psr::Q, true);
                }
            }
            Insn::Saturate16 {
                unsigned,
                bits,
                rd,
                rn,
            } => {
                let (value, saturated) = media::saturate16(self.reg(rn), u32::from(bits), unsigned);
                self.set_reg(rd, value);
                if saturated {
                    self.set_flag(psr::Q, true);
                }
            }
            Insn::Pack {
                tb,
                rd,
                rn,
                rm,
                amount,
            } => {
                let value = media::pack(tb, self.reg(rn), self.reg(rm), u32::from(amount));
                self.set_reg(rd, value);
            }
            Insn::Reverse { op, rd, rm } => {
                let value = op.apply(self.reg(rm));
                self.set_reg(rd, value);
            }
            Insn::DualMul {
                sub,
                exchange,
                rd,
                rn,
                rm,
                ra,
            } => {
                self.cycle(1);
                let mut sum = media::dual_sum(self.reg(rn), self.reg(rm), exchange, sub);
                if let Some(ra) = ra {
                    sum += i64::from(self.reg(ra) as i32);
                }
                // `Q` records that the true sum did not fit (A8.8, `SMLAD`); the
                // register gets the low word either way.
                if sum != i64::from(sum as i32) {
                    self.set_flag(psr::Q, true);
                }
                self.set_reg(rd, sum as u32);
            }
            Insn::DualMulLong {
                sub,
                exchange,
                rdhi,
                rdlo,
                rn,
                rm,
            } => {
                self.cycle(2);
                let product = media::dual_sum(self.reg(rn), self.reg(rm), exchange, sub);
                let acc = ((u64::from(self.reg(rdhi)) << 32) | u64::from(self.reg(rdlo))) as i64;
                let result = acc.wrapping_add(product) as u64;
                self.set_reg(rdlo, result as u32);
                self.set_reg(rdhi, (result >> 32) as u32);
            }
            Insn::MulHigh {
                sub,
                round,
                rd,
                rn,
                rm,
                ra,
            } => {
                self.cycle(if ra.is_some() { 2 } else { 1 });
                let acc = ra.map_or(0, |r| self.reg(r));
                self.set_reg(
                    rd,
                    media::high_product(self.reg(rn), self.reg(rm), acc, sub, round),
                );
            }
            Insn::Usad8 { rd, rn, rm, ra } => {
                let sum = media::usad8(self.reg(rn), self.reg(rm));
                let acc = ra.map_or(0, |ra| self.reg(ra));
                self.set_reg(rd, acc.wrapping_add(sum));
            }
            Insn::Umaal { rdhi, rdlo, rn, rm } => {
                self.cycle(2);
                let result =
                    media::umaal(self.reg(rn), self.reg(rm), self.reg(rdlo), self.reg(rdhi));
                self.set_reg(rdlo, result as u32);
                self.set_reg(rdhi, (result >> 32) as u32);
            }
            Insn::Mls { rd, rn, rm, ra } => {
                let b = self.reg(rm);
                self.cycle(Exec::multiply_cycles(b, true) + 1);
                let value = self.reg(ra).wrapping_sub(self.reg(rn).wrapping_mul(b));
                self.set_reg(rd, value);
            }
            Insn::Divide { signed, rd, rn, rm } => {
                // A divider retires a few bits per cycle; the exact count is
                // the part's, and a flat charge keeps the model honest about
                // not knowing it.
                self.cycle(4);
                let (n, m) = (self.reg(rn), self.reg(rm));
                // Division by zero returns zero in the A profile (A8.8's
                // `SDIV` and `UDIV` pages); `INT_MIN / -1` wraps to `INT_MIN`.
                let value = match (signed, m) {
                    (_, 0) => 0,
                    (true, _) => (n as i32).wrapping_div(m as i32) as u32,
                    (false, _) => n / m,
                };
                self.set_reg(rd, value);
            }
            Insn::MovWide { top, rd, imm } => {
                let value = if top {
                    (self.reg(rd) & 0xffff) | (u32::from(imm) << 16)
                } else {
                    u32::from(imm)
                };
                self.set_reg(rd, value);
            }
            Insn::Bitfield {
                op,
                rd,
                rn,
                lsb,
                width,
            } => {
                let (lsb, width) = (u32::from(lsb), u32::from(width));
                let low_mask = if width == 32 {
                    u32::MAX
                } else {
                    (1u32 << width) - 1
                };
                let value = match op {
                    BitfieldOp::Bfc => self.reg(rd) & !(low_mask << lsb),
                    BitfieldOp::Bfi => {
                        let mask = low_mask << lsb;
                        (self.reg(rd) & !mask) | ((self.reg(rn) << lsb) & mask)
                    }
                    BitfieldOp::Ubfx => (self.reg(rn) >> lsb) & low_mask,
                    // Move the field's top bit to bit 31, then shift back
                    // arithmetically. Decode guaranteed `lsb + width <= 32`.
                    BitfieldOp::Sbfx => {
                        (((self.reg(rn) << (32 - lsb - width)) as i32) >> (32 - width)) as u32
                    }
                };
                self.set_reg(rd, value);
            }
            Insn::Cps {
                enable,
                a,
                i,
                f,
                mode,
            } => self.change_processor_state(enable, a, i, f, mode),
            Insn::Setend { big } => self.set_flag(psr::E, big),
            Insn::Srs {
                before,
                up,
                writeback,
                mode,
            } => return self.store_return_state(before, up, writeback, mode),
            Insn::Rfe {
                before,
                up,
                writeback,
                rn,
            } => return self.return_from_exception_rfe(before, up, writeback, rn),
            Insn::LoadExclusive {
                size,
                rt,
                rt2,
                rn,
                imm,
            } => return self.load_exclusive(size, rt, rt2, rn, imm),
            Insn::StoreExclusive {
                size,
                rd,
                rt,
                rt2,
                rn,
                imm,
            } => {
                return self.store_exclusive(size, rd, rt, rt2, rn, imm);
            }
            Insn::AcquireRelease {
                load,
                exclusive,
                size,
                rd,
                rt,
                rt2,
                rn,
            } => {
                // DDI 0487, AArch32 Load-Acquire and Store-Release. Preserve
                // ordering even on a weakly ordered host. Reuse the existing
                // monitor and guarded commit for the exclusive forms only.
                use rsemu_core::sync::{Ordering, fence};
                if !load {
                    fence(Ordering::SeqCst);
                }
                if exclusive {
                    if load {
                        self.load_exclusive(size, rt, rt2, rn, 0)?;
                    } else {
                        self.store_exclusive(size, rd, rt, rt2, rn, 0)?;
                    }
                } else {
                    self.ordered_transfer(load, size, rt, rn)?;
                }
                // Also order a release against a later acquire (RCsc).
                fence(Ordering::SeqCst);
            }
            Insn::TableBranch { half, rn, rm } => return self.table_branch(half, rn, rm),
            Insn::LoadStoreDual {
                load,
                rt,
                rt2,
                rn,
                up,
                index,
                imm,
            } => return self.load_store_dual(load, rt, rt2, rn, up, index, imm),
            Insn::Clrex => self.state.clear_exclusive(self.slot),
            Insn::Hint { op } => self.hint(op),
            // DDI 0406C A3.8. Another host thread can observe guest
            // RAM. As on A64, conservatively implement every data
            // barrier scope as a full fence, including store-to-load
            // ordering. ISB needs no data fence. The interpreter
            // fetches the next instruction afresh.
            Insn::Barrier { kind, .. } => match kind {
                BarrierKind::Dmb | BarrierKind::Dsb => {
                    use rsemu_core::sync::{Ordering, fence};
                    fence(Ordering::SeqCst);
                }
                BarrierKind::Isb => {}
            },
            // Preload hints with no architectural effect, like `PLD`.
            Insn::Pli { .. } | Insn::Pldw { .. } => {}
            // Monitor mode is not modelled (there is no Secure Monitor to
            // enter), so `SMC` cannot do what it names. Undefined rather than
            // a silent no-op: a guest that calls firmware and carries on as
            // if it had answered is harder to debug than one that traps.
            Insn::Smc { .. } => self.undefined_instruction(),
            Insn::Bxj { rm } => {
                let target = self.reg(rm);
                self.branch_exchange(target);
            }
            // Every ARMv5 variant is handled by `execute_arm` and never gets
            // here.
            _ => self.undefined_instruction(),
        }
        Ok(())
    }

    /// Overwrite `CPSR.GE`.
    fn set_ge(&mut self, ge: u8) {
        self.state.regs.cpsr = (self.state.regs.cpsr & !psr::GE) | (u32::from(ge & 0xf) << 16);
    }

    /// `CPS`: privileged only, and a no-op in User mode rather than an
    /// exception (B9.3, `CPS`).
    fn change_processor_state(
        &mut self,
        enable: Option<bool>,
        a: bool,
        i: bool,
        f: bool,
        mode: Option<u8>,
    ) {
        if !self.privileged() {
            return;
        }
        let mut cpsr = self.state.regs.cpsr;
        if let Some(enable) = enable {
            let mut mask = 0;
            if a {
                mask |= psr::A;
            }
            if i {
                mask |= psr::I;
            }
            if f {
                mask |= psr::F;
            }
            if enable {
                cpsr &= !mask;
            } else {
                cpsr |= mask;
            }
        }
        if let Some(mode) = mode {
            // A mode the part does not have is UNPREDICTABLE; keeping the
            // current one is the answer that cannot bank registers into a
            // mode that does not exist. That includes Monitor, which this
            // core does not model.
            if Mode(mode).is_defined() {
                cpsr = (cpsr & !psr::MODE) | u32::from(mode & 0x1f);
            }
        }
        self.state.regs.write_cpsr(cpsr);
    }

    /// `SRS`: store this mode's `LR` and `SPSR` on `mode`'s stack
    /// (B9.3, `SRS`).
    fn store_return_state(&mut self, before: bool, up: bool, writeback: bool, mode: u8) -> Ex {
        let target = Mode(mode);
        // UNPREDICTABLE in User and System (which have no SPSR to store) and
        // for a mode the part lacks. Undefined is the reading that cannot
        // store garbage onto somebody's stack.
        if !self.privileged() || self.state.regs.spsr().is_none() || !target.is_defined() {
            self.undefined_instruction();
            return Ok(());
        }
        let base = self.state.regs.reg_in_mode(target, 13);
        let mut address = if up { base } else { base.wrapping_sub(8) };
        if before == up {
            address = address.wrapping_add(4);
        }
        Exec::require_alignment(address, 4, AccessKind::Write)?;
        let lr = self.reg(14);
        let spsr = self.state.regs.spsr().unwrap_or(0);
        let privileged = self.privileged();
        self.store(address, Width::U32, lr, privileged)?;
        self.store(address.wrapping_add(4), Width::U32, spsr, privileged)?;
        if writeback {
            let new = if up {
                base.wrapping_add(8)
            } else {
                base.wrapping_sub(8)
            };
            self.state.regs.set_reg_in_mode(target, 13, new);
        }
        Ok(())
    }

    /// `RFE`: load `PC` and `CPSR` from memory — an exception return
    /// (B9.3, `RFE`).
    fn return_from_exception_rfe(&mut self, before: bool, up: bool, writeback: bool, rn: u8) -> Ex {
        if !self.privileged() {
            // UNPREDICTABLE in User mode.
            self.undefined_instruction();
            return Ok(());
        }
        let base = self.reg(rn);
        let mut address = if up { base } else { base.wrapping_sub(8) };
        if before == up {
            address = address.wrapping_add(4);
        }
        Exec::require_alignment(address, 4, AccessKind::Read)?;
        let privileged = self.privileged();
        let pc = self.load(address, Width::U32, privileged)?;
        let cpsr = self.load(address.wrapping_add(4), Width::U32, privileged)?;
        self.cycle(1);
        if writeback {
            let new = if up {
                base.wrapping_add(8)
            } else {
                base.wrapping_sub(8)
            };
            self.set_reg(rn, new);
        }
        // `CPSRWriteByInstr(value, '1111', TRUE)`: every field, including the
        // execution state, then `BranchWritePC` in the state just restored.
        self.state.regs.write_cpsr(cpsr);
        self.it_done = true;
        self.exception_returned();
        self.state.regs.r[15] = if self.flag(psr::T) { pc & !1 } else { pc & !3 };
        self.branched = true;
        self.cycle(2);
        Ok(())
    }

    /// The bookkeeping every exception return shares on ARMv6 and later.
    ///
    /// The local monitor is cleared (see [`super::super::monitor`]), and the
    /// event register is set so that a `WFE` issued after an interrupt
    /// handler already did the work it was about to wait for returns at
    /// once instead of sleeping on an event that has been and gone.
    pub(super) fn exception_returned(&mut self) {
        self.state.clear_exclusive(self.slot);
        self.state.event = true;
    }

    /// Plain LDA/STL require natural alignment even with SCTLR.A clear.
    fn ordered_transfer(&mut self, load: bool, size: ExSize, rt: u8, rn: u8) -> Ex {
        let address = self.reg(rn);
        let privileged = self.privileged();
        let width = match size {
            ExSize::Byte => Width::U8,
            ExSize::Half => Width::U16,
            ExSize::Word => Width::U32,
            ExSize::Double => {
                self.undefined_instruction();
                return Ok(());
            }
        };
        if load {
            Exec::require_alignment(address, size.bytes(), AccessKind::Read)?;
            let value = self.load(address, width, privileged)?;
            self.cycle(1);
            self.set_reg(rt, value);
        } else {
            Exec::require_alignment(address, size.bytes(), AccessKind::Write)?;
            self.store(
                address,
                width,
                self.reg(rt) & width.mask() as u32,
                privileged,
            )?;
        }
        Ok(())
    }

    /// Translate an exclusive's address, for the monitor's tag. The access
    /// itself goes through `load`/`store`, whose TLB lookup then hits.
    fn exclusive_pa(&mut self, va: u32, bytes: u32, kind: AccessKind) -> Ex<u32> {
        Exec::require_alignment(va, bytes, kind)?;
        let privileged = self.privileged();
        self.translate(va, kind, privileged)
    }

    /// Whether a doubleword exclusive's register pair is one A32 cannot
    /// encode sensibly: an odd or `R14` first register is UNPREDICTABLE there,
    /// as for `LDRD`. T32 names both registers and has no such rule.
    fn bad_a32_pair(&self, size: ExSize, rt: u8) -> bool {
        size == ExSize::Double && !self.flag(psr::T) && (rt & 1 != 0 || rt == 14)
    }

    /// `LDREX`, `LDREXB`, `LDREXH`, `LDREXD` (A8.8's `LDREX*` pages).
    ///
    /// # Under the bus lock, and mark-then-read
    ///
    /// A load-exclusive marks *and* reads, and on hardware the two are one
    /// coherent access. Here they are two acts, and a sibling's store can
    /// land between them unless both are ordered against it:
    ///
    /// * the global marks are taken **before** the read, so a store that
    ///   lands after the read finds a live mark and breaks it. Read first, a
    ///   store between the read and the mark broke nothing, and the
    ///   store-exclusive wrote a value derived from what that store
    ///   overwrote;
    /// * the space's [`BusLock`](rsemu_core::space::BusLock) is held across
    ///   both, because a sibling's store-exclusive holds it from its check to
    ///   its write: without it this read could fall inside that window and
    ///   return the value the sibling is about to replace.
    ///
    /// The a64 core's load-exclusive is built the same way and says why at
    /// more length (`a64::exec`, `Exec::reserve_then_read`).
    ///
    /// A read that aborts leaves the space's monitor cleared, which the
    /// architecture permits (a store-exclusive may fail for IMPLEMENTATION
    /// DEFINED reasons, DDI 0406C A3.4.5).
    fn load_exclusive(&mut self, size: ExSize, rt: u8, rt2: u8, rn: u8, imm: u16) -> Ex {
        if self.bad_a32_pair(size, rt) {
            self.undefined_instruction();
            return Ok(());
        }
        let address = self.reg(rn).wrapping_add(u32::from(imm));
        let _bus = self.lock_bus();
        let pa = self.exclusive_pa(address, size.bytes(), AccessKind::Read)?;
        if let Some(slot) = self.slot {
            slot.reserve(u64::from(pa));
        }
        if let Some(global) = self.global {
            global.mark(self.cfg.requester, u64::from(pa), size.bytes());
        }
        let (low, high) = match self.load_exclusive_value(size, address) {
            Ok(values) => values,
            Err(abort) => {
                if let Some(slot) = self.slot {
                    slot.clear();
                }
                return Err(abort);
            }
        };
        self.cycle(1);
        self.state.monitor.mark(pa);
        self.state.exclusive_read = Some(ExclusiveRead {
            pa,
            size,
            low,
            high,
        });
        self.set_reg(rt, low);
        if size == ExSize::Double {
            self.set_reg(rt2, high);
        }
        Ok(())
    }

    /// The read half of a load-exclusive: one register's value, or two.
    fn load_exclusive_value(&mut self, size: ExSize, address: u32) -> Ex<(u32, u32)> {
        let privileged = self.privileged();
        Ok(match size {
            ExSize::Byte => (self.load(address, Width::U8, privileged)?, 0),
            ExSize::Half => (self.load(address, Width::U16, privileged)?, 0),
            ExSize::Word => (self.load(address, Width::U32, privileged)?, 0),
            ExSize::Double => (
                self.load(address, Width::U32, privileged)?,
                self.load(address.wrapping_add(4), Width::U32, privileged)?,
            ),
        })
    }

    /// `STREX`, `STREXB`, `STREXH`, `STREXD` (A8.8's `STREX*` pages).
    ///
    /// # Check and store are one transaction
    ///
    /// The bus lock orders store-exclusives against each other. Ordinary
    /// stores can bypass the bus lock, including the plain halfword store
    /// Linux uses to release an ARM ticket lock. For plain RAM, the space
    /// rechecks this CPU's reservation and the original bytes under the
    /// same guard as ordinary value stores by other registered CPUs.
    /// A same-value store still invalidates the reservation.
    fn store_exclusive(&mut self, size: ExSize, rd: u8, rt: u8, rt2: u8, rn: u8, imm: u16) -> Ex {
        if self.bad_a32_pair(size, rt) {
            self.undefined_instruction();
            return Ok(());
        }
        let address = self.reg(rn).wrapping_add(u32::from(imm));
        let _bus = self.lock_bus();
        // Translation and its faults come first, pass or fail: the
        // pseudocode's `ExclusiveMonitorsPass` translates before it looks at
        // either monitor.
        let pa = self.exclusive_pa(address, size.bytes(), AccessKind::Write)?;
        // One that is going to store is offered to an attached watch here,
        // before either monitor has been asked anything it cannot be asked
        // twice (`watch`, "Stopping before").
        if self.observe.is_some() {
            self.offer_exclusive(address, pa, size, (rt, rt2))?;
        }
        let passed = self.state.monitor.covers(pa)
            && self.slot.is_none_or(MonitorSlot::holds)
            && self.global.is_none_or(|global| {
                global.store_exclusive(self.cfg.requester, u64::from(pa), size.bytes())
            });
        // A store-exclusive always leaves the local monitor open, and this
        // core's slot in the space's monitor with it.
        self.state.monitor.clear();
        let read = self.state.exclusive_read.take();
        // Keep the shared slot live through the guarded RAM commit. Even
        // on a device fault the attempt consumes the reservation.
        let stored = if passed && self.observe.is_some() {
            // Offered above: what the commit stores is not offered again.
            self.observe_open(4);
            let stored = self.commit_exclusive(address, pa, size, (rt, rt2), read);
            self.observe_close(stored.is_ok());
            stored
        } else if passed {
            self.commit_exclusive(address, pa, size, (rt, rt2), read)
        } else {
            Ok(false)
        };
        if let Some(slot) = self.slot {
            slot.clear();
        }
        self.set_reg(rd, u32::from(!stored?));
        Ok(())
    }

    /// Offer the store a store-exclusive is about to make, if as far as
    /// this core can tell it is going to make one: its own monitor covers
    /// the address, its slot in the space's monitor still holds, and the
    /// load-exclusive it pairs with was of this address and size. One that
    /// is going to fail is not offered. A record a register, as it is
    /// reported, and both of a doubleword's before either is written.
    ///
    /// The machine's shared monitor is not asked, because asking it spends
    /// the reservation: a store-exclusive another core has just beaten is
    /// offered and then fails.
    #[cold]
    #[inline(never)]
    fn offer_exclusive(&mut self, va: u32, pa: u32, size: ExSize, (rt, rt2): (u8, u8)) -> Ex {
        use rsemu_core::exec::observe::MemAccessKind::Store;
        let paired = self
            .state
            .exclusive_read
            .is_some_and(|read| read.pa == pa && read.size == size);
        if !(paired && self.state.monitor.covers(pa) && self.slot.is_none_or(MonitorSlot::holds)) {
            return Ok(());
        }
        let (value, high) = (self.reg(rt), self.reg(rt2));
        match size {
            ExSize::Byte => self.observe_before(Store, va, pa, Width::U8, value & 0xff)?,
            ExSize::Half => self.observe_before(Store, va, pa, Width::U16, value & 0xffff)?,
            ExSize::Word => self.observe_before(Store, va, pa, Width::U32, value)?,
            ExSize::Double => {
                self.observe_before(Store, va, pa, Width::U32, value)?;
                let (va, pa) = (va.wrapping_add(4), pa.wrapping_add(4));
                self.observe_before(Store, va, pa, Width::U32, high)?
            }
        };
        Ok(())
    }

    /// Commit a matching load-exclusive's value under the space monitor.
    /// A change to either word of a doubleword fails the entire attempt.
    /// Devices retain the original write sequence under the bus lock.
    fn commit_exclusive(
        &mut self,
        va: u32,
        pa: u32,
        size: ExSize,
        (rt, rt2): (u8, u8),
        read: Option<ExclusiveRead>,
    ) -> Ex<bool> {
        let privileged = self.privileged();
        let value = self.reg(rt);
        let high = self.reg(rt2);
        // A different address or size in the same granule is not a
        // matching pair (DDI 0406C A3.4.5). Fail conservatively, as on
        // restore when the derived expected value is absent.
        let Some(read) = read.filter(|r| r.pa == pa && r.size == size) else {
            return Ok(false);
        };
        let exchanged = self.exchange_ram(pa, size, (read.low, read.high), (value, high));
        match exchanged {
            Some(Ok(stored)) => {
                // What the plain store charges: one per word.
                self.cycle(if size == ExSize::Double { 2 } else { 1 });
                if stored && let Some(global) = self.global {
                    global.observe_store(self.cfg.requester, u64::from(pa), size.bytes());
                }
                // The store did not come through `Exec::store`: shown to an
                // observer here, a record a register, and only when it
                // stored (`core::exec::observe`).
                if stored && self.observe.is_some() {
                    use rsemu_core::exec::observe::MemAccessKind::Store;
                    match size {
                        ExSize::Byte => self.observed(Store, va, pa, Width::U8, value & 0xff),
                        ExSize::Half => self.observed(Store, va, pa, Width::U16, value & 0xffff),
                        ExSize::Word => self.observed(Store, va, pa, Width::U32, value),
                        ExSize::Double => {
                            self.observed(Store, va, pa, Width::U32, value);
                            let (va, pa) = (va.wrapping_add(4), pa.wrapping_add(4));
                            self.observed(Store, va, pa, Width::U32, high);
                        }
                    }
                }
                Ok(stored)
            }
            Some(Err(())) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = va;
                Err(Abort {
                    kind: AccessKind::Write,
                    va,
                    fault: Fault::EXTERNAL,
                })
            }
            None => {
                match size {
                    ExSize::Byte => self.store(va, Width::U8, value & 0xff, privileged)?,
                    ExSize::Half => self.store(va, Width::U16, value & 0xffff, privileged)?,
                    ExSize::Word => self.store(va, Width::U32, value, privileged)?,
                    ExSize::Double => {
                        self.store(va, Width::U32, value, privileged)?;
                        self.store(va.wrapping_add(4), Width::U32, high, privileged)?;
                    }
                }
                Ok(true)
            }
        }
    }

    /// Exchange `old` for `new` in plain RAM, returning `None` to request
    /// the device path. Convert each register to bus order exactly as
    /// [`store`](Exec::store) does. A paired commit takes two words in
    /// address order. Only the fallback for a CPU without a monitor slot
    /// needs to pack a doubleword for a single host compare-exchange.
    fn exchange_ram(
        &self,
        pa: u32,
        size: ExSize,
        old: (u32, u32),
        new: (u32, u32),
    ) -> Option<::core::result::Result<bool, ()>> {
        let bus = |width: Width, value: u32| -> u64 {
            u64::from(self.to_cpu_order(pa, width, self.data_order(width, value)))
        };
        if let (Some(slot), ExSize::Double) = (self.slot, size) {
            let pair = |(a, b)| [bus(Width::U32, a), bus(Width::U32, b)];
            let (expected, replacement) = (pair(old), pair(new));
            let Some(view) = self.space.try_view() else {
                return Some(Ok(false));
            };
            return view
                .store_exclusive_pair_ram(slot, u64::from(pa), Width::U32, expected, replacement)
                .map(|done| done.map_err(|_| ()));
        }
        let (width, expected, replacement) = match size {
            ExSize::Byte => (
                Width::U8,
                bus(Width::U8, old.0 & 0xff),
                bus(Width::U8, new.0 & 0xff),
            ),
            ExSize::Half => (
                Width::U16,
                bus(Width::U16, old.0 & 0xffff),
                bus(Width::U16, new.0 & 0xffff),
            ),
            ExSize::Word => (Width::U32, bus(Width::U32, old.0), bus(Width::U32, new.0)),
            ExSize::Double => {
                let little = self.space.endian_at(u64::from(pa)) != Endian::Big;
                let pair = |(first, second): (u32, u32)| {
                    let (first, second) = (bus(Width::U32, first), bus(Width::U32, second));
                    if little {
                        first | (second << 32)
                    } else {
                        (first << 32) | second
                    }
                };
                (Width::U64, pair(old), pair(new))
            }
        };
        let Some(view) = self.space.try_view() else {
            return Some(Ok(false));
        };
        let pa = u64::from(pa);
        match self.slot {
            Some(slot) => view.store_exclusive_ram(slot, pa, width, expected, replacement),
            None => view.compare_exchange_ram(pa, width, expected, replacement),
        }
        .map(|done| done.map_err(|_| ()))
    }

    /// `TBB` and `TBH` (A8.8.411): a forward branch by twice a table entry.
    ///
    /// The PC reads as the instruction plus four, which is also where the
    /// branch is measured from — so a table placed straight after the
    /// instruction is indexed from its own start.
    fn table_branch(&mut self, half: bool, rn: u8, rm: u8) -> Ex {
        let base = self.reg(rn);
        let index = self.reg(rm);
        let privileged = self.privileged();
        let entry = if half {
            self.load_half_rotated(base.wrapping_add(index << 1), privileged)?
        } else {
            self.load(base.wrapping_add(index), Width::U8, privileged)?
        };
        self.cycle(1);
        let target = self.reg(15).wrapping_add(entry << 1);
        self.branch_to(target);
        Ok(())
    }

    /// T32 `LDRD`/`STRD` (A8.8.72–A8.8.74, A8.8.210): the A32 doubleword
    /// accesses with two independent registers.
    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn load_store_dual(
        &mut self,
        load: bool,
        rt: u8,
        rt2: u8,
        rn: u8,
        up: bool,
        index: Index,
        imm: u16,
    ) -> Ex {
        let base = self.base_reg(rn);
        let delta = u32::from(imm);
        let adjusted = if up {
            base.wrapping_add(delta)
        } else {
            base.wrapping_sub(delta)
        };
        let address = match index {
            Index::Post { .. } => base,
            Index::Pre { .. } | Index::Unprivileged => adjusted,
        };
        let privileged = self.privileged();
        if load {
            let (low, high) = self.load_dual(address, privileged)?;
            if index.writes_base() {
                self.set_reg(rn, adjusted);
            }
            self.set_reg(rt, low);
            self.set_reg(rt2, high);
        } else {
            let (low, high) = (self.reg(rt), self.reg(rt2));
            self.store_dual(address, low, high, privileged)?;
            if index.writes_base() {
                self.set_reg(rn, adjusted);
            }
        }
        Ok(())
    }

    /// The `MSR`-space hints.
    fn hint(&mut self, op: HintOp) {
        match op {
            HintOp::Wfi => self.state.halted = true,
            HintOp::Wfe => {
                // B1.8 ("Wait For Event"): a set event register is consumed and the wait
                // completes at once; otherwise sleep until an event or an
                // interrupt. `step` owns the waking.
                if self.state.event {
                    self.state.event = false;
                } else {
                    self.state.halted = true;
                    self.state.waiting_for_event = true;
                }
            }
            HintOp::Sev => {
                self.state.event = true;
                self.lines.signal_peers();
            }
            HintOp::Nop | HintOp::Yield | HintOp::Dbg(_) | HintOp::Other(_) => {}
        }
    }
}
