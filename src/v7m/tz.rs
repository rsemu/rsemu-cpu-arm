//! The Armv8-M Security Extension with **both** security states: what
//! [`Security::TrustZone`](super::Security::TrustZone) adds to the system
//! block. The interpreter's half — state transitions, the exception model,
//! the checks on fetches and data accesses — is in `exec/tz.rs`.
//!
//! # How the two states are kept
//!
//! Two mechanisms, chosen so that a part with one security state, and
//! firmware that never leaves Secure state, run the code they always ran:
//!
//! - **Registers banked between the states** (`VTOR`, the MPU, SysTick,
//!   `CPACR`, `CCR`, the banked halves of `SHCSR`, `CFSR`, `FPCCR`, …) are
//!   *swapped*. [`Sys`]'s own fields hold the registers of the state the PE
//!   is in and [`SysBank`](super::sys::SysBank) holds the other state's;
//!   [`Sys::swap_bank`] exchanges them on every security state transition.
//!   Everything that reads `sys.vtor` or checks the MPU therefore sees the
//!   current state's registers with no test of which state that is. An
//!   access through the Non-secure alias at `0xE002E000` swaps, performs the
//!   access as the Non-secure view, and swaps back.
//! - **Exceptions** are kept *absolutely*: [`Sys::pending`], `active`,
//!   `enable` and `priority` hold everything that is not banked and the
//!   **Secure** instance of each banked exception (HardFault, MemManage,
//!   UsageFault, SVCall, PendSV, SysTick); the Non-secure instances are in
//!   [`Sys::ns_pending`], `ns_active` and `ns_priority`. Arbitration looks
//!   at both whatever state the PE is in. NMI, BusFault, SecureFault and the
//!   external interrupts exist once, and the state each *targets* comes from
//!   `AIRCR.BFHFNMINS` and `NVIC_ITNS` ([`Sys::targets_secure`]).
//!
//! # What the Non-secure view hides
//!
//! Every register description in DDI 0553 says what Non-secure software
//! sees; `Sys::read_word_tz` and `Sys::write_word_tz` implement those
//! lines for the registers where the answer differs from the Secure one:
//! the SAU, `SFSR`/`SFAR`, `NSACR` and `NVIC_ITNS` are RAZ/WI; an interrupt
//! that targets Secure state is RAZ/WI in every NVIC register; `AIRCR.PRIS`
//! and `SYSRESETREQS`, `SCR.SLEEPDEEPS`, `SHCSR.SECUREFAULT*`,
//! `FPCCR.S`/`TS`/`CLRONRETS`/`LSPENS`/`SFRDY` read as zero and ignore
//! writes; and BusFault's and HardFault's status (`BFSR`, `BFAR`, `HFSR`,
//! `SHCSR.BUSFAULT*`, `FPCCR.BFRDY`/`HFRDY`, `CCR.BFHFNMIGN`) is hidden
//! unless `AIRCR.BFHFNMINS` hands those exceptions to Non-secure state.
//!
//! # Sources
//!
//! *Armv8-M Architecture Reference Manual*, Arm DDI 0553A.d: the pseudocode
//! of chapter E2.1 — `SecurityCheck`, `ExceptionTargetsSecure`,
//! `ExceptionPriority`, `RawExecutionPriority`, `IsActiveForState`,
//! `SetPending`, `ComparePriorities`, `TTResp`, `IsCPEnabled` — and the
//! register descriptions of chapter D1.2 (`AIRCR`, `CCR`, `CPPWR`, `FPCCR`,
//! `HFSR`, `ICSR`, `NSACR`, `NVIC_ITNS`, `SCR`, `SFSR`, `SHCSR`). CMSIS
//! `core_cm33.h` (Apache-2.0) for cross-checking bit positions. No emulator
//! source of any licence was consulted (`ROADMAP.md` §1).

use super::sys::{Access, Exception, IdauAttr, Sys, WORDS, ccr, fpccr, shcsr};
use super::v8m::{
    Attribution, CCR_RES1, CCR_WRITABLE, FPCCR_WRITABLE, MpuMatch, arch_exempt, tt_resp,
};

/// The priority `AIRCR.PRIS` moves Non-secure exceptions down to: with it
/// set, a Non-secure priority *p* is `(p >> 1) + 0x80` (DDI 0553,
/// `ExceptionPriority`, `PriSNsPri`).
pub const PRIS_NS_PRI: i32 = 0x80;

/// The `AIRCR` bits that belong to Secure state.
pub mod aircr {
    /// `PRIS`: Non-secure exceptions are de-prioritised.
    pub const PRIS: u32 = 1 << 14;
    /// `BFHFNMINS`: BusFault and NMI are Non-secure, and faults may
    /// escalate to the Non-secure HardFault.
    pub const BFHFNMINS: u32 = 1 << 13;
    /// `SYSRESETREQS`: `SYSRESETREQ` is for Secure state only.
    pub const SYSRESETREQS: u32 = 1 << 3;
    /// All three.
    pub const SECURE: u32 = PRIS | BFHFNMINS | SYSRESETREQS;
}

/// `SFSR` bit names (DDI 0553, `SFSR`).
pub mod sfsr {
    /// A branch from Non-secure state did not land on an `SG` in
    /// Non-secure-callable memory.
    pub const INVEP: u32 = 1 << 0;
    /// The integrity signature in an exception frame was wrong.
    pub const INVIS: u32 = 1 << 1;
    /// An `EXC_RETURN` not allowed from Non-secure state.
    pub const INVER: u32 = 1 << 2;
    /// A Non-secure access to Secure memory.
    pub const AUVIOL: u32 = 1 << 3;
    /// A branch from Secure code to Non-secure memory that was not a
    /// `BXNS`/`BLXNS`.
    pub const INVTRAN: u32 = 1 << 4;
    /// A security violation during lazy floating-point state preservation.
    pub const LSPERR: u32 = 1 << 5;
    /// `SFAR` holds the address.
    pub const SFARVALID: u32 = 1 << 6;
    /// Lazy state preservation was active where it must not be.
    pub const LSERR: u32 = 1 << 7;
}

/// The `FPCCR` bits the Security Extension adds.
pub mod fpccr_s {
    /// `LSPENS`: `LSPEN` is not writable from Non-secure state.
    pub const LSPENS: u32 = 1 << 29;
    /// `CLRONRET`: clear `S0`-`S15` and `FPSCR` on exception return.
    pub const CLRONRET: u32 = 1 << 28;
    /// `CLRONRETS`: `CLRONRET` is not writable from Non-secure state.
    pub const CLRONRETS: u32 = 1 << 27;
    /// `TS`: treat floating-point state as Secure — stack `S16`-`S31` too.
    pub const TS: u32 = 1 << 26;
    /// `SFRDY`: SecureFault could have been taken when the frame was
    /// reserved.
    pub const SFRDY: u32 = 1 << 7;
    /// `S`: the reserved frame belongs to Secure state.
    pub const S: u32 = 1 << 2;
    /// The bits that are banked between the security states.
    pub const BANKED: u32 = super::fpccr::ASPEN
        | super::fpccr::UFRDY
        | super::fpccr::SPLIMVIOL
        | super::fpccr::MMRDY
        | super::fpccr::THREAD
        | super::fpccr::USER
        | super::fpccr::LSPACT;
    /// The bits only Secure state sees.
    pub const SECURE_ONLY: u32 = LSPENS | CLRONRETS | TS | SFRDY | S;
}

/// The exceptions banked between the security states, as a bitmap by
/// exception number: HardFault, MemManage, UsageFault, SVCall, PendSV and
/// SysTick (a Cortex-M33 with the extension has two SysTick timers).
pub const BANKED_EXCEPTIONS: u32 =
    (1 << 3) | (1 << 4) | (1 << 6) | (1 << 11) | (1 << 14) | (1 << 15);

/// `SHCSR.MEMFAULTENA | USGFAULTENA`: the banked enables.
const SHCSR_BANKED: u32 = shcsr::MEMFAULTENA | shcsr::USGFAULTENA;
/// `CFSR`'s banked part: `MMFSR` and `UFSR`. `BFSR` is one register.
const CFSR_BANKED: u32 = 0xffff_00ff;
/// `SCR.SLEEPONEXIT | SEVONPEND`: the banked bits.
const SCR_BANKED: u32 = (1 << 1) | (1 << 4);
/// `SCR.SLEEPDEEP`.
const SCR_SLEEPDEEP: u32 = 1 << 2;
/// `SCR.SEVONPEND`, one of [`SCR_BANKED`].
const SCR_SEVONPEND: u32 = 1 << 4;
/// `SCR.SLEEPDEEPS`.
const SCR_SLEEPDEEPS: u32 = 1 << 3;

/// The exception the PE would take next: which, the security state it
/// targets, and its group priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    /// The exception.
    pub exc: Exception,
    /// Whether it is taken to Secure state.
    pub secure: bool,
    /// Its group priority, with `AIRCR.PRIS` applied — what preemption
    /// compares.
    pub priority: i32,
}

/// Exchange the bits of `a` and `b` that `mask` selects.
#[inline]
fn swap_masked(a: &mut u32, b: &mut u32, mask: u32) {
    let t = (*a ^ *b) & mask;
    *a ^= t;
    *b ^= t;
}

impl Sys {
    /// The same block on a part with both security states, `sau_regions`
    /// SAU regions and the SoC's `idau`. The PE resets into Secure state.
    #[must_use]
    pub fn with_trustzone(self, sau_regions: u8, idau: super::Idau) -> Sys {
        let mut sys = self.with_security(sau_regions, idau);
        sys.tz = true;
        sys.ns = false;
        // The Non-secure bank's reset values: `CCR`'s RES1 bits, and `ASPEN`
        // on a part with a floating-point unit.
        sys.bank.ccr = CCR_RES1;
        if sys.fp_present() {
            sys.bank.fpccr = fpccr::ASPEN;
        }
        sys
    }

    /// Exchange the live banked registers with [`Sys::bank`] and flip
    /// [`Sys::ns`]: the other security state's view of the System Control
    /// Space becomes the live one.
    pub fn swap_bank(&mut self) {
        use ::core::mem::swap;
        let b = &mut self.bank;
        swap(&mut self.vtor, &mut b.vtor);
        swap(&mut self.prigroup, &mut b.prigroup);
        swap_masked(&mut self.scr, &mut b.scr, SCR_BANKED);
        swap_masked(&mut self.ccr, &mut b.ccr, !ccr::BFHFNMIGN);
        swap_masked(&mut self.shcsr, &mut b.shcsr, SHCSR_BANKED);
        swap_masked(&mut self.cfsr, &mut b.cfsr, CFSR_BANKED);
        swap(&mut self.mmfar, &mut b.mmfar);
        swap(&mut self.cpacr, &mut b.cpacr);
        swap_masked(&mut self.fpccr, &mut b.fpccr, fpccr_s::BANKED);
        swap(&mut self.fpcar, &mut b.fpcar);
        swap(&mut self.fpdscr, &mut b.fpdscr);
        swap(&mut self.syst_csr, &mut b.syst_csr);
        swap(&mut self.syst_rvr, &mut b.syst_rvr);
        swap(&mut self.syst_cvr, &mut b.syst_cvr);
        swap(&mut self.mpu_ctrl, &mut b.mpu_ctrl);
        swap(&mut self.mpu_rnr, &mut b.mpu_rnr);
        swap(&mut self.mpu_rbar, &mut b.mpu_rbar);
        swap(&mut self.mpu_rasr, &mut b.mpu_rasr);
        swap(&mut self.mpu_mair, &mut b.mpu_mair);
        self.ns = !self.ns;
    }

    /// Run `f` with the banked registers of the given security state live,
    /// whichever state is live now.
    pub fn with_view<T>(&mut self, secure: bool, f: impl FnOnce(&mut Sys) -> T) -> T {
        if !self.tz || secure != self.ns {
            return f(self);
        }
        self.swap_bank();
        let out = f(self);
        self.swap_bank();
        out
    }

    /// Whether the live banked registers are those of the `secure` state
    /// (always, on a part with one state).
    #[inline]
    #[must_use]
    pub const fn is_live(&self, secure: bool) -> bool {
        !self.tz || secure != self.ns
    }

    /// `AIRCR.BFHFNMINS`.
    #[inline]
    #[must_use]
    pub const fn bfhfnmins(&self) -> bool {
        self.aircr_s & aircr::BFHFNMINS != 0
    }

    /// `AIRCR.PRIS`.
    #[inline]
    #[must_use]
    pub const fn pris(&self) -> bool {
        self.aircr_s & aircr::PRIS != 0
    }

    /// `VTOR` of the given security state.
    #[must_use]
    pub const fn vtor_of(&self, secure: bool) -> u32 {
        if self.is_live(secure) {
            self.vtor
        } else {
            self.bank.vtor
        }
    }

    /// `SHCSR`'s enable bits as the given security state has them.
    #[must_use]
    pub const fn shcsr_of(&self, secure: bool) -> u32 {
        if self.is_live(secure) {
            self.shcsr
        } else {
            (self.shcsr & !SHCSR_BANKED) | (self.bank.shcsr & SHCSR_BANKED)
        }
    }

    /// `CCR` of the given security state.
    #[must_use]
    pub const fn ccr_of(&self, secure: bool) -> u32 {
        if self.is_live(secure) {
            self.ccr
        } else {
            (self.ccr & ccr::BFHFNMIGN) | (self.bank.ccr & !ccr::BFHFNMIGN)
        }
    }

    /// `CPACR` of the given security state.
    #[must_use]
    pub const fn cpacr_of(&self, secure: bool) -> u32 {
        if self.is_live(secure) {
            self.cpacr
        } else {
            self.bank.cpacr
        }
    }

    /// `FPCCR` as the given security state has it: its own banked bits and
    /// the bits that are not banked.
    #[must_use]
    pub const fn fpccr_of(&self, secure: bool) -> u32 {
        if self.is_live(secure) {
            self.fpccr
        } else {
            (self.fpccr & !fpccr_s::BANKED) | (self.bank.fpccr & fpccr_s::BANKED)
        }
    }

    /// Set or clear banked `FPCCR` bits of the given security state.
    pub const fn set_fpccr_of(&mut self, secure: bool, mask: u32, on: bool) {
        let word = if self.is_live(secure) {
            &mut self.fpccr
        } else {
            &mut self.bank.fpccr
        };
        if on {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }

    /// `FPCAR` of the given security state.
    #[must_use]
    pub const fn fpcar_of(&self, secure: bool) -> u32 {
        if self.is_live(secure) {
            self.fpcar
        } else {
            self.bank.fpcar
        }
    }

    /// Set banked `CFSR` bits (`MMFSR`, `UFSR`) of the given security
    /// state. `BFSR` bits go to the one `BFSR` there is.
    pub const fn set_cfsr_of(&mut self, secure: bool, bits: u32) {
        self.cfsr |= bits & !CFSR_BANKED;
        if self.is_live(secure) {
            self.cfsr |= bits & CFSR_BANKED;
        } else {
            self.bank.cfsr |= bits & CFSR_BANKED;
        }
    }

    /// Write `MMFAR` of the given security state.
    pub const fn set_mmfar_of(&mut self, secure: bool, value: u32) {
        if self.is_live(secure) {
            self.mmfar = value;
        } else {
            self.bank.mmfar = value;
        }
    }

    /// The mask that drops the sub-priority bits, by the given security
    /// state's `AIRCR.PRIGROUP`.
    #[must_use]
    pub const fn group_mask_of(&self, secure: bool) -> u8 {
        let prigroup = if self.is_live(secure) {
            self.prigroup
        } else {
            self.bank.prigroup
        };
        let sub_bits = (prigroup as u32) + 1;
        if sub_bits >= 8 { 0 } else { (!0u8) << sub_bits }
    }

    /// Whether exception number `n` is one of the banked ones.
    #[inline]
    #[must_use]
    pub const fn is_banked(&self, e: Exception) -> bool {
        self.tz && e.0 < 16 && BANKED_EXCEPTIONS & (1 << e.0) != 0
    }

    /// DDI 0553 `ExceptionTargetsSecure`: the security state an exception
    /// is taken to when nothing forces one. `secure` is the state the PE is
    /// in, which decides it for the banked exceptions.
    #[must_use]
    pub fn targets_secure(&self, e: Exception, secure: bool) -> bool {
        if !self.tz {
            return self.secure;
        }
        match e.0 {
            2 | 5 => !self.bfhfnmins(),
            3 => !self.bfhfnmins() || secure,
            4 | 6 | 11 | 14 | 15 => secure,
            // `DEMCR.SDME` is not implemented and reads zero.
            12 => false,
            n if n >= 16 => !Sys::get(&self.itns, e),
            _ => true,
        }
    }

    /// `SCR.SEVONPEND` with both security states: whether an exception
    /// newly pending between `before` and `after` is a `WFE` wake-up event,
    /// which it is only if the `SCR` of the state it targets has the bit
    /// (DDI 0553A.k D1.2 `SCR`; Arm's Cortex-M33 erratum 1015127 is a part
    /// whose WIC misses exactly the other-state case). [`Sys::pending`]
    /// holds the Secure instance of a banked exception, [`Sys::ns_pending`]
    /// the Non-secure one. Each tuple is `(pending, ns_pending)`.
    #[must_use]
    pub fn sevonpend_event_tz(
        &self,
        before: &([u32; WORDS], u32),
        after: &([u32; WORDS], u32),
    ) -> bool {
        let (s_scr, ns_scr) = if self.ns {
            (self.bank.scr, self.scr)
        } else {
            (self.scr, self.bank.scr)
        };
        let s_on = s_scr & SCR_SEVONPEND != 0;
        let ns_on = ns_scr & SCR_SEVONPEND != 0;
        if ns_on && after.1 & !before.1 != 0 {
            return true;
        }
        for (w, (a, b)) in after.0.iter().zip(&before.0).enumerate() {
            let mut new = a & !b;
            while new != 0 {
                let bit = new.trailing_zeros();
                new &= new - 1;
                let e = Exception((w * 32 + bit as usize) as u16);
                let secure = self.is_banked(e) || self.targets_secure(e, true);
                if (secure && s_on) || (!secure && ns_on) {
                    return true;
                }
            }
        }
        false
    }

    /// DDI 0553 `SetPending`: pend, or stop pending, the instance of `e`
    /// that belongs to the `secure` state.
    pub fn pend(&mut self, e: Exception, secure: bool, on: bool) {
        if !secure && self.is_banked(e) {
            if on {
                self.ns_pending |= 1 << e.0;
            } else {
                self.ns_pending &= !(1 << e.0);
            }
        } else {
            self.set_pending(e, on);
        }
    }

    /// Whether the `secure` state's instance of `e` is pending.
    #[must_use]
    pub fn is_pending_for(&self, e: Exception, secure: bool) -> bool {
        if !secure && self.is_banked(e) {
            self.ns_pending & (1 << e.0) != 0
        } else {
            self.is_pending(e)
        }
    }

    /// DDI 0553 `SetActive`: mark the `secure` state's instance of `e`
    /// active or finished.
    pub fn activate(&mut self, e: Exception, secure: bool, on: bool) {
        if !secure && self.is_banked(e) {
            if on {
                self.ns_active |= 1 << e.0;
            } else {
                self.ns_active &= !(1 << e.0);
            }
        } else {
            self.set_active(e, on);
        }
    }

    /// DDI 0553 `IsActiveForState`.
    #[must_use]
    pub fn is_active_for(&self, e: Exception, secure: bool) -> bool {
        if !self.tz {
            return self.is_active(e);
        }
        if self.is_banked(e) {
            if secure {
                self.is_active(e)
            } else {
                self.ns_active & (1 << e.0) != 0
            }
        } else {
            self.is_active(e) && self.targets_secure(e, secure) == secure
        }
    }

    /// Whether the `secure` state's instance of `e` may be taken.
    #[must_use]
    pub fn enabled_for(&self, e: Exception, secure: bool) -> bool {
        if !self.tz {
            return self.is_enabled(e);
        }
        match e.0 {
            // The Non-secure HardFault exists only with `BFHFNMINS`.
            3 => secure || self.bfhfnmins(),
            4 => self.shcsr_of(secure) & shcsr::MEMFAULTENA != 0,
            6 => self.shcsr_of(secure) & shcsr::USGFAULTENA != 0,
            _ => self.is_enabled(e),
        }
    }

    /// DDI 0553 `ExceptionPriority`: the priority of the `secure` state's
    /// instance of `e`, lower winning — with the sub-priority bits dropped
    /// when `group` is set, and with `AIRCR.PRIS` applied.
    #[must_use]
    pub fn priority_for(&self, e: Exception, secure: bool, group: bool) -> i32 {
        if !self.tz {
            return if group {
                self.priority_of(e)
            } else {
                match e.0 {
                    1..=3 => self.priority_of(e),
                    n => i32::from(self.priority[usize::from(n) & (Exception::COUNT - 1)]),
                }
            };
        }
        let raw = match e.0 {
            1 => return -4,
            2 => return -2,
            3 => return if secure && self.bfhfnmins() { -3 } else { -1 },
            n if !secure && self.is_banked(e) => self.ns_priority[usize::from(n)],
            n => self.priority[usize::from(n) & (Exception::COUNT - 1)],
        };
        let raw = if group {
            raw & self.group_mask_of(secure)
        } else {
            raw
        };
        if !secure && self.pris() {
            (i32::from(raw) >> 1) + PRIS_NS_PRI
        } else {
            i32::from(raw)
        }
    }

    /// DDI 0553 `PendingExceptionDetails`, less the comparison with the
    /// execution priority: the pending, enabled exception that wins
    /// arbitration, by priority, then exception number, then Secure first
    /// (`ComparePriorities`).
    #[must_use]
    pub fn candidate(&self) -> Option<Candidate> {
        // (whole priority, exception number, Non-secure) orders exactly as
        // `ComparePriorities` does.
        let mut best: Option<((i32, u16, bool), Candidate)> = None;
        let mut consider = |e: Exception, secure: bool| {
            if !self.enabled_for(e, secure) {
                return;
            }
            let key = (self.priority_for(e, secure, false), e.0, !secure);
            if best.as_ref().is_none_or(|(k, _)| key < *k) {
                best = Some((
                    key,
                    Candidate {
                        exc: e,
                        secure,
                        priority: self.priority_for(e, secure, true),
                    },
                ));
            }
        };
        for (word_index, word) in self.pending.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let e = Exception((word_index * 32 + bit as usize) as u16);
                let secure = self.is_banked(e) || self.targets_secure(e, true);
                consider(e, secure);
            }
        }
        let mut bits = self.ns_pending;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            consider(Exception(bit as u16), false);
        }
        best.map(|(_, c)| c)
    }

    /// DDI 0553 `RawExecutionPriority`: the lowest group priority among the
    /// active exceptions of both security states, 256 when there are none.
    #[must_use]
    pub fn raw_priority_tz(&self) -> i32 {
        let mut prio = 256;
        for (word_index, word) in self.active.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let e = Exception((word_index * 32 + bit as usize) as u16);
                let secure = self.is_banked(e) || self.targets_secure(e, true);
                prio = prio.min(self.priority_for(e, secure, true));
            }
        }
        let mut bits = self.ns_active;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            prio = prio.min(self.priority_for(Exception(bit as u16), false, true));
        }
        prio
    }

    /// Advance the SysTick timer of the security state that is not live,
    /// returning whether it wrapped with `TICKINT` set — in which case the
    /// caller pends that state's SysTick exception.
    pub fn tick_other_systick(&mut self, ticks: u64) -> bool {
        if self.bank.syst_csr & 1 == 0 {
            return false;
        }
        self.swap_systick();
        let wrapped = self.tick_systick(ticks) && self.syst_csr & 0b10 != 0;
        self.swap_systick();
        wrapped
    }

    /// Exchange the three SysTick registers with the bank's.
    fn swap_systick(&mut self) {
        use ::core::mem::swap;
        swap(&mut self.syst_csr, &mut self.bank.syst_csr);
        swap(&mut self.syst_rvr, &mut self.bank.syst_rvr);
        swap(&mut self.syst_cvr, &mut self.bank.syst_cvr);
    }

    // -----------------------------------------------------------------
    // Security attribution
    // -----------------------------------------------------------------

    /// DDI 0553 `SecurityCheck`: what the SAU and the IDAU together say
    /// about `addr`, for an instruction fetch or a data access, made with
    /// the PE in the `secure` state (which is what an exempt address takes
    /// its attribution from).
    #[must_use]
    pub fn attribution(&self, addr: u32, fetch: bool, secure: bool) -> Attribution {
        let mut out = Attribution {
            ns: false,
            nsc: false,
            sregion: None,
            iregion: None,
        };
        // `0xF0000000`-`0xFFFFFFFF` is always Secure for a fetch.
        if fetch && addr >> 28 == 0xf {
            return out;
        }
        let granule = addr & !0x1f;
        let (idau, iregion) = if fetch {
            self.idau.check_fetch(granule)
        } else {
            self.idau.check(granule)
        };
        if idau == IdauAttr::Exempt || (fetch && addr >> 28 == 0xe) || arch_exempt(addr) {
            out.ns = !secure;
            return out;
        }
        out.iregion = iregion;
        if self.sau_ctrl & 1 != 0 {
            let mut multiple = false;
            for n in 0..usize::from(self.sau_regions) {
                let rlar = self.sau_rlar[n];
                if rlar & 1 == 0 || addr < self.sau_rbar[n] || addr > (rlar | 0x1f) {
                    continue;
                }
                if out.sregion.is_some() {
                    multiple = true;
                } else {
                    out.nsc = rlar & 2 != 0;
                    out.ns = !out.nsc;
                    out.sregion = Some(n as u8);
                }
            }
            if multiple {
                out.ns = false;
                out.nsc = false;
                out.sregion = None;
            }
        } else if self.sau_ctrl & 2 != 0 {
            out.ns = true;
        }
        let (idau_ns, idau_nsc) = match idau {
            IdauAttr::NonSecure | IdauAttr::Exempt => (true, true),
            IdauAttr::SecureNsc => (false, true),
            IdauAttr::Secure => (false, false),
        };
        if !idau_ns && (out.ns || (!idau_nsc && out.nsc)) {
            out.ns = false;
            out.nsc = idau_nsc;
        }
        out
    }

    /// Whether every address of the 4 KiB page holding `addr` has one
    /// attribution, and which: `Some(ns)` when all of it is Non-secure
    /// (`true`) or all of it is Secure and not Non-secure-callable
    /// (`false`), `None` for a page that is mixed or has a callable part.
    ///
    /// What lets the interpreter decide a page once instead of an access at
    /// a time. Attribution has a 32-byte granule, so the page is asked 128
    /// times; this is the slow half of a cache.
    #[must_use]
    pub fn page_attribution(&self, addr: u32, fetch: bool, secure: bool) -> Option<bool> {
        let page = addr & !0xfff;
        let first = self.attribution(page, fetch, secure);
        if first.nsc {
            return None;
        }
        let mut at = page;
        for _ in 1..128 {
            at = at.wrapping_add(32);
            let a = self.attribution(at, fetch, secure);
            if a.ns != first.ns || a.nsc {
                return None;
            }
        }
        Some(first.ns)
    }

    /// The addresses that may be attributed Non-secure for a data access
    /// made in Secure state, as `(first, length)`: everything outside is
    /// Secure whatever it is, so a Secure access there presents itself as
    /// Secure with nothing asked. Conservative — the hull of the enabled
    /// SAU regions that are not Non-secure-callable, which the IDAU can
    /// only take away from — and `(0, 0)` when there are none.
    #[must_use]
    pub fn secure_ns_window(&self) -> (u32, u64) {
        if !self.tz {
            return (0, 0);
        }
        if self.sau_ctrl & 1 == 0 {
            // `ALLNS`: everything the IDAU does not hold back.
            return if self.sau_ctrl & 2 != 0 {
                (0, 1 << 32)
            } else {
                (0, 0)
            };
        }
        let mut hull: Option<(u32, u32)> = None;
        for n in 0..usize::from(self.sau_regions) {
            let rlar = self.sau_rlar[n];
            if rlar & 1 == 0 || rlar & 2 != 0 {
                continue;
            }
            let (base, limit) = (self.sau_rbar[n], rlar | 0x1f);
            if limit < base {
                continue;
            }
            hull = Some(match hull {
                None => (base, limit),
                Some((lo, hi)) => (lo.min(base), hi.max(limit)),
            });
        }
        hull.map_or((0, 0), |(lo, hi)| (lo, u64::from(hi - lo) + 1))
    }

    /// DDI 0553 `TTResp`, with the PE in the state [`Sys::ns`] says.
    ///
    /// `privileged` is `CurrentModeIsPrivileged()`; `mpu_privileged` is the
    /// privilege `IsAccessible` works out for the MPU it asks, which is the
    /// other state's when `alt` is set; `negative` is whether that state's
    /// requested execution priority is negative (`MPU_CTRL.HFNMIENA`).
    #[must_use]
    pub fn tt_response_tz(
        &mut self,
        addr: u32,
        alt: bool,
        privileged: bool,
        mpu_privileged: bool,
        negative: bool,
    ) -> u32 {
        let secure = !self.ns;
        let mut resp = 0u32;
        let mut addr_secure = false;
        if secure {
            let attr = self.attribution(addr, false, true);
            if let Some(n) = attr.sregion {
                resp |= (u32::from(n) << 8) | tt_resp::SRVALID;
            }
            if let Some(n) = attr.iregion {
                resp |= (u32::from(n) << 24) | tt_resp::IRVALID;
            }
            addr_secure = !attr.ns;
            if addr_secure {
                resp |= tt_resp::S;
            }
        }
        if privileged || alt {
            // `IsAccessible(address, forceunpriv, alt != IsSecure())`: the
            // MPU of the current state, or with `alt` the Non-secure one.
            let mpu_secure = alt != secure;
            let priority = if negative { -1 } else { 0 };
            let (hit, r, w) = self.with_view(mpu_secure, |sys| {
                let hit = if sys.mpu_enabled()
                    && let MpuMatch::One(n) = sys.mpu_match_v8(addr)
                {
                    Some(n)
                } else {
                    None
                };
                (
                    hit,
                    sys.mpu_permits_v8(addr, Access::Read, mpu_privileged, priority),
                    sys.mpu_permits_v8(addr, Access::Write, mpu_privileged, priority),
                )
            });
            if let Some(n) = hit {
                resp |= u32::from(n) | tt_resp::MRVALID;
            }
            if r {
                resp |= tt_resp::R;
            }
            if r && w {
                resp |= tt_resp::RW;
            }
            if secure && !addr_secure {
                if r {
                    resp |= tt_resp::NSR;
                }
                if r && w {
                    resp |= tt_resp::NSRW;
                }
            }
        }
        resp
    }

    /// DDI 0553 `CheckCPEnabled` for coprocessor `cp` (0-7, 10 or 11):
    /// `Ok` when an instruction run at `privileged` in the `secure` state
    /// may use it, or `Err(to_secure)` for a `NOCP` UsageFault and the
    /// state it is taken to.
    pub fn check_cp(&self, cp: u8, privileged: bool, secure: bool) -> Result<(), bool> {
        let implemented = if cp < 8 {
            self.cp_mask & (1 << cp) != 0
        } else {
            self.fp_present()
        };
        let field = (self.cpacr_of(secure) >> (2 * u32::from(cp))) & 3;
        let allowed = implemented
            && match field {
                0b01 => privileged,
                0b11 => true,
                _ => false,
            };
        if !allowed {
            return Err(secure);
        }
        if !secure && self.nsacr & (1 << cp) == 0 {
            return Err(true);
        }
        if self.cppwr & (1 << (2 * u32::from(cp))) != 0 {
            return Err(secure || self.cppwr & (2 << (2 * u32::from(cp))) != 0);
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // The register map, as each security state sees it
    // -----------------------------------------------------------------

    /// The `NVIC_ITNS` word that lines up with an NVIC bitmap register at
    /// `offset` bytes into its block.
    fn itns_word(&self, offset: u32) -> u32 {
        self.irq_word(&self.itns, offset)
    }

    /// The `CPACR`/`NSACR`-style mask of the coprocessors this part has:
    /// one bit each for `CP0`-`CP7`, and `CP10`/`CP11` with an FPU.
    fn cp_bits(&self) -> u32 {
        u32::from(self.cp_mask) | if self.fp_present() { 0xc00 } else { 0 }
    }

    /// `nsacr`-shaped bits spread to `CPACR`'s two-bit fields.
    fn spread(bits: u32) -> u32 {
        let mut out = 0;
        for n in 0..12 {
            if bits & (1 << n) != 0 {
                out |= 3 << (2 * n);
            }
        }
        out
    }

    /// The `SHPR` byte for exception `n` (4-15) as the live view sees it.
    fn shpr_byte(&self, n: usize) -> u8 {
        let e = Exception(n as u16);
        if !self.ns {
            return self.priority[n];
        }
        match n {
            _ if self.is_banked(e) => self.ns_priority[n],
            5 if self.bfhfnmins() => self.priority[n],
            12 => self.priority[n],
            _ => 0,
        }
    }

    /// `SHCSR` as the live view sees it.
    fn shcsr_view(&self) -> u32 {
        let secure = !self.ns;
        let shared = secure || self.bfhfnmins();
        let mut v = self.shcsr & SHCSR_BANKED;
        if shared {
            v |= self.shcsr & shcsr::BUSFAULTENA;
        }
        if secure {
            v |= self.shcsr & shcsr::SECUREFAULTENA;
        }
        let mut flag = |on: bool, bit: u32| {
            if on {
                v |= 1 << bit;
            }
        };
        let act = |n: u16| self.is_active_for(Exception(n), secure);
        let pend = |n: u16| self.is_pending_for(Exception(n), secure);
        flag(act(4), 0);
        flag(shared && self.is_active(Exception::BUS_FAULT), 1);
        flag(act(3), 2);
        flag(act(6), 3);
        flag(secure && self.is_active(Exception::SECURE_FAULT), 4);
        flag(shared && self.is_active(Exception::NMI), 5);
        flag(act(11), 7);
        flag(self.is_active(Exception::DEBUG_MONITOR), 8);
        flag(act(14), 10);
        flag(act(15), 11);
        flag(pend(6), 12);
        flag(pend(4), 13);
        flag(shared && self.is_pending(Exception::BUS_FAULT), 14);
        flag(pend(11), 15);
        flag(secure && self.is_pending(Exception::SECURE_FAULT), 20);
        flag(pend(3), 21);
        v
    }

    /// The registers whose answer depends on the security state looking,
    /// or `None` to let the shared map answer from the live bank.
    pub(super) fn read_word_tz(&self, word: u32) -> Option<u32> {
        let ns = self.ns;
        let hidden = ns && !self.bfhfnmins();
        Some(match word {
            // CPPWR.
            0xe000_e00c => {
                if ns {
                    // `SUS` is RAZ, and so is an `SU` it covers.
                    let sus = self.cppwr & 0xaaaa_aaaa;
                    self.cppwr & 0x5555_5555 & !(sus >> 1)
                } else {
                    self.cppwr
                }
            }
            // The NVIC: an interrupt that targets Secure state is RAZ/WI
            // from Non-secure state.
            0xe000_e100..=0xe000_e11c if ns => {
                self.irq_word(&self.enable, word - 0xe000_e100) & self.itns_word(word - 0xe000_e100)
            }
            0xe000_e180..=0xe000_e19c if ns => {
                self.irq_word(&self.enable, word - 0xe000_e180) & self.itns_word(word - 0xe000_e180)
            }
            0xe000_e200..=0xe000_e21c if ns => {
                self.irq_word(&self.pending, word - 0xe000_e200)
                    & self.itns_word(word - 0xe000_e200)
            }
            0xe000_e280..=0xe000_e29c if ns => {
                self.irq_word(&self.pending, word - 0xe000_e280)
                    & self.itns_word(word - 0xe000_e280)
            }
            0xe000_e300..=0xe000_e31c if ns => {
                self.irq_word(&self.active, word - 0xe000_e300) & self.itns_word(word - 0xe000_e300)
            }
            0xe000_e380..=0xe000_e39c => {
                if ns {
                    0
                } else {
                    self.itns_word(word - 0xe000_e380)
                }
            }
            0xe000_e400..=0xe000_e4ec if ns => {
                let first = 16 + (word - 0xe000_e400);
                let mut v = 0;
                for k in 0..4 {
                    let n = (first + k) as usize;
                    if n < Exception::COUNT && Sys::get(&self.itns, Exception(n as u16)) {
                        v |= u32::from(self.priority[n]) << (8 * k);
                    }
                }
                v
            }
            0xe000_ed04 => self.icsr_view(),
            0xe000_ed0c => {
                let s = if ns {
                    self.aircr_s & aircr::BFHFNMINS
                } else {
                    self.aircr_s
                };
                0xfa05_0000 | (u32::from(self.prigroup) << 8) | s
            }
            0xe000_ed10 if ns => {
                let mut v = self.scr & !SCR_SLEEPDEEPS;
                if self.scr & SCR_SLEEPDEEPS != 0 {
                    v &= !SCR_SLEEPDEEP;
                }
                v
            }
            0xe000_ed18..=0xe000_ed20 => {
                let first = 4 + (word - 0xe000_ed18);
                let mut v = 0;
                for k in 0..4 {
                    v |= u32::from(self.shpr_byte((first + k) as usize)) << (8 * k);
                }
                v
            }
            0xe000_ed24 => self.shcsr_view(),
            0xe000_ed28 if hidden => self.cfsr & CFSR_BANKED,
            0xe000_ed2c | 0xe000_ed38 if hidden => 0,
            0xe000_ed88 if ns => self.cpacr & Sys::spread(self.nsacr),
            0xe000_ed8c => {
                if ns {
                    0
                } else {
                    self.nsacr
                }
            }
            // The SAU, `SFSR` and `SFAR` are RAZ/WI to Non-secure state.
            0xe000_edd0..=0xe000_ede8 if ns => 0,
            0xe000_ede4 => self.sfsr,
            0xe000_ede8 => self.sfar,
            0xe000_ef34 if ns => {
                let mut v = self.fpccr & !fpccr_s::SECURE_ONLY;
                if hidden {
                    v &= !(fpccr::BFRDY | fpccr::HFRDY);
                }
                v
            }
            _ => return None,
        })
    }

    /// `ICSR` as the live view sees it.
    fn icsr_view(&self) -> u32 {
        let secure = !self.ns;
        let mut v = self.vect_pending() << 12;
        if self
            .pending
            .iter()
            .enumerate()
            .any(|(i, w)| if i == 0 { *w & !0xffff != 0 } else { *w != 0 })
        {
            v |= 1 << 22;
        }
        if self.active_count() <= 1 {
            v |= 1 << 11;
        }
        if self.is_pending_for(Exception::PEND_SV, secure) {
            v |= 1 << 28;
        }
        if self.is_pending_for(Exception::SYSTICK, secure) {
            v |= 1 << 26;
        }
        if (secure || self.bfhfnmins()) && self.is_pending(Exception::NMI) {
            v |= 1 << 31;
        }
        v
    }

    /// The writes whose effect depends on the security state writing,
    /// returning whether this handled it.
    #[allow(clippy::too_many_lines)] // One arm per register; splitting hides the map.
    pub(super) fn write_word_tz(&mut self, word: u32, value: u32) -> bool {
        let ns = self.ns;
        let secure = !ns;
        let hidden = ns && !self.bfhfnmins();
        match word {
            0xe000_e00c => {
                // Two bits a coprocessor: `SU` (even) and `SUS` (odd).
                let implemented = Sys::spread(self.cp_bits());
                let mut writable = implemented;
                if ns {
                    let sus = self.cppwr & 0xaaaa_aaaa;
                    writable &= 0x5555_5555 & !(sus >> 1);
                }
                self.cppwr = (self.cppwr & !writable) | (value & writable);
            }
            0xe000_e100..=0xe000_e11c
            | 0xe000_e180..=0xe000_e19c
            | 0xe000_e200..=0xe000_e21c
            | 0xe000_e280..=0xe000_e29c
                if ns =>
            {
                // The same register, with only this state's interrupts in
                // the value.
                let offset = word & 0x1c;
                let masked = value & self.itns_word(offset);
                self.ns = false;
                let handled = self.write_word(word, masked);
                self.ns = true;
                return handled;
            }
            0xe000_e380..=0xe000_e39c => {
                if secure {
                    let first = 16 + ((word - 0xe000_e380) / 4) * 32;
                    for k in 0..32u32 {
                        let n = first + k;
                        if (n as usize) < Exception::COUNT {
                            Sys::set(&mut self.itns, Exception(n as u16), value & (1 << k) != 0);
                        }
                    }
                }
            }
            0xe000_e400..=0xe000_e4ec if ns => {
                let first = 16 + (word - 0xe000_e400);
                for k in 0..4 {
                    let n = (first + k) as usize;
                    if n < Exception::COUNT && Sys::get(&self.itns, Exception(n as u16)) {
                        self.priority[n] = self.quantize_priority((value >> (8 * k)) as u8);
                    }
                }
            }
            0xe000_ed04 => {
                if secure || self.bfhfnmins() {
                    if value & (1 << 31) != 0 {
                        self.set_pending(Exception::NMI, true);
                    }
                    if value & (1 << 30) != 0 {
                        self.set_pending(Exception::NMI, false);
                    }
                }
                if value & (1 << 28) != 0 {
                    self.pend(Exception::PEND_SV, secure, true);
                }
                if value & (1 << 27) != 0 {
                    self.pend(Exception::PEND_SV, secure, false);
                }
                if value & (1 << 26) != 0 {
                    self.pend(Exception::SYSTICK, secure, true);
                }
                if value & (1 << 25) != 0 {
                    self.pend(Exception::SYSTICK, secure, false);
                }
            }
            0xe000_ed0c => {
                if value >> 16 != 0x05fa {
                    return true;
                }
                self.prigroup = ((value >> 8) & 7) as u8;
                if secure {
                    self.aircr_s = value & aircr::SECURE;
                }
                if value & (1 << 2) != 0 && (secure || self.aircr_s & aircr::SYSRESETREQS == 0) {
                    self.reset_requested = true;
                }
                if value & (1 << 1) != 0 {
                    self.active = [0; WORDS];
                    self.ns_active = 0;
                }
            }
            0xe000_ed10 => {
                if secure {
                    self.scr = value & 0x1e;
                } else {
                    let mut writable = SCR_BANKED;
                    if self.scr & SCR_SLEEPDEEPS == 0 {
                        writable |= SCR_SLEEPDEEP;
                    }
                    self.scr = (self.scr & !writable) | (value & writable);
                }
            }
            0xe000_ed14 => {
                let mut writable = CCR_WRITABLE;
                if hidden {
                    writable &= !ccr::BFHFNMIGN;
                }
                self.ccr = (self.ccr & !writable) | (value & writable) | CCR_RES1;
            }
            0xe000_ed18..=0xe000_ed20 => {
                let first = 4 + (word - 0xe000_ed18);
                for k in 0..4 {
                    let n = (first + k) as usize;
                    let e = Exception(n as u16);
                    let p = self.quantize_priority((value >> (8 * k)) as u8);
                    if secure {
                        self.priority[n] = p;
                    } else if self.is_banked(e) {
                        self.ns_priority[n] = p;
                    } else if n == 12 || (n == 5 && self.bfhfnmins()) {
                        self.priority[n] = p;
                    }
                }
            }
            0xe000_ed24 => {
                let shared = secure || self.bfhfnmins();
                let mut writable = SHCSR_BANKED;
                if shared {
                    writable |= shcsr::BUSFAULTENA;
                }
                if secure {
                    writable |= shcsr::SECUREFAULTENA;
                }
                self.shcsr = (self.shcsr & !writable) | (value & writable);
                // The active bits are read/write here too, each for the
                // instance `shcsr_view` reads it from (DDI 0553A.k D1.2
                // `SHCSR`). `HARDFAULTACT` and `NMIACT` are left read-only:
                // their one permitted write is a Secure clear of the
                // Non-secure bit through the alias, which is not modelled.
                let on = |bit: u32| value & (1 << bit) != 0;
                self.activate(Exception::MEM_MANAGE, secure, on(0));
                if shared {
                    self.set_active(Exception::BUS_FAULT, on(1));
                }
                self.activate(Exception::USAGE_FAULT, secure, on(3));
                if secure {
                    self.set_active(Exception::SECURE_FAULT, on(4));
                }
                self.activate(Exception::SVCALL, secure, on(7));
                // `DEMCR.SDME` reads zero, so both states may write it.
                self.set_active(Exception::DEBUG_MONITOR, on(8));
                self.activate(Exception::PEND_SV, secure, on(10));
                self.activate(Exception::SYSTICK, secure, on(11));
                self.pend(Exception::USAGE_FAULT, secure, value & (1 << 12) != 0);
                self.pend(Exception::MEM_MANAGE, secure, value & (1 << 13) != 0);
                if shared {
                    self.set_pending(Exception::BUS_FAULT, value & (1 << 14) != 0);
                }
                self.pend(Exception::SVCALL, secure, value & (1 << 15) != 0);
                if secure {
                    self.set_pending(Exception::SECURE_FAULT, value & (1 << 20) != 0);
                }
                self.pend(Exception::HARD_FAULT, secure, value & (1 << 21) != 0);
            }
            0xe000_ed28 => {
                let clear = if hidden { value & CFSR_BANKED } else { value };
                self.cfsr &= !clear;
            }
            0xe000_ed2c | 0xe000_ed38 if hidden => {}
            0xe000_ed88 if ns => {
                let writable = self.cpacr_mask() & Sys::spread(self.nsacr);
                self.cpacr = (self.cpacr & !writable) | (value & writable);
            }
            0xe000_ed8c => {
                if secure {
                    self.nsacr = value & self.cp_bits();
                }
            }
            0xe000_edd0..=0xe000_ede8 if ns => {}
            0xe000_ede4 => self.sfsr &= !value,
            0xe000_ede8 => self.sfar = value,
            0xe000_ef00 if ns => {
                let n = (value & 0x1ff) as u16;
                if usize::from(n) + 16 < Exception::COUNT && Sys::get(&self.itns, Exception(n + 16))
                {
                    self.set_pending(Exception(n + 16), true);
                }
            }
            0xe000_ef34 => {
                if !self.fp_present() {
                    return true;
                }
                let all = FPCCR_WRITABLE | fpccr_s::SECURE_ONLY | fpccr_s::CLRONRET;
                let mut writable = all;
                if ns {
                    writable &= !fpccr_s::SECURE_ONLY;
                    if self.fpccr & fpccr_s::LSPENS != 0 {
                        writable &= !fpccr::LSPEN;
                    }
                    if self.fpccr & fpccr_s::CLRONRETS != 0 {
                        writable &= !fpccr_s::CLRONRET;
                    }
                    if hidden {
                        writable &= !(fpccr::BFRDY | fpccr::HFRDY);
                    }
                }
                self.fpccr = (self.fpccr & !writable) | (value & writable);
            }
            _ => return false,
        }
        true
    }
}
