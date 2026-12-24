//! The interpreter's half of the Armv8-M Security Extension: the two
//! security states, the transitions between them, and the exception model
//! of a part that has both ([`Security::TrustZone`](super::super::Security)).
//! The system block's half — banking, attribution, the register views — is
//! `super::super::tz`.
//!
//! # Cost
//!
//! Nothing here is on the path of a part with one security state, and very
//! little is on the path of firmware that stays in Secure state:
//!
//! - **Fetches.** [`Exec::fetch_insn`](super::Exec) compares the program
//!   counter with a range of addresses known to need no check — the MPU off
//!   and every address executable in the current state — in place of the
//!   test of `MPU_CTRL` it made per instruction before. The range is
//!   established on the slow path from [`SecCache`], which remembers the
//!   attribution of the runs of memory instructions were fetched from.
//! - **Data.** The short load and store paths compare the address with one
//!   window, `Exec::sec_window`: the addresses whose access has to be
//!   attributed. It is everything in Non-secure state, where every access
//!   is checked; in Secure state it is the hull of the SAU's Non-secure
//!   regions, the only place where what an access presents to the bus
//!   depends on the address — on an RP2350 running a normal image, part of
//!   the boot ROM. Checked accesses look their page up in [`SecCache`].
//! - **Everything else** — a state transition, an exception — is rare.
//!
//! # Deviations, stated
//!
//! - A fault on a vector fetch locks the PE up, as it does on every other
//!   part this core models, rather than being arbitrated as a terminal
//!   derived exception (`DerivedLateArrival`).
//! - A fault raised while stacking or unstacking is pended (escalated to
//!   HardFault when its own exception is disabled) and entry or return
//!   carries on; the architecture's comparison of the derived exception
//!   with the one being entered is ordinary arbitration on the next step.
//! - A lazy floating-point push that faults clears `LSPACT` first, as the
//!   ARMv7-M path here does, so the fault is reported once.
//! - Caller-saved registers are zeroed on entry to a Non-secure handler
//!   only when the interrupted code was Secure. The pseudocode zeroes them
//!   on every Non-secure entry, which it may (they are UNKNOWN); silicon
//!   leaves a Non-secure context's own values alone.
//! - `MSR SP_NS` is not checked against the stack limit.
//!
//! # Sources
//!
//! *Armv8-M Architecture Reference Manual*, Arm DDI 0553A.d, chapter E2.1:
//! `PushStack`, `PushCalleeStack`, `ExceptionTaken`, `ActivateException`,
//! `ExceptionReturn`, `ValidateExceptionReturn`, `DeActivate`, `PopStack`,
//! `ConsumeExcStackFrame`, `TailChain`, `CreateException`,
//! `ExecutionPriority`, `FunctionReturn`, `BranchToNS`, `BXWritePC`,
//! `BLXWritePC`, `FetchInstr`, `ValidateAddress`, `ExecuteFPCheck`,
//! `PreserveFPState`, `UpdateFPCCR`, `LookUpSP_with_security_mode`, and the
//! instruction descriptions of `SG`, `BXNS`, `BLXNS`, `TT`, `MRS`, `MSR`,
//! `VLSTM` and `VLLDM` in chapter C2.4. No emulator source of any licence
//! was consulted (`ROADMAP.md` §1).

use super::super::isa::is_32bit;
use super::super::sys::{Access, Exception, control, exc_return, fsr};
use super::super::tz::fpccr_s;
use super::super::xpsr;
use super::{Banked, Ex, Exec, State, Target, Trap, as_stack_fault};

pub(crate) use super::super::tz::sfsr;

#[cfg(feature = "cpu-arm-v7m-fp")]
use super::super::fp;
#[cfg(feature = "cpu-arm-v7m-fp")]
use super::super::sys::fpccr;

/// `FNC_RETURN`: what `BLXNS` leaves in `LR`, and what a branch to (with
/// bit zero either way) returns from Non-secure code to the Secure caller.
pub(crate) const FNC_RETURN: u32 = 0xfeff_ffff;

/// The integrity signature at the bottom of a frame that carries the
/// callee-saved registers. Bit zero is `EXC_RETURN.FType` on a part with a
/// floating-point unit.
const INTEGRITY_SIGNATURE: u32 = 0xfefa_125b;

/// The `SG` encoding: both halfwords.
const SG: u16 = 0xe97f;

/// `RETPSR.SFPA`.
const RETPSR_SFPA: u32 = 1 << 20;
/// `RETPSR.SPREALIGN`.
const RETPSR_SPREALIGN: u32 = 1 << 9;
/// `CONTROL.SFPA`.
const CONTROL_SFPA: u32 = 1 << 3;
/// `EXC_RETURN.DCRS`.
const DCRS: u32 = 1 << 5;
/// `EXC_RETURN.Mode`: return to Thread mode.
const MODE_THREAD: u32 = 1 << 3;
/// `EXC_RETURN.SPSEL`.
const SPSEL: u32 = 1 << 2;

/// Whether an address is in the Non-secure alias of the System Control
/// Space, `0xE002E000`-`0xE002EFFF`.
#[inline]
pub(crate) const fn in_ns_alias(addr: u32) -> bool {
    addr >= 0xe002_e000 && addr < 0xe002_f000
}

/// A SecureFault with the given `SFSR` bits and, if it has one, `SFAR`.
pub(crate) const fn secure_fault(status: u32, far: Option<u32>) -> Trap {
    Trap {
        write: false,
        exc: Exception::SECURE_FAULT,
        status,
        far,
        to: Target::Secure,
    }
}

/// What the interpreter remembers about security attribution, so that it is
/// worked out for a run of memory once and not for an access at a time.
///
/// Derived from the SAU and the IDAU and from nothing else, so it is emptied
/// by a write to the SAU and it is in no snapshot.
#[derive(Debug, Clone)]
pub(crate) struct SecCache {
    /// Whether `window` has to be worked out again.
    dirty: bool,
    /// Where a data address may be Non-secure as Secure state sees it
    /// (`Sys::secure_ns_window`).
    window: (u32, u64),
    /// For each security state (Secure first), 4 KiB pages of one data
    /// attribution: the page address, bit 0 set for a valid entry and bit 1
    /// for a Non-secure page.
    data: [[u32; SecCache::DATA]; 2],
    /// For each security state, runs of addresses instructions may be
    /// fetched from in that state: `(first address, length)`, indexed by
    /// the 256-byte block of an address that found it.
    fetch: [[(u32, u32); SecCache::FETCH]; 2],
}

impl SecCache {
    /// How many data pages a state remembers. A power of two.
    const DATA: usize = 16;
    /// How many fetch runs a state remembers. A power of two.
    const FETCH: usize = 64;

    /// Nothing remembered.
    pub(crate) const fn new() -> SecCache {
        SecCache {
            dirty: true,
            window: (0, 0),
            data: [[0; SecCache::DATA]; 2],
            fetch: [[(0, 0); SecCache::FETCH]; 2],
        }
    }

    /// Attribution may have changed: forget everything.
    fn invalidate(&mut self) {
        *self = SecCache::new();
    }
}

impl State {
    /// The addresses, as `(first, length)`, at which a data access has to
    /// be attributed: all of them in Non-secure state, and in Secure state
    /// those that may be Non-secure.
    pub(crate) fn sec_window(&mut self) -> (u32, u64) {
        if !self.sys.tz {
            return (0, 0);
        }
        if self.sec.dirty {
            self.sec.dirty = false;
            self.sec.window = self.sys.secure_ns_window();
        }
        if self.ns {
            (0, 1 << 32)
        } else {
            self.sec.window
        }
    }

    /// `CONTROL.nPRIV` and `SPSEL` of the given security state.
    pub(crate) const fn control_of(&self, secure: bool) -> u32 {
        if secure != self.ns {
            self.control & (control::NPRIV | control::SPSEL)
        } else {
            self.other.control
        }
    }

    /// Set or clear `CONTROL.SPSEL` of the given security state.
    const fn set_spsel_of(&mut self, secure: bool, on: bool) {
        let word = if secure != self.ns {
            &mut self.control
        } else {
            &mut self.other.control
        };
        if on {
            *word |= control::SPSEL;
        } else {
            *word &= !control::SPSEL;
        }
    }

    /// Whether code in the given security state, in the mode the PE is in,
    /// is privileged (`CONTROL.nPRIV` is banked).
    const fn privileged_for(&self, secure: bool) -> bool {
        self.in_handler() || self.control_of(secure) & control::NPRIV == 0
    }

    /// The main (`psp` false) or process stack pointer of the given
    /// security state.
    pub(crate) const fn sp_get(&self, secure: bool, psp: bool) -> u32 {
        if secure != self.ns {
            if psp { self.psp() } else { self.msp() }
        } else if psp {
            self.other.psp
        } else {
            self.other.msp
        }
    }

    /// Write a stack pointer of the given security state.
    pub(crate) const fn sp_set(&mut self, secure: bool, psp: bool, value: u32) {
        if secure != self.ns {
            if psp {
                self.set_psp(value);
            } else {
                self.set_msp(value);
            }
        } else if psp {
            self.other.psp = value;
        } else {
            self.other.msp = value;
        }
    }

    /// Change security state: exchange every banked register with the other
    /// state's copy. The caller owes the interpreter a
    /// [`Exec::resync_security`].
    pub(crate) fn switch_security(&mut self) {
        let live = Banked {
            msp: self.msp(),
            psp: self.psp(),
            msplim: self.msplim,
            psplim: self.psplim,
            control: self.control & (control::NPRIV | control::SPSEL),
            primask: self.primask,
            faultmask: self.faultmask,
            basepri: self.basepri,
        };
        let other = ::core::mem::replace(&mut self.other, live);
        self.msplim = other.msplim;
        self.psplim = other.psplim;
        self.control = (self.control & !(control::NPRIV | control::SPSEL)) | other.control;
        self.primask = other.primask;
        self.faultmask = other.faultmask;
        self.basepri = other.basepri;
        self.sp_is_psp = false;
        self.r[13] = other.msp;
        self.sp_other = other.psp;
        self.sync_stack();
        self.sys.swap_bank();
        self.ns = !self.ns;
        debug_assert_eq!(self.ns, self.sys.ns);
    }

    /// DDI 0553 `ExecutionPriority` on a part with both security states:
    /// `raw` (`RawExecutionPriority`) boosted by the masks of both.
    pub(super) fn execution_priority_tz(&self, raw: i32, primask: bool) -> i32 {
        use super::super::tz::PRIS_NS_PRI;
        // `primask` clear asks for the priority with both `PRIMASK`s taken as
        // clear: the `WFI` wake-up test (`State::sleep_ends`).
        let live = (self.primask && primask, self.faultmask, self.basepri);
        let other = (
            self.other.primask && primask,
            self.other.faultmask,
            self.other.basepri,
        );
        let (s, n) = if self.ns {
            (other, live)
        } else {
            (live, other)
        };
        if !(s.0 || s.1 || n.0 || n.1) && s.2 == 0 && n.2 == 0 {
            return raw;
        }
        let pris = self.sys.pris();
        let bfhf = self.sys.bfhfnmins();
        let mut boosted = 256;
        if n.2 != 0 {
            let b = i32::from(n.2 & self.sys.group_mask_of(false));
            boosted = if pris { (b >> 1) + PRIS_NS_PRI } else { b };
        }
        if s.2 != 0 {
            boosted = boosted.min(i32::from(s.2 & self.sys.group_mask_of(true)));
        }
        if n.0 {
            boosted = boosted.min(if pris { PRIS_NS_PRI } else { 0 });
        }
        if s.0 {
            boosted = boosted.min(0);
        }
        if n.1 {
            boosted = boosted.min(if bfhf {
                -1
            } else if pris {
                PRIS_NS_PRI
            } else {
                0
            });
        }
        if s.1 {
            boosted = boosted.min(if bfhf { -3 } else { -1 });
        }
        boosted.min(raw)
    }
}

impl Exec<'_> {
    /// Bring what the interpreter derives from the security state back in
    /// line with it: the attributes accesses carry, whether data accesses
    /// are attributed, and the range fetched from freely.
    pub(super) fn resync_security(&mut self) {
        if !self.state.sys.tz {
            return;
        }
        let secure = !self.state.ns;
        self.attrs = self.attrs.with_secure(secure);
        self.fetch_attrs = self.fetch_attrs.with_secure(secure);
        self.sec_window = self.slow_window();
        // The other state has its own MPU.
        self.forget_fetch_runs();
    }

    /// Put the PE in Non-secure (`ns`) or Secure state.
    fn set_ns(&mut self, ns: bool) {
        if self.state.ns == ns {
            return;
        }
        // A loop that crosses between the states is not one the idle
        // tracker follows.
        self.idle.taint();
        self.state.switch_security();
        self.resync_security();
    }

    /// Run `f` with the PE in the given security state, and put it back.
    fn in_state<T>(&mut self, secure: bool, f: impl FnOnce(&mut Self) -> T) -> T {
        let was = self.state.ns;
        self.set_ns(!secure);
        let out = f(self);
        self.set_ns(was);
        out
    }

    // -----------------------------------------------------------------
    // Attribution of accesses
    // -----------------------------------------------------------------

    /// DDI 0553 `ValidateAddress` for a data access, less the MPU: whether
    /// the access is presented to the bus as Secure, or the SecureFault a
    /// Non-secure access to Secure memory raises.
    pub(super) fn sec_data(&mut self, addr: u32, bytes: u32) -> Ex<bool> {
        if !self.state.sys.tz {
            return Ok(self.attrs.secure);
        }
        let ns_state = self.state.ns;
        let mut ns = self.data_ns(addr);
        let last = addr.wrapping_add(bytes - 1);
        if last & !0x1f != addr & !0x1f {
            // An unaligned access into the next granule: Non-secure only
            // if both ends are.
            ns &= self.data_ns(last);
        }
        if ns_state && !ns {
            return Err(secure_fault(sfsr::AUVIOL | sfsr::SFARVALID, Some(addr)));
        }
        Ok(!ns)
    }

    /// Whether a data address is Non-secure as the current state sees it.
    fn data_ns(&mut self, addr: u32) -> bool {
        let state = usize::from(self.state.ns);
        let page = addr & !0xfff;
        let slot = (addr >> 12) as usize & (SecCache::DATA - 1);
        let entry = self.state.sec.data[state][slot];
        if entry & !2 == page | 1 {
            return entry & 2 != 0;
        }
        let secure = !self.state.ns;
        match self.state.sys.page_attribution(addr, false, secure) {
            Some(ns) => {
                self.state.sec.data[state][slot] = page | 1 | (u32::from(ns) << 1);
                ns
            }
            // A page with more than one attribution is asked an address at
            // a time.
            None => self.state.sys.attribution(addr, false, secure).ns,
        }
    }

    /// Whether instructions may be fetched from around `pc` with nothing
    /// asked — every address of the run executable in the current state,
    /// with that state's MPU — and if so the run, clipped to `pc`'s page.
    /// The caller has established that the MPU is off.
    pub(super) fn fetch_free(&mut self, pc: u32) -> Option<(u32, u32)> {
        let page = pc & !0xfff;
        if !self.state.sys.tz {
            return Some((page, 0x1000));
        }
        let state = usize::from(self.state.ns);
        let slot = (pc >> 8) as usize & (SecCache::FETCH - 1);
        let (lo, len) = self.state.sec.fetch[state][slot];
        if pc.wrapping_sub(lo) < len {
            return Some((lo, len));
        }
        let secure = !self.state.ns;
        let sys = &self.state.sys;
        let ok = |at: u32| sys.attribution(at, true, secure).ns != secure;
        if !ok(pc) {
            return None;
        }
        // In 64 bits: the top page's end is 2^32, which a u32 cannot hold,
        // and a branch to 0xFFFFFFFE (an erased vector) lands there.
        let page = u64::from(page);
        let (mut lo, mut hi) = (u64::from(pc & !0x1f), u64::from(pc & !0x1f) + 0x20);
        while lo > page && ok((lo - 0x20) as u32) {
            lo -= 0x20;
        }
        while hi < page + 0x1000 && ok(hi as u32) {
            hi += 0x20;
        }
        let run = (lo as u32, (hi - lo) as u32);
        self.state.sec.fetch[state][slot] = run;
        Some(run)
    }

    /// One instruction halfword from an address not known to be free
    /// (DDI 0553 `ValidateAddress` for a fetch): attribution, then the MPU
    /// of the security state the *address* belongs to, then the bus.
    pub(super) fn fetch_tz(&mut self, addr: u32) -> Ex<u16> {
        let secure = !self.state.ns;
        let attr = self.state.sys.attribution(addr, true, secure);
        if secure {
            if attr.ns {
                return Err(secure_fault(sfsr::INVTRAN, None));
            }
        } else if !attr.ns && !attr.nsc {
            return Err(secure_fault(sfsr::INVEP, None));
        }
        let mpu_secure = !attr.ns;
        if mpu_secure == secure {
            if self.state.sys.mpu_enabled() {
                let privileged = self.state.privileged();
                self.check_mpu_enabled(addr, 2, Access::Fetch, privileged)?;
            } else if self.default_xn(addr) {
                // The default map's execute-never, as without the Security
                // Extension (`Exec::fetch`).
                return Err(self.mpu_fault(addr, Access::Fetch));
            }
        } else {
            // Non-secure code landing on a secure gateway: the Secure MPU,
            // at the privilege Secure state has in this mode.
            let privileged = self.state.privileged_for(mpu_secure);
            let prio = self.state.execution_priority();
            let permitted = self.state.sys.with_view(mpu_secure, |sys| {
                sys.mpu_permits(addr, Access::Fetch, privileged, prio)
            });
            if !permitted {
                return Err(Trap {
                    write: false,
                    exc: Exception::MEM_MANAGE,
                    status: fsr::MM_IACCVIOL,
                    far: None,
                    to: Target::Secure,
                });
            }
        }
        self.fetch_bus(addr, self.fetch_attrs.with_secure(mpu_secure))
    }

    /// DDI 0553 `FetchInstr` from an address not known to be free: both
    /// halfwords checked, and from Non-secure state into Secure memory
    /// nothing but an `SG` wholly inside it.
    pub(super) fn fetch_insn_tz(&mut self, pc: u32) -> Ex<(u16, u16)> {
        let first = self.fetch(pc)?;
        let wide = is_32bit(first);
        let second = if wide {
            self.fetch(pc.wrapping_add(2))?
        } else {
            0
        };
        if self.state.ns {
            let sys = &self.state.sys;
            let first_ns = sys.attribution(pc, true, false).ns;
            let crossed = wide && sys.attribution(pc.wrapping_add(2), true, false).ns != first_ns;
            if crossed || (!first_ns && (first != SG || second != SG)) {
                return Err(secure_fault(sfsr::INVEP, None));
            }
        }
        Ok((first, second))
    }

    // -----------------------------------------------------------------
    // The System Control Space
    // -----------------------------------------------------------------

    /// Read a word through the Non-secure alias: the Non-secure view from
    /// Secure state, and RES0 from Non-secure state.
    pub(super) fn read_ns_alias(&mut self, addr: u32) -> u32 {
        if self.state.ns {
            return 0;
        }
        let debug = self.attrs.debug;
        let sys = &mut self.state.sys;
        sys.swap_bank();
        let word = sys.read_word(addr - 0x2_0000, debug).unwrap_or(0);
        sys.swap_bank();
        word
    }

    /// [`Exec::write_ppb`] on a part with both security states.
    pub(super) fn write_ppb_tz(&mut self, addr: u32, bytes: u32, value: u32) -> Ex {
        if in_ns_alias(addr) {
            if self.state.ns {
                return Ok(());
            }
            self.state.sys.swap_bank();
            let wrote = self.write_ppb_word(addr - 0x2_0000, bytes, value);
            self.state.sys.swap_bank();
            wrote?;
        } else {
            self.write_ppb_word(addr, bytes, value)?;
            if matches!(addr & !3, 0xe000_edd0..=0xe000_ede0) {
                // The SAU moved: every remembered attribution is void.
                self.state.sec.invalidate();
            }
        }
        self.resync_security();
        Ok(())
    }

    // -----------------------------------------------------------------
    // Special registers
    // -----------------------------------------------------------------

    /// `MRS` of a `_NS` register (`SYSm[7]` set): the Non-secure register
    /// from Secure state, zero from Non-secure state.
    pub(super) fn read_special_ns(&self, sysm: u8) -> u32 {
        let state = &*self.state;
        if state.ns {
            return 0;
        }
        let privileged = state.privileged();
        let n = &state.other;
        match sysm {
            0x88 if privileged => n.msp,
            0x89 if privileged => n.psp,
            0x8a if privileged => n.msplim,
            0x8b if privileged => n.psplim,
            0x90 if privileged => u32::from(n.primask),
            0x91 if privileged => u32::from(n.basepri),
            0x93 if privileged => u32::from(n.faultmask),
            0x94 => n.control | (state.control & control::FPCA),
            0x98 => {
                let psp = !state.in_handler() && n.control & control::SPSEL != 0;
                state.sp_get(false, psp)
            }
            _ => 0,
        }
    }

    /// `MSR` of `CONTROL` or of a `_NS` register on a part with both
    /// security states.
    pub(super) fn write_special_tz(&mut self, sysm: u8, value: u32) {
        let privileged = self.state.privileged();
        let secure = !self.state.ns;
        let fp = self.fp_present();
        if sysm == 20 {
            if privileged {
                let mut control = self.state.control & !(control::NPRIV | control::SPSEL);
                control |= value & (control::NPRIV | control::SPSEL);
                if fp && (secure || self.state.sys.nsacr & (1 << 10) != 0) {
                    control = (control & !control::FPCA) | (value & control::FPCA);
                }
                self.state.control = control;
            }
            if fp && secure {
                self.state.control = (self.state.control & !CONTROL_SFPA) | (value & CONTROL_SFPA);
            }
            self.state.sync_stack();
            return;
        }
        if !secure {
            return;
        }
        if sysm == 0x98 {
            let psp = !self.state.in_handler() && self.state.other.control & control::SPSEL != 0;
            self.state.sp_set(false, psp, value & !3);
            return;
        }
        if !privileged {
            return;
        }
        let quantized = self.state.sys.quantize_priority(value as u8);
        let unmasked = self.state.execution_priority() > -1;
        let n = &mut self.state.other;
        match sysm {
            0x88 => n.msp = value & !3,
            0x89 => n.psp = value & !3,
            0x8a => n.msplim = value & !7,
            0x8b => n.psplim = value & !7,
            0x90 => n.primask = value & 1 != 0,
            0x91 => n.basepri = quantized,
            0x93 => {
                if value & 1 == 0 || unmasked {
                    n.faultmask = value & 1 != 0;
                }
            }
            0x94 => {
                n.control = value & (control::NPRIV | control::SPSEL);
                if fp {
                    self.state.control =
                        (self.state.control & !control::FPCA) | (value & control::FPCA);
                }
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------
    // Instructions
    // -----------------------------------------------------------------

    /// `SG`: in Secure memory, enter Secure state. From Non-secure state
    /// that is a call through a gateway, so `LR[0]` is cleared to make the
    /// return a transition back and Secure floating-point is marked
    /// inactive. In Non-secure memory it is a `NOP`.
    pub(super) fn secure_gateway(&mut self) {
        let secure = !self.state.ns;
        if self.state.sys.attribution(self.insn_addr, true, secure).ns {
            return;
        }
        if !secure {
            self.state.r[14] &= !1;
            self.state.control &= !CONTROL_SFPA;
            self.set_ns(false);
        }
        self.state.set_itstate(0);
        self.it_settled = true;
    }

    /// DDI 0553 `BranchToNS`: a branch from Secure state that leaves it
    /// when bit zero of the target is clear.
    fn branch_to_ns(&mut self, target: u32) {
        self.state.xpsr |= xpsr::T;
        if target & 1 == 0 {
            self.state.control &= !CONTROL_SFPA;
            self.set_ns(true);
        }
        self.state.r[15] = target & !1;
        self.branched = true;
        self.cycle(2);
    }

    /// `BXNS` and `BLXNS`.
    pub(super) fn bxns(&mut self, link: bool, rm: u8) -> Ex {
        if self.state.ns {
            return Err(Trap::UNDEFINED);
        }
        let target = self.reg(rm);
        if !link {
            // `BXWritePC`: a function or exception return first.
            if target | 1 == FNC_RETURN {
                return self.function_return();
            }
            if self.state.in_handler() && target >> 24 == 0xff {
                return self.exception_return_from(target, None);
            }
            self.branch_to_ns(target);
            return Ok(());
        }
        let next = self.insn_addr.wrapping_add(2) | 1;
        if target & 1 == 0 {
            // A call out of Secure state: the return address and the part
            // of the PSR the callee must not see go on the Secure stack,
            // and the callee gets `FNC_RETURN` to come back through.
            let sp = self.state.r[13].wrapping_sub(8);
            self.check_sp_writeback(13, sp)?;
            let privileged = self.state.privileged();
            let saved = (self.state.xpsr & xpsr::EXCEPTION)
                | if self.state.control & CONTROL_SFPA != 0 {
                    RETPSR_SFPA
                } else {
                    0
                };
            self.write_mem(sp, 4, next, privileged)?;
            self.write_mem(sp.wrapping_add(4), 4, saved, privileged)?;
            self.state.r[13] = sp;
            self.state.r[14] = FNC_RETURN;
            if self.state.in_handler() {
                // Not which handler: the reset exception number, which is
                // non-zero and names none.
                self.state.xpsr = (self.state.xpsr & !xpsr::EXCEPTION) | 1;
            }
        } else {
            self.state.r[14] = next;
        }
        self.branch_to_ns(target);
        Ok(())
    }

    /// DDI 0553 `FunctionReturn`: a branch to `FNC_RETURN` pops the return
    /// address and the partial PSR `BLXNS` pushed off the Secure stack and
    /// re-enters Secure state.
    pub(super) fn function_return(&mut self) -> Ex {
        let handler = self.state.in_handler();
        let psp = !handler && self.state.control_of(true) & control::SPSEL != 0;
        let frame = self.state.sp_get(true, psp);
        let privileged = self.state.privileged_for(true);
        let read = self.in_state(true, |this| {
            let psr = this.read_mem(frame.wrapping_add(4), 4, privileged)?;
            let pc = this.read_mem(frame, 4, privileged)?;
            Ok((psr, pc))
        });
        let (psr, pc) = match read {
            Ok(words) => words,
            Err(trap) => {
                // The Secure stack's fault, taken to Secure state.
                let mut trap: Trap = as_stack_fault(trap, false);
                if trap.exc != Exception::BUS_FAULT {
                    trap.to = Target::Secure;
                }
                return Err(trap);
            }
        };
        let ipsr = self.state.xpsr & xpsr::EXCEPTION;
        let stacked = psr & xpsr::EXCEPTION;
        if !((ipsr == 0 && stacked == 0) || (ipsr == 1 && stacked != 0)) {
            return Err(Trap {
                to: Target::Secure,
                ..Trap::INVPC
            });
        }
        self.set_ns(false);
        self.state.sp_set(true, psp, frame.wrapping_add(8));
        self.state.xpsr = (self.state.xpsr & !(xpsr::EXCEPTION | xpsr::IT_MASK | xpsr::T))
            | stacked
            | if pc & 1 != 0 { xpsr::T } else { 0 };
        self.it_settled = true;
        self.state.control = (self.state.control & !CONTROL_SFPA)
            | if psr & RETPSR_SFPA != 0 {
                CONTROL_SFPA
            } else {
                0
            };
        self.state.sync_stack();
        self.state.r[15] = pc & !1;
        self.branched = true;
        self.cycle(2);
        Ok(())
    }

    /// `TT`, `TTT`, `TTA` and `TTAT`.
    pub(super) fn test_target(&mut self, rd: u8, rn: u8, unpriv: bool, alt: bool) -> Ex {
        if alt && self.state.ns {
            return Err(Trap::UNDEFINED);
        }
        let addr = self.reg(rn);
        let secure = !self.state.ns;
        let mpu_secure = alt != secure;
        let privileged = self.state.privileged();
        let mpu_privileged = !unpriv && self.state.privileged_for(mpu_secure);
        let negative = self.state.execution_priority() < 0;
        let resp = self
            .state
            .sys
            .tt_response_tz(addr, alt, privileged, mpu_privileged, negative);
        self.set_reg(rd, resp);
        Ok(())
    }

    /// DDI 0553 `CheckCPEnabled` for the instruction being executed.
    pub(super) fn cp_check(&mut self, cp: u8) -> Ex {
        let privileged = self.state.privileged();
        let secure = !self.state.ns;
        match self.state.sys.check_cp(cp, privileged, secure) {
            Ok(()) => Ok(()),
            Err(to_secure) => Err(Trap {
                to: if to_secure {
                    Target::Secure
                } else {
                    Target::NonSecure
                },
                ..Trap::NOCP
            }),
        }
    }

    /// A coprocessor instruction on a part with both security states:
    /// `CPACR` of the current state, then `NSACR` and `CPPWR`.
    pub(super) fn coproc_tz(&mut self, cp: u8, raw: u32, privileged: bool) -> Ex {
        if cp < 8 {
            self.cp_check(cp)?;
            return self.coprocessor(cp, raw, privileged);
        }
        if cp != 10 && cp != 11 {
            return Err(Trap::NOCP);
        }
        // `VLSTM` and `VLLDM`: `1110 1100 00x0 nnnn 0000 1010 0000 0000`,
        // with bit 20 choosing the load. Available in Secure state whether
        // or not there is a floating-point unit (without one, `NOP`s).
        if raw & 0xffe0_ffff == 0xec20_0a00 {
            if self.state.ns {
                return Err(Trap::UNDEFINED);
            }
            let rn = ((raw >> 16) & 0xf) as u8;
            #[cfg(feature = "cpu-arm-v7m-fp")]
            if self.fp_present() {
                return self.lazy_multiple(raw & (1 << 20) != 0, rn);
            }
            let _ = rn;
            return Ok(());
        }
        self.cp_check(10)?;
        Err(Trap::UNDEFINED)
    }

    // -----------------------------------------------------------------
    // Faults
    // -----------------------------------------------------------------

    /// DDI 0553 `CreateException`: record a fault's status and work out
    /// which exception it becomes, in which security state, and whether it
    /// is a lockup instead.
    fn resolve(&mut self, trap: Trap) -> (Exception, bool, bool) {
        let current = !self.state.ns;
        let sys = &mut self.state.sys;
        let mut secure = match trap.to {
            Target::Auto => sys.targets_secure(trap.exc, current),
            Target::Secure => true,
            Target::NonSecure => false,
        };
        match trap.exc {
            Exception::SECURE_FAULT => {
                sys.sfsr |= trap.status;
                if let Some(far) = trap.far {
                    sys.sfar = far;
                }
            }
            Exception::MEM_MANAGE => {
                sys.set_cfsr_of(secure, trap.status);
                if let Some(far) = trap.far {
                    sys.set_mmfar_of(secure, far);
                }
            }
            Exception::BUS_FAULT => {
                sys.cfsr |= trap.status;
                if let Some(far) = trap.far {
                    sys.bfar = far;
                }
            }
            _ => sys.set_cfsr_of(secure, trap.status),
        }
        let prio = self.state.execution_priority();
        let sys = &mut self.state.sys;
        let mut exc = trap.exc;
        if matches!(exc.0, 4..=7 | 11)
            && (!sys.enabled_for(exc, secure) || sys.priority_for(exc, secure, true) >= prio)
        {
            sys.hfsr |= fsr::HF_FORCED;
            exc = Exception::HARD_FAULT;
            secure = sys.targets_secure(Exception::HARD_FAULT, secure);
        }
        let lockup = exc == Exception::HARD_FAULT && sys.priority_for(exc, secure, true) >= prio;
        (exc, secure, lockup)
    }

    /// [`Exec::take_trap`] on a part with both security states.
    pub(super) fn tz_take_trap(&mut self, trap: Trap, return_address: u32) {
        let (exc, secure, lockup) = self.resolve(trap);
        if lockup {
            self.lockup();
            return;
        }
        self.tz_entry(exc, secure, return_address);
    }

    /// A fault raised by exception entry or return itself: recorded and
    /// pended, to be arbitrated like any other pending exception.
    fn derive(&mut self, trap: Trap) {
        let (exc, secure, _) = self.resolve(trap);
        self.state.sys.pend(exc, secure, true);
    }

    /// One word of a frame being pushed, on the current state's stack.
    /// Returns whether it was written; a fault is pended.
    fn push_word(&mut self, at: u32, value: u32, privileged: bool) -> bool {
        if at < self.stack_floor {
            return true;
        }
        match self.write_mem(at, 4, value, privileged) {
            Ok(()) => true,
            Err(trap) => {
                self.derive(as_stack_fault(trap, true));
                false
            }
        }
    }

    // -----------------------------------------------------------------
    // Exception entry
    // -----------------------------------------------------------------

    /// DDI 0553 `ExceptionEntry`: push the frame on the current state's
    /// stack (`PushStack`), then enter the handler in the state it targets
    /// (`ExceptionTaken`).
    ///
    /// Unrefusable to an access observer, and the end of an armed pass, as
    /// `Exec::exception_entry` is.
    pub(super) fn tz_entry(&mut self, exc: Exception, to_secure: bool, return_address: u32) {
        if self.access.is_some() {
            self.access_unrefusable(true);
        }
        self.tz_entry_made(exc, to_secure, return_address);
        if self.access.is_some() {
            self.access_delivered();
        }
    }

    /// [`Exec::tz_entry`] itself.
    fn tz_entry_made(&mut self, exc: Exception, to_secure: bool, return_address: u32) {
        #[cfg(feature = "cpu-arm-v7m-observe")]
        {
            self.instruction_data = false;
        }
        self.count_exception(exc);
        self.state.asleep = false;
        self.spin.interrupt();
        if ::core::mem::take(&mut self.svc_entry) {
            self.idle.call();
        } else {
            self.idle.taint();
        }
        let secure = !self.state.ns;
        let fpca = self.fp_present() && self.state.control & control::FPCA != 0;
        let fp_frame = fpca && (secure || self.state.sys.nsacr & (1 << 10) != 0);
        let ts = fp_frame && secure && self.state.sys.fpccr & fpccr_s::TS != 0;
        let framesize = match (fp_frame, ts) {
            (false, _) => exc_return::BASIC_FRAME,
            (true, false) => exc_return::EXTENDED_FRAME,
            (true, true) => 0xa8,
        };
        let sp = self.state.r[13];
        let realign = sp & 4 != 0;
        let frame = sp.wrapping_sub(framesize) & !4;
        let psp = self.state.sp_is_psp;
        let over = self.sp_violates(psp, frame);
        self.stack_floor = 0;
        if over {
            self.stack_floor = if psp {
                self.state.psplim
            } else {
                self.state.msplim
            };
        }
        let privileged = self.state.privileged();
        let mut retpsr = self.state.xpsr & !(RETPSR_SPREALIGN | RETPSR_SFPA);
        if realign {
            retpsr |= RETPSR_SPREALIGN;
        }
        if secure && self.state.control & CONTROL_SFPA != 0 {
            retpsr |= RETPSR_SFPA;
        }
        let words = [
            self.state.r[0],
            self.state.r[1],
            self.state.r[2],
            self.state.r[3],
            self.state.r[12],
            self.state.r[14],
            return_address,
            retpsr,
        ];
        let mut ok = true;
        for (k, value) in words.iter().enumerate() {
            if ok {
                ok = self.push_word(frame.wrapping_add((k as u32) * 4), *value, privileged);
            }
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if fpca {
            self.push_fp(frame, ok, ts, privileged);
        }
        let _ = ts;
        if over {
            self.state.r[13] = self.stack_floor;
            self.stack_floor = 0;
            self.derive(Trap::STKOF);
        } else {
            self.state.r[13] = frame;
        }
        let mut lr = 0xffff_ff80 | DCRS;
        if secure {
            lr |= exc_return::S;
        }
        if !fpca {
            lr |= exc_return::FP_FRAME;
        }
        if !self.state.in_handler() {
            lr |= MODE_THREAD;
        }
        self.state.r[14] = lr;
        self.taken(exc, to_secure, false);
        self.cycle(12);
    }

    /// DDI 0553 `PushCalleeStack`: the integrity signature and `R4`-`R11`,
    /// below the frame on the Secure stack the interrupted code was using.
    fn push_callee(&mut self, tail_chain: bool) {
        let lr = self.state.r[14];
        // Tail-chaining, `CONTROL.SPSEL` no longer says which stack the
        // frame is on; `EXC_RETURN` does.
        let (psp, handler) = if tail_chain {
            (
                lr & MODE_THREAD != 0 && lr & SPSEL != 0,
                lr & MODE_THREAD == 0,
            )
        } else {
            (self.state.sp_is_psp, self.state.in_handler())
        };
        let frame = self.state.sp_get(true, psp).wrapping_sub(0x28);
        let privileged = handler || self.state.control_of(true) & control::NPRIV == 0;
        let signature = if self.fp_present() {
            (INTEGRITY_SIGNATURE & !1) | ((lr >> 4) & 1)
        } else {
            INTEGRITY_SIGNATURE
        };
        let regs = self.state.r;
        self.in_state(true, |this| {
            let limit = if psp {
                this.state.psplim
            } else {
                this.state.msplim
            };
            let over = this.sp_violates(psp, frame);
            this.stack_floor = if over { limit } else { 0 };
            let mut ok = this.push_word(frame, signature, privileged);
            for k in 0..8u32 {
                if ok {
                    let at = frame.wrapping_add(8 + 4 * k);
                    ok = this.push_word(at, regs[4 + k as usize], privileged);
                }
            }
            this.stack_floor = 0;
            if over {
                this.state.sp_set(true, psp, limit);
                this.derive(Trap::STKOF);
            } else {
                this.state.sp_set(true, psp, frame);
            }
        });
    }

    /// DDI 0553 `ExceptionTaken` and `ActivateException`: finish
    /// `EXC_RETURN` (already in `LR`), protect the interrupted Secure
    /// context from a Non-secure handler, and start the handler.
    fn taken(&mut self, exc: Exception, to_secure: bool, tail_chain: bool) {
        self.it_settled = true;
        self.state.event = true;
        let mut lr = self.state.r[14];
        let from_secure = lr & exc_return::S != 0;
        if from_secure {
            if to_secure {
                // Tail-chained from a Non-secure handler: the callee-saved
                // registers it was shielded from are still on the stack.
                if tail_chain && lr & exc_return::ES == 0 {
                    lr &= !DCRS;
                }
            } else {
                if lr & DCRS != 0 && !(tail_chain && lr & exc_return::ES == 0) {
                    self.push_callee(tail_chain);
                }
                lr |= DCRS;
            }
        }
        lr &= !(SPSEL | exc_return::ES);
        if self.state.control_of(to_secure) & control::SPSEL != 0 {
            lr |= SPSEL;
        }
        if to_secure {
            lr |= exc_return::ES;
        }
        self.state.r[14] = lr;
        if !to_secure && from_secure {
            // Nothing of the Secure context reaches the Non-secure handler
            // in a register.
            self.state.r[..13].fill(0);
            self.state.xpsr &= xpsr::EXCEPTION | xpsr::T;
        }
        self.set_ns(!to_secure);
        self.state.control &= !(control::SPSEL | control::FPCA | CONTROL_SFPA);
        self.state.xpsr = (self.state.xpsr & !(xpsr::EXCEPTION | xpsr::IT_MASK))
            | (u32::from(exc.0) & xpsr::EXCEPTION);
        self.state.sync_stack();
        self.state.sys.pend(exc, to_secure, false);
        self.state.sys.activate(exc, to_secure, true);
        self.state.exclusive = None;
        let vector = self.state.sys.vtor.wrapping_add(exc.vector_offset());
        match self.read_vector(vector) {
            Some(entry) => {
                self.state.r[15] = entry & !1;
                self.set_flag(xpsr::T, entry & 1 != 0);
            }
            None => {
                self.state.sys.hfsr |= fsr::HF_VECTTBL;
                self.state.locked_up = true;
                self.state.r[15] = self.lockup_address();
            }
        }
        self.branched = true;
    }

    // -----------------------------------------------------------------
    // Exception return
    // -----------------------------------------------------------------

    /// A fault raised by an exception return: the frame is still on the
    /// stack, so the fault is entered as a tail-chain on `exc_ret`
    /// (DDI 0553 `InstructionAdvance`).
    fn return_fault(&mut self, trap: Trap, exc_ret: u32) -> Ex {
        let (exc, secure, lockup) = self.resolve(trap);
        if lockup {
            self.lockup();
            return Ok(());
        }
        self.tail_chain(exc, secure, exc_ret);
        Ok(())
    }

    /// DDI 0553 `TailChain`.
    fn tail_chain(&mut self, exc: Exception, secure: bool, exc_ret: u32) {
        self.count_exception(exc);
        self.idle.taint();
        self.state.r[14] = if self.fp_present() {
            exc_ret
        } else {
            exc_ret | exc_return::FP_FRAME
        };
        self.taken(exc, secure, true);
        self.cycle(6);
    }

    /// DDI 0553 `DeActivate`.
    fn deactivate(&mut self, returning: Exception, secure: bool) {
        let bfhf = self.state.sys.bfhfnmins();
        let raw = self.state.sys.raw_priority_tz();
        let sys = &mut self.state.sys;
        match raw {
            -1 => sys.activate(Exception::HARD_FAULT, !bfhf, false),
            -2 => sys.activate(Exception::NMI, !bfhf, false),
            -3 => sys.activate(Exception::HARD_FAULT, true, false),
            _ => sys.activate(returning, secure, false),
        }
        if raw >= 0 {
            if secure != self.state.ns {
                self.state.faultmask = false;
            } else {
                self.state.other.faultmask = false;
            }
        }
    }

    /// DDI 0553 `ExceptionReturn`, `ValidateExceptionReturn` and
    /// `PopStack`.
    #[allow(clippy::too_many_lines)] // One sequence; the order is the specification.
    pub(super) fn tz_exception_return(&mut self, mut magic: u32) -> Ex {
        let returning = self.state.current_exception();
        let current = !self.state.ns;
        self.it_settled = true;
        // `ValidateExceptionReturn`.
        let mut es = magic & exc_return::ES != 0;
        let mut invalid = None;
        if (!current || !es) && (magic & DCRS == 0 || es) {
            // A Non-secure handler may neither retire a Secure exception
            // nor claim a frame with the callee-saved registers.
            es = false;
            invalid = Some(secure_fault(sfsr::INVER, None));
            // And the value the fault's handler is given says so.
            magic &= !exc_return::ES;
        } else if !self.state.sys.is_active_for(returning, es) {
            invalid = Some(Trap::INVPC);
        }
        self.state.set_spsel_of(es, magic & SPSEL != 0);
        self.deactivate(returning, es);
        if let Some(trap) = invalid {
            return self.return_fault(trap, magic);
        }
        let to_secure = magic & exc_return::S != 0;
        self.state.event = true;
        // An external input still asserted as its handler returns pends
        // again now, in time to be tail-chained.
        if let Some(n) = (returning.0 as usize).checked_sub(16)
            && self.leveled
            && self
                .levels
                .get(n / 32)
                .is_some_and(|w| w & (1 << (n % 32)) != 0)
        {
            self.state.sys.set_pending(returning, true);
        }
        let fp_frame = self.fp_present() && magic & exc_return::FP_FRAME == 0;
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if self.fp_present()
            && self.state.sys.fpccr & fpccr_s::CLRONRET != 0
            && self.state.control & control::FPCA != 0
        {
            if self.state.sys.fpccr_of(true) & fpccr::LSPACT != 0 {
                return self.return_fault(secure_fault(sfsr::LSERR, None), magic);
            }
            self.clear_fp(false);
        }
        if let Some(c) = self.state.sys.candidate()
            && c.priority < self.state.execution_priority()
        {
            self.tail_chain(c.exc, c.secure, magic);
            return Ok(());
        }
        if magic & 2 != 0 {
            return self.return_fault(Trap::INVPC, magic);
        }
        self.set_ns(!to_secure);

        // `PopStack`, from the stack of the state and mode returned to.
        let thread = magic & MODE_THREAD != 0;
        let psp = thread && self.state.control & control::SPSEL != 0;
        let privileged = !thread || self.state.control & control::NPRIV == 0;
        let base = self.state.sp_get(to_secure, psp);
        let callee = to_secure && (magic & exc_return::ES == 0 || magic & DCRS == 0);
        let mut frame = base;
        if callee {
            let expected = if self.fp_present() {
                (INTEGRITY_SIGNATURE & !1) | ((magic >> 4) & 1)
            } else {
                INTEGRITY_SIGNATURE
            };
            match self.read_mem(frame, 4, privileged) {
                Ok(signature) if signature == expected => {}
                Ok(_) => return self.return_fault(secure_fault(sfsr::INVIS, None), magic),
                Err(trap) => return self.return_fault(as_stack_fault(trap, false), magic),
            }
            for k in 0..8u32 {
                match self.read_mem(frame.wrapping_add(8 + 4 * k), 4, privileged) {
                    Ok(value) => self.state.r[4 + k as usize] = value,
                    Err(trap) => return self.return_fault(as_stack_fault(trap, false), magic),
                }
            }
            frame = frame.wrapping_add(0x28);
        }
        let mut words = [0u32; 8];
        for (k, slot) in words.iter_mut().enumerate() {
            match self.read_mem(frame.wrapping_add((k as u32) * 4), 4, privileged) {
                Ok(value) => *slot = value,
                Err(trap) => return self.return_fault(as_stack_fault(trap, false), magic),
            }
        }
        let psr = words[7];
        if thread != (psr & xpsr::EXCEPTION == 0) {
            // The frame's `IPSR` contradicts the mode being returned to.
            return self.return_fault(Trap::INVPC, magic);
        }
        #[allow(unused_mut)]
        let mut ts = false;
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if self.fp_present() {
            if fp_frame {
                ts = to_secure && self.state.sys.fpccr & fpccr_s::TS != 0;
                if let Err(trap) = self.pop_fp(frame, to_secure, ts, privileged) {
                    return self.return_fault(trap, magic);
                }
            }
            if fp_frame {
                self.state.control |= control::FPCA;
            } else {
                self.state.control &= !control::FPCA;
            }
        }
        self.state.r[0] = words[0];
        self.state.r[1] = words[1];
        self.state.r[2] = words[2];
        self.state.r[3] = words[3];
        self.state.r[12] = words[4];
        self.state.r[14] = words[5];
        // `ConsumeExcStackFrame`.
        let mut size = if callee { 0x48 } else { 0x20 };
        if fp_frame {
            size += if ts { 0x88 } else { 0x48 };
        }
        let mut sp = base.wrapping_add(size);
        if psr & RETPSR_SPREALIGN != 0 {
            sp |= 4;
        }
        self.state.sp_set(to_secure, psp, sp);
        if to_secure {
            self.state.control = (self.state.control & !CONTROL_SFPA)
                | if psr & RETPSR_SFPA != 0 {
                    CONTROL_SFPA
                } else {
                    0
                };
        }
        self.state.xpsr = psr & (xpsr::WRITABLE | xpsr::EXCEPTION);
        self.state.sync_stack();
        self.state.r[15] = words[6] & !1;
        self.state.exclusive = None;
        self.branched = true;
        self.cycle(10);
        Ok(())
    }
}

/// The floating-point half: the frame's extension, lazy preservation with
/// an owner, `VLSTM` and `VLLDM`.
#[cfg(feature = "cpu-arm-v7m-fp")]
impl Exec<'_> {
    /// Zero `S0`-`S15` (all thirty-two with `all`) and `FPSCR`.
    fn clear_fp(&mut self, all: bool) {
        for k in 0..if all { 32 } else { 16 } {
            self.state.fp.set_s(k, 0);
        }
        self.state.fp.fpscr = 0;
    }

    /// `PushStack`'s floating-point half: refuse a frame that must not be
    /// made, write it, or reserve it.
    fn push_fp(&mut self, frame: u32, mut ok: bool, ts: bool, privileged: bool) {
        let secure = !self.state.ns;
        let owner = self.state.sys.fpccr & fpccr_s::S != 0;
        if self.state.sys.fpccr_of(owner) & fpccr::LSPACT != 0 {
            // A context that is active while another's push is still owed.
            self.derive(secure_fault(sfsr::LSERR, None));
            return;
        }
        if !secure && self.state.sys.nsacr & (1 << 10) == 0 {
            self.derive(Trap {
                to: Target::Secure,
                ..Trap::NOCP
            });
            return;
        }
        let base = frame.wrapping_add(exc_return::FP_OFFSET);
        if self.state.sys.fpccr & fpccr::LSPEN != 0 {
            self.update_fpccr(base, true);
            return;
        }
        if ok && let Err(trap) = self.cp_check(10) {
            self.derive(trap);
            ok = false;
        }
        for k in 0..16u32 {
            if ok {
                let value = self.state.fp.s(k as u8);
                ok = self.push_word(base.wrapping_add(k * 4), value, privileged);
            }
        }
        if ok {
            let fpscr = self.state.fp.fpscr;
            ok = self.push_word(base.wrapping_add(0x40), fpscr, privileged);
        }
        if ts {
            for k in 0..16u32 {
                if ok {
                    let value = self.state.fp.s(16 + k as u8);
                    ok = self.push_word(base.wrapping_add(0x48 + k * 4), value, privileged);
                }
            }
            // Secure registers do not outlive the push — where the
            // coprocessor could be reached at all.
            if self.cp_check(10).is_ok() {
                self.clear_fp(true);
            }
        }
    }

    /// DDI 0553 `UpdateFPCCR`: reserve the floating-point frame at `base`
    /// for the current state, recording what a deferred push will need.
    fn update_fpccr(&mut self, base: u32, apply_limit: bool) {
        let secure = !self.state.ns;
        let prio = self.state.execution_priority();
        let privileged = self.state.privileged();
        let thread = !self.state.in_handler();
        let violates = apply_limit && self.sp_violates(self.state.sp_is_psp, base);
        let sys = &mut self.state.sys;
        sys.fpcar = base & !7;
        let mut word = sys.fpccr
            & !(fpccr::SPLIMVIOL
                | fpccr::USER
                | fpccr::THREAD
                | fpccr::HFRDY
                | fpccr::BFRDY
                | fpccr::MMRDY
                | fpccr::UFRDY
                | fpccr::MONRDY
                | fpccr_s::SFRDY
                | fpccr_s::S);
        word |= fpccr::LSPACT;
        if violates {
            word |= fpccr::SPLIMVIOL;
        }
        if secure {
            word |= fpccr_s::S;
        }
        if !privileged {
            word |= fpccr::USER;
        }
        if thread {
            word |= fpccr::THREAD;
        }
        if prio > -1 {
            word |= fpccr::HFRDY;
        }
        let ready = |sys: &super::super::sys::Sys, exc: Exception, s: bool| {
            sys.enabled_for(exc, s) && prio > sys.priority_for(exc, s, false)
        };
        if ready(sys, Exception::BUS_FAULT, secure) {
            word |= fpccr::BFRDY;
        }
        if ready(sys, Exception::MEM_MANAGE, secure) {
            word |= fpccr::MMRDY;
        }
        if ready(sys, Exception::USAGE_FAULT, secure) {
            word |= fpccr::UFRDY;
        }
        if ready(sys, Exception::SECURE_FAULT, true) {
            word |= fpccr_s::SFRDY;
        }
        sys.fpccr = word;
        // The other state's `UFRDY` is its own.
        let other_ready = ready(sys, Exception::USAGE_FAULT, !secure);
        sys.set_fpccr_of(!secure, fpccr::UFRDY, other_ready);
    }

    /// `PopStack`'s floating-point half.
    fn pop_fp(&mut self, frame: u32, to_secure: bool, ts: bool, privileged: bool) -> Ex {
        if !to_secure && self.state.sys.fpccr_of(true) & fpccr::LSPACT != 0 {
            // Secure registers a deferred push still owes must not be
            // handed to Non-secure code.
            return Err(secure_fault(sfsr::LSERR, None));
        }
        if self.state.sys.fpccr & fpccr::LSPACT != 0 {
            // Reserved and never written: the registers are still the
            // interrupted context's.
            self.state.sys.fpccr &= !fpccr::LSPACT;
            return Ok(());
        }
        if let Err(to_secure) = self.state.sys.check_cp(10, privileged, to_secure) {
            return Err(Trap {
                to: if to_secure {
                    Target::Secure
                } else {
                    Target::NonSecure
                },
                ..Trap::NOCP
            });
        }
        let base = frame.wrapping_add(exc_return::FP_OFFSET);
        let count = if ts { 32 } else { 16 };
        let mut read = || -> Ex {
            for k in 0..16u32 {
                let value = self.read_mem(base.wrapping_add(k * 4), 4, privileged)?;
                self.state.fp.set_s(k as u8, value);
            }
            let fpscr = self.read_mem(base.wrapping_add(0x40), 4, privileged)?;
            self.state.fp.fpscr = fpscr & fp::fpscr::WRITABLE;
            if ts {
                for k in 0..16u32 {
                    let value = self.read_mem(base.wrapping_add(0x48 + k * 4), 4, privileged)?;
                    self.state.fp.set_s(16 + k as u8, value);
                }
            }
            Ok(())
        };
        if let Err(trap) = read() {
            // What would have been unstacked is cleared, not left.
            for k in 0..count {
                self.state.fp.set_s(k, 0);
            }
            self.state.fp.fpscr = 0;
            return Err(as_stack_fault(trap, false));
        }
        Ok(())
    }

    /// DDI 0553 `ExecuteFPCheck`, after `CheckCPEnabled`: resolve a
    /// deferred push, take ownership of the floating-point context, and
    /// start a new one if this state had none.
    pub(super) fn fp_check_tz(&mut self) -> Ex {
        let secure = !self.state.ns;
        let owner = self.state.sys.fpccr & fpccr_s::S != 0;
        if self.state.sys.fpccr_of(owner) & fpccr::LSPACT != 0 {
            self.preserve_fp_tz()?;
        }
        if secure {
            self.state.sys.fpccr |= fpccr_s::S;
        } else {
            self.state.sys.fpccr &= !fpccr_s::S;
        }
        let fresh = self.state.control & control::FPCA == 0
            || (secure && self.state.control & CONTROL_SFPA == 0);
        if self.state.sys.fpccr & fpccr::ASPEN != 0 && fresh {
            self.state.fp.fpscr = self.state.sys.fpdscr & fp::fpscr::WRITABLE;
            self.state.control |= control::FPCA;
            if secure {
                self.state.control |= CONTROL_SFPA;
            }
        }
        Ok(())
    }

    /// DDI 0553 `PreserveFPState`: the deferred push, made with the
    /// address, privilege and security state recorded when the frame was
    /// reserved.
    fn preserve_fp_tz(&mut self) -> Ex {
        // Unrefusable, as `Exec::preserve_fp_state` is and for its reason.
        if self.access.is_some() {
            self.access_unrefusable(true);
        }
        let out = self.preserve_fp_tz_made();
        if self.access.is_some() {
            self.access_unrefusable(false);
        }
        out
    }

    /// [`Exec::preserve_fp_tz`] itself.
    fn preserve_fp_tz_made(&mut self) -> Ex {
        let owner = self.state.sys.fpccr & fpccr_s::S != 0;
        let word = self.state.sys.fpccr_of(owner);
        let privileged = word & fpccr::USER == 0;
        let base = self.state.sys.fpcar_of(owner);
        let ts = owner && self.state.sys.fpccr & fpccr_s::TS != 0;
        // Cleared before the writes, so that a fault is reported once.
        self.state.sys.set_fpccr_of(owner, fpccr::LSPACT, false);
        if let Err(to_secure) = self.state.sys.check_cp(10, privileged, owner) {
            return Err(Trap {
                to: if to_secure {
                    Target::Secure
                } else {
                    Target::NonSecure
                },
                ..Trap::NOCP
            });
        }
        if word & fpccr::SPLIMVIOL == 0 {
            let wrote = self.in_state(owner, |this| -> Ex {
                for k in 0..16u32 {
                    let value = this.state.fp.s(k as u8);
                    this.write_mem(base.wrapping_add(k * 4), 4, value, privileged)?;
                }
                let fpscr = this.state.fp.fpscr;
                this.write_mem(base.wrapping_add(0x40), 4, fpscr, privileged)?;
                if ts {
                    for k in 0..16u32 {
                        let value = this.state.fp.s(16 + k as u8);
                        this.write_mem(base.wrapping_add(0x48 + k * 4), 4, value, privileged)?;
                    }
                }
                Ok(())
            });
            if let Err(trap) = wrote {
                // A lazy push reports its own status bits.
                return Err(match trap.exc {
                    Exception::BUS_FAULT => Trap {
                        status: fsr::BF_LSPERR,
                        far: None,
                        ..trap
                    },
                    Exception::MEM_MANAGE => Trap {
                        status: fsr::MM_MLSPERR,
                        far: None,
                        to: if owner {
                            Target::Secure
                        } else {
                            Target::NonSecure
                        },
                        ..trap
                    },
                    Exception::SECURE_FAULT => Trap {
                        status: sfsr::LSPERR | sfsr::SFARVALID,
                        ..trap
                    },
                    _ => trap,
                });
            }
        }
        if ts {
            self.clear_fp(true);
        }
        Ok(())
    }

    /// `VLSTM` (`load` false) and `VLLDM`.
    fn lazy_multiple(&mut self, load: bool, rn: u8) -> Ex {
        if self.state.control & CONTROL_SFPA == 0 {
            return Ok(());
        }
        self.cp_check(10)?;
        let base = self.reg(rn);
        let privileged = self.state.privileged();
        let ts = self.state.sys.fpccr & fpccr_s::TS != 0;
        let unaligned = Trap {
            write: false,
            exc: Exception::USAGE_FAULT,
            status: fsr::UF_UNALIGNED,
            far: None,
            to: Target::Auto,
        };
        if load {
            if self.state.sys.fpccr & fpccr::LSPACT != 0 {
                self.state.sys.fpccr &= !fpccr::LSPACT;
            } else {
                if base & 7 != 0 {
                    return Err(unaligned);
                }
                for k in 0..16u32 {
                    let value = self.read_mem(base.wrapping_add(k * 4), 4, privileged)?;
                    self.state.fp.set_s(k as u8, value);
                }
                let fpscr = self.read_mem(base.wrapping_add(0x40), 4, privileged)?;
                self.state.fp.fpscr = fpscr & fp::fpscr::WRITABLE;
                if ts {
                    for k in 0..16u32 {
                        let value =
                            self.read_mem(base.wrapping_add(0x48 + k * 4), 4, privileged)?;
                        self.state.fp.set_s(16 + k as u8, value);
                    }
                }
            }
            self.state.control |= control::FPCA;
            return Ok(());
        }
        let owner = self.state.sys.fpccr & fpccr_s::S != 0;
        if self.state.sys.fpccr_of(owner) & fpccr::LSPACT != 0 {
            return Err(secure_fault(sfsr::LSERR, None));
        }
        if base & 7 != 0 {
            return Err(unaligned);
        }
        if self.state.sys.fpccr & fpccr::LSPEN == 0 {
            for k in 0..16u32 {
                let value = self.state.fp.s(k as u8);
                self.write_mem(base.wrapping_add(k * 4), 4, value, privileged)?;
            }
            let fpscr = self.state.fp.fpscr;
            self.write_mem(base.wrapping_add(0x40), 4, fpscr, privileged)?;
            if ts {
                for k in 0..16u32 {
                    let value = self.state.fp.s(16 + k as u8);
                    self.write_mem(base.wrapping_add(0x48 + k * 4), 4, value, privileged)?;
                }
                self.clear_fp(true);
            }
        } else {
            self.update_fpccr(base, false);
        }
        self.state.control &= !control::FPCA;
        Ok(())
    }
}
