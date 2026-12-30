//! The ARMv7E-M interpreter.
//!
//! # The timing model, and what it does not claim
//!
//! A Cortex-M4 is a three-stage pipeline with a prefetch unit and, on an M7,
//! a superscalar one with caches. Neither is the core's to model: the wait
//! states, the flash accelerator and (on M7) the caches belong to the SoC.
//! So the model is stated rather than implied, and it is deliberately simple:
//!
//! | Contribution | Cycles |
//! | --- | --- |
//! | Every instruction | 1 |
//! | Each data access | 1 |
//! | A taken branch, or any other write to the PC | +2 (the pipeline refill) |
//! | Exception entry | 12, the architected latency of a stacking sequence |
//! | Exception return | 10 |
//! | `SDIV` / `UDIV` | +2 (the M4's 2–12 cycle divider, at its fast end) |
//!
//! That reproduces the Cortex-M4 TRM's published figures for the common
//! cases — `LDR` is 2, `STR` is 2, a taken branch is 3, `LDM` of *n*
//! registers is *n* + 1 — without pretending to model the pipeline. What is
//! **not** modelled: the prefetch unit's speculative fetches (we fetch
//! exactly what we execute), branch prediction, and the M7's caches and
//! dual issue. A memory target may add wait states through the scheduler's
//! per-access bus stall.
//!
//! # `PC` reads as the instruction plus four
//!
//! Kept literally, as the ARMv5TE core does: after the fetch `r[15]` holds
//! the instruction's address plus four, so every register read is a plain
//! array index. That is true of both encoding widths — a thirty-two-bit
//! instruction still reads the PC as its own address plus four, not plus six
//! (DDI 0403 A5.1.2). If the instruction did not write the PC, the last thing
//! [`Exec::step`] does is set it to the next instruction's address.
//!
//! # Sources
//!
//! *ARMv7-M Architecture Reference Manual*, ARM DDI 0403: A2.3 (`BranchTo`
//! and the PC-writing rules), A5 (encodings), A7.3 (`IT` and
//! `ConditionPassed`), A7.7 (per-instruction pseudocode), B1.4 (registers and
//! execution modes), B1.5 (the exception model), B3.5 (the MPU). Cycle counts
//! from the Cortex-M4 and Cortex-M7 Technical Reference Manuals' instruction
//! timing tables. No emulator source of any licence was consulted
//! (`ROADMAP.md` §1).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::exec::observe::MemAccessKind;
use rsemu_core::exec::{Access as ExitAccess, Exit, ExitMask, ExitReason};
use rsemu_core::idle;
use rsemu_core::sched::{Stops, TickCursor};
use rsemu_core::space::{
    AccessCache, AccessPurpose, AddressSpace, DirectSpan, MemAttrs, MemResult, Perms, ReadCache,
    RequesterId,
};
use rsemu_core::spin::Watch;
use rsemu_core::trace::Exceptions;
use rsemu_core::value::{Endian, Width};

use super::cache::{self, CacheMode, DCache};
use super::coproc::{COPROCESSORS, Coprocessor, CpAccess, CpInsn, CpKind, CpResult};
use super::isa::{
    BitfieldOp, Cond, DpOp, DualMulOp, ExtendOp, HalfMulOp, HintOp, Insn, MemOffset, MiscOp,
    Operand, SatQOp, Shift, ShiftType, Size, decode_for, is_32bit,
};
#[cfg(feature = "cpu-arm-v7m-observe")]
use super::observe::{Event, Observer};
use super::sys::{
    Access, BitBand, DWT_PCSR, Exception, SYST_CSR, Sys, WORDS, bit_band_target, ccr, control,
    default_map_xn, exc_return, fsr, in_ppb, in_vendor_ppb, scr,
};
use super::{BranchWatch, Config, xpsr};
use crate::observe32::Observing;

/// The System Control Space, privileged-only on ARMv7-M but for `STIR`
/// (DDI 0403E B3.2).
const SCS_BASE: u32 = 0xe000_e000;
/// One byte past the System Control Space.
const SCS_END: u32 = 0xe000_f000;
/// `STIR`, the one SCS register unprivileged code may reach (B3.4.3).
const STIR: u32 = 0xe000_ef00;

#[cfg(feature = "cpu-arm-v8m")]
#[path = "exec/tz.rs"]
pub(super) mod tz;
mod watch;

/// What is attached to `CP0`-`CP7`.
pub(super) type Coprocessors = [Option<Arc<dyn Coprocessor>>; COPROCESSORS];

/// Nothing attached: what an [`Exec`] runs with until told otherwise.
static NO_COPROCESSORS: Coprocessors = [const { None }; COPROCESSORS];

#[cfg(feature = "cpu-arm-v7m-fp")]
use super::fp;
#[cfg(feature = "cpu-arm-v7m-fp")]
use super::fpisa::FpInsn;
#[cfg(feature = "cpu-arm-v7m-fp")]
use super::sys::fpccr;

/// A fault on its way back up to [`Exec::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Trap {
    /// Which exception this fault raises, before escalation.
    pub exc: Exception,
    /// The `CFSR` bits to set.
    pub status: u32,
    /// The address to put in `MMFAR`, `BFAR` or `SFAR`, if the fault has
    /// one.
    pub far: Option<u32>,
    /// The security state the fault is taken to, on a part with two.
    pub to: Target,
    /// The access that faulted was a data write. Read only beside `far`,
    /// and only to tell a level-3 consumer which way the access went: the
    /// architecture records no such bit (DDI 0403E B3.2.15 has no `WnR`),
    /// so nothing guest-visible depends on it.
    pub write: bool,
}

/// Which security state a fault is taken to (DDI 0553, `CreateException`'s
/// `forceSecurity`). Only a part with both states looks at it.
// Only the Security Extension forces a target.
#[cfg_attr(not(feature = "cpu-arm-v8m"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Target {
    /// Wherever `ExceptionTargetsSecure` puts the exception, given the
    /// state the PE is in.
    Auto,
    /// Secure state, whatever state the PE is in.
    Secure,
    /// Non-secure state.
    NonSecure,
}

impl Trap {
    /// An undefined instruction.
    const UNDEFINED: Trap = Trap {
        write: false,
        exc: Exception::USAGE_FAULT,
        status: fsr::UF_UNDEFINSTR,
        far: None,
        to: Target::Auto,
    };
    /// An attempt to execute in a state this architecture does not have.
    const INVSTATE: Trap = Trap {
        write: false,
        exc: Exception::USAGE_FAULT,
        status: fsr::UF_INVSTATE,
        far: None,
        to: Target::Auto,
    };
    /// An illegal exception return.
    const INVPC: Trap = Trap {
        write: false,
        exc: Exception::USAGE_FAULT,
        status: fsr::UF_INVPC,
        far: None,
        to: Target::Auto,
    };
    /// A coprocessor instruction with no coprocessor behind it.
    const NOCP: Trap = Trap {
        write: false,
        exc: Exception::USAGE_FAULT,
        status: fsr::UF_NOCP,
        far: None,
        to: Target::Auto,
    };
    /// An Armv8-M stack-limit violation by an instruction.
    #[cfg(feature = "cpu-arm-v8m")]
    const STKOF: Trap = Trap {
        write: false,
        exc: Exception::USAGE_FAULT,
        status: fsr::UF_STKOF,
        far: None,
        to: Target::Auto,
    };
}

/// `Ok`, or "this instruction faulted; abandon it".
pub(super) type Ex<T = ()> = ::core::result::Result<T, Trap>;

/// A fault raised by a stacking (`push`) or unstacking access, with the
/// status bits such an access reports in place of an ordinary access's:
/// `MSTKERR`/`MUNSTKERR` for the MPU, `STKERR`/`UNSTKERR` for the bus, and
/// no fault address either way (DDI 0403E B3.2.15).
const fn as_stack_fault(trap: Trap, push: bool) -> Trap {
    let status = match trap.exc.0 {
        4 if push => fsr::MM_MSTKERR,
        4 => fsr::MM_MUNSTKERR,
        5 if push => fsr::BF_STKERR,
        5 => fsr::BF_UNSTKERR,
        _ => return trap,
    };
    Trap {
        write: false,
        exc: trap.exc,
        status,
        far: None,
        to: trap.to,
    }
}

/// A fault raised by `PreserveFPState`'s deferred push, with the status bit
/// such an access reports: `MLSPERR` for the MPU, `LSPERR` for the bus, and
/// no fault address either way (DDI 0403E.b B3.2.15, B3.2.16).
#[cfg(feature = "cpu-arm-v7m-fp")]
const fn as_lazy_fault(trap: Trap) -> Trap {
    let status = match trap.exc.0 {
        4 => fsr::MM_MLSPERR,
        5 => fsr::BF_LSPERR,
        _ => return trap,
    };
    Trap {
        write: false,
        exc: trap.exc,
        status,
        far: None,
        to: trap.to,
    }
}

/// The architectural state one core owns.
///
/// Separate from [`ArmV7m`](super::ArmV7m) because the interrupt *inputs*
/// live outside the lock: a device asserting an IRQ from inside an MMIO write
/// the CPU itself issued would otherwise re-enter the CPU's own critical
/// section (the re-entrancy contract, `ROADMAP.md` §4.7).
#[derive(Debug, Clone)]
pub(super) struct State {
    /// The sixteen visible registers. `r[13]` is whichever stack pointer is
    /// currently selected; `r[15]` is the PC.
    pub r: [u32; 16],
    /// The stack pointer that is *not* currently in `r[13]`.
    pub sp_other: u32,
    /// Whether `r[13]` currently holds the process stack pointer.
    pub sp_is_psp: bool,
    /// `xPSR`: `APSR`, `IPSR` and `EPSR` in one word.
    pub xpsr: u32,
    /// `PRIMASK.PM`.
    pub primask: bool,
    /// `FAULTMASK.FM`.
    pub faultmask: bool,
    /// `BASEPRI`.
    pub basepri: u8,
    /// `CONTROL`.
    pub control: u32,
    /// The NVIC, SCB, SysTick and MPU.
    pub sys: Sys,
    /// `S0`–`S31` and `FPSCR`.
    ///
    /// Present whatever the configuration says, because a `Config` with no
    /// FPU simply never reaches it — one field costs 132 bytes and saves a
    /// second `State` shape. `save`/`load` write it only for a part that has
    /// a unit, so a Cortex-M3's snapshot is unchanged.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    pub fp: fp::Fpu,
    /// Cycles executed since power-on.
    pub cycles: u64,
    /// Cycles already run that a future scheduler budget still owes — see
    /// [`ArmV7m::run_budget`](super::ArmV7m::run_budget).
    pub debt: u64,
    /// Sleeping in `WFI` or `WFE`.
    pub asleep: bool,
    /// The sleep is a `WFE`'s rather than a `WFI`'s (or `SLEEPONEXIT`'s),
    /// which decides what ends it ([`State::sleep_ends`]). Meaningless
    /// while awake.
    pub wfe: bool,
    /// The event register `SEV` sets and `WFE` consumes.
    pub event: bool,
    /// A reset sequence is owed.
    pub reset_pending: bool,
    /// The core is locked up: a fault was taken at a priority no handler can
    /// preempt, and nothing but reset gets out (DDI 0403 B1.5.15).
    pub locked_up: bool,
    /// The local exclusive monitor: the address a successful `LDREX` tagged.
    pub exclusive: Option<u32>,
    /// How many accesses the address space refused.
    pub faults: u64,
    /// Address of the most recent refused access.
    pub last_fault: u32,
    /// The comment field of the last `SVC` executed.
    pub last_svc: u8,
    /// The comment field of the last `BKPT` executed.
    pub last_bkpt: u8,
    /// `MSPLIM`, Armv8-M only. Bits `[2:0]` are RES0.
    #[cfg(feature = "cpu-arm-v8m")]
    pub msplim: u32,
    /// `PSPLIM`, Armv8-M only.
    #[cfg(feature = "cpu-arm-v8m")]
    pub psplim: u32,
    /// The PE is in Non-secure state. Always `false` on a part without
    /// both security states.
    #[cfg(feature = "cpu-arm-v8m")]
    pub ns: bool,
    /// The banked core registers of the security state the PE is **not**
    /// in. The registers above are the current state's, so nothing that
    /// reads `MSP` or `PRIMASK` asks which state that is; a transition
    /// exchanges the two ([`State::switch_security`]).
    #[cfg(feature = "cpu-arm-v8m")]
    pub other: Banked,
    /// What the interpreter remembers about security attribution. Derived:
    /// in no snapshot, and rebuilt after a reset or a restore because both
    /// make a new `State`.
    #[cfg(feature = "cpu-arm-v8m")]
    pub sec: tz::SecCache,
    /// The data cache's lines, on a Cortex-M7 whose cache is the
    /// incoherent model (`super::cache`); `None` everywhere else, which is
    /// what keeps every other part's load and store paths as they were.
    /// Guest state: a dirty line exists nowhere else.
    pub dcache: Option<Box<DCache>>,
}

/// The core registers banked between the security states (DDI 0553,
/// "Banked registers"): both stack pointers and their limits, `CONTROL`'s
/// `nPRIV` and `SPSEL`, and the three exception masks.
#[cfg(feature = "cpu-arm-v8m")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Banked {
    /// `MSP`.
    pub msp: u32,
    /// `PSP`.
    pub psp: u32,
    /// `MSPLIM`.
    pub msplim: u32,
    /// `PSPLIM`.
    pub psplim: u32,
    /// `CONTROL.nPRIV` and `CONTROL.SPSEL`. `FPCA` is not banked and `SFPA`
    /// exists once, so both stay in [`State::control`].
    pub control: u32,
    /// `PRIMASK.PM`.
    pub primask: bool,
    /// `FAULTMASK.FM`.
    pub faultmask: bool,
    /// `BASEPRI`.
    pub basepri: u8,
}

impl State {
    /// Power-on state, before the reset sequence has run.
    pub(super) fn new(cfg: &Config) -> State {
        let sys = Sys::new(
            cfg.cpuid,
            cfg.priority_bits,
            if cfg.ext.mpu { cfg.mpu_regions } else { 0 },
        );
        #[cfg(feature = "cpu-arm-v7m-fp")]
        let sys = if cfg.ext.fp.present() {
            sys.with_fp(cfg.ext.fp.mvfr())
        } else {
            sys
        };
        #[cfg(feature = "cpu-arm-v8m")]
        let sys = if cfg.is_v8m() { sys.with_v8m() } else { sys };
        #[cfg(feature = "cpu-arm-v8m")]
        let sys = if cfg.is_v8m() && cfg.ext.security == super::Security::SecureOnly {
            sys.with_security(cfg.sau_regions, cfg.idau)
        } else if cfg.is_v8m() && cfg.ext.security == super::Security::TrustZone {
            sys.with_coprocessors(cfg.coprocessors)
                .with_trustzone(cfg.sau_regions, cfg.idau)
        } else {
            sys
        };
        let sys = sys.with_coprocessors(cfg.coprocessors);
        #[cfg(feature = "cpu-arm-v6m")]
        let sys = if cfg.is_v6m() { sys.with_v6m() } else { sys };
        let mut sys = match cfg.l1 {
            Some(l1) => sys.with_l1(l1),
            None => sys,
        };
        sys.irq_lines = cfg.irq_lines;
        sys.vtor_mask = cfg.vtor_mask;
        sys.vtor = cfg.reset_vtor & cfg.vtor_mask;
        sys.syst_calib = cfg.syst_calib;
        sys.systick_ref_div = cfg.systick_ref_div;
        State {
            r: [0; 16],
            sp_other: 0,
            sp_is_psp: false,
            // Thread mode, Thumb state. `EPSR.T` must be set or the very
            // first instruction is an INVSTATE UsageFault.
            xpsr: xpsr::T,
            primask: false,
            faultmask: false,
            basepri: 0,
            control: 0,
            sys,
            #[cfg(feature = "cpu-arm-v7m-fp")]
            fp: fp::Fpu::new(),
            cycles: 0,
            debt: 0,
            asleep: false,
            wfe: false,
            event: false,
            reset_pending: true,
            locked_up: false,
            exclusive: None,
            faults: 0,
            last_fault: 0,
            last_svc: 0,
            last_bkpt: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            msplim: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            psplim: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            ns: false,
            #[cfg(feature = "cpu-arm-v8m")]
            other: Banked::default(),
            #[cfg(feature = "cpu-arm-v8m")]
            sec: tz::SecCache::new(),
            dcache: match cfg.l1 {
                Some(l1) if l1.mode == CacheMode::Incoherent && l1.dcache != 0 => {
                    Some(Box::new(DCache::new(l1.dcache)))
                }
                _ => None,
            },
        }
    }

    /// Whether data accesses go through the data cache's lines: the part
    /// holds them and `CCR.DC` is set.
    #[inline]
    pub(super) fn dcache_on(&self) -> bool {
        self.dcache.is_some() && self.sys.ccr & cache::CCR_DC != 0
    }

    /// The data addresses, as `(first, length)`, that cannot take the short
    /// load and store paths (`Exec::plain`): every one of them while the data
    /// cache holds lines, since the cache is on the long path; otherwise
    /// those that have to be attributed to a security state, which on a part
    /// without both is none.
    pub(super) fn slow_window(&mut self) -> (u32, u64) {
        if self.dcache_on() {
            return (0, 1 << 32);
        }
        #[cfg(feature = "cpu-arm-v8m")]
        return self.sec_window();
        #[cfg(not(feature = "cpu-arm-v8m"))]
        (0, 0)
    }

    /// Whether the core is in Handler mode.
    #[inline]
    pub(super) const fn in_handler(&self) -> bool {
        self.xpsr & xpsr::EXCEPTION != 0
    }

    /// The exception currently being handled, or [`Exception::THREAD`].
    #[inline]
    pub(super) const fn current_exception(&self) -> Exception {
        Exception((self.xpsr & xpsr::EXCEPTION) as u16)
    }

    /// Whether the current mode is privileged.
    ///
    /// Handler mode always is; Thread mode is unless `CONTROL.nPRIV` says
    /// otherwise (DDI 0403 B1.4.1).
    #[inline]
    pub(super) const fn privileged(&self) -> bool {
        self.in_handler() || self.control & control::NPRIV == 0
    }

    /// `ITSTATE`, gathered from the two places `EPSR` keeps it.
    #[inline]
    pub(super) const fn itstate(&self) -> u8 {
        (((self.xpsr >> 10) & 0x3f) << 2) as u8 | ((self.xpsr >> 25) & 3) as u8
    }

    /// Write `ITSTATE` back into `EPSR`.
    #[inline]
    pub(super) const fn set_itstate(&mut self, it: u8) {
        let mask = (0x3f << 10) | (3 << 25);
        let it = it as u32;
        self.xpsr = (self.xpsr & !mask) | ((it >> 2) << 10) | ((it & 3) << 25);
    }

    /// `ITAdvance()` (DDI 0403 A7.3.2).
    #[inline]
    pub(super) const fn it_advance(&mut self) {
        let it = self.itstate();
        if it & 0b111 == 0 {
            self.set_itstate(0);
        } else {
            self.set_itstate((it & 0b1110_0000) | ((it << 1) & 0b0001_1111));
        }
    }

    /// The condition governing the next instruction.
    #[inline]
    pub(super) const fn current_cond(&self) -> Cond {
        let it = self.itstate();
        if it == 0 { Cond::AL } else { Cond(it >> 4) }
    }

    /// Move `r[13]` to the bank the current mode and `CONTROL.SPSEL` select.
    ///
    /// Handler mode always uses the main stack whatever `SPSEL` says, which
    /// is why this cannot be derived from `CONTROL` alone
    /// (DDI 0403 B1.4.1).
    pub(super) const fn sync_stack(&mut self) {
        let want_psp = !self.in_handler() && self.control & control::SPSEL != 0;
        if want_psp != self.sp_is_psp {
            ::core::mem::swap(&mut self.r[13], &mut self.sp_other);
            self.sp_is_psp = want_psp;
        }
    }

    /// The main stack pointer, whichever bank it is in.
    #[must_use]
    pub(super) const fn msp(&self) -> u32 {
        if self.sp_is_psp {
            self.sp_other
        } else {
            self.r[13]
        }
    }

    /// The process stack pointer, whichever bank it is in.
    #[must_use]
    pub(super) const fn psp(&self) -> u32 {
        if self.sp_is_psp {
            self.r[13]
        } else {
            self.sp_other
        }
    }

    /// Write the main stack pointer.
    pub(super) const fn set_msp(&mut self, value: u32) {
        if self.sp_is_psp {
            self.sp_other = value;
        } else {
            self.r[13] = value;
        }
    }

    /// Write the process stack pointer.
    pub(super) const fn set_psp(&mut self, value: u32) {
        if self.sp_is_psp {
            self.r[13] = value;
        } else {
            self.sp_other = value;
        }
    }

    /// The current execution priority (DDI 0403 B1.5.4's
    /// `ExecutionPriority`).
    ///
    /// The lowest of: the priority of the most urgent active exception, zero
    /// if `PRIMASK` is set, minus one if `FAULTMASK` is set, and `BASEPRI`'s
    /// group priority if it is non-zero.
    #[must_use]
    pub(super) fn execution_priority(&self) -> i32 {
        self.priority_with(true)
    }

    /// [`State::execution_priority`] with `PRIMASK` counted (`primask`) or
    /// taken as clear: `WFI` wakes on an exception that would preempt were
    /// `PRIMASK` clear (DDI 0403E B1.5.19).
    #[inline]
    fn priority_with(&self, primask: bool) -> i32 {
        let mut prio = self.sys.active_priority();
        #[cfg(feature = "cpu-arm-v8m")]
        if self.sys.tz {
            return self.execution_priority_tz(prio, primask);
        }
        if self.faultmask {
            prio = prio.min(-1);
        }
        if primask && self.primask {
            prio = prio.min(0);
        }
        if self.basepri != 0 {
            prio = prio.min(i32::from(self.basepri & self.sys.group_mask()));
        }
        prio
    }

    /// Whether the sleep the core is in is over: what the next step asks
    /// before it executes anything, and what the scheduler and the idle skip
    /// ask to know whether a sleeping core can be left alone.
    ///
    /// * `WFE` ends on the event register, or on an exception that preempts
    ///   (DDI 0403E B1.5.18) — which arbitration takes before the sleep is
    ///   looked at, and with it the sleep.
    /// * `WFI`, and the sleep `SCR.SLEEPONEXIT` returns to, ends on an
    ///   exception that would preempt were `PRIMASK` clear (B1.5.19). Inside
    ///   `CPSID i` that wakes the core *without* taking the exception, which
    ///   is what a tickless idle loop does its bookkeeping in. One that is
    ///   disabled does not end it, and nor — inferred, the text names only
    ///   `PRIMASK` — does one `BASEPRI` holds off: removing `PRIMASK` from
    ///   the execution priority leaves `BASEPRI` in it. That is the
    ///   reading of "would preempt" as the priority model defines
    ///   preemption, against the execution priority (DDI 0403E.d B1.5.4);
    ///   DDI 0553A.k B2.1.3 (`RHRMJ`) words the rule the same way and also
    ///   sets aside only `PRIMASK`.
    #[must_use]
    pub(super) fn sleep_ends(&self) -> bool {
        if self.wfe && self.event {
            return true;
        }
        let Some((_, prio)) = self.sys.highest_pending() else {
            return false;
        };
        prio < self.priority_with(self.wfe)
    }
}

/// Every pending bit, the Non-secure instances of the banked exceptions
/// included: what `SCR.SEVONPEND` compares before and after.
pub(super) type Pends = ([u32; WORDS], u32);

/// The [`Pends`] of `sys` now.
#[inline]
pub(super) fn pend_bits(sys: &Sys) -> Pends {
    #[cfg(feature = "cpu-arm-v8m")]
    let ns = sys.ns_pending;
    #[cfg(not(feature = "cpu-arm-v8m"))]
    let ns = 0;
    (sys.pending, ns)
}

/// Whether `SCR.SEVONPEND` is set in any `SCR` — on a part with both
/// security states, in either one's. What decides whether a step pays for
/// the before-and-after compare at all.
#[inline]
pub(super) fn sevonpend_armed(sys: &Sys) -> bool {
    #[cfg(feature = "cpu-arm-v8m")]
    if sys.tz {
        return (sys.scr | sys.bank.scr) & scr::SEVONPEND != 0;
    }
    sys.scr & scr::SEVONPEND != 0
}

/// Whether something has become pending since `before` that `SCR.SEVONPEND`
/// makes a `WFE` wake-up event. Without the Security Extension any new pend
/// is one (DDI 0403E B1.5.18). With it, that is decided per exception by
/// the `SCR` of the state the exception targets: `SEVONPEND` covers "an
/// interrupt assigned to the same Security state as the SEVONPEND bit"
/// (DDI 0553A.k D1.2, `SCR`).
pub(super) fn sevonpend_event(sys: &Sys, before: &Pends) -> bool {
    let after = pend_bits(sys);
    #[cfg(feature = "cpu-arm-v8m")]
    if sys.tz {
        return sys.sevonpend_event_tz(before, &after);
    }
    after.1 & !before.1 != 0 || after.0.iter().zip(&before.0).any(|(a, b)| a & !b != 0)
}

/// The register state an idle loop must leave as it found it
/// ([`core::idle`](rsemu_core::idle)): everything an instruction can read,
/// less the cycle counter and the System Control Space (which a loop can only
/// change through the PPB, and which disqualifies it).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct IdleSnap {
    r: [u32; 16],
    sp_other: u32,
    sp_is_psp: bool,
    xpsr: u32,
    primask: bool,
    faultmask: bool,
    basepri: u8,
    control: u32,
    event: bool,
    exclusive: Option<u32>,
    last_svc: u8,
    /// The exception state a system call inside the loop moves and puts
    /// back — which exceptions are pending and active — and what decides
    /// how it is taken: the vector table, the priorities.
    pending: [u32; Exception::COUNT / 32],
    active: [u32; Exception::COUNT / 32],
    vtor: u32,
    prigroup: u8,
    priority: [u8; Exception::COUNT],
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fp: fp::Fpu,
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fpccr: (u32, u32),
    #[cfg(feature = "cpu-arm-v8m")]
    limits: (u32, u32),
    /// The security state, and the other state's banked registers.
    #[cfg(feature = "cpu-arm-v8m")]
    security: (bool, Banked),
}

impl State {
    /// Whether the next step would take an exception rather than run an
    /// instruction (or keep sleeping): fold the external levels in as that
    /// step will (`Exec::merge_external`, which it then finds already done),
    /// and arbitrate. An idle loop with an exception about to be taken is not
    /// idle — skipping its iterations would take the exception late.
    pub(super) fn exception_due(&mut self, external: &[u32], nmi: bool) -> bool {
        let before = sevonpend_armed(&self.sys).then(|| pend_bits(&self.sys));
        if nmi {
            self.sys.set_pending(Exception::NMI, true);
        }
        for (i, word) in external.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let n = i * 32 + bit as usize + 16;
                if n < Exception::COUNT && !self.sys.is_active(Exception(n as u16)) {
                    self.sys.set_pending(Exception(n as u16), true);
                }
            }
        }
        // As the step would (`Exec::note_pends`): with `SEVONPEND`, what
        // this pended is an event, and a `WFE` it ends is ended below.
        if let Some(before) = before
            && sevonpend_event(&self.sys, &before)
        {
            self.event = true;
        }
        match self.sys.highest_pending() {
            Some((_, prio)) if prio < self.execution_priority() => true,
            _ => self.asleep && self.sleep_ends(),
        }
    }

    /// The [`IdleSnap`] of this state.
    pub(super) fn idle_snap(&self) -> IdleSnap {
        IdleSnap {
            r: self.r,
            sp_other: self.sp_other,
            sp_is_psp: self.sp_is_psp,
            xpsr: self.xpsr,
            primask: self.primask,
            faultmask: self.faultmask,
            basepri: self.basepri,
            control: self.control,
            event: self.event,
            exclusive: self.exclusive,
            last_svc: self.last_svc,
            pending: self.sys.pending,
            active: self.sys.active,
            vtor: self.sys.vtor,
            prigroup: self.sys.prigroup,
            priority: self.sys.priority,
            #[cfg(feature = "cpu-arm-v7m-fp")]
            fp: self.fp.clone(),
            #[cfg(feature = "cpu-arm-v7m-fp")]
            fpccr: (self.sys.fpccr, self.sys.fpcar),
            #[cfg(feature = "cpu-arm-v8m")]
            limits: (self.msplim, self.psplim),
            #[cfg(feature = "cpu-arm-v8m")]
            security: (self.ns, self.other),
        }
    }
}

/// What [`decode_for`] answered for the encodings this core has executed
/// lately.
///
/// Decoding is a pure function of the two halfwords and the architecture,
/// and the architecture is fixed when the core is built, so this is
/// memoisation and nothing more: the key is the *whole* encoding, a hit
/// returns exactly what the decoder returned for those bits, and there is
/// nothing to invalidate — self-modifying code changes which key the next
/// fetch produces, not what any key means. The fetch itself is not cached
/// and still happens, per halfword, through the bus.
///
/// Two ways to a set. Firmware spends its time in a few hundred distinct
/// encodings, so the table is rarely full — but a direct-mapped one has a
/// failure that does not need it to be: two encodings of one hot loop that
/// hash alike evict each other on every iteration, and the loop then pays
/// for a miss *and* a decode twice a turn. (It happened to the first loop
/// measured: `str r2, [r1]` and the `b` that closes it.) With two ways that
/// takes three hot encodings in one set, and the newest two still hit.
/// Derived state: borrowed from the session, in no snapshot.
#[derive(Debug, Default)]
pub(super) struct Decoded {
    /// `[(encoding, decoded); 2]` per set, the more recently filled way
    /// first; empty until the first instruction, so building a core
    /// allocates nothing.
    sets: Vec<[(u32, Insn); 2]>,
}

impl Decoded {
    /// How many sets there are. A power of two.
    const SETS: usize = 1024;

    /// An empty memo.
    pub(super) const fn new() -> Decoded {
        Decoded { sets: Vec::new() }
    }

    /// [`decode_for`]`(arch, first, second)`. `second` must be zero for a
    /// sixteen-bit encoding, which is what makes the pair a key.
    #[inline]
    fn decode(&mut self, arch: super::Arch, first: u16, second: u16) -> Insn {
        let key = (u32::from(first) << 16) | u32::from(second);
        // Fibonacci hashing: the top bits of the product depend on every bit
        // of the key, and the sixteen-bit encodings — whose low half is zero
        // — spread as well as the wide ones.
        let index = (key.wrapping_mul(0x9e37_79b1) >> 22) as usize & (Self::SETS - 1);
        if let Some(set) = self.sets.get(index) {
            if set[0].0 == key {
                return set[0].1;
            }
            if set[1].0 == key {
                return set[1].1;
            }
        }
        self.fill(arch, index, key)
    }

    /// The miss, out of line.
    #[inline(never)]
    fn fill(&mut self, arch: super::Arch, index: usize, key: u32) -> Insn {
        if self.sets.is_empty() {
            // Every way starts out holding a true statement — the decode of
            // the all-zero encoding, under key zero — so no way needs a
            // "valid" bit and no key can be mistaken for "empty".
            self.sets = alloc::vec![[(0, decode_for(arch, 0, 0)); 2]; Self::SETS];
        }
        let insn = decode_for(arch, (key >> 16) as u16, key as u16);
        if let Some(set) = self.sets.get_mut(index) {
            set[1] = set[0];
            set[0] = (key, insn);
        }
        insn
    }
}

/// Everything the interpreter keeps that could be thrown away and rebuilt:
/// derived state, so in the session beside the spin watch, in no snapshot
/// and not in the state hash.
#[derive(Debug, Default)]
pub(super) struct Caches {
    /// The way to memory for loads and stores (`core::space::AccessCache`):
    /// the access [`AddressSpace::read`] or [`AddressSpace::write`] would
    /// make — the same value, the same bytes stored, the same dirty page,
    /// the same word to the exclusive monitor and the same errors — served
    /// from the store where the address is plain RAM or ROM and handed to
    /// the space unchanged where it is anything else. It checks the topology
    /// generation and which space it is looking at on every access, so a
    /// remap, a device mapped over RAM and a change of permission are each a
    /// miss with nothing here to invalidate, and it holds no byte of guest
    /// memory.
    data: AccessCache,
    /// The pages instructions were fetched from lately
    /// (`core::space::ReadCache`): the same read with the same errors as
    /// [`AddressSpace::read`], without the topology guard and the dispatch
    /// walk for a page that is plain memory. A cache of their own, and of
    /// the other kind, because it was measured: through an `AccessCache` a
    /// fetch was five host instructions longer where the code is in RAM, and
    /// where the flash answers through a device model every fetch is a miss
    /// and the page-keyed "not plain memory" answer here is the cheaper one.
    fetches: ReadCache,
    /// The decoder's memo ([`Decoded`]).
    decoded: Decoded,
    /// What an enabled MPU was last found to allow ([`MpuMemo`]).
    mpu: MpuMemo,
}

impl Caches {
    /// Empty caches.
    pub(super) const fn new() -> Caches {
        Caches {
            data: AccessCache::new(),
            fetches: ReadCache::new(),
            decoded: Decoded::new(),
            mpu: MpuMemo::new(),
        }
    }

    /// The core has been attached to another space: let go of the old one's
    /// stores, and of pages resolved against it — two spaces' generations
    /// can agree by accident. The decoder's memo is kept — it never looked
    /// at a space.
    pub(super) fn rehome(&mut self) {
        self.data.clear();
        self.fetches.clear();
    }
}

/// The interpreter at work: everything a step needs, borrowed from the
/// session for as long as its lock is held — one step, or a whole budget's
/// worth of them ([`Exec::step`] starts each one from scratch).
pub(super) struct Exec<'a> {
    state: &'a mut State,
    space: &'a AddressSpace,
    cfg: &'a Config,
    /// The spin detector's per-core state (`core::spin`). Borrowed from the
    /// session rather than held in [`State`], because it is diagnostic wiring
    /// and not architectural state: a snapshot restore replaces the whole
    /// `State` and must not take the detector with it.
    spin: &'a mut Watch,
    /// The read caches and the decoder's memo ([`Caches`]).
    caches: &'a mut Caches,
    /// The idle-loop tracker (`core::idle`), borrowed beside `spin` and for
    /// the same reason: derived, not architectural.
    idle: &'a mut idle::Tracker<IdleSnap>,
    /// The exception entry about to be made is the `SVC` this instruction
    /// executes — synchronous, so part of whatever loop is being recorded
    /// (`core::idle`), not an outside event.
    svc_entry: bool,
    /// The `exc` trace channel's counters (`core::trace::Exceptions`),
    /// borrowed from the session beside `spin` and for the same reason: they
    /// are wiring, not guest state, so they must outlive a reset and a
    /// snapshot restore that replace [`State`].
    exc: &'a Exceptions,
    /// The scheduler's cursor and the offset that turns [`State::cycles`]
    /// into this core's live position, while a scheduled `run` is under way.
    live: Option<(&'a TickCursor, u64)>,
    /// What answers [`Exec::settle`] for the scheduled `run` under way
    /// (`core::sched::Stops`), or `None` when nothing would.
    stops: Option<&'a Stops>,
    /// How many cycles the stretch this is running may charge before it
    /// ends, counted the way its caller counts them ([`Exec::with_stops`]).
    /// [`Exec::settle`] lowers it; the stretch loop reads it between steps.
    room: u64,
    /// What to add to [`State::cycles`] to get the cycles the stretch has
    /// charged so far, in the terms `room` is in.
    spent: u64,
    /// The external interrupt levels as last sampled, one bit per input
    /// ([`Exec::set_levels`]). Kept so an exception return can re-pend a
    /// level-sensitive input that is still asserted (see
    /// [`Exec::merge_external`]). A copy, not a borrow: the caller samples
    /// into a buffer this struct would otherwise hold borrowed across the
    /// steps.
    levels: [u32; Exception::COUNT / 32],
    /// Whether the last sample had any levels at all: `None` is how a caller
    /// that already knows no input is asserted says so, and then `levels`
    /// and `pend_mask` are stale and not looked at.
    leveled: bool,
    /// The last arbitration still stands for the next interpreted step.
    /// Only `step` sets this, after an instruction that left its inputs
    /// alone. A new sample (`set_levels`), a SysTick pend from either
    /// timer and a full prologue (including a handoff to a translated
    /// block) all discard the answer.
    arbitrated: bool,
    /// Pending bits after the last input merge, valid while `arbitrated`.
    /// SEVONPEND needs a comparison only when that answer expires.
    arbitration_pends: Option<Pends>,
    /// `levels` as the pending bitmap is laid out — one bit per *exception*,
    /// so sixteen places up — which is what a step folds into it
    /// ([`Exec::merge_external`]). Worked out when the levels are sampled
    /// and not per step: the inputs move far less often than instructions
    /// execute.
    pend_mask: [u32; Exception::COUNT / 32],
    attrs: MemAttrs,
    /// `attrs` with the fetch purpose: what every instruction halfword is
    /// read with, worked out once rather than per halfword.
    fetch_attrs: MemAttrs,
    /// The permission a fetch is checked for, `fetch_attrs.read_perm()`:
    /// what the fetch cache is asked with.
    fetch_need: Perms,
    /// Address of the instruction being executed.
    insn_addr: u32,
    /// Set when the instruction wrote the PC, so the fall-through advance is
    /// skipped.
    branched: bool,
    /// Set when the instruction replaced `EPSR` wholesale — an exception
    /// entry or an exception return — so the end-of-instruction `ITAdvance()`
    /// must not touch the `ITSTATE` that is now there.
    it_settled: bool,
    /// Cycles this step has charged.
    used: u64,
    /// Of `used`, cycles already applied to the counters at a SysTick
    /// control read. Cleared by the step's epilogue.
    counted: u64,
    /// The coprocessors on `CP0`-`CP7` (`super::coproc`). Wiring, borrowed
    /// from the session like `spin`.
    coprocessors: &'a Coprocessors,
    /// This step executed `SEV`: the core's `txev` output owes a pulse.
    sev: bool,
    /// An instruction tried to move `SP` below its limit; the step turns
    /// this into a `STKOF` UsageFault once the instruction returns.
    #[cfg(feature = "cpu-arm-v8m")]
    stkof: bool,
    /// While exception entry is stacking: the lowest address it may write,
    /// which is the stack limit when the frame crosses it and zero
    /// otherwise.
    #[cfg(feature = "cpu-arm-v8m")]
    stack_floor: u32,
    /// The data addresses, as `(first, length)`, that cannot take the short
    /// path because the access has to be attributed (`tz::Exec::sec_data`),
    /// or — on a Cortex-M7 whose data cache holds lines and is on — every
    /// address, because the cache is on the long path
    /// ([`State::slow_window`]). Empty on every other part.
    sec_window: (u32, u64),
    /// The addresses instructions may be fetched from with nothing asked,
    /// as `(first, length)`: the MPU is off or lets the PE, at the privilege
    /// it has, execute every one of them, and on a part with both security
    /// states every one of them may be executed in the state the PE is in.
    /// Within one 4 KiB page. [`NO_RANGE`] until a fetch has established
    /// one, and again after anything that could change the answer: a write
    /// to the System Control Space, a change of security state, and — for
    /// the privilege an enabled MPU's answer depends on — an exception
    /// entry, an exception return and a write to `CONTROL`.
    fetch_range: (u32, u32),
    /// The page the last instruction fetched through a span came from, and
    /// that span: the store behind the page, as the fetch cache resolved it
    /// (`core::space::DirectSpan`). A copy of the cache's answer, so that
    /// the instructions that follow on the same page read the store without
    /// asking the cache which of its pages this is — and good for exactly as
    /// long as the cache's own entry would be, which is while the space's
    /// topology generation is the one the span was resolved under. Used
    /// only for a program counter inside `fetch_range`, so everything that
    /// ends the range ends this with it. `NO_PAGE` when there is none.
    fetch_page: u32,
    fetch_span: Option<DirectSpan>,
    /// Whether stores report what they touch (`Exec::watch_stores`): the
    /// translated engine's self-modifying-code filter, off for every core
    /// that is not running one.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    watch: bool,
    /// The addresses stores have touched since the engine last asked, as
    /// `[first, end)`.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    wrote: (u64, u64),
    /// An `ISB` has been executed since the engine last asked
    /// ([`Exec::take_barrier`]).
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    barrier: bool,
    /// Which traps leave the core instead of being taken
    /// (`core::exec`, [`Exec::with_exits`]). Read only on the paths that
    /// would otherwise enter an exception — `SVC`, `BKPT` and
    /// [`Exec::take_trap`] — so an empty mask costs the instruction loop
    /// nothing.
    exits: ExitMask,
    /// A board hook checked only on the 16-bit `B .` encoding.
    branch_watch: Option<&'a mut BranchWatch>,
    /// The access watch a consumer attached (`core::exec::observe`), lent
    /// for this stretch. With one, `sec_window` is the whole address space,
    /// so that every data access takes the long path, where it is reported
    /// (`watch`).
    access: Option<&'a mut Observing>,
    #[cfg(feature = "cpu-arm-v7m-observe")]
    observer: Option<&'a dyn Observer>,
    #[cfg(feature = "cpu-arm-v7m-observe")]
    instruction_data: bool,
    /// The exit a step raised, for the stretch's caller to collect
    /// ([`Exec::take_exit`]).
    exit: Option<Exit>,
}

/// Everything an enabled MPU's answer is computed from beside the address,
/// the access, the privilege and the execution priority: `MPU_CTRL`, every
/// region's registers, and — on a part with two — which security state's
/// MPU is the one in force. [`MpuKey::OFF`] while the MPU refuses nothing,
/// whatever its registers hold.
///
/// What [`MpuMemo`] and the translated engine's software TLB are kept
/// against: a memo of the MPU's answers stays good exactly as long as this
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MpuKey {
    ctrl: u32,
    rbar: [u32; super::sys::MPU_SLOTS],
    rasr: [u32; super::sys::MPU_SLOTS],
    secure: bool,
}

impl MpuKey {
    /// The MPU refuses nothing.
    pub(super) const OFF: MpuKey = MpuKey {
        ctrl: 0,
        rbar: [0; super::sys::MPU_SLOTS],
        rasr: [0; super::sys::MPU_SLOTS],
        secure: false,
    };

    /// The key for `sys` as it stands, in security state `secure`.
    #[inline]
    pub(super) fn of(sys: &Sys, secure: bool) -> MpuKey {
        if !sys.mpu_enabled() {
            return MpuKey::OFF;
        }
        MpuKey {
            ctrl: sys.mpu_ctrl,
            rbar: sys.mpu_rbar,
            rasr: sys.mpu_rasr,
            secure,
        }
    }
}

/// What an enabled MPU was last found to allow — the runs a fetch is
/// served from ([`Exec::mpu_fetch_run`]) and the per-span answers for
/// loads, stores and fetches ([`MpuSpans`]) — kept with the core's other
/// derived caches from one stretch of steps to the next, against the
/// [`MpuKey`] it was found under.
///
/// It used to live in the [`Exec`] and so started empty every stretch,
/// which a core that is in and out of the scheduler — a status poll ended
/// at every idle skip — paid for as a span walk and three region walks for
/// each page it touched, every stretch. Kept, it is checked against the
/// key when a stretch starts ([`MpuMemo::sync`]), which covers every
/// change made between stretches — a debugger, `with_sys`, a snapshot
/// load, a reset — and emptied inside one exactly where it always was
/// ([`Exec::forget_fetch_runs`]). Derived state: in no snapshot.
#[derive(Debug, Clone)]
pub(super) struct MpuMemo {
    key: MpuKey,
    /// What an enabled MPU was last found to allow around a program
    /// counter, by privilege and by page: the runs `fetch_range` is taken
    /// from when execution comes back to a page.
    runs: [[(u32, u32); MPU_RUNS]; 2],
    /// What it was last found to decide for data accesses and fetches, by
    /// span.
    spans: MpuSpans,
}

impl Default for MpuMemo {
    fn default() -> MpuMemo {
        MpuMemo::new()
    }
}

impl MpuMemo {
    /// Nothing kept.
    pub(super) const fn new() -> MpuMemo {
        MpuMemo {
            key: MpuKey::OFF,
            runs: [[NO_RANGE; MPU_RUNS]; 2],
            spans: MpuSpans::new(),
        }
    }

    /// Forget everything kept.
    fn forget(&mut self) {
        self.runs = [[NO_RANGE; MPU_RUNS]; 2];
        self.spans.forget();
    }

    /// Forget everything kept unless it was kept under `key`.
    #[inline]
    fn sync(&mut self, key: &MpuKey) {
        if self.key != *key {
            self.key = *key;
            self.forget();
        }
    }
}

/// How many pages' worth of [`MpuMemo::runs`] are kept per privilege level.
const MPU_RUNS: usize = 16;

/// No range: nothing is inside a length of zero.
const NO_RANGE: (u32, u32) = (0, 0);

/// No page: a page's address has its low twelve bits clear.
const NO_PAGE: u32 = u32::MAX;

/// How many pages' worth of spans [`MpuSpans`] keeps per privilege level,
/// two spans a page.
const MPU_SPANS: usize = 16;

/// One span [`MpuSpans`] keeps: `[first, first + len)` and what an enabled
/// MPU allows there, a bit per access kind ([`MpuSpan::bit`]).
#[derive(Debug, Clone, Copy)]
struct MpuSpan {
    first: u32,
    len: u32,
    allows: u8,
}

impl MpuSpan {
    /// Nothing is inside a length of zero.
    const NONE: MpuSpan = MpuSpan {
        first: 0,
        len: 0,
        allows: 0,
    };

    /// The bit an access kind has in [`MpuSpan::allows`].
    #[inline]
    const fn bit(access: Access) -> u8 {
        match access {
            Access::Read => 1,
            Access::Write => 2,
            Access::Fetch => 4,
        }
    }

    /// Whether `addr` is inside.
    #[inline]
    const fn holds(&self, addr: u32) -> bool {
        addr.wrapping_sub(self.first) < self.len
    }
}

/// What an enabled MPU decides, kept by span so that a load or a store does
/// not walk the regions (#127).
///
/// Each span is one [`Sys::mpu_span`] gives — a stretch of a page over which
/// [`Sys::mpu_permits`] has one answer — with that answer for a read, a
/// write and a fetch, at one privilege level, **at a non-negative
/// priority**. Priority is the one input left out, because it matters in
/// one case only: `HFNMIENA` clear and the execution priority negative,
/// where the MPU is not consulted at all. That case is the caller's
/// ([`Exec::check_mpu_enabled`]), which works the priority out only when
/// the answer here does not settle the access without it.
///
/// Two spans a page, the last two asked about: almost every page is one
/// span, and one a region edge or a sub-region cuts is usually two.
///
/// Derived state, never saved. It is kept with the core's caches across
/// stretches of steps ([`MpuMemo`]) against the [`MpuKey`] it was built
/// under, so a snapshot load, a debugger or a test's `with_sys` that changes
/// the MPU empties it before the next stretch reads it; inside a stretch it
/// is emptied with the fetch runs ([`Exec::forget_fetch_runs`]): by a store
/// to the System Control Space, where every MPU register and alias is, by a
/// reset, and by a change of security state, which swaps the other state's
/// MPU in.
#[derive(Debug, Clone)]
pub(super) struct MpuSpans {
    spans: [[[MpuSpan; 2]; MPU_SPANS]; 2],
}

impl MpuSpans {
    /// Nothing kept.
    pub(super) const fn new() -> MpuSpans {
        MpuSpans {
            spans: [[[MpuSpan::NONE; 2]; MPU_SPANS]; 2],
        }
    }

    /// Where the spans of `addr`'s page are kept.
    #[inline]
    const fn slot(addr: u32) -> usize {
        (addr >> 12) as usize & (MPU_SPANS - 1)
    }

    /// The kept answer for `access` at `addr`, if the span holding `addr` is
    /// kept.
    #[inline]
    pub(super) fn kept(&self, addr: u32, access: Access, privileged: bool) -> Option<bool> {
        let [a, b] = &self.spans[usize::from(privileged)][Self::slot(addr)];
        let span = if a.holds(addr) {
            a
        } else if b.holds(addr) {
            b
        } else {
            return None;
        };
        Some(span.allows & MpuSpan::bit(access) != 0)
    }

    /// Whether an enabled `sys`'s MPU allows `access` at `addr` at a
    /// non-negative priority: [`Sys::mpu_permits`] with a priority of zero.
    #[inline]
    fn allows(&mut self, sys: &Sys, addr: u32, access: Access, privileged: bool) -> bool {
        let allowed = match self.kept(addr, access, privileged) {
            Some(allowed) => allowed,
            None => self.fill(sys, addr, privileged) & MpuSpan::bit(access) != 0,
        };
        self.verify(sys, addr, access, privileged, allowed);
        allowed
    }

    /// In a build with debug assertions, that a kept answer is the one the
    /// region walk gives: every test that runs a core with its MPU on is a
    /// test of this cache, and of everything that has to empty it.
    #[inline]
    fn verify(&self, sys: &Sys, addr: u32, access: Access, privileged: bool, allowed: bool) {
        debug_assert_eq!(
            allowed,
            sys.mpu_permits(addr, access, privileged, 0),
            "the kept MPU answer for {access:?} at {addr:#010x}, privileged {privileged}"
        );
        let _ = (sys, addr, access, privileged, allowed);
    }

    /// [`Sys::mpu_permits`] for both ends of an access of `bytes` bytes at
    /// `addr`, at the execution priority `priority` gives.
    ///
    /// The answer for a non-negative priority is the kept one. The priority
    /// changes it only where `HFNMIENA` is clear and the priority negative,
    /// and there the MPU is bypassed: a data access is allowed and a fetch
    /// is what the default map says (DDI 0403E.d B3.5.3; DDI 0553A.k
    /// `MPUCheck`). So a data access the MPU allows is allowed at any
    /// priority, and `priority` — a walk of the active exceptions — is
    /// called only for a refusal, or for a fetch.
    #[inline]
    pub(super) fn check(
        &mut self,
        sys: &Sys,
        addr: u32,
        bytes: u32,
        access: Access,
        privileged: bool,
        priority: impl FnOnce() -> i32,
    ) -> bool {
        let last = addr.wrapping_add(bytes - 1);
        let allowed = self.allows(sys, addr, access, privileged)
            && (last == addr || self.allows(sys, last, access, privileged));
        if allowed && access != Access::Fetch {
            return true;
        }
        if sys.mpu_ctrl & 0b10 == 0 && priority() < 0 {
            return access != Access::Fetch || !(default_map_xn(addr) || default_map_xn(last));
        }
        allowed
    }

    /// The run around `pc`, inside `run`, that an enabled MPU lets the PE
    /// fetch from at a non-negative priority, or `None` if it refuses `pc`.
    ///
    /// A span is one answer, so the run is the spans around `pc` that allow
    /// a fetch, end to end, cut to `run`: one question a span, where asking
    /// an address in each 32-byte granule was a few hundred a page.
    pub(super) fn fetch_run(
        &mut self,
        sys: &Sys,
        pc: u32,
        run: (u32, u32),
        privileged: bool,
    ) -> Option<(u32, u32)> {
        let mut ok = |at: u32| -> Option<(u64, u64)> {
            self.allows(sys, at, Access::Fetch, privileged).then(|| {
                let (first, len) = sys.mpu_span(at);
                (u64::from(first), u64::from(first) + u64::from(len))
            })
        };
        let (mut lo, mut hi) = ok(pc)?;
        // In 64 bits: a run may end at the top of the address space.
        let (first, end) = (u64::from(run.0), u64::from(run.0) + u64::from(run.1));
        while lo > first
            && let Some((below, _)) = ok((lo - 1) as u32)
        {
            lo = below;
        }
        while hi < end
            && let Some((_, above)) = ok(hi as u32)
        {
            hi = above;
        }
        let (lo, hi) = (lo.max(first), hi.min(end));
        Some((lo as u32, (hi - lo) as u32))
    }

    /// Work out and keep the span holding `addr`, returning what it allows.
    #[inline(never)]
    fn fill(&mut self, sys: &Sys, addr: u32, privileged: bool) -> u8 {
        let (first, len) = sys.mpu_span(addr);
        let mut allows = 0;
        for access in [Access::Read, Access::Write, Access::Fetch] {
            if sys.mpu_permits(first, access, privileged, 0) {
                allows |= MpuSpan::bit(access);
            }
        }
        let set = &mut self.spans[usize::from(privileged)][Self::slot(addr)];
        set[1] = set[0];
        set[0] = MpuSpan { first, len, allows };
        allows
    }

    /// Forget everything.
    #[inline]
    pub(super) fn forget(&mut self) {
        *self = MpuSpans::new();
    }
}

impl<'a> Exec<'a> {
    /// Borrow a core for one step.
    pub(super) fn new(
        state: &'a mut State,
        space: &'a AddressSpace,
        cfg: &'a Config,
        spin: &'a mut Watch,
        caches: &'a mut Caches,
        idle: &'a mut idle::Tracker<IdleSnap>,
        exc: &'a Exceptions,
    ) -> Exec<'a> {
        #[cfg(feature = "cpu-arm-v8m")]
        // A Secure-only part never leaves Secure state, and its accesses
        // say so on the bus as a TrustZone part's Secure ones do: a block
        // that banks on security (the RP2350's SIO) answers them as Secure.
        let (secure, sec_window) = (
            (state.sys.tz && !state.ns) || cfg.ext.security == super::Security::SecureOnly,
            state.slow_window(),
        );
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let (secure, sec_window) = (false, state.slow_window());
        let attrs = MemAttrs::DEFAULT
            .with_requester(cfg.requester)
            .with_secure(secure);
        caches.mpu.sync(&MpuKey::of(&state.sys, secure));
        Exec {
            state,
            space,
            cfg,
            spin,
            caches,
            idle,
            svc_entry: false,
            exc,
            live: None,
            stops: None,
            room: u64::MAX,
            spent: 0,
            levels: [0; Exception::COUNT / 32],
            leveled: false,
            arbitrated: false,
            arbitration_pends: None,
            pend_mask: [0; Exception::COUNT / 32],
            attrs,
            fetch_attrs: attrs.with_purpose(AccessPurpose::FETCH),
            fetch_need: attrs.with_purpose(AccessPurpose::FETCH).read_perm(),
            insn_addr: 0,
            branched: false,
            it_settled: false,
            used: 0,
            counted: 0,
            coprocessors: &NO_COPROCESSORS,
            sev: false,
            #[cfg(feature = "cpu-arm-v8m")]
            stkof: false,
            #[cfg(feature = "cpu-arm-v8m")]
            stack_floor: 0,
            sec_window,
            fetch_range: NO_RANGE,
            fetch_page: NO_PAGE,
            fetch_span: None,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            watch: false,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            wrote: NOTHING_WRITTEN,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            barrier: false,
            exits: ExitMask::NONE,
            branch_watch: None,
            access: None,
            #[cfg(feature = "cpu-arm-v7m-observe")]
            observer: None,
            #[cfg(feature = "cpu-arm-v7m-observe")]
            instruction_data: false,
            exit: None,
        }
    }

    /// Hand the traps `exits` names out of the core rather than take them
    /// (`core::exec`'s level-3 seam).
    pub(super) fn with_exits(mut self, exits: ExitMask) -> Exec<'a> {
        self.exits = exits;
        self
    }

    pub(super) fn with_branch_watch(mut self, watch: Option<&'a mut BranchWatch>) -> Exec<'a> {
        self.branch_watch = watch;
        self
    }

    #[cfg(feature = "cpu-arm-v7m-observe")]
    pub(super) fn set_observer(&mut self, observer: Option<&'a dyn Observer>) {
        self.observer = observer;
    }

    #[cfg(feature = "cpu-arm-v7m-observe")]
    fn observe_data(&self, address: u32, bytes: u32, value: u32, write: bool) {
        if self.instruction_data
            && let Some(observer) = self.observer.filter(|o| o.active())
        {
            let width = width_of(bytes);
            observer.observe(Event::Data {
                exception: self.state.current_exception(),
                address,
                width,
                value: value & width.mask() as u32,
                write,
            });
        }
    }

    fn count_exception(&self, exception: Exception) {
        self.exc.count(u32::from(exception.0));
        #[cfg(feature = "cpu-arm-v7m-observe")]
        if let Some(observer) = self.observer.filter(|o| o.active()) {
            observer.observe(Event::Exception(exception));
        }
    }

    /// The exit a step raised since the last call, if one did.
    ///
    /// With a watch attached that includes the
    /// [`WATCH`](ExitReason::WATCH) exit an observer asked for
    /// (`Exec::access_finish`).
    pub(super) fn take_exit(&mut self) -> Option<Exit> {
        if self.access.is_some() {
            self.access_finish();
        }
        self.exit.take()
    }

    /// Leave the core with `exit`: record it and end the stretch.
    ///
    /// Ending the stretch is lowering its allowance to nothing — the test
    /// the stretch loop and the translated engine already make at every
    /// boundary ([`Exec::room`]) — so that an exit costs the loop no test of
    /// its own. The caller puts the allowance back where the cycles
    /// actually charged say (`ArmV7m::run_stretch`).
    #[cold]
    fn raise_exit(&mut self, exit: Exit) {
        self.exit = Some(exit);
        self.room = 0;
    }

    /// The length of the instruction at `pc`, read without side effects:
    /// two or four, or zero if it cannot be read. Only an exit asks, so the
    /// extra read is on no path an instruction takes.
    fn insn_len(&self, pc: u32) -> u8 {
        let attrs = self.fetch_attrs.with_debug(true);
        // Instructions are little-endian whatever the data endianness
        // (DDI 0403 A3.3), as `fetch_bus` reads them.
        match self.space.read(u64::from(pc), Width::U16, attrs) {
            Ok(half) if is_32bit(half as u16) => 4,
            Ok(_) => 2,
            Err(_) => 0,
        }
    }

    /// The [`FAULT`](ExitReason::FAULT) exit `trap` leaves as, when the mask
    /// names faults and it would otherwise be taken with `return_address`
    /// stacked.
    ///
    /// Every trap that reaches [`Exec::take_trap`] is a fault an instruction
    /// raised — fetching, decoding or executing it — and the program counter
    /// is already back on that instruction, which is where a
    /// [`FAULT`](ExitReason::FAULT) exit resumes. It is caught *before*
    /// escalation, so a fault this core would have turned into a HardFault
    /// (its handler disabled, or not able to preempt) still exits as what
    /// it was, and nothing is written to `CFSR`, `MMFAR`, `BFAR` or `HFSR`:
    /// the guest never sees an exception it was not given.
    ///
    /// [`Exit::detail`] is the exception number in bits `[47:32]` and the
    /// `CFSR` bits the fault would have set in `[31:0]` (DDI 0403E B3.2.15),
    /// so `UNDEFINSTR`, `INVSTATE`, `NOCP`, `IACCVIOL` and the rest are
    /// told apart there. [`Exit::address`] is set only where the fault
    /// reports one — `MMARVALID` or `BFARVALID` — with the access that made
    /// it.
    #[cold]
    fn fault_exit(&self, trap: &Trap, return_address: u32) -> Exit {
        let detail = (u64::from(trap.exc.0) << 32) | u64::from(trap.status);
        let exit = Exit::new(
            ExitReason::FAULT,
            u64::from(return_address),
            self.insn_len(return_address),
        )
        .with_detail(detail);
        match trap.far {
            Some(far) if trap.exc == Exception::MEM_MANAGE || trap.exc == Exception::BUS_FAULT => {
                let access = if trap.write {
                    ExitAccess::Write
                } else {
                    ExitAccess::Read
                };
                exit.with_access(u64::from(far), access)
            }
            _ => exit,
        }
    }

    /// The architectural state this is running, to write between steps.
    #[inline]
    pub(super) fn state_mut(&mut self) -> &mut State {
        self.state
    }

    /// Run with these coprocessors on `CP0`-`CP7`.
    pub(super) fn with_coprocessors(mut self, coprocessors: &'a Coprocessors) -> Exec<'a> {
        self.coprocessors = coprocessors;
        self
    }

    /// Whether the step just made executed `SEV`, which the caller turns
    /// into a pulse on `txev`.
    #[inline]
    pub(super) fn sev(&self) -> bool {
        self.sev
    }

    /// The `rxev` input pulsed: an event from outside the processor.
    ///
    /// It sets the Event Register, which is what makes the next `WFE` return
    /// at once, and it ends a `WFE` sleep (DDI 0403E.b B1.5.18, DDI 0553
    /// "WFE wake-up events"). A core asleep with the register already set is
    /// in `WFI` — `WFE` never sleeps with it set — and is left asleep. One
    /// asleep with it clear wakes whichever it is in, which for `WFI` is a
    /// wake-up the architecture leaves IMPLEMENTATION DEFINED and firmware
    /// must tolerate in any case, and only a core whose `rxev` is wired can
    /// see it. (Deciding it from [`State::wfe`] instead would turn a `WFE`
    /// sleeper restored from a snapshot that predates the flag into a `WFI`
    /// one that an `rxev` no longer wakes.)
    pub(super) fn external_event(&mut self) {
        if self.state.asleep && !self.state.event {
            self.state.asleep = false;
            self.idle.taint();
        }
        self.state.event = true;
    }

    /// Whether the idle-loop tracker is on (`core::idle`).
    #[inline]
    pub(super) fn idle_enabled(&self) -> bool {
        self.idle.enabled()
    }

    /// Tell the idle-loop tracker about the step just made — it began at
    /// `before` and charged `n` cycles — and return whether the core now
    /// sits where an idle skip can start: at the head of a confirmed loop,
    /// or asleep with nothing pending.
    pub(super) fn idle_step(&mut self, before: u32, n: u64) -> bool {
        let state = &*self.state;
        let at_head = self.idle.step(
            u64::from(before),
            u64::from(state.r[15]),
            n,
            || state.idle_snap(),
            self.space,
        );
        let sleeping = state.asleep && !state.locked_up && !state.sleep_ends();
        at_head || sleeping
    }

    /// Carry `id` in every access this step makes (`MemAttrs::requester`).
    pub(super) fn with_requester(mut self, id: RequesterId) -> Exec<'a> {
        self.attrs = self.attrs.with_requester(id);
        self.fetch_attrs = self.attrs.with_purpose(AccessPurpose::FETCH);
        self.fetch_need = self.fetch_attrs.read_perm();
        self
    }

    /// Lend this step the scheduler's cursor, so the accesses it makes are
    /// answered at the cycle they happen on rather than at the start of the
    /// quantum.
    pub(super) fn with_live(mut self, live: Option<(&'a TickCursor, u64)>) -> Exec<'a> {
        self.live = live;
        self
    }

    /// Give this stretch its allowance — `room` cycles, of which `used` are
    /// already charged — and what to ask whether an access has moved its end
    /// ([`Exec::settle`]).
    pub(super) fn with_stops(mut self, stops: Option<&'a Stops>, room: u64, used: u64) -> Exec<'a> {
        self.stops = self.live.and(stops);
        self.room = room;
        self.spent = used.wrapping_sub(self.state.cycles);
        self
    }

    /// The stretch's allowance as it now stands: what it was given, or less
    /// if an access has moved the end of the budget in.
    #[inline]
    pub(super) fn room(&self) -> u64 {
        self.room
    }

    /// A branch watch has ended the stretch and kept its allowance to
    /// resume with: the whole of it, where an access pass had the stretch
    /// cut to one step.
    #[cold]
    #[inline(never)]
    fn access_resume(&mut self) {
        if let Some(kept) = self.access.as_deref().and_then(Observing::kept_room)
            && let Some(watch) = self.branch_watch.as_mut()
        {
            watch.resume = Some(kept);
        }
    }

    /// The scheduler moved the end of the budget in to `bound`: the
    /// stretch's allowance comes down to it, and so does the one put aside
    /// while an access pass has the stretch cut to one step (`watch`, "The
    /// pass"). Only the rare halves of the two questions call this.
    #[cold]
    #[inline(never)]
    fn lower_room(&mut self, bound: u64) {
        self.room = self.room.min(bound);
        if let Some(access) = self.access.as_deref_mut() {
            access.lower_room(bound);
        }
    }

    /// Ask the scheduler whether the access just made moved where this
    /// stretch has to end, immediately after a data access comes back from
    /// the address space.
    ///
    /// A write that starts a timer gives that timer an event the round was
    /// not bounded by, and a lazily advanced device is delivered its own
    /// events at a round's end; left alone, a timer enabled in the middle of
    /// a round is first looked at when the round ends and the periods that
    /// elapsed arrive as one update (`TickCursor::settle`). So every access
    /// that may have reached a device asks, and when the answer is a
    /// position short of the budget's end the stretch's allowance comes down
    /// to it.
    ///
    /// Asked after the access rather than with the position published before
    /// it: the write is what creates the event. Two loads and a branch when
    /// the access was served by plain memory, which is nearly all of them.
    #[inline]
    fn settle(&mut self) {
        self.stalled();
        if let Some(stops) = self.stops
            && stops.touched()
        {
            self.settle_touched(stops);
        }
    }

    /// Charge the wait a target made the access just completed stall for
    /// (`TickCursor::stall_until`): the access ends where the target says,
    /// and the wait is that access's cost. One relaxed load when nothing
    /// stalled, which is nearly every access.
    #[inline]
    fn stalled(&mut self) {
        if let Some((cursor, offset)) = self.live {
            let until = cursor.take_stall();
            let here = offset.wrapping_add(self.state.cycles);
            if until > here {
                self.cycle(until - here);
            }
        }
    }

    /// The rare half of [`Exec::settle`]: the access reached a lazily
    /// advanced device. Out of line, so the common half stays as small as it
    /// is.
    ///
    /// The scheduler looks at the devices that were reached, each under its
    /// own leaf lock, and takes none of its own — so this nests under the
    /// session lock a stretch holds and the bus lock a bit-band write holds
    /// (`core::sync`).
    #[cold]
    #[inline(never)]
    fn settle_touched(&mut self, stops: &Stops) {
        let Some((_, offset)) = self.live else {
            return;
        };
        // Where the core stands, in the terms a stop is given in.
        let here = offset.wrapping_add(self.state.cycles);
        if let Some(at) = stops.settle_touched(here) {
            // What is left to the stop is what is left of the allowance.
            let used = self.spent.wrapping_add(self.state.cycles);
            self.lower_room(used.saturating_add(at.saturating_sub(here)));
        }
    }

    /// The core has just gone to sleep: ask the scheduler whether this
    /// stretch has to end here (`core::sched::Stops::park`).
    ///
    /// It does when this core is coupled to another that is awake and has
    /// not had its turn in this round — the one that will wake this one. A
    /// core that slept on to the end of the round would be woken there, up
    /// to a round after the `SEV` or the interrupt that woke it. Not asked
    /// when what ends the sleep is already there: that sleep ends on the
    /// next step, and is no sleep to schedule around.
    #[cold]
    #[inline(never)]
    fn park(&mut self) {
        let (Some(stops), Some((_, offset))) = (self.stops, self.live) else {
            return;
        };
        if self.state.sleep_ends() {
            return;
        }
        let here = offset.wrapping_add(self.state.cycles);
        if let Some(at) = stops.park(here) {
            let used = self.spent.wrapping_add(self.state.cycles);
            self.lower_room(used.saturating_add(at.saturating_sub(here)));
        }
    }

    /// Tell the cursor where this core has got to, immediately before an
    /// access leaves for the address space.
    ///
    /// Without it a lazily advanced device answers every access of a quantum
    /// as of the quantum's first cycle, so a flag it raises a few ticks after
    /// a write never appears to a loop polling it — and the STM32U5 HAL waits
    /// for `PWR_VOSR.VOSRDY` with a loop that counts iterations, not time
    /// (`HAL_PWREx_ControlVoltageScaling`), and gave up. Publishing also
    /// lets a device's own event land at its tick rather than at the next
    /// quantum: crossing the cursor's deadline catches every such device up
    /// (`TickCursor::set`). Only fetches a device might answer need this.
    #[inline]
    fn publish_position(&self) {
        if let Some((cursor, offset)) = self.live {
            cursor.set(offset.wrapping_add(self.state.cycles));
        }
    }

    /// The external interrupt inputs as just sampled: the level of each, or
    /// `None` when none is asserted. They stand for every step until the
    /// next call, which the caller makes whenever an input has been written
    /// (`Lines::version`).
    ///
    /// Level-sensitive inputs re-pend for as long as they are asserted, which
    /// is what a peripheral that has not been serviced does; an edge-triggered
    /// source pends itself through `NVIC_ISPR` or `STIR` instead.
    pub(super) fn set_levels(&mut self, external: Option<&[u32; Exception::COUNT / 32]>) {
        self.arbitrated = false;
        self.leveled = external.is_some();
        let Some(levels) = external else {
            return;
        };
        self.levels = *levels;
        // External interrupt `k` is exception `k + 16`: the same bits,
        // sixteen places up, the top sixteen of each word carried into the
        // next. Those of the last word name exceptions past the last one
        // and fall off, as `n < Exception::COUNT` used to drop them.
        let mut carry = 0;
        for (mask, word) in self.pend_mask.iter_mut().zip(levels) {
            *mask = (word << 16) | carry;
            carry = word >> 16;
        }
    }

    /// Run one reset sequence, one exception entry, or one instruction.
    ///
    /// `nmi` is the level of the non-maskable interrupt input; the external
    /// interrupt inputs are the ones [`Exec::set_levels`] was last given.
    ///
    /// The session lock protects the NVIC and the core's masks throughout
    /// a stretch. If neither the core nor its inputs have changed them,
    /// folding in the same levels and choosing a winner again gives the
    /// same answer. We still sample lines and check the budget between
    /// every pair of steps, and charge all counters after every step.
    #[inline(always)]
    pub(super) fn step(&mut self, nmi: bool) -> u64 {
        if self.arbitrated && !self.state.reset_pending && !nmi {
            // `execute_one` resets the PC and branch bookkeeping. An
            // instruction allowed to keep the answer left no event, SVC,
            // sleep or fault behind.
            debug_assert!(!self.sev && !self.svc_entry);
            debug_assert!(!self.state.asleep && !self.state.locked_up);
            debug_assert_eq!(
                self.arbitration_pends,
                sevonpend_armed(&self.state.sys).then(|| pend_bits(&self.state.sys))
            );
            self.used = 0;
        } else {
            let Some(pends) = self.step_prologue(nmi) else {
                return self.used;
            };
            self.arbitration_pends = pends;
        }
        self.arbitrated = self.execute_one();
        self.tick_time();
        // A steady instruction leaves the pending set alone. Either
        // SysTick can still change it, invalidating the answer in tick_time.
        if !self.arbitrated {
            let pends = self.arbitration_pends;
            self.note_pends(pends.as_ref());
        }
        self.used
    }

    /// Everything [`Exec::step`] does before it reaches an instruction: the
    /// per-step bookkeeping put back, the reset sequence, a lockup cycle, the
    /// interrupt inputs folded in, exception arbitration and a cycle asleep.
    ///
    /// `None` when one of those *was* the step — its cycles are charged and
    /// its counters advanced, and [`Exec::used`] says how many. Otherwise
    /// the step is an instruction at `r[15]`. Both engines use the returned
    /// pending set to detect new `SCR.SEVONPEND` events after the inputs
    /// have been folded in.
    ///
    /// Split out of `step` for the translated engine (`super::engine`),
    /// which makes this step's prologue the first instruction of a block's
    /// and then runs the block in its place. One body, so the two cannot
    /// come to disagree about what a step owes before its instruction.
    #[inline(never)]
    pub(super) fn step_prologue(&mut self, nmi: bool) -> Option<Option<Pends>> {
        self.arbitrated = false;
        self.used = 0;
        self.sev = false;
        self.svc_entry = false;
        self.insn_addr = 0;
        self.branched = false;
        self.it_settled = false;
        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.stkof = false;
            self.stack_floor = 0;
        }
        if self.state.reset_pending {
            self.reset_sequence();
            return None;
        }
        if self.state.locked_up {
            // A lockup below NMI's priority — in HardFault, or at reset —
            // is ended by an NMI, which is activated as normal with the
            // lockup address as its return link (DDI 0419E B1.5.15,
            // DDI 0403D B1.5.15). A lockup inside NMI is not.
            if nmi {
                self.state.sys.set_pending(Exception::NMI, true);
            }
            if self.state.sys.is_pending(Exception::NMI)
                && !self.state.sys.is_active(Exception::NMI)
            {
                self.state.locked_up = false;
                let ret = self.state.r[15];
                self.state.sys.set_pending(Exception::NMI, false);
                self.access_between(Some(ret));
                self.exception_entry(Exception::NMI, ret);
                self.access_between(None);
                self.tick_time();
                return None;
            }
            self.cycle(1);
            self.tick_time();
            return None;
        }

        // `SCR.SEVONPEND`: any exception becoming pending in this step —
        // an input, an NVIC write, a SysTick wrap — sets the event register,
        // enabled or not, maskable or not (DDI 0403E B1.5.18).
        let armed = sevonpend_armed(&self.state.sys);
        if self.leveled || nmi {
            let before = armed.then(|| pend_bits(&self.state.sys));
            self.merge_external(nmi);
            self.note_pends(before.as_ref());
        }
        // An input has already raised its event. If WFE consumes it, the
        // epilogue must not raise it again for the same transition.
        let pends = armed.then(|| pend_bits(&self.state.sys));

        // Arbitration happens before anything else in the step, so an
        // exception that arrives while a lower-priority one is being taken is
        // simply the one that wins here. That collapses *late arrival* into
        // ordinary priority selection: stacking is atomic in this model, so
        // there is no window for an arrival to land in the middle of it.
        if let Some((exc, prio)) = self.state.sys.highest_pending()
            && prio < self.state.execution_priority()
        {
            let ret = self.state.r[15];
            // The frame's records name the instruction this interrupts
            // (`watch`).
            self.access_between(Some(ret));
            #[cfg(feature = "cpu-arm-v8m")]
            if self.state.sys.tz {
                // The same winner, with the security state it targets.
                if let Some(c) = self.state.sys.candidate() {
                    self.tz_entry(c.exc, c.secure, ret);
                }
                self.access_between(None);
                self.tick_time();
                return None;
            }
            self.state.sys.set_pending(exc, false);
            self.exception_entry(exc, ret);
            self.access_between(None);
            self.tick_time();
            return None;
        }

        if self.state.asleep {
            // Whatever would have been taken was, above. What is left to
            // wake on is `WFE`'s event, or for `WFI` an exception that only
            // `PRIMASK` holds off — the wake-up and the exception are
            // separate things there (`State::sleep_ends`).
            if self.state.sleep_ends() {
                self.state.asleep = false;
            } else {
                self.cycle(1);
                self.tick_time();
                self.note_pends(pends.as_ref());
                return None;
            }
        }
        Some(pends)
    }

    /// A translated step always checks for new pending exceptions.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[inline]
    pub(super) fn step_epilogue(&mut self, pends: Option<&Pends>) {
        self.tick_time();
        self.note_pends(pends);
    }

    /// With `SCR.SEVONPEND` set, set the event register if anything has
    /// become pending since the snapshot. A `WFE` asleep on it wakes at
    /// the next step.
    #[inline]
    fn note_pends(&mut self, pends: Option<&Pends>) {
        if let Some(before) = pends
            && sevonpend_event(&self.state.sys, before)
        {
            self.state.event = true;
        }
    }

    /// Fold the external interrupt levels into the NVIC's pending bits, and
    /// the NMI input into its own.
    /// Latch every asserted external input whose exception is not already
    /// active.
    ///
    /// A level-sensitive interrupt pends while its line is high **and the
    /// interrupt is not active**; one still asserted when its handler returns
    /// pends again then (DDI 0403E B3.4.1, and the Cortex-M4 Devices Generic
    /// User Guide §4.2.9, "Level-sensitive interrupts"). Latching it while
    /// the handler runs as well would run every handler that clears its own
    /// source a second, spurious time — which is what happened before, and
    /// what sent the STM32U5 HAL's EXTI handler into a tail-chain.
    fn merge_external(&mut self, nmi: bool) {
        if nmi {
            self.state.sys.set_pending(Exception::NMI, true);
        }
        if !self.leveled {
            return;
        }
        // A word at a time, which is the bit-by-bit rule above applied to
        // thirty-two exceptions at once: an input that idles asserted — a
        // peripheral firmware polls instead of enabling — is otherwise
        // walked before every instruction to pend what is already pending.
        let sys = &mut self.state.sys;
        for ((pending, active), mask) in
            sys.pending.iter_mut().zip(&sys.active).zip(&self.pend_mask)
        {
            *pending |= mask & !active;
        }
    }

    /// Advance SysTick and `DWT_CYCCNT` by the cycles this step charged,
    /// pending the SysTick exception if its counter wrapped and `TICKINT` is
    /// set.
    ///
    /// Both counters are driven from `used` — the cycles this step actually
    /// charged through the bus — rather than from a table of instruction
    /// lengths or anything resembling a wall clock. That is what makes
    /// `DWT_CYCCNT` deterministic, and it is why there is one clock here and
    /// not two that can disagree.
    ///
    /// With none of the counters running there is nothing to advance, and
    /// that is asked here, in the step, as one test of the three enable
    /// bits: firmware that keeps time on a peripheral timer — pico-sdk does —
    /// leaves all of them off, and the call, its frame and the three tests
    /// one after another were being paid for every instruction.
    #[inline]
    fn tick_time(&mut self) {
        let counted = ::core::mem::take(&mut self.counted);
        if self.state.sys.counters_off() {
            return;
        }
        let ticks = self.used - counted;
        // A processor-clocked SysTick between wraps needs just the
        // subtraction in `Sys::tick_systick`. There is no reference phase
        // to advance unless the other bank is counting it. Keep reloads,
        // wraps and either bank's reference clock on the general path.
        let sys = &mut self.state.sys;
        #[cfg(feature = "cpu-arm-v8m")]
        let other = sys.bank.syst_csr & 1 != 0;
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let other = false;
        let cur = sys.syst_cvr & 0x00ff_ffff;
        if sys.syst_csr & 0b101 == 0b101 && !other && sys.syst_rvr != 0 && ticks < u64::from(cur) {
            sys.syst_cvr = cur - ticks as u32;
            sys.tick_cyccnt(ticks);
            return;
        }
        self.tick_counters(ticks);
    }

    /// [`Exec::tick_time`] with a counter running.
    #[inline(never)]
    fn tick_counters(&mut self, ticks: u64) {
        self.state.sys.tick_cyccnt(ticks);
        if self.state.sys.tick_systick(ticks) && self.state.sys.syst_csr & 0b10 != 0 {
            #[cfg(feature = "cpu-arm-v8m")]
            let secure = !self.state.ns;
            #[cfg(not(feature = "cpu-arm-v8m"))]
            let secure = true;
            self.pend_systick(secure);
        }
        // The other security state's timer, on a part with two.
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.bank.syst_csr & 1 != 0 && self.state.sys.tick_other_systick(ticks) {
            let secure = self.state.ns;
            self.pend_systick(secure);
        }
        // Both timers have counted the reference's edges in this span.
        self.state.sys.advance_systick_reference(ticks);
    }

    /// Pend the SysTick exception of the timer that just wrapped.
    #[cold]
    fn pend_systick(&mut self, secure: bool) {
        self.arbitrated = false;
        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.state.sys.pend(Exception::SYSTICK, secure, true);
        }
        #[cfg(not(feature = "cpu-arm-v8m"))]
        {
            let _ = secure;
            self.state.sys.set_pending(Exception::SYSTICK, true);
        }
    }

    /// The reset sequence: `SP` from vector zero, `PC` from vector one
    /// (DDI 0403 B1.5.5).
    fn reset_sequence(&mut self) {
        // The instruction a pass was armed for is gone.
        if self.access.is_some() {
            self.access_pass_spent();
        }
        self.idle.taint();
        self.state.reset_pending = false;
        self.state.asleep = false;
        self.state.locked_up = false;
        self.state.xpsr = xpsr::T;
        self.state.control = 0;
        self.state.primask = false;
        self.state.faultmask = false;
        self.state.basepri = 0;
        self.state.sp_is_psp = false;
        // Both stack limits reset to zero — no limit — on every reset.
        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.state.msplim = 0;
            self.state.psplim = 0;
        }
        // `ResetSCSRegs()` (DDI 0403 B1.5.5, `TakeReset`): every System
        // Control Space register returns to its reset value -- the NVIC's
        // enables, pending and active bits and priorities, the SCB's control
        // and fault registers, SysTick, the MPU, CPACR/FPCCR. A firmware that
        // enabled an interrupt and then reset must not have it taken against
        // the vector table it boots from. The debug logic is outside a local
        // reset -- only a power-on reset clears it (DDI 0403, the debug
        // chapter's reset rules) -- so DEMCR and the DWT keep their state.
        // VTOR has already been set to the reset value by the caller, and the
        // SYSRESETREQ flag belongs to the machine that will act on it.
        let old = ::core::mem::replace(&mut self.state.sys, State::new(self.cfg).sys);
        // A part with both security states resets into Secure state, with
        // the Non-secure registers at their reset values. The caller wrote
        // the reset vector table into the live `VTOR`, whichever state's
        // that was, and it is the Secure one's that boots.
        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.state.ns = false;
            self.state.other = Banked::default();
            self.state.sec = tz::SecCache::new();
        }
        self.forget_fetch_runs();
        self.state.sys.vtor = old.vtor;
        self.state.sys.reset_requested = old.reset_requested;
        self.state.sys.demcr = old.demcr;
        self.state.sys.dwt_ctrl = old.dwt_ctrl;
        self.state.sys.dwt_cyccnt = old.dwt_cyccnt;
        let base = self.state.sys.vtor;
        // The reset vector's stack pointer has its bottom two bits ignored;
        // an entry with `EPSR.T` clear is a HardFault on the first fetch, and
        // that is exactly what leaving `T` unset here produces.
        let sp = self.read_vector(base).unwrap_or(0);
        let pc = self.read_vector(base.wrapping_add(4)).unwrap_or(0);
        self.state.r[13] = sp & !3;
        self.state.sp_other = 0;
        self.state.r[15] = pc & !1;
        if pc & 1 == 0 {
            self.state.xpsr &= !xpsr::T;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        self.resync_security();
        self.cycle(2);
    }

    /// Read one vector table entry, without the MPU or the fault machinery.
    fn read_vector(&mut self, addr: u32) -> Option<u32> {
        if self.idle.recording() {
            // A system call inside a loop reads its vector every iteration.
            let steady = self.space.steady_read(u64::from(addr), Width::U32);
            self.idle.load(u64::from(addr), steady);
            self.idle.loaded(u64::from(addr), 4, self.space);
        }
        // A vector read is a data-side read, and on a Cortex-M7 it looks in
        // the data cache like any other: a table firmware copied into
        // write-back SRAM is read from the cache until it is cleaned.
        let read = if self.state.dcache_on() {
            self.cached_read(addr, Width::U32, self.attrs)
        } else {
            None
        };
        let read = read.unwrap_or_else(|| {
            if let Some(span) = self.caches.data.load_span(self.space, u64::from(addr))
                && let Some(value) = span.read_value(0, Width::U32)
            {
                return Ok(value);
            }
            // A vector in flash can stall just like an LDR. Charge it here
            // so consecutive vector reads each see their own start tick.
            self.publish_position();
            let read = self.data_read(addr, Width::U32, self.attrs);
            self.stalled();
            read
        });
        read.ok()
            .map(|v| self.to_cpu_order(addr, Width::U32, v as u32))
    }

    // -----------------------------------------------------------------
    // Cycles, flags, registers
    // -----------------------------------------------------------------

    fn cycle(&mut self, n: u64) {
        self.used += n;
        self.state.cycles = self.state.cycles.wrapping_add(n);
    }

    #[inline]
    fn flag(&self, mask: u32) -> bool {
        self.state.xpsr & mask != 0
    }

    #[inline]
    fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.state.xpsr |= mask;
        } else {
            self.state.xpsr &= !mask;
        }
    }

    fn set_nz(&mut self, value: u32) {
        self.set_flag(xpsr::N, value & 0x8000_0000 != 0);
        self.set_flag(xpsr::Z, value == 0);
    }

    #[inline]
    fn reg(&self, index: u8) -> u32 {
        self.state.r[(index & 0xf) as usize]
    }

    /// Write a register. Writing the PC here is *not* a branch: every
    /// instruction that can write the PC in ARMv7-M goes through
    /// [`Exec::bx_write_pc`] or [`Exec::branch_write_pc`] instead, so a plain
    /// write of `R15` can only come from an encoding the architecture calls
    /// UNPREDICTABLE. Dropping it keeps such an encoding from silently
    /// becoming a wild branch.
    ///
    /// On an Armv8-M part a write of `SP` below the current stack's limit is
    /// not made, and the instruction faults with `STKOF` when it finishes
    /// (see `super::v8m`).
    #[inline]
    fn set_reg(&mut self, index: u8, value: u32) {
        let index = (index & 0xf) as usize;
        #[cfg(feature = "cpu-arm-v8m")]
        if index == 13 && self.sp_violates(self.state.sp_is_psp, value) {
            self.stkof = true;
            return;
        }
        if index != 15 {
            self.state.r[index] = value;
        }
    }

    /// Fault now, before any memory access, if writing `new` back to `rn`
    /// would put the stack pointer below its limit — so a `PUSH` that
    /// overflows writes nothing (see `super::v8m`). A no-op on ARMv7-M.
    #[inline]
    fn check_sp_writeback(&self, rn: u8, new: u32) -> Ex {
        #[cfg(feature = "cpu-arm-v8m")]
        if rn == 13 && self.sp_violates(self.state.sp_is_psp, new) {
            return Err(Trap::STKOF);
        }
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let _ = (rn, new);
        Ok(())
    }

    /// `BranchWritePC`: stay in Thumb state and drop bit zero
    /// (DDI 0403 A2.3.1).
    fn branch_write_pc(&mut self, target: u32) {
        self.state.r[15] = target & !1;
        self.branched = true;
        self.cycle(2);
    }

    /// `BXWritePC`: `EPSR.T` takes bit zero of the target and the branch
    /// happens either way. A clear bit asks for ARM state, which this
    /// architecture does not have, so the *next* instruction is the INVSTATE
    /// fault — stacking the target as its return address and `T` clear in
    /// the stacked `xPSR`, which is what lets a handler see and repair it.
    /// In Handler mode a target in the top sixteenth of the address space is
    /// an exception return instead (DDI 0403 A2.3.1, B1.5.8; DDI 0419E
    /// A2.3.1).
    fn bx_write_pc(&mut self, target: u32) -> Ex {
        self.bx_write_pc_as(target, None)
    }

    /// [`Exec::bx_write_pc`], written once for the callers that have
    /// nothing to say and for the one that has: `written` is the base
    /// register a `POP` or `LDM` into the `PC` has already written back and
    /// what it held, which an exception return an access observer refuses
    /// has to put back ([`Exec::exception_return_from`]). It goes nowhere
    /// but to the return, so a branch is the same code either way.
    #[inline(always)]
    fn bx_write_pc_as(&mut self, target: u32, written: Option<(u8, u32)>) -> Ex {
        #[cfg(feature = "cpu-arm-v8m")]
        if target >= tz::FNC_RETURN & !1 && self.state.sys.tz {
            // `FNC_RETURN`, or an `EXC_RETURN`, which on Armv8-M is the top
            // byte and not the top nibble.
            if target | 1 == tz::FNC_RETURN {
                return self.function_return();
            }
            if self.state.in_handler() && target >> 24 == 0xff {
                return self.exception_return_from(target, written);
            }
        } else if self.state.in_handler() && exc_return::is_magic(target) {
            return self.exception_return_from(target, written);
        }
        #[cfg(not(feature = "cpu-arm-v8m"))]
        if self.state.in_handler() && exc_return::is_magic(target) {
            return self.exception_return_from(target, written);
        }
        if target & 1 == 0 {
            self.state.xpsr &= !xpsr::T;
        }
        self.state.r[15] = target & !1;
        self.branched = true;
        self.cycle(2);
        Ok(())
    }

    // -----------------------------------------------------------------
    // Memory
    // -----------------------------------------------------------------

    /// The byte order to present a multi-byte value in.
    ///
    /// A little-endian core — every one but a part built big-endian — is
    /// answered here, in the caller; the rest is [`Exec::to_big_order`].
    #[inline(always)]
    fn to_cpu_order(&self, addr: u32, width: Width, value: u32) -> u32 {
        if self.cfg.endian == Endian::Little {
            return value;
        }
        self.to_big_order(addr, width, value)
    }

    /// [`Exec::to_cpu_order`] for a big-endian core.
    #[inline(never)]
    fn to_big_order(&self, addr: u32, width: Width, value: u32) -> u32 {
        if self.space.endian_at(u64::from(addr)) == self.cfg.endian {
            return value;
        }
        match width {
            Width::U8 => value,
            Width::U16 => u32::from((value as u16).swap_bytes()),
            _ => value.swap_bytes(),
        }
    }

    /// Turn a refused access into the right fault.
    ///
    /// A refused *fetch* is `IBUSERR`; a refused data access is `PRECISERR`
    /// with `BFAR` valid. This core has no write buffer, so there is no
    /// imprecise case to report (DDI 0403 B1.5.14).
    fn bus_fault(&mut self, addr: u32, access: Access) -> Trap {
        self.state.faults = self.state.faults.wrapping_add(1);
        self.state.last_fault = addr;
        match access {
            Access::Fetch => Trap {
                write: false,
                exc: Exception::BUS_FAULT,
                status: fsr::BF_IBUSERR,
                far: None,
                to: Target::Auto,
            },
            _ => Trap {
                write: access == Access::Write,
                exc: Exception::BUS_FAULT,
                status: fsr::BF_PRECISERR | fsr::BF_BFARVALID,
                far: Some(addr),
                to: Target::Auto,
            },
        }
    }

    /// The MemManage fault an MPU refusal raises.
    fn mpu_fault(&self, addr: u32, access: Access) -> Trap {
        Trap {
            write: access == Access::Write,
            exc: Exception::MEM_MANAGE,
            status: if access == Access::Fetch {
                fsr::MM_IACCVIOL
            } else {
                fsr::MM_DACCVIOL | fsr::MM_MMARVALID
            },
            far: if access == Access::Fetch {
                None
            } else {
                Some(addr)
            },
            to: Target::Auto,
        }
    }

    /// Check the MPU for an access of `bytes` bytes at `addr`.
    ///
    /// Both ends are checked, because an unaligned access can straddle a
    /// region boundary and the architecture faults if either half is refused.
    #[inline]
    fn check_mpu(&mut self, addr: u32, bytes: u32, access: Access, privileged: bool) -> Ex {
        // Asked for every fetch and every data access, and on nearly all of
        // them the MPU is off or absent: say so before working out the
        // execution priority, which walks the active exceptions and which
        // only an enabled MPU's `HFNMIENA` rule reads.
        if !self.state.sys.mpu_enabled() {
            return Ok(());
        }
        self.check_mpu_enabled(addr, bytes, access, privileged)
    }

    /// [`Exec::check_mpu`] with the MPU on.
    ///
    /// [`Sys::mpu_permits`] at both ends, at the execution priority, with
    /// the answer for a non-negative priority taken from the kept spans
    /// ([`MpuSpans`]). The priority changes it only where `HFNMIENA` is
    /// clear and the priority negative, and there the MPU is bypassed: a
    /// data access is allowed and a fetch is what the default map says
    /// (DDI 0403E.d B3.5.3; DDI 0553A.k `MPUCheck`). So a data access the
    /// MPU allows is allowed at any priority and needs no priority at all,
    /// and the priority — a walk of the active exceptions — is worked out
    /// only for a refusal, or for a fetch.
    fn check_mpu_enabled(&mut self, addr: u32, bytes: u32, access: Access, privileged: bool) -> Ex {
        let state = &*self.state;
        if self
            .caches
            .mpu
            .spans
            .check(&state.sys, addr, bytes, access, privileged, || {
                state.execution_priority()
            })
        {
            return Ok(());
        }
        Err(self.mpu_fault(addr, access))
    }

    /// Whether the kept spans already say an enabled MPU allows an aligned
    /// data access of up to a word at `addr` — at any priority, as
    /// [`Exec::check_mpu_enabled`] has it — without filling anything: the
    /// question [`Exec::plain`] asks, which a miss sends the long way to be
    /// answered and kept.
    #[inline]
    fn mpu_kept_allows(&self, addr: u32, access: Access, privileged: bool) -> bool {
        // Aligned and at most a word, so inside the 32-byte granule `addr`
        // is in, and inside its span.
        let allowed = self.caches.mpu.spans.kept(addr, access, privileged) == Some(true);
        if allowed {
            self.caches
                .mpu
                .spans
                .verify(&self.state.sys, addr, access, privileged, allowed);
        }
        allowed
    }

    /// Reject an unaligned access when `CCR.UNALIGN_TRP` asks, or when the
    /// instruction is one the architecture never allows to be unaligned.
    fn check_alignment(&self, addr: u32, bytes: u32, always: bool) -> Ex {
        if bytes > 1
            && !aligned(addr, bytes)
            && (always || self.state.sys.ccr & ccr::UNALIGN_TRP != 0)
        {
            return Err(Trap {
                write: false,
                exc: Exception::USAGE_FAULT,
                status: fsr::UF_UNALIGNED,
                far: None,
                to: Target::Auto,
            });
        }
        Ok(())
    }

    /// Whether an access of `bytes` bytes at `addr` is one the core has
    /// nothing of its own to say about: naturally aligned, with the MPU off
    /// or already known to allow it ([`Exec::mpu_kept_allows`]), outside the
    /// private peripheral bus and outside the bit-band aliases. What is left
    /// of such an access is the bus's, RAM or device alike.
    #[inline]
    fn plain(&self, addr: u32, bytes: u32, access: Access, privileged: bool) -> bool {
        aligned(addr, bytes)
            && (!self.state.sys.mpu_enabled() || self.mpu_kept_allows(addr, access, privileged))
            && !in_ppb(addr)
            && self.bit_band(addr).is_none()
            && u64::from(addr.wrapping_sub(self.sec_window.0)) >= self.sec_window.1
    }

    /// `self.attrs.with_privileged(privileged)`: what a data access carries.
    ///
    /// Built from the constant rather than copied from the field, which
    /// holds exactly this ([`Exec::new`], [`Exec::with_requester`]): the
    /// requester is the one thing in it that is not a constant, and with the
    /// purpose and the debug flag visible the cache's "is this a fetch?" is
    /// decided when this is compiled rather than on every load.
    #[inline(always)]
    fn data_attrs(&self, privileged: bool) -> MemAttrs {
        let attrs = MemAttrs::DEFAULT
            .with_requester(self.attrs.requester)
            .with_secure(self.attrs.secure);
        debug_assert_eq!(attrs, self.attrs);
        attrs.with_privileged(privileged)
    }

    /// [`AddressSpace::read`] of a data address through the core's own way
    /// to memory ([`Caches`]), for the callers that are not the common load.
    /// Out of line so the lookup is written into the code once for all of
    /// them.
    #[inline(never)]
    fn data_read(&mut self, addr: u32, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        self.caches
            .data
            .read(self.space, u64::from(addr), width, attrs)
    }

    /// Read `bytes` bytes, honouring the private peripheral bus, the MPU and
    /// unaligned support.
    ///
    /// **The core's single data-read choke point**, and therefore where the
    /// spin detector's load hook goes.
    ///
    /// Nearly every load is an aligned one with the MPU off, to an address
    /// the bus decodes, with no idle loop being recorded; that one is made
    /// here, and it is [`Exec::read_mem_checked`] with every branch that
    /// load does not take left out — the same steps in the same order: the
    /// cycle, the position published, the read, the scheduler asked, the
    /// value put in the core's byte order, the spin hook. Everything else
    /// goes to that function.
    fn read_mem(&mut self, addr: u32, bytes: u32, privileged: bool) -> Ex<u32> {
        self.load_mem(addr, bytes, privileged)
    }

    /// [`Exec::read_mem`], written into its caller: for the load instruction
    /// itself, where the call, the frame and the result handed back through
    /// memory were a sixth of the load.
    #[inline(always)]
    fn load_mem(&mut self, addr: u32, bytes: u32, privileged: bool) -> Ex<u32> {
        let value = self.load_value(addr, bytes, privileged)?;
        #[cfg(feature = "cpu-arm-v7m-observe")]
        self.observe_data(addr, bytes, value, false);
        Ok(value)
    }

    #[inline(always)]
    fn load_value(&mut self, addr: u32, bytes: u32, privileged: bool) -> Ex<u32> {
        if self.idle.recording() || !self.plain(addr, bytes, Access::Read, privileged) {
            return self.read_mem_checked(addr, bytes, privileged);
        }
        self.cycle(1);
        let attrs = self.data_attrs(privileged);
        self.publish_position();
        let width = width_of(bytes);
        let read = self
            .caches
            .data
            .read(self.space, u64::from(addr), width, attrs);
        self.settle();
        match read {
            Ok(v) => {
                let value = self.to_cpu_order(addr, width, v as u32);
                self.spin.load(
                    self.space,
                    u64::from(self.insn_addr),
                    u64::from(addr),
                    u64::from(addr),
                    u64::from(value),
                );
                Ok(value)
            }
            Err(_) => Err(self.bus_fault(addr, Access::Read)),
        }
    }

    /// [`Exec::read_mem`] in full: every load the short form above does not
    /// make itself.
    ///
    /// It wraps [`Exec::read_data`] rather than being it, because that one
    /// returns from four places — the PPB, the bit-band alias, the aligned
    /// path and the byte-by-byte path — and a hook repeated four times is a
    /// hook that will eventually be four different hooks. A fault reports
    /// nothing: the guest did not get a value, so there is no value for a
    /// streak to be made of.
    ///
    /// With an access watch attached it is the same load, offered before
    /// it is made and reported after ([`Exec::read_mem_watched`]); the test
    /// of that field is all a core nobody watches does for it.
    #[inline(never)]
    fn read_mem_checked(&mut self, addr: u32, bytes: u32, privileged: bool) -> Ex<u32> {
        if self.access.is_some() {
            return self.read_mem_watched(addr, bytes, privileged);
        }
        self.read_mem_checked_at::<false>(addr, bytes, privileged)
    }

    /// [`Exec::read_mem_checked`] with an access watch attached.
    #[cold]
    #[inline(never)]
    fn read_mem_watched(&mut self, addr: u32, bytes: u32, privileged: bool) -> Ex<u32> {
        self.read_mem_checked_at::<true>(addr, bytes, privileged)
    }

    /// [`Exec::read_mem_checked`] itself, written once for its two callers:
    /// `WATCHED` is whether the load is offered to the attached watch
    /// before it is made and reported once it has been, and the copy that
    /// is not carries nothing for either.
    #[inline(always)]
    fn read_mem_checked_at<const WATCHED: bool>(
        &mut self,
        addr: u32,
        bytes: u32,
        privileged: bool,
    ) -> Ex<u32> {
        // Offered first, before anything is told of the load: a refused one
        // was never made (`watch`, "Stopping before").
        if WATCHED {
            self.access_offer(MemAccessKind::Load, addr, bytes, 0, privileged)?;
        }
        let tracked = self.idle.recording();
        if tracked {
            // Asked before the read, which is when a side effect would
            // happen. An unaligned access is made a byte at a time (below),
            // so it is steady when each of its bytes is.
            let steady = !in_ppb(addr)
                && self.bit_band(addr).is_none()
                && if aligned(addr, bytes) {
                    self.space.steady_read(u64::from(addr), width_of(bytes))
                } else {
                    (0..bytes).all(|k| {
                        self.space
                            .steady_read(u64::from(addr.wrapping_add(k)), Width::U8)
                    })
                };
            self.idle.load(u64::from(addr), steady);
        }
        let value = self.read_data(addr, bytes, privileged)?;
        if WATCHED {
            self.access_report(MemAccessKind::Load, addr, bytes, value);
        }
        if tracked {
            // And what it read, after the read: a device is caught up by it.
            if aligned(addr, bytes) && self.cfg.endian == Endian::Little {
                // The value as memory holds it: a little-endian core's
                // load is the bytes in address order, zero-extended.
                self.idle
                    .loaded_value(u64::from(addr), bytes as u8, u64::from(value));
            } else if aligned(addr, bytes) {
                self.idle.loaded(u64::from(addr), bytes as u8, self.space);
            } else {
                for k in 0..bytes {
                    self.idle
                        .loaded(u64::from(addr.wrapping_add(k)), 1, self.space);
                }
            }
        }
        // `insn_addr`, not `r[15]`: the PC reads as the instruction's address
        // plus four while it executes, and a report naming an address four
        // bytes past the poll would send a reader to the wrong line.
        self.spin.load(
            self.space,
            u64::from(self.insn_addr),
            u64::from(addr),
            u64::from(addr),
            u64::from(value),
        );
        Ok(value)
    }

    /// [`Exec::read_mem_checked`] without the diagnostic hook.
    fn read_data(&mut self, addr: u32, bytes: u32, privileged: bool) -> Ex<u32> {
        self.cycle(1);
        // What the access presents to the bus as its security: the PE's
        // state, unless attribution says the address is Non-secure.
        #[allow(unused_mut)]
        let mut secure = self.attrs.secure;
        if in_ppb(addr) {
            // Before the vendor split: the v6-M rule covers the whole PPB,
            // the board's window included. (The v7-M one is the SCS only.)
            self.check_ppb_privilege(addr, Access::Read, privileged)?;
            if !in_vendor_ppb(addr) {
                return self.read_ppb(addr, bytes);
            }
            // The vendor window: the board decodes it, not the processor. The
            // MPU is skipped because it does not cover the PPB at all (DDI
            // 0403 B3.5), and there is no bit-band alias up here.
        } else {
            #[cfg(feature = "cpu-arm-v8m")]
            {
                secure = self.sec_data(addr, bytes)?;
            }
            self.check_mpu(addr, bytes, Access::Read, privileged)?;
            if let Some(target) = self.bit_band(addr) {
                return self.read_bit_band(addr, target, privileged);
            }
        }
        let attrs = self.attrs.with_privileged(privileged).with_secure(secure);
        self.publish_position();
        if self.state.dcache_on() {
            return self.read_through_cache(addr, bytes, attrs);
        }
        if aligned(addr, bytes) {
            let width = width_of(bytes);
            let read = self.data_read(addr, width, attrs);
            self.settle();
            return match read {
                Ok(v) => Ok(self.to_cpu_order(addr, width, v as u32)),
                Err(_) => Err(self.bus_fault(addr, Access::Read)),
            };
        }
        // Unaligned: assemble byte by byte, which is what byte-invariant
        // addressing means and what makes big-endian BE-8 fall out for free.
        let mut value = 0u32;
        for k in 0..bytes {
            let at = addr.wrapping_add(k);
            let read = self.data_read(at, Width::U8, attrs);
            self.settle();
            let byte = match read {
                Ok(v) => v as u32,
                Err(_) => return Err(self.bus_fault(addr, Access::Read)),
            };
            let lane = if self.cfg.endian == Endian::Little {
                k
            } else {
                bytes - 1 - k
            };
            value |= byte << (8 * lane);
        }
        Ok(value)
    }

    /// Widen the range of addresses stores have touched, while the
    /// translated engine is watching (`Exec::watch_stores`). A store that
    /// then faults is noted too, which costs a translation and nothing else.
    #[inline(always)]
    fn note_written(&mut self, addr: u32, bytes: u32) {
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        if self.watch {
            let lo = u64::from(addr);
            self.wrote = (
                self.wrote.0.min(lo),
                self.wrote.1.max(lo + u64::from(bytes)),
            );
        }
        #[cfg(not(all(feature = "cpu-arm-v7m-lift", feature = "jit")))]
        let _ = (addr, bytes);
    }

    /// Write `bytes` bytes, honouring the private peripheral bus, the MPU and
    /// unaligned support.
    ///
    /// As [`Exec::read_mem`]: the common store — aligned, the MPU off, an
    /// address the bus decodes, no idle tracker watching — is made here, and
    /// is [`Exec::write_mem_checked`] less the branches it does not take.
    fn write_mem(&mut self, addr: u32, bytes: u32, value: u32, privileged: bool) -> Ex {
        self.store_mem(addr, bytes, value, privileged)
    }

    /// [`Exec::write_mem`], written into its caller: for the store
    /// instruction itself, as [`Exec::load_mem`] is for the load.
    #[inline(always)]
    fn store_mem(&mut self, addr: u32, bytes: u32, value: u32, privileged: bool) -> Ex {
        self.store_value(addr, bytes, value, privileged)?;
        #[cfg(feature = "cpu-arm-v7m-observe")]
        self.observe_data(addr, bytes, value, true);
        Ok(())
    }

    #[inline(always)]
    fn store_value(&mut self, addr: u32, bytes: u32, value: u32, privileged: bool) -> Ex {
        // A store of this core's ends any load streak, whether or not it
        // completes: a loop that got as far as issuing one is a loop that is
        // doing something (`core::spin`).
        self.spin.store();
        self.note_written(addr, bytes);
        if self.idle.watching_stores() || !self.plain(addr, bytes, Access::Write, privileged) {
            return self.write_mem_checked(addr, bytes, value, privileged);
        }
        self.cycle(1);
        let attrs = self.data_attrs(privileged);
        self.publish_position();
        let width = width_of(bytes);
        let value = self.to_cpu_order(addr, width, value);
        let wrote =
            self.caches
                .data
                .write(self.space, u64::from(addr), width, u64::from(value), attrs);
        self.settle();
        match wrote {
            Ok(()) => Ok(()),
            Err(_) => Err(self.bus_fault(addr, Access::Write)),
        }
    }

    /// [`Exec::write_mem`] in full, after the spin hook: every store the
    /// short form above does not make itself.
    ///
    /// With an access watch attached it is the same store, offered before
    /// it is made and reported after ([`Exec::write_mem_watched`]).
    #[inline(never)]
    fn write_mem_checked(&mut self, addr: u32, bytes: u32, value: u32, privileged: bool) -> Ex {
        // Noted here as well as in `store_mem`: the exception entry's
        // stacking and the other stores that do not start there arrive here.
        self.note_written(addr, bytes);
        if self.access.is_some() {
            return self.write_mem_watched(addr, bytes, value, privileged);
        }
        self.write_mem_checked_at::<false>(addr, bytes, value, privileged)
    }

    /// [`Exec::write_mem_checked`] with an access watch attached.
    #[cold]
    #[inline(never)]
    fn write_mem_watched(&mut self, addr: u32, bytes: u32, value: u32, privileged: bool) -> Ex {
        self.write_mem_checked_at::<true>(addr, bytes, value, privileged)
    }

    /// [`Exec::write_mem_checked`] itself, written once for its two
    /// callers, as [`Exec::read_mem_checked_at`] is.
    #[inline(always)]
    fn write_mem_checked_at<const WATCHED: bool>(
        &mut self,
        addr: u32,
        bytes: u32,
        value: u32,
        privileged: bool,
    ) -> Ex {
        if WATCHED {
            self.access_offer(MemAccessKind::Store, addr, bytes, value, privileged)?;
        }
        if self.idle.watching_stores() {
            // Asked before the write, so the tracker can keep what the
            // location held (`core::idle`: an iteration must put back what
            // it wrote).
            let kind = if in_ppb(addr) || self.bit_band(addr).is_some() {
                idle::StoreKind::Other
            } else if aligned(addr, bytes) {
                self.space.store_kind(u64::from(addr), width_of(bytes))
            } else if (0..bytes).all(|k| {
                self.space
                    .store_kind(u64::from(addr.wrapping_add(k)), Width::U8)
                    == idle::StoreKind::Ram
            }) {
                // Unaligned, so written a byte at a time (below): RAM bytes.
                idle::StoreKind::Ram
            } else {
                idle::StoreKind::Other
            };
            self.idle
                .store(u64::from(addr), bytes as u8, kind, self.space);
        }
        let wrote = self.write_data(addr, bytes, value, privileged);
        if WATCHED && wrote.is_ok() {
            self.access_report(MemAccessKind::Store, addr, bytes, value);
        }
        wrote
    }

    /// [`Exec::write_mem_checked`] without the hooks: the store itself.
    fn write_data(&mut self, addr: u32, bytes: u32, value: u32, privileged: bool) -> Ex {
        self.cycle(1);
        #[allow(unused_mut)]
        let mut secure = self.attrs.secure;
        if in_ppb(addr) {
            // Before the vendor split: the v6-M rule covers the whole PPB,
            // the board's window included. (The v7-M one is the SCS only.)
            self.check_ppb_privilege(addr, Access::Write, privileged)?;
            if !in_vendor_ppb(addr) {
                return self.write_ppb(addr, bytes, value);
            }
            // As `read_mem`: the vendor window is the board's.
        } else {
            #[cfg(feature = "cpu-arm-v8m")]
            {
                secure = self.sec_data(addr, bytes)?;
            }
            self.check_mpu(addr, bytes, Access::Write, privileged)?;
            if let Some(target) = self.bit_band(addr) {
                return self.write_bit_band(addr, target, value, privileged);
            }
        }
        let attrs = self.attrs.with_privileged(privileged).with_secure(secure);
        self.publish_position();
        if self.state.dcache_on() {
            return self.write_through_cache(addr, bytes, value, attrs);
        }
        if aligned(addr, bytes) {
            let width = width_of(bytes);
            let value = self.to_cpu_order(addr, width, value);
            let wrote =
                self.caches
                    .data
                    .write(self.space, u64::from(addr), width, u64::from(value), attrs);
            self.settle();
            return match wrote {
                Ok(()) => Ok(()),
                Err(_) => Err(self.bus_fault(addr, Access::Write)),
            };
        }
        for k in 0..bytes {
            let at = addr.wrapping_add(k);
            let lane = if self.cfg.endian == Endian::Little {
                k
            } else {
                bytes - 1 - k
            };
            let byte = u64::from((value >> (8 * lane)) & 0xff);
            let wrote = self.space.write(u64::from(at), Width::U8, byte, attrs);
            self.settle();
            if wrote.is_err() {
                if self.access.is_some() {
                    self.access_report_partial(addr, bytes, k, value);
                }
                return Err(self.bus_fault(addr, Access::Write));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // The data cache (`super::cache`), incoherent model only
    // -----------------------------------------------------------------

    /// A load of `width` at `addr` through the data cache, or `None` when
    /// the address is not cacheable and the caller goes to the bus.
    fn cached_read(&mut self, addr: u32, width: Width, attrs: MemAttrs) -> Option<MemResult<u64>> {
        let priority = self.state.execution_priority();
        self.state.sys.cache_policy(addr, priority)?;
        let dcache = self.state.dcache.as_deref_mut()?;
        Some(dcache.read(self.space, addr, width, attrs))
    }

    /// [`Exec::read_data`]'s bus access while the data cache holds lines.
    /// An aligned access never crosses a line; an unaligned one is made a
    /// byte at a time, as it is without the cache, each byte looked up on
    /// its own.
    #[inline(never)]
    fn read_through_cache(&mut self, addr: u32, bytes: u32, attrs: MemAttrs) -> Ex<u32> {
        if aligned(addr, bytes) {
            let width = width_of(bytes);
            let read = match self.cached_read(addr, width, attrs) {
                Some(read) => read,
                None => self.data_read(addr, width, attrs),
            };
            self.settle();
            return match read {
                Ok(v) => Ok(self.to_cpu_order(addr, width, v as u32)),
                Err(_) => Err(self.bus_fault(addr, Access::Read)),
            };
        }
        let mut value = 0u32;
        for k in 0..bytes {
            let at = addr.wrapping_add(k);
            let read = match self.cached_read(at, Width::U8, attrs) {
                Some(read) => read,
                None => self.data_read(at, Width::U8, attrs),
            };
            self.settle();
            let byte = match read {
                Ok(v) => v as u32,
                Err(_) => return Err(self.bus_fault(addr, Access::Read)),
            };
            let lane = if self.cfg.endian == Endian::Little {
                k
            } else {
                bytes - 1 - k
            };
            value |= byte << (8 * lane);
        }
        Ok(value)
    }

    /// A store of `width` at `addr` through the data cache, or to the bus
    /// when the address is not cacheable.
    fn cached_write(&mut self, addr: u32, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        let priority = self.state.execution_priority();
        let policy = self.state.sys.cache_policy(addr, priority);
        match (policy, self.state.dcache.as_deref_mut()) {
            (Some(policy), Some(dcache)) => {
                dcache.write(self.space, addr, width, value, attrs, policy)
            }
            _ => self.space.write(u64::from(addr), width, value, attrs),
        }
    }

    /// [`Exec::write_mem_checked`]'s bus access while the data cache holds
    /// lines.
    #[inline(never)]
    fn write_through_cache(&mut self, addr: u32, bytes: u32, value: u32, attrs: MemAttrs) -> Ex {
        if aligned(addr, bytes) {
            let width = width_of(bytes);
            let value = self.to_cpu_order(addr, width, value);
            let wrote = self.cached_write(addr, width, u64::from(value), attrs);
            self.settle();
            return match wrote {
                Ok(()) => Ok(()),
                Err(_) => Err(self.bus_fault(addr, Access::Write)),
            };
        }
        for k in 0..bytes {
            let at = addr.wrapping_add(k);
            let lane = if self.cfg.endian == Endian::Little {
                k
            } else {
                bytes - 1 - k
            };
            let byte = u64::from((value >> (8 * lane)) & 0xff);
            let wrote = self.cached_write(at, Width::U8, byte, attrs);
            self.settle();
            if wrote.is_err() {
                if self.access.is_some() {
                    self.access_report_partial(addr, bytes, k, value);
                }
                return Err(self.bus_fault(addr, Access::Write));
            }
        }
        Ok(())
    }

    /// Carry out a data-cache maintenance operation written to `word`, on a
    /// part whose cache holds lines (DDI 0403E.e B2.2.7). They act whether
    /// or not `CCR.DC` is set — firmware invalidates the whole cache *before*
    /// enabling it — and the write-backs a clean makes are privileged data
    /// writes from this core. Anything else written here is not one, and is
    /// left to the system block.
    fn maintain(&mut self, word: u32, operand: u32) {
        let (by_address, clean, invalidate) = match word {
            cache::DCIMVAC => (true, false, true),
            cache::DCCMVAU | cache::DCCMVAC => (true, true, false),
            cache::DCCIMVAC => (true, true, true),
            cache::DCISW => (false, false, true),
            cache::DCCSW => (false, true, false),
            cache::DCCISW => (false, true, true),
            _ => return,
        };
        let attrs = self.attrs.with_privileged(true);
        let Some(dcache) = self.state.dcache.as_deref_mut() else {
            return;
        };
        if by_address {
            dcache.by_address(self.space, operand, clean, invalidate, attrs);
        } else {
            dcache.by_set_way(self.space, operand, clean, invalidate, attrs);
        }
    }

    // -----------------------------------------------------------------
    // Bit-banding
    // -----------------------------------------------------------------

    /// The bit `addr` names, if this part has the alias windows and `addr`
    /// is in one.
    ///
    /// Called after the MPU check and before the bus access, which is where
    /// the hardware puts it: the alias is decoded by the processor's bus
    /// matrix, downstream of the MPU that lives in the core. So an MPU region
    /// describing `0x20000000` does *not* describe `0x22000000`, and CMSIS
    /// setups that bit-band have to cover both — see
    /// [`Config::with_bit_band`](super::Config::with_bit_band).
    #[inline]
    fn bit_band(&self, addr: u32) -> Option<BitBand> {
        if self.cfg.bit_band {
            bit_band_target(addr)
        } else {
            None
        }
    }

    /// Which bit of the *word* holding `target.byte` the alias names, once
    /// the word is in this core's byte order.
    ///
    /// The architecture states the mapping in bytes, and the access this
    /// makes is a word, so the byte's lane within that word has to be put
    /// back. Under BE-8 the byte at the word's own address is the most
    /// significant one, which is the only thing endianness changes here.
    fn bit_lane(&self, target: BitBand) -> u32 {
        let byte_in_word = target.byte % 4;
        let lane = if self.cfg.endian == Endian::Little {
            byte_in_word
        } else {
            3 - byte_in_word
        };
        lane * 8 + target.bit
    }

    /// The word behind a bit-band alias, through the ordinary dispatcher.
    ///
    /// `alias` is what goes in `BFAR` if the bus refuses: the instruction
    /// named the alias, and a fault report that named the target instead
    /// would point at an address the program never wrote down.
    fn bit_band_word(&mut self, alias: u32, word: u32, privileged: bool) -> Ex<u32> {
        let attrs = self.attrs.with_privileged(privileged);
        self.publish_position();
        let read = self.data_read(word, Width::U32, attrs);
        self.settle();
        match read {
            Ok(v) => Ok(self.to_cpu_order(word, Width::U32, v as u32)),
            Err(_) => Err(self.bus_fault(alias, Access::Read)),
        }
    }

    /// Read one bit through a bit-band alias.
    ///
    /// The result is zero or one and nothing else, whatever the access width
    /// was: a byte, halfword or word load from the alias all name the same
    /// bit and all answer with it, because bits [1:0] of the alias offset
    /// are not part of the mapping.
    fn read_bit_band(&mut self, alias: u32, target: BitBand, privileged: bool) -> Ex<u32> {
        let word = target.byte & !3;
        let value = self.bit_band_word(alias, word, privileged)?;
        Ok((value >> self.bit_lane(target)) & 1)
    }

    /// Write one bit through a bit-band alias.
    ///
    /// Bit [0] of the value decides; bits [31:1] are ignored, so writing
    /// `0x01` and writing `0xFF` do the same thing and so do `0x00` and
    /// `0x0E`.
    ///
    /// # One read and one write, and nothing in between
    ///
    /// The read-modify-write goes through the normal dispatcher, so a device
    /// mapped at the target sees exactly the two accesses it would see from
    /// an `LDR`/`STR` pair and its read side effects happen exactly once.
    /// What it must *not* see is another master's access landing between
    /// them — the architecture makes a bit-band write indivisible — so the
    /// pair is taken under the space's [`BusLock`](rsemu_core::space::BusLock),
    /// the same primitive an x86 `LOCK` prefix and a RISC-V AMO use, which
    /// carries the barrier at each end as well as the exclusion.
    ///
    /// The extra cycle is charged here rather than assumed: this is two bus
    /// accesses, and cycle accounting in this core is per-access.
    ///
    /// The guard borrows the *space* rather than `self`, copying
    /// `self.space` out first — the same shape `cpu::riscv::exec` and
    /// `cpu::arm::a64::exec` use, and what leaves `self` free to be borrowed
    /// mutably underneath it.
    fn write_bit_band(&mut self, alias: u32, target: BitBand, value: u32, privileged: bool) -> Ex {
        let word = target.byte & !3;
        let lane = self.bit_lane(target);
        // The word the alias writes is somewhere else entirely.
        self.note_written(word, 4);
        let space: &'a AddressSpace = self.space;
        let _bus = space.bus_lock().acquire();
        self.cycle(1);
        let old = self.bit_band_word(alias, word, privileged)?;
        let new = if value & 1 != 0 {
            old | (1 << lane)
        } else {
            old & !(1 << lane)
        };
        let attrs = self.attrs.with_privileged(privileged);
        let new = self.to_cpu_order(word, Width::U32, new);
        let wrote = self
            .space
            .write(u64::from(word), Width::U32, u64::from(new), attrs);
        self.settle();
        match wrote {
            Ok(()) => Ok(()),
            Err(_) => Err(self.bus_fault(alias, Access::Write)),
        }
    }

    /// Refuse an unprivileged access to the private peripheral bus where the
    /// architecture forbids one. It is raised as a precise bus fault and the
    /// access is never made.
    ///
    /// On ARMv6-M the rule covers the whole PPB: "Unprivileged accesses to
    /// the PPB generate a HardFault error, without causing a PPB access"
    /// (DDI 0419E B3.1.1) — the bus fault, which escalates.
    ///
    /// On ARMv7-M it covers the System Control Space, `0xE000E000` to
    /// `0xE000EFFF`: unprivileged access to the PPB is a precise BusFault
    /// unless a register says otherwise (DDI 0403E B3.1.1), and in the SCS
    /// only `STIR` says otherwise — unprivileged code may *write* it when
    /// `CCR.USERSETMPEND` is set (B3.2, B3.4.3). The rest of the internal
    /// PPB — ITM, DWT, FPB — is debug logic with rules of its own (the ITM
    /// stimulus ports are opened to unprivileged code by `ITM_TPR`, part C),
    /// and is left as it was.
    ///
    /// On Armv8-M with the Security Extension the Non-secure alias,
    /// `SCS_NS` at `0xE002E000`, is in the PPB too and takes the same rule
    /// as the register it aliases, `STIR_NS` included (DDI 0553, the System
    /// Control Space and its Non-secure alias; unprivileged PPB access is a
    /// BusFault unless the register says otherwise). Its `USERSETMPEND` is
    /// the live `CCR`, the accessing state's: the bit governs what that
    /// state's unprivileged code may do, and only the Secure state sees the
    /// alias at all (from Non-secure state it is RAZ/WI past this check).
    ///
    /// Only the data paths reach this: a debugger reads the system block
    /// through [`Sys`] directly, never through [`Exec`] (whose attributes are
    /// never `debug`, [`Exec::data_attrs`]), so a debug access cannot fault
    /// here. The MPU is not consulted first because it does not cover the
    /// PPB (DDI 0403E B3.5.1), so this is a BusFault and never a MemManage.
    /// Privileged code never gets past the first test, and the load and
    /// store fast paths never call this at all ([`Exec::plain`] sends every
    /// PPB address to the slow path).
    #[inline]
    fn check_ppb_privilege(&mut self, addr: u32, access: Access, privileged: bool) -> Ex {
        if privileged {
            return Ok(());
        }
        if self.cfg.is_v6m() {
            return Err(self.bus_fault(addr, access));
        }
        #[allow(unused_mut)]
        let mut scs = addr;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz && tz::in_ns_alias(addr) {
            scs = addr - 0x2_0000;
        }
        if (SCS_BASE..SCS_END).contains(&scs)
            && !(access == Access::Write
                && scs & !3 == STIR
                && self.state.sys.ccr & ccr::USERSETMPEND != 0)
        {
            return Err(self.bus_fault(addr, access));
        }
        Ok(())
    }

    /// Read from the private peripheral bus.
    ///
    /// Sub-word reads take the containing word and extract, which is what the
    /// byte-addressable priority registers need and what the architecture
    /// permits for them (DDI 0403 B3.2.3).
    fn read_ppb(&mut self, addr: u32, bytes: u32) -> Ex<u32> {
        // COUNTFLAG reports a wrap since the last read, then clears
        // (DDI 0403E B3.3.3). Sample at the data transfer, including
        // the clocks already charged by this load. Exception entry still
        // waits for the instruction boundary. Any later transfers in the
        // same instruction have their own clocks left for the epilogue.
        let csr = addr & !3 == SYST_CSR;
        #[cfg(feature = "cpu-arm-v8m")]
        let csr = csr || (self.state.sys.tz && !self.state.ns && addr & !3 == SYST_CSR + 0x2_0000);
        if csr && !self.attrs.debug && !self.state.sys.counters_off() {
            self.tick_time();
            self.counted = self.used;
        }
        // `DWT_PCSR` is the one register in the block whose value is not in
        // `Sys`: it samples the program counter, and the only thing that
        // knows the program counter is the core. Sampling profilers read it
        // and nothing else, so intercepting it here costs the hot path
        // nothing and keeps a derived value out of the snapshot.
        if addr & !3 == DWT_PCSR {
            return Ok(extract(self.insn_addr, addr, bytes));
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz && tz::in_ns_alias(addr) {
            return Ok(extract(self.read_ns_alias(addr), addr, bytes));
        }
        let Some(mut word) = self.state.sys.read_word(addr, self.attrs.debug) else {
            return Err(self.bus_fault(addr, Access::Read));
        };
        // `AIRCR.ENDIANNESS` reports the data endianness, which is the
        // core's configuration and not the system block's (DDI 0403D
        // B3.2.6, DDI 0419E B3.2.6; the Cortex-M0 TRM's Table 4-1 gives
        // AIRCR as 0x00008000 on a big-endian build).
        if addr & !3 == 0xe000_ed0c && self.cfg.endian == Endian::Big {
            word |= 1 << 15;
        }
        // `ICSR.VECTACTIVE` is the exception number currently executing — i.e.
        // `IPSR` — which lives in the core's `xPSR`, not in `Sys` (DDI 0403
        // B3.2.4, DDI 0419E B3.2.4). Inject it here the same way `DWT_PCSR` and
        // `AIRCR.ENDIANNESS` are: a core value the system block cannot hold.
        if addr & !3 == 0xe000_ed04 {
            word |= self.state.xpsr & xpsr::EXCEPTION;
        }
        Ok(extract(word, addr, bytes))
    }

    /// Write to the private peripheral bus.
    ///
    /// A sub-word write is a read-modify-write of the containing word. That
    /// is exactly right for `NVIC_IPR` and `SHPR1-3`, the only registers the
    /// architecture guarantees byte access to; for the write-one-to-set
    /// registers a sub-word write is not architecturally defined and this is
    /// simply one legal answer.
    fn write_ppb(&mut self, addr: u32, bytes: u32, value: u32) -> Ex {
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz {
            return self.write_ppb_tz(addr, bytes, value);
        }
        self.write_ppb_word(addr, bytes, value)
    }

    /// [`Exec::write_ppb`] to the live view of the System Control Space.
    fn write_ppb_word(&mut self, addr: u32, bytes: u32, value: u32) -> Ex {
        let full = if bytes == 4 {
            value
        } else {
            let Some(old) = self.state.sys.read_word(addr, true) else {
                return Err(self.bus_fault(addr, Access::Write));
            };
            insert(old, addr, bytes, value)
        };
        if self.state.dcache.is_some() {
            self.maintain(addr & !3, full);
        }
        if self.state.sys.write_word(addr, full) {
            // Any register here may be one the fetch path took for granted
            // (`MPU_CTRL`, a region); the next fetch asks again.
            self.forget_fetch_runs();
            // And `CCR.DC` may have moved the data cache onto or off the
            // load and store paths.
            if self.state.dcache.is_some() {
                self.sec_window = self.slow_window();
            }
            Ok(())
        } else {
            Err(self.bus_fault(addr, Access::Write))
        }
    }

    /// Fetch one instruction halfword.
    #[inline]
    fn fetch(&mut self, addr: u32) -> Ex<u16> {
        // Instructions are always little-endian in ARMv7-M, whatever the data
        // endianness (DDI 0403 A3.3).
        //
        // `check_mpu`, with the privilege level worked out only once the
        // MPU is known to be on: it is the MPU's question, and this is asked
        // for every halfword.
        #[cfg(feature = "cpu-arm-v8m")]
        // The range leaves out its last halfword (`fetch_insn_slow`), so
        // the second half of an instruction that starts inside it is free.
        if self.state.sys.tz
            && (self.fetch_range.1 == 0
                || addr.wrapping_sub(self.fetch_range.0) >= self.fetch_range.1 + 2)
        {
            return self.fetch_tz(addr);
        }
        if self.state.sys.mpu_enabled() {
            let privileged = self.state.privileged();
            self.check_mpu_enabled(addr, 2, Access::Fetch, privileged)?;
        } else if self.default_xn(addr) {
            return Err(self.mpu_fault(addr, Access::Fetch));
        }
        self.fetch_bus(addr, self.fetch_attrs)
    }

    /// Whether, with the MPU off, the default memory map refuses to let the
    /// PE execute from `addr` ([`default_map_xn`]). Armv8-M has the same
    /// map and the same rule (DDI 0553A.k `DefaultPermissions`, `MPUCheck`).
    #[inline]
    fn default_xn(&self, addr: u32) -> bool {
        default_map_xn(addr)
    }

    /// The bus half of [`Exec::fetch`]: one instruction halfword, read with
    /// `attrs`, after whatever the core had to say about the address.
    #[inline]
    fn fetch_bus(&mut self, addr: u32, attrs: MemAttrs) -> Ex<u16> {
        // The bus is told this is a fetch, so a mapping without `Perms::EXEC`
        // refuses it and still answers a load of the same bytes. This is the
        // *bus* decode, one layer out from the MPU check above — an M-profile
        // XN region and a board that does not sell instructions on that
        // aperture are two different refusals, and both are `BusFault`.
        // A fetch is a read, and one a device answers may have an effect of
        // its own: the RP2350's flash window counts every access in a
        // register firmware can read (`CTR_ACC`). An iteration made of such
        // fetches is not a fixed point — skipping it would leave the count
        // short — so it is held to what a load is held to. Only this way
        // round: a fetch `fetch_insn` served from a page of plain memory
        // never comes here, and plain memory is always steady.
        if self.idle.recording() && !self.space.steady_fetch(u64::from(addr), Width::U16) {
            self.idle.taint();
        }
        // Keep ReadCache's plain-memory path free of cursor updates. A
        // device, though, needs the current tick to add a wait state to
        // this halfword, even if the last data access was many cycles ago.
        let at = u64::from(addr);
        if let Some(span) = self
            .caches
            .fetches
            .span_at(self.space, at, attrs.read_perm())
            && let Some(value) = span.read_value(at & (ReadCache::PAGE - 1), Width::U16)
        {
            return Ok(value as u16);
        }
        self.publish_position();
        let read = self.space.read(at, Width::U16, attrs);
        self.stalled();
        match read {
            Ok(v) => Ok(v as u16),
            Err(_) => Err(self.bus_fault(addr, Access::Fetch)),
        }
    }

    /// Fetch the instruction at `pc`: its first halfword, and its second if
    /// the first says there is one (zero otherwise).
    ///
    /// [`Exec::fetch`] once or twice — and that is literally what it is
    /// whenever the MPU is on or the page is not plain memory. With the MPU
    /// off and the instruction in a page the fetch cache can describe, both
    /// halfwords come out of one lookup of that page instead of two, and
    /// nearly a third of Thumb-2 code is thirty-two-bit encodings.
    ///
    /// Nothing is reordered to get there. With the MPU off `fetch` is its
    /// read and nothing else; a read through a [`ReadCache`] span is the
    /// read `fetch` would have made, with the same value, and cannot fail;
    /// and the second halfword is read only once the first has said it
    /// exists. An instruction that straddles a page has its second halfword
    /// fetched the ordinary way.
    ///
    /// "The MPU is off" is not asked per instruction either: it is part of
    /// what `Exec::fetch_range` records about the memory being executed
    /// from, with — on a part with both security states — its attribution.
    /// A fetch from anywhere else goes to [`Exec::fetch_insn_slow`], which
    /// asks both and, when the answers allow, makes the run around it the
    /// one fetched from freely.
    ///
    /// `inline(always)`, as [`Exec::load_mem`] is and for its reason: this
    /// has one caller, the instruction loop, and out of line the call, the
    /// frame and the pair handed back through memory were measured at a
    /// quarter of a compute loop's time. The slow half must not call back
    /// into it, or the compiler has two callers and stops inlining.
    ///
    /// # The page the last instruction came from
    ///
    /// Nearly every instruction is on the page the one before it was on. For
    /// those the span the fetch cache answered with is kept
    /// (`Exec::fetch_span`) and both halfwords come out of it as one
    /// four-byte read — the same bytes the two halfword reads return, split
    /// in the region's byte order. The caller discards the second half
    /// when the instruction is sixteen bits. Reading the two bytes
    /// after a sixteen-bit instruction has no effect anyone can see: a span
    /// is plain memory, and the cycle a fetch costs is charged by the
    /// instruction, not by the read. The last halfword of a page, a change
    /// of page and a topology change all go the way every fetch used to
    /// ([`Exec::fetch_insn_paged`]).
    #[inline(always)]
    fn fetch_insn(&mut self, pc: u32) -> Ex<(u16, u16)> {
        if pc.wrapping_sub(self.fetch_range.0) >= self.fetch_range.1 {
            return self.fetch_insn_slow(pc);
        }
        if pc & !0xfff == self.fetch_page
            && let Some(span) = &self.fetch_span
            && span.generation() == self.space.generation()
            && let Some(word) = span.read_value(u64::from(pc & 0xfff), Width::U32)
        {
            let (first, second) = match span.endian() {
                Endian::Little => (word as u16, (word >> 16) as u16),
                Endian::Big => ((word >> 16) as u16, word as u16),
            };
            return Ok((first, second));
        }
        self.fetch_insn_paged(pc)
    }

    /// [`Exec::fetch_insn`] inside the range, for an instruction the kept
    /// span does not serve: through the fetch cache, a halfword at a time,
    /// remembering the span it answers with for the instructions that
    /// follow.
    #[inline(never)]
    fn fetch_insn_paged(&mut self, pc: u32) -> Ex<(u16, u16)> {
        {
            let at = u64::from(pc) & (ReadCache::PAGE - 1);
            let need = self.fetch_need;
            let span = self.caches.fetches.span_at(self.space, u64::from(pc), need);
            // Whatever was kept is of another page or another topology.
            self.fetch_page = if span.is_some() { pc & !0xfff } else { NO_PAGE };
            self.fetch_span = span.cloned();
            if let Some(span) = span
                && let Some(first) = span.read_value(at, Width::U16)
            {
                let first = first as u16;
                if !is_32bit(first) {
                    return Ok((first, 0));
                }
                if let Some(second) = span.read_value(at + 2, Width::U16) {
                    return Ok((first, second as u16));
                }
                return Ok((first, self.fetch(pc.wrapping_add(2))?));
            }
        }
        let first = self.fetch(pc)?;
        let second = if is_32bit(first) {
            self.fetch(pc.wrapping_add(2))?
        } else {
            0
        };
        Ok((first, second))
    }

    /// [`Exec::fetch_insn`] from a page nothing is yet known about: decide
    /// whether fetches from it need the core's checks, remember it if they
    /// do not, and fetch.
    #[inline(never)]
    fn fetch_insn_slow(&mut self, pc: u32) -> Ex<(u16, u16)> {
        #[cfg(feature = "cpu-arm-v8m")]
        let free = self.fetch_free(pc);
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let free = Some((pc & !0xfff, 0x1000));
        // With the MPU on, what is free is what it also allows. Firmware
        // that keeps its MPU enabled — the RP2350's boot ROM does, from its
        // first instructions — would otherwise come here for every
        // instruction it executes.
        let free = match free {
            Some(run) if self.state.sys.mpu_enabled() => self.mpu_fetch_run(pc, run),
            // Execute-never pages are never free: every fetch from one
            // goes to `fetch`, which faults it. The regions are 512 MiB
            // aligned, so a page is wholly in one or wholly out.
            Some(_) if self.default_xn(pc) => None,
            free => free,
        };
        // Less the last halfword, so that both halves of an instruction
        // that starts inside the range are inside the run.
        let inside = matches!(free, Some((lo, len)) if pc.wrapping_sub(lo) < len - 2);
        if let (true, Some((lo, len))) = (inside, free) {
            // This instruction by the halfword — the checks pass, the
            // range being what says so — and the next ones the short way.
            self.fetch_range = (lo, len - 2);
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz && !inside {
            return self.fetch_insn_tz(pc);
        }
        let first = self.fetch(pc)?;
        let second = if is_32bit(first) {
            self.fetch(pc.wrapping_add(2))?
        } else {
            0
        };
        Ok((first, second))
    }

    /// The run around `pc`, inside `run`, that an enabled MPU lets the PE
    /// execute at its present privilege, or `None` if it does not allow `pc`
    /// itself or the question cannot be settled once.
    ///
    /// The run is found a span at a time ([`Sys::mpu_span`]) outward from
    /// `pc`: the MPU's answer is one across a span, so each span is one
    /// question. The answer is kept per page and per privilege level
    /// (`Exec::mpu_runs`), so code that calls between pages asks once for
    /// each.
    ///
    /// Not while the execution priority is negative with `MPU_CTRL.HFNMIENA`
    /// clear: the MPU does not apply there at all, so a run found there
    /// could be wider than the one that holds a moment later; a handler at
    /// that priority fetches the long way, as every fetch under an enabled
    /// MPU used to. With `HFNMIENA` set the MPU applies at every priority
    /// alike, and the priority is not worked out.
    fn mpu_fetch_run(&mut self, pc: u32, run: (u32, u32)) -> Option<(u32, u32)> {
        // With `HFNMIENA` set the priority does not enter into it.
        if self.state.sys.mpu_ctrl & 0b10 == 0 && self.state.execution_priority() < 0 {
            return None;
        }
        let privileged = self.state.privileged();
        let slot = (pc >> 12) as usize & (MPU_RUNS - 1);
        let kept = self.caches.mpu.runs[usize::from(privileged)][slot];
        if pc.wrapping_sub(kept.0) < kept.1 {
            return Some(kept);
        }
        let found = self
            .caches
            .mpu
            .spans
            .fetch_run(&self.state.sys, pc, run, privileged)?;
        self.caches.mpu.runs[usize::from(privileged)][slot] = found;
        Some(found)
    }

    /// Forget everything the fetch path took for granted about the System
    /// Control Space: the range, and what the MPU was found to allow.
    pub(super) fn forget_fetch_runs(&mut self) {
        self.fetch_range = NO_RANGE;
        self.caches.mpu.forget();
    }

    // -----------------------------------------------------------------
    // Exceptions
    // -----------------------------------------------------------------

    /// Record a fault's status bits and take it, escalating where the
    /// architecture says to (DDI 0403 B1.5.4).
    fn take_trap(&mut self, trap: Trap, return_address: u32) {
        // Not a fault at all when an observer refused one of the
        // instruction's accesses: the instruction is abandoned, and what
        // came up as `trap` only carried that here (`watch`).
        if self.access.is_some() && self.access_refusal(return_address) {
            return;
        }
        if self.exits.contains(ExitReason::FAULT) {
            let exit = self.fault_exit(&trap, return_address);
            self.state.r[15] = return_address;
            self.branched = true;
            self.raise_exit(exit);
            return;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz {
            return self.tz_take_trap(trap, return_address);
        }
        let prio = self.state.execution_priority();
        match self.escalate(trap, prio) {
            Some(target) => self.exception_entry(target, return_address),
            None => self.lockup(),
        }
    }

    /// Record a fault's status bits and fault address, and work out what it
    /// is taken as against the execution priority `prio`: itself, or a
    /// forced HardFault where it is disabled or cannot preempt. `None` is a
    /// HardFault at a priority HardFault cannot preempt — a lockup
    /// (DDI 0403 B1.5.4, B1.5.15).
    fn escalate(&mut self, trap: Trap, prio: i32) -> Option<Exception> {
        self.state.sys.cfsr |= trap.status;
        if let Some(far) = trap.far {
            if trap.exc == Exception::MEM_MANAGE {
                self.state.sys.mmfar = far;
            } else {
                self.state.sys.bfar = far;
            }
        }
        let mut target = trap.exc;
        if target.is_configurable_fault()
            && (!self.state.sys.is_enabled(target) || self.state.sys.priority_of(target) >= prio)
        {
            self.state.sys.hfsr |= fsr::HF_FORCED;
            target = Exception::HARD_FAULT;
        }
        if target == Exception::HARD_FAULT && prio <= -1 {
            return None;
        }
        Some(target)
    }

    /// Lock the PE up at the current priority.
    fn lockup(&mut self) {
        self.idle.taint();
        self.state.locked_up = true;
        self.state.r[15] = self.lockup_address();
        self.branched = true;
    }

    /// Push the exception frame and vector to a handler (DDI 0403 B1.5.6).
    ///
    /// To an access observer the frame is something that happens whatever
    /// it answers: its words are offered as unrefusable, and the delivery
    /// spends an armed pass (`watch`, "Stopping before").
    fn exception_entry(&mut self, exc: Exception, return_address: u32) {
        if self.access.is_some() {
            self.access_unrefusable(true);
        }
        self.exception_entry_made(exc, return_address);
        if self.access.is_some() {
            self.access_delivered();
        }
    }

    /// [`Exec::exception_entry`] itself.
    fn exception_entry_made(&mut self, exc: Exception, return_address: u32) {
        #[cfg(feature = "cpu-arm-v7m-observe")]
        {
            self.instruction_data = false;
        }
        // Handler mode is privileged whatever Thread mode was: what an
        // enabled MPU lets the PE fetch may be about to change.
        self.fetch_range = NO_RANGE;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz {
            let secure = self.state.sys.targets_secure(exc, !self.state.ns);
            return self.tz_entry(exc, secure, return_address);
        }
        // Taking an exception ends a `WFI` or `WFE` whether or not the
        // instruction stream ever gets back to it.
        self.state.asleep = false;
        self.it_settled = true;
        // `ExceptionTaken` sets the event register (DDI 0403D B1.5.6,
        // DDI 0419E B1.5.6): the exception is itself a `WFE` wake-up event.
        self.state.event = true;
        // And it ends any load streak: a loop waiting on a handler that is
        // legitimately slow is not stuck (`core::spin`).
        self.spin.interrupt();
        // An `SVC` is the loop's own doing: the same call every iteration,
        // stacked to the same place, its handler recorded like the rest
        // (its stores, its loads, its return). Anything else — an
        // interrupt, a fault — came from outside, or will not repeat.
        if ::core::mem::take(&mut self.svc_entry) {
            self.idle.call();
        } else {
            self.idle.taint();
        }
        // The priority being preempted, which decides what a fault on the
        // stacking writes becomes on ARMv6-M (below).
        let preempted = self.state.execution_priority();
        // Whether this context's floating-point registers travel with the
        // frame. `CONTROL.FPCA` says the context has used the FPU; `CPACR`
        // has to still allow it, because firmware that turns the coprocessor
        // off mid-flight must not make the core push registers it can no
        // longer reach (DDI 0403E B1.5.7).
        let fp_frame = self.fp_frame_wanted();
        // The extended frame forces eight-byte alignment whatever
        // `CCR.STKALIGN` says.
        let frame_align = self.state.sys.ccr & ccr::STKALIGN != 0 || fp_frame;
        let framesize = if fp_frame {
            exc_return::EXTENDED_FRAME
        } else {
            exc_return::BASIC_FRAME
        };
        let mut sp = self.state.r[13];
        let aligned = frame_align && sp & 4 != 0;
        if aligned {
            sp = sp.wrapping_sub(4);
        }
        sp = sp.wrapping_sub(framesize);
        // The `SPSEL`-selected stack is the one that gets the frame; the
        // handler then runs on the main stack.
        self.state.r[13] = sp;
        // Armv8-M: a frame that crosses the stack limit is written only down
        // to the limit, and the stack pointer stops there (`super::v8m`).
        #[cfg(feature = "cpu-arm-v8m")]
        let overflowed = {
            let psp = self.state.sp_is_psp;
            let over = self.sp_violates(psp, sp);
            self.stack_floor = 0;
            if over {
                let limit = if psp {
                    self.state.psplim
                } else {
                    self.state.msplim
                };
                self.stack_floor = limit;
                self.state.r[13] = limit;
            }
            over
        };

        let privileged = self.state.privileged();
        // The stacked xPSR keeps ITSTATE (the ICI/IT bits): an interrupt
        // taken inside an IT block must resume it with the remaining slots
        // still conditional (DDI 0403 B1.5.6, B1.5.8 — exception return
        // restores EPSR.IT from the frame). Only the exception number is
        // replaced, and bit 9 records the alignment padding.
        let xpsr_stacked =
            (self.state.xpsr & !(xpsr::EXCEPTION | (1 << 9))) | if aligned { 1 << 9 } else { 0 };
        let frame = [
            self.state.r[0],
            self.state.r[1],
            self.state.r[2],
            self.state.r[3],
            self.state.r[12],
            self.state.r[14],
            return_address,
            xpsr_stacked | (self.state.xpsr & xpsr::EXCEPTION),
        ];
        // Every word is attempted; the first fault is the one reported.
        let mut stacked: Ex = Ok(());
        for (k, value) in frame.iter().enumerate() {
            let at = sp.wrapping_add((k as u32) * 4);
            stacked = stacked.and(self.stack_write(at, *value, privileged));
        }
        // The floating-point half of the frame: either written now, or
        // reserved with `FPCAR` pointing at it and `LSPACT` set so the first
        // floating-point instruction in the handler writes it instead. This
        // has to happen while the interrupted context's mode and privilege
        // are still current, because `FPCCR.USER`/`THREAD` record them.
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if fp_frame {
            stacked = stacked.and(self.stack_fp_frame(sp, privileged, preempted));
        }

        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.stack_floor = 0;
            if overflowed {
                self.pend_stkof();
            }
        }
        let stack_failed = stacked.is_err();
        if stack_failed && self.cfg.is_v6m() {
            // ARMv6-M's derived HardFault is pended below, once the entry
            // is complete.
            self.state.sys.cfsr |= fsr::BF_STKERR;
            self.state.sys.hfsr |= fsr::HF_FORCED;
        }

        let from_psp = !self.state.in_handler() && self.state.control & control::SPSEL != 0;
        let lr = if self.cfg.is_v8m() {
            #[cfg(feature = "cpu-arm-v8m")]
            {
                super::v8m::encode_exc_return(
                    self.state.in_handler(),
                    from_psp,
                    fp_frame,
                    self.cfg.ext.security == super::Security::SecureOnly,
                )
            }
            #[cfg(not(feature = "cpu-arm-v8m"))]
            {
                0
            }
        } else {
            let mut lr = if self.state.in_handler() {
                exc_return::HANDLER_MSP
            } else if from_psp {
                exc_return::THREAD_PSP
            } else {
                exc_return::THREAD_MSP
            };
            if fp_frame {
                lr &= !exc_return::FP_FRAME;
            }
            lr
        };
        self.state.r[14] = lr;

        // A fault on the stacking writes is a *derived* exception
        // (DDI 0403E B1.5.6, B1.5.13 `DerivedLateArrival`): `MSTKERR` or
        // `STKERR`, escalated against the priority of the context being
        // preempted, and then arbitrated against the exception being taken.
        // The more urgent of the two is taken on the frame — such as it is —
        // and the other is left pending. Either way the handler runs on the
        // main stack, which is what makes a bad process stack recoverable.
        // ARMv6-M has its own rule (below).
        let exc = match stacked {
            Err(trap) if !self.cfg.is_v6m() => {
                match self.derived_on_entry(exc, as_stack_fault(trap, true), preempted) {
                    Some(winner) => winner,
                    None => {
                        self.lockup();
                        self.cycle(12);
                        return;
                    }
                }
            }
            _ => exc,
        };
        // Every entry that pushes a frame comes through here — priority
        // arbitration in `step` (and so every interrupt, and a late arrival,
        // which that arbitration already resolved to the winner), a fault
        // after `take_trap` has escalated it, `SVC`, `BKPT`, and the NMI
        // that ends a lockup — always with the exception the guest is about
        // to run, which after a stacking fault is the winner above. A lockup
        // returns before reaching here and is not counted; a vector read
        // that fails *after* the frame is pushed and `IPSR` written still
        // is, because the entry happened (`ExceptionTaken`, DDI 0403E.b
        // B1.5.6) and only the handler fetch did not.
        self.count_exception(exc);

        // Handler mode, on the main stack, with `ITSTATE` cleared. The main
        // stack is *architecturally* current, not just in use:
        // `ExceptionTaken` clears `CONTROL.SPSEL` (DDI 0403D B1.5.6,
        // DDI 0419E B1.5.6), so a handler reads it as zero, and the
        // `EXC_RETURN` in `LR` is what puts it back.
        self.state.control &= !control::SPSEL;
        self.state.xpsr = (self.state.xpsr & !(xpsr::EXCEPTION | xpsr::IT_MASK))
            | u32::from(exc.0) & xpsr::EXCEPTION;
        self.state.sync_stack();
        self.state.sys.set_active(exc, true);
        self.state.sys.set_pending(exc, false);
        self.state.exclusive = None;
        self.enter_fp_context();

        let vector = self.state.sys.vtor.wrapping_add(exc.vector_offset());
        match self.read_vector(vector) {
            Some(entry) => {
                self.state.r[15] = entry & !1;
                self.set_flag(xpsr::T, entry & 1 != 0);
            }
            None => {
                // A vector fetch that faults is `HFSR.VECTTBL`, and it is
                // taken as a HardFault whatever the original exception was.
                self.state.sys.hfsr |= fsr::HF_VECTTBL;
                self.state.locked_up = true;
                self.state.r[15] = self.lockup_address();
            }
        }
        // ARMv6-M has no fault status register to leave `STKERR` in, so a
        // lost frame has to be visible as what B1.5.11 makes it: a derived
        // HardFault, pending — and so taken as soon as it can preempt —
        // when the preempted code ran below HardFault priority, and a
        // lockup when it ran at HardFault priority or above.
        if stack_failed && self.cfg.is_v6m() {
            if preempted <= -1 {
                self.state.locked_up = true;
                self.state.r[15] = self.lockup_address();
            } else {
                self.state.sys.set_pending(Exception::HARD_FAULT, true);
            }
        }
        self.branched = true;
        self.cycle(12);
    }

    /// `DerivedLateArrival` (DDI 0403E B1.5.13): `trap` was raised while
    /// stacking the frame for `exc`, over a context running at `preempted`.
    /// Returns the exception to take on that frame, having pended the
    /// other, or `None` if the derived fault is a lockup.
    ///
    /// The comparison is group priority, then exception number, as for any
    /// two pending exceptions [I]: the derived fault takes the frame only if
    /// it would have won had both been pending together. The pseudocode
    /// compares group priority alone, so at equal group priority it takes
    /// the original exception where this takes the lower-numbered one; both
    /// are within the architecture, which leaves "exactly what conditions,
    /// if any, lead to late arrival preemption" IMPLEMENTATION DEFINED
    /// (DDI 0403E.d B1.5.11). An escalated HardFault is likewise compared
    /// rather than always taken: an original NMI keeps the frame and the
    /// HardFault waits, which is the "derived exception becomes pending"
    /// option the same section allows.
    fn derived_on_entry(
        &mut self,
        exc: Exception,
        trap: Trap,
        preempted: i32,
    ) -> Option<Exception> {
        let derived = self.escalate(trap, preempted)?;
        let sys = &mut self.state.sys;
        let (take, wait) = if (sys.priority_of(derived), derived.0) < (sys.priority_of(exc), exc.0)
        {
            (derived, exc)
        } else {
            (exc, derived)
        };
        if take != wait {
            sys.set_pending(wait, true);
        }
        Some(take)
    }

    /// Return from an exception (DDI 0403 B1.5.8), and with
    /// `SCR.SLEEPONEXIT` set, from the last handler straight back to sleep.
    ///
    /// The frame it pops belongs to the instruction that returns, so an
    /// access observer can refuse a word of it — and the return has by
    /// then deactivated the exception, dropped the masks and changed
    /// stacks, and answers a word it cannot read by taking a fault on the
    /// frame. None of that can be run again, so with a refusal possible
    /// the whole state is kept across the return and put back on one
    /// ([`Exec::exception_return_offered`]).
    ///
    /// `written` is for an instruction that wrote a base register back
    /// before it turned out to be a return: the register and what it held
    /// (`watch`, "What stands").
    #[inline(always)]
    fn exception_return_from(&mut self, magic: u32, written: Option<(u8, u32)>) -> Ex {
        if self.access.is_some() {
            if let Some((rn, base)) = written {
                self.access_written(rn, base);
            }
            return self.exception_return_offered(magic);
        }
        self.exception_return_made(magic)
    }

    /// [`Exec::exception_return_from`] itself.
    fn exception_return_made(&mut self, magic: u32) -> Ex {
        #[cfg(feature = "cpu-arm-v7m-observe")]
        {
            self.instruction_data = false;
        }
        // And back, to whatever privilege the mode returned to has.
        self.fetch_range = NO_RANGE;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz {
            self.tz_exception_return(magic)?;
            self.sleep_on_exit();
            return Ok(());
        }
        self.return_from_exception(magic)?;
        self.sleep_on_exit();
        Ok(())
    }

    /// `SCR.SLEEPONEXIT`: a return that has just left the last active handler
    /// for Thread mode goes to sleep as `WFI` would, rather than running
    /// Thread code an interrupt-driven program has nothing for (DDI 0403E
    /// B3.2.7). A tail-chain, a failed return and a lockup all
    /// leave the core somewhere else and so are not it. An exception still
    /// pending that can be taken is, by the next step, before the sleep is
    /// looked at.
    fn sleep_on_exit(&mut self) {
        if self.state.sys.scr & scr::SLEEPONEXIT != 0
            && !self.state.locked_up
            && self.state.current_exception() == Exception::THREAD
            && !self.state.sys.any_active()
        {
            self.idle.taint();
            self.state.asleep = true;
            self.state.wfe = false;
            self.park();
        }
    }

    /// [`Exec::exception_return_from`], without the sleep: the return itself.
    fn return_from_exception(&mut self, magic: u32) -> Ex {
        let returning = self.state.current_exception();
        // ARMv7-M's integrity checks fail *in place*: `ExceptionReturn()`
        // (DDI 0403E.b B1.5.8) answers each of them with
        //
        //   DeActivate(ReturningExceptionNumber);
        //   UFSR.INVPC = '1';
        //   LR = '1111':EXC_RETURN;
        //   ExceptionTaken(UsageFault);
        //
        // and no `PushStack()` — "Any failed check causes an INVPC
        // UsageFault, with the EXC_RETURN value in the LR". ARMv6-M has no
        // UsageFault and leaves these UNPREDICTABLE, and Armv8-M's sequence
        // is its own; both keep the ordinary fault entry.
        let in_place = !self.cfg.is_v6m() && !self.cfg.is_v8m();
        if !self.state.sys.is_active(returning) {
            if in_place {
                self.fail_exception_return(returning, magic);
                return Ok(());
            }
            return Err(Trap::INVPC);
        }
        // Six legal values: the three integer ones, and the three with bit 4
        // clear that name the extended frame. A part with no FPU never
        // produces one of the latter, so it rejects them here — which is what
        // makes a stray `EXC_RETURN` a fault rather than a wild unstack.
        let (to_handler, use_psp, fp_frame) = match self.decode_exc_return(magic) {
            Ok(decoded) => decoded,
            Err(_) if in_place => {
                self.fail_exception_return(returning, magic);
                return Ok(());
            }
            Err(trap) => return Err(trap),
        };
        if fp_frame && !self.fp_present() {
            return Err(Trap::INVPC);
        }
        // Unstacking the floating-point registers is itself a use of the
        // coprocessor: if firmware disabled `CPACR` inside the handler, the
        // return takes a `NOCP` UsageFault rather than writing registers it
        // may no longer reach (DDI 0403E B1.5.8).
        if fp_frame && !self.state.sys.fp_enabled(self.state.privileged()) {
            return Err(Trap::NOCP);
        }
        let nested = self.state.sys.active_count() > 1;
        let nested_thread = !to_handler && nested;
        if nested_thread && self.cfg.is_v6m() {
            // DDI 0419E B1.5.8 leaves this return UNPREDICTABLE. Follow
            // the SC000: PendSV can return straight to Thread mode from
            // inside SVCall. Drop all active handlers before checking for
            // a tail-chain, so the abandoned SVCall cannot block a new SVC.
            self.state.sys.active.fill(0);
        } else if (nested_thread && self.state.sys.ccr & ccr::NONBASETHRDENA == 0)
            || (to_handler && !nested)
        {
            if in_place {
                self.fail_exception_return(returning, magic);
                return Ok(());
            }
            return Err(Trap::INVPC);
        } else {
            self.state.sys.set_active(returning, false);
        }

        self.it_settled = true;
        // Exception return, like entry, sets the event register, so a `WFE`
        // that follows an interrupt it was waiting on does not sleep
        // through it (DDI 0403D B1.5.8, DDI 0419E B1.5.8).
        self.state.event = true;
        // An external input still asserted as its handler returns pends again
        // now — in time to be tail-chained, which is what the hardware does.
        if let Some(n) = (returning.0 as usize).checked_sub(16)
            && self.leveled
            && self
                .levels
                .get(n / 32)
                .is_some_and(|w| w & (1 << (n % 32)) != 0)
        {
            self.state.sys.set_pending(returning, true);
        }
        // `FAULTMASK` is released by any return except one from NMI.
        if returning != Exception::NMI {
            self.state.faultmask = false;
        }

        // Tail-chaining: if something is already waiting that the processor
        // can now take, go straight to it rather than unstacking a frame the
        // next entry would only push again. The new handler gets the same
        // `EXC_RETURN` in `LR`, because it still describes the same
        // interrupted context — and it has to be written back: the handler
        // that just returned consumed it (`BX LR`, `POP {PC}`), and `LR`
        // now holds whatever that handler last left there.
        if let Some((next, prio)) = self.state.sys.highest_pending()
            && prio < self.state.execution_priority()
        {
            self.state.sys.set_active(next, true);
            self.exception_taken_on_frame(next, magic);
            return Ok(());
        }

        // Switch to the stack the frame is on before popping it.
        if to_handler {
            self.state.control &= !control::SPSEL;
        } else {
            self.state.xpsr &= !xpsr::EXCEPTION;
            if use_psp {
                self.state.control |= control::SPSEL;
            } else {
                self.state.control &= !control::SPSEL;
            }
        }
        self.state.sync_stack();

        let privileged = self.state.privileged();
        let sp = self.state.r[13];
        let mut frame = [0u32; 8];
        let mut popped: Ex = Ok(());
        for (k, slot) in frame.iter_mut().enumerate() {
            let at = sp.wrapping_add((k as u32) * 4);
            match self.read_mem(at, 4, privileged) {
                Ok(v) => *slot = v,
                Err(trap) => popped = popped.and(Err(trap)),
            }
        }
        // A fault on the unstacking reads is a derived exception too
        // (DDI 0403E B1.5.8, B1.5.13): `MUNSTKERR` or `UNSTKERR`, escalated
        // against the priority the return has left, and *tail-chained* — no
        // register is restored, nothing new is stacked, the stack pointer
        // stays at the frame, and the fault handler starts on the main
        // stack with the `EXC_RETURN` that failed in `LR`, so a return that
        // succeeds later resumes the same context. ARMv6-M's rule is below.
        if let Err(trap) = popped
            && !self.cfg.is_v6m()
        {
            self.fault_on_frame(as_stack_fault(trap, false), magic);
            return Ok(());
        }
        let unstack_failed = popped.is_err();
        // `ExceptionReturn()` (DDI 0403E.b B1.5.8), after `PopStack()`:
        //
        //   if CurrentMode==Mode_Handler && IPSR<8:0> == '000000000' then
        //       UFSR.INVPC = '1';
        //       PushStack(UsageFault);       // to negate PopStack()
        //       LR = '1111':EXC_RETURN;
        //       ExceptionTaken(UsageFault);  // return IPSR is inconsistent
        //
        // and the same for `Mode_Thread` with a non-zero `IPSR`. The mode is
        // derived from `IPSR` here, so taking a forged one on a return to
        // Thread would hand code that writes its own process-stack frame
        // Handler mode, and with it privilege. Checked before anything is
        // popped, which is the pop-and-push-back the pseudocode describes:
        // the frame stays where it was and the UsageFault handler inherits
        // the `EXC_RETURN` that names it. ARMv6-M has no UsageFault and its
        // `PopStack()` forces the field instead (below); Armv8-M is left to
        // `super::v8m`.
        if !unstack_failed && in_place {
            let stacked_ipsr = frame[7] & xpsr::EXCEPTION;
            if to_handler == (stacked_ipsr == 0) {
                self.invpc_on_frame(magic);
                return Ok(());
            }
        }
        // The floating-point half, if the frame has one. A frame that was
        // only ever *reserved* — `LSPACT` still set, so no handler touched
        // the FPU — needs no restore at all: `S0`–`S15` still hold what the
        // interrupted code left there, which is the whole point of the lazy
        // scheme. Clearing `LSPACT` is all the unstack it gets.
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if fp_frame && let Err(trap) = self.unstack_fp_frame(sp, privileged) {
            // No ARMv6-M part has a floating-point unit, so this is always
            // the derived, tail-chained fault above.
            self.fault_on_frame(as_stack_fault(trap, false), magic);
            return Ok(());
        }
        if unstack_failed {
            self.state.sys.cfsr |= fsr::BF_UNSTKERR;
            self.state.sys.hfsr |= fsr::HF_FORCED;
        }
        self.state.r[0] = frame[0];
        self.state.r[1] = frame[1];
        self.state.r[2] = frame[2];
        self.state.r[3] = frame[3];
        self.state.r[12] = frame[4];
        self.state.r[14] = frame[5];

        let stacked_xpsr = frame[7];
        let framesize = if fp_frame {
            exc_return::EXTENDED_FRAME
        } else {
            exc_return::BASIC_FRAME
        };
        let mut sp = sp.wrapping_add(framesize);
        if (self.state.sys.ccr & ccr::STKALIGN != 0 || fp_frame) && stacked_xpsr & (1 << 9) != 0 {
            sp = sp.wrapping_add(4);
        }
        self.state.r[13] = sp;
        self.leave_fp_context(fp_frame);

        // Restore the flags, `GE`, `ITSTATE`, `T` and the exception number in
        // one go; the reserved bits are dropped. ARMv6-M's `PopStack` takes
        // only `APSR[31:28]`, `IPSR` and `EPSR.T` — it has no `Q`, `GE` or
        // `ITSTATE` for a forged frame to smuggle in (DDI 0419E B1.5.8).
        //
        // Its `IPSR` is six bits, and a return to Thread mode must not take
        // one from the frame at all: `PopStack` forces it to zero when
        // `CONTROL.nPRIV` is set, and any other non-zero value in Thread
        // mode is UNPREDICTABLE (DDI 0419E B1.5.8). Mode is derived from
        // `IPSR` here, so honouring a forged one would hand unprivileged
        // code — which writes its own process-stack frame — Handler mode
        // and with it privilege. Zero is the value the pseudocode gives.
        let restorable = if self.cfg.is_v6m() {
            let ipsr = if to_handler { 0x3f } else { 0 };
            xpsr::N | xpsr::Z | xpsr::C | xpsr::V | xpsr::T | ipsr
        } else {
            xpsr::WRITABLE | xpsr::EXCEPTION
        };
        self.state.xpsr = stacked_xpsr & restorable;
        self.state.sync_stack();
        self.state.r[15] = frame[6] & !1;
        self.state.exclusive = None;
        // An ARMv6-M unstacking fault is a derived HardFault (B1.5.12), and
        // with the restored state untrustworthy B1.5.8 pins it down: from
        // the main stack, a lockup at HardFault priority; from the process
        // stack, a pending HardFault.
        if unstack_failed && self.cfg.is_v6m() {
            if use_psp {
                self.state.sys.set_pending(Exception::HARD_FAULT, true);
            } else {
                self.state.locked_up = true;
                self.state.r[15] = self.lockup_address();
            }
        }
        self.branched = true;
        self.cycle(10);
        Ok(())
    }

    /// An ARMv7-M exception return that failed an integrity check before
    /// anything was popped: `DeActivate()`, then the UsageFault on the frame
    /// that is already there (DDI 0403E.b B1.5.8, `ExceptionReturn()`).
    fn fail_exception_return(&mut self, returning: Exception, magic: u32) {
        // `DeActivate()`: "ExceptionActive[ReturningExceptionNumber] = '0';
        // if IPSR<8:0> != '000000010' then FAULTMASK<0> = '0';".
        self.state.sys.set_active(returning, false);
        if returning != Exception::NMI {
            self.state.faultmask = false;
        }
        self.it_settled = true;
        self.invpc_on_frame(magic);
    }

    /// `UFSR.INVPC = '1'; LR = '1111':EXC_RETURN; ExceptionTaken(UsageFault)`
    /// — the tail every failed ARMv7-M integrity check shares.
    fn invpc_on_frame(&mut self, magic: u32) {
        self.fault_on_frame(Trap::INVPC, magic);
    }

    /// Take a fault raised by an exception return on the frame that is
    /// already on the stack, with `magic` in `LR`. The fault escalates to
    /// HardFault where it is disabled or cannot preempt, and a HardFault
    /// that cannot be taken either is a lockup, as for any other fault.
    fn fault_on_frame(&mut self, trap: Trap, magic: u32) {
        let prio = self.state.execution_priority();
        match self.escalate(trap, prio) {
            Some(target) => {
                self.state.sys.set_active(target, true);
                self.exception_taken_on_frame(target, magic);
            }
            None => self.lockup(),
        }
    }

    /// Enter `exc`'s handler on a frame that is already on the stack, with
    /// `magic` as the `EXC_RETURN` that names it: `ExceptionTaken()` without
    /// the `PushStack()` (DDI 0403E.b B1.5.6). Tail-chaining is the usual
    /// caller — the frame the returning handler would have popped is the one
    /// the next handler would have pushed — and a return that fails its
    /// consistency check after `PopStack()` is the other.
    ///
    /// The caller has marked `exc` active.
    fn exception_taken_on_frame(&mut self, exc: Exception, magic: u32) {
        // The other half of the `exc` count (see `exception_entry`): a
        // tail-chained exception is taken — it gets `IPSR`, its vector and
        // its handler run — it only skips the stacking.
        self.count_exception(exc);
        // A tail-chained exception was pending from outside the loop.
        self.idle.taint();
        self.state.sys.set_pending(exc, false);
        // The handler that just returned consumed its `EXC_RETURN` (`BX LR`,
        // `POP {PC}`), and `LR` now holds whatever it last left there.
        self.state.r[14] = magic;
        self.state.control &= !control::SPSEL;
        self.state.xpsr = (self.state.xpsr & !(xpsr::EXCEPTION | xpsr::IT_MASK))
            | u32::from(exc.0) & xpsr::EXCEPTION;
        self.state.sync_stack();
        self.state.exclusive = None;
        // No unstack and no restack, but still an `ExceptionTaken`: the new
        // handler starts with no floating-point context of its own and with
        // `FPSCR` back at `FPDSCR`, exactly as if it had been entered the
        // long way.
        self.enter_fp_context();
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
        self.cycle(6);
    }

    // -----------------------------------------------------------------
    // The instruction loop
    // -----------------------------------------------------------------

    /// Fetch, decode, and execute one instruction. A true result permits
    /// reusing the prologue's arbitration. On any trap we have changed
    /// contexts, and even an intercepted trap ends the stretch.
    #[inline(always)]
    fn execute_one(&mut self) -> bool {
        let pc = self.state.r[15];
        self.insn_addr = pc;
        self.branched = false;
        self.it_settled = false;
        self.cycle(1);

        if !self.flag(xpsr::T) {
            // `EPSR.T` clear means the core was asked to enter ARM state,
            // which this architecture does not have. From Non-secure state
            // into Secure memory it is an invalid entry point first
            // (DDI 0553, `FetchInstr`).
            #[cfg(feature = "cpu-arm-v8m")]
            if self.state.ns && !self.state.sys.attribution(pc, true, false).ns {
                self.take_trap(tz::secure_fault(tz::sfsr::INVEP, None), pc);
                return false;
            }
            self.take_trap(Trap::INVSTATE, pc);
            return false;
        }

        let (first, second) = match self.fetch_insn(pc) {
            Ok(halves) => halves,
            Err(trap) => {
                self.take_trap(trap, pc);
                return false;
            }
        };
        let wide = is_32bit(first);
        let width = if wide { 4 } else { 2 };
        let second = if wide { second } else { 0 };
        // The PC reads as the instruction's address plus four in both widths.
        self.state.r[15] = pc.wrapping_add(4);

        // Gated by the configured architecture: on ARMv6-M everything
        // outside its subset is UNDEFINED before execution ever sees it.
        let mut insn = self.caches.decoded.decode(self.cfg.arch, first, second);
        // Zero outside an `IT` block, and then there is nothing to gather.
        let it = if self.state.xpsr & xpsr::IT_MASK == 0 {
            0
        } else {
            self.state.itstate()
        };
        // The sixteen-bit data-processing encodings have no `S` bit: they set
        // the flags outside an `IT` block and leave them alone inside one
        // (DDI 0403 A7.7.76's "MOVS outside IT block; MOV<c> inside IT
        // block", and the same note on every one of its neighbours). This is
        // not decoration — the condition of every later slot in the block is
        // evaluated against the *current* flags, so an `IT` block whose first
        // instruction clobbered them would take the wrong branch of itself.
        if !wide && it != 0 {
            insn = suppress_flags(insn);
        }
        let passed = if it == 0 {
            // Outside an `IT` block, which is nearly every instruction, the
            // governing condition is `AL` and passes whatever the flags
            // are: the arms below with that folded in, so the flags are
            // only looked at by the one instruction that carries a
            // condition of its own.
            match insn {
                Insn::Branch { cond: Some(c), .. } => c.passes(self.state.xpsr),
                _ => true,
            }
        } else {
            match insn {
                // DDI 0403E.b A7.7.17: "BKPT is an unconditional instruction
                // and executes as such both inside and outside an IT
                // instruction block."
                Insn::Bkpt { .. } => true,
                // And so is `SG` (DDI 0553, `SG`: "an unconditional
                // instruction and executes as such both inside and outside
                // an IT instruction block").
                #[cfg(feature = "cpu-arm-v8m")]
                Insn::Sg => true,
                // A conditional branch carries its own condition; inside an
                // `IT` block the architecture calls the combination
                // UNPREDICTABLE, and requiring both is the reading that
                // never executes something neither condition wanted.
                Insn::Branch { cond: Some(c), .. } => {
                    self.state.current_cond().passes(self.state.xpsr) && c.passes(self.state.xpsr)
                }
                _ => self.state.current_cond().passes(self.state.xpsr),
            }
        };

        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.stkof = false;
        }
        #[cfg(feature = "cpu-arm-v7m-observe")]
        if let Some(observer) = self.observer.filter(|o| o.active()) {
            observer.observe(Event::Instruction {
                exception: self.state.current_exception(),
                pc,
                first,
                second: wide.then_some(second),
                conditional_branch: matches!(
                    insn,
                    Insn::Branch { cond: Some(_), .. } | Insn::Cbz { .. }
                ),
            });
        }
        let outcome = if passed {
            #[cfg(feature = "cpu-arm-v7m-observe")]
            {
                self.instruction_data = true;
            }
            let result = self.execute(insn, first);
            #[cfg(feature = "cpu-arm-v7m-observe")]
            {
                self.instruction_data = false;
            }
            result
        } else {
            Ok(true)
        };
        // An `SP` write the limit refused, turned into the synchronous fault
        // the instruction owes (`super::v8m`).
        #[cfg(feature = "cpu-arm-v8m")]
        let outcome = match outcome {
            Ok(_) if self.stkof => Err(Trap::STKOF),
            other => other,
        };

        match outcome {
            Ok(steady) => {
                // `IT` sets ITSTATE; everything else advances it, executed or
                // skipped — "when an instruction in an IT block completes its
                // execution normally, ITSTATE is advanced" (DDI 0403E.b
                // A7.3.3). Two things are not that. An instruction that
                // faulted did not complete, and its frame returns to it, so
                // the frame must hold the state it started with (B1.5.6,
                // `ReturnAddress()`: "xPSR.IT bits saved to the stack are
                // consistent with ReturnAddress()"). And one that entered or
                // returned from an exception left a different `EPSR` behind:
                // a handler's cleared one, or the interrupted context's own,
                // which a conditional `BX LR` in the handler has no business
                // advancing.
                if !matches!(insn, Insn::It { .. }) && it != 0 && !self.it_settled {
                    self.state.it_advance();
                }
                if passed && self.cfg.is_v6m() {
                    self.cycle(v6m_extra_cycles(insn, self.cfg.mul_cycles));
                }
                if !self.branched {
                    self.state.r[15] = pc.wrapping_add(width);
                }
                steady
            }
            Err(trap) => {
                // A synchronous fault stacks the *faulting* instruction's
                // address, so the handler sees what went wrong; `SVC`
                // stacks the next one, and it and `BKPT` do not come
                // through here (DDI 0403 B1.5.6).
                self.state.r[15] = pc;
                self.take_trap(trap, pc);
                false
            }
        }
    }

    /// Dispatch the common integer, memory and branch families in the
    /// instruction loop. None require DSP. Keep the much larger match and
    /// its feature checks out of that loop.
    ///
    /// Only successful operations known to leave the exception state,
    /// masks, sleep and outputs alone can answer true. A new instruction
    /// defaults to asking for arbitration again.
    #[inline(always)]
    fn execute(&mut self, insn: Insn, first: u16) -> Ex<bool> {
        match insn {
            Insn::DataProc {
                op,
                s,
                rd,
                rn,
                operand,
            } => self.data_proc(op, s, rd, rn, operand).map(|()| true),
            Insn::Branch { offset, .. } => {
                let target = self.state.r[15].wrapping_add(offset as u32);
                self.branch_write_pc(target);
                if first == 0xe7fe
                    && let Some(watch) = self.branch_watch.as_mut()
                    && watch.waiting != Some(target)
                    && (watch.matches)(target)
                {
                    // Use the same budget guard as raise_exit. Only this
                    // stretch ends, so keep the allowance for run_steps.
                    // The whole of it, where a pass has cut the stretch
                    // short (`watch`, "The pass").
                    watch.resume = Some(self.room);
                    self.room = 0;
                    self.access_resume();
                    self.publish_position();
                }
                Ok(true)
            }
            // LDR/STR (immediate) T1. Both registers are low, the
            // offset is unsigned and there is no writeback. Keep the
            // normal alignment, access, fault and observer paths.
            Insn::LoadStore {
                rn,
                rt,
                load,
                offset: MemOffset::Imm(offset),
                ..
            } if first & 0xf000 == 0x6000 => {
                let addr = self.reg(rn).wrapping_add(offset);
                let privileged = self.state.privileged();
                self.check_alignment(addr, 4, false)?;
                if load {
                    let value = self.load_mem(addr, 4, privileged)?;
                    self.set_reg(rt, value);
                } else {
                    self.store_mem(addr, 4, self.reg(rt), privileged)?;
                }
                Ok(!in_ppb(addr))
            }
            Insn::LoadStore { .. } => self.load_store(insn),
            _ => self.execute_other(insn).map(|()| {
                matches!(
                    insn,
                    Insn::ShiftReg { .. }
                        | Insn::Adr { .. }
                        | Insn::MovImm16 { .. }
                        | Insn::Mul { .. }
                        | Insn::DualMul { .. }
                        | Insn::Simd { .. }
                        | Insn::HalfMul { .. }
                        | Insn::SatQ { .. }
                        | Insn::Sat { .. }
                        | Insn::Sel { .. }
                        | Insn::Usad { .. }
                        | Insn::Pkh { .. }
                        | Insn::Extend { .. }
                        | Insn::Misc { .. }
                        | Insn::Div { .. }
                        | Insn::MulLong { .. }
                        | Insn::Bitfield { .. }
                        | Insn::BranchLink { .. }
                        | Insn::Cbz { .. }
                        | Insn::It { .. }
                )
            }),
        }
    }

    /// The rest of the instruction set, including every DSP instruction.
    #[inline(never)]
    #[allow(clippy::too_many_lines)] // One arm per instruction shape.
    fn execute_other(&mut self, insn: Insn) -> Ex {
        // An instruction the configured part does not have must trap, not
        // execute: that is how a guest probes for the DSP extension, and
        // decoding it anyway would tell the guest a Cortex-M3 is a
        // Cortex-M4 (`ROADMAP.md` §6.1.1).
        if !self.cfg.ext.dsp && needs_dsp(insn) {
            return Err(Trap::UNDEFINED);
        }
        match insn {
            Insn::DataProc { .. } | Insn::Branch { .. } | Insn::LoadStore { .. } => unreachable!(),
            Insn::ShiftReg { ty, s, rd, rn, rm } => {
                let value = self.reg(rn);
                let amount = self.reg(rm) & 0xff;
                let (result, c) = shift_reg(ty, value, amount, self.flag(xpsr::C));
                self.set_reg(rd, result);
                if s {
                    self.set_nz(result);
                    self.set_flag(xpsr::C, c);
                }
                Ok(())
            }
            Insn::Adr { rd, imm, add } => {
                let base = self.state.r[15] & !3;
                self.set_reg(
                    rd,
                    if add {
                        base.wrapping_add(imm)
                    } else {
                        base.wrapping_sub(imm)
                    },
                );
                Ok(())
            }
            Insn::MovImm16 { top, rd, imm } => {
                let old = self.reg(rd);
                self.set_reg(
                    rd,
                    if top {
                        (old & 0xffff) | (u32::from(imm) << 16)
                    } else {
                        u32::from(imm)
                    },
                );
                Ok(())
            }
            Insn::BranchLink { offset } => {
                let target = self.state.r[15].wrapping_add(offset as u32);
                self.state.r[14] = self.insn_addr.wrapping_add(4) | 1;
                self.branch_write_pc(target);
                Ok(())
            }
            Insn::Bx { rm } => {
                let target = self.reg(rm);
                self.bx_write_pc(target)
            }
            Insn::Blx { rm } => {
                let target = self.reg(rm);
                // `BLX Rm` is only encoded sixteen bits wide, so the return
                // address is always the next halfword.
                self.state.r[14] = self.insn_addr.wrapping_add(2) | 1;
                self.bx_write_pc(target)
            }
            Insn::Cbz {
                nonzero,
                rn,
                offset,
            } => {
                if (self.reg(rn) != 0) == nonzero {
                    let target = self.state.r[15].wrapping_add(offset);
                    self.branch_write_pc(target);
                }
                Ok(())
            }
            Insn::TableBranch { rn, rm, half } => {
                let base = if rn == 15 {
                    self.state.r[15]
                } else {
                    self.reg(rn)
                };
                let index = self.reg(rm);
                let privileged = self.state.privileged();
                let offset = if half {
                    let at = base.wrapping_add(index.wrapping_mul(2));
                    self.check_alignment(at, 2, true)?;
                    self.read_mem(at, 2, privileged)?
                } else {
                    self.read_mem(base.wrapping_add(index), 1, privileged)?
                };
                let target = self.state.r[15].wrapping_add(offset.wrapping_mul(2));
                self.branch_write_pc(target);
                Ok(())
            }
            Insn::It { cond, mask } => {
                self.state.set_itstate((cond.0 << 4) | mask);
                Ok(())
            }
            Insn::LoadLiteral {
                size,
                signed,
                rt,
                imm,
                add,
            } => {
                let base = self.state.r[15] & !3;
                let addr = if add {
                    base.wrapping_add(imm)
                } else {
                    base.wrapping_sub(imm)
                };
                let privileged = self.state.privileged();
                self.check_alignment(addr, size.bytes(), false)?;
                let value = self.read_mem(addr, size.bytes(), privileged)?;
                let value = extend(value, size, signed);
                if rt == 15 {
                    self.bx_write_pc(value)
                } else {
                    self.set_reg(rt, value);
                    Ok(())
                }
            }
            Insn::LoadStoreDual {
                load,
                rt,
                rt2,
                rn,
                imm,
                index,
                add,
                wback,
            } => {
                let base = if rn == 15 {
                    self.state.r[15] & !3
                } else {
                    self.reg(rn)
                };
                let offset = if add {
                    base.wrapping_add(imm)
                } else {
                    base.wrapping_sub(imm)
                };
                let addr = if index { offset } else { base };
                // `LDRD` and `STRD` are always word-aligned, whatever
                // `UNALIGN_TRP` says (DDI 0403 A7.7.49).
                self.check_alignment(addr, 4, true)?;
                if wback {
                    self.check_sp_writeback(rn, offset)?;
                }
                let privileged = self.state.privileged();
                if load {
                    let a = self.read_mem(addr, 4, privileged)?;
                    let b = self.read_mem(addr.wrapping_add(4), 4, privileged)?;
                    self.set_reg(rt, a);
                    self.set_reg(rt2, b);
                } else {
                    let a = self.reg(rt);
                    let b = self.reg(rt2);
                    self.write_mem(addr, 4, a, privileged)?;
                    self.write_mem(addr.wrapping_add(4), 4, b, privileged)?;
                }
                if wback && rn != 15 {
                    self.set_reg(rn, offset);
                }
                Ok(())
            }
            Insn::LoadStoreExclusive {
                load,
                size,
                rd,
                rt,
                rn,
                imm,
            } => {
                let addr = self.reg(rn).wrapping_add(imm);
                self.check_alignment(addr, size.bytes(), true)?;
                let privileged = self.state.privileged();
                if load {
                    let value = self.read_mem(addr, size.bytes(), privileged)?;
                    self.state.exclusive = Some(addr);
                    self.set_reg(rt, value);
                } else {
                    // The local monitor: a store succeeds only if this core
                    // tagged exactly this address and nothing has cleared the
                    // tag since. There is no global monitor because there is
                    // no second master in this model.
                    let ok = self.state.exclusive == Some(addr);
                    if ok {
                        let value = self.reg(rt);
                        self.write_mem(addr, size.bytes(), value, privileged)?;
                    }
                    self.state.exclusive = None;
                    self.set_reg(rd, u32::from(!ok));
                }
                Ok(())
            }
            Insn::ClearExclusive => {
                self.state.exclusive = None;
                Ok(())
            }
            Insn::LoadStoreMultiple {
                load,
                rn,
                list,
                wback,
                before,
            } => self.block_transfer(load, rn, list, wback, before),
            Insn::Mul {
                rd,
                rn,
                rm,
                ra,
                sub,
                s,
            } => {
                let product = self.reg(rn).wrapping_mul(self.reg(rm));
                let result = match ra {
                    None => product,
                    Some(ra) if sub => self.reg(ra).wrapping_sub(product),
                    Some(ra) => self.reg(ra).wrapping_add(product),
                };
                self.set_reg(rd, result);
                if s {
                    // `MULS` sets `N` and `Z` and leaves `C` and `V` alone —
                    // unlike ARMv4, where `C` was destroyed
                    // (DDI 0403 A7.7.84).
                    self.set_nz(result);
                }
                Ok(())
            }
            Insn::MulLong {
                signed,
                accumulate,
                rdlo,
                rdhi,
                rn,
                rm,
                umaal,
            } => {
                let a = self.reg(rn);
                let b = self.reg(rm);
                let lo = self.reg(rdlo);
                let hi = self.reg(rdhi);
                let result = if umaal {
                    // `UMAAL` accumulates *both* destination registers as
                    // separate addends, which is what makes it useful for
                    // long multiplication (DDI 0403 A7.7.203).
                    u64::from(a) * u64::from(b) + u64::from(lo) + u64::from(hi)
                } else if signed {
                    let p = i64::from(a as i32) * i64::from(b as i32);
                    let acc = if accumulate {
                        ((u64::from(hi) << 32) | u64::from(lo)) as i64
                    } else {
                        0
                    };
                    p.wrapping_add(acc) as u64
                } else {
                    let p = u64::from(a) * u64::from(b);
                    let acc = if accumulate {
                        (u64::from(hi) << 32) | u64::from(lo)
                    } else {
                        0
                    };
                    p.wrapping_add(acc)
                };
                self.set_reg(rdlo, result as u32);
                self.set_reg(rdhi, (result >> 32) as u32);
                self.cycle(1);
                Ok(())
            }
            Insn::Div { signed, rd, rn, rm } => {
                let a = self.reg(rn);
                let b = self.reg(rm);
                self.cycle(2);
                if b == 0 {
                    if self.state.sys.ccr & ccr::DIV_0_TRP != 0 {
                        return Err(Trap {
                            write: false,
                            exc: Exception::USAGE_FAULT,
                            status: fsr::UF_DIVBYZERO,
                            far: None,
                            to: Target::Auto,
                        });
                    }
                    self.set_reg(rd, 0);
                    return Ok(());
                }
                let result = if signed {
                    // The one overflowing case wraps rather than trapping:
                    // `INT_MIN / -1` is defined to give `INT_MIN`
                    // (DDI 0403 A7.7.127).
                    (a as i32).wrapping_div(b as i32) as u32
                } else {
                    a / b
                };
                self.set_reg(rd, result);
                Ok(())
            }
            Insn::HalfMul {
                op,
                rd,
                rn,
                rm,
                ra,
                x,
                y,
            } => {
                self.half_multiply(op, rd, rn, rm, ra, x, y);
                Ok(())
            }
            Insn::DualMul {
                op,
                rd,
                rn,
                rm,
                ra,
                x,
            } => {
                self.dual_multiply(op, rd, rn, rm, ra, x);
                Ok(())
            }
            Insn::Sat {
                unsigned,
                halves,
                rd,
                rn,
                imm,
                shift,
            } => {
                self.saturate(unsigned, halves, rd, rn, imm, shift);
                Ok(())
            }
            Insn::SatQ { op, rd, rn, rm } => {
                self.saturating_arith(op, rd, rn, rm);
                Ok(())
            }
            Insn::Simd {
                mode,
                shape,
                rd,
                rn,
                rm,
            } => {
                let a = self.reg(rn);
                let b = self.reg(rm);
                let (result, ge) = super::dsp::simd(mode, shape, a, b);
                self.set_reg(rd, result);
                if let Some(ge) = ge {
                    self.state.xpsr = (self.state.xpsr & !xpsr::GE) | (u32::from(ge) << 16);
                }
                Ok(())
            }
            Insn::Sel { rd, rn, rm } => {
                let ge = ((self.state.xpsr & xpsr::GE) >> 16) as u8;
                let result = super::dsp::select(ge, self.reg(rn), self.reg(rm));
                self.set_reg(rd, result);
                Ok(())
            }
            Insn::Usad { rd, rn, rm, ra } => {
                let acc = if ra == 15 { 0 } else { self.reg(ra) };
                let sum = super::dsp::usad(self.reg(rn), self.reg(rm), acc);
                self.set_reg(rd, sum);
                Ok(())
            }
            Insn::Pkh {
                tb,
                rd,
                rn,
                rm,
                shift,
            } => {
                let a = self.reg(rn);
                let b = shift_imm(shift, self.reg(rm), self.flag(xpsr::C)).0;
                let result = if tb {
                    (a & 0xffff_0000) | (b & 0x0000_ffff)
                } else {
                    (a & 0x0000_ffff) | (b & 0xffff_0000)
                };
                self.set_reg(rd, result);
                Ok(())
            }
            Insn::Extend {
                op,
                rd,
                rn,
                rm,
                rotate,
            } => {
                let rotated = self.reg(rm).rotate_right(u32::from(rotate));
                let value = super::dsp::extend(op, rotated);
                let result = if rn == 15 {
                    value
                } else {
                    super::dsp::extend_accumulate(op, self.reg(rn), value)
                };
                self.set_reg(rd, result);
                Ok(())
            }
            Insn::Misc { op, rd, rm } => {
                let v = self.reg(rm);
                let result = match op {
                    MiscOp::Clz => v.leading_zeros(),
                    MiscOp::Rbit => v.reverse_bits(),
                    MiscOp::Rev => v.swap_bytes(),
                    MiscOp::Rev16 => (v >> 8 & 0x00ff_00ff) | (v << 8 & 0xff00_ff00),
                    MiscOp::Revsh => {
                        let half = ((v >> 8) & 0xff) | ((v & 0xff) << 8);
                        i32::from(half as u16 as i16) as u32
                    }
                };
                self.set_reg(rd, result);
                Ok(())
            }
            Insn::Bitfield {
                op,
                rd,
                rn,
                lsb,
                width,
            } => {
                self.bitfield(op, rd, rn, lsb, width);
                Ok(())
            }
            Insn::Mrs { rd, sysm } => {
                let value = self.read_special(sysm);
                self.set_reg(rd, value);
                Ok(())
            }
            Insn::Msr { rn, sysm, mask } => {
                let value = self.reg(rn);
                self.write_special(sysm, mask, value);
                Ok(())
            }
            Insn::Cps { enable, i, f } => {
                if self.state.privileged() {
                    if i {
                        self.state.primask = !enable;
                    }
                    // ARMv6-M has no `FAULTMASK`; its `CPS` reaches
                    // `PRIMASK` alone (DDI 0419E B4.2.1).
                    if f && !self.cfg.is_v6m() {
                        // `FAULTMASK` may only be *set* from a priority above
                        // −1; clearing is always allowed
                        // (DDI 0403 B1.4.3).
                        if enable {
                            self.state.faultmask = false;
                        } else if self.state.execution_priority() > -1 {
                            self.state.faultmask = true;
                        }
                    }
                }
                Ok(())
            }
            Insn::Barrier { op, .. } => {
                // One access at a time, in program order: there is nothing
                // for a barrier to order. `ISB` still has to be honoured in
                // the sense that any decoded-instruction cache would be
                // flushed — this core has none. The translated engine has
                // one, and is told (`engine::Sources`).
                #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
                if matches!(op, super::isa::BarrierOp::Isb) {
                    self.barrier = true;
                }
                let _ = op;
                Ok(())
            }
            Insn::Hint { op } => {
                match op {
                    HintOp::Wfi => {
                        self.idle.taint();
                        self.state.asleep = true;
                        self.state.wfe = false;
                        self.park();
                    }
                    HintOp::Wfe => {
                        self.idle.taint();
                        if self.state.event {
                            self.state.event = false;
                        } else {
                            self.state.asleep = true;
                            self.state.wfe = true;
                            self.park();
                        }
                    }
                    HintOp::Sev => {
                        self.state.event = true;
                        self.sev = true;
                    }
                    _ => {}
                }
                Ok(())
            }
            Insn::Bkpt { imm } => {
                self.state.last_bkpt = imm;
                if self.exits.contains(ExitReason::BREAKPOINT) {
                    // Out of the core, left on the `BKPT`, and with nothing
                    // of the HardFault below — not `DEBUGEVT`, not the
                    // frame — because the debugger it goes to is the host
                    // (`core::exec`). The `IT` block does not advance: the
                    // instruction has not completed, and resuming here
                    // executes it again.
                    let at = self.insn_addr;
                    self.state.r[15] = at;
                    self.branched = true;
                    self.it_settled = true;
                    self.raise_exit(
                        Exit::new(ExitReason::BREAKPOINT, u64::from(at), 2)
                            .with_detail(u64::from(imm)),
                    );
                    return Ok(());
                }
                // With no debug monitor and no halting debug, `BKPT` is a
                // HardFault with `DEBUGEVT` (DDI 0403 C1.4.1). That fault is
                // synchronous, so it stacks the address of the `BKPT`
                // itself, not of the instruction after it (DDI 0403 B1.5.6,
                // DDI 0419E B1.5.6: a HardFault returns to "the instruction
                // that caused the fault"; only `SVC` and asynchronous
                // exceptions return to the next one). It is what a
                // semihosting HardFault handler relies on when it reads the
                // halfword at the stacked PC to find `BKPT 0xAB`.
                //
                // At HardFault priority or above it cannot be taken, and the
                // core locks up (DDI 0553A.d B3.30.1 RVGMR/RQMMB, DDI 0419E
                // B1.5.15) — which is where pico-sdk's `isr_hardfault`, a
                // lone `BKPT`, leaves a program that returned from `main`.
                self.state.sys.hfsr |= fsr::HF_DEBUGEVT;
                let ret = self.insn_addr;
                #[cfg(feature = "cpu-arm-v8m")]
                if self.state.sys.tz {
                    let trap = Trap {
                        write: false,
                        exc: Exception::HARD_FAULT,
                        status: 0,
                        far: None,
                        to: Target::Auto,
                    };
                    self.tz_take_trap(trap, ret);
                    return Ok(());
                }
                if self.escalation_locks_up() {
                    return Ok(());
                }
                self.exception_entry(Exception::HARD_FAULT, ret);
                Ok(())
            }
            Insn::Svc { imm } => {
                self.state.last_svc = imm;
                if self.exits.contains(ExitReason::SYSCALL) {
                    // Out of the core instead of into `SVCall`. It has
                    // completed as an `SVC` does: the program counter is
                    // past it (DDI 0403E.b A7.7.175, `SVC` is the T1
                    // encoding only, sixteen bits) and `ITSTATE` advances as
                    // the end of the step advances it, which is the state
                    // the `SVCall` frame would have returned to. The comment
                    // field is the detail; the Linux EABI ignores it and
                    // passes the number in `r7`.
                    let at = self.insn_addr;
                    self.raise_exit(
                        Exit::new(ExitReason::SYSCALL, u64::from(at), 2)
                            .with_detail(u64::from(imm)),
                    );
                    return Ok(());
                }
                let ret = self.insn_addr.wrapping_add(2);
                // The frame returns to the next instruction, so it carries
                // the next instruction's `ITSTATE` (DDI 0403E.b B1.5.6,
                // `ReturnAddress()`: `SVCall` is `NextInstrAddr()`, and "xPSR.IT
                // bits saved to the stack are consistent with
                // ReturnAddress()"). An escalated one keeps both: "a fault
                // that is escalated to the priority of a HardFault retains the
                // ReturnAddress() value of the original fault".
                self.state.it_advance();
                #[cfg(feature = "cpu-arm-v8m")]
                if self.state.sys.tz {
                    // Taken to the state that executed it, or escalated by
                    // the rule every fault is (`tz_take_trap`).
                    self.svc_entry = true;
                    let trap = Trap {
                        write: false,
                        exc: Exception::SVCALL,
                        status: 0,
                        far: None,
                        to: Target::Auto,
                    };
                    self.tz_take_trap(trap, ret);
                    return Ok(());
                }
                let prio = self.state.execution_priority();
                if self.state.sys.priority_of(Exception::SVCALL) >= prio {
                    // An `SVC` that cannot preempt the current priority is a
                    // HardFault, not a pending SVCall (DDI 0403 B1.5.4).
                    self.state.sys.hfsr |= fsr::HF_FORCED;
                    if self.escalation_locks_up() {
                        return Ok(());
                    }
                    self.exception_entry(Exception::HARD_FAULT, ret);
                } else {
                    self.svc_entry = true;
                    self.exception_entry(Exception::SVCALL, ret);
                }
                Ok(())
            }
            // A coprocessor this core does not have is `NOCP`. Ten and
            // eleven are the floating-point unit: on a part that has one and
            // has it enabled, an encoding the decoder did not recognise is a
            // *defined-but-absent* instruction — an Advanced SIMD encoding no
            // M-profile part has, say — and that is UNDEFINED, not
            // `NOCP`.
            //
            // Zero to seven are the SoC's (`super::coproc`). `CPACR` is
            // checked first and its field for a number nothing is attached
            // to cannot be set, so an absent coprocessor is `NOCP` exactly
            // as it always was.
            Insn::Coproc { cp, raw } => {
                let privileged = self.state.privileged();
                #[cfg(feature = "cpu-arm-v8m")]
                if self.state.sys.tz {
                    return self.coproc_tz(cp, raw, privileged);
                }
                if cp < 8 {
                    if !self.state.sys.cp_enabled(cp, privileged) {
                        return Err(Trap::NOCP);
                    }
                    self.coprocessor(cp, raw, privileged)
                } else if (cp == 10 || cp == 11) && self.state.sys.fp_enabled(privileged) {
                    Err(Trap::UNDEFINED)
                } else {
                    Err(Trap::NOCP)
                }
            }
            #[cfg(feature = "cpu-arm-v7m-fp")]
            Insn::Fp(fp) => self.fp_instruction(fp),
            #[cfg(feature = "cpu-arm-v8m")]
            Insn::AcqRel { .. } | Insn::Tt { .. } | Insn::Sg | Insn::Bxns { .. } => {
                self.v8m_instruction(insn)
            }
            Insn::Udf { .. } | Insn::Undefined => Err(Trap::UNDEFINED),
        }
    }

    // -----------------------------------------------------------------
    // Coprocessors
    // -----------------------------------------------------------------

    /// Issue an instruction `CPACR` has let through to the coprocessor on
    /// `cp` (`super::coproc`, which has the rules).
    fn coprocessor(&mut self, cp: u8, raw: u32, privileged: bool) -> Ex {
        // Enabled in `CPACR` and nothing behind it: a core built in code
        // that declared the coprocessor and never attached it. No
        // coprocessor answered, which is what `NOCP` says.
        let Some(target) = self.coprocessors[usize::from(cp)].as_ref() else {
            return Err(Trap::NOCP);
        };
        // `LDC`/`STC` and the unallocated encodings: not on this interface.
        let Some(insn) = CpInsn::decode(raw) else {
            return Err(Trap::UNDEFINED);
        };
        let data = match insn.kind {
            CpKind::Mcr => u64::from(self.reg(insn.rt)),
            CpKind::Mcrr => u64::from(self.reg(insn.rt)) | (u64::from(self.reg(insn.rt2)) << 32),
            CpKind::Mrc | CpKind::Mrrc | CpKind::Cdp => 0,
        };
        let access = CpAccess {
            insn,
            data,
            pc: self.insn_addr,
            requester: self.attrs.requester,
            privileged,
            secure: self.pe_secure(),
        };
        // Whatever it does is outside what an idle loop may be made of.
        self.idle.taint();
        let result = target.execute(&access);
        // A coprocessor is a device, and what it drove may be another
        // core's input (`core::sched::TickCursor::hold_input`).
        self.settle();
        match result {
            CpResult::Done(value) => {
                match insn.kind {
                    // `Rt = 15` is `APSR_nzcv`: the top four bits go to the
                    // flags and no register is written.
                    CpKind::Mrc if insn.rt == 15 => {
                        let nzcv = xpsr::N | xpsr::Z | xpsr::C | xpsr::V;
                        self.state.xpsr = (self.state.xpsr & !nzcv) | (value as u32 & nzcv);
                    }
                    CpKind::Mrc => self.set_reg(insn.rt, value as u32),
                    CpKind::Mrrc => {
                        self.set_reg(insn.rt, value as u32);
                        self.set_reg(insn.rt2, (value >> 32) as u32);
                    }
                    CpKind::Mcr | CpKind::Mcrr | CpKind::Cdp => {}
                }
                Ok(())
            }
            CpResult::Undefined => Err(Trap::UNDEFINED),
            CpResult::Stall => {
                // Not completed: the PC stays on the instruction and
                // `ITSTATE` where it was, so the next step issues it again.
                self.state.r[15] = self.insn_addr;
                self.branched = true;
                self.it_settled = true;
                Ok(())
            }
        }
    }

    // -----------------------------------------------------------------
    // Data processing
    // -----------------------------------------------------------------

    #[inline(always)]
    fn data_proc(&mut self, op: DpOp, s: bool, rd: u8, rn: u8, operand: Operand) -> Ex {
        let carry_in = self.flag(xpsr::C);
        let (b, shifter_carry) = match operand {
            Operand::Imm { value, carry } => (value, carry.unwrap_or(carry_in)),
            Operand::Reg { rm, shift } => shift_imm(shift, self.reg(rm), carry_in),
        };
        // MOV and MVN ignore a. Reading a register has no side effects,
        // so leave that choice to `alu`'s existing dispatch on the opcode.
        let a = self.reg(rn);
        let (result, c, v) = alu(op, a, b, carry_in, shifter_carry, self.flag(xpsr::V));
        if !op.is_test() {
            if rd == 15 {
                // The only data-processing writes to the PC that ARMv7-M
                // defines are the sixteen-bit `ADD`/`MOV` high-register
                // forms, and both are `ALUWritePC`, which is a plain branch
                // that stays in Thumb state (DDI 0403 A2.3.1).
                self.branch_write_pc(result);
            } else {
                self.set_reg(rd, result);
            }
        }
        if s {
            // Write NZCV together. Four separate flag updates made
            // the common arithmetic instructions branch on their result.
            const NZCV: u32 = xpsr::N | xpsr::Z | xpsr::C | xpsr::V;
            self.state.xpsr = (self.state.xpsr & !NZCV)
                | (result & xpsr::N)
                | (u32::from(result == 0) * xpsr::Z)
                | (u32::from(c) * xpsr::C)
                | (u32::from(v) * xpsr::V);
        }
        Ok(())
    }

    fn bitfield(&mut self, op: BitfieldOp, rd: u8, rn: u8, lsb: u8, width: u8) {
        let lsb = u32::from(lsb) & 31;
        let width = u32::from(width).clamp(1, 32);
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        match op {
            BitfieldOp::Ubfx => {
                let v = (self.reg(rn) >> lsb) & mask;
                self.set_reg(rd, v);
            }
            BitfieldOp::Sbfx => {
                let v = (self.reg(rn) >> lsb) & mask;
                let shift = 32 - width;
                self.set_reg(rd, ((v << shift) as i32 >> shift) as u32);
            }
            BitfieldOp::Bfi => {
                let field = (self.reg(rn) & mask) << lsb;
                let hole = mask << lsb;
                let old = self.reg(rd);
                self.set_reg(rd, (old & !hole) | field);
            }
            BitfieldOp::Bfc => {
                let hole = mask << lsb;
                let old = self.reg(rd);
                self.set_reg(rd, old & !hole);
            }
        }
    }

    // -----------------------------------------------------------------
    // Memory instructions
    // -----------------------------------------------------------------

    fn load_store(&mut self, insn: Insn) -> Ex<bool> {
        let Insn::LoadStore {
            load,
            size,
            signed,
            rt,
            rn,
            offset,
            index,
            add,
            wback,
            unpriv,
        } = insn
        else {
            return Err(Trap::UNDEFINED);
        };
        let base = self.reg(rn);
        let delta = match offset {
            MemOffset::Imm(v) => v,
            MemOffset::Reg { rm, lsl } => self.reg(rm) << u32::from(lsl),
        };
        let offset_addr = if add {
            base.wrapping_add(delta)
        } else {
            base.wrapping_sub(delta)
        };
        let addr = if index { offset_addr } else { base };
        // `LDRT`/`STRT` are unprivileged whatever mode the core is in.
        let privileged = self.state.privileged() && !unpriv;
        self.check_alignment(addr, size.bytes(), false)?;
        if wback {
            self.check_sp_writeback(rn, offset_addr)?;
        }
        if load {
            let raw = self.load_mem(addr, size.bytes(), privileged)?;
            let value = extend(raw, size, signed);
            if wback {
                // A load into PC can be an exception return — whose frame
                // an access observer may refuse to have popped, and then
                // the instruction is to run again from where it started:
                // the base is noted before it is written back, read from
                // the register so that nothing has to be kept for it.
                if rt == 15 && exc_return::is_magic(value) && self.access.is_some() {
                    self.access_written(rn, self.state.r[usize::from(rn & 0xf)]);
                }
                self.set_reg(rn, offset_addr);
            }
            if rt == 15 {
                // A load into PC can be an exception return.
                return self.bx_write_pc(value).map(|()| false);
            }
            self.set_reg(rt, value);
        } else {
            let value = self.reg(rt);
            self.store_mem(addr, size.bytes(), value, privileged)?;
            if wback {
                self.set_reg(rn, offset_addr);
            }
        }
        // PPB accesses can reach the NVIC. Board devices signal their
        // interrupts through the lines sampled before the next step.
        Ok(!in_ppb(addr))
    }

    fn block_transfer(&mut self, load: bool, rn: u8, list: u16, wback: bool, before: bool) -> Ex {
        let count = list.count_ones();
        if count == 0 {
            // An empty register list is UNPREDICTABLE and every encoding that
            // could produce one requires at least one register; treating it
            // as undefined keeps a corrupt instruction stream from silently
            // moving the base.
            return Err(Trap::UNDEFINED);
        }
        let base = self.reg(rn);
        let span = count * 4;
        let start = if before {
            base.wrapping_sub(span)
        } else {
            base
        };
        let end_base = if before {
            base.wrapping_sub(span)
        } else {
            base.wrapping_add(span)
        };
        // A block transfer is always word-aligned; the architecture faults on
        // an unaligned base rather than splitting the access.
        self.check_alignment(start, 4, true)?;
        if wback {
            self.check_sp_writeback(rn, end_base)?;
        }
        let privileged = self.state.privileged();

        if load && wback {
            // Writeback before the loads, so a list containing the base ends
            // up holding the loaded value. The encodings already refuse
            // writeback when the base is in the list, so this only matters
            // for the base's own final value.
            self.set_reg(rn, end_base);
        }
        let mut addr = start;
        let mut pc_value = None;
        for index in 0u8..16 {
            if list & (1 << index) == 0 {
                continue;
            }
            let access = if load {
                self.load_mem(addr, 4, privileged).map(|value| {
                    if index == 15 {
                        pc_value = Some(value);
                    } else {
                        self.set_reg(index, value);
                    }
                })
            } else {
                let value = self.reg(index);
                self.store_mem(addr, 4, value, privileged)
            };
            if let Err(trap) = access {
                // DDI 0403E.b B1.5.10, "Load Multiple and Store Multiple base
                // register updates and the ICI bits", fault condition: "The
                // base register is restored to the original value. [...] In
                // all cases, the return from the fault handler restarts the
                // instruction from the beginning." That covers the early
                // writeback above and a base the list has already loaded
                // over; a `POP` that left `SP` moved would also have its
                // fault frame pushed over the words it had not popped yet.
                // Written directly: the original value was the register's
                // own, so there is no limit to re-check.
                self.state.r[usize::from(rn & 0xf)] = base;
                return Err(trap);
            }
            addr = addr.wrapping_add(4);
        }
        if !load && wback {
            self.set_reg(rn, end_base);
        }
        if let Some(value) = pc_value {
            // `POP {..., pc}` interworks, which is how an exception return
            // from a handler that pushed `LR` gets home. A frame an access
            // observer refuses to have popped leaves the base where the
            // instruction found it, as a fault on one of its own words does.
            return self.bx_write_pc_as(value, Some((rn, base)));
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // DSP
    // -----------------------------------------------------------------

    fn saturating_arith(&mut self, op: SatQOp, rd: u8, rn: u8, rm: u8) {
        let (result, q) = super::dsp::saturating(op, self.reg(rn), self.reg(rm));
        self.set_reg(rd, result);
        if q {
            self.set_flag(xpsr::Q, true);
        }
    }

    fn saturate(&mut self, unsigned: bool, halves: bool, rd: u8, rn: u8, imm: u8, shift: Shift) {
        let value = self.reg(rn);
        let value = if halves {
            value
        } else {
            shift_imm(shift, value, self.flag(xpsr::C)).0
        };
        let (result, q) = super::dsp::saturate(unsigned, halves, value, imm);
        self.set_reg(rd, result);
        if q {
            self.set_flag(xpsr::Q, true);
        }
    }

    #[allow(clippy::too_many_arguments)] // The encoding has this many fields.
    fn half_multiply(&mut self, op: HalfMulOp, rd: u8, rn: u8, rm: u8, ra: u8, x: bool, y: bool) {
        // For `SMLALxy`, `rd` is `RdHi` and `ra` is `RdLo`.
        let (n, m, a, hi) = (self.reg(rn), self.reg(rm), self.reg(ra), self.reg(rd));
        let (result, q) = super::dsp::half_multiply(op, n, m, a, hi, x, y);
        if op == HalfMulOp::Smlal {
            self.set_reg(ra, result as u32);
            self.set_reg(rd, (result >> 32) as u32);
        } else {
            self.set_reg(rd, result as u32);
        }
        if q {
            self.set_flag(xpsr::Q, true);
        }
        self.cycle(1);
    }

    fn dual_multiply(&mut self, op: DualMulOp, rd: u8, rn: u8, rm: u8, ra: u8, x: bool) {
        // For `SMLALD`/`SMLSLD`, `rd` is `RdHi` and `ra` is `RdLo`.
        let (n, m, a, hi) = (self.reg(rn), self.reg(rm), self.reg(ra), self.reg(rd));
        let (result, q) = super::dsp::dual_multiply(op, n, m, a, hi, x);
        if matches!(op, DualMulOp::Smlald | DualMulOp::Smlsld) {
            self.set_reg(ra, result as u32);
            self.set_reg(rd, (result >> 32) as u32);
        } else {
            self.set_reg(rd, result as u32);
        }
        if q {
            self.set_flag(xpsr::Q, true);
        }
        self.cycle(1);
    }

    // -----------------------------------------------------------------
    // Special registers
    // -----------------------------------------------------------------

    /// `MRS` (DDI 0403 B5.2.2).
    ///
    /// `EPSR` reads as zero through `MRS` — the `T` bit and `ITSTATE` are
    /// deliberately not visible to software this way.
    fn read_special(&self, sysm: u8) -> u32 {
        let privileged = self.state.privileged();
        // ARMv6-M has no `BASEPRI` or `FAULTMASK`: SYSm 17-19 are reserved
        // and read as zero (DDI 0419E B4.1.1).
        if self.cfg.is_v6m() && matches!(sysm, 17..=19) {
            return 0;
        }
        match sysm {
            0 => self.state.xpsr & (xpsr::FLAGS | xpsr::GE),
            1 => self.state.xpsr & (xpsr::FLAGS | xpsr::GE | xpsr::EXCEPTION),
            2 => self.state.xpsr & (xpsr::FLAGS | xpsr::GE),
            3 => self.state.xpsr & (xpsr::FLAGS | xpsr::GE | xpsr::EXCEPTION),
            5 => self.state.xpsr & xpsr::EXCEPTION,
            6 => 0,
            7 => self.state.xpsr & xpsr::EXCEPTION,
            // Both stack pointers read as zero from unprivileged code
            // (DDI 0403D B5.2.2, DDI 0419E B4.2.2: "if
            // CurrentModeIsPrivileged()").
            8 if privileged => self.state.msp(),
            9 if privileged => self.state.psp(),
            16 => u32::from(self.state.primask && privileged),
            17 | 18 => {
                if privileged {
                    u32::from(self.state.basepri)
                } else {
                    0
                }
            }
            19 => u32::from(self.state.faultmask && privileged),
            // `SFPA` is Secure state's.
            #[cfg(feature = "cpu-arm-v8m")]
            20 if self.state.ns => self.state.control & 7,
            20 => self.state.control,
            #[cfg(feature = "cpu-arm-v8m")]
            0x80..=0xff if self.state.sys.tz => self.read_special_ns(sysm),
            // `MSPLIM` and `PSPLIM`. Everything with `SYSm[7]` set is a
            // Secure-state `_NS` alias, and reads as zero on a part without
            // the Security Extension — the catch-all below.
            #[cfg(feature = "cpu-arm-v8m")]
            10 if privileged && self.cfg.is_v8m() => self.state.msplim,
            #[cfg(feature = "cpu-arm-v8m")]
            11 if privileged && self.cfg.is_v8m() => self.state.psplim,
            _ => 0,
        }
    }

    /// `MSR` (DDI 0403 B5.2.3).
    ///
    /// Unprivileged code may write the `APSR` forms and nothing else; the
    /// architecture makes every other write a no-op rather than a fault.
    fn write_special(&mut self, sysm: u8, mask: u8, value: u32) {
        // `CONTROL` (20, and its Non-secure alias) holds `nPRIV`, the one bit
        // here an enabled MPU's answer to a fetch depends on. The masks do
        // not need it: they can only take the execution priority below
        // zero, where no range is ever established, or bring it back.
        if sysm & 0x7f == 20 {
            self.fetch_range = NO_RANGE;
        }
        let privileged = self.state.privileged();
        let mut value = value;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.state.sys.tz && (sysm >= 0x80 || sysm == 20) {
            return self.write_special_tz(sysm, value);
        }
        if self.cfg.is_v6m() {
            match sysm {
                // `APSR<31:27> = R[n]<31:27>`, and ARMv6-M's APSR has only
                // `N`, `Z`, `C`, `V` — bit 27 is reserved, RAZ/WI — and no
                // `GE`, whatever the mask bits say (DDI 0419E B1.4.2,
                // B4.2.3).
                0..=3 => {
                    let nzcv = xpsr::N | xpsr::Z | xpsr::C | xpsr::V;
                    self.state.xpsr = (self.state.xpsr & !nzcv) | (value & nzcv);
                    return;
                }
                17..=19 => return,
                // `nPRIV` exists only with the Unprivileged/Privileged
                // Extension; without it the bit is RAZ/WI (B1.4.4).
                20 if !self.cfg.ext.unpriv => value &= !control::NPRIV,
                _ => {}
            }
        }
        match sysm {
            0..=3 => {
                if mask & 0b10 != 0 {
                    self.state.xpsr = (self.state.xpsr & !xpsr::FLAGS) | (value & xpsr::FLAGS);
                }
                if mask & 0b01 != 0 {
                    self.state.xpsr = (self.state.xpsr & !xpsr::GE) | (value & xpsr::GE);
                }
            }
            // Not checked against the stack limit, so software may move a
            // stack and its limit in either order (`super::v8m`).
            8 if privileged => self.state.set_msp(value & !3),
            9 if privileged => self.state.set_psp(value & !3),
            #[cfg(feature = "cpu-arm-v8m")]
            10 if privileged && self.cfg.is_v8m() => self.state.msplim = value & !7,
            #[cfg(feature = "cpu-arm-v8m")]
            11 if privileged && self.cfg.is_v8m() => self.state.psplim = value & !7,
            16 if privileged => self.state.primask = value & 1 != 0,
            // DDI 0403E.b B1.4.3: "The number of implemented bits in BASEPRI
            // is the same as the number of implemented bits in each field of
            // the priority registers, and BASEPRI has the same format as
            // those fields." So a value below the lowest implemented bit
            // stores zero, which "disables masking by BASEPRI" rather than
            // masking nearly everything.
            17 if privileged => {
                self.state.basepri = self.state.sys.quantize_priority(value as u8);
            }
            18 if privileged => {
                // `BASEPRI_MAX` only ever raises the priority ceiling: a
                // write that would lower it is ignored (DDI 0403 B5.2.3).
                let new = self.state.sys.quantize_priority(value as u8);
                if new != 0 && (self.state.basepri == 0 || new < self.state.basepri) {
                    self.state.basepri = new;
                }
            }
            19 if privileged => {
                if value & 1 == 0 {
                    self.state.faultmask = false;
                } else if self.state.execution_priority() > -1 {
                    self.state.faultmask = true;
                }
            }
            20 if privileged => {
                let mut control = self.state.control & !control::NPRIV;
                control |= value & control::NPRIV;
                if !self.state.in_handler() {
                    control = (control & !control::SPSEL) | (value & control::SPSEL);
                }
                // `FPCA` is writable only where there is an FPU, and is RES0
                // otherwise — software uses it to hand a context's
                // floating-point state to a scheduler by hand.
                if self.fp_present() {
                    control = (control & !control::FPCA) | (value & control::FPCA);
                }
                self.state.control = control;
                self.state.sync_stack();
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------
    // The floating-point extension's hooks into the exception model
    //
    // These four are *not* feature-gated, because the exception sequence
    // names them whether or not an FPU was compiled in; without one they are
    // constant-false and empty, and the optimiser deletes them.
    // -----------------------------------------------------------------

    /// Whether this part has a floating-point unit at all.
    #[inline]
    fn fp_present(&self) -> bool {
        self.state.sys.fp_present()
    }

    /// Whether the PE is in Secure state: always on a part that implements
    /// the Security Extension and stays there, never on one without it.
    #[inline]
    fn pe_secure(&self) -> bool {
        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.state.sys.secure && !self.state.ns
        }
        #[cfg(not(feature = "cpu-arm-v8m"))]
        {
            false
        }
    }

    /// Whether an exception taken now gets the extended, 26-word frame.
    ///
    /// Two conditions, not one: the context must have used the FPU
    /// (`CONTROL.FPCA`) *and* `CPACR` must still allow it. Firmware that
    /// turns the coprocessor off mid-flight must not make the core push
    /// registers it can no longer reach (DDI 0403E B1.5.7).
    fn fp_frame_wanted(&self) -> bool {
        self.state.control & control::FPCA != 0
            && self.state.sys.fp_enabled(self.state.privileged())
    }

    /// `ExceptionTaken`'s floating-point half: the handler starts with no
    /// floating-point context of its own.
    ///
    /// Only `CONTROL.FPCA` changes. `FPSCR` is *not* reloaded from `FPDSCR`
    /// here: that is `ExecuteFPCheck`'s job, when the handler's first
    /// floating-point instruction creates its context (DDI 0403E.b B1.5.7),
    /// and it has to come after `PreserveFPState`. Under lazy stacking the
    /// register file still *is* the interrupted context's until then — the
    /// reserved frame is empty, and a handler that never touches the FPU
    /// returns with nothing popped — so overwriting `FPSCR` at entry lost the
    /// interrupted code's `NZCV`, cumulative flags and modes for good: a
    /// `VCMP` … interrupt … `VMRS APSR_nzcv` saw `FPDSCR`'s flags (#206).
    fn enter_fp_context(&mut self) {
        if !self.fp_present() {
            return;
        }
        self.state.control &= !control::FPCA;
    }

    /// `PopStack`'s last line: `CONTROL.FPCA` becomes the inverse of
    /// `EXC_RETURN[4]`, so a context that was interrupted mid-`VADD` comes
    /// back still owning a floating-point context.
    fn leave_fp_context(&mut self, fp_frame: bool) {
        if !self.fp_present() {
            return;
        }
        if fp_frame {
            self.state.control |= control::FPCA;
        } else {
            self.state.control &= !control::FPCA;
        }
    }

    /// One word of an exception frame, or the fault that stopped it.
    ///
    /// On Armv8-M, a word below the stack limit is quietly skipped while a
    /// frame that crossed it is being pushed — the limit violation is what
    /// gets reported, not a bus fault for a write the architecture forbade.
    fn stack_write(&mut self, at: u32, value: u32, privileged: bool) -> Ex {
        #[cfg(feature = "cpu-arm-v8m")]
        if at < self.stack_floor {
            return Ok(());
        }
        self.write_mem(at, 4, value, privileged)
    }

    /// What the PC reads in lockup. ARMv6-M and ARMv7-M give `0xFFFFFFFE`
    /// (DDI 0419E B1.5.15, DDI 0403E.b B1.5.15); Armv8-M moved it to
    /// `0xEFFFFFFE`, "an XN address" in the System region, so that a return
    /// to it from a preempting exception or from Debug state faults with
    /// `IACCVIOL` and locks up again (DDI 0553A.d B3.30, RMBTM, RSPPN).
    #[inline]
    fn lockup_address(&self) -> u32 {
        if self.cfg.is_v8m() {
            0xefff_fffe
        } else {
            0xffff_fffe
        }
    }

    /// An `SVC` or `BKPT` that would escalate to HardFault while the
    /// execution priority is already −1 or −2 — HardFault or NMI active, or
    /// `FAULTMASK` set — locks the core up instead (DDI 0419E B1.5.15,
    /// Table B1-7; DDI 0403E.b B1.5.15; DDI 0553A.d B3.30.1 RQMMB, RVXXH).
    /// Returns whether it did.
    fn escalation_locks_up(&mut self) -> bool {
        if self.state.execution_priority() > -1 {
            return false;
        }
        self.idle.taint();
        self.state.locked_up = true;
        self.state.r[15] = self.lockup_address();
        self.branched = true;
        true
    }

    /// Decode an `EXC_RETURN` into (to Handler mode, on the process stack,
    /// with an extended frame), or `INVPC`.
    ///
    /// ARMv7-M has six legal values: the three integer ones, and the three
    /// with bit 4 clear that name the extended frame (DDI 0403 B1.5.8).
    /// Armv8-M has its own format — see `super::v8m::decode_exc_return`.
    fn decode_exc_return(&self, magic: u32) -> Ex<(bool, bool, bool)> {
        #[cfg(feature = "cpu-arm-v8m")]
        if self.cfg.is_v8m() {
            let secure = self.cfg.ext.security == super::Security::SecureOnly;
            return match super::v8m::decode_exc_return(magic, secure) {
                Some(r) => Ok((r.to_handler, r.use_psp, r.fp_frame)),
                None => Err(Trap::INVPC),
            };
        }
        let fp_frame = magic & exc_return::FP_FRAME == 0;
        let (to_handler, use_psp) = match magic | exc_return::FP_FRAME {
            exc_return::HANDLER_MSP => (true, false),
            exc_return::THREAD_MSP => (false, false),
            exc_return::THREAD_PSP => (false, true),
            _ => return Err(Trap::INVPC),
        };
        Ok((to_handler, use_psp, fp_frame))
    }
}

/// The cycles a Cortex-M0 charges for an instruction beyond what the shared
/// timing model already has (Cortex-M0 TRM, Table 3-1): `BL` is 4 rather
/// than 3, `POP {.., PC}` is 4 + *N* rather than 3 + *N*, and `MRS`, `MSR`,
/// `DMB`, `DSB` and `ISB` are 4 rather than 1, and `WFE` and `WFI` are 2
/// rather than 1 — not counting the time spent asleep, which the step
/// charges separately. The optional small multiplier takes 32 cycles
/// including the one already charged for the instruction.
const fn v6m_extra_cycles(insn: Insn, mul_cycles: u8) -> u64 {
    match insn {
        Insn::Mul { .. } => (mul_cycles - 1) as u64,
        Insn::BranchLink { .. } => 1,
        Insn::LoadStoreMultiple {
            load: true, list, ..
        } if list & 0x8000 != 0 => 1,
        Insn::Mrs { .. } | Insn::Msr { .. } | Insn::Barrier { .. } => 3,
        Insn::Hint {
            op: HintOp::Wfe | HintOp::Wfi,
        } => 1,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// The translated engine's seam
// ---------------------------------------------------------------------------

/// What `super::engine` reaches into the interpreter for.
///
/// The translated engine is not a second semantics: every access a lifted
/// block makes, every fault it takes and every instruction it cannot express
/// is *this* code, called at the point the interpreter would have called it.
/// What the block carries itself is the arithmetic between those points. So
/// the seam is small and every method on it is a piece of [`Exec::step`] or
/// [`Exec::execute_one`], named, rather than a parallel implementation.
#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
impl<'a> Exec<'a> {
    /// The architectural state this is running.
    #[inline]
    pub(super) fn state(&self) -> &State {
        self.state
    }

    /// The address space this core is attached to.
    #[inline]
    pub(super) fn space(&self) -> &'a AddressSpace {
        self.space
    }

    /// Cycles the step under way has charged.
    #[inline]
    pub(super) fn used(&self) -> u64 {
        self.used
    }

    /// Charge `n` cycles to the step under way, as the interpreter's own
    /// charges are made.
    #[inline]
    pub(super) fn charge(&mut self, n: u64) {
        self.cycle(n);
    }

    /// Charge `n` cycles to the core and say the step under way has
    /// charged `used` in all: for a host that has charged several steps at
    /// once and owes the earlier ones their epilogue (`engine`'s
    /// `Host::stretch`).
    #[inline]
    pub(super) fn charge_as(&mut self, n: u64, used: u64) {
        self.state.cycles = self.state.cycles.wrapping_add(n);
        self.used = used;
    }

    /// Say the step under way has charged `used`, charging nothing: the
    /// other half of [`Exec::charge_as`], when the owed epilogues are run.
    #[inline]
    pub(super) fn set_used(&mut self, used: u64) {
        self.used = used;
    }

    /// What the stretch this is running has charged, in the terms
    /// [`Exec::room`] is in — what `ArmV7m::run_stretch` compares the two
    /// for between steps.
    #[inline]
    pub(super) fn stretch_used(&self) -> u64 {
        self.spent.wrapping_add(self.state.cycles)
    }

    /// Open the step for the instruction at `pc`, whose prologue a block has
    /// made by not leaving: what [`Exec::step_prologue`] puts back before
    /// anything else, and the address [`Exec::execute_one`] records.
    #[inline]
    pub(super) fn begin_insn(&mut self, pc: u32) {
        self.used = 0;
        self.sev = false;
        self.svc_entry = false;
        self.insn_addr = pc;
        self.branched = false;
        self.it_settled = false;
        #[cfg(feature = "cpu-arm-v8m")]
        {
            self.stkof = false;
            self.stack_floor = 0;
        }
    }

    /// Execute the instruction at `r[15]` here, for a block that could not:
    /// [`Exec::execute_one`] itself, so the fallback is the oracle by
    /// construction.
    #[inline]
    pub(super) fn interpret_insn(&mut self) {
        self.execute_one();
    }

    /// A data load a lifted block makes: the alignment check its instruction
    /// makes first — `None` for an access the instruction never checks,
    /// `Some(always)` for one that checks under `CCR.UNALIGN_TRP` or always
    /// — and then the load, through the interpreter's own path.
    #[inline]
    pub(super) fn lifted_load(
        &mut self,
        addr: u32,
        bytes: u32,
        check: Option<bool>,
        privileged: bool,
    ) -> Ex<u32> {
        if let Some(always) = check {
            self.check_alignment(addr, bytes, always)?;
        }
        self.load_mem(addr, bytes, privileged)
    }

    /// [`Exec::lifted_load`]'s store.
    #[inline]
    pub(super) fn lifted_store(
        &mut self,
        addr: u32,
        bytes: u32,
        value: u32,
        check: Option<bool>,
        privileged: bool,
    ) -> Ex {
        if let Some(always) = check {
            self.check_alignment(addr, bytes, always)?;
        }
        self.store_mem(addr, bytes, value, privileged)
    }

    /// Finish an interworking branch a block stopped in front of: the
    /// instruction at `pc`, `width` bytes long, has done everything but write
    /// the PC, and `target` is what it would write through `BXWritePC`.
    /// `it` is `ITSTATE` as the instruction found it.
    ///
    /// This is [`Exec::execute_one`]'s tail around [`Exec::bx_write_pc`],
    /// which is where an exception return, a clear `T` bit and the pipeline
    /// refill are decided — so the block never has to decide any of them.
    pub(super) fn finish_interworking(&mut self, pc: u32, width: u32, target: u32, it: u8) {
        self.insn_addr = pc;
        self.branched = false;
        self.it_settled = false;
        // What the PC reads while the instruction executes (module docs).
        self.state.r[15] = pc.wrapping_add(4);
        match self.bx_write_pc(target) {
            Ok(()) => {
                if it != 0 && !self.it_settled {
                    self.state.it_advance();
                }
                if !self.branched {
                    self.state.r[15] = pc.wrapping_add(width);
                }
            }
            Err(trap) => {
                self.state.r[15] = pc;
                self.take_trap(trap, pc);
            }
        }
    }

    /// Take the fault the instruction at `pc` raised, exactly as
    /// [`Exec::execute_one`] takes one: the frame names the faulting
    /// instruction.
    pub(super) fn deliver(&mut self, pc: u32, trap: Trap) {
        self.state.r[15] = pc;
        self.take_trap(trap, pc);
    }

    /// Tell the idle-loop tracker about a step that went from `before` to
    /// `after` and charged `n`, where the tracker has said it needs no
    /// snapshot of the state to take it ([`Exec::idle_needs_state`]) — so
    /// the registers need not have been written back yet.
    #[inline]
    pub(super) fn idle_step_between(&mut self, before: u32, after: u32, n: u64) {
        let state = &*self.state;
        let at_head = self.idle.step(
            u64::from(before),
            u64::from(after),
            n,
            || state.idle_snap(),
            self.space,
        );
        debug_assert!(!at_head, "a step that needed no snapshot found a head");
    }

    /// Whether telling the idle tracker about a step from `before` to
    /// `after` would read the core's state (`core::idle::Tracker::needs_state`).
    #[inline]
    pub(super) fn idle_needs_state(&self, before: u32, after: u32) -> bool {
        self.idle.needs_state(u64::from(before), u64::from(after))
    }

    /// How many steps the idle tracker would only count down through
    /// (`core::idle::Tracker::quiet`).
    #[inline]
    pub(super) fn idle_quiet(&self) -> u32 {
        self.idle.quiet()
    }

    /// Tell the idle tracker about `n` steps it said it would only count
    /// down through (`core::idle::Tracker::pass`).
    #[inline]
    pub(super) fn idle_pass(&mut self, n: u32) {
        self.idle.pass(n);
    }

    /// Whether every instruction fetch from the page holding `pc` is, right
    /// now, one the interpreter would make with no check failing: the MPU
    /// (or, with it off, the default map's execute-never regions) allows the
    /// whole page at the privilege and priority the core has. Whether the
    /// page *is* plain memory, so that a fetch has no effect of its own, is
    /// the caller's to ask.
    pub(super) fn fetch_allowed_page(&mut self, pc: u32) -> bool {
        let page = pc & !0xfff;
        if self.state.sys.mpu_enabled() {
            return self.mpu_fetch_run(pc, (page, 0x1000)) == Some((page, 0x1000));
        }
        !self.default_xn(pc)
    }

    /// Report the address range every store from here on touches, for the
    /// translated engine's self-modifying-code filter.
    #[inline]
    pub(super) fn watch_stores(&mut self) {
        self.watch = true;
    }

    /// The range stores have touched since the last call, as
    /// `[first, end)`, and forget it.
    #[inline]
    pub(super) fn take_written(&mut self) -> Option<(u64, u64)> {
        let (lo, hi) = ::core::mem::replace(&mut self.wrote, NOTHING_WRITTEN);
        (lo < hi).then_some((lo, hi))
    }

    /// Whether an `ISB` has been executed since the last call, and forget
    /// it: the point after which code any master wrote is what executes
    /// (DDI 0403E.b A3.7.3), which the translated engine checks its blocks
    /// against.
    #[inline]
    pub(super) fn take_barrier(&mut self) -> bool {
        ::core::mem::take(&mut self.barrier)
    }

    /// Whether the next floating-point instruction's `ExecuteFPCheck` would
    /// do nothing at all: the unit is enabled for the current privilege
    /// (`CPACR`), no lazy state preservation is owed (`FPCCR.LSPACT` clear),
    /// and `CONTROL.FPCA` is already what the check would make it (set, or
    /// `FPCCR.ASPEN` clear). Then a floating-point instruction is its own
    /// arithmetic and nothing else, which is when the translated engine lifts
    /// one; otherwise the interpreter executes it and does the rest.
    ///
    /// Nothing it reads moves inside a run of blocks: `CPACR` and `FPCCR` are
    /// System Control Space stores, which end one; privilege and `CONTROL`
    /// change at an `MSR` or an exception, which the interpreter makes; and
    /// `LSPACT` is set by exception entry and cleared by the interpreter's
    /// own floating-point instructions. Never on an Armv8-M part with the
    /// Security Extension, whose check is a different one.
    pub(super) fn fp_ready(&self) -> bool {
        #[cfg(feature = "cpu-arm-v7m-fp")]
        {
            #[cfg(feature = "cpu-arm-v8m")]
            if self.state.sys.tz {
                return false;
            }
            let ccr = self.state.sys.fpccr;
            self.state.sys.fp_enabled(self.state.privileged())
                && ccr & fpccr::LSPACT == 0
                && (ccr & fpccr::ASPEN == 0 || self.state.control & control::FPCA != 0)
        }
        #[cfg(not(feature = "cpu-arm-v7m-fp"))]
        false
    }

    /// Whether this core's aligned loads, and its aligned stores, are right
    /// now the short ones [`Exec::load_mem`] and [`Exec::store_mem`] make —
    /// the cycle, the position, the access, the scheduler asked, and nothing
    /// of the core's own — wherever the address is plain memory
    /// ([`Exec::plain_page`]). What the translated engine asks before it
    /// lets generated code serve RAM itself.
    ///
    /// Each condition is one of those functions' own tests, or one that
    /// would make the access more than that: the idle tracker recording
    /// (loads) or watching stores, an armed spin detector (whose load hook
    /// wants the value), a core whose byte order is not the memory's, and a
    /// Cortex-M7 data cache. None moves inside a block: the cache is a
    /// System Control Space store, which ends it; the tracker starts
    /// recording or watching only at a step that needs the registers, which
    /// ends it too; and the detector is armed between rounds.
    ///
    /// An enabled MPU is not one of them. It is a question about the page,
    /// asked where the engine fills its table ([`Exec::mpu_allows_page`]),
    /// and the engine keys and empties the table by what that answer is
    /// computed from.
    pub(super) fn fast_mem(&self) -> (bool, bool) {
        if self.state.dcache.is_some() || self.cfg.endian != Endian::Little || self.spin.is_armed()
        {
            return (false, false);
        }
        (!self.idle.recording(), !self.idle.watching_stores())
    }

    /// The MPU configuration in force ([`MpuKey`]).
    #[inline]
    pub(super) fn mpu_key(&self) -> MpuKey {
        MpuKey::of(&self.state.sys, self.attrs.secure)
    }

    /// Whether an enabled MPU allows `access` — a data read or write — at
    /// every address of the page holding `addr`, at `privileged`, whatever
    /// the execution priority: the MPU allows the access, at a non-negative
    /// priority, in every span of the page ([`Sys::mpu_span`], over each of
    /// which its answer is one). A region's sub-regions cut a page into
    /// spans even where they are all enabled, so the page is walked span by
    /// span rather than asked to be one. A negative priority with `HFNMIENA` clear
    /// bypasses the MPU, which allows every data access, so an access
    /// allowed at a non-negative one is allowed at every priority
    /// (DDI 0403E.b B3.5.3). Always, with the MPU off.
    ///
    /// The translated engine fills its software TLB with a page only where
    /// this holds, so that an access generated code serves from it is one
    /// [`Exec::check_mpu`] would have let through.
    pub(super) fn mpu_allows_page(&self, addr: u32, access: Access, privileged: bool) -> bool {
        let sys = &self.state.sys;
        if !sys.mpu_enabled() {
            return true;
        }
        let page = addr & !0xfff;
        let end = u64::from(page) + 0x1000;
        let mut at = u64::from(page);
        while at < end {
            let (first, len) = sys.mpu_span(at as u32);
            if len == 0 || !sys.mpu_permits(first, access, privileged, 0) {
                return false;
            }
            at = u64::from(first) + u64::from(len);
        }
        true
    }

    /// Whether every access to the page holding `addr` is one
    /// [`Exec::plain`] would let through on its address alone: outside the
    /// private peripheral bus, the bit-band aliases and the window the
    /// security attribution or the data cache keeps for the long path. All
    /// three are whole pages, so asking at the page's first byte is asking
    /// for all of it.
    pub(super) fn plain_page(&self, addr: u32) -> bool {
        let page = addr & !0xfff;
        let (start, len) = self.sec_window;
        let clear = len == 0
            || u64::from(page) + 0x1000 <= u64::from(start)
            || u64::from(page) >= u64::from(start) + len;
        clear && !in_ppb(page) && self.bit_band(page).is_none()
    }

    /// Whether this core publishes its position to a live cursor, so that
    /// an access can catch a lazily advanced device up.
    #[inline]
    pub(super) fn is_live(&self) -> bool {
        self.live.is_some()
    }

    /// Whether every position this core can publish within `margin` cycles
    /// of where it stands is one [`TickCursor::set`] only stores: short of
    /// the cursor's deadline, so no device is caught up by it. Always, with
    /// no live cursor.
    ///
    /// Generated code serving plain memory reads or writes it *before* the
    /// position is published ([`Exec::note_fast_access`]), where
    /// [`Exec::load_mem`] publishes first. The two orders are the same
    /// access exactly when the publish does nothing but store a number —
    /// a catch-up could write the memory, or raise a line, between them.
    pub(super) fn fast_room(&self, margin: u64) -> bool {
        self.live.is_none_or(|(cursor, offset)| {
            offset
                .wrapping_add(self.state.cycles)
                .saturating_add(margin)
                < cursor.deadline()
        })
    }

    /// Everything an aligned load or store of plain memory does but move
    /// the bytes, in the order [`Exec::load_mem`] does it: the cycle, the
    /// position published, the scheduler asked. For an access generated
    /// code made itself, under [`Exec::fast_mem`] and [`Exec::fast_room`].
    #[inline]
    pub(super) fn note_fast_access(&mut self) {
        self.cycle(1);
        self.publish_position();
        self.settle();
    }

    /// [`Exec::note_fast_access`] for a store of `bytes` at `addr`, with
    /// what [`Exec::store_mem`] does ahead of it: the address range noted
    /// for the self-modifying-code filter. (Its spin hook is a no-op:
    /// [`Exec::fast_mem`] answers no while the detector is armed.)
    #[inline]
    pub(super) fn note_fast_store(&mut self, addr: u32, bytes: u32) {
        self.spin.store();
        self.note_written(addr, bytes);
        self.note_fast_access();
    }
}

/// No store yet: an empty range, which every real one widens.
#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
const NOTHING_WRITTEN: (u64, u64) = (u64::MAX, 0);

// ---------------------------------------------------------------------------
// Armv8-M Mainline
// ---------------------------------------------------------------------------

/// What Armv8-M Mainline adds to the interpreter: the stack-limit checks and
/// the new instructions. One `#[cfg]`, as the floating-point half is; the
/// rules it implements are written down in `super::v8m`.
#[cfg(feature = "cpu-arm-v8m")]
impl Exec<'_> {
    /// Whether moving the main (`psp == false`) or process stack pointer to
    /// `value` violates its limit.
    ///
    /// Never on an ARMv7-M part, and not while the execution priority is
    /// negative with `CCR.STKOFHFNMIGN` set.
    fn sp_violates(&self, psp: bool, value: u32) -> bool {
        if !self.cfg.is_v8m() {
            return false;
        }
        let limit = if psp {
            self.state.psplim
        } else {
            self.state.msplim
        };
        if value >= limit {
            return false;
        }
        !(self.state.sys.ccr & ccr::STKOFHFNMIGN != 0 && self.state.execution_priority() < 0)
    }

    /// Record a stack-limit violation on exception entry and pend the fault
    /// it derives: UsageFault if enabled, else HardFault with `FORCED`.
    fn pend_stkof(&mut self) {
        self.state.sys.cfsr |= fsr::UF_STKOF;
        if self.state.sys.is_enabled(Exception::USAGE_FAULT) {
            self.state.sys.set_pending(Exception::USAGE_FAULT, true);
        } else {
            self.state.sys.hfsr |= fsr::HF_FORCED;
            self.state.sys.set_pending(Exception::HARD_FAULT, true);
        }
    }

    /// Execute one of the Armv8-M-only encodings, or refuse it on ARMv7-M.
    fn v8m_instruction(&mut self, insn: Insn) -> Ex {
        let v8 = self.cfg.is_v8m();
        match insn {
            // On ARMv7-M these bits were should-be-zero, and the encoding
            // ran as the `BX`/`BLX` it otherwise is; it still does, so a
            // v7-M part behaves exactly as it did before this decode existed.
            Insn::Bxns { link, rm } if !v8 => self.execute_other(if link {
                Insn::Blx { rm }
            } else {
                Insn::Bx { rm }
            }),
            // Every other one is unallocated on ARMv7-M.
            _ if !v8 => Err(Trap::UNDEFINED),
            // Both security states: the instructions that cross between
            // them and ask about the other one (`exec/tz.rs`).
            Insn::Bxns { link, rm } if self.state.sys.tz => self.bxns(link, rm),
            Insn::Sg if self.state.sys.tz => {
                self.secure_gateway();
                Ok(())
            }
            Insn::Tt {
                rd,
                rn,
                unpriv,
                alt,
            } if self.state.sys.tz => self.test_target(rd, rn, unpriv, alt),
            // No Security Extension: no non-secure branch, no secure gateway
            // to pass through, and no alternate domain to query.
            Insn::Bxns { .. } | Insn::Tt { alt: true, .. } => Err(Trap::UNDEFINED),
            Insn::Sg => Ok(()),
            Insn::Tt { rd, rn, unpriv, .. } => {
                let addr = self.reg(rn);
                let resp = self.state.sys.tt_response(
                    addr,
                    self.state.privileged(),
                    unpriv,
                    self.state.execution_priority(),
                );
                self.set_reg(rd, resp);
                Ok(())
            }
            Insn::AcqRel {
                load,
                exclusive,
                size,
                rd,
                rt,
                rn,
            } => {
                // Acquire and release are ordering, and this core performs
                // one access at a time in program order, so what is left is
                // an access that must be naturally aligned whatever
                // `CCR.UNALIGN_TRP` says.
                let addr = self.reg(rn);
                self.check_alignment(addr, size.bytes(), true)?;
                let privileged = self.state.privileged();
                if load {
                    let value = self.read_mem(addr, size.bytes(), privileged)?;
                    if exclusive {
                        self.state.exclusive = Some(addr);
                    }
                    self.set_reg(rt, value);
                } else if exclusive {
                    let ok = self.state.exclusive == Some(addr);
                    if ok {
                        let value = self.reg(rt);
                        self.write_mem(addr, size.bytes(), value, privileged)?;
                    }
                    self.state.exclusive = None;
                    self.set_reg(rd, u32::from(!ok));
                } else {
                    let value = self.reg(rt);
                    self.write_mem(addr, size.bytes(), value, privileged)?;
                }
                Ok(())
            }
            _ => Err(Trap::UNDEFINED),
        }
    }
}

// ---------------------------------------------------------------------------
// The floating-point interpreter
// ---------------------------------------------------------------------------

/// The floating-point half of the interpreter, at both precisions.
///
/// Kept in its own `impl` so the whole extension is one `#[cfg]` rather than
/// twenty. The *arithmetic* is [`super::fp`]'s and, under it,
/// [`rsemu_float`]'s; what is here is the register plumbing, the memory
/// accesses and the lazy-stacking protocol.
///
/// Cycle counts are the Cortex-M4 TRM's floating-point instruction timings:
/// one cycle for the single-pass operations (which [`Exec::execute_one`]
/// already charges), three for the multiply-accumulates, fourteen for `VDIV`
/// and `VSQRT`, and one per word for the transfers, which the bus accesses
/// charge themselves.
#[cfg(feature = "cpu-arm-v7m-fp")]
impl Exec<'_> {
    /// Execute one floating-point instruction.
    #[allow(clippy::too_many_lines)] // One arm per form; splitting hides the map.
    fn fp_instruction(&mut self, insn: FpInsn) -> Ex {
        // `CPACR` is checked before anything else, including before the
        // instruction is rejected as absent: the architecture's coprocessor
        // check precedes the decode, so a `VSEL` on a disabled FPv4 part is
        // `NOCP` rather than UNDEFINED.
        #[cfg(feature = "cpu-arm-v8m")]
        let tz = self.state.sys.tz;
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let tz = false;
        if tz {
            #[cfg(feature = "cpu-arm-v8m")]
            {
                self.cp_check(10)?;
                if insn.needs_v5() && !self.cfg.ext.fp.has_v5()
                    || insn.needs_dp() && !self.cfg.ext.fp.has_dp()
                {
                    return Err(Trap::UNDEFINED);
                }
                self.fp_check_tz()?;
            }
        } else {
            if !self.state.sys.fp_enabled(self.state.privileged()) {
                return Err(Trap::NOCP);
            }
            // A double-precision encoding on a single-precision part is
            // UNDEFINED the same way, after the same `CPACR` check.
            if insn.needs_v5() && !self.cfg.ext.fp.has_v5()
                || insn.needs_dp() && !self.cfg.ext.fp.has_dp()
            {
                return Err(Trap::UNDEFINED);
            }
            // The rest of `ExecuteFPCheck`: resolve a deferred lazy push,
            // then claim a floating-point context so an exception taken
            // after this instruction carries the registers away with it.
            //
            // A new context starts with `FPSCR` from `FPDSCR` — the
            // handler's own modes, not whatever the interrupted code was
            // using — and only after the push, so the frame carries the
            // interrupted `FPSCR` (DDI 0403E.b B1.5.7, `ExecuteFPCheck`).
            self.preserve_fp_state()?;
            if self.state.sys.fpccr & fpccr::ASPEN != 0 && self.state.control & control::FPCA == 0 {
                self.state.fp.fpscr = self.state.sys.fpdscr & fp::fpscr::WRITABLE;
                self.state.control |= control::FPCA;
            }
        }

        let env = self.state.fp.env();
        // The arithmetic is `fp`'s, one function per form, which the
        // translated engines' helpers call too; the cycles beyond the one
        // every instruction is charged are `fp::extra_cycles`.
        self.cycle(fp::extra_cycles(insn));
        match insn {
            FpInsn::Data {
                op,
                d,
                n,
                m,
                double: false,
            } => {
                let (a, b, c) = (self.state.fp.s(d), self.state.fp.s(n), self.state.fp.s(m));
                let (value, flags) = fp::data(op, a, b, c, env);
                self.state.fp.finish(d, value, flags);
                Ok(())
            }

            FpInsn::Data {
                op,
                d,
                n,
                m,
                double: true,
            } => {
                let fpu = &self.state.fp;
                let (a, b, c) = (fpu.pair(d), fpu.pair(n), fpu.pair(m));
                let (value, flags) = fp::data64(op, a, b, c, env);
                self.state.fp.finish_pair(d, value, flags);
                Ok(())
            }

            FpInsn::Unary {
                op,
                d,
                m,
                double: false,
            } => {
                let (value, flags) = fp::unary(op, self.state.fp.s(m), env);
                self.state.fp.finish(d, value, flags);
                Ok(())
            }

            FpInsn::Unary {
                op,
                d,
                m,
                double: true,
            } => {
                let (value, flags) = fp::unary64(op, self.state.fp.pair(m), env);
                self.state.fp.finish_pair(d, value, flags);
                Ok(())
            }

            FpInsn::MovImm { d, imm, double } => {
                if double {
                    self.state.fp.set_pair(d, imm);
                } else {
                    self.state.fp.set_s(d, imm as u32);
                }
                Ok(())
            }

            FpInsn::Cmp {
                d,
                m,
                with_zero,
                signal_all,
                double,
            } => {
                let (nzcv, flags) = if double {
                    let a = self.state.fp.pair(d);
                    let b = if with_zero { 0 } else { self.state.fp.pair(m) };
                    fp::compare64(a, b, signal_all, env)
                } else {
                    let a = self.state.fp.s(d);
                    let b = if with_zero { 0 } else { self.state.fp.s(m) };
                    fp::compare(a, b, signal_all, env)
                };
                // The result lands in `FPSCR`'s own condition flags; getting
                // it into `APSR` takes a `VMRS APSR_nzcv, FPSCR`.
                self.state.fp.fpscr = (self.state.fp.fpscr & !fp::fpscr::FLAGS) | nzcv;
                fp::accumulate(&mut self.state.fp.fpscr, flags);
                Ok(())
            }

            FpInsn::CvtInt {
                d,
                m,
                to_int,
                signed,
                round_zero,
                double: false,
            } => {
                let a = self.state.fp.s(m);
                let (value, flags) = fp::cvt_int(a, to_int, signed, round_zero, env);
                self.state.fp.finish(d, value, flags);
                Ok(())
            }

            // A double to an integer in `Sd`, or an integer in `Sm` to a
            // double: the integer is always a single register.
            FpInsn::CvtInt {
                d,
                m,
                to_int,
                signed,
                round_zero,
                double: true,
            } => {
                if to_int {
                    let a = self.state.fp.pair(m);
                    let (value, flags) = fp::to_int64(a, signed, round_zero, env);
                    self.state.fp.finish(d, value, flags);
                } else {
                    let (value, flags) = fp::from_int64(self.state.fp.s(m), signed, env);
                    self.state.fp.finish_pair(d, value, flags);
                }
                Ok(())
            }

            FpInsn::CvtMode {
                mode,
                d,
                m,
                signed,
                double,
            } => {
                let (value, flags) = if double {
                    fp::cvt_mode64(mode, self.state.fp.pair(m), signed, env)
                } else {
                    fp::cvt_mode(mode, self.state.fp.s(m), signed, env)
                };
                self.state.fp.finish(d, value, flags);
                Ok(())
            }

            FpInsn::RintMode { mode, d, m, double } => {
                if double {
                    let (value, flags) = fp::rint_mode64(mode, self.state.fp.pair(m), env);
                    self.state.fp.finish_pair(d, value, flags);
                } else {
                    let (value, flags) = fp::rint_mode(mode, self.state.fp.s(m), env);
                    self.state.fp.finish(d, value, flags);
                }
                Ok(())
            }

            FpInsn::CvtFixed {
                d,
                to_fixed,
                unsigned,
                wide,
                frac,
                double,
            } => {
                if double {
                    let a = self.state.fp.pair(d);
                    let (value, flags) = fp::cvt_fixed64(a, to_fixed, unsigned, wide, frac, env);
                    self.state.fp.finish_pair(d, value, flags);
                } else {
                    let a = self.state.fp.s(d);
                    let (value, flags) = fp::cvt_fixed(a, to_fixed, unsigned, wide, frac, env);
                    self.state.fp.finish(d, value, flags);
                }
                Ok(())
            }

            FpInsn::CvtPrec { d, m, to_double } => {
                if to_double {
                    let (value, flags) = fp::single_to_double(self.state.fp.s(m), env);
                    self.state.fp.finish_pair(d, value, flags);
                } else {
                    let (value, flags) = fp::double_to_single(self.state.fp.pair(m), env);
                    self.state.fp.finish(d, value, flags);
                }
                Ok(())
            }

            FpInsn::CvtHalf { d, m, to_half, top } => {
                let (src, old) = (self.state.fp.s(m), self.state.fp.s(d));
                let (value, flags) = fp::cvt_half(src, old, to_half, top, env);
                self.state.fp.finish(d, value, flags);
                Ok(())
            }

            FpInsn::Sel {
                cond,
                d,
                n,
                m,
                double,
            } => {
                // The *integer* flags, not `FPSCR`'s: `VSEL` reads `APSR`.
                let pick = if cond.passes(self.state.xpsr) { n } else { m };
                if double {
                    let value = self.state.fp.pair(pick);
                    self.state.fp.set_pair(d, value);
                } else {
                    let value = self.state.fp.s(pick);
                    self.state.fp.set_s(d, value);
                }
                Ok(())
            }

            // The scalar form moves the same word.
            FpInsn::MovCore { to_fp, rt, n, .. } => {
                if to_fp {
                    let value = self.reg(rt);
                    self.state.fp.set_s(n, value);
                } else {
                    let value = self.state.fp.s(n);
                    self.set_reg(rt, value);
                }
                Ok(())
            }

            // The doubleword form moves the same two words.
            FpInsn::MovCore2 {
                to_fp, rt, rt2, m, ..
            } => {
                if to_fp {
                    let (a, b) = (self.reg(rt), self.reg(rt2));
                    self.state.fp.set_s(m, a);
                    self.state.fp.set_s(m.wrapping_add(1), b);
                } else {
                    let (a, b) = (self.state.fp.s(m), self.state.fp.s(m.wrapping_add(1)));
                    self.set_reg(rt, a);
                    self.set_reg(rt2, b);
                }
                Ok(())
            }

            FpInsn::Sys { to_core, rt, reg } => self.fp_sys_register(to_core, rt, reg),

            FpInsn::Mem {
                load,
                d,
                rn,
                imm,
                add,
                double,
            } => {
                // `Rn == PC` is the literal form, and the base is the
                // instruction's own address aligned down to a word — not the
                // `PC + 4` that `r[15]` holds (DDI 0403E A7.7.232).
                let base = if rn == 15 {
                    self.state.r[15] & !3
                } else {
                    self.reg(rn)
                };
                let addr = if add {
                    base.wrapping_add(imm)
                } else {
                    base.wrapping_sub(imm)
                };
                // An extension-register access is never permitted to be
                // unaligned, whatever `CCR.UNALIGN_TRP` says.
                self.check_alignment(addr, 4, true)?;
                let privileged = self.state.privileged();
                // A doubleword is two word accesses, lower address first,
                // into `Sd` and `Sd+1` (DDI 0403E A7.7.230). Both reads
                // happen before either register is written, so a fault on the
                // second leaves the register file as it was.
                //
                // To an observer the doubleword is one access of eight bytes
                // (`watch`).
                if self.access.is_some() {
                    let cut = if double { 8 } else { 4 };
                    return self.access_grouped(cut, |this| {
                        this.access_offer_fp(load, d, addr, cut / 4, privileged)?;
                        this.fp_mem(load, d, addr, double, privileged)
                    });
                }
                self.fp_mem(load, d, addr, double, privileged)
            }

            FpInsn::Multi {
                load,
                d,
                rn,
                count,
                add,
                writeback,
                double,
            } => {
                let base = self.reg(rn);
                let bytes = u32::from(count) * 4;
                let start = if add { base } else { base.wrapping_sub(bytes) };
                self.check_alignment(start, 4, true)?;
                if writeback {
                    let updated = if add { base.wrapping_add(bytes) } else { start };
                    self.check_sp_writeback(rn, updated)?;
                }
                let privileged = self.state.privileged();
                // A record a register: four bytes, or the eight of a
                // doubleword the list was written in (`watch`).
                if self.access.is_some() {
                    let cut = if double { 8 } else { 4 };
                    self.access_grouped(cut, |this| {
                        // A record at a time: each offered as it is about
                        // to be made, the ones before it standing.
                        let each = cut / 4;
                        let mut done = 0;
                        while done < count {
                            let n = each.min(count - done);
                            let at = start.wrapping_add(u32::from(done) * 4);
                            let s = d.wrapping_add(done);
                            this.access_offer_fp(load, s, at, n, privileged)?;
                            this.fp_multi(load, s, at, n, privileged)?;
                            done += n;
                        }
                        Ok(())
                    })?;
                } else {
                    self.fp_multi(load, d, start, count, privileged)?;
                }
                if writeback {
                    let updated = if add { base.wrapping_add(bytes) } else { start };
                    self.set_reg(rn, updated);
                }
                Ok(())
            }
        }
    }

    /// The transfers of `VLDR` and `VSTR`: one word, or the two of a
    /// doubleword, lower address first.
    #[inline(always)]
    fn fp_mem(&mut self, load: bool, d: u8, addr: u32, double: bool, privileged: bool) -> Ex {
        let words = if double { 2 } else { 1 };
        if load {
            let lo = self.read_mem(addr, 4, privileged)?;
            let hi = if double {
                self.read_mem(addr.wrapping_add(4), 4, privileged)?
            } else {
                0
            };
            self.state.fp.set_s(d, lo);
            if double {
                self.state.fp.set_s(d.wrapping_add(1), hi);
            }
        } else {
            for k in 0..words {
                let value = self.state.fp.s(d.wrapping_add(k));
                self.write_mem(addr.wrapping_add(u32::from(k) * 4), 4, value, privileged)?;
            }
        }
        Ok(())
    }

    /// The transfers of `VLDM` and `VSTM`: `count` words from `start` up.
    #[inline(always)]
    fn fp_multi(&mut self, load: bool, d: u8, start: u32, count: u8, privileged: bool) -> Ex {
        for k in 0..u32::from(count) {
            let at = start.wrapping_add(k * 4);
            let s = d.wrapping_add(k as u8);
            if load {
                let value = self.read_mem(at, 4, privileged)?;
                self.state.fp.set_s(s, value);
            } else {
                let value = self.state.fp.s(s);
                self.write_mem(at, 4, value, privileged)?;
            }
        }
        Ok(())
    }

    /// `VMRS` and `VMSR`.
    ///
    /// `FPSCR` (`reg == 1`) is the only register either direction can reach on
    /// a real M-profile part, and `Rt == 15` on a `VMRS` of it is
    /// `APSR_nzcv` — the sequence a `VCMP` has to be followed by before a
    /// branch can test the result. The `MVFR` encodings are answered on a read
    /// because ARMv7-A defines them in the same field and nothing is harmed by
    /// it; everything else is UNDEFINED rather than a silent zero, so firmware
    /// probing an encoding this core does not have finds out.
    fn fp_sys_register(&mut self, to_core: bool, rt: u8, reg: u8) -> Ex {
        if !to_core {
            if reg != 1 {
                return Err(Trap::UNDEFINED);
            }
            let value = self.reg(rt);
            self.state.fp.fpscr = value & fp::fpscr::WRITABLE;
            return Ok(());
        }
        let value = match reg {
            1 if rt == 15 => {
                let nzcv = self.state.fp.fpscr & fp::fpscr::FLAGS;
                self.state.xpsr =
                    (self.state.xpsr & !xpsr::FLAGS) | nzcv | (self.state.xpsr & xpsr::Q);
                return Ok(());
            }
            1 => self.state.fp.fpscr,
            // `MVFR0` is `0b0111`, `MVFR1` `0b0110`, `MVFR2` `0b0101`.
            7 => self.state.sys.mvfr[0],
            6 => self.state.sys.mvfr[1],
            5 => self.state.sys.mvfr[2],
            _ => return Err(Trap::UNDEFINED),
        };
        self.set_reg(rt, value);
        Ok(())
    }

    /// Write the floating-point half of an exception frame, or reserve it.
    ///
    /// Returns whether an access failed, which the caller folds into
    /// `BFSR.STKERR`. With `FPCCR.LSPEN` set — the reset state, and what
    /// nearly all firmware runs — nothing is written: the space is reserved,
    /// `FPCAR` records where it is, and `LSPACT` says a push is owed. That is
    /// what keeps interrupt latency off the floating-point register file for
    /// a handler that never touches it.
    ///
    /// `preempted` is `ExecutionPriority()` of the context the frame belongs
    /// to — taken before the new handler is made active — which is what the
    /// "ready" bits are measured against.
    fn stack_fp_frame(&mut self, frame: u32, privileged: bool, preempted: i32) -> Ex {
        let base = frame.wrapping_add(exc_return::FP_OFFSET);
        if self.state.sys.fpccr & fpccr::LSPEN == 0 {
            let mut stacked: Ex = Ok(());
            for k in 0..16u32 {
                let value = self.state.fp.s(k as u8);
                stacked =
                    stacked.and(self.stack_write(base.wrapping_add(k * 4), value, privileged));
            }
            let fpscr = self.state.fp.fpscr;
            return stacked.and(self.stack_write(base.wrapping_add(0x40), fpscr, privileged));
        }
        self.state.sys.fpcar = base;
        let mut ccr = self.state.sys.fpccr
            & !(fpccr::USER
                | fpccr::THREAD
                | fpccr::HFRDY
                | fpccr::MMRDY
                | fpccr::BFRDY
                | fpccr::MONRDY
                | fpccr::UFRDY
                | fpccr::SPLIMVIOL);
        ccr |= fpccr::LSPACT;
        // Armv8-M records UsageFault's readiness too, and whether the
        // reserved area is below the stack limit — in which case the
        // deferred push is never made (DDI 0553, `FPCCR`).
        #[cfg(feature = "cpu-arm-v8m")]
        if self.cfg.is_v8m() {
            if self.state.sys.is_enabled(Exception::USAGE_FAULT) {
                ccr |= fpccr::UFRDY;
            }
            if self.stack_floor != 0 && base < self.stack_floor {
                ccr |= fpccr::SPLIMVIOL;
            }
        }
        // The privilege and mode the deferred push must use are the
        // *interrupted* context's, captured here because by the time the push
        // happens the core is somewhere else entirely.
        if !privileged {
            ccr |= fpccr::USER;
        }
        if !self.state.in_handler() {
            ccr |= fpccr::THREAD;
        }
        // Whether each fault *could have been pended* by the code the frame
        // was reserved for: enabled is half of that, and the other half is
        // that code not outranking it. `UpdateFPCCR()` (DDI 0403E.b B1.5.6):
        // "if ExecutionPriority() > -1 then FPCCR.HFRDY = '1'; ... if
        // SHCSR.BUSFAULTENA == '1' && ExecutionPriority() > UInt(SHPR1.PRI_5)
        // then FPCCR.BFRDY = '1'; ... if SHCSR.MEMFAULTENA == '1' &&
        // ExecutionPriority() > UInt(SHPR1.PRI_4) then FPCCR.MMRDY = '1';".
        // `MONRDY` needs `DEMCR.MON_EN`, which this core does not implement,
        // so it stays clear. Armv8-M has its own `UpdateFPCCR()`, so it
        // keeps what it recorded before.
        #[cfg(feature = "cpu-arm-v8m")]
        let by_priority = !self.cfg.is_v8m();
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let by_priority = true;
        let above = |sys: &super::sys::Sys, exc: Exception| {
            !by_priority || preempted > i32::from(sys.priority[usize::from(exc.0)])
        };
        let hard_fault_ready = if by_priority {
            preempted > -1
        } else {
            !self.state.faultmask
        };
        if hard_fault_ready {
            ccr |= fpccr::HFRDY;
        }
        let sys = &self.state.sys;
        if sys.is_enabled(Exception::MEM_MANAGE) && above(sys, Exception::MEM_MANAGE) {
            ccr |= fpccr::MMRDY;
        }
        if sys.is_enabled(Exception::BUS_FAULT) && above(sys, Exception::BUS_FAULT) {
            ccr |= fpccr::BFRDY;
        }
        self.state.sys.fpccr = ccr;
        Ok(())
    }

    /// Read the floating-point half of an exception frame back.
    ///
    /// A frame that was only ever reserved needs no restore at all: `LSPACT`
    /// still being set means nothing in the handler used the FPU, so
    /// `S0`–`S15` still hold exactly what the interrupted code left in them.
    /// Clearing the bit is the whole of the unstack, and it is also why lazy
    /// stacking is a *latency* optimisation in both directions.
    fn unstack_fp_frame(&mut self, frame: u32, privileged: bool) -> Ex {
        if self.state.sys.fpccr & fpccr::LSPACT != 0 {
            self.state.sys.fpccr &= !fpccr::LSPACT;
            return Ok(());
        }
        let base = frame.wrapping_add(exc_return::FP_OFFSET);
        let mut popped: Ex = Ok(());
        for k in 0..16u32 {
            match self.read_mem(base.wrapping_add(k * 4), 4, privileged) {
                Ok(value) => self.state.fp.set_s(k as u8, value),
                Err(trap) => popped = popped.and(Err(trap)),
            }
        }
        match self.read_mem(base.wrapping_add(0x40), 4, privileged) {
            Ok(value) => self.state.fp.fpscr = value & fp::fpscr::WRITABLE,
            Err(trap) => popped = popped.and(Err(trap)),
        }
        popped
    }

    /// Perform a deferred lazy push, if one is owed.
    ///
    /// `LSPACT` is cleared *before* the writes rather than after: an `FPCAR`
    /// pointing at unmapped memory would otherwise be retried by every
    /// subsequent floating-point instruction, and a fault that repeats
    /// forever is worse than one reported once. The privilege is the one
    /// `FPCCR.USER` recorded at reservation, not the current one.
    fn preserve_fp_state(&mut self) -> Ex {
        if self.state.sys.fpccr & fpccr::LSPACT == 0 {
            return Ok(());
        }
        // The deferred half of an exception frame: `LSPACT` is cleared
        // before the first word is written, so the push cannot be run
        // again, and an access observer is offered it as unrefusable.
        if self.access.is_some() {
            self.access_unrefusable(true);
        }
        let out = self.preserve_fp_state_made();
        if self.access.is_some() {
            self.access_unrefusable(false);
        }
        out
    }

    /// [`Exec::preserve_fp_state`] with `LSPACT` set.
    fn preserve_fp_state_made(&mut self) -> Ex {
        let base = self.state.sys.fpcar;
        let privileged = self.state.sys.fpccr & fpccr::USER == 0;
        self.state.sys.fpccr &= !fpccr::LSPACT;
        if self.state.sys.fpccr & fpccr::SPLIMVIOL != 0 {
            // The reserved area crossed the stack limit: the registers stay
            // where they are rather than being written below it.
            return Ok(());
        }
        // A fault on the push reports the lazy-preservation status bits,
        // `MLSPERR` or `LSPERR`, with no fault address — not the
        // `DACCVIOL`/`PRECISERR` of the instruction that happened to trigger
        // it (DDI 0403E.b B3.2.15, B3.2.16).
        for k in 0..16u32 {
            let value = self.state.fp.s(k as u8);
            self.write_mem(base.wrapping_add(k * 4), 4, value, privileged)
                .map_err(as_lazy_fault)?;
        }
        let fpscr = self.state.fp.fpscr;
        self.write_mem(base.wrapping_add(0x40), 4, fpscr, privileged)
            .map_err(as_lazy_fault)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

/// Whether an access of `bytes` bytes at `addr` is naturally aligned.
///
/// `bytes` is one, two or four — the sizes a load or store instruction has
/// (`Size::bytes`) — so this is a mask, where `addr % bytes` with a size the
/// compiler cannot see was a division on every access.
#[inline]
const fn aligned(addr: u32, bytes: u32) -> bool {
    debug_assert!(bytes.is_power_of_two());
    addr & (bytes - 1) == 0
}

/// The `Width` a byte count names.
const fn width_of(bytes: u32) -> Width {
    match bytes {
        1 => Width::U8,
        2 => Width::U16,
        _ => Width::U32,
    }
}

/// Extract the `bytes`-wide field at `addr`'s offset within a word.
const fn extract(word: u32, addr: u32, bytes: u32) -> u32 {
    let shift = (addr & 3) * 8;
    let mask = if bytes >= 4 {
        u32::MAX
    } else {
        (1u32 << (bytes * 8)) - 1
    };
    (word >> shift) & mask
}

/// Put a `bytes`-wide field back at `addr`'s offset within a word.
const fn insert(word: u32, addr: u32, bytes: u32, value: u32) -> u32 {
    let shift = (addr & 3) * 8;
    let mask = if bytes >= 4 {
        u32::MAX
    } else {
        ((1u32 << (bytes * 8)) - 1) << shift
    };
    (word & !mask) | ((value << shift) & mask)
}

/// Sign- or zero-extend a loaded value.
const fn extend(raw: u32, size: Size, signed: bool) -> u32 {
    match (size, signed) {
        (Size::Byte, true) => ((raw as u8) as i8) as i32 as u32,
        (Size::Half, true) => ((raw as u16) as i16) as i32 as u32,
        _ => raw,
    }
}

/// The barrel shifter with a constant amount (DDI 0403 A7.4.2's `Shift_C`).
pub(super) fn shift_imm(shift: Shift, value: u32, carry_in: bool) -> (u32, bool) {
    match shift.ty {
        ShiftType::Rrx => ((u32::from(carry_in) << 31) | (value >> 1), value & 1 != 0),
        ShiftType::Lsl if shift.amount == 0 => (value, carry_in),
        ty => shift_reg(ty, value, u32::from(shift.amount), carry_in),
    }
}

/// The barrel shifter with a variable amount, which is the same operation
/// with the "more than thirty-one" cases spelled out.
///
/// A shift of thirty-two is not a shift of thirty-one: `LSL #32` leaves bit 0
/// in the carry and `LSL #33` leaves nothing, and Rust's shift operators
/// would panic or wrap rather than say so.
pub(super) fn shift_reg(ty: ShiftType, value: u32, amount: u32, carry_in: bool) -> (u32, bool) {
    if amount == 0 {
        return (value, carry_in);
    }
    match ty {
        ShiftType::Lsl => match amount {
            1..=31 => (value << amount, value & (1 << (32 - amount)) != 0),
            32 => (0, value & 1 != 0),
            _ => (0, false),
        },
        ShiftType::Lsr => match amount {
            1..=31 => (value >> amount, value & (1 << (amount - 1)) != 0),
            32 => (0, value & 0x8000_0000 != 0),
            _ => (0, false),
        },
        ShiftType::Asr => {
            if amount >= 32 {
                let sign = value & 0x8000_0000 != 0;
                (if sign { u32::MAX } else { 0 }, sign)
            } else {
                (
                    ((value as i32) >> amount) as u32,
                    value & (1 << (amount - 1)) != 0,
                )
            }
        }
        ShiftType::Ror => {
            let low = amount & 31;
            if low == 0 {
                (value, value & 0x8000_0000 != 0)
            } else {
                (value.rotate_right(low), value & (1 << (low - 1)) != 0)
            }
        }
        // `RRX` has no variable form; `DecodeRegShift` never produces it.
        ShiftType::Rrx => ((u32::from(carry_in) << 31) | (value >> 1), value & 1 != 0),
    }
}

/// One data-processing operation and the flags it would set.
///
/// Returns `(result, c, v)`. The caller decides whether to write the result
/// and whether to commit the flags, which is what separates `SUB` from `CMP`
/// and `S` from no `S`.
pub(super) fn alu(
    op: DpOp,
    a: u32,
    b: u32,
    carry_in: bool,
    shifter_carry: bool,
    v_in: bool,
) -> (u32, bool, bool) {
    // Every arithmetic operation is `a + b + carry` with one operand possibly
    // inverted, which is how the hardware does it and why the carry flag
    // means "not borrow" on a subtract.
    fn add(a: u32, b: u32, carry: bool) -> (u32, bool, bool) {
        let wide = u64::from(a) + u64::from(b) + u64::from(carry);
        let result = wide as u32;
        let c = wide > u64::from(u32::MAX);
        let v = (a ^ result) & (b ^ result) & 0x8000_0000 != 0;
        (result, c, v)
    }
    match op {
        DpOp::And | DpOp::Tst => (a & b, shifter_carry, v_in),
        DpOp::Bic => (a & !b, shifter_carry, v_in),
        DpOp::Orr => (a | b, shifter_carry, v_in),
        DpOp::Orn => (a | !b, shifter_carry, v_in),
        DpOp::Eor | DpOp::Teq => (a ^ b, shifter_carry, v_in),
        DpOp::Add | DpOp::Cmn => add(a, b, false),
        DpOp::Adc => add(a, b, carry_in),
        DpOp::Sbc => add(a, !b, carry_in),
        DpOp::Sub | DpOp::Cmp => add(a, !b, true),
        DpOp::Rsb => add(!a, b, true),
        DpOp::Mov => (b, shifter_carry, v_in),
        DpOp::Mvn => (!b, shifter_carry, v_in),
    }
}

/// Whether an instruction belongs to the DSP (E) extension.
///
/// The `16`-lane extends (`SXTB16`, `UXTAB16` and friends) are DSP; the plain
/// `SXTB`/`UXTH` forms are in base ARMv7-M and a Cortex-M3 has them
/// (DDI 0403 A4.4.1's "packing and unpacking" table).
pub(super) const fn needs_dsp(insn: Insn) -> bool {
    match insn {
        Insn::Simd { .. }
        | Insn::SatQ { .. }
        | Insn::HalfMul { .. }
        | Insn::DualMul { .. }
        | Insn::Sel { .. }
        | Insn::Usad { .. }
        | Insn::Pkh { .. } => true,
        // `SSAT16` and `USAT16` are DSP; the plain 32-bit saturates are not.
        Insn::Sat { halves, .. } => halves,
        Insn::Extend { op, rn, .. } => {
            matches!(op, ExtendOp::Sxtb16 | ExtendOp::Uxtb16) || rn != 15
        }
        _ => false,
    }
}

/// The sixteen-bit encodings whose `S` is implied by not being in an `IT`
/// block, rewritten as if `S` were clear.
///
/// `CMP`, `CMN`, `TST` and `TEQ` are left alone: they have no destination, so
/// setting the flags is the whole instruction.
pub(super) const fn suppress_flags(insn: Insn) -> Insn {
    match insn {
        Insn::DataProc {
            op,
            s: _,
            rd,
            rn,
            operand,
        } if !op.is_test() => Insn::DataProc {
            op,
            s: false,
            rd,
            rn,
            operand,
        },
        Insn::ShiftReg { ty, rd, rn, rm, .. } => Insn::ShiftReg {
            ty,
            s: false,
            rd,
            rn,
            rm,
        },
        Insn::Mul {
            rd,
            rn,
            rm,
            ra,
            sub,
            ..
        } => Insn::Mul {
            rd,
            rn,
            rm,
            ra,
            sub,
            s: false,
        },
        other => other,
    }
}

#[cfg(test)]
mod tests;
