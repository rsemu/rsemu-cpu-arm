//! The ARMv7-M system model: exception numbers, priorities, and the
//! memory-mapped blocks at `0xE000E000`.
//!
//! This is where an ARMv7E-M core differs most from an ARMv5TE one. ARMv5
//! has seven processor modes with banked registers and an interrupt
//! controller that belongs to whatever SoC you bolted on; ARMv7-M has two
//! modes, two stack pointers, and an interrupt controller the *architecture*
//! specifies down to the register offsets. So the NVIC, the SysTick timer,
//! the System Control Block and the MPU are part of this module rather than
//! of some machine's device list.
//!
//! # The private peripheral bus is private
//!
//! `0xE0000000`–`0xE00FFFFF` is the PPB, and DDI 0403 B3.1 makes it reachable
//! only from the processor that owns it — a DMA engine cannot see another
//! core's NVIC. [`Sys`] therefore lives inside the core and the interpreter
//! routes accesses to it *before* consulting the address space, rather than
//! being a device a machine has to remember to map. A machine that maps
//! something else at `0xE000E000` will find the processor wins, which is what
//! hardware does.
//!
//! **With one window as the exception**, and it is in the same table: DDI 0403
//! B3.1 leaves `0xE0042000`–`0xE00FEFFF` *implementation defined*, between the
//! ETM and the CoreSight ROM table. That is where a silicon vendor puts its
//! own debug block — an STM32's `DBGMCU` is at `0xE0042000` — so the processor
//! does **not** answer there and the access goes to the address space, which
//! is the only way a board can model one at all. See [`in_vendor_ppb`].
//!
//! # What is modelled and what is not
//!
//! | Block | State |
//! | --- | --- |
//! | NVIC | enable / pending / active bitmaps, per-exception priority, `STIR` |
//! | SysTick | the full 24-bit reload counter, `COUNTFLAG`, the `TICKINT` interrupt |
//! | SCB | `CPUID`, `ICSR`, `VTOR`, `AIRCR`, `SCR`, `CCR`, `SHPR1-3`, `SHCSR`, `CFSR`, `HFSR`, `MMFAR`, `BFAR`, `CPACR` |
//! | MPU | eight regions, `RBAR`/`RASR` with sub-region disable and `PRIVDEFENA` |
//! | FPU | `FPCCR`, `FPCAR`, `FPDSCR` and the read-only `MVFR0`–`MVFR2`, on a part that has one; all six read as zero on a part that does not, and `CPACR.CP10`/`CP11` are then RAZ/WI so a `VMOV` raises `NOCP` |
//! | DWT | `CYCCNT` and the `CTRL` bits that gate it; the comparators and the profile counters are not there and `DWT_CTRL` says so |
//! | Debug | `DEMCR.TRCENA`, because nothing in the DWT answers until it is set |
//! | ITM / FPB / TPIU | not implemented; reads return zero and writes are dropped |
//!
//! # Sources
//!
//! DDI 0403 B1.5 (the exception model), B3.2 (the System Control Space), B3.3
//! (the MPU), B3.4 (the NVIC), B3.5 (SysTick), C1.6 (`DEMCR`) and C1.8 (the
//! DWT). The bit-band alias windows are the address map's, DDI 0403 B3.1 and
//! the Cortex-M3/M4 TRMs' "Bit-banding". No emulator source of any licence
//! was consulted (`ROADMAP.md` §1).

use ::core::fmt;

// ---------------------------------------------------------------------------
// Exception numbers
// ---------------------------------------------------------------------------

/// An exception number, as `IPSR` holds it (DDI 0403 B1.5.2).
///
/// A `#[repr(transparent)]` newtype rather than an enum: the external
/// interrupts are an open-ended range the SoC decides the size of, and `IPSR`
/// round-trips whatever is in it.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Exception(pub u16);

impl Exception {
    /// Thread mode: not an exception at all. `IPSR` reads zero.
    pub const THREAD: Exception = Exception(0);
    /// Reset. Priority −3, the highest there is.
    pub const RESET: Exception = Exception(1);
    /// Non-maskable interrupt. Priority −2; `PRIMASK` and `BASEPRI` cannot
    /// touch it and neither can `FAULTMASK`.
    pub const NMI: Exception = Exception(2);
    /// HardFault. Priority −1, and where every escalated fault ends up.
    pub const HARD_FAULT: Exception = Exception(3);
    /// MemManage: an MPU permission or background-region violation.
    pub const MEM_MANAGE: Exception = Exception(4);
    /// BusFault: the memory system refused the access.
    pub const BUS_FAULT: Exception = Exception(5);
    /// UsageFault: undefined instruction, invalid state, divide by zero,
    /// unaligned access with `CCR.UNALIGN_TRP`, or a coprocessor that is not
    /// there.
    pub const USAGE_FAULT: Exception = Exception(6);
    /// SecureFault, Armv8-M with the Security Extension only: a violation
    /// of security attribution or of the rules for crossing between the two
    /// security states. Always taken to Secure state.
    pub const SECURE_FAULT: Exception = Exception(7);
    /// `SVC`.
    pub const SVCALL: Exception = Exception(11);
    /// The debug monitor. Not implemented; the exception number is reserved
    /// so that `SHPR3` byte 0 has somewhere to go.
    pub const DEBUG_MONITOR: Exception = Exception(12);
    /// `PendSV`, the deferred context switch.
    pub const PEND_SV: Exception = Exception(14);
    /// The SysTick timer.
    pub const SYSTICK: Exception = Exception(15);
    /// External interrupt zero. Interrupt *n* is `Exception(16 + n)`.
    pub const IRQ0: Exception = Exception(16);

    /// How many exception numbers this core implements.
    ///
    /// Sixteen system exceptions plus 240 external interrupts, which is the
    /// most a Cortex-M4 or M7 supports. The architecture allows 496; nothing
    /// in the design depends on the number except the width of the bitmaps.
    pub const COUNT: usize = 256;

    /// The vector table offset of this exception's entry.
    #[must_use]
    pub const fn vector_offset(self) -> u32 {
        (self.0 as u32) * 4
    }

    /// Whether this is a fault whose handler can be disabled, and which
    /// therefore escalates to HardFault when it cannot be taken.
    #[must_use]
    pub const fn is_configurable_fault(self) -> bool {
        matches!(self.0, 4..=6)
    }

    /// A short name, for tracing and for a monitor's fault report.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self.0 {
            0 => "thread",
            1 => "reset",
            2 => "nmi",
            3 => "hardfault",
            4 => "memmanage",
            5 => "busfault",
            6 => "usagefault",
            7 => "securefault",
            11 => "svcall",
            12 => "debugmon",
            14 => "pendsv",
            15 => "systick",
            16.. => "irq",
            _ => "reserved",
        }
    }
}

impl fmt::Display for Exception {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 >= 16 {
            write!(f, "irq{}", self.0 - 16)
        } else {
            f.write_str(self.name())
        }
    }
}

// ---------------------------------------------------------------------------
// Fault status bits
// ---------------------------------------------------------------------------

/// `CFSR`, `HFSR` and their bit names (DDI 0403 B3.2.15–B3.2.16).
///
/// One module of constants rather than an enum, because the registers are
/// sticky bitmaps a handler ORs together and a debugger prints whole.
pub mod fsr {
    /// `MMFSR.IACCVIOL` — an instruction fetch violated the MPU.
    pub const MM_IACCVIOL: u32 = 1 << 0;
    /// `MMFSR.DACCVIOL` — a data access violated the MPU.
    pub const MM_DACCVIOL: u32 = 1 << 1;
    /// `MMFSR.MUNSTKERR` — the exception return's unstacking faulted.
    pub const MM_MUNSTKERR: u32 = 1 << 3;
    /// `MMFSR.MSTKERR` — exception entry's stacking faulted.
    pub const MM_MSTKERR: u32 = 1 << 4;
    /// `MMFSR.MLSPERR` — the deferred push of a lazily stacked
    /// floating-point frame (`PreserveFPState`) violated the MPU.
    pub const MM_MLSPERR: u32 = 1 << 5;
    /// `MMFSR.MMARVALID` — `MMFAR` holds the faulting address.
    pub const MM_MMARVALID: u32 = 1 << 7;

    /// `BFSR.IBUSERR` — an instruction fetch was refused.
    pub const BF_IBUSERR: u32 = 1 << 8;
    /// `BFSR.PRECISERR` — a data access was refused, and `BFAR` says where.
    pub const BF_PRECISERR: u32 = 1 << 9;
    /// `BFSR.IMPRECISERR` — a buffered write was refused later.
    pub const BF_IMPRECISERR: u32 = 1 << 10;
    /// `BFSR.UNSTKERR` — the exception return's unstacking was refused.
    pub const BF_UNSTKERR: u32 = 1 << 11;
    /// `BFSR.STKERR` — exception entry's stacking was refused.
    pub const BF_STKERR: u32 = 1 << 12;
    /// `BFSR.LSPERR` — the deferred push of a lazily stacked floating-point
    /// frame (`PreserveFPState`) was refused.
    pub const BF_LSPERR: u32 = 1 << 13;
    /// `BFSR.BFARVALID` — `BFAR` holds the faulting address.
    pub const BF_BFARVALID: u32 = 1 << 15;

    /// `UFSR.UNDEFINSTR` — an encoding this architecture does not define.
    pub const UF_UNDEFINSTR: u32 = 1 << 16;
    /// `UFSR.INVSTATE` — an attempt to enter ARM state, or an `EPSR.T` of
    /// zero.
    pub const UF_INVSTATE: u32 = 1 << 17;
    /// `UFSR.INVPC` — an illegal `EXC_RETURN` or exception-return context.
    pub const UF_INVPC: u32 = 1 << 18;
    /// `UFSR.NOCP` — a coprocessor instruction with no coprocessor.
    pub const UF_NOCP: u32 = 1 << 19;
    /// `UFSR.STKOF` — Armv8-M only: a stack pointer update, or exception
    /// entry's stacking, went below `MSPLIM`/`PSPLIM` (DDI 0553, "Stack limit checks"; the
    /// stack limit checks; the bit is `CFSR[20]`).
    pub const UF_STKOF: u32 = 1 << 20;
    /// `UFSR.UNALIGNED` — an unaligned access with `CCR.UNALIGN_TRP` set.
    pub const UF_UNALIGNED: u32 = 1 << 24;
    /// `UFSR.DIVBYZERO` — `SDIV`/`UDIV` by zero with `CCR.DIV_0_TRP` set.
    pub const UF_DIVBYZERO: u32 = 1 << 25;

    /// `HFSR.VECTTBL` — the vector fetch itself faulted.
    pub const HF_VECTTBL: u32 = 1 << 1;
    /// `HFSR.FORCED` — a configurable fault escalated to here.
    pub const HF_FORCED: u32 = 1 << 30;
    /// `HFSR.DEBUGEVT` — a debug event with the monitor disabled.
    pub const HF_DEBUGEVT: u32 = 1 << 31;
}

/// `CCR` bit names (DDI 0403 B3.2.8).
pub mod ccr {
    /// Allow a return to Thread mode with exceptions still active.
    pub const NONBASETHRDENA: u32 = 1 << 0;
    /// Let unprivileged code write `STIR`.
    pub const USERSETMPEND: u32 = 1 << 1;
    /// Trap unaligned accesses instead of performing them.
    pub const UNALIGN_TRP: u32 = 1 << 3;
    /// Trap division by zero instead of returning zero.
    pub const DIV_0_TRP: u32 = 1 << 4;
    /// Ignore data bus faults inside HardFault, NMI and `FAULTMASK` handlers.
    pub const BFHFNMIGN: u32 = 1 << 8;
    /// Force eight-byte stack alignment on exception entry.
    pub const STKALIGN: u32 = 1 << 9;
    /// Armv8-M only: ignore stack-limit violations while the execution
    /// priority is negative — inside HardFault, NMI, or with `FAULTMASK`
    /// set — so a fault handler running on an exhausted stack can still
    /// report it.
    pub const STKOFHFNMIGN: u32 = 1 << 10;
}

/// `SCR` bit names (DDI 0403E B3.2.7).
pub mod scr {
    /// Return to sleep, rather than to Thread mode, from the last handler.
    pub const SLEEPONEXIT: u32 = 1 << 1;
    /// Any exception becoming pending sets the event register, whether or
    /// not it is enabled or could be taken.
    pub const SEVONPEND: u32 = 1 << 4;
}

/// `SHCSR` bit names (DDI 0403 B3.2.13).
pub mod shcsr {
    /// MemManage is enabled.
    pub const MEMFAULTENA: u32 = 1 << 16;
    /// BusFault is enabled.
    pub const BUSFAULTENA: u32 = 1 << 17;
    /// UsageFault is enabled.
    pub const USGFAULTENA: u32 = 1 << 18;
    /// SecureFault is enabled (Armv8-M with the Security Extension).
    pub const SECUREFAULTENA: u32 = 1 << 19;
}

/// `CONTROL` bit names (DDI 0403 B1.4.4).
pub mod control {
    /// Thread mode is unprivileged.
    pub const NPRIV: u32 = 1 << 0;
    /// Thread mode uses the process stack.
    pub const SPSEL: u32 = 1 << 1;
    /// Floating-point context is active: the current context has used the
    /// FPU, so an exception taken from it gets the extended frame. Set by any
    /// floating-point instruction while `FPCCR.ASPEN` is set, and cleared on
    /// exception entry.
    pub const FPCA: u32 = 1 << 2;
}

/// The `FPCCR` bits (DDI 0403E B3.2.22).
///
/// The "ready" quartet — `MONRDY`, `BFRDY`, `MMRDY`, `HFRDY` — records, at the
/// moment the frame was *reserved*, which fault handlers could have been taken
/// had the deferred push been done then. They are captured on reservation and
/// are informational here: this core performs the deferred push synchronously
/// on the instruction that triggers it, so a fault on that push is reported as
/// an ordinary precise fault from that instruction rather than replayed
/// through the recorded readiness.
pub mod fpccr {
    /// Automatic state preservation: a floating-point instruction sets
    /// `CONTROL.FPCA`. Set at reset.
    pub const ASPEN: u32 = 1 << 31;
    /// Lazy state preservation: exception entry *reserves* the register slots
    /// instead of writing them. Set at reset.
    pub const LSPEN: u32 = 1 << 30;
    /// DebugMonitor was ready when the frame was reserved.
    pub const MONRDY: u32 = 1 << 8;
    /// BusFault was ready when the frame was reserved.
    pub const BFRDY: u32 = 1 << 6;
    /// MemManage was ready when the frame was reserved.
    pub const MMRDY: u32 = 1 << 5;
    /// HardFault was ready when the frame was reserved.
    pub const HFRDY: u32 = 1 << 4;
    /// Armv8-M only: UsageFault was ready when the frame was reserved.
    pub const UFRDY: u32 = 1 << 10;
    /// Armv8-M only: the reserved frame violated the stack limit, so the
    /// deferred push will not be made.
    pub const SPLIMVIOL: u32 = 1 << 9;
    /// The reservation was made from Thread mode.
    pub const THREAD: u32 = 1 << 3;
    /// The reservation was made from unprivileged code, which is the
    /// privilege the deferred push must use.
    pub const USER: u32 = 1 << 1;
    /// Lazy state preservation is active: a frame is reserved and the
    /// registers have not been written to it yet.
    pub const LSPACT: u32 = 1 << 0;

    /// Every bit software may write. The reserved space between them is RES0.
    pub const WRITABLE: u32 =
        ASPEN | LSPEN | MONRDY | BFRDY | MMRDY | HFRDY | THREAD | USER | LSPACT;
}

/// The bits `FPDSCR` holds: `DN`, `FZ` and `RMode`, the mode half of `FPSCR`
/// (DDI 0403E B3.2.21).
///
/// `AHP` would be here too on a part that implemented the alternative
/// half-precision format; this core does not, so it is RES0 in both `FPSCR`
/// and `FPDSCR` (see `super::fp`).
pub const FPDSCR_WRITABLE: u32 = (1 << 25) | (1 << 24) | (3 << 22);

// ---------------------------------------------------------------------------
// EXC_RETURN
// ---------------------------------------------------------------------------

/// The `EXC_RETURN` values an exception entry can put in `LR`
/// (DDI 0403 B1.5.8).
pub mod exc_return {
    /// Return to Handler mode, using the main stack.
    pub const HANDLER_MSP: u32 = 0xffff_fff1;
    /// Return to Thread mode, using the main stack.
    pub const THREAD_MSP: u32 = 0xffff_fff9;
    /// Return to Thread mode, using the process stack.
    pub const THREAD_PSP: u32 = 0xffff_fffd;

    /// Bit 4: **clear** when the frame is the extended, 26-word one that
    /// carries `S0`–`S15` and `FPSCR`.
    ///
    /// Clear-means-present is the architecture's choice, not a transcription
    /// slip: it makes the three integer values above the ones with the bit
    /// set, so a core without an FPU never produces a value with it clear.
    pub const FP_FRAME: u32 = 1 << 4;

    /// Return to Handler mode on the main stack, with an extended frame.
    pub const HANDLER_MSP_FP: u32 = HANDLER_MSP & !FP_FRAME;
    /// Return to Thread mode on the main stack, with an extended frame.
    pub const THREAD_MSP_FP: u32 = THREAD_MSP & !FP_FRAME;
    /// Return to Thread mode on the process stack, with an extended frame.
    pub const THREAD_PSP_FP: u32 = THREAD_PSP & !FP_FRAME;

    /// Armv8-M: return to Handler mode on the main stack — prefix `0xFF`,
    /// `S` clear (no Secure state), `DCRS` set (no callee-saved frame),
    /// `FType` set, `Mode` clear, `SPSEL` clear, `ES` clear
    /// (DDI 0553, "EXC_RETURN").
    pub const V8_HANDLER_MSP: u32 = 0xffff_ffb0;
    /// Armv8-M: return to Thread mode on the main stack.
    pub const V8_THREAD_MSP: u32 = 0xffff_ffb8;
    /// Armv8-M: return to Thread mode on the process stack. FreeRTOS's
    /// `ARM_CM33_NTZ` port seeds every new task's frame with exactly this.
    pub const V8_THREAD_PSP: u32 = 0xffff_ffbc;

    /// Armv8-M bit 6, `S`: the frame is on a Secure stack.
    pub const S: u32 = 1 << 6;
    /// Armv8-M bit 0, `ES`: the exception was taken to Secure state.
    pub const ES: u32 = 1 << 0;

    /// How many bytes the basic exception frame occupies.
    pub const BASIC_FRAME: u32 = 0x20;
    /// How many bytes the extended frame occupies: eight words, then
    /// `S0`–`S15`, then `FPSCR`, then one reserved word — twenty-six in all.
    pub const EXTENDED_FRAME: u32 = 0x68;
    /// Where `S0` sits inside the extended frame, which is also the value
    /// `FPCAR` takes.
    pub const FP_OFFSET: u32 = 0x20;

    /// Whether a `PC` value is an `EXC_RETURN` rather than an address.
    ///
    /// The architecture reserves the whole of `0xF0000000`–`0xFFFFFFFF` for
    /// this, and a branch to any of it from Handler mode is an exception
    /// return; only the three values above (plus their floating-point
    /// variants) are legal, and the rest raise `UFSR.INVPC`.
    #[must_use]
    pub const fn is_magic(value: u32) -> bool {
        value & 0xf000_0000 == 0xf000_0000
    }
}

// ---------------------------------------------------------------------------
// The system block
// ---------------------------------------------------------------------------

/// How wide the exception bitmaps are, in `u32` words.
pub(super) const WORDS: usize = Exception::COUNT / 32;

/// MemManage, BusFault, UsageFault and SecureFault (exceptions 4 to 7) in the
/// first word of an exception bitmap: the ones whose enables are `SHCSR` bits
/// rather than bits of [`Sys::enable`] ([`Sys::is_enabled`]).
const FAULTS_IN_SHCSR: u32 = 0b1111 << 4;

/// The default `CPUID` value: an ARM-designed Cortex-M4, revision r0p1.
///
/// Implementer `0x41` ("A" for ARM), variant 0, architecture `0xF` (ARMv7-M),
/// part number `0xC24` (Cortex-M4), revision 1. Firmware reads this to
/// discover what it is running on, so it has to be a real part number rather
/// than zero; the number is a published fact from the Cortex-M4 TRM.
pub const CPUID_CORTEX_M4: u32 = 0x410f_c241;

/// The default `CPUID` value for a Cortex-M7 r1p0: part number `0xC27`.
pub const CPUID_CORTEX_M7: u32 = 0x411f_c271;

/// The fields of an SC300's `CPUID` that can be stated: implementer `0x41`
/// (ARM) and architecture `0xF` (ARMv7-M), the two DDI 0403E B4.1.2 fixes for
/// an ARM-designed ARMv7-M part.
///
/// Variant, part number and revision read as zero because **they are not
/// published** (the SC300 TRM is under NDA, and CMSIS `core_sc300.h` names
/// the fields without giving values), not because they are zero. A board
/// modelling real SC300 silicon sets the value it reads with
/// [`Config::cpuid`](super::Config::cpuid) or the `cpuid` property.
pub const CPUID_SC300: u32 = 0x410f_0000;

/// SysTick control and status. A read clears COUNTFLAG.
pub(super) const SYST_CSR: u32 = 0xe000_e010;

/// The default `SYST_CALIB`: `NOREF` and `SKEW` set, `TENMS` zero.
///
/// The register is not the core's to decide: the Cortex-M TRMs drive it from
/// the `STCALIB` integration input, so its value is the SoC's. Without a
/// board that states it, the reference clock is not modelled and the
/// calibration is unknown, which is exactly what those two bits say
/// (DDI 0403E B3.3.6, DDI 0419E B3.3.5). [`Config::syst_calib`] overrides it.
///
/// [`Config::syst_calib`]: super::Config::syst_calib
pub const SYST_CALIB_UNKNOWN: u32 = (1 << 31) | (1 << 30);

/// Everything behind `0xE000E000`, plus the exception bookkeeping the NVIC
/// and the SCB share.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct Sys {
    /// Number of implemented external interrupts ([`super::Config::irq_lines`]).
    /// The bitmaps retain the same width across parts and snapshots.
    pub irq_lines: u8,
    /// One bit per exception: the handler may be taken.
    ///
    /// System exceptions that cannot be disabled read as enabled here so that
    /// the arbiter has one uniform test.
    pub enable: [u32; WORDS],
    /// One bit per exception: the handler is waiting to run.
    pub pending: [u32; WORDS],
    /// One bit per exception: the handler is running, or was preempted while
    /// running.
    pub active: [u32; WORDS],
    /// Eight-bit priority per exception. Ignored for exceptions 1–3, whose
    /// priorities are architecturally fixed and negative.
    pub priority: [u8; Exception::COUNT],
    /// How many of the priority bits are implemented, counted from the top.
    ///
    /// Writes to the rest are dropped and they read as zero, which is how
    /// firmware discovers the number.
    pub priority_bits: u8,

    /// `VTOR`: where the vector table is.
    pub vtor: u32,
    /// Which bits of `VTOR` a write may set: `0xFFFFFF80` on ARMv7-M, and
    /// on ARMv6-M whatever the part implements — zero for a part without
    /// the register, which then reads as zero and ignores writes
    /// (DDI 0419E B3.2.5). Configuration, never written by the guest.
    pub vtor_mask: u32,
    /// `AIRCR.PRIGROUP`: how many low priority bits are sub-priority and so
    /// do not participate in preemption.
    pub prigroup: u8,
    /// `SCR`.
    pub scr: u32,
    /// `CCR`.
    pub ccr: u32,
    /// `SHCSR`'s writable enable bits. The active/pending bits are derived
    /// from [`Sys::active`] and [`Sys::pending`] rather than stored twice.
    pub shcsr: u32,
    /// `CFSR`: `MMFSR`, `BFSR` and `UFSR` in one word.
    pub cfsr: u32,
    /// `HFSR`.
    pub hfsr: u32,
    /// `MMFAR`.
    pub mmfar: u32,
    /// `BFAR`.
    pub bfar: u32,
    /// `AFSR`. Nothing here sets it; it exists so a read does not fault.
    pub afsr: u32,
    /// `CPACR`. Zero at reset, which is what makes `CP10`/`CP11` raise
    /// `NOCP` until firmware enables the FPU.
    pub cpacr: u32,

    /// `MVFR0`, `MVFR1` and `MVFR2` at `0xE000EF40`–`0xE000EF48`, or all zero
    /// on a part with no floating-point unit.
    ///
    /// Read-only feature registers, so they are configuration rather than
    /// state: [`Sys::with_fp`] sets them and nothing else ever writes them.
    /// They are also the one thing that tells [`Sys`] whether an FPU exists,
    /// which is what gates `CPACR.CP10`/`CP11` and the three `FPCCR`-block
    /// registers below.
    pub mvfr: [u32; 3],
    /// `FPCCR` at `0xE000EF34` (DDI 0403E B3.2.22).
    ///
    /// `ASPEN` and `LSPEN` are both set at reset, so a part that has an FPU
    /// starts with automatic *and* lazy state preservation on — which is the
    /// configuration nearly all firmware runs in and the one that decides
    /// interrupt latency.
    pub fpccr: u32,
    /// `FPCAR` at `0xE000EF38`: where a reserved-but-not-yet-written
    /// floating-point frame is waiting. Meaningful only while
    /// `FPCCR.LSPACT` is set.
    pub fpcar: u32,
    /// `FPDSCR` at `0xE000EF3C`: the value `FPSCR` is given on exception
    /// entry, so a handler does not inherit the interrupted code's rounding
    /// mode.
    pub fpdscr: u32,
    /// `CPUID`.
    pub cpuid: u32,
    /// A `SYSRESETREQ` was written to `AIRCR`. The machine, not the core,
    /// decides what a system reset does.
    pub reset_requested: bool,

    /// `SYST_CSR`.
    pub syst_csr: u32,
    /// `SYST_RVR`, 24 bits.
    pub syst_rvr: u32,
    /// `SYST_CVR`, 24 bits.
    pub syst_cvr: u32,
    /// `SYST_CALIB`, read-only: [`Config::syst_calib`], by default
    /// [`SYST_CALIB_UNKNOWN`].
    ///
    /// [`Config::syst_calib`]: super::Config::syst_calib
    pub syst_calib: u32,
    /// How many processor clocks one cycle of SysTick's external reference
    /// clock is ([`Config::systick_ref_div`]): what `SYST_CSR.CLKSOURCE = 0`
    /// counts. Zero for a part with no reference, where both settings count
    /// the processor clock.
    ///
    /// [`Config::systick_ref_div`]: super::Config::systick_ref_div
    pub systick_ref_div: u32,
    /// How many processor clocks have been counted since the reference's
    /// last edge: below [`Sys::systick_ref_div`], and zero with no
    /// reference. Advanced by [`Sys::advance_systick_reference`], once per
    /// span of clocks the counters are given, so that counting `a` clocks
    /// then `b` sees the edges one count of `a + b` does.
    pub systick_ref_phase: u32,

    /// `DEMCR` at `0xE000EDFC` (DDI 0403 C1.6.5).
    ///
    /// Only `TRCENA` is implemented. It is the master switch for the whole
    /// trace block, and the reason it is here rather than read-as-zero is
    /// the idiom every vendor HAL's microsecond delay is built on: set
    /// `TRCENA`, set `DWT_CTRL.CYCCNTENA`, then spin on `DWT_CYCCNT`. With
    /// `TRCENA` dropped the spin never ends and nothing says why.
    pub demcr: u32,
    /// `DWT_CTRL` at `0xE0001000` (DDI 0403 C1.8.7).
    ///
    /// Held as the whole register: the read-only feature bits
    /// ([`DWT_CTRL_FIXED`]) are part of the stored value, and a write keeps
    /// them and takes `CYCCNTENA` from the value.
    pub dwt_ctrl: u32,
    /// `DWT_CYCCNT` at `0xE0001004`: core clock cycles, wrapping at 2³².
    ///
    /// Driven from the cycles the core charges through the bus
    /// ([`Sys::tick_cyccnt`]), which is the same tick `SysTick` counts.
    /// There is no second clock, so the count is deterministic and belongs
    /// in the snapshot.
    pub dwt_cyccnt: u32,

    /// `MPU_CTRL`.
    pub mpu_ctrl: u32,
    /// `MPU_RNR`.
    pub mpu_rnr: u32,
    /// `MPU_RBAR` for each region (the first [`mpu_regions`](Sys::mpu_regions)
    /// slots are the part's).
    pub mpu_rbar: [u32; MPU_SLOTS],
    /// `MPU_RASR` (PMSAv8: `MPU_RLAR`) for each region.
    pub mpu_rasr: [u32; MPU_SLOTS],
    /// How many MPU regions this instance has — [`MPU_REGIONS`] unless the
    /// part says otherwise (`Config::with_mpu_regions`), at most
    /// [`MPU_SLOTS`] — or zero for a part built without the option.
    ///
    /// `MPU_TYPE.DREGION` reads this, which is how firmware discovers there
    /// is no MPU; with it zero the registers are read-as-zero, write-ignored
    /// and every access is permitted.
    pub mpu_regions: u8,

    /// Whether this is an Armv8-M Mainline part's system block: PMSAv8 in
    /// place of PMSAv7, the v8-M `CCR` and `FPCCR` bits, `UFSR.STKOF`.
    ///
    /// Configuration rather than state, like [`Sys::mvfr`]: set once by
    /// [`Sys::with_v8m`] and never written by anything else.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub v8m: bool,
    /// `MPU_MAIR0` and `MPU_MAIR1`: PMSAv8's eight memory-attribute bytes a
    /// region's `RLAR.AttrIndx` selects. Stored and returned, never
    /// interpreted — there are no caches here for the attributes to steer.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub mpu_mair: [u32; 2],

    /// Whether the part implements the Security Extension and stays in
    /// Secure state ([`Security::SecureOnly`](super::Security::SecureOnly)).
    /// Configuration, set by [`Sys::with_security`].
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub secure: bool,
    /// How many SAU regions the part has (`SAU_TYPE.SREGION`), at most
    /// [`SAU_SLOTS`]; zero leaves the SAU's registers read-as-zero and
    /// write-ignored. Configuration.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sau_regions: u8,
    /// The SoC's IDAU. Configuration.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub idau: Idau,
    /// `SAU_CTRL`: `ENABLE` and `ALLNS`.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sau_ctrl: u32,
    /// `SAU_RNR`.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sau_rnr: u32,
    /// `SAU_RBAR` for each region.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sau_rbar: [u32; SAU_SLOTS],
    /// `SAU_RLAR` for each region.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sau_rlar: [u32; SAU_SLOTS],
    /// `NSACR`: which coprocessors Non-secure state may use. Storage on a
    /// Secure-only part, where nothing reads it back but software.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub nsacr: u32,

    /// Whether the part implements both security states
    /// ([`Security::TrustZone`](super::Security::TrustZone)). Configuration,
    /// set by [`Sys::with_trustzone`]. Implies [`Sys::secure`].
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub tz: bool,
    /// Whether the banked registers above are the **Non-secure** ones: the
    /// PE is in Non-secure state, or Secure software is looking through the
    /// alias at `0xE002E000`. Always `false` without [`Sys::tz`]. See
    /// [`SysBank`].
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub ns: bool,
    /// The banked registers of the security state that is not live.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub bank: SysBank,
    /// Pending bits of the Non-secure instances of the banked exceptions
    /// (HardFault, MemManage, UsageFault, SVCall, PendSV, SysTick), by
    /// exception number. [`Sys::pending`] holds the Secure instances and
    /// everything that is not banked.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub ns_pending: u32,
    /// Active bits of the Non-secure instances of the banked exceptions.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub ns_active: u32,
    /// Priorities of the Non-secure instances of the banked exceptions
    /// (`SHPR1_NS`-`SHPR3_NS`), by exception number.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub ns_priority: [u8; 16],
    /// `NVIC_ITNS`, indexed by exception number like the other bitmaps: a
    /// set bit makes the interrupt target Non-secure state.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub itns: [u32; WORDS],
    /// The `AIRCR` bits that are not banked and belong to Secure state:
    /// `PRIS`, `BFHFNMINS` and `SYSRESETREQS`, at their register positions.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub aircr_s: u32,
    /// `SFSR`.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sfsr: u32,
    /// `SFAR`.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub sfar: u32,
    /// `CPPWR`: the `SU`/`SUS` pairs of the coprocessors the part has.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub cppwr: u32,

    /// Which of `CP0`-`CP7` the SoC attached a coprocessor to, one bit each
    /// (`super::coproc`). It decides which `CPACR` fields exist: the field of
    /// an absent coprocessor is RAZ/WI. Configuration.
    pub cp_mask: u8,

    /// Whether this is an ARMv6-M part's system block: the v6-M register
    /// subset, a read-only `CCR`, 32 external interrupts, PMSAv6. See
    /// `super::v6m`.
    ///
    /// Configuration rather than state, like the `v8m` flag: set once by
    /// [`Sys::with_v6m`] and never written by anything else.
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub v6m: bool,

    /// The Cortex-M7's level-1 memory system — its caches and TCMs — or
    /// `None` on a part without one, where every register of it reads as
    /// zero and `CCR.DC`/`IC` are RAZ/WI (`super::cache`). Configuration,
    /// set by [`Sys::with_l1`].
    pub l1: Option<super::cache::L1>,
    /// The registers that memory system adds: `CSSELR`, `ITCMCR`, `DTCMCR`,
    /// `AHBPCR`, `CACR`, `AHBSCR`, `ABFSR`. Unused without [`Sys::l1`].
    pub l1_regs: super::cache::L1Regs,
}

/// The System Control Space registers that are banked between the two
/// security states (DDI 0553, the "banked between Security states" line of
/// each register description).
///
/// [`Sys`] keeps the registers of the state the PE is in — or, for the
/// length of one access through the `0xE002E000` alias, the Non-secure ones —
/// in its own fields, where every reader that predates the Security
/// Extension already looks, and the other state's in one of these.
/// [`Sys::swap_bank`] exchanges the two. Registers banked "bit by bit" hold
/// only their banked bits here; the rest stay in [`Sys`] whichever state is
/// live.
#[cfg(feature = "cpu-arm-v8m")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)]
pub struct SysBank {
    /// `VTOR`.
    pub vtor: u32,
    /// `AIRCR.PRIGROUP`.
    pub prigroup: u8,
    /// `SCR`: `SLEEPONEXIT` and `SEVONPEND`.
    pub scr: u32,
    /// `CCR`, less `BFHFNMIGN`.
    pub ccr: u32,
    /// `SHCSR`: `MEMFAULTENA` and `USGFAULTENA`.
    pub shcsr: u32,
    /// `CFSR`: `MMFSR` and `UFSR`.
    pub cfsr: u32,
    /// `MMFAR`.
    pub mmfar: u32,
    /// `CPACR`.
    pub cpacr: u32,
    /// `FPCCR`: `ASPEN`, `UFRDY`, `SPLIMVIOL`, `MMRDY`, `THREAD`, `USER`
    /// and `LSPACT`.
    pub fpccr: u32,
    /// `FPCAR`.
    pub fpcar: u32,
    /// `FPDSCR`.
    pub fpdscr: u32,
    /// `SYST_CSR`.
    pub syst_csr: u32,
    /// `SYST_RVR`.
    pub syst_rvr: u32,
    /// `SYST_CVR`.
    pub syst_cvr: u32,
    /// `MPU_CTRL`.
    pub mpu_ctrl: u32,
    /// `MPU_RNR`.
    pub mpu_rnr: u32,
    /// `MPU_RBAR` for each region.
    pub mpu_rbar: [u32; MPU_SLOTS],
    /// `MPU_RLAR` for each region.
    pub mpu_rasr: [u32; MPU_SLOTS],
    /// `MPU_MAIR0` and `MPU_MAIR1`.
    pub mpu_mair: [u32; 2],
}

#[cfg(feature = "cpu-arm-v8m")]
impl SysBank {
    /// All zero: the bank of a part that has no second security state.
    #[must_use]
    pub const fn new() -> SysBank {
        SysBank {
            vtor: 0,
            prigroup: 0,
            scr: 0,
            ccr: 0,
            shcsr: 0,
            cfsr: 0,
            mmfar: 0,
            cpacr: 0,
            fpccr: 0,
            fpcar: 0,
            fpdscr: 0,
            syst_csr: 0,
            syst_rvr: 0,
            syst_cvr: 0,
            mpu_ctrl: 0,
            mpu_rnr: 0,
            mpu_rbar: [0; MPU_SLOTS],
            mpu_rasr: [0; MPU_SLOTS],
            mpu_mair: [0; 2],
        }
    }
}

#[cfg(feature = "cpu-arm-v8m")]
impl Default for SysBank {
    fn default() -> SysBank {
        SysBank::new()
    }
}

/// How many MPU regions a core has unless its configuration says otherwise.
/// Eight is the Cortex-M4 and M7 default.
pub const MPU_REGIONS: usize = 8;

/// The most SAU regions a core can have here. A Cortex-M33 is configured
/// with 0, 4 or 8 (Cortex-M33 TRM, "Security Attribution and Memory
/// Protection"); the architecture's `SAU_TYPE.SREGION` allows more.
pub const SAU_SLOTS: usize = 8;

/// What an IDAU says about an address (DDI 0553, `IDAUCheck`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdauAttr {
    /// Exempt from security attribution: the address has the security of
    /// whatever state the PE is in, and neither the SAU nor an IDAU region
    /// number applies to it.
    Exempt,
    /// Non-secure, so the SAU decides.
    NonSecure,
    /// Secure and Non-secure-callable: the address is NSC unless the SAU
    /// marks it Secure outright.
    SecureNsc,
    /// Secure, whatever the SAU says.
    Secure,
}

/// One row of an IDAU's address decode.
///
/// An address matches when `addr & mask` is within `base..=limit`. The mask
/// is what lets one row describe a decode that ignores address bits — a ROM
/// whose attribution repeats every 32 KiB — and is all-ones for a plain
/// range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IdauRegion {
    /// The address bits the decode looks at.
    pub mask: u32,
    /// First address, after masking.
    pub base: u32,
    /// Last address, after masking.
    pub limit: u32,
    /// The attribution.
    pub attr: IdauAttr,
    /// The region number `TT` reports as `IREGION`, or `None` for a row with
    /// no valid number (`IRVALID` clear).
    pub region: Option<u8>,
}

/// An Implementation Defined Attribution Unit: the SoC's hard-wired half of
/// security attribution, beside the programmable SAU (DDI 0553,
/// "Security attribution").
///
/// A table rather than a callback so that a [`Config`](super::Config) stays
/// plain data. Rows are tried in order and the first match wins; an address
/// no row covers is Non-secure with no region number, which is also the
/// architecture's answer when there is no IDAU at all ([`Idau::NONE`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Idau {
    /// The name the `idau` property selects it by.
    pub name: &'static str,
    /// The decode.
    pub regions: &'static [IdauRegion],
    /// Rows tried **before** [`regions`](Idau::regions) for an instruction
    /// fetch, for an IDAU that answers a fetch differently from a load or
    /// store. Empty when it does not.
    pub fetch: &'static [IdauRegion],
}

impl Idau {
    /// No IDAU: every address is the SAU's to decide.
    pub const NONE: Idau = Idau {
        name: "none",
        regions: &[],
        fetch: &[],
    };

    /// The RP2350's IDAU, as `TT` and a load or store see it (RP2350
    /// datasheet §10.2.2, "IDAU address map", Table 943).
    ///
    /// | Addresses | Attribute | Region |
    /// | --- | --- | --- |
    /// | `0x00000000`-`0x00007DFF`, repeating every 32 KiB to `0x0FFFFFFF` | Exempt | — |
    /// | `0x00007E00`-`0x00007FFF`, likewise | Secure, NSC | 2 |
    /// | `0x40000000`-`0x5FFFFFFF`, `0xD0000000`-`0xDFFFFFFF` | Exempt | — |
    /// | everything else (XIP, SRAM, the undecoded rest) | Non-secure | — |
    ///
    /// Three things in that table need saying. The datasheet makes the part
    /// of the ROM from `0x4300` to `0x7DFF` Non-secure **for instruction
    /// fetch only** and says the load/store query, which is the one `TT`
    /// makes, does not see that region: it is the one row of
    /// [`fetch`](Idau::fetch). The datasheet does not give
    /// the IDAU's region numbers: 2 for the secure-gateway region is what
    /// the RP2350 boot ROM (BSD-3-Clause) requires `TT` to return for it,
    /// and the other rows report no valid number because no source in hand
    /// states one. And the unlisted addresses below `0x10000000` are the
    /// ROM's map mirrored, which is what the mask is for.
    pub const RP2350: Idau = Idau {
        name: "rp2350",
        regions: &[
            IdauRegion {
                mask: 0xf000_7fff,
                base: 0x0000_7e00,
                limit: 0x0000_7fff,
                attr: IdauAttr::SecureNsc,
                region: Some(2),
            },
            IdauRegion {
                mask: 0xf000_0000,
                base: 0,
                limit: 0,
                attr: IdauAttr::Exempt,
                region: None,
            },
            IdauRegion {
                mask: 0xe000_0000,
                base: 0x4000_0000,
                limit: 0x4000_0000,
                attr: IdauAttr::Exempt,
                region: None,
            },
            IdauRegion {
                mask: 0xf000_0000,
                base: 0xd000_0000,
                limit: 0xd000_0000,
                attr: IdauAttr::Exempt,
                region: None,
            },
        ],
        fetch: &[IdauRegion {
            mask: 0xf000_7fff,
            base: 0x0000_4300,
            limit: 0x0000_7dff,
            attr: IdauAttr::NonSecure,
            region: None,
        }],
    };

    /// The STM32U5's IDAU, for a part with `TZEN = 1` (RM0456 Rev 7 §2.2,
    /// Table 3, "Example of memory map security attribution versus SAU
    /// configuration regions", and §3.5.3, Table 8).
    ///
    /// | Addresses | Attribute |
    /// | --- | --- |
    /// | `0x0C000000`-`0x0FFFFFFF` (the flash and system memory's Secure alias) | Secure, NSC |
    /// | `0x30000000`-`0x3FFFFFFF` (the SRAMs' Secure alias) | Secure, NSC |
    /// | `0x50000000`-`0x5FFFFFFF` (the peripherals' Secure alias) | Secure, NSC |
    /// | everything else, external memories included | Non-secure |
    ///
    /// "IDAU: provides a first memory partition as nonsecure or nonsecure
    /// callable attributes": the IDAU itself never makes an address Secure
    /// outright, so the SAU decides between Secure and NSC inside the three
    /// aliases and between everything outside them (Table 8). Bit 28 is what
    /// tells an alias apart below `0x6000_0000`; RM0456 numbers none of the
    /// rows, so `TT` reports `IRVALID` clear for every one of them.
    pub const STM32U5: Idau = Idau {
        name: "stm32u5",
        regions: &[
            IdauRegion {
                mask: 0xffff_ffff,
                base: 0x0c00_0000,
                limit: 0x0fff_ffff,
                attr: IdauAttr::SecureNsc,
                region: None,
            },
            IdauRegion {
                mask: 0xffff_ffff,
                base: 0x3000_0000,
                limit: 0x3fff_ffff,
                attr: IdauAttr::SecureNsc,
                region: None,
            },
            IdauRegion {
                mask: 0xffff_ffff,
                base: 0x5000_0000,
                limit: 0x5fff_ffff,
                attr: IdauAttr::SecureNsc,
                region: None,
            },
        ],
        fetch: &[],
    };

    /// Every IDAU the `idau` property can name.
    pub const ALL: &'static [Idau] = &[Idau::NONE, Idau::RP2350, Idau::STM32U5];

    /// What this IDAU says about `addr`: the attribute, and the region
    /// number if the matching row has a valid one.
    #[must_use]
    pub fn check(&self, addr: u32) -> (IdauAttr, Option<u8>) {
        for row in self.regions {
            let a = addr & row.mask;
            if a >= row.base && a <= row.limit {
                return (row.attr, row.region);
            }
        }
        (IdauAttr::NonSecure, None)
    }

    /// What this IDAU says about an instruction fetch from `addr`: the
    /// [`fetch`](Idau::fetch) rows, then [`check`](Idau::check).
    #[must_use]
    pub fn check_fetch(&self, addr: u32) -> (IdauAttr, Option<u8>) {
        for row in self.fetch {
            let a = addr & row.mask;
            if a >= row.base && a <= row.limit {
                return (row.attr, row.region);
            }
        }
        self.check(addr)
    }
}

/// The most MPU regions a core can have: an Armv8-M MPU implements up to 16
/// per security state (DDI 0553, `MPU_TYPE.DREGION`; the Cortex-M33 and
/// Cortex-M35P are configured with 0, 4, 8, 12 or 16).
pub const MPU_SLOTS: usize = 16;

impl Default for Sys {
    fn default() -> Sys {
        Sys::new(CPUID_CORTEX_M4, 8, MPU_REGIONS as u8)
    }
}

impl Sys {
    /// The register slot a region number `n` (from `RNR`, `RBAR.REGION` or
    /// an alias) selects: only the bits a part with
    /// [`mpu_regions`](Sys::mpu_regions) regions implements are decoded. A
    /// slot at or past the region count (a 12-region part's 12..15) is never
    /// matched.
    #[must_use]
    pub fn mpu_slot(&self, n: usize) -> usize {
        n & (usize::from(self.mpu_regions).next_power_of_two() - 1) & (MPU_SLOTS - 1)
    }
}

impl Sys {
    /// The reset state of the whole block (DDI 0403 B3.2.2's reset column).
    #[must_use]
    pub fn new(cpuid: u32, priority_bits: u8, mpu_regions: u8) -> Sys {
        let mut sys = Sys {
            irq_lines: super::IRQ_LINES as u8,
            enable: [0; WORDS],
            pending: [0; WORDS],
            active: [0; WORDS],
            priority: [0; Exception::COUNT],
            priority_bits: priority_bits.clamp(1, 8),
            vtor: 0,
            vtor_mask: 0xffff_ff80,
            prigroup: 0,
            scr: 0,
            // `STKALIGN` reads as one and is RAO/WI on a Cortex-M4 and M7:
            // eight-byte stack alignment on exception entry is not optional
            // on those parts (Cortex-M4 TRM, "Configuration and Control
            // Register").
            ccr: ccr::STKALIGN,
            shcsr: 0,
            cfsr: 0,
            hfsr: 0,
            mmfar: 0,
            bfar: 0,
            afsr: 0,
            cpacr: 0,
            mvfr: [0; 3],
            fpccr: 0,
            fpcar: 0,
            fpdscr: 0,
            cpuid,
            reset_requested: false,
            syst_csr: 0,
            syst_rvr: 0,
            syst_cvr: 0,
            // NOREF | SKEW.
            syst_calib: SYST_CALIB_UNKNOWN,
            systick_ref_div: 0,
            systick_ref_phase: 0,
            demcr: 0,
            dwt_ctrl: DWT_CTRL_FIXED,
            dwt_cyccnt: 0,
            mpu_ctrl: 0,
            mpu_rnr: 0,
            mpu_rbar: [0; MPU_SLOTS],
            mpu_rasr: [0; MPU_SLOTS],
            mpu_regions: mpu_regions.min(MPU_SLOTS as u8),
            #[cfg(feature = "cpu-arm-v8m")]
            v8m: false,
            #[cfg(feature = "cpu-arm-v8m")]
            mpu_mair: [0; 2],
            #[cfg(feature = "cpu-arm-v8m")]
            secure: false,
            #[cfg(feature = "cpu-arm-v8m")]
            sau_regions: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            idau: Idau::NONE,
            #[cfg(feature = "cpu-arm-v8m")]
            sau_ctrl: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            sau_rnr: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            sau_rbar: [0; SAU_SLOTS],
            #[cfg(feature = "cpu-arm-v8m")]
            sau_rlar: [0; SAU_SLOTS],
            #[cfg(feature = "cpu-arm-v8m")]
            nsacr: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            tz: false,
            #[cfg(feature = "cpu-arm-v8m")]
            ns: false,
            #[cfg(feature = "cpu-arm-v8m")]
            bank: SysBank::new(),
            #[cfg(feature = "cpu-arm-v8m")]
            ns_pending: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            ns_active: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            ns_priority: [0; 16],
            #[cfg(feature = "cpu-arm-v8m")]
            itns: [0; WORDS],
            #[cfg(feature = "cpu-arm-v8m")]
            aircr_s: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            sfsr: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            sfar: 0,
            #[cfg(feature = "cpu-arm-v8m")]
            cppwr: 0,
            cp_mask: 0,
            #[cfg(feature = "cpu-arm-v6m")]
            v6m: false,
            l1: None,
            l1_regs: super::cache::L1Regs::reset(),
        };
        // The exceptions with no enable bit are permanently enabled, so the
        // arbiter never has to special-case them.
        for n in [1u16, 2, 3, 11, 14, 15] {
            sys.set_enable(Exception(n), true);
        }
        sys
    }

    /// The same block on a part that has a floating-point unit.
    ///
    /// `mvfr` is the part's `MVFR0`/`MVFR1`/`MVFR2`, and a non-zero `MVFR0` is
    /// what makes [`Sys::fp_present`] true — one fact rather than two that can
    /// disagree. `FPCCR` comes up with `ASPEN` and `LSPEN` set, which is the
    /// architecture's reset value.
    #[must_use]
    pub fn with_fp(mut self, mvfr: [u32; 3]) -> Sys {
        self.mvfr = mvfr;
        self.fpccr = fpccr::ASPEN | fpccr::LSPEN;
        self
    }

    /// The same block on a Cortex-M7 with this level-1 memory system:
    /// its registers answer, `CCR.DC`/`IC` become writable where the cache
    /// exists, and `CCR.BP` reads as one (DDI 0489, "Configuration and
    /// Control Register": the M7 resets `CCR` to `0x00040200`).
    #[must_use]
    pub fn with_l1(mut self, l1: super::cache::L1) -> Sys {
        self.l1 = Some(l1);
        self.ccr |= super::cache::CCR_BP;
        self
    }

    /// Whether this part has a floating-point unit.
    ///
    /// Without one, `CPACR.CP10`/`CP11` are RAZ/WI and `FPCCR`, `FPCAR` and
    /// `FPDSCR` read as zero — the state a Cortex-M4 without the option is in,
    /// and the state firmware probes for.
    #[must_use]
    #[inline]
    pub const fn fp_present(&self) -> bool {
        self.mvfr[0] != 0
    }

    /// Whether `CPACR` currently grants the caller access to the
    /// floating-point coprocessors.
    ///
    /// `CP10` and `CP11` must be programmed identically or the result is
    /// UNPREDICTABLE; this takes `CP10` as the answer and ignores `CP11`,
    /// which is the choice a part has to make and is stated here rather than
    /// hidden. Access is `0b00` denied, `0b01` privileged only, `0b11` full
    /// (DDI 0403E B3.2.20).
    #[must_use]
    pub const fn fp_enabled(&self, privileged: bool) -> bool {
        if !self.fp_present() {
            return false;
        }
        match (self.cpacr >> 20) & 3 {
            0b01 => privileged,
            0b11 => true,
            _ => false,
        }
    }

    /// The same block with coprocessors attached to the numbers `mask` has
    /// set (`super::coproc`), which makes their `CPACR` fields writable.
    #[must_use]
    pub fn with_coprocessors(mut self, mask: u8) -> Sys {
        self.cp_mask = mask;
        self
    }

    /// The `CPACR` bits this part implements: `CP10`/`CP11` with a
    /// floating-point unit, and two bits for each attached coprocessor.
    /// Every other field is RAZ/WI — a part cannot be told to enable a
    /// coprocessor it does not have (DDI 0403E B3.2.20, DDI 0553 `CPACR`).
    #[must_use]
    pub const fn cpacr_mask(&self) -> u32 {
        let mut mask = if self.fp_present() { 0x00f0_0000 } else { 0 };
        let mut n = 0;
        while n < 8 {
            if self.cp_mask & (1 << n) != 0 {
                mask |= 3 << (2 * n);
            }
            n += 1;
        }
        mask
    }

    /// Whether `CPACR` currently grants the caller access to coprocessor
    /// `cp` (0-7): `0b01` privileged only, `0b11` both, anything else
    /// denied. Always `false` for a number nothing is attached to, whose
    /// field cannot be written.
    #[must_use]
    pub const fn cp_enabled(&self, cp: u8, privileged: bool) -> bool {
        if cp >= 8 || self.cp_mask & (1 << cp) == 0 {
            return false;
        }
        match (self.cpacr >> (2 * cp)) & 3 {
            0b01 => privileged,
            0b11 => true,
            _ => false,
        }
    }

    /// IRQ0 is exception 16. The system exceptions have their own enables
    /// and priorities regardless of how many external lines are present.
    #[inline]
    fn exception_count(&self) -> usize {
        16 + usize::from(self.irq_lines.min(super::IRQ_LINES as u8))
    }

    /// Read one exception's bit out of a bitmap.
    #[inline]
    pub(super) fn get(map: &[u32; WORDS], e: Exception) -> bool {
        let n = e.0 as usize;
        n < Exception::COUNT && map[n / 32] & (1 << (n % 32)) != 0
    }

    /// Write one exception's bit into a bitmap.
    #[inline]
    pub(super) fn set(map: &mut [u32; WORDS], e: Exception, on: bool) {
        let n = e.0 as usize;
        if n >= Exception::COUNT {
            return;
        }
        if on {
            map[n / 32] |= 1 << (n % 32);
        } else {
            map[n / 32] &= !(1 << (n % 32));
        }
    }

    /// Whether the exception's handler may be taken.
    #[must_use]
    pub fn is_enabled(&self, e: Exception) -> bool {
        match e.0 {
            4 => self.shcsr & shcsr::MEMFAULTENA != 0,
            5 => self.shcsr & shcsr::BUSFAULTENA != 0,
            6 => self.shcsr & shcsr::USGFAULTENA != 0,
            #[cfg(feature = "cpu-arm-v8m")]
            7 if self.tz => self.shcsr & shcsr::SECUREFAULTENA != 0,
            _ => Sys::get(&self.enable, e),
        }
    }

    /// Enable or disable an exception.
    pub fn set_enable(&mut self, e: Exception, on: bool) {
        if usize::from(e.0) < self.exception_count() {
            Sys::set(&mut self.enable, e, on);
        }
    }

    /// Whether the exception is waiting to run.
    #[must_use]
    pub fn is_pending(&self, e: Exception) -> bool {
        Sys::get(&self.pending, e)
    }

    /// Make an exception pending, or take that back.
    pub fn set_pending(&mut self, e: Exception, on: bool) {
        if usize::from(e.0) < self.exception_count() {
            Sys::set(&mut self.pending, e, on);
        }
    }

    /// Whether the exception's handler is on the stack.
    #[must_use]
    pub fn is_active(&self, e: Exception) -> bool {
        Sys::get(&self.active, e)
    }

    /// Mark an exception's handler active or finished.
    pub fn set_active(&mut self, e: Exception, on: bool) {
        if usize::from(e.0) < self.exception_count() {
            Sys::set(&mut self.active, e, on);
        }
    }

    /// Whether any exception at all is active.
    #[must_use]
    pub fn any_active(&self) -> bool {
        #[cfg(feature = "cpu-arm-v8m")]
        if self.ns_active != 0 {
            return true;
        }
        self.active.iter().any(|w| *w != 0)
    }

    /// How many exceptions are active. `ICSR.RETTOBASE` is "exactly one".
    #[must_use]
    pub fn active_count(&self) -> u32 {
        let n: u32 = self.active.iter().map(|w| w.count_ones()).sum();
        #[cfg(feature = "cpu-arm-v8m")]
        let n = n + self.ns_active.count_ones();
        n
    }

    /// The mask that drops a priority's sub-priority bits.
    ///
    /// `PRIGROUP` names the *last* sub-priority bit, so a `PRIGROUP` of *n*
    /// makes bits `[n:0]` sub-priority and bits `[7:n+1]` group priority
    /// (DDI 0403 B1.5.4). A `PRIGROUP` of seven leaves one group bit.
    #[must_use]
    pub const fn group_mask(&self) -> u8 {
        let sub_bits = (self.prigroup as u32) + 1;
        if sub_bits >= 8 { 0 } else { (!0u8) << sub_bits }
    }

    /// An exception's priority, as a signed value where lower wins.
    ///
    /// Reset, NMI and HardFault are architecturally −3, −2 and −1 and have no
    /// priority register. Everything else is its eight-bit priority with the
    /// sub-priority bits masked off, because preemption compares group
    /// priorities only.
    #[must_use]
    pub fn priority_of(&self, e: Exception) -> i32 {
        match e.0 {
            1 => -3,
            2 => -2,
            3 => -1,
            _ => i32::from(
                self.priority[(e.0 as usize) & (Exception::COUNT - 1)] & self.group_mask(),
            ),
        }
    }

    /// The priority a write to a priority register actually stores.
    ///
    /// Only the top [`Sys::priority_bits`] bits are implemented; the rest
    /// read as zero, which is how CMSIS discovers the number at run time.
    #[must_use]
    pub const fn quantize_priority(&self, value: u8) -> u8 {
        let drop = 8 - self.priority_bits;
        if drop >= 8 {
            0
        } else {
            (value >> drop) << drop
        }
    }

    /// The highest-priority pending, enabled exception, if any, with its
    /// *group* priority — the value preemption compares.
    ///
    /// Within a group the sub-priority decides (DDI 0403E.b B1.5.4, "Priority
    /// grouping": "If multiple pending exceptions have the same group
    /// priority, the exception processing logic uses the subpriority field to
    /// resolve priority within the group"), and what is still tied goes to
    /// the lowest exception number ("When multiple pending exceptions have
    /// the same priority number, the exception with the lowest exception
    /// number takes precedence").
    #[must_use]
    #[inline]
    pub fn highest_pending(&self) -> Option<(Exception, i32)> {
        // Asked before every instruction, and nearly every time the answer
        // is that nothing can be taken: a pass over the bitmaps rather than
        // a walk of the pending bits.
        //
        // *Nothing pending* is not the whole of that case. A level-sensitive
        // input that is asserted pends its interrupt whether or not the
        // interrupt is enabled (`Exec::merge_external`), and a peripheral
        // whose line idles high, or one firmware polls instead of enabling,
        // stays pending for the whole run; the walk below then visited it
        // before every instruction to find it disabled. Measured on an
        // RP2350 under pico-sdk, that was two thirds of the host time of a
        // board with both cores asleep and a quarter of one computing
        // (`benches/rp2350_realtime.rs`). So the test is
        // *pending and able to be enabled*, which is what the walk tests bit
        // by bit: [`Sys::is_enabled`] is the `enable` bitmap for everything
        // but the three configurable faults, whose enables are in `SHCSR`,
        // and those are let through here to be asked properly.
        let mut live = self.pending[0] & (self.enable[0] | FAULTS_IN_SHCSR);
        for (pending, enable) in self.pending.iter().zip(&self.enable).skip(1) {
            live |= pending & enable;
        }
        // The Non-secure instances of the banked exceptions: zero on every
        // part without both security states.
        #[cfg(feature = "cpu-arm-v8m")]
        {
            live |= self.ns_pending;
        }
        if live == 0 {
            return None;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.tz {
            return self.candidate().map(|c| (c.exc, c.priority));
        }
        self.highest_of_pending()
    }

    /// [`Sys::highest_pending`] with at least one bit pending.
    fn highest_of_pending(&self) -> Option<(Exception, i32)> {
        // The whole priority value orders both fields at once: the group
        // priority is its high bits and the sub-priority its low ones.
        let mut best: Option<(Exception, i32, i32)> = None;
        for (word_index, word) in self.pending.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let e = Exception((word_index * 32 + bit as usize) as u16);
                if !self.is_enabled(e) {
                    continue;
                }
                let group = self.priority_of(e);
                let whole = if group < 0 {
                    group
                } else {
                    i32::from(self.priority[(e.0 as usize) & (Exception::COUNT - 1)])
                };
                match best {
                    Some((_, _, bw)) if bw <= whole => {}
                    _ => best = Some((e, group, whole)),
                }
            }
        }
        best.map(|(e, group, _)| (e, group))
    }

    /// The lowest priority among the active exceptions, which is the priority
    /// the processor is currently executing at before the masks are applied.
    #[must_use]
    pub fn active_priority(&self) -> i32 {
        #[cfg(feature = "cpu-arm-v8m")]
        if self.tz {
            return self.raw_priority_tz();
        }
        let mut prio = 256;
        for (word_index, word) in self.active.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let e = Exception((word_index * 32 + bit as usize) as u16);
                let p = self.priority_of(e);
                if p < prio {
                    prio = p;
                }
            }
        }
        prio
    }

    /// The `ICSR.VECTPENDING` field: the pending exception that would be
    /// taken next, or zero.
    #[must_use]
    pub fn vect_pending(&self) -> u32 {
        self.highest_pending().map_or(0, |(e, _)| u32::from(e.0))
    }
}

// ---------------------------------------------------------------------------
// The register map
// ---------------------------------------------------------------------------

/// `DEMCR.TRCENA`: the trace block's master enable (DDI 0403 C1.6.5).
///
/// Nothing else in `DEMCR` is implemented — there is no halting debug, no
/// vector catch and no debug monitor — so it is the only writable bit.
pub const DEMCR_TRCENA: u32 = 1 << 24;

/// `DWT_CTRL.CYCCNTENA`: the cycle counter runs (DDI 0403 C1.8.7).
pub const DWT_CTRL_CYCCNTENA: u32 = 1 << 0;

/// The read-only part of `DWT_CTRL`: what this DWT does and does not have.
///
/// `NUMCOMP` (bits 31:28) zero — no comparators, so no watchpoints and no
/// `PC` sampling packets. `NOTRCPKT` (27) and `NOEXTTRIG` (26) set — there is
/// no trace port and no cross-trigger. `NOPRFCNT` (24) set — `DWT_CPICNT`
/// through `DWT_FOLDCNT` are not implemented and read as zero, and this bit
/// is how software tells that apart from "implemented and idle". `NOCYCCNT`
/// (25) is deliberately **clear**: the cycle counter is the one thing here
/// that is real.
pub const DWT_CTRL_FIXED: u32 = (1 << 27) | (1 << 26) | (1 << 24);

/// `DWT_CTRL`.
pub const DWT_CTRL: u32 = 0xe000_1000;
/// `DWT_CYCCNT`.
pub const DWT_CYCCNT: u32 = 0xe000_1004;
/// `DWT_PCSR`, the program counter sample register.
pub const DWT_PCSR: u32 = 0xe000_101c;
/// `DEMCR`.
pub const DEMCR: u32 = 0xe000_edfc;

// ---------------------------------------------------------------------------
// Bit-banding
// ---------------------------------------------------------------------------

/// Base of the SRAM bit-band region: the low megabyte of the SRAM map.
pub const SRAM_BITBAND_BASE: u32 = 0x2000_0000;
/// Base of the SRAM bit-band alias: thirty-two megabytes at `0x22000000`.
pub const SRAM_BITBAND_ALIAS: u32 = 0x2200_0000;
/// Base of the peripheral bit-band region: the low megabyte of the
/// peripheral map.
pub const PERIPH_BITBAND_BASE: u32 = 0x4000_0000;
/// Base of the peripheral bit-band alias: thirty-two megabytes at
/// `0x42000000`.
pub const PERIPH_BITBAND_ALIAS: u32 = 0x4200_0000;
/// How much of the underlying map one alias window covers: one megabyte.
pub const BITBAND_REGION_LEN: u32 = 0x0010_0000;
/// How much address space one alias window occupies: thirty-two bytes of
/// alias per byte of region, so thirty-two megabytes.
pub const BITBAND_ALIAS_LEN: u32 = BITBAND_REGION_LEN * 32;

/// Where a bit-band alias address points.
///
/// The architecture states the mapping in bytes and bits-within-a-byte —
/// `bit_word_offset = (byte_offset × 32) + (bit_number × 4)` — and this is
/// that relation read backwards, so `bit` is always `0..=7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitBand {
    /// Address of the byte in the bit-band region that holds the bit.
    pub byte: u32,
    /// Which bit of that byte, counting from the least significant.
    pub bit: u32,
}

/// The bit a bit-band alias address names, or `None` if `addr` is not inside
/// either alias window.
///
/// This is pure address arithmetic and says nothing about whether the part
/// *has* the alias — [`Config::bit_band`](super::Config::bit_band) decides
/// that, and a Cortex-M7 answers `None` by never asking.
#[must_use]
pub const fn bit_band_target(addr: u32) -> Option<BitBand> {
    let (alias, region) =
        if addr >= SRAM_BITBAND_ALIAS && addr - SRAM_BITBAND_ALIAS < BITBAND_ALIAS_LEN {
            (SRAM_BITBAND_ALIAS, SRAM_BITBAND_BASE)
        } else if addr >= PERIPH_BITBAND_ALIAS && addr - PERIPH_BITBAND_ALIAS < BITBAND_ALIAS_LEN {
            (PERIPH_BITBAND_ALIAS, PERIPH_BITBAND_BASE)
        } else {
            return None;
        };
    let offset = addr - alias;
    Some(BitBand {
        byte: region + offset / 32,
        // Bits [4:2] of the offset. Bits [1:0] are ignored, which is what
        // makes a byte or halfword access to the alias name the same bit as
        // the word access containing it.
        bit: (offset % 32) / 4,
    })
}

/// The two alias windows as `rsemu-core` describes them
/// ([`rsemu_core::bitband`]): what a core that decodes them publishes under
/// the core-owned [`ExportId::BIT_BAND`](rsemu_core::device::ExportId::BIT_BAND),
/// so that a debugger holding a `dyn Device` can ask
/// [`BitBands::of`](rsemu_core::bitband::BitBands::of) without naming this crate. The same windows as
/// [`BitBanding::WINDOWS`], a megabyte each.
pub const BIT_BANDS: rsemu_core::bitband::BitBands = {
    use rsemu_core::bitband::{BitBandWindow, BitBands};
    let sram = BitBandWindow::new(
        SRAM_BITBAND_BASE as u64,
        SRAM_BITBAND_ALIAS as u64,
        BITBAND_REGION_LEN as u64,
    );
    let periph = BitBandWindow::new(
        PERIPH_BITBAND_BASE as u64,
        PERIPH_BITBAND_ALIAS as u64,
        BITBAND_REGION_LEN as u64,
    );
    // Checked when the constant is evaluated: the two standard windows are
    // well formed and do not collide.
    match (sram, periph) {
        (Some(sram), Some(periph)) => match BitBands::new(&[sram, periph]) {
            Some(bands) => bands,
            None => panic!("the bit-band windows collide"),
        },
        _ => panic!("a bit-band window is malformed"),
    }
};

/// That a core decodes the bit-band alias windows, and where they are.
///
/// What an [`ArmV7m`](super::ArmV7m) built from a part that has the windows
/// publishes as [`BIT_BAND`](super::BIT_BAND), and what
/// [`ArmV7m::bit_banding`](super::ArmV7m::bit_banding) returns; the same
/// core publishes the same windows as an `rsemu-core`
/// [`BitBands`](rsemu_core::bitband::BitBands) ([`BIT_BANDS`]) under the core-owned id, which is the one a
/// consumer independent of this crate asks for. A part
/// without them publishes nothing, so *having one of these* is the answer to
/// "does this core bit-band", and its methods are the arithmetic for a
/// consumer that would rather not carry the address map itself. A debugger
/// is the consumer it exists for: the core reports an access through an
/// alias at the alias address, and a watchpoint on the byte behind it has to
/// be armed on, and reported back from, the alias words.
///
/// The alias is decoded by the core before the bus is reached, which is why
/// only the core can say whether it is there: on a Cortex-M7, an ARMv6-M or
/// an Armv8-M part the same addresses are ordinary bus addresses, and an SoC
/// may have a peripheral at them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct BitBanding {}

impl BitBanding {
    /// The two windows as `(region, alias)` base addresses: a megabyte of
    /// SRAM and a megabyte of peripherals ([`BITBAND_REGION_LEN`]), each bit
    /// of which is a word of its thirty-two megabyte alias
    /// ([`BITBAND_ALIAS_LEN`]).
    pub const WINDOWS: [(u32, u32); 2] = [
        (SRAM_BITBAND_BASE, SRAM_BITBAND_ALIAS),
        (PERIPH_BITBAND_BASE, PERIPH_BITBAND_ALIAS),
    ];

    pub(super) const fn new() -> BitBanding {
        BitBanding {}
    }

    /// These windows in `rsemu-core`'s spelling: [`BIT_BANDS`], which is
    /// what the core publishes under
    /// [`ExportId::BIT_BAND`](rsemu_core::device::ExportId::BIT_BAND) and
    /// what a consumer that names no CPU family reads.
    #[must_use]
    pub const fn to_core(&self) -> rsemu_core::bitband::BitBands {
        BIT_BANDS
    }

    /// The byte and bit an alias address names, or `None` outside both
    /// alias windows: [`bit_band_target`].
    ///
    /// The word the core reads and writes back to change the bit is the
    /// aligned one holding that byte, `byte & !3`, and the bit's position in
    /// it on a little-endian part is `(byte & 3) * 8 + bit`.
    #[must_use]
    pub const fn target(&self, alias: u32) -> Option<BitBand> {
        bit_band_target(alias)
    }

    /// The alias word for bit `bit` (0 to 7) of the byte at `byte`, or
    /// `None` if the byte is in neither bit-band region or the bit is not
    /// one a byte has. The inverse of [`target`](BitBanding::target).
    #[must_use]
    pub const fn alias(&self, byte: u32, bit: u32) -> Option<u32> {
        if bit > 7 {
            return None;
        }
        let mut i = 0;
        while i < Self::WINDOWS.len() {
            let (region, alias) = Self::WINDOWS[i];
            if byte >= region && byte - region < BITBAND_REGION_LEN {
                return Some(alias + (byte - region) * 32 + bit * 4);
            }
            i += 1;
        }
        None
    }

    /// The alias words of every bit of the bytes `first..=last`, as inclusive
    /// address ranges: at most one a window, `None` where the bytes miss the
    /// window's region. What a watchpoint over those bytes also has to
    /// cover.
    #[must_use]
    pub const fn alias_spans(&self, first: u32, last: u32) -> [Option<(u32, u32)>; 2] {
        let mut spans = [None; 2];
        let mut i = 0;
        while i < Self::WINDOWS.len() {
            let (region, alias) = Self::WINDOWS[i];
            let lo = if first > region { first } else { region };
            let end = region + (BITBAND_REGION_LEN - 1);
            let hi = if last < end { last } else { end };
            if lo <= hi {
                spans[i] = Some((alias + (lo - region) * 32, alias + (hi - region) * 32 + 31));
            }
            i += 1;
        }
        spans
    }
}

/// Base of the private peripheral bus.
pub const PPB_BASE: u32 = 0xe000_0000;
/// One byte past the private peripheral bus.
pub const PPB_END: u32 = 0xe010_0000;

/// Whether an address is inside the private peripheral bus.
#[inline]
#[must_use]
pub const fn in_ppb(addr: u32) -> bool {
    addr >= PPB_BASE && addr < PPB_END
}

/// The first address of System space, `address<31:29> == '111'`: the PPB
/// and the vendor system region, execute-never under any MPU configuration
/// (DDI 0403E.d B3.1 and B3.5.3; DDI 0553A.k `MPUCheck`).
pub const SYSTEM_SPACE: u32 = 0xe000_0000;

/// Whether the default memory map makes `addr` execute-never: the
/// Peripheral region, `0x40000000`-`0x5FFFFFFF`, and everything from
/// `0xA0000000` up — the two Device regions and the System region
/// (DDI 0403E B3.1, Table B3-1; DDI 0419E B3.1 has the same map). An
/// instruction fetch from one is a MemManage fault, `IACCVIOL`, whether
/// the default map applies because the MPU is off or because it is the
/// `PRIVDEFENA` background region (DDI 0403E B3.5.1).
#[inline]
#[must_use]
pub const fn default_map_xn(addr: u32) -> bool {
    (addr >= 0x4000_0000 && addr < 0x6000_0000) || addr >= 0xa000_0000
}

/// First address of the **vendor** window of the external PPB.
///
/// DDI 0403 B3.1 Table B3-1 divides `0xE0000000`–`0xE00FFFFF` in two. The
/// *internal* half below `0xE0040000` is the architecture's own — ITM, DWT,
/// FPB, SCS — and belongs to the processor. Above it sit the TPIU at
/// `0xE0040000` and the ETM at `0xE0041000`, the ROM table at `0xE00FF000`,
/// and between those a window the architecture leaves **implementation
/// defined**. That window is where a silicon vendor puts its own debug block,
/// and an STM32's `DBGMCU` is at `0xE0042000` precisely because of this line
/// in the table.
pub const VENDOR_PPB_BASE: u32 = 0xe004_2000;

/// One byte past the vendor window: the CoreSight ROM table starts here.
pub const VENDOR_PPB_END: u32 = 0xe00f_f000;

/// Whether an address is in the part of the PPB the **board** decodes.
///
/// Everywhere else in the PPB the processor answers, and it wins over anything
/// a machine file maps — that is what *private* means. Here it does not: the
/// architecture defines nothing at these addresses, so the access goes to the
/// address space like any other, and a board with no debug block there faults
/// rather than reading a helpful zero. A wrong `DBGMCU` base is then a bus
/// fault instead of a register file that silently reads back nothing.
#[inline]
#[must_use]
pub const fn in_vendor_ppb(addr: u32) -> bool {
    addr >= VENDOR_PPB_BASE && addr < VENDOR_PPB_END
}

impl Sys {
    /// Read a word from the private peripheral bus.
    ///
    /// `debug` suppresses the side effects a read otherwise has —
    /// `SYST_CSR.COUNTFLAG` clears when it is read, and a debugger's
    /// register window must not be what clears it (`ROADMAP.md` §15,
    /// invariant 5).
    ///
    /// Returns `None` for an address this core does not implement, which the
    /// caller turns into a bus fault. Everything the *architecture* defines
    /// but this core does not implement — DWT, ITM, FPB, TPIU — reads as
    /// zero instead, because firmware probes those and a fault would be a
    /// worse answer than "not present".
    #[must_use]
    #[allow(clippy::too_many_lines)] // One arm per register; splitting hides the map.
    pub fn read_word(&mut self, addr: u32, debug: bool) -> Option<u32> {
        let word = addr & !3;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.tz
            && let Some(value) = self.read_word_tz(word)
        {
            return Some(value);
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.v8m
            && let Some(value) = self.read_word_v8m(word)
        {
            return Some(value);
        }
        #[cfg(feature = "cpu-arm-v6m")]
        if self.v6m
            && let Some(value) = self.read_word_v6m(word)
        {
            return Some(value);
        }
        if self.l1.is_some()
            && let Some(value) = self.read_word_l1(word)
        {
            return Some(value);
        }
        Some(match word {
            // SysTick.
            SYST_CSR => {
                let v = self.syst_csr;
                if !debug {
                    // COUNTFLAG reads as one once and then clears.
                    self.syst_csr &= !(1 << 16);
                }
                v
            }
            0xe000_e014 => self.syst_rvr,
            0xe000_e018 => self.syst_cvr,
            0xe000_e01c => self.syst_calib,

            // NVIC. Every one of these five blocks is eight words wide and
            // indexed by exception number minus sixteen.
            0xe000_e100..=0xe000_e11c => self.irq_word(&self.enable, word - 0xe000_e100),
            0xe000_e180..=0xe000_e19c => self.irq_word(&self.enable, word - 0xe000_e180),
            0xe000_e200..=0xe000_e21c => self.irq_word(&self.pending, word - 0xe000_e200),
            0xe000_e280..=0xe000_e29c => self.irq_word(&self.pending, word - 0xe000_e280),
            0xe000_e300..=0xe000_e31c => self.irq_word(&self.active, word - 0xe000_e300),
            0xe000_e400..=0xe000_e4ec => {
                let first = 16 + (word - 0xe000_e400);
                let mut v = 0;
                for k in 0..4 {
                    let n = (first + k) as usize;
                    if n < self.exception_count() {
                        v |= u32::from(self.priority[n]) << (8 * k);
                    }
                }
                v
            }

            // SCB.
            0xe000_ed00 => self.cpuid,
            0xe000_ed04 => self.icsr(),
            0xe000_ed08 => self.vtor,
            0xe000_ed0c => 0xfa05_0000 | (u32::from(self.prigroup) << 8),
            0xe000_ed10 => self.scr,
            0xe000_ed14 => self.ccr,
            0xe000_ed18..=0xe000_ed20 => {
                let first = 4 + (word - 0xe000_ed18);
                let mut v = 0;
                for k in 0..4 {
                    v |= u32::from(self.priority[(first + k) as usize]) << (8 * k);
                }
                v
            }
            0xe000_ed24 => self.shcsr_read(),
            0xe000_ed28 => self.cfsr,
            0xe000_ed2c => self.hfsr,
            // DFSR: no debug unit, so nothing ever sets it.
            0xe000_ed30 => 0,
            0xe000_ed34 => self.mmfar,
            0xe000_ed38 => self.bfar,
            0xe000_ed3c => self.afsr,
            0xe000_ed88 => self.cpacr,

            // The floating-point block. All six read as zero on a part with
            // no FPU, which is how firmware discovers there is none.
            0xe000_ef34 => self.fpccr,
            0xe000_ef38 => self.fpcar,
            0xe000_ef3c => self.fpdscr,
            0xe000_ef40 => self.mvfr[0],
            0xe000_ef44 => self.mvfr[1],
            0xe000_ef48 => self.mvfr[2],

            // MPU.
            0xe000_ed90 => u32::from(self.mpu_regions) << 8,
            0xe000_ed94 => self.mpu_ctrl,
            0xe000_ed98 => self.mpu_rnr,
            0xe000_ed9c | 0xe000_eda4 | 0xe000_edac | 0xe000_edb4 => {
                let n = self.mpu_slot(self.mpu_rnr as usize);
                self.mpu_rbar[n]
            }
            0xe000_eda0 | 0xe000_eda8 | 0xe000_edb0 | 0xe000_edb8 => {
                let n = self.mpu_slot(self.mpu_rnr as usize);
                self.mpu_rasr[n]
            }

            // STIR is write-only; a read returns zero rather than faulting.
            0xe000_ef00 => 0,

            // The debug block. Only `DEMCR.TRCENA` is implemented; `DHCSR`,
            // `DCRSR` and `DCRDR` fall through to the catch-all below and
            // read as zero, which is what "no halting debug" looks like from
            // the inside.
            DEMCR => self.demcr,

            // The DWT. `DWT_PCSR` is not here because its value is not in
            // `Sys` — the core intercepts it on the way past, because the
            // only thing that knows the program counter is the core.
            DWT_CTRL => self.dwt_ctrl,
            DWT_CYCCNT => self.dwt_cyccnt,

            // Everything else inside the PPB: the ID and feature registers,
            // the DWT's unimplemented profile counters and comparators, and
            // the ITM, FPB and TPIU blocks this core does not implement.
            _ if in_ppb(word) => 0,
            _ => return None,
        })
    }

    /// Write a word to the private peripheral bus.
    ///
    /// Returns `false` for an address this core does not implement.
    #[allow(clippy::too_many_lines)] // One arm per register; splitting hides the map.
    pub fn write_word(&mut self, addr: u32, value: u32) -> bool {
        let word = addr & !3;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.tz && self.write_word_tz(word, value) {
            return true;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if self.v8m && self.write_word_v8m(word, value) {
            return true;
        }
        #[cfg(feature = "cpu-arm-v6m")]
        if self.v6m && self.write_word_v6m(word, value) {
            return true;
        }
        if self.l1.is_some() && self.write_word_l1(word, value) {
            return true;
        }
        match word {
            SYST_CSR => {
                // COUNTFLAG is read-only.
                self.syst_csr = (self.syst_csr & (1 << 16)) | (value & 0x7);
            }
            0xe000_e014 => self.syst_rvr = value & 0x00ff_ffff,
            0xe000_e018 => {
                // A write of any value clears the counter *and* COUNTFLAG.
                self.syst_cvr = 0;
                self.syst_csr &= !(1 << 16);
            }
            0xe000_e01c => {}

            0xe000_e100..=0xe000_e11c => self.irq_set(Bitmap::Enable, word - 0xe000_e100, value),
            0xe000_e180..=0xe000_e19c => self.irq_clear(Bitmap::Enable, word - 0xe000_e180, value),
            0xe000_e200..=0xe000_e21c => self.irq_set(Bitmap::Pending, word - 0xe000_e200, value),
            0xe000_e280..=0xe000_e29c => self.irq_clear(Bitmap::Pending, word - 0xe000_e280, value),
            // IABR is read-only.
            0xe000_e300..=0xe000_e31c => {}
            0xe000_e400..=0xe000_e4ec => {
                let first = 16 + (word - 0xe000_e400);
                for k in 0..4 {
                    let n = (first + k) as usize;
                    if n < self.exception_count() {
                        self.priority[n] = self.quantize_priority((value >> (8 * k)) as u8);
                    }
                }
            }

            0xe000_ed00 => {}
            0xe000_ed04 => {
                // ICSR's writable bits are the four pend/clear controls.
                if value & (1 << 31) != 0 {
                    self.set_pending(Exception::NMI, true);
                }
                if value & (1 << 28) != 0 {
                    self.set_pending(Exception::PEND_SV, true);
                }
                if value & (1 << 27) != 0 {
                    self.set_pending(Exception::PEND_SV, false);
                }
                if value & (1 << 26) != 0 {
                    self.set_pending(Exception::SYSTICK, true);
                }
                if value & (1 << 25) != 0 {
                    self.set_pending(Exception::SYSTICK, false);
                }
            }
            // The vector table is at least 32 words and must be aligned to
            // its own size rounded up to a power of two; the architecture
            // makes bits [6:0] read as zero.
            0xe000_ed08 => self.vtor = value & self.vtor_mask,
            0xe000_ed0c => {
                // Every write needs the key in the top half, or it is
                // ignored entirely (DDI 0403 B3.2.6).
                if value >> 16 != 0x05fa {
                    return true;
                }
                self.prigroup = ((value >> 8) & 7) as u8;
                if value & (1 << 2) != 0 {
                    self.reset_requested = true;
                }
                if value & (1 << 1) != 0 {
                    // VECTCLRACTIVE: clear every active bit. Deprecated, and
                    // only meaningful to a debugger, but cheap to honour.
                    self.active = [0; WORDS];
                }
            }
            0xe000_ed10 => self.scr = value & 0x1e,
            // STKALIGN is RAO/WI on this part; the rest are writable.
            // So are a Cortex-M7's `DC` and `IC`, and its `BP` is RAO.
            0xe000_ed14 => {
                self.ccr = (value & (0x0000_031b | self.ccr_l1_writable()))
                    | ccr::STKALIGN
                    | self.ccr_l1_fixed();
            }
            0xe000_ed18..=0xe000_ed20 => {
                let first = 4 + (word - 0xe000_ed18);
                for k in 0..4 {
                    let n = (first + k) as usize;
                    self.priority[n] = self.quantize_priority((value >> (8 * k)) as u8);
                }
            }
            0xe000_ed24 => {
                self.shcsr = value & (shcsr::MEMFAULTENA | shcsr::BUSFAULTENA | shcsr::USGFAULTENA);
                // The active bits are read/write as well (DDI 0403E B3.2.13):
                // an RTOS that switches context by hand rewrites them, and a
                // write of zero ends the activation the bit records. The
                // architecture warns that doing so without fixing up the
                // stacked state can fault later, which is the guest's affair.
                for (bit, e) in [
                    (0, Exception::MEM_MANAGE),
                    (1, Exception::BUS_FAULT),
                    (3, Exception::USAGE_FAULT),
                    (7, Exception::SVCALL),
                    (8, Exception::DEBUG_MONITOR),
                    (10, Exception::PEND_SV),
                    (11, Exception::SYSTICK),
                ] {
                    self.set_active(e, value & (1 << bit) != 0);
                }
                // The pended bits are writable too, and are how a debugger
                // injects a fault.
                self.set_pending(Exception::USAGE_FAULT, value & (1 << 12) != 0);
                self.set_pending(Exception::MEM_MANAGE, value & (1 << 13) != 0);
                self.set_pending(Exception::BUS_FAULT, value & (1 << 14) != 0);
                self.set_pending(Exception::SVCALL, value & (1 << 15) != 0);
            }
            // The fault status registers are write-one-to-clear.
            0xe000_ed28 => self.cfsr &= !value,
            0xe000_ed2c => self.hfsr &= !value,
            0xe000_ed30 => {}
            0xe000_ed34 => self.mmfar = value,
            0xe000_ed38 => self.bfar = value,
            0xe000_ed3c => self.afsr = value,
            // `CPACR.CP10`/`CP11`, and the field of each coprocessor the SoC
            // attached. The rest are RAZ/WI: a part with no coprocessor
            // cannot be told to enable one.
            0xe000_ed88 => self.cpacr = value & self.cpacr_mask(),

            // The floating-point block, write-ignored without an FPU.
            0xe000_ef34 if self.fp_present() => self.fpccr = value & fpccr::WRITABLE,
            // `FPCAR` is an eight-byte-aligned address; the low three bits
            // are RES0.
            0xe000_ef38 if self.fp_present() => self.fpcar = value & !7,
            0xe000_ef3c if self.fp_present() => self.fpdscr = value & FPDSCR_WRITABLE,
            // `MVFR0`-`MVFR2` are read-only feature registers.
            0xe000_ef34..=0xe000_ef48 => {}

            0xe000_ed90 => {}
            0xe000_ed94..=0xe000_edb8 if self.mpu_regions == 0 => {}
            0xe000_ed94 => self.mpu_ctrl = value & 0x7,
            0xe000_ed98 => self.mpu_rnr = value & 0xff,
            0xe000_ed9c | 0xe000_eda4 | 0xe000_edac | 0xe000_edb4 => {
                // `VALID` makes the write select a region as well as set it,
                // which is what lets firmware program eight regions without
                // touching RNR between them.
                let n = if value & (1 << 4) != 0 {
                    let n = self.mpu_slot((value & 0xf) as usize);
                    self.mpu_rnr = n as u32;
                    n
                } else {
                    self.mpu_slot(self.mpu_rnr as usize)
                };
                self.mpu_rbar[n] = (value & !0x1f) | (n as u32);
            }
            0xe000_eda0 | 0xe000_eda8 | 0xe000_edb0 | 0xe000_edb8 => {
                let n = self.mpu_slot(self.mpu_rnr as usize);
                self.mpu_rasr[n] = value;
            }

            0xe000_ef00 => {
                let n = (value & 0x1ff) as u16;
                if usize::from(n) + 16 < Exception::COUNT {
                    self.set_pending(Exception(n + 16), true);
                }
            }

            // `TRCENA` and nothing else: a write that tries to arm vector
            // catch or the debug monitor is dropped rather than remembered,
            // so a read never claims a facility that is not there.
            DEMCR => self.demcr = value & DEMCR_TRCENA,

            // The DWT is behind `TRCENA`. DDI 0403 C1.6.5 makes the trace
            // block's registers unavailable while it is clear, which is why
            // every vendor HAL sets it *before* touching `DWT_CTRL` — and
            // honouring it here is what turns firmware that forgot into a
            // visible zero rather than a counter that mysteriously works.
            DWT_CTRL if self.demcr & DEMCR_TRCENA != 0 => {
                self.dwt_ctrl = DWT_CTRL_FIXED | (value & DWT_CTRL_CYCCNTENA);
            }
            // Software writes zero here to restart a measurement; any other
            // value is equally legal and the counter continues from it.
            DWT_CYCCNT if self.demcr & DEMCR_TRCENA != 0 => self.dwt_cyccnt = value,
            DWT_CTRL | DWT_CYCCNT => {}

            _ if in_ppb(word) => {}
            _ => return false,
        }
        true
    }

    /// Whether `DWT_CYCCNT` is counting: both `DEMCR.TRCENA` and
    /// `DWT_CTRL.CYCCNTENA`, which is the pair firmware sets in that order.
    #[inline]
    #[must_use]
    pub const fn cyccnt_enabled(&self) -> bool {
        self.demcr & DEMCR_TRCENA != 0 && self.dwt_ctrl & DWT_CTRL_CYCCNTENA != 0
    }

    /// Whether nothing the processor's own clock drives is counting:
    /// `DWT_CYCCNT` is off and so is SysTick — both of them, on a part with
    /// two. Then [`Sys::tick_cyccnt`], [`Sys::tick_systick`] and the other
    /// security state's timer each return having done nothing, since each
    /// tests its own enable bit first, and a step need call none of them.
    #[inline]
    #[must_use]
    pub const fn counters_off(&self) -> bool {
        #[cfg(feature = "cpu-arm-v8m")]
        let other = self.bank.syst_csr;
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let other = 0;
        (self.syst_csr | other) & 1 == 0 && self.dwt_ctrl & DWT_CTRL_CYCCNTENA == 0
    }

    /// Advance `DWT_CYCCNT` by `ticks` processor clocks.
    ///
    /// The same tick [`Sys::tick_systick`] counts, charged per access through
    /// the bus by the core — not a second clock, and not a post-hoc table of
    /// instruction lengths. It wraps at 2³², which is the whole basis of the
    /// `now - start < n` idiom the counter exists for.
    pub fn tick_cyccnt(&mut self, ticks: u64) {
        if !self.cyccnt_enabled() {
            return;
        }
        self.dwt_cyccnt = self.dwt_cyccnt.wrapping_add((ticks & 0xffff_ffff) as u32);
    }

    /// One word of an NVIC bitmap, shifted so bit zero is external interrupt
    /// `32 * index`.
    pub(super) fn irq_word(&self, map: &[u32; WORDS], offset: u32) -> u32 {
        let first = 16 + (offset / 4) * 32;
        let mut v = 0u32;
        for k in 0..32u32 {
            let n = (first + k) as usize;
            if n < self.exception_count() && map[n / 32] & (1 << (n % 32)) != 0 {
                v |= 1 << k;
            }
        }
        v
    }

    fn irq_set(&mut self, which: Bitmap, offset: u32, value: u32) {
        self.irq_rmw(which, offset, value, true);
    }

    fn irq_clear(&mut self, which: Bitmap, offset: u32, value: u32) {
        self.irq_rmw(which, offset, value, false);
    }

    fn irq_rmw(&mut self, which: Bitmap, offset: u32, value: u32, on: bool) {
        let first = 16 + (offset / 4) * 32;
        for k in 0..32u32 {
            if value & (1 << k) == 0 {
                continue;
            }
            let e = Exception((first + k) as u16);
            match which {
                Bitmap::Enable => self.set_enable(e, on),
                Bitmap::Pending => self.set_pending(e, on),
            }
        }
    }

    /// `ICSR`, assembled from the bitmaps rather than stored.
    pub(super) fn icsr(&self) -> u32 {
        let mut v = 0u32;
        v |= self.vect_pending() << 12;
        if self.pending.iter().enumerate().any(|(i, w)| {
            // ISRPENDING reports *external* interrupts only.
            if i == 0 { *w & !0xffff != 0 } else { *w != 0 }
        }) {
            v |= 1 << 22;
        }
        if self.active_count() <= 1 {
            v |= 1 << 11;
        }
        if self.is_pending(Exception::PEND_SV) {
            v |= 1 << 28;
        }
        if self.is_pending(Exception::SYSTICK) {
            v |= 1 << 26;
        }
        if self.is_pending(Exception::NMI) {
            v |= 1 << 31;
        }
        v
    }

    /// `SHCSR`, with the active and pending bits filled in from the bitmaps.
    fn shcsr_read(&self) -> u32 {
        let mut v = self.shcsr;
        let act = |e: u16, bit: u32, v: &mut u32| {
            if self.is_active(Exception(e)) {
                *v |= 1 << bit;
            }
        };
        act(4, 0, &mut v);
        act(5, 1, &mut v);
        act(6, 3, &mut v);
        act(11, 7, &mut v);
        act(12, 8, &mut v);
        act(14, 10, &mut v);
        act(15, 11, &mut v);
        let pend = |e: u16, bit: u32, v: &mut u32| {
            if self.is_pending(Exception(e)) {
                *v |= 1 << bit;
            }
        };
        pend(6, 12, &mut v);
        pend(4, 13, &mut v);
        pend(5, 14, &mut v);
        pend(11, 15, &mut v);
        v
    }

    /// How many processor clocks SysTick — both timers, on a part with two —
    /// can count before one of them wraps with `TICKINT` set, which is the
    /// only thing counting does that is not simply additive: `u64::MAX`
    /// where neither will.
    ///
    /// [`Sys::tick_systick`] of `a` then of `b` leaves the counter, and
    /// `COUNTFLAG`, where one of `a + b` does; what differs is *when* a wrap
    /// pends the exception. So a caller that batches the counting of several
    /// steps — the translated engine, across a run of instructions with no
    /// access between them — may batch fewer than this many clocks and
    /// produce the per-step result exactly.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[must_use]
    pub(super) fn systick_runway(&self) -> u64 {
        let one = |csr: u32, rvr: u32, cvr: u32| -> u64 {
            // Counting at all, and interrupting when it wraps
            // (`tick_systick`'s own condition, then `TICKINT`).
            if csr & 0b11 != 0b11 || rvr == 0 {
                return u64::MAX;
            }
            let counts = match cvr & 0x00ff_ffff {
                // A zero counter reloads on the next clock and then counts
                // down from the reload value.
                0 => 1 + u64::from(rvr & 0x00ff_ffff),
                cur => u64::from(cur),
            };
            self.systick_clocks(csr, counts)
        };
        let main = one(self.syst_csr, self.syst_rvr, self.syst_cvr);
        #[cfg(feature = "cpu-arm-v8m")]
        let main = main.min(one(
            self.bank.syst_csr,
            self.bank.syst_rvr,
            self.bank.syst_cvr,
        ));
        main
    }

    /// Whether a timer whose `SYST_CSR` is `csr` counts the external
    /// reference rather than the processor clock: `CLKSOURCE` clear on a
    /// part that has one.
    #[inline]
    const fn counts_reference(&self, csr: u32) -> bool {
        csr & 0b100 == 0 && self.systick_ref_div > 1
    }

    /// How many counts a timer whose `SYST_CSR` is `csr` makes in the next
    /// `ticks` processor clocks: the clocks themselves, or the reference's
    /// edges among them.
    #[inline]
    fn systick_counts(&self, csr: u32, ticks: u64) -> u64 {
        if self.counts_reference(csr) {
            (u64::from(self.systick_ref_phase) + ticks) / u64::from(self.systick_ref_div)
        } else {
            ticks
        }
    }

    /// How many processor clocks a timer whose `SYST_CSR` is `csr` takes to
    /// make `counts` counts, `counts` being at least one: the inverse of
    /// [`Sys::systick_counts`]. The first reference edge is
    /// `div - phase` clocks away and each after it `div` more.
    #[inline]
    pub(super) fn systick_clocks(&self, csr: u32, counts: u64) -> u64 {
        if self.counts_reference(csr) {
            counts
                .saturating_mul(u64::from(self.systick_ref_div))
                .saturating_sub(u64::from(self.systick_ref_phase))
        } else {
            counts
        }
    }

    /// Move the external reference on by `ticks` processor clocks: called
    /// once for each span the timers are given, after both have counted it.
    ///
    /// Only while a timer is counting it. The reference's phase is
    /// unobservable otherwise, and keeping it still then means a core whose
    /// SysTick is off — and an idle skip that runs no step — carries no
    /// state the per-step path would not (`core::idle`).
    #[inline]
    pub fn advance_systick_reference(&mut self, ticks: u64) {
        #[cfg(feature = "cpu-arm-v8m")]
        let other = self.bank.syst_csr & 1 != 0 && self.counts_reference(self.bank.syst_csr);
        #[cfg(not(feature = "cpu-arm-v8m"))]
        let other = false;
        let counting = self.syst_csr & 1 != 0 && self.counts_reference(self.syst_csr);
        if counting || other {
            let div = u64::from(self.systick_ref_div);
            self.systick_ref_phase =
                ((u64::from(self.systick_ref_phase) + ticks % div) % div) as u32;
        }
    }

    /// Advance SysTick by `ticks` processor clocks, returning whether it
    /// wrapped.
    ///
    /// The scheduler owns time (`ROADMAP.md` §4.2), and SysTick counts the
    /// *processor* clock, so the core drives it from the cycles it charged
    /// rather than from anything resembling a wall clock. `CLKSOURCE = 0`
    /// selects the part's external reference: on an STM32 the RCC feeds it
    /// HCLK / 8 (RM0090 §6.2, RM0432 §6.2), which a board says with
    /// `systick-ref-div`, and the timer then counts that clock's edges among
    /// the `ticks` — [`Sys::advance_systick_reference`] moves the edges on
    /// afterwards. With no reference, both settings count the processor
    /// clock and `SYST_CALIB.NOREF` says so.
    pub fn tick_systick(&mut self, ticks: u64) -> bool {
        if self.syst_csr & 1 == 0 || self.syst_rvr == 0 {
            return false;
        }
        let mut wrapped = false;
        let mut left = self.systick_counts(self.syst_csr, ticks);
        while left > 0 {
            let cur = self.syst_cvr & 0x00ff_ffff;
            if cur == 0 {
                // A zero counter reloads on the next clock rather than
                // counting through zero again (DDI 0403 B3.3.1).
                self.syst_cvr = self.syst_rvr & 0x00ff_ffff;
                left -= 1;
                continue;
            }
            let step = left.min(u64::from(cur));
            let next = cur - (step as u32);
            self.syst_cvr = next;
            left -= step;
            if next == 0 {
                wrapped = true;
                self.syst_csr |= 1 << 16;
            }
        }
        wrapped
    }
}

/// Which NVIC bitmap a set/clear register pair addresses.
#[derive(Debug, Clone, Copy)]
enum Bitmap {
    Enable,
    Pending,
}

// ---------------------------------------------------------------------------
// The MPU
// ---------------------------------------------------------------------------

/// What an access is trying to do, for the MPU and for fault reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// An instruction fetch.
    Fetch,
    /// A data read.
    Read,
    /// A data write.
    Write,
}

impl Sys {
    /// Whether the MPU can refuse anything at all: the part has one and
    /// `MPU_CTRL.ENABLE` is set. With this false [`Sys::mpu_permits`] is
    /// `true` whatever it is asked — the first test both PMSAv7 and PMSAv8
    /// make — so a caller may skip working out its other arguments.
    #[inline]
    #[must_use]
    pub const fn mpu_enabled(&self) -> bool {
        self.mpu_regions != 0 && self.mpu_ctrl & 1 != 0
    }

    /// Whether the MPU permits `access` at `addr`.
    ///
    /// The rules, in the order the architecture applies them
    /// (DDI 0403 B3.5.3): a disabled MPU permits everything; otherwise the
    /// *highest-numbered* enabled region containing the address decides, and
    /// if none contains it the access succeeds only for privileged code with
    /// `PRIVDEFENA` set.
    ///
    /// `HFNMIENA` clear disables the MPU entirely while the execution
    /// priority is negative, which is what keeps a fault handler able to run
    /// when the MPU configuration is what broke.
    ///
    /// Wherever the default memory map is what applies — that bypass, and
    /// the background region — so does its execute-never
    /// ([`default_map_xn`]). System space, `0xE0000000` up, is execute-never
    /// whatever region covers it: "An enabled MPU cannot change the XN
    /// property of the System memory region" (DDI 0403E.d B3.1), and
    /// `ValidateAddress` forces `perms.xn` for `address<31:29> == '111'`
    /// after the region walk (B3.5.3). A disabled MPU's `true` leaves the
    /// default map to the caller: see [`Sys::mpu_enabled`].
    #[must_use]
    pub fn mpu_permits(&self, addr: u32, access: Access, privileged: bool, priority: i32) -> bool {
        #[cfg(feature = "cpu-arm-v8m")]
        if self.v8m {
            return self.mpu_permits_v8(addr, access, privileged, priority);
        }
        if self.mpu_regions == 0 || self.mpu_ctrl & 1 == 0 {
            return true;
        }
        let default_xn = access == Access::Fetch && default_map_xn(addr);
        if priority < 0 && self.mpu_ctrl & 0b10 == 0 {
            return !default_xn;
        }
        if access == Access::Fetch && addr >= SYSTEM_SPACE {
            return false;
        }
        let Some(rasr) = self.mpu_region_rasr(addr) else {
            // The background region: the default memory map, available to
            // privileged code when PRIVDEFENA says so.
            return privileged && self.mpu_ctrl & 0b100 != 0 && !default_xn;
        };
        if access == Access::Fetch && rasr & (1 << 28) != 0 {
            return false;
        }
        let ap = (rasr >> 24) & 7;
        match (ap, privileged, access) {
            (0b000, _, _) => false,
            (0b001, true, _) => true,
            (0b001, false, _) => false,
            (0b010, true, _) => true,
            (0b010, false, Access::Write) => false,
            (0b010, false, _) => true,
            (0b011, _, _) => true,
            (0b101, true, Access::Write) => false,
            (0b101, true, _) => true,
            (0b101, false, _) => false,
            (0b110 | 0b111, _, Access::Write) => false,
            (0b110 | 0b111, _, _) => true,
            _ => false,
        }
    }

    /// The `RASR` of the PMSAv7 region that decides `addr`: the
    /// *highest-numbered* enabled region containing it, with its disabled
    /// sub-regions taken out, or `None` when none does (DDI 0403 B3.5.3).
    /// Whether the MPU is on at all is the caller's question.
    #[must_use]
    pub fn mpu_region_rasr(&self, addr: u32) -> Option<u32> {
        let mut decision = None;
        for n in 0..usize::from(self.mpu_regions).min(MPU_SLOTS) {
            let rasr = self.mpu_rasr[n];
            if rasr & 1 == 0 {
                continue;
            }
            // SIZE names the region's size as a power of two minus one, so
            // the smallest region the architecture allows is 32 bytes.
            let size_field = (rasr >> 1) & 0x1f;
            if size_field < 4 {
                continue;
            }
            let bits = size_field + 1;
            let size = if bits >= 32 { 0u32 } else { 1u32 << bits };
            let mask = if bits >= 32 { 0u32 } else { !(size - 1) };
            let base = self.mpu_rbar[n] & mask;
            if bits < 32 && (addr & mask) != base {
                continue;
            }
            // Sub-region disable, for regions of 256 bytes and up. Each
            // eighth of the region can be switched out.
            if bits >= 8 {
                let sub = if bits >= 32 {
                    // A whole-address-space region's eighths are 512 MiB.
                    (addr >> 29) & 7
                } else {
                    ((addr - base) >> (bits - 3)) & 7
                };
                if (rasr >> 8) & (1 << sub) != 0 {
                    continue;
                }
            }
            decision = Some(rasr);
        }
        decision
    }

    /// The span around `addr`, inside its 4 KiB page, over which
    /// [`Sys::mpu_permits`] gives one answer: the same for every address in
    /// it, for each access kind, privilege and priority. As `(first, len)`.
    ///
    /// The span is cut at every edge of every region the walk looks at —
    /// and, in PMSAv7, at every sub-region edge, whether or not `SRD` turns
    /// that eighth off — so which regions contain an address, and which of
    /// their eighths, is the same across it. Everything else the answer reads
    /// is a whole page: the default map's execute-never regions and System
    /// space start on 512 MiB lines. Region and sub-region edges are 32-byte
    /// lines (DDI 0403E.d B3.5.9; DDI 0553A.k B8), so a span is a whole
    /// number of 32-byte granules and an aligned access is never split by
    /// one. The edges of regions that are switched off or not implemented
    /// are left out, as the walk leaves those regions out.
    #[doc(hidden)]
    #[must_use]
    pub fn mpu_span(&self, addr: u32) -> (u32, u32) {
        let page = u64::from(addr & !0xfff);
        let at = u64::from(addr);
        let (mut lo, mut hi) = (page, page + 0x1000);
        let mut cut = |first: u64, end: u64| {
            if at < first {
                hi = hi.min(first);
            } else if at >= end {
                lo = lo.max(end);
            } else {
                lo = lo.max(first);
                hi = hi.min(end);
            }
        };
        for n in 0..usize::from(self.mpu_regions).min(MPU_SLOTS) {
            let (rbar, rasr) = (self.mpu_rbar[n], self.mpu_rasr[n]);
            if rasr & 1 == 0 {
                continue;
            }
            #[cfg(feature = "cpu-arm-v8m")]
            if self.v8m {
                // `RLAR.LIMIT` is inclusive, of a 32-byte granule.
                cut(u64::from(rbar & !0x1f), u64::from(rasr | 0x1f) + 1);
                continue;
            }
            let size_field = (rasr >> 1) & 0x1f;
            if size_field < 4 {
                continue;
            }
            let bits = size_field + 1;
            if bits >= 32 {
                // The whole space, in eighths of 512 MiB: no edge inside
                // a page.
                continue;
            }
            let base = u64::from(rbar & !((1u32 << bits) - 1));
            let end = base + (1u64 << bits);
            if bits >= 8 && (base..end).contains(&at) {
                // Inside: the eighth `addr` is in.
                let step = 1u64 << (bits - 3);
                let first = base + ((at - base) & !(step - 1));
                cut(first, first + step);
            } else {
                cut(base, end);
            }
        }
        (lo as u32, (hi - lo) as u32)
    }
}
