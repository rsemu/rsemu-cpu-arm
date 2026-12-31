//! The ARMv7E-M core — a Cortex-M4/M7-class interpreter: Thumb-2, the DSP
//! extensions, and the M-profile exception model with its NVIC.
//!
//! There is no ARM state in this architecture at all, so there is no A32
//! decoder here and a Cortex-M build links none. What there *is*: the whole
//! T32 instruction set in both encoding widths, `IT` blocks, the DSP (E)
//! extension including the SIMD add/sub family and the dual multiplies,
//! Handler and Thread modes with `MSP` and `PSP`, automatic register stacking
//! with `EXC_RETURN`, tail-chaining, the fault taxonomy with its status
//! registers, and the memory-mapped NVIC, SysTick, SCB and MPU at
//! `0xE000E000`.
//!
//! The **FPv4-SP / FPv5-SP / FPv5-DP floating-point unit** is here too,
//! behind the `cpu-arm-v7m-fp` feature and selected per instance by
//! [`Config::CORTEX_M4F`], [`Config::CORTEX_M7F`] or, with double precision,
//! [`Config::CORTEX_M7FD`] (`part = "cortex-m7fd"`): `S0`–`S31` (and
//! `D0`–`D15` over them), `FPSCR`, the single- and double-precision
//! instruction sets, `CPACR` gating, `CONTROL.FPCA`, the
//! 26-word extended exception frame and **lazy state preservation**. A part
//! configured without it — every `Config` whose `ext.fp` is [`FpUnit::None`],
//! which includes [`Config::CORTEX_M4`] — reads `CPACR` as zero and raises a
//! `UFSR.NOCP` UsageFault on a `VMOV`, exactly as a Cortex-M4 without the
//! option does. [`fp`]'s own documentation has the details.
//!
//! **Armv8-M Mainline** — the Cortex-M33 — is here as well, behind the
//! `cpu-arm-v8m` feature and selected by [`Config::CORTEX_M33`] /
//! `CORTEX_M33F` (`part = "cortex-m33"` / `"cortex-m33f"`): the
//! `MSPLIM`/`PSPLIM` stack limits with the `STKOF` UsageFault, the v8-M
//! `EXC_RETURN` format, `LDA`/`STL`/`LDAEX`/`STLEX`, `TT`, the PMSAv8 MPU and
//! the v8-M `CCR`/`FPCCR` bits — modelled **without the Security Extension**
//! in every preset, which is what an STM32U5 with `TZEN = 0` presents;
//! `security = "trustzone"` ([`Security::TrustZone`]) adds the whole of it,
//! Non-secure state included. `v8m`'s own
//! documentation says exactly what each includes and leaves out. The
//! **Cortex-M35P** is the same architecture with its own `CPUID`:
//! [`Config::CORTEX_M35P`] / `CORTEX_M35PF` (`part = "cortex-m35p"` /
//! `"cortex-m35pf"`), its instruction cache and anti-tampering left out.
//! Everything
//! v8-M changes keys off [`Config::arch`]; a v7-M part behaves identically
//! whether or not the feature is compiled in.
//!
//! **ARMv6-M** — the Cortex-M0, Cortex-M0+ and SecurCore SC000 — is the same
//! core cut down, behind the `cpu-arm-v6m` feature and selected by
//! `Config::CORTEX_M0`, `CORTEX_M0PLUS` or `SC000` (`part = "cortex-m0"`,
//! `"cortex-m0plus"` / `"cortex-m0+"`, `"sc000"`). Decode is gated per
//! encoding to the v6-M set — the sixteen-bit instructions bar `CBZ`/`CBNZ`
//! and `IT`, and of the thirty-two-bit ones only `BL`, `MSR`, `MRS`, `DMB`,
//! `DSB` and `ISB` — so everything else is UNDEFINED, and the exception model
//! is v6-M's: HardFault for every fault, no fault status registers, two
//! priority bits, `PRIMASK` the only mask, a read-only `CCR` that makes every
//! unaligned access fault, up to 32 interrupts, an optional `VTOR`, PMSAv6 where
//! the part has an MPU, and no bit-band. `v6m`'s documentation has the whole
//! list. It too keys off [`Config::arch`], and a v7-M part is unchanged by it.
//!
//! The **SecurCore SC300** is a Cortex-M3 by another name as far as this
//! core can tell: [`Config::SC300`] (`part = "sc300"`) is the Cortex-M3's
//! options with its own `CPUID` and CMSIS `core_sc300.h`'s `VTOR` width, and
//! needs no feature beyond the core's own.
//!
//! The reset sequence reads `SP` and `PC` from [`Config::reset_vtor`] — the
//! `vtor` property — which every reset restores. Zero, as DDI 0403 has it,
//! unless the SoC boots elsewhere; an STM32U5 boots from `0x08000000` with
//! nothing mapped at zero.
//!
//! # Using it from another crate
//!
//! Built to be consumed directly, without a `.machine` file — a downstream SoC
//! crate is the likely consumer.
//!
//! ```
//! use std::sync::Arc;
//! use rsemu_core::space::{AddressSpace, RamStore, Region};
//! use rsemu_cpu_arm::v7m::{ArmV7m, Config};
//!
//! // 64 KiB of RAM: a vector table, then `MOVS r0, #0x42` at the entry.
//! let ram = Arc::new(RamStore::new(0x1_0000));
//! ram.write_at(0x0, &0x0000_1000u32.to_le_bytes()).unwrap();  // initial SP
//! ram.write_at(0x4, &0x0000_0101u32.to_le_bytes()).unwrap();  // reset vector
//! ram.write_at(0x100, &0x2042u16.to_le_bytes()).unwrap();     // MOVS r0, #0x42
//!
//! let space = AddressSpace::new("cpu", 32);
//! space.topology().map(Region::ram("ram", ram), 0).unwrap();
//!
//! let cpu = ArmV7m::new(Config::CORTEX_M4);
//! cpu.attach_space(Arc::new(space));
//! cpu.step();                       // the reset sequence
//! assert_eq!(cpu.pc(), 0x100);
//! cpu.step();                       // MOVS r0, #0x42
//! assert_eq!(cpu.reg(0), 0x42);
//! ```
//!
//! The rest of that surface: [`ArmV7m::run`] for a cycle budget,
//! [`ArmV7m::regs`] / [`ArmV7m::set_regs`] for the whole file,
//! [`ArmV7m::set_irq`] and [`ArmV7m::pend_irq`] for the interrupt inputs,
//! [`ArmV7m::with_sys`] to reach the NVIC and SCB from a debugger, and
//! [`ArmV7m::disassemble`] for a listing.
//!
//! # Running a user program without a kernel
//!
//! [`ArmV7m`] is an [`ExitingCore`] (`core::exec`, `ROADMAP.md` §2's
//! level 3): with [`ExitMask::USER`] armed an `SVC` or a fault leaves
//! [`ArmV7m::run_to_exit_ticks`] as an [`Exit`] instead of entering a
//! handler in the guest, and [`ArmV7m::enter_user`] puts the core where a
//! user process starts — Thread mode, unprivileged, on the process stack.
//! Loading the program, and what its syscalls mean, are the consumer's.
//!
//! # The device path
//!
//! [`ArmV7m`] is also a full [`Device`]: it has a [`CLASS`], it builds from
//! [`Props`], it takes scheduler budgets through [`Device::run`], and it
//! round-trips through [`Device::save`] and [`Device::load`].
//!
//! # Modules
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`isa`] | the T32 decoder — both widths — producing one value the interpreter and the disassembler share |
//! | [`sys`] | exception numbers, priorities, and the register map at `0xE000E000` |
//! | [`cache`] | the Cortex-M7's caches, their maintenance operations and its TCM registers |
//! | `fp` | the floating-point register file, `FPSCR`, and the Arm rules over [`rsemu_float`] |
//! | `fpisa` | the floating-point encodings, and their disassembly |
//! | `v8m` | Armv8-M Mainline: PMSAv8, the v8-M register map, `EXC_RETURN`, `TT`, the SAU and IDAU |
//! | `tz` | the Security Extension with both security states: banking, attribution, what Non-secure state may see |
//! | [`coproc`] | the coprocessor interface: what a SoC attaches to `CP0`–`CP7` |
//! | `v6m` | ARMv6-M: the decode gate, the v6-M register map, PMSAv6's differences |
//! | `dsp` (private) | the SIMD and extending-move semantics |
//! | `exec` (private) | the interpreter and its timing model |
//!
//! # Coprocessors, and two cores
//!
//! `CP0`–`CP7` are the SoC's. A device that implements [`Coprocessor`]
//! attaches to a number — `cp7 = rcp` in a machine file,
//! [`ArmV7m::attach_coprocessor`] in code — and from then on `MCR`, `MRC`,
//! `MCRR`, `MRRC` and `CDP` to that number reach it once `CPACR` allows;
//! [`coproc`] has the rules. A number nothing is attached to is `NOCP`, as
//! every one of them was before the interface existed.
//!
//! The Event Register is the processor's, and `SEV` on one core of a pair
//! has to end `WFE` on the other. The two pins that do it on hardware are
//! here as ports: `txev` pulses when the core executes `SEV`, and a rising
//! edge on `rxev` sets the Event Register and ends a `WFE` sleep
//! ([`RxevPin`]). Cross-wire them — `wire cpu0.txev -> cpu1.rxev` and the
//! reverse. An `rxev` edge also wakes a `WFI` whose Event Register was
//! clear; the architecture leaves `WFI` wake-up events IMPLEMENTATION
//! DEFINED and firmware loops on its condition either way, and a core with
//! `rxev` unwired never sees one. What else ends each sleep — and that a
//! `WFI` inside `CPSID i` wakes without taking the interrupt — is
//! `State::sleep_ends`.
//!
//! # Unimplemented, stated plainly
//!
//! - **`FPSCR.AHP`** — the alternative half-precision format — is RES0: it
//!   reads back as zero so a guest can tell.
//!   `tests/conformance/ledgers/cpu-arm-v7m-fp.txt` is the full list.
//! - **The debug architecture**, bar the one piece of it firmware runs on its
//!   own. No halting debug, no ITM, no FPB, no TPIU, and no DWT comparators,
//!   watchpoints or profile counters; their registers read as zero and
//!   `DWT_CTRL.NOPRFCNT` says so. What *is* there is `DEMCR.TRCENA` and
//!   `DWT_CYCCNT`, because a vendor HAL's microsecond delay spins on the
//!   cycle counter and a counter pinned at zero is a silent hang rather than
//!   a missing feature. `BKPT` is a HardFault with `HFSR.DEBUGEVT`, which is
//!   what a part with no debugger attached does — unless the host is the
//!   debugger, and has armed [`ExitReason::BREAKPOINT`](rsemu_core::exec::ExitReason::BREAKPOINT).
//! - **Imprecise bus faults.** There is no write buffer, so every data abort
//!   is precise and `BFSR.IMPRECISERR` is never set.
//! - **The Cortex-M7's instruction cache holds nothing**, in either cache
//!   model: its maintenance operations are accepted and no stale
//!   instruction is ever fetched. The data cache is modelled — see
//!   [`cache`] — and so are the TCMs' registers; the TCM memories are the
//!   board's RAM.
//!
//! # Sources
//!
//! *ARMv7-M Architecture Reference Manual*, ARM DDI 0403; the *Armv8-M
//! Architecture Reference Manual*, Arm DDI 0553, for the Cortex-M33; the
//! *ARMv6-M Architecture Reference Manual*, ARM DDI 0419E, for the Cortex-M0
//! family; the *Cortex-M0*, *Cortex-M0+*, *Cortex-M4*, *Cortex-M7* and
//! *Cortex-M33 Technical Reference Manuals* for the implementation-defined
//! values (`CPUID`, the number of priority bits, MPU region count) and the
//! instruction timings. No emulator source of any licence was consulted
//! (`ROADMAP.md` §1).
//!
//! [`fp`]: https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/v7m/fp/index.html
//! [`Config::CORTEX_M33`]: https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/v7m/struct.Config.html#associatedconstant.CORTEX_M33
//! [`Config::CORTEX_M35P`]: https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/v7m/struct.Config.html#associatedconstant.CORTEX_M35P
//! [`Security::TrustZone`]: https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/v7m/enum.Security.html#variant.TrustZone
//! [`rsemu_float`]: https://docs.rs/rsemu-float/latest/rsemu_float/index.html

pub mod cache;
pub mod coproc;
pub mod isa;
#[cfg(feature = "cpu-arm-v7m-observe")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-observe")))]
pub mod observe;
pub mod sys;

#[cfg(feature = "cpu-arm-v7m-fp")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-fp")))]
pub mod fp;

#[cfg(feature = "cpu-arm-v7m-fp")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-fp")))]
pub mod fpisa;

mod dsp;
mod exec;

#[cfg(feature = "cpu-arm-v7m-lift")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-lift")))]
pub mod lift;

// The floating-point and DSP arithmetic `lift`'s blocks call, by id: the
// interpreter's own functions behind a pure helper.
#[cfg(feature = "cpu-arm-v7m-lift")]
mod helpers;

// The engine runs what `lift` produces on `jit`'s dispatcher, so it exists
// only where both are compiled — the shape every translated core has.
#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
mod engine;

// The lifter against the interpreter, in lockstep (`ROADMAP.md` §0's
// bit-identical state hash, checked rather than claimed).
// Not API: `pub` under `test-support` because the STM32 family runs its
// firewall through it (`docs/split/design.md` §4).
#[cfg(all(
    any(test, feature = "test-support"),
    feature = "std",
    feature = "cpu-arm-v7m-lift",
    feature = "jit"
))]
#[doc(hidden)]
pub mod liftdiff;

#[cfg(feature = "cpu-arm-v8m")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
pub mod v8m;

#[cfg(feature = "cpu-arm-v8m")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
pub mod tz;

#[cfg(feature = "cpu-arm-v6m")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
pub mod v6m;

#[cfg(all(test, feature = "cpu-arm-v7m-fp"))]
mod fptests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cachetests;

#[cfg(test)]
mod mputests;

#[cfg(test)]
mod exittests;

#[cfg(all(test, feature = "cpu-arm-v8m"))]
mod v8mtests;

#[cfg(all(test, feature = "cpu-arm-v8m"))]
mod tztests;

#[cfg(all(test, feature = "cpu-arm-v6m"))]
mod v6mtests;

// The differential harness runs this core and the A-profile one over the same
// instruction stream, so it only exists where both are compiled.
#[cfg(all(test, feature = "cpu-arm-aprofile"))]
mod differential;

// The built-ELF conformance runner shells out to `clang` and reads the
// filesystem, so it exists only where there is one (`ROADMAP.md` §12).
#[cfg(all(test, feature = "std"))]
mod conformance;
#[cfg(all(test, feature = "std"))]
mod corpus;
#[cfg(all(test, feature = "std"))]
mod elf;

use ::core::fmt;
use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::{
    Device, DeviceClass, Initiator, PropertySpec, RealizeCtx, ResetKind, SinkPin,
};
use rsemu_core::error::{Error, Result};
use rsemu_core::exec::observe::{AccessKinds, AccessWatch};
use rsemu_core::exec::{Exit, ExitMask, ExitReason, ExitingCore, Run};
use rsemu_core::idle;
use rsemu_core::machine::validate::port_index;
use rsemu_core::props::{Props, ValueKind};
use rsemu_core::registry::Registry;
use rsemu_core::sched::{Budget, Consumed, Peers, Stops, TickCursor};
use rsemu_core::space::{AddressSpace, MemAttrs, RequesterId};
use rsemu_core::spin;
use rsemu_core::state::{ChunkReader, ChunkWriter, Sink, Source};
use rsemu_core::sync::{self, AtomicBool, AtomicU32, LockRank, Ordering};
use rsemu_core::value::{Endian, Width};
use rsemu_core::wire::{FanIn, Level, Resolve, WireId, WireSink, WireSource};

use exec::{Exec, State, pend_bits, sevonpend_armed, sevonpend_event};
use sys::{Exception, Sys};

pub use coproc::{COPROCESSOR, Coprocessor, CoprocessorPort};
pub use sys::{BIT_BANDS, BitBand, BitBanding};
pub use sys::{CPUID_CORTEX_M4, CPUID_CORTEX_M7, CPUID_SC300, SYST_CALIB_UNKNOWN};
pub use sys::{Idau, IdauAttr, IdauRegion};

/// The [`Device::export`] under which a core that decodes the bit-band alias
/// windows publishes a [`BitBanding`], as
/// [`Export::Opaque`](rsemu_core::device::Export::Opaque).
///
/// The way to ask through a `dyn Device`, which is all a debugger stub or a
/// monitor holds:
///
/// ```
/// use rsemu_core::device::Device;
/// use rsemu_cpu_arm::v7m::{ArmV7m, BIT_BAND, BitBanding, Config};
///
/// fn banding(device: &dyn Device) -> Option<BitBanding> {
///     let handle = device.export(BIT_BAND)?.opaque()?.clone();
///     handle.downcast::<BitBanding>().ok().map(|b| *b)
/// }
///
/// let m4 = ArmV7m::new(Config::CORTEX_M4);
/// let map = banding(&m4).expect("a Cortex-M4 bit-bands");
/// let bit = map.target(0x2200_0024).unwrap();
/// assert_eq!((bit.byte, bit.bit), (0x2000_0001, 1));
/// assert!(banding(&ArmV7m::new(Config::CORTEX_M7)).is_none());
/// ```
///
/// `None` from a core is the answer "no alias here": the part has none
/// (a Cortex-M7, every ARMv6-M and Armv8-M part) or the board switched it
/// off (`bit-band = false`, [`Config::with_bit_band`]). Every other device
/// answers `None` too, by the trait's default.
///
/// The number is this crate's, taken from outside the range `rsemu-core`
/// hands out, because the handle's type is this crate's as well.
///
/// **A consumer that should not depend on this crate asks for the
/// core-owned id instead**:
/// [`ExportId::BIT_BAND`](rsemu_core::device::ExportId::BIT_BAND), read with
/// [`BitBands::of`](rsemu_core::bitband::BitBands::of), under which the same
/// core publishes the same two windows ([`BIT_BANDS`]) as plain
/// `rsemu-core` data. Both ids answer on the same cores and stay answered;
/// this one is kept for the holders of a [`BitBanding`].
pub const BIT_BAND: rsemu_core::device::ExportId = rsemu_core::device::ExportId(0x4d42);

#[cfg(feature = "cpu-arm-v8m")]
pub use v8m::{CPUID_CORTEX_M33, CPUID_CORTEX_M35P};

#[cfg(feature = "cpu-arm-v6m")]
pub use v6m::{CPUID_CORTEX_M0, CPUID_CORTEX_M0PLUS, CPUID_SC000};

/// `xPSR` bit positions (DDI 0403 B1.4.2).
///
/// One word holds three logical registers — `APSR`, `IPSR` and `EPSR` — and
/// the interpreter reads and writes it as one, so the masks live together.
pub mod xpsr {
    /// Negative — bit 31.
    pub const N: u32 = 1 << 31;
    /// Zero — bit 30.
    pub const Z: u32 = 1 << 30;
    /// Carry, and "not borrow" on a subtract — bit 29.
    pub const C: u32 = 1 << 29;
    /// Signed overflow — bit 28.
    pub const V: u32 = 1 << 28;
    /// Sticky saturation, set by the DSP extension and cleared only by an
    /// explicit `MSR` — bit 27.
    pub const Q: u32 = 1 << 27;
    /// Thumb state — bit 24. Clear means the core was asked for ARM state,
    /// which this architecture does not have.
    pub const T: u32 = 1 << 24;
    /// The four `GE` bits the SIMD instructions set and `SEL` reads.
    pub const GE: u32 = 0xf << 16;
    /// Where `ITSTATE` lives: `IT[7:2]` in bits 15–10 and `IT[1:0]` in bits
    /// 26–25. Split, because bits 15–10 used to be something else.
    pub const IT_MASK: u32 = (0x3f << 10) | (3 << 25);
    /// The exception number, bits 8–0. Zero means Thread mode.
    pub const EXCEPTION: u32 = 0x1ff;
    /// The five `APSR` condition and saturation flags.
    pub const FLAGS: u32 = N | Z | C | V | Q;
    /// Everything an exception return may restore, exception number aside.
    pub const WRITABLE: u32 = FLAGS | GE | T | IT_MASK;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// The optional parts of the architecture this instance has.
///
/// Independently selectable rather than implied by a version, because ARM's
/// versions are a lattice and not a chain (`ROADMAP.md` §6.1.1): a Cortex-M3
/// is ARMv7-M with no DSP, a Cortex-M4 is ARMv7E-M with it, and both exist.
/// An instruction the configured part does not have must trap as UNDEFINED —
/// that is how guests probe for a feature, so "we decoded it anyway" is a
/// conformance failure.
///
/// `#[non_exhaustive]`, like [`Config`]: copy a named set
/// ([`Extensions::CORTEX_M4`]) and change a field, so a new optional
/// extension is not a breaking change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Extensions {
    /// The DSP (E) extension: the SIMD add/sub family, saturating
    /// arithmetic, the half-word and dual multiplies, `SEL`, `USAD8`, `PKH`
    /// and the packing extends. This is what the E in ARMv7E-M means.
    pub dsp: bool,
    /// Which floating-point unit, if any.
    ///
    /// Requires the `cpu-arm-v7m-fp` feature to be anything but
    /// [`FpUnit::None`]: [`ArmV7m::new`] forces it back rather than letting
    /// [`ArmV7m::config`] claim a unit that was not compiled in, so a build
    /// without the feature gets a part with no FPU and a `CPACR` that says so.
    pub fp: FpUnit,
    /// A memory protection unit with eight regions: PMSAv7, or PMSAv8 on an
    /// Armv8-M part, or PMSAv6 on an ARMv6-M one.
    pub mpu: bool,
    /// Unprivileged Thread mode: whether `CONTROL.nPRIV` exists.
    ///
    /// Always there on ARMv7-M and Armv8-M. On ARMv6-M it is the optional
    /// *Unprivileged/Privileged Extension* (DDI 0419E B1.3.1): a Cortex-M0
    /// has no unprivileged execution at all, so `nPRIV` is RAZ/WI and every
    /// instruction runs privileged, and a Cortex-M0+ may be built with or
    /// without it. PMSAv6 requires it (DDI 0419E B3.5), because an MPU with
    /// nothing unprivileged to restrict would be a decoration.
    pub unpriv: bool,
    /// The Armv8-M Security Extension (TrustZone), as far as it is modelled.
    ///
    /// Only an Armv8-M part can have it: [`ArmV7m::new`] holds every other
    /// architecture to [`Security::Absent`].
    pub security: Security,
}

/// Whether an Armv8-M part implements the Security Extension, and how much
/// of it this model carries.
///
/// The extension is the IC designer's choice (*Arm Cortex-M35P r1p1 Lite
/// Security Target*, §1.4, lists it beside the MPU, FPU and DSP options), and
/// it is visible to software even when nothing uses the Non-secure world: a
/// PE that implements it comes out of reset in **Secure** state, so every
/// exception it takes is a Secure one and every `EXC_RETURN` it generates
/// has `S` and `ES` set (DDI 0553, "EXC_RETURN"). Firmware written for such a
/// part returns through `0xFFFFFFFD` and seeds task frames with it; on a part
/// without the extension that value is an `INVPC` UsageFault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Security {
    /// No Security Extension: one security state (DDI 0553 calls it
    /// Non-secure), `EXC_RETURN.S` and `.ES` clear. What an STM32U5 with
    /// `TZEN = 0` presents, and every preset's default.
    Absent,
    /// The extension is implemented and the PE stays in Secure state, which
    /// is where it resets: firmware that never configures the SAU nor
    /// branches to Non-secure code. Exception entry generates `EXC_RETURN`
    /// with `S` and `ES` set; exception return takes those values. The
    /// Non-secure world itself is not modelled — a return to Non-secure state
    /// (`S` clear) or through a frame with the callee-saved registers
    /// (`DCRS` clear) is `INVPC`, and the `_NS` banks and `BXNS`/`BLXNS`
    /// behave as on a part without the extension. So does the SAU, unless
    /// the part is given regions ([`Config::sau_regions`]) or an IDAU
    /// ([`Config::idau`]): then its registers are storage and `TT` reports
    /// security attribution, with nothing enforced — see `v8m`.
    SecureOnly,
    /// The whole extension: both security states, every banked register,
    /// attribution enforced on fetches and data accesses by the SAU
    /// ([`Config::sau_regions`]) and the IDAU ([`Config::idau`]),
    /// SecureFault, `SG`/`BXNS`/`BLXNS` and `FNC_RETURN`, the extended
    /// exception frame, `NVIC_ITNS`, and the Non-secure alias of the System
    /// Control Space — see [`tz`]. The PE resets into Secure state, and
    /// firmware that stays there sees what [`Security::SecureOnly`] shows
    /// it. Accesses carry the security state they are made with in
    /// [`MemAttrs::secure`].
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    TrustZone,
}

impl Extensions {
    /// A Cortex-M3: ARMv7-M, no DSP, an MPU if the SoC bought one.
    pub const CORTEX_M3: Extensions = Extensions {
        dsp: false,
        fp: FpUnit::None,
        mpu: true,
        unpriv: true,
        security: Security::Absent,
    };
    /// An SC300: the Cortex-M3's options — ARMv7-M, no DSP, no FPU — with
    /// its optional PMSAv7 MPU modelled present, as the Cortex-M3's is.
    /// The same options as [`Extensions::CORTEX_M3`] today, kept apart so
    /// that a change to one part cannot quietly move the other.
    pub const SC300: Extensions = Extensions {
        dsp: false,
        fp: FpUnit::None,
        mpu: true,
        unpriv: true,
        security: Security::Absent,
    };
    /// A Cortex-M4 or M7 without the floating-point option.
    pub const CORTEX_M4: Extensions = Extensions {
        dsp: true,
        fp: FpUnit::None,
        mpu: true,
        unpriv: true,
        security: Security::Absent,
    };
    /// A Cortex-M4**F**: the same part with FPv4-SP-D16.
    pub const CORTEX_M4F: Extensions = Extensions {
        fp: FpUnit::V4Sp,
        ..Extensions::CORTEX_M4
    };
    /// A Cortex-M7 with the single-precision FPU: FPv5-SP-D16.
    pub const CORTEX_M7F: Extensions = Extensions {
        fp: FpUnit::V5Sp,
        ..Extensions::CORTEX_M4
    };
    /// A Cortex-M7 with the double-precision FPU: FPv5-DP-D16.
    pub const CORTEX_M7FD: Extensions = Extensions {
        fp: FpUnit::V5Dp,
        ..Extensions::CORTEX_M4
    };
    /// A Cortex-M33 with the DSP extension and an MPU, without the FPU.
    /// The MPU here is PMSAv8 rather than PMSAv7; [`Config::arch`] is what
    /// decides which.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M33: Extensions = Extensions::CORTEX_M4;
    /// A Cortex-M33 with FPv5-SP-D16 — the configuration an STM32U5 ships.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M33F: Extensions = Extensions::CORTEX_M7F;
    /// A Cortex-M35P with the DSP extension and an MPU, without the FPU:
    /// the Cortex-M33's options, which are the M35P's too (*Arm Cortex-M35P
    /// r1p1 Lite Security Target*, §1.4: MPU, Security, FPU and DSP
    /// extensions, each chosen by the IC designer). Kept apart from
    /// [`Extensions::CORTEX_M33`] so a change to one part cannot quietly
    /// move the other.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M35P: Extensions = Extensions {
        dsp: true,
        fp: FpUnit::None,
        mpu: true,
        unpriv: true,
        security: Security::Absent,
    };
    /// A Cortex-M35P with its FPU: single-precision arithmetic with
    /// double-precision loads and stores, sixteen `D` registers — what this
    /// core calls FPv5-SP-D16.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M35PF: Extensions = Extensions {
        fp: FpUnit::V5Sp,
        ..Extensions::CORTEX_M35P
    };
    /// A Cortex-M0: no DSP, no FPU, no MPU, and no unprivileged execution —
    /// "software execution is always privileged" (Cortex-M0 TRM, 3.2).
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub const CORTEX_M0: Extensions = Extensions {
        dsp: false,
        fp: FpUnit::None,
        mpu: false,
        unpriv: false,
        security: Security::Absent,
    };
    /// A Cortex-M0+ with both of its protection options built in: the
    /// eight-region PMSAv6 MPU and the Unprivileged/Privileged Extension
    /// that PMSAv6 requires (Cortex-M0+ TRM, Table 1-1).
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub const CORTEX_M0PLUS: Extensions = Extensions {
        mpu: true,
        unpriv: true,
        ..Extensions::CORTEX_M0
    };
    /// An SC000: a PMSAv6 core, so the MPU and with it the
    /// Unprivileged/Privileged Extension PMSAv6 requires (DDI 0419E B3.5).
    /// The same options as [`Extensions::CORTEX_M0PLUS`] today, kept apart
    /// so that a change to one part cannot quietly move the other.
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub const SC000: Extensions = Extensions {
        mpu: true,
        unpriv: true,
        ..Extensions::CORTEX_M0
    };
}

/// Which M-profile architecture the part implements.
///
/// One flag rather than a scatter of part checks: everything Armv8-M
/// Mainline changes — the stack limits, the `EXC_RETURN` format, PMSAv8, the
/// new instructions — keys off this, and so does everything ARMv6-M takes
/// away, so a guest's view and the code that builds it cannot disagree about
/// which part this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Arch {
    /// ARMv7-M, or ARMv7E-M with [`Extensions::dsp`] (DDI 0403).
    #[default]
    V7m,
    /// Armv8-M Mainline (DDI 0553), **without the Security Extension** —
    /// see [`v8m`] for what that does and does not include.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    V8mMainline,
    /// ARMv6-M (DDI 0419): the Cortex-M0 family. Not "v7-M with some
    /// extensions off" — the instruction set is a subset no v7-M extension
    /// flag describes, and the exception model has one fault — so it is an
    /// architecture of its own here; see [`v6m`] for what changes.
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    V6m,
}

/// Which execution engine a core runs on.
///
/// A construction property, as every translated core's is: one build of
/// rsemu runs the same board both ways, which is what makes *"a
/// bit-identical state hash across the interpreter and the JIT for the same
/// guest"* (`ROADMAP.md` §0) something a test asserts rather than a claim
/// about two builds. The engines are indistinguishable to the guest, so this
/// is a speed knob and never a semantic one; `engine`'s module docs say what
/// keeping that true costs.
///
/// `#[non_exhaustive]`: a later engine is a new variant, appended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Engine {
    /// The interpreter, and the oracle everything else is measured against
    /// (CLAUDE.md, "CPU cores"). The default.
    #[default]
    Interp,
    /// Thumb-2 lifted into `ir::Block`s ([`lift`]) and run on `jit`'s
    /// dispatcher — the block cache with chaining and the store filter —
    /// executed by the **portable** IR backend.
    ///
    /// Only in a build with `cpu-arm-v7m-lift` and `jit`, so a build that
    /// cannot run it cannot be asked to and interpret silently instead.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))))]
    Jit,
    /// [`Jit`](Engine::Jit) with the **host code generator** attached: a
    /// block the backend takes runs as native code, one it refuses on the
    /// portable backend. A build or host without one gets
    /// [`Jit`](Engine::Jit), the degradation `ROADMAP.md` §9 asks for.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))))]
    JitHost,
}

impl Engine {
    /// The engine a core asked for `self` should run on in this build: the
    /// one the `engine` property resolves to.
    ///
    /// A translated engine is a speed knob and never a semantic one, so a
    /// request for one is a request for speed, and this answers with the
    /// interpreter wherever the translated engine would be slower than it:
    ///
    /// * [`Jit`](https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/v7m/enum.Engine.html#variant.Jit) runs every block on the portable IR backend,
    ///   which is slower than the interpreter on every guest
    ///   `benches/v7m_dispatch.rs` has — between a quarter and a half of its
    ///   speed on x86-64 — so it resolves to [`Interp`](Engine::Interp).
    /// * [`JitHost`](https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/v7m/enum.Engine.html#variant.JitHost) stays itself only where this build has
    ///   a host code generator (`jit::host`: `jit-x86` on x86-64 Linux,
    ///   `jit-arm64` on aarch64 Linux and macOS) that compiles what the lift
    ///   needs to keep divides and the floating-point and DSP arithmetic in
    ///   native blocks. Anywhere else — Windows, Intel macOS, wasm, or a
    ///   backend that leaves those to the interpreter — it is the portable
    ///   backend, or native blocks that end at every divide and every helper,
    ///   and both measured below the interpreter (the second on the divide,
    ///   DSP and floating-point guests), so it resolves to the interpreter
    ///   too.
    ///
    /// [`ArmV7m::with_engine`] takes the engine it is given as it is, which
    /// is what the differential harnesses and the benchmarks need; a machine
    /// file's `engine = "jit-host"` goes through here.
    #[must_use]
    pub fn effective(self) -> Engine {
        match self {
            Engine::Interp => Engine::Interp,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            Engine::Jit => Engine::Interp,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            Engine::JitHost if engine::host_pays() => Engine::JitHost,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            Engine::JitHost => Engine::Interp,
        }
    }
}

/// The names `engine` takes, in [`Engine`]'s order.
const ENGINES: &[&str] = &["interp", "jit", "jit-host"];

#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))))]
pub use engine::Stats as JitStats;

/// Which revision of the floating-point extension a part has.
///
/// Not a boolean, because the difference is guest-visible twice over:
/// `MVFR2.FPMisc` advertises the FPv5 instruction group, and an FPv5 encoding
/// executed on an FPv4 part must be UNDEFINED rather than quietly working.
/// Firmware probes by executing, so "we decoded it anyway" is a conformance
/// failure (`ROADMAP.md` §6.1.1). The same goes for double precision:
/// `MVFR0.D_Precision` advertises it, and a `VADD.F64` on a single-precision
/// part is UNDEFINED.
///
/// `#[non_exhaustive]`: a further unit is a new variant, appended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum FpUnit {
    /// No floating-point unit. `CPACR.CP10`/`CP11` are RAZ/WI and every
    /// coprocessor 10/11 encoding raises `UFSR.NOCP`.
    #[default]
    None,
    /// FPv4-SP-D16, the Cortex-M4F unit: single precision, sixteen doubles'
    /// worth of registers, no `VSEL`/`VMAXNM`/`VRINT`/`VCVTA`.
    V4Sp,
    /// FPv5-SP-D16, the single-precision Cortex-M7 unit: FPv4-SP plus the
    /// Armv8-style `VSEL`, `VMAXNM`/`VMINNM`, `VCVTA/N/P/M` and `VRINT*`.
    V5Sp,
    /// FPv5-DP-D16, the Cortex-M7 unit with double precision (what an
    /// STM32H7 has): FPv5-SP plus every data-processing instruction at
    /// `.F64` and the conversions between the two precisions.
    V5Dp,
}

impl FpUnit {
    /// Whether any floating-point unit is present.
    #[must_use]
    #[inline]
    pub const fn present(self) -> bool {
        !matches!(self, FpUnit::None)
    }

    /// Whether the FPv5 instruction group is present.
    #[must_use]
    #[inline]
    pub const fn has_v5(self) -> bool {
        matches!(self, FpUnit::V5Sp | FpUnit::V5Dp)
    }

    /// Whether double-precision arithmetic is present.
    #[must_use]
    #[inline]
    pub const fn has_dp(self) -> bool {
        matches!(self, FpUnit::V5Dp)
    }

    /// `MVFR0`, `MVFR1` and `MVFR2`, from the Cortex-M4 and Cortex-M7
    /// Technical Reference Manuals.
    ///
    /// `MVFR0 = 0x1011_0021` on a single-precision unit: all rounding modes,
    /// no short vectors, square root and divide present, no trapped
    /// exceptions, **no double precision**, single precision present, sixteen
    /// 64-bit registers. The double-precision Cortex-M7 reads `0x1011_0221`,
    /// the same with `D_Precision` (bits 11:8) at two. `MVFR1` advertises
    /// fused multiply-accumulate, half-precision conversion, default-NaN mode
    /// and flush-to-zero mode. `MVFR2.FPMisc` is four on FPv5 — "`VSEL`,
    /// `VMAXNM`/`VMINNM`, `VRINT*` and `VCVTA/N/P/M` are present" — and zero
    /// on FPv4.
    #[must_use]
    pub const fn mvfr(self) -> [u32; 3] {
        match self {
            FpUnit::None => [0; 3],
            FpUnit::V4Sp => [0x1011_0021, 0x1100_0011, 0],
            FpUnit::V5Sp => [0x1011_0021, 0x1200_0011, 0x0000_0040],
            FpUnit::V5Dp => [0x1011_0221, 0x1200_0011, 0x0000_0040],
        }
    }
}

/// How this particular part differs from the generic ARMv7E-M.
///
/// Construction properties, never `#[cfg]`: one build of rsemu has to be able
/// to run a Cortex-M3 and a Cortex-M7 in the same process. The public surface
/// is a *named part* — [`Config::CORTEX_M4`] — rather than a hand-assembled
/// set of flags, which is the rule §6.1.1 sets for the whole ARM family.
///
/// `#[non_exhaustive]` for the same reason: start from a named part and
/// adjust it — the `with_*` builders, or a field assignment — so a field added
/// for the next architecture revision (as `arch` and `reset_vtor` were for
/// Armv8-M) is not a breaking change to every caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    /// This core's identity in `MemAttrs::requester`, for an IOMMU or a
    /// per-master filter.
    pub requester: RequesterId,
    /// Byte order for data accesses. Instructions are always little-endian.
    ///
    /// [`Endian::Big`] is BE-8, the byte-invariant big-endian ARMv7-M
    /// defines: each byte keeps its address and a word load returns them
    /// reversed (DDI 0403 A3.3). It is fixed at reset on real parts, which is
    /// why it is here and not in a writable register.
    pub endian: Endian,
    /// Which optional parts of the architecture are present.
    pub ext: Extensions,
    /// The value `CPUID` reads.
    pub cpuid: u32,
    /// How many priority bits the NVIC implements, counted from the top.
    ///
    /// Three on most Cortex-M4 parts, four on many M7s, and eight is the
    /// architectural maximum. CMSIS discovers this by writing `0xFF` to a
    /// priority register and reading it back, so it has to be modelled.
    /// ARMv6-M fixes it at two (DDI 0419E B1.5.4), and [`ArmV7m::new`]
    /// holds an ARMv6-M configuration to that.
    pub priority_bits: u8,
    /// How many external interrupt lines the NVIC implements, starting at
    /// IRQ0. ARMv6-M integrates 1–32 (default 32). Other parts here have
    /// all [`IRQ_LINES`] inputs.
    pub irq_lines: u8,
    /// Cycles for `MULS`. ARMv6-M can use a 32-cycle multiplier (Cortex-M0
    /// TRM, Table 3-1). All presets default to the single-cycle multiplier.
    pub mul_cycles: u8,
    /// Whether this part has the bit-band alias windows.
    ///
    /// Cortex-M3 and Cortex-M4 do; Cortex-M7, Cortex-M33 and the ARMv6-M
    /// parts do not — ARMv6-M has no bit-band in its address map at all
    /// (DDI 0419E B3.1). It is a property of
    /// the *core's* bus matrix rather than of a board, which is why it is
    /// here and not a region a `.machine` file has to remember to map — see
    /// [`Config::with_bit_band`], which says why in full.
    pub bit_band: bool,
    /// Which architecture: ARMv7-M, Armv8-M Mainline or ARMv6-M.
    pub arch: Arch,
    /// `VTOR`'s reset value, and so where the reset sequence reads the
    /// initial `SP` and `PC`.
    ///
    /// DDI 0403 resets `VTOR` to zero on an ARMv7-M part, and a Cortex-M4
    /// boots from address zero; Armv8-M makes the reset value the SoC's
    /// (`INITNSVTOR`), and an STM32U5 ties it to its boot option bytes —
    /// `0x08000000` with nothing at all mapped at zero. Either way it is a
    /// property of the silicon around the core, not something software
    /// sets, which is why it is configuration and why every reset, warm or
    /// cold, puts it back. Bits `[6:0]` are zero, as `VTOR`'s are.
    pub reset_vtor: u32,
    /// Which bits of `VTOR` are implemented, or zero for a part with no
    /// `VTOR` at all.
    ///
    /// `0xFFFFFF80` on every ARMv7-M and Armv8-M part here. ARMv6-M makes
    /// the register optional and its width IMPLEMENTATION DEFINED
    /// (DDI 0419E B3.2.5): a Cortex-M0 has none, so `VTOR` is RAZ/WI and the
    /// vector table is at zero for good; a Cortex-M0+ built with it
    /// implements bits `[31:8]` (Cortex-M0+ TRM, Table 4-1), so a table must
    /// be 256-byte aligned. Software discovers the width by writing ones and
    /// reading back, which is why it is modelled rather than assumed.
    pub vtor_mask: u32,
    /// The value `SYST_CALIB` (`0xE000E01C`) reads.
    ///
    /// The SoC's, not the core's: it comes from the `STCALIB` integration
    /// input, so two boards on the same part can differ — SC000 silicon the
    /// project owner read gives `0x80000000` (`NOREF`, no `SKEW`, `TENMS`
    /// zero). Every preset uses [`SYST_CALIB_UNKNOWN`]; a board sets its
    /// own with the `syst-calib` property.
    pub syst_calib: u32,
    /// How many processor clocks one cycle of SysTick's external reference
    /// clock is: what `SYST_CSR.CLKSOURCE = 0` counts. The SoC's, as
    /// [`Config::syst_calib`] is: every STM32's RCC feeds it HCLK / 8 (ST
    /// RM0090 §6.2, RM0432 §6.2), so an STM32 board says 8. Zero — every
    /// preset — for a part with no reference, where both `CLKSOURCE`
    /// settings count the processor clock.
    pub systick_ref_div: u32,
    /// How many MPU regions the part has, when [`Extensions::mpu`] says it
    /// has an MPU: eight in every preset, up to sixteen on an Armv8-M part
    /// (see [`Config::with_mpu_regions`]).
    pub mpu_regions: u8,
    /// How many SAU regions a [`Security::SecureOnly`] part has: zero in
    /// every preset, which leaves the SAU's registers read-as-zero and
    /// write-ignored; at most [`sys::SAU_SLOTS`]. With any, the registers
    /// are storage and feed `TT` — nothing is enforced (see `v8m`).
    pub sau_regions: u8,
    /// The SoC's IDAU, for a [`Security::SecureOnly`] part's `TT`:
    /// [`Idau::NONE`] in every preset.
    pub idau: Idau,
    /// Which of `CP0`-`CP7` the SoC attached a coprocessor to, one bit each
    /// ([`coproc`]): none in every preset. A set bit makes that
    /// coprocessor's `CPACR` field writable; the coprocessor itself arrives
    /// through [`ArmV7m::attach_coprocessor`] or a `cp<n>` property.
    pub coprocessors: u8,
    /// The Cortex-M7's level-1 memory system — its caches, how they behave,
    /// and its TCMs — or `None` for a part with none, which is every preset
    /// but the M7's ([`cache`]).
    pub l1: Option<cache::L1>,
}

impl Config {
    /// A Cortex-M4: ARMv7E-M with DSP and an MPU, no FPU, three priority
    /// bits.
    pub const CORTEX_M4: Config = Config {
        requester: RequesterId::ANONYMOUS,
        endian: Endian::Little,
        ext: Extensions::CORTEX_M4,
        cpuid: CPUID_CORTEX_M4,
        priority_bits: 3,
        irq_lines: IRQ_LINES as u8,
        mul_cycles: 1,
        bit_band: true,
        arch: Arch::V7m,
        reset_vtor: 0,
        vtor_mask: 0xffff_ff80,
        syst_calib: SYST_CALIB_UNKNOWN,
        systick_ref_div: 0,
        mpu_regions: sys::MPU_REGIONS as u8,
        sau_regions: 0,
        idau: Idau::NONE,
        coprocessors: 0,
        l1: None,
    };

    /// A Cortex-M7: the same architecture, a different `CPUID`, four
    /// priority bits, and a level-1 memory system — 16 KiB instruction and
    /// data caches on the coherent model and no TCMs
    /// ([`cache::L1::CORTEX_M7`]). A board states its own sizes and TCMs
    /// with [`Config::with_l1`] or the `icache`, `dcache`, `itcm`, `dtcm`
    /// and `cache` properties.
    pub const CORTEX_M7: Config = Config {
        cpuid: CPUID_CORTEX_M7,
        priority_bits: 4,
        l1: Some(cache::L1::CORTEX_M7),
        // No bit-banding. The M7's bus interfaces are AXI and AHB with
        // caches and TCMs in front of them; ARM dropped the alias rather
        // than make a read-modify-write in the bus matrix coherent with all
        // of that. Firmware that bit-bands on an M7 faults, and so does
        // firmware that bit-bands here.
        bit_band: false,
        ..Config::CORTEX_M4
    };

    /// A Cortex-M4F: [`Config::CORTEX_M4`] with FPv4-SP-D16.
    ///
    /// `CPUID` is unchanged — the FPU is not part of the part number, and
    /// firmware discovers it from `MVFR0` and by writing `CPACR` — which is
    /// why this differs from `CORTEX_M4` in exactly one field.
    pub const CORTEX_M4F: Config = Config {
        ext: Extensions::CORTEX_M4F,
        ..Config::CORTEX_M4
    };

    /// A Cortex-M7 with the single-precision FPU: FPv5-SP-D16.
    pub const CORTEX_M7F: Config = Config {
        ext: Extensions::CORTEX_M7F,
        ..Config::CORTEX_M7
    };

    /// A Cortex-M7 with the double-precision FPU: FPv5-DP-D16, built
    /// `-mfpu=fpv5-d16`. The FPU option is the SoC's; an STM32H7 has this one
    /// (DS12110 / DS12117, "Arm Cortex-M7 core with double-precision FPU").
    pub const CORTEX_M7FD: Config = Config {
        ext: Extensions::CORTEX_M7FD,
        ..Config::CORTEX_M7
    };

    /// A Cortex-M33: Armv8-M Mainline with the DSP extension and an
    /// eight-region PMSAv8 MPU, no FPU, three priority bits, and **no
    /// Security Extension** — the view an STM32U5 with `TZEN = 0` gives its
    /// firmware.
    ///
    /// No bit-band alias: Armv8-M dropped it, so a Cortex-M33's
    /// `0x22000000` is whatever the SoC maps there.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M33: Config = Config {
        ext: Extensions::CORTEX_M33,
        cpuid: CPUID_CORTEX_M33,
        bit_band: false,
        arch: Arch::V8mMainline,
        ..Config::CORTEX_M4
    };

    /// A Cortex-M33 with FPv5-SP-D16, built `-mfpu=fpv5-sp-d16`.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M33F: Config = Config {
        ext: Extensions::CORTEX_M33F,
        ..Config::CORTEX_M33
    };

    /// A Cortex-M35P: the Cortex-M33's architecture and options — Armv8-M
    /// Mainline, DSP, the eight-region PMSAv8 MPU, three priority bits, no
    /// bit-band and no Security Extension — with [`CPUID_CORTEX_M35P`].
    ///
    /// What the M35P adds over the M33 is physical: anti-tampering and
    /// fault-injection countermeasures, which software cannot see, and an
    /// optional two-way instruction cache of 2 to 16 KiB (*Arm Cortex-M35P
    /// r1p1 Lite Security Target*, §1.4). The preset is the part built
    /// **without** the cache, as every other preset here is cacheless:
    /// `CLIDR` and `CTR` read zero and `CCR.IC` is RAZ/WI.
    /// `tests/conformance/ledgers/cpu-arm-v8m.txt` lists all three gaps.
    ///
    /// A part whose designer included the Security Extension, running
    /// firmware that stays in Secure state, is this preset
    /// [`with_security`](Config::with_security)`(`[`Security::SecureOnly`]`)`.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M35P: Config = Config {
        ext: Extensions::CORTEX_M35P,
        cpuid: CPUID_CORTEX_M35P,
        ..Config::CORTEX_M33
    };

    /// A Cortex-M35P with its floating-point unit.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub const CORTEX_M35PF: Config = Config {
        ext: Extensions::CORTEX_M35PF,
        ..Config::CORTEX_M35P
    };

    /// A Cortex-M0 r0p0: ARMv6-M, two priority bits, SysTick, no `VTOR`, no
    /// MPU, no unprivileged execution and no bit-band.
    ///
    /// `CPUID` is `0x410CC200` (Cortex-M0 TRM, Table 4-1); everything else
    /// is DDI 0419E's fixed answer for the architecture.
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub const CORTEX_M0: Config = Config {
        requester: RequesterId::ANONYMOUS,
        endian: Endian::Little,
        ext: Extensions::CORTEX_M0,
        cpuid: CPUID_CORTEX_M0,
        priority_bits: 2,
        irq_lines: 32,
        mul_cycles: 1,
        bit_band: false,
        arch: Arch::V6m,
        reset_vtor: 0,
        vtor_mask: 0,
        syst_calib: SYST_CALIB_UNKNOWN,
        systick_ref_div: 0,
        mpu_regions: sys::MPU_REGIONS as u8,
        sau_regions: 0,
        idau: Idau::NONE,
        coprocessors: 0,
        l1: None,
    };

    /// A Cortex-M0+ r0p1 with every option a part usually ships: `VTOR`
    /// (bits `[31:8]`), the eight-region PMSAv6 MPU and unprivileged Thread
    /// mode. `CPUID` is `0x410CC601` (Cortex-M0+ TRM, Table 4-2).
    ///
    /// The options are the implementer's (Cortex-M0+ TRM, Table 1-1); a board
    /// whose silicon left the MPU out says `mpu = false`.
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub const CORTEX_M0PLUS: Config = Config {
        ext: Extensions::CORTEX_M0PLUS,
        cpuid: CPUID_CORTEX_M0PLUS,
        vtor_mask: 0xffff_ff00,
        ..Config::CORTEX_M0
    };

    /// An Arm SecurCore SC000: an ARMv6-M **PMSAv6** core — the eight-region
    /// PMSAv6 MPU, so unprivileged Thread mode too (DDI 0419E B3.5 makes the
    /// one require the other), and `VTOR` at `0xE000ED08` holding bits
    /// `[31:7]`. No MMU and no address remapping: the v6-M default memory
    /// map, with the MPU the only thing that can refuse an access.
    ///
    /// The SC000 Technical Reference Manual (ARM DDI 0456) is not publicly
    /// available. The PMSAv6 MPU and `VTOR` are the project owner's
    /// statement of the part; the `VTOR` width is CMSIS `core_sc000.h`'s
    /// (Apache-2.0). A board whose silicon left the MPU out says
    /// `mpu = false`. [`CPUID_SC000`] (r0p0, part number `0xC30`),
    /// `MPU_TYPE` (eight regions) and `CCR` (`0x208`) are as the project
    /// owner read them from SC000 silicon; another revision sets
    /// [`Config::cpuid`] (or the `cpuid` property).
    #[cfg(feature = "cpu-arm-v6m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v6m")))]
    pub const SC000: Config = Config {
        ext: Extensions::SC000,
        cpuid: CPUID_SC000,
        vtor_mask: 0xffff_ff80,
        ..Config::CORTEX_M0
    };

    /// Whether this is an ARMv6-M part.
    ///
    /// Always `false` in a build without `cpu-arm-v6m`, which is what lets
    /// the optimiser delete every v6-M branch from a v7-M-only core.
    #[must_use]
    #[inline]
    pub const fn is_v6m(&self) -> bool {
        #[cfg(feature = "cpu-arm-v6m")]
        {
            matches!(self.arch, Arch::V6m)
        }
        #[cfg(not(feature = "cpu-arm-v6m"))]
        {
            false
        }
    }

    /// Whether this is an Armv8-M Mainline part.
    ///
    /// Always `false` in a build without `cpu-arm-v8m`, which is what lets
    /// the optimiser delete every v8-M branch from a v7-M-only core.
    #[must_use]
    #[inline]
    pub const fn is_v8m(&self) -> bool {
        #[cfg(feature = "cpu-arm-v8m")]
        {
            matches!(self.arch, Arch::V8mMainline)
        }
        #[cfg(not(feature = "cpu-arm-v8m"))]
        {
            false
        }
    }

    /// Same configuration, booting from a different vector table — see
    /// [`Config::reset_vtor`]. The bits `VTOR` does not implement are
    /// dropped, as `VTOR` drops them — all of them on a part with none.
    #[must_use]
    pub const fn with_reset_vtor(mut self, vtor: u32) -> Config {
        self.reset_vtor = vtor & self.vtor_mask;
        self
    }

    /// A Cortex-M3: ARMv7-M without the DSP extension, so every `SADD8`,
    /// `QADD`, `SMLAD` and `PKHBT` traps as UNDEFINED.
    pub const CORTEX_M3: Config = Config {
        ext: Extensions::CORTEX_M3,
        cpuid: 0x412f_c231,
        ..Config::CORTEX_M4
    };

    /// An Arm SecurCore SC300: the SecurCore counterpart of the Cortex-M3 —
    /// ARMv7-M without the DSP extension, no FPU, the optional eight-region
    /// PMSAv7 MPU modelled present, three priority bits and the bit-band
    /// windows, all as [`Config::CORTEX_M3`].
    ///
    /// The SC300 Technical Reference Manual is not publicly available, so
    /// this preset rests on what is. CMSIS `core_sc300.h` (V5.1.0,
    /// Apache-2.0) gives the SCB and SCnSCB the Cortex-M3's layout — `ACTLR`
    /// with `DISMCYCINT`/`DISDEFWBUF`/`DISFOLD` only, `CPACR` for a part
    /// with no FPU, the MPU behind `__MPU_PRESENT` — plus an
    /// IMPLEMENTATION DEFINED `SFCR` at `0xE000EF90`, which reads as zero
    /// here. It also gives `VTOR` a `TBLBASE` bit at 29 and a 22-bit
    /// `TBLOFF` at `[28:7]` — the layout `core_cm3.h` gives a Cortex-M3
    /// before r2p1, rather than DDI 0403E's `[31:7]` — so `VTOR` implements
    /// bits `[29:7]` and no table above `0x3FFFFF80` can be selected (the
    /// Cortex-M3 preset here is r2p1 and keeps `[31:7]`). A board whose
    /// silicon left the MPU out says `mpu = false`. [`CPUID_SC300`] is the
    /// value read from r0p1 silicon (part number `0xC33`), not a published
    /// one; a board modelling another revision sets [`Config::cpuid`] (or
    /// the `cpuid` property).
    pub const SC300: Config = Config {
        ext: Extensions::SC300,
        cpuid: CPUID_SC300,
        vtor_mask: 0x3fff_ff80,
        ..Config::CORTEX_M3
    };

    /// Same configuration, with a different requester id.
    #[must_use]
    pub const fn with_requester(mut self, id: RequesterId) -> Config {
        self.requester = id;
        self
    }

    /// Same configuration, in the given byte order.
    #[must_use]
    pub const fn with_endian(mut self, endian: Endian) -> Config {
        self.endian = endian;
        self
    }

    /// Same configuration, with or without the bit-band alias windows.
    ///
    /// # Bit-banding belongs to the core
    ///
    /// The alias is decoded by the processor's own bus matrix, so it is the
    /// core's view of its address space and not a device, not a region and
    /// not a line in a `.machine` file. Three things follow, and each of
    /// them is wrong if the alias is modelled anywhere else:
    ///
    /// * it reaches **whatever** is mapped at the target, MMIO with read
    ///   side effects included, because the remap happens upstream of the
    ///   decode rather than inside some peripheral;
    /// * it is there even on a board that maps its SRAM somewhere else
    ///   entirely, because `0x22000000` aliases `0x20000000` whether or not
    ///   anything answers at `0x20000000`;
    /// * it disappears with the part, not with the board — which is exactly
    ///   what this flag is.
    ///
    /// The MPU sits *between* the core and that bus matrix, so an MPU region
    /// covering the bit-band region does not cover its alias. That is the
    /// hardware's behaviour and the reason CMSIS MPU setups have to describe
    /// both windows.
    #[must_use]
    pub const fn with_bit_band(mut self, bit_band: bool) -> Config {
        self.bit_band = bit_band;
        self
    }

    /// Same configuration, with the Security Extension modelled as
    /// `security` (see [`Security`]). Only an Armv8-M part can have it;
    /// [`ArmV7m::new`] holds any other architecture to [`Security::Absent`].
    #[must_use]
    pub const fn with_security(mut self, security: Security) -> Config {
        self.ext.security = security;
        self
    }

    /// Same configuration, with `regions` MPU regions (when the part has an
    /// MPU at all). Eight unless a part says otherwise; an Armv8-M MPU is
    /// built with up to sixteen ([`sys::MPU_SLOTS`]), which this clamps to.
    /// `MPU_TYPE.DREGION` reads it, and region numbers decode only the bits
    /// it needs.
    #[must_use]
    pub const fn with_mpu_regions(mut self, regions: u8) -> Config {
        self.mpu_regions = if regions as usize > sys::MPU_SLOTS {
            sys::MPU_SLOTS as u8
        } else {
            regions
        };
        self
    }

    /// Same configuration, with `regions` SAU regions — see
    /// [`Config::sau_regions`]. Clamped to [`sys::SAU_SLOTS`]; meaningful
    /// only with [`Security::SecureOnly`].
    #[must_use]
    pub const fn with_sau_regions(mut self, regions: u8) -> Config {
        self.sau_regions = if regions as usize > sys::SAU_SLOTS {
            sys::SAU_SLOTS as u8
        } else {
            regions
        };
        self
    }

    /// Same configuration, with the SoC's IDAU — see [`Config::idau`].
    #[must_use]
    pub const fn with_idau(mut self, idau: Idau) -> Config {
        self.idau = idau;
        self
    }

    /// Same configuration, with coprocessors on the numbers `mask` has set
    /// (bit *n* for `CP`*n*, 0-7) — see [`Config::coprocessors`].
    #[must_use]
    pub const fn with_coprocessors(mut self, mask: u8) -> Config {
        self.coprocessors = mask;
        self
    }

    /// Same configuration, with this level-1 memory system — see
    /// [`cache`]. Only a Cortex-M7 has one; giving one to another part
    /// models nothing that exists.
    #[must_use]
    pub const fn with_l1(mut self, l1: cache::L1) -> Config {
        self.l1 = Some(l1);
        self
    }

    /// Same configuration, with a different number of implemented priority
    /// bits. Clamped to `1..=8`.
    #[must_use]
    pub const fn with_priority_bits(mut self, bits: u8) -> Config {
        self.priority_bits = if bits == 0 {
            1
        } else if bits > 8 {
            8
        } else {
            bits
        };
        self
    }
}

impl Default for Config {
    fn default() -> Config {
        Config::CORTEX_M4
    }
}

/// The part names a `.machine` file may give as `part`.
///
/// The `f` spellings are only offered where the floating-point unit is
/// compiled in, so a board that asks for a Cortex-M4F in a build without the
/// `cpu-arm-v7m-fp` feature is rejected by the validator with the list of what
/// it could have said — rather than quietly getting a part with no FPU and
/// faulting on its first `VMOV`. The same goes for each architecture: a
/// `cortex-m33` needs `cpu-arm-v8m` and a `cortex-m0` needs `cpu-arm-v6m`,
/// and `cortex-m33f` needs both `cpu-arm-v8m` and the FPU — as do
/// `cortex-m35p` and `cortex-m35pf`.
/// The `security` property's values (see [`Security`]).
const SECURITY: &[&str] = &[
    "absent",
    "secure-only",
    #[cfg(feature = "cpu-arm-v8m")]
    "trustzone",
];

/// The `idau` property's values: [`Idau::ALL`] by name.
const IDAUS: &[&str] = &[Idau::NONE.name, Idau::RP2350.name, Idau::STM32U5.name];

/// The `cache` property's values (see [`cache::CacheMode`]).
const CACHE_MODES: &[&str] = &["coherent", "incoherent"];

/// The properties that describe a Cortex-M7's level-1 memory system.
const L1_PROPS: &[&str] = &["cache", "icache", "dcache", "itcm", "dtcm"];

/// The properties that attach a coprocessor, by coprocessor number.
const CP_PROPS: [&str; coproc::COPROCESSORS] =
    ["cp0", "cp1", "cp2", "cp3", "cp4", "cp5", "cp6", "cp7"];

const PARTS: &[&str] = &[
    #[cfg(feature = "cpu-arm-v6m")]
    "cortex-m0",
    #[cfg(feature = "cpu-arm-v6m")]
    "cortex-m0plus",
    // The spelling Arm's own documents use; `+` is an ordinary character in
    // a property string.
    #[cfg(feature = "cpu-arm-v6m")]
    "cortex-m0+",
    #[cfg(feature = "cpu-arm-v6m")]
    "sc000",
    "cortex-m3",
    "sc300",
    "cortex-m4",
    #[cfg(feature = "cpu-arm-v7m-fp")]
    "cortex-m4f",
    "cortex-m7",
    #[cfg(feature = "cpu-arm-v7m-fp")]
    "cortex-m7f",
    #[cfg(feature = "cpu-arm-v7m-fp")]
    "cortex-m7fd",
    #[cfg(feature = "cpu-arm-v8m")]
    "cortex-m33",
    #[cfg(all(feature = "cpu-arm-v8m", feature = "cpu-arm-v7m-fp"))]
    "cortex-m33f",
    #[cfg(feature = "cpu-arm-v8m")]
    "cortex-m35p",
    #[cfg(all(feature = "cpu-arm-v8m", feature = "cpu-arm-v7m-fp"))]
    "cortex-m35pf",
];

// ---------------------------------------------------------------------------
// The visible register file
// ---------------------------------------------------------------------------

/// The architectural register file, as a debugger, a test or a snapshot wants
/// it.
///
/// `MSP` and `PSP` are both here, whichever one `R13` currently is: a
/// debugger showing only the selected stack pointer is missing half of what
/// went wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Regs {
    /// `R0`–`R15`. `r[13]` is the selected stack pointer and `r[15]` the PC.
    pub r: [u32; 16],
    /// The main stack pointer.
    pub msp: u32,
    /// The process stack pointer.
    pub psp: u32,
    /// `xPSR`.
    pub xpsr: u32,
    /// `PRIMASK.PM`.
    pub primask: bool,
    /// `FAULTMASK.FM`.
    pub faultmask: bool,
    /// `BASEPRI`.
    pub basepri: u8,
    /// `CONTROL`.
    pub control: u32,
}

impl Regs {
    /// The state a power-on leaves behind, before the reset sequence runs.
    #[must_use]
    pub const fn new() -> Regs {
        Regs {
            r: [0; 16],
            msp: 0,
            psp: 0,
            xpsr: xpsr::T,
            primask: false,
            faultmask: false,
            basepri: 0,
            control: 0,
        }
    }

    /// The exception being handled, or [`Exception::THREAD`].
    #[must_use]
    pub const fn exception(&self) -> Exception {
        Exception((self.xpsr & xpsr::EXCEPTION) as u16)
    }

    /// Whether the core is in Handler mode.
    #[must_use]
    pub const fn in_handler(&self) -> bool {
        self.xpsr & xpsr::EXCEPTION != 0
    }
}

impl Default for Regs {
    fn default() -> Regs {
        Regs::new()
    }
}

impl fmt::Display for Regs {
    /// The one-line form a trace log wants.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, value) in self.r.iter().enumerate() {
            write!(f, "r{i}:{value:08x} ")?;
        }
        write!(
            f,
            "xpsr:{:08x} [{}{}{}{}{}] {}",
            self.xpsr,
            if self.xpsr & xpsr::N != 0 { 'N' } else { 'n' },
            if self.xpsr & xpsr::Z != 0 { 'Z' } else { 'z' },
            if self.xpsr & xpsr::C != 0 { 'C' } else { 'c' },
            if self.xpsr & xpsr::V != 0 { 'V' } else { 'v' },
            if self.xpsr & xpsr::Q != 0 { 'Q' } else { 'q' },
            self.exception()
        )
    }
}

// ---------------------------------------------------------------------------
// Interrupt inputs
// ---------------------------------------------------------------------------

/// How many `u32` words the external-interrupt level bitmap needs.
const IRQ_WORDS: usize = Exception::COUNT / 32;

/// The external interrupt inputs, kept outside the execution lock.
///
/// Atomics rather than fields under the mutex: a device asserting an IRQ from
/// inside a write the CPU itself issued would otherwise re-enter the CPU's own
/// critical section, which is a deadlock under `native-std` and a panic under
/// `single` (`ROADMAP.md` §4.7).
///
/// These are *levels*. A level-sensitive peripheral re-pends for as long as it
/// is asserted, which is what a device whose status register has not been
/// cleared does; an edge-triggered source writes `NVIC_ISPR` or `STIR`
/// instead and does not appear here at all.
#[derive(Debug)]
pub struct Lines {
    /// Filter absent inputs before they can wake a sleeper or become
    /// pending through either the ordinary or idle-skip path.
    irq_lines: u8,
    level: [AtomicU32; IRQ_WORDS],
    nmi: AtomicBool,
    reset: AtomicBool,
    /// The `hold` input: the core's supply is off and it runs nothing.
    hold: AtomicBool,
    /// The `rxev` input pulsed and the core has not yet taken the event.
    rxev: AtomicBool,
    /// How many times any input above has been written, modulo 2³².
    ///
    /// The run loop reads every input before every instruction, and between
    /// two instructions they have almost never moved. Each writer bumps this
    /// *after* its write, so a reader that finds it where it last saw it
    /// knows what it sampled then is still what is there — one load in place
    /// of eleven. See [`Lines::version`].
    version: AtomicU32,
    /// Whether the core is coupled to the other runnables on its board
    /// ([`Lines::couple`]): one load on every write, and all an uncoupled
    /// core pays.
    coupled: AtomicBool,
    /// What a coupled core's inputs are being held back with.
    gate: sync::Mutex<Gate>,
    /// For a coupled core that is asleep: the interrupt inputs whose rising
    /// would wake it — enabled and not active — as of the last time the
    /// scheduler asked ([`ArmV7m::parked`]). What tells a write that
    /// matters to the sleeper from one that does not (`Lines::defer`).
    wakes: [AtomicU32; IRQ_WORDS],
}

/// A coupled core's way to the scheduler, and the inputs it is holding back.
///
/// # Why inputs are held back
///
/// The deterministic scheduler runs one runnable at a time, each from where
/// it stands to the round's end. A wire another core drives part-way through
/// *its* turn reaches these atomics at once — and this core, whose turn
/// comes next, would find it from the first instruction of a turn that
/// starts where the round did: before, in guest time, the other core drove
/// it. So while this core waits for its turn the scheduler says *hold*
/// (`TickCursor::hold_input`) and ends the round at the driving
/// instruction; the write goes to [`Held`] instead, the core executes up to
/// that instant on the inputs it had, and the scheduler lets the held ones
/// go as the round closes ([`Lines::release`]).
///
/// # Why levels, and not a queue of writes
///
/// What is held is where each input *stands*, not the writes that got it
/// there. A device is not held back with its wire: the waiting core may, in
/// the turn it then takes, read the register that lowers the line again —
/// pop the FIFO whose interrupt was on its way — and a queued "raise"
/// replayed after that would leave the input high with nothing driving it.
/// So every write lands in [`Held`] for as long as there is one, a write of
/// the core's own turn lands in both, and letting go copies the levels over:
/// the inputs end at what their drivers hold them at.
#[derive(Debug, Default)]
struct Gate {
    cursor: Option<TickCursor>,
    held: Option<Held>,
}

/// The inputs as their drivers have them, while what the core samples is
/// behind ([`Gate`]).
#[derive(Debug)]
struct Held {
    level: [u32; IRQ_WORDS],
    nmi: bool,
    hold: bool,
    /// An `rxev` edge to latch. The latch itself is the core's to take, so
    /// only the edges that arrived are kept here.
    rxev: bool,
    /// A reset request to latch, likewise.
    reset: bool,
}

impl Default for Lines {
    fn default() -> Lines {
        Lines {
            irq_lines: IRQ_LINES as u8,
            level: [const { AtomicU32::new(0) }; IRQ_WORDS],
            nmi: AtomicBool::new(false),
            reset: AtomicBool::new(false),
            hold: AtomicBool::new(false),
            rxev: AtomicBool::new(false),
            version: AtomicU32::new(0),
            coupled: AtomicBool::new(false),
            gate: sync::Mutex::with_rank(LockRank::LEAF, Gate::default()),
            wakes: [const { AtomicU32::new(0) }; IRQ_WORDS],
        }
    }
}

impl Lines {
    /// Couple these inputs to the scheduler through `cursor`: from here on a
    /// write is held back whenever `cursor` says so ([`Gate`]).
    fn couple(&self, cursor: &TickCursor) {
        self.gate.lock().cursor = Some(cursor.clone());
        self.coupled.store(true, Ordering::Relaxed);
    }

    /// Whether a write to an input is to be kept from the core for now, and
    /// if there is a [`Held`] to keep it in — one already there, or one
    /// begun because the scheduler says to hold — put it there with `apply`.
    ///
    /// `false` means the caller applies the write to what the core samples,
    /// which it does for every write of an uncoupled core and for a coupled
    /// one's whenever the scheduler is not holding its inputs back.
    ///
    /// `wakes` is whether the write could end the core's sleep
    /// (`TickCursor::hold_input`): everything but an interrupt input
    /// falling, or rising while it is disabled or its handler is active.
    #[inline]
    fn defer(&self, wakes: bool, apply: impl FnOnce(&mut Held)) -> bool {
        if !self.coupled.load(Ordering::Relaxed) {
            return false;
        }
        self.defer_coupled(wakes, apply)
    }

    fn defer_coupled(&self, wakes: bool, apply: impl FnOnce(&mut Held)) -> bool {
        let mut gate = self.gate.lock();
        let hold = gate.cursor.as_ref().is_some_and(|c| c.hold_input(wakes));
        if gate.held.is_none() {
            if !hold {
                return false;
            }
            gate.held = Some(Held {
                level: self.snapshot(),
                nmi: self.nmi(),
                hold: self.held(),
                rxev: false,
                reset: false,
            });
        }
        if let Some(held) = gate.held.as_mut() {
            apply(held);
        }
        hold
    }

    /// Show the core the inputs that were held back ([`Gate`]): the
    /// scheduler's call, as the round they were held in closes.
    fn release(&self) {
        let Some(held) = self.gate.lock().held.take() else {
            return;
        };
        for (atomic, value) in self.level.iter().zip(held.level.iter()) {
            atomic.store(*value, Ordering::Release);
        }
        self.nmi.store(held.nmi, Ordering::Release);
        self.hold.store(held.hold, Ordering::Release);
        if held.rxev {
            self.rxev.store(true, Ordering::Release);
        }
        if held.reset {
            self.reset.store(true, Ordering::Release);
        }
        self.touch();
    }

    /// Drive the NMI input. Level-sensitive, like the rest of them: NMI is
    /// non-maskable, not edge-triggered (DDI 0403 B1.5.14).
    fn set_nmi(&self, asserted: bool) {
        if self.defer(asserted, |held| held.nmi = asserted) {
            return;
        }
        self.nmi.store(asserted, Ordering::Release);
        self.touch();
    }

    /// Record that an input was written. Always after the write, so that a
    /// reader who sees the new count sees the new value too.
    #[inline]
    fn touch(&self) {
        self.version.fetch_add(1, Ordering::Release);
    }

    /// The count of writes to the inputs.
    ///
    /// Unchanged since a sample means the sample still stands: every write
    /// — a level, NMI, `hold`, a reset request — ends by bumping it. The
    /// reset latch is the one input the reader itself writes (it takes the
    /// request), and that needs no bump: a taken latch is clear, and only a
    /// writer who bumps can set it again.
    ///
    /// On one thread, which is the deterministic scheduler and every test,
    /// this is exact: nothing can write an input between the load of the
    /// count and the use of the sample. With a writer on another thread a
    /// reader can load the count between that writer's store and its bump,
    /// and so act on the write one instruction later than a reader that
    /// sampled the input itself would have — an ordering between two threads
    /// that was never defined to begin with. The count wraps at 2³², which
    /// would take that many writes between two consecutive instructions to
    /// be mistaken for none.
    #[inline]
    fn version(&self) -> u32 {
        self.version.load(Ordering::Acquire)
    }

    fn nmi(&self) -> bool {
        self.nmi.load(Ordering::Acquire)
    }

    /// Drive the `hold` input.
    fn set_hold(&self, asserted: bool) {
        if self.defer(true, |held| held.hold = asserted) {
            return;
        }
        self.hold.store(asserted, Ordering::Release);
        self.touch();
    }

    /// Whether `hold` is asserted. One relaxed load: asked once a step.
    #[inline]
    fn held(&self) -> bool {
        self.hold.load(Ordering::Relaxed)
    }

    /// Drive the reset input. A high level latches a request; the sequence
    /// itself runs on the next step, because a reset is a signal and not a
    /// method call.
    fn set_reset(&self, asserted: bool) {
        if asserted {
            if self.defer(true, |held| held.reset = true) {
                return;
            }
            self.reset.store(true, Ordering::Release);
            self.touch();
        }
    }

    /// Latch an event on the `rxev` input.
    fn set_rxev(&self) {
        if self.defer(true, |held| held.rxev = true) {
            return;
        }
        self.rxev.store(true, Ordering::Release);
        self.touch();
    }

    /// Take the latched `rxev` event, if there is one. Shaped as
    /// [`Lines::take_reset`] is, and for its reason.
    fn take_rxev(&self) -> bool {
        self.rxev.load(Ordering::Acquire) && self.rxev.swap(false, Ordering::AcqRel)
    }

    /// Take the latched reset request, if there is one.
    ///
    /// A load before the read-modify-write: this is asked once per
    /// instruction, the answer is nearly always "no", and a `swap` is a
    /// locked operation on the hosts that have one even when nothing
    /// contends. A request that lands between the two is taken by the next
    /// step, which is where it would have landed had it arrived a moment
    /// later.
    fn take_reset(&self) -> bool {
        self.reset.load(Ordering::Acquire) && self.reset.swap(false, Ordering::AcqRel)
    }

    fn set(&self, irq: u16, asserted: bool) {
        let n = usize::from(irq);
        if n >= usize::from(self.irq_lines) {
            return;
        }
        let bit = 1u32 << (n % 32);
        let wakes = asserted && self.wakes[n / 32].load(Ordering::Relaxed) & bit != 0;
        if self.defer(wakes, |held| {
            if asserted {
                held.level[n / 32] |= bit;
            } else {
                held.level[n / 32] &= !bit;
            }
        }) {
            return;
        }
        if asserted {
            self.level[n / 32].fetch_or(bit, Ordering::Release);
        } else {
            self.level[n / 32].fetch_and(!bit, Ordering::Release);
        }
        self.touch();
    }

    fn get(&self, irq: u16) -> bool {
        let n = usize::from(irq);
        n < usize::from(self.irq_lines)
            && self.level[n / 32].load(Ordering::Acquire) & (1 << (n % 32)) != 0
    }

    fn snapshot(&self) -> [u32; IRQ_WORDS] {
        let mut out = [0u32; IRQ_WORDS];
        for (slot, atomic) in out.iter_mut().zip(self.level.iter()) {
            *slot = atomic.load(Ordering::Acquire);
        }
        out
    }

    /// [`Lines::snapshot`] into `out`, and whether any input is asserted at
    /// all.
    fn sample(&self, out: &mut [u32; IRQ_WORDS]) -> bool {
        let mut any = 0;
        for (slot, atomic) in out.iter_mut().zip(self.level.iter()) {
            *slot = atomic.load(Ordering::Acquire);
            any |= *slot;
        }
        any != 0
    }

    fn restore(&self, values: &[u32; IRQ_WORDS]) {
        // The inputs are being replaced wholesale — a power-on reset, a
        // snapshot — and nothing held back from the ones they replace
        // survives that.
        if self.coupled.load(Ordering::Relaxed) {
            self.gate.lock().held = None;
        }
        for (atomic, value) in self.level.iter().zip(values.iter()) {
            atomic.store(*value, Ordering::Release);
        }
        self.touch();
    }
}

// ---------------------------------------------------------------------------
// Input pins
// ---------------------------------------------------------------------------

/// How many external interrupts a `wire` statement may name.
///
/// Sixteen of the 256 exception numbers are the system exceptions, so 240 is
/// what is left — the most a Cortex-M4 or M7 implements. The shared port bank
/// accepts all 240 names. An ARMv6-M part ignores inputs at or above
/// [`Config::irq_lines`].
pub const IRQ_LINES: u32 = (Exception::COUNT - 16) as u32;

/// The pins the machine layer has taken, keeping the strong reference.
///
/// A net holds its sinks *weakly* (§4.3), so a pin nothing else keeps alive
/// dies the moment `sink` returns and the wire silently delivers to nothing.
/// The device owns them; the wire refers to them.
#[derive(Debug, Default)]
struct Pins {
    /// Pending pulse to reinstate after the machine replays wire levels.
    restored_reset: Option<bool>,
    interrupts: Vec<Arc<InterruptPin>>,
    nmi: Option<Arc<NmiPin>>,
    reset: Option<Arc<ResetPin>>,
    hold: Option<Arc<HoldPin>>,
    rxev: Option<Arc<RxevPin>>,
}

/// `SCR.SLEEPDEEP` (DDI 0403E.b B3.2.7): the sleep `WFI`/`WFE` enters is the
/// deep one, which is what the `SLEEPDEEP` output of the processor tells the
/// SoC's power controller.
const SCR_SLEEPDEEP: u32 = 1 << 2;

/// The core's outputs: `sysresetreq`, `sleepdeep` and `txev`.
///
/// A step notes what it left behind in two atomics while it holds the session
/// lock, and [`Outputs::flush`] drives the wires once the lock is released —
/// the re-entrancy contract's order, and it keeps a sink free to do whatever
/// it likes. `wired` keeps the whole thing off the path of a core nothing is
/// connected to, which is every core but a handful of SoC boards'.
#[derive(Debug)]
struct Outputs {
    wired: AtomicBool,
    sysresetreq: sync::Mutex<Option<WireSource>>,
    sleepdeep: sync::Mutex<Option<WireSource>>,
    /// Whether `sysresetreq` is connected: the step then hands the request
    /// to the wire instead of leaving the flag for an embedder to poll.
    reset_wired: AtomicBool,
    /// A `SYSRESETREQ` not yet pulsed.
    reset_due: AtomicBool,
    /// Asleep with `SCR.SLEEPDEEP` set, as of the last step.
    deep: AtomicBool,
    /// The level `sleepdeep` was last driven to.
    deep_driven: AtomicBool,
    txev: sync::Mutex<Option<WireSource>>,
    /// Whether `txev` is connected; a `SEV` is otherwise nobody's business
    /// but the core's own.
    txev_wired: AtomicBool,
    /// A `SEV` not yet pulsed on `txev`.
    txev_due: AtomicBool,
    /// Whether any of `deep`, `deep_driven`, `reset_due` and `txev_due` is
    /// set: the outputs are not all at rest. Worked out again from the four
    /// by everything that writes one of them ([`Outputs::settle`]), so that
    /// a step of a core that is awake and asked for nothing can find out
    /// with one load that it has nothing to note.
    busy: AtomicBool,
}

impl Outputs {
    fn new() -> Outputs {
        Outputs {
            wired: AtomicBool::new(false),
            sysresetreq: sync::Mutex::with_rank(LockRank::WIRE, None),
            sleepdeep: sync::Mutex::with_rank(LockRank::WIRE, None),
            reset_wired: AtomicBool::new(false),
            reset_due: AtomicBool::new(false),
            deep: AtomicBool::new(false),
            deep_driven: AtomicBool::new(false),
            txev: sync::Mutex::with_rank(LockRank::WIRE, None),
            txev_wired: AtomicBool::new(false),
            txev_due: AtomicBool::new(false),
            busy: AtomicBool::new(false),
        }
    }

    /// Whether a step that leaves nothing behind would have nothing to note:
    /// nothing is wired, or nothing is busy.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[inline]
    fn at_rest(&self) -> bool {
        !self.wired.load(Ordering::Relaxed) || !self.busy.load(Ordering::Relaxed)
    }

    /// Work `busy` out from the four flags it summarises. Called after
    /// anything has written one of them.
    fn settle(&self) {
        let busy = self.deep.load(Ordering::Relaxed)
            || self.deep_driven.load(Ordering::Relaxed)
            || self.reset_due.load(Ordering::Relaxed)
            || self.txev_due.load(Ordering::Relaxed);
        self.busy.store(busy, Ordering::Relaxed);
    }

    /// Record what a step left, under the session lock. No outward call.
    ///
    /// Returns whether [`Outputs::flush`] now has a wire to drive — the two
    /// tests it makes itself, so a caller that skips the flush on `false`
    /// skips nothing.
    ///
    /// Nearly every step is of a core that is awake, executed no `SEV`,
    /// asked for no reset, and finds the outputs at rest. There is then
    /// nothing to record and nothing to drive — `deep` is clear and stays
    /// so, nothing is due, and `sleepdeep` is already low — and that is
    /// answered first.
    #[inline]
    fn note(&self, state: &mut State, sev: bool) -> bool {
        if !self.wired.load(Ordering::Relaxed) {
            return false;
        }
        if !sev && !state.asleep && !state.sys.reset_requested && !self.busy.load(Ordering::Relaxed)
        {
            return false;
        }
        self.note_busy(state, sev)
    }

    /// [`Outputs::note`] for a step that left something, or that found the
    /// outputs not at rest.
    #[inline(never)]
    fn note_busy(&self, state: &mut State, sev: bool) -> bool {
        if sev && self.txev_wired.load(Ordering::Relaxed) {
            self.txev_due.store(true, Ordering::Relaxed);
        }
        let deep = state.asleep && state.sys.scr & SCR_SLEEPDEEP != 0;
        self.deep.store(deep, Ordering::Relaxed);
        if state.sys.reset_requested && self.reset_wired.load(Ordering::Relaxed) {
            state.sys.reset_requested = false;
            self.reset_due.store(true, Ordering::Relaxed);
        }
        self.settle();
        deep != self.deep_driven.load(Ordering::Relaxed)
            || self.reset_due.load(Ordering::Relaxed)
            || self.txev_due.load(Ordering::Relaxed)
    }

    /// Drive the wires to what was noted. **No lock held.**
    fn flush(&self) {
        // Whoever calls this may have written a flag first (a reset, a
        // snapshot load), wired or not.
        self.settle();
        if !self.wired.load(Ordering::Relaxed) {
            return;
        }
        let deep = self.deep.load(Ordering::Relaxed);
        if self.deep_driven.swap(deep, Ordering::Relaxed) != deep {
            let source = self.sleepdeep.lock().clone();
            if let Some(source) = source {
                source.set(Level::from_bool(deep));
            }
        }
        if self.reset_due.swap(false, Ordering::Relaxed) {
            // A pulse: the reset controller latches the rising edge.
            let source = self.sysresetreq.lock().clone();
            if let Some(source) = source {
                source.set(Level::High);
                source.set(Level::Low);
            }
        }
        if self.txev_due.swap(false, Ordering::Relaxed) {
            // `TXEV` is a single-cycle pulse; the far end latches the edge.
            let source = self.txev.lock().clone();
            if let Some(source) = source {
                source.set(Level::High);
                source.set(Level::Low);
            }
        }
        self.settle();
    }

    /// Drive `sleepdeep` whatever was last driven: a net that has just been
    /// built, or a state that has just been loaded.
    fn republish(&self) {
        let deep = self.deep.load(Ordering::Relaxed);
        self.deep_driven.store(deep, Ordering::Relaxed);
        self.settle();
        let source = self.sleepdeep.lock().clone();
        if let Some(source) = source {
            source.set(Level::from_bool(deep));
        }
    }
}

// ---------------------------------------------------------------------------
// The core
// ---------------------------------------------------------------------------

/// The `exc` code space: the exception number itself, as `IPSR` holds it.
///
/// Nine bits of `IPSR` (DDI 0403E.b B1.4.2, DDI 0553 "IPSR"), so 512 numbers
/// whatever the NVIC implements; a number no core here can take simply never
/// shows up in the report.
const EXCEPTION_CODES: u32 = 512;

/// The `exc` row for exception number `n`: its name, and whether it is an
/// interrupt.
///
/// Classified by number alone. NMI, PendSV, SysTick and the external
/// interrupts come from outside the instruction stream; the faults and
/// `SVCall` are raised by it. DebugMonitor is filed as synchronous: its
/// causes are overwhelmingly instruction-stream events — a `BKPT`, a DWT or
/// FPB match, a step — and the one external one (`DEMCR.MON_PEND`, an
/// external debug request) cannot be told apart by number (DDI 0403E.b C1.7).
///
/// No `s.`/`ns.` prefix for the Security Extension: the one option modelled
/// ([`Security::SecureOnly`]) never leaves Secure state, so every exception
/// is Secure and a prefix would only lengthen every row. A model of the
/// Non-secure world, where the banked exceptions (SVCall, PendSV, SysTick,
/// the configurable faults) can each be taken in either state, should add
/// one then.
fn exception_row(n: u32) -> (alloc::string::String, bool) {
    let fixed = match n {
        1 => Some(("reset", false)),
        2 => Some(("nmi", true)),
        3 => Some(("hardfault", false)),
        4 => Some(("memmanage", false)),
        5 => Some(("busfault", false)),
        6 => Some(("usagefault", false)),
        7 => Some(("securefault", false)),
        11 => Some(("svcall", false)),
        12 => Some(("debugmonitor", false)),
        14 => Some(("pendsv", true)),
        15 => Some(("systick", true)),
        _ => None,
    };
    match fixed {
        Some((name, interrupt)) => (name.to_string(), interrupt),
        None if n >= 16 => (alloc::format!("irq.{}", n - 16), true),
        // A reserved number: nothing pends one, but if something ever did,
        // the row still says which.
        None => (alloc::format!("exception.{n}"), false),
    }
}

/// The longest a core that was refused an idle skip goes on stepping before
/// it asks again, in cycles.
///
/// Asking costs a scan of the machine's lazily-advanced devices, each under
/// its slot's lock, and ends the stretch of steps the core was in. A skip is
/// refused when there is no room for one — the budget, a SysTick wrap or a
/// device's event is a cycle or two away — and then the honest thing is to
/// step up to whatever it is. Usually that takes a cycle. Where it does not
/// (a device that is looked at every cycle; an event the core stands on
/// that is delivered when the round closes) a core asking at every cycle
/// ran several times slower with skipping on than off, so the wait doubles
/// with each refusal in a row, up to this, and starts over at the first skip
/// made. What it gives up is a skip that became possible during the wait:
/// seven microseconds of a 150 MHz core, stepped instead.
const SKIP_BACKOFF_MAX: u64 = 1024;

/// How often, in instructions, a core with peers says where it has got to
/// (`core::sched::TickCursor::progress`).
const PROGRESS_EVERY: u32 = 64;

/// Why [`ArmV7m::run_stretch`] handed back to its caller.
#[derive(Debug, Clone, Copy)]
struct Paused {
    /// The core cannot run: it has no address space.
    stop: bool,
    /// An output changed and must be driven, with the session lock released.
    flush: bool,
    /// The core sits where an idle skip can start.
    idle: bool,
}

impl Paused {
    const STOP: Paused = Paused {
        stop: true,
        flush: false,
        idle: false,
    };
}

/// A board's opt-in service points for one budget. Only the address
/// filter runs under the session lock.
struct BranchHook<'a> {
    watch: BranchWatch,
    handle: &'a mut dyn FnMut(u32),
}

struct BranchWatch {
    matches: fn(u32) -> bool,
    /// An entry still waiting for a device. Leave the spin to the guest.
    waiting: Option<u32>,
    /// The stretch's allowance before the branch stopped it.
    resume: Option<u64>,
}

/// Everything the interpreter mutates, behind one lock.
struct Session {
    state: State,
    space: Option<Arc<AddressSpace>>,
    /// The spin detector's per-core state (`core::spin`).
    ///
    /// Beside the space rather than inside [`State`], and for the same reason
    /// the space is: neither is architectural. [`Device::load`] replaces the
    /// whole `State`, and a restore that also unplugged the detector the
    /// machine attached would be a diagnostic that quietly stops working after
    /// the first snapshot.
    spin: spin::Watch,
    /// The read caches and the decoder's memo (`exec::Caches`). Derived
    /// state: in no snapshot, and the read caches are emptied when the core
    /// is attached to another space.
    caches: exec::Caches,
    /// The idle-loop tracker (`core::idle`): derived wiring like `spin`, so a
    /// restore restarts it rather than carrying it.
    idle: idle::Tracker<exec::IdleSnap>,
    /// Exceptions taken, for the `exc` trace channel
    /// ([`core::trace::Exceptions`](rsemu_core::trace::Exceptions)), indexed
    /// by exception number.
    ///
    /// Here, beside `spin`, for the reason `spin` is: [`Exec`] already borrows
    /// the session, so the interpreter and every test helper reach it with no
    /// new argument, and [`Device::load`] and a reset replace only [`State`],
    /// so the count survives both and is in no snapshot and not in the state
    /// hash. Not in [`Lines`], which is shared with the wire sinks and would
    /// need its `Arc` threaded into [`Exec`] instead.
    exc: rsemu_core::trace::Exceptions,
    /// Where every reset reads the vector table from: [`Config::reset_vtor`]
    /// until [`ArmV7m::set_vtor`] says otherwise. Configuration rather than
    /// architectural state, so beside [`State`] and not in the snapshot.
    reset_vtor: u32,
    /// The cursor the machine layer hands every runnable device, to publish
    /// this core's position into as it runs (`core::sched::TickCursor`).
    /// Wiring, not architectural state, so it survives a snapshot restore.
    cursor: Option<TickCursor>,
    /// For the length of one [`ArmV7m::run_budget`] call, what to add to
    /// [`State::cycles`] to get this core's position in its own domain:
    /// the forest's anchor plus the debt carried in, minus the cycle count at
    /// entry. `None` outside a scheduled run, which publishes nothing.
    ///
    /// Re-anchored every call rather than publishing `cycles` raw: a reset
    /// or a snapshot load replaces `State` and with it the count, and the
    /// scheduler's anchor is the one number nothing in the guest can move.
    live_offset: Option<u64>,
    /// For the length of one [`ArmV7m::run_budget`] call, what the scheduler
    /// answers *did that access move the end of the budget?* from
    /// (`core::sched::Stops`). Taken once per call rather than found again
    /// after every access; `None` beside a `live_offset` of `None`.
    stops: Option<Stops>,
    /// The cores executing beside this one in a dispatched round, for the
    /// budget under way (`core::sched::Peers`).
    peers: Option<Peers>,
    /// For the length of one [`ArmV7m::run_budget`] call, the device
    /// deadline an idle skip last asked for (`TickCursor::next_device_event`),
    /// in the core's own position. Only ever used to *refuse* a skip without
    /// asking again — see [`ArmV7m::idle_skip_locked`] — so it cannot be
    /// stale in the direction that matters.
    idle_deadline: Option<u64>,
    /// The identity every access carries in `MemAttrs::requester`:
    /// [`Config::requester`], or — when that is anonymous — the id the machine
    /// layer assigned this core at realize. Wiring, like `cursor`.
    requester: RequesterId,
    /// What is attached to `CP0`-`CP7` ([`coproc`]). Wiring: a snapshot
    /// restore keeps it, and the coprocessor's state is its own device's.
    coprocessors: exec::Coprocessors,
    #[cfg(feature = "cpu-arm-v7m-observe")]
    observer: Option<Arc<dyn observe::Observer>>,
    /// The access watch a consumer attached (`core::exec::observe`,
    /// [`ExitingCore::set_access_watch`]), and what the interpreter keeps
    /// beside it. Configuration: a reset leaves it attached and a snapshot
    /// does not carry it.
    access: Option<alloc::boxed::Box<crate::observe32::Observing>>,
    /// The [`ExitReason::WATCH`] exit a scheduled run stopped on, until
    /// [`Device::take_access_stop`] takes it. Wiring, not guest state: never
    /// saved, and a reset leaves it.
    access_stop: Option<Exit>,
    /// The translated engine's runtime, on a core whose [`Engine`] is not
    /// the interpreter: built on first use, and **derived state** — in no
    /// snapshot, and dropped by a reset, a snapshot load and a new address
    /// space, every one of which can change what the bytes it translated
    /// mean (CLAUDE.md, "Devices").
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    jit: Option<alloc::boxed::Box<engine::Runtime>>,
    /// The exit the last stretch ended on, until
    /// [`ArmV7m::run_to_exit_ticks`] or [`ArmV7m::step_to_exit`] collects it.
    /// Not architectural: an exit is a message to the host, and the state it
    /// left behind is already in [`State`].
    exit: Option<Exit>,
}

impl Session {
    /// Whether an access pass is armed (`ExitingCore::access_pass`).
    fn access_pass(&self) -> bool {
        self.access
            .as_deref()
            .is_some_and(crate::observe32::Observing::pass)
    }

    /// Arm the access pass or take it back.
    ///
    /// The pass lives beside the watch, and with no watch attached what
    /// holds it is kept for it alone until it is spent — so the one field
    /// a stretch tests says whether there is anything to do.
    fn set_access_pass(&mut self, armed: bool) {
        match self.access.as_deref_mut() {
            Some(access) => access.set_pass(armed),
            None => self.access = crate::observe32::Observing::new(None, armed),
        }
        if self
            .access
            .as_deref()
            .is_some_and(crate::observe32::Observing::idle)
        {
            self.access = None;
        }
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("state", &self.state)
            .field("space", &self.space.as_ref().map(|s| s.name()))
            .finish()
    }
}

/// An ARMv7E-M core.
///
/// # Locking
///
/// Execution state sits behind one [`sync::Mutex`] at [`LockRank::BUS`]. That
/// rank rather than `DEVICE`, because a CPU is a bus master: it holds this
/// lock while calling into device models, which take their own `DEVICE`-ranked
/// locks, which drive `WIRE`-ranked lines. The ladder runs in the direction
/// calls travel.
///
/// The interrupt inputs are *not* under that lock — they are atomics, so a
/// device asserting an IRQ from inside a write the CPU itself issued cannot
/// re-enter the CPU's own critical section.
#[derive(Debug)]
pub struct ArmV7m {
    cfg: Config,
    lines: Arc<Lines>,
    pins: sync::Mutex<Pins>,
    outs: Outputs,
    session: sync::Mutex<Session>,
    /// The `cp<n>` properties: the machine-file path of the device on each
    /// coprocessor number, resolved at bind time.
    cp_links: [Option<alloc::string::String>; coproc::COPROCESSORS],
    /// The `interleave` property: zero, or the slice in cycles this core is
    /// coupled to the board's other runnables at ([`ArmV7m::set_interleave`]).
    interleave: u64,
    /// Which execution engine this core runs on. Fixed at construction and
    /// not snapshotted: a snapshot taken under one engine restores under the
    /// other (`ROADMAP.md` §0).
    engine: Engine,
    /// The [`ExitMask`], as its bits: which traps leave the core
    /// ([`ExitingCore`]). Configuration, like `engine` — no reset clears it
    /// and no snapshot carries it (`core::exec`).
    exits: AtomicU32,
}

impl ArmV7m {
    /// A core in its power-on state, with no address space.
    ///
    /// Two-phase construction (`ROADMAP.md` §4.4): nothing observable happens
    /// until [`attach_space`](ArmV7m::attach_space) and [`Device::realize`].
    /// The first [`step`](ArmV7m::step) runs the reset sequence, which is
    /// what reads `SP` and `PC` out of the vector table.
    ///
    /// Without the `cpu-arm-v7m-fp` feature, `cfg.ext.fp` is forced back to
    /// [`FpUnit::None`]: the unit is not compiled in, and a configuration that
    /// claimed one would make [`ArmV7m::config`] lie.
    ///
    /// An ARMv6-M configuration is held to what the architecture allows
    /// whatever fields it was built with: two priority bits, no DSP, no FPU,
    /// no bit-band, and no MPU without the unprivileged extension PMSAv6
    /// depends on (DDI 0419E B1.5.4, B3.1, B3.5).
    #[must_use]
    pub fn new(cfg: Config) -> ArmV7m {
        #[cfg(not(feature = "cpu-arm-v7m-fp"))]
        let cfg = Config {
            ext: Extensions {
                fp: FpUnit::None,
                ..cfg.ext
            },
            ..cfg
        };
        // The Security Extension is Armv8-M's; no other architecture has it.
        let cfg = if cfg.is_v8m() {
            cfg
        } else {
            Config {
                ext: Extensions {
                    security: Security::Absent,
                    ..cfg.ext
                },
                ..cfg
            }
        };
        let cfg = if cfg.is_v6m() {
            Config {
                ext: Extensions {
                    dsp: false,
                    fp: FpUnit::None,
                    mpu: cfg.ext.mpu && cfg.ext.unpriv,
                    ..cfg.ext
                },
                priority_bits: 2,
                irq_lines: cfg.irq_lines.clamp(1, 32),
                mul_cycles: if cfg.mul_cycles == 32 { 32 } else { 1 },
                bit_band: false,
                // No coprocessor instruction exists on ARMv6-M to reach one.
                coprocessors: 0,
                reset_vtor: cfg.reset_vtor & cfg.vtor_mask,
                ..cfg
            }
        } else {
            Config {
                irq_lines: IRQ_LINES as u8,
                mul_cycles: 1,
                ..cfg
            }
        };
        ArmV7m {
            cfg,
            lines: Arc::new(Lines {
                irq_lines: cfg.irq_lines,
                ..Lines::default()
            }),
            pins: sync::Mutex::with_rank(LockRank::DEVICE, Pins::default()),
            outs: Outputs::new(),
            session: sync::Mutex::with_rank(
                LockRank::BUS,
                Session {
                    state: State::new(&cfg),
                    space: None,
                    spin: spin::Watch::new(cfg.requester),
                    caches: exec::Caches::new(),
                    idle: idle::Tracker::new(),
                    exc: rsemu_core::trace::Exceptions::new(EXCEPTION_CODES),
                    reset_vtor: cfg.reset_vtor,
                    cursor: None,
                    live_offset: None,
                    stops: None,
                    peers: None,
                    idle_deadline: None,
                    requester: cfg.requester,
                    coprocessors: [const { None }; coproc::COPROCESSORS],
                    #[cfg(feature = "cpu-arm-v7m-observe")]
                    observer: None,
                    access: None,
                    access_stop: None,
                    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
                    jit: None,
                    exit: None,
                },
            ),
            cp_links: [const { None }; coproc::COPROCESSORS],
            interleave: 0,
            engine: Engine::Interp,
            exits: AtomicU32::new(ExitMask::NONE.bits()),
        }
    }

    /// Build one from machine-description properties.
    ///
    /// # Errors
    ///
    /// If a property has the wrong type or value, or a property nothing here
    /// accepts was given — a typo'd property that was silently ignored is an
    /// afternoon lost.
    pub fn from_props(props: &Props) -> Result<ArmV7m> {
        let mut r = props.reader();
        let part = if props.contains("part") {
            r.require_enum("part", PARTS)?
        } else {
            "cortex-m4"
        };
        let big_endian = r.or("big-endian", false)?;
        let priority_bits = r.or_range("priority-bits", 0u64, 0..=8)?;
        let dsp_override = r.or("dsp", true)?;
        let mpu_override = r.or("mpu", true)?;
        let bit_band_override = r.or("bit-band", true)?;
        let fp_override = r.or("fp", true)?;
        let vtor = r.or_range("vtor", 0u64, 0..=0xffff_ff80)?;
        let cpuid = if props.contains("cpuid") {
            Some(r.or_range("cpuid", 0u64, 0..=0xffff_ffff)? as u32)
        } else {
            None
        };
        let syst_calib =
            r.or_range("syst-calib", u64::from(SYST_CALIB_UNKNOWN), 0..=0xffff_ffff)? as u32;
        let systick_ref_div = r.or_range("systick-ref-div", 0u64, 0..=0xffff)? as u32;
        let security = if props.contains("security") {
            match r.require_enum("security", SECURITY)? {
                "secure-only" => Security::SecureOnly,
                #[cfg(feature = "cpu-arm-v8m")]
                "trustzone" => Security::TrustZone,
                _ => Security::Absent,
            }
        } else {
            Security::Absent
        };
        let mpu_regions = if props.contains("mpu-regions") {
            Some(r.or_range("mpu-regions", 0u64, 0..=sys::MPU_SLOTS as u64)? as u8)
        } else {
            None
        };
        let sau_regions = r.or_range("sau-regions", 0u64, 0..=sys::SAU_SLOTS as u64)? as u8;
        let idau = if props.contains("idau") {
            let name = r.require_enum("idau", IDAUS)?;
            Idau::ALL
                .iter()
                .copied()
                .find(|i| i.name == name)
                .unwrap_or(Idau::NONE)
        } else {
            Idau::NONE
        };
        let l1_props = L1_PROPS
            .iter()
            .copied()
            .filter(|name| props.contains(name))
            .collect::<Vec<_>>();
        let cache_mode = if props.contains("cache") {
            match r.require_enum("cache", CACHE_MODES)? {
                "incoherent" => Some(cache::CacheMode::Incoherent),
                _ => Some(cache::CacheMode::Coherent),
            }
        } else {
            None
        };
        let mut l1_sizes = [None; 4];
        for (n, name) in ["icache", "dcache", "itcm", "dtcm"].iter().enumerate() {
            if props.contains(name) {
                let size = r.or_size(name, 0)?;
                l1_sizes[n] = Some(u32::try_from(size).map_err(|_| {
                    Error::Property(alloc::format!("property `{name}`: {size} is too large"))
                })?);
            }
        }
        let idle_skip = r.or("idle-skip", false)?;
        let interleave = r.or_range("interleave", 0u64, 0..=u64::MAX)?;
        let engine = r.or_enum("engine", "interp", ENGINES)?;
        let mut cp_links = [const { None }; coproc::COPROCESSORS];
        let mut coprocessors = 0u8;
        for (n, name) in CP_PROPS.iter().enumerate() {
            if let Some(link) = r.optional_link(name)? {
                cp_links[n] = Some(alloc::string::String::from(link.as_str()));
                coprocessors |= 1 << n;
            }
        }
        let mut base = match part {
            #[cfg(feature = "cpu-arm-v6m")]
            "cortex-m0" => Config::CORTEX_M0,
            #[cfg(feature = "cpu-arm-v6m")]
            "cortex-m0plus" | "cortex-m0+" => Config::CORTEX_M0PLUS,
            #[cfg(feature = "cpu-arm-v6m")]
            "sc000" => Config::SC000,
            "cortex-m3" => Config::CORTEX_M3,
            "sc300" => Config::SC300,
            "cortex-m4" => Config::CORTEX_M4,
            "cortex-m4f" => Config::CORTEX_M4F,
            "cortex-m7" => Config::CORTEX_M7,
            "cortex-m7f" => Config::CORTEX_M7F,
            "cortex-m7fd" => Config::CORTEX_M7FD,
            #[cfg(feature = "cpu-arm-v8m")]
            "cortex-m33" => Config::CORTEX_M33,
            #[cfg(all(feature = "cpu-arm-v8m", feature = "cpu-arm-v7m-fp"))]
            "cortex-m33f" => Config::CORTEX_M33F,
            #[cfg(feature = "cpu-arm-v8m")]
            "cortex-m35p" => Config::CORTEX_M35P,
            #[cfg(all(feature = "cpu-arm-v8m", feature = "cpu-arm-v7m-fp"))]
            "cortex-m35pf" => Config::CORTEX_M35PF,
            // `require_enum` has already rejected anything else.
            _ => Config::CORTEX_M4,
        };
        if props.contains("irq-lines") || props.contains("mul-cycles") {
            if !base.is_v6m() {
                return Err(Error::Property(alloc::format!(
                    "properties `irq-lines` and `mul-cycles` require an ARMv6-M part ({part} here)"
                )));
            }
            base.irq_lines = r.or_range("irq-lines", u64::from(base.irq_lines), 1..=32)? as u8;
            base.mul_cycles = r.or_range("mul-cycles", u64::from(base.mul_cycles), 1..=32)? as u8;
            if !matches!(base.mul_cycles, 1 | 32) {
                return Err(Error::Property(alloc::format!(
                    "property `mul-cycles`: expected 1 or 32, got {}",
                    base.mul_cycles
                )));
            }
        }
        r.finish()?;
        if u64::from(base.vtor_mask) & vtor != vtor {
            // Not silently rounded: a vector table the core would then read
            // from somewhere other than where the board file said is a
            // reset into the weeds with nothing pointing at the cause. A
            // Cortex-M0 has no VTOR at all, so any non-zero value is wrong.
            return Err(Error::Property(if base.vtor_mask == 0 {
                alloc::format!("property `vtor`: {part} has no VTOR, so it always boots from 0")
            } else {
                alloc::format!(
                    "property `vtor`: {vtor:#x} is not a value {part}'s VTOR can hold \
                     (implemented bits {:#010x})",
                    base.vtor_mask
                )
            }));
        }
        if base.is_v6m() && priority_bits != 0 && priority_bits != 2 {
            // ARMv6-M's priority fields are two bits wide by definition
            // (DDI 0419E B1.5.4); there is no part to model with any other.
            return Err(Error::Property(alloc::format!(
                "property `priority-bits`: ARMv6-M ({part}) implements exactly 2, not {priority_bits}"
            )));
        }
        let mut cfg = Config {
            endian: if big_endian {
                Endian::Big
            } else {
                Endian::Little
            },
            ext: Extensions {
                dsp: base.ext.dsp && dsp_override,
                // `fp = false` on an `f` part is how a board models the same
                // silicon with the unit left out; there is no way to add one
                // to a part that does not have it, which is why this only
                // ever subtracts.
                fp: if fp_override {
                    base.ext.fp
                } else {
                    FpUnit::None
                },
                mpu: base.ext.mpu && mpu_override,
                unpriv: base.ext.unpriv,
                security,
            },
            reset_vtor: vtor as u32,
            cpuid: cpuid.unwrap_or(base.cpuid),
            syst_calib,
            systick_ref_div,
            // Like `mpu`, only ever subtracts: a Cortex-M4 integrator may
            // leave the bit-band out (the SAM D5x does, DS60001507N §10.1.3,
            // which puts peripherals at 0x42000000 where the alias would be),
            // and no part gains one it does not have.
            bit_band: base.bit_band && bit_band_override,
            ..base
        };
        if priority_bits != 0 {
            cfg = cfg.with_priority_bits(priority_bits as u8);
        }
        if let Some(regions) = mpu_regions {
            cfg = cfg.with_mpu_regions(regions);
        }
        if (sau_regions != 0 || !idau.regions.is_empty())
            && !(cfg.is_v8m() && security != Security::Absent)
        {
            // Not silently dropped: a board that asks for an SAU on a part
            // with no Security Extension would otherwise read zeros from it
            // with nothing pointing at why.
            return Err(Error::Property(alloc::format!(
                "properties `sau-regions` and `idau` need the Security Extension:                  an Armv8-M part with `security = \"secure-only\"` or \"trustzone\" ({part} here)"
            )));
        }
        if let Some(first) = l1_props.first() {
            let Some(mut l1) = cfg.l1 else {
                // Not silently dropped: a board that asks for a cache on a
                // part without one would get none and never know.
                return Err(Error::Property(alloc::format!(
                    "property `{first}`: {part} has no caches or TCMs; only a Cortex-M7 does"
                )));
            };
            if let Some(mode) = cache_mode {
                l1.mode = mode;
            }
            let [icache, dcache, itcm, dtcm] = l1_sizes;
            l1.icache = icache.unwrap_or(l1.icache);
            l1.dcache = dcache.unwrap_or(l1.dcache);
            l1.itcm = itcm.unwrap_or(l1.itcm);
            l1.dtcm = dtcm.unwrap_or(l1.dtcm);
            l1.validate()?;
            cfg = cfg.with_l1(l1);
        }
        cfg = cfg
            .with_sau_regions(sau_regions)
            .with_idau(idau)
            .with_coprocessors(coprocessors);
        // Refused rather than degraded: an engine that is silently not the
        // one asked for is how a translation path stays unmeasured.
        #[cfg(not(all(feature = "cpu-arm-v7m-lift", feature = "jit")))]
        if engine != "interp" {
            return Err(Error::Property(alloc::format!(
                "property `engine`: `{engine}` needs a build with the `cpu-arm-v7m-lift` and \
                 `jit` features; refused rather than interpreted silently"
            )));
        }
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        let engine = match engine {
            "interp" => Engine::Interp,
            _ if cfg.arch != Arch::V7m => {
                return Err(Error::Property(alloc::format!(
                    "property `engine`: `{engine}` is ARMv7-M only, and {part} is not; the \
                     frontend lifts nothing for it (`cpu::arm::v7m::lift`)"
                )));
            }
            "jit-host" => Engine::JitHost,
            _ => Engine::Jit,
        }
        // Never slower than the interpreter it stands in for: see
        // `Engine::effective`.
        .effective();
        #[cfg(not(all(feature = "cpu-arm-v7m-lift", feature = "jit")))]
        let engine = Engine::Interp;
        let mut cpu = ArmV7m::new(cfg).with_engine(engine);
        cpu.cp_links = cp_links;
        cpu.set_idle_skip(idle_skip);
        cpu.set_interleave(interleave);
        Ok(cpu)
    }

    /// Which execution engine this core runs on.
    #[must_use]
    pub fn engine(&self) -> Engine {
        self.engine
    }

    /// The same core, running on `engine`.
    ///
    /// A consuming builder because an engine is chosen when a core is built;
    /// a machine file reaches the same place through `engine = "jit"`. A part
    /// that is not ARMv7-M lifts nothing, so on a translated engine every
    /// one of its instructions is interpreted — correct, and no faster.
    #[must_use]
    pub fn with_engine(mut self, engine: Engine) -> ArmV7m {
        self.engine = engine;
        self
    }

    /// What this core's translated engine has done, or `None` on a core
    /// that is not running one or has not run since it was last reset or
    /// restored.
    ///
    /// A statistic and never a behaviour, so nothing here is in a snapshot.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))))]
    #[must_use]
    pub fn jit_stats(&self) -> Option<JitStats> {
        self.session.lock().jit.as_ref().map(|rt| rt.stats())
    }

    /// Put `coprocessor` on coprocessor number `cp` (0-7); see [`coproc`].
    ///
    /// The number must be one [`Config::coprocessors`] declares, because
    /// that is what makes its `CPACR` field exist: attaching to any other
    /// would leave a coprocessor nothing could ever enable. Returns whether
    /// it was attached.
    pub fn attach_coprocessor(&self, cp: u8, coprocessor: Arc<dyn Coprocessor>) -> bool {
        if cp as usize >= coproc::COPROCESSORS || self.cfg.coprocessors & (1 << cp) == 0 {
            return false;
        }
        self.session.lock().coprocessors[usize::from(cp)] = Some(coprocessor);
        true
    }

    /// Pulse the `rxev` input: an event from outside the processor, which
    /// sets the Event Register and ends a `WFE` sleep. What a wire into the
    /// `rxev` port does.
    pub fn signal_event(&self) {
        self.lines.set_rxev();
    }

    /// This core's configuration.
    #[must_use]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// The bit-band alias windows, if this core decodes them
    /// ([`Config::bit_band`]). The same answer a holder of a `dyn Device`
    /// gets from [`BIT_BAND`].
    #[must_use]
    pub fn bit_banding(&self) -> Option<BitBanding> {
        self.cfg.bit_band.then(BitBanding::new)
    }

    /// Read `S0`–`S31`.
    ///
    /// Separate from [`ArmV7m::regs`] rather than a field of [`Regs`]: a
    /// Cortex-M3 has no such registers, and a debugger that wants them can
    /// ask. Reading one here does **not** resolve a pending lazy push, which
    /// is deliberate — these are the architectural registers, and where the
    /// interrupted context's copy currently lives is `FPCAR`'s business.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-fp")))]
    #[must_use]
    pub fn s(&self, index: u8) -> u32 {
        self.session.lock().state.fp.s(index)
    }

    /// Write `Sn`.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-fp")))]
    pub fn set_s(&self, index: u8, value: u32) {
        self.session.lock().state.fp.set_s(index, value);
    }

    /// Read `FPSCR`.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-fp")))]
    #[must_use]
    pub fn fpscr(&self) -> u32 {
        self.session.lock().state.fp.fpscr
    }

    /// Write `FPSCR`, masked to the bits this core implements.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m-fp")))]
    pub fn set_fpscr(&self, value: u32) {
        self.session.lock().state.fp.fpscr = value & fp::fpscr::WRITABLE;
    }

    /// Read `MSPLIM` and `PSPLIM`, in that order (Armv8-M; both zero on an
    /// ARMv7-M part, which has neither).
    ///
    /// Separate from [`Regs`] for the reason [`ArmV7m::s`] is: a register
    /// most parts do not have is asked for, not carried.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    #[must_use]
    pub fn stack_limits(&self) -> (u32, u32) {
        let s = &self.session.lock().state;
        (s.msplim, s.psplim)
    }

    /// Write `MSPLIM` and `PSPLIM`. Bits `[2:0]` are RES0 and dropped;
    /// ignored on an ARMv7-M part.
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    pub fn set_stack_limits(&self, msplim: u32, psplim: u32) {
        if self.cfg.is_v8m() {
            let s = &mut self.session.lock().state;
            s.msplim = msplim & !7;
            s.psplim = psplim & !7;
        }
    }

    /// Keep the cursor the machine layer hands every runnable device, and
    /// publish this core's position into it on every data access while a
    /// scheduled budget runs.
    ///
    /// What makes a lazily advanced peripheral answer a poll at the cycle the
    /// load happens on: without it, a quantum's every access sees the device
    /// as it was when the quantum began.
    pub fn attach_cursor(&self, cursor: &TickCursor) {
        // This core ends a budget at an event a device takes on while it
        // runs (`run_stretch`), so the scheduler builds it the means to ask.
        cursor.stop_at_new_events();
        // And a sleep in a dispatched round keeps no further ahead than the
        // other core awake (`run_steps`, `core::sched::Peers`).
        cursor.pace_against_peers();
        if self.interleave != 0 {
            // Weak, because the cursor is kept by the inputs it lets go of.
            let lines = Arc::downgrade(&self.lines);
            cursor.couple(
                self.interleave,
                Arc::new(move || {
                    if let Some(lines) = lines.upgrade() {
                        lines.release();
                    }
                }),
            );
            self.lines.couple(cursor);
        }
        self.session.lock().cursor = Some(cursor.clone());
    }

    /// Couple this core to the other runnables on its board that ask the
    /// same, at a slice of `cycles`; zero, the default, leaves it as it was.
    /// Before the machine layer attaches the scheduler's cursor, which is
    /// when it takes effect.
    ///
    /// A core executes a scheduling round in one turn, and so does the core
    /// beside it, one after the other. What one does to the other's inputs
    /// — a `SEV` on `txev` wired to its `rxev`, an inter-processor FIFO's
    /// interrupt, any interrupt a shared peripheral raises because of a
    /// register write — therefore reaches it at an end of the round: the
    /// start, before it was done, or the end, up to a round after. Coupled,
    /// it reaches it at the instruction that did it
    /// (`core::sched::TickCursor::couple`, which has the rules and what
    /// they cost):
    ///
    /// * the inputs of a core waiting for its turn are held back, and the
    ///   core that drove one ends the round there;
    /// * a core asleep in `WFI`/`WFE` takes its turn last, and one going to
    ///   sleep ends the round if the other has yet to run — so a sleeper is
    ///   woken on the cycle of whatever woke it;
    /// * while two coupled cores are both awake, a round is at most
    ///   `cycles` long. That bounds what the first two rules cannot reach:
    ///   a signal to a core that is executing and already ahead, and
    ///   everything the two see of each other through memory.
    ///
    /// Deterministic threading only; a parallel run is as it was.
    pub fn set_interleave(&mut self, cycles: u64) {
        self.interleave = cycles;
    }

    /// Whether the core is asleep with nothing to wake it but an input, and
    /// for how many cycles from where its clock domain stands
    /// (`core::sched::Runnable::parked`).
    ///
    /// Asleep, and nothing the next step would take or wake on: no reset,
    /// no latched `rxev`, no NMI, nothing enabled pending, and no external
    /// input asserted that is enabled and not active — which the next step
    /// would pend. Decided without pending it here: asking must leave the
    /// core as it was.
    ///
    /// SysTick with its interrupt enabled wakes the core when it wraps, so
    /// that is how long the answer is good for; with nothing of the core's
    /// own counting towards an exception it is `u64::MAX`.
    fn parked(&self) -> Option<u64> {
        // A held core is parked whatever else is true of it: its supply or
        // its clock is off, it executes nothing, and nothing ends that but
        // the `hold` input falling — which is an input, and reaches the
        // scheduler as any other does. Without this two held cores on one
        // crystal took turns a slice at a time for as long as they were
        // held, which is the whole of a board's time in a low-power state.
        if self.lines.held() {
            return Some(u64::MAX);
        }
        let session = self.session.lock();
        let state = &session.state;
        if !state.asleep || state.locked_up || state.reset_pending {
            return None;
        }
        let lines = &*self.lines;
        // A latched `rxev` wakes the core only when the Event Register is
        // clear (`Exec::external_event`): one asleep with it set is in
        // `WFI`, takes the edge and sleeps on. That has to be told apart
        // here, because a snapshot is: `save` writes an untaken edge as
        // taken, so a restored core has no latch, and a core that answered
        // differently for having one would take different turns after a
        // restore than the machine it was saved from.
        let woken = lines.rxev.load(Ordering::Acquire) && !state.event;
        if lines.held() || lines.nmi() || woken || lines.reset.load(Ordering::Acquire) {
            return None;
        }
        let sys = &state.sys;
        if state.sleep_ends() {
            return None;
        }
        // Input `n` is exception `16 + n`: the bitmap of what an input rising
        // would newly pend — not active, not already pending — sixteen bits
        // down. Enabled, too, unless a `WFE` sleeper has `SCR.SEVONPEND`, for
        // which any new pend is an event. Wider than what would wake the core
        // (a masked interrupt does not), which only costs a step.
        let any = state.wfe && sevonpend_armed(sys);
        let can = |i: usize| {
            sys.enable.get(i).map_or(0, |e| {
                (if any { !0 } else { *e }) & !sys.active[i] & !sys.pending[i]
            })
        };
        let mut asserted = 0;
        for (i, (wakes, level)) in lines.wakes.iter().zip(lines.snapshot()).enumerate() {
            let mask = (can(i) >> 16) | (can(i + 1) << 16);
            wakes.store(mask, Ordering::Relaxed);
            asserted |= level & mask;
        }
        if asserted != 0 {
            return None;
        }
        // `SYST_CSR`: ENABLE, TICKINT. A counter at zero reloads on its
        // next clock and wraps a whole period after (`Sys::tick_systick`).
        let reload = u64::from(sys.syst_rvr & 0x00ff_ffff);
        if sys.syst_csr & 0b11 != 0b11 || reload == 0 {
            return Some(u64::MAX);
        }
        let wraps = match u64::from(sys.syst_cvr & 0x00ff_ffff) {
            0 => reload + 1,
            current => current,
        };
        let wraps = sys.systick_clocks(sys.syst_csr, wraps);
        Some(state.debt.saturating_add(wraps))
    }

    /// Give the core the address space it executes from.
    pub fn attach_space(&self, space: Arc<AddressSpace>) {
        let mut session = self.session.lock();
        session.space = Some(space);
        session.caches.rehome();
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        {
            session.jit = None;
        }
    }

    /// The address space this core executes from, if one is attached.
    #[must_use]
    pub fn space(&self) -> Option<Arc<AddressSpace>> {
        self.session.lock().space.clone()
    }

    /// The whole register file.
    #[must_use]
    pub fn regs(&self) -> Regs {
        let s = &self.session.lock().state;
        Regs {
            r: s.r,
            msp: s.msp(),
            psp: s.psp(),
            xpsr: s.xpsr,
            primask: s.primask,
            faultmask: s.faultmask,
            basepri: s.basepri,
            control: s.control,
        }
    }

    /// Overwrite the whole register file — a debugger, a test vector, a
    /// snapshot.
    ///
    /// The stack-pointer banking is re-derived from `CONTROL` and the mode
    /// afterwards, so `r[13]` and the `MSP`/`PSP` pair cannot be left
    /// disagreeing.
    pub fn set_regs(&self, regs: Regs) {
        let s = &mut self.session.lock().state;
        s.r = regs.r;
        s.xpsr = regs.xpsr;
        s.primask = regs.primask;
        s.faultmask = regs.faultmask;
        s.basepri = regs.basepri;
        s.control = regs.control;
        // Put both banks in place, then let `sync_stack` pick which is live.
        s.sp_is_psp = false;
        s.r[13] = regs.msp;
        s.sp_other = regs.psp;
        s.sync_stack();
        s.r[13] = if s.sp_is_psp { regs.psp } else { regs.msp };
        s.sp_other = if s.sp_is_psp { regs.msp } else { regs.psp };
    }

    /// Read one of the sixteen currently visible registers.
    #[must_use]
    pub fn reg(&self, index: u8) -> u32 {
        self.session.lock().state.r[(index & 0xf) as usize]
    }

    /// Write one of the sixteen currently visible registers.
    ///
    /// Writing `R15` sets the PC directly and does not interwork.
    pub fn set_reg(&self, index: u8, value: u32) {
        self.session.lock().state.r[(index & 0xf) as usize] = value;
    }

    /// The program counter.
    #[must_use]
    pub fn pc(&self) -> u32 {
        self.session.lock().state.r[15]
    }

    /// Set the program counter.
    pub fn set_pc(&self, value: u32) {
        self.session.lock().state.r[15] = value;
    }

    /// `xPSR`.
    #[must_use]
    pub fn xpsr(&self) -> u32 {
        self.session.lock().state.xpsr
    }

    /// Write `xPSR`.
    pub fn set_xpsr(&self, value: u32) {
        let s = &mut self.session.lock().state;
        s.xpsr = value;
        s.sync_stack();
    }

    /// The main stack pointer.
    #[must_use]
    pub fn msp(&self) -> u32 {
        self.session.lock().state.msp()
    }

    /// The process stack pointer.
    #[must_use]
    pub fn psp(&self) -> u32 {
        self.session.lock().state.psp()
    }

    /// The exception currently being handled, or [`Exception::THREAD`].
    #[must_use]
    pub fn current_exception(&self) -> Exception {
        self.session.lock().state.current_exception()
    }

    /// The current execution priority (DDI 0403 B1.5.4).
    #[must_use]
    pub fn execution_priority(&self) -> i32 {
        self.session.lock().state.execution_priority()
    }

    /// Cycles executed since power-on. See `exec`'s timing model.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.session.lock().state.cycles
    }

    /// Whether the core is asleep in `WFI` or `WFE`.
    #[must_use]
    pub fn is_asleep(&self) -> bool {
        self.session.lock().state.asleep
    }

    /// Whether the core has locked up: a fault at a priority no handler can
    /// preempt. Nothing but a reset gets out (DDI 0403 B1.5.15).
    #[must_use]
    pub fn is_locked_up(&self) -> bool {
        self.session.lock().state.locked_up
    }

    /// Whether a reset sequence is still owed.
    #[must_use]
    pub fn reset_pending(&self) -> bool {
        self.session.lock().state.reset_pending
    }

    /// Whether the guest asked for a system reset through `AIRCR.SYSRESETREQ`.
    ///
    /// The core cannot reset the machine — what a system reset does is the
    /// machine's business — so this is a flag the machine polls and clears.
    #[must_use]
    pub fn reset_requested(&self) -> bool {
        self.session.lock().state.sys.reset_requested
    }

    /// Clear the `SYSRESETREQ` flag, having acted on it.
    pub fn clear_reset_request(&self) {
        self.session.lock().state.sys.reset_requested = false;
    }

    /// How many accesses the address space refused, and where the last one
    /// was.
    #[must_use]
    pub fn bus_faults(&self) -> (u64, u32) {
        let s = &self.session.lock().state;
        (s.faults, s.last_fault)
    }

    /// The comment field of the most recent `SVC`.
    ///
    /// The architecture does not give hardware this value — a handler reads
    /// the instruction back out of memory — but a host implementing
    /// semihosting wants it without doing that.
    #[must_use]
    pub fn last_svc(&self) -> u8 {
        self.session.lock().state.last_svc
    }

    /// The comment field of the most recent `BKPT`.
    #[must_use]
    pub fn last_bkpt(&self) -> u8 {
        self.session.lock().state.last_bkpt
    }

    /// Do something with the NVIC, SCB, SysTick and MPU state.
    ///
    /// The whole block is reachable through guest memory at `0xE000E000`;
    /// this is the same state for a debugger, a machine that wants to seed
    /// `VTOR`, or a test.
    pub fn with_sys<T>(&self, f: impl FnOnce(&mut Sys) -> T) -> T {
        let mut session = self.session.lock();
        let out = f(&mut session.state.sys);
        // The SAU may have been written: what the interpreter remembers of
        // security attribution is asked for again.
        #[cfg(feature = "cpu-arm-v8m")]
        {
            session.state.sec = exec::tz::SecCache::new();
        }
        out
    }

    /// Whether the PE is in Non-secure state. Always `false` on a part
    /// without both security states ([`Security::TrustZone`]).
    #[cfg(feature = "cpu-arm-v8m")]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v8m")))]
    #[must_use]
    pub fn non_secure(&self) -> bool {
        self.session.lock().state.ns
    }

    /// The whole architectural state, for a test to arrange.
    #[cfg(all(test, any(feature = "cpu-arm-v8m", feature = "cpu-arm-v7m-fp")))]
    fn with_state<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        let mut session = self.session.lock();
        let out = f(&mut session.state);
        // What the test changed may be what the attribution cache was
        // computed from.
        #[cfg(feature = "cpu-arm-v8m")]
        {
            session.state.sec = exec::tz::SecCache::new();
        }
        out
    }

    /// Where the vector table is.
    #[must_use]
    pub fn vtor(&self) -> u32 {
        self.session.lock().state.sys.vtor
    }

    /// Move the vector table, **and** make that where every later reset
    /// boots from.
    ///
    /// A machine whose boot ROM is not at zero calls this before the first
    /// step — the same thing [`Config::reset_vtor`] says at construction.
    /// A guest's own write to `VTOR` moves only the live value, which the
    /// next reset puts back.
    pub fn set_vtor(&self, value: u32) {
        let mut session = self.session.lock();
        // Only the bits this part's `VTOR` implements — none on a
        // Cortex-M0, whose vector table cannot move.
        session.state.sys.vtor = value & self.cfg.vtor_mask;
        session.reset_vtor = value & self.cfg.vtor_mask;
    }

    /// Drive external interrupt `irq`'s input. Level-sensitive: it re-pends
    /// for as long as it is asserted.
    ///
    /// `asserted` is the logical level, not the pin's: inverting an
    /// active-low signal belongs to whatever models the wire.
    pub fn set_irq(&self, irq: u16, asserted: bool) {
        self.lines.set(irq, asserted);
    }

    /// Whether external interrupt `irq`'s input is asserted.
    #[must_use]
    pub fn irq_asserted(&self, irq: u16) -> bool {
        self.lines.get(irq)
    }

    /// Drive the non-maskable interrupt input. Level-sensitive, like the
    /// external ones.
    pub fn set_nmi(&self, asserted: bool) {
        self.lines.set_nmi(asserted);
    }

    /// Whether the NMI input is asserted.
    #[must_use]
    pub fn nmi_asserted(&self) -> bool {
        self.lines.nmi()
    }

    /// A handle on the core's interrupt input latches.
    ///
    /// What [`InterruptPin`], [`NmiPin`] and [`ResetPin`] are built on, and
    /// deliberately *not* a handle on the core: a pin that held the core alive
    /// would close a reference cycle §4.3 forbids. A machine file never needs
    /// this — [`Device::sink`] builds the pins — but a downstream SoC crate
    /// wiring the core up by hand does.
    #[must_use]
    pub fn lines(&self) -> Arc<Lines> {
        Arc::clone(&self.lines)
    }

    /// Cycles owed to the next budget — see [`run_budget`](ArmV7m::run_budget).
    #[must_use]
    pub fn cycle_debt(&self) -> u64 {
        self.session.lock().state.debt
    }

    /// Make external interrupt `irq` pending once, the way a write to
    /// `NVIC_ISPR` or `STIR` would.
    ///
    /// This is the edge-triggered path: the bit stays pending until the
    /// handler is entered or software clears it, and nothing re-asserts it.
    pub fn pend_irq(&self, irq: u16) {
        if irq < u16::from(self.cfg.irq_lines) {
            let state = &mut self.session.lock().state;
            // As the write would: with `SCR.SEVONPEND`, an exception that
            // becomes pending is an event (DDI 0403E B1.5.18) — with both
            // security states, by the `SCR` of the state it targets.
            let before = sevonpend_armed(&state.sys).then(|| pend_bits(&state.sys));
            state.sys.set_pending(Exception(irq + 16), true);
            if let Some(before) = before
                && sevonpend_event(&state.sys, &before)
            {
                state.event = true;
            }
        }
    }

    /// Request a reset sequence without changing any register.
    ///
    /// It runs on the next [`step`](ArmV7m::step), because a reset is a
    /// signal rather than a method call.
    pub fn request_reset(&self) {
        self.session.lock().state.reset_pending = true;
    }

    /// Execute one reset sequence, one exception entry, or one instruction.
    ///
    /// Returns the cycles charged: zero if there is no address space, which
    /// the caller must treat as "stop", not "retry". A sleeping core returns
    /// one cycle per call and keeps sleeping.
    pub fn step(&self) -> u64 {
        self.step_tracked().0
    }

    /// [`step`](ArmV7m::step), and whether the core now sits where an idle
    /// skip can start ([`ArmV7m::idle_skip`]): at the head of a confirmed
    /// idle loop, or asleep with nothing pending.
    pub fn step_idle(&self) -> (u64, bool) {
        self.step_tracked()
    }

    /// One step, which is a stretch of one cycle's allowance: every step
    /// charges at least one, so the stretch ends after exactly one — an
    /// instruction, an exception entry, a cycle asleep or a cycle held. One
    /// loop behind both doors, so they cannot come to disagree.
    fn step_tracked(&self) -> (u64, bool) {
        let mut used = 0;
        let mut sampled = 0;
        let paused = self.run_stretch(
            &mut self.session.lock(),
            &mut 1,
            &mut used,
            0,
            &mut sampled,
            None,
        );
        if paused.flush {
            self.outs.flush();
        }
        (used, paused.idle)
    }

    /// Step until `allowance` cycles have been charged, or the core has no
    /// address space to run in; returns the cycles charged and the allowance
    /// it ended with, which is lower than the one it was given when the
    /// scheduler moved the end of the budget in ([`ArmV7m::run_stretch`]).
    ///
    /// What [`step_idle`](ArmV7m::step_idle) and
    /// [`idle_skip`](ArmV7m::idle_skip) called in a loop do, with one
    /// difference that is not visible to the guest: the session lock is held
    /// from one instruction to the next instead of being taken and released
    /// around each. An uncontended lock is still two atomic read-modify-write
    /// operations, and at one pair per instruction they were a fifth of the
    /// interpreter's time.
    ///
    /// Everything that happened between two steps still happens there, in
    /// the same order. The inputs are sampled before each step — `hold`
    /// first, then the interrupt levels, NMI and the reset latch — because a
    /// device may move any of them from inside an access the step before
    /// made. The outputs are driven after the step that changed them and
    /// before anything else, **with the lock released**: a sink is free to
    /// call back into this core (the reset controller `sysresetreq` reaches
    /// does exactly that), which is the re-entrancy contract and the reason
    /// the lock cannot simply be held across the flush.
    fn run_steps(&self, mut allowance: u64, mut hook: Option<BranchHook<'_>>) -> (u64, u64) {
        let mut used = 0u64;
        let mut session = self.session.lock();
        // When a skip was last refused, and for how long not to ask again
        // (`SKIP_BACKOFF_MAX`).
        let mut ask_from = 0u64;
        let mut backoff = 1u64;
        // The inputs' write count as the stretch last sampled them: what a
        // sleep paced against peers wakes on a change from, so that a signal
        // that landed between that sample and the sleep is not slept through.
        let mut sampled = self.lines.version();
        while used < allowance {
            let paused = self.run_stretch(
                &mut session,
                &mut allowance,
                &mut used,
                ask_from,
                &mut sampled,
                hook.as_mut().map(|h| &mut h.watch),
            );
            // A self-branch only interrupted the stretch. Resume with the
            // same accounting, including any earlier stop a device set.
            let branch = hook.as_mut().and_then(|h| {
                allowance = h.watch.resume.take()?;
                Some(h)
            });
            if paused.flush || branch.is_some() {
                let pc = session.state.r[15];
                drop(session);
                if paused.flush {
                    self.outs.flush();
                }
                if let Some(h) = branch {
                    (h.handle)(pc);
                    session = self.session.lock();
                    if session.state.r[15] == pc {
                        h.watch.waiting = Some(pc);
                    }
                    // Board code may have changed registers or memory.
                    session.idle.restart();
                    session.idle_deadline = None;
                } else {
                    session = self.session.lock();
                }
                // An output is another device's input, and `txev` is
                // another core's: if that core is coupled and has yet to
                // take its turn, this one's ends here
                // (`TickCursor::hold_input`) — asked as a step asks after an
                // access (`Exec::settle`), with the same answer.
                if let (Some(stops), Some(offset)) = (&session.stops, session.live_offset)
                    && stops.touched()
                {
                    let here = offset.wrapping_add(session.state.cycles);
                    if let Some(at) = stops.settle_touched(here) {
                        allowance = allowance.min(used.saturating_add(at.saturating_sub(here)));
                    }
                }
            }
            if paused.stop {
                break;
            }
            if paused.idle && used < allowance {
                let mut room = allowance - used;
                // In a dispatched round with peers, no further than the
                // slowest one awake has got (`core::sched::Peers`): asleep,
                // waiting for it with the session lock released; in a loop,
                // only as far as it is, the rest of the loop stepped.
                let mut ends = false;
                if let Some((peers, cursor, here)) = Self::paced(&session) {
                    if session.state.asleep {
                        drop(session);
                        let (to, end) =
                            peers.sleep(&cursor, here, here.saturating_add(room), || {
                                self.lines.version() != sampled
                            });
                        session = self.session.lock();
                        ends = end;
                        // One more than the cycles to sleep: the skip always
                        // leaves its last one to be stepped.
                        room = room.min(to.saturating_sub(here).saturating_add(1));
                    } else if let Some(bound) = peers.awake_bound() {
                        room = room.min(bound.saturating_sub(here));
                    }
                }
                let external = self.lines.snapshot();
                let nmi = self.lines.nmi();
                let n = Self::idle_skip_locked(&mut session, &external, nmi, room);
                used += n;
                if ends {
                    // The round closes where a peer stopped, and this core
                    // with it.
                    allowance = allowance.min(used);
                }
                if n == 0 {
                    ask_from = used.saturating_add(backoff);
                    backoff = (backoff * 2).min(SKIP_BACKOFF_MAX);
                } else {
                    backoff = 1;
                }
            }
        }
        (used, allowance)
    }

    /// Step under the session lock, adding to `used`, until it reaches
    /// `allowance` or a step leaves something only the caller can do:
    /// drive an output with the lock released, skip an idle loop, stop.
    ///
    /// One [`Exec`] for the whole stretch. Building one borrows a dozen
    /// things out of the session and moves them into place, which is not
    /// much, but it was being done for every instruction.
    ///
    /// # The allowance can move in
    ///
    /// A step that reached a lazily advanced device may have given it an
    /// event inside this budget — the write that enables a timer — and the
    /// scheduler delivers a device its own events at the end of a round, so
    /// the round has to end there; left alone, a timer enabled in the middle
    /// of a round is first looked at when the round ends and the periods
    /// that elapsed arrive as one update (`TickCursor::settle`).
    ///
    /// So the step asks after every data access that leaves for the address
    /// space (`Exec::settle`), which is two loads and a branch for an access
    /// plain memory served, and keeps the stretch's allowance where the
    /// answer can lower it (`Exec::room`). The loop reads the allowance from
    /// there between steps, in place of the copy it used to hold, so a step
    /// that reached no device costs the loop nothing it did not cost before.
    ///
    /// When the answer is a position short of the budget's end, the
    /// allowance comes down to it, and everything downstream is what already happens
    /// at a budget's end: the loop stops at the first instruction boundary
    /// at or past it, an idle skip is bounded by what is left, a held core
    /// counts its cycles up to it, and [`run_budget`](ArmV7m::run_budget)
    /// reports the lowered allowance as consumed and carries the overrun as
    /// debt. The test that stops the core is the budget test, at an
    /// instruction boundary, which is what would make any other engine of
    /// this core stop on the same instruction.
    ///
    /// # Not asking about a skip that was just refused
    ///
    /// A step that leaves the core where a skip can start ends the stretch,
    /// so that the caller can make one — unless `used` has not passed
    /// `ask_from`, where the caller says a skip was refused a moment ago
    /// (`SKIP_BACKOFF_MAX`) and the stretch carries on stepping instead.
    /// Stepping and skipping come to the same state, so when to ask is a
    /// question of cost alone.
    fn run_stretch(
        &self,
        session: &mut Session,
        allowance: &mut u64,
        used: &mut u64,
        ask_from: u64,
        sampled: &mut u32,
        watch: Option<&mut BranchWatch>,
    ) -> Paused {
        if session.space.is_none() {
            // Nowhere to run, so the step is refused — but not before it
            // has taken the reset latch, the way every step that is not
            // held does.
            if !self.lines.held() {
                let state = &mut session.state;
                if self.lines.take_reset() {
                    state.reset_pending = true;
                }
                if state.reset_pending {
                    state.sys.vtor = session.reset_vtor;
                }
            }
            return Paused::STOP;
        }
        let Session {
            state,
            space,
            spin,
            caches,
            idle,
            exc,
            reset_vtor,
            cursor,
            live_offset,
            stops,
            peers,
            idle_deadline: _,
            requester,
            coprocessors,
            #[cfg(feature = "cpu-arm-v7m-observe")]
            observer,
            access,
            access_stop: _,
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            jit,
            exit,
        } = session;
        let Some(shared) = space.as_ref() else {
            return Paused::STOP;
        };
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        let mut jit = match self.engine {
            Engine::Interp => None,
            #[cfg(feature = "cpu-arm-v7m-observe")]
            _ if observer.is_some() => None,
            // A block is built without the report in it, so none runs while
            // an access watch is attached (`core::exec::observe`, "What an
            // engine has to do": decline).
            _ if access.is_some() => None,
            _ if watch.is_some() => {
                // Interpreted stores and the handler can both write code
                // without going through the translator's dirty-page log.
                *jit = None;
                None
            }
            engine => Some(jit.get_or_insert_with(|| {
                alloc::boxed::Box::new(engine::Runtime::new(
                    engine,
                    self.cfg.arch,
                    self.cfg.ext,
                    shared,
                ))
            })),
        };
        let space: &AddressSpace = shared;
        let reset_vtor = *reset_vtor;
        let live = cursor.as_ref().zip(*live_offset);
        let mut exec = Exec::new(state, space, &self.cfg, spin, caches, idle, exc)
            .with_requester(*requester)
            .with_coprocessors(coprocessors)
            .with_live(live)
            .with_stops(stops.as_ref(), *allowance, *used)
            .with_branch_watch(watch)
            .with_exits(ExitMask::from_bits(self.exits.load(Ordering::Relaxed)));
        exec.set_access_watch(access.as_deref_mut());
        #[cfg(feature = "cpu-arm-v7m-observe")]
        exec.set_observer(observer.as_deref());
        // The inputs as last sampled, and the write count they were sampled
        // at ([`Lines::version`]). Sampled again whenever the count has
        // moved, in the order a step always has: `hold` first, and nothing
        // else — the reset latch least of all — while it is asserted.
        let mut seen = None;
        let mut held = false;
        // Instructions since the core last told its peers where it is.
        let mut quiet = 0u32;
        let mut levels = [0u32; IRQ_WORDS];
        let mut nmi = false;
        // The allowance is the step's to lower (`Exec::settle`), so it is
        // read from there between steps and handed back on the way out.
        let paused = loop {
            if *used >= exec.room() {
                break Paused {
                    stop: false,
                    flush: false,
                    idle: false,
                };
            }
            let version = self.lines.version();
            let mut reset = false;
            if seen != Some(version) {
                seen = Some(version);
                *sampled = version;
                held = self.lines.held();
                if !held {
                    let asserted = self.lines.sample(&mut levels);
                    // No input asserted is no levels at all, which the step
                    // reads as it would eight words of zero.
                    exec.set_levels(asserted.then_some(&levels));
                    nmi = self.lines.nmi();
                    reset = self.lines.take_reset();
                    if self.lines.take_rxev() {
                        exec.external_event();
                    }
                }
            }
            if held {
                // One cycle of a core whose supply is off: time passes and
                // nothing else does — no fetch, no SysTick, no wake-up. What
                // ends it is the reset the power controller raises on the
                // way back up.
                let state = exec.state_mut();
                state.cycles = state.cycles.wrapping_add(1);
                *used += 1;
                continue;
            }
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            let (n, idle, flush) = match jit.as_deref_mut() {
                Some(rt) => self.advance_exec(rt, &mut exec, reset_vtor, nmi, reset, version),
                None => self.step_exec(&mut exec, reset_vtor, nmi, reset),
            };
            #[cfg(not(all(feature = "cpu-arm-v7m-lift", feature = "jit")))]
            let (n, idle, flush) = self.step_exec(&mut exec, reset_vtor, nmi, reset);
            *used += n;
            if peers.is_some() {
                quiet += 1;
                if quiet >= PROGRESS_EVERY {
                    quiet = 0;
                    if let (Some(cursor), Some(offset)) = (cursor.as_ref(), *live_offset) {
                        let here = offset.wrapping_add(exec.state_mut().cycles);
                        cursor.progress(here);
                        // A peer returned short of where this budget ends:
                        // it stopped at an event and the round closes there,
                        // so this core stops too
                        // (`core::sched::Peers::gone_bound`).
                        let end = here.saturating_add(exec.room().saturating_sub(*used));
                        if peers
                            .as_ref()
                            .and_then(Peers::gone_bound)
                            .is_some_and(|gone| gone < end)
                        {
                            break Paused {
                                stop: true,
                                flush,
                                idle: false,
                            };
                        }
                    }
                }
            }
            let stop = n == 0;
            let idle = idle && *used > ask_from;
            if stop || flush || idle {
                break Paused { stop, flush, idle };
            }
        };
        // In this order: taking the exit is also where a stretch an access
        // pass cut to one step gets the rest of its allowance back
        // (`Exec::access_finish`).
        let taken = exec.take_exit();
        *allowance = exec.room();
        // What was kept for an access pass alone goes once the pass is
        // spent, and the next stretch is an unwatched core's again.
        if access
            .as_deref()
            .is_some_and(crate::observe32::Observing::idle)
        {
            *access = None;
        }
        if let Some(taken) = taken {
            // The exit lowered the allowance to nothing to end the stretch
            // (`Exec::raise_exit`); what was really consumed is what was
            // charged, and the caller stops here.
            *allowance = *used;
            *exit = Some(taken);
            return Paused {
                stop: true,
                ..paused
            };
        }
        paused
    }

    /// One step of `exec` with the inputs as sampled — NMI, and whether a
    /// reset request was taken; the interrupt levels are the ones `exec` was
    /// last given (`Exec::set_levels`): run it, note the outputs
    /// and tell the idle tracker. Returns the cycles the step charged,
    /// whether the core now sits where an idle skip can start, and whether
    /// the step left an output for [`Outputs::flush`] to drive once the lock
    /// is released.
    ///
    /// Inline through `Exec::step` so an ordinary instruction does not
    /// have to build a call frame and return this tuple through memory.
    #[inline(always)]
    fn step_exec(
        &self,
        exec: &mut Exec<'_>,
        reset_vtor: u32,
        nmi: bool,
        reset: bool,
    ) -> (u64, bool, bool) {
        let state = exec.state_mut();
        if reset {
            state.reset_pending = true;
        }
        if state.reset_pending {
            // Every reset, warm or cold, boots from the SoC's vector table
            // and not from wherever software last pointed `VTOR`
            // (DDI 0403 B3.2.5; Armv8-M takes the value from the SoC).
            state.sys.vtor = reset_vtor;
        }
        let before = state.r[15];
        let n = exec.step(nmi);
        let sev = exec.sev();
        let flush = self.outs.note(exec.state_mut(), sev);
        if !exec.idle_enabled() {
            return (n, false, flush);
        }
        (n, exec.idle_step(before, n), flush)
    }

    /// [`step_exec`](ArmV7m::step_exec) on a translated engine: one call's
    /// worth of it, which is a chain of blocks or one interpreted step
    /// (`engine::advance`). `seen` is the inputs' version as just sampled.
    ///
    /// The outputs are noted once, after it: no lifted instruction executes
    /// `SEV`, and a store that could change what they would be — to `SCR` or
    /// `AIRCR` — ends the block it is in. A core whose outputs are not at
    /// rest steps the interpreter's way, so that each step is noted as the
    /// interpreter notes it.
    #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
    #[inline]
    fn advance_exec(
        &self,
        rt: &mut engine::Runtime,
        exec: &mut Exec<'_>,
        reset_vtor: u32,
        nmi: bool,
        reset: bool,
        seen: u32,
    ) -> (u64, bool, bool) {
        if !self.outs.at_rest() {
            return self.step_exec(exec, reset_vtor, nmi, reset);
        }
        let state = exec.state_mut();
        if reset {
            state.reset_pending = true;
        }
        if state.reset_pending {
            state.sys.vtor = reset_vtor;
        }
        let before = state.r[15];
        let (n, idle) = engine::advance(rt, exec, &self.lines, seen, nmi);
        let sev = exec.sev();
        let flush = self.outs.note(exec.state_mut(), sev);
        let idle = match idle {
            Some(idle) => idle,
            None => exec.idle_enabled() && exec.idle_step(before, n),
        };
        (n, idle, flush)
    }

    /// Turn idle skipping ([`core::idle`](rsemu_core::idle)) on or off.
    ///
    /// On, [`run`](ArmV7m::run) and [`run_budget`](ArmV7m::run_budget) —
    /// so a machine's scheduler — skip the iterations of a confirmed idle
    /// loop, and the time asleep in `WFI`/`WFE`, up to the first of: the end
    /// of the budget, the next tick at which a lazily-advanced device has an
    /// event of its own (the cursor's deadline), and the next SysTick wrap.
    /// Those are the only things that can change what such a loop reads, so
    /// the core ends exactly where spinning would have left it, with the
    /// cycle counter, SysTick and `DWT_CYCCNT` advanced by the cycles the
    /// iterations would have charged. Off by default.
    pub fn set_idle_skip(&self, on: bool) {
        self.session.lock().idle.set_enabled(on);
    }

    /// Diagnostics for idle skipping: `(skips, cycles skipped, the last load
    /// address that kept a candidate loop from being confirmed)`.
    #[must_use]
    pub fn idle_stats(&self) -> (u64, u64, Option<u64>) {
        self.session.lock().idle.stats()
    }

    /// Diagnostics: the load addresses that kept candidate idle loops from
    /// being confirmed, and the heads of candidates that failed, with counts.
    #[must_use]
    pub fn idle_rejections(&self) -> (rsemu_core::idle::Counts, rsemu_core::idle::Counts) {
        self.session.lock().idle.rejections()
    }

    /// Diagnostics: how many idle skips covered loops of each kind (RAM or
    /// register writes put back, system calls, confirmations resumed).
    #[must_use]
    pub fn idle_kinds(&self) -> idle::Kinds {
        self.session.lock().idle.kinds()
    }

    /// Diagnostics: the work the idle-loop tracker has done — recordings,
    /// resumptions, the steps each took ([`idle::Work`]).
    #[must_use]
    pub fn idle_work(&self) -> idle::Work {
        self.session.lock().idle.work()
    }

    /// Diagnostics: how often each candidate idle loop head failed, by cause.
    #[must_use]
    pub fn idle_failures(&self) -> Vec<(u64, idle::Failure, u64)> {
        self.session.lock().idle.failures()
    }

    /// Diagnostics: the last idle skip — head, period, cycles, loads.
    #[must_use]
    pub fn idle_last_skip(&self) -> Option<(u64, u64, u64, Vec<u64>)> {
        self.session.lock().idle.last_skip()
    }

    /// Forget any idle-loop candidate: the owner of a core it steps itself
    /// calls this when the world outside the core may have changed in a way
    /// the core did not see (a device it advances between steps, memory it
    /// writes itself).
    pub fn idle_restart(&self) {
        self.session.lock().idle.restart();
    }

    /// Locations in `changed` were changed from outside the core by its
    /// owner (a timer it advances between steps): forget an idle-loop
    /// candidate or confirmation that loaded from them, and keep any other
    /// ([`idle::Tracker::invalidate`]).
    pub fn idle_invalidate(&self, changed: &[::core::ops::Range<u64>]) {
        self.session
            .lock()
            .idle
            .invalidate(|a| changed.iter().any(|r| r.contains(&a)));
    }

    /// The confirmed idle loop the core sits at the head of, if any: its
    /// cost per iteration, the cycles of each step and the addresses it
    /// loads — for an owner that steps the core itself to decide how far it
    /// may skip ([`ArmV7m::idle_skip`]).
    #[must_use]
    pub fn idle_loop(&self) -> Option<idle::IdleLoop> {
        let session = self.session.lock();
        let at = u64::from(session.state.r[15]);
        session
            .idle
            .holds(at, &session.state.idle_snap())
            .then(|| session.idle.confirmed())
            .flatten()
    }

    /// Skip whole iterations of the idle loop the core sits in — or time
    /// asleep with nothing pending, one cycle an iteration — within
    /// `max_cycles`, and short of the next SysTick wrap and the scheduler
    /// cursor's deadline while a scheduled run is under way. Returns the
    /// cycles skipped, a whole number of iterations; zero when the core is
    /// not idle (it stepped, or something poked its registers, since the
    /// loop was confirmed).
    ///
    /// The caller vouches that nothing outside the core changes what the
    /// loop reads within `max_cycles`: within one scheduler budget that is
    /// the scheduler's guarantee, which is why [`run_budget`](ArmV7m::run_budget)
    /// may call it; a core stepped by hand must have its owner bound it.
    pub fn idle_skip(&self, max_cycles: u64) -> u64 {
        let external = self.lines.snapshot();
        let nmi = self.lines.nmi();
        let mut session = self.session.lock();
        Self::idle_skip_locked(&mut session, &external, nmi, max_cycles)
    }

    /// The peers this budget paces itself against, the cursor, and where
    /// the core stands: `Some` only in a dispatched round that gave it peers
    /// (`core::sched::Peers`), with the world not stopping.
    fn paced(session: &Session) -> Option<(Peers, TickCursor, u64)> {
        let peers = session.peers.as_ref()?;
        let cursor = session.cursor.as_ref()?;
        if cursor.exit_requested() {
            return None;
        }
        let here = session.live_offset?.wrapping_add(session.state.cycles);
        Some((peers.clone(), cursor.clone(), here))
    }

    fn idle_skip_locked(
        session: &mut Session,
        external: &[u32],
        nmi: bool,
        max_cycles: u64,
    ) -> u64 {
        if !session.idle.enabled() || session.state.locked_up || session.state.reset_pending {
            return 0;
        }
        // A repeated instruction can change a board's integrity state
        // even if the core's registers and RAM stay identical.
        #[cfg(feature = "cpu-arm-v7m-observe")]
        if !session.state.asleep && session.observer.as_ref().is_some_and(|o| o.active()) {
            return 0;
        }
        // A skipped iteration's loads and stores are accesses the guest made
        // and an observer was not shown (`core::exec::observe`): with a
        // watch attached the iterations are run. Time asleep has none.
        if !session.state.asleep && session.access.is_some() {
            return 0;
        }
        // An interrupt the next step would take — a line that rose, a
        // SysTick that just wrapped — ends the loop now, not k iterations on.
        if session.state.exception_due(external, nmi) {
            return 0;
        }
        let state = &session.state;
        let period = if state.asleep {
            1
        } else {
            match session.idle.period() {
                Some(p)
                    if session
                        .idle
                        .holds(u64::from(state.r[15]), &state.idle_snap()) =>
                {
                    p
                }
                _ => return 0,
            }
        };
        // The last iteration before the end of the budget is always run, not
        // skipped: a device that records when it was last looked at (a USART
        // noting when it last found its host port empty) then ends the
        // budget with the record spinning would have left it.
        let iterations = (max_cycles / period).saturating_sub(1);
        // The bounds below need no iteration of margin: every load of a
        // skipped iteration happens before the iteration ends, and the
        // iteration after the skip — the one that may see the change — is
        // run.
        let mut room = u64::MAX;
        // SysTick counts the cycles skipped; stop short of its wrap, which
        // pends its exception (and sets COUNTFLAG).
        let sys = &state.sys;
        let before_wrap = |csr: u32, cvr: u32| match u64::from(cvr & 0x00ff_ffff) {
            0 => 0,
            counts => sys.systick_clocks(csr, counts) - 1,
        };
        if sys.syst_csr & 1 != 0 && sys.syst_rvr & 0x00ff_ffff != 0 {
            room = room.min(before_wrap(sys.syst_csr, sys.syst_cvr));
        }
        // And the other security state's, on a part with two.
        #[cfg(feature = "cpu-arm-v8m")]
        if sys.bank.syst_csr & 1 != 0 && sys.bank.syst_rvr & 0x00ff_ffff != 0 {
            room = room.min(before_wrap(sys.bank.syst_csr, sys.bank.syst_cvr));
        }
        let iterations = iterations.min(room / period);
        if iterations == 0 {
            return 0;
        }
        // A lazily-advanced device's own next event, or the next change a
        // read of one would see, is caught up when the core's published
        // position crosses it: stop short, so that every load a skipped
        // iteration makes is before it.
        let mut iterations = iterations;
        if let (Some(cursor), Some(offset)) = (&session.cursor, session.live_offset) {
            let at = offset.wrapping_add(state.cycles);
            // Asking walks every lazily-advanced device, a lock each. A
            // deadline asked for earlier in this call that is still ahead and
            // leaves no room for an iteration refuses this skip without
            // asking again: a refused skip is always exact — the iterations
            // are run instead — whichever way the true deadline has moved
            // since. Only a skip that is made is bounded by a deadline asked
            // for now. What this saves is the attempts a poll makes at its
            // head on the last iterations before the change it waits for.
            if let Some(kept) = session.idle_deadline
                && kept > at
                && (kept - at - 1) / period == 0
            {
                return 0;
            }
            let deadline = cursor.next_device_event(at);
            session.idle_deadline = Some(deadline);
            if deadline != u64::MAX {
                iterations = iterations.min(deadline.saturating_sub(at).saturating_sub(1) / period);
            }
        }
        let n = iterations * period;
        if n == 0 {
            return 0;
        }
        session.idle.note_skip(n);
        let state = &mut session.state;
        state.cycles = state.cycles.wrapping_add(n);
        state.sys.tick_cyccnt(n);
        let wrapped = state.sys.tick_systick(n);
        debug_assert!(!wrapped, "an idle skip ran SysTick through its wrap");
        #[cfg(feature = "cpu-arm-v8m")]
        {
            let wrapped = state.sys.tick_other_systick(n);
            debug_assert!(
                !wrapped,
                "an idle skip ran the other SysTick through its wrap"
            );
        }
        state.sys.advance_systick_reference(n);
        n
    }

    /// Execute until at least `budget` cycles have been charged.
    ///
    /// Returns the cycles actually used, which overshoots by at most one
    /// instruction — a core cannot be stopped mid-instruction, and pretending
    /// otherwise is how a scheduler ends up with a CPU in an impossible
    /// state.
    pub fn run(&self, budget: u64) -> u64 {
        {
            let mut session = self.session.lock();
            session.spin.refresh();
            session.idle.restart();
        }
        self.run_steps(budget, None).0
    }

    /// Run a scheduler budget, reporting exactly what was consumed — never
    /// more.
    ///
    /// An instruction cannot be stopped half way, so the last one of a budget
    /// usually runs past its end, and [`run`](ArmV7m::run) reports the
    /// overshoot honestly. The scheduler treats an overrun as fatal — the
    /// overrun has already executed past an event that should have stopped
    /// it — so what the *device* path does instead is **carry** the
    /// overshoot: it is deducted from the next budget, which keeps the core's
    /// cycle count and its domain's tick count in step over any number of
    /// quanta while never letting a single one overrun.
    pub fn run_budget(&self, ticks: u64) -> u64 {
        self.run_budget_inner(ticks, None)
    }

    /// Run a scheduler budget with board services at selected Thumb
    /// `B .` instructions (the 16-bit encoding `0xe7fe`).
    ///
    /// `matches` is a pure address filter called under the core lock.
    /// After a matching branch executes, `handle` receives its address
    /// with the lock released and the cursor at the branch's completion.
    /// It can inspect or update registers and memory, including setting
    /// the PC to resume guest execution. It must not recursively run the
    /// core. A service adds no cycles beyond the branch and its fetch.
    ///
    /// Leaving the PC unchanged lets the loop wait for an interrupt or
    /// device. The most recent such address is ignored for the rest of
    /// this call. Interrupts are sampled again before execution resumes.
    ///
    /// This call uses the interpreter and drops cached translations. It keeps
    /// the cursor, event stops and cycle debt of one [`Self::run_budget`]
    /// call across any number of services. No hook survives the call.
    pub fn run_budget_with_self_branch(
        &self,
        ticks: u64,
        matches: fn(u32) -> bool,
        mut handle: impl FnMut(u32),
    ) -> u64 {
        let watch = BranchWatch {
            matches,
            waiting: None,
            resume: None,
        };
        self.run_budget_inner(
            ticks,
            Some(BranchHook {
                watch,
                handle: &mut handle,
            }),
        )
    }

    fn run_budget_inner(&self, ticks: u64, hook: Option<BranchHook<'_>>) -> u64 {
        let owed = {
            let mut session = self.session.lock();
            // Once per scheduler round, which is the granularity a change of
            // arming takes effect at — the per-load path holds a copy and
            // touches no atomic (`core::spin`).
            session.spin.refresh();
            // A new round: whatever was confirmed before it may have been
            // ended by the events between.
            session.idle.restart();
            // A watch exit nobody collected from a call that had no way to
            // hand it over (`run`, `step`) is not this call's stop.
            if session.access.is_some() {
                session.exit.take_if(|exit| exit.reason.is_access_stop());
            }
            let owed = session.state.debt;
            // Where this core stands in its own domain is where the forest
            // says the call began, plus the cycles it has already run that
            // this budget still owes.
            session.live_offset = session.cursor.as_ref().map(|c| {
                c.anchor()
                    .wrapping_add(owed)
                    .wrapping_sub(session.state.cycles)
            });
            session.stops = session.cursor.as_ref().and_then(TickCursor::stops);
            session.peers = session.cursor.as_ref().and_then(TickCursor::peers);
            session.idle_deadline = None;
            owed
        };
        if owed >= ticks {
            let mut session = self.session.lock();
            session.state.debt = owed - ticks;
            session.live_offset = None;
            session.stops = None;
            session.peers = None;
            return ticks;
        }
        // `allowance` comes back lower than `ticks - owed` when a device the
        // core reached took on an event inside the budget: the core stopped
        // there, and reports that much — never the whole budget — so the
        // scheduler can end the round on the event (`run_stretch`).
        let (used, allowance) = self.run_steps(ticks - owed, hook);
        let mut session = self.session.lock();
        // An observer asked the core to stop after the instruction this
        // stretch ended on (`core::exec::observe`, "Stopping a core the
        // machine runs"). `run_to_exit` would return the exit here; this
        // call keeps it for `take_access_stop`, ends the turn on this
        // boundary and has executed no more. The ticks are reported as for a
        // budget that ends inside an instruction: never more than the
        // budget, the rest carried. Cold: only with a watch attached.
        //
        // One that refused an access stops the same way, on the boundary
        // before the instruction: the refused step charged nothing, so
        // `used` does not include it, and the turn is ended there with the
        // call that can end one that consumed nothing.
        if let Some(stop) = session.exit.take_if(|exit| exit.reason.is_access_stop()) {
            session.access_stop = Some(stop);
            let ending = session
                .cursor
                .clone()
                .zip(session.live_offset)
                .map(|(cursor, offset)| (cursor, offset.wrapping_add(session.state.cycles)));
            session.live_offset = None;
            session.stops = None;
            session.peers = None;
            let total = owed + used;
            session.state.debt = total.saturating_sub(ticks);
            // The cursor takes leaf locks of its own: asked with the
            // session released, as `TickCursor::stops` is.
            drop(session);
            if let Some((cursor, here)) = ending {
                let _ = if stop.reason == ExitReason::WATCH_BEFORE {
                    cursor.end_turn_before(here)
                } else {
                    cursor.end_turn(here)
                };
            }
            return total.min(ticks);
        }
        session.live_offset = None;
        session.stops = None;
        session.peers = None;
        if used >= allowance {
            session.state.debt = used - allowance;
            owed + allowance
        } else {
            // The core stopped early — no address space, nothing more to run.
            // Nothing is owed, and the scheduler is told the truth.
            session.state.debt = 0;
            owed + used
        }
    }

    /// Run until `ticks` cycles have been consumed or a trap the
    /// [`ExitMask`] names leaves the core — [`ExitingCore::run_to_exit`]
    /// with the budget as a number.
    ///
    /// Accounted as [`run_budget`](ArmV7m::run_budget) is: never more than
    /// `ticks` reported, and the overshoot of the last instruction carried
    /// as debt into the next call. An exit reports what was consumed up to
    /// and including the instruction that raised it.
    pub fn run_to_exit_ticks(&self, ticks: u64) -> Run {
        let owed = {
            let mut session = self.session.lock();
            session.exit = None;
            session.spin.refresh();
            session.idle.restart();
            session.state.debt
        };
        if owed >= ticks {
            self.session.lock().state.debt = owed - ticks;
            return Run::completed(Consumed::new(ticks));
        }
        let (used, allowance) = self.run_steps(ticks - owed, None);
        let mut session = self.session.lock();
        if let Some(exit) = session.exit.take() {
            let total = owed + used;
            session.state.debt = total.saturating_sub(ticks);
            return Run::exited(Consumed::new(total.min(ticks)), exit);
        }
        if used >= allowance {
            session.state.debt = used - allowance;
            Run::completed(Consumed::new(owed + allowance))
        } else {
            session.state.debt = 0;
            Run::completed(Consumed::new(owed + used))
        }
    }

    /// [`step`](ArmV7m::step), and the [`Exit`] it raised if the
    /// [`ExitMask`] named what it did.
    pub fn step_to_exit(&self) -> (u64, Option<Exit>) {
        self.session.lock().exit = None;
        let used = self.step();
        (used, self.session.lock().exit.take())
    }

    /// Put the core where an operating system leaves a user process it
    /// starts: at `entry`, in Thread mode, unprivileged, on the process
    /// stack at `sp`, with the floating-point unit open to it.
    ///
    /// For a level-3 consumer (`core::exec`) — there is no kernel in the
    /// guest to do it, and no vector table for the reset sequence to read,
    /// so this also stands in for that sequence: a core that has never run
    /// starts here rather than at its reset vector. What it sets:
    ///
    /// * `xPSR` to `EPSR.T` alone: `IPSR` zero, which is Thread mode, and
    ///   no `IT` block or flags (DDI 0403E.b B1.4.2). `entry`'s bit 0 — the
    ///   Thumb bit of an interworking address — is dropped, since Thumb is
    ///   the only state there is;
    /// * `CONTROL.nPRIV` and `CONTROL.SPSEL`, with `FPCA` clear: Thread mode
    ///   unprivileged and on `SP_process` (B1.4.4). `PSP` is `sp` with
    ///   bits `[1:0]` cleared, which the architecture holds at zero
    ///   (B1.4.1); `MSP` is left as it was, for a handler the guest will
    ///   never take;
    /// * `PRIMASK`, `FAULTMASK` and `BASEPRI` clear;
    /// * on a part with a floating-point unit, `CPACR.CP10` and `CP11` to
    ///   full access, `0b11` (B3.2.20), which is what lets unprivileged code
    ///   execute a floating-point instruction at all. A part without one
    ///   keeps `CPACR` reading zero, and its first floating-point
    ///   instruction is a `NOCP` fault.
    ///
    /// Nothing else — the NVIC, the MPU, the stack limits — is touched,
    /// which is a fresh core's reset state. Arm [`ExitMask::USER`] with
    /// [`ExitingCore::set_exit_mask`] and the guest's `SVC`s and faults
    /// come out of [`run_to_exit_ticks`](ArmV7m::run_to_exit_ticks).
    ///
    /// # The Linux EABI, for a consumer servicing it
    ///
    /// `SVC #0`, the number in `r7`, arguments in `r0`–`r6`, the result in
    /// `r0` ([`reg`](ArmV7m::reg) / [`set_reg`](ArmV7m::set_reg)).
    ///
    /// # Thread-local storage has no register here
    ///
    /// ARMv7-M has no software thread ID register: the core registers are
    /// `R0`–`R15`, `xPSR` and the special-purpose masks and `CONTROL`
    /// (DDI 0403E.b B1.4), and the A and R profiles' `TPIDRURO` lives in
    /// `CP15`, which the M profile does not have. A thread pointer on this
    /// core is therefore operating-system state, not processor state, and
    /// this core keeps none: the consumer holds the value per thread and
    /// answers the guest's own requests for it — on Linux the ARM-private
    /// `set_tls` and `get_tls` calls — from its syscall handler.
    pub fn enter_user(&self, entry: u32, sp: u32) {
        let s = &mut self.session.lock().state;
        s.reset_pending = false;
        s.locked_up = false;
        s.asleep = false;
        s.xpsr = xpsr::T;
        s.primask = false;
        s.faultmask = false;
        s.basepri = 0;
        s.control = sys::control::NPRIV | sys::control::SPSEL;
        s.sync_stack();
        s.set_psp(sp & !3);
        s.r[15] = entry & !1;
        s.sys.cpacr = (s.sys.cpacr | 0x00f0_0000) & s.sys.cpacr_mask();
    }

    /// Disassemble `count` instructions starting at `addr`, reading guest
    /// memory with debug attributes.
    ///
    /// Debug attributes are the point: a monitor listing the code around the
    /// PC must not pop a FIFO or clear a status bit on the way
    /// (`ROADMAP.md` §15, invariant 5).
    ///
    /// # There is only one kind of address here
    ///
    /// The A profile has to say whether it means a virtual or a physical
    /// address ([`Arm::disassemble_virtual`](https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/aprofile/struct.Arm.html#method.disassemble_virtual)
    /// and its physical twin). An ARMv7-M does not, and this is not an omission:
    /// the M profile is **PMSA**. Its MPU *checks* an access against a region's
    /// permissions and never remaps one, so a virtual address and a physical
    /// address are the same number by construction (ARMv7-M ARM, B3.5 "Protected
    /// Memory System Architecture"). Passing [`pc`](ArmV7m::pc) here is
    /// correct, and there is no translation for a debugger to skip.
    #[must_use]
    pub fn disassemble(&self, addr: u32, count: usize) -> Vec<Listed> {
        let Some(space) = self.space() else {
            return Vec::new();
        };
        let read = |a: u32| {
            space
                .read(u64::from(a), Width::U16, MemAttrs::DEBUG)
                .ok()
                .map(|v| v as u16)
        };
        let mut out = Vec::with_capacity(count);
        let mut pc = addr;
        for _ in 0..count {
            let Some(first) = read(pc) else { break };
            let wide = isa::is_32bit(first);
            let second = if wide {
                read(pc.wrapping_add(2))
            } else {
                Some(0)
            };
            let Some(second) = second else { break };
            out.push(Listed {
                addr: pc,
                raw: (u32::from(first) << 16) | u32::from(second),
                width: if wide { 4 } else { 2 },
                // The configured architecture's decoder, so a listing for a
                // Cortex-M0 shows `CBZ` as the UNDEFINED it is there.
                insn: isa::decode_for(self.cfg.arch, first, second),
            });
            pc = pc.wrapping_add(if wide { 4 } else { 2 });
        }
        out
    }
}

/// One disassembled instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Listed {
    /// Where it is.
    pub addr: u32,
    /// The encoding, first halfword in the top sixteen bits. For a sixteen-bit
    /// instruction the low half is zero.
    pub raw: u32,
    /// Two or four bytes.
    pub width: u32,
    /// What it decoded to.
    pub insn: isa::Insn,
}

impl fmt::Display for Listed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.width == 2 {
            write!(
                f,
                "{:08x}: {:04x}      {}",
                self.addr,
                self.raw >> 16,
                self.insn
            )
        } else {
            write!(
                f,
                "{:08x}: {:04x} {:04x} {}",
                self.addr,
                self.raw >> 16,
                self.raw & 0xffff,
                self.insn
            )
        }
    }
}

// ---------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------

/// The `cpu.arm.v7m` device class.
pub static CLASS: DeviceClass = DeviceClass {
    name: "cpu.arm.v7m",
    // 2: the snapshot gained `DEMCR` and the DWT's two live registers. 0.0.x,
    // so the old layout is simply gone rather than read behind a shim.
    version: 2,
    summary: "ARMv6-M / ARMv7E-M / Armv8-M Mainline (Cortex-M0/M4/M7/M33/M35P class) CPU core with Thumb-2, DSP, NVIC and MPU",
    properties: &[
        PropertySpec {
            name: "part",
            kind: ValueKind::Str,
            required: false,
            summary: "which part to model: cortex-m0, cortex-m0plus (cortex-m0+), sc000, cortex-m3, sc300, cortex-m4[f], cortex-m7[f|fd], cortex-m33[f] or cortex-m35p[f]",
        },
        PropertySpec {
            name: "cpuid",
            kind: ValueKind::Uint,
            required: false,
            summary: "the value CPUID reads, for silicon whose revision differs from the part's default",
        },
        PropertySpec {
            name: "security",
            kind: ValueKind::Str,
            required: false,
            summary: "the Armv8-M Security Extension: absent (default), secure-only (implemented, the PE stays in Secure state) or trustzone (both security states, attribution enforced); Armv8-M parts only",
        },
        PropertySpec {
            name: "systick-ref-div",
            kind: ValueKind::Uint,
            required: false,
            summary: "SysTick's external reference as a divisor of the core clock, what CLKSOURCE = 0 counts (8 on an STM32: HCLK / 8; default 0, no reference)",
        },
        PropertySpec {
            name: "syst-calib",
            kind: ValueKind::Uint,
            required: false,
            summary: "the value SYST_CALIB reads: the SoC's STCALIB input (default 0xC0000000, NOREF and SKEW, TENMS unknown)",
        },
        PropertySpec {
            name: "vtor",
            kind: ValueKind::Uint,
            required: false,
            summary: "VTOR's reset value: where every reset reads SP and PC (default 0; only bits the part's VTOR implements, none on a Cortex-M0)",
        },
        PropertySpec {
            name: "fp",
            kind: ValueKind::Bool,
            required: false,
            summary: "leave the floating-point unit out of an `f` part (default true)",
        },
        PropertySpec {
            name: "big-endian",
            kind: ValueKind::Bool,
            required: false,
            summary: "use BE-8 byte order for data accesses",
        },
        PropertySpec {
            name: "priority-bits",
            kind: ValueKind::Uint,
            required: false,
            summary: "how many NVIC priority bits are implemented (1-8; 0 keeps the part default)",
        },
        PropertySpec {
            name: "irq-lines",
            kind: ValueKind::Uint,
            required: false,
            summary: "ARMv6-M external interrupts implemented by the NVIC, starting at IRQ0 (1-32, default 32)",
        },
        PropertySpec {
            name: "mul-cycles",
            kind: ValueKind::Uint,
            required: false,
            summary: "ARMv6-M multiplier timing in cycles per MULS (1 or 32, default 1)",
        },
        PropertySpec {
            name: "dsp",
            kind: ValueKind::Bool,
            required: false,
            summary: "whether the DSP (E) extension is present",
        },
        PropertySpec {
            name: "mpu",
            kind: ValueKind::Bool,
            required: false,
            summary: "whether the memory protection unit (PMSAv7, or PMSAv8 on an Armv8-M part) is present",
        },
        PropertySpec {
            name: "bit-band",
            kind: ValueKind::Bool,
            required: false,
            summary: "whether the bit-band alias windows are present (default: as the part has them; \
                      `false` leaves them out, as an integrator may)",
        },
        PropertySpec {
            name: "mpu-regions",
            kind: ValueKind::Uint,
            required: false,
            summary: "how many MPU regions (default 8; up to 16 on an Armv8-M part): MPU_TYPE.DREGION",
        },
        PropertySpec {
            name: "sau-regions",
            kind: ValueKind::Uint,
            required: false,
            summary: "how many SAU regions a secure-only part has, 0-8 (default 0: the SAU reads as zero); storage that feeds TT, nothing is enforced",
        },
        PropertySpec {
            name: "idau",
            kind: ValueKind::Str,
            required: false,
            summary: "the SoC's IDAU for a secure-only part's TT: none (default) or rp2350",
        },
        PropertySpec {
            name: "cache",
            kind: ValueKind::Str,
            required: false,
            summary: "a Cortex-M7's data cache: coherent (default; maintenance is accepted and memory is always current) or incoherent (lines are held, so DMA'd data is stale until invalidated and stores unseen until cleaned)",
        },
        PropertySpec {
            name: "icache",
            kind: ValueKind::Size,
            required: false,
            summary: "a Cortex-M7's instruction cache size: 0, 4K, 8K, 16K (default), 32K or 64K",
        },
        PropertySpec {
            name: "dcache",
            kind: ValueKind::Size,
            required: false,
            summary: "a Cortex-M7's data cache size: 0, 4K, 8K, 16K (default), 32K or 64K",
        },
        PropertySpec {
            name: "itcm",
            kind: ValueKind::Size,
            required: false,
            summary: "a Cortex-M7's ITCM size, at 0x00000000 (default 0, none): reported in ITCMCR and never cached; the board maps the memory",
        },
        PropertySpec {
            name: "dtcm",
            kind: ValueKind::Size,
            required: false,
            summary: "a Cortex-M7's DTCM size, at 0x20000000 (default 0, none): reported in DTCMCR and never cached; the board maps the memory",
        },
        PropertySpec {
            name: "idle-skip",
            kind: ValueKind::Bool,
            required: false,
            summary: "skip the time asleep in WFI/WFE and the iterations of a confirmed idle loop, exactly (core::idle); off by default",
        },
        PropertySpec {
            name: "engine",
            kind: ValueKind::Str,
            required: false,
            summary: "the execution engine: `interp` (the default), `jit` (Thumb-2 lifted into the IR and run on its portable backend) or `jit-host` (the host code generator where there is one); all three reach the same state hash (needs `cpu-arm-v7m-lift` and `jit`). Either translated engine runs the interpreter where it would be slower than it: `jit` everywhere, and `jit-host` without a host backend that keeps divides and the FP/DSP arithmetic native",
        },
        PropertySpec {
            name: "interleave",
            kind: ValueKind::Uint,
            required: false,
            summary: "couple this core to the board's other coupled runnables: an input another one changes arrives at the instruction that changed it, a sleeping core is woken on the cycle of its wake-up, and two cores both awake run at most this many cycles apart (deterministic threading; 0, the default, is off)",
        },
        PropertySpec {
            name: "cp0",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 0 (and cp1-cp7 likewise): it publishes a coprocessor port, and its CPACR field becomes writable",
        },
        PropertySpec {
            name: "cp1",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 1",
        },
        PropertySpec {
            name: "cp2",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 2",
        },
        PropertySpec {
            name: "cp3",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 3",
        },
        PropertySpec {
            name: "cp4",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 4",
        },
        PropertySpec {
            name: "cp5",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 5",
        },
        PropertySpec {
            name: "cp6",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 6",
        },
        PropertySpec {
            name: "cp7",
            kind: ValueKind::Link,
            required: false,
            summary: "the device on coprocessor 7",
        },
    ],
    construct: |props| Ok(Box::new(ArmV7m::from_props(props)?)),
};

/// Add this core's class to a registry.
///
/// Registration is explicit per feature rather than link-time magic
/// (`ROADMAP.md` §4.4).
///
/// # Errors
///
/// If something already claimed the name.
pub fn register(reg: &mut Registry) -> Result<()> {
    reg.add(&CLASS)
}

impl Device for ArmV7m {
    fn class(&self) -> &'static DeviceClass {
        &CLASS
    }

    fn export(&self, which: rsemu_core::device::ExportId) -> Option<rsemu_core::device::Export> {
        if which == rsemu_core::device::ExportId::BIT_BAND {
            // The core-owned spelling of the same answer, for a consumer
            // that names no CPU family (`rsemu_core::bitband`).
            return self.bit_banding().map(|_| BIT_BANDS.export());
        }
        if which != BIT_BAND {
            return None;
        }
        let map: Arc<dyn ::core::any::Any + Send + Sync> = Arc::new(self.bit_banding()?);
        Some(rsemu_core::device::Export::Opaque(map))
    }

    fn set_spin_detector(&self, cpu: u32, detector: Option<Arc<spin::Detector>>) -> bool {
        self.session.lock().spin.attach(cpu, detector);
        true
    }

    fn exceptions(&self) -> Option<Vec<rsemu_core::trace::ExceptionCount>> {
        Some(self.session.lock().exc.report(exception_row))
    }

    fn attach_cursor(&self, cursor: TickCursor) {
        ArmV7m::attach_cursor(self, &cursor);
    }

    fn realize(&self, ctx: &mut RealizeCtx<'_>) -> Result<()> {
        // Nothing outward. A core with no address space cannot fetch, but
        // realize runs *before* the machine binds one, so checking here would
        // refuse every machine — that check is `Instance::bind`'s, which is
        // where the space arrives.
        //
        // The core takes the identity the machine gives it, as every other
        // core here does, unless its configuration named one: that is what
        // lets a lazily advanced device place an access where this core
        // stands (`LazyHandle::reader_tick`, `writer_tick`) on a crystal the
        // core shares with a DMA engine.
        if self.cfg.requester == RequesterId::ANONYMOUS {
            self.session.lock().requester = ctx.requester();
        }
        Ok(())
    }

    fn connect(&self, port: &str, source: WireSource) -> Result<()> {
        match port {
            "sysresetreq" => {
                *self.outs.sysresetreq.lock() = Some(source);
                self.outs.reset_wired.store(true, Ordering::Relaxed);
            }
            "sleepdeep" => *self.outs.sleepdeep.lock() = Some(source),
            "txev" => {
                *self.outs.txev.lock() = Some(source);
                self.outs.txev_wired.store(true, Ordering::Relaxed);
            }
            _ => {
                return Err(Error::Config {
                    at: port.to_string(),
                    message: "an ARMv7-M core drives `sysresetreq`, `sleepdeep` and `txev`"
                        .to_string(),
                });
            }
        }
        self.outs.wired.store(true, Ordering::Relaxed);
        self.outs.settle();
        Ok(())
    }

    fn announce(&self, port: &str) {
        if port == "sleepdeep" {
            self.outs.republish();
        }
    }

    fn sink(&self, port: &str, sources: &[WireId]) -> Option<SinkPin> {
        // The fan-in can only be built now: it is told its sources at
        // construction and no `WireId` existed when this core was made. The
        // strong reference stays here, because a net holds its sinks weakly.
        let mut pins = self.pins.lock();
        match port {
            "nmi" => {
                let pin = Arc::new(NmiPin::new(Arc::clone(&self.lines), sources));
                pins.nmi = Some(Arc::clone(&pin));
                Some(SinkPin {
                    sink: pin,
                    line: u32::from(Exception::NMI.0),
                })
            }
            "reset" => {
                let pin = Arc::new(ResetPin::new(Arc::clone(&self.lines), sources));
                pins.reset = Some(Arc::clone(&pin));
                Some(SinkPin {
                    sink: pin,
                    line: u32::from(Exception::RESET.0),
                })
            }
            "hold" => {
                let pin = Arc::new(HoldPin {
                    lines: Arc::clone(&self.lines),
                    inputs: FanIn::new(sources),
                });
                pins.hold = Some(Arc::clone(&pin));
                Some(SinkPin { sink: pin, line: 0 })
            }
            "rxev" => {
                let pin = Arc::new(RxevPin {
                    lines: Arc::clone(&self.lines),
                    inputs: FanIn::new(sources),
                });
                pins.rxev = Some(Arc::clone(&pin));
                Some(SinkPin { sink: pin, line: 0 })
            }
            _ => {
                let irq = port_index(port, "irq", IRQ_LINES)?;
                let pin = Arc::new(InterruptPin::new(
                    Arc::clone(&self.lines),
                    irq as u16,
                    sources,
                ));
                pins.interrupts.push(Arc::clone(&pin));
                Some(SinkPin {
                    sink: pin,
                    line: irq,
                })
            }
        }
    }

    fn reset(&self, kind: ResetKind) {
        {
            let mut session = self.session.lock();
            session.idle.reset();
            // The instruction a pass was armed for is gone. The watch stays.
            session.set_access_pass(false);
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            {
                session.jit = None;
            }
            if kind.is_power_on() {
                session.state = State::new(&self.cfg);
            } else {
                // A warm reset is a pulse on the reset input: the sequence
                // runs and nothing else is forced.
                session.state.reset_pending = true;
                session.state.asleep = false;
                session.state.locked_up = false;
            }
        }
        if kind.is_power_on() {
            // A cold start has nothing driving the inputs yet, so zeroing them
            // is the truth. A *warm* reset does have drivers, and clearing
            // what they assert would make the reset lie about the machine —
            // so the levels are left exactly as the wires left them.
            self.lines.restore(&[0; IRQ_WORDS]);
            self.lines.set_nmi(false);
            self.lines.take_rxev();
        }
        // Awake again, whichever it was; `hold` is its driver's to release.
        self.outs.deep.store(false, Ordering::Relaxed);
        self.outs.reset_due.store(false, Ordering::Relaxed);
        self.outs.flush();
    }

    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        let mut state = self.session.lock().state.clone();
        // An `rxev` edge the core has not yet taken is written as taken:
        // the next step would do exactly this before anything else, so the
        // restored core is where this one is about to be, and the latch
        // needs no place in the chunk.
        if self.lines.rxev.load(Ordering::Acquire) {
            if state.asleep && !state.event {
                state.asleep = false;
            }
            state.event = true;
        }
        for value in state.r {
            w.write_u32(value)?;
        }
        w.write_u32(state.sp_other)?;
        w.write_bool(state.sp_is_psp)?;
        w.write_u32(state.xpsr)?;
        w.write_bool(state.primask)?;
        w.write_bool(state.faultmask)?;
        w.write_u8(state.basepri)?;
        w.write_u32(state.control)?;
        w.write_u64(state.cycles)?;
        w.write_u64(state.debt)?;
        w.write_bool(state.asleep)?;
        w.write_bool(state.event)?;
        w.write_bool(state.reset_pending)?;
        w.write_bool(state.locked_up)?;
        w.write_bool(state.exclusive.is_some())?;
        w.write_u32(state.exclusive.unwrap_or(0))?;
        w.write_u64(state.faults)?;
        w.write_u32(state.last_fault)?;
        w.write_u8(state.last_svc)?;
        w.write_u8(state.last_bkpt)?;
        save_sys(&state.sys, w)?;
        // The stack limits, only on an Armv8-M part — which keeps every
        // ARMv7-M snapshot exactly the shape it was.
        #[cfg(feature = "cpu-arm-v8m")]
        if self.cfg.is_v8m() {
            w.write_u32(state.msplim)?;
            w.write_u32(state.psplim)?;
        }
        // The SAU and `NSACR`, only on a part that was given them — which
        // keeps every other snapshot exactly the shape it was.
        #[cfg(feature = "cpu-arm-v8m")]
        if state.sys.sau_regions != 0 {
            w.write_u32(state.sys.sau_ctrl)?;
            w.write_u32(state.sys.sau_rnr)?;
            for n in 0..usize::from(state.sys.sau_regions) {
                w.write_u32(state.sys.sau_rbar[n])?;
                w.write_u32(state.sys.sau_rlar[n])?;
            }
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if state.sys.has_nsacr() {
            w.write_u32(state.sys.nsacr)?;
        }
        // The second security state, only on a part that has one — which
        // keeps every other part's chunk the shape it was.
        #[cfg(feature = "cpu-arm-v8m")]
        if state.sys.tz {
            save_security(&state, w)?;
        }
        // `S0`-`S31` and `FPSCR`, only on a part that has them.
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if self.cfg.ext.fp.present() {
            for value in state.fp.s {
                w.write_u32(value)?;
            }
            w.write_u32(state.fp.fpscr)?;
        }
        // The level-1 memory system's registers, and the data cache's lines
        // where it holds any — only on a part that has one.
        if self.cfg.l1.is_some() {
            state.sys.l1_regs.save(w)?;
            if let Some(dcache) = &state.dcache {
                dcache.save(w)?;
            }
        }
        for word in self.lines.snapshot() {
            w.write_u32(word)?;
        }
        // The interrupt inputs are architectural: a restored machine whose
        // peripheral was already asserting must still see it.
        w.write_bool(self.lines.nmi())?;
        // A reset the input has latched and the core has not yet taken — a
        // core whose clock is not running takes it only when it next runs.
        // Written only when there is one, after everything else, so that
        // every other snapshot, and its hash, is what it always was.
        //
        // After it, on the same terms, whether the core is asleep in `WFE`
        // rather than `WFI`: it decides what wakes it. An older snapshot has
        // neither, and its sleeper restores as a `WFI` one.
        //
        // After those, on the same terms, how far SysTick's external
        // reference is into its cycle (`Sys::systick_ref_phase`): written
        // only when it is not zero, with both the fields before it then
        // written out whatever they hold. An older snapshot has none, and
        // its reference restores at an edge.
        let reset = self.lines.reset.load(Ordering::Acquire);
        let wfe = state.asleep && state.wfe;
        let phase = state.sys.systick_ref_phase;
        if reset || wfe || phase != 0 {
            w.write_bool(reset)?;
        }
        if wfe || phase != 0 {
            w.write_bool(wfe)?;
        }
        if phase != 0 {
            w.write_u32(phase)?;
        }
        Ok(())
    }

    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        let mut state = State::new(&self.cfg);
        for value in &mut state.r {
            *value = r.read_u32()?;
        }
        state.sp_other = r.read_u32()?;
        state.sp_is_psp = r.read_bool()?;
        state.xpsr = r.read_u32()?;
        state.primask = r.read_bool()?;
        state.faultmask = r.read_bool()?;
        state.basepri = r.read_u8()?;
        state.control = r.read_u32()?;
        state.cycles = r.read_u64()?;
        state.debt = r.read_u64()?;
        state.asleep = r.read_bool()?;
        state.event = r.read_bool()?;
        state.reset_pending = r.read_bool()?;
        state.locked_up = r.read_bool()?;
        let has_exclusive = r.read_bool()?;
        let exclusive = r.read_u32()?;
        state.exclusive = has_exclusive.then_some(exclusive);
        state.faults = r.read_u64()?;
        state.last_fault = r.read_u32()?;
        state.last_svc = r.read_u8()?;
        state.last_bkpt = r.read_u8()?;
        load_sys(&mut state.sys, r)?;
        #[cfg(feature = "cpu-arm-v8m")]
        if self.cfg.is_v8m() {
            state.msplim = r.read_u32()? & !7;
            state.psplim = r.read_u32()? & !7;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if state.sys.sau_regions != 0 {
            state.sys.sau_ctrl = r.read_u32()? & 3;
            state.sys.sau_rnr = r.read_u32()?;
            for n in 0..usize::from(state.sys.sau_regions) {
                state.sys.sau_rbar[n] = r.read_u32()? & !0x1f;
                state.sys.sau_rlar[n] = r.read_u32()? & !0x1c;
            }
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if state.sys.has_nsacr() {
            state.sys.nsacr = r.read_u32()?;
        }
        #[cfg(feature = "cpu-arm-v8m")]
        if state.sys.tz {
            load_security(&mut state, r)?;
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        if self.cfg.ext.fp.present() {
            for value in &mut state.fp.s {
                *value = r.read_u32()?;
            }
            state.fp.fpscr = r.read_u32()?;
        }
        if self.cfg.l1.is_some() {
            state.sys.l1_regs.load(r)?;
            if let Some(dcache) = &mut state.dcache {
                dcache.load(r)?;
            }
        }
        let mut lines = [0u32; IRQ_WORDS];
        for word in &mut lines {
            *word = r.read_u32()?;
        }
        // Snapshots retain the full-size arrays. In particular a snapshot
        // from before `irq-lines` may have latched inputs the part lacks.
        for irq in usize::from(self.cfg.irq_lines)..IRQ_LINES as usize {
            lines[irq / 32] &= !(1 << (irq % 32));
            let n = irq + 16;
            let exc = Exception(n as u16);
            Sys::set(&mut state.sys.enable, exc, false);
            Sys::set(&mut state.sys.pending, exc, false);
            Sys::set(&mut state.sys.active, exc, false);
            state.sys.priority[n] = 0;
        }
        let nmi = r.read_bool()?;
        let reset = r.remaining() > 0 && r.read_bool()?;
        state.wfe = r.remaining() > 0 && r.read_bool()?;
        if r.remaining() > 0 {
            let div = state.sys.systick_ref_div.max(1);
            state.sys.systick_ref_phase = r.read_u32()? % div;
        }
        {
            let mut session = self.session.lock();
            session.state = state;
            // A pass is not in the chunk, and the instruction it was armed
            // for is not in the restored machine.
            session.set_access_pass(false);
            session.idle.reset();
            // A restore is how a debugger's write into guest code reaches
            // the core (`MachineTarget::invalidate_translations`), and the
            // memory under every translation may be another program's.
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            {
                session.jit = None;
            }
            // Folded into the state by `save`.
            self.lines.take_rxev();
            self.lines.restore(&lines);
            self.lines.set_nmi(nmi);
            // The latch is the saved core's, not this one's: absent, there
            // was none.
            self.lines.take_reset();
            self.lines.set_reset(reset);
            let state = &session.state;
            let deep = state.asleep && state.sys.scr & SCR_SLEEPDEEP != 0;
            self.outs.deep.store(deep, Ordering::Relaxed);
        }
        self.pins.lock().restored_reset = Some(reset);
        self.outs.flush();
        Ok(())
    }

    fn after_load(&self) {
        // Re-announcing a high RESET or RXEV is not a new pulse. RXEV
        // is already folded into the saved event register. RESET has
        // its own saved latch, separate from the execution state.
        let saved = self.pins.lock().restored_reset.take();
        if let Some(reset) = saved {
            self.lines.take_rxev();
            self.lines.take_reset();
            self.lines.set_reset(reset);
        }
    }

    fn is_runnable(&self) -> bool {
        true
    }

    fn run_parked(&self) -> Option<u64> {
        self.parked()
    }

    fn run(&self, budget: Budget) -> Consumed {
        if self.lines.held() {
            // Powered off for the whole budget: the time passes in one piece
            // rather than a cycle a call. A hold that begins part-way through
            // a budget takes the slow way to its end (`run_stretch`).
            let mut session = self.session.lock();
            session.state.cycles = session.state.cycles.wrapping_add(budget.ticks);
            return Consumed::new(budget.ticks);
        }
        Consumed::new(self.run_budget(budget.ticks))
    }

    fn access_watch_kinds(&self) -> AccessKinds {
        ExitingCore::observable_accesses(self)
    }

    fn attach_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        ExitingCore::set_access_watch(self, watch)
    }

    fn take_access_stop(&self) -> Option<Exit> {
        self.session.lock().access_stop.take()
    }

    fn access_refuse_kinds(&self) -> AccessKinds {
        ExitingCore::refusable_accesses(self)
    }

    fn arm_access_pass(&self, armed: bool) -> bool {
        ExitingCore::set_access_pass(self, armed)
    }
}

/// Write the system block into a snapshot.
///
/// Derived state — the flattened priority view, anything a cache would
/// hold — is not written; there is none here, and the bitmaps and register
/// values are the whole of it (`ROADMAP.md` §15, invariant 3).
fn save_sys(sys: &Sys, w: &mut ChunkWriter<'_>) -> Result<()> {
    for word in sys.enable {
        w.write_u32(word)?;
    }
    for word in sys.pending {
        w.write_u32(word)?;
    }
    for word in sys.active {
        w.write_u32(word)?;
    }
    for value in sys.priority {
        w.write_u8(value)?;
    }
    w.write_u8(sys.priority_bits)?;
    w.write_u32(sys.vtor)?;
    w.write_u8(sys.prigroup)?;
    w.write_u32(sys.scr)?;
    w.write_u32(sys.ccr)?;
    w.write_u32(sys.shcsr)?;
    w.write_u32(sys.cfsr)?;
    w.write_u32(sys.hfsr)?;
    w.write_u32(sys.mmfar)?;
    w.write_u32(sys.bfar)?;
    w.write_u32(sys.afsr)?;
    w.write_u32(sys.cpacr)?;
    // The floating-point block, only on a part that has one — which keeps a
    // Cortex-M3's or an FPU-less M4's chunk the same shape whichever part it
    // is. `MVFR0`-`MVFR2` are configuration rather than state and are never
    // written; `fp_present` is derived from them and so answers the same
    // question on both sides of a round trip.
    if sys.fp_present() {
        w.write_u32(sys.fpccr)?;
        w.write_u32(sys.fpcar)?;
        w.write_u32(sys.fpdscr)?;
    }
    w.write_u32(sys.cpuid)?;
    w.write_bool(sys.reset_requested)?;
    w.write_u32(sys.syst_csr)?;
    w.write_u32(sys.syst_rvr)?;
    w.write_u32(sys.syst_cvr)?;
    w.write_u32(sys.syst_calib)?;
    // The debug and trace block. `DWT_CYCCNT` is guest-visible state a busy
    // wait is sitting on, so a snapshot that dropped it would resume into a
    // loop whose start point no longer means anything.
    w.write_u32(sys.demcr)?;
    w.write_u32(sys.dwt_ctrl)?;
    w.write_u32(sys.dwt_cyccnt)?;
    w.write_u32(sys.mpu_ctrl)?;
    w.write_u32(sys.mpu_rnr)?;
    w.write_u8(sys.mpu_regions)?;
    // Eight slots whatever the part (the shape every snapshot has had), more
    // only for a part with more regions.
    let slots = usize::from(sys.mpu_regions).clamp(sys::MPU_REGIONS, sys::MPU_SLOTS);
    for value in &sys.mpu_rbar[..slots] {
        w.write_u32(*value)?;
    }
    for value in &sys.mpu_rasr[..slots] {
        w.write_u32(*value)?;
    }
    // PMSAv8's attribute indirection, only on a part that has it.
    #[cfg(feature = "cpu-arm-v8m")]
    if sys.v8m {
        w.write_u32(sys.mpu_mair[0])?;
        w.write_u32(sys.mpu_mair[1])?;
    }
    Ok(())
}

/// Write what a part with both security states has beyond the rest: which
/// state the PE is in, the other state's banked registers, and the
/// registers the Security Extension adds.
#[cfg(feature = "cpu-arm-v8m")]
fn save_security(state: &State, w: &mut ChunkWriter<'_>) -> Result<()> {
    let sys = &state.sys;
    w.write_bool(state.ns)?;
    let o = &state.other;
    for value in [o.msp, o.psp, o.msplim, o.psplim, o.control] {
        w.write_u32(value)?;
    }
    w.write_bool(o.primask)?;
    w.write_bool(o.faultmask)?;
    w.write_u8(o.basepri)?;
    let b = &sys.bank;
    w.write_u8(b.prigroup)?;
    for value in [
        b.vtor,
        b.scr,
        b.ccr,
        b.shcsr,
        b.cfsr,
        b.mmfar,
        b.cpacr,
        b.fpccr,
        b.fpcar,
        b.fpdscr,
        b.syst_csr,
        b.syst_rvr,
        b.syst_cvr,
        b.mpu_ctrl,
        b.mpu_rnr,
        b.mpu_mair[0],
        b.mpu_mair[1],
    ] {
        w.write_u32(value)?;
    }
    for value in b.mpu_rbar.iter().chain(&b.mpu_rasr) {
        w.write_u32(*value)?;
    }
    w.write_u32(sys.ns_pending)?;
    w.write_u32(sys.ns_active)?;
    for value in sys.ns_priority {
        w.write_u8(value)?;
    }
    for word in sys.itns {
        w.write_u32(word)?;
    }
    for value in [sys.aircr_s, sys.sfsr, sys.sfar, sys.cppwr, sys.nsacr] {
        w.write_u32(value)?;
    }
    Ok(())
}

/// Read [`save_security`]'s part of a snapshot back.
#[cfg(feature = "cpu-arm-v8m")]
fn load_security(state: &mut State, r: &mut ChunkReader<'_>) -> Result<()> {
    state.ns = r.read_bool()?;
    state.sys.ns = state.ns;
    let o = &mut state.other;
    for value in [
        &mut o.msp,
        &mut o.psp,
        &mut o.msplim,
        &mut o.psplim,
        &mut o.control,
    ] {
        *value = r.read_u32()?;
    }
    o.primask = r.read_bool()?;
    o.faultmask = r.read_bool()?;
    o.basepri = r.read_u8()?;
    let sys = &mut state.sys;
    let b = &mut sys.bank;
    b.prigroup = r.read_u8()?;
    for value in [
        &mut b.vtor,
        &mut b.scr,
        &mut b.ccr,
        &mut b.shcsr,
        &mut b.cfsr,
        &mut b.mmfar,
        &mut b.cpacr,
        &mut b.fpccr,
        &mut b.fpcar,
        &mut b.fpdscr,
        &mut b.syst_csr,
        &mut b.syst_rvr,
        &mut b.syst_cvr,
        &mut b.mpu_ctrl,
        &mut b.mpu_rnr,
    ] {
        *value = r.read_u32()?;
    }
    b.mpu_mair[0] = r.read_u32()?;
    b.mpu_mair[1] = r.read_u32()?;
    for value in b.mpu_rbar.iter_mut().chain(&mut b.mpu_rasr) {
        *value = r.read_u32()?;
    }
    sys.ns_pending = r.read_u32()?;
    sys.ns_active = r.read_u32()?;
    for value in &mut sys.ns_priority {
        *value = r.read_u8()?;
    }
    for word in &mut sys.itns {
        *word = r.read_u32()?;
    }
    sys.aircr_s = r.read_u32()?;
    sys.sfsr = r.read_u32()?;
    sys.sfar = r.read_u32()?;
    sys.cppwr = r.read_u32()?;
    sys.nsacr = r.read_u32()?;
    Ok(())
}

/// Read the system block back out of a snapshot.
fn load_sys(sys: &mut Sys, r: &mut ChunkReader<'_>) -> Result<()> {
    for word in &mut sys.enable {
        *word = r.read_u32()?;
    }
    for word in &mut sys.pending {
        *word = r.read_u32()?;
    }
    for word in &mut sys.active {
        *word = r.read_u32()?;
    }
    for value in &mut sys.priority {
        *value = r.read_u8()?;
    }
    sys.priority_bits = r.read_u8()?;
    sys.vtor = r.read_u32()?;
    sys.prigroup = r.read_u8()?;
    sys.scr = r.read_u32()?;
    sys.ccr = r.read_u32()?;
    sys.shcsr = r.read_u32()?;
    sys.cfsr = r.read_u32()?;
    sys.hfsr = r.read_u32()?;
    sys.mmfar = r.read_u32()?;
    sys.bfar = r.read_u32()?;
    sys.afsr = r.read_u32()?;
    sys.cpacr = r.read_u32()?;
    if sys.fp_present() {
        sys.fpccr = r.read_u32()?;
        sys.fpcar = r.read_u32()?;
        sys.fpdscr = r.read_u32()?;
    }
    sys.cpuid = r.read_u32()?;
    sys.reset_requested = r.read_bool()?;
    sys.syst_csr = r.read_u32()?;
    sys.syst_rvr = r.read_u32()?;
    sys.syst_cvr = r.read_u32()?;
    sys.syst_calib = r.read_u32()?;
    sys.demcr = r.read_u32()?;
    sys.dwt_ctrl = r.read_u32()?;
    sys.dwt_cyccnt = r.read_u32()?;
    sys.mpu_ctrl = r.read_u32()?;
    sys.mpu_rnr = r.read_u32()?;
    sys.mpu_regions = r.read_u8()?;
    let slots = usize::from(sys.mpu_regions).clamp(sys::MPU_REGIONS, sys::MPU_SLOTS);
    for value in &mut sys.mpu_rbar[..slots] {
        *value = r.read_u32()?;
    }
    for value in &mut sys.mpu_rasr[..slots] {
        *value = r.read_u32()?;
    }
    #[cfg(feature = "cpu-arm-v8m")]
    if sys.v8m {
        sys.mpu_mair[0] = r.read_u32()?;
        sys.mpu_mair[1] = r.read_u32()?;
    }
    Ok(())
}

/// The level-3 seam (`ROADMAP.md` §2.1): a core that stops *at* an `SVC`,
/// a `BKPT` or a fault and hands control out rather than taking the
/// exception in the guest.
///
/// What leaves, and where the core is left:
///
/// | Trap | Reason | `pc` afterwards | [`Exit::detail`] |
/// | --- | --- | --- | --- |
/// | `SVC` | [`SYSCALL`](rsemu_core::exec::ExitReason::SYSCALL) | past it | the comment field, `imm8` |
/// | `BKPT` | [`BREAKPOINT`](rsemu_core::exec::ExitReason::BREAKPOINT) | on it | the comment field, `imm8` |
/// | a MemManage, BusFault, UsageFault or HardFault an instruction raised | [`FAULT`](rsemu_core::exec::ExitReason::FAULT) | on it | exception number `<< 32` \| the `CFSR` bits |
///
/// A fault exits before escalation and writes no fault status register;
/// [`Exit::address`] is the `MMFAR`/`BFAR` value where the fault has one,
/// with the access that made it. With the mask clear nothing here is
/// consulted and every trap is taken as before — `BKPT` included, which is
/// then the HardFault with `DEBUGEVT` a semihosting handler expects.
/// [`ArmV7m::enter_user`] sets up the state a user process starts in.
impl ExitingCore for ArmV7m {
    fn exit_mask(&self) -> ExitMask {
        ExitMask::from_bits(self.exits.load(Ordering::Relaxed))
    }

    fn set_exit_mask(&self, mask: ExitMask) {
        self.exits.store(mask.bits(), Ordering::Relaxed);
    }

    fn run_to_exit(&self, budget: Budget) -> Run {
        self.run_to_exit_ticks(budget.ticks)
    }

    fn pc(&self) -> u64 {
        u64::from(ArmV7m::pc(self))
    }

    /// Bit 0 — an interworking address's Thumb bit — is dropped: Thumb is
    /// the only state, and the PC never holds it.
    fn set_pc(&self, pc: u64) {
        ArmV7m::set_pc(self, pc as u32 & !1);
    }

    /// The stack pointer currently selected: `PSP` in Thread mode with
    /// `CONTROL.SPSEL` set, `MSP` otherwise.
    fn sp(&self) -> u64 {
        u64::from(self.reg(13))
    }

    fn set_sp(&self, sp: u64) {
        self.set_reg(13, sp as u32);
    }

    /// Loads and stores, on every part — ARMv6-M, ARMv7-M and Armv8-M, in
    /// both security states — and under every engine: the interpreter
    /// reports both, and a translating engine interprets for as long as a
    /// watch is attached. `docs/cpu/arm.md` ("Observing memory accesses on
    /// the 32-bit cores") says exactly what a record is here.
    fn observable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    /// Attach `watch`, or detach. Always in force afterwards.
    ///
    /// A translating engine's cache is thrown away either way: blocks are
    /// built without the report in them, so none runs while a watch is
    /// attached, and none built under one answer is kept for the other.
    /// Idle-loop skipping stands down while a watch is attached, since a
    /// skipped iteration's accesses would go unreported; time asleep is
    /// still skipped.
    fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        if let Some(watch) = &watch
            && !(self.observable_accesses().contains(watch.set().kinds())
                && self
                    .refusable_accesses()
                    .contains(watch.before_set().kinds()))
        {
            return false;
        }
        let mut session = self.session.lock();
        // An armed pass is the consumer's and outlives the watch it was
        // armed under.
        let pass = session.access_pass();
        session.access = crate::observe32::Observing::new(watch, pass);
        session.idle.restart();
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        {
            session.jit = None;
        }
        true
    }

    fn access_watch(&self) -> Option<AccessWatch> {
        self.session
            .lock()
            .access
            .as_deref()
            .and_then(crate::observe32::Observing::watch)
            .cloned()
    }

    /// Loads and stores, on every part and under every engine, as for
    /// [`observable_accesses`](Self::observable_accesses) and for its
    /// reason. `docs/cpu/arm.md` ("Stopping before an access") says what is
    /// offered and when, and what is offered as unrefusable: the frame an
    /// exception entry pushes and the floating-point context pushed lazily
    /// for it.
    fn refusable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    fn set_access_pass(&self, armed: bool) -> bool {
        self.session.lock().set_access_pass(armed);
        true
    }

    fn access_pass(&self) -> bool {
        self.session.lock().access_pass()
    }
}

impl Initiator for ArmV7m {
    fn requester(&self) -> RequesterId {
        self.session.lock().requester
    }
}

/// The machine layer's half: a core needs an address space, and this is where
/// the machine gives it one.
impl rsemu_core::machine::Instance for ArmV7m {
    fn bind(&self, ctx: &rsemu_core::machine::BindCtx<'_>) -> Result<()> {
        let space = ctx.space().ok_or_else(|| Error::Config {
            at: ctx.path().to_string(),
            message: "an ARMv7-M core needs an address space to fetch from (`space = mem`)"
                .to_string(),
        })?;
        self.attach_space(Arc::clone(space));
        // The coprocessors the machine file named. Every device is built
        // before any is bound, so the order of the two objects in the file
        // does not matter.
        for (n, link) in self.cp_links.iter().enumerate() {
            if let Some(path) = link {
                let port = ctx.export_as::<CoprocessorPort>(path, COPROCESSOR)?;
                self.attach_coprocessor(n as u8, Arc::clone(&port.0));
            }
        }
        Ok(())
    }
}

/// Bind [`CLASS`] into the machine graph.
///
/// # Errors
///
/// If the class name is already bound.
pub fn bind(bindings: &mut rsemu_core::machine::Bindings) -> Result<()> {
    bindings.bind(CLASS.name, |props| Ok(Arc::new(ArmV7m::from_props(props)?)))
}

/// What the validator should know about `cpu.arm.v7m`.
///
/// # Naming an interrupt
///
/// The NVIC is *inside* this core — its registers are part of the system block
/// at `0xE000E000` and its pending bits are core state — so there is no
/// separate controller object for a machine file to wire through, the way a
/// RISC-V board wires through a PLIC. A peripheral raises interrupt *n* by
/// driving this core's pin `irq{n}` directly:
///
/// ```text
/// wire usart2.irq -> cpu.irq38
/// ```
///
/// Which number a peripheral gets is a **part** fact, not an architecture one
/// and not a device one: it is a row of the vendor's vector table (for an
/// STM32F407, RM0090 Table 62). So it belongs in the `.machine` file, where
/// the part is chosen, and a device model must never hard-code one.
///
/// `nmi`, `reset`, `hold` and `rxev` are the inputs without a number; there
/// is no `irq` pin without one. The outputs are `sysresetreq`, `sleepdeep`
/// and `txev`.
///
/// # Naming a coprocessor
///
/// `cp0`…`cp7` are link-valued: each names the device on that coprocessor
/// number, which must publish a [`CoprocessorPort`] — `cp7 = rcp`. See
/// [`coproc`].
#[must_use]
pub fn schema() -> rsemu_core::machine::validate::ClassSchema {
    use rsemu_core::machine::validate::{ClassSchema, PortDir, PropSchema};
    let mut schema = ClassSchema::new(CLASS.name);
    for name in CP_PROPS {
        schema = schema.prop(PropSchema::new(name, ValueKind::Link));
    }
    schema
        .prop(PropSchema::new("mpu-regions", ValueKind::Uint).range(0, sys::MPU_SLOTS as u64))
        .prop(PropSchema::new("sau-regions", ValueKind::Uint).range(0, sys::SAU_SLOTS as u64))
        .prop(PropSchema::new("idau", ValueKind::Str).values(IDAUS))
        .prop(PropSchema::new("idle-skip", ValueKind::Bool))
        .prop(PropSchema::new("interleave", ValueKind::Uint))
        .prop(PropSchema::new("engine", ValueKind::Str).values(ENGINES))
        .prop(PropSchema::new("part", ValueKind::Str).values(PARTS))
        .prop(PropSchema::new("big-endian", ValueKind::Bool))
        .prop(PropSchema::new("priority-bits", ValueKind::Uint).range(0, 8))
        .prop(PropSchema::new("irq-lines", ValueKind::Uint).range(1, 32))
        .prop(PropSchema::new("mul-cycles", ValueKind::Uint).range(1, 32))
        .prop(PropSchema::new("dsp", ValueKind::Bool))
        .prop(PropSchema::new("mpu", ValueKind::Bool))
        .prop(PropSchema::new("bit-band", ValueKind::Bool))
        .prop(PropSchema::new("fp", ValueKind::Bool))
        .prop(PropSchema::new("vtor", ValueKind::Uint).range(0, 0xffff_ff80))
        .prop(PropSchema::new("cpuid", ValueKind::Uint).range(0, 0xffff_ffff))
        .prop(PropSchema::new("syst-calib", ValueKind::Uint).range(0, 0xffff_ffff))
        .prop(PropSchema::new("systick-ref-div", ValueKind::Uint).range(0, 0xffff))
        .prop(PropSchema::new("security", ValueKind::Str).values(SECURITY))
        .prop(PropSchema::new("cache", ValueKind::Str).values(CACHE_MODES))
        .prop(PropSchema::new("icache", ValueKind::Size))
        .prop(PropSchema::new("dcache", ValueKind::Size))
        .prop(PropSchema::new("itcm", ValueKind::Size))
        .prop(PropSchema::new("dtcm", ValueKind::Size))
        // `irq0`…`irq239` are the NVIC's external lines.
        .port_bank("irq", PortDir::In, IRQ_LINES)
        .port("nmi", PortDir::In)
        .port("reset", PortDir::In)
        // The supply is off: the core runs nothing while this is high.
        .port("hold", PortDir::In)
        // `AIRCR.SYSRESETREQ`, a pulse, for the SoC's reset controller; and
        // asleep with `SCR.SLEEPDEEP` set, a level, for its power controller.
        .port("sysresetreq", PortDir::Out)
        .port("sleepdeep", PortDir::Out)
        // `SEV` and the Event Register, as the processor's `TXEV` and `RXEV`
        // pins: cross-wire two cores and `SEV` on one ends `WFE` on the other.
        .port("txev", PortDir::Out)
        .port("rxev", PortDir::In)
}

/// One external interrupt input, as something a [`Wire`] can drive.
///
/// A wire hands each sink the level of the *driver that changed*, not the
/// resolved level of the net, so this keeps a [`FanIn`] and wire-ORs the
/// sources — which is what a shared interrupt line does in hardware.
///
/// The pin keeps a handle on the core's *input latches*, not on the core: the
/// core owns the pin, and a pin that owned the core back would be a reference
/// cycle §4.3 forbids and that the machine could never drop. It also could not
/// be built at all from [`Device::sink`], which has only `&self`.
///
/// [`Wire`]: rsemu_core::wire::Wire
#[derive(Debug)]
pub struct InterruptPin {
    lines: Arc<Lines>,
    irq: u16,
    inputs: FanIn,
    resolve: Resolve,
}

impl InterruptPin {
    /// Connect external interrupt `irq` to a net driven by `sources`.
    #[must_use]
    pub fn new(lines: Arc<Lines>, irq: u16, sources: &[WireId]) -> InterruptPin {
        InterruptPin {
            lines,
            irq,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The same pin with an explicit resolution rule.
    #[must_use]
    pub fn with_resolve(mut self, resolve: Resolve) -> InterruptPin {
        self.resolve = resolve;
        self
    }

    /// Which external interrupt this is.
    #[must_use]
    pub fn irq(&self) -> u16 {
        self.irq
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for InterruptPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        let asserted = self.inputs.resolve(self.resolve).is_high();
        self.lines.set(self.irq, asserted);
    }
}

/// The non-maskable interrupt input.
///
/// Separate from [`InterruptPin`] because NMI is not one of the NVIC's
/// external lines: it has no enable bit, no priority register, and no number
/// a `NVIC_ISER` write can reach.
#[derive(Debug)]
pub struct NmiPin {
    lines: Arc<Lines>,
    inputs: FanIn,
    resolve: Resolve,
}

impl NmiPin {
    /// Connect the NMI input to a net driven by `sources`.
    #[must_use]
    pub fn new(lines: Arc<Lines>, sources: &[WireId]) -> NmiPin {
        NmiPin {
            lines,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The same pin with an explicit resolution rule.
    #[must_use]
    pub fn with_resolve(mut self, resolve: Resolve) -> NmiPin {
        self.resolve = resolve;
        self
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for NmiPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        let asserted = self.inputs.resolve(self.resolve).is_high();
        self.lines.set_nmi(asserted);
    }
}

/// The core's reset input.
///
/// Not an interrupt: no vector, no priority, no pending bit. Asserting the
/// line latches a request; the reset sequence itself runs on the next
/// [`ArmV7m::step`], because a reset is a signal rather than a method call.
#[derive(Debug)]
pub struct ResetPin {
    lines: Arc<Lines>,
    inputs: FanIn,
    resolve: Resolve,
}

impl ResetPin {
    /// Connect the reset input to a net driven by `sources`.
    #[must_use]
    pub fn new(lines: Arc<Lines>, sources: &[WireId]) -> ResetPin {
        ResetPin {
            lines,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The same pin with an explicit resolution rule.
    #[must_use]
    pub fn with_resolve(mut self, resolve: Resolve) -> ResetPin {
        self.resolve = resolve;
        self
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

/// The `rxev` input: a rising edge is an external event, which sets the
/// Event Register and ends a `WFE` sleep.
///
/// The processor's `RXEV` pin. Another core's `txev` is the usual driver —
/// `wire cpu0.txev -> cpu1.rxev` and the reverse is how `SEV` on one core of
/// a pair wakes the other from `WFE` — and several drivers wire-OR. A latch,
/// not a level: the event is taken once, at the next instruction boundary.
#[derive(Debug)]
pub struct RxevPin {
    lines: Arc<Lines>,
    inputs: FanIn,
}

impl WireSink for RxevPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        // Only a driver going high is an event; one releasing the line while
        // another still holds it is not a second one.
        let was = self.inputs.resolve(Resolve::Or).is_high();
        self.inputs.set(src, level);
        if !was && self.inputs.resolve(Resolve::Or).is_high() {
            self.lines.set_rxev();
        }
    }
}

/// The `hold` input: high while the core's supply is off.
///
/// What an SoC's power controller drives for as long as the core domain is
/// powered down (an STM32's Standby and Shutdown). A held core executes
/// nothing and is woken by nothing — not an interrupt, not SysTick — and its
/// domain's time still passes. A level, not a latch: the controller releases
/// it on the way back up, and resets the core as it does.
#[derive(Debug)]
pub struct HoldPin {
    lines: Arc<Lines>,
    inputs: FanIn,
}

impl WireSink for HoldPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        self.lines
            .set_hold(self.inputs.resolve(Resolve::Or).is_high());
    }
}

impl WireSink for ResetPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        if self.inputs.resolve(self.resolve).is_high() {
            self.lines.set_reset(true);
        }
    }
}
