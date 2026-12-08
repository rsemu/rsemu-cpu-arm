//! The coprocessor interface: how a SoC hangs its own coprocessors on an
//! M-profile core.
//!
//! The architecture gives a core sixteen coprocessor numbers. Ten and eleven
//! are the floating-point unit and stay inside the core (`fp`, `fpisa`);
//! **zero to seven** are the IC designer's, reached through a dedicated bus
//! on a Cortex-M33 and carrying whatever the designer attached — an RP2350
//! puts a GPIO accelerator on 0, a double-precision helper on 4 and 5, and
//! its redundancy coprocessor on 7. This module is that bus.
//!
//! # The shape
//!
//! A coprocessor is a [`Coprocessor`]: one method, handed a decoded
//! instruction ([`CpInsn`]) together with what the core put on the bus for it
//! ([`CpAccess`]), answering with a [`CpResult`]. It is a *device's* half of
//! the seam — the model lives under `dev/`, owns its state behind its own
//! lock, saves and loads like any other device — and the core holds an
//! `Arc<dyn Coprocessor>` per number.
//!
//! In a machine file the device publishes a [`CoprocessorPort`] as its
//! [`COPROCESSOR`] export and the core names it by coprocessor number:
//!
//! ```text
//! object rcp  "rp.rcp"      { processors = [cpu0, cpu1] }
//! object cpu0 "cpu.arm.v7m" { part = "cortex-m33f", cp7 = rcp, space = mem }
//! ```
//!
//! A core built in code says which numbers exist with
//! [`Config::with_coprocessors`](super::Config::with_coprocessors) and
//! attaches each with
//! [`ArmV7m::attach_coprocessor`](super::ArmV7m::attach_coprocessor).
//!
//! # What the core does before the coprocessor sees anything
//!
//! `ExecuteCPCheck` (DDI 0553, the coprocessor instruction descriptions;
//! DDI 0403E.b A7.7.27 and its neighbours say the same for ARMv7-M):
//!
//! 1. `CPACR.CPn` must grant the access at the current privilege — `0b01`
//!    privileged only, `0b11` both — or the instruction is a **`NOCP`
//!    UsageFault**. `CPACR.CPn` is RAZ/WI for a number the part does not
//!    have, so a coprocessor that is absent can never be enabled and is
//!    always `NOCP`.
//! 2. Only then is the encoding looked at. `MCR`, `MRC`, `MCRR`, `MRRC` and
//!    `CDP`, and the `2` form of each (bit 28 of the encoding), go to the
//!    coprocessor. `LDC` and `STC` do not exist on this bus — the Cortex-M33
//!    coprocessor interface carries register transfers and `CDP` only — and
//!    are UNDEFINED, as is anything else in the coprocessor space.
//!
//! `MRC` with `Rt = 15` writes bits `[31:28]` of the value to `APSR.NZCV`
//! instead of to a register. A write takes `Rt` (and `Rt2` in the high word
//! for `MCRR`) as [`CpAccess::data`].
//!
//! # A coprocessor reaching the bus
//!
//! The interface carries no address space, deliberately. A coprocessor that
//! fronts memory-mapped state — the RP2350's GPIO coprocessor is a second
//! door onto the SIO's registers — is a device, and reaches its sibling the
//! way any device does: an export or a region resolved at bind time. What it
//! needs from the core to do that *correctly* is in [`CpAccess`]: which
//! processor is asking ([`CpAccess::requester`], the id that core's bus
//! accesses carry, so a block banked per processor can be banked here the
//! same way), and at what privilege and in which security state.
//!
//! # Stalling
//!
//! The hardware interface lets a coprocessor hold an instruction. Here that
//! is [`CpResult::Stall`]: the instruction charged its cycle and did not
//! complete, so the PC still points at it and the core will issue it again —
//! after first taking any exception that has become due, which is what
//! "abandoning" a stalled access is. A coprocessor that never lets go has
//! stopped the processor without stopping time.
//!
//! # Sources
//!
//! *Armv8-M Architecture Reference Manual*, Arm DDI 0553 (`CDP`, `MCR`,
//! `MCRR`, `MRC`, `MRRC`, `CPACR`, `NSACR`); *ARMv7-M Architecture Reference
//! Manual*, ARM DDI 0403E.b, A7.7 for the same encodings. No emulator source
//! of any licence was consulted (`ROADMAP.md` §1).

use ::core::fmt;
use alloc::sync::Arc;

use crate::core::device::ExportId;
use crate::core::space::RequesterId;

/// How many coprocessor numbers a SoC may attach to: `CP0`–`CP7`.
pub const COPROCESSORS: usize = 8;

/// The export a coprocessor device publishes: an
/// [`Export::Opaque`](crate::core::device::Export::Opaque) holding a
/// [`CoprocessorPort`].
///
/// Declared here rather than beside the others in `core::device` because the
/// handle's type is this module's; the number is in this crate's range.
pub const COPROCESSOR: ExportId = ExportId(20);

/// What a coprocessor device publishes under [`COPROCESSOR`]: a concrete
/// type for the opaque export to downcast to.
#[derive(Debug, Clone)]
pub struct CoprocessorPort(pub Arc<dyn Coprocessor>);

/// Which coprocessor instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpKind {
    /// `MCR`: one core register to the coprocessor.
    Mcr,
    /// `MRC`: one word from the coprocessor to a core register, or to
    /// `APSR.NZCV`.
    Mrc,
    /// `MCRR`: two core registers to the coprocessor.
    Mcrr,
    /// `MRRC`: two words from the coprocessor.
    Mrrc,
    /// `CDP`: an operation inside the coprocessor, no data either way.
    Cdp,
}

/// A decoded coprocessor instruction: the fields the coprocessor itself
/// decodes, plus the core registers the transfer names.
///
/// Fields an encoding does not have are zero: `MCRR`/`MRRC` have no `CRn` and
/// no `opc2`; `MCR`/`MRC`/`CDP` have no `Rt2`; `CDP` has `CRd` and no `Rt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpInsn {
    /// Which instruction.
    pub kind: CpKind,
    /// The `2` form (`MCR2`, `CDP2`, …): bit 28 of the encoding. Whatever a
    /// coprocessor wants it to mean.
    pub two: bool,
    /// The coprocessor number, 0–15.
    pub cp: u8,
    /// `opc1`: three bits for `MCR`/`MRC`, four for the others.
    pub opc1: u8,
    /// `opc2`, three bits.
    pub opc2: u8,
    /// `CRn`.
    pub crn: u8,
    /// `CRm`.
    pub crm: u8,
    /// `CRd`, `CDP` only.
    pub crd: u8,
    /// `Rt`: the core register read or written.
    pub rt: u8,
    /// `Rt2`: the second, for `MCRR`/`MRRC`.
    pub rt2: u8,
}

impl CpInsn {
    /// Decode a thirty-two-bit T32 encoding from the coprocessor space, or
    /// `None` for one that is not a register transfer or `CDP` — `LDC`,
    /// `STC`, and the unallocated corners.
    #[must_use]
    pub const fn decode(raw: u32) -> Option<CpInsn> {
        /// Bits `hi..=lo` of `raw`.
        const fn bits(raw: u32, hi: u32, lo: u32) -> u8 {
            ((raw >> lo) & ((1 << (hi - lo + 1)) - 1)) as u8
        }
        // `111T 11..` is the whole space; anything else is not ours.
        if raw >> 29 != 0b111 || (raw >> 26) & 3 != 0b11 {
            return None;
        }
        let two = raw & (1 << 28) != 0;
        let cp = bits(raw, 11, 8);
        match (raw >> 24) & 3 {
            // `111T 1110`: CDP, or MCR/MRC with bit 4 set.
            0b10 => {
                if raw & (1 << 4) == 0 {
                    Some(CpInsn {
                        kind: CpKind::Cdp,
                        two,
                        cp,
                        opc1: bits(raw, 23, 20),
                        opc2: bits(raw, 7, 5),
                        crn: bits(raw, 19, 16),
                        crm: bits(raw, 3, 0),
                        crd: bits(raw, 15, 12),
                        rt: 0,
                        rt2: 0,
                    })
                } else {
                    Some(CpInsn {
                        kind: if raw & (1 << 20) != 0 {
                            CpKind::Mrc
                        } else {
                            CpKind::Mcr
                        },
                        two,
                        cp,
                        opc1: bits(raw, 23, 21),
                        opc2: bits(raw, 7, 5),
                        crn: bits(raw, 19, 16),
                        crm: bits(raw, 3, 0),
                        crd: 0,
                        rt: bits(raw, 15, 12),
                        rt2: 0,
                    })
                }
            }
            // `111T 1100 010L`: MCRR/MRRC. The rest of `110x` is LDC/STC.
            0b00 if (raw >> 21) & 7 == 0b010 => Some(CpInsn {
                kind: if raw & (1 << 20) != 0 {
                    CpKind::Mrrc
                } else {
                    CpKind::Mcrr
                },
                two,
                cp,
                opc1: bits(raw, 7, 4),
                opc2: 0,
                crn: 0,
                crm: bits(raw, 3, 0),
                crd: 0,
                rt: bits(raw, 15, 12),
                rt2: bits(raw, 19, 16),
            }),
            _ => None,
        }
    }

    /// The eight-bit immediate some coprocessors spell with `CRn:CRm`.
    #[must_use]
    #[inline]
    pub const fn tag(&self) -> u8 {
        (self.crn << 4) | (self.crm & 0xf)
    }
}

impl fmt::Display for CpInsn {
    /// The instruction in assembler syntax, as a listing shows it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use super::isa::RegName;
        let two = if self.two { "2" } else { "" };
        match self.kind {
            CpKind::Mrc if self.rt == 15 => write!(
                f,
                "MRC{two} p{}, #{}, APSR_nzcv, c{}, c{}, #{}",
                self.cp, self.opc1, self.crn, self.crm, self.opc2
            ),
            CpKind::Mcr | CpKind::Mrc => write!(
                f,
                "{}{two} p{}, #{}, {}, c{}, c{}, #{}",
                if self.kind == CpKind::Mcr {
                    "MCR"
                } else {
                    "MRC"
                },
                self.cp,
                self.opc1,
                RegName(self.rt),
                self.crn,
                self.crm,
                self.opc2
            ),
            CpKind::Mcrr | CpKind::Mrrc => write!(
                f,
                "{}{two} p{}, #{}, {}, {}, c{}",
                if self.kind == CpKind::Mcrr {
                    "MCRR"
                } else {
                    "MRRC"
                },
                self.cp,
                self.opc1,
                RegName(self.rt),
                RegName(self.rt2),
                self.crm
            ),
            CpKind::Cdp => write!(
                f,
                "CDP{two} p{}, #{}, c{}, c{}, c{}, #{}",
                self.cp, self.opc1, self.crd, self.crn, self.crm, self.opc2
            ),
        }
    }
}

/// One coprocessor access: the instruction and what the core supplies with
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpAccess {
    /// The instruction.
    pub insn: CpInsn,
    /// What the core is writing: `Rt` for `MCR`; `Rt` in the low word and
    /// `Rt2` in the high for `MCRR`; zero for the reads and for `CDP`.
    pub data: u64,
    /// The address of the instruction, for a diagnostic.
    pub pc: u32,
    /// The issuing processor: the id its bus accesses carry in
    /// [`MemAttrs::requester`](crate::core::space::MemAttrs::requester).
    pub requester: RequesterId,
    /// Whether the processor is executing privileged.
    pub privileged: bool,
    /// Whether the processor is in Secure state. Always `true` on a part
    /// modelled [`Security::SecureOnly`](super::Security::SecureOnly), and
    /// `false` on one without the Security Extension, whose one state the
    /// architecture calls Non-secure — a coprocessor that treats the two
    /// states differently should be attached to a part that has them.
    pub secure: bool,
}

/// What a coprocessor did with an access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpResult {
    /// It completed. The value is what a read returns — the word for `MRC`,
    /// `Rt` in the low word and `Rt2` in the high for `MRRC` — and is
    /// ignored for a write or a `CDP`.
    Done(u64),
    /// The coprocessor does not have this instruction: an `UNDEFINSTR`
    /// UsageFault.
    Undefined,
    /// The coprocessor is holding the instruction: it has not completed, and
    /// the core issues it again. See the module documentation.
    Stall,
}

/// A coprocessor on `CP0`–`CP7` of an M-profile core.
///
/// Called with the issuing core's execution lock held (`LockRank::BUS`), as
/// an MMIO handler is, so the same re-entrancy contract applies: take your
/// own `DEVICE`-ranked lock, mutate, release, and only then make an outward
/// call such as driving a wire. Never call back into the core.
pub trait Coprocessor: fmt::Debug + Send + Sync {
    /// Execute one instruction the core has already checked against `CPACR`.
    fn execute(&self, access: &CpAccess) -> CpResult;
}
