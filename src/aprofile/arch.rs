//! Which architecture a core implements: a version plus a set of
//! independently selectable extensions.
//!
//! `ROADMAP.md` §6.1.1 is the long form of why this is a lattice and not a
//! ladder. The short form: ARM versions do not nest. Thumb-2 arrives in v6T2,
//! *after* v6 and v6K, which lack it; the Security Extensions and the
//! Multiprocessing Extensions are independently present or absent within one
//! version; VFP is optional everywhere. So a decode site never asks
//! `version >= V6`. It asks the one question it means — "does this part have
//! the v6 media instructions?" — and the answer is a field here.
//!
//! [`Version`] still exists, because a handful of behaviours genuinely are the
//! version's rather than an extension's: what an unaligned `LDR` does, and
//! whether a data-processing write to the PC interworks. Those read it through
//! the named helpers below rather than by comparing it.
//!
//! # Sources
//!
//! *ARM Architecture Reference Manual, ARMv7-A and ARMv7-R edition* (ARM DDI
//! 0406C), A1.3 ("Architecture versions, profiles, and variants"), A1.4
//! ("Architecture extensions") and appendix D ("Differences between ARMv6 and
//! ARMv7") and appendix E ("ARMv4 and ARMv5 differences"); *Cortex-A9
//! Technical Reference Manual* (ARM DDI 0388) chapter 1 for which options the
//! part has.

/// An architecture version.
///
/// A `#[repr(transparent)]` newtype with named constants, not an enum
/// (CLAUDE.md, "Type conventions"). Deliberately **not** `PartialOrd`: the
/// versions are not a chain, and an ordering would invite exactly the
/// `>= V6` comparison this module exists to prevent.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Version(pub u8);

impl Version {
    /// ARMv4T: ARM7TDMI.
    pub const V4T: Version = Version(0x4b);
    /// ARMv5TE(J): ARM926EJ-S.
    pub const V5TE: Version = Version(0x5e);
    /// ARMv6: ARM1136.
    pub const V6: Version = Version(0x60);
    /// ARMv6K: ARM11 MPCore, ARM1176.
    pub const V6K: Version = Version(0x6b);
    /// ARMv6T2: ARM1156T2.
    pub const V6T2: Version = Version(0x62);
    /// ARMv7: Cortex-A8, Cortex-A9.
    pub const V7: Version = Version(0x70);
    /// Armv8-A, AArch32 subset. The individual extensions still gate
    /// floating point, SIMD, virtualization and other optional facilities.
    pub const V8_A32: Version = Version(0x80);

    /// The name a debugger or an error message prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self.0 {
            0x4b => "ARMv4T",
            0x5e => "ARMv5TE",
            0x60 => "ARMv6",
            0x6b => "ARMv6K",
            0x62 => "ARMv6T2",
            0x70 => "ARMv7",
            0x80 => "Armv8-A (AArch32 subset)",
            _ => "ARM?",
        }
    }
}

/// Which VFP register file and instruction set a part has, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Vfp {
    /// The VFP architecture version: 2 or 3.
    pub version: u8,
    /// Thirty-two double registers rather than sixteen (VFPv3-D32).
    pub d32: bool,
}

impl Vfp {
    /// VFPv2, as on ARM1136JF-S and ARM1176JZF-S.
    pub const V2: Vfp = Vfp {
        version: 2,
        d32: false,
    };
    /// VFPv3-D16.
    pub const V3_D16: Vfp = Vfp {
        version: 3,
        d32: false,
    };
    /// VFPv3-D32, which is what a Cortex-A9 with NEON has.
    pub const V3_D32: Vfp = Vfp {
        version: 3,
        d32: true,
    };
}

/// The independently selectable parts of the architecture.
///
/// Total and un-`cfg`'d (`ROADMAP.md` §6.1.1): every field exists in every
/// build, so `Arch` has one shape and a downstream crate can name a preset
/// portably. Whether the *code* behind a field was compiled in is a separate
/// question, answered at construction.
#[allow(clippy::struct_excessive_bools)] // It is a set of independent flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extensions {
    /// The 16-bit Thumb instruction set (T).
    pub thumb: bool,
    /// The DSP extensions (E): `QADD`, `SMLA<x><y>`, `LDRD`/`STRD`, `PLD`.
    pub dsp: bool,
    /// The ARMv6 additions to A32: the media instructions (`REV`, the
    /// extends, `SEL`, the parallel add/subtract family, `SSAT`/`USAT`,
    /// `PKH`, the dual multiplies, `UMAAL`), `CPS`, `SRS`/`RFE`, `SETEND`,
    /// `LDREX`/`STREX`, and unaligned access support.
    pub v6: bool,
    /// The ARMv6K additions: `LDREXB`/`LDREXH`/`LDREXD` and the matching
    /// stores, `CLREX`, and the `YIELD`/`WFE`/`WFI`/`SEV` hints.
    pub v6k: bool,
    /// Thumb-2 (v6T2): the 32-bit Thumb encodings and `IT`, plus the A32
    /// instructions that arrived with it — `MOVW`/`MOVT`, `BFC`/`BFI`,
    /// `SBFX`/`UBFX`, `RBIT`, `MLS`, and the unprivileged halfword and
    /// signed-byte loads and stores.
    pub thumb2: bool,
    /// The ARMv7 additions: `DMB`/`DSB`/`ISB`, `PLI`, `DBG`, and the
    /// interworking data-processing write to the PC.
    pub v7: bool,
    /// The Multiprocessing Extensions: `PLDW`, and `MPIDR` reporting a
    /// cluster.
    pub mp: bool,
    /// The Security Extensions (TrustZone): Monitor mode, `SMC`, and the
    /// banked CP15 registers.
    pub security: bool,
    /// `SDIV`/`UDIV` in the Thumb instruction set.
    pub idiv_thumb: bool,
    /// `SDIV`/`UDIV` in the ARM instruction set.
    pub idiv_arm: bool,
    /// The VFP floating-point extension, if present.
    pub vfp: Option<Vfp>,
    /// Opt into AArch32 Advanced SIMD. Requires a VFP unit with 32 D
    /// registers. The Cryptographic Extension is not part of it: that is
    /// `Arm::with_crypto`, chosen when the core is built.
    pub neon: bool,
    /// `WFE`, `WFI` and `SEV` execute as the instructions ARMv6K defines —
    /// sleep and wake — rather than as `NOP`s.
    ///
    /// A part property inside one architecture version rather than an
    /// extension of its own: the ARM1176JZF-S is an ARMv6K part with the
    /// v6K exclusives, but "WFI is a valid instruction but is treated as a
    /// NOP" there, and every hint but `YIELD` behaves as `NOP` (ARM1176JZF-S
    /// TRM, DDI 0301H, 2.4 and the NOP-compatible hint description); the part
    /// waits for an interrupt through CP15's `c7, c0, 4` instead. Only
    /// meaningful with [`v6k`](Extensions::v6k).
    pub wait_hints: bool,
}

impl Extensions {
    /// Nothing beyond the base instruction set.
    pub const NONE: Extensions = Extensions {
        thumb: false,
        dsp: false,
        v6: false,
        v6k: false,
        thumb2: false,
        v7: false,
        mp: false,
        security: false,
        idiv_thumb: false,
        idiv_arm: false,
        vfp: None,
        neon: false,
        wait_hints: false,
    };
}

/// A core's architecture: its version and its extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arch {
    /// The architecture version.
    pub version: Version,
    /// The extensions this part has.
    pub ext: Extensions,
}

impl Arch {
    /// ARMv5TE, as implemented by an ARM926EJ-S: Thumb and the DSP extensions.
    /// Jazelle is not modelled; `BXJ` behaves as `BX`, which is what the
    /// architecture permits of a trivial Jazelle implementation.
    pub const V5TE: Arch = Arch {
        version: Version::V5TE,
        ext: Extensions {
            thumb: true,
            dsp: true,
            ..Extensions::NONE
        },
    };

    /// A Cortex-A9 MPCore (ARMv7-A) as the R-Car H1 builds it: Thumb-2, the
    /// Security and Multiprocessing Extensions, VFPv3-D32 and NEON, no
    /// hardware divide (Cortex-A9 TRM 1.1 and 1.3).
    ///
    /// The A9 preset keeps NEON off. Only the optional Cortex-A53
    /// AArch32 SIMD preset executes Advanced SIMD.
    pub const CORTEX_A9: Arch = Arch {
        version: Version::V7,
        ext: Extensions {
            thumb: true,
            dsp: true,
            v6: true,
            v6k: true,
            thumb2: true,
            v7: true,
            mp: true,
            security: true,
            idiv_thumb: false,
            idiv_arm: false,
            vfp: Some(Vfp::V3_D32),
            neon: false,
            wait_hints: true,
        },
    };

    /// AArch32 on Cortex-A53. The Armv7-A subset with ARM and Thumb divide,
    /// VFPv3, MP and wait hints, plus Armv8 acquire/release transfers.
    /// There is no Monitor mode, virtualization or Advanced SIMD.
    pub const CORTEX_A53_A32: Arch = Arch {
        version: Version::V8_A32,
        ext: Extensions {
            thumb: true,
            dsp: true,
            v6: true,
            v6k: true,
            thumb2: true,
            v7: true,
            mp: true,
            security: false,
            idiv_thumb: true,
            idiv_arm: true,
            vfp: Some(Vfp::V3_D32),
            neon: false,
            wait_hints: true,
        },
    };

    /// Cortex-A53 in AArch32 with Advanced SIMD.
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    pub const CORTEX_A53_A32_SIMD: Arch = Arch {
        ext: Extensions {
            neon: true,
            ..Self::CORTEX_A53_A32.ext
        },
        ..Self::CORTEX_A53_A32
    };

    /// An ARM1176JZF-S (ARMv6KZ): Thumb, the DSP extensions, the ARMv6 media
    /// instructions and the ARMv6K exclusives, the Security Extensions and a
    /// VFPv2 unit (VFP11) — and no Thumb-2, no ARMv7 additions, no hardware
    /// divide (ARM1176JZF-S TRM, DDI 0301H, 1.1 and 2.4; chapter 20 for the
    /// VFP11). Jazelle is trivial, as on the ARM926EJ-S. Its hints other than
    /// `YIELD` are `NOP`s ([`Extensions::wait_hints`]).
    pub const ARM1176JZFS: Arch = Arch {
        version: Version::V6K,
        ext: Extensions {
            thumb: true,
            dsp: true,
            v6: true,
            v6k: true,
            thumb2: false,
            v7: false,
            mp: false,
            security: true,
            idiv_thumb: false,
            idiv_arm: false,
            vfp: Some(Vfp::V2),
            neon: false,
            wait_hints: false,
        },
    };

    /// Armv8-A's A32/T32 acquire and release instructions, including
    /// the exclusive forms. These are independent of VFP and Advanced SIMD.
    #[must_use]
    pub const fn has_acquire_release(self) -> bool {
        matches!(self.version, Version::V8_A32)
    }

    /// The `CRC32*` and `CRC32C*` instructions in A32 and T32
    /// (`ID_ISAR5.CRC32`). Optional in Armv8.0 and present on every
    /// Cortex-A53, with or without the vector unit.
    #[must_use]
    pub const fn has_crc32(self) -> bool {
        matches!(self.version, Version::V8_A32)
    }

    /// Whether an unaligned word or halfword access is performed as such
    /// (when `SCTLR.U` or ARMv7 says so) rather than rotated.
    ///
    /// ARMv6 introduced unaligned support behind `SCTLR.U`; ARMv7 made it the
    /// only behaviour (DDI 0406C A3.2.1, appendix D12.3). Whether the bit is
    /// set is the MMU's to report, so this is only "can the part do it at
    /// all".
    #[must_use]
    pub const fn has_unaligned(self) -> bool {
        self.ext.v6
    }

    /// Whether a data-processing instruction writing the PC in ARM state
    /// interworks, the way `BX` does (`ALUWritePC`, DDI 0406C A2.3.2). ARMv7
    /// only; on earlier parts it is a plain branch.
    #[must_use]
    pub const fn alu_write_pc_interworks(self) -> bool {
        self.ext.v7
    }
}

impl Default for Arch {
    fn default() -> Arch {
        Arch::V5TE
    }
}

#[cfg(test)]
mod tests;
