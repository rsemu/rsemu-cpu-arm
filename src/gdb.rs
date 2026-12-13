//! The register maps the gdb stub serves for the ARM cores: `ARM`
//! (`cpu-arm-aprofile`), `A64` (`cpu-arm-a64`) and `V7M` (`cpu-arm-v7m`).
//!
//! The types are [`core::debug`](rsemu_core::debug)'s; the maps live here,
//! beside the `save` whose chunk layout their offsets index, and this
//! family's `register` adds them to a catalog with
//! [`Catalog::add_gdb_arch`](rsemu_core::machine::Catalog::add_gdb_arch)
//! (`docs/split/design.md` §2.3). They moved here from `host::gdb::arch`,
//! which still re-exports them.

// Each map is behind its own core's feature, and a build may have any
// subset of the three.
#![allow(unused_imports)]

use alloc::vec::Vec;

use rsemu_core::debug::{Access, Arch, Computed, Feature, RegDesc, RegType, RetireCounter, field};

// -- ARMv5TE ----------------------------------------------------------------

/// `src/cpu/arm/aprofile/mod.rs`'s `save`: `r[0..16]` then `cpsr`, all `u32`.
///
/// Re-verified at chunk version 6. v3 appended CP15's registers at the *end*
/// of the chunk, and only when the core was built with one; v4 to v6 (the
/// ARMv6/v7 PSR fields, VFP, the VMSAv7 CP15) append after that again. The
/// prefix these offsets index -- `r[0..16]`, `cpsr`, the banks, the `SPSR`s and
/// then the cycle counter at byte 176 -- is byte-for-byte what v2 wrote.
#[cfg(feature = "cpu-arm-aprofile")]
static ARM_REGS: [RegDesc; 17] = arm_regs();

#[cfg(feature = "cpu-arm-aprofile")]
const fn arm_regs() -> [RegDesc; 17] {
    const NAMES: [&str; 16] = [
        "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp",
        "lr", "pc",
    ];
    let mut out = [RegDesc::int("cpsr", 4, 64); 17];
    let mut i = 0;
    while i < 16 {
        out[i] = RegDesc {
            name: NAMES[i],
            bytes: 4,
            offset: i * 4,
            ty: match i {
                13 => RegType::DataPtr,
                15 => RegType::CodePtr,
                _ => RegType::Int,
            },
        };
        i += 1;
    }
    out
}

/// The ARM926EJ-S-class core.
#[cfg(feature = "cpu-arm-aprofile")]
pub static ARM: Arch = Arch {
    class: &super::aprofile::CLASS,
    // 7 appends the hold latch and reset address after everything else; the
    // register offsets are those of 6.
    verified_version: 7,
    features: &[Feature::whole("org.rsemu.arm")],
    architecture: Some("arm"),
    regs: &ARM_REGS,
    pc: 15,
    // r[16] + cpsr + banked_sp_lr[6][2] + banked_r8_r12[2][5] + spsr[5], all u32.
    retire: Some(RetireCounter {
        offset: 176,
        bytes: 8,
    }),
    computed: None,
};

// -- AArch64 ----------------------------------------------------------------

/// Where `cpu.arm.a64`'s chunk stops being a table of constants.
///
/// `src/cpu/arm/a64/mod.rs`'s `save` writes, in order: `x[0..31]` as `u64`,
/// the thirty-two SIMD&FP registers as a low and a high `u64` each, `pc`,
/// `cycles`, `debt`, `faults`, a `wfi` byte, then the exclusive monitor — one
/// byte saying whether it is armed, **followed by an eight-byte address only
/// when it is**. Everything after that moves.
///
/// So: `x` at `0`, the vectors at `248`, `pc` at `760` and `cycles` at `768`
/// are constants and are written as offsets in the table; `SP` and `PSTATE`
/// are behind the hole and are [`RegDesc::COMPUTED`].
#[cfg(feature = "cpu-arm-a64")]
mod a64_layout {
    /// The byte saying whether the exclusive monitor is armed.
    pub(super) const EXCLUSIVE_TAG: usize = 793;
    /// The first byte after the monitor when it is *not* armed.
    pub(super) const AFTER_MONITOR: usize = 794;
    /// What being armed adds to every offset from here on.
    pub(super) const MONITOR_ADDR: usize = 8;
    /// `PSTATE.NZCV`, as a `u32`, relative to the end of the monitor.
    pub(super) const NZCV: usize = 0;
    /// `PSTATE.DAIF`, as a `u64`.
    pub(super) const DAIF: usize = 4;
    /// `PSTATE.EL`, as one byte: `0` for EL0, `1` for EL1.
    pub(super) const EL: usize = 12;
    /// `PSTATE.SPSel`, as one byte.
    pub(super) const SPSEL: usize = 13;
    /// The thirty system-register words, of which `SP_EL0` is the first and
    /// `SP_EL1` the second.
    pub(super) const SYSREGS: usize = 14;
    /// How many of those words there are; the interrupt lines follow them.
    pub(super) const SYSREG_WORDS: usize = 30;
    /// The shortest chunk this map can decode: the whole thing with the
    /// monitor disarmed, up to and including the interrupt lines.
    pub(super) const MIN_REACH: usize = AFTER_MONITOR + SYSREGS + SYSREG_WORDS * 8 + 8;

    /// Where the fields after the exclusive monitor start, for this chunk.
    ///
    /// `None` when the chunk is too short to hold the byte that says.
    pub(super) fn base(chunk: &[u8]) -> Option<usize> {
        let armed = *chunk.get(EXCLUSIVE_TAG)? != 0;
        Some(AFTER_MONITOR + if armed { MONITOR_ADDR } else { 0 })
    }

    /// Whether `SP` currently names `SP_EL1` rather than `SP_EL0`.
    ///
    /// DDI 0487 D1: at EL0 the stack pointer is always `SP_EL0` whatever
    /// `SPSel` says. The core's own `SysRegs::sp_is_el1` is the same rule; it
    /// is repeated rather than called because there is no route from a
    /// `dyn Device` to it.
    pub(super) fn sp_is_el1(chunk: &[u8], base: usize) -> Option<bool> {
        let el = *chunk.get(base + EL)?;
        let spsel = *chunk.get(base + SPSEL)?;
        Some(el == 1 && spsel != 0)
    }

    /// Where the selected stack pointer lives in this chunk.
    pub(super) fn sp_offset(chunk: &[u8], base: usize) -> Option<usize> {
        let bank = usize::from(sp_is_el1(chunk, base)?);
        Some(base + SYSREGS + bank * 8)
    }
}

/// `x0`-`x30`, `sp`, `pc`, `cpsr`: gdb's `org.gnu.gdb.aarch64.core`, in gdb's
/// order.
#[cfg(feature = "cpu-arm-a64")]
static A64_REGS: [RegDesc; 34] = a64_regs();

#[cfg(feature = "cpu-arm-a64")]
const fn a64_regs() -> [RegDesc; 34] {
    const NAMES: [&str; 31] = [
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
        "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26",
        "x27", "x28", "x29", "x30",
    ];
    let mut out = [RegDesc::int("cpsr", 4, RegDesc::COMPUTED); 34];
    let mut i = 0;
    while i < 31 {
        out[i] = RegDesc::int(NAMES[i], 8, i * 8);
        i += 1;
    }
    out[31] = RegDesc {
        name: "sp",
        bytes: 8,
        offset: RegDesc::COMPUTED,
        ty: RegType::DataPtr,
    };
    out[32] = RegDesc {
        name: "pc",
        bytes: 8,
        offset: 760,
        ty: RegType::CodePtr,
    };
    out
}

/// `SP` and `PSTATE`, which no byte offset can name. See [`Computed`].
#[cfg(feature = "cpu-arm-a64")]
static A64_COMPUTED: Computed = Computed {
    read: a64_read,
    write: a64_write,
    reach: a64_layout::MIN_REACH,
    // `cpsr` is register 33 and selects which bank `sp` (31) names, so it goes
    // in first whatever order the packet has them in.
    selects: &[33],
};

/// `PSTATE` as gdb's `cpsr`, and the selected stack pointer.
///
/// The `cpsr` encoding is the one an exception would save in `SPSR_EL1`
/// (DDI 0487 D1.11): `NZCV` at 31:28, `DAIF` at 9:6, `M[4]` clear for AArch64
/// and `M[3:0]` naming the level and the stack pointer — `0b0000` for EL0t,
/// `0b0100` for EL1t, `0b0101` for EL1h. That is what gdb's AArch64 gdbarch
/// decodes, and it is what the core's own `SysRegs::spsr` composes.
#[cfg(feature = "cpu-arm-a64")]
fn a64_read(chunk: &[u8], index: usize, out: &mut Vec<u8>) -> Access {
    use a64_layout as l;
    let Some(base) = l::base(chunk) else {
        return Access::Refused;
    };
    match index {
        31 => match l::sp_offset(chunk, base).and_then(|at| field(chunk, at, 8)) {
            Some(sp) => {
                out.extend_from_slice(&sp.to_le_bytes());
                Access::Done
            }
            None => Access::Refused,
        },
        33 => {
            let (Some(nzcv), Some(daif), Some(el), Some(el1)) = (
                field(chunk, base + l::NZCV, 4),
                field(chunk, base + l::DAIF, 8),
                field(chunk, base + l::EL, 1),
                l::sp_is_el1(chunk, base),
            ) else {
                return Access::Refused;
            };
            // `DAIF` is masked to its four bits rather than trusted whole: the
            // chunk holds the core's own field and this is the register gdb
            // will write back.
            let pstate = (nzcv & 0xf000_0000) | (daif & 0x3c0) | (el << 2) | u64::from(el1);
            out.extend_from_slice(&(pstate as u32).to_le_bytes());
            Access::Done
        }
        _ => Access::Slice,
    }
}

/// The inverse of [`a64_read`].
///
/// A `PSTATE` whose `M[3:0]` names AArch32 or an exception level this core
/// does not have is **refused**, exactly as the core's own `restore_pstate`
/// refuses it: writing the byte anyway would produce a chunk whose `load`
/// fails, and a failing `load` is a debugger that corrupted the machine.
#[cfg(feature = "cpu-arm-a64")]
fn a64_write(chunk: &mut [u8], index: usize, data: &[u8]) -> Access {
    use a64_layout as l;
    let Some(base) = l::base(chunk) else {
        return Access::Refused;
    };
    match index {
        31 => {
            let (Some(at), Ok(value)) = (l::sp_offset(chunk, base), <[u8; 8]>::try_from(data))
            else {
                return Access::Refused;
            };
            match chunk.get_mut(at..at + 8) {
                Some(slot) => {
                    slot.copy_from_slice(&value);
                    Access::Done
                }
                None => Access::Refused,
            }
        }
        33 => {
            let Ok(bytes) = <[u8; 4]>::try_from(data) else {
                return Access::Refused;
            };
            let pstate = u32::from_le_bytes(bytes);
            let (el, spsel) = match pstate & 0x1f {
                0b0_0000 => (0u8, 0u8),
                0b0_0100 => (1, 0),
                0b0_0101 => (1, 1),
                // `M[4]` set is a return to AArch32, and anything else names
                // EL2 or EL3. Neither exists on this core.
                _ => return Access::Refused,
            };
            let nzcv = pstate & 0xf000_0000;
            let daif = u64::from(pstate & 0x3c0);
            let ok = (|| {
                chunk
                    .get_mut(base + l::NZCV..base + l::NZCV + 4)?
                    .copy_from_slice(&nzcv.to_le_bytes());
                chunk
                    .get_mut(base + l::DAIF..base + l::DAIF + 8)?
                    .copy_from_slice(&daif.to_le_bytes());
                *chunk.get_mut(base + l::EL)? = el;
                *chunk.get_mut(base + l::SPSEL)? = spsel;
                Some(())
            })();
            match ok {
                Some(()) => Access::Done,
                None => Access::Refused,
            }
        }
        _ => Access::Slice,
    }
}

/// The AArch64 core.
///
/// The one map in this file that claims an `org.gnu.gdb.*` feature name, and
/// it is entitled to: gdb's AArch64 gdbarch requires
/// `org.gnu.gdb.aarch64.core` to hold `x0`-`x30`, `sp`, `pc` and `cpsr`, in
/// that order and at those widths, and that is exactly the thirty-four
/// registers above. The `org.gnu.gdb.aarch64.fpu` feature is optional and is
/// not offered: the SIMD&FP file is in the chunk, but a `V` register is a
/// union type in a description rather than an integer, which is a description
/// to get right rather than three lines to add.
///
/// Because the promise is kept, `<architecture>aarch64</architecture>` is
/// claimed too — so a gdb with an AArch64 gdbarch **accepts** this description
/// rather than falling back to a built-in layout, which is the difference
/// between this core and `cpu.x86` below.
#[cfg(feature = "cpu-arm-a64")]
pub static A64: Arch = Arch {
    class: &super::a64::CLASS,
    verified_version: 2,
    features: &[Feature::whole("org.gnu.gdb.aarch64.core")],
    architecture: Some("aarch64"),
    regs: &A64_REGS,
    pc: 32,
    // `cycles`, straight after `pc`.
    retire: Some(RetireCounter {
        offset: 768,
        bytes: 8,
    }),
    computed: Some(&A64_COMPUTED),
};

// -- ARMv7-M ----------------------------------------------------------------

/// Where each field of `cpu.arm.v7m`'s chunk starts.
///
/// `src/cpu/arm/v7m/mod.rs`'s `save`, in order: `r[0..16]` as `u32`, the
/// *other* stack pointer, a byte saying which one that is, `xPSR`, `PRIMASK`
/// and `FAULTMASK` as bytes, `BASEPRI` as a byte, then `CONTROL` as a word.
///
/// A module of named constants rather than literals at each use, because six
/// of the eight are read by the hooks below as well as by the table, and an
/// offset written twice is an offset that can move once.
#[cfg(feature = "cpu-arm-v7m")]
mod v7m_layout {
    /// `r[13]`, the *selected* stack pointer.
    pub(super) const SP: usize = 13 * 4;
    /// The stack pointer that is not selected.
    pub(super) const SP_OTHER: usize = 64;
    /// One byte: whether `r[13]` is `PSP` rather than `MSP`.
    pub(super) const SP_IS_PSP: usize = 68;
    /// `xPSR`.
    pub(super) const XPSR: usize = 69;
    /// `PRIMASK.PM`, one byte.
    pub(super) const PRIMASK: usize = 73;
    /// `FAULTMASK.FM`, one byte.
    pub(super) const FAULTMASK: usize = 74;
    /// `BASEPRI`, one byte.
    pub(super) const BASEPRI: usize = 75;
    /// `CONTROL`, a word.
    pub(super) const CONTROL: usize = 76;
    /// One past `CONTROL`: the shortest chunk the hooks can decode.
    pub(super) const REACH: usize = CONTROL + 4;

    /// `xPSR.Exception` — non-zero in Handler mode (DDI 0403 B1.4.2).
    pub(super) const EXCEPTION: u32 = 0x1ff;
    /// `CONTROL.SPSEL`, which selects `PSP` in Thread mode (DDI 0403 B1.4.4).
    pub(super) const SPSEL: u32 = 1 << 1;
}

/// gdb's register numbers for the M-profile map, which the hooks below switch
/// on.
#[cfg(feature = "cpu-arm-v7m")]
mod v7m_reg {
    /// `sp` — `r[13]`, and computed only so that a `G` packet writes it
    /// *after* the registers that decide which bank it is.
    pub(super) const SP: usize = 13;
    /// `xpsr`, computed because writing it can change the mode and so the
    /// stack-pointer banking.
    pub(super) const XPSR: usize = 16;
    /// The first register of `org.gnu.gdb.arm.m-system`.
    pub(super) const MSP: usize = 17;
    /// `psp`.
    pub(super) const PSP: usize = 18;
    /// `primask`, which gdb wants as a word and the core keeps as a byte.
    pub(super) const PRIMASK: usize = 19;
    /// `basepri`, likewise.
    pub(super) const BASEPRI: usize = 20;
    /// `faultmask`, likewise.
    pub(super) const FAULTMASK: usize = 21;
    /// `control`, computed because it selects the stack-pointer bank.
    pub(super) const CONTROL: usize = 22;
}

/// `r0`-`r12`, `sp`, `lr`, `pc`, `xpsr`, then the system block.
///
/// `r[13]` is the selected stack pointer and `r[15]` the program counter
/// (`Regs`'s own documentation), so gdb's `sp`, `lr` and `pc` are slices of the
/// register array: the chunk already holds the active bank where an ARM
/// programmer expects it, with the inactive one beside it. `MSP` and `PSP`
/// individually are not slices — which of the two bytes ranges each one is
/// depends on `sp_is_psp` — so those are the [`Computed`] entries, along with
/// the three mask registers the core keeps narrower than gdb asks for.
#[cfg(feature = "cpu-arm-v7m")]
static V7M_REGS: [RegDesc; 23] = v7m_regs();

#[cfg(feature = "cpu-arm-v7m")]
const fn v7m_regs() -> [RegDesc; 23] {
    const NAMES: [&str; 16] = [
        "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp",
        "lr", "pc",
    ];
    let mut out = [RegDesc::int("xpsr", 4, RegDesc::COMPUTED); 23];
    let mut i = 0;
    while i < 16 {
        out[i] = RegDesc {
            name: NAMES[i],
            bytes: 4,
            // `sp` answers from the hook, so that a whole-file write puts it
            // in the bank `CONTROL` selects rather than the one it used to.
            offset: if i == 13 { RegDesc::COMPUTED } else { i * 4 },
            ty: match i {
                13 => RegType::DataPtr,
                15 => RegType::CodePtr,
                _ => RegType::Int,
            },
        };
        i += 1;
    }
    // `org.gnu.gdb.arm.m-system`, every entry of it computed: two banked stack
    // pointers and three registers the core keeps narrower than gdb declares
    // them, plus a `CONTROL` whose write has to re-derive the banking.
    out[v7m_reg::MSP] = RegDesc {
        name: "msp",
        bytes: 4,
        offset: RegDesc::COMPUTED,
        ty: RegType::DataPtr,
    };
    out[v7m_reg::PSP] = RegDesc {
        name: "psp",
        bytes: 4,
        offset: RegDesc::COMPUTED,
        ty: RegType::DataPtr,
    };
    out[v7m_reg::PRIMASK] = RegDesc::int("primask", 4, RegDesc::COMPUTED);
    out[v7m_reg::BASEPRI] = RegDesc::int("basepri", 4, RegDesc::COMPUTED);
    out[v7m_reg::FAULTMASK] = RegDesc::int("faultmask", 4, RegDesc::COMPUTED);
    out[v7m_reg::CONTROL] = RegDesc::int("control", 4, RegDesc::COMPUTED);
    out
}

/// The two features an M-profile description is split into.
///
/// GDB's ARM gdbarch looks each register up **in the feature it belongs to**,
/// so `msp` declared inside `org.gnu.gdb.arm.m-profile` is a register GDB does
/// not find. The manual's ARM Features appendix names `msp` and `psp` as what
/// `org.gnu.gdb.arm.m-system` must contain; the four mask and control
/// registers are looked for in the same feature and are what every M-profile
/// stub puts there, which is why they are here and not in an `org.rsemu.*`
/// feature of our own.
#[cfg(feature = "cpu-arm-v7m")]
static V7M_FEATURES: [Feature; 2] = [
    Feature::whole("org.gnu.gdb.arm.m-profile"),
    Feature::at("org.gnu.gdb.arm.m-system", v7m_reg::MSP),
];

/// The banked stack pointers, the narrow system registers, and the two writes
/// that have to re-derive which bank is which.
///
/// Three separate jobs, and they are all here because they all turn on one
/// byte of the chunk:
///
/// * **Banking.** The chunk keeps the *selected* stack pointer in `r[13]` and
///   the other one beside it, with `sp_is_psp` saying which is which. gdb asks
///   for `msp` and `psp` by name, so each is one of the two depending on that
///   byte.
/// * **Width.** `PRIMASK` and `FAULTMASK` are single bits and `BASEPRI` is a
///   byte; gdb declares all three thirty-two bits wide, as the parts' own
///   `MRS` encodings do (DDI 0403 B4.2.2-B4.2.5).
/// * **The invariant.** `sp_is_psp` is not independent state: it is
///   `!Handler && CONTROL.SPSEL` (DDI 0403 B1.4.1), and the core keeps it that
///   way with `sync_stack` after every write to either input. A debugger's
///   write goes through `Device::load`, which restores the byte as it finds
///   it — so writing `xpsr` or `control` here re-derives it, or the core
///   resumes with the guest's stack pointer in the wrong bank.
#[cfg(feature = "cpu-arm-v7m")]
static V7M_COMPUTED: Computed = Computed {
    read: v7m_read,
    write: v7m_write,
    reach: v7m_layout::REACH,
    // `control` selects which bank `sp`, `msp` and `psp` land in, so it is
    // written before them. `xpsr` is the other input to that decision and is
    // an ordinary slice write, which the first pass does in register order —
    // sixteen comes before twenty-two, so it is already in place.
    selects: &[v7m_reg::CONTROL],
};

/// Whether `r[13]` currently holds `PSP`.
#[cfg(feature = "cpu-arm-v7m")]
fn v7m_sp_is_psp(chunk: &[u8]) -> Option<bool> {
    Some(*chunk.get(v7m_layout::SP_IS_PSP)? != 0)
}

/// A `u32` field of the chunk.
#[cfg(feature = "cpu-arm-v7m")]
fn v7m_word(chunk: &[u8], offset: usize) -> Option<u32> {
    let slice = chunk.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Restore `sp_is_psp = !Handler && CONTROL.SPSEL`, swapping the banks if the
/// answer changed. The core's `sync_stack`, done to a chunk.
#[cfg(feature = "cpu-arm-v7m")]
fn v7m_sync_stack(chunk: &mut [u8]) -> Option<()> {
    let xpsr = v7m_word(chunk, v7m_layout::XPSR)?;
    let control = v7m_word(chunk, v7m_layout::CONTROL)?;
    let want_psp = xpsr & v7m_layout::EXCEPTION == 0 && control & v7m_layout::SPSEL != 0;
    if want_psp == v7m_sp_is_psp(chunk)? {
        return Some(());
    }
    let sp = v7m_word(chunk, v7m_layout::SP)?;
    let other = v7m_word(chunk, v7m_layout::SP_OTHER)?;
    chunk
        .get_mut(v7m_layout::SP..v7m_layout::SP + 4)?
        .copy_from_slice(&other.to_le_bytes());
    chunk
        .get_mut(v7m_layout::SP_OTHER..v7m_layout::SP_OTHER + 4)?
        .copy_from_slice(&sp.to_le_bytes());
    *chunk.get_mut(v7m_layout::SP_IS_PSP)? = u8::from(want_psp);
    Some(())
}

#[cfg(feature = "cpu-arm-v7m")]
fn v7m_read(chunk: &[u8], index: usize, out: &mut Vec<u8>) -> Access {
    // The offset this register's bytes are at, or `None` for one that is not
    // the hook's.
    let offset = match index {
        v7m_reg::SP => Some(v7m_layout::SP),
        v7m_reg::XPSR => Some(v7m_layout::XPSR),
        v7m_reg::CONTROL => Some(v7m_layout::CONTROL),
        v7m_reg::MSP | v7m_reg::PSP => {
            let Some(is_psp) = v7m_sp_is_psp(chunk) else {
                return Access::Refused;
            };
            // `MSP` is `r[13]` unless `PSP` is the selected one, and `PSP` is
            // the mirror of that.
            Some(if is_psp == (index == v7m_reg::PSP) {
                v7m_layout::SP
            } else {
                v7m_layout::SP_OTHER
            })
        }
        // The narrow ones, widened to the width gdb declared.
        v7m_reg::PRIMASK | v7m_reg::BASEPRI | v7m_reg::FAULTMASK => {
            let at = match index {
                v7m_reg::PRIMASK => v7m_layout::PRIMASK,
                v7m_reg::BASEPRI => v7m_layout::BASEPRI,
                _ => v7m_layout::FAULTMASK,
            };
            return match chunk.get(at) {
                Some(byte) => {
                    out.extend_from_slice(&u32::from(*byte).to_le_bytes());
                    Access::Done
                }
                None => Access::Refused,
            };
        }
        _ => None,
    };
    let Some(offset) = offset else {
        return Access::Slice;
    };
    match chunk.get(offset..offset + 4) {
        Some(bytes) => {
            out.extend_from_slice(bytes);
            Access::Done
        }
        None => Access::Refused,
    }
}

#[cfg(feature = "cpu-arm-v7m")]
fn v7m_write(chunk: &mut [u8], index: usize, data: &[u8]) -> Access {
    let narrow = |chunk: &mut [u8], at: usize, byte: u8| match chunk.get_mut(at) {
        Some(slot) => {
            *slot = byte;
            Access::Done
        }
        None => Access::Refused,
    };
    if data.len() != 4 {
        // Every register this hook owns is four bytes on the wire.
        return match index {
            v7m_reg::SP
            | v7m_reg::XPSR
            | v7m_reg::MSP
            | v7m_reg::PSP
            | v7m_reg::PRIMASK
            | v7m_reg::BASEPRI
            | v7m_reg::FAULTMASK
            | v7m_reg::CONTROL => Access::Refused,
            _ => Access::Slice,
        };
    }
    let value = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let offset = match index {
        v7m_reg::SP => v7m_layout::SP,
        v7m_reg::XPSR | v7m_reg::CONTROL => {
            let at = if index == v7m_reg::XPSR {
                v7m_layout::XPSR
            } else {
                v7m_layout::CONTROL
            };
            let Some(dst) = chunk.get_mut(at..at + 4) else {
                return Access::Refused;
            };
            dst.copy_from_slice(data);
            // Both inputs to the banking invariant; either can move it.
            return match v7m_sync_stack(chunk) {
                Some(()) => Access::Done,
                None => Access::Refused,
            };
        }
        v7m_reg::MSP | v7m_reg::PSP => {
            let Some(is_psp) = v7m_sp_is_psp(chunk) else {
                return Access::Refused;
            };
            if is_psp == (index == v7m_reg::PSP) {
                v7m_layout::SP
            } else {
                v7m_layout::SP_OTHER
            }
        }
        // `PRIMASK.PM` and `FAULTMASK.FM` are one bit each and the chunk holds
        // them as a `bool`, so anything non-zero is the bit set — writing the
        // low byte verbatim would put a value in there that `read_bool`
        // rejects on the way back in.
        v7m_reg::PRIMASK => return narrow(chunk, v7m_layout::PRIMASK, u8::from(value != 0)),
        v7m_reg::FAULTMASK => return narrow(chunk, v7m_layout::FAULTMASK, u8::from(value != 0)),
        // `BASEPRI` is a whole byte, and the bits above it are RES0.
        v7m_reg::BASEPRI => return narrow(chunk, v7m_layout::BASEPRI, value as u8),
        _ => return Access::Slice,
    };
    match chunk.get_mut(offset..offset + 4) {
        Some(dst) => {
            dst.copy_from_slice(data);
            Access::Done
        }
        None => Access::Refused,
    }
}

/// The ARMv7E-M core: `stm32f407`'s Cortex-M4.
///
/// `org.gnu.gdb.arm.m-profile` is claimed, and it is a claim this map keeps:
/// gdb's ARM gdbarch looks for that feature *first*, and finding it is how gdb
/// learns the target is M-profile at all — it wants `r0`-`r12`, `sp`, `lr`,
/// `pc` and `xpsr`, in that order, and that is the first seventeen above.
/// Getting that right is worth more here than on any other core in the tree: an
/// M-profile gdb knows about `EXC_RETURN` addresses and the exception stack
/// frame, so a fault in an interrupt handler unwinds instead of ending at a
/// magic `0xfffffff9`.
///
/// `org.gnu.gdb.arm.m-system` carries the six the manual calls the system
/// registers. They are what the questions a Cortex-M debugger is actually for
/// are answered with — which stack a fault frame is on, whether interrupts are
/// masked and by what, whether the code that faulted was unprivileged — and
/// none of them is reachable through the core feature.
///
/// `<architecture>arm</architecture>` rather than `armv7e-m`: `arm` is the bfd
/// architecture name every gdb build with an ARM port answers to, and the
/// M-profile feature is what carries the profile.
#[cfg(feature = "cpu-arm-v7m")]
pub static V7M: Arch = Arch {
    class: &super::v7m::CLASS,
    // 2 re-read against the chunk that gained `DEMCR` and the DWT's live
    // registers. Those go in with the rest of the system block, well past the
    // register file and the retire counter below, so every offset here is
    // where it was.
    verified_version: 2,
    features: &V7M_FEATURES,
    architecture: Some("arm"),
    regs: &V7M_REGS,
    pc: 15,
    // `r[16]` + `sp_other` + `sp_is_psp` + `xpsr` + `primask` + `faultmask` +
    // `basepri` + `control`.
    retire: Some(RetireCounter {
        offset: 80,
        bytes: 8,
    }),
    computed: Some(&V7M_COMPUTED),
};

#[cfg(test)]
mod tests;
