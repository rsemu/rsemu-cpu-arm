//! The ARM family.
//!
//! This module is the family, not a core. It always compiles and links
//! nothing; each core underneath it is a separate Cargo feature, and a build
//! that wants an ARM926EJ-S does not pay for a Cortex-M4.
//!
//! # Why the split is by profile
//!
//! ARM is cut here **by profile rather than by architecture version**, because
//! that is where the machine actually changes shape:
//!
//! | | [`aprofile`] | `v7m` (and v6-M, v8-M) | `a64` |
//! |---|---|---|---|
//! | instruction sets | A32 and Thumb | Thumb only (Thumb-2 from v7-M) | A64 only |
//! | registers | seven modes, banked | one bank, two stack pointers | 31, plus `SP`/`XZR` encodings |
//! | status | `CPSR`/`SPSR` | `xPSR` | `PSTATE`, which is not a register |
//! | system regs | CP15, a coprocessor | a memory-mapped SCB | a flat `op0:op1:CRn:CRm:op2` space |
//! | exceptions | eight vectors at a fixed base | a relocatable NVIC table | sixteen slots at `VBAR_EL1` |
//!
//! Versions *within* a profile share all of that, so they share a core and
//! differ by a construction property. ARMv6 adds ten things to ARMv5TE — media
//! SIMD, `LDREX`/`STREX`, VMSAv6, TrustZone among them — while keeping all ten
//! of the rows above, so it belongs in [`aprofile`] rather than in a module of
//! its own that would be a near-copy. ARMv7E-M keeps none of them. The same
//! reasoning puts ARMv6-M (the Cortex-M0 family) and Armv8-M Mainline in
//! `v7m`: both keep every row of its column, and differ by a construction
//! property and a Cargo feature.
//!
//! # Why a version is not an ordering
//!
//! The obvious model, a `Version` enum compared with `>=`, is wrong: ARM
//! versions are a lattice of independently optional extensions, not a chain.
//! DSP is in ARMv5TE but not in plain ARMv5; Thumb-2 arrives in v6T2, *after*
//! v6 and v6K, which lack it; ARM1176JZF-S has TrustZone and VFPv2 where
//! ARM1136J-S, also ARMv6, has neither. So a core takes a profile, a version,
//! an independently selectable extension set and a memory model, and the
//! public surface is a named part — `Config::ARM926EJS`, not a hand-assembled
//! set of flags.
//!
//! Guests probe for features by executing an instruction and catching the
//! `UNDEF`, so an instruction the configured part does not have must trap
//! rather than execute. That is a property of the instance, which is why it
//! cannot live in a Cargo feature: features are additive and unified across a
//! whole compilation, and ROADMAP.md §2 promises machines that run an
//! ARM1176JZF-S beside a Cortex-A8 in one binary. Features decide what is
//! *compiled*; the configuration decides what an *instance* does.
//!
//! # And why AArch64 is a third module
//!
//! `ROADMAP.md` §6.1.1 anticipates exactly one more boundary — "a third
//! appears only if AArch64 lands, which shares even less" — and that is what
//! [`a64`] is. It is not "A-profile but wider": the register file, the
//! instruction encoding, the status word, the system-register space, the
//! exception model and the MMU all differ, and a `Version` spanning them would
//! make an ARM926EJ-S build link a 64-bit four-level page-table walker. The
//! lattice still applies *within* it — `FEAT_LSE`, `FEAT_CRC32` and `FEAT_FP`
//! are per-instance flags, and a named part selects them.
//!
//! ROADMAP.md §6.1 and §6.1.1 carry the long form.
//!
//! [`aprofile`]: https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/aprofile/index.html
//! [`a64`]: https://docs.rs/rsemu-cpu-arm/latest/rsemu_cpu_arm/a64/index.html

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

/// Package version of this crate, for recording the build alongside a snapshot.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(feature = "cpu-arm-a64")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64")))]
pub mod a64;

#[cfg(feature = "cpu-arm-aprofile")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-aprofile")))]
pub mod aprofile;

#[cfg(feature = "cpu-arm-v7m")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-v7m")))]
pub mod v7m;

#[cfg(any(
    feature = "cpu-arm-a64",
    feature = "cpu-arm-aprofile",
    feature = "cpu-arm-v7m"
))]
pub mod gdb;

#[cfg(all(feature = "cpu-arm-a64", feature = "cpu-arm-a64-lift", feature = "jit"))]
pub mod trace;

// The profile-independent T32 rules: both cores that execute Thumb-2 use
// them, and a build with neither does not compile them.
#[cfg(any(feature = "cpu-arm-aprofile", feature = "cpu-arm-v7m"))]
pub mod t32;

#[cfg(any(feature = "cpu-arm-aprofile-vfp", feature = "cpu-arm-v7m-fp"))]
mod fma32;

#[cfg(any(feature = "cpu-arm-a64", feature = "cpu-arm-aprofile-neon"))]
pub mod simd_int;

// The arithmetic of the CRC32 and cryptographic instructions, which A64 and
// the Armv8 AArch32 parts define identically.
#[cfg(any(feature = "cpu-arm-a64", feature = "cpu-arm-aprofile"))]
mod crypto;

#[cfg(any(feature = "cpu-arm-v7m-lift", feature = "cpu-arm-aprofile-lift"))]
mod lift32;

// What the two 32-bit interpreters keep beside an attached access watch
// (`core::exec::observe`).
#[cfg(any(feature = "cpu-arm-aprofile", feature = "cpu-arm-v7m"))]
mod observe32;

#[cfg(any(feature = "cpu-arm-a64", feature = "cpu-arm-aprofile"))]
mod generic_timer;

#[cfg(any(feature = "cpu-arm-a64", feature = "cpu-arm-aprofile"))]
#[cfg_attr(
    docsrs,
    doc(cfg(any(feature = "cpu-arm-a64", feature = "cpu-arm-aprofile")))
)]
pub mod counter;

/// A native run can bypass the ordinary RAM guards while this CPU
/// is alone. Registration changes must be synchronized with runs.
/// The space keeps guarding ordinary writes even after a peer exits.
#[cfg(any(
    feature = "cpu-arm-aprofile-lift",
    all(feature = "cpu-arm-a64-lift", feature = "jit")
))]
#[inline]
fn solo_cpu(
    space: &rsemu_core::space::AddressSpace,
    slot: Option<&rsemu_core::space::MonitorSlot>,
) -> bool {
    slot.is_some_and(|slot| !space.monitor().is_shared() || slot.is_sole_registration())
}

/// Register every Arm core this build has with a
/// [`Catalog`](rsemu_core::machine::Catalog), under the family key `cpu-arm`: its
/// classes, bindings, schemas and snapshot migrations (`docs/split/design.md`
/// §2.1). A second call is a no-op.
///
/// # Errors
///
/// If another family already claimed one of the classes or migration steps.
// Every core is optional, and a build with none still compiles this module.
#[allow(unused_variables)]
pub fn register(c: &mut rsemu_core::machine::Catalog) -> rsemu_core::Result<()> {
    c.versioned_family("cpu-arm", crate::VERSION, |c| {
        #[cfg(feature = "cpu-arm-a64")]
        {
            c.add_classes(a64::register, a64::bind, [a64::schema()])?;
            c.add_gdb_arch(&gdb::A64);
            #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
            c.add_trace_hook(trace::HOOK);
        }
        #[cfg(feature = "cpu-arm-aprofile")]
        {
            c.add_gdb_arch(&gdb::ARM);
            c.add_classes(aprofile::register, aprofile::bind, [aprofile::schema()])?;
            c.add_classes(
                aprofile::exclusive::register,
                aprofile::exclusive::bind,
                [aprofile::exclusive::schema()],
            )?;
            aprofile::migrations(c.migrations_mut())?;
        }
        #[cfg(feature = "cpu-arm-v7m")]
        {
            c.add_classes(v7m::register, v7m::bind, [v7m::schema()])?;
            c.add_gdb_arch(&gdb::V7M);
        }
        Ok(())
    })
}
