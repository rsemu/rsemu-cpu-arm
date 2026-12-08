//! CP15: the ARMv5 system control coprocessor, and the VMSAv5 table walk.
//!
//! An ARM926EJ-S is a core *plus* this. It owns the MMU — the translation table
//! base, the domain model, the fault registers — the exception vector base, the
//! alignment check, and the identification registers a guest probes to find out
//! what it is running on. Everything a `.machine` file needs to boot code that
//! turns virtual memory on is here.
//!
//! # How a machine file asks for one
//!
//! `cp15 = "arm926ejs"` on the `cpu.arm` object, and nothing else. It is a
//! **construction property of the core**, in the same way the 6502's `variant`
//! is: the property is read by [`Arm::from_props`](super::Arm::from_props),
//! which builds a [`Cp15`] and installs it as both the core's coprocessor 15
//! and its [`Mmu`]. No new plumbing exists for it, and none was needed —
//! `Device::export` did not have to grow a fourth shape, because CP15 is not
//! one device reaching another. It is part of the CPU, and the ARM ARM says so
//! by putting it in the architecture rather than in a SoC's manual.
//!
//! What stays behind the [`Coprocessor`] and [`Mmu`] traits is what genuinely
//! *is* the SoC's: a vendor coprocessor 14, a debug unit, an MMU that is not
//! VMSAv5. The seam did not move; it was simply not the thing standing between
//! a machine file and a page table.
//!
//! # What is modelled and what is not
//!
//! | Register | State |
//! | --- | --- |
//! | c0 identification | main ID, cache type, TCM status |
//! | c1 control | `M`, `A`, `S`, `R` and `V` are live; `B` is seeded from the core's configured byte order and then stored, because which way round a region is read is settled when it is mapped; `C`, `W`, `I`, `Z` and `RR` are stored and inert |
//! | c2 translation table base | live |
//! | c3 domain access control | live, all sixteen domains |
//! | c5 fault status | data and instruction, latched on every abort |
//! | c6 fault address | live |
//! | c7 cache operations | accepted; the caches are not modelled, so they are no-ops that cannot be observed as wrong |
//! | c8 TLB operations | live — they are what invalidates the core's TLB |
//! | c9 lockdown, TCM regions | stored, inert |
//! | c13 FCSE PID | live |
//!
//! **No cache model, no write buffer, no TCMs.** Those are the parts of an
//! ARM926EJ-S that are invisible to a correct program and expensive to model,
//! and `exec`'s timing model already says it evaluates against zero-wait-state
//! memory. A `c7` clean-and-invalidate on a machine with no cache is a no-op
//! that no guest can catch us at; a *lie* would be reporting cache lines dirty.
//! `MRC c7, c10, 3` — "test and clean" — therefore reports the cache already
//! clean, so the standard clean loop terminates on its first pass.
//!
//! # Sources
//!
//! *ARM Architecture Reference Manual* (ARM DDI 0100), part B: B2 "The System
//! Control Coprocessor" for the register map and the c1 bit assignments, B3 for
//! the FCSE, B4.3 for the first- and second-level descriptor formats and the
//! walk, B4.4 for the domain model, B4.5 for the access-permission encodings
//! against the `S` and `R` bits, and B4.6 for the fault-status values and the
//! order the checks happen in. The identification values and the `c7 c10 3`
//! behaviour are from the *ARM926EJ-S Technical Reference Manual* (ARM DDI
//! 0198), chapter 2. No emulator source of any licence was consulted
//! (`ROADMAP.md` §1).

use alloc::fmt;

use crate::core::error::Result;
use crate::core::state::{ChunkReader, ChunkWriter, Sink, Source};
use crate::core::sync::{AtomicU32, AtomicU64, Ordering};
use crate::core::value::Endian;

use super::Config;
use super::cp::{
    AccessKind, Coprocessor, CpEffect, CpFault, CpOp, CpResult, Fault, Mmu, Pa, PhysMem, Regime, Va,
};

/// CP15 c1, the control register (ARM ARM B2.1).
///
/// Only the bits an ARMv5 defines are named. A bit this core does not act on
/// is still stored and read back, because a guest that writes the whole
/// register and reads it again is entitled to see what it wrote.
pub mod control {
    /// `M`, bit 0: enable the MMU.
    pub const M: u32 = 1 << 0;
    /// `A`, bit 1: fault on an unaligned access instead of rotating.
    pub const A: u32 = 1 << 1;
    /// `C`, bit 2: enable the data cache. Stored; no cache is modelled.
    pub const C: u32 = 1 << 2;
    /// `W`, bit 3: enable the write buffer. Stored; not modelled.
    pub const W: u32 = 1 << 3;
    /// `B`, bit 7: big-endian memory system.
    ///
    /// Seeded from [`Config::endian`](super::super::Config) and readable, but
    /// **inert**: the core's byte order is a construction property, and a guest
    /// that flips this bit does not change how the next load is assembled. A
    /// bootloader sets it once before it does anything, which is why that has
    /// never mattered; a guest that switched endianness mid-run would need it
    /// to be live.
    pub const B: u32 = 1 << 7;
    /// `S`, bit 8: the system protection bit, read by the `AP == 0b00` rules.
    pub const S: u32 = 1 << 8;
    /// `R`, bit 9: the ROM protection bit, likewise.
    pub const R: u32 = 1 << 9;
    /// `I`, bit 12: enable the instruction cache. Stored; not modelled.
    pub const I: u32 = 1 << 12;
    /// `V`, bit 13: exception vectors at `0xffff0000`.
    pub const V: u32 = 1 << 13;

    /// Bits 4, 5 and 6, which an ARMv5 requires to read as one.
    ///
    /// They were `P`, `D` and `L` on an ARMv3 and are "should be one" from
    /// ARMv4 onwards, which is why a boot sequence that does a read-modify-write
    /// of this register leaves them set without meaning to.
    pub const READ_AS_ONE: u32 = 0b111 << 4;

    /// Which bits a write can change. Everything above bit 15 is reserved on an
    /// ARM926EJ-S and reads as zero.
    pub const WRITABLE: u32 = 0xffff;
}

/// One of the four access-permission outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Allow {
    /// No access at all.
    None,
    /// Reads and instruction fetches.
    Read,
    /// Everything.
    Write,
}

impl Allow {
    /// Whether this permits `kind`.
    ///
    /// An ARMv5 has no execute-never bit, so a fetch needs exactly what a read
    /// needs (ARM ARM B4.5 — the table's columns are "read" and "write").
    const fn permits(self, kind: AccessKind) -> bool {
        match kind {
            AccessKind::Write => matches!(self, Allow::Write),
            _ => matches!(self, Allow::Read | Allow::Write),
        }
    }
}

/// Whether a walk enforces the permission checks or only resolves the mapping.
///
/// Two genuinely different questions, and a debugger asks the second one — see
/// [`Mmu::translate_debug`]. Threading this through rather than writing a
/// second walk keeps one description of VMSAv5 in the file, for the same reason
/// the disassembler shares the interpreter's tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Checks {
    /// A guest access: its kind, and whether it came from a privileged mode.
    Guest(AccessKind, bool),
    /// A debugger's: resolve the mapping and check nothing.
    None,
}

/// Which level of the table a fault happened at, so it can name itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    /// A section: the first-level descriptor was the leaf.
    Section,
    /// A page: the walk reached a second-level descriptor.
    Page,
}

impl Level {
    const fn domain_fault(self) -> Fault {
        match self {
            Level::Section => Fault::DOMAIN_SECTION,
            Level::Page => Fault::DOMAIN_PAGE,
        }
    }

    const fn permission_fault(self) -> Fault {
        match self {
            Level::Section => Fault::PERMISSION_SECTION,
            Level::Page => Fault::PERMISSION_PAGE,
        }
    }
}

/// The ARMv5 system control coprocessor.
///
/// Every register is an atomic rather than a field behind a lock. The core
/// samples [`Mmu::regime`] once per instruction and the walk reads two or three
/// of these per miss, so the hot path must not take a lock — and there is no
/// invariant *between* two CP15 registers that a lock would be protecting:
/// each is independently writable by one `MCR`, which is exactly what an
/// atomic gives.
#[derive(Debug)]
pub struct Cp15 {
    main_id: u32,
    cache_type: u32,
    tcm_status: u32,
    /// What [`reset`](Cp15::reset) puts back in c1 — the straps, not zero.
    reset_control: u32,
    control: AtomicU32,
    /// c2: the translation table base.
    ttbr: AtomicU32,
    /// c3: two bits of access per domain, sixteen domains.
    domains: AtomicU32,
    /// c5 opcode 0: the data fault status register.
    dfsr: AtomicU32,
    /// c5 opcode 1: the instruction fault status register.
    ifsr: AtomicU32,
    /// c6: the fault address register.
    far: AtomicU32,
    /// c9: cache lockdown (data, instruction) and TCM region (data,
    /// instruction). Stored so a guest reads back what it wrote; inert.
    c9: [AtomicU32; 4],
    /// c13: the FCSE process identifier, in bits 31..25.
    fcse_pid: AtomicU32,
    /// Bumped by anything that could invalidate a cached translation.
    generation: AtomicU32,
    /// [`Mmu::regime_stamp`]: moved after anything [`Mmu::regime`] reports
    /// has changed. On this part that is exactly when `generation` is bumped
    /// — c1 and the FCSE PID are the only other inputs, and a write to
    /// either invalidates — so [`invalidate`](Cp15::invalidate) moves both.
    stamp: AtomicU64,
}

impl Cp15 {
    /// The main ID register an ARM926EJ-S reports.
    ///
    /// Implementor `A` (ARM), variant 1, architecture `0b0110` (ARMv5TEJ), part
    /// number `0x926`, revision 5 (ARM926EJ-S TRM 2.3.1).
    pub const ARM926EJS_ID: u32 = 0x4106_9265;

    /// The cache type register for the 16 KiB / 16 KiB ARM926EJ-S.
    ///
    /// Decoded against the ARM ARM B2.4 format: `ctype = 0b1110`, separate
    /// instruction and data caches, and each of them 16 KiB, 4-way associative
    /// with an eight-word (32-byte) line. **No cache is modelled**; this is what
    /// a guest that asks is told, and it is told the truth about the part rather
    /// than about us, because software uses these fields to compute the *stride*
    /// of a maintenance loop and a wrong stride is a wrong loop even when every
    /// operation in it is a no-op.
    pub const ARM926EJS_CACHE_TYPE: u32 = 0x1d15_2152;

    /// A CP15 for an ARM926EJ-S, with `cfg`'s straps as its reset state.
    ///
    /// `high-vectors` becomes c1's `V` bit and `alignment-faults` its `A` bit —
    /// which is what `VINITHI` and the alignment strap do on real silicon: they
    /// set the *reset value*, and software owns the bit afterwards.
    #[must_use]
    pub fn arm926ejs(cfg: &Config) -> Cp15 {
        let mut control = control::READ_AS_ONE;
        if cfg.high_vectors {
            control |= control::V;
        }
        if cfg.alignment_faults {
            control |= control::A;
        }
        if cfg.endian == Endian::Big {
            control |= control::B;
        }
        Cp15 {
            main_id: Cp15::ARM926EJS_ID,
            cache_type: Cp15::ARM926EJS_CACHE_TYPE,
            // No tightly-coupled memory: an ARM926EJ-S built without TCMs
            // reports zero sizes here (ARM926EJ-S TRM 2.3.3).
            tcm_status: 0,
            reset_control: control,
            control: AtomicU32::new(control),
            ttbr: AtomicU32::new(0),
            domains: AtomicU32::new(0),
            dfsr: AtomicU32::new(0),
            ifsr: AtomicU32::new(0),
            far: AtomicU32::new(0),
            c9: [
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            fcse_pid: AtomicU32::new(0),
            generation: AtomicU32::new(0),
            stamp: AtomicU64::new(0),
        }
    }

    /// Return every register to its reset value.
    pub fn reset(&self) {
        self.control.store(self.reset_control, Ordering::Release);
        self.ttbr.store(0, Ordering::Release);
        self.domains.store(0, Ordering::Release);
        self.dfsr.store(0, Ordering::Release);
        self.ifsr.store(0, Ordering::Release);
        self.far.store(0, Ordering::Release);
        for reg in &self.c9 {
            reg.store(0, Ordering::Release);
        }
        self.fcse_pid.store(0, Ordering::Release);
        self.invalidate();
    }

    /// c1, the control register.
    #[must_use]
    pub fn control(&self) -> u32 {
        self.control.load(Ordering::Acquire)
    }

    /// c2, the translation table base.
    #[must_use]
    pub fn ttbr(&self) -> u32 {
        self.ttbr.load(Ordering::Acquire)
    }

    /// c3, the domain access control register.
    #[must_use]
    pub fn domains(&self) -> u32 {
        self.domains.load(Ordering::Acquire)
    }

    /// c5 opcode 0 and opcode 1: the data and instruction fault statuses.
    #[must_use]
    pub fn fault_status(&self) -> (u32, u32) {
        (
            self.dfsr.load(Ordering::Acquire),
            self.ifsr.load(Ordering::Acquire),
        )
    }

    /// c6, the fault address register.
    #[must_use]
    pub fn fault_address(&self) -> u32 {
        self.far.load(Ordering::Acquire)
    }

    /// c13, the FCSE process identifier.
    #[must_use]
    pub fn fcse_pid(&self) -> u32 {
        self.fcse_pid.load(Ordering::Acquire)
    }

    /// Whether the MMU is enabled — c1's `M` bit.
    #[must_use]
    pub fn mmu_enabled(&self) -> bool {
        self.control() & control::M != 0
    }

    /// Tell the core's TLB that everything it cached may be wrong.
    ///
    /// Every caller has already stored whatever it changed, and the stamp
    /// moves last of all, which is the order [`Mmu::regime_stamp`] asks for.
    fn invalidate(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.stamp.fetch_add(1, Ordering::AcqRel);
    }

    /// The modified virtual address `va` becomes, under the FCSE.
    ///
    /// The Fast Context Switch Extension relocates the bottom 32 MiB of the
    /// virtual address space to `PID:0` so that two processes linked at the same
    /// address do not need a TLB flush between them (ARM ARM B3.1). The
    /// register holds the PID in bits 31..25, already shifted, so this is an
    /// `or` rather than a multiply; addresses at or above 32 MiB are untouched.
    ///
    /// It applies whether or not the MMU is enabled, because B2.1's pipeline is
    /// VA → (FCSE) → MVA → (MMU) → PA and disabling the MMU only makes the
    /// second arrow an identity. With the reset PID of zero it is an identity
    /// too, which is every guest that has never heard of the FCSE.
    #[inline]
    fn mva(&self, va: Va) -> u32 {
        let pid = self.fcse_pid.load(Ordering::Acquire) & 0xfe00_0000;
        if pid != 0 && va.0 < 0x0200_0000 {
            va.0 | pid
        } else {
            va.0
        }
    }

    /// Whether domain `domain` permits this access without a permission check,
    /// needs one, or refuses outright (ARM ARM B4.4).
    fn domain_check(
        &self,
        domain: u8,
        ap: u32,
        checks: Checks,
        level: Level,
    ) -> ::core::result::Result<(), Fault> {
        let Checks::Guest(kind, privileged) = checks else {
            // A debugger is not the guest, so neither the domain model nor the
            // access permissions apply to it. It asked where the page is.
            return Ok(());
        };
        let access = (self.domains() >> (2 * u32::from(domain))) & 0b11;
        match access {
            // Manager: no permission check at all.
            0b11 => Ok(()),
            // Client: the descriptor's access permissions decide.
            0b01 => {
                if self.permits(ap, kind, privileged) {
                    Ok(())
                } else {
                    Err(level.permission_fault().in_domain(domain))
                }
            }
            // 0b00 is "no access". 0b10 is reserved and UNPREDICTABLE; treating
            // it as no access is the safe reading, and it is the one that makes
            // a guest notice it wrote a reserved value.
            _ => Err(level.domain_fault().in_domain(domain)),
        }
    }

    /// Whether a two-bit `AP` field permits this access (ARM ARM B4.5).
    fn permits(&self, ap: u32, kind: AccessKind, privileged: bool) -> bool {
        let control = self.control();
        let (privileged_allow, user_allow) = match ap & 0b11 {
            // `AP == 0b00` defers to the `S` and `R` bits in c1, which is the
            // whole reason those bits exist: they change the meaning of every
            // descriptor in the tables at once, which is how an OS makes its
            // entire address space read-only for a moment.
            0b00 => match (control & control::S != 0, control & control::R != 0) {
                (false, false) => (Allow::None, Allow::None),
                (true, false) => (Allow::Read, Allow::None),
                (false, true) => (Allow::Read, Allow::Read),
                // S and R both set is UNPREDICTABLE. Refusing is the reading
                // that cannot silently let a guest through a check it meant to
                // fail.
                (true, true) => (Allow::None, Allow::None),
            },
            0b01 => (Allow::Write, Allow::None),
            0b10 => (Allow::Write, Allow::Read),
            _ => (Allow::Write, Allow::Write),
        };
        let allow = if privileged {
            privileged_allow
        } else {
            user_allow
        };
        allow.permits(kind)
    }

    /// Decode a second-level descriptor and finish the translation.
    fn second_level(
        &self,
        descriptor: u32,
        mva: u32,
        domain: u8,
        checks: Checks,
    ) -> ::core::result::Result<Pa, Fault> {
        // The four `AP` fields sit at bits 11..4, two bits each. Which one
        // applies depends on the page size, because they divide the page into
        // four equal subpages (ARM ARM B4.3.2).
        let subpage = |index: u32| (descriptor >> (4 + 2 * index)) & 0b11;
        let (ap, base, offset_mask) = match descriptor & 0b11 {
            // Nothing is mapped in this page. The domain travels with it: the
            // first-level descriptor was valid, so unlike a section
            // translation fault this one has a domain to name (ARM ARM B4.6 —
            // the `FSR` domain field is UNPREDICTABLE only for an alignment
            // fault and for the faults that happen at the first level).
            0b00 => return Err(Fault::TRANSLATION_PAGE.in_domain(domain)),
            // A large page: 64 KiB, four 16 KiB subpages.
            0b01 => (
                subpage((mva >> 14) & 0b11),
                descriptor & 0xffff_0000,
                0x0000_ffff,
            ),
            // A small page: 4 KiB, four 1 KiB subpages.
            0b10 => (
                subpage((mva >> 10) & 0b11),
                descriptor & 0xffff_f000,
                0x0000_0fff,
            ),
            // A tiny page: 1 KiB, and the only one with a single `AP` field —
            // there is nothing left to subdivide. The architecture defines it
            // only inside a *fine* second-level table; one found in a coarse
            // table is UNPREDICTABLE and is decoded here rather than refused,
            // because refusing would invent a fault the manual does not name.
            _ => (subpage(0), descriptor & 0xffff_fc00, 0x0000_03ff),
        };
        self.domain_check(domain, ap, checks, Level::Page)?;
        Ok(Pa(base | (mva & offset_mask)))
    }
}

impl Coprocessor for Cp15 {
    fn mrc(&self, op: CpOp) -> CpResult<u32> {
        if op.cp != 15 || op.opc1 != 0 {
            return Err(CpFault::Undefined);
        }
        Ok(match (op.crn, op.crm, op.opc2) {
            (0, 0, 1) => self.cache_type,
            (0, 0, 2) => self.tcm_status,
            // Every other opcode in c0 c0 reads the main ID; the architecture
            // says an unimplemented identification register returns it rather
            // than zero, so that software probing for one does not conclude the
            // part has no ID at all (ARM ARM B2.3).
            (0, 0, _) => self.main_id,
            (1, 0, 0) => self.control(),
            (2, 0, 0) => self.ttbr(),
            (3, 0, 0) => self.domains(),
            (5, 0, 0) => self.dfsr.load(Ordering::Acquire),
            (5, 0, 1) => self.ifsr.load(Ordering::Acquire),
            (6, 0, 0) => self.far.load(Ordering::Acquire),
            // "Test and clean the data cache", and its clean-and-invalidate
            // sibling. Both report their result in the `Z` flag, and the
            // idiomatic loop is `1: mrc p15,0,r15,c7,c10,3; bne 1b`. With no
            // cache there is never anything left dirty, so `Z` is set on the
            // first pass and the loop exits (ARM926EJ-S TRM 2.3.9).
            (7, 10 | 14, 3) => 0x4000_0000,
            (9, 0, 0) => self.c9[0].load(Ordering::Acquire),
            (9, 0, 1) => self.c9[1].load(Ordering::Acquire),
            (9, 1, 0) => self.c9[2].load(Ordering::Acquire),
            (9, 1, 1) => self.c9[3].load(Ordering::Acquire),
            (13, 0, 0) => self.fcse_pid(),
            // Everything else reads as zero. The architecture calls this
            // UNPREDICTABLE and real parts answer with whatever the bus last
            // carried; zero is the deterministic choice, and an Undefined
            // Instruction exception in the middle of a boot sequence probing
            // for a feature would be worse than a quiet zero.
            _ => 0,
        })
    }

    fn mcr(&self, op: CpOp, value: u32) -> CpResult<CpEffect> {
        if op.cp != 15 || op.opc1 != 0 {
            return Err(CpFault::Undefined);
        }
        match (op.crn, op.crm, op.opc2) {
            (1, 0, 0) => {
                self.control.store(
                    (value & control::WRITABLE) | control::READ_AS_ONE,
                    Ordering::Release,
                );
                // `M`, `S`, `R` and `A` all change what a cached translation
                // would have decided, and the `V` bit moves the vectors.
                self.invalidate();
            }
            (2, 0, 0) => {
                // Bits 13..0 of the base are "should be zero" — the table is
                // 16 KiB aligned — and masking them here means a guest that
                // leaves rubbish in them still gets the table it meant.
                self.ttbr.store(value & 0xffff_c000, Ordering::Release);
                self.invalidate();
            }
            (3, 0, 0) => {
                self.domains.store(value, Ordering::Release);
                self.invalidate();
            }
            (5, 0, 0) => self.dfsr.store(value & 0xff, Ordering::Release),
            (5, 0, 1) => self.ifsr.store(value & 0xff, Ordering::Release),
            (6, 0, 0) => self.far.store(value, Ordering::Release),
            // c7 c0 4 is "wait for interrupt" on every ARM9 part that has one.
            (7, 0, 4) => return Ok(CpEffect::HALT),
            // Every other c7 operation is cache or write-buffer maintenance.
            // Accepted and ignored: see the module documentation on why a
            // no-op is honest here and a lie would not be.
            (7, _, _) => {}
            // c8 is the TLB. Invalidate-all, invalidate-by-entry, and the
            // instruction- and data-only forms all land here; the core has one
            // unified TLB, so all of them empty all of it. Over-invalidating is
            // architecturally free — a TLB is allowed to lose an entry at any
            // time — where under-invalidating is a stale mapping.
            (8, _, _) => self.invalidate(),
            (9, 0, 0) => self.c9[0].store(value, Ordering::Release),
            (9, 0, 1) => self.c9[1].store(value, Ordering::Release),
            (9, 1, 0) => self.c9[2].store(value, Ordering::Release),
            (9, 1, 1) => self.c9[3].store(value, Ordering::Release),
            (13, 0, 0) => {
                self.fcse_pid.store(value & 0xfe00_0000, Ordering::Release);
                self.invalidate();
            }
            _ => {}
        }
        Ok(CpEffect::NONE)
    }
}

impl Mmu for Cp15 {
    fn regime(&self) -> Regime {
        let control = self.control();
        Regime {
            generation: self.generation.load(Ordering::Acquire),
            // The FCSE relocates addresses with the MMU off as well, so it
            // counts as translating even though no table is walked.
            translating: control & control::M != 0 || self.fcse_pid() != 0,
            high_vectors: control & control::V != 0,
            alignment_faults: control & control::A != 0,
            ..Regime::FLAT
        }
    }

    fn translating(&self) -> bool {
        self.control() & control::M != 0 || self.fcse_pid() != 0
    }

    fn regime_stamp(&self) -> Option<&AtomicU64> {
        Some(&self.stamp)
    }

    fn translate(
        &self,
        mem: &dyn PhysMem,
        va: Va,
        kind: AccessKind,
        privileged: bool,
    ) -> ::core::result::Result<Pa, Fault> {
        self.walk(mem, va, Checks::Guest(kind, privileged))
    }

    /// The same tables, read with the permission checks switched off.
    ///
    /// Nothing else changes, and nothing else *can*: [`PhysMem`] is read-only,
    /// so the walk has no way to write a descriptor back even if VMSAv5 had an
    /// accessed bit to write — and it has none. The one side effect an ARM
    /// translation has is latching `FSR` and `FAR`, and that happens in
    /// [`report_abort`](Mmu::report_abort), which the debug path never reaches.
    fn translate_debug(&self, mem: &dyn PhysMem, va: Va) -> ::core::result::Result<Pa, Fault> {
        self.walk(mem, va, Checks::None)
    }

    fn report_abort(&self, va: Va, fault: Fault, kind: AccessKind) {
        if kind.is_fetch() {
            // An ARM926EJ-S has an instruction fault *status* register
            // (c5 with opcode_2 = 1, ARM926EJ-S TRM 2.3.5) and no instruction
            // fault *address* register: a prefetch abort handler recovers the
            // address from `R14_abt`, which is why one was never needed.
            self.ifsr.store(fault.to_fsr(), Ordering::Release);
        } else {
            self.dfsr.store(fault.to_fsr(), Ordering::Release);
            // The FAR holds the *modified* virtual address, which is what the
            // MMU saw.
            self.far.store(self.mva(va), Ordering::Release);
        }
    }
}

impl Cp15 {
    /// The VMSAv5 walk: at most two descriptor reads, in the order the manual
    /// checks them (ARM ARM B4.3).
    ///
    /// The order is the whole content of the fault-status register. A guest's
    /// abort handler reads `FSR` and decides between "grow the stack", "copy on
    /// write" and "kill the process" from that value alone, so a translation
    /// fault reported where the manual calls for a domain fault sends a kernel
    /// down the wrong branch — which is why the checks below are written out one
    /// at a time rather than folded together.
    fn walk(&self, mem: &dyn PhysMem, va: Va, checks: Checks) -> ::core::result::Result<Pa, Fault> {
        let mva = self.mva(va);
        if self.control() & control::M == 0 {
            // The FCSE brought us here; there is no table to walk.
            return Ok(Pa(mva));
        }

        // The first-level table is 4096 entries indexed by the top twelve bits
        // of the address, so it is 16 KiB and `TTBR` is 16 KiB aligned.
        let first = self.ttbr() | ((mva >> 20) << 2);
        let descriptor = mem.read_u32(Pa(first)).ok_or(Fault::EXTERNAL_L1)?;
        let domain = ((descriptor >> 5) & 0xf) as u8;

        match descriptor & 0b11 {
            // Nothing is mapped in this megabyte.
            0b00 => Err(Fault::TRANSLATION_SECTION),
            // A coarse second-level table: 256 entries of 4 KiB each, so it is
            // 1 KiB and 1 KiB aligned, indexed by bits 19..12.
            0b01 => {
                let second = (descriptor & 0xffff_fc00) | (((mva >> 12) & 0xff) << 2);
                let entry = mem
                    .read_u32(Pa(second))
                    .ok_or_else(|| Fault::EXTERNAL_L2.in_domain(domain))?;
                self.second_level(entry, mva, domain, checks)
            }
            // A section: one megabyte, no second level.
            0b10 => {
                let ap = (descriptor >> 10) & 0b11;
                self.domain_check(domain, ap, checks, Level::Section)?;
                Ok(Pa((descriptor & 0xfff0_0000) | (mva & 0x000f_ffff)))
            }
            // A fine second-level table: 1024 entries of 1 KiB each, so it is
            // 4 KiB and 4 KiB aligned, indexed by bits 19..10.
            _ => {
                let second = (descriptor & 0xffff_f000) | (((mva >> 10) & 0x3ff) << 2);
                let entry = mem
                    .read_u32(Pa(second))
                    .ok_or_else(|| Fault::EXTERNAL_L2.in_domain(domain))?;
                self.second_level(entry, mva, domain, checks)
            }
        }
    }
}

impl Cp15 {
    /// Write the architectural registers into a snapshot.
    ///
    /// The generation counter is **not** written: it exists only to invalidate
    /// the core's TLB, which is derived state that a restore throws away
    /// anyway, and a counter in the chunk would make two identical machines
    /// hash differently for having taken different numbers of TLB flushes to
    /// get there.
    ///
    /// # Errors
    ///
    /// If the sink refuses a write.
    pub fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        w.write_u32(self.control())?;
        w.write_u32(self.ttbr())?;
        w.write_u32(self.domains())?;
        w.write_u32(self.dfsr.load(Ordering::Acquire))?;
        w.write_u32(self.ifsr.load(Ordering::Acquire))?;
        w.write_u32(self.far.load(Ordering::Acquire))?;
        for reg in &self.c9 {
            w.write_u32(reg.load(Ordering::Acquire))?;
        }
        w.write_u32(self.fcse_pid())?;
        Ok(())
    }

    /// Restore what [`save`](Cp15::save) wrote.
    ///
    /// # Errors
    ///
    /// If the chunk is short.
    pub fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.control
            .store(r.read_u32()? | control::READ_AS_ONE, Ordering::Release);
        self.ttbr.store(r.read_u32()?, Ordering::Release);
        self.domains.store(r.read_u32()?, Ordering::Release);
        self.dfsr.store(r.read_u32()?, Ordering::Release);
        self.ifsr.store(r.read_u32()?, Ordering::Release);
        self.far.store(r.read_u32()?, Ordering::Release);
        for reg in &self.c9 {
            reg.store(r.read_u32()?, Ordering::Release);
        }
        self.fcse_pid.store(r.read_u32()?, Ordering::Release);
        self.invalidate();
        Ok(())
    }
}

impl fmt::Display for Cp15 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (dfsr, ifsr) = self.fault_status();
        write!(
            f,
            "cp15 c1={:#010x} c2={:#010x} c3={:#010x} dfsr={dfsr:#04x} ifsr={ifsr:#04x} \
             far={:#010x}",
            self.control(),
            self.ttbr(),
            self.domains(),
            self.fault_address(),
        )
    }
}

#[cfg(test)]
mod tests;
