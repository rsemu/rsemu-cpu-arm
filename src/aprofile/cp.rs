//! The coprocessor seam, and the memory-translation seam CP15 lives behind.
//!
//! An ARM926EJ-S is a core *plus* a CP15 that owns the MMU, the caches, the
//! tightly-coupled memories and a pile of SoC-specific control bits. None of
//! that belongs in a generic core: which translation table walk, which cache
//! policy and which TCM layout a part has is exactly the thing that differs
//! between the SoC that consumes this crate and the next one. `ROADMAP.md`
//! §15's first invariant — the core must not know what devices exist — points
//! the same way.
//!
//! So the core ships two traits and a default implementation of each:
//!
//! | Trait | What it is | Default |
//! | --- | --- | --- |
//! | [`Coprocessor`] | `MCR`/`MRC`/`CDP`/`LDC`/`STC`/`MCRR`/`MRRC` for one coprocessor number | none attached; every coprocessor instruction is Undefined |
//! | [`Mmu`] | virtual to physical, plus the control bits the core reads | [`FlatMmu`], an identity map that never faults |
//!
//! A downstream SoC crate implements both on one type — that is what a real
//! CP15 is — and attaches it with
//! [`Arm::attach_coprocessor`](super::Arm::attach_coprocessor) and
//! [`Arm::attach_mmu`](super::Arm::attach_mmu).
//!
//! **The architecture's own CP15 now ships in the core**:
//! [`Cp15`](super::cp15::Cp15) is a VMSAv5 system control coprocessor and
//! [`Cp15v7`](super::cp15v7::Cp15v7) a Cortex-A9's VMSAv7 one, each selected by
//! a construction property ([`Config::system`](super::Config)), so a `.machine`
//! file asks for one by name. The traits here remain the seam for
//! the parts that are genuinely the SoC's — a coprocessor 14 debug unit, a
//! vendor MMU — and [`Cp15Stub`] remains for bring-up where even a real CP15
//! is more than is wanted.
//!
//! # Why the core keeps the TLB and the MMU does not
//!
//! [`Tlb`] lives here, beside the trait, and the *core* owns an instance of
//! it. An [`Mmu`] implementation is `&self` and `Sync`, so a cache inside one
//! needs a lock or an atomic on the hot path — a cost paid on every access, to
//! avoid a walk that happens on one access in a thousand. The core has
//! `&mut` to its own execution state and can index a plain array, so that is
//! where the cache goes. What the MMU owes the core instead is
//! [`Regime::generation`]: a number that changes whenever a cached translation
//! could have gone stale. `ROADMAP.md` §4.1 puts the page table and the
//! software TLB *above* `core::space` for the same reason, and this is that
//! position occupied.
//!
//! # Why a fault is data rather than an error type
//!
//! [`Fault`] carries an ARM fault-status encoding (ARM ARM B4.6) because the
//! CP15 that raised it is also the thing that has to publish it in `FSR` and
//! `FAR`, and the core is only the courier. [`Mmu::report_abort`] is that
//! hand-off; the core calls it on every abort it takes, including the ones the
//! address space raised rather than the MMU.
//!
//! # Sources
//!
//! ARM ARM (DDI 0100) A2.9 "Coprocessors", A4.1.19/30/32 for `CDP`, `MRC` and
//! `MCR`, B2 "The System Control Coprocessor" for the CP15 register layout the
//! stub implements, and B4.6 for the fault-status encodings.

use alloc::fmt;

use rsemu_core::sync::{AtomicU32, AtomicU64, Ordering};

/// Which register a coprocessor instruction names.
///
/// The same five fields describe `MCR`, `MRC` and `CDP`, which is why one type
/// serves all three (ARM ARM A4.1.32's `<opcode_1>`, `<CRn>`, `<CRm>`,
/// `<opcode_2>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpOp {
    /// The coprocessor number, `0..=15`.
    pub cp: u8,
    /// The first opcode field: three bits for `MCR`/`MRC`, four for `CDP`.
    pub opc1: u8,
    /// The destination coprocessor register, for `CDP` only.
    pub crd: u8,
    /// The first coprocessor register operand.
    pub crn: u8,
    /// The second coprocessor register operand.
    pub crm: u8,
    /// The second opcode field.
    pub opc2: u8,
    /// Whether the instruction was executed at PL1 — any mode but User.
    ///
    /// The seam carries it because the *coprocessor* is what decides: an
    /// ARMv7 CP15 makes almost every register PL1-only and lets User mode at
    /// exactly the thread-ID registers and the three CP15 barriers (DDI 0406C
    /// B4.1.* "Access permissions", B3.18.1), and no core-side table could
    /// know that without knowing every coprocessor. An ARMv5 CP15 ignores it,
    /// which is what that model always did.
    pub privileged: bool,
}

/// What an `LDC` or `STC` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpTransfer {
    /// The coprocessor number.
    pub cp: u8,
    /// The coprocessor register.
    pub crd: u8,
    /// The `N` bit — a coprocessor-defined "long" flag.
    pub long: bool,
    /// The eight-bit field, which is a word offset in the indexed forms and a
    /// coprocessor option in the unindexed one (ARM ARM A5.5.5).
    pub option: u8,
}

/// Why a coprocessor refused an instruction.
///
/// Deliberately a single variant. The architecture gives a coprocessor exactly
/// one way to decline — the instruction becomes Undefined and the core takes
/// the exception (ARM ARM A2.9.1) — and inventing more would be inventing
/// hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CpFault {
    /// The coprocessor does not implement this encoding.
    Undefined,
}

/// The result of a coprocessor operation.
pub type CpResult<T = ()> = ::core::result::Result<T, CpFault>;

/// What a coprocessor asks the core to do afterwards.
///
/// Empty by default, and `#[non_exhaustive]` so a later addition is not a
/// breaking change for implementors that construct it with
/// [`CpEffect::default`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct CpEffect {
    /// Stop fetching until an interrupt arrives.
    ///
    /// This is how `MCR p15, 0, Rd, c7, c0, 4` — "wait for interrupt" — is
    /// implemented: the core has no idea what that register means, and the
    /// CP15 that does cannot reach into the core to halt it.
    pub halt: bool,
}

impl CpEffect {
    /// No effect beyond the register write itself.
    pub const NONE: CpEffect = CpEffect { halt: false };

    /// Halt the core until an interrupt is asserted.
    pub const HALT: CpEffect = CpEffect { halt: true };
}

/// One coprocessor, as the core sees it.
///
/// Every method defaults to [`CpFault::Undefined`] except the two that a
/// system coprocessor actually needs, so implementing CP15 means writing
/// [`Coprocessor::mcr`] and [`Coprocessor::mrc`] and nothing else.
pub trait Coprocessor: Send + Sync + fmt::Debug {
    /// `MCR`: move an ARM register into a coprocessor register.
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding, which the core turns into an Undefined Instruction exception.
    fn mcr(&self, op: CpOp, value: u32) -> CpResult<CpEffect> {
        let _ = (op, value);
        Err(CpFault::Undefined)
    }

    /// `MCR`, for a coprocessor that may have to read physical memory to
    /// answer.
    ///
    /// The core always calls this one, handing over the same read-only view of
    /// physical memory a table walk gets. Only a system coprocessor with
    /// address-translation *operations* needs it — ARMv7's `ATS1C**` writes
    /// walk the tables and leave the result in `PAR` (DDI 0406C B4.2.6) — so
    /// the default forgets `mem` and calls [`mcr`](Coprocessor::mcr), and every
    /// other implementation is unaffected.
    ///
    /// # Errors
    ///
    /// As [`mcr`](Coprocessor::mcr).
    fn mcr_with(&self, op: CpOp, value: u32, mem: &dyn PhysMem) -> CpResult<CpEffect> {
        let _ = mem;
        self.mcr(op, value)
    }

    /// Hear the core's cycle count, just before an `MCR` or `MRC` reaches
    /// this coprocessor.
    ///
    /// A performance monitor's cycle counter is the one register whose value
    /// is the core's own progress, and the coprocessor cannot reach into the
    /// core to read it. So the core says it, at the only moments the counter
    /// can be observed or changed — a register transfer — and the
    /// coprocessor settles its counters lazily from that. The default
    /// forgets it, which is what every coprocessor without a counter wants.
    fn observe_cycles(&self, cycles: u64) {
        let _ = cycles;
    }

    /// `MRC`: move a coprocessor register into an ARM register.
    ///
    /// Writing `R15` with an `MRC` moves bits 31..28 of the result into the
    /// `N`, `Z`, `C` and `V` flags instead; the core does that, not the
    /// coprocessor.
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn mrc(&self, op: CpOp) -> CpResult<u32> {
        let _ = op;
        Err(CpFault::Undefined)
    }

    /// `CDP`: an operation entirely internal to the coprocessor.
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn cdp(&self, op: CpOp) -> CpResult<CpEffect> {
        let _ = op;
        Err(CpFault::Undefined)
    }

    /// `MCRR`: move an ARM register pair into the coprocessor (ARMv5TE).
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn mcrr(&self, cp: u8, opc: u8, crm: u8, value: u64) -> CpResult<CpEffect> {
        let _ = (cp, opc, crm, value);
        Err(CpFault::Undefined)
    }

    /// `MRRC`: move a coprocessor value into an ARM register pair (ARMv5TE).
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn mrrc(&self, cp: u8, opc: u8, crm: u8) -> CpResult<u64> {
        let _ = (cp, opc, crm);
        Err(CpFault::Undefined)
    }

    /// How many words this `LDC` or `STC` transfers.
    ///
    /// The architecture lets the coprocessor decide, and lets it decide one
    /// word at a time; this seam takes the simpler route of asking up front,
    /// which is what every ARMv5 coprocessor worth modelling does.
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn transfer_len(&self, op: CpTransfer) -> CpResult<u8> {
        let _ = op;
        Err(CpFault::Undefined)
    }

    /// Accept word `index` of an `LDC`.
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn write_word(&self, op: CpTransfer, index: u8, value: u32) -> CpResult {
        let _ = (op, index, value);
        Err(CpFault::Undefined)
    }

    /// Supply word `index` of an `STC`.
    ///
    /// # Errors
    ///
    /// [`CpFault::Undefined`] if the coprocessor does not implement the
    /// encoding.
    fn read_word(&self, op: CpTransfer, index: u8) -> CpResult<u32> {
        let _ = (op, index);
        Err(CpFault::Undefined)
    }
}

// ---------------------------------------------------------------------------
// Memory translation
// ---------------------------------------------------------------------------

/// What kind of access is being translated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessKind {
    /// An instruction fetch. A fault here is a Prefetch Abort.
    Fetch,
    /// A data read. A fault here is a Data Abort.
    Read,
    /// A data write. A fault here is a Data Abort.
    Write,
}

impl AccessKind {
    /// Whether a fault on this access is a Prefetch Abort rather than a Data
    /// Abort.
    #[must_use]
    pub const fn is_fetch(self) -> bool {
        matches!(self, AccessKind::Fetch)
    }

    /// Which of the three per-kind halves of a [`Tlb`] this access uses.
    #[inline]
    const fn slot(self) -> usize {
        match self {
            AccessKind::Fetch => 0,
            AccessKind::Read => 1,
            AccessKind::Write => 2,
        }
    }
}

/// A guest-*virtual* address, as an instruction names it.
///
/// Distinct from [`Pa`] because confusing the two is, in `CLAUDE.md`'s words,
/// the classic emulator bug — and a page-table walk is where it happens: every
/// descriptor read is at a physical address, every table index comes from a
/// virtual one, and the two are the same width on a 32-bit ARM so the compiler
/// is the only thing that can tell them apart. The newtypes stop at this seam:
/// the interpreter works in `u32` above it, wrapping on the way in and
/// unwrapping on the way out, because threading them through every addressing
/// mode would be noise for a distinction that only matters here.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Va(pub u32);

/// A guest-*physical* address: what comes out of translation and goes onto the
/// bus. See [`Va`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pa(pub u32);

impl fmt::Display for Va {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#010x}", self.0)
    }
}

impl fmt::Display for Pa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#010x}", self.0)
    }
}

/// Physical memory, as a translation-table walk needs to see it.
///
/// The walk is the one part of an [`Mmu`] that reads guest memory, and it must
/// read it *physically* and without translating — a table walk that went back
/// through the MMU would not terminate. The core supplies this because the core
/// is what holds the address space; an `Mmu` that kept its own handle on one
/// would have to be told about every rebind, and the bus master's identity
/// would then live in two places.
pub trait PhysMem {
    /// Read one 32-bit descriptor.
    ///
    /// `None` is a bus error — an unmapped table — which the walker turns into
    /// [`Fault::EXTERNAL_L1`] or [`Fault::EXTERNAL_L2`] depending on where it
    /// happened.
    fn read_u32(&self, at: Pa) -> Option<u32>;
}

/// Everything about the MMU that the core caches for the length of one
/// instruction.
///
/// Sampled once per [`step`](super::Arm::step) rather than once per access.
/// Three of the four fields are read on *every* memory access and none of them
/// can change under the instruction reading them — the only thing that changes
/// them is an `MCR` to CP15, which is itself an instruction. Sampling per step
/// also reproduces the architectural rule that enabling the MMU takes effect no
/// earlier than the following instruction (ARM ARM B2.1 leaves the exact point
/// implementation-defined, which is why every ARM boot sequence follows the
/// `MCR` with a pipeline's worth of harmless instructions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Regime {
    /// Changes whenever a translation the core cached could have gone stale.
    ///
    /// The core watches it for *change*, never for value, so an implementation
    /// may bump it as coarsely as it likes — an ARMv5 CP15 bumps it on every
    /// c8 TLB operation, on a `TTBR`, domain or `FCSE PID` write, and on an
    /// MMU enable or disable, which between them cover every architectural
    /// invalidation.
    pub generation: u32,
    /// Whether addresses need translating at all.
    ///
    /// `false` is the ARM926EJ-S out of reset, and it means more than an
    /// identity map: the core skips the TLB, the walk and the permission check
    /// entirely, so a machine with the MMU off costs what it did before this
    /// module existed.
    pub translating: bool,
    /// CP15 c1's `V` bit: the exception vectors are at `0xffff0000`.
    pub high_vectors: bool,
    /// CP15 c1's `A` bit: an unaligned access is a Data Abort, not a rotate.
    pub alignment_faults: bool,
    /// An unaligned word or halfword access is performed as one, rather than
    /// rotated (ARMv6 `SCTLR.U`; always on in ARMv7, DDI 0406C A3.2.1).
    /// `alignment_faults` still wins where both are set.
    pub unaligned: bool,
    /// The low exception vector base when `high_vectors` is clear: zero on
    /// anything before the Security Extensions, `VBAR` on a part that has
    /// them (DDI 0406C B1.8.1).
    pub vector_base: u32,
    /// `SCTLR.TE`: exceptions are taken in Thumb state.
    pub thumb_exceptions: bool,
    /// `SCTLR.EE`: exceptions are taken with `CPSR.E` set, so the handler
    /// starts big-endian.
    pub big_endian_exceptions: bool,
    /// The Coprocessor Access Control Register (`CPACR`), which decides
    /// whether coprocessors 0-13 -- in practice VFP's 10 and 11 -- may be
    /// reached at all, and from which privilege. All ones on a part without
    /// one, which is "everything reachable, as before".
    pub cp_access: u32,
}

impl Regime {
    /// No translation, low vectors, no alignment checking — an ARM with no
    /// system coprocessor.
    pub const FLAT: Regime = Regime {
        generation: 0,
        translating: false,
        high_vectors: false,
        alignment_faults: false,
        unaligned: false,
        vector_base: 0,
        thumb_exceptions: false,
        big_endian_exceptions: false,
        cp_access: u32::MAX,
    };
}

impl Default for Regime {
    fn default() -> Regime {
        Regime::FLAT
    }
}

/// An abort, in the encoding CP15's fault-status register uses.
///
/// The core never interprets these; it passes them to
/// [`Mmu::report_abort`] and takes the corresponding exception. The constants
/// are ARM ARM B4.6's table, which ARMv7's short-descriptor format keeps
/// value-for-value and extends with a fifth bit (DDI 0406C B3.13.3, table
/// B3-23): every constant here means the same thing to both, and the two that
/// only VMSAv6/v7 raise — the access-flag faults — have values an ARMv5 CP15
/// never produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fault {
    /// The fault status: four bits on ARMv5, five (`FS[4:0]`) on ARMv7, where
    /// `FS[4]` lives in bit 10 of the register rather than beside the rest —
    /// see [`to_fsr_v7`](Fault::to_fsr_v7).
    pub status: u8,
    /// The four-bit domain, where the fault has one.
    pub domain: u8,
}

impl Fault {
    /// Alignment fault (`0b0001`).
    pub const ALIGNMENT: Fault = Fault {
        status: 0b0001,
        domain: 0,
    };
    /// Translation fault, section (`0b0101`).
    pub const TRANSLATION_SECTION: Fault = Fault {
        status: 0b0101,
        domain: 0,
    };
    /// Translation fault, page (`0b0111`).
    pub const TRANSLATION_PAGE: Fault = Fault {
        status: 0b0111,
        domain: 0,
    };
    /// Domain fault, section (`0b1001`) — the domain is "no access".
    pub const DOMAIN_SECTION: Fault = Fault {
        status: 0b1001,
        domain: 0,
    };
    /// Domain fault, page (`0b1011`).
    pub const DOMAIN_PAGE: Fault = Fault {
        status: 0b1011,
        domain: 0,
    };
    /// External abort on a first-level translation (`0b1100`).
    ///
    /// The bus refused the read of the *first-level descriptor* itself. A
    /// guest that sees this has pointed `TTBR` at nothing.
    pub const EXTERNAL_L1: Fault = Fault {
        status: 0b1100,
        domain: 0,
    };
    /// External abort on a second-level translation (`0b1110`).
    pub const EXTERNAL_L2: Fault = Fault {
        status: 0b1110,
        domain: 0,
    };
    /// External abort on a non-line-fetch (`0b1000`).
    ///
    /// This is what an unmapped or width-refusing address space becomes: the
    /// bus said no, and on ARM that is an external abort rather than the
    /// 6502's open bus.
    pub const EXTERNAL: Fault = Fault {
        status: 0b1000,
        domain: 0,
    };
    /// Permission fault, section (`0b1101`).
    pub const PERMISSION_SECTION: Fault = Fault {
        status: 0b1101,
        domain: 0,
    };
    /// Permission fault, page (`0b1111`).
    pub const PERMISSION_PAGE: Fault = Fault {
        status: 0b1111,
        domain: 0,
    };

    /// Access flag fault, section (`0b00011`, VMSAv6 and later).
    ///
    /// With `SCTLR.AFE` set, `AP[0]` becomes an access flag and a descriptor
    /// with it clear faults on first use, so an OS can track which pages are
    /// in use (DDI 0406C B3.7.3). ARMv5 has no such fault.
    pub const ACCESS_FLAG_SECTION: Fault = Fault {
        status: 0b0_0011,
        domain: 0,
    };
    /// Access flag fault, page (`0b00110`).
    pub const ACCESS_FLAG_PAGE: Fault = Fault {
        status: 0b0_0110,
        domain: 0,
    };

    /// The same fault, attributed to a domain.
    #[must_use]
    pub const fn in_domain(mut self, domain: u8) -> Fault {
        self.domain = domain;
        self
    }

    /// The value CP15's fault-status register would hold: domain in bits 7..4,
    /// status in bits 3..0.
    #[must_use]
    pub const fn to_fsr(self) -> u32 {
        (((self.domain & 0xf) as u32) << 4) | ((self.status & 0xf) as u32)
    }

    /// The value an ARMv7 short-descriptor `DFSR` holds, without `WnR`.
    ///
    /// `FS[3:0]` in bits 3..0, the domain in bits 7..4, and `FS[4]` in bit 10
    /// (DDI 0406C B4.1.52). `ExT` (bit 12) is left clear: it classifies an
    /// external abort in an IMPLEMENTATION DEFINED way, and this core has no
    /// second kind of external abort to distinguish. `WnR` (bit 11) is the
    /// caller's, because it is a property of the access rather than of the
    /// fault. An `IFSR` has no domain field; mask bits 7..4 off for one.
    #[must_use]
    pub const fn to_fsr_v7(self) -> u32 {
        (((self.status & 0x10) as u32) << 6)
            | (((self.domain & 0xf) as u32) << 4)
            | ((self.status & 0xf) as u32)
    }
}

/// Virtual-to-physical translation, and the two system properties that go with
/// it.
///
/// Implemented by whatever models CP15. The core calls [`Mmu::translate`] on
/// every fetch and every data access, so an implementation that walks page
/// tables should cache — the core deliberately does not cache on its behalf,
/// because only the MMU knows when to invalidate.
pub trait Mmu: Send + Sync + fmt::Debug {
    /// The control bits the core reads, sampled once per instruction.
    ///
    /// Defaults to [`Regime::FLAT`], which is what makes
    /// [`translate`](Mmu::translate) unreachable for an implementation that
    /// does not translate: the core never calls it.
    fn regime(&self) -> Regime {
        Regime::FLAT
    }

    /// [`Regime::translating`] alone: `self.regime().translating`, and an
    /// implementation that overrides it must keep it exactly that.
    ///
    /// Its own method because the core asks this one question a second time
    /// per instruction while translation is off — whether the instruction it
    /// just executed switched it on — and building the whole [`Regime`] to
    /// read one bit of it was a measurable part of every instruction a guest
    /// runs before it enables its MMU.
    fn translating(&self) -> bool {
        self.regime().translating
    }

    /// A counter that moves whenever [`regime`](Mmu::regime) could answer
    /// differently, if this MMU keeps one.
    ///
    /// The core samples the [`Regime`] at every instruction boundary, and for
    /// almost every instruction of every guest it is the one the last
    /// instruction had. With a stamp the boundary costs one load and one
    /// compare — the core reads the cell it borrowed when it took the session
    /// and calls `regime` only when the value has moved — where the call it
    /// replaces was an indirect call, several loads and a nine-field copy,
    /// about a tenth of a data-processing instruction.
    ///
    /// # The promise
    ///
    /// An implementation that returns `Some` promises that **every** change
    /// to what `regime` returns, made by anything on any thread, is followed
    /// by a change of the cell's value — *followed*, so the new state is in
    /// place before the stamp says to look: a reader that saw the stamp move
    /// and then sampled can only have sampled the new state or a newer one.
    /// That includes [`Regime::generation`]: a peer core's broadcast TLB
    /// invalidation has to move this core's stamp, or its TLB keeps entries
    /// it was told to drop. Moving the stamp when nothing changed is free.
    ///
    /// The default, `None`, makes no promise and costs what it always did:
    /// `regime` is called for every instruction.
    fn regime_stamp(&self) -> Option<&AtomicU64> {
        None
    }

    /// Translate one address, walking whatever tables this MMU has.
    ///
    /// Called only when [`Regime::translating`] is set, and only on a miss in
    /// the core's [`Tlb`] — so an implementation should do the honest walk here
    /// and not cache: the core is already caching, and a second cache would
    /// need a lock the core does not.
    ///
    /// `privileged` is the CPU's current privilege, already adjusted for the
    /// `LDRT`/`STRT` forms, which make a privileged access behave as an
    /// unprivileged one (ARM ARM A4.1.24).
    ///
    /// # Errors
    ///
    /// A [`Fault`] the core turns into a Prefetch or Data Abort depending on
    /// [`AccessKind`].
    fn translate(
        &self,
        mem: &dyn PhysMem,
        va: Va,
        kind: AccessKind,
        privileged: bool,
    ) -> Result<Pa, Fault>;

    /// Resolve one address for a debugger, with no side effects at all.
    ///
    /// The question is *where is this mapped*, and nothing else: no access
    /// kind, no privilege, no permission check. See
    /// [`Device::debug_translate`](rsemu_core::device::Device::debug_translate)
    /// for why a debugger asks it that way, and note that `mem` here reads the
    /// tables with [`MemAttrs::DEBUG`](rsemu_core::space::MemAttrs::DEBUG).
    ///
    /// The default is the ordinary walk, asked as a privileged read. That is
    /// correct for any MMU in this family, because the seam makes it so:
    /// [`PhysMem`] is read-only, so a VMSAv5-shaped walk **cannot** write an
    /// accessed or dirty bit back even if the architecture had one — and
    /// VMSAv5 does not. What the default cannot do is see a page the
    /// permissions hide; an implementation that wants a debugger to see one
    /// anyway overrides this, as [`Cp15`](super::cp15::Cp15) does.
    ///
    /// The core never calls [`report_abort`](Mmu::report_abort) for a failure
    /// here, so an implementation must not latch one itself.
    ///
    /// # Errors
    ///
    /// A [`Fault`] describing why nothing is mapped. The caller is a debugger,
    /// so it reports the fault rather than taking an abort.
    fn translate_debug(&self, mem: &dyn PhysMem, va: Va) -> Result<Pa, Fault> {
        self.translate(mem, va, AccessKind::Read, true)
    }

    /// Told about every abort the core takes, so `FSR` and `FAR` can be
    /// latched.
    ///
    /// Called for aborts this trait raised *and* for the ones the address
    /// space raised, which is the case an implementation would otherwise never
    /// hear about.
    fn report_abort(&self, va: Va, fault: Fault, kind: AccessKind) {
        let _ = (va, fault, kind);
    }
}

/// The default: a flat address space with no MMU and no faults.
///
/// This is what makes the core usable on its own — hand it an
/// [`AddressSpace`](rsemu_core::space::AddressSpace) and it runs, exactly as
/// an ARM7TDMI or a cacheless bring-up configuration does.
///
/// It carries the two control bits anyway, seeded from the core's
/// [`Config`](super::Config), because **the installed MMU is what the core asks
/// about them** — there is no second answer ORed in from elsewhere. On real
/// silicon `VINITHI` and the alignment strap set the *reset value* of CP15 c1
/// and software owns them afterwards; modelling it as "the board's answer, or
/// CP15's, whichever says yes" would leave a board with `VINITHI` tied high
/// unable to move its vectors back down, which hardware can do.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatMmu {
    /// The exception vectors are at `0xffff0000`.
    pub high_vectors: bool,
    /// An unaligned access is a Data Abort.
    pub alignment_faults: bool,
}

impl FlatMmu {
    /// A flat map with low vectors and no alignment checking.
    #[must_use]
    pub const fn new() -> FlatMmu {
        FlatMmu {
            high_vectors: false,
            alignment_faults: false,
        }
    }
}

impl Mmu for FlatMmu {
    fn regime(&self) -> Regime {
        Regime {
            high_vectors: self.high_vectors,
            alignment_faults: self.alignment_faults,
            ..Regime::FLAT
        }
    }

    fn translating(&self) -> bool {
        Regime::FLAT.translating
    }

    fn regime_stamp(&self) -> Option<&AtomicU64> {
        // Both fields are fixed for as long as the core holds this value
        // behind its shared reference, so the stamp is one that never moves.
        static NEVER: AtomicU64 = AtomicU64::new(0);
        Some(&NEVER)
    }

    fn translate(
        &self,
        _mem: &dyn PhysMem,
        va: Va,
        _kind: AccessKind,
        _privileged: bool,
    ) -> Result<Pa, Fault> {
        Ok(Pa(va.0))
    }
}

// ---------------------------------------------------------------------------
// A CP15 stub
// ---------------------------------------------------------------------------

/// Just enough CP15 to keep boot code from taking an Undefined Instruction
/// exception.
///
/// It answers the identification registers, remembers the control register,
/// and honours its `V` bit so a machine can move the vectors. Everything else
/// reads as zero and ignores writes. There is deliberately **no MMU here**:
/// this reports [`translate`](Mmu::translate) as an identity map whatever the
/// `M` bit says, because a translation table walk is the SoC's to implement
/// and a half-built one is worse than an honest absence.
///
/// A real part replaces this wholesale rather than extending it.
#[derive(Debug)]
pub struct Cp15Stub {
    main_id: u32,
    cache_type: u32,
    control: AtomicU32,
}

impl Cp15Stub {
    /// A stub reporting `main_id` as its CP15 c0 register.
    ///
    /// `0x41069265` is the ARM926EJ-S value (implementor `A`, architecture
    /// `5TEJ`, part `926`); a machine modelling something else passes its own.
    #[must_use]
    pub const fn new(main_id: u32) -> Cp15Stub {
        Cp15Stub {
            main_id,
            cache_type: 0,
            control: AtomicU32::new(0),
        }
    }

    /// The main ID register value an ARM926EJ-S reports.
    pub const ARM926EJS_ID: u32 = 0x4106_9265;

    /// The same stub with a cache-type register value.
    #[must_use]
    pub const fn with_cache_type(mut self, cache_type: u32) -> Cp15Stub {
        self.cache_type = cache_type;
        self
    }

    /// The current control register.
    #[must_use]
    pub fn control(&self) -> u32 {
        self.control.load(Ordering::Acquire)
    }
}

impl Default for Cp15Stub {
    fn default() -> Cp15Stub {
        Cp15Stub::new(Cp15Stub::ARM926EJS_ID)
    }
}

impl Coprocessor for Cp15Stub {
    fn mrc(&self, op: CpOp) -> CpResult<u32> {
        if op.cp != 15 || op.opc1 != 0 {
            return Err(CpFault::Undefined);
        }
        match (op.crn, op.crm, op.opc2) {
            (0, 0, 0) => Ok(self.main_id),
            (0, 0, 1) => Ok(self.cache_type),
            (1, 0, 0) => Ok(self.control()),
            // A real CP15 has forty more registers; reading zero from them is
            // a lie, but a quiet and harmless one, where an Undefined
            // Instruction exception during boot is neither.
            _ => Ok(0),
        }
    }

    fn mcr(&self, op: CpOp, value: u32) -> CpResult<CpEffect> {
        if op.cp != 15 || op.opc1 != 0 {
            return Err(CpFault::Undefined);
        }
        match (op.crn, op.crm, op.opc2) {
            (1, 0, 0) => {
                self.control.store(value, Ordering::Release);
                Ok(CpEffect::NONE)
            }
            // c7 c0 4 is "wait for interrupt" on every ARM9 part that has one.
            (7, 0, 4) => Ok(CpEffect::HALT),
            _ => Ok(CpEffect::NONE),
        }
    }
}

impl Mmu for Cp15Stub {
    fn regime(&self) -> Regime {
        let control = self.control();
        Regime {
            // Control register bits 13 and 1, the `V` and `A` bits
            // (ARM ARM B2.1). The `M` bit is deliberately *not* read: this stub
            // has no translation tables, and pretending otherwise is the
            // half-built MMU its documentation refuses to be.
            high_vectors: control & (1 << 13) != 0,
            alignment_faults: control & (1 << 1) != 0,
            ..Regime::FLAT
        }
    }

    fn translate(
        &self,
        _mem: &dyn PhysMem,
        va: Va,
        _kind: AccessKind,
        _privileged: bool,
    ) -> Result<Pa, Fault> {
        Ok(Pa(va.0))
    }
}

// ---------------------------------------------------------------------------
// The software TLB
// ---------------------------------------------------------------------------

/// How many entries each of the three halves of the TLB holds.
///
/// Direct-mapped and a power of two, so a lookup is a mask, a compare and an
/// add. `ROADMAP.md` §9 calls that the fast path's shape; this is the
/// interpreter's version of it.
pub const TLB_ENTRIES: usize = 256;

/// How much address space one TLB entry covers, in bits.
///
/// **One kibibyte, not four.** VMSAv5's smallest page is the 1 KiB *tiny* page
/// (ARM ARM B4.3.2), so four consecutive kibibytes can have four different
/// translations and four different permissions. Keying at 4 KiB would mean a
/// tiny page silently answering for its three neighbours, which is the kind of
/// bug that only shows up in a guest nobody has run yet. Sections and large
/// pages simply occupy several entries, which costs entries and never
/// correctness.
pub const TLB_PAGE_BITS: u32 = 10;

/// One cached translation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Entry {
    /// Virtual page number, privilege and epoch mixed together, so a stale
    /// entry can never be mistaken for a hit.
    tag: u64,
    /// The physical base of the kibibyte this maps to.
    base: u32,
    /// Whether this slot holds anything.
    valid: bool,
}

/// The entry a walk's translation is about to replace
/// ([`Tlb::replaced_by`]), kept by a core that may have to take the walk
/// back ([`Tlb::put_back`]).
#[derive(Debug, Clone, Copy)]
pub(super) struct Replaced {
    kind: usize,
    index: usize,
    entry: Entry,
}

/// The core's software TLB.
///
/// Derived state in the strict sense of `ROADMAP.md` §4.5: never serialized,
/// safe to throw away at any moment, and rebuilt by walking. A restored
/// snapshot comes back with an empty one, which is always correct and never
/// stale.
///
/// # Split by access kind
///
/// Three independent direct-mapped arrays, one per [`AccessKind`], for the
/// reason the RISC-V core's TLB is split the same way: an entry exists only
/// because a walk *for that kind of access* succeeded, so a cached store
/// translation has already passed the write-permission check and a cached fetch
/// has already passed the execute one. A single shared array would have to
/// re-check permissions on every hit, which is most of the walk's cost back
/// again. The tag carries the privilege for the same reason.
///
/// # Two things invalidate it
///
/// [`sync`](Tlb::sync) is handed the MMU's [`Regime::generation`] and the
/// address space's topology generation, and bumps a private epoch when either
/// changes. The first covers `TLBIALL` and every `TTBR`, domain or control
/// write; the second is `CLAUDE.md`'s rule that derived state dies with the
/// topology counter. The epoch is a `u64` counted here rather than the MMU's
/// `u32` counted there, so it cannot wrap in any run that finishes.
#[derive(Debug)]
pub struct Tlb {
    slots: [[Entry; TLB_ENTRIES]; 3],
    /// What the last [`sync`](Tlb::sync) saw, so a change can be detected.
    seen: (u32, u64),
    /// Bumped on every change; mixed into every tag.
    epoch: u64,
    /// The epoch's contribution to a tag, [`Tlb::salt_of`] the current
    /// epoch: kept beside it so that a lookup multiplies once, for the page,
    /// rather than twice.
    salt: u64,
    hits: u64,
    misses: u64,
    /// What generated code reads in this table's place ([`Shadow`]).
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    shadow: Option<alloc::boxed::Box<Shadow>>,
    /// How many loads and stores generated code made through the shadow,
    /// for the tests that say which path an access took.
    #[cfg(all(test, feature = "cpu-arm-aprofile-lift"))]
    pub(super) inlined: (u64, u64),
}

/// The pages a block's loads and stores may be served from by generated
/// code, with no call into the core: two [`rsemu_jit::Tlb`]s, which is the
/// table shape `rsemu-jit`'s back ends inline a probe of.
///
/// An entry of either is a promise that the core's own access to that page
/// — aligned, by a block — is one read or write of plain RAM and nothing
/// else. What has to hold for that differs with the MMU, so there is a
/// table for each state of it.
///
/// **Translation off** (`flat`): the address is the physical address, and
/// the page is plain RAM for as long as the address map stands. The table
/// is emptied when the topology generation moves and needs nothing more.
///
/// **Translation on** (`paged`): the access must also *hit this TLB*,
/// because a miss is a walk, and a walk is charged its descriptor reads and
/// may abort — the interpreter's to make. This TLB's pages are one kibibyte
/// ([`TLB_PAGE_BITS`]) and `rsemu-jit`'s are four, and a walk fills the one
/// kibibyte it was made for whatever the size of the guest's page. So a
/// four-kibibyte page is entered only while **all four** of its kibibytes
/// are resident here, for the same kind of access at the same privilege,
/// and map to one four-kibibyte frame in order ([`Tlb::uniform`]); a page
/// the guest has touched one corner of is not, and its accesses stay the
/// core's.
///
/// It is kept true by construction rather than by search. The table has a
/// quarter as many entries as this one ([`TLB_ENTRIES`]` / 4`) and both are
/// direct-mapped on the page number, so the four kibibytes of a page are
/// four neighbouring slots here and the one slot `index / 4` there: whatever
/// replaces any of the four ([`Tlb::insert`], [`Tlb::put_back`]) takes the
/// page out of that one slot, for that kind of access. And every other invalidation moves this table's epoch,
/// which rides in the other's tags (`rsemu_jit::Epoch::translation`): the
/// MMU's generation — a TTBR, domain, ASID or control write, a TLB
/// maintenance operation, another core's broadcast — and the topology.
///
/// Derived state, as the table it shadows is.
#[cfg(feature = "cpu-arm-aprofile-lift")]
#[derive(Debug)]
struct Shadow {
    paged: rsemu_jit::Tlb,
    flat: rsemu_jit::Tlb,
    /// The epoch of the TLB in which `paged` was last given a page, or zero
    /// for never: while it is not the current one the table holds nothing,
    /// and a probe of it could only miss ([`Tlb::shadow_holds`]).
    paged_at: u64,
    /// Where generated code's stores have been accounted for in this run
    /// ([`Marked`]).
    marked: [Marked; MARKED],
    /// The RAM the last of those was found in ([`Granules`]).
    granules: Granules,
}

/// A stretch of virtual addresses a store generated code makes into owes
/// the RAM's dirty log nothing more, and where it lies: `room` bytes from
/// `lo`, at physical `pa`. No room is no stretch.
///
/// A store through the shadow moves the bytes and nothing else, and what it
/// then owes costs several times what the store did: the page found again
/// in the shadow, its RAM found from that, and the bit for it in the RAM's
/// dirty log tested — nearly always to find it set, by the store before.
/// That log only gains bits while a core runs (it is read and cleared at a
/// safe point, `RamStore::mark_dirty`), so within one run of generated code
/// a stretch that lies in **one unit of the log** and has been marked once
/// needs no second look. This is the note of that, kept from the store that
/// marked it, with the physical address the run's own bookkeeping wants.
///
/// It stands for as long as the shadow entry it was taken from does and no
/// longer than the run: every note is dropped whenever a shadow is brought
/// up to date ([`Tlb::shadow`]), since what an address meant may have been
/// emptied out of it — and that is also once at least in every run before
/// generated code makes a store, when the run takes its plan of the shadow
/// (`engine::Host::plan`), so no note is carried past a point where the log
/// may have been read and cleared.
#[cfg(feature = "cpu-arm-aprofile-lift")]
#[derive(Debug, Clone, Copy)]
struct Marked {
    lo: u32,
    room: u32,
    pa: u32,
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
impl Marked {
    const NONE: Marked = Marked {
        lo: 0,
        room: 0,
        pa: 0,
    };
}

/// How many stretches are kept, direct-mapped on the page number: a stack,
/// and a few things being written beside it.
#[cfg(feature = "cpu-arm-aprofile-lift")]
const MARKED: usize = 8;

/// What is known of the RAM around a physical address, for cutting a
/// [`Marked`] stretch to one unit of its dirty log: under address-map
/// generation `generation`, physical `[from, to)` is one mapping of one
/// [`RamStore`](rsemu_core::space::RamStore), `from` is byte `base` of it,
/// and its log has a bit for every `1 << bits` bytes — or, with `bits`
/// zero, the mapping is one no stretch is kept for.
#[cfg(feature = "cpu-arm-aprofile-lift")]
#[derive(Debug, Clone, Copy)]
pub(super) struct Granules {
    pub(super) generation: u64,
    pub(super) from: u32,
    pub(super) to: u32,
    pub(super) base: u64,
    pub(super) bits: u32,
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
impl Granules {
    /// Nothing known: no address lies in it.
    const NONE: Granules = Granules {
        generation: 0,
        from: 0,
        to: 0,
        base: 0,
        bits: 0,
    };
}

/// How many pages the translation-off shadow holds: four megabytes of RAM
/// in reach, direct-mapped.
#[cfg(feature = "cpu-arm-aprofile-lift")]
const FLAT_SHADOW_ENTRIES: u64 = 1024;

// Four kibibytes of this table to one page of `rsemu-jit`'s.
#[cfg(feature = "cpu-arm-aprofile-lift")]
const _: () = assert!(rsemu_jit::PAGE_SIZE == 4 << TLB_PAGE_BITS && TLB_ENTRIES.is_multiple_of(4));

impl Default for Tlb {
    fn default() -> Tlb {
        Tlb::new()
    }
}

impl Tlb {
    /// An empty TLB.
    #[must_use]
    pub fn new() -> Tlb {
        Tlb {
            slots: [[Entry::default(); TLB_ENTRIES]; 3],
            seen: (0, 0),
            epoch: 1,
            salt: Tlb::salt_of(1),
            hits: 0,
            misses: 0,
            #[cfg(feature = "cpu-arm-aprofile-lift")]
            shadow: None,
            #[cfg(all(test, feature = "cpu-arm-aprofile-lift"))]
            inlined: (0, 0),
        }
    }

    /// Throw everything away, unconditionally.
    ///
    /// Used by reset and by a snapshot restore. The ordinary invalidation path
    /// is [`sync`](Tlb::sync), which costs one comparison and touches no entry.
    pub fn flush(&mut self) {
        self.advance();
        self.hits = 0;
        self.misses = 0;
    }

    /// Note the current MMU generation and address-space topology generation,
    /// invalidating everything if either moved.
    ///
    /// Called once per instruction, which is why it must be this cheap.
    #[inline]
    pub fn sync(&mut self, generation: u32, topology: u64) {
        if self.seen != (generation, topology) {
            self.seen = (generation, topology);
            self.advance();
        }
    }

    /// Move to the next epoch, which is what invalidates every entry.
    fn advance(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.salt = Tlb::salt_of(self.epoch);
    }

    /// What an epoch contributes to every tag made under it.
    ///
    /// Multiplied rather than shifted into a field: shifting a `u64` epoch
    /// into the top of a `u64` tag throws away everything above the shift,
    /// and an epoch that has passed that many invalidations would start
    /// colliding with itself — which is a stale entry read as a hit.
    const fn salt_of(epoch: u64) -> u64 {
        epoch.wrapping_mul(0xff51_afd7_ed55_8ccd)
    }

    /// How many lookups hit and how many missed, for `rsemu` statistics.
    #[must_use]
    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    /// The tag for a page.
    #[inline]
    fn tag(&self, page: u32, privileged: bool) -> u64 {
        // Both inputs are multiplied rather than shifted into fields. The
        // page number needs it because the low-order bits that select the slot
        // would otherwise be the only bits distinguishing one page from
        // another; the epoch's reason is `salt_of`'s.
        self.salt ^ u64::from(page).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(privileged)
    }

    /// Look a page up. `None` is a miss, and the caller walks.
    #[inline]
    pub fn lookup(&mut self, kind: AccessKind, va: Va, privileged: bool) -> Option<Pa> {
        let page = va.0 >> TLB_PAGE_BITS;
        let slot = &self.slots[kind.slot()][(page as usize) & (TLB_ENTRIES - 1)];
        if slot.valid && slot.tag == self.tag(page, privileged) {
            let base = slot.base;
            self.hits += 1;
            Some(Pa(base | (va.0 & ((1 << TLB_PAGE_BITS) - 1))))
        } else {
            self.misses += 1;
            None
        }
    }

    /// [`lookup`](Tlb::lookup) for a caller that does not walk on a miss
    /// but hands the access to one that will ask again: a hit is counted
    /// here, and the miss where the walk is made.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn resident(&mut self, kind: AccessKind, va: Va, privileged: bool) -> Option<Pa> {
        let found = self.lookup(kind, va, privileged);
        if found.is_none() {
            self.misses -= 1;
        }
        found
    }

    /// Give this TLB the tables generated code reads ([`Shadow`]), over
    /// `space`, or take them away. A new pair is empty.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    pub(super) fn set_shadow(
        &mut self,
        space: Option<alloc::sync::Arc<rsemu_core::space::AddressSpace>>,
    ) {
        self.shadow = space.map(|space| {
            let paged = rsemu_jit::Tlb::with_entries(space.clone(), TLB_ENTRIES as u64 / 4);
            assert_eq!(paged.entries(), TLB_ENTRIES as u64 / 4);
            alloc::boxed::Box::new(Shadow {
                paged,
                flat: rsemu_jit::Tlb::with_entries(space, FLAT_SHADOW_ENTRIES),
                paged_at: 0,
                marked: [Marked::NONE; MARKED],
                granules: Granules::NONE,
            })
        });
    }

    /// Whether generated code has tables to read.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn has_shadow(&self) -> bool {
        self.shadow.is_some()
    }

    /// The shadow for the MMU's state, brought to this table's epoch and to
    /// `topology` first: what a fill is made into and a plan is taken from.
    ///
    /// A flush empties the table where it stands, so generated code that
    /// holds its address reads nothing stale: with translation on this is
    /// reached only from a walk, which no block makes, and with it off from
    /// an access a block brings to the core, where a moved address map
    /// costs the rest of that block its hits.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn shadow(
        &mut self,
        translating: bool,
        topology: u64,
    ) -> Option<&mut rsemu_jit::Tlb> {
        let shadow = self.shadow.as_deref_mut()?;
        // Whatever this empties or fills, a stretch noted from what was
        // there is not said of it; and a run's first call here is where the
        // notes of the run before it end (`Marked`).
        shadow.marked = [Marked::NONE; MARKED];
        Some(if translating {
            shadow.paged.sync(rsemu_jit::Epoch {
                topology,
                translation: self.epoch,
            });
            &mut shadow.paged
        } else {
            shadow.flat.sync(rsemu_jit::Epoch {
                topology,
                translation: 0,
            });
            &mut shadow.flat
        })
    }

    /// Whether the shadow for the MMU's state can hold a page at all. With
    /// translation on it holds one only once every kibibyte of some
    /// four-kibibyte page has been walked since the last invalidation; a
    /// guest that has not done that yet is spared the probe that would
    /// miss ahead of every access.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn shadow_holds(&self, translating: bool) -> bool {
        self.shadow
            .as_deref()
            .is_some_and(|shadow| !translating || shadow.paged_at == self.epoch)
    }

    /// The shadow for the MMU's state as it stands, untouched: for the
    /// bookkeeping of a store generated code has just made through it.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn shadow_in_use(&mut self, translating: bool) -> Option<&mut rsemu_jit::Tlb> {
        let shadow = self.shadow.as_deref_mut()?;
        Some(if translating {
            &mut shadow.paged
        } else {
            &mut shadow.flat
        })
    }

    /// Where a store of `bytes` bytes at `va` that generated code has just
    /// made landed, if it lies in a stretch already accounted for
    /// ([`Marked`]).
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn marked(&self, va: u32, bytes: u32) -> Option<u32> {
        let shadow = self.shadow.as_deref()?;
        let slot = &shadow.marked[(va >> 12) as usize % MARKED];
        // One comparison for both ends: an address below the stretch wraps
        // to more than any room there is.
        let at = va.wrapping_sub(slot.lo);
        (bytes <= slot.room && at <= slot.room - bytes).then(|| slot.pa.wrapping_add(at))
    }

    /// Note that the store generated code made at `va`, which landed at
    /// `pa`, has been marked in its RAM's dirty log: the unit of that log
    /// it begins in is, as `lookup` says the RAM around a physical address
    /// is laid out ([`Granules`]). `topology` is the address map's
    /// generation, which the caller has seen to be the one the shadow entry
    /// was filled under.
    ///
    /// The stretch kept is that unit, cut to the four-kibibyte page the
    /// shadow entry answers for.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    pub(super) fn mark(
        &mut self,
        va: u32,
        pa: u32,
        topology: u64,
        lookup: impl FnOnce(u32) -> Option<Granules>,
    ) {
        let Some(shadow) = self.shadow.as_deref_mut() else {
            return;
        };
        let mut ram = shadow.granules;
        if ram.generation != topology || pa < ram.from || pa >= ram.to {
            let Some(found) = lookup(pa) else {
                return;
            };
            shadow.granules = found;
            ram = found;
        }
        if ram.bits == 0 {
            return;
        }
        let (pa, from) = (i64::from(pa), i64::from(ram.from));
        // A unit larger than the address space is cut to it: a part of a
        // unit is within one.
        let unit = 1i64 << ram.bits.min(32);
        // The unit of the log the store begins in, as physical addresses
        // (it may begin below the first of them).
        let start = pa - ((ram.base.wrapping_add((pa - from) as u64)) & (unit as u64 - 1)) as i64;
        let page = pa & !0xfff;
        // Cut to the page the shadow entry answers for, which lies within
        // the mapping (`engine::serves`).
        let lo = start.max(page);
        let hi = (start + unit).min(page + 0x1000);
        shadow.marked[(va >> 12) as usize % MARKED] = Marked {
            lo: va.wrapping_sub((pa - lo) as u32),
            room: (hi - lo) as u32,
            pa: lo as u32,
        };
    }

    /// Count a hit generated code took in this table's place.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    pub(super) fn count_hit(&mut self) {
        self.hits += 1;
    }

    /// Whether the four kibibytes of the four-kibibyte page holding `va`
    /// are all resident for `kind` at this privilege, and map in order to
    /// the four-kibibyte frame holding `pa`: what an entry of the paged
    /// shadow says of its page ([`Shadow`]).
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    pub(super) fn uniform(&self, kind: AccessKind, va: Va, privileged: bool, pa: Pa) -> bool {
        let first = (va.0 >> TLB_PAGE_BITS) & !3;
        let frame = pa.0 & !0xfff;
        (0..4).all(|k| {
            let page = first + k;
            let slot = &self.slots[kind.slot()][(page as usize) & (TLB_ENTRIES - 1)];
            slot.valid
                && slot.tag == self.tag(page, privileged)
                && slot.base == frame + (k << TLB_PAGE_BITS)
        })
    }

    /// Note, in the shadow, that the page holding `va` is one generated
    /// code may serve `kind` accesses to — or that it is not, so that the
    /// question is not asked again until something changes. `pa` is where
    /// `va` maps.
    ///
    /// `served` is asked, only where a page is about to be entered, whether
    /// the core's own blocks make this kind of access at `pa` themselves:
    /// `rsemu-jit`'s table admits a little more than they do (memory behind
    /// a filter that publishes itself clear), and generated code is given
    /// nothing a block's own access is not.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    pub(super) fn shadow_fill(
        &mut self,
        kind: AccessKind,
        va: Va,
        pa: Pa,
        ctx: rsemu_jit::Context,
        topology: u64,
        served: impl FnOnce() -> bool,
    ) {
        let set = match kind {
            AccessKind::Fetch => return,
            AccessKind::Read => rsemu_ir::AccessKind::Load,
            AccessKind::Write => rsemu_ir::AccessKind::Store,
        };
        let va64 = u64::from(va.0);
        let pa64 = u64::from(pa.0);
        if ctx.translating {
            // Asked where a kibibyte has just become resident, its slot in
            // the shadow emptied by the insert: the page is entered if that
            // made it whole, and left empty otherwise.
            if !self.uniform(kind, va, ctx.level != 0, pa) || !served() {
                return;
            }
            let epoch = self.epoch;
            if self
                .shadow(true, topology)
                .is_some_and(|shadow| shadow.fill_cacheable(set, va64, pa64, ctx))
                && let Some(shadow) = self.shadow.as_deref_mut()
            {
                shadow.paged_at = epoch;
            }
        } else if let Some(shadow) = self.shadow(false, topology)
            && !shadow.caches(set, va64, ctx)
        {
            // Plain RAM over the whole page, or remembered as not, so that
            // the address map is asked once a page.
            if served() {
                shadow.fill(set, va64, pa64, ctx);
            } else {
                shadow.refuse(set, va64, ctx);
            }
        }
    }

    /// Take from the paged shadow the page a kibibyte belongs to — the one
    /// in slot `index` of the set numbered `kind` ([`AccessKind::slot`]) —
    /// because that kibibyte is being replaced. For accesses of that kind
    /// only: what the page is to the other kind stands on that kind's own
    /// four kibibytes, which this leaves alone.
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    #[inline]
    fn unshadow(&mut self, kind: usize, index: usize) {
        let set = match kind {
            1 => rsemu_ir::AccessKind::Load,
            2 => rsemu_ir::AccessKind::Store,
            // Generated code fetches nothing through the shadow.
            _ => return,
        };
        if let Some(shadow) = self.shadow.as_deref_mut() {
            // The slot is given to a page that is not generated code's:
            // the one whose number is the slot's, as nobody's in particular.
            // Whatever page was there is gone, and that is all that is
            // asked.
            let nobody = rsemu_jit::Context {
                level: 0,
                translating: true,
            };
            shadow
                .paged
                .refuse(set, ((index >> 2) as u64) << 12, nobody);
        }
    }

    /// What [`insert`](Tlb::insert) for this page is about to overwrite.
    pub(super) fn replaced_by(&self, kind: AccessKind, va: Va) -> Replaced {
        let page = va.0 >> TLB_PAGE_BITS;
        let (kind, index) = (kind.slot(), (page as usize) & (TLB_ENTRIES - 1));
        Replaced {
            kind,
            index,
            entry: self.slots[kind][index],
        }
    }

    /// Undo an [`insert`](Tlb::insert): the slot is what it was, so the
    /// walk that filled it is made again — and charged again — by the next
    /// access to the page. An entry from before an invalidation comes back
    /// as stale as it was.
    pub(super) fn put_back(&mut self, replaced: Replaced) {
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        self.unshadow(replaced.kind, replaced.index);
        self.slots[replaced.kind][replaced.index] = replaced.entry;
    }

    /// Record a translation a walk just produced.
    #[inline]
    pub fn insert(&mut self, kind: AccessKind, va: Va, privileged: bool, pa: Pa) {
        let page = va.0 >> TLB_PAGE_BITS;
        let tag = self.tag(page, privileged);
        // Whatever the shadow said of the page this slot was part of, or of
        // the page it becomes part of, was said of other contents.
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        self.unshadow(kind.slot(), (page as usize) & (TLB_ENTRIES - 1));
        self.slots[kind.slot()][(page as usize) & (TLB_ENTRIES - 1)] = Entry {
            tag,
            base: pa.0 & !((1 << TLB_PAGE_BITS) - 1),
            valid: true,
        };
    }
}

#[cfg(test)]
mod tests;
