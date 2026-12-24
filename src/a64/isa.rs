//! The A64 instruction set, described **once**.
//!
//! CLAUDE.md forbids writing an instruction table twice — once for decode and
//! once for disassembly — because the two then drift, and the disassembler is
//! not a side project: gdb and the monitor both need it (`ROADMAP.md` §6). So
//! this file holds one declarative table, [`TABLE`], and both consumers read
//! it and nothing else:
//!
//! * [`decode`], which the interpreter calls;
//! * [`super::disasm`], which knows no opcode at all — every mnemonic comes
//!   from [`Op::mnemonic`] and every operand layout from [`Fmt`].
//!
//! Adding an instruction is one line here and no edit anywhere else.
//!
//! # The suffixes the mnemonic column does not carry
//!
//! A64 spells some things in bits that a *row* cannot: the condition on
//! `B.<cond>`, and the acquire/release ordering and the width letter on the
//! LSE atomics (`LDADD`/`LDADDA`/`LDADDALB`/`LDADDLH`). Writing sixteen rows
//! for `B.cond` and sixteen for every atomic would be a table describing the
//! encoding rather than the instruction set. So the rule is stated once:
//! **a format may own a suffix**, and [`Fmt::suffix_kind`] says which. The
//! disassembler asks the format; nothing else in the crate spells a mnemonic.
//!
//! The order within one is part of what the format owns, and it is not
//! obvious: the width goes *after* the ordering, so `CASALB` and never
//! `CASBAL`. A table that had put the letter in the mnemonic column would have
//! had no way to say so.
//!
//! # Why loads and stores have one row per mnemonic but few shapes
//!
//! `LDRB`, `LDRSB`, `LDRH`, `LDR` and `STR` differ only in the `size` and
//! `opc` fields of one encoding, and the mapping from those two fields to
//! *what the access does* is a rule the architecture states once. So each
//! spelling gets its own row — the table names every instruction, and `PRFM`
//! and the unallocated `size:opc` pairs are visible as present and absent —
//! while the interpreter reads the access shape out of the encoding with
//! [`ls_access`] instead of matching a hundred variants. One description, two
//! readers, still.
//!
//! # Why there is no cycle column
//!
//! The same reason as every other core here: a cycle is charged *because* an
//! access happened. Arm does not architecturally define instruction timing —
//! it is a property of a particular implementation's pipeline — so a cycle
//! table would be invention.
//!
//! # Sources
//!
//! *Arm Architecture Reference Manual for A-profile architecture* (DDI 0487),
//! chapter C4 "A64 Instruction Set Encoding" for every `(mask, bits)` pair
//! here, C6 for the operand syntax, and the `DecodeBitMasks`, `AddWithCarry`
//! and `ConditionHolds` pseudocode in the shared-pseudocode chapter. No
//! emulator source of any licence was consulted (`ROADMAP.md` §1).

use ::core::fmt;
use ::core::sync::atomic::{AtomicU64, Ordering};

/// Extract bits `hi..=lo` of `word`.
///
/// Written to stay correct at `hi == 31, lo == 0`, where the obvious
/// `(1 << (hi - lo + 1)) - 1` overflows.
#[inline]
#[must_use]
pub const fn field(word: u32, hi: u32, lo: u32) -> u32 {
    (word >> lo) & (u32::MAX >> (31 - (hi - lo)))
}

/// Whether a word is `DC CVAP, Xt` or `DC CVADP, Xt` (`SYS #3, C7, C12, #1`
/// and `SYS #3, C7, C13, #1`): the clean-to-persistence operations of
/// FEAT_DPB and FEAT_DPB2, which are unallocated `SYS` encodings on a part
/// without the feature rather than cache operations to retire.
#[must_use]
pub const fn is_persistent_clean(word: u32) -> bool {
    word & 0xffff_fee0 == 0xd50b_7c20
}

/// Whether bit `n` of `word` is set.
#[inline]
#[must_use]
pub const fn bit(word: u32, n: u32) -> bool {
    word & (1 << n) != 0
}

// ---------------------------------------------------------------------------
// Condition codes
// ---------------------------------------------------------------------------

/// The four-bit condition field (DDI 0487 C1.2.4).
///
/// A `#[repr(transparent)]` newtype with `pub const` variants rather than an
/// enum: all sixteen values are meaningful, so exhaustiveness buys nothing
/// (CLAUDE.md, "Type conventions").
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cond(pub u8);

impl Cond {
    /// Equal — `Z` set.
    pub const EQ: Cond = Cond(0x0);
    /// Not equal — `Z` clear.
    pub const NE: Cond = Cond(0x1);
    /// Carry set; unsigned higher or same.
    pub const CS: Cond = Cond(0x2);
    /// Carry clear; unsigned lower.
    pub const CC: Cond = Cond(0x3);
    /// Minus, negative.
    pub const MI: Cond = Cond(0x4);
    /// Plus, positive or zero.
    pub const PL: Cond = Cond(0x5);
    /// Overflow set.
    pub const VS: Cond = Cond(0x6);
    /// Overflow clear.
    pub const VC: Cond = Cond(0x7);
    /// Unsigned higher.
    pub const HI: Cond = Cond(0x8);
    /// Unsigned lower or same.
    pub const LS: Cond = Cond(0x9);
    /// Signed greater than or equal.
    pub const GE: Cond = Cond(0xa);
    /// Signed less than.
    pub const LT: Cond = Cond(0xb);
    /// Signed greater than.
    pub const GT: Cond = Cond(0xc);
    /// Signed less than or equal.
    pub const LE: Cond = Cond(0xd);
    /// Always.
    pub const AL: Cond = Cond(0xe);
    /// Always, in the encoding `B.cond` may not use. Spelled `NV`, and it
    /// behaves as *always* rather than as never — the name is a leftover.
    pub const NV: Cond = Cond(0xf);

    /// The assembler spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self.0 & 0xf {
            0x0 => "eq",
            0x1 => "ne",
            0x2 => "cs",
            0x3 => "cc",
            0x4 => "mi",
            0x5 => "pl",
            0x6 => "vs",
            0x7 => "vc",
            0x8 => "hi",
            0x9 => "ls",
            0xa => "ge",
            0xb => "lt",
            0xc => "gt",
            0xd => "le",
            0xe => "al",
            _ => "nv",
        }
    }

    /// Whether this condition holds for the given `NZCV`.
    ///
    /// DDI 0487 `ConditionHolds`: the top three bits select the test and the
    /// bottom bit inverts it — except at `0b1111`, where inverting *always*
    /// would give *never*, and the architecture says it does not.
    #[must_use]
    pub const fn holds(self, nzcv: Nzcv) -> bool {
        let (n, z, c, v) = (nzcv.n(), nzcv.z(), nzcv.c(), nzcv.v());
        let base = match (self.0 >> 1) & 7 {
            0 => z,
            1 => c,
            2 => n,
            3 => v,
            4 => c && !z,
            5 => n == v,
            6 => n == v && !z,
            _ => true,
        };
        if self.0 & 1 == 1 && self.0 & 0xf != 0xf {
            !base
        } else {
            base
        }
    }
}

impl fmt::Display for Cond {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The four condition flags, held in the top nibble the way `NZCV` and
/// `SPSR_EL1` hold them.
///
/// A newtype rather than four `bool`s because that is how the guest sees them:
/// `MRS x0, NZCV` reads this word, `MSR NZCV, x0` writes it, and every
/// exception entry copies it into `SPSR_EL1` bits 31:28 unchanged.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Nzcv(pub u32);

impl Nzcv {
    /// Negative.
    pub const N: u32 = 1 << 31;
    /// Zero.
    pub const Z: u32 = 1 << 30;
    /// Carry.
    pub const C: u32 = 1 << 29;
    /// Overflow.
    pub const V: u32 = 1 << 28;

    /// Build one from four booleans.
    #[must_use]
    pub const fn new(n: bool, z: bool, c: bool, v: bool) -> Nzcv {
        let mut bits = 0;
        if n {
            bits |= Nzcv::N;
        }
        if z {
            bits |= Nzcv::Z;
        }
        if c {
            bits |= Nzcv::C;
        }
        if v {
            bits |= Nzcv::V;
        }
        Nzcv(bits)
    }

    /// Build one from the low nibble, which is how `CCMP`'s immediate spells
    /// the flags it forces.
    #[must_use]
    pub const fn from_nibble(nibble: u32) -> Nzcv {
        Nzcv((nibble & 0xf) << 28)
    }

    /// Negative.
    #[must_use]
    pub const fn n(self) -> bool {
        self.0 & Nzcv::N != 0
    }

    /// Zero.
    #[must_use]
    pub const fn z(self) -> bool {
        self.0 & Nzcv::Z != 0
    }

    /// Carry.
    #[must_use]
    pub const fn c(self) -> bool {
        self.0 & Nzcv::C != 0
    }

    /// Overflow.
    #[must_use]
    pub const fn v(self) -> bool {
        self.0 & Nzcv::V != 0
    }
}

impl fmt::Display for Nzcv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let flag = |set, c| if set { c } else { '-' };
        write!(
            f,
            "{}{}{}{}",
            flag(self.n(), 'N'),
            flag(self.z(), 'Z'),
            flag(self.c(), 'C'),
            flag(self.v(), 'V')
        )
    }
}

// ---------------------------------------------------------------------------
// The extension lattice
// ---------------------------------------------------------------------------

/// Which architectural feature an encoding needs.
///
/// `ROADMAP.md` §6.1.1: Arm's versions are a lattice of independently optional
/// extensions, not a chain, so an encoding names *the feature it needs* rather
/// than a version number to compare against. An instruction whose feature the
/// configured part lacks must not decode — a guest probes for `FEAT_LSE` by
/// executing `CAS` and catching the `UNDEF`, and a core that executed it
/// anyway would be reporting a CPU it is not.
///
/// `#[non_exhaustive]` for the reason [`Features`] is: each extension the
/// core learns adds a variant, and a `match` outside this crate needs an arm
/// for the ones it has not heard of yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Feat {
    /// Armv8.0-A: present on every A64 part there is.
    Base,
    /// `FEAT_LSE` — the large-system atomics (`CAS`, `SWP`, `LD<op>`),
    /// optional in Armv8.0 and mandatory from Armv8.1.
    Lse,
    /// `FEAT_CRC32` — the CRC-32 accelerators, optional in Armv8.0 and
    /// mandatory from Armv8.1.
    Crc32,
    /// `FEAT_FP` — scalar floating point: the SIMD&FP register file and the
    /// `F*` instructions. OPTIONAL in Armv8.0-A, and present on every part
    /// anybody ships — but optional is optional, and a guest probes for it by
    /// reading `ID_AA64PFR0_EL1.FP` and by taking the `CPACR_EL1` trap.
    Fp,
    /// `FEAT_AdvSIMD` — the *vector* instructions, sharing the register file
    /// and the `CPACR_EL1` trap with [`Feat::Fp`] but not the encodings.
    ///
    /// A separate variant rather than folded into `Fp` because a row must say
    /// what it needs, and these are two `ID_AA64PFR0_EL1` fields. DDI 0487
    /// then requires the two fields to hold the *same* value — so the two
    /// flags move together on every named part, and
    /// `every_part_agrees_about_fp_and_advsimd` is what stops them drifting.
    AdvSimd,
    /// `FEAT_PAuth` — pointer authentication: the `PAC*`, `AUT*` and `XPAC*`
    /// instructions, `PACGA`, and the combined branches and loads that
    /// authenticate as they go (`BRAA`, `RETAA`, `LDRAA`).
    ///
    /// A part with it implements `FEAT_PAuth2`, `FEAT_FPAC` and
    /// `FEAT_FPACCOMBINE` as well, with the QARMA5 algorithm
    /// (`ID_AA64ISAR1_EL1.APA == 0b0101`): see [`super::pac`] for why those
    /// travel together here.
    ///
    /// The `HINT`-space forms (`PACIASP`, `AUTIBSP`, `XPACLRI`, ...) are rows
    /// needing this too, and a part *without* it still executes them: they
    /// fall through to the catch-all [`Op::Hint`] row and retire as `NOP`,
    /// which is DDI 0487's `EndOfDecode(Decode_NOP)` for those encodings.
    PAuth,
    /// `FEAT_AES` — the AES round instructions `AESE`, `AESD`, `AESMC` and
    /// `AESIMC` (DDI 0487 C7.2 "AESD" and its neighbours).
    /// OPTIONAL from Armv8.0-A, and reported in `ID_AA64ISAR0_EL1.AES`.
    Aes,
    /// `FEAT_PMULL` — `PMULL`/`PMULL2` on 64-bit elements, a 64-by-64
    /// carry-less multiply into 128 bits (DDI 0487 C7.2 "PMULL, PMULL2").
    ///
    /// The 8-bit form is Armv8.0 Advanced SIMD and needs only
    /// [`Feat::AdvSimd`]. `ID_AA64ISAR0_EL1.AES` has one value meaning AES
    /// *and* this, and none meaning this without AES, so a set with `pmull` and
    /// not `aes` decodes the instruction and reports neither — see
    /// [`Features::id_aa64isar0`].
    Pmull,
    /// `FEAT_SHA1` — `SHA1C`, `SHA1P`, `SHA1M`, `SHA1H`, `SHA1SU0` and
    /// `SHA1SU1`, reported in `ID_AA64ISAR0_EL1.SHA1`.
    Sha1,
    /// `FEAT_SHA256` — `SHA256H`, `SHA256H2`, `SHA256SU0` and
    /// `SHA256SU1`, reported in `ID_AA64ISAR0_EL1.SHA2`.
    Sha256,
    /// `FEAT_SHA512` — `SHA512H`, `SHA512H2`, `SHA512SU0` and
    /// `SHA512SU1`, reported as `ID_AA64ISAR0_EL1.SHA2 == 0b0010`, which also
    /// means [`Feat::Sha256`].
    Sha512,
    /// `FEAT_SHA3` — `EOR3`, `RAX1`, `XAR` and `BCAX`, the Keccak helpers,
    /// reported in `ID_AA64ISAR0_EL1.SHA3`.
    Sha3,
    /// `FEAT_RDM` — `SQRDMLAH` and `SQRDMLSH`, vector, scalar and by element.
    /// Mandatory from Armv8.1 where Advanced SIMD is implemented; reported in
    /// `ID_AA64ISAR0_EL1.RDM`.
    Rdm,
    /// `FEAT_DotProd` — `SDOT` and `UDOT`, vector and by element, reported in
    /// `ID_AA64ISAR0_EL1.DP`.
    DotProd,
    /// `FEAT_LRCPC` — `LDAPR`, `LDAPRB`, `LDAPRH`: load-acquire with the weaker
    /// RCpc ordering, reported as `ID_AA64ISAR1_EL1.LRCPC == 0b0001`.
    Lrcpc,
    /// `FEAT_LRCPC2` — `LDAPUR*` and `STLUR*`, the RCpc accesses with an
    /// unscaled immediate offset, reported as `ID_AA64ISAR1_EL1.LRCPC == 0b0010`,
    /// which also means [`Feat::Lrcpc`].
    Lrcpc2,
    /// `FEAT_FlagM` — `CFINV`, `RMIF`, `SETF8` and `SETF16`, reported as
    /// `ID_AA64ISAR0_EL1.TS == 0b0001`.
    FlagM,
    /// `FEAT_FlagM2` — `AXFLAG` and `XAFLAG`, converting between the Arm and an
    /// external floating-point comparison format. Reported as
    /// `ID_AA64ISAR0_EL1.TS == 0b0010`, which also means [`Feat::FlagM`].
    FlagM2,
    /// `FEAT_SB` — the `SB` speculation barrier, reported in
    /// `ID_AA64ISAR1_EL1.SB`.
    Sb,
    /// `FEAT_DPB` — `DC CVAP`, clean to the point of persistence, reported in
    /// `ID_AA64ISAR1_EL1.DPB`. Mandatory from Armv8.2.
    Dpb,
    /// `FEAT_JSCVT` — `FJCVTZS`, the JavaScript double-to-int32 conversion,
    /// reported in `ID_AA64ISAR1_EL1.JSCVT`.
    Jscvt,
    /// `FEAT_FRINTTS` — `FRINT32Z`, `FRINT32X`, `FRINT64Z`, `FRINT64X`, scalar
    /// and vector: round to an integral value that fits a 32- or 64-bit integer.
    /// Reported in `ID_AA64ISAR1_EL1.FRINTTS`.
    FrintTs,
    /// `FEAT_FCMA` — `FCMLA` (vector and by element) and `FCADD`, the complex
    /// multiply-accumulate and add with rotation, reported in
    /// `ID_AA64ISAR1_EL1.FCMA`. Their half-precision forms also need
    /// `FEAT_FP16`.
    Fcma,
    /// `FEAT_I8MM` — `SMMLA`, `UMMLA`, `USMMLA`, the 8-bit integer matrix
    /// multiply-accumulates, and the mixed-sign dot products `USDOT` and
    /// `SUDOT`. Reported in `ID_AA64ISAR1_EL1.I8MM`.
    I8mm,
    /// `FEAT_FP16` — half-precision floating-point *arithmetic*, scalar and
    /// vector, reported as `ID_AA64PFR0_EL1.FP` and `.AdvSIMD` `0b0001`.
    ///
    /// The scalar forms share their encodings with single and double
    /// precision (`ftype == 0b11`), so they stay [`Feat::Fp`] rows and the
    /// interpreter asks this feature when it meets the half `ftype`. This
    /// variant tags the encodings only half precision has: the Advanced SIMD
    /// "FP16" groups, the half-precision by-element forms and `FMOV
    /// Vd.<T>, #imm` on halfwords.
    Fp16,
    /// `FEAT_FHM` — `FMLAL`, `FMLAL2`, `FMLSL`, `FMLSL2`: half-precision
    /// products accumulated into single precision. Reported in
    /// `ID_AA64ISAR0_EL1.FHM`; the architecture allows it only beside
    /// [`Feat::Fp16`].
    Fhm,
    /// `FEAT_BF16` — `BFDOT`, `BFMMLA`, `BFMLALB`/`BFMLALT`, `BFCVT`,
    /// `BFCVTN`/`BFCVTN2`. Reported in `ID_AA64ISAR1_EL1.BF16`.
    Bf16,
}

impl Feat {
    /// The name Arm gives the feature, as a machine file spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Feat::Base => "base",
            Feat::Lse => "lse",
            Feat::Crc32 => "crc32",
            Feat::Fp => "fp",
            Feat::AdvSimd => "advsimd",
            Feat::PAuth => "pauth",
            Feat::Aes => "aes",
            Feat::Pmull => "pmull",
            Feat::Sha1 => "sha1",
            Feat::Sha256 => "sha256",
            Feat::Sha512 => "sha512",
            Feat::Sha3 => "sha3",
            Feat::Rdm => "rdm",
            Feat::DotProd => "dotprod",
            Feat::Lrcpc => "lrcpc",
            Feat::Lrcpc2 => "lrcpc2",
            Feat::FlagM => "flagm",
            Feat::FlagM2 => "flagm2",
            Feat::Sb => "sb",
            Feat::Dpb => "dpb",
            Feat::Jscvt => "jscvt",
            Feat::FrintTs => "frintts",
            Feat::Fcma => "fcma",
            Feat::I8mm => "i8mm",
            Feat::Fp16 => "fp16",
            Feat::Fhm => "fhm",
            Feat::Bf16 => "bf16",
        }
    }

    /// Whether this feature's encodings are ones the `CPACR_EL1.FPEN` trap
    /// covers: scalar floating point, Advanced SIMD, and every extension
    /// whose instructions read or write the SIMD&FP register file (the
    /// cryptographic ones among them).
    ///
    /// The trap is on the *register file*, which all of these use, so the
    /// interpreter asks the table's own feature column rather than keeping a
    /// second list of which encodings touch `V0`–`V31`.
    #[inline]
    #[must_use]
    pub const fn is_simd_fp(self) -> bool {
        matches!(
            self,
            Feat::Fp
                | Feat::AdvSimd
                | Feat::Sha256
                | Feat::Sha1
                | Feat::Pmull
                | Feat::Aes
                | Feat::Sha512
                | Feat::Sha3
                | Feat::Rdm
                | Feat::DotProd
                | Feat::Jscvt
                | Feat::FrintTs
                | Feat::Fcma
                | Feat::I8mm
                | Feat::Fp16
                | Feat::Fhm
                | Feat::Bf16
        )
    }

    /// Whether this is one of the Armv8.x optional extensions the
    /// interpreter keeps in `exec::ext`, beside the base instruction set.
    ///
    /// Those rows are executed by their own module and never lifted: see
    /// [`Insn::is_extension`].
    #[inline]
    #[must_use]
    pub const fn is_extension(self) -> bool {
        !matches!(
            self,
            Feat::Base | Feat::Lse | Feat::Crc32 | Feat::Fp | Feat::AdvSimd | Feat::PAuth
        )
    }
}

/// Which optional features one core instance has.
///
/// Total and un-`cfg`'d on purpose (`ROADMAP.md` §6.1.1): the fields exist in
/// every build, so this is one type with one shape and a downstream crate
/// naming a preset gets a construction error rather than a struct that changes
/// underneath it.
///
/// Deliberately **not** `PartialOrd`: `features >= X` is exactly the bug a
/// lattice exists to prevent, and the x86 core's `Variant` omits `Ord` for the
/// same reason.
///
/// # Building one outside this crate
///
/// `#[non_exhaustive]`, because every optional extension this core learns is
/// a new field, and a struct literal naming all of them would stop compiling
/// each time one is added. So a crate outside this one cannot write
/// `Features { .. }` at all — not even with `..Features::NONE`, which Rust
/// refuses for a non-exhaustive struct. It reads the fields freely, and it
/// builds a set by starting from [`Features::NONE`] or [`Features::ALL`] (or a
/// named part's `Config::features`) and assigning the fields it wants:
///
/// ```
/// # #[cfg(feature = "cpu-arm-a64")] {
/// use rsemu_cpu_arm::a64::isa::Features;
/// let mut f = Features::NONE;
/// f.fp = true;
/// f.advsimd = true;
/// assert!(f.fp && !f.lse);
/// # }
/// ```
///
/// A field nobody assigns keeps the value of the set it started from, which
/// is what makes that spelling survive the next field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[non_exhaustive]
pub struct Features {
    /// `FEAT_LSE`, the large-system atomics.
    pub lse: bool,
    /// `FEAT_CRC32`, the CRC-32 accelerators.
    pub crc32: bool,
    /// `FEAT_FP`, scalar floating point and the SIMD&FP register file.
    pub fp: bool,
    /// `FEAT_AdvSIMD`, the vector instructions. DDI 0487 requires this to
    /// equal [`Features::fp`]; nothing here enforces it at construction,
    /// because `Features` is a plain description — the *parts* keep them
    /// together and a test says so.
    pub advsimd: bool,
    /// `FEAT_PAuth`, with `FEAT_PAuth2`, `FEAT_FPAC` and `FEAT_FPACCOMBINE`
    /// (see [`Feat::PAuth`]).
    pub pauth: bool,
    /// `FEAT_AES`, the AES round instructions.
    pub aes: bool,
    /// `FEAT_PMULL`, the 64-bit polynomial multiply. Reported only together
    /// with [`Features::aes`], because the ID field has no encoding for it
    /// alone.
    pub pmull: bool,
    /// `FEAT_SHA1`, the SHA-1 hash and schedule instructions.
    pub sha1: bool,
    /// `FEAT_SHA256`, the SHA-256 hash and schedule instructions.
    pub sha256: bool,
    /// `FEAT_SHA512`, the SHA-512 hash and schedule instructions. Reported only
    /// together with [`Features::sha256`]: the `SHA2` field's `0b0010` means both.
    pub sha512: bool,
    /// `FEAT_SHA3`, the Keccak helpers `EOR3`, `RAX1`, `XAR` and `BCAX`.
    pub sha3: bool,
    /// `FEAT_RDM`, the rounding doubling multiply-accumulates.
    pub rdm: bool,
    /// `FEAT_DotProd`, the 8-bit dot products.
    pub dotprod: bool,
    /// `FEAT_LRCPC`, the RCpc load-acquire `LDAPR`.
    pub lrcpc: bool,
    /// `FEAT_LRCPC2`, `LDAPUR` and `STLUR`. Reported only together with
    /// [`Features::lrcpc`]: the field's `0b0010` means both.
    pub lrcpc2: bool,
    /// `FEAT_FlagM`, the condition-flag manipulation instructions.
    pub flagm: bool,
    /// `FEAT_FlagM2`, `AXFLAG` and `XAFLAG`. Reported only together with
    /// [`Features::flagm`].
    pub flagm2: bool,
    /// `FEAT_SB`, the speculation barrier.
    pub sb: bool,
    /// `FEAT_DPB`, `DC CVAP`.
    pub dpb: bool,
    /// `FEAT_JSCVT`, `FJCVTZS`.
    pub jscvt: bool,
    /// `FEAT_FRINTTS`, the `FRINT32*`/`FRINT64*` roundings.
    pub frintts: bool,
    /// `FEAT_FCMA`, `FCMLA` and `FCADD`.
    pub fcma: bool,
    /// `FEAT_I8MM`, the 8-bit integer matrix multiplies and mixed-sign dot
    /// products.
    pub i8mm: bool,
    /// `FEAT_FP16`, half-precision arithmetic.
    pub fp16: bool,
    /// `FEAT_FHM`, the widening half-precision multiply-accumulates. Needs
    /// [`Features::fp16`] beside it, as the architecture does.
    pub fhm: bool,
    /// `FEAT_BF16`, the BFloat16 dot products, matrix multiply and
    /// conversions.
    pub bf16: bool,
}

impl Features {
    /// No optional feature at all: a bare Armv8.0-A part.
    pub const NONE: Features = Features {
        lse: false,
        crc32: false,
        fp: false,
        advsimd: false,
        pauth: false,
        aes: false,
        pmull: false,
        sha1: false,
        sha256: false,
        sha512: false,
        sha3: false,
        rdm: false,
        dotprod: false,
        lrcpc: false,
        lrcpc2: false,
        flagm: false,
        flagm2: false,
        sb: false,
        dpb: false,
        jscvt: false,
        frintts: false,
        fcma: false,
        i8mm: false,
        fp16: false,
        fhm: false,
        bf16: false,
    };

    /// Everything this core implements.
    pub const ALL: Features = Features {
        lse: true,
        crc32: true,
        fp: true,
        advsimd: true,
        pauth: true,
        aes: true,
        pmull: true,
        sha1: true,
        sha256: true,
        sha512: true,
        sha3: true,
        rdm: true,
        dotprod: true,
        lrcpc: true,
        lrcpc2: true,
        flagm: true,
        flagm2: true,
        sb: true,
        dpb: true,
        jscvt: true,
        frintts: true,
        fcma: true,
        i8mm: true,
        fp16: true,
        fhm: true,
        bf16: true,
    };

    /// One bit per flag, for [`decode`]'s memo and the lifter's block key
    /// (`lift::key`) to key on. At most [`MEMO_FEATURE_BITS`] of them; a
    /// const assertion beside the memo holds that.
    ///
    /// **Every field belongs here.** Both keys are only as complete as this
    /// word: a flag left out lets a memo or a block cache answer one part with
    /// another's decode.
    #[inline]
    pub(crate) const fn bits(self) -> u64 {
        (self.lse as u64)
            | ((self.crc32 as u64) << 1)
            | ((self.fp as u64) << 2)
            | ((self.advsimd as u64) << 3)
            | ((self.pauth as u64) << 4)
            | ((self.aes as u64) << 5)
            | ((self.pmull as u64) << 6)
            | ((self.sha1 as u64) << 7)
            | ((self.sha256 as u64) << 8)
            | ((self.sha512 as u64) << 9)
            | ((self.sha3 as u64) << 10)
            | ((self.rdm as u64) << 11)
            | ((self.dotprod as u64) << 12)
            | ((self.lrcpc as u64) << 13)
            | ((self.lrcpc2 as u64) << 14)
            | ((self.flagm as u64) << 15)
            | ((self.flagm2 as u64) << 16)
            | ((self.sb as u64) << 17)
            | ((self.dpb as u64) << 18)
            | ((self.jscvt as u64) << 19)
            | ((self.frintts as u64) << 20)
            | ((self.fcma as u64) << 21)
            | ((self.i8mm as u64) << 22)
            | ((self.fp16 as u64) << 23)
            | ((self.fhm as u64) << 24)
            | ((self.bf16 as u64) << 25)
    }

    /// Whether an encoding requiring `feat` may decode here.
    #[inline]
    #[must_use]
    pub const fn has(self, feat: Feat) -> bool {
        match feat {
            Feat::Base => true,
            Feat::Lse => self.lse,
            Feat::Crc32 => self.crc32,
            Feat::Fp => self.fp,
            Feat::AdvSimd => self.advsimd,
            Feat::PAuth => self.pauth,
            Feat::Aes => self.aes,
            Feat::Pmull => self.pmull,
            Feat::Sha1 => self.sha1,
            Feat::Sha256 => self.sha256,
            Feat::Sha512 => self.sha512,
            Feat::Sha3 => self.sha3,
            Feat::Rdm => self.rdm,
            Feat::DotProd => self.dotprod,
            Feat::Lrcpc => self.lrcpc,
            Feat::Lrcpc2 => self.lrcpc2,
            Feat::FlagM => self.flagm,
            Feat::FlagM2 => self.flagm2,
            Feat::Sb => self.sb,
            Feat::Dpb => self.dpb,
            Feat::Jscvt => self.jscvt,
            Feat::FrintTs => self.frintts,
            Feat::Fcma => self.fcma,
            Feat::I8mm => self.i8mm,
            Feat::Fp16 => self.fp16,
            Feat::Fhm => self.fhm,
            Feat::Bf16 => self.bf16,
        }
    }
}

/// The identification registers, built from the flags.
///
/// Here rather than on `Config` so the interpreter's `MRS` and the lifter's
/// constant are one function of one value: two copies of a register a guest
/// probes before every optional instruction would be two chances to tell it
/// something [`decode`] then refuses.
impl Features {
    /// `ID_AA64ISAR0_EL1`.
    ///
    /// DDI 0487 D19.2 "ID_AA64ISAR0_EL1", one four-bit field per feature
    /// group:
    ///
    /// ```text
    ///   [ 7: 4] AES     0b0001 FEAT_AES, 0b0010 FEAT_AES + FEAT_PMULL
    ///   [11: 8] SHA1    0b0001 FEAT_SHA1
    ///   [15:12] SHA2    0b0001 FEAT_SHA256, 0b0010 FEAT_SHA256 + FEAT_SHA512
    ///   [19:16] CRC32   0b0001
    ///   [23:20] Atomic  0b0010 FEAT_LSE
    ///   [31:28] RDM     0b0001 FEAT_RDM
    ///   [35:32] SHA3    0b0001 FEAT_SHA3
    ///   [47:44] DP      0b0001 FEAT_DotProd
    ///   [51:48] FHM     0b0001 FEAT_FHM
    ///   [55:52] TS      0b0001 FEAT_FlagM, 0b0010 FEAT_FlagM + FEAT_FlagM2
    /// ```
    ///
    /// A field whose encodings nest (`AES` and `SHA2` above) can only report
    /// the combinations it has values for: `pmull` without `aes` reports `0`,
    /// and `sha512` without `sha256` reports nothing for either.
    #[must_use]
    pub const fn id_aa64isar0(self) -> u64 {
        let mut value = 0u64;
        if self.aes {
            value |= if self.pmull { 2 } else { 1 } << 4;
        }
        if self.sha1 {
            value |= 1 << 8;
        }
        if self.sha256 {
            value |= if self.sha512 { 2 } else { 1 } << 12;
        }
        if self.rdm {
            value |= 1 << 28;
        }
        if self.sha3 {
            value |= 1 << 32;
        }
        if self.dotprod {
            value |= 1 << 44;
        }
        if self.fhm {
            value |= 1 << 48;
        }
        if self.flagm {
            value |= if self.flagm2 { 2 } else { 1 } << 52;
        }
        if self.crc32 {
            value |= 1 << 16;
        }
        if self.lse {
            value |= 2 << 20;
        }
        value
    }

    /// `ID_AA64ISAR1_EL1`.
    ///
    /// ```text
    ///   [27:24] GPA   = 0b0001  generic authentication with QARMA5 (PACGA)
    ///   [23:20] LRCPC = 0b0001  FEAT_LRCPC, 0b0010 FEAT_LRCPC + FEAT_LRCPC2
    ///   [ 7: 4] APA   = 0b0101  QARMA5, FEAT_PAuth2, FEAT_FPAC, FEAT_FPACCOMBINE
    ///   [ 3: 0] DPB   = 0b0001  FEAT_DPB
    ///   [15:12] JSCVT = 0b0001  FEAT_JSCVT
    ///   [19:16] FCMA  = 0b0001  FEAT_FCMA
    ///   [35:32] FRINTTS = 0b0001  FEAT_FRINTTS
    ///   [39:36] SB    = 0b0001  FEAT_SB
    ///   [55:52] I8MM  = 0b0001  FEAT_I8MM
    ///   [47:44] BF16  = 0b0001  FEAT_BF16 (0b0010 would add FEAT_EBF16)
    /// ```
    ///
    /// `Config::id_aa64isar1` has the pointer-authentication argument.
    #[must_use]
    pub const fn id_aa64isar1(self) -> u64 {
        let mut value = 0u64;
        if self.dpb {
            value |= 1;
        }
        if self.jscvt {
            value |= 1 << 12;
        }
        if self.fcma {
            value |= 1 << 16;
        }
        if self.frintts {
            value |= 1 << 32;
        }
        if self.i8mm {
            value |= 1 << 52;
        }
        if self.bf16 {
            value |= 1 << 44;
        }
        if self.sb {
            value |= 1 << 36;
        }
        if self.pauth {
            value |= (0b0001 << 24) | (0b0101 << 4);
        }
        if self.lrcpc {
            value |= if self.lrcpc2 { 2 } else { 1 } << 20;
        }
        value
    }
}

// ---------------------------------------------------------------------------
// Operand layouts
// ---------------------------------------------------------------------------

/// Which suffix a format spells out of the encoding rather than out of the
/// mnemonic column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Suffix {
    /// None: the mnemonic column is the whole mnemonic.
    None,
    /// `.<cond>`, from bits 3:0 — `B.EQ`.
    Cond,
    /// `A`, `L` or `AL` from the acquire and release bits of an LSE atomic —
    /// and the width letter after it, which is the same kind of thing.
    ///
    /// `CASB`/`CASH` and `LDADDB`/`LDADDH` spell their operand width in
    /// `size`, and the letter goes **after** the ordering: `CASALB`, not
    /// `CASBAL`. So the mnemonic column carries `cas` for all four widths and
    /// this suffix assembles the rest, exactly as [`Suffix::Wide`] assembles
    /// the `2`. A format that appended the letter before the ordering, or a
    /// row whose mnemonic column said `casb`, would print a mnemonic no
    /// assembler accepts.
    Order,
    /// `2`, from the `Q` bit of a widening or narrowing Advanced SIMD
    /// encoding — `XTN` against `XTN2`, `UMULL` against `UMULL2`.
    ///
    /// The third and last suffix a *format* owns. It is here for the same
    /// reason as the other two: writing `XTN` and `XTN2` as separate rows
    /// would be a table describing the encoding rather than the instruction
    /// set, and every one of these instructions would need doubling.
    Wide,
}

/// How an instruction's operands are laid out, and therefore how the
/// disassembler prints it and where the interpreter looks.
///
/// The `S` suffix on a name is the flag-setting form, and it is here rather
/// than in the mnemonic because it changes an *operand rule*: register 31
/// reads and writes the stack pointer in exactly the places DDI 0487 C1.2.5
/// lists, and `ADD`'s destination is one of them while `ADDS`'s is not.
/// Encoding that here is what stops the interpreter and the disassembler
/// disagreeing about whether `add x0, x31, #1` means `sp` or `xzr` — they ask
/// the same enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fmt {
    /// `Rd, #label` — `ADR`/`ADRP`.
    PcRel,
    /// `Rd|SP, Rn|SP, #imm{, lsl #12}`.
    AddSubImm,
    /// `Rd, Rn|SP, #imm{, lsl #12}` — the flag-setting form, whose `Rd` is
    /// `ZR`.
    AddSubImmS,
    /// `Rd|SP, Rn, #bitmask`.
    LogImm,
    /// `Rd, Rn, #bitmask` — `ANDS`, whose `Rd` is `ZR`.
    LogImmS,
    /// `Rd, #imm16{, lsl #shift}`.
    MoveWide,
    /// `Rd, Rn, #immr, #imms`.
    Bitfield,
    /// `Rd, Rn, Rm, #lsb`.
    Extr,
    /// `#label`, from a 26-bit displacement.
    BranchImm,
    /// `#label`, from a 19-bit displacement, with a condition suffix.
    CondBranch,
    /// `Rt, #label`.
    CmpBranch,
    /// `Rt, #bit, #label`.
    TestBranch,
    /// `Rn` — `BR`, `BLR`, `RET`.
    BranchReg,
    /// `Xn, Xm|SP` — `BRAA`, `BLRAB`: a branch that authenticates its
    /// target against a modifier register first.
    BranchRegPac,
    /// `Xd, Xn|SP` — `PACIA`, `AUTDB`: a pointer and its modifier.
    PacReg,
    /// `Xd` — `PACIZA`, `AUTDZB`, `XPACI`: a pointer alone, the modifier
    /// being zero or absent.
    PacZero,
    /// `Xd, Xn, Xm|SP` — `PACGA`.
    PacGa,
    /// `Xt, [Xn|SP{, #simm}]{!}` — `LDRAA`/`LDRAB`, whose ten-bit offset is
    /// scaled by eight and whose `W` bit chooses the pre-indexed form.
    LdStPac,
    /// No operands — `ERET`, `NOP`, `WFI`.
    NoOperands,
    /// `#imm16` — `SVC`, `BRK`.
    Exception,
    /// `<option>` — a barrier's shareability domain.
    Barrier,
    /// `<pstatefield>, #imm` — `MSR DAIFSet, #3`.
    PstateImm,
    /// `Rt, <sysreg>` — `MRS`.
    SysRead,
    /// `<sysreg>, Rt` — `MSR`, register form.
    SysWrite,
    /// `#op1, Cn, Cm, #op2, Rt` — `SYS`, and the `TLBI`/`DC`/`IC` aliases.
    SysOp,
    /// `Rt, #label` — a literal load.
    LoadLiteral,
    /// `Rt, [Rn|SP{, #pimm}]` — the scaled unsigned offset.
    LdStUImm,
    /// `Rt, [Rn|SP{, #simm}]` — `LDUR`/`STUR`.
    LdStUnscaled,
    /// `Rt, [Rn|SP{, #simm}]` — `LDTR`/`STTR`, the **unprivileged** forms.
    ///
    /// The same syntax and the same addressing arithmetic as
    /// [`Fmt::LdStUnscaled`], and a different *permission check*: executed at
    /// EL1 they are translated with EL0's permissions, which is how a kernel
    /// touches a user page and gets a fault rather than a privilege
    /// escalation. Its own format because that check is the whole of the
    /// difference and the interpreter has to see it.
    LdStUnpriv,
    /// `Rt, [Rn|SP], #simm` — post-indexed.
    LdStPost,
    /// `Rt, [Rn|SP, #simm]!` — pre-indexed.
    LdStPre,
    /// `Rt, [Rn|SP, Rm{, extend {#amount}}]`.
    LdStRegOff,
    /// `Rt, Rt2, [Rn|SP{, #imm}]`.
    LdStPairOff,
    /// `Rt, Rt2, [Rn|SP], #imm` — post-indexed.
    LdStPairPost,
    /// `Rt, Rt2, [Rn|SP, #imm]!` — pre-indexed.
    LdStPairPre,
    /// `Rt, [Rn|SP]` — `LDXR`, `LDAR`, `STLR`.
    LdStExclusive,
    /// `Ws, Rt, [Rn|SP]` — `STXR`, whose first operand is the status result.
    StoreExclusive,
    /// `Rt, Rt2, [Rn|SP]` — `LDXP`, the pair form.
    ///
    /// A format of its own rather than [`Fmt::LdStPairOff`] with a zero
    /// offset: the pair *exclusives* have no offset field at all, and bits
    /// 21:15 that a pair load spends on its immediate are the `o1` and `Rs`
    /// fields here.
    LoadExclusivePair,
    /// `Ws, Rt, Rt2, [Rn|SP]` — `STXP`.
    StoreExclusivePair,
    /// `Rs, Rt, [Rn|SP]` — an LSE atomic, with an ordering suffix.
    Atomic,
    /// `Rd|SP, Rn|SP, Rm{, extend {#amount}}`.
    AddSubExt,
    /// `Rd, Rn|SP, Rm{, extend {#amount}}` — the flag-setting form.
    AddSubExtS,
    /// `Rd, Rn, Rm{, shift #amount}`.
    ShiftedReg,
    /// `Rd, Rn, Rm` — `ADC`, `UDIV`, `SMULH`.
    ThreeReg,
    /// `Rn, Rm, #nzcv, cond`.
    CondCmpReg,
    /// `Rn, #imm5, #nzcv, cond`.
    CondCmpImm,
    /// `Rd, Rn, Rm, cond`.
    CondSel,
    /// `Rd, Rn, Rm, Ra`.
    FourReg,
    /// `Rd, Rn, Rm` where the accumulator is 32 bits wide and the destination
    /// is not — the `CRC32` shape.
    CrcReg,
    /// `Rd, Rn`.
    TwoReg,

    // -- Scalar floating point -------------------------------------------
    //
    // The SIMD&FP register file is a second register file with its own
    // widths, so these do not reuse the integer formats even where the
    // operand *count* matches: `reg()` and `vreg()` print different names,
    // and the interpreter reads different state.
    /// `<Vd>, <Vn>` at one precision — `FABS`, `FNEG`, `FSQRT`, `FRINT*`.
    FpOneSrc,
    /// `<Vd>, <Vn>` where the two differ — `FCVT`.
    FpCvt,
    /// `<Vd>, <Vn>, <Vm>` — `FADD` and its family.
    FpTwoSrc,
    /// `<Vd>, <Vn>, <Vm>, <Va>` — `FMADD` and its family.
    FpThreeSrc,
    /// `<Vn>, <Vm>` or `<Vn>, #0.0` — `FCMP`, `FCMPE`.
    FpCmp,
    /// `<Vn>, <Vm>, #nzcv, cond` — `FCCMP`, `FCCMPE`.
    FpCondCmp,
    /// `<Vd>, <Vn>, <Vm>, cond` — `FCSEL`.
    FpCondSel,
    /// `<Vd>, #imm` — `FMOV` with an eight-bit immediate.
    FpImm,
    /// A general register on one side and a SIMD&FP register on the other —
    /// `FCVTZS`, `SCVTF`, `FMOV` between the files.
    FpIntCvt,
    /// The same, with a fixed-point scale — `SCVTF <Sd>, <Wn>, #fbits`.
    FpFixCvt,
    /// `<Vt>, #label` — a SIMD&FP literal load.
    LoadFpLiteral,
    /// `<Vt>, [Rn|SP{, #pimm}]`.
    LdStFpUImm,
    /// `<Vt>, [Rn|SP{, #simm}]` — `LDUR`/`STUR` of a SIMD&FP register.
    LdStFpUnscaled,
    /// `<Vt>, [Rn|SP], #simm` — post-indexed.
    LdStFpPost,
    /// `<Vt>, [Rn|SP, #simm]!` — pre-indexed.
    LdStFpPre,
    /// `<Vt>, [Rn|SP, Rm{, extend {#amount}}]`.
    LdStFpRegOff,
    /// `<Vt>, <Vt2>, [Rn|SP{, #imm}]`.
    LdStFpPairOff,
    /// `<Vt>, <Vt2>, [Rn|SP], #imm` — post-indexed.
    LdStFpPairPost,
    /// `<Vt>, <Vt2>, [Rn|SP, #imm]!` — pre-indexed.
    LdStFpPairPre,

    // -- Advanced SIMD ---------------------------------------------------
    //
    // A vector operand is a register *and an arrangement* — `V0.4S` — and the
    // arrangement is spelled in bits the mnemonic does not carry (`size` and
    // `Q`). So these formats say which fields name the arrangement, exactly
    // as the scalar formats say which field names the precision, and
    // [`super::simd`] turns the fields into the letters. There is no
    // `Fmt::VecAny` with a runtime shape: a format that could not be printed
    // from the encoding alone would be a format the disassembler has to guess
    // at.
    /// `Vd.<T>, #imm8{, LSL #amount}` — the modified-immediate family
    /// (`MOVI`, `MVNI`, `ORR`, `BIC`, `FMOV`).
    VecModImm,
    /// `Vd.<T>, Vn.<Ts>[index]` — `DUP` from an element.
    VecDupElem,
    /// `Vd.<T>, Rn` — `DUP` from a general register.
    VecDupGen,
    /// `Rd, Vn.<Ts>[index]` — `UMOV`, `SMOV`.
    VecToGp,
    /// `Vd.<Ts>[index], Rn` — `INS` from a general register.
    VecInsGen,
    /// `Vd.<Ts>[index], Vn.<Ts>[index2]` — `INS` from an element.
    VecInsElem,
    /// `Vd.<T>, Vn.<T>, Vm.<T>` with the arrangement from `size`:`Q`.
    VecThreeSame,
    /// The same, with the arrangement from `sz`:`Q` — a floating-point
    /// three-same, where bit 23 selects the operation rather than the width.
    VecThreeSameFp,
    /// `Vd.<T>, Vn.<T>, Vm.<T>` where `<T>` is `8B` or `16B` whatever `size`
    /// says — the bitwise operations, which have no element width.
    VecThreeSameLog,
    /// `Vd.<T>, Vn.<T>` with the arrangement from `size`:`Q`.
    VecTwoMisc,
    /// The same, with the arrangement from `sz`:`Q`.
    VecTwoMiscFp,
    /// `Vd.<T>, Vn.<T>, #0` — an integer compare against zero.
    VecCmpZero,
    /// `Vd.<T>, Vn.<T>, #0.0` — a floating-point compare against zero.
    VecCmpZeroFp,
    /// `Vd.<Tb>, Vn.<Ta>` — a narrowing two-register operation, whose `Q`
    /// selects the top half of the destination rather than a wider source
    /// (`XTN`/`XTN2`, `FCVTN`/`FCVTN2`).
    VecNarrow,
    /// `Vd.<Ta>, Vn.<Tb>` — a widening two-register operation, whose `Q`
    /// selects the top half of the *source* (`FCVTL`/`FCVTL2`).
    VecWiden,
    /// `<V>d, Vn.<T>` — a reduction across the lanes.
    VecAcross,
    /// The same, with the arrangement from `sz`:`Q`.
    VecAcrossFp,
    /// `Vd.<T>, Vn.<T>, Vm.<T>, #index` — `EXT`.
    VecExt,
    /// `Vd.<Ta>, { Vn.16B .. }, Vm.<Ta>` — `TBL`, `TBX`.
    VecTable,
    /// `Vd.<T>, Vn.<T>, #shift` — a shift by an immediate, whose element
    /// width comes from `immh` rather than from a `size` field.
    VecShiftImm,
    /// `Vd.<Ta>, Vn.<Tb>, #shift` — a widening shift (`SSHLL`, `USHLL`).
    VecShiftLong,
    /// The same shape with the shift **implied**: `SHLL`/`SHLL2`, whose only
    /// legal amount is the source element's own width and which therefore
    /// reads it out of `size` rather than out of an immediate field.
    ///
    /// A format of its own rather than a row of [`Fmt::VecShiftLong`] because
    /// the two read different fields for the same operand: `SSHLL` takes the
    /// element width from `immh` and the amount from `immh`:`immb`, and this
    /// takes both from `size`.
    VecShiftLongFixed,
    /// `Vd.<Tb>, Vn.<Ta>, #shift` — a narrowing shift (`SHRN`).
    VecShiftNarrow,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.<Tb>` — a widening three-register operation
    /// (`UMULL`, `SADDL`).
    VecThreeDiff,
    /// `Vd.<Ta>, Vn.<Ta>, Vm.<Tb>` — the same with a wide first source
    /// (`UADDW`, `SSUBW`).
    VecThreeWide,
    /// `Vd.<Tb>, Vn.<Ta>, Vm.<Ta>` — a **narrowing** three-register operation
    /// (`ADDHN`, `RADDHN`, `SUBHN`, `RSUBHN`): both sources are twice the
    /// destination's width, and `Q` picks the half of the *destination* that
    /// is written, exactly as it does for [`Fmt::VecNarrow`].
    ///
    /// It shares an encoding group with [`Fmt::VecThreeDiff`] and reads the
    /// same `size` field, and it is a separate format because that field
    /// means the opposite thing: for `SADDL` it is the source width and for
    /// `ADDHN` the destination's.
    VecThreeNarrow,
    /// `Vd.<T>, Vn.<T>, Vm.<Ts>[index]` — an operation by a scalar element.
    VecByElem,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.<Ts>[index]` — a **widening** operation by a
    /// scalar element (`SMLAL`, `UMULL`, `SQDMULL` by element).
    ///
    /// `size` names the *source* width and `Q` the half of `Vn` that is read,
    /// as for [`Fmt::VecThreeDiff`]; the element is indexed exactly as for
    /// [`Fmt::VecByElem`]. A format of its own because the destination is one
    /// width wider than anything `size`:`Q` spells.
    VecByElemLong,
    /// `<V>d, <V>n, <V>m` — a scalar SIMD three-register operation, which is
    /// the lanewise rule applied to one lane and is why it is here rather
    /// than beside the scalar floating point.
    SimdScalarThree,
    /// `<V>d, <V>n` — a scalar SIMD two-register operation.
    SimdScalarTwo,
    /// `<V>d, <V>n, <V>m` where `<V>` is `B`, `H`, `S` or `D` from `size`.
    ///
    /// Separate from [`Fmt::SimdScalarThree`], whose rows pin `size` at `0b11`
    /// because the architecture gives those operations a doubleword form and
    /// nothing else. The saturating scalars have all four widths, and the
    /// width is in the encoding rather than in the row — which is exactly the
    /// distinction a format exists to carry.
    SimdScalarThreeSz,
    /// `<V>d, <V>n` with the width from `size`.
    SimdScalarTwoSz,
    /// `<V>d, <V>n` where `<V>` is `S` or `D` from `sz` — the scalar
    /// two-register-misc **floating-point** operations, of which this core
    /// has the integer conversions.
    ///
    /// Not the same thing as the `SCVTF Dd, Xn` in the scalar floating-point
    /// encoding, and that is the point: `SCVTF D0, D0` converts an integer
    /// held in a *vector* register and never touches a general one, which is
    /// what a compiler emits when the integer is already in `V0` — and is
    /// where a Lua interpreter's number conversion stops on a core that has
    /// only the general-register form.
    SimdScalarCvtFp,
    /// `<Vb>d, <Va>n` — a narrowing scalar, whose destination width is `size`
    /// and whose source is one width wider (`SQXTN B0, H1`).
    SimdScalarNarrow,
    /// `<Va>d, <Vb>n, <Vb>m` — a widening scalar, whose sources are `size`
    /// wide and whose destination is one wider (`SQDMULL S0, H1, H2`).
    SimdScalarDiff,
    /// `<V>d, <V>n, Vm.<Ts>[index]` — a scalar operation by an element
    /// (`SQDMULH H0, H1, V2.H[3]`), with the width from `size`.
    SimdScalarByElem,
    /// `<Va>d, <Vb>n, Vm.<Ts>[index]` — a **widening** scalar operation by an
    /// element (`SQDMULL S0, H1, V2.H[3]`): `size` is the source width and
    /// the destination is one wider.
    SimdScalarByElemLong,
    /// `<V>d, <V>n, Vm.<Ts>[index]` — a **floating-point** scalar operation
    /// by an element (`FMUL S0, S1, V2.S[3]`): the precision is `sz` and the
    /// index is `H:L` for a single, `H` for a double, as the vector
    /// floating-point by-element forms read it.
    SimdScalarByElemFp,
    /// `<V>d, <V>n, #shift` — a scalar shift by an immediate, whose width
    /// comes from `immh`.
    SimdScalarShift,
    /// `Dd, Dn, #shift` — a scalar shift by an immediate that the
    /// architecture gives a **doubleword and nothing else**.
    ///
    /// Separate from [`Fmt::SimdScalarShift`], which has four widths, for the
    /// same reason [`Fmt::SimdScalarThree`] is separate from
    /// [`Fmt::SimdScalarThreeSz`] — and here the width rule is in the *mask*:
    /// every row of this format pins `immh<3>`, so `SSHR B0, B1, #1` does not
    /// decode at all rather than decoding and being refused by a rule. The
    /// other difference is direction: these shift both ways, so the amount is
    /// `immh:immb - 64` for `SHL` and `SLI` and `128 - immh:immb` for the
    /// rest, which is what [`super::disasm`]'s `left_shift` decides.
    SimdScalarShiftD,
    /// `<Vb>d, <Va>n, #shift` — a narrowing scalar shift by an immediate.
    SimdScalarShiftNarrow,
    /// `<V>d, <V>n, #0` / `#0.0` — a scalar SIMD compare against zero.
    SimdScalarCmpZero,
    /// `<V>d, Vn.<T>` — a scalar SIMD pairwise reduction (`ADDP D0, V1.2D`).
    SimdScalarPair,
    /// `{ Vt.<T>, .. }, [Rn|SP]` — a structure load or store.
    LdStStruct,
    /// `{ Vt.<T>, .. }, [Rn|SP], <imm|Xm>` — post-indexed.
    LdStStructPost,
    /// `{ Vt.<Ts> }[index], [Rn|SP]` — a single-element structure access, and
    /// the replicating load.
    LdStStructSingle,
    /// The same, post-indexed.
    LdStStructSinglePost,

    // -- The Armv8.x optional extensions ---------------------------------
    //
    // The formats only these rows use. Their operands are printed by
    // `disasm::ext` and executed by `exec::ext`, both keyed off
    // [`Insn::is_extension`]; where an extension's operands have a shape a
    // base format already describes (`SQRDMLAH` is a three-same), its rows
    // use that format.
    /// `Vd.<T>, Vn.<T>` where `<T>` is fixed by the operation — `AESE`
    /// (`16B`), `SHA1SU1` (`4S`), `SHA512SU0` (`2D`).
    CryptoTwo,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.<Tb>` — `PMULL`/`PMULL2`, whose 64-bit form has
    /// a `1Q` destination no other instruction names.
    VecPmull,
    /// `Qd, Sn, Vm.4S` — `SHA1C`, `SHA1P`, `SHA1M`: the `abcd` state, the
    /// `e` word, and four schedule words.
    CryptoHashS,
    /// `Qd, Qn, Vm.<T>` — `SHA256H`, `SHA256H2` (`4S`), `SHA512H`,
    /// `SHA512H2` (`2D`): two halves of a state and the schedule.
    CryptoHashQ,
    /// `Vd.<T>, Vn.<T>, Vm.<T>` with `<T>` fixed by the operation —
    /// `SHA1SU0`, `SHA256SU1` (`4S`), `SHA512SU1`, `RAX1` (`2D`).
    CryptoThree,
    /// `Sd, Sn` — `SHA1H`.
    CryptoScalarTwo,
    /// `Vd.16B, Vn.16B, Vm.16B, Va.16B` — `EOR3`, `BCAX`.
    CryptoFour,
    /// `Vd.2D, Vn.2D, Vm.2D, #imm6` — `XAR`.
    CryptoXar,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.<Tb>` — `SDOT`/`UDOT`: words accumulated from
    /// four bytes each, `2S`/`8B` or `4S`/`16B` by `Q`.
    VecDot,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.4B[index]` — `SDOT`/`UDOT` by one group of four
    /// bytes.
    VecDotElem,
    /// `Xn, #lsb, #mask` — `RMIF`.
    FlagRmif,
    /// `Wn` — `SETF8`, `SETF16`.
    FlagSetf,
    /// `<dc_op>, Xt` — a `DC` alias of `SYS` this core names (`DC CVAP`).
    SysDc,
    /// `Wd, Dn` — `FJCVTZS`.
    ExtFjcvtzs,
    /// `Vd.<T>, Vn.<T>, Vm.<T>, #rot` — `FCMLA`, the rotation 0, 90, 180 or
    /// 270 from bits 12:11.
    VecFcmla,
    /// `Vd.<T>, Vn.<T>, Vm.<T>, #rot` — `FCADD`, the rotation 90 or 270 from
    /// bit 12.
    VecFcadd,
    /// `Vd.<T>, Vn.<T>, Vm.<Ts>[index], #rot` — `FCMLA` by one complex pair.
    VecFcmlaElem,

    // -- FEAT_FP16, FEAT_FHM and FEAT_BF16 -------------------------------
    //
    // Printed by `disasm::fp16` and executed by `exec::fp16`.
    /// `Vd.<T>, Vn.<T>, Vm.<T>` on halfwords, `4H` or `8H` by `Q` — the
    /// "Advanced SIMD three same (FP16)" group.
    Fp16Same,
    /// `Vd.<T>, Vn.<T>{, #0.0}` on halfwords — "two-register miscellaneous
    /// (FP16)", the compares against zero with their `#0.0`.
    Fp16Misc,
    /// `Hd, Hn, Hm` — the scalar three-same (FP16) group.
    Fp16ScalarSame,
    /// `Hd, Hn{, #0.0}` — the scalar two-register miscellaneous (FP16) group.
    Fp16ScalarMisc,
    /// `Hd, Vn.2H` — the scalar pairwise reductions on halfwords.
    Fp16Pair,
    /// `Hd, Vn.<T>` — the reductions across the lanes on halfwords.
    Fp16Across,
    /// `Vd.<T>, Vn.<T>, Vm.H[index]` — the half-precision by-element group,
    /// `Vm` four bits and the index `H:L:M`.
    Fp16Elem,
    /// `Hd, Hn, Vm.H[index]` — its scalar form.
    Fp16ScalarElem,
    /// `Vd.<T>, #imm` — `FMOV` of an expanded immediate into halfword lanes.
    Fp16Imm,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.<Tb>` — `FMLAL` and its three siblings: `2S`
    /// from `2H`, or `4S` from `4H`.
    FhmVec,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.H[index]` — the same by one halfword.
    FhmElem,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.<Tb>` — `BFDOT` (`2S`/`4H` or `4S`/`8H`),
    /// `BFMMLA`, `BFMLALB`/`BFMLALT` (the last two always `4S`/`8H`).
    Bf16Vec,
    /// `Vd.<Ta>, Vn.<Tb>, Vm.2H[index]` — `BFDOT` by one pair.
    Bf16DotElem,
    /// `Vd.4S, Vn.8H, Vm.H[index]` — `BFMLALB`/`BFMLALT` by one halfword.
    Bf16MlalElem,
    /// `Hd, Sn` — `BFCVT`.
    Bf16Cvt,
    /// `Vd.<T>, Vn.4S` — `BFCVTN` (`4H`) and `BFCVTN2` (`8H`).
    Bf16Cvtn,
    // Append new formats to preserve the public discriminants.
    /// `Vd.<Ta>, Vn.<Tb>` — pair adjacent lanes into half as many lanes
    /// of twice the width. Both registers have the width selected by `Q`.
    VecPairLong,
    /// `<V>d, <V>n, #fbits` — the scalar SIMD fixed-point conversions.
    /// The highest set bit of `immh` selects H, S or D.
    SimdScalarFix,
    /// `Rs, R(s+1), Rt, R(t+1), [Rn|SP]` — `CASP`, with an ordering suffix
    /// and no width letter: the registers say which form it is.
    AtomicPair,
}

impl Fmt {
    /// Whether register 31 in the `Rd` position means the stack pointer.
    #[inline]
    #[must_use]
    pub const fn rd_is_sp(self) -> bool {
        matches!(self, Fmt::AddSubImm | Fmt::LogImm | Fmt::AddSubExt)
    }

    /// Whether register 31 in the `Rn` position means the stack pointer.
    ///
    /// DDI 0487 C1.2.5: every base register of a load or store, and the first
    /// source of `ADD`/`SUB` in the immediate and extended-register forms.
    #[inline]
    #[must_use]
    pub const fn rn_is_sp(self) -> bool {
        matches!(
            self,
            Fmt::AddSubImm
                | Fmt::AddSubImmS
                | Fmt::AddSubExt
                | Fmt::AddSubExtS
                | Fmt::LdStUImm
                | Fmt::LdStUnscaled
                | Fmt::LdStUnpriv
                | Fmt::LdStPost
                | Fmt::LdStPre
                | Fmt::LdStRegOff
                | Fmt::LdStPairOff
                | Fmt::LdStPairPost
                | Fmt::LdStPairPre
                | Fmt::LdStExclusive
                | Fmt::StoreExclusive
                | Fmt::LoadExclusivePair
                | Fmt::StoreExclusivePair
                | Fmt::Atomic
                | Fmt::AtomicPair
                | Fmt::LdStFpUImm
                | Fmt::LdStFpUnscaled
                | Fmt::LdStFpPost
                | Fmt::LdStFpPre
                | Fmt::LdStFpRegOff
                | Fmt::LdStFpPairOff
                | Fmt::LdStFpPairPost
                | Fmt::LdStFpPairPre
                | Fmt::LdStStruct
                | Fmt::LdStStructPost
                | Fmt::LdStStructSingle
                | Fmt::LdStStructSinglePost
                | Fmt::PacReg
                | Fmt::LdStPac
        )
    }

    /// Whether this format is a memory access whose base address is
    /// `Rn|SP`, so that `Rn == 31` owes `CheckSPAlignment()` (DDI 0487
    /// `aarch64/functions/memory/CheckSPAlignment`) before it reaches memory.
    ///
    /// [`Fmt::rn_is_sp`] without the arithmetic and the `PAC*` forms, whose
    /// `SP` is an operand rather than an address, and without
    /// [`Fmt::LdStPac`]: `LDRAA` checks the alignment *after* authenticating
    /// the base, so its handler makes the check itself. The prefetches have
    /// formats here and are exempted by operation, because their pseudocode
    /// skips the check for `MemOp_PREFETCH`.
    #[inline]
    #[must_use]
    pub const fn checks_sp_alignment(self) -> bool {
        !matches!(
            self,
            Fmt::AddSubImm
                | Fmt::AddSubImmS
                | Fmt::AddSubExt
                | Fmt::AddSubExtS
                | Fmt::PacReg
                | Fmt::LdStPac
        ) && self.rn_is_sp()
    }

    /// Which suffix this format spells out of the encoding.
    #[inline]
    #[must_use]
    pub const fn suffix_kind(self) -> Suffix {
        match self {
            Fmt::CondBranch => Suffix::Cond,
            Fmt::Atomic | Fmt::AtomicPair => Suffix::Order,
            Fmt::VecNarrow
            | Fmt::VecWiden
            | Fmt::VecShiftLong
            | Fmt::VecShiftNarrow
            | Fmt::VecShiftLongFixed
            | Fmt::VecThreeDiff
            | Fmt::VecThreeWide
            | Fmt::VecThreeNarrow
            | Fmt::VecByElemLong
            | Fmt::VecPmull => Suffix::Wide,
            _ => Suffix::None,
        }
    }

    /// Whether this format is one of the load/store families the interpreter
    /// dispatches by shape rather than by operation.
    #[inline]
    #[must_use]
    pub const fn is_load_store(self) -> bool {
        matches!(
            self,
            Fmt::LdStUImm
                | Fmt::LdStUnscaled
                | Fmt::LdStUnpriv
                | Fmt::LdStPost
                | Fmt::LdStPre
                | Fmt::LdStRegOff
                | Fmt::LdStPairOff
                | Fmt::LdStPairPost
                | Fmt::LdStPairPre
        )
    }

    /// Whether this format is one of the SIMD&FP load/store families.
    ///
    /// Separate from [`Fmt::is_load_store`] rather than folded into it,
    /// because the two dispatch to different register files and share only
    /// the addressing-mode arithmetic. Folding them would put a
    /// `if is_simd { … }` inside every one of those modes.
    #[inline]
    #[must_use]
    pub const fn is_fp_load_store(self) -> bool {
        matches!(
            self,
            Fmt::LdStFpUImm
                | Fmt::LdStFpUnscaled
                | Fmt::LdStFpPost
                | Fmt::LdStFpPre
                | Fmt::LdStFpRegOff
                | Fmt::LdStFpPairOff
                | Fmt::LdStFpPairPost
                | Fmt::LdStFpPairPre
        )
    }

    /// Whether this format is one of the Advanced SIMD structure load/store
    /// families — `LD1`–`LD4` and their stores.
    ///
    /// A third family beside [`Fmt::is_load_store`] and
    /// [`Fmt::is_fp_load_store`] rather than a member of either: these
    /// address *several* registers from one base and have no offset form at
    /// all, so they share neither the addressing modes nor the register
    /// plumbing of the other two.
    #[inline]
    #[must_use]
    pub const fn is_struct_load_store(self) -> bool {
        matches!(
            self,
            Fmt::LdStStruct
                | Fmt::LdStStructPost
                | Fmt::LdStStructSingle
                | Fmt::LdStStructSinglePost
        )
    }
}

/// One row of the instruction description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Insn {
    /// What it does.
    pub op: Op,
    /// The bits of the encoding that are fixed.
    pub mask: u32,
    /// What those bits must be.
    pub bits: u32,
    /// Operand layout, and therefore the disassembly.
    pub fmt: Fmt,
    /// The architectural feature it needs.
    pub feat: Feat,
}

impl Fmt {
    /// Whether this format is one only the extension rows use, which
    /// `disasm::ext` prints. An extension row in a base format (`SQRDMLAH`
    /// is a three-same) is printed by the base disassembler.
    #[inline]
    #[must_use]
    pub const fn is_extension_only(self) -> bool {
        matches!(
            self,
            Fmt::CryptoTwo
                | Fmt::VecPmull
                | Fmt::CryptoHashS
                | Fmt::CryptoHashQ
                | Fmt::CryptoThree
                | Fmt::CryptoScalarTwo
                | Fmt::CryptoFour
                | Fmt::CryptoXar
                | Fmt::VecDot
                | Fmt::VecDotElem
                | Fmt::FlagRmif
                | Fmt::FlagSetf
                | Fmt::SysDc
                | Fmt::ExtFjcvtzs
                | Fmt::VecFcmla
                | Fmt::VecFcadd
                | Fmt::VecFcmlaElem
                | Fmt::Fp16Same
                | Fmt::Fp16Misc
                | Fmt::Fp16ScalarSame
                | Fmt::Fp16ScalarMisc
                | Fmt::Fp16Pair
                | Fmt::Fp16Across
                | Fmt::Fp16Elem
                | Fmt::Fp16ScalarElem
                | Fmt::Fp16Imm
                | Fmt::FhmVec
                | Fmt::FhmElem
                | Fmt::Bf16Vec
                | Fmt::Bf16DotElem
                | Fmt::Bf16MlalElem
                | Fmt::Bf16Cvt
                | Fmt::Bf16Cvtn
        )
    }
}

impl Insn {
    /// Whether this row belongs to an Armv8.x optional extension, and so is
    /// executed by `exec::ext`, printed by `disasm::ext` and never lifted.
    ///
    /// The feature column says so for every such row but one: the 8-bit
    /// `PMULL` is Armv8.0 Advanced SIMD and shares its format with the
    /// 64-bit one, which `FEAT_PMULL` adds.
    #[inline]
    #[must_use]
    pub const fn is_extension(&self) -> bool {
        self.feat.is_extension() || matches!(self.fmt, Fmt::VecPmull)
    }
}

/// Declare the operation enum, its mnemonics, its summaries and the decode
/// table from one list of rows.
///
/// The mnemonic is a literal beside the variant because A64 mnemonics are not
/// Rust identifiers (`b.cond`, `ldrsb`) and because two rows may legitimately
/// share a spelling — `REV` is one instruction on 32-bit operands and another
/// on 64-bit ones.
macro_rules! a64 {
    ($($mask:literal $bits:literal $op:ident $mn:literal $fmt:ident $feat:ident $summary:literal;)*) => {
        /// One operation, independent of how it is encoded.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum Op {
            $(
                #[doc = $summary]
                $op,
            )*
        }

        impl Op {
            /// The assembler mnemonic, without any suffix the encoding owns
            /// (see [`Fmt::suffix_kind`]).
            #[must_use]
            pub const fn mnemonic(self) -> &'static str {
                match self { $(Op::$op => $mn,)* }
            }

            /// A one-line description, for `rsemu describe` and the monitor.
            #[must_use]
            pub const fn summary(self) -> &'static str {
                match self { $(Op::$op => $summary,)* }
            }

            /// Every operation this core implements, in encoding order.
            pub const ALL: &'static [Op] = &[$(Op::$op,)*];
        }

        /// The decode table: the only description of A64 in the crate.
        pub static TABLE: &[Insn] = &[
            $(Insn {
                op: Op::$op,
                mask: $mask,
                bits: $bits,
                fmt: Fmt::$fmt,
                feat: Feat::$feat,
            },)*
        ];
    };
}

a64! {
    // -- Data processing: PC-relative addressing ----------------------------
    0x9f000000 0x10000000 Adr  "adr"  PcRel Base "form a PC-relative address";
    0x9f000000 0x90000000 Adrp "adrp" PcRel Base "form a PC-relative address to a 4 KiB page";

    // -- Data processing: add/subtract (immediate) --------------------------
    0x7f800000 0x11000000 AddImm  "add"  AddSubImm  Base "add an immediate";
    0x7f800000 0x31000000 AddsImm "adds" AddSubImmS Base "add an immediate, setting the flags";
    0x7f800000 0x51000000 SubImm  "sub"  AddSubImm  Base "subtract an immediate";
    0x7f800000 0x71000000 SubsImm "subs" AddSubImmS Base "subtract an immediate, setting the flags";

    // -- Data processing: logical (immediate) -------------------------------
    0x7f800000 0x12000000 AndImm  "and"  LogImm  Base "bitwise AND with a bitmask immediate";
    0x7f800000 0x32000000 OrrImm  "orr"  LogImm  Base "bitwise OR with a bitmask immediate";
    0x7f800000 0x52000000 EorImm  "eor"  LogImm  Base "bitwise exclusive-OR with a bitmask immediate";
    0x7f800000 0x72000000 AndsImm "ands" LogImmS Base "bitwise AND with a bitmask immediate, setting the flags";

    // -- Data processing: move wide (immediate) -----------------------------
    0x7f800000 0x12800000 Movn "movn" MoveWide Base "move the inverse of a 16-bit immediate";
    0x7f800000 0x52800000 Movz "movz" MoveWide Base "move a 16-bit immediate, zeroing the rest";
    0x7f800000 0x72800000 Movk "movk" MoveWide Base "move a 16-bit immediate, keeping the rest";

    // -- Data processing: bitfield and extract ------------------------------
    0x7f800000 0x13000000 Sbfm "sbfm" Bitfield Base "signed bitfield move";
    0x7f800000 0x33000000 Bfm  "bfm"  Bitfield Base "bitfield move, leaving the other bits";
    0x7f800000 0x53000000 Ubfm "ubfm" Bitfield Base "unsigned bitfield move";
    0x7fa00000 0x13800000 Extr "extr" Extr     Base "extract a register pair at a bit position";

    // -- Branches -----------------------------------------------------------
    0xfc000000 0x14000000 B     "b"    BranchImm  Base "branch";
    0xfc000000 0x94000000 Bl    "bl"   BranchImm  Base "branch with link";
    0xff000010 0x54000000 Bcond "b"    CondBranch Base "branch conditionally";
    0x7f000000 0x34000000 Cbz   "cbz"  CmpBranch  Base "compare with zero and branch if equal";
    0x7f000000 0x35000000 Cbnz  "cbnz" CmpBranch  Base "compare with zero and branch if not equal";
    0x7f000000 0x36000000 Tbz   "tbz"  TestBranch Base "test a bit and branch if zero";
    0x7f000000 0x37000000 Tbnz  "tbnz" TestBranch Base "test a bit and branch if not zero";
    0xfffffc1f 0xd61f0000 Br    "br"   BranchReg  Base "branch to a register";
    0xfffffc1f 0xd63f0000 Blr   "blr"  BranchReg  Base "branch with link to a register";
    0xfffffc1f 0xd65f0000 Ret   "ret"  BranchReg  Base "return from a subroutine";
    0xffffffff 0xd69f03e0 Eret  "eret" NoOperands Base "return from an exception";

    // -- Branches that authenticate (FEAT_PAuth) ---------------------------
    //
    // DDI 0487 C6.2 `BRAA`/`BLRAA`/`RETAA`/`ERETAA`: `Z` (bit 24) set takes
    // the modifier from `Xm|SP`, clear takes zero and requires `Rm` to be
    // `0b11111` — so the `Z` forms fix `Rm` in their mask, and a `Z`-clear
    // word with any other `Rm` matches no row and is UNDEFINED, as the
    // decode pseudocode says. `M` (bit 10) picks key B.
    0xfffffc00 0xd71f0800 Braa   "braa"   BranchRegPac PAuth "authenticate with key A and a modifier, then branch";
    0xfffffc00 0xd71f0c00 Brab   "brab"   BranchRegPac PAuth "authenticate with key B and a modifier, then branch";
    0xfffffc00 0xd73f0800 Blraa  "blraa"  BranchRegPac PAuth "authenticate with key A and a modifier, then branch with link";
    0xfffffc00 0xd73f0c00 Blrab  "blrab"  BranchRegPac PAuth "authenticate with key B and a modifier, then branch with link";
    0xfffffc1f 0xd61f081f Braaz  "braaz"  BranchReg    PAuth "authenticate with key A and a zero modifier, then branch";
    0xfffffc1f 0xd61f0c1f Brabz  "brabz"  BranchReg    PAuth "authenticate with key B and a zero modifier, then branch";
    0xfffffc1f 0xd63f081f Blraaz "blraaz" BranchReg    PAuth "authenticate with key A and a zero modifier, then branch with link";
    0xfffffc1f 0xd63f0c1f Blrabz "blrabz" BranchReg    PAuth "authenticate with key B and a zero modifier, then branch with link";
    0xffffffff 0xd65f0bff Retaa  "retaa"  NoOperands   PAuth "authenticate LR with key A against SP, then return";
    0xffffffff 0xd65f0fff Retab  "retab"  NoOperands   PAuth "authenticate LR with key B against SP, then return";
    0xffffffff 0xd69f0bff Eretaa "eretaa" NoOperands   PAuth "authenticate ELR with key A against SP, then return from an exception";
    0xffffffff 0xd69f0fff Eretab "eretab" NoOperands   PAuth "authenticate ELR with key B against SP, then return from an exception";

    // -- Exception generation ----------------------------------------------
    0xffe0001f 0xd4000001 Svc "svc" Exception Base "supervisor call";
    0xffe0001f 0xd4000002 Hvc "hvc" Exception Base "hypervisor call";
    0xffe0001f 0xd4000003 Smc "smc" Exception Base "secure monitor call";
    0xffe0001f 0xd4200000 Brk "brk" Exception Base "breakpoint";
    0xffe0001f 0xd4400000 Hlt "hlt" Exception Base "halt, for an external debugger";

    // -- Hints and barriers -------------------------------------------------
    0xffffffff 0xd503201f Nop   "nop"   NoOperands Base "no operation";
    0xffffffff 0xd503203f Yield "yield" NoOperands Base "hint that the thread is spinning";
    0xffffffff 0xd503205f Wfe   "wfe"   NoOperands Base "wait for an event";
    0xffffffff 0xd503207f Wfi   "wfi"   NoOperands Base "wait for an interrupt";
    0xffffffff 0xd503209f Sev   "sev"   NoOperands Base "signal an event to every core";
    0xffffffff 0xd50320bf Sevl  "sevl"  NoOperands Base "signal an event locally";
    // The pointer-authentication hints (DDI 0487 C6.2 `PACIA`, `AUTIA`,
    // `PACIB`, `AUTIB`, `XPACLRI`, "System" class). Allocated in the `HINT`
    // space so that code built for a part with FEAT_PAuth still runs on one
    // without: there the feature filter skips these rows, the word falls
    // through to `Hint` below, and it retires as the `NOP` the architecture
    // says it is (`EndOfDecode(Decode_NOP)`).
    0xffffffff 0xd50320ff Xpaclri   "xpaclri"   NoOperands PAuth "strip the authentication code from LR";
    0xffffffff 0xd503211f Pacia1716 "pacia1716" NoOperands PAuth "sign X17 with key A, modifier X16";
    0xffffffff 0xd503215f Pacib1716 "pacib1716" NoOperands PAuth "sign X17 with key B, modifier X16";
    0xffffffff 0xd503219f Autia1716 "autia1716" NoOperands PAuth "authenticate X17 with key A, modifier X16";
    0xffffffff 0xd50321df Autib1716 "autib1716" NoOperands PAuth "authenticate X17 with key B, modifier X16";
    0xffffffff 0xd503231f Paciaz    "paciaz"    NoOperands PAuth "sign LR with key A and a zero modifier";
    0xffffffff 0xd503233f Paciasp   "paciasp"   NoOperands PAuth "sign LR with key A, modifier SP";
    0xffffffff 0xd503235f Pacibz    "pacibz"    NoOperands PAuth "sign LR with key B and a zero modifier";
    0xffffffff 0xd503237f Pacibsp   "pacibsp"   NoOperands PAuth "sign LR with key B, modifier SP";
    0xffffffff 0xd503239f Autiaz    "autiaz"    NoOperands PAuth "authenticate LR with key A and a zero modifier";
    0xffffffff 0xd50323bf Autiasp   "autiasp"   NoOperands PAuth "authenticate LR with key A, modifier SP";
    0xffffffff 0xd50323df Autibz    "autibz"    NoOperands PAuth "authenticate LR with key B and a zero modifier";
    0xffffffff 0xd50323ff Autibsp   "autibsp"   NoOperands PAuth "authenticate LR with key B, modifier SP";
    0xfffff01f 0xd503201f Hint  "hint"  NoOperands Base "an unallocated hint, which executes as a no-op";
    0xfffff0ff 0xd503305f Clrex "clrex" Barrier    Base "clear the local exclusive monitor";
    0xfffff0ff 0xd503309f Dsb   "dsb"   Barrier    Base "data synchronization barrier";
    0xfffff0ff 0xd50330bf Dmb   "dmb"   Barrier    Base "data memory barrier";
    0xfffff0ff 0xd50330df Isb   "isb"   Barrier    Base "instruction synchronization barrier";

    // -- System register and PSTATE access ----------------------------------
    0xfffff0ff 0xd50040bf MsrSpsel   "msr"  PstateImm Base "select the stack pointer PSTATE uses";
    0xfffff0ff 0xd50340df MsrDaifset "msr"  PstateImm Base "set interrupt mask bits";
    0xfffff0ff 0xd50340ff MsrDaifclr "msr"  PstateImm Base "clear interrupt mask bits";
    0xfff00000 0xd5300000 Mrs        "mrs"  SysRead   Base "read a system register";
    0xfff00000 0xd5100000 Msr        "msr"  SysWrite  Base "write a system register";
    // FEAT_DPB's `DC CVAP` (`SYS #3, C7, C12, #1`), ahead of the `SYS`
    // row it is a spelling of, so that a part with the feature decodes and
    // prints it by name. Without the feature the word falls through to
    // `Sys`, whose executor raises UNDEFINED for it: an unallocated `SYS`
    // encoding, which is what `DC CVAP` is on a part without FEAT_DPB.
    0xffffffe0 0xd50b7c20 DcCvap     "dc"   SysDc     Dpb  "clean a data cache line to the point of persistence";
    0xfff80000 0xd5080000 Sys        "sys"  SysOp     Base "a system operation: the TLBI, DC and IC aliases";
    0xfff80000 0xd5280000 Sysl       "sysl" SysOp     Base "a system operation with a result";

    // -- Loads and stores: literal ------------------------------------------
    0xff000000 0x18000000 LdrLitW  "ldr"   LoadLiteral Base "load a word from a PC-relative literal";
    0xff000000 0x58000000 LdrLitX  "ldr"   LoadLiteral Base "load a doubleword from a PC-relative literal";
    0xff000000 0x98000000 LdrswLit "ldrsw" LoadLiteral Base "load a sign-extended word from a PC-relative literal";
    0xff000000 0xd8000000 PrfmLit  "prfm"  LoadLiteral Base "prefetch from a PC-relative literal";

    // -- Loads and stores: register, unsigned scaled offset -----------------
    0xffc00000 0x39000000 StrbImm   "strb"  LdStUImm Base "store a byte";
    0xffc00000 0x39400000 LdrbImm   "ldrb"  LdStUImm Base "load a zero-extended byte";
    0xffc00000 0x39800000 LdrsbXImm "ldrsb" LdStUImm Base "load a byte, sign-extended to 64 bits";
    0xffc00000 0x39c00000 LdrsbWImm "ldrsb" LdStUImm Base "load a byte, sign-extended to 32 bits";
    0xffc00000 0x79000000 StrhImm   "strh"  LdStUImm Base "store a halfword";
    0xffc00000 0x79400000 LdrhImm   "ldrh"  LdStUImm Base "load a zero-extended halfword";
    0xffc00000 0x79800000 LdrshXImm "ldrsh" LdStUImm Base "load a halfword, sign-extended to 64 bits";
    0xffc00000 0x79c00000 LdrshWImm "ldrsh" LdStUImm Base "load a halfword, sign-extended to 32 bits";
    0xffc00000 0xb9000000 StrWImm   "str"   LdStUImm Base "store a word";
    0xffc00000 0xb9400000 LdrWImm   "ldr"   LdStUImm Base "load a word";
    0xffc00000 0xb9800000 LdrswImm  "ldrsw" LdStUImm Base "load a word, sign-extended to 64 bits";
    0xffc00000 0xf9000000 StrXImm   "str"   LdStUImm Base "store a doubleword";
    0xffc00000 0xf9400000 LdrXImm   "ldr"   LdStUImm Base "load a doubleword";
    0xffc00000 0xf9800000 PrfmImm   "prfm"  LdStUImm Base "prefetch memory";

    // -- Loads that authenticate their base (FEAT_PAuth) -------------------
    //
    // DDI 0487 C6.2 `LDRAA`/`LDRAB`: `M` (bit 23) picks the key, `S:imm9`
    // is a ten-bit offset in doublewords, and `W` (bit 11) the pre-indexed
    // form. Bit 10 set is what separates the group from the LSE atomics and
    // the register-offset loads beside it.
    0xffa00400 0xf8200400 Ldraa "ldraa" LdStPac PAuth "authenticate a base with key A, then load a doubleword";
    0xffa00400 0xf8a00400 Ldrab "ldrab" LdStPac PAuth "authenticate a base with key B, then load a doubleword";

    // -- Loads and stores: register, unscaled 9-bit offset ------------------
    0xffe00c00 0x38000000 Sturb   "sturb"  LdStUnscaled Base "store a byte, unscaled offset";
    0xffe00c00 0x38400000 Ldurb   "ldurb"  LdStUnscaled Base "load a zero-extended byte, unscaled offset";
    0xffe00c00 0x38800000 LdursbX "ldursb" LdStUnscaled Base "load a byte sign-extended to 64 bits, unscaled offset";
    0xffe00c00 0x38c00000 LdursbW "ldursb" LdStUnscaled Base "load a byte sign-extended to 32 bits, unscaled offset";
    0xffe00c00 0x78000000 Sturh   "sturh"  LdStUnscaled Base "store a halfword, unscaled offset";
    0xffe00c00 0x78400000 Ldurh   "ldurh"  LdStUnscaled Base "load a zero-extended halfword, unscaled offset";
    0xffe00c00 0x78800000 LdurshX "ldursh" LdStUnscaled Base "load a halfword sign-extended to 64 bits, unscaled offset";
    0xffe00c00 0x78c00000 LdurshW "ldursh" LdStUnscaled Base "load a halfword sign-extended to 32 bits, unscaled offset";
    0xffe00c00 0xb8000000 SturW   "stur"   LdStUnscaled Base "store a word, unscaled offset";
    0xffe00c00 0xb8400000 LdurW   "ldur"   LdStUnscaled Base "load a word, unscaled offset";
    0xffe00c00 0xb8800000 Ldursw  "ldursw" LdStUnscaled Base "load a word sign-extended to 64 bits, unscaled offset";
    0xffe00c00 0xf8000000 SturX   "stur"   LdStUnscaled Base "store a doubleword, unscaled offset";
    0xffe00c00 0xf8400000 LdurX   "ldur"   LdStUnscaled Base "load a doubleword, unscaled offset";
    0xffe00c00 0xf8800000 Prfum   "prfum"  LdStUnscaled Base "prefetch memory, unscaled offset";

    // -- unprivileged loads and stores -------------------------------------
    //
    // The same addressing mode as the unscaled forms above -- bits 11:10 are
    // `0b10` here where those have `0b00` -- and a different permission check:
    // at EL1 the translation uses EL0's permissions. There is no `PRFUM`
    // equivalent, because a prefetch has no permissions to check.
    //
    // A kernel copying to or from a user pointer is built out of these, so a
    // core without them boots and then dies the first time a process is
    // started: `__arch_clear_user` is `STTR` in a loop.
    0xffe00c00 0x38000800 Sttrb   "sttrb"  LdStUnpriv Base "store a byte, unprivileged";
    0xffe00c00 0x38400800 Ldtrb   "ldtrb"  LdStUnpriv Base "load a zero-extended byte, unprivileged";
    0xffe00c00 0x38800800 LdtrsbX "ldtrsb" LdStUnpriv Base "load a byte sign-extended to 64 bits, unprivileged";
    0xffe00c00 0x38c00800 LdtrsbW "ldtrsb" LdStUnpriv Base "load a byte sign-extended to 32 bits, unprivileged";
    0xffe00c00 0x78000800 Sttrh   "sttrh"  LdStUnpriv Base "store a halfword, unprivileged";
    0xffe00c00 0x78400800 Ldtrh   "ldtrh"  LdStUnpriv Base "load a zero-extended halfword, unprivileged";
    0xffe00c00 0x78800800 LdtrshX "ldtrsh" LdStUnpriv Base "load a halfword sign-extended to 64 bits, unprivileged";
    0xffe00c00 0x78c00800 LdtrshW "ldtrsh" LdStUnpriv Base "load a halfword sign-extended to 32 bits, unprivileged";
    0xffe00c00 0xb8000800 SttrW   "sttr"   LdStUnpriv Base "store a word, unprivileged";
    0xffe00c00 0xb8400800 LdtrW   "ldtr"   LdStUnpriv Base "load a word, unprivileged";
    0xffe00c00 0xb8800800 Ldtrsw  "ldtrsw" LdStUnpriv Base "load a word sign-extended to 64 bits, unprivileged";
    0xffe00c00 0xf8000800 SttrX   "sttr"   LdStUnpriv Base "store a doubleword, unprivileged";
    0xffe00c00 0xf8400800 LdtrX   "ldtr"   LdStUnpriv Base "load a doubleword, unprivileged";

    // -- Loads and stores: register, post-indexed ---------------------------
    0xffe00c00 0x38000400 StrbPost   "strb"  LdStPost Base "store a byte, post-indexed";
    0xffe00c00 0x38400400 LdrbPost   "ldrb"  LdStPost Base "load a zero-extended byte, post-indexed";
    0xffe00c00 0x38800400 LdrsbXPost "ldrsb" LdStPost Base "load a byte sign-extended to 64 bits, post-indexed";
    0xffe00c00 0x38c00400 LdrsbWPost "ldrsb" LdStPost Base "load a byte sign-extended to 32 bits, post-indexed";
    0xffe00c00 0x78000400 StrhPost   "strh"  LdStPost Base "store a halfword, post-indexed";
    0xffe00c00 0x78400400 LdrhPost   "ldrh"  LdStPost Base "load a zero-extended halfword, post-indexed";
    0xffe00c00 0x78800400 LdrshXPost "ldrsh" LdStPost Base "load a halfword sign-extended to 64 bits, post-indexed";
    0xffe00c00 0x78c00400 LdrshWPost "ldrsh" LdStPost Base "load a halfword sign-extended to 32 bits, post-indexed";
    0xffe00c00 0xb8000400 StrWPost   "str"   LdStPost Base "store a word, post-indexed";
    0xffe00c00 0xb8400400 LdrWPost   "ldr"   LdStPost Base "load a word, post-indexed";
    0xffe00c00 0xb8800400 LdrswPost  "ldrsw" LdStPost Base "load a word sign-extended to 64 bits, post-indexed";
    0xffe00c00 0xf8000400 StrXPost   "str"   LdStPost Base "store a doubleword, post-indexed";
    0xffe00c00 0xf8400400 LdrXPost   "ldr"   LdStPost Base "load a doubleword, post-indexed";

    // -- Loads and stores: register, pre-indexed ----------------------------
    0xffe00c00 0x38000c00 StrbPre   "strb"  LdStPre Base "store a byte, pre-indexed";
    0xffe00c00 0x38400c00 LdrbPre   "ldrb"  LdStPre Base "load a zero-extended byte, pre-indexed";
    0xffe00c00 0x38800c00 LdrsbXPre "ldrsb" LdStPre Base "load a byte sign-extended to 64 bits, pre-indexed";
    0xffe00c00 0x38c00c00 LdrsbWPre "ldrsb" LdStPre Base "load a byte sign-extended to 32 bits, pre-indexed";
    0xffe00c00 0x78000c00 StrhPre   "strh"  LdStPre Base "store a halfword, pre-indexed";
    0xffe00c00 0x78400c00 LdrhPre   "ldrh"  LdStPre Base "load a zero-extended halfword, pre-indexed";
    0xffe00c00 0x78800c00 LdrshXPre "ldrsh" LdStPre Base "load a halfword sign-extended to 64 bits, pre-indexed";
    0xffe00c00 0x78c00c00 LdrshWPre "ldrsh" LdStPre Base "load a halfword sign-extended to 32 bits, pre-indexed";
    0xffe00c00 0xb8000c00 StrWPre   "str"   LdStPre Base "store a word, pre-indexed";
    0xffe00c00 0xb8400c00 LdrWPre   "ldr"   LdStPre Base "load a word, pre-indexed";
    0xffe00c00 0xb8800c00 LdrswPre  "ldrsw" LdStPre Base "load a word sign-extended to 64 bits, pre-indexed";
    0xffe00c00 0xf8000c00 StrXPre   "str"   LdStPre Base "store a doubleword, pre-indexed";
    0xffe00c00 0xf8400c00 LdrXPre   "ldr"   LdStPre Base "load a doubleword, pre-indexed";

    // -- Loads and stores: register offset ----------------------------------
    0xffe00c00 0x38200800 StrbReg   "strb"  LdStRegOff Base "store a byte at a register offset";
    0xffe00c00 0x38600800 LdrbReg   "ldrb"  LdStRegOff Base "load a zero-extended byte at a register offset";
    0xffe00c00 0x38a00800 LdrsbXReg "ldrsb" LdStRegOff Base "load a byte sign-extended to 64 bits at a register offset";
    0xffe00c00 0x38e00800 LdrsbWReg "ldrsb" LdStRegOff Base "load a byte sign-extended to 32 bits at a register offset";
    0xffe00c00 0x78200800 StrhReg   "strh"  LdStRegOff Base "store a halfword at a register offset";
    0xffe00c00 0x78600800 LdrhReg   "ldrh"  LdStRegOff Base "load a zero-extended halfword at a register offset";
    0xffe00c00 0x78a00800 LdrshXReg "ldrsh" LdStRegOff Base "load a halfword sign-extended to 64 bits at a register offset";
    0xffe00c00 0x78e00800 LdrshWReg "ldrsh" LdStRegOff Base "load a halfword sign-extended to 32 bits at a register offset";
    0xffe00c00 0xb8200800 StrWReg   "str"   LdStRegOff Base "store a word at a register offset";
    0xffe00c00 0xb8600800 LdrWReg   "ldr"   LdStRegOff Base "load a word at a register offset";
    0xffe00c00 0xb8a00800 LdrswReg  "ldrsw" LdStRegOff Base "load a word sign-extended to 64 bits at a register offset";
    0xffe00c00 0xf8200800 StrXReg   "str"   LdStRegOff Base "store a doubleword at a register offset";
    0xffe00c00 0xf8600800 LdrXReg   "ldr"   LdStRegOff Base "load a doubleword at a register offset";
    0xffe00c00 0xf8a00800 PrfmReg   "prfm"  LdStRegOff Base "prefetch memory at a register offset";

    // -- Loads and stores: pairs --------------------------------------------
    // `LDNP`/`STNP` are the plain offset form with a *hint* attached: the
    // access is non-temporal, meaning the data is unlikely to be reused soon
    // and the caches need not keep it. There is no cache in this core, so the
    // hint has no effect and these behave exactly as `LDP`/`STP` — which is
    // architecturally correct rather than a shortcut, since the hint changes
    // no architectural state on any implementation.
    //
    // `opc == 0b01` has no row here on purpose: the signed-word `LDPSW` has no
    // non-temporal counterpart, so that encoding is unallocated and must
    // `UNDEF`. Fixing `opc` in these masks is what makes that true without a
    // check in the interpreter.
    0xffc00000 0x28000000 StnpW     "stnp"  LdStPairOff  Base "store a pair of words, non-temporal";
    0xffc00000 0x28400000 LdnpW     "ldnp"  LdStPairOff  Base "load a pair of words, non-temporal";
    0xffc00000 0xa8000000 StnpX     "stnp"  LdStPairOff  Base "store a pair of doublewords, non-temporal";
    0xffc00000 0xa8400000 LdnpX     "ldnp"  LdStPairOff  Base "load a pair of doublewords, non-temporal";
    0xffc00000 0x28800000 StpWPost  "stp"   LdStPairPost Base "store a pair of words, post-indexed";
    0xffc00000 0x28c00000 LdpWPost  "ldp"   LdStPairPost Base "load a pair of words, post-indexed";
    0xffc00000 0x29000000 StpWOff   "stp"   LdStPairOff  Base "store a pair of words";
    0xffc00000 0x29400000 LdpWOff   "ldp"   LdStPairOff  Base "load a pair of words";
    0xffc00000 0x29800000 StpWPre   "stp"   LdStPairPre  Base "store a pair of words, pre-indexed";
    0xffc00000 0x29c00000 LdpWPre   "ldp"   LdStPairPre  Base "load a pair of words, pre-indexed";
    0xffc00000 0x68c00000 LdpswPost "ldpsw" LdStPairPost Base "load a pair of sign-extended words, post-indexed";
    0xffc00000 0x69400000 LdpswOff  "ldpsw" LdStPairOff  Base "load a pair of sign-extended words";
    0xffc00000 0x69c00000 LdpswPre  "ldpsw" LdStPairPre  Base "load a pair of sign-extended words, pre-indexed";
    0xffc00000 0xa8800000 StpXPost  "stp"   LdStPairPost Base "store a pair of doublewords, post-indexed";
    0xffc00000 0xa8c00000 LdpXPost  "ldp"   LdStPairPost Base "load a pair of doublewords, post-indexed";
    0xffc00000 0xa9000000 StpXOff   "stp"   LdStPairOff  Base "store a pair of doublewords";
    0xffc00000 0xa9400000 LdpXOff   "ldp"   LdStPairOff  Base "load a pair of doublewords";
    0xffc00000 0xa9800000 StpXPre   "stp"   LdStPairPre  Base "store a pair of doublewords, pre-indexed";
    0xffc00000 0xa9c00000 LdpXPre   "ldp"   LdStPairPre  Base "load a pair of doublewords, pre-indexed";

    // -- Loads and stores: exclusives and acquire/release -------------------
    0xffe08000 0x08000000 Stxrb  "stxrb"  StoreExclusive Base "store a byte exclusively";
    0xffe08000 0x08008000 Stlxrb "stlxrb" StoreExclusive Base "store a byte exclusively, with release";
    0xffe08000 0x08400000 Ldxrb  "ldxrb"  LdStExclusive  Base "load a byte exclusively";
    0xffe08000 0x08408000 Ldaxrb "ldaxrb" LdStExclusive  Base "load a byte exclusively, with acquire";
    0xffe08000 0x08808000 Stlrb  "stlrb"  LdStExclusive  Base "store a byte with release";
    0xffe08000 0x08c08000 Ldarb  "ldarb"  LdStExclusive  Base "load a byte with acquire";
    0xffe08000 0x48000000 Stxrh  "stxrh"  StoreExclusive Base "store a halfword exclusively";
    0xffe08000 0x48008000 Stlxrh "stlxrh" StoreExclusive Base "store a halfword exclusively, with release";
    0xffe08000 0x48400000 Ldxrh  "ldxrh"  LdStExclusive  Base "load a halfword exclusively";
    0xffe08000 0x48408000 Ldaxrh "ldaxrh" LdStExclusive  Base "load a halfword exclusively, with acquire";
    0xffe08000 0x48808000 Stlrh  "stlrh"  LdStExclusive  Base "store a halfword with release";
    0xffe08000 0x48c08000 Ldarh  "ldarh"  LdStExclusive  Base "load a halfword with acquire";
    0xffe08000 0x88000000 StxrW  "stxr"   StoreExclusive Base "store a word exclusively";
    0xffe08000 0x88008000 StlxrW "stlxr"  StoreExclusive Base "store a word exclusively, with release";
    0xffe08000 0x88400000 LdxrW  "ldxr"   LdStExclusive  Base "load a word exclusively";
    0xffe08000 0x88408000 LdaxrW "ldaxr"  LdStExclusive  Base "load a word exclusively, with acquire";
    0xffe08000 0x88808000 StlrW  "stlr"   LdStExclusive  Base "store a word with release";
    0xffe08000 0x88c08000 LdarW  "ldar"   LdStExclusive  Base "load a word with acquire";
    0xffe08000 0xc8000000 StxrX  "stxr"   StoreExclusive Base "store a doubleword exclusively";
    0xffe08000 0xc8008000 StlxrX "stlxr"  StoreExclusive Base "store a doubleword exclusively, with release";
    0xffe08000 0xc8400000 LdxrX  "ldxr"   LdStExclusive  Base "load a doubleword exclusively";
    0xffe08000 0xc8408000 LdaxrX "ldaxr"  LdStExclusive  Base "load a doubleword exclusively, with acquire";
    0xffe08000 0xc8808000 StlrX  "stlr"   LdStExclusive  Base "store a doubleword with release";
    0xffe08000 0xc8c08000 LdarX  "ldar"   LdStExclusive  Base "load a doubleword with acquire";

    // -- Loads and stores: exclusive pairs ----------------------------------
    //
    // The same encoding group with `o1` (bit 21) set, which is why these share
    // the mask above rather than needing one of their own. Only the 32-bit and
    // 64-bit `size` values allocate a pair form -- `0x08200000` and
    // `0x48200000` are UNALLOCATED, and because `size` is inside the mask the
    // table refuses them without a rule saying so.
    //
    // The 64-bit form is the reason to have them at all: it is a **16-byte**
    // single-copy-atomic access, and it is what a 128-bit compare-and-swap
    // compiles to on a part without `FEAT_LSE` -- the `CASP` a Neoverse would
    // use does not exist on a Cortex-A53.
    0xffe08000 0x88200000 StxpW  "stxp"  StoreExclusivePair Base "store a pair of words exclusively";
    0xffe08000 0x88208000 StlxpW "stlxp" StoreExclusivePair Base "store a pair of words exclusively, with release";
    0xffe08000 0x88600000 LdxpW  "ldxp"  LoadExclusivePair  Base "load a pair of words exclusively";
    0xffe08000 0x88608000 LdaxpW "ldaxp" LoadExclusivePair  Base "load a pair of words exclusively, with acquire";
    0xffe08000 0xc8200000 StxpX  "stxp"  StoreExclusivePair Base "store a pair of doublewords exclusively";
    0xffe08000 0xc8208000 StlxpX "stlxp" StoreExclusivePair Base "store a pair of doublewords exclusively, with release";
    0xffe08000 0xc8600000 LdxpX  "ldxp"  LoadExclusivePair  Base "load a pair of doublewords exclusively";
    0xffe08000 0xc8608000 LdaxpX "ldaxp" LoadExclusivePair  Base "load a pair of doublewords exclusively, with acquire";

    // -- FEAT_LSE: compare-and-swap and the atomic read-modify-writes -------
    //
    // The acquire and release bits are left free in these masks and printed by
    // the format (see `Fmt::suffix_kind`): four rows per operation would be a
    // table describing the encoding rather than the instruction set.
    0xffa07c00 0x88a07c00 CasW    "cas"    Atomic Lse "compare and swap a word";
    0xffa07c00 0xc8a07c00 CasX    "cas"    Atomic Lse "compare and swap a doubleword";
    0xff20fc00 0xb8200000 LdaddW  "ldadd"  Atomic Lse "atomic add on a word";
    0xff20fc00 0xf8200000 LdaddX  "ldadd"  Atomic Lse "atomic add on a doubleword";
    0xff20fc00 0xb8201000 LdclrW  "ldclr"  Atomic Lse "atomic bit clear on a word";
    0xff20fc00 0xf8201000 LdclrX  "ldclr"  Atomic Lse "atomic bit clear on a doubleword";
    0xff20fc00 0xb8202000 LdeorW  "ldeor"  Atomic Lse "atomic exclusive-OR on a word";
    0xff20fc00 0xf8202000 LdeorX  "ldeor"  Atomic Lse "atomic exclusive-OR on a doubleword";
    0xff20fc00 0xb8203000 LdsetW  "ldset"  Atomic Lse "atomic bit set on a word";
    0xff20fc00 0xf8203000 LdsetX  "ldset"  Atomic Lse "atomic bit set on a doubleword";
    0xff20fc00 0xb8204000 LdsmaxW "ldsmax" Atomic Lse "atomic signed maximum on a word";
    0xff20fc00 0xf8204000 LdsmaxX "ldsmax" Atomic Lse "atomic signed maximum on a doubleword";
    0xff20fc00 0xb8205000 LdsminW "ldsmin" Atomic Lse "atomic signed minimum on a word";
    0xff20fc00 0xf8205000 LdsminX "ldsmin" Atomic Lse "atomic signed minimum on a doubleword";
    0xff20fc00 0xb8206000 LdumaxW "ldumax" Atomic Lse "atomic unsigned maximum on a word";
    0xff20fc00 0xf8206000 LdumaxX "ldumax" Atomic Lse "atomic unsigned maximum on a doubleword";
    0xff20fc00 0xb8207000 LduminW "ldumin" Atomic Lse "atomic unsigned minimum on a word";
    0xff20fc00 0xf8207000 LduminX "ldumin" Atomic Lse "atomic unsigned minimum on a doubleword";
    0xff20fc00 0xb8208000 SwpW    "swp"    Atomic Lse "atomic swap of a word";
    0xff20fc00 0xf8208000 SwpX    "swp"    Atomic Lse "atomic swap of a doubleword";


    // -- FEAT_LSE: the byte and halfword forms ------------------------------
    //
    // The same encodings with `size` naming a byte or a halfword, and they are
    // here because a compiler emits them: `casb` and `swpb` are what LLVM's
    // outline-atomics lowering of a `u8` atomic reaches on a part that has
    // `FEAT_LSE`, so a Rust binary built for `neoverse-n1` stops on the first
    // one. `FEAT_LSE` is one feature and it is all of these -- there is no ID
    // field that grants the word forms without the byte -- so a core that
    // decoded `CAS` and refused `CASB` was reporting
    // `ID_AA64ISAR0_EL1.Atomic == 0b0010` for a part nobody makes. They carry
    // `Feat::Lse` like the rest, so `Config::cortex_a53` still refuses all
    // twenty-two.
    //
    // The mnemonic column stays `cas`, `ldadd`, `swp`: the width letter goes
    // *after* the ordering (`CASALB`), so it is a suffix the format spells --
    // see `Fmt::suffix_kind` and `Suffix::Order`.
    0xffa07c00 0x08a07c00 CasB    "cas"    Atomic Lse "compare and swap a byte";
    0xffa07c00 0x48a07c00 CasH    "cas"    Atomic Lse "compare and swap a halfword";
    0xff20fc00 0x38200000 LdaddB  "ldadd"  Atomic Lse "atomic add on a byte";
    0xff20fc00 0x78200000 LdaddH  "ldadd"  Atomic Lse "atomic add on a halfword";
    0xff20fc00 0x38201000 LdclrB  "ldclr"  Atomic Lse "atomic bit clear on a byte";
    0xff20fc00 0x78201000 LdclrH  "ldclr"  Atomic Lse "atomic bit clear on a halfword";
    0xff20fc00 0x38202000 LdeorB  "ldeor"  Atomic Lse "atomic exclusive-OR on a byte";
    0xff20fc00 0x78202000 LdeorH  "ldeor"  Atomic Lse "atomic exclusive-OR on a halfword";
    0xff20fc00 0x38203000 LdsetB  "ldset"  Atomic Lse "atomic bit set on a byte";
    0xff20fc00 0x78203000 LdsetH  "ldset"  Atomic Lse "atomic bit set on a halfword";
    0xff20fc00 0x38204000 LdsmaxB "ldsmax" Atomic Lse "atomic signed maximum on a byte";
    0xff20fc00 0x78204000 LdsmaxH "ldsmax" Atomic Lse "atomic signed maximum on a halfword";
    0xff20fc00 0x38205000 LdsminB "ldsmin" Atomic Lse "atomic signed minimum on a byte";
    0xff20fc00 0x78205000 LdsminH "ldsmin" Atomic Lse "atomic signed minimum on a halfword";
    0xff20fc00 0x38206000 LdumaxB "ldumax" Atomic Lse "atomic unsigned maximum on a byte";
    0xff20fc00 0x78206000 LdumaxH "ldumax" Atomic Lse "atomic unsigned maximum on a halfword";
    0xff20fc00 0x38207000 LduminB "ldumin" Atomic Lse "atomic unsigned minimum on a byte";
    0xff20fc00 0x78207000 LduminH "ldumin" Atomic Lse "atomic unsigned minimum on a halfword";
    0xff20fc00 0x38208000 SwpB    "swp"    Atomic Lse "atomic swap of a byte";
    0xff20fc00 0x78208000 SwpH    "swp"    Atomic Lse "atomic swap of a halfword";

    // -- Data processing (register): logical, shifted -----------------------
    0x7f200000 0x0a000000 AndShift  "and"  ShiftedReg Base "bitwise AND with a shifted register";
    0x7f200000 0x0a200000 BicShift  "bic"  ShiftedReg Base "bitwise AND with an inverted shifted register";
    0x7f200000 0x2a000000 OrrShift  "orr"  ShiftedReg Base "bitwise OR with a shifted register";
    0x7f200000 0x2a200000 OrnShift  "orn"  ShiftedReg Base "bitwise OR with an inverted shifted register";
    0x7f200000 0x4a000000 EorShift  "eor"  ShiftedReg Base "bitwise exclusive-OR with a shifted register";
    0x7f200000 0x4a200000 EonShift  "eon"  ShiftedReg Base "bitwise exclusive-OR with an inverted shifted register";
    0x7f200000 0x6a000000 AndsShift "ands" ShiftedReg Base "bitwise AND with a shifted register, setting the flags";
    0x7f200000 0x6a200000 BicsShift "bics" ShiftedReg Base "bitwise AND with an inverted shifted register, setting the flags";

    // -- Data processing (register): add/subtract ---------------------------
    0x7f200000 0x0b000000 AddShift  "add"  ShiftedReg Base "add a shifted register";
    0x7f200000 0x2b000000 AddsShift "adds" ShiftedReg Base "add a shifted register, setting the flags";
    0x7f200000 0x4b000000 SubShift  "sub"  ShiftedReg Base "subtract a shifted register";
    0x7f200000 0x6b000000 SubsShift "subs" ShiftedReg Base "subtract a shifted register, setting the flags";
    0x7fe00000 0x0b200000 AddExt    "add"  AddSubExt  Base "add an extended register";
    0x7fe00000 0x2b200000 AddsExt   "adds" AddSubExtS Base "add an extended register, setting the flags";
    0x7fe00000 0x4b200000 SubExt    "sub"  AddSubExt  Base "subtract an extended register";
    0x7fe00000 0x6b200000 SubsExt   "subs" AddSubExtS Base "subtract an extended register, setting the flags";
    0x7fe0fc00 0x1a000000 Adc       "adc"  ThreeReg   Base "add with carry";
    0x7fe0fc00 0x3a000000 Adcs      "adcs" ThreeReg   Base "add with carry, setting the flags";
    0x7fe0fc00 0x5a000000 Sbc       "sbc"  ThreeReg   Base "subtract with carry";
    0x7fe0fc00 0x7a000000 Sbcs      "sbcs" ThreeReg   Base "subtract with carry, setting the flags";

    // -- Data processing (register): conditional ----------------------------
    0x7fe00c10 0x3a400000 CcmnReg "ccmn"  CondCmpReg Base "conditionally compare negative, register";
    0x7fe00c10 0x7a400000 CcmpReg "ccmp"  CondCmpReg Base "conditionally compare, register";
    0x7fe00c10 0x3a400800 CcmnImm "ccmn"  CondCmpImm Base "conditionally compare negative, immediate";
    0x7fe00c10 0x7a400800 CcmpImm "ccmp"  CondCmpImm Base "conditionally compare, immediate";
    0x7fe00c00 0x1a800000 Csel    "csel"  CondSel    Base "conditional select";
    0x7fe00c00 0x1a800400 Csinc   "csinc" CondSel    Base "conditional select, incrementing the alternative";
    0x7fe00c00 0x5a800000 Csinv   "csinv" CondSel    Base "conditional select, inverting the alternative";
    0x7fe00c00 0x5a800400 Csneg   "csneg" CondSel    Base "conditional select, negating the alternative";

    // -- Data processing (register): two-source -----------------------------
    0x7fe0fc00 0x1ac00800 Udiv    "udiv"    ThreeReg Base  "unsigned divide";
    0x7fe0fc00 0x1ac00c00 Sdiv    "sdiv"    ThreeReg Base  "signed divide";
    0x7fe0fc00 0x1ac02000 Lslv    "lslv"    ThreeReg Base  "logical shift left by a register";
    0x7fe0fc00 0x1ac02400 Lsrv    "lsrv"    ThreeReg Base  "logical shift right by a register";
    0x7fe0fc00 0x1ac02800 Asrv    "asrv"    ThreeReg Base  "arithmetic shift right by a register";
    0x7fe0fc00 0x1ac02c00 Rorv    "rorv"    ThreeReg Base  "rotate right by a register";
    0xffe0fc00 0x1ac04000 Crc32b  "crc32b"  CrcReg   Crc32 "CRC-32 checksum over a byte";
    0xffe0fc00 0x1ac04400 Crc32h  "crc32h"  CrcReg   Crc32 "CRC-32 checksum over a halfword";
    0xffe0fc00 0x1ac04800 Crc32w  "crc32w"  CrcReg   Crc32 "CRC-32 checksum over a word";
    0xffe0fc00 0x9ac04c00 Crc32x  "crc32x"  CrcReg   Crc32 "CRC-32 checksum over a doubleword";
    0xffe0fc00 0x1ac05000 Crc32cb "crc32cb" CrcReg   Crc32 "CRC-32C checksum over a byte";
    0xffe0fc00 0x1ac05400 Crc32ch "crc32ch" CrcReg   Crc32 "CRC-32C checksum over a halfword";
    0xffe0fc00 0x1ac05800 Crc32cw "crc32cw" CrcReg   Crc32 "CRC-32C checksum over a word";
    0xffe0fc00 0x9ac05c00 Crc32cx "crc32cx" CrcReg   Crc32 "CRC-32C checksum over a doubleword";
    0xffe0fc00 0x9ac03000 Pacga   "pacga"   PacGa    PAuth "compute a 32-bit generic authentication code";

    // -- Data processing (register): one-source -----------------------------
    0x7ffffc00 0x5ac00000 Rbit  "rbit"  TwoReg Base "reverse the bit order";
    0x7ffffc00 0x5ac00400 Rev16 "rev16" TwoReg Base "reverse the bytes in each halfword";
    0xfffffc00 0x5ac00800 RevW  "rev"   TwoReg Base "reverse the bytes of a word";
    0xfffffc00 0xdac00800 Rev32 "rev32" TwoReg Base "reverse the bytes in each word";
    0xfffffc00 0xdac00c00 RevX  "rev"   TwoReg Base "reverse the bytes of a doubleword";
    0x7ffffc00 0x5ac01000 Clz   "clz"   TwoReg Base "count leading zeroes";
    0x7ffffc00 0x5ac01400 Cls   "cls"   TwoReg Base "count leading sign bits";
    // The pointer-authentication group (DDI 0487 C6.2, "Integer" class):
    // `opcode2 == 0b00001` with `Z` at bit 13 and the operation in bits
    // 12:10. The `Z` forms require `Rn == 0b11111` and fix it in the mask;
    // `Z` set with another `Rn` matches nothing, which is the UNDEFINED the
    // decode pseudocode raises.
    0xfffffc00 0xdac10000 Pacia  "pacia"  PacReg  PAuth "sign an instruction address with key A";
    0xfffffc00 0xdac10400 Pacib  "pacib"  PacReg  PAuth "sign an instruction address with key B";
    0xfffffc00 0xdac10800 Pacda  "pacda"  PacReg  PAuth "sign a data address with key A";
    0xfffffc00 0xdac10c00 Pacdb  "pacdb"  PacReg  PAuth "sign a data address with key B";
    0xfffffc00 0xdac11000 Autia  "autia"  PacReg  PAuth "authenticate an instruction address with key A";
    0xfffffc00 0xdac11400 Autib  "autib"  PacReg  PAuth "authenticate an instruction address with key B";
    0xfffffc00 0xdac11800 Autda  "autda"  PacReg  PAuth "authenticate a data address with key A";
    0xfffffc00 0xdac11c00 Autdb  "autdb"  PacReg  PAuth "authenticate a data address with key B";
    0xffffffe0 0xdac123e0 Paciza "paciza" PacZero PAuth "sign an instruction address with key A and a zero modifier";
    0xffffffe0 0xdac127e0 Pacizb "pacizb" PacZero PAuth "sign an instruction address with key B and a zero modifier";
    0xffffffe0 0xdac12be0 Pacdza "pacdza" PacZero PAuth "sign a data address with key A and a zero modifier";
    0xffffffe0 0xdac12fe0 Pacdzb "pacdzb" PacZero PAuth "sign a data address with key B and a zero modifier";
    0xffffffe0 0xdac133e0 Autiza "autiza" PacZero PAuth "authenticate an instruction address with key A and a zero modifier";
    0xffffffe0 0xdac137e0 Autizb "autizb" PacZero PAuth "authenticate an instruction address with key B and a zero modifier";
    0xffffffe0 0xdac13be0 Autdza "autdza" PacZero PAuth "authenticate a data address with key A and a zero modifier";
    0xffffffe0 0xdac13fe0 Autdzb "autdzb" PacZero PAuth "authenticate a data address with key B and a zero modifier";
    0xffffffe0 0xdac143e0 Xpaci  "xpaci"  PacZero PAuth "strip the authentication code from an instruction address";
    0xffffffe0 0xdac147e0 Xpacd  "xpacd"  PacZero PAuth "strip the authentication code from a data address";

    // -- Data processing (register): three-source ---------------------------
    0x7fe08000 0x1b000000 Madd   "madd"   FourReg  Base "multiply and add";
    0x7fe08000 0x1b008000 Msub   "msub"   FourReg  Base "multiply and subtract";
    0xffe08000 0x9b200000 Smaddl "smaddl" FourReg  Base "signed multiply-add of two words into a doubleword";
    0xffe08000 0x9b208000 Smsubl "smsubl" FourReg  Base "signed multiply-subtract of two words from a doubleword";
    0xffe08000 0x9ba00000 Umaddl "umaddl" FourReg  Base "unsigned multiply-add of two words into a doubleword";
    0xffe08000 0x9ba08000 Umsubl "umsubl" FourReg  Base "unsigned multiply-subtract of two words from a doubleword";
    0xffe0fc00 0x9b407c00 Smulh  "smulh"  ThreeReg Base "signed multiply, high half";
    0xffe0fc00 0x9bc07c00 Umulh  "umulh"  ThreeReg Base "unsigned multiply, high half";
    // -- Scalar floating point: data processing (1 source) -----------------
    //
    // `ptype` (bits 23:22) is deliberately *not* fixed by these masks: it
    // names the precision, and one row per precision would be three rows
    // describing the same instruction. The interpreter reads it with
    // `fp::Prec::from_ptype`, which rejects the unallocated `0b10` and — with
    // no `FEAT_FP16` here — the arithmetic uses of `0b11`.
    0xff3ffc00 0x1e204000 Fmov   "fmov"   FpOneSrc Fp "move a floating-point register";
    0xff3ffc00 0x1e20c000 Fabs   "fabs"   FpOneSrc Fp "floating-point absolute value";
    0xff3ffc00 0x1e214000 Fneg   "fneg"   FpOneSrc Fp "floating-point negate";
    0xff3ffc00 0x1e21c000 Fsqrt  "fsqrt"  FpOneSrc Fp "floating-point square root";
    // FEAT_BF16's `BFCVT Hd, Sn` is `FCVT`'s encoding with `opc` 0b10, the
    // destination type `FCVT` leaves unallocated — so its row sits here,
    // ahead of the row it would otherwise be shadowed by (decode takes the
    // first match). Without the feature the word falls through to `Fcvt`,
    // which refuses `opc` 0b10 as it always has.
    0xfffffc00 0x1e634000 Bfcvt  "bfcvt"  Bf16Cvt  Bf16 "convert a single to BFloat16";
    0xff3e7c00 0x1e224000 Fcvt   "fcvt"   FpCvt    Fp "convert between floating-point precisions";
    0xff3ffc00 0x1e244000 Frintn "frintn" FpOneSrc Fp "round to an integral value, ties to even";
    0xff3ffc00 0x1e24c000 Frintp "frintp" FpOneSrc Fp "round to an integral value, toward +infinity";
    0xff3ffc00 0x1e254000 Frintm "frintm" FpOneSrc Fp "round to an integral value, toward -infinity";
    0xff3ffc00 0x1e25c000 Frintz "frintz" FpOneSrc Fp "round to an integral value, toward zero";
    0xff3ffc00 0x1e264000 Frinta "frinta" FpOneSrc Fp "round to an integral value, ties away from zero";
    0xff3ffc00 0x1e274000 Frintx "frintx" FpOneSrc Fp "round to an integral value, current mode, signalling inexact";
    0xff3ffc00 0x1e27c000 Frinti "frinti" FpOneSrc Fp "round to an integral value, current mode";

    // -- Scalar floating point: data processing (2 source) -----------------
    0xff20fc00 0x1e200800 Fmul   "fmul"   FpTwoSrc Fp "floating-point multiply";
    0xff20fc00 0x1e201800 Fdiv   "fdiv"   FpTwoSrc Fp "floating-point divide";
    0xff20fc00 0x1e202800 Fadd   "fadd"   FpTwoSrc Fp "floating-point add";
    0xff20fc00 0x1e203800 Fsub   "fsub"   FpTwoSrc Fp "floating-point subtract";
    0xff20fc00 0x1e204800 Fmax   "fmax"   FpTwoSrc Fp "floating-point maximum, propagating a NaN";
    0xff20fc00 0x1e205800 Fmin   "fmin"   FpTwoSrc Fp "floating-point minimum, propagating a NaN";
    0xff20fc00 0x1e206800 Fmaxnm "fmaxnm" FpTwoSrc Fp "floating-point maximum, preferring a number to a quiet NaN";
    0xff20fc00 0x1e207800 Fminnm "fminnm" FpTwoSrc Fp "floating-point minimum, preferring a number to a quiet NaN";
    0xff20fc00 0x1e208800 Fnmul  "fnmul"  FpTwoSrc Fp "floating-point multiply, negating the result";

    // -- Scalar floating point: data processing (3 source) -----------------
    0xff208000 0x1f000000 Fmadd  "fmadd"  FpThreeSrc Fp "fused multiply-add";
    0xff208000 0x1f008000 Fmsub  "fmsub"  FpThreeSrc Fp "fused multiply-subtract";
    0xff208000 0x1f200000 Fnmadd "fnmadd" FpThreeSrc Fp "fused negated multiply-add";
    0xff208000 0x1f208000 Fnmsub "fnmsub" FpThreeSrc Fp "fused negated multiply-subtract";

    // -- Scalar floating point: compare ------------------------------------
    0xff20fc1f 0x1e202000 Fcmp      "fcmp"  FpCmp Fp "floating-point compare, quiet";
    0xff20fc1f 0x1e202008 FcmpZero  "fcmp"  FpCmp Fp "floating-point compare with zero, quiet";
    0xff20fc1f 0x1e202010 Fcmpe     "fcmpe" FpCmp Fp "floating-point compare, signalling on any NaN";
    0xff20fc1f 0x1e202018 FcmpeZero "fcmpe" FpCmp Fp "floating-point compare with zero, signalling on any NaN";

    // -- Scalar floating point: conditional --------------------------------
    0xff200c10 0x1e200400 Fccmp  "fccmp"  FpCondCmp Fp "conditional floating-point compare, quiet";
    0xff200c10 0x1e200410 Fccmpe "fccmpe" FpCondCmp Fp "conditional floating-point compare, signalling on any NaN";
    0xff200c00 0x1e200c00 Fcsel  "fcsel"  FpCondSel Fp "floating-point conditional select";
    0xff201fe0 0x1e201000 FmovImm "fmov"  FpImm     Fp "move an expanded 8-bit floating-point immediate";

    // -- Conversion between floating point and a general register ----------
    //
    // `sf` (bit 31) and `ptype` are both free here for the same reason as
    // above: they name the integer and floating-point widths, and every valid
    // combination is one instruction with one behaviour. The interpreter
    // rejects the combinations DDI 0487 leaves unallocated.
    0x7f3ffc00 0x1e200000 Fcvtns   "fcvtns" FpIntCvt Fp "convert to a signed integer, ties to even";
    0x7f3ffc00 0x1e210000 Fcvtnu   "fcvtnu" FpIntCvt Fp "convert to an unsigned integer, ties to even";
    0x7f3ffc00 0x1e220000 Scvtf    "scvtf"  FpIntCvt Fp "convert a signed integer to floating point";
    0x7f3ffc00 0x1e230000 Ucvtf    "ucvtf"  FpIntCvt Fp "convert an unsigned integer to floating point";
    0x7f3ffc00 0x1e240000 Fcvtas   "fcvtas" FpIntCvt Fp "convert to a signed integer, ties away from zero";
    0x7f3ffc00 0x1e250000 Fcvtau   "fcvtau" FpIntCvt Fp "convert to an unsigned integer, ties away from zero";
    0x7f3ffc00 0x1e260000 FmovToGp "fmov"   FpIntCvt Fp "move a floating-point register to a general one";
    0x7f3ffc00 0x1e270000 FmovToFp "fmov"   FpIntCvt Fp "move a general register to a floating-point one";
    0x7f3ffc00 0x1e280000 Fcvtps   "fcvtps" FpIntCvt Fp "convert to a signed integer, toward +infinity";
    0x7f3ffc00 0x1e290000 Fcvtpu   "fcvtpu" FpIntCvt Fp "convert to an unsigned integer, toward +infinity";
    0x7f3ffc00 0x1e2e0000 FmovHiToGp "fmov" FpIntCvt Fp "move the top half of a vector register to a general one";
    0x7f3ffc00 0x1e2f0000 FmovGpToHi "fmov" FpIntCvt Fp "move a general register into the top half of a vector one";
    0x7f3ffc00 0x1e300000 Fcvtms   "fcvtms" FpIntCvt Fp "convert to a signed integer, toward -infinity";
    0x7f3ffc00 0x1e310000 Fcvtmu   "fcvtmu" FpIntCvt Fp "convert to an unsigned integer, toward -infinity";
    0x7f3ffc00 0x1e380000 Fcvtzs   "fcvtzs" FpIntCvt Fp "convert to a signed integer, toward zero";
    0x7f3ffc00 0x1e390000 Fcvtzu   "fcvtzu" FpIntCvt Fp "convert to an unsigned integer, toward zero";

    // -- Conversion with a fixed-point scale -------------------------------
    0x7f3f0000 0x1e020000 ScvtfFix  "scvtf"  FpFixCvt Fp "convert a signed fixed-point value to floating point";
    0x7f3f0000 0x1e030000 UcvtfFix  "ucvtf"  FpFixCvt Fp "convert an unsigned fixed-point value to floating point";
    0x7f3f0000 0x1e180000 FcvtzsFix "fcvtzs" FpFixCvt Fp "convert to a signed fixed-point value, toward zero";
    0x7f3f0000 0x1e190000 FcvtzuFix "fcvtzu" FpFixCvt Fp "convert to an unsigned fixed-point value, toward zero";

    // -- SIMD&FP loads and stores ------------------------------------------
    //
    // One row per direction rather than one per width: `LDR B0`, `LDR H0`,
    // `LDR S0`, `LDR D0` and `LDR Q0` are all spelled **`ldr`**, with the
    // width in the register name, so five rows would name one instruction
    // five times. Bit 22 is the load/store bit and is fixed; `size` (31:30)
    // and `opc<1>` (bit 23) together give the width and stay free.
    0x3f000000 0x1c000000 LdrLitV  "ldr"  LoadFpLiteral  Fp "load a SIMD&FP register from a PC-relative literal";
    0x3f400000 0x3d000000 StrVImm  "str"  LdStFpUImm     Fp "store a SIMD&FP register";
    0x3f400000 0x3d400000 LdrVImm  "ldr"  LdStFpUImm     Fp "load a SIMD&FP register";
    0x3f600c00 0x3c000000 SturV    "stur" LdStFpUnscaled Fp "store a SIMD&FP register, unscaled offset";
    0x3f600c00 0x3c400000 LdurV    "ldur" LdStFpUnscaled Fp "load a SIMD&FP register, unscaled offset";
    0x3f600c00 0x3c000400 StrVPost "str"  LdStFpPost     Fp "store a SIMD&FP register, post-indexed";
    0x3f600c00 0x3c400400 LdrVPost "ldr"  LdStFpPost     Fp "load a SIMD&FP register, post-indexed";
    0x3f600c00 0x3c000c00 StrVPre  "str"  LdStFpPre      Fp "store a SIMD&FP register, pre-indexed";
    0x3f600c00 0x3c400c00 LdrVPre  "ldr"  LdStFpPre      Fp "load a SIMD&FP register, pre-indexed";
    0x3f600c00 0x3c200800 StrVReg  "str"  LdStFpRegOff   Fp "store a SIMD&FP register, register offset";
    0x3f600c00 0x3c600800 LdrVReg  "ldr"  LdStFpRegOff   Fp "load a SIMD&FP register, register offset";
    0x3fc00000 0x2c000000 StnpV    "stnp" LdStFpPairOff  Fp "store a pair of SIMD&FP registers, non-temporal";
    0x3fc00000 0x2c400000 LdnpV    "ldnp" LdStFpPairOff  Fp "load a pair of SIMD&FP registers, non-temporal";
    0x3fc00000 0x2c800000 StpVPost "stp"  LdStFpPairPost Fp "store a pair of SIMD&FP registers, post-indexed";
    0x3fc00000 0x2cc00000 LdpVPost "ldp"  LdStFpPairPost Fp "load a pair of SIMD&FP registers, post-indexed";
    0x3fc00000 0x2d000000 StpVOff  "stp"  LdStFpPairOff  Fp "store a pair of SIMD&FP registers";
    0x3fc00000 0x2d400000 LdpVOff  "ldp"  LdStFpPairOff  Fp "load a pair of SIMD&FP registers";
    0x3fc00000 0x2d800000 StpVPre  "stp"  LdStFpPairPre  Fp "store a pair of SIMD&FP registers, pre-indexed";
    0x3fc00000 0x2dc00000 LdpVPre  "ldp"  LdStFpPairPre  Fp "load a pair of SIMD&FP registers, pre-indexed";

    // -- Advanced SIMD: modified immediate -----------------------------------
    0xbff89c00 0x0f000400 MoviShift "movi" VecModImm AdvSimd "move a shifted 8-bit immediate into each 32-bit lane";
    0xbff8dc00 0x0f008400 MoviShiftH "movi" VecModImm AdvSimd "move a shifted 8-bit immediate into each 16-bit lane";
    0xbff8ec00 0x0f00c400 MoviMsl "movi" VecModImm AdvSimd "move an 8-bit immediate into each 32-bit lane, shifting ones in";
    0xbff8fc00 0x0f00e400 MoviByte "movi" VecModImm AdvSimd "move an 8-bit immediate into every byte";
    0xbff8fc00 0x0f00f400 FmovVecS "fmov" VecModImm AdvSimd "move an expanded 8-bit immediate into each single-precision lane";
    // FEAT_FP16's halfword form (`o2` set), here rather than with the other
    // FP16 rows because the shift-by-immediate rows below leave `immh` free
    // and would otherwise shadow it, as they would every modified immediate.
    0xbff8fc00 0x0f00fc00 FmovVecH "fmov" Fp16Imm Fp16 "move an expanded 8-bit immediate into each half-precision lane";
    0xbff89c00 0x0f001400 OrrVecImm "orr" VecModImm AdvSimd "bitwise OR a shifted 8-bit immediate into each 32-bit lane";
    0xbff8dc00 0x0f009400 OrrVecImmH "orr" VecModImm AdvSimd "bitwise OR a shifted 8-bit immediate into each 16-bit lane";
    0xbff89c00 0x2f000400 MvniShift "mvni" VecModImm AdvSimd "move the inverse of a shifted 8-bit immediate into each 32-bit lane";
    0xbff8dc00 0x2f008400 MvniShiftH "mvni" VecModImm AdvSimd "move the inverse of a shifted 8-bit immediate into each 16-bit lane";
    0xbff8ec00 0x2f00c400 MvniMsl "mvni" VecModImm AdvSimd "move the inverse of an 8-bit immediate shifted with ones";
    0xbff8fc00 0x2f00e400 MoviWide "movi" VecModImm AdvSimd "move a bytewise-expanded immediate into a 64-bit lane";
    0xbff8fc00 0x2f00f400 FmovVecD "fmov" VecModImm AdvSimd "move an expanded 8-bit immediate into each double-precision lane";
    0xbff89c00 0x2f001400 BicVecImm "bic" VecModImm AdvSimd "bitwise clear a shifted 8-bit immediate in each 32-bit lane";
    0xbff8dc00 0x2f009400 BicVecImmH "bic" VecModImm AdvSimd "bitwise clear a shifted 8-bit immediate in each 16-bit lane";

    // -- Advanced SIMD: copy between lanes and general registers -------------
    0xbfe0fc00 0x0e000400 DupElem "dup" VecDupElem AdvSimd "duplicate a vector element into every lane";
    0xbfe0fc00 0x0e000c00 DupGen "dup" VecDupGen AdvSimd "duplicate a general register into every lane";
    0xffe0fc00 0x4e001c00 InsGen "ins" VecInsGen AdvSimd "insert a general register into one lane";
    0xbfe0fc00 0x0e002c00 Smov "smov" VecToGp AdvSimd "move a lane to a general register, sign-extended";
    0xbfe0fc00 0x0e003c00 Umov "umov" VecToGp AdvSimd "move a lane to a general register, zero-extended";
    0xffe08400 0x6e000400 InsElem "ins" VecInsElem AdvSimd "insert one vector element into another";

    // -- Advanced SIMD: three registers of the same shape, integer -----------
    0xbf20fc00 0x0e203400 CmgtVec "cmgt" VecThreeSame AdvSimd "compare lanes signed greater than";
    0xbf20fc00 0x0e203c00 CmgeVec "cmge" VecThreeSame AdvSimd "compare lanes signed greater than or equal";
    0xbf20fc00 0x2e203400 CmhiVec "cmhi" VecThreeSame AdvSimd "compare lanes unsigned higher";
    0xbf20fc00 0x2e203c00 CmhsVec "cmhs" VecThreeSame AdvSimd "compare lanes unsigned higher or same";
    0xbf20fc00 0x0e204400 SshlVec "sshl" VecThreeSame AdvSimd "shift lanes left by a signed register amount";
    0xbf20fc00 0x2e204400 UshlVec "ushl" VecThreeSame AdvSimd "shift lanes left by an unsigned register amount";
    0xbf20fc00 0x0e206400 SmaxVec "smax" VecThreeSame AdvSimd "signed maximum of each lane pair";
    0xbf20fc00 0x0e206c00 SminVec "smin" VecThreeSame AdvSimd "signed minimum of each lane pair";
    0xbf20fc00 0x2e206400 UmaxVec "umax" VecThreeSame AdvSimd "unsigned maximum of each lane pair";
    0xbf20fc00 0x2e206c00 UminVec "umin" VecThreeSame AdvSimd "unsigned minimum of each lane pair";
    0xbf20fc00 0x0e207400 SabdVec "sabd" VecThreeSame AdvSimd "signed absolute difference of each lane pair";
    0xbf20fc00 0x2e207400 UabdVec "uabd" VecThreeSame AdvSimd "unsigned absolute difference of each lane pair";
    0xbf20fc00 0x0e208400 AddVec "add" VecThreeSame AdvSimd "add lanewise";
    0xbf20fc00 0x2e208400 SubVec "sub" VecThreeSame AdvSimd "subtract lanewise";
    0xbf20fc00 0x0e208c00 CmtstVec "cmtst" VecThreeSame AdvSimd "compare lanes for a common set bit";
    0xbf20fc00 0x2e208c00 CmeqVec "cmeq" VecThreeSame AdvSimd "compare lanes for equality";
    0xbf20fc00 0x0e209400 MlaVec "mla" VecThreeSame AdvSimd "multiply and accumulate lanewise";
    0xbf20fc00 0x2e209400 MlsVec "mls" VecThreeSame AdvSimd "multiply and subtract lanewise";
    0xbf20fc00 0x0e209c00 MulVec "mul" VecThreeSame AdvSimd "multiply lanewise";
    0xbf20fc00 0x0e20a400 SmaxpVec "smaxp" VecThreeSame AdvSimd "pairwise signed maximum";
    0xbf20fc00 0x0e20ac00 SminpVec "sminp" VecThreeSame AdvSimd "pairwise signed minimum";
    0xbf20fc00 0x2e20a400 UmaxpVec "umaxp" VecThreeSame AdvSimd "pairwise unsigned maximum";
    0xbf20fc00 0x2e20ac00 UminpVec "uminp" VecThreeSame AdvSimd "pairwise unsigned minimum";
    0xbf20fc00 0x0e20bc00 AddpVec "addp" VecThreeSame AdvSimd "pairwise add";

    // -- Advanced SIMD: three registers of the same shape, saturating and ----
    // -- rounding ------------------------------------------------------------
    //
    // The halving and rounding-halving adds keep a sum inside the element by
    // shifting it right rather than by clamping, so they set no flag; every
    // `Q`-prefixed row below can clamp, and each one that does sets `FPSR.QC`.
    0xbf20fc00 0x0e200400 ShaddVec "shadd" VecThreeSame AdvSimd "add lanes signed and halve the result";
    0xbf20fc00 0x2e200400 UhaddVec "uhadd" VecThreeSame AdvSimd "add lanes unsigned and halve the result";
    0xbf20fc00 0x0e200c00 SqaddVec "sqadd" VecThreeSame AdvSimd "add lanes signed, saturating";
    0xbf20fc00 0x2e200c00 UqaddVec "uqadd" VecThreeSame AdvSimd "add lanes unsigned, saturating";
    0xbf20fc00 0x0e201400 SrhaddVec "srhadd" VecThreeSame AdvSimd "add lanes signed and halve the result, rounding";
    0xbf20fc00 0x2e201400 UrhaddVec "urhadd" VecThreeSame AdvSimd "add lanes unsigned and halve the result, rounding";
    0xbf20fc00 0x0e202400 ShsubVec "shsub" VecThreeSame AdvSimd "subtract lanes signed and halve the result";
    0xbf20fc00 0x2e202400 UhsubVec "uhsub" VecThreeSame AdvSimd "subtract lanes unsigned and halve the result";
    0xbf20fc00 0x0e202c00 SqsubVec "sqsub" VecThreeSame AdvSimd "subtract lanes signed, saturating";
    0xbf20fc00 0x2e202c00 UqsubVec "uqsub" VecThreeSame AdvSimd "subtract lanes unsigned, saturating";
    0xbf20fc00 0x0e204c00 SqshlVec "sqshl" VecThreeSame AdvSimd "shift lanes left signed by a register amount, saturating";
    0xbf20fc00 0x2e204c00 UqshlVec "uqshl" VecThreeSame AdvSimd "shift lanes left unsigned by a register amount, saturating";
    0xbf20fc00 0x0e205400 SrshlVec "srshl" VecThreeSame AdvSimd "shift lanes signed by a register amount, rounding";
    0xbf20fc00 0x2e205400 UrshlVec "urshl" VecThreeSame AdvSimd "shift lanes unsigned by a register amount, rounding";
    0xbf20fc00 0x0e205c00 SqrshlVec "sqrshl" VecThreeSame AdvSimd "shift lanes signed by a register amount, rounding and saturating";
    0xbf20fc00 0x2e205c00 UqrshlVec "uqrshl" VecThreeSame AdvSimd "shift lanes unsigned by a register amount, rounding and saturating";
    0xbf20fc00 0x0e20b400 SqdmulhVec "sqdmulh" VecThreeSame AdvSimd "the high half of a doubled signed product, saturating";
    0xbf20fc00 0x2e20b400 SqrdmulhVec "sqrdmulh" VecThreeSame AdvSimd "the high half of a doubled signed product, rounding and saturating";

    // -- Advanced SIMD: three registers of the same shape, bitwise -----------
    0xbfe0fc00 0x0e201c00 AndVec "and" VecThreeSameLog AdvSimd "bitwise AND";
    0xbfe0fc00 0x0e601c00 BicVec "bic" VecThreeSameLog AdvSimd "bitwise AND with an inverted register";
    0xbfe0fc00 0x0ea01c00 OrrVec "orr" VecThreeSameLog AdvSimd "bitwise OR";
    0xbfe0fc00 0x0ee01c00 OrnVec "orn" VecThreeSameLog AdvSimd "bitwise OR with an inverted register";
    0xbfe0fc00 0x2e201c00 EorVec "eor" VecThreeSameLog AdvSimd "bitwise exclusive-OR";
    0xbfe0fc00 0x2e601c00 BslVec "bsl" VecThreeSameLog AdvSimd "bitwise select, the mask in the destination";
    0xbfe0fc00 0x2ea01c00 BitVec "bit" VecThreeSameLog AdvSimd "bitwise insert where the second source is set";
    0xbfe0fc00 0x2ee01c00 BifVec "bif" VecThreeSameLog AdvSimd "bitwise insert where the second source is clear";

    // -- Advanced SIMD: three registers of the same shape, floating point ----
    0xbfa0fc00 0x0e20c400 FmaxnmVec "fmaxnm" VecThreeSameFp AdvSimd "lanewise maximum, preferring a number";
    0xbfa0fc00 0x0ea0c400 FminnmVec "fminnm" VecThreeSameFp AdvSimd "lanewise minimum, preferring a number";
    0xbfa0fc00 0x0e20cc00 FmlaVec "fmla" VecThreeSameFp AdvSimd "lanewise fused multiply-add";
    0xbfa0fc00 0x0ea0cc00 FmlsVec "fmls" VecThreeSameFp AdvSimd "lanewise fused multiply-subtract";
    0xbfa0fc00 0x0e20d400 FaddVec "fadd" VecThreeSameFp AdvSimd "lanewise add";
    0xbfa0fc00 0x0ea0d400 FsubVec "fsub" VecThreeSameFp AdvSimd "lanewise subtract";
    0xbfa0fc00 0x0e20e400 FcmeqVec "fcmeq" VecThreeSameFp AdvSimd "lanewise compare for equality";
    0xbfa0fc00 0x0e20f400 FmaxVec "fmax" VecThreeSameFp AdvSimd "lanewise maximum, propagating a NaN";
    0xbfa0fc00 0x0ea0f400 FminVec "fmin" VecThreeSameFp AdvSimd "lanewise minimum, propagating a NaN";
    0xbfa0fc00 0x2e20c400 FmaxnmpVec "fmaxnmp" VecThreeSameFp AdvSimd "pairwise maximum, preferring a number";
    0xbfa0fc00 0x2ea0c400 FminnmpVec "fminnmp" VecThreeSameFp AdvSimd "pairwise minimum, preferring a number";
    0xbfa0fc00 0x2e20d400 FaddpVec "faddp" VecThreeSameFp AdvSimd "pairwise add";
    0xbfa0fc00 0x2ea0d400 FabdVec "fabd" VecThreeSameFp AdvSimd "lanewise absolute difference";
    0xbfa0fc00 0x2e20dc00 FmulVec "fmul" VecThreeSameFp AdvSimd "lanewise multiply";
    0xbfa0fc00 0x2e20e400 FcmgeVec "fcmge" VecThreeSameFp AdvSimd "lanewise compare greater than or equal";
    0xbfa0fc00 0x2ea0e400 FcmgtVec "fcmgt" VecThreeSameFp AdvSimd "lanewise compare greater than";
    0xbfa0fc00 0x2e20ec00 FacgeVec "facge" VecThreeSameFp AdvSimd "lanewise compare absolute values, greater or equal";
    0xbfa0fc00 0x2ea0ec00 FacgtVec "facgt" VecThreeSameFp AdvSimd "lanewise compare absolute values, greater";
    0xbfa0fc00 0x2e20f400 FmaxpVec "fmaxp" VecThreeSameFp AdvSimd "pairwise maximum, propagating a NaN";
    0xbfa0fc00 0x2ea0f400 FminpVec "fminp" VecThreeSameFp AdvSimd "pairwise minimum, propagating a NaN";
    0xbfa0fc00 0x2e20fc00 FdivVec "fdiv" VecThreeSameFp AdvSimd "lanewise divide";

    // -- Advanced SIMD: two registers, miscellaneous -------------------------
    0xbf3ffc00 0x0e200800 Rev64Vec "rev64" VecTwoMisc AdvSimd "reverse the elements in each doubleword";
    0xbf3ffc00 0x0e201800 Rev16Vec "rev16" VecTwoMisc AdvSimd "reverse the bytes in each halfword";
    0xbf3ffc00 0x2e200800 Rev32Vec "rev32" VecTwoMisc AdvSimd "reverse the elements in each word";
    0xbf3ffc00 0x0e204800 ClsVec "cls" VecTwoMisc AdvSimd "count leading sign bits lanewise";
    0xbf3ffc00 0x2e204800 ClzVec "clz" VecTwoMisc AdvSimd "count leading zeroes lanewise";
    0xbf3ffc00 0x0e205800 CntVec "cnt" VecTwoMisc AdvSimd "count the set bits in each byte";
    0xbffffc00 0x2e205800 NotVec "not" VecTwoMisc AdvSimd "bitwise NOT";
    0xbffffc00 0x2e605800 RbitVec "rbit" VecTwoMisc AdvSimd "reverse the bits in each byte";
    0xbf3ffc00 0x0e208800 CmgtZeroVec "cmgt" VecCmpZero AdvSimd "compare lanes greater than zero";
    0xbf3ffc00 0x0e209800 CmeqZeroVec "cmeq" VecCmpZero AdvSimd "compare lanes equal to zero";
    0xbf3ffc00 0x0e20a800 CmltZeroVec "cmlt" VecCmpZero AdvSimd "compare lanes less than zero";
    0xbf3ffc00 0x2e208800 CmgeZeroVec "cmge" VecCmpZero AdvSimd "compare lanes greater than or equal to zero";
    0xbf3ffc00 0x2e209800 CmleZeroVec "cmle" VecCmpZero AdvSimd "compare lanes less than or equal to zero";
    0xbf3ffc00 0x0e20b800 AbsVec "abs" VecTwoMisc AdvSimd "absolute value lanewise";
    0xbf3ffc00 0x2e20b800 NegVec "neg" VecTwoMisc AdvSimd "negate lanewise";
    0xbf3ffc00 0x0e203800 SuqaddVec "suqadd" VecTwoMisc AdvSimd "accumulate an unsigned value into a signed lane, saturating";
    0xbf3ffc00 0x2e203800 UsqaddVec "usqadd" VecTwoMisc AdvSimd "accumulate a signed value into an unsigned lane, saturating";
    0xbf3ffc00 0x0e207800 SqabsVec "sqabs" VecTwoMisc AdvSimd "absolute value lanewise, saturating";
    0xbf3ffc00 0x2e207800 SqnegVec "sqneg" VecTwoMisc AdvSimd "negate lanewise, saturating";
    0xbf3ffc00 0x0e212800 XtnVec "xtn" VecNarrow AdvSimd "extract the low half of each lane";
    0xbf3ffc00 0x2e212800 SqxtunVec "sqxtun" VecNarrow AdvSimd "extract narrower lanes from signed ones, saturating unsigned";
    0xbf3ffc00 0x0e214800 SqxtnVec "sqxtn" VecNarrow AdvSimd "extract narrower lanes, saturating signed";
    0xbf3ffc00 0x2e214800 UqxtnVec "uqxtn" VecNarrow AdvSimd "extract narrower lanes, saturating unsigned";
    0xbfbffc00 0x0e216800 FcvtnVec "fcvtn" VecNarrow AdvSimd "convert lanes to a narrower floating-point format";
    0xbfbffc00 0x0e217800 FcvtlVec "fcvtl" VecWiden AdvSimd "convert lanes to a wider floating-point format";
    0xbfbffc00 0x0ea0c800 FcmgtZeroVec "fcmgt" VecCmpZeroFp AdvSimd "compare lanes greater than zero";
    0xbfbffc00 0x0ea0d800 FcmeqZeroVec "fcmeq" VecCmpZeroFp AdvSimd "compare lanes equal to zero";
    0xbfbffc00 0x0ea0e800 FcmltZeroVec "fcmlt" VecCmpZeroFp AdvSimd "compare lanes less than zero";
    0xbfbffc00 0x2ea0c800 FcmgeZeroVec "fcmge" VecCmpZeroFp AdvSimd "compare lanes greater than or equal to zero";
    0xbfbffc00 0x2ea0d800 FcmleZeroVec "fcmle" VecCmpZeroFp AdvSimd "compare lanes less than or equal to zero";
    0xbfbffc00 0x0ea0f800 FabsVec "fabs" VecTwoMiscFp AdvSimd "absolute value lanewise";
    0xbfbffc00 0x2ea0f800 FnegVec "fneg" VecTwoMiscFp AdvSimd "negate lanewise";
    0xbfbffc00 0x2ea1f800 FsqrtVec "fsqrt" VecTwoMiscFp AdvSimd "square root lanewise";
    0xbfbffc00 0x0e218800 FrintnVec "frintn" VecTwoMiscFp AdvSimd "round lanes to an integral value, ties to even";
    0xbfbffc00 0x0e219800 FrintmVec "frintm" VecTwoMiscFp AdvSimd "round lanes toward -infinity";
    0xbfbffc00 0x0ea18800 FrintpVec "frintp" VecTwoMiscFp AdvSimd "round lanes toward +infinity";
    0xbfbffc00 0x0ea19800 FrintzVec "frintz" VecTwoMiscFp AdvSimd "round lanes toward zero";
    0xbfbffc00 0x2e218800 FrintaVec "frinta" VecTwoMiscFp AdvSimd "round lanes, ties away from zero";
    0xbfbffc00 0x2e219800 FrintxVec "frintx" VecTwoMiscFp AdvSimd "round lanes in the current mode, signalling inexact";
    0xbfbffc00 0x2ea19800 FrintiVec "frinti" VecTwoMiscFp AdvSimd "round lanes in the current mode";
    0xbfbffc00 0x0e21a800 FcvtnsVec "fcvtns" VecTwoMiscFp AdvSimd "convert lanes to signed integers, ties to even";
    0xbfbffc00 0x0e21b800 FcvtmsVec "fcvtms" VecTwoMiscFp AdvSimd "convert lanes to signed integers, toward -infinity";
    0xbfbffc00 0x0e21c800 FcvtasVec "fcvtas" VecTwoMiscFp AdvSimd "convert lanes to signed integers, ties away";
    0xbfbffc00 0x0e21d800 ScvtfVec "scvtf" VecTwoMiscFp AdvSimd "convert signed integer lanes to floating point";
    0xbfbffc00 0x0ea1a800 FcvtpsVec "fcvtps" VecTwoMiscFp AdvSimd "convert lanes to signed integers, toward +infinity";
    0xbfbffc00 0x0ea1b800 FcvtzsVec "fcvtzs" VecTwoMiscFp AdvSimd "convert lanes to signed integers, toward zero";
    0xbfbffc00 0x2e21a800 FcvtnuVec "fcvtnu" VecTwoMiscFp AdvSimd "convert lanes to unsigned integers, ties to even";
    0xbfbffc00 0x2e21b800 FcvtmuVec "fcvtmu" VecTwoMiscFp AdvSimd "convert lanes to unsigned integers, toward -infinity";
    0xbfbffc00 0x2e21c800 FcvtauVec "fcvtau" VecTwoMiscFp AdvSimd "convert lanes to unsigned integers, ties away";
    0xbfbffc00 0x2e21d800 UcvtfVec "ucvtf" VecTwoMiscFp AdvSimd "convert unsigned integer lanes to floating point";
    0xbfbffc00 0x2ea1a800 FcvtpuVec "fcvtpu" VecTwoMiscFp AdvSimd "convert lanes to unsigned integers, toward +infinity";
    0xbfbffc00 0x2ea1b800 FcvtzuVec "fcvtzu" VecTwoMiscFp AdvSimd "convert lanes to unsigned integers, toward zero";

    // -- Advanced SIMD: reductions across the lanes --------------------------
    0xbf3ffc00 0x0e303800 SaddlvVec "saddlv" VecAcross AdvSimd "add the lanes signed into a wider destination";
    0xbf3ffc00 0x2e303800 UaddlvVec "uaddlv" VecAcross AdvSimd "add the lanes unsigned into a wider destination";
    0xbf3ffc00 0x0e30a800 SmaxvVec "smaxv" VecAcross AdvSimd "signed maximum across the lanes";
    0xbf3ffc00 0x0e31a800 SminvVec "sminv" VecAcross AdvSimd "signed minimum across the lanes";
    0xbf3ffc00 0x2e30a800 UmaxvVec "umaxv" VecAcross AdvSimd "unsigned maximum across the lanes";
    0xbf3ffc00 0x2e31a800 UminvVec "uminv" VecAcross AdvSimd "unsigned minimum across the lanes";
    0xbf3ffc00 0x0e31b800 AddvVec "addv" VecAcross AdvSimd "add across the lanes";
    0xbfbffc00 0x2e30c800 FmaxnmvVec "fmaxnmv" VecAcrossFp AdvSimd "maximum across the lanes, preferring a number";
    0xbfbffc00 0x2eb0c800 FminnmvVec "fminnmv" VecAcrossFp AdvSimd "minimum across the lanes, preferring a number";
    0xbfbffc00 0x2e30f800 FmaxvVec "fmaxv" VecAcrossFp AdvSimd "maximum across the lanes, propagating a NaN";
    0xbfbffc00 0x2eb0f800 FminvVec "fminv" VecAcrossFp AdvSimd "minimum across the lanes, propagating a NaN";

    // -- Advanced SIMD: permutes ---------------------------------------------
    0xbf20fc00 0x0e001800 Uzp1Vec "uzp1" VecThreeSame AdvSimd "take the even-numbered lanes of both sources";
    0xbf20fc00 0x0e005800 Uzp2Vec "uzp2" VecThreeSame AdvSimd "take the odd-numbered lanes of both sources";
    0xbf20fc00 0x0e002800 Trn1Vec "trn1" VecThreeSame AdvSimd "transpose the even-numbered lanes";
    0xbf20fc00 0x0e006800 Trn2Vec "trn2" VecThreeSame AdvSimd "transpose the odd-numbered lanes";
    0xbf20fc00 0x0e003800 Zip1Vec "zip1" VecThreeSame AdvSimd "interleave the lower halves of both sources";
    0xbf20fc00 0x0e007800 Zip2Vec "zip2" VecThreeSame AdvSimd "interleave the upper halves of both sources";
    0xbfe08400 0x2e000000 ExtVec "ext" VecExt AdvSimd "extract a register-width window from a pair of registers";
    0xbfe09c00 0x0e000000 TblVec "tbl" VecTable AdvSimd "look each byte up in a table of registers, zero outside it";
    0xbfe09c00 0x0e001000 TbxVec "tbx" VecTable AdvSimd "look each byte up in a table of registers, keeping the destination outside it";

    // -- Advanced SIMD: three registers of different shapes ------------------
    0xbf20fc00 0x0e200000 SaddlVec "saddl" VecThreeDiff AdvSimd "add signed lanes into wider ones";
    0xbf20fc00 0x2e200000 UaddlVec "uaddl" VecThreeDiff AdvSimd "add unsigned lanes into wider ones";
    0xbf20fc00 0x0e201000 SaddwVec "saddw" VecThreeWide AdvSimd "add narrow signed lanes to wide ones";
    0xbf20fc00 0x2e201000 UaddwVec "uaddw" VecThreeWide AdvSimd "add narrow unsigned lanes to wide ones";
    0xbf20fc00 0x0e202000 SsublVec "ssubl" VecThreeDiff AdvSimd "subtract signed lanes into wider ones";
    0xbf20fc00 0x2e202000 UsublVec "usubl" VecThreeDiff AdvSimd "subtract unsigned lanes into wider ones";
    0xbf20fc00 0x0e203000 SsubwVec "ssubw" VecThreeWide AdvSimd "subtract narrow signed lanes from wide ones";
    0xbf20fc00 0x2e203000 UsubwVec "usubw" VecThreeWide AdvSimd "subtract narrow unsigned lanes from wide ones";
    0xbf20fc00 0x0e208000 SmlalVec "smlal" VecThreeDiff AdvSimd "signed multiply-accumulate into wider lanes";
    0xbf20fc00 0x2e208000 UmlalVec "umlal" VecThreeDiff AdvSimd "unsigned multiply-accumulate into wider lanes";
    0xbf20fc00 0x0e20a000 SmlslVec "smlsl" VecThreeDiff AdvSimd "signed multiply-subtract from wider lanes";
    0xbf20fc00 0x2e20a000 UmlslVec "umlsl" VecThreeDiff AdvSimd "unsigned multiply-subtract from wider lanes";
    0xbf20fc00 0x0e20c000 SmullVec "smull" VecThreeDiff AdvSimd "signed multiply into wider lanes";
    0xbf20fc00 0x2e20c000 UmullVec "umull" VecThreeDiff AdvSimd "unsigned multiply into wider lanes";
    0xbf20fc00 0x0e209000 SqdmlalVec "sqdmlal" VecThreeDiff AdvSimd "doubled signed multiply-accumulate into wider lanes, saturating";
    0xbf20fc00 0x0e20b000 SqdmlslVec "sqdmlsl" VecThreeDiff AdvSimd "doubled signed multiply-subtract from wider lanes, saturating";
    0xbf20fc00 0x0e20d000 SqdmullVec "sqdmull" VecThreeDiff AdvSimd "doubled signed multiply into wider lanes, saturating";
    // The halving narrows. `U` is the *rounding* bit here rather than a
    // signedness one, which is why there is no `UADDHN`: the top half of a
    // two's-complement sum is the same bits whichever way the operands are
    // read, so signedness has nothing left to select.
    0xbf20fc00 0x0e204000 AddhnVec "addhn" VecThreeNarrow AdvSimd "add wide lanes and keep the top half of each";
    0xbf20fc00 0x2e204000 RaddhnVec "raddhn" VecThreeNarrow AdvSimd "add wide lanes and keep the top half of each, rounding";
    0xbf20fc00 0x0e206000 SubhnVec "subhn" VecThreeNarrow AdvSimd "subtract wide lanes and keep the top half of each";
    0xbf20fc00 0x2e206000 RsubhnVec "rsubhn" VecThreeNarrow AdvSimd "subtract wide lanes and keep the top half of each, rounding";

    // -- Advanced SIMD: shift by an immediate --------------------------------
    0xbf80fc00 0x0f000400 SshrVec "sshr" VecShiftImm AdvSimd "shift lanes right, signed";
    0xbf80fc00 0x2f000400 UshrVec "ushr" VecShiftImm AdvSimd "shift lanes right, unsigned";
    0xbf80fc00 0x0f001400 SsraVec "ssra" VecShiftImm AdvSimd "shift lanes right signed and accumulate";
    0xbf80fc00 0x2f001400 UsraVec "usra" VecShiftImm AdvSimd "shift lanes right unsigned and accumulate";
    0xbf80fc00 0x2f004400 SriVec "sri" VecShiftImm AdvSimd "shift lanes right and insert";
    0xbf80fc00 0x0f005400 ShlVec "shl" VecShiftImm AdvSimd "shift lanes left";
    0xbf80fc00 0x2f005400 SliVec "sli" VecShiftImm AdvSimd "shift lanes left and insert";
    0xbf80fc00 0x0f002400 SrshrVec "srshr" VecShiftImm AdvSimd "shift lanes right, signed and rounding";
    0xbf80fc00 0x2f002400 UrshrVec "urshr" VecShiftImm AdvSimd "shift lanes right, unsigned and rounding";
    0xbf80fc00 0x0f003400 SrsraVec "srsra" VecShiftImm AdvSimd "shift lanes right signed and rounding, and accumulate";
    0xbf80fc00 0x2f003400 UrsraVec "ursra" VecShiftImm AdvSimd "shift lanes right unsigned and rounding, and accumulate";
    0xbf80fc00 0x2f006400 SqshluImmVec "sqshlu" VecShiftImm AdvSimd "shift signed lanes left, saturating unsigned";
    0xbf80fc00 0x0f007400 SqshlImmVec "sqshl" VecShiftImm AdvSimd "shift lanes left signed, saturating";
    0xbf80fc00 0x2f007400 UqshlImmVec "uqshl" VecShiftImm AdvSimd "shift lanes left unsigned, saturating";
    0xbf80fc00 0x0f008400 ShrnVec "shrn" VecShiftNarrow AdvSimd "shift right and narrow";
    0xbf80fc00 0x2f008400 SqshrunVec "sqshrun" VecShiftNarrow AdvSimd "shift signed lanes right and narrow, saturating unsigned";
    0xbf80fc00 0x0f008c00 RshrnVec "rshrn" VecShiftNarrow AdvSimd "shift right and narrow, rounding";
    0xbf80fc00 0x2f008c00 SqrshrunVec "sqrshrun" VecShiftNarrow AdvSimd "shift signed lanes right and narrow, rounding and saturating unsigned";
    0xbf80fc00 0x0f009400 SqshrnVec "sqshrn" VecShiftNarrow AdvSimd "shift lanes right and narrow, saturating signed";
    0xbf80fc00 0x2f009400 UqshrnVec "uqshrn" VecShiftNarrow AdvSimd "shift lanes right and narrow, saturating unsigned";
    0xbf80fc00 0x0f009c00 SqrshrnVec "sqrshrn" VecShiftNarrow AdvSimd "shift lanes right and narrow, rounding and saturating signed";
    0xbf80fc00 0x2f009c00 UqrshrnVec "uqrshrn" VecShiftNarrow AdvSimd "shift lanes right and narrow, rounding and saturating unsigned";
    0xbf3ffc00 0x2e213800 ShllVec "shll" VecShiftLongFixed AdvSimd "shift lanes left into wider ones by the source's own width";
    0xbf80fc00 0x0f00a400 SshllVec "sshll" VecShiftLong AdvSimd "shift left signed into wider lanes";
    0xbf80fc00 0x2f00a400 UshllVec "ushll" VecShiftLong AdvSimd "shift left unsigned into wider lanes";
    0xbf80fc00 0x0f00e400 ScvtfFixVec "scvtf" VecShiftImm AdvSimd "convert signed fixed-point lanes to floating point";
    0xbf80fc00 0x2f00e400 UcvtfFixVec "ucvtf" VecShiftImm AdvSimd "convert unsigned fixed-point lanes to floating point";
    0xbf80fc00 0x0f00fc00 FcvtzsFixVec "fcvtzs" VecShiftImm AdvSimd "convert lanes to signed fixed point, toward zero";
    0xbf80fc00 0x2f00fc00 FcvtzuFixVec "fcvtzu" VecShiftImm AdvSimd "convert lanes to unsigned fixed point, toward zero";

    // -- Advanced SIMD: one source is a single element -----------------------
    0xbf00f400 0x0f008000 MulElem "mul" VecByElem AdvSimd "multiply each lane by one element";
    0xbf00f400 0x2f000000 MlaElem "mla" VecByElem AdvSimd "multiply by one element and accumulate";
    0xbf00f400 0x2f004000 MlsElem "mls" VecByElem AdvSimd "multiply by one element and subtract";
    0xbf80f400 0x0f801000 FmlaElem "fmla" VecByElem AdvSimd "fused multiply-add by one element";
    0xbf80f400 0x0f805000 FmlsElem "fmls" VecByElem AdvSimd "fused multiply-subtract by one element";
    0xbf80f400 0x0f809000 FmulElem "fmul" VecByElem AdvSimd "multiply each lane by one element";
    // The doubling multiply-highs by element are the `SQDMULH`/`SQRDMULH` of
    // the three-same group with the second operand broadcast from one lane,
    // and share their shape with `MUL` by element. DDI 0487 C7.2: SQDMULH
    // (by element), SQRDMULH (by element).
    0xbf00f400 0x0f00c000 SqdmulhElem "sqdmulh" VecByElem AdvSimd "the high half of a doubled signed product by one element, saturating";
    0xbf00f400 0x0f00d000 SqrdmulhElem "sqrdmulh" VecByElem AdvSimd "the high half of a doubled signed product by one element, rounding and saturating";
    // The long forms by element: the three-different group's widening
    // multiplies with `Vm` replaced by one lane. `Q` selects the half of `Vn`
    // that is read, as it does for `SMULL2`. DDI 0487 C7.2: SMLAL, SMLSL,
    // SMULL, UMLAL, UMLSL, UMULL, SQDMLAL, SQDMLSL, SQDMULL (by element).
    0xbf00f400 0x0f002000 SmlalElem "smlal" VecByElemLong AdvSimd "signed multiply by one element and accumulate into wider lanes";
    0xbf00f400 0x2f002000 UmlalElem "umlal" VecByElemLong AdvSimd "unsigned multiply by one element and accumulate into wider lanes";
    0xbf00f400 0x0f006000 SmlslElem "smlsl" VecByElemLong AdvSimd "signed multiply by one element and subtract from wider lanes";
    0xbf00f400 0x2f006000 UmlslElem "umlsl" VecByElemLong AdvSimd "unsigned multiply by one element and subtract from wider lanes";
    0xbf00f400 0x0f00a000 SmullElem "smull" VecByElemLong AdvSimd "signed multiply by one element into wider lanes";
    0xbf00f400 0x2f00a000 UmullElem "umull" VecByElemLong AdvSimd "unsigned multiply by one element into wider lanes";
    0xbf00f400 0x0f003000 SqdmlalElem "sqdmlal" VecByElemLong AdvSimd "doubled signed multiply by one element and accumulate into wider lanes, saturating";
    0xbf00f400 0x0f007000 SqdmlslElem "sqdmlsl" VecByElemLong AdvSimd "doubled signed multiply by one element and subtract from wider lanes, saturating";
    0xbf00f400 0x0f00b000 SqdmullElem "sqdmull" VecByElemLong AdvSimd "doubled signed multiply by one element into wider lanes, saturating";

    // -- Advanced SIMD: the scalar forms -------------------------------------
    0xffe0fc00 0x5e000400 DupElemScalar "mov" SimdScalarTwo AdvSimd "move one vector element to a scalar";
    0xffe0fc00 0x5ee08400 AddScalar "add" SimdScalarThree AdvSimd "add two doubleword scalars";
    0xffe0fc00 0x7ee08400 SubScalar "sub" SimdScalarThree AdvSimd "subtract two doubleword scalars";
    0xffe0fc00 0x7ee08c00 CmeqScalar "cmeq" SimdScalarThree AdvSimd "compare two scalars for equality";
    0xffe0fc00 0x5ee03400 CmgtScalar "cmgt" SimdScalarThree AdvSimd "compare scalars signed greater than";
    0xffe0fc00 0x5ee03c00 CmgeScalar "cmge" SimdScalarThree AdvSimd "compare scalars signed greater or equal";
    0xffe0fc00 0x7ee03400 CmhiScalar "cmhi" SimdScalarThree AdvSimd "compare scalars unsigned higher";
    0xffe0fc00 0x7ee03c00 CmhsScalar "cmhs" SimdScalarThree AdvSimd "compare scalars unsigned higher or same";
    0xffa0fc00 0x5e20e400 FcmeqScalar "fcmeq" SimdScalarThree AdvSimd "compare two scalars for equality";
    0xffa0fc00 0x7e20e400 FcmgeScalar "fcmge" SimdScalarThree AdvSimd "compare scalars greater or equal";
    0xffa0fc00 0x7ea0e400 FcmgtScalar "fcmgt" SimdScalarThree AdvSimd "compare scalars greater than";
    0xffa0fc00 0x7ea0d400 FabdScalar "fabd" SimdScalarThree AdvSimd "absolute difference of two scalars";
    0xfffffc00 0x5ee0b800 AbsScalar "abs" SimdScalarTwo AdvSimd "absolute value of a doubleword scalar";
    0xfffffc00 0x7ee0b800 NegScalar "neg" SimdScalarTwo AdvSimd "negate a doubleword scalar";
    0xfffffc00 0x5ee08800 CmgtZeroScalar "cmgt" SimdScalarCmpZero AdvSimd "compare a scalar greater than zero";
    0xfffffc00 0x5ee09800 CmeqZeroScalar "cmeq" SimdScalarCmpZero AdvSimd "compare a scalar equal to zero";
    0xfffffc00 0x5ee0a800 CmltZeroScalar "cmlt" SimdScalarCmpZero AdvSimd "compare a scalar less than zero";
    0xfffffc00 0x7ee08800 CmgeZeroScalar "cmge" SimdScalarCmpZero AdvSimd "compare a scalar greater or equal to zero";
    0xfffffc00 0x7ee09800 CmleZeroScalar "cmle" SimdScalarCmpZero AdvSimd "compare a scalar less or equal to zero";
    0xffbffc00 0x5ea0c800 FcmgtZeroScalar "fcmgt" SimdScalarCmpZero AdvSimd "compare a scalar greater than zero";
    0xffbffc00 0x5ea0d800 FcmeqZeroScalar "fcmeq" SimdScalarCmpZero AdvSimd "compare a scalar equal to zero";
    0xffbffc00 0x5ea0e800 FcmltZeroScalar "fcmlt" SimdScalarCmpZero AdvSimd "compare a scalar less than zero";
    0xffbffc00 0x7ea0c800 FcmgeZeroScalar "fcmge" SimdScalarCmpZero AdvSimd "compare a scalar greater or equal to zero";
    0xffbffc00 0x7ea0d800 FcmleZeroScalar "fcmle" SimdScalarCmpZero AdvSimd "compare a scalar less or equal to zero";
    0xfffffc00 0x5ef1b800 AddpScalar "addp" SimdScalarPair AdvSimd "add the two doubleword lanes of a vector";
    0xffbffc00 0x7e30d800 FaddpScalar "faddp" SimdScalarPair AdvSimd "add the two lanes of a vector";
    0xffbffc00 0x7e30f800 FmaxpScalar "fmaxp" SimdScalarPair AdvSimd "maximum of the two lanes of a vector";
    0xffbffc00 0x7eb0f800 FminpScalar "fminp" SimdScalarPair AdvSimd "minimum of the two lanes of a vector";

    // -- Advanced SIMD: the scalar saturating forms --------------------------
    //
    // These are the ones a compiler reaches for. Unlike the scalar rows above,
    // whose `size` the table pins at `0b11` because A64 gives them a
    // doubleword form and nothing else, every row here carries a live `size`:
    // `SQADD B0, B1, B2` is as real as `SQADD D0, D1, D2`, and clamping at the
    // byte is the point of it.
    0xff20fc00 0x5e200c00 SqaddScalar "sqadd" SimdScalarThreeSz AdvSimd "add two scalars signed, saturating";
    0xff20fc00 0x7e200c00 UqaddScalar "uqadd" SimdScalarThreeSz AdvSimd "add two scalars unsigned, saturating";
    0xff20fc00 0x5e202c00 SqsubScalar "sqsub" SimdScalarThreeSz AdvSimd "subtract two scalars signed, saturating";
    0xff20fc00 0x7e202c00 UqsubScalar "uqsub" SimdScalarThreeSz AdvSimd "subtract two scalars unsigned, saturating";
    // The four non-saturating shifts complete the family, and unlike their
    // neighbours here they *are* doubleword-only — so their rows pin `size`,
    // and the format still reads the width out of it rather than assuming.
    0xffe0fc00 0x5ee04400 SshlScalar "sshl" SimdScalarThreeSz AdvSimd "shift a scalar left signed by a register amount";
    0xffe0fc00 0x7ee04400 UshlScalar "ushl" SimdScalarThreeSz AdvSimd "shift a scalar left unsigned by a register amount";
    0xffe0fc00 0x5ee05400 SrshlScalar "srshl" SimdScalarThreeSz AdvSimd "shift a scalar signed by a register amount, rounding";
    0xffe0fc00 0x7ee05400 UrshlScalar "urshl" SimdScalarThreeSz AdvSimd "shift a scalar unsigned by a register amount, rounding";
    0xff20fc00 0x5e204c00 SqshlScalar "sqshl" SimdScalarThreeSz AdvSimd "shift a scalar left signed by a register amount, saturating";
    0xff20fc00 0x7e204c00 UqshlScalar "uqshl" SimdScalarThreeSz AdvSimd "shift a scalar left unsigned by a register amount, saturating";
    0xff20fc00 0x5e205c00 SqrshlScalar "sqrshl" SimdScalarThreeSz AdvSimd "shift a scalar signed by a register amount, rounding and saturating";
    0xff20fc00 0x7e205c00 UqrshlScalar "uqrshl" SimdScalarThreeSz AdvSimd "shift a scalar unsigned by a register amount, rounding and saturating";
    0xff20fc00 0x5e20b400 SqdmulhScalar "sqdmulh" SimdScalarThreeSz AdvSimd "the high half of a doubled signed product, saturating";
    0xff20fc00 0x7e20b400 SqrdmulhScalar "sqrdmulh" SimdScalarThreeSz AdvSimd "the high half of a doubled signed product, rounding and saturating";
    0xff3ffc00 0x5e203800 SuqaddScalar "suqadd" SimdScalarTwoSz AdvSimd "accumulate an unsigned value into a signed scalar, saturating";
    0xff3ffc00 0x7e203800 UsqaddScalar "usqadd" SimdScalarTwoSz AdvSimd "accumulate a signed value into an unsigned scalar, saturating";
    0xff3ffc00 0x5e207800 SqabsScalar "sqabs" SimdScalarTwoSz AdvSimd "absolute value of a scalar, saturating";
    0xff3ffc00 0x7e207800 SqnegScalar "sqneg" SimdScalarTwoSz AdvSimd "negate a scalar, saturating";
    0xff3ffc00 0x7e212800 SqxtunScalar "sqxtun" SimdScalarNarrow AdvSimd "narrow a signed scalar, saturating unsigned";
    0xff3ffc00 0x5e214800 SqxtnScalar "sqxtn" SimdScalarNarrow AdvSimd "narrow a scalar, saturating signed";
    0xff3ffc00 0x7e214800 UqxtnScalar "uqxtn" SimdScalarNarrow AdvSimd "narrow a scalar, saturating unsigned";
    0xff20fc00 0x5e209000 SqdmlalScalar "sqdmlal" SimdScalarDiff AdvSimd "doubled signed multiply-accumulate into a wider scalar, saturating";
    0xff20fc00 0x5e20b000 SqdmlslScalar "sqdmlsl" SimdScalarDiff AdvSimd "doubled signed multiply-subtract from a wider scalar, saturating";
    0xff20fc00 0x5e20d000 SqdmullScalar "sqdmull" SimdScalarDiff AdvSimd "doubled signed multiply into a wider scalar, saturating";
    // The same five by element: `Vm` is one lane of a register rather than a
    // scalar, indexed exactly as the vector by-element forms are. DDI 0487
    // C7.2, the scalar encodings of each.
    0xff00f400 0x5f003000 SqdmlalElemScalar "sqdmlal" SimdScalarByElemLong AdvSimd "doubled signed multiply by one element and accumulate into a wider scalar, saturating";
    0xff00f400 0x5f007000 SqdmlslElemScalar "sqdmlsl" SimdScalarByElemLong AdvSimd "doubled signed multiply by one element and subtract from a wider scalar, saturating";
    0xff00f400 0x5f00b000 SqdmullElemScalar "sqdmull" SimdScalarByElemLong AdvSimd "doubled signed multiply by one element into a wider scalar, saturating";
    0xff00f400 0x5f00c000 SqdmulhElemScalar "sqdmulh" SimdScalarByElem AdvSimd "the high half of a doubled signed product by one element, saturating";
    0xff00f400 0x5f00d000 SqrdmulhElemScalar "sqrdmulh" SimdScalarByElem AdvSimd "the high half of a doubled signed product by one element, rounding and saturating";

    // -- Armv8.0 floating point: scalar by element, and FMULX ----------------
    //
    // DDI 0487 C7.2 "FMLA (by element)", "FMLS (by element)" and "FMUL (by
    // element)" in their scalar encodings, and "FMULX" and "FMULX (by
    // element)" in every form, at single and double precision. All Armv8.0
    // Advanced SIMD. The half-precision encodings (`size<1>` clear in the
    // by-element forms, their own three-same opcode) are FEAT_FP16's and are
    // not rows here.
    0xff80f400 0x5f801000 FmlaElemScalar "fmla" SimdScalarByElemFp AdvSimd "fused multiply-add of a scalar by one element";
    0xff80f400 0x5f805000 FmlsElemScalar "fmls" SimdScalarByElemFp AdvSimd "fused multiply-subtract of a scalar by one element";
    0xff80f400 0x5f809000 FmulElemScalar "fmul" SimdScalarByElemFp AdvSimd "multiply a scalar by one element";
    0xff80f400 0x7f809000 FmulxElemScalar "fmulx" SimdScalarByElemFp AdvSimd "multiply extended a scalar by one element";
    0xbf80f400 0x2f809000 FmulxElem "fmulx" VecByElem AdvSimd "multiply extended each lane by one element";
    0xbfa0fc00 0x0e20dc00 FmulxVec "fmulx" VecThreeSameFp AdvSimd "lanewise multiply extended";
    0xffa0fc00 0x5e20dc00 FmulxScalar "fmulx" SimdScalarThree AdvSimd "multiply extended two scalars";

    // -- Advanced SIMD: the saturating scalar shifts by an immediate --------
    0xff80fc00 0x7f006400 SqshluImmScalar "sqshlu" SimdScalarShift AdvSimd "shift a signed scalar left, saturating unsigned";
    0xff80fc00 0x5f007400 SqshlImmScalar "sqshl" SimdScalarShift AdvSimd "shift a scalar left signed, saturating";
    0xff80fc00 0x7f007400 UqshlImmScalar "uqshl" SimdScalarShift AdvSimd "shift a scalar left unsigned, saturating";
    0xff80fc00 0x7f008400 SqshrunScalar "sqshrun" SimdScalarShiftNarrow AdvSimd "shift a signed scalar right and narrow, saturating unsigned";
    0xff80fc00 0x7f008c00 SqrshrunScalar "sqrshrun" SimdScalarShiftNarrow AdvSimd "shift a signed scalar right and narrow, rounding and saturating unsigned";
    0xff80fc00 0x5f009400 SqshrnScalar "sqshrn" SimdScalarShiftNarrow AdvSimd "shift a scalar right and narrow, saturating signed";
    0xff80fc00 0x7f009400 UqshrnScalar "uqshrn" SimdScalarShiftNarrow AdvSimd "shift a scalar right and narrow, saturating unsigned";
    0xff80fc00 0x5f009c00 SqrshrnScalar "sqrshrn" SimdScalarShiftNarrow AdvSimd "shift a scalar right and narrow, rounding and saturating signed";
    0xff80fc00 0x7f009c00 UqrshrnScalar "uqrshrn" SimdScalarShiftNarrow AdvSimd "shift a scalar right and narrow, rounding and saturating unsigned";

    // -- Advanced SIMD: the non-saturating scalar shifts by an immediate -----
    //
    // The doubleword-only half of the shift-by-immediate group, and the one a
    // C library reaches: `libc.so.6`'s `strtold` builds a NaN payload with
    // `SHL D0, D1, #n` and `USHR`, seventeen times, and `libm` seven more.
    //
    // `immh<3>` is pinned in every mask, which is the architecture's
    // `if immh<3> != '1' then UNDEFINED` written where the table can enforce
    // it -- the same technique the exclusive pairs above use to refuse their
    // two unallocated `size` values without a rule.
    0xffc0fc00 0x5f400400 SshrScalar  "sshr"  SimdScalarShiftD AdvSimd "shift a scalar right, signed";
    0xffc0fc00 0x7f400400 UshrScalar  "ushr"  SimdScalarShiftD AdvSimd "shift a scalar right, unsigned";
    0xffc0fc00 0x5f401400 SsraScalar  "ssra"  SimdScalarShiftD AdvSimd "shift a scalar right signed and accumulate";
    0xffc0fc00 0x7f401400 UsraScalar  "usra"  SimdScalarShiftD AdvSimd "shift a scalar right unsigned and accumulate";
    0xffc0fc00 0x5f402400 SrshrScalar "srshr" SimdScalarShiftD AdvSimd "shift a scalar right, signed and rounding";
    0xffc0fc00 0x7f402400 UrshrScalar "urshr" SimdScalarShiftD AdvSimd "shift a scalar right, unsigned and rounding";
    0xffc0fc00 0x5f403400 SrsraScalar "srsra" SimdScalarShiftD AdvSimd "shift a scalar right signed and rounding, and accumulate";
    0xffc0fc00 0x7f403400 UrsraScalar "ursra" SimdScalarShiftD AdvSimd "shift a scalar right unsigned and rounding, and accumulate";
    0xffc0fc00 0x7f404400 SriScalar   "sri"   SimdScalarShiftD AdvSimd "shift a scalar right and insert";
    0xffc0fc00 0x5f405400 ShlScalar   "shl"   SimdScalarShiftD AdvSimd "shift a scalar left";
    0xffc0fc00 0x7f405400 SliScalar   "sli"   SimdScalarShiftD AdvSimd "shift a scalar left and insert";

    // -- Advanced SIMD: the scalar integer conversions ------------------------
    //
    // The lanewise rows above applied to one lane, and every one of them is
    // its vector encoding with `0Q` replaced by `01`. `SCVTF D0, D0` is the
    // one a compiler reaches for most: an integer already in a vector
    // register, converted without a trip through a general one.
    0xffbffc00 0x5e21d800 ScvtfScalar "scvtf" SimdScalarCvtFp AdvSimd "convert a signed integer scalar to floating point";
    0xffbffc00 0x7e21d800 UcvtfScalar "ucvtf" SimdScalarCvtFp AdvSimd "convert an unsigned integer scalar to floating point";
    0xffbffc00 0x5ea1b800 FcvtzsScalar "fcvtzs" SimdScalarCvtFp AdvSimd "convert a scalar to a signed integer, toward zero";
    0xffbffc00 0x7ea1b800 FcvtzuScalar "fcvtzu" SimdScalarCvtFp AdvSimd "convert a scalar to an unsigned integer, toward zero";
    0xffbffc00 0x5e21a800 FcvtnsScalar "fcvtns" SimdScalarCvtFp AdvSimd "convert a scalar to a signed integer, ties to even";
    0xffbffc00 0x7e21a800 FcvtnuScalar "fcvtnu" SimdScalarCvtFp AdvSimd "convert a scalar to an unsigned integer, ties to even";
    0xffbffc00 0x5e21b800 FcvtmsScalar "fcvtms" SimdScalarCvtFp AdvSimd "convert a scalar to a signed integer, toward -infinity";
    0xffbffc00 0x7e21b800 FcvtmuScalar "fcvtmu" SimdScalarCvtFp AdvSimd "convert a scalar to an unsigned integer, toward -infinity";
    0xffbffc00 0x5ea1a800 FcvtpsScalar "fcvtps" SimdScalarCvtFp AdvSimd "convert a scalar to a signed integer, toward +infinity";
    0xffbffc00 0x7ea1a800 FcvtpuScalar "fcvtpu" SimdScalarCvtFp AdvSimd "convert a scalar to an unsigned integer, toward +infinity";
    0xffbffc00 0x5e21c800 FcvtasScalar "fcvtas" SimdScalarCvtFp AdvSimd "convert a scalar to a signed integer, ties away";
    0xffbffc00 0x7e21c800 FcvtauScalar "fcvtau" SimdScalarCvtFp AdvSimd "convert a scalar to an unsigned integer, ties away";

    // -- Advanced SIMD: structure loads and stores ---------------------------
    0xbffff000 0x0c000000 St4Multi "st4" LdStStruct AdvSimd "store four-register structure";
    0xbfe0f000 0x0c800000 St4MultiPost "st4" LdStStructPost AdvSimd "store four-register structure, post-indexed";
    0xbffff000 0x0c400000 Ld4Multi "ld4" LdStStruct AdvSimd "load four-register structure";
    0xbfe0f000 0x0cc00000 Ld4MultiPost "ld4" LdStStructPost AdvSimd "load four-register structure, post-indexed";
    0xbffff000 0x0c002000 St1x4Multi "st1" LdStStruct AdvSimd "store four registers";
    0xbfe0f000 0x0c802000 St1x4MultiPost "st1" LdStStructPost AdvSimd "store four registers, post-indexed";
    0xbffff000 0x0c402000 Ld1x4Multi "ld1" LdStStruct AdvSimd "load four registers";
    0xbfe0f000 0x0cc02000 Ld1x4MultiPost "ld1" LdStStructPost AdvSimd "load four registers, post-indexed";
    0xbffff000 0x0c004000 St3Multi "st3" LdStStruct AdvSimd "store three-register structure";
    0xbfe0f000 0x0c804000 St3MultiPost "st3" LdStStructPost AdvSimd "store three-register structure, post-indexed";
    0xbffff000 0x0c404000 Ld3Multi "ld3" LdStStruct AdvSimd "load three-register structure";
    0xbfe0f000 0x0cc04000 Ld3MultiPost "ld3" LdStStructPost AdvSimd "load three-register structure, post-indexed";
    0xbffff000 0x0c006000 St1x3Multi "st1" LdStStruct AdvSimd "store three registers";
    0xbfe0f000 0x0c806000 St1x3MultiPost "st1" LdStStructPost AdvSimd "store three registers, post-indexed";
    0xbffff000 0x0c406000 Ld1x3Multi "ld1" LdStStruct AdvSimd "load three registers";
    0xbfe0f000 0x0cc06000 Ld1x3MultiPost "ld1" LdStStructPost AdvSimd "load three registers, post-indexed";
    0xbffff000 0x0c007000 St1x1Multi "st1" LdStStruct AdvSimd "store one register";
    0xbfe0f000 0x0c807000 St1x1MultiPost "st1" LdStStructPost AdvSimd "store one register, post-indexed";
    0xbffff000 0x0c407000 Ld1x1Multi "ld1" LdStStruct AdvSimd "load one register";
    0xbfe0f000 0x0cc07000 Ld1x1MultiPost "ld1" LdStStructPost AdvSimd "load one register, post-indexed";
    0xbffff000 0x0c008000 St2Multi "st2" LdStStruct AdvSimd "store two-register structure";
    0xbfe0f000 0x0c808000 St2MultiPost "st2" LdStStructPost AdvSimd "store two-register structure, post-indexed";
    0xbffff000 0x0c408000 Ld2Multi "ld2" LdStStruct AdvSimd "load two-register structure";
    0xbfe0f000 0x0cc08000 Ld2MultiPost "ld2" LdStStructPost AdvSimd "load two-register structure, post-indexed";
    0xbffff000 0x0c00a000 St1x2Multi "st1" LdStStruct AdvSimd "store two registers";
    0xbfe0f000 0x0c80a000 St1x2MultiPost "st1" LdStStructPost AdvSimd "store two registers, post-indexed";
    0xbffff000 0x0c40a000 Ld1x2Multi "ld1" LdStStruct AdvSimd "load two registers";
    0xbfe0f000 0x0cc0a000 Ld1x2MultiPost "ld1" LdStStructPost AdvSimd "load two registers, post-indexed";
    0xbfffa000 0x0d000000 St1SingleB "st1" LdStStructSingle AdvSimd "store one 8- or 16-bit element of one vector";
    0xbfffe000 0x0d008000 St1SingleW "st1" LdStStructSingle AdvSimd "store one 32- or 64-bit element of one vector";
    0xbfffa000 0x0d400000 Ld1SingleB "ld1" LdStStructSingle AdvSimd "load one 8- or 16-bit element of one vector";
    0xbfffe000 0x0d408000 Ld1SingleW "ld1" LdStStructSingle AdvSimd "load one 32- or 64-bit element of one vector";
    0xbffff000 0x0d40c000 Ld1r "ld1r" LdStStructSingle AdvSimd "load one element of one vector into every lane";
    0xbfffa000 0x0d200000 St2SingleB "st2" LdStStructSingle AdvSimd "store one 8- or 16-bit element of two vectors";
    0xbfffe000 0x0d208000 St2SingleW "st2" LdStStructSingle AdvSimd "store one 32- or 64-bit element of two vectors";
    0xbfffa000 0x0d600000 Ld2SingleB "ld2" LdStStructSingle AdvSimd "load one 8- or 16-bit element of two vectors";
    0xbfffe000 0x0d608000 Ld2SingleW "ld2" LdStStructSingle AdvSimd "load one 32- or 64-bit element of two vectors";
    0xbffff000 0x0d60c000 Ld2r "ld2r" LdStStructSingle AdvSimd "load one element of two vectors into every lane";
    0xbfffa000 0x0d002000 St3SingleB "st3" LdStStructSingle AdvSimd "store one 8- or 16-bit element of three vectors";
    0xbfffe000 0x0d00a000 St3SingleW "st3" LdStStructSingle AdvSimd "store one 32- or 64-bit element of three vectors";
    0xbfffa000 0x0d402000 Ld3SingleB "ld3" LdStStructSingle AdvSimd "load one 8- or 16-bit element of three vectors";
    0xbfffe000 0x0d40a000 Ld3SingleW "ld3" LdStStructSingle AdvSimd "load one 32- or 64-bit element of three vectors";
    0xbffff000 0x0d40e000 Ld3r "ld3r" LdStStructSingle AdvSimd "load one element of three vectors into every lane";
    0xbfffa000 0x0d202000 St4SingleB "st4" LdStStructSingle AdvSimd "store one 8- or 16-bit element of four vectors";
    0xbfffe000 0x0d20a000 St4SingleW "st4" LdStStructSingle AdvSimd "store one 32- or 64-bit element of four vectors";
    0xbfffa000 0x0d602000 Ld4SingleB "ld4" LdStStructSingle AdvSimd "load one 8- or 16-bit element of four vectors";
    0xbfffe000 0x0d60a000 Ld4SingleW "ld4" LdStStructSingle AdvSimd "load one 32- or 64-bit element of four vectors";
    0xbffff000 0x0d60e000 Ld4r "ld4r" LdStStructSingle AdvSimd "load one element of four vectors into every lane";
    0xbfe0a000 0x0d800000 St1SingleBPost "st1" LdStStructSinglePost AdvSimd "store one 8- or 16-bit element of one vector, post-indexed";
    0xbfe0e000 0x0d808000 St1SingleWPost "st1" LdStStructSinglePost AdvSimd "store one 32- or 64-bit element of one vector, post-indexed";
    0xbfe0a000 0x0dc00000 Ld1SingleBPost "ld1" LdStStructSinglePost AdvSimd "load one 8- or 16-bit element of one vector, post-indexed";
    0xbfe0e000 0x0dc08000 Ld1SingleWPost "ld1" LdStStructSinglePost AdvSimd "load one 32- or 64-bit element of one vector, post-indexed";
    0xbfe0f000 0x0dc0c000 Ld1rPost "ld1r" LdStStructSinglePost AdvSimd "load one element of one vector into every lane, post-indexed";
    0xbfe0a000 0x0da00000 St2SingleBPost "st2" LdStStructSinglePost AdvSimd "store one 8- or 16-bit element of two vectors, post-indexed";
    0xbfe0e000 0x0da08000 St2SingleWPost "st2" LdStStructSinglePost AdvSimd "store one 32- or 64-bit element of two vectors, post-indexed";
    0xbfe0a000 0x0de00000 Ld2SingleBPost "ld2" LdStStructSinglePost AdvSimd "load one 8- or 16-bit element of two vectors, post-indexed";
    0xbfe0e000 0x0de08000 Ld2SingleWPost "ld2" LdStStructSinglePost AdvSimd "load one 32- or 64-bit element of two vectors, post-indexed";
    0xbfe0f000 0x0de0c000 Ld2rPost "ld2r" LdStStructSinglePost AdvSimd "load one element of two vectors into every lane, post-indexed";
    0xbfe0a000 0x0d802000 St3SingleBPost "st3" LdStStructSinglePost AdvSimd "store one 8- or 16-bit element of three vectors, post-indexed";
    0xbfe0e000 0x0d80a000 St3SingleWPost "st3" LdStStructSinglePost AdvSimd "store one 32- or 64-bit element of three vectors, post-indexed";
    0xbfe0a000 0x0dc02000 Ld3SingleBPost "ld3" LdStStructSinglePost AdvSimd "load one 8- or 16-bit element of three vectors, post-indexed";
    0xbfe0e000 0x0dc0a000 Ld3SingleWPost "ld3" LdStStructSinglePost AdvSimd "load one 32- or 64-bit element of three vectors, post-indexed";
    0xbfe0f000 0x0dc0e000 Ld3rPost "ld3r" LdStStructSinglePost AdvSimd "load one element of three vectors into every lane, post-indexed";
    0xbfe0a000 0x0da02000 St4SingleBPost "st4" LdStStructSinglePost AdvSimd "store one 8- or 16-bit element of four vectors, post-indexed";
    0xbfe0e000 0x0da0a000 St4SingleWPost "st4" LdStStructSinglePost AdvSimd "store one 32- or 64-bit element of four vectors, post-indexed";
    0xbfe0a000 0x0de02000 Ld4SingleBPost "ld4" LdStStructSinglePost AdvSimd "load one 8- or 16-bit element of four vectors, post-indexed";
    0xbfe0e000 0x0de0a000 Ld4SingleWPost "ld4" LdStStructSinglePost AdvSimd "load one 32- or 64-bit element of four vectors, post-indexed";
    0xbfe0f000 0x0de0e000 Ld4rPost "ld4r" LdStStructSinglePost AdvSimd "load one element of four vectors into every lane, post-indexed";

    // =======================================================================
    // The Armv8.x optional extensions. Everything below is executed by
    // `exec::ext` and printed by `disasm::ext`; none of it is lifted.
    // =======================================================================

    // -- FEAT_AES and FEAT_PMULL -------------------------------------------
    //
    // DDI 0487 C4.1.95 "Cryptographic AES": `size` (23:22) is fixed at zero
    // and `opcode` (16:12) picks the operation; every other value is
    // unallocated. `PMULL` is the three-different `opcode == 0b1110` with
    // `size` naming the source element: `0b00` is Armv8.0 Advanced SIMD and
    // `0b11` is FEAT_PMULL; `0b01` and `0b10` are reserved.
    0xfffffc00 0x4e284800 Aese   "aese"   CryptoTwo Aes "one AES encryption round: AddRoundKey, ShiftRows, SubBytes";
    0xfffffc00 0x4e285800 Aesd   "aesd"   CryptoTwo Aes "one AES decryption round: AddRoundKey, InvShiftRows, InvSubBytes";
    0xfffffc00 0x4e286800 Aesmc  "aesmc"  CryptoTwo Aes "AES MixColumns";
    0xfffffc00 0x4e287800 Aesimc "aesimc" CryptoTwo Aes "AES InvMixColumns";
    0xbfe0fc00 0x0e20e000 Pmull8  "pmull" VecPmull AdvSimd "polynomial multiply bytes into halfwords";
    0xbfe0fc00 0x0ee0e000 Pmull64 "pmull" VecPmull Pmull "polynomial multiply a doubleword into a quadword";

    // -- FEAT_SHA1 and FEAT_SHA256 -----------------------------------------
    //
    // DDI 0487 C4.1.97 "Cryptographic three-register SHA" (`size` 23:22 and
    // bits 15 and 11:10 zero, `opcode` 14:12) and C4.1.98 "Cryptographic
    // two-register SHA" (`opcode` 16:12). Opcodes 0b111 and 0b00011 and up
    // are unallocated.
    0xffe0fc00 0x5e000000 Sha1c     "sha1c"     CryptoHashS     Sha1   "four SHA-1 rounds with the choose function";
    0xffe0fc00 0x5e001000 Sha1p     "sha1p"     CryptoHashS     Sha1   "four SHA-1 rounds with the parity function";
    0xffe0fc00 0x5e002000 Sha1m     "sha1m"     CryptoHashS     Sha1   "four SHA-1 rounds with the majority function";
    0xffe0fc00 0x5e003000 Sha1su0   "sha1su0"   CryptoThree     Sha1   "the first half of the SHA-1 schedule update";
    0xfffffc00 0x5e280800 Sha1h     "sha1h"     CryptoScalarTwo Sha1   "the fixed rotate of a SHA-1 state word";
    0xfffffc00 0x5e281800 Sha1su1   "sha1su1"   CryptoTwo       Sha1   "the second half of the SHA-1 schedule update";
    0xffe0fc00 0x5e004000 Sha256h   "sha256h"   CryptoHashQ     Sha256 "four SHA-256 rounds, the abcd half";
    0xffe0fc00 0x5e005000 Sha256h2  "sha256h2"  CryptoHashQ     Sha256 "four SHA-256 rounds, the efgh half";
    0xffe0fc00 0x5e006000 Sha256su1 "sha256su1" CryptoThree     Sha256 "the second half of the SHA-256 schedule update";
    0xfffffc00 0x5e282800 Sha256su0 "sha256su0" CryptoTwo       Sha256 "the first half of the SHA-256 schedule update";

    // -- FEAT_SHA512 and FEAT_SHA3 -----------------------------------------
    //
    // DDI 0487 C4.1.92 "Cryptographic three-register SHA 512" (`O` bit 14
    // and `opcode` 11:10), C4.1.93 "Cryptographic four-register" (`Op0`
    // 22:21) and C4.1.94 "Cryptographic three-register, imm6" (`XAR`), and
    // C4.1.91's two-register `SHA512SU0`. `Op0 == 0b10` of the four-register
    // group is the SM3 `SM3SS1`, which this core does not implement.
    0xffe0fc00 0xce608000 Sha512h   "sha512h"   CryptoHashQ Sha512 "two SHA-512 rounds, the T1 half";
    0xffe0fc00 0xce608400 Sha512h2  "sha512h2"  CryptoHashQ Sha512 "two SHA-512 rounds, the T2 half";
    0xffe0fc00 0xce608800 Sha512su1 "sha512su1" CryptoThree Sha512 "the second half of the SHA-512 schedule update";
    0xfffffc00 0xcec08000 Sha512su0 "sha512su0" CryptoTwo   Sha512 "the first half of the SHA-512 schedule update";
    0xffe0fc00 0xce608c00 Rax1      "rax1"      CryptoThree Sha3   "exclusive-OR with a doubleword rotated left by one";
    0xffe08000 0xce000000 Eor3      "eor3"      CryptoFour  Sha3   "three-way exclusive-OR";
    0xffe08000 0xce200000 Bcax      "bcax"      CryptoFour  Sha3   "exclusive-OR with a bit-cleared AND";
    0xffe00000 0xce800000 Xar       "xar"       CryptoXar   Sha3   "exclusive-OR and rotate each doubleword right";

    // -- FEAT_RDM -------------------------------------------------------------
    //
    // DDI 0487 C4.1.69 "Advanced SIMD three same (extra)" and its scalar
    // twin (`opcode` 15:11 `0b1000S`), and C4.1.70 "Advanced SIMD vector x
    // indexed element" (`opcode` 15:12 `0b11S1`, `U` set). `S` (bit 11, or
    // 13 by element) picks the subtract. `size` is left free here and 0b00
    // and 0b11 are refused by `exec::ext`, as the decode pseudocode does.
    0xbf20fc00 0x2e008400 SqrdmlahVec    "sqrdmlah" VecThreeSame      Rdm "rounding doubling multiply-accumulate the high halves, saturating";
    0xbf20fc00 0x2e008c00 SqrdmlshVec    "sqrdmlsh" VecThreeSame      Rdm "rounding doubling multiply-subtract the high halves, saturating";
    0xff20fc00 0x7e008400 SqrdmlahScalar "sqrdmlah" SimdScalarThreeSz Rdm "scalar rounding doubling multiply-accumulate, saturating";
    0xff20fc00 0x7e008c00 SqrdmlshScalar "sqrdmlsh" SimdScalarThreeSz Rdm "scalar rounding doubling multiply-subtract, saturating";
    0xbf00f400 0x2f00d000 SqrdmlahElem   "sqrdmlah" VecByElem         Rdm "rounding doubling multiply-accumulate by one element, saturating";
    0xbf00f400 0x2f00f000 SqrdmlshElem   "sqrdmlsh" VecByElem         Rdm "rounding doubling multiply-subtract by one element, saturating";
    0xff00f400 0x7f00d000 SqrdmlahScalarElem "sqrdmlah" SimdScalarByElem Rdm "scalar rounding doubling multiply-accumulate by one element, saturating";
    0xff00f400 0x7f00f000 SqrdmlshScalarElem "sqrdmlsh" SimdScalarByElem Rdm "scalar rounding doubling multiply-subtract by one element, saturating";

    // -- FEAT_DotProd ---------------------------------------------------------
    //
    // C4.1.69 `opcode` 0b10010 and C4.1.70 `opcode` 0b1110, both with `size`
    // fixed at 0b10 in the mask: every other `size` is UNDEFINED.
    0xbfe0fc00 0x0e809400 SdotVec  "sdot" VecDot     DotProd "signed dot product of byte quadruples into words";
    0xbfe0fc00 0x2e809400 UdotVec  "udot" VecDot     DotProd "unsigned dot product of byte quadruples into words";
    0xbfc0f400 0x0f80e000 SdotElem "sdot" VecDotElem DotProd "signed dot product with one byte quadruple";
    0xbfc0f400 0x2f80e000 UdotElem "udot" VecDotElem DotProd "unsigned dot product with one byte quadruple";

    // -- FEAT_LRCPC and FEAT_LRCPC2 -----------------------------------------
    //
    // `LDAPR` is the atomic-memory-operation encoding with `o3:opc` 0b1100,
    // `A` set, `R` clear and `Rs` all ones (DDI 0487 C4.1.66, "Atomic
    // memory operations"); the LSE rows above leave `Rs` free but fix
    // `opc`, so they do not overlap. `LDAPUR`/`STLUR` are C4.1.67 "LDAPR/
    // STLR (unscaled immediate)", whose `size`:`opc` read the way `LDUR`'s
    // do; `size` 0b10 with `opc` 0b11 and `size` 0b11 with `opc` 0b1x are
    // unallocated and have no row.
    0xfffffc00 0x38bfc000 Ldaprb   "ldaprb"   LdStExclusive Lrcpc  "load a byte with RCpc acquire";
    0xfffffc00 0x78bfc000 Ldaprh   "ldaprh"   LdStExclusive Lrcpc  "load a halfword with RCpc acquire";
    0xfffffc00 0xb8bfc000 LdaprW   "ldapr"    LdStExclusive Lrcpc  "load a word with RCpc acquire";
    0xfffffc00 0xf8bfc000 LdaprX   "ldapr"    LdStExclusive Lrcpc  "load a doubleword with RCpc acquire";
    0xffe00c00 0x19000000 Stlurb   "stlurb"   LdStUnscaled  Lrcpc2 "store a byte with release, unscaled offset";
    0xffe00c00 0x19400000 Ldapurb  "ldapurb"  LdStUnscaled  Lrcpc2 "load a byte with RCpc acquire, unscaled offset";
    0xffe00c00 0x19800000 LdapursbX "ldapursb" LdStUnscaled Lrcpc2 "load a byte sign-extended to 64 bits with RCpc acquire, unscaled offset";
    0xffe00c00 0x19c00000 LdapursbW "ldapursb" LdStUnscaled Lrcpc2 "load a byte sign-extended to 32 bits with RCpc acquire, unscaled offset";
    0xffe00c00 0x59000000 Stlurh   "stlurh"   LdStUnscaled  Lrcpc2 "store a halfword with release, unscaled offset";
    0xffe00c00 0x59400000 Ldapurh  "ldapurh"  LdStUnscaled  Lrcpc2 "load a halfword with RCpc acquire, unscaled offset";
    0xffe00c00 0x59800000 LdapurshX "ldapursh" LdStUnscaled Lrcpc2 "load a halfword sign-extended to 64 bits with RCpc acquire, unscaled offset";
    0xffe00c00 0x59c00000 LdapurshW "ldapursh" LdStUnscaled Lrcpc2 "load a halfword sign-extended to 32 bits with RCpc acquire, unscaled offset";
    0xffe00c00 0x99000000 StlurW   "stlur"    LdStUnscaled  Lrcpc2 "store a word with release, unscaled offset";
    0xffe00c00 0x99400000 LdapurW  "ldapur"   LdStUnscaled  Lrcpc2 "load a word with RCpc acquire, unscaled offset";
    0xffe00c00 0x99800000 Ldapursw "ldapursw" LdStUnscaled  Lrcpc2 "load a word sign-extended to 64 bits with RCpc acquire, unscaled offset";
    0xffe00c00 0xd9000000 StlurX   "stlur"    LdStUnscaled  Lrcpc2 "store a doubleword with release, unscaled offset";
    0xffe00c00 0xd9400000 LdapurX  "ldapur"   LdStUnscaled  Lrcpc2 "load a doubleword with RCpc acquire, unscaled offset";

    // -- FEAT_FlagM and FEAT_FlagM2 -----------------------------------------
    //
    // DDI 0487 C4.1's "Rotate right into flags" and "Evaluate into flags"
    // groups (data processing, register, beside `ADCS` and told apart from
    // it by bits 15:10), and the `MSR (immediate)` encodings with `op1 == 0`, `CRn ==
    // 4` that the base table does not allocate: `op2` 0b000 `CFINV`, 0b001
    // `XAFLAG`, 0b010 `AXFLAG`.
    0xffffffff 0xd500401f Cfinv  "cfinv"  NoOperands FlagM  "invert the carry flag";
    0xffe07c10 0xba000400 Rmif   "rmif"   FlagRmif   FlagM  "rotate a register right and insert bits of it into the flags";
    0xfffffc1f 0x3a00080d Setf8  "setf8"  FlagSetf   FlagM  "set the flags from an 8-bit value";
    0xfffffc1f 0x3a00480d Setf16 "setf16" FlagSetf   FlagM  "set the flags from a 16-bit value";
    0xffffffff 0xd500403f Xaflag "xaflag" NoOperands FlagM2 "convert the flags from the external comparison format";
    0xffffffff 0xd500405f Axflag "axflag" NoOperands FlagM2 "convert the flags to the external comparison format";

    // -- FEAT_SB ----------------------------------------------------------------
    //
    // DDI 0487 C6.2 "SB": the barrier encoding with `op2` 0b111 and `CRm`
    // zero, beside `ISB`'s 0b110.
    0xffffffff 0xd50330ff Sb "sb" NoOperands Sb "speculation barrier";

    // -- FEAT_JSCVT -------------------------------------------------------------
    //
    // DDI 0487 C4.1 "Conversion between floating-point and integer" with
    // `sf` 0, `ftype` 0b01, `rmode` 0b11 and `opcode` 0b110: an encoding
    // the base rows leave unallocated.
    0xfffffc00 0x1e7e0000 Fjcvtzs "fjcvtzs" ExtFjcvtzs Jscvt "convert a double to a signed word the way JavaScript does";

    // -- FEAT_FRINTTS -----------------------------------------------------------
    //
    // DDI 0487 C4.1 "Floating-point data-processing (1 source)" `opcode`
    // 0b0100xx with `ftype` 0b0x (bit 23 fixed, so half precision has no
    // row), and "Advanced SIMD two-register miscellaneous" `opcode` 0b1111x
    // with `size<1>` clear. `op<0>`/`U` picks the FPCR rounding over
    // toward-zero, `op<1>`/bit 12 the 64-bit range.
    0xffbffc00 0x1e284000 Frint32z    "frint32z" FpOneSrc     FrintTs "round toward zero to an integral value in the int32 range";
    0xffbffc00 0x1e28c000 Frint32x    "frint32x" FpOneSrc     FrintTs "round to an integral value in the int32 range";
    0xffbffc00 0x1e294000 Frint64z    "frint64z" FpOneSrc     FrintTs "round toward zero to an integral value in the int64 range";
    0xffbffc00 0x1e29c000 Frint64x    "frint64x" FpOneSrc     FrintTs "round to an integral value in the int64 range";
    0xbfbffc00 0x0e21e800 Frint32zVec "frint32z" VecTwoMiscFp FrintTs "round lanes toward zero to integral values in the int32 range";
    0xbfbffc00 0x2e21e800 Frint32xVec "frint32x" VecTwoMiscFp FrintTs "round lanes to integral values in the int32 range";
    0xbfbffc00 0x0e21f800 Frint64zVec "frint64z" VecTwoMiscFp FrintTs "round lanes toward zero to integral values in the int64 range";
    0xbfbffc00 0x2e21f800 Frint64xVec "frint64x" VecTwoMiscFp FrintTs "round lanes to integral values in the int64 range";

    // -- FEAT_FCMA ---------------------------------------------------------------
    //
    // DDI 0487 C4.1.69 "Advanced SIMD three same (extra)" `opcode` 0b110xx
    // (`FCMLA`) and 0b111x0 (`FCADD`), and C4.1.70's `U == 1`, `opcode`
    // 0b0xx1 (`FCMLA` by element). `size` is left free and checked by
    // `exec::ext`: 0b00 is reserved, 0b01 needs FEAT_FP16, and a doubleword
    // needs `Q`.
    0xbf20e400 0x2e00c400 FcmlaVec  "fcmla" VecFcmla     Fcma "complex multiply-accumulate with rotation";
    0xbf20ec00 0x2e00e400 FcaddVec  "fcadd" VecFcadd     Fcma "complex add with rotation";
    0xbf009400 0x2f001000 FcmlaElem "fcmla" VecFcmlaElem Fcma "complex multiply-accumulate by one element, with rotation";

    // -- FEAT_I8MM -----------------------------------------------------------------
    //
    // DDI 0487 C4.1.69 "Advanced SIMD three same (extra)" `opcode` 0b10100
    // (`SMMLA`/`UMMLA` by `U`), 0b10101 (`USMMLA`) and 0b10011 (`USDOT`),
    // all with `size` 0b10 and the matrix forms with `Q` set; and C4.1.70's
    // `opcode` 0b1111 with `U` clear, `size` 0b00 `SUDOT` and 0b10 `USDOT`.
    0xffe0fc00 0x4e80a400 Smmla     "smmla"  VecDot     I8mm "signed 8-bit integer matrix multiply-accumulate";
    0xffe0fc00 0x6e80a400 Ummla     "ummla"  VecDot     I8mm "unsigned 8-bit integer matrix multiply-accumulate";
    0xffe0fc00 0x4e80ac00 Usmmla    "usmmla" VecDot     I8mm "unsigned by signed 8-bit integer matrix multiply-accumulate";
    0xbfe0fc00 0x0e809c00 UsdotVec  "usdot"  VecDot     I8mm "dot product of unsigned by signed byte quadruples into words";
    0xbfc0f400 0x0f80f000 UsdotElem "usdot"  VecDotElem I8mm "dot product of unsigned bytes with one signed quadruple";
    0xbfc0f400 0x0f00f000 SudotElem "sudot"  VecDotElem I8mm "dot product of signed bytes with one unsigned quadruple";

    // -- FEAT_FP16 ---------------------------------------------------------------
    //
    // DDI 0487 C4.1's "Advanced SIMD three same (FP16)" (`a` at bit 23,
    // `opcode` 13:11), "two-register miscellaneous (FP16)" (`a`, `opcode`
    // 16:12), their scalar twins, the half-precision forms of the pairwise
    // and across-lanes reductions (`U` clear where single precision has it
    // set), the by-element group with `size` 0b00, and the modified
    // immediate with `o2` set. The scalar instructions that share `ftype`
    // with single and double precision are base rows; see `Feat::Fp16`.
    0xbfe0fc00 0x0e400400 FmaxnmH   "fmaxnm"  Fp16Same Fp16 "lanewise half-precision maximum, preferring a number";
    0xbfe0fc00 0x0e400c00 FmlaH     "fmla"    Fp16Same Fp16 "lanewise half-precision fused multiply-add";
    0xbfe0fc00 0x0e401400 FaddH     "fadd"    Fp16Same Fp16 "lanewise half-precision add";
    0xbfe0fc00 0x0e401c00 FmulxH    "fmulx"   Fp16Same Fp16 "lanewise half-precision multiply extended";
    0xbfe0fc00 0x0e402400 FcmeqH    "fcmeq"   Fp16Same Fp16 "lanewise half-precision compare for equality";
    0xbfe0fc00 0x0e403400 FmaxH     "fmax"    Fp16Same Fp16 "lanewise half-precision maximum, propagating a NaN";
    0xbfe0fc00 0x0e403c00 FrecpsH   "frecps"  Fp16Same Fp16 "lanewise half-precision reciprocal step";
    0xbfe0fc00 0x0ec00400 FminnmH   "fminnm"  Fp16Same Fp16 "lanewise half-precision minimum, preferring a number";
    0xbfe0fc00 0x0ec00c00 FmlsH     "fmls"    Fp16Same Fp16 "lanewise half-precision fused multiply-subtract";
    0xbfe0fc00 0x0ec01400 FsubH     "fsub"    Fp16Same Fp16 "lanewise half-precision subtract";
    0xbfe0fc00 0x0ec03400 FminH     "fmin"    Fp16Same Fp16 "lanewise half-precision minimum, propagating a NaN";
    0xbfe0fc00 0x0ec03c00 FrsqrtsH  "frsqrts" Fp16Same Fp16 "lanewise half-precision reciprocal square root step";
    0xbfe0fc00 0x2e400400 FmaxnmpH  "fmaxnmp" Fp16Same Fp16 "pairwise half-precision maximum, preferring a number";
    0xbfe0fc00 0x2e401400 FaddpH    "faddp"   Fp16Same Fp16 "pairwise half-precision add";
    0xbfe0fc00 0x2e401c00 FmulH     "fmul"    Fp16Same Fp16 "lanewise half-precision multiply";
    0xbfe0fc00 0x2e402400 FcmgeH    "fcmge"   Fp16Same Fp16 "lanewise half-precision compare greater than or equal";
    0xbfe0fc00 0x2e402c00 FacgeH    "facge"   Fp16Same Fp16 "lanewise half-precision absolute compare greater than or equal";
    0xbfe0fc00 0x2e403400 FmaxpH    "fmaxp"   Fp16Same Fp16 "pairwise half-precision maximum, propagating a NaN";
    0xbfe0fc00 0x2e403c00 FdivH     "fdiv"    Fp16Same Fp16 "lanewise half-precision divide";
    0xbfe0fc00 0x2ec00400 FminnmpH  "fminnmp" Fp16Same Fp16 "pairwise half-precision minimum, preferring a number";
    0xbfe0fc00 0x2ec01400 FabdH     "fabd"    Fp16Same Fp16 "lanewise half-precision absolute difference";
    0xbfe0fc00 0x2ec02400 FcmgtH    "fcmgt"   Fp16Same Fp16 "lanewise half-precision compare greater than";
    0xbfe0fc00 0x2ec02c00 FacgtH    "facgt"   Fp16Same Fp16 "lanewise half-precision absolute compare greater than";
    0xbfe0fc00 0x2ec03400 FminpH    "fminp"   Fp16Same Fp16 "pairwise half-precision minimum, propagating a NaN";

    0xffe0fc00 0x5e401c00 FmulxHs   "fmulx"   Fp16ScalarSame Fp16 "half-precision multiply extended";
    0xffe0fc00 0x5e402400 FcmeqHs   "fcmeq"   Fp16ScalarSame Fp16 "half-precision compare for equality";
    0xffe0fc00 0x5e403c00 FrecpsHs  "frecps"  Fp16ScalarSame Fp16 "half-precision reciprocal step";
    0xffe0fc00 0x5ec03c00 FrsqrtsHs "frsqrts" Fp16ScalarSame Fp16 "half-precision reciprocal square root step";
    0xffe0fc00 0x7e402400 FcmgeHs   "fcmge"   Fp16ScalarSame Fp16 "half-precision compare greater than or equal";
    0xffe0fc00 0x7e402c00 FacgeHs   "facge"   Fp16ScalarSame Fp16 "half-precision absolute compare greater than or equal";
    0xffe0fc00 0x7ec01400 FabdHs    "fabd"    Fp16ScalarSame Fp16 "half-precision absolute difference";
    0xffe0fc00 0x7ec02400 FcmgtHs   "fcmgt"   Fp16ScalarSame Fp16 "half-precision compare greater than";
    0xffe0fc00 0x7ec02c00 FacgtHs   "facgt"   Fp16ScalarSame Fp16 "half-precision absolute compare greater than";

    0xbffffc00 0x0e798800 FrintnH   "frintn"  Fp16Misc Fp16 "round half-precision lanes, ties to even";
    0xbffffc00 0x0e799800 FrintmH   "frintm"  Fp16Misc Fp16 "round half-precision lanes toward -infinity";
    0xbffffc00 0x0e79a800 FcvtnsH   "fcvtns"  Fp16Misc Fp16 "convert half-precision lanes to signed integers, ties to even";
    0xbffffc00 0x0e79b800 FcvtmsH   "fcvtms"  Fp16Misc Fp16 "convert half-precision lanes to signed integers, toward -infinity";
    0xbffffc00 0x0e79c800 FcvtasH   "fcvtas"  Fp16Misc Fp16 "convert half-precision lanes to signed integers, ties away";
    0xbffffc00 0x0e79d800 ScvtfH    "scvtf"   Fp16Misc Fp16 "convert signed halfword lanes to half precision";
    0xbffffc00 0x0ef8c800 FcmgtZeroH "fcmgt"  Fp16Misc Fp16 "compare half-precision lanes greater than zero";
    0xbffffc00 0x0ef8d800 FcmeqZeroH "fcmeq"  Fp16Misc Fp16 "compare half-precision lanes equal to zero";
    0xbffffc00 0x0ef8e800 FcmltZeroH "fcmlt"  Fp16Misc Fp16 "compare half-precision lanes less than zero";
    0xbffffc00 0x0ef8f800 FabsH     "fabs"    Fp16Misc Fp16 "half-precision absolute value lanewise";
    0xbffffc00 0x0ef98800 FrintpH   "frintp"  Fp16Misc Fp16 "round half-precision lanes toward +infinity";
    0xbffffc00 0x0ef99800 FrintzH   "frintz"  Fp16Misc Fp16 "round half-precision lanes toward zero";
    0xbffffc00 0x0ef9a800 FcvtpsH   "fcvtps"  Fp16Misc Fp16 "convert half-precision lanes to signed integers, toward +infinity";
    0xbffffc00 0x0ef9b800 FcvtzsH   "fcvtzs"  Fp16Misc Fp16 "convert half-precision lanes to signed integers, toward zero";
    0xbffffc00 0x0ef9d800 FrecpeH   "frecpe"  Fp16Misc Fp16 "half-precision reciprocal estimate lanewise";
    0xbffffc00 0x2e798800 FrintaH   "frinta"  Fp16Misc Fp16 "round half-precision lanes, ties away from zero";
    0xbffffc00 0x2e799800 FrintxH   "frintx"  Fp16Misc Fp16 "round half-precision lanes in the current mode, signalling inexact";
    0xbffffc00 0x2e79a800 FcvtnuH   "fcvtnu"  Fp16Misc Fp16 "convert half-precision lanes to unsigned integers, ties to even";
    0xbffffc00 0x2e79b800 FcvtmuH   "fcvtmu"  Fp16Misc Fp16 "convert half-precision lanes to unsigned integers, toward -infinity";
    0xbffffc00 0x2e79c800 FcvtauH   "fcvtau"  Fp16Misc Fp16 "convert half-precision lanes to unsigned integers, ties away";
    0xbffffc00 0x2e79d800 UcvtfH    "ucvtf"   Fp16Misc Fp16 "convert unsigned halfword lanes to half precision";
    0xbffffc00 0x2ef8c800 FcmgeZeroH "fcmge"  Fp16Misc Fp16 "compare half-precision lanes greater than or equal to zero";
    0xbffffc00 0x2ef8d800 FcmleZeroH "fcmle"  Fp16Misc Fp16 "compare half-precision lanes less than or equal to zero";
    0xbffffc00 0x2ef8f800 FnegH     "fneg"    Fp16Misc Fp16 "half-precision negate lanewise";
    0xbffffc00 0x2ef99800 FrintiH   "frinti"  Fp16Misc Fp16 "round half-precision lanes in the current mode";
    0xbffffc00 0x2ef9a800 FcvtpuH   "fcvtpu"  Fp16Misc Fp16 "convert half-precision lanes to unsigned integers, toward +infinity";
    0xbffffc00 0x2ef9b800 FcvtzuH   "fcvtzu"  Fp16Misc Fp16 "convert half-precision lanes to unsigned integers, toward zero";
    0xbffffc00 0x2ef9d800 FrsqrteH  "frsqrte" Fp16Misc Fp16 "half-precision reciprocal square root estimate lanewise";
    0xbffffc00 0x2ef9f800 FsqrtH    "fsqrt"   Fp16Misc Fp16 "half-precision square root lanewise";

    0xfffffc00 0x5e79a800 FcvtnsHs  "fcvtns"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to a signed integer, ties to even";
    0xfffffc00 0x5e79b800 FcvtmsHs  "fcvtms"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to a signed integer, toward -infinity";
    0xfffffc00 0x5e79c800 FcvtasHs  "fcvtas"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to a signed integer, ties away";
    0xfffffc00 0x5e79d800 ScvtfHs   "scvtf"   Fp16ScalarMisc Fp16 "convert a signed halfword scalar to half precision";
    0xfffffc00 0x5ef8c800 FcmgtZeroHs "fcmgt" Fp16ScalarMisc Fp16 "compare a half-precision scalar greater than zero";
    0xfffffc00 0x5ef8d800 FcmeqZeroHs "fcmeq" Fp16ScalarMisc Fp16 "compare a half-precision scalar equal to zero";
    0xfffffc00 0x5ef8e800 FcmltZeroHs "fcmlt" Fp16ScalarMisc Fp16 "compare a half-precision scalar less than zero";
    0xfffffc00 0x5ef9a800 FcvtpsHs  "fcvtps"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to a signed integer, toward +infinity";
    0xfffffc00 0x5ef9b800 FcvtzsHs  "fcvtzs"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to a signed integer, toward zero";
    0xfffffc00 0x5ef9d800 FrecpeHs  "frecpe"  Fp16ScalarMisc Fp16 "half-precision reciprocal estimate";
    0xfffffc00 0x5ef9f800 FrecpxHs  "frecpx"  Fp16ScalarMisc Fp16 "half-precision reciprocal exponent";
    0xfffffc00 0x7e79a800 FcvtnuHs  "fcvtnu"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to an unsigned integer, ties to even";
    0xfffffc00 0x7e79b800 FcvtmuHs  "fcvtmu"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to an unsigned integer, toward -infinity";
    0xfffffc00 0x7e79c800 FcvtauHs  "fcvtau"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to an unsigned integer, ties away";
    0xfffffc00 0x7e79d800 UcvtfHs   "ucvtf"   Fp16ScalarMisc Fp16 "convert an unsigned halfword scalar to half precision";
    0xfffffc00 0x7ef8c800 FcmgeZeroHs "fcmge" Fp16ScalarMisc Fp16 "compare a half-precision scalar greater than or equal to zero";
    0xfffffc00 0x7ef8d800 FcmleZeroHs "fcmle" Fp16ScalarMisc Fp16 "compare a half-precision scalar less than or equal to zero";
    0xfffffc00 0x7ef9a800 FcvtpuHs  "fcvtpu"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to an unsigned integer, toward +infinity";
    0xfffffc00 0x7ef9b800 FcvtzuHs  "fcvtzu"  Fp16ScalarMisc Fp16 "convert a half-precision scalar to an unsigned integer, toward zero";
    0xfffffc00 0x7ef9d800 FrsqrteHs "frsqrte" Fp16ScalarMisc Fp16 "half-precision reciprocal square root estimate";

    0xfffffc00 0x5e30c800 FmaxnmpHs "fmaxnmp" Fp16Pair   Fp16 "maximum of the two half-precision lanes, preferring a number";
    0xfffffc00 0x5e30d800 FaddpHs   "faddp"   Fp16Pair   Fp16 "add the two half-precision lanes";
    0xfffffc00 0x5e30f800 FmaxpHs   "fmaxp"   Fp16Pair   Fp16 "maximum of the two half-precision lanes, propagating a NaN";
    0xfffffc00 0x5eb0c800 FminnmpHs "fminnmp" Fp16Pair   Fp16 "minimum of the two half-precision lanes, preferring a number";
    0xfffffc00 0x5eb0f800 FminpHs   "fminp"   Fp16Pair   Fp16 "minimum of the two half-precision lanes, propagating a NaN";
    0xbffffc00 0x0e30c800 FmaxnmvH  "fmaxnmv" Fp16Across Fp16 "half-precision maximum across the lanes, preferring a number";
    0xbffffc00 0x0e30f800 FmaxvH    "fmaxv"   Fp16Across Fp16 "half-precision maximum across the lanes, propagating a NaN";
    0xbffffc00 0x0eb0c800 FminnmvH  "fminnmv" Fp16Across Fp16 "half-precision minimum across the lanes, preferring a number";
    0xbffffc00 0x0eb0f800 FminvH    "fminv"   Fp16Across Fp16 "half-precision minimum across the lanes, propagating a NaN";

    0xbfc0f400 0x0f001000 FmlaElemH  "fmla"  Fp16Elem       Fp16 "half-precision fused multiply-add by one element";
    0xbfc0f400 0x0f005000 FmlsElemH  "fmls"  Fp16Elem       Fp16 "half-precision fused multiply-subtract by one element";
    0xbfc0f400 0x0f009000 FmulElemH  "fmul"  Fp16Elem       Fp16 "half-precision multiply by one element";
    0xbfc0f400 0x2f009000 FmulxElemH "fmulx" Fp16Elem       Fp16 "half-precision multiply extended by one element";
    0xffc0f400 0x5f001000 FmlaElemHs  "fmla"  Fp16ScalarElem Fp16 "scalar half-precision fused multiply-add by one element";
    0xffc0f400 0x5f005000 FmlsElemHs  "fmls"  Fp16ScalarElem Fp16 "scalar half-precision fused multiply-subtract by one element";
    0xffc0f400 0x5f009000 FmulElemHs  "fmul"  Fp16ScalarElem Fp16 "scalar half-precision multiply by one element";
    0xffc0f400 0x7f009000 FmulxElemHs "fmulx" Fp16ScalarElem Fp16 "scalar half-precision multiply extended by one element";

    // -- FEAT_FHM ------------------------------------------------------------------
    //
    // DDI 0487 C4.1 "Advanced SIMD three same" `opcode` 0b11101 (`U` clear)
    // and 0b11001 (`U` set) with `size<0>` clear, `size<1>` picking the
    // subtract; and "Advanced SIMD vector x indexed element" `size` 0b10,
    // `opcode` 0b0000/0b0100 (`U` clear) and 0b1000/0b1100 (`U` set).
    0xbfe0fc00 0x0e20ec00 FmlalVec   "fmlal"  FhmVec  Fhm "widening half-precision multiply-add, low halves";
    0xbfe0fc00 0x0ea0ec00 FmlslVec   "fmlsl"  FhmVec  Fhm "widening half-precision multiply-subtract, low halves";
    0xbfe0fc00 0x2e20cc00 Fmlal2Vec  "fmlal2" FhmVec  Fhm "widening half-precision multiply-add, high halves";
    0xbfe0fc00 0x2ea0cc00 Fmlsl2Vec  "fmlsl2" FhmVec  Fhm "widening half-precision multiply-subtract, high halves";
    0xbfc0f400 0x0f800000 FmlalElem  "fmlal"  FhmElem Fhm "widening half-precision multiply-add by one element, low halves";
    0xbfc0f400 0x0f804000 FmlslElem  "fmlsl"  FhmElem Fhm "widening half-precision multiply-subtract by one element, low halves";
    0xbfc0f400 0x2f808000 Fmlal2Elem "fmlal2" FhmElem Fhm "widening half-precision multiply-add by one element, high halves";
    0xbfc0f400 0x2f80c000 Fmlsl2Elem "fmlsl2" FhmElem Fhm "widening half-precision multiply-subtract by one element, high halves";

    // -- FEAT_BF16 -----------------------------------------------------------------
    //
    // DDI 0487 C4.1 "Advanced SIMD three-register extension" `opcode`
    // 0b1111 (`BFDOT` with `size` 0b01, `BFMLALB`/`T` with 0b11, `Q`
    // picking bottom or top) and 0b1101 (`BFMMLA`); "vector x indexed
    // element" `opcode` 0b1111 with `U` clear and `size` 0b01/0b11; and
    // "two-register miscellaneous" `opcode` 0b10110 with `size` 0b10. `BFCVT`
    // is beside `FCVT`, which it would otherwise be shadowed by.
    0xbfe0fc00 0x2e40fc00 BfdotVec     "bfdot"    Bf16Vec      Bf16 "BFloat16 pair dot product accumulated into single precision";
    0xffe0fc00 0x6e40ec00 Bfmmla       "bfmmla"   Bf16Vec      Bf16 "BFloat16 matrix multiply-accumulate into single precision";
    0xffe0fc00 0x2ec0fc00 Bfmlalb      "bfmlalb"  Bf16Vec      Bf16 "BFloat16 multiply-add of the even lanes into single precision";
    0xffe0fc00 0x6ec0fc00 Bfmlalt      "bfmlalt"  Bf16Vec      Bf16 "BFloat16 multiply-add of the odd lanes into single precision";
    0xbfc0f400 0x0f40f000 BfdotElem    "bfdot"    Bf16DotElem  Bf16 "BFloat16 dot product with one pair";
    0xffc0f400 0x0fc0f000 BfmlalbElem  "bfmlalb"  Bf16MlalElem Bf16 "BFloat16 multiply-add of the even lanes by one element";
    0xffc0f400 0x4fc0f000 BfmlaltElem  "bfmlalt"  Bf16MlalElem Bf16 "BFloat16 multiply-add of the odd lanes by one element";
    0xfffffc00 0x0ea16800 Bfcvtn       "bfcvtn"   Bf16Cvtn     Bf16 "convert singles to BFloat16 into the low half";
    0xfffffc00 0x4ea16800 Bfcvtn2      "bfcvtn2"  Bf16Cvtn     Bf16 "convert singles to BFloat16 into the high half";

    // -- Additional Advanced SIMD arithmetic and scalar conversions --------
    // Append rows here to keep existing Op discriminants stable.
    0xbf20fc00 0x0e207c00 SabaVec "saba" VecThreeSame AdvSimd "accumulate signed absolute differences";
    0xbf20fc00 0x2e207c00 UabaVec "uaba" VecThreeSame AdvSimd "accumulate unsigned absolute differences";
    0xbfe0fc00 0x2e209c00 PmulVec "pmul" VecThreeSame AdvSimd "multiply byte polynomials and keep each low byte";
    0xbf3ffc00 0x0e202800 SaddlpVec "saddlp" VecPairLong AdvSimd "add adjacent signed lanes into wider lanes";
    0xbf3ffc00 0x2e202800 UaddlpVec "uaddlp" VecPairLong AdvSimd "add adjacent unsigned lanes into wider lanes";
    0xbf3ffc00 0x0e206800 SadalpVec "sadalp" VecPairLong AdvSimd "accumulate adjacent signed lane sums into wider lanes";
    0xbf3ffc00 0x2e206800 UadalpVec "uadalp" VecPairLong AdvSimd "accumulate adjacent unsigned lane sums into wider lanes";
    0xbf20fc00 0x0e205000 SabalVec "sabal" VecThreeDiff AdvSimd "accumulate signed absolute differences into wider lanes";
    0xbf20fc00 0x2e205000 UabalVec "uabal" VecThreeDiff AdvSimd "accumulate unsigned absolute differences into wider lanes";
    0xbf20fc00 0x0e207000 SabdlVec "sabdl" VecThreeDiff AdvSimd "widen signed absolute differences";
    0xbf20fc00 0x2e207000 UabdlVec "uabdl" VecThreeDiff AdvSimd "widen unsigned absolute differences";
    0xff80fc00 0x5f00e400 ScvtfFixScalar "scvtf" SimdScalarFix AdvSimd "convert a signed fixed-point scalar to floating point";
    0xff80fc00 0x7f00e400 UcvtfFixScalar "ucvtf" SimdScalarFix AdvSimd "convert an unsigned fixed-point scalar to floating point";
    0xff80fc00 0x5f00fc00 FcvtzsFixScalar "fcvtzs" SimdScalarFix AdvSimd "convert a scalar to signed fixed point, toward zero";
    0xff80fc00 0x7f00fc00 FcvtzuFixScalar "fcvtzu" SimdScalarFix AdvSimd "convert a scalar to unsigned fixed point, toward zero";
    0xffa0fc00 0x7e20ec00 FacgeScalar "facge" SimdScalarThree AdvSimd "compare absolute scalars greater or equal";
    0xffa0fc00 0x7ea0ec00 FacgtScalar "facgt" SimdScalarThree AdvSimd "compare absolute scalars greater than";

    // Last in the table, not beside `CAS`, so that the rows before keep the
    // `Op` numbers they were published with.
    // -- FEAT_LSE: compare-and-swap pair -------------------------------------
    //
    // `CASP`, `CASPA`, `CASPL` and `CASPAL` (DDI 0487 C6.2 "CASP"): the value
    // `0x08207c00` under `0xbfa07c00`, with `sz` (bit 30) choosing the pair of
    // words or of doublewords and `L` (bit 22) and `o0` (bit 15) left free as
    // on `CAS`. `Rs` and `Rt` each name the first register of a pair, and the
    // pseudocode opens with `if Rs<0> == '1' then UNDEFINED` and the same for
    // `Rt` -- so bit 16 and bit 0 are in the mask as zeroes and an odd
    // register is a word the table does not hold, as the size the exclusive
    // pairs lack is.
    0xffa17c01 0x08207c00 CaspW   "casp"   AtomicPair Lse "compare and swap a pair of words";
    0xffa17c01 0x48207c00 CaspX   "casp"   AtomicPair Lse "compare and swap a pair of doublewords";
    // -- Advanced SIMD: the reciprocal family and the last scalar forms -----
    // At the end of the list rather than beside their neighbours in the
    // encoding: `Op`'s discriminants follow this order, and a row added in
    // the middle renumbers every operation after it.
    0xbfa0fc00 0x0e20fc00 FrecpsVec "frecps" VecThreeSameFp AdvSimd "lanewise reciprocal step";
    0xbfa0fc00 0x0ea0fc00 FrsqrtsVec "frsqrts" VecThreeSameFp AdvSimd "lanewise reciprocal square root step";
    // `FCVTXN` narrows a double and nothing else: `sz` clear is unallocated,
    // and the mask pins it.
    0xbffffc00 0x2e616800 FcvtxnVec "fcvtxn" VecNarrow AdvSimd "convert double lanes to single, rounding to odd";
    0xbfbffc00 0x0ea1d800 FrecpeVec "frecpe" VecTwoMiscFp AdvSimd "reciprocal estimate lanewise";
    0xbfbffc00 0x2ea1d800 FrsqrteVec "frsqrte" VecTwoMiscFp AdvSimd "reciprocal square root estimate lanewise";
    // The unsigned estimates take a 32-bit fixed-point lane and no other, so
    // `sz` is pinned clear and they print through the floating-point
    // arrangement, which is `2S`/`4S` there.
    0xbffffc00 0x0ea1c800 UrecpeVec "urecpe" VecTwoMiscFp AdvSimd "unsigned fixed-point reciprocal estimate lanewise";
    0xbffffc00 0x2ea1c800 UrsqrteVec "ursqrte" VecTwoMiscFp AdvSimd "unsigned fixed-point reciprocal square root estimate lanewise";
    0xffe0fc00 0x5ee08c00 CmtstScalar "cmtst" SimdScalarThree AdvSimd "compare scalars for a common set bit";
    0xffa0fc00 0x5e20fc00 FrecpsScalar "frecps" SimdScalarThree AdvSimd "reciprocal step of two scalars";
    0xffa0fc00 0x5ea0fc00 FrsqrtsScalar "frsqrts" SimdScalarThree AdvSimd "reciprocal square root step of two scalars";
    0xffbffc00 0x7e30c800 FmaxnmpScalar "fmaxnmp" SimdScalarPair AdvSimd "maximum of the two lanes of a vector, preferring a number";
    0xffbffc00 0x7eb0c800 FminnmpScalar "fminnmp" SimdScalarPair AdvSimd "minimum of the two lanes of a vector, preferring a number";
    0xffbffc00 0x5ea1d800 FrecpeScalar "frecpe" SimdScalarCvtFp AdvSimd "reciprocal estimate of a scalar";
    0xffbffc00 0x7ea1d800 FrsqrteScalar "frsqrte" SimdScalarCvtFp AdvSimd "reciprocal square root estimate of a scalar";
    0xffbffc00 0x5ea1f800 FrecpxScalar "frecpx" SimdScalarCvtFp AdvSimd "reciprocal exponent of a scalar";
    // `FCVTXN Sd, Dn`: the one row of this format whose two registers differ
    // in width, with `sz` pinned set.
    0xfffffc00 0x7e616800 FcvtxnScalar "fcvtxn" SimdScalarCvtFp AdvSimd "convert a double scalar to single, rounding to odd";
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

/// How many rows may share one top-level bucket.
///
/// A compile-time bound: [`build_index`] panics during const evaluation if a
/// bucket overflows it, which is a build break rather than a silently
/// truncated decode table. `the_busiest_decode_bucket_has_headroom` reports
/// the margin so that break never arrives as a surprise — the scalar
/// floating-point rows took the busiest bucket from 46 to 90, and the
/// Advanced SIMD rows would have taken it past 160 had the index not gained a
/// bit at the same time (see [`INDEX_BITS`]).
const BUCKET_CAP: usize = 320;

/// How many buckets [`INDEX`] has, and therefore how many bits of the encoding
/// the first cut reads.
///
/// Five, not four. DDI 0487 C4.1's `op0` is bits 28:25, and that was the whole
/// index until Advanced SIMD landed — at which point it stopped separating
/// anything, because **every** Advanced SIMD data-processing encoding has
/// `op0 == 0b0111`. Bit 24 is the next cut the architecture itself makes: it
/// splits the register forms (`0x0e…` — three-same, two-misc, copy, permute)
/// from the immediate forms (`0x0f…` — modified immediate, shift by immediate,
/// by element), and it splits the structure loads and stores the same way.
const INDEX_BITS: u32 = 5;

/// One bucket of [`INDEX`]: the rows whose fixed bits are compatible with one
/// value of the top-level index field.
#[derive(Debug, Clone, Copy)]
pub struct Bucket {
    /// How many entries of `rows` are used.
    len: u16,
    /// Indices into [`TABLE`], in table order.
    rows: [u16; BUCKET_CAP],
}

/// The bits the index is cut on, 28:24.
const INDEX_MASK: u32 = 0x1f00_0000;

/// The rows to scan for each value of bits 28:24.
///
/// DDI 0487 C4.1 classifies every A64 encoding on bits 28:25, so those are the
/// natural first cut, and bit 24 is the second cut the architecture itself
/// makes, for the reason `INDEX_BITS` records. A row whose mask leaves one of
/// these bits free — `B`, whose 26-bit displacement reaches bit 25 — appears in
/// every bucket it is compatible with, so the index cannot hide an instruction
/// the table declares. Built by a `const fn` from `TABLE` itself, so it is a
/// derived cache in the strict sense: it cannot disagree with what it indexes,
/// and adding a row needs no second edit.
pub static INDEX: [Bucket; 1 << INDEX_BITS] = build_index(TABLE);

/// Compute [`INDEX`] at compile time.
const fn build_index(table: &[Insn]) -> [Bucket; 1 << INDEX_BITS] {
    let mut index = [Bucket {
        len: 0,
        rows: [0; BUCKET_CAP],
    }; 1 << INDEX_BITS];
    let mut op0 = 0usize;
    while op0 < (1 << INDEX_BITS) {
        let probe = (op0 as u32) << 24;
        let mut i = 0usize;
        while i < table.len() {
            let row = &table[i];
            // Compatible when every bit of 28:24 the row fixes agrees.
            if (probe ^ row.bits) & row.mask & INDEX_MASK == 0 {
                let n = index[op0].len as usize;
                assert!(n < BUCKET_CAP, "raise BUCKET_CAP: a decode bucket is full");
                index[op0].rows[n] = i as u16;
                index[op0].len += 1;
            }
            i += 1;
        }
        op0 += 1;
    }
    index
}

/// Decode a 32-bit A64 instruction word.
///
/// `None` is UNDEFINED, which covers both an encoding nothing allocates and
/// one whose feature `features` lacks — a guest cannot tell the two apart, and
/// neither may we: `ROADMAP.md` §6.1.1 makes probing by `UNDEF` the way a
/// guest discovers what it is running on.
///
/// # The memo
///
/// `scan` is the definition: the first row of [`TABLE`], in table order,
/// whose fixed bits match and whose feature is present. It is a linear search
/// of a bucket, and the buckets are not small — an Advanced SIMD word looks at
/// over a hundred rows before it finds its own, which was 258 host
/// instructions per guest instruction on a floating-point loop and a fifth of
/// everything the interpreter did there.
///
/// So the answer is remembered, in `MEMO`, keyed on the whole word and the
/// whole feature set. That is every input `scan` has and [`TABLE`] is a
/// `static`, so an entry can never be stale: there is nothing to invalidate
/// and nothing a snapshot, a reset or self-modifying code could make wrong. A
/// program rewriting itself changes which *word* is asked about, and the word
/// is the key.
#[inline]
#[must_use]
pub fn decode(word: u32, features: Features) -> Option<&'static Insn> {
    let key = memo_key(word, features);
    let entry = MEMO[memo_index(word)].load(Ordering::Relaxed);
    let row = entry >> MEMO_ROW;
    // The one case worth being inline for: a word this feature set has decoded
    // before, to an instruction. An empty slot is all zeroes — which is also
    // the key for word zero on a core with no optional feature — and the row
    // field is what tells the two apart, so one comparison against
    // `MEMO_FIRST_ROW` rules out the empty slot and the UNDEFINED one
    // together.
    if entry & MEMO_KEY == key && row >= MEMO_FIRST_ROW {
        return TABLE.get((row - MEMO_FIRST_ROW) as usize);
    }
    decode_miss(word, features, key, entry)
}

/// Everything [`decode`] does that is not a remembered instruction: a
/// remembered UNDEFINED, and the scan-and-remember of a word not seen before.
///
/// Out of line, so that the caller's inlined hit is a load, a compare and an
/// index rather than a function with [`scan`] in it — which is what `decode`
/// was for one commit, and it cost a frame's worth of saved registers on every
/// instruction to make room for a loop that almost never ran.
#[cold]
#[inline(never)]
fn decode_miss(word: u32, features: Features, key: u64, entry: u64) -> Option<&'static Insn> {
    if entry & MEMO_KEY == key && entry >> MEMO_ROW == MEMO_UNDEFINED {
        return None;
    }
    let found = scan(word, features);
    let row = match found {
        Some(index) => index as u64 + MEMO_FIRST_ROW,
        None => MEMO_UNDEFINED,
    };
    MEMO[memo_index(word)].store(key | (row << MEMO_ROW), Ordering::Relaxed);
    found.map(|index| &TABLE[index])
}

/// The index into [`TABLE`] of the row `word` decodes to: [`decode`] without
/// its memo, and the definition the memo is checked against.
fn scan(word: u32, features: Features) -> Option<usize> {
    let bucket = &INDEX[field(word, 28, 24) as usize];
    let mut i = 0usize;
    while i < bucket.len as usize {
        let index = bucket.rows[i] as usize;
        let insn = &TABLE[index];
        if word & insn.mask == insn.bits && features.has(insn.feat) {
            return Some(index);
        }
        i += 1;
    }
    None
}

/// How many slots [`MEMO`] has, as a power of two.
///
/// Four thousand is several times the number of distinct instruction words a
/// kernel's hot paths cycle through, and thirty-two kilobytes — the whole
/// table fits in a first-level data cache beside the guest's own state.
const MEMO_BITS: u32 = 12;

/// How many bits of the hashed word an entry keeps: the ones [`memo_index`]
/// does not already say.
///
/// The hash is a multiplication by an odd constant, which is a bijection on
/// `u32`, so the top [`MEMO_BITS`] of the product (the slot) and the bottom
/// twenty (kept here) *are* the word — an entry that matches both was
/// decoded from exactly this word. Keeping the product rather than the word
/// is what leaves room for one bit per optional feature.
const MEMO_WORD_BITS: u32 = 32 - MEMO_BITS;

/// Where an entry keeps the feature set it was decoded under: above the word.
const MEMO_FEATURES: u32 = MEMO_WORD_BITS;

/// How many feature flags an entry has room for.
const MEMO_FEATURE_BITS: u32 = 32;

/// Where an entry keeps its answer: above the feature bits.
const MEMO_ROW: u32 = MEMO_FEATURES + MEMO_FEATURE_BITS;

// The row field must hold every row of the table plus the two sentinels,
// and the feature field every flag: a table or a `Features` that outgrew
// the entry would alias two answers, so it is a build break instead.
const _: () = assert!(TABLE.len() as u64 + MEMO_FIRST_ROW <= 1 << (64 - MEMO_ROW));
const _: () = assert!(Features::ALL.bits() < 1 << MEMO_FEATURE_BITS);

/// The word and the feature set — everything that must match for a hit.
const MEMO_KEY: u64 = (1 << MEMO_ROW) - 1;

/// The row field of an entry whose word is UNDEFINED. Zero is the empty slot.
const MEMO_UNDEFINED: u64 = 1;

/// The row field of an entry that decodes to `TABLE[0]`.
const MEMO_FIRST_ROW: u64 = 2;

/// What [`decode`] has already answered.
///
/// One word per entry — the instruction, the feature set and the row, packed —
/// so a slot is read and written whole and a reader can never see half of
/// somebody else's write. That is what lets it be a plain `static` shared by
/// every core, the lifter and the disassembler with relaxed atomics and no
/// lock: two threads racing on a slot each store a complete, correct entry,
/// and whichever lands is right. Nothing guest-visible can depend on which,
/// because a miss computes the same answer the hit would have returned.
static MEMO: [AtomicU64; 1 << MEMO_BITS] = [const { AtomicU64::new(0) }; 1 << MEMO_BITS];

/// The slot a word is remembered in.
///
/// A multiplicative hash, because the bits that tell two A64 words apart are
/// spread across the whole encoding — the register numbers at the bottom, the
/// opcode at the top, an immediate in between — and any contiguous field would
/// put a loop's worth of instructions in a handful of slots.
#[inline]
const fn memo_index(word: u32) -> usize {
    (memo_hash(word) >> MEMO_WORD_BITS) as usize
}

/// The multiplicative hash both halves of an entry's address come from.
#[inline]
const fn memo_hash(word: u32) -> u32 {
    word.wrapping_mul(0x9e37_79b1)
}

/// Everything that must match for a hit: the low bits of the hashed word
/// (the slot holds the rest of it — see [`MEMO_WORD_BITS`]) and the feature
/// set.
#[inline]
const fn memo_key(word: u32, features: Features) -> u64 {
    (memo_hash(word) & ((1 << MEMO_WORD_BITS) - 1)) as u64 | (features.bits() << MEMO_FEATURES)
}

// ---------------------------------------------------------------------------
// Field extraction
// ---------------------------------------------------------------------------

/// The destination register field, bits 4:0. Also `Rt` on a load or store.
#[inline]
#[must_use]
pub const fn rd(word: u32) -> u32 {
    word & 31
}

/// The first source register field, bits 9:5. Also the base register of a
/// load or store.
#[inline]
#[must_use]
pub const fn rn(word: u32) -> u32 {
    (word >> 5) & 31
}

/// The second source register field, bits 20:16. Also `Rs` on an exclusive or
/// an atomic.
#[inline]
#[must_use]
pub const fn rm(word: u32) -> u32 {
    (word >> 16) & 31
}

/// The accumulator register field, bits 14:10. Also `Rt2` on a pair.
#[inline]
#[must_use]
pub const fn ra(word: u32) -> u32 {
    (word >> 10) & 31
}

/// The `sf` bit: set for 64-bit operands, clear for 32-bit.
#[inline]
#[must_use]
pub const fn sf(word: u32) -> bool {
    word & (1 << 31) != 0
}

/// The operand width in bits the `sf` bit selects.
#[inline]
#[must_use]
pub const fn datasize(word: u32) -> u32 {
    if sf(word) { 64 } else { 32 }
}

/// The condition field of `CSEL`, `CCMP` and relatives, bits 15:12.
#[inline]
#[must_use]
pub const fn cond_hi(word: u32) -> Cond {
    Cond(field(word, 15, 12) as u8)
}

/// The condition field of `B.cond`, bits 3:0.
#[inline]
#[must_use]
pub const fn cond_lo(word: u32) -> Cond {
    Cond((word & 0xf) as u8)
}

/// Sign-extend the low `bits` of `value`.
#[inline]
#[must_use]
pub const fn sext(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

/// The 26-bit branch displacement, in bytes.
#[inline]
#[must_use]
pub const fn imm26(word: u32) -> i64 {
    sext((word & 0x03ff_ffff) as u64, 26) * 4
}

/// The 19-bit branch or literal displacement, in bytes.
#[inline]
#[must_use]
pub const fn imm19(word: u32) -> i64 {
    sext(field(word, 23, 5) as u64, 19) * 4
}

/// The 14-bit `TBZ`/`TBNZ` displacement, in bytes.
#[inline]
#[must_use]
pub const fn imm14(word: u32) -> i64 {
    sext(field(word, 18, 5) as u64, 14) * 4
}

/// The 16-bit immediate of `MOVZ` and the exception-generating instructions.
#[inline]
#[must_use]
pub const fn imm16(word: u32) -> u32 {
    field(word, 20, 5)
}

/// The 12-bit unsigned immediate of the add/subtract and unsigned-offset
/// load/store encodings.
#[inline]
#[must_use]
pub const fn imm12(word: u32) -> u32 {
    field(word, 21, 10)
}

/// The 9-bit signed offset of the unscaled and indexed load/store encodings.
#[inline]
#[must_use]
pub const fn imm9(word: u32) -> i64 {
    sext(field(word, 20, 12) as u64, 9)
}

/// The 7-bit signed offset of a load/store pair, in units of the access size.
#[inline]
#[must_use]
pub const fn imm7(word: u32) -> i64 {
    sext(field(word, 21, 15) as u64, 7)
}

/// The `immr` field of the bitfield and logical-immediate encodings.
#[inline]
#[must_use]
pub const fn immr(word: u32) -> u32 {
    field(word, 21, 16)
}

/// The `imms` field of the bitfield and logical-immediate encodings.
#[inline]
#[must_use]
pub const fn imms(word: u32) -> u32 {
    field(word, 15, 10)
}

/// The `N` bit of the bitfield, logical-immediate and extract encodings.
#[inline]
#[must_use]
pub const fn n_bit(word: u32) -> u32 {
    (word >> 22) & 1
}

/// The two-bit shift selector of the shifted-register encodings.
#[inline]
#[must_use]
pub const fn shift_type(word: u32) -> u32 {
    field(word, 23, 22)
}

/// The shift amount of the shifted-register encodings.
#[inline]
#[must_use]
pub const fn shift_amount(word: u32) -> u32 {
    field(word, 15, 10)
}

/// The `option` field of the extended-register and register-offset encodings.
#[inline]
#[must_use]
pub const fn extend_option(word: u32) -> u32 {
    field(word, 15, 13)
}

/// The `size` field of a load or store, bits 31:30: the base-2 logarithm of
/// the access width in bytes.
#[inline]
#[must_use]
pub const fn ls_size(word: u32) -> u32 {
    word >> 30
}

/// The `opc` field of a load or store, bits 23:22.
#[inline]
#[must_use]
pub const fn ls_opc(word: u32) -> u32 {
    field(word, 23, 22)
}

/// What a load or store encoding's `size` and `opc` fields say the access
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsAccess {
    /// Store `bytes` bytes from the low end of the register.
    Store {
        /// The access width in bytes.
        bytes: u64,
    },
    /// Load `bytes` bytes, zero-extended.
    Load {
        /// The access width in bytes.
        bytes: u64,
        /// Whether the destination register is 64 bits wide.
        wide: bool,
    },
    /// Load `bytes` bytes, sign-extended.
    LoadSigned {
        /// The access width in bytes.
        bytes: u64,
        /// Whether the sign extension goes to 64 bits rather than 32.
        wide: bool,
    },
    /// A prefetch: architecturally a hint, and this core makes no access at
    /// all rather than pretending to have a cache.
    Prefetch,
}

/// Decode a load or store's access shape from its `size` and `opc` fields.
///
/// DDI 0487 states this mapping once for the whole "Loads and stores" group,
/// which is why it lives here as a rule rather than in a hundred table rows:
/// the rows name the instructions, and this decides what they do.
///
/// `None` is an unallocated pair — `size == 0b10, opc == 0b11` would be
/// "load a word sign-extended to 32 bits", which is a no-op spelling the
/// architecture does not allocate.
#[inline]
#[must_use]
pub const fn ls_access(size: u32, opc: u32) -> Option<LsAccess> {
    let bytes = 1u64 << size;
    match opc {
        0 => Some(LsAccess::Store { bytes }),
        1 => Some(LsAccess::Load {
            bytes,
            wide: size == 3,
        }),
        2 => {
            if size == 3 {
                Some(LsAccess::Prefetch)
            } else {
                Some(LsAccess::LoadSigned { bytes, wide: true })
            }
        }
        _ => {
            if size >= 2 {
                None
            } else {
                Some(LsAccess::LoadSigned { bytes, wide: false })
            }
        }
    }
}

/// How many registers a multiple-structures load or store names, as
/// `(repeats, structure size)`.
///
/// DDI 0487 C4.1.4 tabulates `opcode` against the pair, and `LD1` appears four
/// times in it because one, two, three and four registers are four encodings
/// of one instruction. Stating it here rather than in the interpreter is the
/// same rule as [`ls_access`]: the rows name the instructions, and this decides
/// what they move.
#[inline]
#[must_use]
pub const fn struct_shape(opcode: u32) -> Option<(u32, u32)> {
    match opcode {
        0b0000 => Some((1, 4)),
        0b0010 => Some((4, 1)),
        0b0100 => Some((1, 3)),
        0b0110 => Some((3, 1)),
        0b0111 => Some((1, 1)),
        0b1000 => Some((1, 2)),
        0b1010 => Some((2, 1)),
        _ => None,
    }
}

/// How many registers a single-structure load or store touches.
///
/// Two bits in two places: `R` (bit 21) and `opcode<0>` (bit 13). Together
/// they are `LD1`, `LD2`, `LD3`, `LD4` — and they are not adjacent, which is
/// why reading them is a function rather than a field.
#[inline]
#[must_use]
pub const fn struct_single_selem(word: u32) -> u32 {
    ((bit(word, 13) as u32) << 1) + (bit(word, 21) as u32) + 1
}

/// The element width and lane index a single-structure load or store names,
/// as `(esize, index)`.
///
/// The index is spelled across `Q` (bit 30), `S` (bit 12) and `size`
/// (bits 11:10), with the width in `opcode<2:1>` — so the wider the element,
/// the fewer of those bits are an index and the more of them the architecture
/// requires to be zero. `None` is one of those reserved combinations.
#[inline]
#[must_use]
pub const fn struct_single_shape(word: u32) -> Option<(u32, u32)> {
    let q = bit(word, 30) as u32;
    let s = bit(word, 12) as u32;
    let size = field(word, 11, 10);
    match field(word, 15, 14) {
        0b00 => Some((0, (q << 3) | (s << 2) | size)),
        0b01 => {
            if size & 1 != 0 {
                None
            } else {
                Some((1, (q << 2) | (s << 1) | (size >> 1)))
            }
        }
        0b10 => match size {
            0b00 => Some((2, (q << 1) | s)),
            0b01 => {
                if s != 0 {
                    None
                } else {
                    Some((3, q))
                }
            }
            _ => None,
        },
        // `opcode<2:1> == 0b11` is the replicating load, whose "index" is
        // every lane — the caller handles it, and reaching here is a bug.
        _ => None,
    }
}

/// The `ptype` field of a scalar floating-point encoding, bits 23:22.
///
/// It names the precision, and `0b10` is unallocated on every encoding that
/// carries it except the `FMOV` forms that reach the top half of a vector
/// register — which is why decoding it is [`super::fp::Prec::from_ptype`]'s
/// job and not this function's.
#[inline]
#[must_use]
pub const fn ptype(word: u32) -> u32 {
    field(word, 23, 22)
}

/// The `rmode` field of a conversion between floating point and a general
/// register, bits 20:19.
#[inline]
#[must_use]
pub const fn cvt_rmode(word: u32) -> u32 {
    field(word, 20, 19)
}

/// The `opcode` field of a conversion between floating point and a general
/// register, bits 18:16.
#[inline]
#[must_use]
pub const fn cvt_opcode(word: u32) -> u32 {
    field(word, 18, 16)
}

/// The number of fraction bits a fixed-point conversion uses.
///
/// The encoding holds `64 - fbits` in bits 15:10, so a scale of one is spelled
/// `0b111111`. Subtracting rather than reading it directly is the whole
/// content of the field.
#[inline]
#[must_use]
pub const fn fbits(word: u32) -> u32 {
    64 - field(word, 15, 10)
}

// ---------------------------------------------------------------------------
// Advanced SIMD fields
// ---------------------------------------------------------------------------

/// The `Q` bit, bit 30: set for a 128-bit vector, clear for a 64-bit one.
#[inline]
#[must_use]
pub const fn q(word: u32) -> bool {
    bit(word, 30)
}

/// The `size` field of an Advanced SIMD encoding, bits 23:22 — the base-2
/// logarithm of the element width in bytes.
///
/// The same two bits are `ptype` on a scalar floating-point encoding and
/// `opc` on a load or store, which is why each has its own accessor: they are
/// three different fields that happen to share a position.
#[inline]
#[must_use]
pub const fn simd_size(word: u32) -> u32 {
    field(word, 23, 22)
}

/// The `sz` bit of a floating-point Advanced SIMD encoding, bit 22: clear for
/// single precision, set for double.
#[inline]
#[must_use]
pub const fn simd_sz(word: u32) -> bool {
    bit(word, 22)
}

/// The `imm5` field of the copy encodings, bits 20:16, which names both the
/// element width and the lane index.
#[inline]
#[must_use]
pub const fn simd_imm5(word: u32) -> u32 {
    field(word, 20, 16)
}

/// The `imm4` field of `INS` (element) and `EXT`, bits 14:11.
#[inline]
#[must_use]
pub const fn simd_imm4(word: u32) -> u32 {
    field(word, 14, 11)
}

/// The `cmode` field of the modified-immediate encodings, bits 15:12.
#[inline]
#[must_use]
pub const fn simd_cmode(word: u32) -> u32 {
    field(word, 15, 12)
}

/// The eight-bit immediate of a modified-immediate encoding, spelled `abc` in
/// bits 18:16 and `defgh` in bits 9:5.
#[inline]
#[must_use]
pub const fn simd_imm8(word: u32) -> u32 {
    (field(word, 18, 16) << 5) | field(word, 9, 5)
}

/// The `immh`:`immb` field of the shift-by-immediate encodings, bits 22:16.
///
/// The two are always read together — `immh` gives the element width and the
/// pair gives the amount — so there is one accessor rather than two.
#[inline]
#[must_use]
pub const fn simd_immhb(word: u32) -> u32 {
    field(word, 22, 16)
}

/// The eight-bit immediate `FMOV` expands, bits 20:13.
#[inline]
#[must_use]
pub const fn fp_imm8(word: u32) -> u32 {
    field(word, 20, 13)
}

/// The base-2 logarithm of a SIMD&FP load or store's access width in bytes.
///
/// The width is spelled across two fields that are not adjacent: `size` in
/// bits 31:30 and `opc<1>` in bit 23. Together they give `B`, `H`, `S`, `D`
/// and — with `opc<1>` set and `size` zero — `Q`. Every other combination
/// with `opc<1>` set is unallocated, which is the `None`.
#[inline]
#[must_use]
pub const fn fp_ls_scale(word: u32) -> Option<u32> {
    let size = ls_size(word);
    if bit(word, 23) {
        if size == 0 { Some(4) } else { None }
    } else {
        Some(size)
    }
}

/// The base-2 logarithm, in bytes, of the width the SIMD&FP `opc` field names.
///
/// Bits 31:30, shared by the pair encodings and the literal load; unlike the
/// single-register form it is a width on its own, with no second field to
/// combine with: `00` is `S`, `01` is `D`, `10` is `Q`, and `11` is
/// unallocated.
#[inline]
#[must_use]
pub const fn fp_opc_scale(word: u32) -> Option<u32> {
    match field(word, 31, 30) {
        0b00 => Some(2),
        0b01 => Some(3),
        0b10 => Some(4),
        _ => None,
    }
}

/// Whether a load or store encoding that a row of `fmt` matches is
/// nevertheless `UNDEFINED` by its own *decode* pseudocode.
///
/// The rows are masks, and several leave a field free whose reserved values
/// the instruction's decode rejects: the register-offset forms' `option<1>`
/// (DDI 0487 C6.2 "LDR (register)": `if option<1> == '0' then UNDEFINED`),
/// a SIMD&FP single register's `size`:`opc` beyond `Q` and its pair's
/// `opc == 0b11` (C7.2 "LDR (immediate, SIMD&FP)", "LDP (SIMD&FP)"), and the
/// structure accesses' reserved shapes (C7.2 "LD1 (multiple structures)":
/// `if size:Q == '110' && selem != 1 then UNDEFINED`; "LD1 (single
/// structure)": the `size`/`S` combinations its `case scale` rejects).
///
/// Decode runs before execute, so these are `UNDEFINED` ahead of everything
/// the operation does — `CheckFPAdvSIMDEnabled64()` and `CheckSPAlignment()`
/// included. `Exec::execute` asks this before either; the handlers keep their
/// own checks, built from the same helpers, and
/// `every_unallocated_load_store_is_undefined_before_its_sp_check` holds the
/// two together.
#[must_use]
pub const fn ldst_unallocated(word: u32, fmt: Fmt) -> bool {
    match fmt {
        Fmt::LdStUImm | Fmt::LdStUnscaled | Fmt::LdStPost | Fmt::LdStPre | Fmt::LdStUnpriv => {
            ls_access(ls_size(word), ls_opc(word)).is_none()
        }
        Fmt::LdStRegOff => {
            ls_access(ls_size(word), ls_opc(word)).is_none() || extend_option(word) & 2 == 0
        }
        Fmt::LdStPairOff | Fmt::LdStPairPost | Fmt::LdStPairPre => {
            let opc = field(word, 31, 30);
            opc == 0b11 || (opc == 0b01 && !bit(word, 22))
        }
        Fmt::LdStFpUImm | Fmt::LdStFpUnscaled | Fmt::LdStFpPost | Fmt::LdStFpPre => {
            fp_ls_scale(word).is_none()
        }
        Fmt::LdStFpRegOff => fp_ls_scale(word).is_none() || extend_option(word) & 2 == 0,
        Fmt::LdStFpPairOff | Fmt::LdStFpPairPost | Fmt::LdStFpPairPre => {
            fp_opc_scale(word).is_none()
        }
        Fmt::LdStStruct | Fmt::LdStStructPost => match struct_shape(field(word, 15, 12)) {
            None => true,
            Some((_, selem)) => field(word, 11, 10) == 3 && !q(word) && selem != 1,
        },
        // The replicating loads' rows fix `L` and `S`, so only the
        // lane-indexed forms have a reserved shape.
        Fmt::LdStStructSingle | Fmt::LdStStructSinglePost => {
            field(word, 15, 14) != 0b11 && struct_single_shape(word).is_none()
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Shared pseudocode
// ---------------------------------------------------------------------------

/// `Ones(n)` as a 64-bit value, correct at `n == 64`.
#[inline]
#[must_use]
pub const fn ones(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

/// Rotate `value` right by `amount` within `esize` bits.
#[inline]
const fn ror_within(value: u64, amount: u32, esize: u32) -> u64 {
    let amount = amount % esize;
    if amount == 0 {
        value & ones(esize)
    } else {
        ((value >> amount) | (value << (esize - amount))) & ones(esize)
    }
}

/// Replicate an `esize`-bit element up to `width` bits.
#[inline]
const fn replicate(elem: u64, esize: u32, width: u32) -> u64 {
    let mut out = 0u64;
    let mut pos = 0u32;
    while pos < width {
        out |= elem << pos;
        pos += esize;
    }
    out & ones(width)
}

/// The architecture's `DecodeBitMasks`, returning `(wmask, tmask)`.
///
/// DDI 0487 shared pseudocode: this one function generates the
/// logical-immediate constants *and* the bitfield masks of
/// `SBFM`/`BFM`/`UBFM`, which is why it is one function here too.
///
/// `None` is the `UNDEFINED` the pseudocode raises — `len < 1`, an element
/// wider than the operand (an `N` bit set on a 32-bit operation), or the
/// all-ones `imms` that a logical immediate may not use.
///
/// `immediate` is the pseudocode's argument of the same name: `true` for a
/// logical immediate and `false` for a bitfield move, and it selects that last
/// check.
#[must_use]
pub const fn decode_bit_masks(
    n: u32,
    imms: u32,
    immr: u32,
    immediate: bool,
    width: u32,
) -> Option<(u64, u64)> {
    // HighestSetBit(N:NOT(imms)) over seven bits.
    let combined = ((n & 1) << 6) | ((!imms) & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    if esize > width {
        return None;
    }
    let levels = (1u32 << len) - 1;
    if immediate && (imms & levels) == levels {
        return None;
    }
    let s = imms & levels;
    let r = immr & levels;
    let diff = s.wrapping_sub(r) & levels;
    let welem = ones(s + 1);
    let telem = ones(diff + 1);
    let wmask = replicate(ror_within(welem, r, esize), esize, width);
    let tmask = replicate(telem, esize, width);
    Some((wmask, tmask))
}

/// Add with carry, returning the result and the flags it sets.
///
/// DDI 0487 `AddWithCarry`. `C` is the carry *out* of the unsigned addition
/// and `V` the signed overflow, and getting either backwards is the classic
/// flag bug — so the carry is recovered from an overflow check rather than
/// inferred from the result's bits.
///
/// `SUB` is this with the second operand inverted and a carry in of one, which
/// is why there is no separate subtract: `SUBS x0, x1, x2` sets `C` when there
/// was **no** borrow, and deriving that from a bespoke subtract is where the
/// bug usually lives.
#[must_use]
pub const fn add_with_carry(x: u64, y: u64, carry_in: bool, width: u32) -> (u64, Nzcv) {
    let mask = ones(width);
    let x = x & mask;
    let y = y & mask;
    let cin = carry_in as u64;
    // Wrapping is the definition, not an accident: guest arithmetic wraps
    // (CLAUDE.md, "Arithmetic").
    let sum = x.wrapping_add(y).wrapping_add(cin) & mask;
    let carry = if width == 64 {
        let (partial, c1) = x.overflowing_add(y);
        let (_, c2) = partial.overflowing_add(cin);
        c1 || c2
    } else {
        // Safe without a wider type: both operands are below 2^32 here.
        (x + y + cin) >> width != 0
    };
    let sign = 1u64 << (width - 1);
    let overflow = ((x ^ sum) & (y ^ sum) & sign) != 0;
    let flags = Nzcv::new(sum & sign != 0, sum == 0, carry, overflow);
    (sum, flags)
}

/// The named shift kinds of the shifted-register operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftKind {
    /// Logical shift left.
    Lsl,
    /// Logical shift right.
    Lsr,
    /// Arithmetic shift right.
    Asr,
    /// Rotate right. Not available on the add/subtract encodings.
    Ror,
}

impl ShiftKind {
    /// Decode the two-bit selector.
    #[must_use]
    pub const fn from_bits(bits: u32) -> ShiftKind {
        match bits & 3 {
            0 => ShiftKind::Lsl,
            1 => ShiftKind::Lsr,
            2 => ShiftKind::Asr,
            _ => ShiftKind::Ror,
        }
    }

    /// The assembler spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ShiftKind::Lsl => "lsl",
            ShiftKind::Lsr => "lsr",
            ShiftKind::Asr => "asr",
            ShiftKind::Ror => "ror",
        }
    }

    /// Apply the shift to a `width`-bit value.
    #[must_use]
    pub const fn apply(self, value: u64, amount: u32, width: u32) -> u64 {
        let mask = ones(width);
        let value = value & mask;
        let amount = amount % width;
        match self {
            ShiftKind::Lsl => (value << amount) & mask,
            ShiftKind::Lsr => value >> amount,
            ShiftKind::Asr => {
                let signed = sext(value, width);
                ((signed >> amount) as u64) & mask
            }
            ShiftKind::Ror => ror_within(value, amount, width),
        }
    }
}

/// The assembler spelling of an `option` field (DDI 0487 C1.2.3).
#[must_use]
pub const fn extend_name(option: u32) -> &'static str {
    match option & 7 {
        0 => "uxtb",
        1 => "uxth",
        2 => "uxtw",
        3 => "uxtx",
        4 => "sxtb",
        5 => "sxth",
        6 => "sxtw",
        _ => "sxtx",
    }
}

/// Extend `value` according to an `option` field, then shift it left by
/// `amount`.
///
/// The low two bits of `option` give the source width — byte, halfword, word,
/// doubleword — and bit 2 says whether the extension is signed.
#[must_use]
pub const fn extend_reg(value: u64, option: u32, amount: u32) -> u64 {
    let bits = match option & 3 {
        0 => 8,
        1 => 16,
        2 => 32,
        _ => 64,
    };
    let narrowed = value & ones(bits);
    let extended = if option & 4 != 0 {
        sext(narrowed, bits) as u64
    } else {
        narrowed
    };
    extended.wrapping_shl(amount)
}

/// The named shareability domains of a barrier's `CRm` field.
#[must_use]
pub const fn barrier_domain(crm: u32) -> &'static str {
    match crm & 0xf {
        0b0001 => "oshld",
        0b0010 => "oshst",
        0b0011 => "osh",
        0b0101 => "nshld",
        0b0110 => "nshst",
        0b0111 => "nsh",
        0b1001 => "ishld",
        0b1010 => "ishst",
        0b1011 => "ish",
        0b1101 => "ld",
        0b1110 => "st",
        _ => "sy",
    }
}

#[cfg(test)]
mod tests;
