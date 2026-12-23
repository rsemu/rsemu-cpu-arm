//! Every optional feature `Config::max()` advertises, against the encodings
//! the architecture documents for it (rsemu/rsemu#329).
//!
//! An ID register field is a promise about a *set* of encodings, and a
//! decoder that holds most of the set breaks it: `ID_AA64ISAR0_EL1.Atomic`
//! read `0b0010` while `CASP` was `UNDEFINED`. So the list is written down
//! once here, one line an encoding class, from DDI 0487 C4.1 (the A64
//! encoding index) and the C6/C7 instruction pages, and for each class:
//!
//! * every sampled fill of its free fields decodes on `max`, to the mnemonic
//!   the page gives, and executes without an Unknown-reason exception;
//! * with that one feature removed from `max`, none of them executes.
//!
//! The lists are per feature, not per row of the table: a class the table
//! has no row for fails here, which is the point. `FEAT_FP16` is the one
//! taken from elsewhere -- `ext::fp16::LLVM_HALF` holds a word for each of
//! its forms -- and the base instruction set, `FEAT_FP` and `FEAT_AdvSIMD`
//! are `conformance`'s and the decode differential's (`a64`'s module
//! documentation), with one exception: [`BASE_SIMD`] holds the base Advanced
//! SIMD classes that decode comparison found missing (rsemu/rsemu#329), so
//! that `ID_AA64PFR0_EL1.AdvSIMD` is held to them on every part that reports
//! it.

use super::*;
use crate::a64::isa::decode;

/// One feature flag of [`Features`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flag {
    Lse,
    Crc32,
    Aes,
    Pmull,
    Sha1,
    Sha256,
    Sha512,
    Sha3,
    Rdm,
    DotProd,
    Lrcpc,
    Lrcpc2,
    FlagM,
    FlagM2,
    Sb,
    Dpb,
    Jscvt,
    FrintTs,
    Fcma,
    I8mm,
    Fhm,
    Bf16,
    PAuth,
    Fp16,
}

impl Flag {
    const ALL: [Flag; 24] = [
        Flag::Lse,
        Flag::Crc32,
        Flag::Aes,
        Flag::Pmull,
        Flag::Sha1,
        Flag::Sha256,
        Flag::Sha512,
        Flag::Sha3,
        Flag::Rdm,
        Flag::DotProd,
        Flag::Lrcpc,
        Flag::Lrcpc2,
        Flag::FlagM,
        Flag::FlagM2,
        Flag::Sb,
        Flag::Dpb,
        Flag::Jscvt,
        Flag::FrintTs,
        Flag::Fcma,
        Flag::I8mm,
        Flag::Fhm,
        Flag::Bf16,
        Flag::PAuth,
        Flag::Fp16,
    ];

    /// `features` without this flag.
    fn clear(self, mut f: Features) -> Features {
        match self {
            Flag::Lse => f.lse = false,
            Flag::Crc32 => f.crc32 = false,
            Flag::Aes => f.aes = false,
            Flag::Pmull => f.pmull = false,
            Flag::Sha1 => f.sha1 = false,
            Flag::Sha256 => f.sha256 = false,
            Flag::Sha512 => f.sha512 = false,
            Flag::Sha3 => f.sha3 = false,
            Flag::Rdm => f.rdm = false,
            Flag::DotProd => f.dotprod = false,
            Flag::Lrcpc => f.lrcpc = false,
            Flag::Lrcpc2 => f.lrcpc2 = false,
            Flag::FlagM => f.flagm = false,
            Flag::FlagM2 => f.flagm2 = false,
            Flag::Sb => f.sb = false,
            Flag::Dpb => f.dpb = false,
            Flag::Jscvt => f.jscvt = false,
            Flag::FrintTs => f.frintts = false,
            Flag::Fcma => f.fcma = false,
            Flag::I8mm => f.i8mm = false,
            Flag::Fhm => f.fhm = false,
            Flag::Bf16 => f.bf16 = false,
            Flag::PAuth => f.pauth = false,
            Flag::Fp16 => f.fp16 = false,
        }
        f
    }
}

/// One encoding class: the feature, the mnemonic its page gives (without a
/// suffix the encoding spells), the fixed bits, and the fields that are free.
type Class = (Flag, &'static str, u32, u32);

const RD: u32 = 0x1f;
const RN: u32 = 0x1f << 5;
const RA: u32 = 0x1f << 10;
const RM: u32 = 0x1f << 16;
const R2: u32 = RN | RD;
const R3: u32 = RM | RN | RD;
const Q: u32 = 1 << 30;
/// The `size` field of a load or store.
const SIZE: u32 = 3 << 30;
/// The index and register fields of a by-element form: `L`, `M`, `Rm`, `H`.
const ELEM: u32 = (0x3f << 16) | (1 << 11);
const IMM9: u32 = 0x1ff << 12;

/// The classes, in the order of `ID_AA64ISAR0_EL1`, `ID_AA64ISAR1_EL1` and
/// `ID_AA64PFR0_EL1`'s fields.
#[rustfmt::skip]
const CLASSES: &[Class] = &[
    // FEAT_LSE (C6.2: CAS*, CASP*, LD<op>*, ST<op>*, SWP*). `ST<op>` is
    // `LD<op>` with `Rt == 31`, inside the sweep of `Rt`.
    (Flag::Lse, "cas",    0x08a0_7c00, SIZE | (1 << 22) | (1 << 15) | R3),
    (Flag::Lse, "casp",   0x0820_7c00, Q | (1 << 22) | (1 << 15) | (0x1e << 16) | RN | 0x1e),
    (Flag::Lse, "ldadd",  0x3820_0000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldclr",  0x3820_1000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldeor",  0x3820_2000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldset",  0x3820_3000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldsmax", 0x3820_4000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldsmin", 0x3820_5000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldumax", 0x3820_6000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "ldumin", 0x3820_7000, SIZE | (3 << 22) | R3),
    (Flag::Lse, "swp",    0x3820_8000, SIZE | (3 << 22) | R3),
    // FEAT_CRC32: `sf` goes with `sz == 0b11` and with nothing else.
    (Flag::Crc32, "crc32b",  0x1ac0_4000, R3),
    (Flag::Crc32, "crc32h",  0x1ac0_4400, R3),
    (Flag::Crc32, "crc32w",  0x1ac0_4800, R3),
    (Flag::Crc32, "crc32x",  0x9ac0_4c00, R3),
    (Flag::Crc32, "crc32cb", 0x1ac0_5000, R3),
    (Flag::Crc32, "crc32ch", 0x1ac0_5400, R3),
    (Flag::Crc32, "crc32cw", 0x1ac0_5800, R3),
    (Flag::Crc32, "crc32cx", 0x9ac0_5c00, R3),
    // FEAT_AES and FEAT_PMULL (the 64-bit multiply; the 8-bit one is base).
    (Flag::Aes, "aese",   0x4e28_4800, R2),
    (Flag::Aes, "aesd",   0x4e28_5800, R2),
    (Flag::Aes, "aesmc",  0x4e28_6800, R2),
    (Flag::Aes, "aesimc", 0x4e28_7800, R2),
    (Flag::Pmull, "pmull", 0x0ee0_e000, Q | R3),
    // FEAT_SHA1, FEAT_SHA256, FEAT_SHA512, FEAT_SHA3.
    (Flag::Sha1, "sha1c",   0x5e00_0000, R3),
    (Flag::Sha1, "sha1p",   0x5e00_1000, R3),
    (Flag::Sha1, "sha1m",   0x5e00_2000, R3),
    (Flag::Sha1, "sha1su0", 0x5e00_3000, R3),
    (Flag::Sha1, "sha1h",   0x5e28_0800, R2),
    (Flag::Sha1, "sha1su1", 0x5e28_1800, R2),
    (Flag::Sha256, "sha256h",   0x5e00_4000, R3),
    (Flag::Sha256, "sha256h2",  0x5e00_5000, R3),
    (Flag::Sha256, "sha256su1", 0x5e00_6000, R3),
    (Flag::Sha256, "sha256su0", 0x5e28_2800, R2),
    (Flag::Sha512, "sha512h",   0xce60_8000, R3),
    (Flag::Sha512, "sha512h2",  0xce60_8400, R3),
    (Flag::Sha512, "sha512su1", 0xce60_8800, R3),
    (Flag::Sha512, "sha512su0", 0xcec0_8000, R2),
    (Flag::Sha3, "eor3", 0xce00_0000, R3 | RA),
    (Flag::Sha3, "bcax", 0xce20_0000, R3 | RA),
    (Flag::Sha3, "rax1", 0xce60_8c00, R3),
    (Flag::Sha3, "xar",  0xce80_0000, R3 | (0x3f << 10)),
    // FEAT_RDM: vector, scalar, and both by element, halfwords and words.
    (Flag::Rdm, "sqrdmlah", 0x2e40_8400, Q | R3),
    (Flag::Rdm, "sqrdmlah", 0x2e80_8400, Q | R3),
    (Flag::Rdm, "sqrdmlsh", 0x2e40_8c00, Q | R3),
    (Flag::Rdm, "sqrdmlsh", 0x2e80_8c00, Q | R3),
    (Flag::Rdm, "sqrdmlah", 0x7e40_8400, R3),
    (Flag::Rdm, "sqrdmlah", 0x7e80_8400, R3),
    (Flag::Rdm, "sqrdmlsh", 0x7e40_8c00, R3),
    (Flag::Rdm, "sqrdmlsh", 0x7e80_8c00, R3),
    (Flag::Rdm, "sqrdmlah", 0x2f40_d000, Q | ELEM | R2),
    (Flag::Rdm, "sqrdmlah", 0x2f80_d000, Q | ELEM | R2),
    (Flag::Rdm, "sqrdmlsh", 0x2f40_f000, Q | ELEM | R2),
    (Flag::Rdm, "sqrdmlsh", 0x2f80_f000, Q | ELEM | R2),
    (Flag::Rdm, "sqrdmlah", 0x7f40_d000, ELEM | R2),
    (Flag::Rdm, "sqrdmlah", 0x7f80_d000, ELEM | R2),
    (Flag::Rdm, "sqrdmlsh", 0x7f40_f000, ELEM | R2),
    (Flag::Rdm, "sqrdmlsh", 0x7f80_f000, ELEM | R2),
    // FEAT_DotProd.
    (Flag::DotProd, "sdot", 0x0e80_9400, Q | R3),
    (Flag::DotProd, "udot", 0x2e80_9400, Q | R3),
    (Flag::DotProd, "sdot", 0x0f80_e000, Q | ELEM | R2),
    (Flag::DotProd, "udot", 0x2f80_e000, Q | ELEM | R2),
    // FEAT_FHM, which needs FEAT_FP16 beside it.
    (Flag::Fhm, "fmlal",  0x0e20_ec00, Q | R3),
    (Flag::Fhm, "fmlsl",  0x0ea0_ec00, Q | R3),
    (Flag::Fhm, "fmlal2", 0x2e20_cc00, Q | R3),
    (Flag::Fhm, "fmlsl2", 0x2ea0_cc00, Q | R3),
    (Flag::Fhm, "fmlal",  0x0f80_0000, Q | ELEM | R2),
    (Flag::Fhm, "fmlsl",  0x0f80_4000, Q | ELEM | R2),
    (Flag::Fhm, "fmlal2", 0x2f80_8000, Q | ELEM | R2),
    (Flag::Fhm, "fmlsl2", 0x2f80_c000, Q | ELEM | R2),
    // FEAT_FlagM and FEAT_FlagM2.
    (Flag::FlagM, "cfinv",  0xd500_401f, 0),
    (Flag::FlagM, "rmif",   0xba00_0400, (0x3f << 15) | RN | 0xf),
    (Flag::FlagM, "setf8",  0x3a00_080d, RN),
    (Flag::FlagM, "setf16", 0x3a00_480d, RN),
    (Flag::FlagM2, "axflag", 0xd500_405f, 0),
    (Flag::FlagM2, "xaflag", 0xd500_403f, 0),
    // FEAT_DPB: `DC CVAP, Xt` is `SYS #3, C7, C12, #1, Xt`.
    (Flag::Dpb, "dc", 0xd50b_7c20, RD),
    // FEAT_JSCVT, FEAT_FCMA, FEAT_LRCPC, FEAT_LRCPC2, FEAT_FRINTTS, FEAT_SB.
    (Flag::Jscvt, "fjcvtzs", 0x1e7e_0000, R2),
    // `FCMLA`/`FCADD` on words (either `Q`) and doublewords (`Q` set).
    (Flag::Fcma, "fcmla", 0x2e80_c400, Q | R3 | (3 << 11)),
    (Flag::Fcma, "fcmla", 0x6ec0_c400, R3 | (3 << 11)),
    (Flag::Fcma, "fcadd", 0x2e80_e400, Q | R3 | (1 << 12)),
    (Flag::Fcma, "fcadd", 0x6ec0_e400, R3 | (1 << 12)),
    // By element on words: `Q` set and `L` clear, the index is `H`.
    (Flag::Fcma, "fcmla", 0x6f80_1000, (0x1f << 16) | (3 << 13) | (1 << 11) | R2),
    (Flag::Lrcpc, "ldaprb", 0x38bf_c000, R2),
    (Flag::Lrcpc, "ldaprh", 0x78bf_c000, R2),
    (Flag::Lrcpc, "ldapr",  0xb8bf_c000, Q | R2),
    (Flag::Lrcpc2, "stlurb",   0x1900_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapurb",  0x1940_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapursb", 0x1980_0000, (1 << 22) | IMM9 | R2),
    (Flag::Lrcpc2, "stlurh",   0x5900_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapurh",  0x5940_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapursh", 0x5980_0000, (1 << 22) | IMM9 | R2),
    (Flag::Lrcpc2, "stlur",    0x9900_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapur",   0x9940_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapursw", 0x9980_0000, IMM9 | R2),
    (Flag::Lrcpc2, "stlur",    0xd900_0000, IMM9 | R2),
    (Flag::Lrcpc2, "ldapur",   0xd940_0000, IMM9 | R2),
    (Flag::FrintTs, "frint32z", 0x1e28_4000, (1 << 22) | R2),
    (Flag::FrintTs, "frint32x", 0x1e28_c000, (1 << 22) | R2),
    (Flag::FrintTs, "frint64z", 0x1e29_4000, (1 << 22) | R2),
    (Flag::FrintTs, "frint64x", 0x1e29_c000, (1 << 22) | R2),
    // The vector forms: 2S and 4S, and 2D; 1D is reserved.
    (Flag::FrintTs, "frint32z", 0x0e21_e800, Q | R2),
    (Flag::FrintTs, "frint32z", 0x4e61_e800, R2),
    (Flag::FrintTs, "frint32x", 0x2e21_e800, Q | R2),
    (Flag::FrintTs, "frint32x", 0x6e61_e800, R2),
    (Flag::FrintTs, "frint64z", 0x0e21_f800, Q | R2),
    (Flag::FrintTs, "frint64z", 0x4e61_f800, R2),
    (Flag::FrintTs, "frint64x", 0x2e21_f800, Q | R2),
    (Flag::FrintTs, "frint64x", 0x6e61_f800, R2),
    (Flag::Sb, "sb", 0xd503_30ff, 0),
    // FEAT_I8MM and FEAT_BF16.
    (Flag::I8mm, "smmla",  0x4e80_a400, R3),
    (Flag::I8mm, "ummla",  0x6e80_a400, R3),
    (Flag::I8mm, "usmmla", 0x4e80_ac00, R3),
    (Flag::I8mm, "usdot",  0x0e80_9c00, Q | R3),
    (Flag::I8mm, "usdot",  0x0f80_f000, Q | ELEM | R2),
    (Flag::I8mm, "sudot",  0x0f00_f000, Q | ELEM | R2),
    (Flag::Bf16, "bfdot",   0x2e40_fc00, Q | R3),
    (Flag::Bf16, "bfdot",   0x0f40_f000, Q | ELEM | R2),
    (Flag::Bf16, "bfmmla",  0x6e40_ec00, R3),
    (Flag::Bf16, "bfmlal",  0x2ec0_fc00, Q | R3),
    (Flag::Bf16, "bfmlal",  0x0fc0_f000, Q | ELEM | R2),
    (Flag::Bf16, "bfcvt",   0x1e63_4000, R2),
    (Flag::Bf16, "bfcvtn",  0x0ea1_6800, Q | R2),
    // FEAT_PAuth, less the HINT-space forms below.
    (Flag::PAuth, "pacia", 0xdac1_0000, R2),
    (Flag::PAuth, "pacib", 0xdac1_0400, R2),
    (Flag::PAuth, "pacda", 0xdac1_0800, R2),
    (Flag::PAuth, "pacdb", 0xdac1_0c00, R2),
    (Flag::PAuth, "autia", 0xdac1_1000, R2),
    (Flag::PAuth, "autib", 0xdac1_1400, R2),
    (Flag::PAuth, "autda", 0xdac1_1800, R2),
    (Flag::PAuth, "autdb", 0xdac1_1c00, R2),
    (Flag::PAuth, "paciza", 0xdac1_23e0, RD),
    (Flag::PAuth, "pacizb", 0xdac1_27e0, RD),
    (Flag::PAuth, "pacdza", 0xdac1_2be0, RD),
    (Flag::PAuth, "pacdzb", 0xdac1_2fe0, RD),
    (Flag::PAuth, "autiza", 0xdac1_33e0, RD),
    (Flag::PAuth, "autizb", 0xdac1_37e0, RD),
    (Flag::PAuth, "autdza", 0xdac1_3be0, RD),
    (Flag::PAuth, "autdzb", 0xdac1_3fe0, RD),
    (Flag::PAuth, "xpaci",  0xdac1_43e0, RD),
    (Flag::PAuth, "xpacd",  0xdac1_47e0, RD),
    (Flag::PAuth, "pacga",  0x9ac0_3000, R3),
    (Flag::PAuth, "braa",   0xd71f_0800, R2),
    (Flag::PAuth, "brab",   0xd71f_0c00, R2),
    (Flag::PAuth, "blraa",  0xd73f_0800, R2),
    (Flag::PAuth, "blrab",  0xd73f_0c00, R2),
    (Flag::PAuth, "braaz",  0xd61f_081f, RN),
    (Flag::PAuth, "brabz",  0xd61f_0c1f, RN),
    (Flag::PAuth, "blraaz", 0xd63f_081f, RN),
    (Flag::PAuth, "blrabz", 0xd63f_0c1f, RN),
    (Flag::PAuth, "retaa",  0xd65f_0bff, 0),
    (Flag::PAuth, "retab",  0xd65f_0fff, 0),
    (Flag::PAuth, "eretaa", 0xd69f_0bff, 0),
    (Flag::PAuth, "eretab", 0xd69f_0fff, 0),
    (Flag::PAuth, "ldraa",  0xf820_0400, (1 << 22) | IMM9 | (1 << 11) | R2),
    (Flag::PAuth, "ldrab",  0xf8a0_0400, (1 << 22) | IMM9 | (1 << 11) | R2),
];

/// The `sz` field of a floating-point Advanced SIMD form.
const SZ: u32 = 1 << 22;

/// Base Advanced SIMD classes, which `ID_AA64PFR0_EL1.AdvSIMD` promises
/// whole: the reciprocal family, `FCVTXN`, scalar `CMTST` and the scalar
/// pairwise forms (DDI 0487 C4.1 "Advanced SIMD two-register
/// miscellaneous", "three same", "scalar pairwise" and their scalar
/// counterparts). A vector form is listed once for `2S`/`4S` and once for
/// `2D`, because `sz` set with `Q` clear is the reserved `1D`.
const BASE_SIMD: &[(&str, u32, u32)] = &[
    ("frecpe", 0x0ea1_d800, Q | R2),
    ("frecpe", 0x4ee1_d800, R2),
    ("frsqrte", 0x2ea1_d800, Q | R2),
    ("frsqrte", 0x6ee1_d800, R2),
    ("urecpe", 0x0ea1_c800, Q | R2),
    ("ursqrte", 0x2ea1_c800, Q | R2),
    ("frecps", 0x0e20_fc00, Q | R3),
    ("frecps", 0x4e60_fc00, R3),
    ("frsqrts", 0x0ea0_fc00, Q | R3),
    ("frsqrts", 0x4ee0_fc00, R3),
    ("fcvtxn", 0x2e61_6800, Q | R2),
    ("frecpe", 0x5ea1_d800, SZ | R2),
    ("frsqrte", 0x7ea1_d800, SZ | R2),
    ("frecpx", 0x5ea1_f800, SZ | R2),
    ("frecps", 0x5e20_fc00, SZ | R3),
    ("frsqrts", 0x5ea0_fc00, SZ | R3),
    ("fcvtxn", 0x7e61_6800, R2),
    ("cmtst", 0x5ee0_8c00, R3),
    ("fmaxnmp", 0x7e30_c800, SZ | R2),
    ("fminnmp", 0x7eb0_c800, SZ | R2),
    ("fmaxp", 0x7e30_f800, SZ | R2),
    ("fminp", 0x7eb0_f800, SZ | R2),
    ("faddp", 0x7e30_d800, SZ | R2),
];

/// `FEAT_PAuth`'s forms in the `HINT` space: a part without the feature
/// executes them as `NOP`s, so they are held to the first claim only.
const PAUTH_HINTS: &[(&str, u32)] = &[
    ("xpaclri", 0xd503_20ff),
    ("pacia1716", 0xd503_211f),
    ("pacib1716", 0xd503_215f),
    ("autia1716", 0xd503_219f),
    ("autib1716", 0xd503_21df),
    ("paciaz", 0xd503_231f),
    ("paciasp", 0xd503_233f),
    ("pacibz", 0xd503_235f),
    ("pacibsp", 0xd503_237f),
    ("autiaz", 0xd503_239f),
    ("autiasp", 0xd503_23bf),
    ("autibz", 0xd503_23df),
    ("autibsp", 0xd503_23ff),
];

/// Where the registers of an executed sample point, and where it vectors.
const DATA: u64 = 0x8000;
const VBAR: u64 = 0x4000;

/// Whether `word`, executed at EL1 on `features`, is `UNDEFINED`: it takes
/// a synchronous exception with an Unknown-reason syndrome.
fn undefined(features: Features, word: u32) -> bool {
    let mut cfg = Config::max();
    cfg.features = features;
    let h = Harness::new(cfg, &[word]);
    let mut regs = h.cpu.sysregs();
    regs.cpacr = 3 << 20;
    regs.vbar_el1 = VBAR;
    // A syndrome the instruction cannot leave behind by retiring.
    regs.esr_el1 = u64::MAX;
    h.cpu.set_sysregs(regs);
    // Every base register a sample names is a valid, aligned address.
    for n in 0..31 {
        h.cpu.set_x(n, DATA);
    }
    h.cpu.set_sp(DATA);
    h.steps(1);
    h.cpu.pc() == VBAR + 0x200 && h.cpu.sysregs().esr_el1 >> 26 == ec::UNKNOWN
}

/// The fills of `free` a class is sampled at: none, all, and a fixed
/// pseudo-random sequence in between.
fn fills(value: u32, free: u32, n: usize) -> Vec<u32> {
    let mut out = alloc::vec![value, value | free];
    let mut seed = u64::from(value) ^ 0x9e37_79b9_7f4a_7c15;
    while out.len() < n && free != 0 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(value | ((seed >> 32) as u32 & free));
    }
    out.dedup();
    out
}

#[test]
fn every_class_of_an_advertised_feature_decodes_and_executes() {
    let max = Config::max().features;
    for &(flag, mnemonic, value, free) in CLASSES {
        assert_eq!(value & free, 0, "{mnemonic}: a free bit is also fixed");
        for word in fills(value, free, 64) {
            let insn = decode(word, max)
                .unwrap_or_else(|| panic!("{mnemonic} {word:08x} ({flag:?}) does not decode"));
            let got = insn.op.mnemonic();
            // Up to a suffix: the table's mnemonic may stop short of one
            // the encoding spells (`pmull` for `PMULL2`), and a class here
            // may span two rows (`bfmlal` for `BFMLALB` and `BFMLALT`).
            assert!(
                mnemonic.starts_with(got) || got.starts_with(mnemonic),
                "{word:08x} is {mnemonic} and decoded as {got}"
            );
        }
        for word in fills(value, free, 10) {
            assert!(
                !undefined(max, word),
                "{mnemonic} {word:08x} ({flag:?}) decodes and is UNDEFINED"
            );
        }
    }
    for &(mnemonic, word) in PAUTH_HINTS {
        let insn = decode(word, max).expect("a hint");
        assert_eq!(insn.op.mnemonic(), mnemonic, "{word:08x}");
        assert!(!undefined(max, word), "{mnemonic}");
    }
    for (word, text) in ext::fp16::LLVM_HALF {
        assert!(decode(*word, max).is_some(), "{text}");
        assert!(!undefined(max, *word), "{text} is UNDEFINED");
    }
}

#[test]
fn a_feature_taken_away_takes_every_class_with_it() {
    let max = Config::max().features;
    for &(flag, mnemonic, value, free) in CLASSES {
        let without = flag.clear(max);
        assert_ne!(without, max, "{flag:?} is not a flag of `max`");
        // `DC CVAP` without `FEAT_DPB` is the `SYS` cache operation every
        // `SYS` in that space is here: it retires as a no-op rather than
        // being `UNDEFINED` (`ext::sb_dpb` pins it). Over-acceptance on a
        // part that does not advertise the feature, so not this file's.
        if flag == Flag::Dpb {
            assert!(!undefined(without, value));
            continue;
        }
        for word in fills(value, free, 6) {
            assert!(
                undefined(without, word),
                "{mnemonic} {word:08x} executes without {flag:?}"
            );
        }
    }
    // The hints stay hints.
    for &(mnemonic, word) in PAUTH_HINTS {
        assert!(!undefined(Flag::PAuth.clear(max), word), "{mnemonic}");
    }
}

/// The lists above are the whole of what `max` advertises: every flag has a
/// class, and the three ID registers hold exactly the fields those flags
/// set. A field added to `max` without a list here fails this.
#[test]
fn the_classes_cover_every_flag_and_every_id_field_of_max() {
    let max = Config::max();
    let mut left = max.features;
    for flag in Flag::ALL {
        assert!(
            flag == Flag::Fp16 || CLASSES.iter().any(|c| c.0 == flag),
            "{flag:?} has no class"
        );
        left = flag.clear(left);
    }
    // What no list covers is the base floating point and Advanced SIMD.
    let mut base = Features::NONE;
    base.fp = true;
    base.advsimd = true;
    assert_eq!(left, base);
    // AES 2, SHA1 1, SHA2 2, CRC32 1, Atomic 2, RDM 1, SHA3 1, DP 1, FHM 1,
    // TS 2.
    assert_eq!(max.id_aa64isar0(), 0x0021_1001_1021_2120);
    // DPB 1, APA 5, JSCVT 1, FCMA 1, LRCPC 2, GPA 1, FRINTTS 1, SB 1,
    // BF16 1, I8MM 1.
    assert_eq!(max.id_aa64isar1(), 0x0010_1011_0121_1051);
    // EL0 and EL1 in AArch64, FP and AdvSIMD with half precision.
    assert_eq!(max.id_aa64pfr0(), 0x0000_0000_0011_0011);
}

#[test]
fn every_base_simd_class_holds_on_every_part_with_advanced_simd() {
    for cfg in [Config::cortex_a53(), Config::neoverse_n1(), Config::max()] {
        let features = cfg.features;
        assert!(features.advsimd);
        assert_ne!((cfg.id_aa64pfr0() >> 20) & 0xf, 0xf, "AdvSIMD is reported");
        let mut without = features;
        without.advsimd = false;
        for &(mnemonic, value, free) in BASE_SIMD {
            assert_eq!(value & free, 0, "{mnemonic}: a free bit is also fixed");
            for word in fills(value, free, 48) {
                let insn = decode(word, features)
                    .unwrap_or_else(|| panic!("{mnemonic} {word:08x} does not decode"));
                assert_eq!(insn.op.mnemonic(), mnemonic, "{word:08x}");
            }
            for word in fills(value, free, 8) {
                assert!(
                    !undefined(features, word),
                    "{mnemonic} {word:08x} decodes and is UNDEFINED"
                );
                assert!(
                    undefined(without, word),
                    "{mnemonic} {word:08x} executes without Advanced SIMD"
                );
            }
        }
    }
}
