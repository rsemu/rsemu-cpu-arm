//! Pointer authentication: `FEAT_PAuth`, with `FEAT_PAuth2`, `FEAT_FPAC` and
//! `FEAT_FPACCOMBINE`, using the architected QARMA5 algorithm.
//!
//! # What is implemented, and why those four features travel together
//!
//! `ID_AA64ISAR1_EL1.APA` reads `0b0101` on a part with [`Feat::PAuth`]: in
//! DDI 0487's own words, "Address Authentication using the QARMA5 algorithm
//! is implemented, FEAT_EPAC is not implemented, FEAT_PAuth2, FEAT_FPAC, and
//! FEAT_FPACCOMBINE are implemented". `GPA` reads `0b0001`, "Generic
//! Authentication using the QARMA5 algorithm is implemented. This includes the
//! PACGA instruction." `API` and `GPI` read zero: there is no IMPLEMENTATION
//! DEFINED algorithm, and the manual requires them to be zero when `APA` and
//! `GPA` are not.
//!
//! The four ride together because of what a failed authentication does. In
//! the original `FEAT_PAuth` an `AUT*` that fails does not fault: it returns
//! a pointer whose extension bits are corrupted, and the fault is a
//! translation fault *later*, when something dereferences it. `FEAT_FPAC`
//! raises the PAC Fail exception (`ESR_ELx.EC == 0x1C`) at the `AUT*`
//! itself — and the manual's `Authenticate` only has an `FEAT_FPAC` check in
//! its `FEAT_PAuth2` branches, so `FPAC` implies `PAuth2`. `FEAT_FPACCOMBINE`
//! extends the fault to the combined instructions (`BRAA`, `RETAA`, `LDRAA`,
//! ...), which without it would branch to, or load from, the corrupted
//! address. One rule — "a failed authentication faults where it happens" —
//! is the one an embedder can report precisely, so that is the one here.
//!
//! `FEAT_PAuth2` also changes how a code is *inserted*: it is XORed into the
//! pointer's upper bits rather than replacing them, so a non-canonical pointer
//! signs to something that authenticates back to itself instead of to a
//! pointer with one bit flipped. [`add_pac`] and [`auth`] are the `FEAT_PAuth2`
//! halves of the pseudocode and nothing else.
//!
//! # The address-range bit and the top byte
//!
//! The PAC field is the bits of the pointer the translation regime does not
//! use: from `bottom_PAC_bit = 64 - TxSZ` up to bit 54, plus the top byte when
//! `TBI` does not claim it for a tag. Bit 55 is never part of it — it is what
//! says which half (`TTBR0` or `TTBR1`) the pointer belongs to, and signing
//! preserves it so authentication knows which half's `TxSZ` to use. All of
//! that reads `TCR_EL1`: `T0SZ`/`T1SZ`, `TBI0`/`TBI1`, and `TBID0`/`TBID1`,
//! which `FEAT_PAuth` adds so that instruction addresses can be signed over the
//! top byte while data addresses keep their tags (`EffectiveTBI`).
//!
//! **Translation itself does not implement `TBI`** in this core (see
//! [`super::lift`] and the engine for the reason), so a guest that sets
//! `TBI0` and then dereferences a *tagged* pointer still faults. That is a
//! separate, pre-existing gap: what this module computes follows `TCR_EL1`
//! exactly, so a pointer signed and authenticated under `TBI0` comes back
//! with its top byte as it went in, which is what a Linux process (which runs
//! with `TBI0` set and untagged pointers) needs.
//!
//! # Choices the manual leaves open
//!
//! * A `TxSZ` outside the range the granule allows is a
//!   `CONSTRAINED UNPREDICTABLE` case in `AArch64_PACEffectiveTxSZ`; this core
//!   takes `Constraint_FORCE` and clamps it to 16..=39, the range the
//!   4 KiB-granule walker in [`super::mmu`] accepts. A user-mode core that
//!   never programmed `TCR_EL1` (all zeroes) therefore signs a 48-bit address
//!   space: `bottom_PAC_bit == 48`.
//! * There is no EL2 or EL3, so `HCR_EL2.API` and `SCR_EL3.API` trap nothing,
//!   the `AP*Key*_EL1` registers are reachable from EL1 unconditionally, and
//!   the EL1&0 regime — the only one — always has both address ranges
//!   (`PtrHasUpperAndLowerAddRanges`).
//! * `FEAT_PAuth_LR`, `FEAT_CONSTPACFIELD`, `FEAT_LVA3` and
//!   `FEAT_MTE_NO_ADDRESS_TAGS` are not implemented, which removes those
//!   branches of the pseudocode.
//!
//! # Sources
//!
//! *Arm Architecture Reference Manual for A-profile architecture* (DDI 0487),
//! the shared pseudocode library `aarch64/functions/pac`: `InsertPAC` (behind
//! `AddPAC`), `Authenticate` (behind `Auth`), `Strip`, `AddPACGA`,
//! `CalculateBottomPACBit`, `AArch64_PACEffectiveTxSZ`,
//! `PtrHasUpperAndLowerAddRanges`, `IsAPIAKeyEnabled` and its three siblings,
//! `AArch64_PACFailException`, and the QARMA5 path of `ComputePACQARMA` with
//! `PACCellShuffle`, `PACCellInvShuffle`, `PACSub`, `PACInvSub`, `PACMult`,
//! `TweakShuffle`, `TweakInvShuffle`, `TweakCellRot` and `TweakCellInvRot`;
//! `shared/functions/memory/EffectiveTBI`; the register descriptions of
//! `ID_AA64ISAR1_EL1`, `SCTLR_EL1.{EnIA,EnIB,EnDA,EnDB}`, `TCR_EL1` and the
//! `AP*Key{Hi,Lo}_EL1` keys; and `ESR_EL1`'s "ISS encoding for a PAC Fail
//! exception". The QARMA test vector is from R. Avanzi, *The QARMA Block
//! Cipher Family*, IACR ToSC 2017(1), appendix A.1. No emulator source of any
//! licence was consulted (`ROADMAP.md` §1).
//!
//! [`Feat::PAuth`]: super::isa::Feat::PAuth

use super::sysreg::sctlr;

/// One 128-bit key, as the architecture stores it: two 64-bit registers.
///
/// `APIAKey_EL1` is "the concatenation of `APIAKeyHi_EL1 : APIAKeyLo_EL1`",
/// and `ComputePAC` takes the high half as its `key0` and the low half as its
/// `key1`. Two named words rather than a `u128` so that nobody has to remember
/// which end is which.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct PacKey {
    /// `AP*KeyHi_EL1`: bits 127:64 of the key.
    pub hi: u64,
    /// `AP*KeyLo_EL1`: bits 63:0 of the key.
    pub lo: u64,
}

impl PacKey {
    /// A key from its two halves.
    #[must_use]
    pub const fn new(hi: u64, lo: u64) -> PacKey {
        PacKey { hi, lo }
    }
}

/// The five pointer-authentication keys of one core.
///
/// Per-process state on an operating system — Linux gives every process its
/// own instruction and data keys and keeps them across `fork` — so a level-3
/// embedder owns them and sets them with
/// [`Cpu::set_pauth_keys`](super::Cpu::set_pauth_keys). A guest kernel sets
/// them with `MSR` like any other system register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct PauthKeys {
    /// `APIAKey_EL1`: instruction addresses, key A.
    pub ia: PacKey,
    /// `APIBKey_EL1`: instruction addresses, key B.
    pub ib: PacKey,
    /// `APDAKey_EL1`: data addresses, key A.
    pub da: PacKey,
    /// `APDBKey_EL1`: data addresses, key B.
    pub db: PacKey,
    /// `APGAKey_EL1`: the generic key `PACGA` uses.
    pub ga: PacKey,
}

impl PauthKeys {
    /// Every key zero.
    ///
    /// The architecture resets the keys to UNKNOWN values; zero is the
    /// deterministic choice, and it is what a snapshot written before the keys
    /// existed restores to.
    pub const ZERO: PauthKeys = PauthKeys {
        ia: PacKey::new(0, 0),
        ib: PacKey::new(0, 0),
        da: PacKey::new(0, 0),
        db: PacKey::new(0, 0),
        ga: PacKey::new(0, 0),
    };

    /// How many 64-bit words [`PauthKeys::words`] returns.
    pub const WORDS: usize = 10;

    /// The ten key registers in a fixed order — `Lo` then `Hi` for IA, IB,
    /// DA, DB and GA — which is the order a snapshot carries them in.
    #[must_use]
    pub const fn words(&self) -> [u64; PauthKeys::WORDS] {
        [
            self.ia.lo, self.ia.hi, self.ib.lo, self.ib.hi, self.da.lo, self.da.hi, self.db.lo,
            self.db.hi, self.ga.lo, self.ga.hi,
        ]
    }

    /// The inverse of [`PauthKeys::words`].
    #[must_use]
    pub const fn from_words(w: &[u64; PauthKeys::WORDS]) -> PauthKeys {
        PauthKeys {
            ia: PacKey::new(w[1], w[0]),
            ib: PacKey::new(w[3], w[2]),
            da: PacKey::new(w[5], w[4]),
            db: PacKey::new(w[7], w[6]),
            ga: PacKey::new(w[9], w[8]),
        }
    }

    /// The key an address-authentication instruction names.
    #[inline]
    #[must_use]
    pub const fn get(&self, key: Key) -> PacKey {
        match key {
            Key::Ia => self.ia,
            Key::Ib => self.ib,
            Key::Da => self.da,
            Key::Db => self.db,
        }
    }
}

/// Which of the four address keys are enabled, as the `SCTLR_EL1` bits that
/// enable them.
///
/// A set of flags in the `pktkit` `EtherType` shape rather than four `bool`s,
/// so a call site reads `PauthEnables::IA | PauthEnables::IB` and not
/// `(true, true, false, false)`. Bits outside the four are ignored by
/// [`Cpu::set_pauth_enables`](super::Cpu::set_pauth_enables).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct PauthEnables(pub u64);

impl PauthEnables {
    /// No key enabled: every `PAC*`/`AUT*` passes its operand through.
    pub const NONE: PauthEnables = PauthEnables(0);
    /// `SCTLR_EL1.EnIA`.
    pub const IA: PauthEnables = PauthEnables(sctlr::EN_IA);
    /// `SCTLR_EL1.EnIB`.
    pub const IB: PauthEnables = PauthEnables(sctlr::EN_IB);
    /// `SCTLR_EL1.EnDA`.
    pub const DA: PauthEnables = PauthEnables(sctlr::EN_DA);
    /// `SCTLR_EL1.EnDB`.
    pub const DB: PauthEnables = PauthEnables(sctlr::EN_DB);
    /// All four — what Linux sets for a process on a part with
    /// `FEAT_PAuth`.
    pub const ALL: PauthEnables = PauthEnables(sctlr::EN_ALL);

    /// Whether `key` is enabled.
    #[must_use]
    pub const fn has(self, key: Key) -> bool {
        self.0 & key.enable() != 0
    }
}

impl ::core::ops::BitOr for PauthEnables {
    type Output = PauthEnables;

    fn bitor(self, rhs: PauthEnables) -> PauthEnables {
        PauthEnables(self.0 | rhs.0)
    }
}

/// Which of the four address keys an instruction uses.
///
/// A real enum: there are exactly four, and every `match` over them wants to
/// be told when it misses one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    /// Instruction key A.
    Ia,
    /// Instruction key B.
    Ib,
    /// Data key A.
    Da,
    /// Data key B.
    Db,
}

impl Key {
    /// Whether this is a data key — the pseudocode's `data` argument.
    #[inline]
    #[must_use]
    pub const fn is_data(self) -> bool {
        matches!(self, Key::Da | Key::Db)
    }

    /// Whether this is a B key — the pseudocode's `key_number`.
    #[inline]
    #[must_use]
    pub const fn is_b(self) -> bool {
        matches!(self, Key::Ib | Key::Db)
    }

    /// The `SCTLR_EL1` bit that enables this key (`IsAPIAKeyEnabled` and its
    /// siblings: with no EL2 and no EL3 the enable is the whole answer at both
    /// EL0 and EL1).
    #[inline]
    #[must_use]
    pub const fn enable(self) -> u64 {
        match self {
            Key::Ia => sctlr::EN_IA,
            Key::Ib => sctlr::EN_IB,
            Key::Da => sctlr::EN_DA,
            Key::Db => sctlr::EN_DB,
        }
    }

    /// The `ESR_ELx.ISS` a failed authentication with this key reports:
    /// bit 1 says data key, bit 0 says key B (`AArch64_PACFailException`,
    /// whose `syndrome` is `data:key_number`).
    #[inline]
    #[must_use]
    pub const fn fail_iss(self) -> u64 {
        ((self.is_data() as u64) << 1) | self.is_b() as u64
    }
}

// ---------------------------------------------------------------------------
// ComputePAC: QARMA5
// ---------------------------------------------------------------------------

/// The round constants `RC[0..=4]` of `ComputePACQARMA`.
const RC: [u64; 5] = [
    0x0000_0000_0000_0000,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
    0x4528_21e6_38d0_1377,
];

/// `Alpha` in `ComputePACQARMA`, XORed in on every backward round.
const ALPHA: u64 = 0xc0ac_29b7_c97c_50dd;

/// `PACSub`: the 4-bit S-box, one cell at a time. The comment in the
/// pseudocode calls it "a 4-bit substitution from the PRINCE-family cipher";
/// it is the QARMA paper's σ2.
const SUB: [u8; 16] = [
    0xb, 0x6, 0x8, 0xf, 0xc, 0x0, 0x9, 0xe, 0x3, 0x7, 0x4, 0x5, 0xd, 0x2, 0x1, 0xa,
];

/// `PACInvSub`: the inverse of [`SUB`].
const INV_SUB: [u8; 16] = [
    0x5, 0xe, 0xd, 0x8, 0xa, 0xb, 0x1, 0x9, 0x2, 0x6, 0xf, 0x0, 0x4, 0xc, 0x7, 0x3,
];

/// `PACCellShuffle`: output cell `i` (bits `4i+3:4i`) is input cell
/// `SHUFFLE[i]`. Transcribed from the pseudocode's bit ranges —
/// `outdata[3:0] = indata[55:52]` is `SHUFFLE[0] == 13`.
const SHUFFLE: [u8; 16] = [13, 6, 11, 0, 7, 12, 1, 10, 8, 3, 14, 5, 2, 9, 4, 15];

/// `PACCellInvShuffle`, the same way: `outdata[3:0] = indata[15:12]`.
const INV_SHUFFLE: [u8; 16] = [3, 6, 12, 9, 14, 11, 1, 4, 8, 13, 7, 2, 5, 0, 10, 15];

/// `TweakShuffle`: output cell `i` is input cell `.0`, passed through
/// `TweakCellRot` when `.1` is set.
const TWEAK_SHUFFLE: [(u8, bool); 16] = [
    (4, false),
    (5, false),
    (6, true),
    (7, false),
    (11, true),
    (2, false),
    (3, false),
    (8, true),
    (12, false),
    (13, false),
    (14, false),
    (15, true),
    (0, true),
    (1, false),
    (10, true),
    (9, true),
];

/// `TweakInvShuffle`, with `TweakCellInvRot`.
const TWEAK_INV_SHUFFLE: [(u8, bool); 16] = [
    (12, true),
    (13, false),
    (5, false),
    (6, false),
    (0, false),
    (1, false),
    (2, true),
    (3, false),
    (7, true),
    (15, true),
    (14, true),
    (4, true),
    (8, false),
    (9, false),
    (10, false),
    (11, true),
];

/// Cell `i` of `x`: bits `4i+3:4i`.
#[inline]
const fn cell(x: u64, i: usize) -> u64 {
    (x >> (4 * i)) & 0xf
}

/// Apply a 4-bit S-box to all sixteen cells.
const fn sub(x: u64, sbox: &[u8; 16]) -> u64 {
    let mut out = 0;
    let mut i = 0;
    while i < 16 {
        out |= (sbox[cell(x, i) as usize] as u64) << (4 * i);
        i += 1;
    }
    out
}

/// Permute the cells: output cell `i` is input cell `perm[i]`.
const fn shuffle(x: u64, perm: &[u8; 16]) -> u64 {
    let mut out = 0;
    let mut i = 0;
    while i < 16 {
        out |= cell(x, perm[i] as usize) << (4 * i);
        i += 1;
    }
    out
}

/// `TweakCellRot`: `out[3] = in[0] ^ in[1]`, `out[2:0] = in[3:1]`.
const fn tweak_cell_rot(c: u64) -> u64 {
    (c >> 1) | (((c ^ (c >> 1)) & 1) << 3)
}

/// `TweakCellInvRot`: `out[3:1] = in[2:0]`, `out[0] = in[0] ^ in[3]`.
const fn tweak_cell_inv_rot(c: u64) -> u64 {
    ((c << 1) & 0xe) | ((c ^ (c >> 3)) & 1)
}

/// `TweakShuffle` or `TweakInvShuffle`, by table.
const fn tweak(x: u64, table: &[(u8, bool); 16], inverse: bool) -> u64 {
    let mut out = 0;
    let mut i = 0;
    while i < 16 {
        let (src, rot) = table[i];
        let mut c = cell(x, src as usize);
        if rot {
            c = if inverse {
                tweak_cell_inv_rot(c)
            } else {
                tweak_cell_rot(c)
            };
        }
        out |= c << (4 * i);
        i += 1;
    }
    out
}

/// `ROL` of a 4-bit cell.
#[inline]
const fn rol4(c: u64, n: u32) -> u64 {
    ((c << n) | (c >> (4 - n))) & 0xf
}

/// `PACMult`: the almost-MDS matrix, column by column. Its own inverse,
/// which is why `ComputePACQARMA` uses it on both sides of the reflector.
const fn mult(x: u64) -> u64 {
    let mut out = 0;
    let mut i = 0;
    while i < 4 {
        let c0 = cell(x, i);
        let c4 = cell(x, i + 4);
        let c8 = cell(x, i + 8);
        let c12 = cell(x, i + 12);
        let t0 = rol4(c8, 1) ^ rol4(c4, 2) ^ rol4(c0, 1);
        let t1 = rol4(c12, 1) ^ rol4(c4, 1) ^ rol4(c0, 2);
        let t2 = rol4(c12, 2) ^ rol4(c8, 1) ^ rol4(c0, 1);
        let t3 = rol4(c12, 1) ^ rol4(c8, 2) ^ rol4(c4, 1);
        out |= t3 << (4 * i);
        out |= t2 << (4 * (i + 4));
        out |= t1 << (4 * (i + 8));
        out |= t0 << (4 * (i + 12));
        i += 1;
    }
    out
}

/// `ComputePAC` with `FEAT_PACQARMA5`: the 64-bit QARMA5 tweakable block
/// cipher, `data` under tweak `modifier` and key `key0:key1`.
///
/// `key0` is the **high** half of the 128-bit key register pair
/// (`K[127:64]`) and `key1` the low; this is the order `AddPAC` passes them
/// in, and getting it backwards produces a code that is consistent with
/// itself and with nothing else.
///
/// A line-for-line transcription of `ComputePACQARMA` with `isqarma3`
/// false, so `iterations == 4`.
#[must_use]
pub const fn compute_pac(data: u64, modifier: u64, key0: u64, key1: u64) -> u64 {
    const ITERATIONS: usize = 4;
    // modk0 = key0[0] : key0[63:2] : (key0[63] XOR key0[1])
    let modk0 = ((key0 & 1) << 63) | ((key0 >> 2) << 1) | (((key0 >> 63) ^ (key0 >> 1)) & 1);
    let mut runningmod = modifier;
    let mut workingval = data ^ key0;
    let mut i = 0;
    while i <= ITERATIONS {
        let roundkey = key1 ^ runningmod;
        workingval ^= roundkey;
        workingval ^= RC[i];
        if i > 0 {
            workingval = shuffle(workingval, &SHUFFLE);
            workingval = mult(workingval);
        }
        workingval = sub(workingval, &SUB);
        runningmod = tweak(runningmod, &TWEAK_SHUFFLE, false);
        i += 1;
    }
    let roundkey = modk0 ^ runningmod;
    workingval ^= roundkey;
    workingval = shuffle(workingval, &SHUFFLE);
    workingval = mult(workingval);
    workingval = sub(workingval, &SUB);
    workingval = shuffle(workingval, &SHUFFLE);
    workingval = mult(workingval);
    workingval ^= key1;
    workingval = shuffle(workingval, &INV_SHUFFLE);
    workingval = sub(workingval, &INV_SUB);
    workingval = mult(workingval);
    workingval = shuffle(workingval, &INV_SHUFFLE);
    workingval ^= key0;
    workingval ^= runningmod;
    let mut i = 0;
    while i <= ITERATIONS {
        workingval = sub(workingval, &INV_SUB);
        if i < ITERATIONS {
            workingval = mult(workingval);
            workingval = shuffle(workingval, &INV_SHUFFLE);
        }
        runningmod = tweak(runningmod, &TWEAK_INV_SHUFFLE, true);
        let roundkey = key1 ^ runningmod;
        workingval ^= RC[ITERATIONS - i];
        workingval ^= roundkey;
        workingval ^= ALPHA;
        i += 1;
    }
    workingval ^ modk0
}

/// `AddPACGA`'s result: the top 32 bits of the code, the bottom 32 zero.
#[must_use]
pub const fn pacga(value: u64, modifier: u64, key: PacKey) -> u64 {
    compute_pac(value, modifier, key.hi, key.lo) & 0xffff_ffff_0000_0000
}

// ---------------------------------------------------------------------------
// Where the code goes in a pointer
// ---------------------------------------------------------------------------

/// `TCR_EL1.TBI0`, bit 37.
const TBI0: u64 = 1 << 37;
/// `TCR_EL1.TBI1`, bit 38.
const TBI1: u64 = 1 << 38;
/// `TCR_EL1.TBID0`, bit 51 (`FEAT_PAuth`).
const TBID0: u64 = 1 << 51;
/// `TCR_EL1.TBID1`, bit 52 (`FEAT_PAuth`).
const TBID1: u64 = 1 << 52;

/// The top byte.
const TOP_BYTE: u64 = 0xff00_0000_0000_0000;

/// Bits `hi..=lo` set.
#[inline]
const fn bits(hi: u32, lo: u32) -> u64 {
    (u64::MAX >> (63 - hi)) & (u64::MAX << lo)
}

/// Bit 55, the address-range bit.
#[inline]
const fn bit55(ptr: u64) -> bool {
    ptr & (1 << 55) != 0
}

/// `EffectiveTBI` for the EL1&0 regime: whether the top byte of `ptr` is a
/// tag rather than address, for a data access (`data`) or an instruction
/// address.
///
/// `TBIDn` is `FEAT_PAuth`'s addition: set, the top byte of an *instruction*
/// address is not ignored, so a code pointer's PAC may use it while data
/// pointers keep their tags.
#[inline]
#[must_use]
pub const fn effective_tbi(tcr: u64, ptr: u64, data: bool) -> bool {
    let (tbi, tbid) = if bit55(ptr) {
        (tcr & TBI1 != 0, tcr & TBID1 != 0)
    } else {
        (tcr & TBI0 != 0, tcr & TBID0 != 0)
    };
    tbi && (!tbid || data)
}

/// `CalculateBottomPACBit` for the EL1&0 regime: the lowest bit of the PAC
/// field, `64 - TxSZ` of the half bit 55 (`top_bit`) selects.
///
/// `TxSZ` outside 16..=39 is clamped, which is the `Constraint_FORCE` reading
/// of `AArch64_PACEffectiveTxSZ` (see the module documentation).
#[inline]
#[must_use]
pub const fn bottom_pac_bit(tcr: u64, top_bit: bool) -> u32 {
    let txsz = if top_bit {
        (tcr >> 16) & 0x3f
    } else {
        tcr & 0x3f
    } as u32;
    let txsz = if txsz < 16 {
        16
    } else if txsz > 39 {
        39
    } else {
        txsz
    };
    64 - txsz
}

/// The pointer with its PAC field replaced by the extension bits that bit 55
/// (`ext`) says it should have: the `original_ptr` of `Authenticate` and the
/// result of `Strip`, and with `ext` the selection bit, `InsertPAC`'s
/// `ext_ptr`.
#[inline]
const fn extended(ptr: u64, tbi: bool, bottom: u32, ext: bool) -> u64 {
    let ext = if ext { u64::MAX } else { 0 };
    let low = !bits(63, bottom);
    if tbi {
        (ptr & TOP_BYTE) | (ext & bits(55, bottom)) | (ptr & low)
    } else {
        (ext & bits(63, bottom)) | (ptr & low)
    }
}

/// `AddPAC` (`InsertPAC` with `FEAT_PAuth2`): `ptr` with a code computed
/// from it, `modifier` and `key` XORed into its PAC field.
///
/// `data` is whether the key is a data key, which decides whether `TBIDn`
/// applies. The caller has already checked the key is enabled — a disabled
/// key returns `ptr` unchanged, which is `AddPACIA`'s business.
#[must_use]
pub const fn add_pac(ptr: u64, modifier: u64, key: PacKey, data: bool, tcr: u64) -> u64 {
    let tbi = effective_tbi(tcr, ptr, data);
    // `InsertPAC`'s `selbit`. The EL1&0 regime always has two ranges, so the
    // rule is the one for that case: bit 55 if *any* top-byte-ignore setting
    // applies to this kind of address, otherwise bit 63 — the "awkward case"
    // the pseudocode's comment describes, where bit 55 and bit 63 disagree
    // and only one of them can be the range.
    let sel_55 = if data {
        tcr & (TBI1 | TBI0) != 0
    } else {
        (tcr & TBI1 != 0 && tcr & TBID1 == 0) || (tcr & TBI0 != 0 && tcr & TBID0 == 0)
    };
    let selbit = if sel_55 {
        bit55(ptr)
    } else {
        ptr & (1 << 63) != 0
    };
    let bottom = bottom_pac_bit(tcr, selbit);
    let ext_ptr = extended(ptr, tbi, bottom, selbit);
    let pac = compute_pac(ext_ptr, modifier, key.hi, key.lo);
    // `FEAT_PAuth2`: the code is XORed into the field rather than replacing
    // it, bit 55 becomes `selbit`, and the top byte joins the field only
    // when it is not a tag.
    let field = if tbi {
        bits(54, bottom)
    } else {
        bits(54, bottom) | TOP_BYTE
    };
    let range = if selbit { 1u64 << 55 } else { 0 };
    ((ptr ^ pac) & field) | (ptr & !(field | (1 << 55))) | range
}

/// `Auth` (`Authenticate` with `FEAT_PAuth2`, `FEAT_FPAC` and
/// `FEAT_FPACCOMBINE`): `ptr` with its code checked and removed.
///
/// `Err` carries the `ESR_ELx.ISS` of the PAC Fail exception the caller must
/// raise; with `FEAT_FPACCOMBINE` that is every caller, combined or not.
///
/// # Errors
///
/// When the code in `ptr` is not the one `modifier` and `key` produce.
pub const fn auth(ptr: u64, modifier: u64, key: PacKey, which: Key, tcr: u64) -> Result<u64, u64> {
    let data = which.is_data();
    let tbi = effective_tbi(tcr, ptr, data);
    let top = bit55(ptr);
    let bottom = bottom_pac_bit(tcr, top);
    let original = extended(ptr, tbi, bottom, top);
    let pac = compute_pac(original, modifier, key.hi, key.lo);
    // Remove the code by XORing it back out; a correct one leaves exactly the
    // extension bits bit 55 asks for, which is the whole check.
    let (field, checked) = if tbi {
        (bits(54, bottom), bits(54, bottom))
    } else {
        (bits(54, bottom) | TOP_BYTE, bits(63, bottom))
    };
    let result = ptr ^ (pac & field);
    let want = if top { checked } else { 0 };
    if result & checked == want {
        Ok(result)
    } else {
        Err(which.fail_iss())
    }
}

/// `Strip`: `ptr` with its PAC field replaced by the extension bits, without
/// checking anything — `XPACI`, `XPACD` and `XPACLRI`.
#[must_use]
pub const fn strip(ptr: u64, data: bool, tcr: u64) -> u64 {
    let tbi = effective_tbi(tcr, ptr, data);
    let top = bit55(ptr);
    extended(ptr, tbi, bottom_pac_bit(tcr, top), top)
}

#[cfg(test)]
mod tests;
