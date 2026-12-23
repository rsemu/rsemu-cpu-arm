//! Advanced SIMD: arrangements, lanes, and the rules that are not scalar
//! floating point.
//!
//! [`super::fp`] said this would be needed and what shape it would take:
//!
//! > That keeps this module's interface the same shape as `float`'s, which is
//! > deliberate: an Advanced SIMD element operation, when one lands, is this
//! > arithmetic applied lanewise and needs nothing new from either.
//!
//! It held. Every floating-point lane here goes through `fp`, which goes
//! through [`rsemu_float`], and this module adds three things `fp` does not
//! have:
//!
//! 1. **Arrangements.** A vector operand is a register *and* a shape —
//!    `V0.4S` — spelled in `size` and `Q`. [`Arrangement`] is that pair, and
//!    it is the only thing that knows how many lanes there are and how wide
//!    they are.
//! 2. **Lane addressing** into the 128-bit register file, at four widths.
//! 3. **The integer element operations**, which have no scalar counterpart in
//!    this core at all: A64's general registers do not have a `SMAX`, so
//!    lanewise `SMAX` cannot be borrowed from anywhere.
//! 4. **Saturation**, which is the same kind of thing and is listed separately
//!    because it has an *observable* of its own — see below.
//!
//! # Why the arrangement is a type and not two `u32`s
//!
//! Because the three ways to get one are genuinely different rules and mixing
//! them up is silent. `size`:`Q` gives `8B`…`2D`; `sz`:`Q` gives `2S`, `4S`,
//! `2D` and nothing else; `immh` gives the element width of a shift; and
//! `imm5` gives it for a lane index. Four decoders, one type, and each
//! rejects what the architecture leaves unallocated rather than picking
//! something.
//!
//! # `Q` is not just a width
//!
//! It means three different things depending on the encoding group, and each
//! is a place a plausible implementation goes wrong:
//!
//! * on a three-same or two-misc operation it is the *vector* width, and a
//!   64-bit result zeroes the top half of the destination;
//! * on a **narrowing** operation (`XTN`/`XTN2`, `FCVTN`/`FCVTN2`) it selects
//!   which half of the *destination* is written and leaves the other alone;
//! * on a **widening** one (`FCVTL`/`FCVTL2`, `SSHLL`/`SSHLL2`, `UMULL2`) it
//!   selects which half of the *source* is read.
//!
//! So the mnemonic carries a `2` that the table's mnemonic column does not,
//! and the disassembler appends it from `Q` — the one place a vector mnemonic
//! is not wholly the row's.
//!
//! # Saturation is a *cumulative* operation, not a lanewise one
//!
//! Every saturating operation in this file returns `(value, saturated)` rather
//! than a value, and that is not a convenience. `FPSR.QC` is a single sticky
//! bit for the whole register file: a guest that adds sixteen byte pairs and
//! reads `QC` learns that *some* lane clamped, which is information no lane's
//! result carries — a clamped byte is indistinguishable from one that landed
//! on `0x7f` honestly. So the boolean has to travel out of the arithmetic and
//! into the interpreter, which ORs it into `FPSR`.
//!
//! Which is also why this group is worth landing as one piece. `QC` was
//! writable, readable and set by nothing at all, and an instruction added
//! without it would have been a second lie on top of the first.
//!
//! # The reciprocal family
//!
//! The reciprocal estimates and steps (`FRECPE`, `FRSQRTE`, `FRECPS`,
//! `FRSQRTS`, `FRECPX`), the unsigned integer estimates (`URECPE`,
//! `URSQRTE`), `FCVTXN`, and the scalar forms of `CMTST`, `FMAXNMP` and
//! `FMINNMP` are base Advanced SIMD, which no ID field can report as partly
//! present. A decode comparison against `llvm-mc` over every table row and a
//! million words found exactly that set missing and nothing an optional
//! feature of `Config::max()` advertises (rsemu/rsemu#329); they are here
//! now. The floating-point rules are [`fp::recip_estimate`],
//! [`fp::rsqrt_estimate`], [`fp::recip_step`], [`fp::recpx`] and
//! [`fp::convert_round_odd`], each the Arm ARM's shared pseudocode at any
//! precision, and the integer table rule behind both estimates is
//! [`crate::simd_int::recip_estimate`], which the AArch32 `VRECPE` shares.
//!
//! # What came off the absent list before that, and how it was chosen
//!
//! Three groups, and none of them by guessing. Somebody ran real third-party
//! software — a whole glibc, a Lua interpreter, `sha256sum` out of suckless
//! `sbase` — under the user-mode consumer and wrote down where each stopped:
//!
//! * the **halving-narrow three-different family** (`ADDHN`, `RADDHN`,
//!   `SUBHN`, `RSUBHN`), because glibc's `strlen` compares sixteen bytes with
//!   `CMEQ` and folds the mask to eight with `ADDHN v2.8b, v1.8h, v1.8h` — so
//!   a whole C library stopped there before it reached `main`, and so does
//!   every dynamically linked program on this architecture;
//! * the **scalar two-register-misc integer conversions** (`SCVTF D0, D0` and
//!   its eleven relatives), which are *not* the `SCVTF Dd, Xn` in the scalar
//!   floating-point encoding: they convert an integer that is already in a
//!   vector register, which is what a compiler emits when it is, and which is
//!   where a Lua interpreter's number conversion stopped;
//! * **`SHLL`/`SHLL2`**, where `sha256sum` stopped.
//!
//! A fourth came off it the same way and by counting rather than by running:
//! the **non-saturating scalar shifts by an immediate** — `SHL D0, D1, #32`,
//! `USHR`, `SSHR`, `SSRA`, `USRA`, `SRSHR`, `URSHR`, `SRSRA`, `URSRA`, `SRI`
//! and `SLI`. A static decode of Debian trixie's `libc.so.6` (glibc 2.41,
//! `arm64`) finds **17** `USHR d` and `libm.so.6` **7** `SHL d`, which sounds
//! small until it is put beside what the same decode says about the rest of
//! that library: 300 661 words, 1 382 refused, and every one of the 128
//! distinct refusals is SVE, SME, MTE or `FEAT_MOPS` — behind a feature bit
//! this core's ID registers deny, so an `ifunc` resolver never selects it.
//! `libm.so.6` and `ld-linux-aarch64.so.1` now refuse **nothing at all**.
//! Twenty-four words were the whole remaining gap in a C library.
//!
//! They are a doubleword and nothing else — the architecture makes `immh<3>`
//! clear UNDEFINED, and every row's *mask* pins it — so they are a format of
//! their own rather than rows of the saturating group beside them, and they
//! shift in both directions where that group only shifts left.
//!
//! What that population is worth is the point. A previous measurement found
//! SIMD and floating point executing **zero times** during a Linux *kernel*
//! boot, so a kernel says nothing about which of these matter; a userspace
//! `strlen` and a Lua number conversion are a different population entirely.
//!
//! The static count agrees. Of the 329 272 instruction words in a Debian
//! `libc.so.6` and its `ld.so`, this core refused 329 before any of this, and
//! every one of them but four `ADDHN`s was behind a feature bit — SVE, SME,
//! MTE or `FEAT_MOPS` — that this core's ID registers deny, so an `ifunc`
//! resolver never selects it. Four words in a third of a million were that
//! library's whole gap.
//!
//! # Sources
//!
//! *Arm Architecture Reference Manual for A-profile architecture* (DDI 0487):
//! chapter C7 for the Advanced SIMD instructions, C4.1.6 for their encodings,
//! and the shared pseudocode chapter for `AdvSIMDExpandImm`, `Elem[]`,
//! `Reduce` and `Replicate`. No emulator source of any licence was consulted
//! (`ROADMAP.md` §1).

use rsemu_float::{Env, Flags};

use super::fp::{self, Prec};

// ---------------------------------------------------------------------------
// Arrangements
// ---------------------------------------------------------------------------

/// The shape of a vector operand: an element width and a lane count.
///
/// `esize` is the base-2 logarithm of the element size in bytes — `0` is a
/// byte and `3` a doubleword — which is how every A64 `size` field spells it,
/// so no conversion happens at the decode boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arrangement {
    /// Base-2 logarithm of the element width in bytes, `0..=3`.
    pub esize: u32,
    /// How many lanes: `1`, `2`, `4`, `8` or `16`.
    pub lanes: u32,
}

impl Arrangement {
    /// The arrangement a `size`:`Q` pair names.
    ///
    /// `None` is `1D` — one 64-bit lane in a 64-bit register — which the
    /// architecture reserves on every three-same and two-misc integer
    /// encoding: there is no useful lanewise operation on a single lane, and
    /// Arm makes the combination `UNDEFINED` rather than defining it.
    #[must_use]
    pub const fn from_size(size: u32, q: bool) -> Option<Arrangement> {
        if size > 3 {
            return None;
        }
        if size == 3 && !q {
            return None;
        }
        Some(Arrangement {
            esize: size,
            lanes: (if q { 16 } else { 8 }) >> size,
        })
    }

    /// The arrangement filling a register at an element width, **`1D`
    /// included**.
    ///
    /// [`Arrangement::from_size`] refuses `1D` because no lanewise operation
    /// allocates it. The load/store side does: `LD1 { V0.1D }, [X0]` and
    /// `LD1R { V0.1D }, [X0]` are ordinary instructions, and refusing them
    /// there would be applying a data-processing rule to a memory access.
    #[must_use]
    pub const fn whole(size: u32, q: bool) -> Option<Arrangement> {
        if size > 3 {
            return None;
        }
        Some(Arrangement {
            esize: size,
            lanes: (if q { 16 } else { 8 }) >> size,
        })
    }

    /// The arrangement a floating-point `sz`:`Q` pair names: `2S`, `4S` or
    /// `2D`.
    ///
    /// `None` is `1D`, reserved for the same reason as above — and it is the
    /// combination a naive `if sz { Double }` would happily execute.
    #[must_use]
    pub const fn from_sz(sz: bool, q: bool) -> Option<Arrangement> {
        match (sz, q) {
            (false, false) => Some(Arrangement { esize: 2, lanes: 2 }),
            (false, true) => Some(Arrangement { esize: 2, lanes: 4 }),
            (true, true) => Some(Arrangement { esize: 3, lanes: 2 }),
            (true, false) => None,
        }
    }

    /// The width of one lane in bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        8 << self.esize
    }

    /// The width of the whole operand in bytes: 8 or 16.
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> u64 {
        if self.is_q() { 16 } else { 8 }
    }

    /// Whether the operand is 128 bits wide.
    #[inline]
    #[must_use]
    pub const fn is_q(self) -> bool {
        (self.lanes << self.esize) == 16
    }

    /// The assembler spelling — `16b`, `4s`, `2d`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match (self.esize, self.lanes) {
            (0, 8) => "8b",
            (0, 16) => "16b",
            (1, 4) => "4h",
            (1, 8) => "8h",
            (2, 2) => "2s",
            (2, 4) => "4s",
            (3, 1) => "1d",
            (3, 2) => "2d",
            _ => "?",
        }
    }

    /// The floating-point format the lanes hold.
    ///
    /// A byte has no floating-point format. Callers supporting halfword
    /// arithmetic check `FEAT_FP16` separately.
    #[must_use]
    pub const fn prec(self) -> Option<Prec> {
        match self.esize {
            2 => Some(Prec::Single),
            3 => Some(Prec::Double),
            _ => None,
        }
    }
}

/// The letter naming an element width — the `S` in `V0.S[2]`.
///
/// `?` above a doubleword rather than a fifth letter there is not: a
/// narrowing or widening format computes `esize ± 1` from a field the
/// architecture reserves at one end, and printing `d` for a width that does
/// not exist would make a reserved encoding look like a legal one.
#[must_use]
pub const fn elem_letter(esize: u32) -> char {
    match esize {
        0 => 'b',
        1 => 'h',
        2 => 's',
        3 => 'd',
        _ => '?',
    }
}

// ---------------------------------------------------------------------------
// Lanes
// ---------------------------------------------------------------------------

pub use crate::simd_int::{
    SatTo, abs, add, add_narrow, cls, clz, cmeq, cmge, cmgt, cmhi, cmhs, cmtst, cnt_bytes, elem,
    halve, mask_of, mul, neg, rbit_bytes, replicate, rev_within, sabd, set_elem, sext, shift_by,
    shift_narrow, shift_reg, shl_reg, smax, smin, sqabs, sqadd, sqdmulh, sqdmull, sqneg, sqsub,
    sub, suqadd, trunc, uabd, umax, umin, unsigned_recip_estimate, unsigned_rsqrt_estimate, uqadd,
    uqsub, usqadd, value_of,
};

// ---------------------------------------------------------------------------
// AdvSIMDExpandImm
// ---------------------------------------------------------------------------

/// `AdvSIMDExpandImm`: the 64-bit pattern a modified-immediate encoding names.
///
/// DDI 0487 shared pseudocode. `op` is bit 29 and matters only at
/// `cmode<3:1> == 0b111`, where it chooses between the byte-replicated form
/// and the bytemask, and between the two `FMOV` precisions.
///
/// `None` is the one unallocated combination this core can reach: `cmode`
/// `0b1111` with `op == 1` is `FMOV` at double precision, which requires
/// `Q == 1`; the caller checks `Q` because this function does not see it.
#[must_use]
pub const fn expand_imm(op: bool, cmode: u32, imm8: u32) -> Option<u64> {
    if cmode & 15 != 15 {
        return crate::simd_int::expand_int_imm(op, cmode, imm8);
    }
    Some(if op {
        fp::expand_imm(imm8, Prec::Double)
    } else {
        replicate(fp::expand_imm(imm8, Prec::Single), 2)
    })
}

// ---------------------------------------------------------------------------
// Floating-point element operations
// ---------------------------------------------------------------------------

/// `FABD`: the absolute value of the difference, as one operation rather than
/// a subtract followed by an `FABS`.
///
/// It matters that this is one operation: `FABD` of two infinities of the
/// same sign is the `Invalid` NaN the subtract produces, and clearing the
/// sign bit of that NaN afterwards would be wrong for a NaN whose sign the
/// architecture propagates.
#[must_use]
pub fn fabd(prec: Prec, a: u64, b: u64, env: Env) -> (u64, Flags) {
    let (diff, flags) = fp::sub(prec, a, b, env);
    (fp::abs(prec, diff), flags)
}

/// A lanewise floating-point comparison, producing a mask.
///
/// The three vector comparisons are *quiet* on a quiet NaN and signalling on
/// a signalling one, and they answer `false` rather than setting `NZCV` —
/// which is why they cannot reuse [`fp::compare`], whose whole output is the
/// four-way condition code.
#[must_use]
pub fn fcompare(prec: Prec, a: u64, b: u64, kind: FpCmp, env: Env) -> (bool, Flags) {
    let (a, b) = if kind.absolute() {
        (fp::abs(prec, a), fp::abs(prec, b))
    } else {
        (a, b)
    };
    // `FCMEQ` is a quiet predicate and the other four are signalling ones:
    // IEEE 754 §5.11 makes `>` and `>=` signal on a quiet NaN where `=` does
    // not, and DDI 0487 follows it (`FPCompareEQ` versus `FPCompareGE`).
    let (nzcv, flags) = fp::compare(prec, a, b, kind != FpCmp::Eq, env);
    // `FPCompare` gives `0b0011` for unordered, `0b0110` for equal, `0b1000`
    // for less than and `0b0010` for greater than. Reading the flags rather
    // than re-deriving the order is what keeps the NaN answer right.
    let unordered = nzcv.c() && nzcv.v();
    let equal = nzcv.z();
    let greater = nzcv.c() && !nzcv.v() && !nzcv.z();
    let held = match kind {
        FpCmp::Eq => equal && !unordered,
        FpCmp::Ge | FpCmp::AbsGe => !unordered && (equal || greater),
        FpCmp::Gt | FpCmp::AbsGt => !unordered && greater,
    };
    (held, flags)
}

/// Which of the vector floating-point comparisons to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpCmp {
    /// Equal.
    Eq,
    /// Greater than or equal.
    Ge,
    /// Greater than.
    Gt,
    /// `FACGE`: greater than or equal, on absolute values.
    AbsGe,
    /// `FACGT`: greater than, on absolute values.
    AbsGt,
}

impl FpCmp {
    /// Whether the comparison is on absolute values.
    #[inline]
    #[must_use]
    pub const fn absolute(self) -> bool {
        matches!(self, FpCmp::AbsGe | FpCmp::AbsGt)
    }
}

#[cfg(test)]
mod tests;
