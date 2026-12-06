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
//! through [`crate::float`], and this module adds three things `fp` does not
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
//! # What is deliberately absent
//!
//! Polynomial multiply, the reciprocal-estimate family (`FRECPE`, `FRSQRTE`,
//! `FRECPS`, `FRSQRTS`, `FMULX`, `FRECPX`), `FEAT_FP16` arithmetic, the
//! pairwise long adds (`SADDLP`, `UADALP`), the absolute-difference-long
//! group (`SABAL`, `UABDL`), the saturating **by-element** forms
//! (`SQDMULH`/`SQRDMULH`/`SQDMULL` and relatives with a lane index),
//! `FCVTXN`, the **scalar fixed-point conversions** (`SCVTF S0, S1, #32` and
//! its three relatives, which share the scalar shift-by-immediate encoding
//! with the shifts below and are the only thing left in it),
//! `LD2`/`LD3`/`LD4` of a *single* structure and the replicating loads other
//! than `LD1R`, and everything Armv8.1 and later added. Each is absent from
//! the table, so each raises `UNDEFINED` rather than being quietly wrong.
//!
//! # What came off that list, and how it was chosen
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

use crate::float::{Env, Flags};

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
    /// `None` for a byte or halfword lane: half-precision *arithmetic* needs
    /// `FEAT_FP16`, which this core does not have, and a byte is not a
    /// floating-point format at all.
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

/// Read lane `index` of `value` at element width `esize`.
///
/// Out-of-range indices read zero rather than panicking: every caller has
/// already checked the index against an arrangement, and a bounds panic in an
/// interpreter turns a guest bug into a host crash.
#[inline]
#[must_use]
pub const fn elem(value: u128, esize: u32, index: u32) -> u64 {
    let bits = 8u32 << esize;
    let shift = index * bits;
    if shift >= 128 {
        return 0;
    }
    let raw = (value >> shift) as u64;
    if bits >= 64 {
        raw
    } else {
        raw & ((1u64 << bits) - 1)
    }
}

/// Write lane `index` of `value`, leaving every other lane alone.
#[inline]
#[must_use]
pub const fn set_elem(value: u128, esize: u32, index: u32, x: u64) -> u128 {
    let bits = 8u32 << esize;
    let shift = index * bits;
    if shift >= 128 {
        return value;
    }
    let mask = if bits >= 64 {
        u64::MAX as u128
    } else {
        (1u128 << bits) - 1
    };
    (value & !(mask << shift)) | (((x as u128) & mask) << shift)
}

/// Sign-extend an `esize`-wide element to 64 bits.
#[inline]
#[must_use]
pub const fn sext(value: u64, esize: u32) -> i64 {
    let bits = 8u32 << esize;
    if bits >= 64 {
        value as i64
    } else {
        let shift = 64 - bits;
        ((value << shift) as i64) >> shift
    }
}

/// Truncate a 64-bit result to an `esize`-wide element.
#[inline]
#[must_use]
pub const fn trunc(value: u64, esize: u32) -> u64 {
    let bits = 8u32 << esize;
    if bits >= 64 {
        value
    } else {
        value & ((1u64 << bits) - 1)
    }
}

/// An all-ones element, which is what every SIMD comparison writes for true.
///
/// Not `1`: a vector compare produces a *mask*, because the result feeds
/// `BSL`/`BIT`/`AND` rather than a branch. Getting this wrong gives code that
/// works for `!= 0` tests and silently fails for everything else.
#[inline]
#[must_use]
pub const fn mask_of(cond: bool, esize: u32) -> u64 {
    if cond { trunc(u64::MAX, esize) } else { 0 }
}

/// Replicate an element across a 64-bit value.
#[must_use]
pub const fn replicate(x: u64, esize: u32) -> u64 {
    let bits = 8u32 << esize;
    let mut out = 0u64;
    let mut pos = 0u32;
    while pos < 64 {
        out |= trunc(x, esize) << pos;
        pos += bits;
    }
    out
}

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
    let byte = imm8 as u64;
    let value = match (cmode >> 1) & 7 {
        0b000 => replicate(byte, 2),
        0b001 => replicate(byte << 8, 2),
        0b010 => replicate(byte << 16, 2),
        0b011 => replicate(byte << 24, 2),
        0b100 => replicate(byte, 1),
        0b101 => replicate(byte << 8, 1),
        0b110 => {
            // `MSL`: the immediate is shifted left and ones are shifted in,
            // which is what makes `MOVI V0.4S, #1, MSL #8` a mask of 0x1ff.
            if cmode & 1 == 0 {
                replicate((byte << 8) | 0xff, 2)
            } else {
                replicate((byte << 16) | 0xffff, 2)
            }
        }
        _ => {
            if cmode & 1 == 0 {
                if op {
                    // The bytemask: each bit of the immediate becomes a byte.
                    let mut out = 0u64;
                    let mut i = 0u32;
                    while i < 8 {
                        if imm8 & (1 << i) != 0 {
                            out |= 0xffu64 << (i * 8);
                        }
                        i += 1;
                    }
                    out
                } else {
                    replicate(byte, 0)
                }
            } else if op {
                return Some(fp::expand_imm(imm8, Prec::Double));
            } else {
                replicate(fp::expand_imm(imm8, Prec::Single), 2)
            }
        }
    };
    Some(value)
}

// ---------------------------------------------------------------------------
// Integer element operations
// ---------------------------------------------------------------------------

/// Lanewise add.
#[inline]
#[must_use]
pub const fn add(esize: u32, a: u64, b: u64) -> u64 {
    trunc(a.wrapping_add(b), esize)
}

/// Lanewise subtract.
#[inline]
#[must_use]
pub const fn sub(esize: u32, a: u64, b: u64) -> u64 {
    trunc(a.wrapping_sub(b), esize)
}

/// Lanewise multiply, keeping the low half.
#[inline]
#[must_use]
pub const fn mul(esize: u32, a: u64, b: u64) -> u64 {
    trunc(a.wrapping_mul(b), esize)
}

/// Lanewise signed maximum.
#[inline]
#[must_use]
pub const fn smax(esize: u32, a: u64, b: u64) -> u64 {
    if sext(a, esize) >= sext(b, esize) {
        a
    } else {
        b
    }
}

/// Lanewise signed minimum.
#[inline]
#[must_use]
pub const fn smin(esize: u32, a: u64, b: u64) -> u64 {
    if sext(a, esize) <= sext(b, esize) {
        a
    } else {
        b
    }
}

/// Lanewise unsigned maximum.
#[inline]
#[must_use]
pub const fn umax(_esize: u32, a: u64, b: u64) -> u64 {
    if a >= b { a } else { b }
}

/// Lanewise unsigned minimum.
#[inline]
#[must_use]
pub const fn umin(_esize: u32, a: u64, b: u64) -> u64 {
    if a <= b { a } else { b }
}

/// Lanewise signed absolute difference.
#[inline]
#[must_use]
pub const fn sabd(esize: u32, a: u64, b: u64) -> u64 {
    let (x, y) = (sext(a, esize), sext(b, esize));
    let d = if x >= y {
        (x as i128) - (y as i128)
    } else {
        (y as i128) - (x as i128)
    };
    trunc(d as u64, esize)
}

/// Lanewise unsigned absolute difference.
#[inline]
#[must_use]
pub const fn uabd(esize: u32, a: u64, b: u64) -> u64 {
    trunc(a.abs_diff(b), esize)
}

/// Lanewise absolute value.
#[inline]
#[must_use]
pub const fn abs(esize: u32, a: u64) -> u64 {
    trunc(sext(a, esize).wrapping_abs() as u64, esize)
}

/// Lanewise negate.
#[inline]
#[must_use]
pub const fn neg(esize: u32, a: u64) -> u64 {
    trunc((a as i64).wrapping_neg() as u64, esize)
}

/// `SSHL`/`USHL`: shift by the *signed byte* in the low bits of the second
/// operand — left when positive, right when negative.
///
/// One instruction covering both directions is why A64 has no vector shift
/// right by a register: `USHL` with a negated amount is it. The shift amount
/// is the low eight bits of the second operand read as a signed byte,
/// whatever the element width.
///
/// The body is [`shift_reg`] with neither rounding nor saturation, because
/// `SSHL`/`USHL` are the corner of one rule that `SRSHL` and `SQSHL` fill in
/// — see [`shift_by`].
#[inline]
#[must_use]
pub const fn shl_reg(esize: u32, a: u64, b: u64, signed: bool) -> u64 {
    shift_reg(esize, a, b, signed, false, SatTo::Wrap).0
}

/// Lanewise signed greater-than, as a mask.
#[inline]
#[must_use]
pub const fn cmgt(esize: u32, a: u64, b: u64) -> u64 {
    mask_of(sext(a, esize) > sext(b, esize), esize)
}

/// Lanewise signed greater-than-or-equal, as a mask.
#[inline]
#[must_use]
pub const fn cmge(esize: u32, a: u64, b: u64) -> u64 {
    mask_of(sext(a, esize) >= sext(b, esize), esize)
}

/// Lanewise unsigned higher, as a mask.
#[inline]
#[must_use]
pub const fn cmhi(esize: u32, a: u64, b: u64) -> u64 {
    mask_of(a > b, esize)
}

/// Lanewise unsigned higher-or-same, as a mask.
#[inline]
#[must_use]
pub const fn cmhs(esize: u32, a: u64, b: u64) -> u64 {
    mask_of(a >= b, esize)
}

/// Lanewise equality, as a mask.
#[inline]
#[must_use]
pub const fn cmeq(esize: u32, a: u64, b: u64) -> u64 {
    mask_of(a == b, esize)
}

/// `CMTST`: true where the two lanes share a set bit.
#[inline]
#[must_use]
pub const fn cmtst(esize: u32, a: u64, b: u64) -> u64 {
    mask_of(a & b != 0, esize)
}

/// Count leading zeroes within an `esize`-wide element.
#[inline]
#[must_use]
pub const fn clz(esize: u32, a: u64) -> u64 {
    let bits = 8u32 << esize;
    (trunc(a, esize).leading_zeros() - (64 - bits)) as u64
}

/// Count leading *sign* bits within an `esize`-wide element: the number of
/// bits after the topmost one that equal it.
///
/// One less than `CLZ` of the value with its sign folded away, and that is
/// the whole definition — `CLS` of zero is `bits - 1`, not `bits`.
#[inline]
#[must_use]
pub const fn cls(esize: u32, a: u64) -> u64 {
    let bits = 8u32 << esize;
    let value = trunc(a, esize);
    let folded = if (value >> (bits - 1)) & 1 == 1 {
        trunc(!value, esize)
    } else {
        value
    };
    clz(esize, folded) - 1
}

/// Count the set bits of each byte of a value.
#[must_use]
pub const fn cnt_bytes(value: u64) -> u64 {
    let mut out = 0u64;
    let mut i = 0u32;
    while i < 8 {
        let byte = (value >> (i * 8)) & 0xff;
        out |= (byte.count_ones() as u64) << (i * 8);
        i += 1;
    }
    out
}

/// Reverse the bits of each byte of a value.
#[must_use]
pub const fn rbit_bytes(value: u64) -> u64 {
    let mut out = 0u64;
    let mut i = 0u32;
    while i < 8 {
        let byte = ((value >> (i * 8)) & 0xff) as u8;
        out |= (byte.reverse_bits() as u64) << (i * 8);
        i += 1;
    }
    out
}

/// Reverse the order of the `esize`-wide elements inside each `group`-wide
/// container.
///
/// `REV64`, `REV32` and `REV16` are one rule with two widths: reverse the
/// elements within a container. Writing it once is what keeps `REV16 V0.16B`
/// from being three near-identical loops.
#[must_use]
pub const fn rev_within(value: u64, esize: u32, group: u32) -> u64 {
    let ebits = 8u32 << esize;
    let per = (8u32 << group) / ebits;
    let mut out = 0u64;
    let mut i = 0u32;
    while i * ebits < 64 {
        let slot = i % per;
        let base = i - slot;
        let src = base + (per - 1 - slot);
        let e = if ebits >= 64 {
            value
        } else {
            (value >> (src * ebits)) & ((1u64 << ebits) - 1)
        };
        out |= e << (i * ebits);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Saturation, and the flag that records it
// ---------------------------------------------------------------------------

/// Where a result is clamped, and to what signedness.
///
/// The A64 narrowing families differ only in this and in how they read their
/// source: `SHRN` wraps, `SQSHRN` clamps to a signed range, and `SQSHRUN`
/// reads a *signed* source and clamps to an unsigned one. Naming the bound
/// rather than passing two booleans is what keeps `SQSHRUN` from being written
/// as "unsigned, but signed".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SatTo {
    /// No clamp: the low bits of the exact result, which is what `SHRN`,
    /// `XTN`, `SSHL` and `USHL` do.
    Wrap,
    /// Clamp to `-2^(N-1) ..= 2^(N-1)-1`.
    Signed,
    /// Clamp to `0 ..= 2^N-1`.
    Unsigned,
}

impl SatTo {
    /// Clamp the exact result `x` into an `esize`-wide element, reporting
    /// whether it was out of range.
    ///
    /// DDI 0487's `SatQ`, and the boolean is the whole reason every operation
    /// below returns a pair: it is what sets `FPSR.QC`, and a guest reads `QC`
    /// to learn that a lane it cannot otherwise see was clamped. Dropping the
    /// bit would leave the flag exactly as dead as it was before this group
    /// landed.
    #[must_use]
    pub const fn apply(self, x: i128, esize: u32) -> (u64, bool) {
        let bits = 8u32 << esize;
        match self {
            SatTo::Wrap => (trunc(x as u64, esize), false),
            SatTo::Signed => {
                let max = (1i128 << (bits - 1)) - 1;
                let min = -(1i128 << (bits - 1));
                if x > max {
                    (trunc(max as u64, esize), true)
                } else if x < min {
                    (trunc(min as u64, esize), true)
                } else {
                    (trunc(x as u64, esize), false)
                }
            }
            SatTo::Unsigned => {
                let max = (1i128 << bits) - 1;
                if x > max {
                    (trunc(max as u64, esize), true)
                } else if x < 0 {
                    (0, true)
                } else {
                    (trunc(x as u64, esize), false)
                }
            }
        }
    }
}

/// Read an `esize`-wide element as an unbounded integer.
///
/// `i128` rather than `i64` because that is what "unbounded" has to mean here:
/// the sum of two doublewords, and the doubled product of two words, both
/// leave 64 bits, and the value that does not fit is the whole subject of a
/// saturating operation.
#[inline]
#[must_use]
pub const fn value_of(x: u64, esize: u32, signed: bool) -> i128 {
    if signed {
        sext(x, esize) as i128
    } else {
        trunc(x, esize) as i128
    }
}

/// `SQADD`: a signed add, clamped.
#[inline]
#[must_use]
pub const fn sqadd(esize: u32, a: u64, b: u64) -> (u64, bool) {
    SatTo::Signed.apply(value_of(a, esize, true) + value_of(b, esize, true), esize)
}

/// `UQADD`: an unsigned add, clamped.
#[inline]
#[must_use]
pub const fn uqadd(esize: u32, a: u64, b: u64) -> (u64, bool) {
    SatTo::Unsigned.apply(value_of(a, esize, false) + value_of(b, esize, false), esize)
}

/// `SQSUB`: a signed subtract, clamped.
#[inline]
#[must_use]
pub const fn sqsub(esize: u32, a: u64, b: u64) -> (u64, bool) {
    SatTo::Signed.apply(value_of(a, esize, true) - value_of(b, esize, true), esize)
}

/// `UQSUB`: an unsigned subtract, clamped — and the clamp at zero is the whole
/// instruction, because an unsigned difference has nowhere else to go.
#[inline]
#[must_use]
pub const fn uqsub(esize: u32, a: u64, b: u64) -> (u64, bool) {
    SatTo::Unsigned.apply(value_of(a, esize, false) - value_of(b, esize, false), esize)
}

/// `SUQADD`: add an **unsigned** source to a **signed** accumulator, clamped
/// signed.
///
/// The two operands are read with different signednesses, which is why this is
/// not [`sqadd`] with its arguments swapped: `acc` is the destination
/// register, read as signed, and `x` is `Vn`, read as unsigned.
#[inline]
#[must_use]
pub const fn suqadd(esize: u32, acc: u64, x: u64) -> (u64, bool) {
    SatTo::Signed.apply(
        value_of(acc, esize, true) + value_of(x, esize, false),
        esize,
    )
}

/// `USQADD`: the mirror image — a **signed** source into an **unsigned**
/// accumulator, clamped unsigned.
#[inline]
#[must_use]
pub const fn usqadd(esize: u32, acc: u64, x: u64) -> (u64, bool) {
    SatTo::Unsigned.apply(
        value_of(acc, esize, false) + value_of(x, esize, true),
        esize,
    )
}

/// `SQABS`: absolute value, clamped.
///
/// It saturates at exactly one input — the most negative value, whose absolute
/// value is one past the widest positive one — and that input is the only
/// thing separating it from [`abs`].
#[inline]
#[must_use]
pub const fn sqabs(esize: u32, a: u64) -> (u64, bool) {
    let value = value_of(a, esize, true);
    let magnitude = if value < 0 { -value } else { value };
    SatTo::Signed.apply(magnitude, esize)
}

/// `SQNEG`: negate, clamped. Saturates at the same single input as [`sqabs`].
#[inline]
#[must_use]
pub const fn sqneg(esize: u32, a: u64) -> (u64, bool) {
    SatTo::Signed.apply(-value_of(a, esize, true), esize)
}

/// The shift-by-an-amount rule shared by eight instructions.
///
/// DDI 0487 states `SSHL`, `USHL`, `SRSHL`, `URSHL`, `SQSHL`, `UQSHL`,
/// `SQRSHL` and `UQRSHL` as one piece of pseudocode with three switches, and
/// they are one function here for the same reason: the rounding constant is
/// added to the *unbounded* value before the shift, and the saturation applies
/// to the *unbounded* result after it. Eight separate bodies is how the
/// rounding ends up on the wrong side of the shift.
///
/// A negative `amount` is a shift right, which can neither overflow nor lose
/// its sign, so the `to` bound only ever fires on a left shift.
#[must_use]
pub const fn shift_by(
    esize: u32,
    a: u64,
    amount: i32,
    signed: bool,
    rounding: bool,
    to: SatTo,
) -> (u64, bool) {
    let bits = 8i32 << esize;
    let value = value_of(a, esize, signed);
    if amount >= 0 {
        if value == 0 {
            return (0, false);
        }
        if amount >= bits {
            // Every significant bit has left the element, so the exact result
            // is out of range in whichever direction the value pointed.
            return match to {
                SatTo::Wrap => (0, false),
                _ => to.apply(if value > 0 { i128::MAX } else { i128::MIN }, esize),
            };
        }
        return to.apply(value << amount, esize);
    }
    // Clamped at 127 because a shift amount is a *signed byte* and can name
    // -128, where `1 << (sh - 1)` would leave `i128`. The answer is the same
    // at every amount past the element width: nothing survives the shift.
    let sh = if amount <= -127 {
        127u32
    } else {
        (-amount) as u32
    };
    let round = if rounding { 1i128 << (sh - 1) } else { 0 };
    to.apply((value + round) >> sh, esize)
}

/// The same, taking the amount from the low signed byte of a second operand —
/// which is how A64 spells it, whatever the element width.
#[inline]
#[must_use]
pub const fn shift_reg(
    esize: u32,
    a: u64,
    b: u64,
    signed: bool,
    rounding: bool,
    to: SatTo,
) -> (u64, bool) {
    let amount = ((b & 0xff) as u8) as i8 as i32;
    shift_by(esize, a, amount, signed, rounding, to)
}

/// `SHADD`/`UHADD`/`SRHADD`/`URHADD`/`SHSUB`/`UHSUB`: a sum or difference kept
/// at the element width by shifting it right one place rather than by
/// discarding the carry.
///
/// None of the six can leave the element's range, so **none of them touches
/// `FPSR.QC`** — which is why this returns a plain value while everything else
/// in this section returns a pair. `SRHADD`/`URHADD` are here for the
/// rounding, not for a saturation they do not do.
#[must_use]
pub const fn halve(
    esize: u32,
    a: u64,
    b: u64,
    signed: bool,
    rounding: bool,
    subtract: bool,
) -> u64 {
    let x = value_of(a, esize, signed);
    let y = value_of(b, esize, signed);
    let exact = if subtract {
        x - y
    } else {
        x + y + (rounding as i128)
    };
    trunc((exact >> 1) as u64, esize)
}

/// `ADDHN`/`RADDHN`/`SUBHN`/`RSUBHN`: a sum or difference of two elements
/// twice as wide as the result, of which only the **top** half is kept.
///
/// `esize` is the **destination** width, so the arithmetic happens at
/// `esize + 1` and the result is `sum<2N-1:N>` (DDI 0487, `ADDHN`'s operation
/// pseudocode).
///
/// # Why no `signed` parameter
///
/// Because there is nothing for one to select. The sum of two `2N`-bit
/// elements is the same bit pattern whether they are read as signed or
/// unsigned — two's complement addition is the same operation — and the top
/// `N` bits of that pattern are therefore the same too. The `U` bit of this
/// encoding group, which everywhere else in it means *unsigned*, is the
/// **rounding** bit here, which is the trap: an implementation that read `U`
/// the way its neighbours do would compute `ADDHN` for `RADDHN` and be wrong
/// by one half-ulp on exactly the inputs that round up.
///
/// It does not saturate — the top half of a sum cannot leave the destination's
/// range, by construction — so it returns a plain value and never touches
/// `FPSR.QC`.
#[must_use]
pub const fn add_narrow(esize: u32, a: u64, b: u64, rounding: bool, subtract: bool) -> u64 {
    let wide = esize + 1;
    let bits = 8u32 << esize;
    let sum = if subtract {
        sub(wide, a, b)
    } else {
        add(wide, a, b)
    };
    // The rounding constant is added at the *wide* width and is allowed to
    // wrap there, which is what makes `RADDHN` of two maximal elements the
    // architecture's answer rather than a widened one.
    let rounded = if rounding {
        add(wide, sum, 1u64 << (bits - 1))
    } else {
        sum
    };
    trunc(rounded >> bits, esize)
}

/// `SQDMULH`/`SQRDMULH`: the top half of a **doubled** signed product.
///
/// The doubling is what makes it saturate at all. `-2^(N-1)` times itself is
/// `2^(2N-2)`; doubling that gives `2^(2N-1)`, whose top half is `2^(N-1)` —
/// exactly one past the widest positive element. That single input pair is the
/// whole difference between this and a plain multiply-returning-high, and it is
/// the case a test has to contain.
#[must_use]
pub const fn sqdmulh(esize: u32, a: u64, b: u64, rounding: bool) -> (u64, bool) {
    let bits = 8u32 << esize;
    let doubled = 2 * value_of(a, esize, true) * value_of(b, esize, true);
    let product = if rounding {
        doubled + (1i128 << (bits - 1))
    } else {
        doubled
    };
    SatTo::Signed.apply(product >> bits, esize)
}

/// `SQDMULL`: a doubled signed product in an element twice as wide.
///
/// `esize` is the **source** width. The only input that saturates is the pair
/// of most-negative values, for the same reason as [`sqdmulh`].
#[inline]
#[must_use]
pub const fn sqdmull(esize: u32, a: u64, b: u64) -> (u64, bool) {
    SatTo::Signed.apply(
        2 * value_of(a, esize, true) * value_of(b, esize, true),
        esize + 1,
    )
}

/// The shift-right-and-narrow rule, from `SHRN` through `SQRSHRUN` — and the
/// extract-narrows, which are this at `shift == 0`.
///
/// `esize` is the **destination** width and the source is one width wider,
/// which is what "narrow" means here. `signed` says how the source is read and
/// `to` says how the destination is bounded; the two are independent because
/// `SQSHRUN` reads signed and writes unsigned.
#[must_use]
pub const fn shift_narrow(
    esize: u32,
    a: u64,
    shift: u32,
    signed: bool,
    rounding: bool,
    to: SatTo,
) -> (u64, bool) {
    let value = value_of(a, esize + 1, signed);
    let round = if rounding && shift > 0 {
        1i128 << (shift - 1)
    } else {
        0
    };
    to.apply((value + round) >> shift, esize)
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
