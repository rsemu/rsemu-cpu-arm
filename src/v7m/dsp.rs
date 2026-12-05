//! The SIMD and extension halves of the DSP (E) extension.
//!
//! These are pure functions on register values with no processor state
//! involved beyond the `GE` bits they hand back, which makes them the easiest
//! part of the core to test exhaustively — and the part where a sign error
//! is least likely to show up as anything but a wrong number much later.
//!
//! The parallel add/sub family is one operation with three axes: which lanes
//! (`8`, `16`, or one of the two exchanging arrangements), whether the lanes
//! are signed or unsigned, and whether results wrap, saturate or halve. That
//! is eighteen mnemonics from three enum values, which is why this is a
//! function of [`SimdMode`] and [`SimdShape`] rather than eighteen arms.
//!
//! # `GE` and who sets it
//!
//! Only the *wrapping* forms set the `GE` bits — `SADD16` does, `QADD16` and
//! `SHADD16` do not (DDI 0403 A7.7.135's "Operation" and its siblings). `GE`
//! then feeds `SEL`, and that pair is the whole reason the wrapping forms
//! exist: a saturating add has nowhere to report which lanes were greater.
//!
//! # Sources
//!
//! DDI 0403 A7.7's parallel-arithmetic pages (`SADD8`, `SADD16`, `SASX`,
//! `SSAX`, `SSUB8`, `SSUB16` and their `Q`, `SH`, `U`, `UQ` and `UH`
//! variants), and A7.7.184 onward for the extending moves. No emulator source
//! of any licence was consulted (`ROADMAP.md` §1).

use super::isa::{DualMulOp, ExtendOp, HalfMulOp, SatQOp, SimdMode, SimdShape};

/// One parallel add or subtract.
///
/// Returns the result and, for the forms that set them, the four `GE` bits.
#[must_use]
pub(super) fn simd(mode: SimdMode, shape: SimdShape, a: u32, b: u32) -> (u32, Option<u8>) {
    match shape {
        SimdShape::Add8 | SimdShape::Sub8 => simd8(mode, shape == SimdShape::Sub8, a, b),
        _ => simd16(mode, shape, a, b),
    }
}

/// The halfword lanes, including the two exchanging arrangements.
fn simd16(mode: SimdMode, shape: SimdShape, a: u32, b: u32) -> (u32, Option<u8>) {
    let unsigned = mode.is_unsigned();
    let a_lo = lane16(a, 0, unsigned);
    let a_hi = lane16(a, 1, unsigned);
    let (b_lo, b_hi) = match shape {
        // `ASX` and `SAX` cross `Rm`'s halves; which lane is added and which
        // subtracted is the difference between them.
        SimdShape::Asx | SimdShape::Sax => (lane16(b, 1, unsigned), lane16(b, 0, unsigned)),
        _ => (lane16(b, 0, unsigned), lane16(b, 1, unsigned)),
    };
    let (sub_lo, sub_hi) = match shape {
        SimdShape::Add16 => (false, false),
        SimdShape::Sub16 => (true, true),
        // `ASX`: subtract in the low lane, add in the high one.
        SimdShape::Asx => (true, false),
        // `SAX`: add in the low lane, subtract in the high one.
        _ => (false, true),
    };
    let (lo, ge_lo) = lane_op(mode, sub_lo, a_lo, b_lo, 16);
    let (hi, ge_hi) = lane_op(mode, sub_hi, a_hi, b_hi, 16);
    let result = ((lo as u32) & 0xffff) | (((hi as u32) & 0xffff) << 16);
    let ge = if mode.sets_ge() {
        // Each halfword sets two `GE` bits, so that `SEL` can pick halfwords
        // with the same instruction that picks bytes.
        Some((u8::from(ge_lo) * 0b0011) | (u8::from(ge_hi) * 0b1100))
    } else {
        None
    };
    (result, ge)
}

/// The byte lanes.
fn simd8(mode: SimdMode, sub: bool, a: u32, b: u32) -> (u32, Option<u8>) {
    let unsigned = mode.is_unsigned();
    let mut result = 0u32;
    let mut ge = 0u8;
    for k in 0..4 {
        let x = lane8(a, k, unsigned);
        let y = lane8(b, k, unsigned);
        let (v, g) = lane_op(mode, sub, x, y, 8);
        result |= ((v as u32) & 0xff) << (8 * k);
        if g {
            ge |= 1 << k;
        }
    }
    (result, if mode.sets_ge() { Some(ge) } else { None })
}

/// One lane's arithmetic, and whether its `GE` bit is set.
///
/// `GE` means "this lane's result is non-negative" for the signed forms and
/// "this lane did not borrow" — equivalently, "carried" for an add — for the
/// unsigned ones. Both readings are the same statement: the lane's true
/// mathematical result would not have needed the bit the width does not have.
fn lane_op(mode: SimdMode, sub: bool, a: i32, b: i32, width: u32) -> (i32, bool) {
    let raw = if sub { a - b } else { a + b };
    let ge = if mode.is_unsigned() {
        if sub { raw >= 0 } else { raw >= (1 << width) }
    } else {
        raw >= 0
    };
    let value = match mode {
        SimdMode::Signed | SimdMode::Unsigned => raw,
        SimdMode::SignedSat => {
            let max = (1i32 << (width - 1)) - 1;
            let min = -(1i32 << (width - 1));
            raw.clamp(min, max)
        }
        SimdMode::UnsignedSat => raw.clamp(0, (1i32 << width) - 1),
        // The halving forms are exact: the sum of two *n*-bit values needs
        // *n* + 1 bits, and the shift gives back exactly the lane width with
        // no rounding and no overflow.
        SimdMode::SignedHalve => raw >> 1,
        SimdMode::UnsignedHalve => ((raw as u32) >> 1) as i32,
    };
    (value, ge)
}

/// Lane `k` of a halfword-lane operand.
const fn lane16(value: u32, k: u32, unsigned: bool) -> i32 {
    let half = (value >> (16 * k)) as u16;
    if unsigned {
        half as i32
    } else {
        (half as i16) as i32
    }
}

/// Lane `k` of a byte-lane operand.
const fn lane8(value: u32, k: u32, unsigned: bool) -> i32 {
    let byte = (value >> (8 * k)) as u8;
    if unsigned {
        byte as i32
    } else {
        (byte as i8) as i32
    }
}

/// The extending moves' non-accumulating result (DDI 0403 A7.7.184 onward).
///
/// The rotate has already been applied by the caller, because it is part of
/// the addressing of the source rather than of the extension.
#[must_use]
pub(super) const fn extend(op: ExtendOp, rotated: u32) -> u32 {
    match op {
        ExtendOp::Sxtb => ((rotated as u8) as i8) as i32 as u32,
        ExtendOp::Sxth => ((rotated as u16) as i16) as i32 as u32,
        ExtendOp::Uxtb => rotated & 0xff,
        ExtendOp::Uxth => rotated & 0xffff,
        // The `16` forms extend *two* bytes into two halfwords, which is what
        // makes `UXTAB16` a parallel accumulate rather than a scalar one.
        ExtendOp::Sxtb16 => {
            let lo = ((rotated as u8) as i8) as i32 as u32 & 0xffff;
            let hi = (((rotated >> 16) as u8) as i8) as i32 as u32 & 0xffff;
            lo | (hi << 16)
        }
        ExtendOp::Uxtb16 => (rotated & 0xff) | ((rotated >> 16) & 0xff) << 16,
    }
}

/// The accumulating forms: `SXTAB` and friends.
///
/// The `16` variants accumulate each halfword separately and wrap within it,
/// which is why this is not simply `acc.wrapping_add(value)`.
#[must_use]
pub(super) const fn extend_accumulate(op: ExtendOp, acc: u32, value: u32) -> u32 {
    match op {
        ExtendOp::Sxtb16 | ExtendOp::Uxtb16 => {
            let lo = (acc as u16).wrapping_add(value as u16) as u32;
            let hi = ((acc >> 16) as u16).wrapping_add((value >> 16) as u16) as u32;
            lo | (hi << 16)
        }
        _ => acc.wrapping_add(value),
    }
}

// ---------------------------------------------------------------------------
// The rest of the extension, as functions of register values
// ---------------------------------------------------------------------------
//
// What the interpreter computes for each of the remaining DSP instructions,
// and `SSAT`/`USAT`, with the `Q` flag it would set returned rather than set:
// `exec` binds the results and the translated engines' helpers return them,
// so the two run one description.

/// Signed saturating add, and whether it saturated (which sets `Q`).
#[must_use]
pub(super) const fn q_add(a: i32, b: i32) -> (i32, bool) {
    match a.checked_add(b) {
        Some(v) => (v, false),
        None => (if a < 0 { i32::MIN } else { i32::MAX }, true),
    }
}

/// Signed saturating subtract, and whether it saturated.
#[must_use]
pub(super) const fn q_sub(a: i32, b: i32) -> (i32, bool) {
    match a.checked_sub(b) {
        Some(v) => (v, false),
        None => (if a < 0 { i32::MIN } else { i32::MAX }, true),
    }
}

/// `QADD`, `QSUB`, `QDADD`, `QDSUB` of `Rn`'s and `Rm`'s values.
///
/// The assembler syntax is `QADD Rd, Rm, Rn`, and it is `Rn` — the first
/// halfword's register field — that the `QD` forms double (DDI 0403
/// A7.7.129).
#[must_use]
pub(super) const fn saturating(op: SatQOp, n: u32, m: u32) -> (u32, bool) {
    let (n, m) = (n as i32, m as i32);
    let (v, q) = match op {
        SatQOp::Qadd => q_add(m, n),
        SatQOp::Qsub => q_sub(m, n),
        SatQOp::Qdadd => {
            let (doubled, q1) = q_add(n, n);
            let (v, q2) = q_add(m, doubled);
            (v, q1 | q2)
        }
        SatQOp::Qdsub => {
            let (doubled, q1) = q_add(n, n);
            let (v, q2) = q_sub(m, doubled);
            (v, q1 | q2)
        }
    };
    (v as u32, q)
}

/// Saturate to `bits` signed bits, reporting whether it clamped.
#[must_use]
pub(super) const fn sat_signed(value: i32, bits: u32) -> (i32, bool) {
    if bits >= 32 {
        return (value, false);
    }
    let max = (1i32 << (bits - 1)) - 1;
    let min = -(1i32 << (bits - 1));
    if value > max {
        (max, true)
    } else if value < min {
        (min, true)
    } else {
        (value, false)
    }
}

/// Saturate to `bits` unsigned bits, reporting whether it clamped.
#[must_use]
pub(super) const fn sat_unsigned(value: i32, bits: u32) -> (i32, bool) {
    let max = if bits >= 32 {
        u32::MAX as i32
    } else {
        ((1u32 << bits) - 1) as i32
    };
    if value > max {
        (max, true)
    } else if value < 0 {
        (0, true)
    } else {
        (value, false)
    }
}

/// `SSAT`/`USAT` of an already-shifted value, or `SSAT16`/`USAT16` of both
/// halfwords of `value`, to `imm` bits; and whether anything clamped.
#[must_use]
pub(super) const fn saturate(unsigned: bool, halves: bool, value: u32, imm: u8) -> (u32, bool) {
    let bits = imm as u32;
    if halves {
        let mut result = 0u32;
        let mut saturated = false;
        let mut k = 0;
        while k < 2 {
            let half = ((value >> (16 * k)) as u16 as i16) as i32;
            let (v, sat) = if unsigned {
                sat_unsigned(half, bits)
            } else {
                sat_signed(half, bits)
            };
            saturated |= sat;
            result |= ((v as u32) & 0xffff) << (16 * k);
            k += 1;
        }
        return (result, saturated);
    }
    let (v, sat) = if unsigned {
        sat_unsigned(value as i32, bits)
    } else {
        sat_signed(value as i32, bits)
    };
    (v as u32, sat)
}

/// The signed halfword of `value` the `x`/`y` bit selects.
#[must_use]
pub(super) const fn half_of(value: u32, top: bool) -> i32 {
    if top {
        ((value >> 16) as u16 as i16) as i32
    } else {
        (value as u16 as i16) as i32
    }
}

/// `SMULxy`, `SMLAxy`, `SMULWy`, `SMLAWy` and `SMLALxy` of `Rn`'s and `Rm`'s
/// values, with `a` the accumulator (`Ra`, or `RdLo` for `SMLALxy`) and `hi`
/// `RdHi`'s value, which only `SMLALxy` reads.
///
/// The result is the low word, or for `SMLALxy` the whole 64-bit
/// accumulation (`RdHi:RdLo`); the flag is whether the accumulate overflowed,
/// which sets `Q` — `SMLALxy` wraps and never does.
#[must_use]
pub(super) const fn half_multiply(
    op: HalfMulOp,
    n: u32,
    m: u32,
    a: u32,
    hi: u32,
    x: bool,
    y: bool,
) -> (u64, bool) {
    match op {
        HalfMulOp::Smul => {
            let p = half_of(n, x).wrapping_mul(half_of(m, y));
            (p as u32 as u64, false)
        }
        HalfMulOp::Smla => {
            let p = half_of(n, x).wrapping_mul(half_of(m, y));
            let acc = a as i32;
            (
                p.wrapping_add(acc) as u32 as u64,
                p.checked_add(acc).is_none(),
            )
        }
        HalfMulOp::Smulw => {
            let wide = (n as i32 as i64) * (half_of(m, y) as i64);
            ((wide >> 16) as u32 as u64, false)
        }
        HalfMulOp::Smlaw => {
            let wide = (n as i32 as i64) * (half_of(m, y) as i64);
            let p = (wide >> 16) as i32;
            let acc = a as i32;
            (
                p.wrapping_add(acc) as u32 as u64,
                p.checked_add(acc).is_none(),
            )
        }
        HalfMulOp::Smlal => {
            let p = (half_of(n, x) as i64) * (half_of(m, y) as i64);
            let acc = (((hi as u64) << 32) | a as u64) as i64;
            (acc.wrapping_add(p) as u64, false)
        }
    }
}

/// The dual and most-significant-word multiplies of `Rn`'s and `Rm`'s
/// values, with `a` the accumulator (`Ra`, or `RdLo` for the long forms) and
/// `hi` `RdHi`'s value, which only the long forms read.
///
/// The result is the low word, or for `SMLALD`/`SMLSLD` the whole 64-bit
/// accumulation; the flag is whether `Q` is set.
#[must_use]
pub(super) const fn dual_multiply(
    op: DualMulOp,
    n: u32,
    m: u32,
    a: u32,
    hi: u32,
    x: bool,
) -> (u64, bool) {
    // The `X` bit swaps `Rm`'s halves before the products are formed.
    let m = if x && !op.bit_is_round() {
        m.rotate_right(16)
    } else {
        m
    };
    let p0 = (n as u16 as i16) as i64 * (m as u16 as i16) as i64;
    let p1 = ((n >> 16) as u16 as i16) as i64 * ((m >> 16) as u16 as i16) as i64;
    match op {
        DualMulOp::Smuad | DualMulOp::Smlad => {
            let acc = if matches!(op, DualMulOp::Smlad) {
                a as i32 as i64
            } else {
                0
            };
            let sum = p0 + p1 + acc;
            (sum as u32 as u64, sum != sum as i32 as i64)
        }
        DualMulOp::Smusd | DualMulOp::Smlsd => {
            let acc = if matches!(op, DualMulOp::Smlsd) {
                a as i32 as i64
            } else {
                0
            };
            let diff = p0 - p1 + acc;
            (diff as u32 as u64, diff != diff as i32 as i64)
        }
        DualMulOp::Smmul | DualMulOp::Smmla | DualMulOp::Smmls => {
            let product = (n as i32 as i64) * (m as i32 as i64);
            let acc = match op {
                DualMulOp::Smmla | DualMulOp::Smmls => (a as i32 as i64) << 32,
                _ => 0,
            };
            // Wrapping, and meant: the pseudocode forms `(SInt(R[a]) << 32)
            // ± SInt(R[n]) * SInt(R[m])` in unbounded integers and keeps
            // `result<63:32>` (DDI 0403E.b A7.7.142, A7.7.143), so only the
            // low 64 bits matter — and an accumulator of `0x80000000` is
            // already `i64::MIN` before the product moves it.
            let total = if matches!(op, DualMulOp::Smmls) {
                acc.wrapping_sub(product)
            } else {
                acc.wrapping_add(product)
            };
            // The `R` bit rounds rather than truncating, by adding a half
            // before the shift (DDI 0403 A7.7.163).
            let total = if x {
                total.wrapping_add(0x8000_0000)
            } else {
                total
            };
            ((total >> 32) as u32 as u64, false)
        }
        DualMulOp::Smlald | DualMulOp::Smlsld => {
            let acc = (((hi as u64) << 32) | a as u64) as i64;
            let combined = if matches!(op, DualMulOp::Smlald) {
                p0 + p1
            } else {
                p0 - p1
            };
            (acc.wrapping_add(combined) as u64, false)
        }
    }
}

/// `SEL`: each byte from `a` where its `GE` bit is set, from `b` where not.
#[must_use]
pub(super) const fn select(ge: u8, a: u32, b: u32) -> u32 {
    let mut result = 0u32;
    let mut k = 0;
    while k < 4 {
        let src = if ge & (1 << k) != 0 { a } else { b };
        result |= src & (0xffu32 << (8 * k));
        k += 1;
    }
    result
}

/// `USAD8`/`USADA8`: the sum of the four bytes' absolute differences, onto
/// `acc`.
#[must_use]
pub(super) const fn usad(a: u32, b: u32, acc: u32) -> u32 {
    let mut sum = acc;
    let mut k = 0;
    while k < 4 {
        let x = (a >> (8 * k)) & 0xff;
        let y = (b >> (8 * k)) & 0xff;
        sum = sum.wrapping_add(x.abs_diff(y));
        k += 1;
    }
    sum
}
