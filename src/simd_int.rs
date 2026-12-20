//! Integer Advanced SIMD lane operations shared by AArch32 and AArch64.
//! `esize` encodes the width as 0, 1, 2, 3 for 8, 16, 32, 64 bits.
//! Arm DDI 0406C A7.4 and A8.8, DDI 0487 C7 and shared pseudocode.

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

/// Integer forms of AdvSIMDExpandImm. Both profiles use the same bit
/// patterns except at cmode=15, which has profile-specific FP rules.
pub(crate) const fn expand_int_imm(op: bool, cmode: u32, imm8: u32) -> Option<u64> {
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
            } else {
                return None;
            }
        }
    };
    Some(value)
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
