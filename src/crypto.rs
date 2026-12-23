//! The arithmetic behind the cryptographic extensions, as pure functions of
//! 128-bit register values.
//!
//! Each function here is one of DDI 0487's shared pseudocode functions
//! (J1.3, "shared/functions/crypto") or the body of one instruction's
//! `Operation`, written from the manual and from the standard the
//! instruction implements: FIPS 197 for AES, FIPS 180-4 for SHA-1, SHA-256
//! and SHA-512, FIPS 202 for the SHA-3 helpers, and NIST SP 800-38D's
//! description of the GHASH multiply for `PMULL`. Nothing here touches the
//! core: `exec::ext` reads the registers, calls these, and writes the
//! result, so the tests can pin the arithmetic against the standards'
//! vectors without a guest.
//!
//! A 128-bit value is a register: byte `i` is bits `8i+7:8i`, which is also
//! FIPS 197's byte `i` of the AES state (column `i / 4`, row `i % 4`).
//!
//! The A-profile AArch32 core executes the Armv8 subset of these -- AES,
//! SHA-1, SHA-256, the 64-bit polynomial multiply and the CRCs -- so a build
//! without the A64 core leaves the rest unused.

#![cfg_attr(not(feature = "cpu-arm-a64"), allow(dead_code))]

/// FIPS 197 figure 7, the AES S-box.
const SBOX: [u8; 256] = sbox();

/// FIPS 197 figure 14, the inverse S-box.
const INV_SBOX: [u8; 256] = inv_sbox();

/// Multiply in GF(2^8) modulo FIPS 197's `m(x) = x^8 + x^4 + x^3 + x + 1`.
const fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        let carry = a & 0x80 != 0;
        a <<= 1;
        if carry {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

/// FIPS 197 5.1.1: the multiplicative inverse in GF(2^8) (zero to itself),
/// then the affine transformation. Computed rather than typed in, so the
/// table cannot carry a transcription error.
///
/// The inverses come from powers of the generator `{03}`: if `x = 3^k` then
/// `x^-1 = 3^(255-k)`, which walks the field once instead of raising every
/// element to the 254th power.
const fn sbox() -> [u8; 256] {
    let mut exp = [0u8; 256];
    let mut log = [0u8; 256];
    let mut x = 1u8;
    let mut k = 0usize;
    while k < 255 {
        exp[k] = x;
        log[x as usize] = k as u8;
        x = gmul(x, 3);
        k += 1;
    }
    let mut table = [0u8; 256];
    let mut a = 0usize;
    while a < 256 {
        let inv = if a == 0 {
            0
        } else {
            exp[(255 - log[a] as usize) % 255]
        };
        table[a] = inv
            ^ inv.rotate_left(1)
            ^ inv.rotate_left(2)
            ^ inv.rotate_left(3)
            ^ inv.rotate_left(4)
            ^ 0x63;
        a += 1;
    }
    table
}

/// The S-box inverted.
const fn inv_sbox() -> [u8; 256] {
    let forward = sbox();
    let mut table = [0u8; 256];
    let mut x = 0usize;
    while x < 256 {
        table[forward[x] as usize] = x as u8;
        x += 1;
    }
    table
}

const fn bytes(v: u128) -> [u8; 16] {
    v.to_le_bytes()
}

const fn value(b: [u8; 16]) -> u128 {
    u128::from_le_bytes(b)
}

/// `AESSubBytes` (FIPS 197 5.1.1).
#[must_use]
pub(crate) fn aes_sub_bytes(v: u128) -> u128 {
    value(bytes(v).map(|b| SBOX[b as usize]))
}

/// `AESInvSubBytes` (FIPS 197 5.3.2).
#[must_use]
pub(crate) fn aes_inv_sub_bytes(v: u128) -> u128 {
    value(bytes(v).map(|b| INV_SBOX[b as usize]))
}

/// `AESShiftRows` (FIPS 197 5.1.2): row `r` rotates left by `r` columns,
/// so the byte at column `c` comes from column `c + r`.
#[must_use]
pub(crate) fn aes_shift_rows(v: u128) -> u128 {
    let b = bytes(v);
    let mut out = [0u8; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[r + 4 * c] = b[r + 4 * ((c + r) % 4)];
        }
    }
    value(out)
}

/// `AESInvShiftRows` (FIPS 197 5.3.1), the rotation the other way.
#[must_use]
pub(crate) fn aes_inv_shift_rows(v: u128) -> u128 {
    let b = bytes(v);
    let mut out = [0u8; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[r + 4 * ((c + r) % 4)] = b[r + 4 * c];
        }
    }
    value(out)
}

/// One column through a circulant matrix with first row `m`.
fn mix_column(col: [u8; 4], m: [u8; 4]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for (r, o) in out.iter_mut().enumerate() {
        for (k, &c) in col.iter().enumerate() {
            *o ^= gmul(m[(k + 4 - r) % 4], c);
        }
    }
    out
}

fn mix_columns_with(v: u128, m: [u8; 4]) -> u128 {
    let b = bytes(v);
    let mut out = [0u8; 16];
    for c in 0..4 {
        let col = [b[4 * c], b[4 * c + 1], b[4 * c + 2], b[4 * c + 3]];
        out[4 * c..4 * c + 4].copy_from_slice(&mix_column(col, m));
    }
    value(out)
}

/// `AESMixColumns` (FIPS 197 5.1.3): each column times `{02 03 01 01}`.
#[must_use]
pub(crate) fn aes_mix_columns(v: u128) -> u128 {
    mix_columns_with(v, [2, 3, 1, 1])
}

/// `AESInvMixColumns` (FIPS 197 5.3.3): each column times `{0e 0b 0d 09}`.
#[must_use]
pub(crate) fn aes_inv_mix_columns(v: u128) -> u128 {
    mix_columns_with(v, [0x0e, 0x0b, 0x0d, 0x09])
}

/// `PolynomialMult` (DDI 0487 J1.3): the carry-less product of two
/// polynomials over GF(2), as wide as both together. The caller supplies
/// byte lanes for `PMUL` and `PMULL`, or 64-bit lanes for `PMULL`.
#[must_use]
pub(crate) fn clmul<const BITS: u32>(a: u64, b: u64) -> u128 {
    let mut out = 0u128;
    for i in 0..BITS {
        if (b >> i) & 1 != 0 {
            out ^= u128::from(a) << i;
        }
    }
    out
}

/// Word `e` of a register.
#[inline]
const fn word(v: u128, e: u32) -> u32 {
    (v >> (32 * e)) as u32
}

/// A register from four words, word 0 lowest.
#[inline]
const fn words(w: [u32; 4]) -> u128 {
    (w[0] as u128) | ((w[1] as u128) << 32) | ((w[2] as u128) << 64) | ((w[3] as u128) << 96)
}

/// `SHAchoose` (DDI 0487 J1.3): FIPS 180-4's `Ch`.
#[inline]
const fn choose(x: u32, y: u32, z: u32) -> u32 {
    ((y ^ z) & x) ^ z
}

/// `SHAparity`: FIPS 180-4's `Parity`.
#[inline]
const fn parity(x: u32, y: u32, z: u32) -> u32 {
    x ^ y ^ z
}

/// `SHAmajority`: FIPS 180-4's `Maj`.
#[inline]
const fn majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

/// Which of FIPS 180-4's SHA-1 round functions `SHA1C`, `SHA1P` and `SHA1M`
/// apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sha1Fn {
    /// `SHA1C`: `Ch`, rounds 0 to 19.
    Choose,
    /// `SHA1P`: `Parity`, rounds 20 to 39 and 60 to 79.
    Parity,
    /// `SHA1M`: `Maj`, rounds 40 to 59.
    Majority,
}

/// `SHA1C`/`SHA1P`/`SHA1M` (DDI 0487 C7.2 "SHA1C"): four SHA-1 rounds.
///
/// `x` is `abcd` with `a` in word 0, `y` is `e`, and `w` the four schedule
/// words with the round constant already added. Each round adds into `y`
/// and then rotates the 160-bit `y:x` left by a word, which is how the five
/// working variables shift down without moving any of them by hand.
#[must_use]
pub(crate) fn sha1_hash(f: Sha1Fn, x: u128, y: u32, w: u128) -> u128 {
    let mut x = [word(x, 0), word(x, 1), word(x, 2), word(x, 3)];
    let mut y = y;
    for e in 0..4 {
        let t = match f {
            Sha1Fn::Choose => choose(x[1], x[2], x[3]),
            Sha1Fn::Parity => parity(x[1], x[2], x[3]),
            Sha1Fn::Majority => majority(x[1], x[2], x[3]),
        };
        y = y
            .wrapping_add(x[0].rotate_left(5))
            .wrapping_add(t)
            .wrapping_add(word(w, e));
        x[1] = x[1].rotate_left(30);
        // <Y, X> = ROL(Y:X, 32): the top word of X becomes Y, and Y the
        // bottom word of X.
        let top = x[3];
        x = [y, x[0], x[1], x[2]];
        y = top;
    }
    words(x)
}

/// `SHA1H`: the fixed rotate of `a` that becomes the next group's `e`.
#[must_use]
pub(crate) const fn sha1h(x: u32) -> u32 {
    x.rotate_left(30)
}

/// `SHA1SU0` (DDI 0487 C7.2): the first half of the SHA-1 schedule update.
#[must_use]
pub(crate) const fn sha1su0(d: u128, n: u128, m: u128) -> u128 {
    // `op2<63:0> : op1<127:64>`.
    let t = (n << 64) | (d >> 64);
    t ^ d ^ m
}

/// `SHA1SU1`: the second half, whose last word depends on the first, which
/// the architecture spells as the extra `ROL(T<31:0>, 2)`.
#[must_use]
pub(crate) const fn sha1su1(d: u128, n: u128) -> u128 {
    let t = d ^ (n >> 32);
    let mut r = [0u32; 4];
    let mut e = 0;
    while e < 4 {
        r[e] = word(t, e as u32).rotate_left(1);
        e += 1;
    }
    r[3] ^= word(t, 0).rotate_left(2);
    words(r)
}

/// `SHAhashSIGMA0`: FIPS 180-4's `Σ0` for SHA-256.
#[inline]
const fn sigma0_256(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

/// `SHAhashSIGMA1`: `Σ1`.
#[inline]
const fn sigma1_256(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

/// `SHA256hash` (DDI 0487 J1.3): four SHA-256 rounds over `x = abcd` and
/// `y = efgh`, `a` and `e` in word 0. `SHA256H` returns the new `abcd`
/// (`part1`) and `SHA256H2` the new `efgh`, which is why `SHA256H2` is
/// given the *old* `abcd`: both halves of one step are computed from the
/// same inputs.
#[must_use]
pub(crate) fn sha256_hash(x: u128, y: u128, w: u128, part1: bool) -> u128 {
    let mut x = [word(x, 0), word(x, 1), word(x, 2), word(x, 3)];
    let mut y = [word(y, 0), word(y, 1), word(y, 2), word(y, 3)];
    for e in 0..4 {
        let chs = choose(y[0], y[1], y[2]);
        let maj = majority(x[0], x[1], x[2]);
        let t = y[3]
            .wrapping_add(sigma1_256(y[0]))
            .wrapping_add(chs)
            .wrapping_add(word(w, e));
        x[3] = t.wrapping_add(x[3]);
        y[3] = t.wrapping_add(sigma0_256(x[0])).wrapping_add(maj);
        // <Y, X> = ROL(Y:X, 32) over 256 bits.
        let (xt, yt) = (x[3], y[3]);
        x = [yt, x[0], x[1], x[2]];
        y = [xt, y[0], y[1], y[2]];
    }
    words(if part1 { x } else { y })
}

/// `SHA256SU0` (DDI 0487 C7.2): `σ0` of the next four schedule words, added
/// to the current ones.
#[must_use]
pub(crate) const fn sha256su0(d: u128, n: u128) -> u128 {
    // `op2<31:0> : op1<127:32>`.
    let t = (n << 96) | (d >> 32);
    let mut r = [0u32; 4];
    let mut e = 0;
    while e < 4 {
        let elt = word(t, e as u32);
        let s = elt.rotate_right(7) ^ elt.rotate_right(18) ^ (elt >> 3);
        r[e] = s.wrapping_add(word(d, e as u32));
        e += 1;
    }
    words(r)
}

/// `SHA256SU1`: `σ1` and the `W[t-7]` term, finishing four schedule words.
/// The upper two depend on the lower two just computed.
#[must_use]
pub(crate) const fn sha256su1(d: u128, n: u128, m: u128) -> u128 {
    // `op3<31:0> : op2<127:32>` — the `W[t-7]` terms.
    let t0 = (m << 96) | (n >> 32);
    let mut r = [0u32; 4];
    let mut e = 0;
    while e < 4 {
        let elt = if e < 2 {
            word(m, 2 + e as u32)
        } else {
            r[e - 2]
        };
        let s = elt.rotate_right(17) ^ elt.rotate_right(19) ^ (elt >> 10);
        r[e] = s
            .wrapping_add(word(d, e as u32))
            .wrapping_add(word(t0, e as u32));
        e += 1;
    }
    words(r)
}

/// The two doublewords of a register, low first.
#[inline]
const fn dwords(v: u128) -> (u64, u64) {
    (v as u64, (v >> 64) as u64)
}

/// A register from two doublewords, low first.
#[inline]
const fn from_dwords(lo: u64, hi: u64) -> u128 {
    (lo as u128) | ((hi as u128) << 64)
}

/// FIPS 180-4's `Σ1` for SHA-512.
#[inline]
const fn sigma1_512(x: u64) -> u64 {
    x.rotate_right(14) ^ x.rotate_right(18) ^ x.rotate_right(41)
}

/// FIPS 180-4's `Σ0` for SHA-512.
#[inline]
const fn sigma0_512(x: u64) -> u64 {
    x.rotate_right(28) ^ x.rotate_right(34) ^ x.rotate_right(39)
}

/// `SHA512H` (DDI 0487 C7.2 "SHA512H"; the operation pseudocode of Arm's
/// A64 ISA XML): two rounds' `T1`, where `x = V[n]`, `y = V[m]` and
/// `w = V[d]`. The high half is the first round's and the low half the
/// second's, which already uses the first round's new `e`.
#[must_use]
pub(crate) const fn sha512h(w: u128, x: u128, y: u128) -> u128 {
    let (xl, xh) = dwords(x);
    let (yl, yh) = dwords(y);
    let (wl, wh) = dwords(w);
    let hi = ((yh & xl) ^ (!yh & xh))
        .wrapping_add(sigma1_512(yh))
        .wrapping_add(wh);
    let tmp = hi.wrapping_add(yl);
    let lo = ((tmp & yh) ^ (!tmp & xl))
        .wrapping_add(sigma1_512(tmp))
        .wrapping_add(wl);
    from_dwords(lo, hi)
}

/// `SHA512H2`: two rounds' new `a`, from `T1` in `w = V[d]`, `x = V[n]` and
/// `y = V[m]`.
#[must_use]
pub(crate) const fn sha512h2(w: u128, x: u128, y: u128) -> u128 {
    let (xl, _) = dwords(x);
    let (yl, yh) = dwords(y);
    let (wl, wh) = dwords(w);
    let hi = ((xl & yh) ^ (xl & yl) ^ (yh & yl))
        .wrapping_add(sigma0_512(yl))
        .wrapping_add(wh);
    let lo = ((hi & yl) ^ (hi & yh) ^ (yh & yl))
        .wrapping_add(sigma0_512(hi))
        .wrapping_add(wl);
    from_dwords(lo, hi)
}

/// FIPS 180-4's `σ0` for SHA-512.
#[inline]
const fn small_sigma0_512(x: u64) -> u64 {
    x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7)
}

/// FIPS 180-4's `σ1` for SHA-512.
#[inline]
const fn small_sigma1_512(x: u64) -> u64 {
    x.rotate_right(19) ^ x.rotate_right(61) ^ (x >> 6)
}

/// `SHA512SU0`: `w = V[d]`, `x = V[n]`.
#[must_use]
pub(crate) const fn sha512su0(w: u128, x: u128) -> u128 {
    let (wl, wh) = dwords(w);
    let (xl, _) = dwords(x);
    from_dwords(
        wl.wrapping_add(small_sigma0_512(wh)),
        wh.wrapping_add(small_sigma0_512(xl)),
    )
}

/// `SHA512SU1`: `w = V[d]`, `x = V[n]`, `y = V[m]`.
#[must_use]
pub(crate) const fn sha512su1(w: u128, x: u128, y: u128) -> u128 {
    let (wl, wh) = dwords(w);
    let (xl, xh) = dwords(x);
    let (yl, yh) = dwords(y);
    from_dwords(
        wl.wrapping_add(small_sigma1_512(xl)).wrapping_add(yl),
        wh.wrapping_add(small_sigma1_512(xh)).wrapping_add(yh),
    )
}

/// `RAX1`: `Vn EOR (ROL(Vm<127:64>, 1) : ROL(Vm<63:0>, 1))`, Keccak's
/// θ step for two lanes.
#[must_use]
pub(crate) const fn rax1(n: u128, m: u128) -> u128 {
    let (ml, mh) = dwords(m);
    n ^ from_dwords(ml.rotate_left(1), mh.rotate_left(1))
}

/// `XAR`: each doubleword of `Vn EOR Vm` rotated right by `imm6`.
#[must_use]
pub(crate) const fn xar(n: u128, m: u128, imm6: u32) -> u128 {
    let (l, h) = dwords(n ^ m);
    from_dwords(l.rotate_right(imm6), h.rotate_right(imm6))
}

/// The reflected CRC-32 the `CRC32`/`CRC32C` instructions compute.
///
/// DDI 0487 defines these as a bit-reversed accumulator and value fed through
/// `Poly32Mod2` and reversed again; that is exactly the table-free reflected
/// algorithm below, with the polynomial in its reversed form and no pre- or
/// post-inversion — which is why an Arm `CRC32W` of a buffer is not the same
/// number as a zlib `crc32` of it unless the caller inverts at both ends.
#[must_use]
pub(crate) fn crc32(acc: u32, value: u64, bytes: u32, castagnoli: bool) -> u32 {
    let poly: u32 = if castagnoli { 0x82f6_3b78 } else { 0xedb8_8320 };
    let mut crc = acc;
    for i in 0..bytes {
        crc ^= ((value >> (8 * i)) & 0xff) as u32;
        for _ in 0..8 {
            // Branchless, and the mask is the whole trick: subtracting the low
            // bit gives all-ones when it was set.
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (poly & mask);
        }
    }
    crc
}

#[cfg(test)]
pub(crate) mod tests;
