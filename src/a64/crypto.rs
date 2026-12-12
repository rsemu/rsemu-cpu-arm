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
/// polynomials over GF(2), as wide as both together. Shared by the 8-bit and
/// 64-bit `PMULL`; the caller masks the operands to their width.
#[must_use]
pub(crate) fn clmul(a: u64, b: u64) -> u128 {
    let mut out = 0u128;
    for i in 0..64 {
        if (b >> i) & 1 != 0 {
            out ^= u128::from(a) << i;
        }
    }
    out
}

#[cfg(test)]
pub(super) mod tests;
