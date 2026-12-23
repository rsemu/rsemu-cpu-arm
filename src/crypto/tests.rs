use super::*;

/// A big-endian hex string as the register value whose byte 0 is its first
/// byte — the order FIPS 197 and FIPS 180-4 print blocks in.
pub(crate) fn block(hex: &str) -> u128 {
    let mut b = [0u8; 16];
    for (i, out) in b.iter_mut().enumerate() {
        *out = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    u128::from_le_bytes(b)
}

/// FIPS 197 5.2, `KeyExpansion` for a 128-bit key: the eleven round keys.
pub(crate) fn expand_key_128(key: u128) -> [u128; 11] {
    let mut w = [[0u8; 4]; 44];
    let k = key.to_le_bytes();
    for i in 0..4 {
        w[i].copy_from_slice(&k[4 * i..4 * i + 4]);
    }
    let mut rcon = 1u8;
    for i in 4..44 {
        let mut t = w[i - 1];
        if i % 4 == 0 {
            t = [t[1], t[2], t[3], t[0]].map(|b| SBOX[b as usize]);
            t[0] ^= rcon;
            rcon = gmul(rcon, 2);
        }
        for j in 0..4 {
            w[i][j] = w[i - 4][j] ^ t[j];
        }
    }
    let mut out = [0u128; 11];
    for (r, rk) in out.iter_mut().enumerate() {
        let mut b = [0u8; 16];
        for c in 0..4 {
            b[4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c]);
        }
        *rk = u128::from_le_bytes(b);
    }
    out
}

#[test]
fn the_sbox_is_fips_197s() {
    // FIPS 197 figure 7: S(00) = 63, S(53) = ed, S(ff) = 16.
    assert_eq!(SBOX[0x00], 0x63);
    assert_eq!(SBOX[0x53], 0xed);
    assert_eq!(SBOX[0xff], 0x16);
    for x in 0..=255u8 {
        assert_eq!(INV_SBOX[SBOX[x as usize] as usize], x);
    }
}

#[test]
fn mix_columns_matches_fips_197s_worked_column() {
    // The column `db 13 53 45` mixes to `8e 4d a1 bc`, the example every
    // AES description repeats; the other three columns are the same.
    let v = block("db135345db135345db135345db135345");
    assert_eq!(
        aes_mix_columns(v),
        block("8e4da1bc8e4da1bc8e4da1bc8e4da1bc")
    );
    assert_eq!(aes_inv_mix_columns(aes_mix_columns(v)), v);
    let w = block("00112233445566778899aabbccddeeff");
    assert_eq!(aes_inv_shift_rows(aes_shift_rows(w)), w);
}

/// FIPS 197 appendix C.1, AES-128, composed exactly the way `AESE` and
/// `AESMC` compose: `AESE` is AddRoundKey, ShiftRows and SubBytes, so the
/// last round's key is added after it.
#[test]
fn aes_128_encrypts_and_decrypts_fips_197_c1() {
    let rk = expand_key_128(block("000102030405060708090a0b0c0d0e0f"));
    let plain = block("00112233445566778899aabbccddeeff");
    let mut s = plain;
    for k in &rk[..9] {
        s = aes_mix_columns(aes_sub_bytes(aes_shift_rows(s ^ k)));
    }
    s = aes_sub_bytes(aes_shift_rows(s ^ rk[9])) ^ rk[10];
    assert_eq!(s, block("69c4e0d86a7b0430d8cdb78070b4c55a"));

    // And back, with `AESD`'s order of InvShiftRows and InvSubBytes.
    let mut s2 = s ^ rk[10];
    for k in rk[1..10].iter().rev() {
        s2 = aes_inv_mix_columns(aes_inv_sub_bytes(aes_inv_shift_rows(s2)) ^ k);
    }
    s2 = aes_inv_sub_bytes(aes_inv_shift_rows(s2)) ^ rk[0];
    assert_eq!(s2, plain);
}

#[test]
fn clmul_is_carry_less() {
    // (x + 1)^2 = x^2 + 1 over GF(2), where an integer multiply would carry.
    assert_eq!(clmul::<64>(3, 3), 5);
    assert_eq!(clmul::<64>(u64::MAX, 1), u128::from(u64::MAX));
    assert_eq!(clmul::<64>(1 << 63, 1 << 63), 1 << 126);
}
