use super::*;

/// R. Avanzi, *The QARMA Block Cipher Family*, IACR Transactions on
/// Symmetric Cryptology 2017(1), appendix A.1, "QARMA-64 with M = Q = M4,2":
///
/// ```text
/// P = fb623599da6e8127       T = 477d469dec0b8762
/// w0 = 84be85ce9804e94b      k0 = ec2802d4e0a488e9
/// Using the S-Box σ2.
/// QARMA64_5
/// C = c003b93999b33765
/// ```
///
/// `ComputePAC` is QARMA64 with five rounds and σ2 (`PACSub`), the plaintext
/// being the pointer, the tweak the modifier, `w0` the key's high half
/// (`key0`) and `k0` its low half (`key1`). All 64 bits are compared, so this
/// pins every step of the transcription — the shuffles, the tweak schedule,
/// the round constants, `Alpha` and the `modk0` derivation alike.
#[test]
fn compute_pac_matches_the_qarma_papers_test_vector() {
    let p = 0xfb62_3599_da6e_8127;
    let t = 0x477d_469d_ec0b_8762;
    let w0 = 0x84be_85ce_9804_e94b;
    let k0 = 0xec28_02d4_e0a4_88e9;
    assert_eq!(compute_pac(p, t, w0, k0), 0xc003_b939_99b3_3765);
}

/// The same vector reached through `PACGA`'s arithmetic: the top half of the
/// code, the bottom half zero.
#[test]
fn pacga_keeps_the_top_half_of_the_code() {
    let key = PacKey::new(0x84be_85ce_9804_e94b, 0xec28_02d4_e0a4_88e9);
    assert_eq!(
        pacga(0xfb62_3599_da6e_8127, 0x477d_469d_ec0b_8762, key),
        0xc003_b939_0000_0000
    );
}

#[test]
fn the_inverse_tables_invert() {
    for i in 0..16usize {
        assert_eq!(INV_SUB[SUB[i] as usize] as usize, i);
        assert_eq!(INV_SHUFFLE[SHUFFLE[i] as usize] as usize, i);
    }
    let mut x = 0x0123_4567_89ab_cdefu64;
    for _ in 0..64 {
        assert_eq!(shuffle(shuffle(x, &SHUFFLE), &INV_SHUFFLE), x);
        assert_eq!(sub(sub(x, &SUB), &INV_SUB), x);
        assert_eq!(
            tweak(tweak(x, &TWEAK_SHUFFLE, false), &TWEAK_INV_SHUFFLE, true),
            x
        );
        // `PACMult` is the QARMA paper's involutory M4,2, which is why the
        // pseudocode uses the same function on both sides of the reflector.
        assert_eq!(mult(mult(x)), x);
        x = x.rotate_left(7).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// A Linux-shaped regime: 48-bit halves, `TBI0` set (user pointers keep a top
/// byte the hardware ignores), `TBI1` clear.
const LINUX_TCR: u64 = 16 | (16 << 16) | (1 << 37);

const KEY: PacKey = PacKey::new(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);

#[test]
fn a_signed_pointer_authenticates_back_to_itself_for_every_key() {
    let pointers = [
        0x0000_aaaa_bbbb_ccc0u64,
        0x0000_0000_0040_1000,
        0xffff_8000_1234_5678,
        0xffff_ffff_ffff_fff0,
    ];
    for tcr in [0, LINUX_TCR, LINUX_TCR | (1 << 38) | (1 << 51) | (1 << 52)] {
        for key in [Key::Ia, Key::Ib, Key::Da, Key::Db] {
            for ptr in pointers {
                let signed = add_pac(ptr, 0x42, KEY, key.is_data(), tcr);
                assert_ne!(
                    signed, ptr,
                    "{key:?} {ptr:#x} under {tcr:#x} gained no code"
                );
                assert_eq!(
                    signed & ((1 << 55) | 0xffff_ffff_ffff),
                    ptr & ((1 << 55) | 0xffff_ffff_ffff),
                    "signing touches only the PAC field"
                );
                assert_eq!(auth(signed, 0x42, KEY, key, tcr), Ok(ptr));
                assert_eq!(strip(signed, key.is_data(), tcr), ptr);
            }
        }
    }
}

#[test]
fn a_wrong_modifier_key_or_code_fails_with_the_keys_syndrome() {
    let ptr = 0x0000_7fff_dead_bee0;
    for key in [Key::Ia, Key::Ib, Key::Da, Key::Db] {
        let signed = add_pac(ptr, 7, KEY, key.is_data(), 0);
        let iss = key.fail_iss();
        assert_eq!(auth(signed, 8, KEY, key, 0), Err(iss), "modifier");
        let other = PacKey::new(KEY.hi, KEY.lo ^ 1);
        assert_eq!(auth(signed, 7, other, key, 0), Err(iss), "key");
        assert_eq!(auth(signed ^ (1 << 50), 7, KEY, key, 0), Err(iss), "code");
    }
    assert_eq!(Key::Ia.fail_iss(), 0b00);
    assert_eq!(Key::Ib.fail_iss(), 0b01);
    assert_eq!(Key::Da.fail_iss(), 0b10);
    assert_eq!(Key::Db.fail_iss(), 0b11);
}

#[test]
fn the_top_byte_is_in_the_field_only_without_tbi() {
    let ptr = 0x0000_1234_5678_9ab0;
    // TBI0 clear: the code may use bits 63:56 as well as 54:48.
    let full = add_pac(ptr, 0, KEY, true, 16);
    // TBI0 set: a data pointer keeps its top byte — here a tag.
    let tagged = ptr | (0x5a << 56);
    let signed = add_pac(tagged, 0, KEY, true, 16 | (1 << 37));
    assert_eq!(signed >> 56, 0x5a, "the tag survives signing");
    assert_eq!(auth(signed, 0, KEY, Key::Da, 16 | (1 << 37)), Ok(tagged));
    // ...and with TBID0 set as well, an *instruction* pointer is signed over
    // the top byte again while a data pointer still is not.
    let tcr = 16 | (1 << 37) | (1 << 51);
    assert!(effective_tbi(tcr, ptr, true));
    assert!(!effective_tbi(tcr, ptr, false));
    assert_eq!(add_pac(ptr, 0, KEY, false, tcr) >> 56, full >> 56);
}

#[test]
fn the_field_starts_at_64_minus_txsz_clamped_to_the_granules_range() {
    assert_eq!(bottom_pac_bit(0, false), 48, "TCR zero: clamped to 16");
    assert_eq!(bottom_pac_bit(25, false), 39);
    assert_eq!(bottom_pac_bit(25 << 16, true), 39);
    assert_eq!(bottom_pac_bit(63, false), 25, "clamped to 39");
    // A 39-bit address space leaves bits 54:39 for the code.
    let ptr = 0x0000_0000_7fff_fff0;
    let signed = add_pac(ptr, 0, KEY, true, 25);
    assert_eq!(signed & ((1 << 39) - 1), ptr);
    assert_ne!(signed >> 39, 0);
}

#[test]
fn bit_55_is_preserved_and_chooses_the_extension() {
    let high = 0xffff_0000_0000_1000;
    let signed = add_pac(high, 0, KEY, false, 0);
    assert_ne!(signed & (1 << 55), 0);
    assert_eq!(strip(signed, false, 0), high);
    // A FEAT_PAuth2 property: a non-canonical pointer signs to something that
    // authenticates back to *itself*, not to a pointer with a flipped bit.
    let odd = 0x0001_0000_0000_1000;
    let signed = add_pac(odd, 0, KEY, false, 0);
    assert_eq!(auth(signed, 0, KEY, Key::Ia, 0), Err(0));
    let back = signed ^ (add_pac(0x1000, 0, KEY, false, 0) ^ 0x1000);
    assert_eq!(back, odd);
}

#[test]
fn the_keys_round_trip_through_words() {
    let keys = PauthKeys {
        ia: PacKey::new(1, 2),
        ib: PacKey::new(3, 4),
        da: PacKey::new(5, 6),
        db: PacKey::new(7, 8),
        ga: PacKey::new(9, 10),
    };
    assert_eq!(keys.words(), [2, 1, 4, 3, 6, 5, 8, 7, 10, 9]);
    assert_eq!(PauthKeys::from_words(&keys.words()), keys);
}
