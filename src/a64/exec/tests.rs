use crate::crypto::crc32;

/// Checked against a constant nobody can fudge: `zlib`'s CRC-32 of a
/// single zero byte is `0xd202ef8d`, and zlib inverts at both ends while
/// the Arm instruction does not — so the instruction's answer from an
/// all-ones accumulator is that value inverted.
#[test]
fn crc32_is_the_reflected_polynomial() {
    assert_eq!(crc32(0, 0, 1, false), 0);
    assert_eq!(crc32(0xffff_ffff, 0, 1, false), !0xd202_ef8du32);
    // CRC32C uses the Castagnoli polynomial and gives a different answer
    // for the same input, which is the point of having both.
    assert_ne!(crc32(0xffff_ffff, 0, 1, true), !0xd202_ef8du32);
}
