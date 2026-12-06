use super::*;

#[test]
fn modified_immediates_expand_as_the_manual_tabulates() {
    // DDI 0406C A6.3.2's table, one row each.
    assert_eq!(thumb_expand_imm(0x0ab), (0xab, None));
    assert_eq!(thumb_expand_imm(0x1ab), (0x00ab_00ab, None));
    assert_eq!(thumb_expand_imm(0x2ab), (0xab00_ab00, None));
    assert_eq!(thumb_expand_imm(0x3ab), (0xabab_abab, None));
    // `1:bcdefgh` rotated right by 8 is 0x8000_0000 plus the low bits.
    assert_eq!(thumb_expand_imm(0x400), (0x8000_0000, Some(true)));
    // Rotation 9 is odd — not an A32 immediate.
    assert_eq!(thumb_expand_imm(0x4ff), (0x7f80_0000, Some(false)));
    assert_eq!(thumb_expand_imm(0xfff), (0x0000_01fe, Some(false)));
}

#[test]
fn itstate_walks_a_block_and_ends_it() {
    // ITTE EQ: firstcond 0000, mask 0110 (T = 0, E = 1, then the stop bit).
    let mut it = ItState::from_it(0b0000, 0b0110);
    assert_eq!(ItState::mnemonic(0, 0b0110), "ITTE");
    let mut conds = alloc::vec::Vec::new();
    while it.in_block() {
        conds.push(it.cond());
        it = it.advance();
    }
    assert_eq!(conds, [0b0000, 0b0000, 0b0001]);
    assert_eq!(it, ItState::NONE);
    assert!(ItState::from_it(1, 0b1000).last_in_block());
}

#[test]
fn it_mnemonics_follow_the_condition_parity() {
    assert_eq!(ItState::mnemonic(0b0001, 0b1000), "IT");
    // NE is odd: a mask bit of 1 now means Then.
    assert_eq!(ItState::mnemonic(0b0001, 0b1100), "ITT");
    assert_eq!(ItState::mnemonic(0b0001, 0b0100), "ITE");
    assert_eq!(ItState::mnemonic(0b0000, 0b0001), "ITTTT");
    assert_eq!(ItState::mnemonic(0b0000, 0b1111), "ITEEE");
    assert_eq!(ItState::mnemonic(0b0000, 0b0111), "ITTEE");
    assert_eq!(ItState::mnemonic(0b0000, 0b0011), "ITTTE");
}
