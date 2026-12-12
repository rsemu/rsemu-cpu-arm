//! `FEAT_FlagM` and `FEAT_FlagM2`.

use super::*;

const CFINV: u32 = 0xd500_401f;
const XAFLAG: u32 = 0xd500_403f;
const AXFLAG: u32 = 0xd500_405f;
const fn rmif(rn: u32, lsb: u32, mask: u32) -> u32 {
    0xba00_0400 | (lsb << 15) | (rn << 5) | mask
}
const fn setf(sixteen: bool, rn: u32) -> u32 {
    0x3a00_080d | ((sixteen as u32) << 14) | (rn << 5)
}

/// Run `word` with the flags `nzcv` (a nibble) and `x1`, return the nibble.
fn flags_after(word: u32, nzcv: u32, x1: u64) -> u32 {
    let h = Harness::new(Config::max(), &[word]);
    let mut regs = h.cpu.sysregs();
    regs.nzcv = Nzcv::from_nibble(nzcv);
    h.cpu.set_sysregs(regs);
    h.cpu.set_x(1, x1);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "{word:08x} retired");
    h.flags().0 >> 28
}

#[test]
fn cfinv_inverts_only_the_carry() {
    for nzcv in 0..16 {
        assert_eq!(flags_after(CFINV, nzcv, 0), nzcv ^ 0b0010);
    }
}

#[test]
fn rmif_rotates_into_the_masked_flags() {
    // Bits 63:60 of x1 are 0b1010; rotated right by 60 they are the low
    // nibble. Only N and C (mask 0b1010) take theirs.
    let x = 0xa000_0000_0000_0000;
    assert_eq!(flags_after(rmif(1, 60, 0b1111), 0, x), 0b1010);
    assert_eq!(flags_after(rmif(1, 60, 0b1010), 0b0101, x), 0b1111);
    assert_eq!(flags_after(rmif(1, 60, 0), 0b0110, x), 0b0110);
    // A rotate that wraps: lsb 62 takes bits 1:0 and 63:62.
    assert_eq!(
        flags_after(rmif(1, 62, 0b1111), 0, 0x8000_0000_0000_0002),
        0b1010
    );
}

#[test]
fn setf_sets_n_z_and_v_from_the_low_bits_and_keeps_c() {
    // 0x80 as eight bits: negative, non-zero, and bit 8 (0) differs from
    // bit 7 (1), so V.
    assert_eq!(flags_after(setf(false, 1), 0b0010, 0x80), 0b1011);
    // 0x100: the low byte is zero, bit 8 set and bit 7 clear: Z and V.
    assert_eq!(flags_after(setf(false, 1), 0, 0x100), 0b0101);
    // 0x7f: none of them.
    assert_eq!(flags_after(setf(false, 1), 0b1101, 0x7f), 0b0000);
    // Sixteen bits: 0xffff8000 is a sign-extended negative halfword: N only.
    assert_eq!(flags_after(setf(true, 1), 0, 0xffff_8000), 0b1000);
    assert_eq!(flags_after(setf(true, 1), 0, 0x1_0000), 0b0101);
}

/// `AXFLAG` and `XAFLAG` are inverses on the four results of an `FCMP`
/// (DDI 0487 C6.2 "AXFLAG": less 0b1000, equal 0b0110, greater 0b0010,
/// unordered 0b0011), and each matches its pseudocode on all sixteen inputs.
#[test]
fn axflag_and_xaflag_translate_a_comparison_both_ways() {
    for nzcv in 0..16u32 {
        let (z, c, v) = (nzcv & 4 != 0, nzcv & 2 != 0, nzcv & 1 != 0);
        let ax = Nzcv::new(false, z || v, c && !v, false).0 >> 28;
        let xa = Nzcv::new(!c && !z, z && c, c || z, !c && z).0 >> 28;
        assert_eq!(flags_after(AXFLAG, nzcv, 0), ax, "AXFLAG {nzcv:04b}");
        assert_eq!(flags_after(XAFLAG, nzcv, 0), xa, "XAFLAG {nzcv:04b}");
    }
    for fcmp in [0b1000, 0b0110, 0b0010, 0b0011] {
        let external = flags_after(AXFLAG, fcmp, 0);
        assert_eq!(flags_after(XAFLAG, external, 0), fcmp, "{fcmp:04b}");
    }
}

#[test]
fn flag_manipulation_needs_its_feature() {
    let mut flagm_only = Config::max();
    flagm_only.features.flagm2 = false;
    for word in [CFINV, rmif(1, 0, 0), setf(false, 1), setf(true, 1)] {
        assert!(undefs_on(Config::neoverse_n1(), word), "{word:08x}");
        assert!(!undefs_on(flagm_only, word), "{word:08x}");
    }
    for word in [AXFLAG, XAFLAG] {
        assert!(undefs_on(flagm_only, word), "{word:08x}");
    }
    assert_eq!((Config::max().features.id_aa64isar0() >> 52) & 0xf, 2);
    assert_eq!((flagm_only.features.id_aa64isar0() >> 52) & 0xf, 1);
}
