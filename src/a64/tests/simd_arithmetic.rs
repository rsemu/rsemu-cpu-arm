//! DDI 0487 C7.2, Advanced SIMD. The words in the first table came from
//! single-stepping on Apple silicon (rsemu/rsemu#262). The others were
//! assembled with llvm-mc -triple aarch64 -mattr=+fullfp16.

use super::super::{disasm::disassemble, isa};
use super::*;

const REPORTED: &[(u32, &str)] = &[
    (0x7e6f_eda2, "facge\td2, d13, d15"),
    (0x2e36_9c76, "pmul\tv22.8b, v3.8b, v22.8b"),
    (0x0e68_7d30, "saba\tv16.4h, v9.4h, v8.4h"),
    (0x0ebe_504e, "sabal\tv14.2d, v2.2s, v30.2s"),
    (0x6e20_28a5, "uaddlp\tv5.8h, v5.16b"),
    (0x7f1b_fca8, "fcvtzu\th8, h5, #5"),
    (0x5f13_e4b5, "scvtf\th21, h5, #13"),
    (0x7f1a_e54d, "ucvtf\th13, h10, #6"),
];

#[test]
fn decode_and_print_the_reported_encodings() {
    for &(word, expected) in REPORTED {
        let actual = disassemble(word, 0, Features::ALL);
        assert_eq!(actual.text, expected, "{word:08x}");
        assert!(isa::decode(word, Features::NONE).is_none());
        let h = Harness::new(Config::max(), &[word]);
        h.steps(1);
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS, "{word:08x}");
    }
}

fn check(word: u32, initial: &[(u32, u128)], want: u128, fpsr: u64) {
    let h = Harness::new(Config::max(), &[word]);
    enable_fp(&h);
    let d = isa::rd(word);
    h.cpu.set_v(d, u128::MAX);
    for &(i, value) in initial {
        h.cpu.set_v(i, value);
    }
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "{word:08x}");
    assert_eq!(h.cpu.v(d), want, "{word:08x}");
    assert_eq!(h.cpu.sysregs().fpsr, fpsr, "{word:08x}");
}

#[test]
fn compare_absolute_scalar_values_and_signal_unordered() {
    // Equal magnitudes compare greater-or-equal even with different signs.
    check(
        0x7e6f_eda2,
        &[(13, 0xbff0_0000_0000_0000), (15, 0x3ff0_0000_0000_0000)],
        u128::from(u64::MAX),
        0,
    );
    check(0x7ea2_ec20, &[(1, 0xbf80_0000), (2, 0x3f80_0000)], 0, 0);
    check(
        0x7ea2_ec20,
        &[(1, 0xc000_0000), (2, 0x3f80_0000)],
        0xffff_ffff,
        0,
    );
    check(0x7ea2_ec20, &[(1, 0x7fc0_0000)], 0, 1);
}

#[test]
fn polynomial_products_are_truncated_per_byte() {
    // In GF(2), 3 * 3 is 5 and 0x80 * 2 has no low byte.
    check(
        0x2e36_9c76,
        &[(3, 0x0003_8003), (22, 0x0003_0203)],
        0x0005_0005,
        0,
    );
    check(
        0x6e22_9c20,
        &[(1, u128::MAX), (2, u128::MAX)],
        u128::from_le_bytes([0x55; 16]),
        0,
    );
}

#[test]
fn absolute_differences_accumulate_with_the_correct_width() {
    // Signed extremes differ by 65535. Adding one wraps in the narrow lane.
    check(
        0x0e68_7d30,
        &[(16, 1), (9, 0xffff_8000), (8, 0x0001_7fff)],
        0x0002_0000,
        0,
    );
    check(0x6e22_7c20, &[(0, 0x02), (1, 0xff)], 1, 0);
    // The widened magnitude is unsigned even when the sources are signed.
    check(
        0x0ebe_504e,
        &[(14, 1), (2, 0x8000_0000), (30, 0x7fff_ffff)],
        0x1_0000_0000,
        0,
    );
    check(0x6e22_5020, &[(0, 2), (1, (0xff << 64) | 0x45)], 257, 0);
    check(
        0x4e62_7020,
        &[(1, 0x8000 << 64), (2, 0x7fff << 64)],
        65535,
        0,
    );
    check(0x2ea2_7020, &[(1, 0xffff_ffff)], 0xffff_ffff, 0);
}

#[test]
fn pairwise_long_adds_read_both_sources_before_writing() {
    check(
        0x6e20_28a5,
        &[(5, (0x80ff << 112) | 0x0102_0408)],
        (0x017f << 112) | 0x0003_000c,
        0,
    );
    check(
        0x0ea0_2820,
        &[(1, 0x8000_0000_8000_0000)],
        0xffff_ffff_0000_0000,
        0,
    );
    check(0x0e60_6820, &[(0, 3), (1, 0xffff_fffe)], 0, 0);
    check(
        0x6ea0_6820,
        &[(0, u128::MAX), (1, 1 << 64)],
        u128::from(u64::MAX),
        0,
    );
}

#[test]
fn scalar_fixed_conversions_use_the_lane_width_and_clear_high_bits() {
    check(0x7f1b_fca8, &[(5, 0x3e00)], 48, 0); // 1.5 * 32
    check(0x5f13_e4b5, &[(5, 0xe000)], 0xbc00, 0); // -8192 / 8192
    check(0x7f1a_e54d, &[(10, 0x8000)], 0x6000, 0); // 32768 / 64
    check(0x5f10_fc20, &[(1, 0xb800)], 0x8000, 0);
    check(0x5f3f_fc20, &[(1, 0xbfa0_0000)], 0xffff_fffe, 0x10); // -2.5 truncates
    check(0x7f40_fc20, &[(1, 0x3fe0_0000_0000_0000)], 1 << 63, 0);
    check(0x5f40_e420, &[(1, 1 << 63)], 0xbfe0_0000_0000_0000, 0);
    check(0x7f20_e420, &[(1, 1 << 31)], 0x3f00_0000, 0);
}

#[test]
fn reserved_element_widths_and_missing_fp16_still_trap() {
    for word in [
        0x2e62_9c20, // PMUL with size=01
        0x4ee2_7c20, // SABA with size=11
        0x4ee2_5020, // SABAL2 with size=11
        0x6ee0_2820, // UADDLP with size=11
        0x5f08_e420, // SCVTF, byte
        0x7f00_fc20, // FCVTZU, immh=0
        0x7f1b_fca8,
        0x5f13_e4b5,
        0x7f1a_e54d,
    ] {
        let h = Harness::a53(&[word]);
        enable_fp(&h);
        h.steps(1);
        assert_ne!(h.cpu.pc(), 4, "{word:08x}");
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
    }
}
