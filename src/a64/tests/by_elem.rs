//! The long and saturating multiplies by element: `SMLAL`/`UMLAL`,
//! `SMLSL`/`UMLSL`, `SMULL`/`UMULL`, `SQDMLAL`/`SQDMLSL`/`SQDMULL` (vector and
//! scalar) and `SQDMULH`/`SQRDMULH` (vector and scalar).
//!
//! Every word is `llvm-mc -triple=aarch64 -show-encoding`'s encoding of the
//! assembly beside it, not something derived from `isa.rs`'s masks. Every
//! expected result is worked by hand from the DDI 0487 C7.2 pseudocode of the
//! instruction it checks, and the comment shows the arithmetic.

use super::super::isa;
use super::*;

/// `umlal v6.2d, v28.2s, v0.s[0]` — the word a user-mode embedder's Alpine
/// `apk add` stopped on.
const UMLAL_2D: u32 = 0x2f80_2386;
/// `smlal2 v0.4s, v1.8h, v15.h[7]`.
const SMLAL2_4S: u32 = 0x4f7f_2820;
/// `smull v0.2d, v1.2s, v2.s[3]`.
const SMULL_2D: u32 = 0x0fa2_a820;
/// `umull2 v0.2d, v1.4s, v31.s[1]`.
const UMULL2_2D: u32 = 0x6fbf_a020;
/// `smlsl v0.4s, v1.4h, v2.h[5]`.
const SMLSL_4S: u32 = 0x0f52_6820;
/// `umlsl2 v0.2d, v1.4s, v2.s[2]`.
const UMLSL2_2D: u32 = 0x6f82_6820;
/// `sqdmull v0.4s, v1.4h, v2.h[1]`.
const SQDMULL_4S: u32 = 0x0f52_b020;
/// `sqdmlal2 v0.2d, v1.4s, v2.s[3]`.
const SQDMLAL2_2D: u32 = 0x4fa2_3820;
/// `sqdmlsl v0.4s, v1.4h, v2.h[0]`.
const SQDMLSL_4S: u32 = 0x0f42_7020;
/// `sqdmulh v0.8h, v1.8h, v2.h[6]`.
const SQDMULH_8H: u32 = 0x4f62_c820;
/// `sqrdmulh v0.4s, v1.4s, v17.s[2]`.
const SQRDMULH_4S: u32 = 0x4f91_d820;
/// `sqdmulh h0, h1, v2.h[7]`.
const SQDMULH_H: u32 = 0x5f72_c820;
/// `sqrdmulh s0, s1, v2.s[1]`.
const SQRDMULH_S: u32 = 0x5fa2_d020;
/// `sqdmull s0, h1, v2.h[2]`.
const SQDMULL_S: u32 = 0x5f62_b020;
/// `sqdmlal d0, s1, v2.s[3]`.
const SQDMLAL_D: u32 = 0x5fa2_3820;
/// `sqdmlsl s0, h1, v2.h[4]`.
const SQDMLSL_S: u32 = 0x5f42_7820;

/// `FPSR.QC`.
const QC: u64 = super::super::fp::fpsr::QC;

/// Pack lanes, lane 0 first, at a width of `bits`.
fn lanes(bits: u32, values: &[u64]) -> u128 {
    let mask = if bits == 64 {
        u128::from(u64::MAX)
    } else {
        (1u128 << bits) - 1
    };
    values.iter().enumerate().fold(0, |acc, (i, &v)| {
        acc | ((u128::from(v) & mask) << (i as u32 * bits))
    })
}

/// One instruction on a fresh FP-enabled core with `FPSR` cleared.
fn run(word: u32, regs: &[(u32, u128)]) -> Harness {
    let h = simd(&[word]);
    for &(n, value) in regs {
        h.cpu.set_v(n, value);
    }
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1, 0, "{word:08x} took an exception");
    h
}

fn qc(h: &Harness) -> bool {
    h.cpu.sysregs().fpsr & QC != 0
}

#[test]
fn the_by_element_long_and_saturating_encodings_disassemble_as_llvm_does() {
    let cases: &[(u32, &str)] = &[
        (UMLAL_2D, "umlal\tv6.2d, v28.2s, v0.s[0]"),
        (SMLAL2_4S, "smlal2\tv0.4s, v1.8h, v15.h[7]"),
        (SMULL_2D, "smull\tv0.2d, v1.2s, v2.s[3]"),
        (UMULL2_2D, "umull2\tv0.2d, v1.4s, v31.s[1]"),
        (SMLSL_4S, "smlsl\tv0.4s, v1.4h, v2.h[5]"),
        (UMLSL2_2D, "umlsl2\tv0.2d, v1.4s, v2.s[2]"),
        (SQDMULL_4S, "sqdmull\tv0.4s, v1.4h, v2.h[1]"),
        (SQDMLAL2_2D, "sqdmlal2\tv0.2d, v1.4s, v2.s[3]"),
        (SQDMLSL_4S, "sqdmlsl\tv0.4s, v1.4h, v2.h[0]"),
        (SQDMULH_8H, "sqdmulh\tv0.8h, v1.8h, v2.h[6]"),
        (SQRDMULH_4S, "sqrdmulh\tv0.4s, v1.4s, v17.s[2]"),
        (SQDMULH_H, "sqdmulh\th0, h1, v2.h[7]"),
        (SQRDMULH_S, "sqrdmulh\ts0, s1, v2.s[1]"),
        (SQDMULL_S, "sqdmull\ts0, h1, v2.h[2]"),
        (SQDMLAL_D, "sqdmlal\td0, s1, v2.s[3]"),
        (SQDMLSL_S, "sqdmlsl\ts0, h1, v2.h[4]"),
    ];
    for &(word, want) in cases {
        let insn = isa::decode(word, Features::ALL).expect("decodes");
        assert_eq!(insn.feat, isa::Feat::AdvSimd, "{want}");
        let text = super::super::disasm::disassemble(word, 0, Features::ALL).text;
        assert_eq!(text, want, "{word:08x}");
    }
}

/// `size` `0b00` and `0b11` are unallocated for every integer by-element
/// form: there is no byte or doubleword element to index.
#[test]
fn a_byte_or_doubleword_element_is_undefined() {
    for word in [
        UMLAL_2D,
        SMLAL2_4S,
        SQDMLAL2_2D,
        SQDMULH_8H,
        SQRDMULH_4S,
        SQDMULH_H,
        SQDMULL_S,
    ] {
        for size in [0u32, 3] {
            let w = (word & !(3 << 22)) | (size << 22);
            let h = simd(&[w]);
            h.steps(1);
            assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN, "{w:08x}");
            assert_ne!(h.cpu.sysregs().esr_el1, 0, "{w:08x} was refused");
        }
    }
}

/// The word that stopped `apk add`: unsigned, so `0xffff_ffff` squared is
/// `0xffff_fffe_0000_0001` rather than the signed `1`; `Q` clear, so the top
/// half of `V28` is never read; and `s[0]` of `V0`, not `s[1]`.
#[test]
fn umlal_by_element_is_unsigned_and_reads_the_lower_half() {
    let h = run(
        UMLAL_2D,
        &[
            (28, lanes(32, &[0xffff_ffff, 2, 0xdead_beef, 0xdead_beef])),
            (0, lanes(32, &[0xffff_ffff, 7, 7, 7])),
            (6, lanes(64, &[1, 10])),
        ],
    );
    // 1 + 0xffff_ffff² = 1 + 0xffff_fffe_0000_0001; 10 + 2 × 0xffff_ffff.
    assert_eq!(
        h.cpu.v(6),
        lanes(64, &[0xffff_fffe_0000_0002, 0x2_0000_0008])
    );
    assert!(!qc(&h), "a wrapping accumulate never sets QC");
}

/// `SMLAL2` reads the upper half of `Vn`, sign-extends both operands, takes
/// lane 7 of a register numbered with four bits, and wraps the accumulator.
#[test]
fn smlal2_by_element_reads_the_upper_half_signed_and_wraps() {
    let h = run(
        SMLAL2_4S,
        &[
            (
                1,
                lanes(
                    16,
                    &[0x1111, 0x1111, 0x1111, 0x1111, 0xfffe, 3, 0x7fff, 0x8000],
                ),
            ),
            (15, lanes(16, &[1, 1, 1, 1, 1, 1, 1, 0xfffd])),
            (0, lanes(32, &[100, 0xffff_ff9c, 0, 0x7fff_ffff])),
        ],
    );
    // -2×-3 = 6 → 106; 3×-3 = -9 → -109; 32767×-3 = -98301 → 0xfffe_8003;
    // -32768×-3 = 98304, and 0x7fff_ffff + 0x1_8000 wraps to 0x8001_7fff.
    assert_eq!(
        h.cpu.v(0),
        lanes(32, &[106, 0xffff_ff93, 0xfffe_8003, 0x8001_7fff])
    );
    assert!(!qc(&h));
}

#[test]
fn the_plain_long_multiplies_by_element() {
    // smull v0.2d, v1.2s, v2.s[3]: -2 × 0x4000_0000 and 3 × 0x4000_0000.
    let h = run(
        SMULL_2D,
        &[
            (1, lanes(32, &[0xffff_fffe, 3, 9, 9])),
            (2, lanes(32, &[5, 5, 5, 0x4000_0000])),
            (0, u128::MAX),
        ],
    );
    assert_eq!(h.cpu.v(0), lanes(64, &[0xffff_ffff_8000_0000, 0xc000_0000]));

    // umull2 v0.2d, v1.4s, v31.s[1]: the upper half, unsigned, lane 1 of V31
    // (`M` set makes it V31 rather than V15).
    let h = run(
        UMULL2_2D,
        &[
            (1, lanes(32, &[9, 9, 0xffff_ffff, 2])),
            (31, lanes(32, &[0, 0x8000_0000, 0, 0])),
            (15, lanes(32, &[3, 3, 3, 3])),
        ],
    );
    // 0xffff_ffff × 2^31 = 0x7fff_ffff_8000_0000; 2 × 2^31 = 2^32.
    assert_eq!(
        h.cpu.v(0),
        lanes(64, &[0x7fff_ffff_8000_0000, 0x1_0000_0000])
    );

    // smlsl v0.4s, v1.4h, v2.h[5]: acc - (signed product).
    let h = run(
        SMLSL_4S,
        &[
            (1, lanes(16, &[2, 0xffff, 0x8000, 0, 9, 9, 9, 9])),
            (2, lanes(16, &[0, 0, 0, 0, 0, 0xfff9, 0, 0])),
            (0, lanes(32, &[0, 0, 0, 0x8000_0000])),
        ],
    );
    // 0 - 2×-7 = 14; 0 - -1×-7 = -7; 0 - -32768×-7 = -229376 (0xfffc_8000);
    // 0x8000_0000 - 0 unchanged.
    assert_eq!(
        h.cpu.v(0),
        lanes(32, &[14, 0xffff_fff9, 0xfffc_8000, 0x8000_0000])
    );

    // umlsl2 v0.2d, v1.4s, v2.s[2]: unsigned, so 0 - 1×0xffff_ffff wraps.
    let h = run(
        UMLSL2_2D,
        &[
            (1, lanes(32, &[7, 7, 1, 0x10])),
            (2, lanes(32, &[0, 0, 0xffff_ffff, 0])),
            (0, lanes(64, &[0, 0x10_0000_0000])),
        ],
    );
    // 0 - 0xffff_ffff = 0xffff_ffff_0000_0001;
    // 0x10_0000_0000 - 0x10 × 0xffff_ffff = 0x10_0000_0000 - 0xf_ffff_fff0.
    assert_eq!(h.cpu.v(0), lanes(64, &[0xffff_ffff_0000_0001, 0x10]));
    assert!(!qc(&h));
}

/// `SQDMULL`'s only saturating input is the pair of most-negative values.
#[test]
fn sqdmull_by_element_saturates_only_the_most_negative_square() {
    let h = run(
        SQDMULL_4S,
        &[
            (1, lanes(16, &[0x8000, 0x7fff, 0xffff, 3, 9, 9, 9, 9])),
            (2, lanes(16, &[1, 0x8000, 1, 1, 1, 1, 1, 1])),
        ],
    );
    // 2×(-32768)² = 2^31 → 0x7fff_ffff, QC; 2×32767×-32768 = -0x7fff_0000;
    // 2×-1×-32768 = 0x1_0000; 2×3×-32768 = -0x3_0000.
    assert_eq!(
        h.cpu.v(0),
        lanes(32, &[0x7fff_ffff, 0x8001_0000, 0x1_0000, 0xfffd_0000])
    );
    assert!(qc(&h));
}

/// Two saturations in order: the doubled product clamps first, then the
/// accumulation clamps again. Either one alone sets `QC`.
#[test]
fn sqdmlal_and_sqdmlsl_by_element_clamp_twice() {
    // sqdmlal2 v0.2d, v1.4s, v2.s[3]: lane 0's product clamps.
    let h = run(
        SQDMLAL2_2D,
        &[
            (1, lanes(32, &[5, 5, 0x8000_0000, 2])),
            (2, lanes(32, &[0, 0, 0, 0x8000_0000])),
            (0, lanes(64, &[0, 0x7fff_ffff_ffff_fff0])),
        ],
    );
    // 2×(-2^31)² = 2^63 → 0x7fff_ffff_ffff_ffff, then 0 + that;
    // 0x7fff_ffff_ffff_fff0 + 2×2×-2^31 = 0x7fff_fffd_ffff_fff0.
    assert_eq!(
        h.cpu.v(0),
        lanes(64, &[0x7fff_ffff_ffff_ffff, 0x7fff_fffd_ffff_fff0])
    );
    assert!(qc(&h), "the product clamped");

    // sqdmlsl v0.4s, v1.4h, v2.h[0]: no product clamps, the accumulation does.
    let h = run(
        SQDMLSL_4S,
        &[
            (1, lanes(16, &[1, 0, 0x8000, 2, 9, 9, 9, 9])),
            (2, lanes(16, &[1, 0x7fff, 0x7fff, 0x7fff, 0, 0, 0, 0])),
            (0, lanes(32, &[0x8000_0000, 5, 0, 0x8000_0002])),
        ],
    );
    // -2^31 - 2 → -2^31; 5 - 0 = 5; 0 - 2×-32768 = 0x1_0000;
    // (-2^31 + 2) - 4 → -2^31.
    assert_eq!(
        h.cpu.v(0),
        lanes(32, &[0x8000_0000, 5, 0x1_0000, 0x8000_0000])
    );
    assert!(qc(&h), "the accumulation clamped");

    // And the same instruction with nothing clamped leaves QC alone.
    let h = run(
        SQDMLSL_4S,
        &[
            (1, lanes(16, &[1, 2, 3, 4, 0, 0, 0, 0])),
            (2, lanes(16, &[3, 0, 0, 0, 0, 0, 0, 0])),
            (0, lanes(32, &[100, 100, 100, 100])),
        ],
    );
    assert_eq!(h.cpu.v(0), lanes(32, &[94, 88, 82, 76]));
    assert!(!qc(&h));
}

#[test]
fn sqdmulh_by_element_takes_the_doubled_high_half() {
    // Index H:L:M = 1:1:0 = 6, and `Rm` is four bits: V2.
    let h = run(
        SQDMULH_8H,
        &[
            (
                1,
                lanes(16, &[0x8000, 0x4000, 1, 0xffff, 0x7fff, 0, 0x2000, 0xc000]),
            ),
            (2, lanes(16, &[1, 1, 1, 1, 1, 1, 0x8000, 1])),
        ],
    );
    // (2·a·-32768) >> 16 per lane; -32768² doubled is 2^31 → 2^15, clamped.
    assert_eq!(
        h.cpu.v(0),
        lanes(
            16,
            &[0x7fff, 0xc000, 0xffff, 0x0001, 0x8001, 0, 0xe000, 0x4000]
        )
    );
    assert!(qc(&h));
}

#[test]
fn sqrdmulh_by_element_rounds_half_up() {
    // H:L = 1:0 = lane 2; `M` set names V17. Every other lane of V17 is a
    // value that would give a different answer.
    let h = run(
        SQRDMULH_4S,
        &[
            (1, lanes(32, &[3, 0xffff_fffd, 0x7fff_ffff, 1])),
            (
                17,
                lanes(32, &[0x7fff_ffff, 0x7fff_ffff, 0x4000_0000, 0x7fff_ffff]),
            ),
        ],
    );
    // (2·a·2^30 + 2^31) >> 32: 1.5 → 2, -1.5 → -1, (2^31-1)/2 → 2^30, 0.5 → 1.
    assert_eq!(h.cpu.v(0), lanes(32, &[2, 0xffff_ffff, 0x4000_0000, 1]));
    assert!(!qc(&h), "nothing clamped");
}

#[test]
fn the_scalar_by_element_forms_write_one_lane_and_zero_the_rest() {
    // sqdmulh h0, h1, v2.h[7]: -32768 × -32768 clamps.
    let h = run(
        SQDMULH_H,
        &[
            (1, 0xffff_0000_ffff_0000_ffff_0000_ffff_8000),
            (2, lanes(16, &[1, 1, 1, 1, 1, 1, 1, 0x8000])),
            (0, u128::MAX),
        ],
    );
    assert_eq!(h.cpu.v(0), 0x7fff);
    assert!(qc(&h));

    // sqrdmulh s0, s1, v2.s[1]: (2·2^30·2^30 + 2^31) >> 32 = 2^29.
    let h = run(
        SQRDMULH_S,
        &[
            (1, 0x4000_0000),
            (2, lanes(32, &[9, 0x4000_0000, 9, 9])),
            (0, u128::MAX),
        ],
    );
    assert_eq!(h.cpu.v(0), 0x2000_0000);
    assert!(!qc(&h));

    // sqdmull s0, h1, v2.h[2]: the most-negative square clamps to a word.
    let h = run(
        SQDMULL_S,
        &[(1, 0x8000), (2, lanes(16, &[1, 1, 0x8000, 1, 1, 1, 1, 1]))],
    );
    assert_eq!(h.cpu.v(0), 0x7fff_ffff);
    assert!(qc(&h));

    // sqdmlal d0, s1, v2.s[3]: 100 + 2×3×-5 = 70, upper half of V0 zeroed.
    let h = run(
        SQDMLAL_D,
        &[
            (1, 3),
            (2, lanes(32, &[1, 1, 1, 0xffff_fffb])),
            (0, (u128::MAX << 64) | 100),
        ],
    );
    assert_eq!(h.cpu.v(0), 70);
    assert!(!qc(&h));

    // sqdmlsl s0, h1, v2.h[4]: -2^31 - 2×32767² clamps at -2^31.
    let h = run(
        SQDMLSL_S,
        &[
            (1, 0x7fff),
            (2, lanes(16, &[0, 0, 0, 0, 0x7fff, 0, 0, 0])),
            (0, 0x8000_0000),
        ],
    );
    assert_eq!(h.cpu.v(0), 0x8000_0000);
    assert!(qc(&h));
}

/// On a part without Advanced SIMD the whole group is `UNDEFINED`.
#[test]
fn the_by_element_forms_need_advanced_simd() {
    for word in [UMLAL_2D, SQDMULH_8H, SQDMLAL_D] {
        assert!(isa::decode(word, Features::NONE).is_none(), "{word:08x}");
    }
}
