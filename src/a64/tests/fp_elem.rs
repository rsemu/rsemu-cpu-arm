//! The Armv8.0 floating-point multiplies by element in their scalar forms —
//! `FMLA`, `FMLS`, `FMUL` — and `FMULX` in all five (vector, scalar, and by
//! element in both), at single and double precision.
//!
//! Every word is `llvm-mc -triple=aarch64 -show-encoding`'s encoding of the
//! assembly beside it. Every expected result is worked by hand from the
//! DDI 0487 C7.2 pseudocode of the instruction and the shared `FPMulX`,
//! `FPMul` and `FPMulAdd` functions, and the comment shows the arithmetic.

use super::super::fp::fpsr;
use super::super::isa;
use super::*;

/// `fmla s0, s1, v2.s[1]`.
const FMLA_S: u32 = 0x5fa2_1020;
/// `fmla d3, d4, v31.d[1]`.
const FMLA_D: u32 = 0x5fdf_1883;
/// `fmls s5, s6, v17.s[3]`.
const FMLS_S: u32 = 0x5fb1_58c5;
/// `fmls d7, d8, v9.d[0]`.
const FMLS_D: u32 = 0x5fc9_5107;
/// `fmul s10, s11, v12.s[2]`.
const FMUL_S: u32 = 0x5f8c_996a;
/// `fmul d13, d14, v15.d[1]`.
const FMUL_D: u32 = 0x5fcf_99cd;
/// `fmulx s16, s17, v18.s[0]`.
const FMULX_ELEM_S: u32 = 0x7f92_9230;
/// `fmulx d19, d20, v21.d[1]`.
const FMULX_ELEM_D: u32 = 0x7fd5_9a93;
/// `fmulx v0.2s, v1.2s, v2.s[3]`.
const FMULX_ELEM_2S: u32 = 0x2fa2_9820;
/// `fmulx v3.4s, v4.4s, v20.s[1]`.
const FMULX_ELEM_4S: u32 = 0x6fb4_9083;
/// `fmulx v5.2d, v6.2d, v7.d[1]`.
const FMULX_ELEM_2D: u32 = 0x6fc7_98c5;
/// `fmulx v0.2s, v1.2s, v2.2s`.
const FMULX_2S: u32 = 0x0e22_dc20;
/// `fmulx v3.4s, v4.4s, v5.4s`.
const FMULX_4S: u32 = 0x4e25_dc83;
/// `fmulx v6.2d, v7.2d, v8.2d`.
const FMULX_2D: u32 = 0x4e68_dce6;
/// `fmulx s9, s10, s11`.
const FMULX_S: u32 = 0x5e2b_dd49;
/// `fmulx d12, d13, d14`.
const FMULX_D: u32 = 0x5e6e_ddac;

const ONE_S: u64 = 0x3f80_0000;
const TWO_S: u64 = 0x4000_0000;
const INF_S: u64 = 0x7f80_0000;
const NEG_S: u64 = 0x8000_0000;
const ONE_D: u64 = 0x3ff0_0000_0000_0000;
const TWO_D: u64 = 0x4000_0000_0000_0000;
const INF_D: u64 = 0x7ff0_0000_0000_0000;
const NEG_D: u64 = 0x8000_0000_0000_0000;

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

/// One instruction on a fresh FP-enabled core with `FPCR` set to `fpcr`.
fn run_fpcr(word: u32, fpcr: u64, regs: &[(u32, u128)]) -> Harness {
    let h = simd(&[word]);
    let mut sys = h.cpu.sysregs();
    sys.fpcr = fpcr;
    h.cpu.set_sysregs(sys);
    for &(n, value) in regs {
        h.cpu.set_v(n, value);
    }
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1, 0, "{word:08x} took an exception");
    h
}

fn run(word: u32, regs: &[(u32, u128)]) -> Harness {
    run_fpcr(word, 0, regs)
}

fn fpsr_of(h: &Harness) -> u64 {
    h.cpu.sysregs().fpsr
}

#[test]
fn the_new_rows_disassemble_as_llvm_does() {
    let cases: &[(u32, &str)] = &[
        (FMLA_S, "fmla\ts0, s1, v2.s[1]"),
        (FMLA_D, "fmla\td3, d4, v31.d[1]"),
        (FMLS_S, "fmls\ts5, s6, v17.s[3]"),
        (FMLS_D, "fmls\td7, d8, v9.d[0]"),
        (FMUL_S, "fmul\ts10, s11, v12.s[2]"),
        (FMUL_D, "fmul\td13, d14, v15.d[1]"),
        (FMULX_ELEM_S, "fmulx\ts16, s17, v18.s[0]"),
        (FMULX_ELEM_D, "fmulx\td19, d20, v21.d[1]"),
        (FMULX_ELEM_2S, "fmulx\tv0.2s, v1.2s, v2.s[3]"),
        (FMULX_ELEM_4S, "fmulx\tv3.4s, v4.4s, v20.s[1]"),
        (FMULX_ELEM_2D, "fmulx\tv5.2d, v6.2d, v7.d[1]"),
        (FMULX_2S, "fmulx\tv0.2s, v1.2s, v2.2s"),
        (FMULX_4S, "fmulx\tv3.4s, v4.4s, v5.4s"),
        (FMULX_2D, "fmulx\tv6.2d, v7.2d, v8.2d"),
        (FMULX_S, "fmulx\ts9, s10, s11"),
        (FMULX_D, "fmulx\td12, d13, d14"),
    ];
    for &(word, want) in cases {
        let insn = isa::decode(word, Features::ALL).expect("decodes");
        assert_eq!(insn.feat, isa::Feat::AdvSimd, "{want}");
        assert!(!insn.is_extension(), "{want} is Armv8.0");
        let text = super::super::disasm::disassemble(word, 0, Features::ALL).text;
        assert_eq!(text, want, "{word:08x}");
        // Advanced SIMD is the whole requirement.
        assert!(isa::decode(word, Features::NONE).is_none(), "{want}");
    }
}

#[test]
fn the_scalar_multiplies_by_element_pick_their_lane_and_zero_the_rest() {
    // fmul s10, s11, v12.s[2]: 1.5 × 2.5 = 3.75 (0x40700000), and the
    // rest of V10 — all ones going in — is zero coming out.
    let h = run(
        FMUL_S,
        &[
            (10, u128::MAX),
            (11, 0x3fc0_0000),
            (12, lanes(32, &[ONE_S, ONE_S, 0x4020_0000, ONE_S])),
        ],
    );
    assert_eq!(h.cpu.v(10), 0x4070_0000);

    // fmul d13, d14, v15.d[1]: 3.0 × -0.5 = -1.5.
    let h = run(
        FMUL_D,
        &[
            (14, u128::from(0x4008_0000_0000_0000_u64)),
            (15, lanes(64, &[ONE_D, 0xbfe0_0000_0000_0000])),
        ],
    );
    assert_eq!(h.cpu.v(13), 0xbff8_0000_0000_0000);

    // fmla d3, d4, v31.d[1]: 1.0 + 2.0 × 3.0 = 7.0.
    let h = run(
        FMLA_D,
        &[
            (3, u128::from(ONE_D)),
            (4, u128::from(TWO_D)),
            (31, lanes(64, &[0, 0x4008_0000_0000_0000])),
        ],
    );
    assert_eq!(h.cpu.v(3), 0x401c_0000_0000_0000);

    // fmla s0, s1, v2.s[1]: 0.5 + 4.0 × 0.25 = 1.5, lane `H:L` = 0b01.
    let h = run(
        FMLA_S,
        &[
            (0, 0x3f00_0000),
            (1, 0x4080_0000),
            (2, lanes(32, &[TWO_S, 0x3e80_0000, TWO_S, TWO_S])),
        ],
    );
    assert_eq!(h.cpu.v(0), 0x3fc0_0000);

    // fmls s5, s6, v17.s[3]: 10.0 - 2.0 × 3.0 = 4.0.
    let h = run(
        FMLS_S,
        &[
            (5, 0x4120_0000),
            (6, TWO_S.into()),
            (17, lanes(32, &[ONE_S, ONE_S, ONE_S, 0x4040_0000])),
        ],
    );
    assert_eq!(h.cpu.v(5), 0x4080_0000);

    // fmls d7, d8, v9.d[0]: 1.0 - 0.5 × 4.0 = -1.0.
    let h = run(
        FMLS_D,
        &[
            (7, u128::from(ONE_D)),
            (8, u128::from(0x3fe0_0000_0000_0000_u64)),
            (9, lanes(64, &[0x4010_0000_0000_0000, ONE_D])),
        ],
    );
    assert_eq!(h.cpu.v(7), 0xbff0_0000_0000_0000);
}

#[test]
fn fmls_by_element_negates_before_it_fuses() {
    // `FPMulAdd(addend, FPNeg(element1), element2)`: one rounding, not a
    // product rounded and then subtracted. With 1 + 2^-23 squared, the
    // fused result keeps the 2^-46 a separate multiply would drop.
    //
    // (1 + 2^-23)^2 = 1 + 2^-22 + 2^-46; minus it from 1 + 2^-22 leaves
    // exactly -2^-46 (0xa8800000). A rounded product would be 1 + 2^-22 and
    // leave +0.
    let x: u64 = 0x3f80_0001;
    let h = run(
        FMLS_S,
        &[
            (5, 0x3f80_0002),
            (6, x.into()),
            (17, lanes(32, &[0, 0, 0, x])),
        ],
    );
    assert_eq!(h.cpu.v(5), 0xa880_0000);
}

#[test]
fn fmulx_is_two_where_fmul_is_the_default_nan() {
    // `FPMulX`: ∞ × 0 is `FPTwo(sign1 EOR sign2)` and raises nothing, where
    // `FPMul` makes the default NaN and raises Invalid Operation.
    // fmulx s16, s17, v18.s[0] with +0 × -∞: -2.0.
    let regs = [
        (17, 0),
        (18, lanes(32, &[0xff80_0000, ONE_S, ONE_S, ONE_S])),
    ];
    let h = run(FMULX_ELEM_S, &regs);
    assert_eq!(h.cpu.v(16), 0xc000_0000);
    assert_eq!(fpsr_of(&h), 0, "nothing raised");
    // The same operands through `fmul s16, s17, v18.s[0]` (U clear).
    let h = run(FMULX_ELEM_S & !(1 << 29), &regs);
    assert_eq!(h.cpu.v(16), 0x7fc0_0000);
    assert_eq!(fpsr_of(&h), fpsr::IOC);

    // fmulx d19, d20, v21.d[1] with -∞ × -0: +2.0.
    let h = run(
        FMULX_ELEM_D,
        &[
            (20, u128::from(0xfff0_0000_0000_0000_u64)),
            (21, lanes(64, &[ONE_D, NEG_D])),
        ],
    );
    assert_eq!(h.cpu.v(19), TWO_D.into());

    // And otherwise it is `FPMul`: 3.0 × 0.5 = 1.5.
    let h = run(
        FMULX_ELEM_D,
        &[
            (20, u128::from(0x4008_0000_0000_0000_u64)),
            (21, lanes(64, &[0, 0x3fe0_0000_0000_0000])),
        ],
    );
    assert_eq!(h.cpu.v(19), 0x3ff8_0000_0000_0000);
}

#[test]
fn fmulx_processes_nans_before_its_special_case() {
    // `FPProcessNaNs` comes first: a quiet NaN times zero is that NaN.
    let h = run(
        FMULX_ELEM_D,
        &[(20, u128::from(0x7ff8_0000_0000_0001_u64)), (21, 0)],
    );
    assert_eq!(h.cpu.v(19), 0x7ff8_0000_0000_0001);
    assert_eq!(fpsr_of(&h), 0);
    // A signalling one is quietened and raises Invalid Operation, even
    // against ∞.
    let h = run(FMULX_S, &[(10, 0x7f80_0001), (11, INF_S.into())]);
    assert_eq!(h.cpu.v(9), 0x7fc0_0001);
    assert_eq!(fpsr_of(&h), fpsr::IOC);
    // And under `FPCR.DN` the result is the default NaN.
    let h = run_fpcr(FMULX_S, 1 << 25, &[(10, 0x7fc0_0001), (11, 0)]);
    assert_eq!(h.cpu.v(9), 0x7fc0_0000);
}

#[test]
fn fmulx_sees_a_flushed_subnormal_as_the_zero_it_is() {
    // Under `FPCR.FZ`, `FPUnpack` makes a subnormal operand a zero and sets
    // `FPSR.IDC`; against ∞ that zero is the special case.
    let fz = 1 << 24;
    let h = run_fpcr(
        FMULX_ELEM_S,
        fz,
        &[(17, 0x0000_0001), (18, lanes(32, &[INF_S, 0, 0, 0]))],
    );
    assert_eq!(h.cpu.v(16), TWO_S.into());
    assert_eq!(fpsr_of(&h), fpsr::IDC);
    // Without it the subnormal is a number and the product is ∞.
    let h = run(
        FMULX_ELEM_S,
        &[(17, 0x0000_0001), (18, lanes(32, &[INF_S, 0, 0, 0]))],
    );
    assert_eq!(h.cpu.v(16), INF_S.into());
    assert_eq!(fpsr_of(&h), 0);
}

#[test]
fn fmulx_in_every_vector_and_scalar_form() {
    // fmulx v0.2s, v1.2s, v2.s[3]: [+0, 2.0] × +∞ = [2.0, +∞]; a 64-bit
    // result zeroes the top half of V0.
    let h = run(
        FMULX_ELEM_2S,
        &[
            (0, u128::MAX),
            (1, lanes(32, &[0, TWO_S, ONE_S, ONE_S])),
            (2, lanes(32, &[0, 0, 0, INF_S])),
        ],
    );
    assert_eq!(h.cpu.v(0), lanes(32, &[TWO_S, INF_S]));

    // fmulx v3.4s, v4.4s, v20.s[1]: [-0, 1.0, -∞, 3.0] × 0.5, lane `H:L` = 1
    // and `M` set, so V20.
    let h = run(
        FMULX_ELEM_4S,
        &[
            (4, lanes(32, &[NEG_S, ONE_S, 0xff80_0000, 0x4040_0000])),
            (20, lanes(32, &[INF_S, 0x3f00_0000, INF_S, INF_S])),
        ],
    );
    assert_eq!(
        h.cpu.v(3),
        lanes(32, &[NEG_S, 0x3f00_0000, 0xff80_0000, 0x3fc0_0000])
    );

    // fmulx v5.2d, v6.2d, v7.d[1]: [∞, 3.0] × -0 = [-2.0, -0].
    let h = run(
        FMULX_ELEM_2D,
        &[
            (6, lanes(64, &[INF_D, 0x4008_0000_0000_0000])),
            (7, lanes(64, &[ONE_D, NEG_D])),
        ],
    );
    assert_eq!(h.cpu.v(5), lanes(64, &[0xc000_0000_0000_0000, NEG_D]));

    // fmulx v0.2s, v1.2s, v2.2s: [-∞ × +0, 1.5 × 2.0] = [-2.0, 3.0].
    let h = run(
        FMULX_2S,
        &[
            (0, u128::MAX),
            (1, lanes(32, &[0xff80_0000, 0x3fc0_0000])),
            (2, lanes(32, &[0, TWO_S])),
        ],
    );
    assert_eq!(h.cpu.v(0), lanes(32, &[0xc000_0000, 0x4040_0000]));

    // fmulx v3.4s, v4.4s, v5.4s:
    //   0 × ∞ = 2.0; -∞ × 0 = -2.0; 1.5 × 2.0 = 3.0; 2.0 × -0.5 = -1.0.
    let h = run(
        FMULX_4S,
        &[
            (4, lanes(32, &[0, 0xff80_0000, 0x3fc0_0000, TWO_S])),
            (5, lanes(32, &[INF_S, 0, TWO_S, 0xbf00_0000])),
        ],
    );
    assert_eq!(
        h.cpu.v(3),
        lanes(32, &[TWO_S, 0xc000_0000, 0x4040_0000, 0xbf80_0000])
    );

    // fmulx v6.2d, v7.2d, v8.2d: -0 × -∞ = +2.0; 1.0 × 0.25 = 0.25.
    let h = run(
        FMULX_2D,
        &[
            (7, lanes(64, &[NEG_D, ONE_D])),
            (
                8,
                lanes(64, &[0xfff0_0000_0000_0000, 0x3fd0_0000_0000_0000]),
            ),
        ],
    );
    assert_eq!(h.cpu.v(6), lanes(64, &[TWO_D, 0x3fd0_0000_0000_0000]));

    // fmulx s9, s10, s11: ∞ × -0 = -2.0, and the rest of V9 is zero.
    let h = run(
        FMULX_S,
        &[(9, u128::MAX), (10, INF_S.into()), (11, NEG_S.into())],
    );
    assert_eq!(h.cpu.v(9), 0xc000_0000);

    // fmulx d12, d13, d14: 0 × ∞ = 2.0.
    let h = run(FMULX_D, &[(13, 0), (14, INF_D.into())]);
    assert_eq!(h.cpu.v(12), TWO_D.into());
    assert_eq!(fpsr_of(&h), 0);
}

#[test]
fn the_reserved_shapes_are_undefined() {
    for word in [
        // A double has two lanes to index with `H`; `L` set is `sz:L == 11`.
        FMLA_D | (1 << 21),
        FMULX_ELEM_D | (1 << 21),
        FMULX_ELEM_2D | (1 << 21),
        // `1D` is not an arrangement of the vector three-same form.
        FMULX_2D & !(1 << 30),
        FMULX_ELEM_2D & !(1 << 30),
    ] {
        let h = simd(&[word]);
        h.steps(1);
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN, "{word:08x}");
    }
}

#[test]
fn the_new_rows_trap_while_cpacr_disables_the_register_file() {
    // `CheckFPAdvSIMDEnabled64()`: these are SIMD&FP instructions and take
    // the `CPACR_EL1.FPEN` trap (EC 0x07) like the rest.
    for word in [FMUL_S, FMULX_ELEM_2S, FMULX_4S, FMULX_D] {
        let h = Harness::new(Config::neoverse_n1(), &[word]);
        h.steps(1);
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, 0x07, "{word:08x}");
    }
}
