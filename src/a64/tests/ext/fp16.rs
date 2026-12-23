//! `FEAT_FP16`, `FEAT_FHM` and `FEAT_BF16`, and `FPCR.AHP`/`FZ16`.
//!
//! Every expected value is worked by hand from DDI 0487's shared pseudocode
//! (`FPRoundBase`, `FPUnpackBase`, `FPConvert`, `FPRecipEstimate`,
//! `FPRSqrtEstimate`, `FPRecpX`, `FPMulX`, `FPRecipStepFused`,
//! `FPRSqrtStepFused`, `FPMulAddH`, `BFDotAdd`, `BFRound`, `FPConvertBF`)
//! and IEEE 754-2008's binary16 (§3.6: bias 15, ten fraction bits) — the
//! comment beside each case says how. Half-precision values are written as
//! encodings because there is no host binary16 type to write them with.

use super::*;

const IOC: u64 = 1 << 0;
const DZC: u64 = 1 << 1;
const OFC: u64 = 1 << 2;
const UFC: u64 = 1 << 3;
const IXC: u64 = 1 << 4;
const IDC: u64 = 1 << 7;

const FZ: u64 = 1 << 24;
const DN: u64 = 1 << 25;
const AHP: u64 = 1 << 26;
const FZ16: u64 = 1 << 19;
const RP: u64 = 1 << 22;
const RZ: u64 = 3 << 22;

// binary16 landmarks.
const ONE: u64 = 0x3c00;
const TWO: u64 = 0x4000;
const HALF: u64 = 0x3800;
const INF: u64 = 0x7c00;
const MAX: u64 = 0x7bff;
const MIN_NORMAL: u64 = 0x0400;

/// Run `program` on a part from `cfg` with `FPCR` set, after `setup` loaded
/// the registers, and return the core for inspection.
fn run(cfg: Config, program: &[u32], fpcr: u64, setup: impl FnOnce(&Harness)) -> Harness {
    let h = fp_core(cfg, program);
    let mut regs = h.cpu.sysregs();
    regs.fpcr = fpcr;
    h.cpu.set_sysregs(regs);
    setup(&h);
    h.steps(program.len());
    h
}

fn fpsr(h: &Harness) -> u64 {
    h.cpu.sysregs().fpsr & 0x9f
}

/// One scalar half-precision operation `word` on `H1` (and `H2`, `H3`),
/// result in `H0`: `(H0 whole, FPSR)`.
fn scalar(word: u32, fpcr: u64, ops: &[u64]) -> (u128, u64) {
    let h = run(Config::max(), &[word], fpcr, |h| {
        h.cpu.set_v(0, u128::MAX);
        for (i, v) in ops.iter().enumerate() {
            h.cpu.set_v(1 + i as u32, u128::from(*v));
        }
    });
    (h.cpu.v(0), fpsr(&h))
}

// -- encoders (DDI 0487 C4.1) -------------------------------------------------

/// Scalar FP two-source with `ftype` 0b11: `opcode` 0 `FMUL`, 1 `FDIV`, 2
/// `FADD`, 3 `FSUB`.
const fn fp2_h(opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x1ee0_0800 | (rm << 16) | (opcode << 12) | (rn << 5) | rd
}
/// `FMADD Hd, Hn, Hm, Ha`.
const fn fmadd_h(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x1fc0_0000 | (rm << 16) | (ra << 10) | (rn << 5) | rd
}
/// `FCVT`: `ftype` and `opc` are the source and destination `ptype`s.
const fn fcvt(ftype: u32, opc: u32, rd: u32, rn: u32) -> u32 {
    0x1e22_4000 | (ftype << 22) | (opc << 15) | (rn << 5) | rd
}
const H_PTYPE: u32 = 3;
const S_PTYPE: u32 = 0;

#[test]
fn half_precision_arithmetic_rounds_as_binary16_does() {
    // 1 + 2^-11 is the halfway point to the next half above 1: ties to even
    // keeps 1.0 and says inexact; toward +infinity takes 1 + 2^-10.
    let tie = 0x1000; // 2^-11
    assert_eq!(scalar(fp2_h(2, 0, 1, 2), 0, &[ONE, tie]), (ONE.into(), IXC));
    assert_eq!(
        scalar(fp2_h(2, 0, 1, 2), RP, &[ONE, tie]),
        (0x3c01, IXC),
        "and the rest of Q0 is cleared"
    );
    // 65504 + 16 = 65520, halfway to 2^16: overflows to infinity at nearest
    // (`FPRoundBase`: biased_exp >= 2^E - 1), and to the largest finite
    // value toward zero, both with Overflow and Inexact.
    assert_eq!(
        scalar(fp2_h(2, 0, 1, 2), 0, &[MAX, 0x4c00]),
        (INF.into(), OFC | IXC)
    );
    // Toward zero, 65520 is not an overflow at all: the truncated
    // significand stays in the top binade. 65504 + 65504 is one.
    assert_eq!(
        scalar(fp2_h(2, 0, 1, 2), RZ, &[MAX, 0x4c00]),
        (MAX.into(), IXC)
    );
    assert_eq!(
        scalar(fp2_h(2, 0, 1, 2), RZ, &[MAX, MAX]),
        (MAX.into(), OFC | IXC)
    );
    // 1/0 is infinity with Divide by Zero.
    assert_eq!(scalar(fp2_h(1, 0, 1, 2), 0, &[ONE, 0]), (INF.into(), DZC));
}

#[test]
fn half_precision_subnormals_are_exact_unless_fz16_flushes_them() {
    // 2^-14 x 0.5 = 2^-15, the subnormal 0x0200: exact, so no Underflow.
    assert_eq!(
        scalar(fp2_h(0, 0, 1, 2), 0, &[MIN_NORMAL, HALF]),
        (0x0200, 0)
    );
    // `FZ` is single and double precision's: it does not reach a half.
    assert_eq!(
        scalar(fp2_h(0, 0, 1, 2), FZ, &[MIN_NORMAL, HALF]),
        (0x0200, 0)
    );
    // `FZ16` flushes the tiny result to zero with Underflow alone
    // (`FPRoundBase`, "fpcr.FZ16 == '1' && N == 16").
    assert_eq!(
        scalar(fp2_h(0, 0, 1, 2), FZ16, &[MIN_NORMAL, HALF]),
        (0, UFC)
    );
    // A subnormal *operand* under `FZ16` is a zero, and — unlike `FZ` —
    // `FPUnpackBase`'s N == 16 branch raises no Input Denormal for it.
    assert_eq!(scalar(fp2_h(2, 0, 1, 2), 0, &[0x0001, 0]), (0x0001, 0));
    assert_eq!(scalar(fp2_h(2, 0, 1, 2), FZ16, &[0x0001, 0]), (0, 0));
    // 2^-24 x 0.5 = 2^-25, halfway between zero and the smallest
    // subnormal: ties to even gives zero, tiny and inexact.
    assert_eq!(
        scalar(fp2_h(0, 0, 1, 2), 0, &[0x0001, HALF]),
        (0, UFC | IXC)
    );
}

#[test]
fn half_precision_nans_follow_fpcr_dn() {
    // A quiet NaN propagates with its payload; `DN` replaces it.
    assert_eq!(scalar(fp2_h(2, 0, 1, 2), 0, &[0x7e01, ONE]), (0x7e01, 0));
    assert_eq!(scalar(fp2_h(2, 0, 1, 2), DN, &[0x7e01, ONE]), (0x7e00, 0));
    // A signaling NaN comes back quiet and raises Invalid Operation, and
    // beats a quiet NaN in the other operand (`FPProcessNaNs`).
    assert_eq!(
        scalar(fp2_h(2, 0, 1, 2), 0, &[0xfe02, 0x7c01]),
        (0x7e01, IOC)
    );
    // inf - inf is the default NaN.
    assert_eq!(scalar(fp2_h(3, 0, 1, 2), 0, &[INF, INF]), (0x7e00, IOC));
}

#[test]
fn half_precision_fmadd_rounds_once() {
    // (1 + 2^-10) x (1 - 2^-10) = 1 - 2^-20, which on its own rounds to
    // 1.0 in binary16. Fused with an addend of -1 the result is the exact
    // -2^-20, the subnormal 16 x 2^-24; unfused it would be zero.
    let (v, f) = scalar(fmadd_h(0, 1, 2, 3), 0, &[0x3c01, 0x3bfe, 0xbc00]);
    assert_eq!(v, 0x8010);
    assert_eq!(f, 0, "exact, so neither Inexact nor Underflow");
}

#[test]
fn half_precision_converts_to_and_from_integers() {
    // `FCVTZS W0, H1`, `FCVTAS`, `FCVTNS`, `FCVTZU`: rmode and opcode.
    let to_int = |rmode: u32, opcode: u32, x: u64| {
        let word = 0x1ee0_0000 | (rmode << 19) | (opcode << 16) | (1 << 5);
        let h = run(Config::max(), &[word], 0, |h| h.cpu.set_v(1, u128::from(x)));
        (h.cpu.x(0), fpsr(&h))
    };
    let m2_5 = 0xc100; // -2.5
    assert_eq!(to_int(3, 0, m2_5), (0xffff_fffe, IXC), "FCVTZS: -2");
    assert_eq!(to_int(0, 4, m2_5), (0xffff_fffd, IXC), "FCVTAS: -3");
    assert_eq!(to_int(0, 0, 0x4100), (2, IXC), "FCVTNS 2.5: 2");
    assert_eq!(to_int(3, 1, 0xbc00), (0, IOC), "FCVTZU -1: 0, invalid");
    // `SCVTF H0, W1`: 65520 is the first integer that overflows binary16.
    let from_int = |sf: bool, opcode: u32, x: u64, fpcr: u64| {
        let word = 0x1ee0_0000 | ((sf as u32) << 31) | (opcode << 16) | (1 << 5);
        let h = run(Config::max(), &[word], fpcr, |h| {
            h.cpu.set_x(1, x);
            h.cpu.set_v(0, u128::MAX);
        });
        (h.cpu.v(0), fpsr(&h))
    };
    assert_eq!(from_int(false, 2, 65520, 0), (INF.into(), OFC | IXC));
    assert_eq!(from_int(false, 2, 65504, 0), (MAX.into(), 0));
    // `UCVTF H0, X1` of 2049: halfway between 2048 and 2050, ties to even.
    assert_eq!(from_int(true, 3, 2049, 0), (0x6800, IXC));
    // `FMOV W0, H1` zero-extends; `FMOV H0, X1` keeps the low sixteen bits
    // and clears the rest of the register.
    let h = run(Config::max(), &[0x1ee6_0020], 0, |h| {
        h.cpu.set_v(1, 0xffff_ffff_ffff_abcd);
        h.cpu.set_x(0, u64::MAX);
    });
    assert_eq!(h.cpu.x(0), 0xabcd);
    assert_eq!(from_int(true, 7, 0x1234_5678_9abc_def0, 0).0, 0xdef0);
}

#[test]
fn half_precision_fixed_point_conversions_round_once() {
    // `SCVTF H0, W1, #fbits`.
    let scvtf = |x: u64, fbits: u32| {
        let word = 0x1ec2_0000 | ((64 - fbits) << 10) | (1 << 5);
        let h = run(Config::max(), &[word], 0, |h| h.cpu.set_x(1, x));
        (h.cpu.v(0), fpsr(&h))
    };
    assert_eq!(scvtf(12, 3), (0x3e00, 0), "12 / 8 = 1.5");
    // 5 x 2^-27 = 0.625 x 2^-24, which rounds to the smallest subnormal.
    // Halving 5 a step at a time would round at 2^-26 (1.25 x 2^-24 -> 1)
    // and again at 2^-27 (0.5 x 2^-24, a tie, -> 0): the single rounding
    // `FixedToFP` describes is what gives 0x0001.
    assert_eq!(scvtf(5, 27), (0x0001, UFC | IXC));
    // The vector form, `SCVTF V0.4H, V1.4H, #3`, on halfword lanes.
    let h = run(Config::max(), &[0x0f1d_e420], 0, |h| {
        h.cpu.set_v(1, 0x0000_0000_fff4_000c);
    });
    // `immh:immb` 0b0011101 is 29, so fbits = 32 - 29 = 3: 12/8 = 1.5 and
    // -12/8 = -1.5.
    assert_eq!(h.cpu.v(0), 0x0000_0000_be00_3e00);
    // `FCVTZS W0, H1, #4`: 1.5 x 16 = 24.
    let h = run(Config::max(), &[0x1ed8_f020], 0, |h| h.cpu.set_v(1, 0x3e00));
    assert_eq!(h.cpu.x(0), 24);
}

#[test]
fn alternative_half_precision_conversions() {
    let to_half = |x: f32, fpcr: u64| {
        let h = run(
            Config::cortex_a53(),
            &[fcvt(S_PTYPE, H_PTYPE, 0, 1)],
            fpcr,
            |h| {
                h.cpu.set_v(1, u128::from(x.to_bits()));
            },
        );
        (h.cpu.v(0) as u64, fpsr(&h))
    };
    // IEEE: 65536 overflows. AHP: the all-ones exponent is a binade of
    // numbers, so 2^16 is 0x7c00 and exact.
    assert_eq!(to_half(65536.0, 0), (INF, OFC | IXC));
    assert_eq!(to_half(65536.0, AHP), (0x7c00, 0));
    assert_eq!(
        to_half(131_008.0, AHP),
        (0x7fff, 0),
        "the largest AHP value"
    );
    // 70000 = 2^16 x 1.0681..., fraction x 1024 = 69.75 -> 70.
    assert_eq!(to_half(70000.0, AHP), (0x7c46, IXC));
    // 131 040 is halfway between 131 008 and 2^17; ties to even rounds up,
    // and a rounded exponent past the format is Invalid Operation with the
    // largest magnitude — not Overflow, not Inexact (`FPRoundBase`).
    assert_eq!(to_half(131_040.0, AHP), (0x7fff, IOC));
    // ... in every rounding mode, toward zero included.
    assert_eq!(to_half(200_000.0, AHP | RZ), (0x7fff, IOC));
    assert_eq!(to_half(-200_000.0, AHP), (0xffff, IOC));
    // Infinity: the largest magnitude and Invalid; a NaN of either kind:
    // a zero of its sign and Invalid (`FPConvert`'s `alt_hp` arms).
    assert_eq!(to_half(f32::INFINITY, AHP), (0x7fff, IOC));
    assert_eq!(to_half(f32::from_bits(0xffc0_0001), AHP), (0x8000, IOC));
    assert_eq!(to_half(f32::from_bits(0x7fc0_0000), AHP), (0, IOC));
    // Below the extra binade AHP is IEEE, subnormals and all.
    assert_eq!(to_half(f32::from_bits(0x3380_0000), AHP), (1, 0));

    let from_half = |x: u64, fpcr: u64| {
        let h = run(
            Config::cortex_a53(),
            &[fcvt(H_PTYPE, S_PTYPE, 0, 1)],
            fpcr,
            |h| {
                h.cpu.set_v(1, u128::from(x));
            },
        );
        (h.cpu.v(0) as u32, fpsr(&h))
    };
    assert_eq!(from_half(0x7c00, AHP), (65536.0f32.to_bits(), 0));
    assert_eq!(from_half(0xffff, AHP), ((-131_008.0f32).to_bits(), 0));
    assert_eq!(from_half(0x7c00, 0), (f32::INFINITY.to_bits(), 0));
    // `FCVTL V0.4S, V1.4H` reads the same format.
    let h = run(Config::cortex_a53(), &[0x0e21_7820], AHP, |h| {
        h.cpu.set_v(1, 0x0000_0000_0000_7c00);
    });
    assert_eq!(h.cpu.v(0) as u32, 65536.0f32.to_bits());
}

/// `FPUnpackCV` keeps `FZ` for a single or double operand and `FPRoundCV`
/// drops `FZ16` for a half result, so a subnormal single narrowed under
/// `FZ` is a zero with Input Denormal — not the Underflow it would round to.
#[test]
fn a_narrowing_flushes_its_operand_under_fz_and_not_its_result_under_fz16() {
    let narrow = |x: u32, fpcr: u64| {
        let h = run(Config::max(), &[fcvt(S_PTYPE, H_PTYPE, 0, 1)], fpcr, |h| {
            h.cpu.set_v(1, u128::from(x));
        });
        (h.cpu.v(0) as u64, fpsr(&h))
    };
    assert_eq!(narrow(1, 0), (0, UFC | IXC));
    assert_eq!(narrow(1, FZ), (0, IDC));
    // 2^-20 is a half subnormal; `FZ16` does not flush a conversion.
    assert_eq!(narrow(0x3580_0000, FZ16), (0x0010, 0));
    // And a half subnormal widens exactly under `FZ16` too.
    let h = run(Config::max(), &[fcvt(H_PTYPE, S_PTYPE, 0, 1)], FZ16, |h| {
        h.cpu.set_v(1, 1);
    });
    assert_eq!(h.cpu.v(0) as u32, 0x3380_0000);
}

#[test]
fn fpcr_keeps_ahp_on_every_fp_part_and_fz16_only_with_fp16() {
    let msr_mrs = [
        0x9280_0001, // movn x1, #0: all ones
        0xd51b_4401, // msr fpcr, x1
        0xd53b_4402, // mrs x2, fpcr
    ];
    for (cfg, fz16) in [(Config::cortex_a53(), 0), (Config::neoverse_n1(), FZ16)] {
        let h = fp_core(cfg, &msr_mrs);
        h.steps(3);
        assert_eq!(h.cpu.x(2) & AHP, AHP);
        assert_eq!(h.cpu.x(2) & FZ16, fz16);
    }
}

#[test]
fn a_part_without_fp16_refuses_half_arithmetic_and_keeps_half_conversion() {
    for word in [
        fp2_h(2, 0, 1, 2),
        fmadd_h(0, 1, 2, 3),
        0x1ee6_0020, // fmov w0, h1
        0x1ee0_c020, // fabs h0, h1
        0x4e42_1420, // fadd v0.8h, v1.8h, v2.8h
        0x5e30_d841, // faddp h1, v2.2h
        0x4f3f_1841, // fmla v1.8h, v2.8h, v15.h[7]
        0x0f1d_e441, // scvtf v1.4h, v2.4h, #3
        0x1ec2_f441, // scvtf h1, w2, #3
    ] {
        assert!(
            undefs_on(Config::cortex_a53(), word),
            "{word:08x} on an A53"
        );
        assert!(
            !undefs_on(Config::neoverse_n1(), word),
            "{word:08x} on an N1"
        );
    }
    assert!(!undefs_on(
        Config::cortex_a53(),
        fcvt(S_PTYPE, H_PTYPE, 0, 1)
    ));
}

#[test]
fn id_aa64pfr0_reports_half_precision() {
    let field = |cfg: Config| (cfg.id_aa64pfr0() >> 16) & 0xff;
    assert_eq!(field(Config::max()), 0x11);
    assert_eq!(field(Config::neoverse_n1()), 0x11);
    assert_eq!(field(Config::cortex_a53()), 0x00);
    assert_eq!(field(Config::armv8_0()), 0xff);
}

// -- the Advanced SIMD half-precision groups -------------------------------------

/// Eight halfword lanes.
fn lanes8(h: [u64; 8]) -> u128 {
    h.iter()
        .enumerate()
        .fold(0, |acc, (i, x)| acc | (u128::from(*x) << (16 * i)))
}

#[test]
fn vector_half_precision_arithmetic_is_lanewise() {
    // `FADD V0.8H, V1.8H, V2.8H` and `FMLA V3.4H, V4.4H, V5.4H`.
    let h = run(Config::max(), &[0x4e42_1420, 0x0e45_0c83], 0, |h| {
        h.cpu
            .set_v(1, lanes8([ONE, TWO, HALF, MAX, 0, 0x8000, INF, 0x3e00]));
        h.cpu.set_v(
            2,
            lanes8([ONE, ONE, HALF, 0x4c00, 0x8000, 0x8000, ONE, 0xbe00]),
        );
        h.cpu.set_v(3, lanes8([ONE; 8]));
        h.cpu.set_v(4, lanes8([TWO, TWO, TWO, TWO, 0, 0, 0, 0]));
        h.cpu.set_v(5, lanes8([HALF, ONE, TWO, 0xc000, 0, 0, 0, 0]));
    });
    // 1+1, 2+1=3, .5+.5, overflow, 0 + -0 = +0, -0 + -0 = -0, inf+1, 0.
    assert_eq!(
        h.cpu.v(0),
        lanes8([TWO, 0x4200, ONE, INF, 0, 0x8000, INF, 0])
    );
    // 1 + 2x0.5, 1 + 2x1, 1 + 2x2, 1 + 2x-2 — and the top half of V3
    // cleared by the 4H write.
    assert_eq!(
        h.cpu.v(3),
        lanes8([TWO, 0x4200, 0x4500, 0xc200, 0, 0, 0, 0])
    );
    assert_eq!(fpsr(&h), OFC | IXC);
}

#[test]
fn fmulx_makes_two_of_zero_times_infinity() {
    // `FMULX H0, H1, H2` (`FPMulX`): ±0 x ±inf is ±2, with no exception.
    assert_eq!(scalar(0x5e42_1c20, 0, &[0x8000, INF]), (0xc000, 0));
    assert_eq!(scalar(0x5e42_1c20, 0, &[INF, 0]), (TWO.into(), 0));
    // Under `FZ16` a subnormal is a zero first.
    assert_eq!(scalar(0x5e42_1c20, FZ16, &[0x0001, INF]), (TWO.into(), 0));
    // Otherwise it is a multiply.
    assert_eq!(scalar(0x5e42_1c20, 0, &[0x4200, HALF]), (0x3e00, 0));
}

#[test]
fn the_reciprocal_steps_are_fused() {
    // `FRECPS H0, H1, H2` = 2 - x·y; `FRSQRTS` = (3 - x·y) / 2.
    assert_eq!(scalar(0x5e42_3c20, 0, &[TWO, HALF]), (ONE.into(), 0));
    assert_eq!(scalar(0x5ec2_3c20, 0, &[ONE, ONE]), (ONE.into(), 0));
    // 0 x inf: +2.0 and +1.5, no exception, whatever the signs.
    assert_eq!(scalar(0x5e42_3c20, 0, &[0x8000, INF]), (TWO.into(), 0));
    assert_eq!(scalar(0x5ec2_3c20, 0, &[INF, 0]), (0x3e00, 0));
    // An infinite product is an infinity of the negated product's sign.
    assert_eq!(scalar(0x5e42_3c20, 0, &[INF, ONE]), (0xfc00, 0));
    // `FPNeg` is applied to op1 first, so a NaN there comes back with its
    // sign flipped.
    assert_eq!(scalar(0x5e42_3c20, 0, &[0x7e01, ONE]), (0xfe01, 0));
    // Fused: (1 + 2^-10)(1 - 2^-10) = 1 - 2^-20; 2 - that is 1 + 2^-20,
    // which rounds to 1.0 inexact. Unfused, the product would be 1.0 and
    // the result exact.
    assert_eq!(scalar(0x5e42_3c20, 0, &[0x3c01, 0x3bfe]), (ONE.into(), IXC));
    // An exact zero is +0, and -0 toward minus infinity: 2 - 2·1.
    assert_eq!(scalar(0x5e42_3c20, 0, &[TWO, ONE]), (0, 0));
    assert_eq!(scalar(0x5e42_3c20, 2 << 22, &[TWO, ONE]), (0x8000, 0));
}

#[test]
fn the_reciprocal_estimates_follow_the_pseudocode_tables() {
    // `FRECPE H0, H1`. 1.0: scaled 256, RecipEstimate(256) = 511, result
    // exponent 29 - 15 = 14 -> 0x3800 | 0xff << 2 = 0x3bfc (0.998).
    assert_eq!(scalar(0x5ef9_d820, 0, &[ONE]), (0x3bfc, 0));
    // 2.0: one binade up, one down: 0x37fc.
    assert_eq!(scalar(0x5ef9_d820, 0, &[TWO]), (0x37fc, 0));
    // 3.0: scaled 256 | 0x80 = 384, a = 769, 2^19 / 769 = 681, r = 341;
    // exponent 13 -> 0x3400 | 0x55 << 2 = 0x3554.
    assert_eq!(scalar(0x5ef9_d820, 0, &[0x4200]), (0x3554, 0));
    // A zero: an infinity of its sign and Divide by Zero.
    assert_eq!(scalar(0x5ef9_d820, 0, &[0x8000]), (0xfc00, DZC));
    // Below 2^-16 the reciprocal overflows: infinity at nearest, the largest
    // finite value toward zero, Overflow and Inexact either way.
    assert_eq!(scalar(0x5ef9_d820, 0, &[0x0001]), (INF.into(), OFC | IXC));
    assert_eq!(scalar(0x5ef9_d820, RZ, &[0x0001]), (MAX.into(), OFC | IXC));
    // From 2^14 up the estimate is subnormal, and `FZ16` flushes it with
    // Underflow alone.
    assert_eq!(scalar(0x5ef9_d820, FZ16, &[0x7400]), (0, UFC));
    // A subnormal operand under `FZ16` is a zero: infinity, Divide by Zero.
    assert_eq!(scalar(0x5ef9_d820, FZ16, &[0x0200]), (INF.into(), DZC));
    // 2^-15 (0x0200) without it: the fraction's top bit is set, so it is
    // shifted once with the exponent left at 0, scaled 256, result exponent
    // 29 -> 0x7400 | 0x3fc = 0x77fc, which is 1.996 x 2^14, the estimate of
    // 2^15. And 2^-16 (0x0100), one below: exponent -1, result 30, 0x7bfc.
    assert_eq!(scalar(0x5ef9_d820, 0, &[0x0200]), (0x77fc, 0));
    assert_eq!(scalar(0x5ef9_d820, 0, &[0x0100]), (0x7bfc, 0));

    // `FRSQRTE H0, H1`. 1.0: exponent 15 is odd, scaled 128, a = 257, and
    // the largest b with 257(b+1)^2 < 2^28 is 1022, so r = 511; exponent
    // (44 - 15) / 2 = 14 -> 0x3bfc. 4.0: exponent 17 -> 13 -> 0x37fc.
    assert_eq!(scalar(0x7ef9_d820, 0, &[ONE]), (0x3bfc, 0));
    assert_eq!(scalar(0x7ef9_d820, 0, &[0x4400]), (0x37fc, 0));
    // 2.0: exponent 16 even, scaled 256, a = (256 + 1) x 2 = 514, and the
    // loop stops at b = 722 (514 x 723^2 >= 2^28 > 514 x 722^2), so
    // r = 723 DIV 2 = 361 -> exponent 14, 0x3800 | (361 & 0xff) << 2 =
    // 0x39a4 (0.705).
    assert_eq!(scalar(0x7ef9_d820, 0, &[TWO]), (0x39a4, 0));
    // Negative: the default NaN and Invalid. -0: -infinity, Divide by
    // Zero. +infinity: +0.
    assert_eq!(scalar(0x7ef9_d820, 0, &[0xbc00]), (0x7e00, IOC));
    assert_eq!(scalar(0x7ef9_d820, 0, &[0x8000]), (0xfc00, DZC));
    assert_eq!(scalar(0x7ef9_d820, 0, &[INF]), (0, 0));

    // `FRECPX H0, H1`: the exponent inverted, fraction cleared. 3.0 has
    // exponent 16 -> 15: 1.0. A subnormal takes the largest normal
    // exponent, 30.
    assert_eq!(scalar(0x5ef9_f820, 0, &[0x4200]), (ONE.into(), 0));
    assert_eq!(scalar(0x5ef9_f820, 0, &[0x8001]), (0xf800, 0));
    assert_eq!(scalar(0x5ef9_f820, 0, &[0x7c01]), (0x7e01, IOC));
}

#[test]
fn half_precision_compares_converts_and_reduces() {
    let program = [
        0x2ece_2dac, // facgt v12.4h, v13.4h, v14.4h
        0x0ef8_e883, // fcmlt v3.4h, v4.4h, #0.0
        0x4ef9_b8a5, // fcvtzs v5.8h, v5.8h
        0x4e30_f8c6, // fmaxv h6, v6.8h
        0x5e30_d8e7, // faddp h7, v7.2h
        0x4f04_fc81, // fmov v1.8h, #-2.5
    ];
    let h = run(Config::max(), &program, 0, |h| {
        h.cpu
            .set_v(13, lanes8([0xc000, ONE, 0x7e00, 0x8000, 0, 0, 0, 0]));
        h.cpu.set_v(14, lanes8([ONE, 0xc000, ONE, 0, 0, 0, 0, 0]));
        h.cpu
            .set_v(4, lanes8([0xbc00, 0, 0x8000, 0x7e00, 0, 0, 0, 0]));
        h.cpu.set_v(
            5,
            lanes8([0x4100, 0xc100, MAX, 0xfbff, 0x3bff, 0x7e00, INF, 0x8001]),
        );
        h.cpu.set_v(
            6,
            lanes8([ONE, 0x8000, 0, TWO, 0xc000, 0x4200, 0x3e00, 0xfc00]),
        );
        h.cpu
            .set_v(7, lanes8([0x4200, 0x3e00, 0xffff, 0xffff, 0, 0, 0, 0]));
    });
    // |-2| > |1|, |1| > |-2| no, NaN no, |-0| > |0| no.
    assert_eq!(h.cpu.v(12), lanes8([0xffff, 0, 0, 0, 0, 0, 0, 0]));
    // -1 < 0, 0 < 0 no, -0 < 0 no, NaN no.
    assert_eq!(h.cpu.v(3), lanes8([0xffff, 0, 0, 0, 0, 0, 0, 0]));
    // Toward zero into halfwords: 2, -2, 65504 saturates to 32767, -65504
    // to -32768, 0.999 to 0, NaN to 0, +inf to 32767, a tiny negative to 0.
    assert_eq!(
        h.cpu.v(5),
        lanes8([2, 0xfffe, 0x7fff, 0x8000, 0, 0, 0x7fff, 0])
    );
    // The largest of eight, a NaN-free tree: 3.0.
    assert_eq!(h.cpu.v(6), 0x4200);
    // 3 + 1.5.
    assert_eq!(h.cpu.v(7), 0x4480);
    assert_eq!(h.cpu.v(1), lanes8([0xc100; 8]));
    assert_eq!(fpsr(&h), IOC | IXC);
}

#[test]
fn half_precision_by_element_reads_a_four_bit_vm_and_hlm() {
    // `FMLA V1.8H, V2.8H, V15.H[7]`, `FMUL H9, H10, V11.H[1]`.
    let h = run(Config::max(), &[0x4f3f_1841, 0x5f1b_9149], 0, |h| {
        h.cpu.set_v(1, lanes8([ONE; 8]));
        h.cpu
            .set_v(2, lanes8([ONE, TWO, HALF, 0, ONE, ONE, ONE, ONE]));
        h.cpu.set_v(15, lanes8([0, 0, 0, 0, 0, 0, 0, TWO]));
        h.cpu.set_v(10, u128::from(0x4200u16));
        h.cpu.set_v(11, lanes8([0, HALF, 0, 0, 0, 0, 0, 0]));
        h.cpu.set_v(9, u128::MAX);
    });
    assert_eq!(
        h.cpu.v(1),
        lanes8([0x4200, 0x4500, TWO, ONE, 0x4200, 0x4200, 0x4200, 0x4200])
    );
    assert_eq!(h.cpu.v(9), 0x3e00, "3 x 0.5, the rest of V9 cleared");
}

#[test]
fn half_precision_complex_arithmetic() {
    // `FCMLA V0.4H, V1.4H, V2.4H, #0` then `#90`: (1+2i)(3+4i) = -5+10i,
    // and (0.5+0i)(2+2i) = 1+1i.
    let h = run(
        Config::max(),
        &[0x2e42_c420, 0x2e42_cc20, 0x2e42_e483],
        0,
        |h| {
            h.cpu.set_v(1, lanes8([ONE, TWO, HALF, 0, 0, 0, 0, 0]));
            h.cpu
                .set_v(2, lanes8([0x4200, 0x4400, TWO, TWO, 0, 0, 0, 0]));
            h.cpu.set_v(0, 0);
            h.cpu.set_v(4, lanes8([ONE, TWO, 0, 0, 0, 0, 0, 0]));
        },
    );
    assert_eq!(h.cpu.v(0), lanes8([0xc500, 0x4900, ONE, ONE, 0, 0, 0, 0]));
    // `FCADD V3.4H, V4.4H, V2.4H, #90`: (1+2i) + i(3+4i) = -3+5i.
    assert_eq!(h.cpu.v(3) & 0xffff_ffff, 0x4500_c200);
}

// -- FEAT_FHM ---------------------------------------------------------------------

/// Four single-precision lanes.
fn s4(v: [f32; 4]) -> u128 {
    v.iter()
        .enumerate()
        .fold(0, |acc, (i, x)| acc | (u128::from(x.to_bits()) << (32 * i)))
}

#[test]
fn fmlal_accumulates_half_products_into_singles() {
    // `FMLAL V0.4S, V1.4H, V2.4H`, `FMLSL2 V3.2S, V4.2H, V5.2H`,
    // `FMLAL2 V6.4S, V7.4H, V15.H[7]`.
    let h = run(
        Config::max(),
        &[0x4e22_ec20, 0x2ea5_cc83, 0x6fbf_88e6],
        0,
        |h| {
            h.cpu.set_v(0, s4([1.0, -1.0, 0.0, 100.0]));
            // Low four halves of V1/V2, and a top half that must be ignored.
            h.cpu
                .set_v(1, lanes8([0x3c01, TWO, 0x0001, 0x4200, INF, INF, INF, INF]));
            h.cpu.set_v(
                2,
                lanes8([0x3c01, HALF, 0x0001, 0xc000, INF, INF, INF, INF]),
            );
            h.cpu.set_v(3, s4([5.0, 5.0, 9.0, 9.0]));
            // FMLSL2 on a 2S vector reads halves 2 and 3 of V4/V5.
            h.cpu.set_v(4, lanes8([INF, INF, TWO, 0x4200, 0, 0, 0, 0]));
            h.cpu.set_v(5, lanes8([INF, INF, TWO, ONE, 0, 0, 0, 0]));
            h.cpu.set_v(6, s4([0.0, 1.0, 2.0, 3.0]));
            h.cpu
                .set_v(7, lanes8([0, 0, 0, 0, ONE, TWO, 0x4200, 0x4400]));
            h.cpu.set_v(15, lanes8([0, 0, 0, 0, 0, 0, 0, HALF]));
        },
    );
    // (1 + 2^-10)^2 = 1 + 2^-9 + 2^-20, exact in single, plus 1. The
    // subnormal product 2^-48 is exact in single. 3 x -2 + 100 = 94.
    assert_eq!(
        h.cpu.v(0),
        s4([
            2.0 + 2.0f32.powi(-9) + 2.0f32.powi(-20),
            0.0,
            2.0f32.powi(-48),
            94.0
        ])
    );
    // 5 - 2x2 = 1, 5 - 3x1 = 2; the top half of V3 cleared.
    assert_eq!(h.cpu.v(3), s4([1.0, 2.0, 0.0, 0.0]));
    // The top halves of V7 times 0.5, added.
    assert_eq!(h.cpu.v(6), s4([0.5, 2.0, 3.5, 5.0]));
    assert_eq!(fpsr(&h), 0);
}

#[test]
fn fmlal_unpacks_each_operand_under_its_own_flush_bit() {
    // `FMLAL V0.4S, V1.4H, V2.4H` with a subnormal half factor and a
    // subnormal single addend.
    let run_with = |fpcr: u64| {
        let h = run(Config::max(), &[0x4e22_ec20], fpcr, |h| {
            h.cpu.set_v(0, u128::from(1u32));
            h.cpu.set_v(1, lanes8([0x0001, 0, 0, 0, 0, 0, 0, 0]));
            h.cpu.set_v(2, lanes8([ONE, 0, 0, 0, 0, 0, 0, 0]));
        });
        (h.cpu.v(0) as u32, fpsr(&h))
    };
    // Neither flushed: 2^-24 + 2^-149.
    assert_eq!(run_with(0), (0x3380_0000, IXC));
    // `FZ16` takes the factor (silently), `FZ` the addend (with IDC).
    assert_eq!(run_with(FZ16), (1, 0));
    assert_eq!(run_with(FZ), (0x3380_0000, IDC));
}

#[test]
fn fmlal_converts_a_half_nan_to_single() {
    // `FPProcessNaNs3H`: the addend's signaling NaN first, then the
    // factors', a half one widened by `FPConvertNaN` — sign, quiet bit and
    // the low nine fraction bits, shifted up by thirteen.
    let one = |addend: u32, x: u64, fpcr: u64| {
        let h = run(Config::max(), &[0x4e22_ec20], fpcr, |h| {
            h.cpu.set_v(0, u128::from(addend));
            h.cpu.set_v(1, u128::from(x));
            h.cpu.set_v(2, u128::from(ONE));
        });
        (h.cpu.v(0) as u32, fpsr(&h))
    };
    assert_eq!(one(0, 0x7d23, 0), (0x7fe4_6000, IOC));
    assert_eq!(one(0, 0xfe01, 0), (0xffc0_2000, 0));
    assert_eq!(one(0x7f80_0001, 0x7d23, 0), (0x7fc0_0001, IOC));
    assert_eq!(one(0, 0x7d23, DN), (0x7fc0_0000, IOC));
}

#[test]
fn fhm_needs_its_feature_and_is_reported() {
    for word in [0x4e22_ec20u32, 0x2ea5_cc83, 0x6fbf_88e6, 0x0faa_4128] {
        assert!(
            undefs_on(Config::neoverse_n1(), word),
            "{word:08x} on an N1"
        );
        assert!(!undefs_on(Config::max(), word), "{word:08x} on max");
    }
    assert_eq!((Config::max().id_aa64isar0() >> 48) & 0xf, 1);
    assert_eq!((Config::neoverse_n1().id_aa64isar0() >> 48) & 0xf, 0);
}

// -- FEAT_BF16 ---------------------------------------------------------------------

#[test]
fn bfcvt_rounds_under_fpcr() {
    let cvt = |x: u32, fpcr: u64| {
        let h = run(Config::max(), &[0x1e63_4020], fpcr, |h| {
            h.cpu.set_v(1, u128::from(x));
            h.cpu.set_v(0, u128::MAX);
        });
        (h.cpu.v(0), fpsr(&h))
    };
    assert_eq!(cvt(1.0f32.to_bits(), 0), (0x3f80, 0));
    // 1 + 2^-8 is halfway between two BFloat16 values: even at nearest,
    // up toward +infinity.
    assert_eq!(cvt(0x3f80_8000, 0), (0x3f80, IXC));
    assert_eq!(cvt(0x3f80_8000, RP), (0x3f81, IXC));
    // The largest single overflows BFloat16's eight-bit significand.
    assert_eq!(cvt(0x7f7f_ffff, 0), (0x7f80, OFC | IXC));
    // A signaling NaN comes back quiet, its top payload bits kept.
    assert_eq!(cvt(0x7f81_0001, 0), (0x7fc1, IOC));
    assert_eq!(cvt(0x7f81_0001, DN), (0x7fc0, IOC));
    // `FZ` flushes a subnormal operand and reports it.
    assert_eq!(cvt(1, FZ), (0, IDC));
    // `BFCVTN V0.4H, V1.4S` then `BFCVTN2 V0.8H, V2.4S`.
    let h = run(Config::max(), &[0x0ea1_6820, 0x4ea1_6840], 0, |h| {
        h.cpu.set_v(0, u128::MAX);
        h.cpu.set_v(1, s4([1.0, -2.0, 0.5, 3.0]));
        h.cpu.set_v(2, s4([4.0, 0.0, -0.0, 1.5]));
    });
    assert_eq!(
        h.cpu.v(0),
        lanes8([0x3f80, 0xc000, 0x3f00, 0x4040, 0x4080, 0, 0x8000, 0x3fc0])
    );
}

/// BFloat16 lanes, from singles truncated to their top halves.
fn bf8(v: [f32; 8]) -> u128 {
    lanes8(v.map(|x| u64::from(x.to_bits() >> 16)))
}

#[test]
fn bfdot_rounds_to_odd_and_ignores_fpcr() {
    let dot = |acc: u128, a: u128, b: u128, fpcr: u64| {
        // `BFDOT V0.4S, V1.8H, V2.8H`.
        let h = run(Config::max(), &[0x6e42_fc20], fpcr, |h| {
            h.cpu.set_v(0, acc);
            h.cpu.set_v(1, a);
            h.cpu.set_v(2, b);
        });
        (h.cpu.v(0), fpsr(&h))
    };
    // 0.5 + 1x2 + 3x4 = 14.5; exact.
    let (v, f) = dot(
        s4([0.5, 0.0, 0.0, 0.0]),
        bf8([1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        bf8([2.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        0,
    );
    assert_eq!((v, f), (s4([14.5, 0.0, 0.0, 0.0]), 0));
    // 1 + 2^-15 x 2^-15: exact sum 1 + 2^-30, which round-to-odd makes
    // 1 + 2^-23 (the truncation, 1.0, is even, so its last bit is set) —
    // where nearest would give 1.0 — and no Inexact is recorded.
    let tiny = 2.0f32.powi(-15);
    let (v, f) = dot(
        s4([1.0, 0.0, 0.0, 0.0]),
        bf8([tiny, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        bf8([tiny, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        RZ,
    );
    assert_eq!(v as u32, 0x3f80_0001);
    assert_eq!(f, 0);
    // A subnormal addend is a zero whatever `FZ` says, and any NaN gives the
    // default NaN whatever `DN` says.
    let (v, _) = dot(u128::from(1u32) | (0x7fc0_1234u128 << 32), 0, 0, 0);
    assert_eq!(v, 0x7fc0_0000u128 << 32);
}

#[test]
fn bfmmla_and_bfmlal() {
    // `BFMMLA V6.4S, V7.8H, V8.8H`: rows of V7 [1,2,3,4] and [5,6,7,8],
    // columns of V8 [1,1,1,1] and [1,0,1,0].
    let h = run(
        Config::max(),
        &[0x6e48_ece6, 0x2ecb_fd49, 0x4ffe_f9ac],
        0,
        |h| {
            h.cpu.set_v(6, s4([100.0, 0.0, 0.0, 0.0]));
            h.cpu
                .set_v(7, bf8([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
            h.cpu
                .set_v(8, bf8([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]));
            // `BFMLALB V9.4S, V10.8H, V11.8H`: the even lanes.
            h.cpu.set_v(9, s4([1.0, 1.0, 1.0, 1.0]));
            h.cpu
                .set_v(10, bf8([2.0, 99.0, 3.0, 99.0, 4.0, 99.0, 5.0, 99.0]));
            h.cpu
                .set_v(11, bf8([0.5, 99.0, 2.0, 99.0, -1.0, 99.0, 0.0, 99.0]));
            // `BFMLALT V12.4S, V13.8H, V14.H[7]`: the odd lanes by one element.
            h.cpu.set_v(12, s4([0.0, 0.0, 0.0, 0.0]));
            h.cpu
                .set_v(13, bf8([9.0, 1.0, 9.0, 2.0, 9.0, 3.0, 9.0, 4.0]));
            h.cpu
                .set_v(14, bf8([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0]));
        },
    );
    assert_eq!(h.cpu.v(6), s4([110.0, 4.0, 26.0, 12.0]));
    assert_eq!(h.cpu.v(9), s4([2.0, 7.0, -3.0, 1.0]));
    assert_eq!(h.cpu.v(12), s4([-2.0, -4.0, -6.0, -8.0]));
}

#[test]
fn bf16_needs_its_feature_and_is_reported() {
    for word in [
        0x6e42_fc20u32,
        0x0f65_f883,
        0x6e48_ece6,
        0x2ecb_fd49,
        0x4ffe_f9ac,
        0x1e63_420f,
        0x0ea1_6a51,
        0x4ea1_6a93,
    ] {
        assert!(
            undefs_on(Config::neoverse_n1(), word),
            "{word:08x} on an N1"
        );
        assert!(!undefs_on(Config::max(), word), "{word:08x} on max");
    }
    assert_eq!((Config::max().id_aa64isar1() >> 44) & 0xf, 1);
    assert_eq!((Config::neoverse_n1().id_aa64isar1() >> 44) & 0xf, 0);
    // Without the feature `BFCVT`'s word is `FCVT` with an unallocated
    // destination type, which stays UNDEFINED rather than converting.
    assert!(undefs_on(Config::cortex_a53(), 0x1e63_420f));
}

/// The new rows take the `CPACR_EL1.FPEN` trap: they use the register file.
#[test]
fn the_new_rows_take_the_fp_access_trap() {
    for word in [0x4e42_1420u32, 0x4e22_ec20, 0x6e42_fc20, fp2_h(2, 0, 1, 2)] {
        let h = Harness::new(Config::max(), &[word]);
        h.steps(1);
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS, "{word:08x}");
    }
}

/// The same holds for every extension whose instructions use the register
/// file, which a feature column that named only the first crypto
/// extensions used to let through: a guest with `CPACR_EL1.FPEN` clear ran
/// `SHA512H`, `SQRDMLAH`, `SDOT`, `FJCVTZS`, `FRINT32Z`, `FCMLA` and
/// `SMMLA` as if it were open.
#[test]
fn every_register_file_extension_takes_the_fp_access_trap() {
    for word in [
        0xce62_8020u32, // sha512h q0, q1, v2.2d
        0xce02_18a1,    // eor3 v1.16b, v5.16b, v2.16b, v6.16b
        0x2e42_8420,    // sqrdmlah v0.4h, v1.4h, v2.4h
        0x0e82_9420,    // sdot v0.2s, v1.8b, v2.8b
        0x1e7e_0041,    // fjcvtzs w1, d2
        0x1e28_4062,    // frint32z s2, s3
        0x6ec0_c420,    // fcmla v0.2d, v1.2d, v0.2d, #0
        0x4e82_a420,    // smmla v0.4s, v1.16b, v2.16b
    ] {
        let h = Harness::new(Config::max(), &[word]);
        h.steps(1);
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS, "{word:08x}");
    }
}

/// Every row decodes to itself on a part with everything: nothing earlier
/// in the table shadows it, which is how `BFCVT` would have been lost
/// behind `FCVT`.
#[test]
fn no_new_row_is_shadowed() {
    use isa::Feat;
    for row in isa::TABLE
        .iter()
        .filter(|r| matches!(r.feat, Feat::Fp16 | Feat::Fhm | Feat::Bf16))
    {
        let got = isa::decode(row.bits, Features::ALL).map(|r| r.op);
        assert_eq!(got, Some(row.op), "{:08x}", row.bits);
    }
}

/// Every engine runs half-precision and BFloat16 code to the
/// interpreter's state: the lifter ends a block in front of each (the
/// scalar forms are `Feat::Fp` rows, the rest extension rows), so this is
/// the hand-over test, in chunks of every size.
#[test]
fn every_engine_agrees_with_the_interpreter_on_half_precision_code() {
    let program = [
        0x9100_0421u32, // add x1, x1, #1
        0x1ee2_2800,    // fadd h0, h0, h2
        0x4e42_1421,    // fadd v1.8h, v1.8h, v2.8h
        0x1ee6_0003,    // fmov w3, h0
        0x8b03_0084,    // add x4, x4, x3
        0x4e22_ec25,    // fmlal v5.4s, v1.4h, v2.4h
        0x6e42_fc26,    // bfdot v6.4s, v1.8h, v2.8h
        0x5e42_3c07,    // frecps h7, h0, h2
        0x1e63_40e8,    // bfcvt h8, s7
        0x9e66_00a9,    // fmov x9, d5
        0xca09_0084,    // eor x4, x4, x9
        0x17ff_fff5,    // b 0
    ];
    const TICKS: u64 = 3000;
    let build = |engine: &str| {
        let props = Props::new().with("cpu", "max").with("engine", engine);
        let cpu = Cpu::from_props(&props).expect("the max part");
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        cpu.attach_space(Arc::new(space));
        for (i, word) in program.iter().enumerate() {
            for (b, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(4 * i as u64 + b as u64, *byte)
                    .expect("in range");
            }
        }
        let mut regs = cpu.sysregs();
        regs.cpacr = 3 << 20;
        regs.fpcr = FZ16;
        cpu.set_sysregs(regs);
        cpu.set_v(2, lanes8([0x1400, 0x3c01, 0x0001, 0x3555, 1, 2, 3, 4]));
        cpu.set_v(1, lanes8([ONE, 0x3e00, 0x0200, 0xc100, 5, 6, 7, 8]));
        cpu
    };
    let state = |cpu: &Cpu| {
        let v: Vec<u128> = (0..10).map(|i| cpu.v(i)).collect();
        (observed(cpu), v, cpu.sysregs().fpsr)
    };
    let stepped = build("interp");
    drive_by_step(&stepped, TICKS);
    assert!(stepped.x(1) > 50, "the loop went round: {}", stepped.x(1));
    let want = state(&stepped);
    for engine in engines() {
        for chunk in [TICKS, 97, 5] {
            let run = build(engine);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(state(&run), want, "{engine}, {chunk} ticks at a time");
        }
    }
}

/// The scalar half-precision forms are `Feat::Fp` rows, which the lifter
/// leaves to the interpreter whole: in the middle of a block the prefix is
/// lifted and compared, and the row is not swallowed.
#[cfg(feature = "cpu-arm-a64-lift")]
#[test]
fn the_half_precision_scalar_forms_are_left_to_the_interpreter() {
    use super::super::super::differential::{Case, Verdict, compare};
    const MOVZ: u32 = 0xd280_0025; // movz x5, #1
    const ADD: u32 = 0x9100_04a5; // add x5, x5, #1
    const SVC: u32 = 0xd400_0001;
    for word in [fp2_h(2, 0, 1, 2), fmadd_h(0, 1, 2, 3), 0x1ee6_0020] {
        let case = Case::new(alloc::vec![MOVZ, ADD, word, ADD, SVC]).with_config(Config::max());
        assert_eq!(
            compare(&case).expect("agreement"),
            Verdict::Agreed { insns: 2, ticks: 2 },
            "{word:08x}"
        );
    }
}

// -- the disassembler ----------------------------------------------------------------

/// `llvm-mc -disassemble` (LLVM 22, `-mattr=+v8.6a,+fullfp16,+fp16fml,
/// +bf16,+complxnum`) on the same words, for every new row and the half
/// forms of the base rows. The `FMOV` immediates are the one difference,
/// and it is the base disassembler's convention: the expanded value in hex
/// (`llvm-mc` prints `#1.00000000` and `#-2.50000000`).
pub(in crate::a64::tests) const LLVM_HALF: &[(u32, &str)] = &[
    (0x1ee2_2820, "fadd\th0, h1, h2"),
    (0x1ee5_3883, "fsub\th3, h4, h5"),
    (0x1ee8_08e6, "fmul\th6, h7, h8"),
    (0x1eeb_1949, "fdiv\th9, h10, h11"),
    (0x1eee_49ac, "fmax\th12, h13, h14"),
    (0x1ef1_5a0f, "fmin\th15, h16, h17"),
    (0x1ef4_6a72, "fmaxnm\th18, h19, h20"),
    (0x1ef7_7ad5, "fminnm\th21, h22, h23"),
    (0x1efa_8b38, "fnmul\th24, h25, h26"),
    (0x1fc2_0c20, "fmadd\th0, h1, h2, h3"),
    (0x1fc6_9ca4, "fmsub\th4, h5, h6, h7"),
    (0x1fea_2d28, "fnmadd\th8, h9, h10, h11"),
    (0x1fee_bdac, "fnmsub\th12, h13, h14, h15"),
    (0x1ee0_c041, "fabs\th1, h2"),
    (0x1ee1_4083, "fneg\th3, h4"),
    (0x1ee1_c0c5, "fsqrt\th5, h6"),
    (0x1ee0_4107, "fmov\th7, h8"),
    (0x1ee4_4020, "frintn\th0, h1"),
    (0x1ee4_c020, "frintp\th0, h1"),
    (0x1ee5_4020, "frintm\th0, h1"),
    (0x1ee5_c020, "frintz\th0, h1"),
    (0x1ee6_4020, "frinta\th0, h1"),
    (0x1ee7_4020, "frintx\th0, h1"),
    (0x1ee7_c020, "frinti\th0, h1"),
    (0x1ee2_2020, "fcmp\th1, h2"),
    (0x1ee0_2068, "fcmp\th3, #0.0"),
    (0x1ee5_2090, "fcmpe\th4, h5"),
    // The base disassembler prints the `nzcv` immediate in hex.
    (0x1ee2_0424, "fccmp\th1, h2, #0x4, eq"),
    (0x1ee3_1c41, "fcsel\th1, h2, h3, ne"),
    (0x1eee_1001, "fmov\th1, #0x3c00"),
    (0x1ee2_4041, "fcvt\ts1, h2"),
    (0x1e63_c083, "fcvt\th3, d4"),
    (0x1ef8_0041, "fcvtzs\tw1, h2"),
    (0x9ef9_0083, "fcvtzu\tx3, h4"),
    (0x1ee0_00c5, "fcvtns\tw5, h6"),
    (0x9ee4_0107, "fcvtas\tx7, h8"),
    (0x1ef1_0149, "fcvtmu\tw9, h10"),
    (0x9ee8_018b, "fcvtps\tx11, h12"),
    (0x1ee2_0041, "scvtf\th1, w2"),
    (0x9ee3_0083, "ucvtf\th3, x4"),
    (0x1ee6_0041, "fmov\tw1, h2"),
    (0x9ee6_0083, "fmov\tx3, h4"),
    (0x1ee7_00c5, "fmov\th5, w6"),
    (0x9ee7_0107, "fmov\th7, x8"),
    (0x1ec2_f441, "scvtf\th1, w2, #3"),
    (0x9ec3_dc83, "ucvtf\th3, x4, #9"),
    (0x1ed8_f0c5, "fcvtzs\tw5, h6, #4"),
    (0x9ed9_fd07, "fcvtzu\tx7, h8, #1"),
    (0x0f1d_e441, "scvtf\tv1.4h, v2.4h, #3"),
    (0x6f17_e483, "ucvtf\tv3.8h, v4.8h, #9"),
    (0x0f1c_fcc5, "fcvtzs\tv5.4h, v6.4h, #4"),
    (0x6f1f_fd07, "fcvtzu\tv7.8h, v8.8h, #1"),
    (0x2e42_cc20, "fcmla\tv0.4h, v1.4h, v2.4h, #90"),
    (0x6e45_dc83, "fcmla\tv3.8h, v4.8h, v5.8h, #270"),
    (0x2e48_e4e6, "fcadd\tv6.4h, v7.4h, v8.4h, #90"),
    (0x6e4b_f549, "fcadd\tv9.8h, v10.8h, v11.8h, #270"),
    (0x6f63_5841, "fcmla\tv1.8h, v2.8h, v3.h[3], #180"),
    (0x2f66_10a4, "fcmla\tv4.4h, v5.4h, v6.h[1], #0"),
    (0x4e42_1420, "fadd\tv0.8h, v1.8h, v2.8h"),
    (0x0e45_0c83, "fmla\tv3.4h, v4.4h, v5.4h"),
    (0x4ec8_0ce6, "fmls\tv6.8h, v7.8h, v8.8h"),
    (0x6e4b_0549, "fmaxnmp\tv9.8h, v10.8h, v11.8h"),
    (0x2ece_2dac, "facgt\tv12.4h, v13.4h, v14.4h"),
    (0x6e51_3e0f, "fdiv\tv15.8h, v16.8h, v17.8h"),
    (0x4e54_3e72, "frecps\tv18.8h, v19.8h, v20.8h"),
    (0x5ed7_3ed5, "frsqrts\th21, h22, h23"),
    (0x7e5a_2738, "fcmge\th24, h25, h26"),
    (0x4ef8_f841, "fabs\tv1.8h, v2.8h"),
    (0x0ef8_e883, "fcmlt\tv3.4h, v4.4h, #0.0"),
    (0x7ef8_d8c5, "fcmle\th5, h6, #0.0"),
    (0x6ef9_f907, "fsqrt\tv7.8h, v8.8h"),
    (0x5ef9_d949, "frecpe\th9, h10"),
    (0x5ef9_f98b, "frecpx\th11, h12"),
    (0x6ef9_d9cd, "frsqrte\tv13.8h, v14.8h"),
    (0x7ef9_ba0f, "fcvtzu\th15, h16"),
    (0x6e79_da51, "ucvtf\tv17.8h, v18.8h"),
    (0x6ef9_9a93, "frinti\tv19.8h, v20.8h"),
    (0x5e30_d841, "faddp\th1, v2.2h"),
    (0x5eb0_c883, "fminnmp\th3, v4.2h"),
    (0x4e30_f8c5, "fmaxv\th5, v6.8h"),
    (0x0eb0_c907, "fminnmv\th7, v8.4h"),
    (0x4f3f_1841, "fmla\tv1.8h, v2.8h, v15.h[7]"),
    (0x2f25_9083, "fmulx\tv3.4h, v4.4h, v5.h[2]"),
    (0x5f18_58e6, "fmls\th6, h7, v8.h[5]"),
    (0x5f1b_9149, "fmul\th9, h10, v11.h[1]"),
    (0x4f04_fc81, "fmov\tv1.8h, #0xc100"),
    (0x0f03_fe02, "fmov\tv2.4h, #0x3c00"),
    (0x4e22_ec20, "fmlal\tv0.4s, v1.4h, v2.4h"),
    (0x2ea5_cc83, "fmlsl2\tv3.2s, v4.2h, v5.2h"),
    (0x6fbf_88e6, "fmlal2\tv6.4s, v7.4h, v15.h[7]"),
    (0x0faa_4128, "fmlsl\tv8.2s, v9.2h, v10.h[2]"),
    (0x6e42_fc20, "bfdot\tv0.4s, v1.8h, v2.8h"),
    (0x0f65_f883, "bfdot\tv3.2s, v4.4h, v5.2h[3]"),
    (0x6e48_ece6, "bfmmla\tv6.4s, v7.8h, v8.8h"),
    (0x2ecb_fd49, "bfmlalb\tv9.4s, v10.8h, v11.8h"),
    (0x4ffe_f9ac, "bfmlalt\tv12.4s, v13.8h, v14.h[7]"),
    (0x1e63_420f, "bfcvt\th15, s16"),
    (0x0ea1_6a51, "bfcvtn\tv17.4h, v18.4s"),
    (0x4ea1_6a93, "bfcvtn2\tv19.8h, v20.4s"),
    // And every new row's own word, `Rd` 2, `Rn` 1, `Rm` 3 where it has one.
    (0x0e43_0422, "fmaxnm\tv2.4h, v1.4h, v3.4h"),
    (0x0e43_0c22, "fmla\tv2.4h, v1.4h, v3.4h"),
    (0x0e43_1422, "fadd\tv2.4h, v1.4h, v3.4h"),
    (0x0e43_1c22, "fmulx\tv2.4h, v1.4h, v3.4h"),
    (0x0e43_2422, "fcmeq\tv2.4h, v1.4h, v3.4h"),
    (0x0e43_3422, "fmax\tv2.4h, v1.4h, v3.4h"),
    (0x0e43_3c22, "frecps\tv2.4h, v1.4h, v3.4h"),
    (0x0ec3_0422, "fminnm\tv2.4h, v1.4h, v3.4h"),
    (0x0ec3_0c22, "fmls\tv2.4h, v1.4h, v3.4h"),
    (0x0ec3_1422, "fsub\tv2.4h, v1.4h, v3.4h"),
    (0x0ec3_3422, "fmin\tv2.4h, v1.4h, v3.4h"),
    (0x0ec3_3c22, "frsqrts\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_0422, "fmaxnmp\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_1422, "faddp\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_1c22, "fmul\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_2422, "fcmge\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_2c22, "facge\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_3422, "fmaxp\tv2.4h, v1.4h, v3.4h"),
    (0x2e43_3c22, "fdiv\tv2.4h, v1.4h, v3.4h"),
    (0x2ec3_0422, "fminnmp\tv2.4h, v1.4h, v3.4h"),
    (0x2ec3_1422, "fabd\tv2.4h, v1.4h, v3.4h"),
    (0x2ec3_2422, "fcmgt\tv2.4h, v1.4h, v3.4h"),
    (0x2ec3_2c22, "facgt\tv2.4h, v1.4h, v3.4h"),
    (0x2ec3_3422, "fminp\tv2.4h, v1.4h, v3.4h"),
    (0x5e43_1c22, "fmulx\th2, h1, h3"),
    (0x5e43_2422, "fcmeq\th2, h1, h3"),
    (0x5e43_3c22, "frecps\th2, h1, h3"),
    (0x5ec3_3c22, "frsqrts\th2, h1, h3"),
    (0x7e43_2422, "fcmge\th2, h1, h3"),
    (0x7e43_2c22, "facge\th2, h1, h3"),
    (0x7ec3_1422, "fabd\th2, h1, h3"),
    (0x7ec3_2422, "fcmgt\th2, h1, h3"),
    (0x7ec3_2c22, "facgt\th2, h1, h3"),
    (0x0e79_8822, "frintn\tv2.4h, v1.4h"),
    (0x0e79_9822, "frintm\tv2.4h, v1.4h"),
    (0x0e79_a822, "fcvtns\tv2.4h, v1.4h"),
    (0x0e79_b822, "fcvtms\tv2.4h, v1.4h"),
    (0x0e79_c822, "fcvtas\tv2.4h, v1.4h"),
    (0x0e79_d822, "scvtf\tv2.4h, v1.4h"),
    (0x0ef8_c822, "fcmgt\tv2.4h, v1.4h, #0.0"),
    (0x0ef8_d822, "fcmeq\tv2.4h, v1.4h, #0.0"),
    (0x0ef8_e822, "fcmlt\tv2.4h, v1.4h, #0.0"),
    (0x0ef8_f822, "fabs\tv2.4h, v1.4h"),
    (0x0ef9_8822, "frintp\tv2.4h, v1.4h"),
    (0x0ef9_9822, "frintz\tv2.4h, v1.4h"),
    (0x0ef9_a822, "fcvtps\tv2.4h, v1.4h"),
    (0x0ef9_b822, "fcvtzs\tv2.4h, v1.4h"),
    (0x0ef9_d822, "frecpe\tv2.4h, v1.4h"),
    (0x2e79_8822, "frinta\tv2.4h, v1.4h"),
    (0x2e79_9822, "frintx\tv2.4h, v1.4h"),
    (0x2e79_a822, "fcvtnu\tv2.4h, v1.4h"),
    (0x2e79_b822, "fcvtmu\tv2.4h, v1.4h"),
    (0x2e79_c822, "fcvtau\tv2.4h, v1.4h"),
    (0x2e79_d822, "ucvtf\tv2.4h, v1.4h"),
    (0x2ef8_c822, "fcmge\tv2.4h, v1.4h, #0.0"),
    (0x2ef8_d822, "fcmle\tv2.4h, v1.4h, #0.0"),
    (0x2ef8_f822, "fneg\tv2.4h, v1.4h"),
    (0x2ef9_9822, "frinti\tv2.4h, v1.4h"),
    (0x2ef9_a822, "fcvtpu\tv2.4h, v1.4h"),
    (0x2ef9_b822, "fcvtzu\tv2.4h, v1.4h"),
    (0x2ef9_d822, "frsqrte\tv2.4h, v1.4h"),
    (0x2ef9_f822, "fsqrt\tv2.4h, v1.4h"),
    (0x5e79_a822, "fcvtns\th2, h1"),
    (0x5e79_b822, "fcvtms\th2, h1"),
    (0x5e79_c822, "fcvtas\th2, h1"),
    (0x5e79_d822, "scvtf\th2, h1"),
    (0x5ef8_c822, "fcmgt\th2, h1, #0.0"),
    (0x5ef8_d822, "fcmeq\th2, h1, #0.0"),
    (0x5ef8_e822, "fcmlt\th2, h1, #0.0"),
    (0x5ef9_a822, "fcvtps\th2, h1"),
    (0x5ef9_b822, "fcvtzs\th2, h1"),
    (0x5ef9_d822, "frecpe\th2, h1"),
    (0x5ef9_f822, "frecpx\th2, h1"),
    (0x7e79_a822, "fcvtnu\th2, h1"),
    (0x7e79_b822, "fcvtmu\th2, h1"),
    (0x7e79_c822, "fcvtau\th2, h1"),
    (0x7e79_d822, "ucvtf\th2, h1"),
    (0x7ef8_c822, "fcmge\th2, h1, #0.0"),
    (0x7ef8_d822, "fcmle\th2, h1, #0.0"),
    (0x7ef9_a822, "fcvtpu\th2, h1"),
    (0x7ef9_b822, "fcvtzu\th2, h1"),
    (0x7ef9_d822, "frsqrte\th2, h1"),
    (0x5e30_c822, "fmaxnmp\th2, v1.2h"),
    (0x5e30_d822, "faddp\th2, v1.2h"),
    (0x5e30_f822, "fmaxp\th2, v1.2h"),
    (0x5eb0_c822, "fminnmp\th2, v1.2h"),
    (0x5eb0_f822, "fminp\th2, v1.2h"),
    (0x0e30_c822, "fmaxnmv\th2, v1.4h"),
    (0x0e30_f822, "fmaxv\th2, v1.4h"),
    (0x0eb0_c822, "fminnmv\th2, v1.4h"),
    (0x0eb0_f822, "fminv\th2, v1.4h"),
    (0x0f03_1022, "fmla\tv2.4h, v1.4h, v3.h[0]"),
    (0x0f03_5022, "fmls\tv2.4h, v1.4h, v3.h[0]"),
    (0x0f03_9022, "fmul\tv2.4h, v1.4h, v3.h[0]"),
    (0x2f03_9022, "fmulx\tv2.4h, v1.4h, v3.h[0]"),
    (0x5f03_1022, "fmla\th2, h1, v3.h[0]"),
    (0x5f03_5022, "fmls\th2, h1, v3.h[0]"),
    (0x5f03_9022, "fmul\th2, h1, v3.h[0]"),
    (0x7f03_9022, "fmulx\th2, h1, v3.h[0]"),
    (0x0f00_fc22, "fmov\tv2.4h, #0x4040"),
    (0x0e23_ec22, "fmlal\tv2.2s, v1.2h, v3.2h"),
    (0x0ea3_ec22, "fmlsl\tv2.2s, v1.2h, v3.2h"),
    (0x2e23_cc22, "fmlal2\tv2.2s, v1.2h, v3.2h"),
    (0x2ea3_cc22, "fmlsl2\tv2.2s, v1.2h, v3.2h"),
    (0x0f83_0022, "fmlal\tv2.2s, v1.2h, v3.h[0]"),
    (0x0f83_4022, "fmlsl\tv2.2s, v1.2h, v3.h[0]"),
    (0x2f83_8022, "fmlal2\tv2.2s, v1.2h, v3.h[0]"),
    (0x2f83_c022, "fmlsl2\tv2.2s, v1.2h, v3.h[0]"),
    (0x2e43_fc22, "bfdot\tv2.2s, v1.4h, v3.4h"),
    (0x6e43_ec22, "bfmmla\tv2.4s, v1.8h, v3.8h"),
    (0x2ec3_fc22, "bfmlalb\tv2.4s, v1.8h, v3.8h"),
    (0x6ec3_fc22, "bfmlalt\tv2.4s, v1.8h, v3.8h"),
    (0x0f43_f022, "bfdot\tv2.2s, v1.4h, v3.2h[0]"),
    (0x0fc3_f022, "bfmlalb\tv2.4s, v1.8h, v3.h[0]"),
    (0x4fc3_f022, "bfmlalt\tv2.4s, v1.8h, v3.h[0]"),
    (0x0ea1_6822, "bfcvtn\tv2.4h, v1.4s"),
    (0x4ea1_6822, "bfcvtn2\tv2.8h, v1.4s"),
    (0x1e63_4022, "bfcvt\th2, s1"),
];

#[test]
fn every_half_precision_word_disassembles_as_llvm_does() {
    for (word, want) in LLVM_HALF {
        let got = disassemble(*word, 0, Features::ALL).text;
        assert_eq!(&got, want, "{word:08x}");
    }
}
