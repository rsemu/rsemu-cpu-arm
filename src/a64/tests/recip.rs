//! The reciprocal family and `FCVTXN` against the Arm ARM's pseudocode.
//!
//! `recip/vectors.txt` is the output of `scripts/gen-a64-recip-vectors.py`:
//! DDI 0487's `FPRecipEstimate`, `FPRSqrtEstimate`, `FPRecpX`,
//! `FPRecipStepFused`, `FPRSqrtStepFused` and `FPConvert` under
//! `FPRounding_ODD`, transliterated into exact rational arithmetic with
//! `FPUnpack` and `FPRoundBase` written out — no code and no method in
//! common with [`fp`](super::super::fp), whose steps are a fused
//! multiply-add in software IEEE-754. Each line is run three ways: through
//! the function, through the scalar instruction and through the vector one.
//!
//! The same script with `--full` writes a corpus a few hundred times the
//! size (every edge value against every other, under all sixteen
//! combinations of `RMode`, `FZ`/`FZ16` and `DN`, and four thousand random
//! operands each); `the_full_corpus_agrees` reads it from the file
//! `RSEMU_A64_RECIP_VECTORS` names.

use super::super::fp::{self, Prec};
use super::*;

/// One line of the vector file.
#[derive(Debug, Clone, Copy)]
struct Vector {
    kind: u32,
    prec: Prec,
    fpcr: u64,
    a: u64,
    b: u64,
    want: u64,
    fpsr: u64,
}

fn parse(text: &str) -> Vec<Vector> {
    text.lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let f: Vec<u64> = line
                .split(' ')
                .map(|x| u64::from_str_radix(x, 16).expect("hexadecimal"))
                .collect();
            assert_eq!(f.len(), 7, "{line}");
            Vector {
                kind: f[0] as u32,
                prec: match f[1] {
                    1 => Prec::Half,
                    2 => Prec::Single,
                    _ => Prec::Double,
                },
                fpcr: f[2],
                a: f[3],
                b: f[4],
                want: f[5],
                fpsr: f[6],
            }
        })
        .collect()
}

/// The function a vector names, with the flags folded as `FPSR` holds them.
fn call(v: &Vector) -> (u64, u64) {
    let env = fp::env(v.fpcr, v.prec);
    let (r, flags) = match v.kind {
        0 => fp::recip_estimate(v.prec, v.a, env),
        1 => fp::rsqrt_estimate(v.prec, v.a, env),
        2 => fp::recpx(v.prec, v.a, env),
        3 => fp::recip_step(v.prec, v.a, v.b, false, env),
        4 => fp::recip_step(v.prec, v.a, v.b, true, env),
        _ => fp::convert_round_odd(v.a, v.fpcr),
    };
    let mut fpsr = 0;
    fp::accumulate(&mut fpsr, flags);
    (r, fpsr)
}

fn check_functions(vectors: &[Vector]) {
    for v in vectors {
        let (r, fpsr) = call(v);
        assert_eq!((r, fpsr), (v.want, v.fpsr), "{v:x?}");
    }
}

#[test]
fn the_functions_agree_with_the_pseudocode() {
    let vectors = parse(include_str!("recip/vectors.txt"));
    assert!(vectors.len() > 500);
    check_functions(&vectors);
}

/// `scripts/gen-a64-recip-vectors.py --full > file`, then
/// `RSEMU_A64_RECIP_VECTORS=file cargo test -- --ignored the_full_corpus`.
#[test]
#[ignore = "reads the corpus RSEMU_A64_RECIP_VECTORS names"]
fn the_full_corpus_agrees() {
    let path = std::env::var("RSEMU_A64_RECIP_VECTORS").expect("RSEMU_A64_RECIP_VECTORS");
    let vectors = parse(&std::fs::read_to_string(path).expect("readable"));
    assert!(vectors.len() > 100_000);
    check_functions(&vectors);
}

/// The scalar and the 128-bit vector encoding of a vector's instruction,
/// as `Rd = 0`, `Rn = 1`, `Rm = 2`: `binutils`' words for each.
fn words(v: &Vector) -> (u32, Option<u32>) {
    let p = match v.prec {
        Prec::Half => 0,
        Prec::Single => 1,
        Prec::Double => 2,
    };
    let (scalar, vector): ([u32; 3], Option<[u32; 3]>) = match v.kind {
        0 => (
            [0x5ef9_d820, 0x5ea1_d820, 0x5ee1_d820],
            Some([0x4ef9_d820, 0x4ea1_d820, 0x4ee1_d820]),
        ),
        1 => (
            [0x7ef9_d820, 0x7ea1_d820, 0x7ee1_d820],
            Some([0x6ef9_d820, 0x6ea1_d820, 0x6ee1_d820]),
        ),
        2 => ([0x5ef9_f820, 0x5ea1_f820, 0x5ee1_f820], None),
        3 => (
            [0x5e42_3c20, 0x5e22_fc20, 0x5e62_fc20],
            Some([0x4e42_3c20, 0x4e22_fc20, 0x4e62_fc20]),
        ),
        4 => (
            [0x5ec2_3c20, 0x5ea2_fc20, 0x5ee2_fc20],
            Some([0x4ec2_3c20, 0x4ea2_fc20, 0x4ee2_fc20]),
        ),
        // `FCVTXN S0, D1` and `FCVTXN2 V0.4S, V1.2D`.
        _ => ([0x7e61_6820; 3], Some([0x6e61_6820; 3])),
    };
    (scalar[p], vector.map(|w| w[p]))
}

fn run(word: u32, fpcr: u64, inputs: &[(u32, u128)]) -> Harness {
    let h = Harness::new(Config::max(), &[word]);
    enable_fp(&h);
    let mut regs = h.cpu.sysregs();
    regs.fpcr = fpcr;
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    for &(n, value) in inputs {
        h.cpu.set_v(n, value);
    }
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "{word:08x} did not retire");
    h
}

/// `value` in every lane of a 128-bit register.
fn splat(prec: Prec, value: u64) -> u128 {
    let bits = 8 * prec.bytes() as u32;
    (0..128 / bits).fold(0, |acc, lane| acc | (u128::from(value) << (lane * bits)))
}

#[test]
fn the_instructions_agree_with_the_pseudocode() {
    // Junk above the operand, and in the destination: a scalar form reads
    // one lane and zeroes the rest of what it writes.
    const JUNK: u128 = 0x5a5a_5a5a_a5a5_a5a5_0123_4567_89ab_cdef;
    for v in parse(include_str!("recip/vectors.txt")) {
        let (scalar, vector) = words(&v);
        let bits = 8 * v.prec.bytes() as u32;
        let keep = (1u128 << bits) - 1;
        let lane = |x: u64| (JUNK & !keep) | u128::from(x);
        let h = run(scalar, v.fpcr, &[(0, JUNK), (1, lane(v.a)), (2, lane(v.b))]);
        assert_eq!(h.cpu.v(0), u128::from(v.want), "scalar {v:x?}");
        assert_eq!(h.cpu.sysregs().fpsr, v.fpsr, "scalar {v:x?}");

        let Some(vector) = vector else { continue };
        let inputs = [(0, JUNK), (1, splat(v.prec, v.a)), (2, splat(v.prec, v.b))];
        let h = run(vector, v.fpcr, &inputs);
        let want = if v.kind == 5 {
            // `FCVTXN2` fills the top half and keeps the bottom one.
            (splat(Prec::Single, v.want) << 64) | (JUNK & u128::from(u64::MAX))
        } else {
            splat(v.prec, v.want)
        };
        assert_eq!(h.cpu.v(0), want, "vector {v:x?}");
        assert_eq!(h.cpu.sysregs().fpsr, v.fpsr, "vector {v:x?}");
    }
}

#[test]
fn the_64_bit_vector_forms_zero_the_top_half() {
    let one = splat(Prec::Single, 0x3f80_0000);
    // FRECPE V10.2S, V11.2S: the estimate of 1.0 is 0.998046875.
    let h = run(0x0ea1_d96a, 0, &[(10, u128::MAX), (11, one)]);
    assert_eq!(h.cpu.v(10), 0x3f7f_8000_3f7f_8000);
    // FRSQRTS V12.2S, V13.2S, V14.2S: (3 - 1) / 2.
    let h = run(0x0eae_fdac, 0, &[(12, u128::MAX), (13, one), (14, one)]);
    assert_eq!(h.cpu.v(12), 0x3f80_0000_3f80_0000);
    // FCVTXN V0.2S, V1.2D: 1 + 2^-52 is inexact, so the last bit is set.
    let d = u128::from(0x3ff0_0000_0000_0001u64);
    let h = run(0x2e61_6820, 0, &[(0, u128::MAX), (1, d | (d << 64))]);
    assert_eq!(h.cpu.v(0), 0x3f80_0001_3f80_0001);
    assert_eq!(h.cpu.sysregs().fpsr, fp::fpsr::IXC);
}

/// DDI 0487 `UnsignedRecipEstimate` and `UnsignedRSqrtEstimate`: all ones
/// below the domain, and the nine-bit estimate at the top of the lane inside
/// it. The expected values are the pseudocode's by hand: for `0x8000_0000`,
/// `a = 513`, `b = 2^19 DIV 513 = 1022`, `(b + 1) DIV 2 = 511`.
#[test]
fn urecpe_and_ursqrte_estimate_a_fixed_point_lane() {
    let lanes = |a: u32, b: u32, c: u32, d: u32| {
        u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
    };
    let input = lanes(0x8000_0000, 0x7fff_ffff, 0xffff_ffff, 0xc000_0000);
    // URECPE V3.4S, V4.4S. 0xc000_0000: a = 769, b = 681, estimate 341.
    let h = run(0x4ea1_c883, 0, &[(4, input)]);
    assert_eq!(
        h.cpu.v(3),
        lanes(0xff80_0000, 0xffff_ffff, 0x8000_0000, 0xaa80_0000)
    );
    assert_eq!(h.cpu.sysregs().fpsr, 0);
    // URECPE V3.2S, V4.2S zeroes the top half.
    let h = run(0x0ea1_c883, 0, &[(3, u128::MAX), (4, input)]);
    assert_eq!(h.cpu.v(3), 0xffff_ffff_ff80_0000);

    let input = lanes(0x4000_0000, 0x3fff_ffff, 0xffff_ffff, 0x8000_0000);
    // URSQRTE V3.4S, V4.4S. 0x4000_0000: a = 257, the largest b with
    // 257 (b + 1)^2 < 2^28 is 1021, estimate 511. 0x8000_0000: a = 514,
    // b = 721, estimate 361.
    let h = run(0x6ea1_c883, 0, &[(4, input)]);
    assert_eq!(
        h.cpu.v(3),
        lanes(0xff80_0000, 0xffff_ffff, 0x8000_0000, 0xb480_0000)
    );
    assert_eq!(h.cpu.sysregs().fpsr, 0);
}

#[test]
fn scalar_cmtst_tests_a_doubleword() {
    // CMTST D5, D6, D7.
    for (a, b, want) in [
        (0x8000_0000_0000_0000u64, 0x8000_0000_0000_0001u64, u64::MAX),
        (0x0f0f_0000_0000_0000, 0xf0f0_ffff_ffff_ffff, 0),
        (0, u64::MAX, 0),
    ] {
        let junk = u128::from(u64::MAX) << 64;
        let h = run(
            0x5ee7_8cc5,
            0,
            &[
                (5, u128::MAX),
                (6, junk | u128::from(a)),
                (7, u128::from(b)),
            ],
        );
        assert_eq!(h.cpu.v(5), u128::from(want));
    }
}

#[test]
fn scalar_fmaxnmp_and_fminnmp_prefer_a_number() {
    let pair32 = |lo: u32, hi: u32| u128::from(lo) | (u128::from(hi) << 32);
    let pair64 = |lo: u64, hi: u64| u128::from(lo) | (u128::from(hi) << 64);
    const QNAN32: u32 = 0x7fc0_0000;
    const SNAN32: u32 = 0x7f80_0001;
    // FMAXNMP S8, V9.2S / FMINNMP S8, V9.2S.
    for (word, a, b, want, fpsr) in [
        (
            0x7e30_c928u32,
            0x3f80_0000u32,
            0x4000_0000u32,
            0x4000_0000u32,
            0,
        ),
        (0x7eb0_c928, 0x3f80_0000, 0x4000_0000, 0x3f80_0000, 0),
        (0x7e30_c928, QNAN32, 0xbf80_0000, 0xbf80_0000, 0),
        (0x7eb0_c928, 0x4000_0000, QNAN32, 0x4000_0000, 0),
        (0x7e30_c928, QNAN32, QNAN32 | 5, QNAN32, 0),
        (0x7e30_c928, SNAN32, 0x3f80_0000, 0x7fc0_0001, fp::fpsr::IOC),
        (0x7eb0_c928, 0x8000_0000, 0, 0x8000_0000, 0),
    ] {
        // Lanes 2 and 3 are not read.
        let input = pair32(a, b) | (u128::from(u64::MAX) << 64);
        let h = run(word, 0, &[(8, u128::MAX), (9, input)]);
        assert_eq!(h.cpu.v(8), u128::from(want), "{word:08x} {a:08x} {b:08x}");
        assert_eq!(h.cpu.sysregs().fpsr, fpsr, "{word:08x} {a:08x} {b:08x}");
    }
    // FMAXNMP D8, V9.2D / FMINNMP D8, V9.2D.
    let (one, two, qnan) = (
        0x3ff0_0000_0000_0000u64,
        0x4000_0000_0000_0000u64,
        0x7ff8_0000_0000_0000u64,
    );
    for (word, a, b, want) in [
        (0x7e70_c928u32, one, two, two),
        (0x7ef0_c928, one, two, one),
        (0x7e70_c928, qnan, one, one),
        (0x7ef0_c928, two, qnan, two),
    ] {
        let h = run(word, 0, &[(8, u128::MAX), (9, pair64(a, b))]);
        assert_eq!(h.cpu.v(8), u128::from(want), "{word:08x}");
    }
    // With a default NaN asked for, a signalling one comes back as it.
    let h = run(
        0x7e30_c928,
        fp::fpcr::DN,
        &[(9, pair32(SNAN32 | 0x8000_0000, 0))],
    );
    assert_eq!(h.cpu.v(8), u128::from(QNAN32));
}

/// The fields the new rows pin, and what they print: `binutils`' text for
/// each word.
#[test]
fn the_rows_decode_what_the_architecture_allocates_and_no_more() {
    let max = Config::max().features;
    for (word, text) in [
        (0x5ea1_d820u32, "frecpe s0, s1"),
        (0x5ee1_d820, "frecpe d0, d1"),
        (0x7ea1_d820, "frsqrte s0, s1"),
        (0x7ee1_d820, "frsqrte d0, d1"),
        (0x5ea1_f820, "frecpx s0, s1"),
        (0x5ee1_f820, "frecpx d0, d1"),
        (0x5e22_fc20, "frecps s0, s1, s2"),
        (0x5e62_fc20, "frecps d0, d1, d2"),
        (0x5ea2_fc20, "frsqrts s0, s1, s2"),
        (0x5ee2_fc20, "frsqrts d0, d1, d2"),
        (0x7e61_6820, "fcvtxn s0, d1"),
        (0x4ea1_d820, "frecpe v0.4s, v1.4s"),
        (0x4ee1_d820, "frecpe v0.2d, v1.2d"),
        (0x0ea1_d96a, "frecpe v10.2s, v11.2s"),
        (0x6ea1_d820, "frsqrte v0.4s, v1.4s"),
        (0x6ee1_d820, "frsqrte v0.2d, v1.2d"),
        (0x4e22_fc20, "frecps v0.4s, v1.4s, v2.4s"),
        (0x4e62_fc20, "frecps v0.2d, v1.2d, v2.2d"),
        (0x4ea2_fc20, "frsqrts v0.4s, v1.4s, v2.4s"),
        (0x0eae_fdac, "frsqrts v12.2s, v13.2s, v14.2s"),
        (0x4ee2_fc20, "frsqrts v0.2d, v1.2d, v2.2d"),
        (0x2e61_6820, "fcvtxn v0.2s, v1.2d"),
        (0x6e61_6820, "fcvtxn2 v0.4s, v1.2d"),
        (0x0ea1_c883, "urecpe v3.2s, v4.2s"),
        (0x4ea1_c883, "urecpe v3.4s, v4.4s"),
        (0x2ea1_c883, "ursqrte v3.2s, v4.2s"),
        (0x6ea1_c883, "ursqrte v3.4s, v4.4s"),
        (0x5ee7_8cc5, "cmtst d5, d6, d7"),
        (0x7e30_c928, "fmaxnmp s8, v9.2s"),
        (0x7e70_c928, "fmaxnmp d8, v9.2d"),
        (0x7eb0_c928, "fminnmp s8, v9.2s"),
        (0x7ef0_c928, "fminnmp d8, v9.2d"),
    ] {
        let d = crate::a64::disasm::disassemble(word, 0, max);
        assert_eq!(d.text.replace('\t', " "), text, "{word:08x}");
        let h = Harness::new(Config::cortex_a53(), &[word]);
        enable_fp(&h);
        h.steps(1);
        assert_eq!(h.cpu.pc(), 4, "{text} is base Advanced SIMD");
    }
    for (word, what) in [
        (0x0ee1_d820u32, "frecpe v0.1d"),
        (0x2ee1_d820, "frsqrte v0.1d"),
        (0x0e62_fc20, "frecps v0.1d"),
        (0x0ee1_c883, "urecpe with sz set"),
        (0x6ee1_c883, "ursqrte with sz set"),
        (0x2e21_6820, "fcvtxn from a single"),
        (0x7e21_6820, "scalar fcvtxn from a single"),
        (0x5ea7_8cc5, "cmtst s5"),
        (0x5e27_8cc5, "cmtst b5"),
        (0x7ea1_f820, "frecpx with U set"),
    ] {
        let h = Harness::new(Config::max(), &[word]);
        enable_fp(&h);
        h.steps(1);
        assert!(
            h.cpu.pc() != 4 && h.cpu.sysregs().esr_el1 >> 26 == ec::UNKNOWN,
            "{what} ({word:08x}) is unallocated"
        );
    }
}
