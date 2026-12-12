//! `FEAT_FRINTTS`.

use super::*;

/// Scalar: `op` 0 `32Z`, 1 `32X`, 2 `64Z`, 3 `64X`; `double` picks `ftype`.
const fn frint(op: u32, double: bool, rd: u32, rn: u32) -> u32 {
    0x1e28_4000 | ((double as u32) << 22) | ((op >> 1) << 16) | ((op & 1) << 15) | (rn << 5) | rd
}
/// Vector: the same `op`, `sz` and `Q`.
const fn frint_vec(op: u32, sz: bool, q: bool, rd: u32, rn: u32) -> u32 {
    0x0e21_e800
        | ((q as u32) << 30)
        | ((op & 1) << 29)
        | ((sz as u32) << 22)
        | ((op >> 1) << 12)
        | (rn << 5)
        | rd
}

const IOC: u64 = 1 << 0;
const IXC: u64 = 1 << 4;

fn single(op: u32, x: f32, fpcr: u64) -> (u32, u64) {
    let h = fp_core(Config::max(), &[frint(op, false, 1, 2)]);
    h.cpu.set_v(2, u128::from(x.to_bits()));
    h.cpu.set_v(1, u128::MAX);
    let mut regs = h.cpu.sysregs();
    regs.fpcr = fpcr;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.v(1) >> 32, 0, "a scalar write clears the rest");
    (h.cpu.v(1) as u32, h.cpu.sysregs().fpsr & 0x9f)
}

#[test]
fn frint32_rounds_and_clamps_to_the_int32_range() {
    let min32 = (-2_147_483_648.0f32).to_bits();
    let cases: &[(u32, f32, u32, u64)] = &[
        (0, 2.7, 2.0f32.to_bits(), IXC),
        (0, -2.7, (-2.0f32).to_bits(), IXC),
        (0, -0.4, (-0.0f32).to_bits(), IXC),
        (0, 5.0, 5.0f32.to_bits(), 0),
        // In range at both ends, and the largest single below 2^31.
        (0, -2_147_483_648.0, min32, 0),
        (0, 2_147_483_520.0, 2_147_483_520.0f32.to_bits(), 0),
        // Out of range: the most negative int32, Invalid Operation alone.
        (0, 3e9, min32, IOC),
        (0, -3e9, min32, IOC),
        (0, f32::INFINITY, min32, IOC),
        (0, f32::NAN, min32, IOC),
        // `X` takes FPCR's rounding, here round to nearest, ties to even.
        (1, 2.5, 2.0f32.to_bits(), IXC),
        (1, 3.5, 4.0f32.to_bits(), IXC),
        // `X` that rounds *into* range: 2147483520 rounds to itself; and a
        // `64` form accepts what `32` refuses.
        (2, 3e9, 3e9f32.to_bits(), 0),
        (2, 1e19, (-9_223_372_036_854_775_808.0f32).to_bits(), IOC),
        (3, -0.5, (-0.0f32).to_bits(), IXC),
    ];
    for &(op, x, want, flags) in cases {
        assert_eq!(single(op, x, 0), (want, flags), "op {op} of {x:e}");
    }
    // Round toward +infinity under `X`: 2.1 goes up.
    assert_eq!(single(1, 2.1, 1 << 22), (3.0f32.to_bits(), IXC));
}

#[test]
fn frint64_in_double_precision() {
    let h = fp_core(
        Config::max(),
        &[
            frint(2, true, 1, 2),
            frint(0, true, 3, 4),
            frint(3, true, 5, 6),
        ],
    );
    h.cpu.set_v(2, u128::from(1e19f64.to_bits()));
    h.cpu.set_v(4, u128::from(4_294_967_295.9f64.to_bits()));
    h.cpu
        .set_v(6, u128::from((-9_223_372_036_854_775_808.0f64).to_bits()));
    h.steps(3);
    let min64 = (-9_223_372_036_854_775_808.0f64).to_bits();
    assert_eq!(h.cpu.v(1) as u64, min64, "1e19 is beyond int64");
    assert_eq!(
        h.cpu.v(3) as u64,
        (-2_147_483_648.0f64).to_bits(),
        "and 2^32 beyond int32"
    );
    assert_eq!(h.cpu.v(5) as u64, min64, "-2^63 itself is in range");
    assert_eq!(h.cpu.sysregs().fpsr & 0x9f, IOC);
}

#[test]
fn frint_vector_rounds_every_lane_and_refuses_1d() {
    let lanes = [1.5f32, -7.9, 3e9, f32::NAN];
    let v = lanes.iter().enumerate().fold(0u128, |acc, (i, x)| {
        acc | (u128::from(x.to_bits()) << (32 * i))
    });
    let h = fp_core(
        Config::max(),
        &[
            frint_vec(0, false, true, 1, 2),
            frint_vec(0, false, false, 3, 2),
        ],
    );
    h.cpu.set_v(2, v);
    h.cpu.set_v(3, u128::MAX);
    h.steps(2);
    let min32 = (-2_147_483_648.0f32).to_bits();
    let want = [1.0f32.to_bits(), (-7.0f32).to_bits(), min32, min32];
    let got: Vec<u32> = (0..4).map(|i| (h.cpu.v(1) >> (32 * i)) as u32).collect();
    assert_eq!(got, want);
    assert_eq!(h.cpu.v(3) >> 64, 0, "a 64-bit vector clears the top half");
    assert_eq!(h.cpu.sysregs().fpsr & 0x9f, IOC | IXC);
    assert!(undefs_on(Config::max(), frint_vec(0, true, false, 1, 2)));
    assert!(!undefs_on(Config::max(), frint_vec(3, true, true, 1, 2)));
    assert!(undefs_on(Config::neoverse_n1(), frint(0, false, 1, 2)));
    assert_eq!((Config::max().id_aa64isar1() >> 32) & 0xf, 1);
}
