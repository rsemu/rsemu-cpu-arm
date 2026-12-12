//! `FEAT_FCMA`.

use super::*;

/// `FCMLA` (vector): `size`, rotation index 0..4.
const fn fcmla(q: bool, size: u32, rot: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x2e00_c400 | ((q as u32) << 30) | (size << 22) | (rm << 16) | (rot << 11) | (rn << 5) | rd
}
/// `FCADD`: `rot270` picks 270 over 90.
const fn fcadd(q: bool, size: u32, rot270: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x2e00_e400
        | ((q as u32) << 30)
        | (size << 22)
        | (rm << 16)
        | ((rot270 as u32) << 12)
        | (rn << 5)
        | rd
}
/// `FCMLA` by element on single precision: `index` is `H`.
const fn fcmla_elem_s(rot: u32, rd: u32, rn: u32, rm: u32, index: u32) -> u32 {
    0x6f80_1000 | (rm << 16) | (rot << 13) | (index << 11) | (rn << 5) | rd
}

/// Complex numbers as `[re, im, re, im]` single-precision lanes.
fn cplx(pairs: [(f32, f32); 2]) -> u128 {
    let mut v = 0u128;
    for (i, (re, im)) in pairs.iter().enumerate() {
        v |= u128::from(re.to_bits()) << (64 * i);
        v |= u128::from(im.to_bits()) << (64 * i + 32);
    }
    v
}

/// The full complex multiply-accumulate a compiler emits: `FCMLA #0` then
/// `FCMLA #90` adds `a * b`; `#180` then `#270` subtracts it.
#[test]
fn two_fcmlas_are_a_complex_multiply() {
    let a = cplx([(1.0, 2.0), (0.5, -1.0)]);
    let b = cplx([(3.0, 4.0), (2.0, 2.0)]);
    let h = fp_core(
        Config::max(),
        &[
            fcmla(true, 2, 0, 2, 0, 1),
            fcmla(true, 2, 1, 2, 0, 1),
            fcmla(true, 2, 2, 3, 0, 1),
            fcmla(true, 2, 3, 3, 0, 1),
        ],
    );
    h.cpu.set_v(0, a);
    h.cpu.set_v(1, b);
    h.cpu.set_v(2, cplx([(10.0, 10.0), (0.0, 0.0)]));
    h.cpu.set_v(3, 0);
    h.steps(4);
    // (1+2i)(3+4i) = -5+10i; (0.5-i)(2+2i) = 3-i.
    assert_eq!(h.cpu.v(2), cplx([(5.0, 20.0), (3.0, -1.0)]));
    assert_eq!(h.cpu.v(3), cplx([(5.0, -10.0), (-3.0, 1.0)]));
}

#[test]
fn fcadd_adds_the_second_operand_rotated() {
    let a = cplx([(1.0, 2.0), (-1.0, 0.0)]);
    let b = cplx([(3.0, 4.0), (0.0, 1.0)]);
    let h = fp_core(
        Config::max(),
        &[
            fcadd(true, 2, false, 2, 0, 1),
            fcadd(false, 2, true, 3, 0, 1),
        ],
    );
    h.cpu.set_v(0, a);
    h.cpu.set_v(1, b);
    h.cpu.set_v(3, u128::MAX);
    h.steps(2);
    // a + i·b: (1-4) + (2+3)i, and (-1-1) + 0i.
    assert_eq!(h.cpu.v(2), cplx([(-3.0, 5.0), (-2.0, 0.0)]));
    // a - i·b on the low pair only, the top half cleared.
    assert_eq!(h.cpu.v(3), cplx([(5.0, -1.0), (0.0, 0.0)]));
}

#[test]
fn fcmla_by_element_uses_one_pair_for_every_lane() {
    let a = cplx([(1.0, 2.0), (3.0, 0.0)]);
    let b = cplx([(9.0, 9.0), (0.0, 1.0)]); // pair 1 is i
    let h = fp_core(
        Config::max(),
        &[fcmla_elem_s(0, 2, 0, 1, 1), fcmla_elem_s(1, 2, 0, 1, 1)],
    );
    h.cpu.set_v(0, a);
    h.cpu.set_v(1, b);
    h.cpu.set_v(2, 0);
    h.steps(2);
    // Every lane times i: (1+2i)i = -2+i, 3i.
    assert_eq!(h.cpu.v(2), cplx([(-2.0, 1.0), (0.0, 3.0)]));
}

#[test]
fn fcma_in_double_and_the_reserved_shapes() {
    let pair = |re: f64, im: f64| u128::from(re.to_bits()) | (u128::from(im.to_bits()) << 64);
    let h = fp_core(
        Config::max(),
        &[fcmla(true, 3, 0, 2, 0, 1), fcmla(true, 3, 1, 2, 0, 1)],
    );
    h.cpu.set_v(0, pair(1.0, 2.0));
    h.cpu.set_v(1, pair(3.0, 4.0));
    h.cpu.set_v(2, 0);
    h.steps(2);
    assert_eq!(h.cpu.v(2), pair(-5.0, 10.0));
    // A 64-bit vector of doublewords, byte elements, and half precision
    // without FEAT_FP16 — a part with FCMA and nothing else, as no named
    // part is.
    let mut fcma_only = Config::max();
    fcma_only.features.fp16 = false;
    fcma_only.features.fhm = false;
    for word in [
        fcmla(false, 3, 0, 2, 0, 1),
        fcmla(true, 0, 0, 2, 0, 1),
        fcmla(true, 1, 0, 2, 0, 1),
        fcadd(true, 1, false, 2, 0, 1),
        // By element on singles: L set, or Q clear.
        fcmla_elem_s(0, 2, 0, 1, 0) | (1 << 21),
        fcmla_elem_s(0, 2, 0, 1, 0) & !(1 << 30),
    ] {
        assert!(undefs_on(fcma_only, word), "{word:08x}");
    }
    assert!(undefs_on(Config::neoverse_n1(), fcmla(true, 2, 0, 2, 0, 1)));
    assert_eq!((Config::max().id_aa64isar1() >> 16) & 0xf, 1);
}
