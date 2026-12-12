//! `FEAT_I8MM`.

use super::*;

const fn mmla(op: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    // 0 SMMLA, 1 UMMLA, 2 USMMLA.
    [0x4e80_a400, 0x6e80_a400, 0x4e80_ac00][op as usize] | (rm << 16) | (rn << 5) | rd
}
const fn usdot(q: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0e80_9c00 | ((q as u32) << 30) | (rm << 16) | (rn << 5) | rd
}
/// `USDOT` (`us` true) or `SUDOT` by element.
const fn mixed_elem(us: bool, q: bool, rd: u32, rn: u32, rm: u32, index: u32) -> u32 {
    0x0f00_f000
        | ((q as u32) << 30)
        | ((us as u32) << 23)
        | ((index & 1) << 21)
        | (rm << 16)
        | ((index >> 1) << 11)
        | (rn << 5)
        | rd
}

fn bytes(b: [u8; 16]) -> u128 {
    u128::from_le_bytes(b)
}
fn words(v: u128) -> [u32; 4] {
    [0, 1, 2, 3].map(|e| (v >> (32 * e)) as u32)
}

/// The 2x8 by 8x2 product the pseudocode's `MatMulAdd` names, computed the
/// slow way beside the instruction.
fn reference(acc: [u32; 4], a: [u8; 16], b: [u8; 16], a_signed: bool, b_signed: bool) -> [u32; 4] {
    let val = |x: u8, s: bool| if s { i64::from(x as i8) } else { i64::from(x) };
    let mut out = acc;
    for i in 0..2 {
        for j in 0..2 {
            let dot: i64 = (0..8)
                .map(|k| val(a[8 * i + k], a_signed) * val(b[8 * j + k], b_signed))
                .sum();
            out[2 * i + j] = out[2 * i + j].wrapping_add(dot as u32);
        }
    }
    out
}

#[test]
fn the_matrix_multiplies_accumulate_a_two_by_two_product() {
    let a: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0x80, 0x7f, 0, 1, 1, 1, 1];
    let b: [u8; 16] = [8, 7, 6, 5, 4, 3, 2, 1, 0x80, 0xff, 2, 3, 0, 0, 0, 9];
    let acc = [1u32, 0xffff_ffff, 100, 0x8000_0000];
    let acc128 = acc
        .iter()
        .enumerate()
        .fold(0u128, |v, (e, x)| v | (u128::from(*x) << (32 * e)));
    for (op, a_signed, b_signed) in [(0, true, true), (1, false, false), (2, false, true)] {
        let h = fp_core(Config::max(), &[mmla(op, 2, 0, 1)]);
        h.cpu.set_v(0, bytes(a));
        h.cpu.set_v(1, bytes(b));
        h.cpu.set_v(2, acc128);
        h.steps(1);
        assert_eq!(
            words(h.cpu.v(2)),
            reference(acc, a, b, a_signed, b_signed),
            "op {op}"
        );
    }
    // A hand-checked cell: SMMLA row 0 of a by column 0 of b is
    // 8+14+18+20+20+18+14+8 = 120, plus the accumulator's 1.
    assert_eq!(reference(acc, a, b, true, true)[0], 121);
}

#[test]
fn usdot_and_sudot_mix_the_signedness() {
    let n = bytes([
        0xff, 0xff, 0xff, 0xff, 1, 2, 3, 4, 0, 0, 0, 0, 0x80, 0, 0, 0,
    ]);
    let m = bytes([
        0xff, 1, 1, 1, 0xff, 0xff, 0xff, 0xff, 9, 9, 9, 9, 2, 0, 0, 0,
    ]);
    let h = fp_core(
        Config::max(),
        &[
            usdot(true, 2, 0, 1),
            mixed_elem(true, true, 3, 0, 1, 1),
            mixed_elem(false, false, 4, 0, 1, 1),
        ],
    );
    h.cpu.set_v(0, n);
    h.cpu.set_v(1, m);
    for r in 2..5 {
        h.cpu.set_v(r, 0);
    }
    h.steps(3);
    // USDOT: unsigned n, signed m. 255*(-1) + 255*3 = 510; (1+2+3+4)*(-1);
    // 0; 128*2.
    assert_eq!(words(h.cpu.v(2)), [510, (-10i32) as u32, 0, 256]);
    // USDOT by element 1: every lane against m's bytes 4..8, all -1.
    assert_eq!(
        words(h.cpu.v(3)),
        [(-1020i32) as u32, (-10i32) as u32, 0, (-128i32) as u32]
    );
    // SUDOT by element 1, 64-bit: signed n, unsigned m (all 255).
    assert_eq!(words(h.cpu.v(4)), [(-1020i32) as u32, 2550, 0, 0]);
    assert!(undefs_on(Config::neoverse_n1(), usdot(true, 0, 1, 2)));
    assert!(undefs_on(Config::neoverse_n1(), mmla(0, 0, 1, 2)));
    assert_eq!((Config::max().id_aa64isar1() >> 52) & 0xf, 1);
}
