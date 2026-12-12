//! `FEAT_RDM` and `FEAT_DotProd`.

use super::*;

/// `SQRDMLAH`/`SQRDMLSH` (vector): `size`, `S`.
const fn rdm_vec(q: bool, size: u32, sub: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x2e00_8400
        | ((q as u32) << 30)
        | (size << 22)
        | (rm << 16)
        | ((sub as u32) << 11)
        | (rn << 5)
        | rd
}
/// The scalar form.
const fn rdm_scalar(size: u32, sub: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x7e00_8400 | (size << 22) | (rm << 16) | ((sub as u32) << 11) | (rn << 5) | rd
}
/// By element, `size` 0b01 (`index` 0..8, `rm` 0..16) or 0b10 (`index`
/// 0..4).
#[allow(clippy::too_many_arguments)]
const fn rdm_elem(
    scalar: bool,
    q: bool,
    size: u32,
    sub: bool,
    rd: u32,
    rn: u32,
    rm: u32,
    index: u32,
) -> u32 {
    let (h, l, m) = if size == 1 {
        ((index >> 2) & 1, (index >> 1) & 1, index & 1)
    } else {
        ((index >> 1) & 1, index & 1, (rm >> 4) & 1)
    };
    let base = if scalar {
        0x7f00_d000
    } else {
        0x2f00_d000 | ((q as u32) << 30)
    };
    base | (size << 22)
        | (l << 21)
        | (m << 20)
        | ((rm & 0xf) << 16)
        | ((sub as u32) << 13)
        | (h << 11)
        | (rn << 5)
        | rd
}
/// `SQRDMULH` (vector), the base instruction `SQRDMLAH` with a zero
/// accumulator must agree with.
const fn sqrdmulh(q: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x2e20_b400 | ((q as u32) << 30) | (size << 22) | (rm << 16) | (rn << 5) | rd
}
const fn dot(unsigned: bool, q: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0e80_9400 | ((q as u32) << 30) | ((unsigned as u32) << 29) | (rm << 16) | (rn << 5) | rd
}
const fn dot_elem(unsigned: bool, q: bool, rd: u32, rn: u32, rm: u32, index: u32) -> u32 {
    0x0f80_e000
        | ((q as u32) << 30)
        | ((unsigned as u32) << 29)
        | ((index & 1) << 21)
        | (rm << 16)
        | ((index >> 1) << 11)
        | (rn << 5)
        | rd
}

fn qc(h: &Harness) -> bool {
    h.cpu.sysregs().fpsr & (1 << 27) != 0
}

fn halves(lanes: [u16; 8]) -> u128 {
    lanes
        .iter()
        .enumerate()
        .fold(0, |acc, (i, &x)| acc | (u128::from(x) << (16 * i)))
}

/// The worked cases of the pseudocode in Q15: one half times one half is a
/// quarter, a product of a half is rounded up, the accumulator saturates
/// (and sets `FPSR.QC`) in both directions, and the subtract mirrors it.
#[test]
fn sqrdmlah_rounds_and_saturates_as_the_pseudocode_says() {
    let a = halves([0x4000, 0x4000, 0x7fff, 0x0001, 0x7fff, 0x8000, 0x1234, 0]);
    let b = halves([0x4000, 0x0001, 0x7fff, 0x0001, 0x7fff, 0x8000, 0x0100, 0]);
    let acc = halves([0, 0, 0x7fff, 0, 0x8000, 0, 0x0100, 0x5555]);
    for sub in [false, true] {
        let h = fp_core(Config::max(), &[rdm_vec(true, 1, sub, 2, 0, 1)]);
        h.cpu.set_v(0, a);
        h.cpu.set_v(1, b);
        h.cpu.set_v(2, acc);
        h.steps(1);
        let want = if sub {
            // 0 - 0.25; a product of 2^-16 rounds to 0; just under 1 minus
            // just under 1 leaves one ulp;
            // -1 - 1 clamps to -1; 0 - 1 is exactly -1; 0x0100 - 0x0024.
            halves([0xe000, 0x0000, 0x0001, 0, 0x8000, 0x8000, 0x00dc, 0x5555])
        } else {
            halves([0x2000, 0x0001, 0x7fff, 0, 0xfffe, 0x7fff, 0x0124, 0x5555])
        };
        assert_eq!(h.cpu.v(2), want, "sub {sub}");
        assert!(qc(&h), "a lane clamped, sub {sub}");
    }
}

/// With a zero accumulator `SQRDMLAH` is `SQRDMULH` — a base instruction
/// implemented separately — lane for lane, saturation included, over every
/// arrangement and by-element form.
#[test]
fn sqrdmlah_with_a_zero_accumulator_is_sqrdmulh() {
    let mut noise = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        noise ^= noise << 13;
        noise ^= noise >> 7;
        noise ^= noise << 17;
        noise
    };
    for _ in 0..64 {
        let a = (u128::from(next()) << 64) | u128::from(next());
        let mut b = (u128::from(next()) << 64) | u128::from(next());
        // Some lanes at the extremes, where saturation lives.
        b |= 0x8000_0000_0000_0000_8000_0000_0000_8000;
        for size in [1u32, 2] {
            for q in [false, true] {
                let h = fp_core(
                    Config::max(),
                    &[rdm_vec(q, size, false, 2, 0, 1), sqrdmulh(q, size, 3, 0, 1)],
                );
                h.cpu.set_v(0, a);
                h.cpu.set_v(1, b);
                h.cpu.set_v(2, 0);
                h.steps(2);
                assert_eq!(h.cpu.v(2), h.cpu.v(3), "size {size} q {q}");
            }
        }
    }
}

#[test]
fn sqrdmlah_by_element_and_scalar_pick_the_right_lane() {
    // V1's lanes are distinct, so a wrong index or a wrong `Vm` shows.
    let m = halves([
        0x0100, 0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x4000,
    ]);
    let n = halves([0x4000; 8]);
    let h = fp_core(
        Config::max(),
        &[
            rdm_elem(false, true, 1, false, 2, 0, 1, 7), // by V1.H[7] = 0.5
            rdm_elem(true, false, 1, false, 3, 0, 1, 2), // scalar, V1.H[2]
            rdm_scalar(1, true, 4, 0, 1),                // H4 -= H0 * H1
        ],
    );
    h.cpu.set_v(0, n);
    h.cpu.set_v(1, m);
    h.cpu.set_v(2, 0);
    h.cpu.set_v(3, u128::MAX);
    h.cpu.set_v(4, u128::MAX);
    h.steps(3);
    assert_eq!(h.cpu.v(2), halves([0x2000; 8]));
    // -1 + 0.5 * (0x0300 / 2^15) = 0xffff + 0x0180, and the rest is zeroed.
    assert_eq!(h.cpu.v(3), 0x017f);
    // -1 - 0.5 * (0x0100 / 2^15) = 0xffff - 0x0080.
    assert_eq!(h.cpu.v(4), 0xff7f);
    // A word by element, where `M` is the top bit of `Vm`.
    let h = fp_core(
        Config::max(),
        &[rdm_elem(false, true, 2, false, 2, 0, 17, 3)],
    );
    h.cpu.set_v(0, 0x4000_0000_4000_0000_4000_0000_4000_0000);
    h.cpu.set_v(17, 0x2000_0000_0000_0000_0000_0000_0000_0000);
    h.cpu.set_v(2, 0);
    h.steps(1);
    assert_eq!(h.cpu.v(2), 0x1000_0000_1000_0000_1000_0000_1000_0000);
    assert!(!qc(&h));
}

#[test]
fn rdm_refuses_byte_and_doubleword_elements() {
    for size in [0, 3] {
        assert!(undefs_on(
            Config::max(),
            rdm_vec(true, size, false, 0, 1, 2)
        ));
        assert!(undefs_on(Config::max(), rdm_scalar(size, false, 0, 1, 2)));
    }
}

#[test]
fn sdot_and_udot_sum_four_byte_products_into_each_word() {
    let n = u128::from_le_bytes([
        1, 2, 3, 4, 0xff, 0xff, 0xff, 0xff, 1, 0, 0, 0, 0x80, 0, 0, 0,
    ]);
    let m = u128::from_le_bytes([
        5, 6, 7, 8, 0xff, 0xff, 0xff, 0xff, 9, 9, 9, 9, 0x80, 0, 0, 0,
    ]);
    let acc = 0x0000_0001_0000_0000_ffff_ffff_0000_0064u128;
    let lanes = |v: u128| [0, 1, 2, 3].map(|e| (v >> (32 * e)) as u32);
    let h = fp_core(
        Config::max(),
        &[
            dot(false, true, 2, 0, 1),
            dot(true, true, 3, 0, 1),
            dot(false, false, 4, 0, 1),
            dot_elem(true, true, 5, 0, 1, 1),
        ],
    );
    h.cpu.set_v(0, n);
    h.cpu.set_v(1, m);
    for r in 2..6 {
        h.cpu.set_v(r, acc);
    }
    h.steps(4);
    // Signed: 70 + 100; (-1)(-1)*4 + (-1); 9; (-128)(-128) + 1.
    assert_eq!(lanes(h.cpu.v(2)), [170, 3, 9, 16385]);
    // Unsigned: 70 + 100; 255*255*4 - 1; 9; 128*128 + 1.
    assert_eq!(lanes(h.cpu.v(3)), [170, 260_099, 9, 16385]);
    // The 64-bit form: two lanes, and the top half cleared.
    assert_eq!(lanes(h.cpu.v(4)), [170, 3, 0, 0]);
    // By element 1: every lane against bytes 4..8 of V1, all 255.
    assert_eq!(
        lanes(h.cpu.v(5)),
        [
            100 + 255 * 10,
            (255u32 * 255 * 4).wrapping_sub(1),
            255,
            1 + 128 * 255
        ]
    );
}
