//! `FEAT_JSCVT`.

use super::*;

const fn fjcvtzs(rd: u32, rn: u32) -> u32 {
    0x1e7e_0000 | (rn << 5) | rd
}

const IOC: u64 = 1 << 0;
const IXC: u64 = 1 << 4;

/// `(input, result, Z, FPSR flags)`, each one of ECMAScript's `ToInt32`
/// cases as `FPToFixedJS` computes it: truncate, wrap modulo 2^32, and say
/// in `Z` whether that was exact.
const CASES: &[(f64, u32, bool, u64)] = &[
    (42.0, 42, true, 0),
    (1.5, 1, false, IXC),
    (-1.5, 0xffff_ffff, false, IXC),
    (-2_147_483_648.0, 0x8000_0000, true, 0),
    (2_147_483_647.0, 0x7fff_ffff, true, 0),
    // Out of range wraps, and is Invalid Operation without Inexact.
    (2_147_483_648.0, 0x8000_0000, false, IOC),
    (4_294_967_301.0, 5, false, IOC),
    (-4_294_967_297.5, 0xffff_ffff, false, IOC),
    (4_503_599_627_370_497.0, 1, false, IOC),
    (1e300, 0, false, IOC),
    (0.0, 0, true, 0),
    (-0.0, 0, false, 0),
    (5e-324, 0, false, IXC),
    (f64::INFINITY, 0, false, IOC),
    (f64::NEG_INFINITY, 0, false, IOC),
    (f64::NAN, 0, false, IOC),
];

#[test]
fn fjcvtzs_is_ecmascript_to_int32() {
    for &(input, want, z, flags) in CASES {
        let h = fp_core(Config::max(), &[fjcvtzs(1, 2)]);
        h.cpu.set_v(2, u128::from(input.to_bits()));
        h.cpu.set_x(1, u64::MAX);
        let mut regs = h.cpu.sysregs();
        regs.nzcv = Nzcv::from_nibble(0b1011);
        h.cpu.set_sysregs(regs);
        h.steps(1);
        assert_eq!(h.cpu.x(1), u64::from(want), "{input:e}");
        assert_eq!(h.flags(), Nzcv::new(false, z, false, false), "{input:e}");
        assert_eq!(h.cpu.sysregs().fpsr & 0x9f, flags, "{input:e}");
    }
}

/// A subnormal flushed by `FPCR.FZ` is Input Denormal, not Inexact, and
/// not an exact zero either.
#[test]
fn fjcvtzs_flushes_a_subnormal_under_fz() {
    let h = fp_core(Config::max(), &[fjcvtzs(1, 2)]);
    h.cpu.set_v(2, u128::from(5e-324f64.to_bits()));
    let mut regs = h.cpu.sysregs();
    regs.fpcr |= 1 << 24;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.x(1), 0);
    assert!(!h.flags().z());
    assert_eq!(h.cpu.sysregs().fpsr & 0x9f, 1 << 7, "IDC alone");
}

#[test]
fn fjcvtzs_needs_its_feature() {
    assert!(undefs_on(Config::neoverse_n1(), fjcvtzs(0, 0)));
    assert!(!undefs_on(Config::max(), fjcvtzs(0, 0)));
    assert_eq!((Config::max().id_aa64isar1() >> 12) & 0xf, 1);
}
