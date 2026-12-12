//! `FEAT_LRCPC` and `FEAT_LRCPC2`.

use super::*;

/// `LDAPR{B,H}`: `size` 0..3.
const fn ldapr(size: u32, rt: u32, rn: u32) -> u32 {
    0x38bf_c000 | (size << 30) | (rn << 5) | rt
}
/// `STLUR`/`LDAPUR`/`LDAPURS*`: `size`, `opc`, a signed nine-bit offset.
const fn rcpc_unscaled(size: u32, opc: u32, rt: u32, rn: u32, simm: i32) -> u32 {
    0x1900_0000 | (size << 30) | (opc << 22) | (((simm as u32) & 0x1ff) << 12) | (rn << 5) | rt
}

const DATA: u64 = 0x8000;

#[test]
fn ldapr_loads_each_width_zero_extended() {
    let h = Harness::new(
        Config::max(),
        &[
            ldapr(0, 0, 9),
            ldapr(1, 1, 9),
            ldapr(2, 2, 9),
            ldapr(3, 3, 9),
        ],
    );
    h.write64(DATA, 0x8899_aabb_ccdd_eeff);
    h.cpu.set_x(9, DATA);
    for r in 0..4 {
        h.cpu.set_x(r, u64::MAX);
    }
    h.steps(4);
    assert_eq!(h.cpu.x(0), 0xff);
    assert_eq!(h.cpu.x(1), 0xeeff);
    assert_eq!(h.cpu.x(2), 0xccdd_eeff, "a W destination clears the top");
    assert_eq!(h.cpu.x(3), 0x8899_aabb_ccdd_eeff);
}

#[test]
fn stlur_and_ldapur_use_an_unscaled_signed_offset() {
    let h = Harness::new(
        Config::max(),
        &[
            rcpc_unscaled(3, 0, 1, 9, -8), // STLUR X1, [X9, #-8]
            rcpc_unscaled(3, 1, 2, 9, -8), // LDAPUR X2, [X9, #-8]
            rcpc_unscaled(0, 2, 3, 9, -8), // LDAPURSB X3, [X9, #-8]
            rcpc_unscaled(1, 3, 4, 9, -8), // LDAPURSH W4, [X9, #-8]
            rcpc_unscaled(2, 2, 5, 9, -8), // LDAPURSW X5, [X9, #-8]
            rcpc_unscaled(1, 0, 6, 9, 2),  // STLURH W6, [X9, #2]
            rcpc_unscaled(0, 1, 7, 9, 3),  // LDAPURB W7, [X9, #3]
        ],
    );
    h.cpu.set_x(9, DATA + 8);
    h.cpu.set_x(1, 0x0123_4567_89ab_cdef);
    h.cpu.set_x(6, 0xffff_0000_0000_beef);
    h.steps(7);
    assert_eq!(h.read64(DATA), 0x0123_4567_89ab_cdef);
    assert_eq!(h.cpu.x(2), 0x0123_4567_89ab_cdef);
    assert_eq!(h.cpu.x(3), 0xffff_ffff_ffff_ffef, "sign-extended to 64");
    assert_eq!(h.cpu.x(4), 0x0000_0000_ffff_cdef, "sign-extended to 32");
    assert_eq!(h.cpu.x(5), 0xffff_ffff_89ab_cdef);
    assert_eq!(h.read64(DATA + 8) & 0xffff_0000, 0xbeef_0000);
    assert_eq!(h.cpu.x(7), 0xbe);
}

/// Ordered accesses must be aligned whatever `SCTLR_EL1.A` says: without
/// `FEAT_LSE2`, a misaligned `LDAPR` or `STLUR` is an alignment fault, as a
/// misaligned `LDAR` is.
#[test]
fn rcpc_accesses_must_be_aligned() {
    for word in [
        ldapr(2, 0, 9),
        rcpc_unscaled(2, 0, 0, 9, 0),
        rcpc_unscaled(1, 1, 0, 9, 0),
    ] {
        let h = Harness::new(Config::max(), &[word]);
        h.cpu.set_x(9, DATA + 1);
        h.steps(1);
        let esr = h.cpu.sysregs().esr_el1;
        assert_eq!(esr >> 26, ec::DABT_SAME, "{word:08x}");
        assert_eq!(esr & 0x3f, 0x21, "DFSC alignment fault, {word:08x}");
    }
}

#[test]
fn rcpc_needs_its_feature() {
    let mut lrcpc_only = Config::max();
    lrcpc_only.features.lrcpc2 = false;
    let a53 = Config::cortex_a53();
    assert!(undefs_on(a53, ldapr(3, 0, 1)));
    assert!(!undefs_on(lrcpc_only, ldapr(3, 0, 1)));
    assert!(undefs_on(lrcpc_only, rcpc_unscaled(3, 1, 0, 1, 0)));
    assert!(!undefs_on(Config::max(), rcpc_unscaled(3, 1, 0, 1, 0)));
    // `size` 0b11 with `opc` 0b10 is unallocated.
    assert!(undefs_on(Config::max(), rcpc_unscaled(3, 2, 0, 1, 0)));
    assert_eq!((Config::max().id_aa64isar1() >> 20) & 0xf, 2);
    assert_eq!((lrcpc_only.id_aa64isar1() >> 20) & 0xf, 1);
}
