//! `FEAT_SB` and `FEAT_DPB`.

use super::*;

const SB: u32 = 0xd503_30ff;
const fn dc_cvap(rt: u32) -> u32 {
    0xd50b_7c20 | rt
}

#[test]
fn sb_retires_and_needs_its_feature() {
    assert!(!undefs_on(Config::max(), SB));
    assert!(undefs_on(Config::neoverse_n1(), SB));
    assert_eq!((Config::max().id_aa64isar1() >> 36) & 0xf, 1);
}

/// `DC CVAP` is FEAT_DPB's: with the feature it decodes as itself, retires at
/// EL1 and is behind `SCTLR_EL1.UCI` at EL0, like `DC CVAC`. Without it the
/// word is an unallocated `SYS` encoding and UNDEFINED at every level, and
/// so is `DC CVADP`, whose FEAT_DPB2 no part here has.
#[test]
fn dc_cvap_is_a_cache_operation_behind_uci() {
    assert!(!undefs_on(Config::max(), dc_cvap(3)));
    let row = isa::decode(dc_cvap(3), Features::ALL).expect("decodes");
    assert_eq!(row.op, isa::Op::DcCvap);
    let row = isa::decode(dc_cvap(3), Config::cortex_a53().features).expect("decodes");
    assert_eq!(row.op, isa::Op::Sys);
    assert!(undefs_on(Config::cortex_a53(), dc_cvap(3)));
    assert_eq!(Config::cortex_a53().id_aa64isar1() & 0xf, 0);
    // `DC CVADP, X3`, and `DC CVAC, X3` beside it, which every part has.
    assert!(undefs_on(Config::max(), 0xd50b_7d23));
    assert!(undefs_on(Config::cortex_a53(), 0xd50b_7d23));
    assert!(!undefs_on(Config::cortex_a53(), 0xd50b_7a23));

    for uci in [false, true] {
        let h = Harness::new(Config::max(), &[dc_cvap(3)]);
        let mut regs = h.cpu.sysregs();
        regs.el = El::El0;
        if uci {
            regs.sctlr |= sctlr::UCI;
        } else {
            regs.sctlr &= !sctlr::UCI;
        }
        h.cpu.set_sysregs(regs);
        h.steps(1);
        assert_eq!(h.cpu.pc() == 4, uci, "UCI {uci}");
    }
    assert_eq!(Config::max().id_aa64isar1() & 0xf, 1);
}
