use super::*;

#[test]
fn the_condition_table_is_the_definition_for_every_condition_and_every_flag_state() {
    // Sixteen conditions by sixteen flag states is the whole domain, so
    // this is a proof rather than a sample. The low 28 bits of the PSR
    // are noise the test must not see.
    for cond in 0..16u8 {
        for nzcv in 0..16u32 {
            for noise in [0, 0x0fff_ffff, 0x0000_00d3, 0x0123_4567] {
                let psr = (nzcv << 28) | noise;
                assert_eq!(
                    Cond(cond).passes(psr),
                    Cond(cond).holds(psr),
                    "cond {cond:#x}, NZCV {nzcv:04b}"
                );
            }
        }
    }
    // And the definition itself, against A3.2 read off independently for
    // the rows a transcription slip would most plausibly get wrong.
    let psr = |n: u32, z: u32, c: u32, v: u32| (n << 31) | (z << 30) | (c << 29) | (v << 28);
    assert!(Cond::HI.passes(psr(0, 0, 1, 0)));
    assert!(!Cond::HI.passes(psr(0, 1, 1, 0)));
    assert!(Cond::LS.passes(psr(0, 1, 1, 0)));
    assert!(Cond::GE.passes(psr(1, 0, 0, 1)));
    assert!(Cond::LT.passes(psr(1, 0, 0, 0)));
    assert!(Cond::GT.passes(psr(0, 0, 0, 0)));
    assert!(!Cond::GT.passes(psr(0, 1, 0, 0)));
    assert!(Cond::LE.passes(psr(0, 1, 0, 0)));
    assert!(Cond::AL.passes(0));
    assert!(!Cond::NV.passes(u32::MAX));
    // Only the low four bits of the field name a condition.
    assert!(Cond(0xf0).passes(psr(0, 1, 0, 0)), "0xf0 is EQ");
}
