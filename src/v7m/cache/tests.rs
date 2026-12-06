use super::*;

#[test]
fn the_cortex_m7_geometry_reads_as_the_trm_gives_it() {
    let l1 = L1::CORTEX_M7;
    assert_eq!(l1.clidr(), 0x0900_0003);
    // 16 KiB, four ways, 32-byte lines: 128 sets.
    assert_eq!(l1.ccsidr(false), 0xf00f_e019);
    // 16 KiB, two ways: 256 sets.
    assert_eq!(l1.ccsidr(true), 0xf01f_e009);
    assert_eq!(L1::NONE.clidr(), 0);
    assert_eq!(L1::NONE.ccsidr(false), 0);
}

#[test]
fn tcm_sizes_encode_as_log2_less_nine() {
    assert_eq!(L1::tcm_sz(0), 0);
    assert_eq!(L1::tcm_sz(4096), 0b0011);
    assert_eq!(L1::tcm_sz(64 * 1024), 0b0111);
    assert_eq!(L1::tcm_sz(128 * 1024), 0b1000);
}

#[test]
fn validation_refuses_a_size_the_core_cannot_be_built_with() {
    assert!(L1::CORTEX_M7.validate().is_ok());
    assert!(
        L1 {
            dcache: 12 * 1024,
            ..L1::CORTEX_M7
        }
        .validate()
        .is_err()
    );
    assert!(
        L1 {
            itcm: 3000,
            ..L1::CORTEX_M7
        }
        .validate()
        .is_err()
    );
    assert!(
        L1 {
            dtcm: 128 * 1024,
            ..L1::CORTEX_M7
        }
        .validate()
        .is_ok()
    );
}
