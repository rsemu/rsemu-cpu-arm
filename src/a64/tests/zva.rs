//! `DC ZVA` and `DCZID_EL0`.
//!
//! Sources: DDI 0487 C5.3 "DC ZVA" (the block is the naturally aligned one
//! containing the address, the instruction "behaves as a set of stores to
//! each byte within the block", and a Data Abort it takes reports a write
//! with `CM` clear), D13.2 "DCZID_EL0" (`BS` and `DZP`) and D1.15.2
//! (`SCTLR_EL1.DZE`: EL0 use traps to EL1 with EC 0x18 when clear). The
//! Cortex-A53 and Cortex-A72 TRMs give `DCZID_EL0` as `0x4`: 64 bytes.

use super::*;

/// `dc zva, x3`.
const DC_ZVA_X3: u32 = 0xd50b_7423;
/// Where these tests keep their data.
const BUF: u64 = 0x2000;

/// Fill `len` bytes at `at` with a value no zeroing leaves behind.
fn fill(h: &Harness, at: u64, len: u64) {
    for i in 0..len {
        h.ram.write_u8(at + i, 0xa5).expect("in range");
    }
}

/// The bytes at `at`.
fn bytes(h: &Harness, at: u64, len: u64) -> Vec<u8> {
    (0..len)
        .map(|i| h.ram.read_u8(at + i).expect("in range"))
        .collect()
}

#[test]
fn dczid_reports_a_64_byte_block_and_whether_el0_may_zero_it() {
    use crate::a64::sysreg::sctlr;
    let word = mrs(key(SysReg::Dczid), 3);
    let h = Harness::a53(&[word]);
    h.steps(1);
    assert_eq!(h.cpu.x(3), 4, "EL1: BS 4, 64 bytes, and never prohibited");
    // EL0 reads it without a gate; `DZP` is whether `DC ZVA` would trap.
    let at_el0 = |sctlr_value: u64| {
        let h = Harness::a53(&[word]);
        let mut regs = h.cpu.sysregs();
        regs.el = El::El0;
        regs.spsel = false;
        regs.sctlr = sctlr_value;
        h.cpu.set_sysregs(regs);
        h.steps(1);
        (h.cpu.pc(), h.cpu.x(3))
    };
    assert_eq!(at_el0(0), (4, 0x14), "DZE clear: prohibited");
    assert_eq!(at_el0(sctlr::DZE), (4, 4), "DZE set: permitted");
    // Every part has the instruction, and the same block.
    for cfg in [Config::armv8_0(), Config::neoverse_n1(), Config::max()] {
        let h = Harness::new(cfg, &[word]);
        h.steps(1);
        assert_eq!(h.cpu.x(3), 4);
    }
}

#[test]
fn dc_zva_zeroes_the_aligned_block_that_holds_the_address() {
    for offset in [0u64, 1, 0x27, 0x3f] {
        let h = Harness::a53(&[DC_ZVA_X3]);
        fill(&h, BUF, 0x100);
        h.cpu.set_x(3, BUF + 0x40 + offset);
        h.steps(1);
        assert_eq!(h.cpu.pc(), 4, "offset {offset:#x}");
        assert_eq!(h.cpu.x(3), BUF + 0x40 + offset, "the register is untouched");
        assert_eq!(bytes(&h, BUF, 0x40), [0xa5; 0x40], "below the block");
        assert_eq!(bytes(&h, BUF + 0x40, 0x40), [0; 0x40], "offset {offset:#x}");
        assert_eq!(bytes(&h, BUF + 0x80, 0x80), [0xa5; 0x80], "above the block");
    }
}

#[test]
fn dc_zva_faults_as_a_store_and_leaves_the_bytes_it_reached() {
    // A block with nothing behind it: a Data Abort from the same level,
    // reported as a write and not as cache maintenance.
    let h = Harness::a53(&[DC_ZVA_X3]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.cpu.set_x(3, RAM + 0x1027);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!((regs.esr_el1 >> 6) & 1, 1, "WnR: a write");
    assert_eq!(
        (regs.esr_el1 >> 8) & 1,
        0,
        "CM: not a cache maintenance fault"
    );
    assert_eq!(regs.far_el1, RAM + 0x1000, "the first byte that faulted");
    assert_eq!(regs.elr_el1, 0, "the instruction itself, to be restarted");

    // A block whose upper half has nothing behind it. The architecture
    // allows any part of the block to have been zeroed when the abort is
    // taken; this core stores in ascending order, so it is the lower half.
    let h = Harness::a53(&[DC_ZVA_X3]);
    let tail = Arc::new(RamStore::new(32));
    h.cpu
        .space()
        .expect("attached")
        .topology()
        .map(Region::ram("tail", Arc::clone(&tail)), RAM)
        .expect("the map fits");
    for i in 0..32 {
        tail.write_u8(i, 0xa5).expect("in range");
    }
    fill(&h, RAM - 0x40, 0x40);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.cpu.set_x(3, RAM + 0x3f);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(regs.far_el1, RAM + 32);
    let after: Vec<u8> = (0..32)
        .map(|i| tail.read_u8(i).expect("in range"))
        .collect();
    assert_eq!(after, [0; 32], "the half below the fault was zeroed");
    assert_eq!(
        bytes(&h, RAM - 0x40, 0x40),
        [0xa5; 0x40],
        "and nothing else"
    );
}

#[test]
fn el0_dc_zva_follows_sctlr_dze() {
    use crate::a64::sysreg::sctlr;
    let run = |sctlr_value: u64| {
        let h = Harness::a53(&[DC_ZVA_X3]);
        fill(&h, BUF, 0x80);
        let mut regs = h.cpu.sysregs();
        regs.vbar_el1 = 0x4000;
        regs.el = El::El0;
        regs.spsel = false;
        regs.sctlr = sctlr_value;
        h.cpu.set_sysregs(regs);
        h.cpu.set_x(3, BUF + 0x48);
        h.steps(1);
        (h.cpu.pc(), h.cpu.sysregs(), bytes(&h, BUF + 0x40, 0x40))
    };
    // Clear: trapped to EL1 as a system instruction, and nothing is written.
    // `UCI` is the other cache instructions' enable and not this one's.
    for value in [0, sctlr::UCI] {
        let (pc, regs, block) = run(value);
        assert_eq!(pc, 0x4400);
        assert_eq!(regs.esr_el1 >> 26, ec::SYSREG);
        let iss = regs.esr_el1 & 0x01ff_ffff;
        assert_eq!((iss >> 20) & 3, 1, "Op0");
        assert_eq!((iss >> 17) & 7, 1, "Op2");
        assert_eq!((iss >> 14) & 7, 3, "Op1");
        assert_eq!((iss >> 10) & 0xf, 7, "CRn");
        assert_eq!((iss >> 5) & 0x1f, 3, "Rt");
        assert_eq!((iss >> 1) & 0xf, 4, "CRm");
        assert_eq!(iss & 1, 0, "a write");
        assert_eq!(regs.elr_el1, 0, "the trapped instruction");
        assert_eq!(block, [0xa5; 0x40]);
    }
    // Set: an ordinary `DC ZVA`.
    let (pc, regs, block) = run(sctlr::DZE);
    assert_eq!((pc, regs.esr_el1), (4, 0));
    assert_eq!(block, [0; 0x40]);
    // The `SYSL` spelling of the encoding is unallocated at either level.
    let h = Harness::a53(&[DC_ZVA_X3 | (1 << 21)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.cpu.set_x(3, BUF);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
}

#[test]
fn dc_zva_clears_a_reservation_on_the_block() {
    // ldxr x1, [x3] ; dc zva, x3 ; stxr w2, x1, [x3]
    let h = Harness::a53(&[0xc85f_7c61, DC_ZVA_X3, 0xc802_7c61]);
    h.cpu.set_x(3, BUF);
    h.steps(3);
    assert_eq!(h.cpu.x(2), 1, "the store-exclusive failed");
    assert_eq!(h.read64(BUF), 0);
}
