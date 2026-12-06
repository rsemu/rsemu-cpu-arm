use alloc::vec;
use alloc::vec::Vec;

use super::*;

/// A flat physical memory for the walker to read descriptors out of.
#[derive(Debug)]
struct Ram(Vec<u32>);

impl Ram {
    fn new() -> Ram {
        // 64 KiB of words, which is room for a 16 KiB first-level table at
        // zero and several second-level tables above it.
        Ram(vec![0; 0x1_0000])
    }

    fn put(&mut self, at: u32, value: u32) {
        self.0[(at / 4) as usize] = value;
    }
}

impl PhysMem for Ram {
    fn read_u32(&self, at: Pa) -> Option<u32> {
        self.0.get((at.0 / 4) as usize).copied()
    }
}

fn cp15() -> Cp15 {
    Cp15::arm926ejs(&Config::ARM926EJS)
}

fn op(crn: u8, crm: u8, opc2: u8) -> CpOp {
    CpOp {
        cp: 15,
        opc1: 0,
        crd: 0,
        crn,
        crm,
        opc2,
        privileged: true,
    }
}

/// Turn the MMU on with the table at `ttbr` and every domain a client.
fn enable(cp: &Cp15, ttbr: u32) {
    cp.mcr(op(2, 0, 0), ttbr).unwrap();
    cp.mcr(op(3, 0, 0), 0x5555_5555).unwrap();
    cp.mcr(op(1, 0, 0), cp.control() | control::M).unwrap();
}

#[test]
fn it_identifies_itself_as_an_arm926ejs() {
    let cp = cp15();
    assert_eq!(cp.mrc(op(0, 0, 0)), Ok(Cp15::ARM926EJS_ID));
    assert_eq!(cp.mrc(op(0, 0, 1)), Ok(Cp15::ARM926EJS_CACHE_TYPE));
    assert_eq!(cp.mrc(op(0, 0, 2)), Ok(0));
    // Another coprocessor number is not this one's business.
    assert_eq!(
        cp.mrc(CpOp {
            cp: 14,
            ..op(0, 0, 0)
        }),
        Err(CpFault::Undefined)
    );
}

#[test]
fn the_control_register_keeps_its_should_be_one_bits() {
    let cp = cp15();
    assert_eq!(cp.control(), control::READ_AS_ONE);
    cp.mcr(op(1, 0, 0), 0).unwrap();
    assert_eq!(
        cp.control(),
        control::READ_AS_ONE,
        "writing zero must not clear bits the architecture reads as one"
    );
    cp.mcr(op(1, 0, 0), 0xffff_ffff).unwrap();
    assert_eq!(
        cp.control(),
        control::WRITABLE,
        "the reserved half of the register reads as zero"
    );
}

#[test]
fn the_straps_become_the_reset_value_of_c1() {
    let cfg = Config {
        high_vectors: true,
        alignment_faults: true,
        endian: Endian::Big,
        ..Config::ARM926EJS
    };
    let cp = Cp15::arm926ejs(&cfg);
    assert_eq!(
        cp.control(),
        control::READ_AS_ONE | control::V | control::A | control::B
    );
    let regime = cp.regime();
    assert!(regime.high_vectors);
    assert!(regime.alignment_faults);
    assert!(!regime.translating, "a strap does not enable the MMU");

    // And software owns them afterwards, which a strap ORed in from the
    // side would prevent.
    cp.mcr(op(1, 0, 0), cp.control() & !control::V).unwrap();
    assert!(!cp.regime().high_vectors);
}

#[test]
fn a_section_translates_and_keeps_the_offset() {
    let mut ram = Ram::new();
    // Virtual megabyte 1 -> physical megabyte 0x40, AP = 0b11, domain 0.
    ram.put(4, 0x0400_0000 | (0b11 << 10) | 0b10);
    let cp = cp15();
    enable(&cp, 0);

    assert_eq!(
        cp.translate(&ram, Va(0x0010_1234), AccessKind::Read, false),
        Ok(Pa(0x0400_1234))
    );
}

#[test]
fn an_unmapped_megabyte_is_a_section_translation_fault() {
    let ram = Ram::new();
    let cp = cp15();
    enable(&cp, 0);
    assert_eq!(
        cp.translate(&ram, Va(0x0010_0000), AccessKind::Read, false),
        Err(Fault::TRANSLATION_SECTION)
    );
}

#[test]
fn a_small_page_translates_through_a_coarse_table() {
    let mut ram = Ram::new();
    // First level: virtual megabyte 2 -> a coarse table at 0x8000,
    // domain 3.
    ram.put(8, 0x0000_8000 | (3 << 5) | 0b01);
    // Second level: virtual page 5 of that megabyte -> physical 0x2000,
    // every subpage read/write.
    ram.put(0x8000 + 5 * 4, 0x0000_2000 | 0xff0 | 0b10);
    let cp = cp15();
    enable(&cp, 0);

    assert_eq!(
        cp.translate(&ram, Va(0x0020_5abc), AccessKind::Write, true),
        Ok(Pa(0x0000_2abc))
    );
    // The page next door is not mapped, and the fault names the domain
    // the first-level descriptor put it in.
    assert_eq!(
        cp.translate(&ram, Va(0x0020_6000), AccessKind::Read, true),
        Err(Fault::TRANSLATION_PAGE.in_domain(3))
    );
}

#[test]
fn a_large_page_selects_its_subpage_from_bits_15_and_14() {
    let mut ram = Ram::new();
    ram.put(0, 0x0000_8000 | 0b01);
    // A 64 KiB page at physical 0x1_0000, with subpage 0 read-only for
    // everyone (AP 0b10 -> privileged write, user read) and subpage 1
    // read/write.
    let descriptor = 0x0001_0000 | (0b10 << 4) | (0b11 << 6) | 0b01;
    // A large page occupies sixteen consecutive coarse-table entries.
    for index in 0..16 {
        ram.put(0x8000 + index * 4, descriptor);
    }
    let cp = cp15();
    enable(&cp, 0);

    // Subpage 0: a user write is refused, a user read is not.
    assert_eq!(
        cp.translate(&ram, Va(0x0000_0004), AccessKind::Read, false),
        Ok(Pa(0x0001_0004))
    );
    assert_eq!(
        cp.translate(&ram, Va(0x0000_0004), AccessKind::Write, false),
        Err(Fault::PERMISSION_PAGE)
    );
    // Subpage 1 starts 16 KiB in and permits both.
    assert_eq!(
        cp.translate(&ram, Va(0x0000_4004), AccessKind::Write, false),
        Ok(Pa(0x0001_4004))
    );
}

#[test]
fn a_tiny_page_has_one_permission_field_and_a_kibibyte_of_reach() {
    let mut ram = Ram::new();
    // A fine second-level table at 0x9000.
    ram.put(0, 0x0000_9000 | 0b11);
    // Tiny page index 2 of that megabyte -> physical 0x3000, AP 0b01.
    ram.put(0x9000 + 2 * 4, 0x0000_3000 | (0b01 << 4) | 0b11);
    let cp = cp15();
    enable(&cp, 0);

    assert_eq!(
        cp.translate(&ram, Va(0x0000_0801), AccessKind::Write, true),
        Ok(Pa(0x0000_3001))
    );
    assert_eq!(
        cp.translate(&ram, Va(0x0000_0801), AccessKind::Read, false),
        Err(Fault::PERMISSION_PAGE),
        "AP 0b01 gives an unprivileged access nothing"
    );
    // The kibibyte above it is a different entry, and is empty.
    assert_eq!(
        cp.translate(&ram, Va(0x0000_0c00), AccessKind::Read, true),
        Err(Fault::TRANSLATION_PAGE)
    );
}

#[test]
fn a_domain_with_no_access_refuses_what_its_permissions_would_allow() {
    let mut ram = Ram::new();
    // Domain 5, AP 0b11 — the descriptor permits everything.
    ram.put(0, (0b11 << 10) | (5 << 5) | 0b10);
    let cp = cp15();
    enable(&cp, 0);
    // Domain 5 is a client: permitted.
    assert!(cp.translate(&ram, Va(0), AccessKind::Write, true).is_ok());

    // Domain 5 to "no access": refused, and the fault names the domain.
    cp.mcr(op(3, 0, 0), 0x5555_5555 & !(0b11 << 10)).unwrap();
    assert_eq!(
        cp.translate(&ram, Va(0), AccessKind::Write, true),
        Err(Fault::DOMAIN_SECTION.in_domain(5))
    );

    // And a manager skips the permission check entirely, which is how a
    // domain with AP 0b00 is still reachable.
    cp.mcr(op(3, 0, 0), 0xffff_ffff).unwrap();
    // The same section in domain 5, but with `AP == 0b00`.
    ram.put(0, (5 << 5) | 0b10);
    assert!(cp.translate(&ram, Va(0), AccessKind::Write, false).is_ok());
}

#[test]
fn the_s_and_r_bits_reinterpret_every_ap_zero_descriptor() {
    let mut ram = Ram::new();
    // A section in domain 0 with `AP == 0b00`, whose meaning is
    // whatever `S` and `R` say it is.
    ram.put(0, 0b10);
    let cp = cp15();
    enable(&cp, 0);

    // Neither: nobody may touch it.
    assert!(cp.translate(&ram, Va(0), AccessKind::Read, true).is_err());

    // S alone: privileged read.
    cp.mcr(op(1, 0, 0), cp.control() | control::S).unwrap();
    assert!(cp.translate(&ram, Va(0), AccessKind::Read, true).is_ok());
    assert!(cp.translate(&ram, Va(0), AccessKind::Read, false).is_err());
    assert!(cp.translate(&ram, Va(0), AccessKind::Write, true).is_err());

    // R alone: everybody reads.
    cp.mcr(op(1, 0, 0), (cp.control() & !control::S) | control::R)
        .unwrap();
    assert!(cp.translate(&ram, Va(0), AccessKind::Read, false).is_ok());
    assert!(cp.translate(&ram, Va(0), AccessKind::Write, true).is_err());

    // Both is UNPREDICTABLE, and we refuse.
    cp.mcr(op(1, 0, 0), cp.control() | control::S).unwrap();
    assert!(cp.translate(&ram, Va(0), AccessKind::Read, true).is_err());
}

#[test]
fn a_table_the_bus_refuses_is_an_external_abort_naming_its_level() {
    let mut ram = Ram::new();
    let cp = cp15();
    // A first-level table off the end of memory.
    enable(&cp, 0xffff_c000);
    assert_eq!(
        cp.translate(&ram, Va(0), AccessKind::Read, true),
        Err(Fault::EXTERNAL_L1)
    );

    // And a first-level descriptor pointing at a second-level table that
    // is off the end, in domain 7.
    enable(&cp, 0);
    ram.put(0, 0xfff0_0000 | (7 << 5) | 0b01);
    assert_eq!(
        cp.translate(&ram, Va(0), AccessKind::Read, true),
        Err(Fault::EXTERNAL_L2.in_domain(7))
    );
}

#[test]
fn the_fcse_relocates_the_bottom_thirty_two_megabytes() {
    let ram = Ram::new();
    let cp = cp15();
    assert!(!cp.regime().translating, "pid 0 translates nothing");

    cp.mcr(op(13, 0, 0), 0x0400_0000).unwrap();
    assert_eq!(cp.fcse_pid(), 0x0400_0000);
    assert!(
        cp.regime().translating,
        "a non-zero pid relocates even with the MMU off"
    );
    // Below 32 MiB: relocated. At or above: untouched.
    assert_eq!(
        cp.translate(&ram, Va(0x0000_1000), AccessKind::Read, true),
        Ok(Pa(0x0400_1000))
    );
    assert_eq!(
        cp.translate(&ram, Va(0x0200_0000), AccessKind::Read, true),
        Ok(Pa(0x0200_0000))
    );
}

#[test]
fn every_invalidating_write_moves_the_generation() {
    let cp = cp15();
    let mut last = cp.regime().generation;
    for (crn, crm, opc2, value) in [
        (1u8, 0u8, 0u8, 1u32),
        (2, 0, 0, 0x4000),
        (3, 0, 0, 1),
        (8, 7, 0, 0),
        (8, 5, 0, 0),
        (8, 6, 1, 0),
        (13, 0, 0, 0x0200_0000),
    ] {
        cp.mcr(op(crn, crm, opc2), value).unwrap();
        let now = cp.regime().generation;
        assert_ne!(now, last, "c{crn} c{crm} {opc2} did not invalidate");
        last = now;
    }
    // And a write that changes no translation does not.
    cp.mcr(op(9, 0, 0), 0xffff).unwrap();
    assert_eq!(cp.regime().generation, last);
}

#[test]
fn an_abort_latches_the_status_and_the_address() {
    let cp = cp15();
    cp.report_abort(
        Va(0xdead_beef),
        Fault::PERMISSION_PAGE.in_domain(2),
        AccessKind::Write,
    );
    assert_eq!(cp.fault_status().0, 0x2f);
    assert_eq!(cp.fault_address(), 0xdead_beef);

    // A prefetch abort takes the other status register and leaves the
    // address alone: ARMv5 has no instruction fault address register.
    cp.report_abort(Va(0x1000), Fault::TRANSLATION_SECTION, AccessKind::Fetch);
    assert_eq!(cp.fault_status(), (0x2f, 0x05));
    assert_eq!(cp.fault_address(), 0xdead_beef);
}

#[test]
fn wait_for_interrupt_asks_the_core_to_halt() {
    assert_eq!(cp15().mcr(op(7, 0, 4), 0), Ok(CpEffect::HALT));
}

#[test]
fn test_and_clean_reports_the_cache_already_clean() {
    // Otherwise `1: mrc p15,0,r15,c7,c10,3; bne 1b` never returns.
    let cp = cp15();
    assert_eq!(cp.mrc(op(7, 10, 3)), Ok(0x4000_0000));
    assert_eq!(cp.mrc(op(7, 14, 3)), Ok(0x4000_0000));
}

#[test]
fn reset_puts_the_straps_back_and_nothing_else() {
    let cp = cp15();
    enable(&cp, 0x1_0000);
    cp.mcr(op(13, 0, 0), 0x0200_0000).unwrap();
    cp.report_abort(Va(1), Fault::EXTERNAL, AccessKind::Read);

    cp.reset();
    assert_eq!(cp.control(), control::READ_AS_ONE);
    assert_eq!(cp.ttbr(), 0);
    assert_eq!(cp.domains(), 0);
    assert_eq!(cp.fcse_pid(), 0);
    assert_eq!(cp.fault_status(), (0, 0));
    assert_eq!(cp.fault_address(), 0);
    assert!(!cp.mmu_enabled());
}
