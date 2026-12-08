//! Tests for the ARM1176JZF-S configuration of [`Cp15v7`], and for the core
//! built as that part.
//!
//! The unit tests drive the coprocessor through its traits over a word-array
//! physical memory, as `tests.rs` does for the Cortex-A9; the end-to-end ones
//! build an [`Arm`] with [`Config::ARM1176JZFS`] and run hand-assembled guest
//! code (encodings from `arm-none-eabi-as`, written as words with the source
//! in a comment). Expected values are the ARM1176JZF-S TRM's (DDI 0301H),
//! cited per test.

use alloc::vec;
use alloc::vec::Vec;

use super::*;
use crate::core::device::{Device, ResetKind};
use crate::core::space::{AddressSpace, MemAttrs, RamStore, Region};
use crate::core::state::{MachineShape, Migrations, StateReader, StateWriter};
use crate::core::value::Width;
use crate::cpu::arm::aprofile::{Arm, CLASS, Mode};

#[derive(Debug)]
struct Ram(Vec<u32>);

impl Ram {
    fn new() -> Ram {
        Ram(vec![0; 0x8000])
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

const L1: u32 = 0x4000;
const L2: u32 = 0xc000;

fn cp() -> Cp15v7 {
    Cp15v7::arm1176(&Config::ARM1176JZFS)
}

fn op(opc1: u8, crn: u8, crm: u8, opc2: u8) -> CpOp {
    CpOp {
        cp: 15,
        opc1,
        crd: 0,
        crn,
        crm,
        opc2,
        privileged: true,
    }
}

fn user(op: CpOp) -> CpOp {
    CpOp {
        privileged: false,
        ..op
    }
}

const SCTLR: CpOp = CpOp {
    cp: 15,
    opc1: 0,
    crd: 0,
    crn: 1,
    crm: 0,
    opc2: 0,
    privileged: true,
};

/// TTBR0 at `L1`, every domain a client, the MMU on with `extra` SCTLR bits.
fn enable(cp: &Cp15v7, extra: u32) {
    cp.mcr(op(0, 2, 0, 0), L1).unwrap();
    cp.mcr(op(0, 3, 0, 0), 0x5555_5555).unwrap();
    cp.mcr(SCTLR, cp.sctlr() | sctlr::M | extra).unwrap();
}

fn t(
    cp: &Cp15v7,
    ram: &Ram,
    va: u32,
    kind: AccessKind,
    privileged: bool,
) -> ::core::result::Result<u32, Fault> {
    cp.translate(ram, Va(va), kind, privileged).map(|pa| pa.0)
}

// ---------------------------------------------------------------------------
// Identification and control
// ---------------------------------------------------------------------------

#[test]
fn it_identifies_itself_as_an_arm1176jzf_s() {
    let cp = cp();
    assert!(cp.is_arm1176());
    assert_eq!(cp.mrc(op(0, 0, 0, 0)), Ok(0x410f_b767));
    // TRM 3.2.2: any other c0, c0 encoding reads MIDR — MPIDR included,
    // which ARMv6 does not have.
    for opc2 in 4..=7 {
        assert_eq!(cp.mrc(op(0, 0, 0, opc2)), Ok(0x410f_b767), "opc2 {opc2}");
    }
    // TRM table 3-8: 16 KiB, four ways, 32-byte lines on both sides.
    assert_eq!(cp.mrc(op(0, 0, 0, 1)), Ok(0x1d15_2152));
    assert_eq!(cp.mrc(op(0, 0, 0, 2)), Ok(0), "no TCM banks");
    assert_eq!(cp.mrc(op(0, 0, 0, 3)), Ok(0x800), "eight lockable entries");
    assert_eq!(cp.mrc(op(0, 0, 1, 0)), Ok(0x111));
    assert_eq!(cp.mrc(op(0, 0, 1, 4)), Ok(0x0113_0003));
    assert_eq!(cp.mrc(op(0, 0, 2, 0)), Ok(0x0014_0011));
    assert_eq!(cp.mrc(op(0, 0, 2, 4)), Ok(0x0000_1141));
    // ARMv6 has no cache size identification registers.
    assert_eq!(cp.mrc(op(1, 0, 0, 0)), Err(CpFault::Undefined));
    assert_eq!(cp.mrc(op(1, 0, 0, 1)), Err(CpFault::Undefined));
    assert_eq!(cp.mrc(op(2, 0, 0, 0)), Err(CpFault::Undefined));
    // Nor the ARMv7 performance monitor in c9.
    assert_eq!(cp.mrc(op(0, 9, 12, 0)), Err(CpFault::Undefined));
    // An identification register is read-only.
    assert_eq!(cp.mcr(op(0, 0, 0, 0), 0), Err(CpFault::Undefined));
}

#[test]
fn cp14_answers_the_debug_registers_and_stores_them() {
    let cp = cp();
    let dbg = |crm: u8, opc2: u8| CpOp {
        cp: 14,
        ..op(0, 0, crm, opc2)
    };
    // TRM 13.3.2: 2 watchpoint pairs, 6 breakpoint pairs, v6.1, r0p7.
    assert_eq!(cp.mrc(dbg(0, 0)), Ok(0x1512_1007));
    assert_eq!(cp.mrc(op(0, 0, 1, 2)), Ok(0x33), "ID_DFR0 says so too");
    assert_eq!(cp.mcr(dbg(0, 0), 0), Err(CpFault::Undefined), "DIDR is RO");
    cp.mcr(dbg(1, 0), 1 << 15).unwrap(); // DSCR: monitor debug-mode
    assert_eq!(cp.mrc(dbg(1, 0)), Ok(1 << 15));
    cp.mcr(dbg(5, 4), 0x8000_1234).unwrap(); // BVR5
    assert_eq!(cp.mrc(dbg(5, 4)), Ok(0x8000_1234));
    assert_eq!(cp.mrc(dbg(6, 4)), Ok(0), "no seventh breakpoint");
    assert!(cp.mrc(user(dbg(0, 0))).is_ok(), "User may read DIDR");
    assert!(cp.mrc(user(dbg(5, 4))).is_err());
    // A Cortex-A9 has no CP14 here.
    let a9 = Cp15v7::cortex_a9(&Config::CORTEX_A9);
    assert_eq!(a9.mrc(dbg(0, 0)), Err(CpFault::Undefined));
}

#[test]
fn sctlr_resets_to_the_trm_value_and_u_and_xp_are_writable() {
    let cp = cp();
    // TRM table 3-2 / 3-39.
    assert_eq!(cp.sctlr(), 0x0005_0078);
    assert!(!cp.regime().unaligned, "U clear: unaligned loads rotate");
    cp.mcr(SCTLR, 0xffff_ffff).unwrap();
    let s = cp.sctlr();
    assert_eq!(s & sctlr::U, sctlr::U);
    assert_eq!(s & sctlr::XP, sctlr::XP);
    assert_eq!(s & sctlr::TE, 0, "ARMv6 has no Thumb exceptions");
    assert_eq!(s & sctlr::NMFI, 0);
    assert_eq!(s & (1 << 10), 0, "F should be zero");
    assert_eq!(s & 0x0005_0078, 0x0005_0078, "the should-be-ones stay");
    let regime = cp.regime();
    assert!(regime.unaligned);
    assert!(regime.translating);
    assert!(!regime.thumb_exceptions);
    // A big-endian strap is UBITINIT and BIGENDINIT both high: EE and U.
    let be = Cp15v7::arm1176(&Config::ARM1176JZFS.with_endian(Endian::Big));
    assert_eq!(be.sctlr() & (sctlr::EE | sctlr::U), sctlr::EE | sctlr::U);
}

#[test]
fn the_cp15_wait_for_interrupt_halts_and_the_cache_operations_are_accepted() {
    let cp = cp();
    assert_eq!(cp.mcr(op(0, 7, 0, 4), 0), Ok(CpEffect::HALT));
    assert_eq!(cp.mrc(op(0, 7, 0, 4)), Err(CpFault::Undefined));
    for (crm, opc2) in [
        (5, 0),
        (5, 4),
        (5, 6),
        (6, 0),
        (7, 0),
        (10, 0),
        (10, 4),
        (10, 5),
        (13, 1),
        (14, 0),
    ] {
        assert_eq!(
            cp.mcr(op(0, 7, crm, opc2), 0),
            Ok(CpEffect::NONE),
            "c7, c{crm}, {opc2}"
        );
    }
    assert_eq!(cp.mrc(op(0, 7, 10, 6)), Ok(0), "nothing is ever dirty");
    // The MCRR range operations (TRM table 3-3), and nothing else.
    for crm in [5, 6, 12, 14] {
        assert_eq!(cp.mcrr(15, 0, crm, 0x1000_2000), Ok(CpEffect::NONE));
    }
    assert_eq!(cp.mcrr(15, 0, 2, 0), Err(CpFault::Undefined));
    assert_eq!(cp.mcrr(15, 1, 14, 0), Err(CpFault::Undefined));
    // The A9 has no range operations.
    assert_eq!(
        Cp15v7::cortex_a9(&Config::CORTEX_A9).mcrr(15, 0, 14, 0),
        Err(CpFault::Undefined)
    );
}

#[test]
fn user_mode_reaches_the_barriers_the_thread_ids_and_a_validated_monitor() {
    let cp = cp();
    assert!(cp.mcr(user(op(0, 7, 10, 4)), 0).is_ok(), "DSB");
    assert!(cp.mcr(user(op(0, 7, 10, 5)), 0).is_ok(), "DMB");
    assert!(cp.mcr(user(op(0, 7, 5, 4)), 0).is_ok(), "prefetch flush");
    assert!(
        cp.mcr(user(op(0, 7, 0, 4)), 0).is_err(),
        "WFI is privileged"
    );
    assert!(cp.mrc(user(SCTLR)).is_err());
    assert!(cp.mcr(user(op(0, 13, 0, 3)), 1).is_err());
    assert!(cp.mrc(user(op(0, 13, 0, 3))).is_ok());
    assert!(cp.mrc(user(op(0, 15, 12, 1))).is_err());
    // TRM 3.2.50: the V bit opens the monitor to User mode.
    cp.mcr(op(0, 15, 9, 0), 1).unwrap();
    assert!(cp.mrc(user(op(0, 15, 12, 1))).is_ok());
}

// ---------------------------------------------------------------------------
// The performance monitor
// ---------------------------------------------------------------------------

#[test]
fn the_cycle_counter_counts_the_cores_cycles_when_enabled() {
    let cp = cp();
    let pmnc = op(0, 15, 12, 0);
    let ccnt = op(0, 15, 12, 1);
    cp.observe_cycles(100);
    assert_eq!(cp.mrc(ccnt), Ok(0), "disabled: nothing counts");
    cp.observe_cycles(200);
    // E, and event 0xff ("an increment each cycle") on count register 0.
    cp.mcr(pmnc, (0xff << 20) | 1).unwrap();
    cp.observe_cycles(1200);
    assert_eq!(cp.mrc(ccnt), Ok(1000));
    assert_eq!(
        cp.mrc(op(0, 15, 12, 2)),
        Ok(1000),
        "event 0xff counts cycles"
    );
    assert_eq!(cp.mrc(op(0, 15, 12, 3)), Ok(0), "event 0 is a cache miss");
    // D: one count per 64 cycles, counted at 64-cycle boundaries.
    cp.mcr(pmnc, (0xff << 20) | (1 << 3) | 1).unwrap();
    cp.observe_cycles(1200 + 640);
    assert_eq!(cp.mrc(ccnt), Ok(1010));
    // C and P reset the counters.
    cp.mcr(pmnc, (1 << 2) | (1 << 1) | 1).unwrap();
    assert_eq!(cp.mrc(ccnt), Ok(0));
    assert_eq!(cp.mrc(op(0, 15, 12, 2)), Ok(0));
    // A wrap sets CCR; writing it as one clears it.
    cp.mcr(ccnt, 0xffff_fff0).unwrap();
    cp.observe_cycles(1840 + 0x20);
    assert_eq!(cp.mrc(ccnt), Ok(0x10));
    assert_ne!(cp.mrc(pmnc).unwrap() & (1 << 10), 0);
    cp.mcr(pmnc, (1 << 10) | 1).unwrap();
    assert_eq!(cp.mrc(pmnc).unwrap() & (1 << 10), 0);
    // A Cortex-A9's monitor still does not count.
    let a9 = Cp15v7::cortex_a9(&Config::CORTEX_A9);
    a9.mcr(op(0, 9, 12, 0), 1).unwrap();
    a9.observe_cycles(5000);
    assert_eq!(a9.mrc(op(0, 9, 13, 0)), Ok(0));
}

// ---------------------------------------------------------------------------
// Translation
// ---------------------------------------------------------------------------

/// A backwards-compatible section: `AP[1:0]` only, no APX/XN.
fn legacy_section(pa: u32, ap: u32, domain: u32) -> u32 {
    (pa & 0xfff0_0000) | ((ap & 3) << 10) | (domain << 5) | 0b10
}

#[test]
fn with_xp_clear_small_pages_carry_four_subpage_permissions() {
    let cp = cp();
    let mut ram = Ram::new();
    // VA 0x0010_0000: a coarse table at L2, domain 0.
    ram.put(L1 + (1 << 2), L2 | 0b01);
    // A small page at VA 0x0010_0000 -> PA 0x0002_0000 with subpages
    // AP0 = 01 (privileged only), AP1 = 11 (all), AP2 = 10 (user read),
    // AP3 = 00 (nothing).
    ram.put(
        L2,
        // AP3 (bits 11:10) is 00.
        0x0002_0000 | (0b10 << 8) | (0b11 << 6) | (0b01 << 4) | 0b10,
    );
    // A large page at VA 0x0011_0000 (16 repeated entries) -> 0x0030_0000,
    // all four subpages read/write for everyone.
    for i in 0..16 {
        ram.put(L2 + ((0x10 + i) << 2), 0x0030_0000 | 0xff0 | 0b01);
    }
    // An extended small page at VA 0x0012_0000 -> 0x0004_0000, AP = 10.
    ram.put(L2 + (0x20 << 2), 0x0004_0000 | (0b10 << 4) | 0b11);
    enable(&cp, 0);
    assert_eq!(cp.sctlr() & sctlr::XP, 0);
    use AccessKind::{Fetch, Read, Write};
    // Subpage 0 (VA[11:10] = 0): privileged read/write, User nothing.
    assert_eq!(t(&cp, &ram, 0x0010_0004, Write, true), Ok(0x0002_0004));
    assert_eq!(
        t(&cp, &ram, 0x0010_0004, Read, false),
        Err(Fault::PERMISSION_PAGE.in_domain(0))
    );
    // Subpage 1: everyone.
    assert_eq!(t(&cp, &ram, 0x0010_0400, Write, false), Ok(0x0002_0400));
    // Subpage 2: User may read but not write.
    assert_eq!(t(&cp, &ram, 0x0010_0800, Read, false), Ok(0x0002_0800));
    assert!(t(&cp, &ram, 0x0010_0800, Write, false).is_err());
    // Subpage 3: nobody, with S and R clear.
    assert!(t(&cp, &ram, 0x0010_0c00, Read, true).is_err());
    // No execute-never in this format: a fetch is a read.
    assert_eq!(t(&cp, &ram, 0x0010_0400, Fetch, false), Ok(0x0002_0400));
    // The large page.
    assert_eq!(t(&cp, &ram, 0x0011_c123, Write, false), Ok(0x0030_c123));
    // The extended small page.
    assert_eq!(t(&cp, &ram, 0x0012_0010, Read, false), Ok(0x0004_0010));
    assert!(t(&cp, &ram, 0x0012_0010, Write, false).is_err());
}

#[test]
fn s_and_r_decide_what_ap_zero_grants() {
    // TRM table 6-1: S alone is privileged read-only; R alone is read-only
    // for everyone.
    let cp = cp();
    let mut ram = Ram::new();
    ram.put(L1, legacy_section(0, 0b00, 0));
    enable(&cp, 0);
    assert!(t(&cp, &ram, 0x100, AccessKind::Read, true).is_err());
    cp.mcr(SCTLR, cp.sctlr() | sctlr::S).unwrap();
    assert_eq!(t(&cp, &ram, 0x100, AccessKind::Read, true), Ok(0x100));
    assert!(t(&cp, &ram, 0x100, AccessKind::Write, true).is_err());
    assert!(t(&cp, &ram, 0x100, AccessKind::Read, false).is_err());
    cp.mcr(SCTLR, (cp.sctlr() & !sctlr::S) | sctlr::R).unwrap();
    assert_eq!(t(&cp, &ram, 0x100, AccessKind::Read, false), Ok(0x100));
    assert!(t(&cp, &ram, 0x100, AccessKind::Write, true).is_err());
}

#[test]
fn with_xp_set_the_armv6_format_is_the_short_descriptor_walk() {
    let cp = cp();
    let mut ram = Ram::new();
    // A section with APX = 1, AP = 01 (privileged read-only) and XN.
    ram.put(
        L1 + (0x300 << 2),
        0x0050_0000 | (1 << 15) | (0b01 << 10) | (1 << 4) | 0b10,
    );
    enable(&cp, sctlr::XP);
    assert_eq!(
        t(&cp, &ram, 0x3000_0040, AccessKind::Read, true),
        Ok(0x0050_0040)
    );
    assert!(t(&cp, &ram, 0x3000_0040, AccessKind::Write, true).is_err());
    assert!(
        t(&cp, &ram, 0x3000_0040, AccessKind::Fetch, true).is_err(),
        "XN"
    );
    // The same descriptor read in the backwards-compatible format has no
    // APX and no XN: AP = 01 is privileged read/write.
    cp.mcr(SCTLR, cp.sctlr() & !sctlr::XP).unwrap();
    assert_eq!(
        t(&cp, &ram, 0x3000_0040, AccessKind::Write, true),
        Ok(0x0050_0040)
    );
}

#[test]
fn the_fcse_pid_relocates_the_bottom_32_mib() {
    let cp = cp();
    let mut ram = Ram::new();
    // Megabyte 0x060 (VA 0x0600_0000) -> PA 0x0070_0000.
    ram.put(L1 + (0x060 << 2), legacy_section(0x0070_0000, 0b11, 0));
    ram.put(L1, legacy_section(0, 0b11, 0));
    enable(&cp, 0);
    assert_eq!(t(&cp, &ram, 0x10, AccessKind::Read, true), Ok(0x10));
    let generation = cp.regime().generation;
    cp.mcr(op(0, 13, 0, 0), 0x0600_0000).unwrap();
    assert_ne!(
        cp.regime().generation,
        generation,
        "a PID change invalidates"
    );
    assert_eq!(cp.fcse_pid(), 0x0600_0000);
    assert_eq!(t(&cp, &ram, 0x10, AccessKind::Read, true), Ok(0x0070_0010));
    // Above 32 MiB the address is left alone.
    assert_eq!(
        t(&cp, &ram, 0x0600_0010, AccessKind::Read, true),
        Ok(0x0070_0010)
    );
}

// ---------------------------------------------------------------------------
// The core, as an ARM1176
// ---------------------------------------------------------------------------

const RAM_SIZE: u64 = 0x2_0000;

fn arm11() -> (Arm, Arc<AddressSpace>) {
    let space = Arc::new(AddressSpace::new("cpu", 32));
    space
        .topology()
        .map(Region::ram("ram", Arc::new(RamStore::new(RAM_SIZE))), 0)
        .unwrap();
    let cpu = Arm::new(Config::ARM1176JZFS);
    cpu.attach_space(Arc::clone(&space));
    cpu.step(); // the reset sequence
    (cpu, space)
}

fn poke(space: &AddressSpace, at: u32, words: &[u32]) {
    for (i, word) in words.iter().enumerate() {
        space
            .write(
                u64::from(at) + 4 * i as u64,
                Width::U32,
                u64::from(*word),
                MemAttrs::DEFAULT,
            )
            .unwrap();
    }
}

#[test]
fn the_wfi_instruction_is_a_nop_and_cp15_wfi_waits() {
    let (cpu, space) = arm11();
    poke(
        &space,
        0x1000,
        &[
            0xe320_f003, // wfi                        ; a NOP on this part
            0xe3a0_0001, // mov r0, #1
            0xee07_0f90, // mcr p15, 0, r0, c7, c0, 4  ; wait for interrupt
            0xe3a0_1002, // mov r1, #2
        ],
    );
    cpu.set_pc(0x1000);
    cpu.step();
    assert!(!cpu.is_halted());
    cpu.step();
    assert_eq!(cpu.reg(0), 1);
    cpu.step();
    assert!(cpu.is_halted());
    for _ in 0..4 {
        cpu.step();
    }
    assert_eq!(cpu.reg(1), 0, "still waiting");
    // An interrupt wakes it whether or not it is masked (CPSR.I is set out
    // of reset), and execution continues after the MCR.
    cpu.set_irq(true);
    cpu.step();
    cpu.set_irq(false);
    cpu.step();
    assert_eq!(cpu.reg(1), 2);
}

#[test]
fn the_part_has_the_v6k_exclusives_but_not_thumb2() {
    let (cpu, space) = arm11();
    poke(
        &space,
        0x1000,
        &[
            0xe3a0_1c20, // mov r1, #0x2000
            0xe1d1_0f9f, // ldrexb r0, [r1]
            0xf57f_f01f, // clrex
            0xe301_0234, // movw r0, #0x1234           ; Thumb-2-era: undefined
        ],
    );
    poke(&space, 0x2000, &[0x0000_00a5]);
    poke(&space, 0x04, &[0xeaff_fffe]); // the undefined vector: b .
    cpu.set_pc(0x1000);
    for _ in 0..4 {
        cpu.step();
    }
    assert_eq!(cpu.reg(0), 0xa5, "LDREXB executed");
    assert_eq!(
        cpu.mode(),
        Mode::UNDEFINED,
        "MOVW is not an ARMv6K instruction"
    );
}

#[test]
fn sctlr_u_turns_a_rotated_unaligned_load_into_a_real_one() {
    let (cpu, space) = arm11();
    poke(&space, 0x2000, &[0x4433_2211, 0x8877_6655]);
    poke(
        &space,
        0x1000,
        &[
            0xe3a0_1c20, // mov r1, #0x2000
            0xe281_1001, // add r1, r1, #1
            0xe591_0000, // ldr r0, [r1]               ; U clear: rotated
            0xee11_2f10, // mrc p15, 0, r2, c1, c0, 0
            0xe382_2501, // orr r2, r2, #0x400000      ; U
            0xee01_2f10, // mcr p15, 0, r2, c1, c0, 0
            0xe591_3000, // ldr r3, [r1]               ; U set: unaligned
        ],
    );
    cpu.set_pc(0x1000);
    for _ in 0..7 {
        cpu.step();
    }
    assert_eq!(cpu.reg(0), 0x1144_3322);
    assert_eq!(cpu.reg(3), 0x5544_3322);
}

#[test]
fn guest_code_reads_the_cycle_counter() {
    let (cpu, space) = arm11();
    poke(
        &space,
        0x1000,
        &[
            0xe3a0_0001, // mov r0, #1
            0xee0f_0f1c, // mcr p15, 0, r0, c15, c12, 0 ; PMNC.E
            0xe1a0_0000, // nop
            0xe1a0_0000, // nop
            0xee1f_3f3c, // mrc p15, 0, r3, c15, c12, 1 ; CCNT
            0xee1f_4f3c, // mrc p15, 0, r4, c15, c12, 1 ; CCNT
        ],
    );
    cpu.set_pc(0x1000);
    for _ in 0..6 {
        cpu.step();
    }
    let (first, second) = (cpu.reg(3), cpu.reg(4));
    assert!(first > 0, "the counter moved across two NOPs");
    assert!(second > first, "and keeps moving: {first} then {second}");
    assert_eq!(cpu.cp15v7().unwrap().cycle_counter(), second);
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn the_vfp_is_a_vfpv2_vfp11() {
    let (cpu, space) = arm11();
    poke(
        &space,
        0x1000,
        &[
            0xee11_0f50, // mrc p15, 0, r0, c1, c0, 2   ; CPACR
            0xe380_0603, // orr r0, r0, #0x00300000     ; cp10
            0xe380_0503, // orr r0, r0, #0x00c00000     ; cp11
            0xee01_0f50, // mcr p15, 0, r0, c1, c0, 2
            0xe3a0_0101, // mov r0, #0x40000000
            0xeee8_0a10, // vmsr fpexc, r0              ; EN
            0xeef0_1a10, // vmrs r1, fpsid
        ],
    );
    cpu.set_pc(0x1000);
    for _ in 0..7 {
        cpu.step();
    }
    assert_eq!(cpu.mode(), Mode::SUPERVISOR, "nothing trapped");
    // Implementer ARM, a hardware implementation, subarchitecture 1 (VFPv2),
    // part 0x20, variant 0xb (TRM 20.4.1).
    assert_eq!(cpu.reg(1) & 0xffff_fff0, 0x4101_20b0);
}

// ---------------------------------------------------------------------------
// The device surface
// ---------------------------------------------------------------------------

fn snapshot(cpu: &Arm) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        cpu.save(&mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

fn restore(cpu: &Arm, bytes: &[u8]) {
    let reader = StateReader::new(bytes).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    cpu.load(&mut chunk.reader()).unwrap();
}

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn the_arm1176_round_trips_through_a_snapshot_with_an_identical_hash() {
    let (cpu, _space) = arm11();
    let cp15 = Arc::clone(cpu.cp15v7().unwrap());
    cp15.observe_cycles(10);
    for (o, value) in [
        (op(0, 2, 0, 0), 0x0000_8000),
        (op(0, 3, 0, 0), 0x5555_5555),
        (op(0, 13, 0, 0), 0x0200_0000),
        (op(0, 13, 0, 1), 0x42),
        (op(0, 9, 0, 0), 0xffff_fff1),
        (op(0, 15, 9, 0), 1),
        (op(0, 15, 12, 0), 1),
        (op(0, 6, 0, 1), 0x1234),
        (SCTLR, cp15.sctlr() | sctlr::XP | sctlr::U),
    ] {
        cp15.mcr(o, value).unwrap();
    }
    cp15.observe_cycles(110);
    let bytes = snapshot(&cpu);

    let (other, _space) = arm11();
    restore(&other, &bytes);
    assert_eq!(hash(&snapshot(&other)), hash(&bytes));
    let restored = other.cp15v7().unwrap();
    assert_eq!(restored.fcse_pid(), 0x0200_0000);
    assert_eq!(restored.cycle_counter(), 100);
    assert_eq!(restored.sctlr() & sctlr::XP, sctlr::XP);
    // The anchor came back too: counting resumes from where it stood.
    restored.observe_cycles(150);
    assert_eq!(restored.cycle_counter(), 140);

    other.reset(ResetKind::Cold);
    assert_eq!(other.cp15v7().unwrap().sctlr(), 0x0005_0078);
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn the_cpu_property_names_the_part_and_brings_its_cp15() {
    use crate::core::props::Props;
    use crate::cpu::arm::aprofile::System;

    let mut props = Props::new();
    props.insert("cpu", "arm1176jzf-s");
    let cpu = Arm::from_props(&props).expect("an ARM1176");
    assert_eq!(cpu.config().system, System::Arm1176);
    assert_eq!(
        cpu.config().arch,
        crate::cpu::arm::aprofile::Arch::ARM1176JZFS
    );
    assert!(cpu.cp15v7().expect("its CP15").is_arm1176());
    for (part, system) in [
        ("arm1176jzf-s", "cortex-a9"),
        ("cortex-a9", "arm1176"),
        ("arm926ejs", "arm1176"),
    ] {
        let mut wrong = Props::new();
        wrong.insert("cpu", part);
        wrong.insert("cp15", system);
        assert!(Arm::from_props(&wrong).is_err(), "{part} with {system}");
    }
    assert_eq!(
        System::parse(System::Arm1176.as_str()),
        Some(System::Arm1176)
    );
}
