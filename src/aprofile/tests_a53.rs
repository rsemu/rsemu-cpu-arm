//! Synthetic AArch32 guests assembled with llvm-mc -triple=armv8a-none-eabi
//! -mcpu=cortex-a53. Exercise instruction decode as well as the timer.
use super::*;
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

fn cpu(program: &[u32]) -> Arm {
    let mut cfg = Config::CORTEX_A53_A32;
    cfg.cpu_id = 2;
    let mut bytes = image(&arm(program));
    // IRQ handler: mark entry, disable both comparators and return.
    put(
        &mut bytes,
        0x80,
        &arm(&[
            0xe3a0_a02a, // mov r10,#42
            0xe3a0_0000, // mov r0,#0
            0xee0e_0f32, // mcr p15,0,r0,c14,c2,1
            0xee0e_0f33, // mcr p15,0,r0,c14,c3,1
            0xe25e_f004, // subs pc,lr,#4
        ]),
    );
    Machine::new(cfg, &bytes, true)
        .cpu
        .with_counter(19_200_000, 52)
        .unwrap()
}

#[test]
fn id_registers_describe_the_implemented_subset() {
    let cpu = cpu(&[
        0xee10_0f10, // MIDR
        0xee10_1fb0, // MPIDR
        0xee10_2f31, // ID_PFR1
        0xee10_3f91, // ID_MMFR0
        0xee10_4f12, // ID_ISAR0
        0xee1e_5f10, // CNTFRQ
        0xe3a0_602a, // mov r6,#42
        0xe3a0_7003, // mov r7,#3
        0xe738_f716, // udiv r8,r6,r7
        0xeaff_fffe,
    ]);
    cpu.run_budget(100);
    assert_eq!(cpu.reg(0), 0x410f_d034);
    assert_eq!(cpu.reg(1), 0x8000_0002);
    assert_eq!(cpu.reg(2), 0x0001_0001);
    assert_eq!(cpu.reg(3) & 15, 3);
    assert_eq!(cpu.reg(4) >> 24, 2);
    assert_eq!(cpu.reg(5), 19_200_000);
    assert_eq!(cpu.reg(8), 14);
}

#[test]
fn cp14_identifies_the_a53_debug_architecture() {
    let probe = cpu(&[
        0xee10_0e10, // mrc p14,0,r0,c0,c0,0   DBGDIDR
        0xee17_1ef2, // mrc p14,0,r1,c7,c2,7   DBGDEVID
        0xee17_2ef1, // mrc p14,0,r2,c7,c1,7   DBGDEVID1
        0xee17_3ef0, // mrc p14,0,r3,c7,c0,7   DBGDEVID2
        0xee12_4e10, // mrc p14,0,r4,c2,c0,0   DBGDSAR
        0xee10_5e16, // mrc p14,0,r5,c0,c6,0   DBGWFAR
        0xee11_6e10, // mrc p14,0,r6,c1,c0,0   DBGDRAR
        0xee10_7f51, // mrc p15,0,r7,c0,c1,2   ID_DFR0
        0xee17_8ede, // mrc p14,0,r8,c7,c14,6  DBGAUTHSTATUS
        0xeaff_fffe,
    ]);
    probe.run_budget(100);
    assert_eq!(probe.mode(), Mode::SUPERVISOR);
    // Six breakpoint pairs, four watchpoint pairs, two context comparators,
    // ARMv8 debug ID. No EL3, EL2, double lock or PC sampling.
    assert_eq!(probe.reg(0), 0x3516_c000);
    assert_eq!(probe.reg(1), 0xf10);
    assert_eq!(probe.reg(2), 2);
    for reg in 3..=6 {
        assert_eq!(probe.reg(reg), 0, "r{reg}");
    }
    assert_eq!(probe.reg(7), 6, "ID_DFR0.CopDbg: Armv8 debug through CP14");
    assert_eq!(
        probe.reg(8),
        0xa,
        "Non-secure debug implemented, not enabled"
    );
}

#[test]
fn cp14_discovery_respects_user_access_and_read_only_ids() {
    let user = cpu(&[
        0xee10_0e10, // mrc p14,0,r0,c0,c0,0  DBGDIDR is accessible from EL0
        0xee10_1e11, // mrc p14,0,r1,c0,c1,0  and so is DBGDSCRint
        0xee17_1ef2, // mrc p14,0,r1,c7,c2,7  DBGDEVID requires privilege
    ]);
    user.step(); // reset
    user.step(); // reset vector
    assert_eq!(user.pc(), START);
    user.enter_user_mode();
    user.step();
    assert_eq!(user.mode(), Mode::USER);
    assert_eq!(user.reg(0), 0x3516_c000);
    user.step();
    assert_eq!((user.mode(), user.reg(1)), (Mode::USER, 0));
    user.step();
    assert_eq!(user.mode(), Mode::UNDEFINED);

    // DBGDSCRext is PL1's, and its UDCCdis takes the EL0 views away.
    for (program, undefined) in [
        (&[0xee10_0e52][..], true),  // mrc p14,0,r0,c0,c2,2  DBGDSCRext
        (&[0xee10_0e11][..], false), // mrc p14,0,r0,c0,c1,0  DBGDSCRint
    ] {
        let user = cpu(program);
        user.step();
        user.step();
        user.enter_user_mode();
        user.step();
        assert_eq!(user.mode() == Mode::UNDEFINED, undefined);
    }
    let locked_out = cpu(&[
        0xe3a0_0a01, // mov r0,#0x1000        UDCCdis
        0xee00_0e52, // mcr p14,0,r0,c0,c2,2  DBGDSCRext
        0xee10_1e10, // mrc p14,0,r1,c0,c0,0  DBGDIDR
    ]);
    for _ in 0..4 {
        locked_out.step();
    }
    assert_eq!(locked_out.mode(), Mode::SUPERVISOR);
    locked_out.enter_user_mode();
    locked_out.step();
    assert_eq!(locked_out.mode(), Mode::UNDEFINED, "UDCCdis hides DBGDIDR");

    // A read-only register refuses a write, the write-only one a read, an
    // unallocated encoding both, and the Cortex-A9 has no CP14 at all.
    for word in [
        0xee00_6e10, // mcr p14,0,r6,c0,c0,0  DBGDIDR
        0xee01_6e91, // mcr p14,0,r6,c1,c1,4  DBGOSLSR
        0xee11_6e90, // mrc p14,0,r6,c1,c0,4  DBGOSLAR
        0xee12_6e50, // mrc p14,0,r6,c2,c0,2  nothing
        0xee10_6e96, // mrc p14,0,r6,c0,c6,4  DBGBVR6: there are six
        0xee10_6ed4, // mrc p14,0,r6,c0,c4,6  DBGWVR4: there are four
    ] {
        let write = cpu(&[word]);
        write.run_budget(32);
        assert_eq!(write.mode(), Mode::UNDEFINED, "{word:#010x}");
    }
    let a9 = Machine::new(Config::CORTEX_A9, &image(&arm(&[0xee10_0e10])), true);
    a9.cpu.run_budget(32);
    assert_eq!(a9.cpu.mode(), Mode::UNDEFINED);
}

/// What an operating system does to a Cortex-A53's debug registers when it
/// brings a core up, as DDI 0487 G8.3 describes each register: clear the OS
/// lock, clear vector catch, enable monitor debug and read it back, zero the
/// comparators, and size a watchpoint by writing all of `DBGWCR.BAS`. Every
/// step used to be an Undefined Instruction exception after `DBGDIDR`.
#[test]
fn cp14_controls_read_back_what_an_operating_system_writes() {
    let probe = cpu(&[
        0xee11_0e91, // mrc p14,0,r0,c1,c1,4  DBGOSLSR
        0xe3a0_c000, // mov r12,#0
        0xee01_ce90, // mcr p14,0,r12,c1,c0,4 DBGOSLAR := 0
        0xee11_1e91, // mrc p14,0,r1,c1,c1,4  DBGOSLSR
        0xee00_ce17, // mcr p14,0,r12,c0,c7,0 DBGVCR := 0
        0xee10_2e52, // mrc p14,0,r2,c0,c2,2  DBGDSCRext
        0xe3a0_b902, // mov r11,#0x8000       MDBGen
        0xee00_be52, // mcr p14,0,r11,c0,c2,2 DBGDSCRext
        0xee10_3e52, // mrc p14,0,r3,c0,c2,2  DBGDSCRext
        0xee10_4e11, // mrc p14,0,r4,c0,c1,0  DBGDSCRint
        0xe3e0_a000, // mvn r10,#0
        0xee00_ae95, // mcr p14,0,r10,c0,c5,4 DBGBVR5 := ~0
        0xee10_5e95, // mrc p14,0,r5,c0,c5,4
        0xee00_aeb5, // mcr p14,0,r10,c0,c5,5 DBGBCR5 := ~0
        0xee10_6eb5, // mrc p14,0,r6,c0,c5,5
        0xee00_aed3, // mcr p14,0,r10,c0,c3,6 DBGWVR3 := ~0
        0xee10_7ed3, // mrc p14,0,r7,c0,c3,6
        0xee00_aef3, // mcr p14,0,r10,c0,c3,7 DBGWCR3 := ~0
        0xee10_8ef3, // mrc p14,0,r8,c0,c3,7
        0xee10_9e17, // mrc p14,0,r9,c0,c7,0  DBGVCR
        0xeaff_fffe,
    ]);
    probe.run_budget(200);
    assert_eq!(probe.mode(), Mode::SUPERVISOR, "nothing was Undefined");
    assert_eq!(probe.reg(0), 0b1010, "reset: lock implemented and set");
    assert_eq!(probe.reg(1), 0b1000, "unlocked");
    assert_eq!(probe.reg(2), 0, "monitor debug is off at reset");
    assert_eq!(probe.reg(3), 0x8000, "MDBGen reads back");
    assert_eq!(probe.reg(4), 0x8000, "in the internal view too");
    assert_eq!(probe.reg(5), 0xffff_fffc);
    assert_eq!(probe.reg(6), 0x00ff_e1e7);
    assert_eq!(probe.reg(7), 0xffff_fffc);
    assert_eq!(
        probe.reg(8),
        0x1f1f_ffff,
        "BAS is eight bits: 8-byte watchpoints"
    );
    assert_eq!(probe.reg(9), 0);

    // The lock key, the claim tags and the registers with nothing behind.
    let rest = cpu(&[
        0xee01_0e90, // mcr p14,0,r0,c1,c0,4  DBGOSLAR := key
        0xee11_1e91, // mrc p14,0,r1,c1,c1,4  DBGOSLSR
        0xee17_2ed8, // mrc p14,0,r2,c7,c8,6  DBGCLAIMSET
        0xe3a0_c0a5, // mov r12,#0xa5
        0xee07_ced8, // mcr p14,0,r12,c7,c8,6 DBGCLAIMSET
        0xe3a0_c021, // mov r12,#0x21
        0xee07_ced9, // mcr p14,0,r12,c7,c9,6 DBGCLAIMCLR
        0xee17_3ed9, // mrc p14,0,r3,c7,c9,6  DBGCLAIMCLR
        0xe3e0_a000, // mvn r10,#0
        0xee01_ae93, // mcr p14,0,r10,c1,c3,4 DBGOSDLR
        0xee11_4e93, // mrc p14,0,r4,c1,c3,4
        0xee01_ae94, // mcr p14,0,r10,c1,c4,4 DBGPRCR
        0xee11_5e94, // mrc p14,0,r5,c1,c4,4
        0xee01_ae34, // mcr p14,0,r10,c1,c4,1 DBGBXVR4
        0xee11_6e34, // mrc p14,0,r6,c1,c4,1
        0xee00_ae17, // mcr p14,0,r10,c0,c7,0 DBGVCR
        0xee10_7e17, // mrc p14,0,r7,c0,c7,0
        0xeaff_fffe,
    ]);
    rest.step();
    rest.step();
    rest.set_reg(0, 0xc5ac_ce55);
    rest.run_budget(200);
    assert_eq!(rest.mode(), Mode::SUPERVISOR);
    assert_eq!(rest.reg(1), 0b1010, "the key locks");
    assert_eq!(rest.reg(2), 0xff, "eight claim tags");
    assert_eq!(rest.reg(3), 0x84);
    assert_eq!(rest.reg(4), 0, "no double lock");
    assert_eq!(rest.reg(5), 1, "CORENPDRQ");
    assert_eq!(rest.reg(6), 0, "no EL2, no VMID to match");
    assert_eq!(rest.reg(7), 0xde);

    // The registers are state: a snapshot carries them and a reset puts
    // the OS lock back.
    let bytes = snapshot(&rest);
    let other = cpu(&[]);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    other.load(&mut chunk.reader()).unwrap();
    assert_eq!(snapshot(&other), bytes);
    rest.reset(rsemu_core::device::ResetKind::Cold);
    assert_ne!(snapshot(&rest), bytes);
}

#[test]
fn counters_and_full_width_compare_values_use_pair_transfers() {
    let cpu = cpu(&[
        0xec51_0f0e, // mrrc p15,0,r0,r1,c14
        0xec53_2f1e, // mrrc p15,1,r2,r3,c14
        0xec45_4f2e, // mcrr p15,2,r4,r5,c14
        0xec45_4f3e, // mcrr p15,3,r4,r5,c14
        0xec57_6f2e, // mrrc p15,2,r6,r7,c14
        0xec59_8f3e, // mrrc p15,3,r8,r9,c14
        0xeaff_fff8, // b start
    ]);
    cpu.step();
    cpu.set_reg(4, 0xfedc_ba98);
    cpu.set_reg(5, 0x1234_5678);
    cpu.run_budget(52 * 100 + 20);
    assert_eq!(cpu.reg(0), 100);
    assert_eq!(cpu.reg(2), 100);
    for i in [6, 8] {
        assert_eq!(cpu.reg(i), 0xfedc_ba98);
        assert_eq!(cpu.reg(i + 1), 0x1234_5678);
    }
}

pub(super) fn snapshot(cpu: &Arm) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut c = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        cpu.save(&mut c).unwrap();
    }
    writer.to_vec().unwrap()
}

pub(super) fn restore(cpu: &Arm, bytes: &[u8]) {
    let reader = StateReader::new(bytes).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    cpu.load(&mut chunk.reader()).unwrap();
}

#[test]
fn both_deadlines_wake_wfi_inside_a_budget_and_survive_restore() {
    for i in 0..2 {
        let cpu = cpu(&[
            0xe3a0_000a,     // mov r0,#10
            0xee0e_0f12 + i, // CNTP_TVAL or CNTV_TVAL
            0xe3a0_0001,
            0xee0e_0f32 + i, // CNTP_CTL or CNTV_CTL
            0xf108_0080,     // cpsie i
            0xe320_f003,     // wfi
            0xe3a0_b05a,     // mov r11,#90
            0xeaff_fffe,
        ]);
        cpu.run_budget(60);
        assert!(cpu.is_halted());
        let saved = snapshot(&cpu);
        cpu.run_budget(459);
        assert!(cpu.is_halted());
        assert_eq!(cpu.cycles(), 519);
        cpu.run_budget(101);
        assert_eq!(cpu.reg(10), 42);
        assert_eq!(cpu.reg(11), 90);
        let end = snapshot(&cpu);
        restore(&cpu, &saved);
        assert_eq!(snapshot(&cpu), saved);
        cpu.run_budget(560);
        assert_eq!(snapshot(&cpu), end);
        restore(&cpu, &saved);
        cpu.run_to_exit_ticks(560);
        assert_eq!(snapshot(&cpu), end);
    }
}

#[test]
fn negative_tval_and_read_only_status_do_not_raise_a_masked_irq() {
    let cpu = cpu(&[
        0xe3e0_0000, // mvn r0,#0
        0xee0e_0f13, // CNTV_TVAL=-1
        0xe3a0_0003,
        0xee0e_0f33, // enable + mask
        0xee1e_1f33, // CNTV_CTL
        0xee1e_3f13, // CNTV_TVAL
        0xf108_0080, // cpsie i
        0xe320_f003, // wfi
        0xeaff_fffe,
    ]);
    cpu.run_budget(1000);
    assert_eq!(cpu.reg(1), 7);
    assert_eq!(cpu.reg(3), u32::MAX);
    assert!(cpu.is_halted());
    assert_eq!(cpu.reg(10), 0);
}

#[test]
fn kernel_controls_user_reads_and_timer_registers_are_part_specific() {
    let program = [
        0xe3a0_0002,
        0xee0e_0f11,
        0xec53_2f1e,
        0xec51_0f0e,
        0xeaff_fffe,
    ];
    let cpu = cpu(&program);
    for _ in 0..4 {
        cpu.step();
    }
    assert_eq!(cpu.pc(), START + 8);
    cpu.enter_user_mode();
    cpu.step();
    assert_eq!(cpu.mode(), Mode::USER);
    cpu.step();
    assert_eq!(cpu.mode(), Mode::UNDEFINED);
    for cfg in [Config::CORTEX_A9, Config::ARM1176JZFS] {
        let m = Machine::new(cfg, &image(&arm(&[0xee1e_5f10])), true);
        m.cpu.run_budget(32);
        assert_eq!(m.cpu.mode(), Mode::UNDEFINED);
    }
}

#[test]
fn joined_a53_sev_wakes_wfe_and_only_its_own_cluster() {
    let tx = cpu(&[0xe320_f004, 0xeaff_fffe]); // SEV
    let waiting = [0xe320_f002, 0xe3a0_0007, 0xeaff_fffe]; // WFE, mov r0,#7
    let rx = cpu(&waiting);
    let other = cpu(&waiting);
    tx.join_cluster(&rx);
    for c in [&rx, &other] {
        c.run_budget(100);
        assert!(c.is_halted());
    }
    tx.run_budget(100);
    rx.run_budget(100);
    other.run_budget(100);
    assert_eq!(rx.reg(0), 7);
    assert!(other.is_halted());
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
#[test]
fn jit_hot_loop_takes_the_same_timer_irq_as_interpretation() {
    let loop_code = [
        0xe3a0_00ff, // mov r0,#255
        0xee0e_0f12, // CNTP_TVAL
        0xe3a0_0001,
        0xee0e_0f32, // CNTP_CTL
        0xf108_0080, // cpsie i
        0xe289_9001, // add r9,r9,#1
        0xeaff_fffd, // b add
    ];
    let reference = cpu(&loop_code);
    let translated = cpu(&loop_code).with_engine(Engine::JitHost);
    for budget in [52 * 255 - 1, 1, 2, 40] {
        reference.run_budget(budget);
        translated.run_budget(budget);
        assert_eq!(snapshot(&reference), snapshot(&translated));
    }
    assert_eq!(translated.reg(10), 42);
    assert!(translated.jit_stats().unwrap().translated > 0);
}

#[test]
fn system_names_follow_the_published_discriminants() {
    assert_eq!(System::Arm1176 as usize, 3);
    for (id, name) in System::NAMES.iter().enumerate() {
        let system = System::parse(name).unwrap();
        assert_eq!(system as usize, id);
        assert_eq!(system.as_str(), *name);
    }
}

fn ordered_user(wide_thumb: bool, program: &[u32]) -> Machine {
    let code = if wide_thumb {
        let halves = program
            .iter()
            .flat_map(|w| [(w >> 16) as u16, *w as u16])
            .collect::<Vec<_>>();
        thumb(&halves)
    } else {
        arm(program)
    };
    let m = Machine::new(Config::CORTEX_A53_A32, &image(&code), true);
    m.cpu.enter_user_mode();
    m.cpu.set_pc(START);
    if wide_thumb {
        m.cpu.step();
        m.cpu.step();
    }
    m.cpu.set_reg(3, 0x200);
    m
}

#[test]
fn release_stores_never_write_pc_and_plain_acquires_never_reserve() {
    for (thumb, program) in [
        (
            false,
            [
                0xe1c3_fc91,
                0xe1d3_1c9f, // stlb r1,[r3] / ldab r1,[r3]
                0xe1e3_fc91,
                0xe1f3_1c9f, // stlh / ldah
                0xe183_fc91,
                0xe193_1c9f, // stl / lda
                0xe183_0e91, // stlex r0,r1,[r3]
            ],
        ),
        (
            true,
            [
                0xe8c3_1f8f,
                0xe8d3_1f8f,
                0xe8c3_1f9f,
                0xe8d3_1f9f,
                0xe8c3_1faf,
                0xe8d3_1faf,
                0xe8c3_1fe0,
            ],
        ),
    ] {
        let m = ordered_user(thumb, &program);
        let cpu = &m.cpu;
        for expected in [0xef, 0xcdef, 0x89ab_cdef] {
            cpu.set_reg(1, 0x89ab_cdef);
            let pc = cpu.pc();
            cpu.step();
            assert_eq!(cpu.pc(), pc + 4);
            assert_eq!(m.word(0x200), expected);
            cpu.set_reg(1, 0);
            cpu.step();
            assert_eq!(cpu.reg(1), expected);
            assert_eq!(cpu.mode(), Mode::USER);
        }
        cpu.set_reg(1, 42);
        cpu.step();
        assert_eq!(cpu.reg(0), 1);
        assert_eq!(m.word(0x200), 0x89ab_cdef);
    }
}

#[test]
fn ordered_exclusive_pairs_use_the_monitor_in_both_states() {
    for (thumb, program) in [
        (
            false,
            [
                0xe1d3_1e9f,
                0xe1c3_0e91, // ldaexb r1,[r3] / stlexb r0,r1,[r3]
                0xe1f3_1e9f,
                0xe1e3_0e91, // ldaexh / stlexh
                0xe193_1e9f,
                0xe183_0e91, // ldaex / stlex
                0xe1b3_0e9f,
                0xe1a3_2e90, // ldaexd r0,r1,[r3] / stlexd r2,r0,r1,[r3]
                0xe1a3_2e90, // second stlexd must fail
            ],
        ),
        (
            true,
            [
                0xe8d3_1fcf,
                0xe8c3_1fc0,
                0xe8d3_1fdf,
                0xe8c3_1fd0,
                0xe8d3_1fef,
                0xe8c3_1fe0,
                0xe8d3_01ff,
                0xe8c3_01f2,
                0xe8c3_01f2,
            ],
        ),
    ] {
        let m = ordered_user(thumb, &program);
        let cpu = &m.cpu;
        for expected in [0x78, 0x5678, 0x1234_5678] {
            let old = m.word(0x200);
            cpu.step();
            assert_eq!(cpu.reg(1), old);
            cpu.set_reg(1, 0x1234_5678);
            cpu.set_reg(0, 1);
            cpu.step();
            assert_eq!(cpu.reg(0), 0);
            assert_eq!(m.word(0x200), expected);
        }
        cpu.step();
        assert_eq!(cpu.reg(0), 0x1234_5678);
        assert_eq!(cpu.reg(1), 0);
        cpu.set_reg(0, 0x2345_6789);
        cpu.set_reg(1, 0xfeed_face);
        cpu.set_reg(2, 1);
        cpu.step();
        assert_eq!(cpu.reg(2), 0);
        cpu.set_reg(1, 1);
        cpu.step();
        assert_eq!(cpu.reg(2), 1);
        assert_eq!(m.word(0x200), 0x2345_6789);
        assert_eq!(m.word(0x204), 0xfeed_face);
        assert_eq!(cpu.mode(), Mode::USER);
    }
}

#[test]
fn acquire_release_alignment_faults_and_invalid_encodings() {
    for word in [0xe183_fc91, 0xe193_1c9f, 0xe1e3_fc91, 0xe1f3_1c9f] {
        let m = ordered_user(false, &[word]);
        m.cpu.set_reg(3, 0x201);
        m.cpu.set_reg(1, 123);
        m.cpu.step();
        assert_eq!(m.cpu.mode(), Mode::ABORT);
        assert_eq!(m.word(0x200), 0);
        assert_eq!(m.cpu.reg(1), 123);
    }
    use isa::Insn::Undefined;
    for arch in [Arch::CORTEX_A9, Arch::ARM1176JZFS, Config::ARM926EJS.arch] {
        assert_eq!(isa::decode_for(&arch, 0xe183_fc91).insn, Undefined);
        assert_eq!(thumb2::decode_for(&arch, 0xe8d3, 0x1fef).insn, Undefined);
    }
    let arch = &Arch::CORTEX_A53_A32;
    for word in [
        0xe183_0c91,
        0xe183_fe91,
        0xe1b3_1e9f,
        0xe1b3_0c9f,
        0xe193_fc9f,
        0xe18f_fc91,
    ] {
        assert_eq!(isa::decode_for(arch, word).insn, Undefined);
    }
    for second in [0x1f80, 0x1fbf, 0x1fef, 0x01a0] {
        assert_eq!(thumb2::decode_for(arch, 0xe8c3, second).insn, Undefined);
    }
    assert_eq!(
        alloc::format!("{}", isa::decode_for(arch, 0x1183_fc91)),
        "STLNE r1, [r3]"
    );
    assert_eq!(
        alloc::format!("{}", thumb2::decode_for(arch, 0xe8c3, 0x01f2)),
        "STLEXD r2, r0, r1, [r3]"
    );
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn scalar_fused_operations_apply_the_signs_before_one_rounding() {
    let cases = [
        (0xeea1_0b02, 7.0f64), // vfma.f64 d0,d1,d2
        (0xeea1_0b42, -5.0),   // vfms.f64 d0,d1,d2
        (0xee91_0b42, -7.0),   // vfnma.f64 d0,d1,d2
        (0xee91_0b02, 5.0),    // vfnms.f64 d0,d1,d2
        (0xeea0_0a81, 7.0),    // vfma.f32 s0,s1,s2
        (0xeea0_0ac1, -5.0),   // vfms.f32 s0,s1,s2
        (0xee90_0ac1, -7.0),   // vfnma.f32 s0,s1,s2
        (0xee90_0a81, 5.0),    // vfnms.f32 s0,s1,s2
    ];
    let cpu = ordered_user(false, &cases.map(|(word, _)| word)).cpu;
    for (word, expected) in cases {
        let dp = word & 0x100 != 0;
        let bits = |x: f64| {
            if dp {
                x.to_bits()
            } else {
                u64::from((x as f32).to_bits())
            }
        };
        let mut v = cpu.vfp().unwrap();
        for i in 0..3 {
            v.set(dp, i, bits(f64::from(i + 1)));
        }
        cpu.set_vfp(v);
        cpu.step();
        v.set(dp, 0, bits(expected));
        assert_eq!(cpu.vfp().unwrap(), v, "{word:08x}");
        assert_eq!(cpu.mode(), Mode::USER);
    }

    let cpu = ordered_user(
        true,
        &[
            0xeeed_fbae, // vfma.f64 d31,d29,d30
            0xeeee_fa8f, // vfma.f32 s31,s29,s30
        ],
    )
    .cpu;
    let mut v = cpu.vfp().unwrap();
    // (1+epsilon)*(1-epsilon)-1 = -epsilon^2. A separately
    // rounded product would give zero in both precisions.
    v.set_d(29, 0x3ff0_0000_0000_0001);
    v.set_d(30, 0x3fef_ffff_ffff_fffe);
    v.set_d(31, 0xbff0_0000_0000_0000);
    v.set_s(29, 0x3f80_0001);
    v.set_s(30, 0x3f7f_fffe);
    v.set_s(31, 0xbf80_0000);
    cpu.set_vfp(v);
    cpu.step();
    cpu.step();
    v.set_d(31, 0xb970_0000_0000_0000);
    v.set_s(31, 0xa880_0000);
    assert_eq!(cpu.vfp().unwrap(), v);
    assert_eq!(cpu.mode(), Mode::USER);
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn fused_nan_order_invalid_and_vfp_access_checks() {
    use vfp::fpscr;
    const VFMA: u32 = 0xeea1_0b02;
    let cpu = ordered_user(false, &[VFMA; 4]).cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(0, 0x7ff8_0000_0000_1111);
    v.set_d(1, 0x7ff8_0000_0000_2222);
    cpu.set_vfp(v);
    cpu.step();
    assert_eq!(cpu.vfp().unwrap(), v);
    v.set_d(1, 0x7ff0_0000_0000_0000);
    cpu.set_vfp(v);
    cpu.step();
    v.set_d(0, 0x7ff8_0000_0000_0000);
    v.fpscr |= fpscr::IOC;
    assert_eq!(cpu.vfp().unwrap(), v);
    v.fpexc = 0;
    cpu.set_vfp(v);
    cpu.step();
    assert_eq!(cpu.mode(), Mode::UNDEFINED);
    assert!(vfpisa::decode(VFMA).is_none());
    let a = disasm::disassemble_arm(0, 0x1ea1_0b02);
    let t = disasm::disassemble_thumb_for(&Arch::CORTEX_A53_A32, 0, 0xeeed, 0xfbae);
    assert!(alloc::format!("{a}").ends_with("VFMANE.F64 d0, d1, d2"));
    assert!(alloc::format!("{t}").ends_with("VFMA.F64 d31, d29, d30"));
}

/// A core counting in a loop with one comparator `tval` counts ahead, whose
/// handler records where it was entered: the return address in `r8`, the
/// loop's counter in `r9`.
fn expiring(timer: u32, tval: u32, engine: Engine, routed: bool) -> Arm {
    assert!(tval < 256);
    let mut cfg = Config::CORTEX_A53_A32;
    cfg.cpu_id = 2;
    let mut bytes = image(&arm(&[
        0xe3a0_0000 | tval,  //    mov  r0,#tval
        0xee0e_0f12 + timer, //    CNTP_TVAL or CNTV_TVAL
        0xe3a0_0001,         //    mov  r0,#1
        0xee0e_0f32 + timer, //    CNTP_CTL or CNTV_CTL: ENABLE
        0xf108_0080,         //    cpsie i
        0xe281_1001,         // 1: add  r1,r1,#1
        0xe021_2181,         //    eor  r2,r1,r1,lsl #3
        0xe082_3001,         //    add  r3,r2,r1
        0xe311_0003,         //    tst  r1,#3
        0x1284_4001,         //    addne r4,r4,#1
        0xeaff_fff9,         //    b    1b
    ]));
    put(
        &mut bytes,
        0x80,
        &arm(&[
            0xe1a0_800e, // mov r8,lr
            0xe1a0_9001, // mov r9,r1
            0xe3a0_a02a, // mov r10,#42
            0xe3a0_0000, // mov r0,#0
            0xee0e_0f32, // mcr p15,0,r0,c14,c2,1
            0xee0e_0f33, // mcr p15,0,r0,c14,c3,1
            0xe25e_f004, // subs pc,lr,#4
        ]),
    );
    let cpu = Machine::new(cfg, &bytes, true)
        .cpu
        .with_engine(engine)
        .with_counter(19_200_000, 52)
        .unwrap();
    if routed {
        // The comparator's output into the core's own IRQ pin, through a
        // wire: what a board with an interrupt controller in between does,
        // less the controller.
        let src = rsemu_core::wire::WireId(1);
        let pin = cpu.sink("irq", &[src]).expect("an irq pin");
        let wire = rsemu_core::wire::Wire::builder()
            .source(src)
            .sink_weak(Arc::downgrade(&pin.sink), pin.line)
            .build();
        // The pin is the core's own, which keeps it alive.
        let port = ["cntp", "cntv"][timer as usize];
        Device::connect(&cpu, port, WireSource::new(Arc::new(wire), src)).unwrap();
    }
    cpu
}

/// The comparator's interrupt is taken on one instruction boundary, and it
/// is the same one however the run is cut into budgets and whichever engine
/// runs it.
///
/// The levels are remembered between the cycles they change on rather than
/// worked out before every instruction, and a chain of translated blocks is
/// cut at the next such cycle, so the place this could go wrong is a budget
/// that ends near the expiry: every cut within 70 cycles of it is tried,
/// and every small uniform slice.
#[test]
fn an_expiry_is_taken_on_the_same_cycle_under_every_budget_and_engine() {
    const TOTAL: u64 = 2400;
    #[cfg(feature = "cpu-arm-aprofile-lift")]
    let engines = [Engine::Interp, Engine::Jit, Engine::JitHost];
    #[cfg(not(feature = "cpu-arm-aprofile-lift"))]
    let engines = [Engine::Interp];
    for (timer, tval, routed) in [
        (0, 17, false),
        (1, 17, false),
        (1, 18, true),
        (0, 23, true),
        (1, 1, false),
    ] {
        // The oracle: one instruction at a time, noting the cycle the
        // handler is entered on, then on to the first boundary past TOTAL.
        let reference = expiring(timer, tval, Engine::Interp, routed);
        let mut entered = None;
        while reference.cycles() < TOTAL {
            let before = reference.cycles();
            assert_ne!(reference.step(), 0);
            if entered.is_none() && reference.mode() == Mode::IRQ {
                entered = Some(before);
            }
        }
        let entered = entered.expect("the comparator never interrupted");
        assert_eq!(reference.reg(10), 42);
        assert!(reference.reg(9) > 0, "taken inside the loop");
        let want = (reference.regs(), reference.cycles());

        let mut slicings: Vec<Vec<u64>> = Vec::new();
        for cut in entered.saturating_sub(70).max(1)..entered + 70 {
            slicings.push(alloc::vec![cut, TOTAL - cut]);
            slicings.push(alloc::vec![cut, 1, 1, 1, TOTAL - cut - 3]);
        }
        for slice in [1, 2, 3, 5, 7, 13, 51, 52, 53, 104, 333] {
            let mut budgets = alloc::vec![slice; (TOTAL / slice) as usize];
            budgets.push(TOTAL % slice);
            slicings.push(budgets);
        }
        // One core an engine, rewound for every cut: the guest writes no
        // memory, so the saved state is the whole of where it starts, and a
        // translated engine keeps its blocks across the rewind as it would
        // across a restored snapshot.
        let cores = engines.map(|engine| expiring(timer, tval, engine, routed));
        let start = snapshot(&cores[0]);
        for budgets in &slicings {
            // What a budgeted run saves also holds the debt its last
            // instruction left, which a stepped one has none of: the engines
            // are held to the interpreter's on the same budgets.
            let mut saved = None;
            for (engine, cpu) in engines.iter().zip(&cores) {
                restore(cpu, &start);
                for &ticks in budgets {
                    assert_eq!(cpu.run_budget(ticks), ticks);
                }
                assert!(
                    (cpu.regs(), cpu.cycles()) == want,
                    "{engine:?}, timer {timer}, routed {routed}, budgets {:?}...: \
                     r8 {:#x} r9 {} at cycle {} against r8 {:#x} r9 {} at {}",
                    &budgets[..budgets.len().min(5)],
                    cpu.reg(8),
                    cpu.reg(9),
                    cpu.cycles(),
                    reference.reg(8),
                    reference.reg(9),
                    reference.cycles(),
                );
                let state = snapshot(cpu);
                assert!(
                    *saved.get_or_insert_with(|| state.clone()) == state,
                    "{engine:?}, timer {timer}, routed {routed}: saved state"
                );
                // The same cut through the other door.
                restore(cpu, &start);
                for &ticks in budgets {
                    cpu.run_to_exit_ticks(ticks);
                }
                assert!(
                    (cpu.regs(), cpu.cycles()) == want && snapshot(cpu) == state,
                    "{engine:?} run_to_exit_ticks, timer {timer}, routed {routed}"
                );
            }
        }
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        for cpu in &cores[1..] {
            let stats = cpu.jit_stats().expect("a translating engine");
            assert!(stats.retired > 0, "nothing ran translated: {stats:?}");
        }
    }
}

/// A system counter the embedder attaches ([`Arm::attach_counter`]): several
/// cores reading one count, the timers compared against it, and nothing of
/// it in the saved state.
#[cfg(target_has_atomic = "64")]
mod attached_counter {
    use super::*;
    use crate::counter::{ClockCounter, CounterSource, POLL};

    fn engines() -> Vec<Engine> {
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        let engines = alloc::vec![Engine::Interp, Engine::Jit, Engine::JitHost];
        #[cfg(not(feature = "cpu-arm-aprofile-lift"))]
        let engines = alloc::vec![Engine::Interp];
        engines
    }

    /// Reads both counts and the frequency, round and round.
    fn reader(engine: Engine, divisor: u32) -> Arm {
        let mut cfg = Config::CORTEX_A53_A32;
        cfg.cpu_id = 2;
        let bytes = image(&arm(&[
            0xec53_2f1e, // 1: mrrc p15,1,r2,r3,c14   CNTVCT
            0xec51_0f0e, //    mrrc p15,0,r0,r1,c14   CNTPCT
            0xee1e_5f10, //    mrc  p15,0,r5,c14,c0,0 CNTFRQ
            0xe284_4001, //    add  r4,r4,#1
            0xeaff_fffa, //    b    1b
        ]));
        Machine::new(cfg, &bytes, true)
            .cpu
            .with_engine(engine)
            .with_counter(19_200_000, divisor)
            .unwrap()
    }

    /// Two cores handed one source read one count, whatever each has run:
    /// the second never reads less than the first just did, on any engine.
    #[test]
    fn two_cores_sharing_a_source_read_one_monotonic_count() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for engine in engines() {
            // Past 32 bits, so both halves of the pair are looked at.
            let source = Arc::new(AtomicU64::new(0xffff_f000));
            let a = reader(Engine::Interp, 1);
            let b = reader(engine, 52);
            a.attach_counter(source.clone());
            b.attach_counter(source.clone());
            let mut last = 0u64;
            for round in 0..400 {
                for (cpu, long) in [(&a, 2000), (&b, 40)] {
                    let count = source.load(Ordering::Relaxed) + 1 + next() % 1000;
                    source.store(count, Ordering::Relaxed);
                    // At least one whole turn of the loop.
                    cpu.run_budget(40 + next() % long);
                    let virt = u64::from(cpu.reg(2)) | (u64::from(cpu.reg(3)) << 32);
                    let phys = u64::from(cpu.reg(0)) | (u64::from(cpu.reg(1)) << 32);
                    assert_eq!(virt, count, "{engine:?} round {round}: CNTVCT");
                    assert_eq!(phys, count, "{engine:?} round {round}: CNTPCT");
                    assert!(virt >= last, "{engine:?} round {round}: went backwards");
                    last = virt;
                    assert_eq!(a.counter(), Some(count));
                    assert_eq!(b.counter(), Some(count));
                    // A cell has no rate: the register is the board's.
                    assert_eq!(cpu.reg(5), 19_200_000);
                }
            }
            assert_ne!(a.cycles(), b.cycles());
            assert!(a.reg(4) > 0 && b.reg(4) > 0);
        }
    }

    /// A source that knows its rate is what `CNTFRQ` reads while it is
    /// attached, and the count follows the clock it was given.
    #[test]
    fn a_clock_counter_gives_the_count_and_the_frequency() {
        #[derive(Debug, Default)]
        struct Stepped(AtomicU64);
        impl rsemu_core::sched::HostClock for Stepped {
            fn monotonic_nanos(&self) -> u64 {
                self.0.load(Ordering::Relaxed)
            }
        }
        for engine in engines() {
            let clock = Arc::new(Stepped::default());
            let source = Arc::new(ClockCounter::new(clock.clone(), 24_000_000));
            let cpu = reader(engine, 52);
            cpu.attach_counter(source.clone());
            clock.0.store(2_000_000_000, Ordering::Relaxed);
            cpu.run_budget(100);
            assert_eq!(cpu.reg(2), 48_000_000, "{engine:?}");
            assert_eq!(cpu.reg(5), 24_000_000, "{engine:?}");
            assert_eq!(cpu.counter(), Some(source.ticks()));
            let back = cpu.detach_counter().expect("the source");
            assert_eq!(back.hz(), Some(24_000_000));
            assert!(cpu.detach_counter().is_none());
            cpu.run_budget(100);
            assert_eq!(cpu.reg(5), 19_200_000, "{engine:?}");
            assert_eq!(cpu.counter(), Some(cpu.cycles() / 52));
            assert!(u64::from(cpu.reg(2)) <= cpu.cycles() / 52, "{engine:?}");
        }
        // A part with no generic timer has no count to give.
        let plain = Machine::new(Config::CORTEX_A9, &image(&arm(&[0xeaff_fffe])), true).cpu;
        plain.attach_counter(Arc::new(AtomicU64::new(5)));
        assert_eq!(plain.counter(), None);
        plain.run_budget(10);
    }

    /// With a source attached a timer fires when the *source's* count
    /// reaches the comparator: not while it stands still, however long the
    /// core runs, and at once when it gets there. Every engine takes the
    /// interrupt where the interpreter does and saves what it saves, with
    /// the output taken by the core itself or routed through a wire.
    #[test]
    fn a_timer_fires_against_the_attached_count_under_every_engine() {
        for (timer, routed) in [(0, false), (1, false), (1, true), (0, true)] {
            let source = Arc::new(AtomicU64::new(1000));
            let cores: Vec<Arm> = engines()
                .into_iter()
                .map(|engine| {
                    let cpu = expiring(timer, 40, engine, routed);
                    cpu.attach_counter(source.clone());
                    cpu
                })
                .collect();
            // Derived from its own cycles, forty counts of fifty-two cycles
            // would have passed in the first of these.
            for count in [1000u64, 1000, 1010, 1039, 1039, 1040, 1040, 5000] {
                source.store(count, Ordering::Relaxed);
                // A run begins with a look at the source, so the first of
                // these is enough to take the interrupt, short as it is.
                for (nth, ticks) in [7, 3 * POLL + 5, 1, POLL - 1, 2 * POLL, 64]
                    .into_iter()
                    .enumerate()
                {
                    let mut want = None;
                    for (engine, cpu) in engines().into_iter().zip(&cores) {
                        assert_eq!(cpu.run_budget(ticks), ticks);
                        let got = (cpu.regs(), cpu.cycles(), snapshot(cpu));
                        let want = want.get_or_insert_with(|| got.clone());
                        assert!(
                            got == *want,
                            "{engine:?}, timer {timer}, routed {routed}, count {count}, \
                             budget {ticks}: r9 {} at cycle {} against r9 {} at {}",
                            cpu.reg(9),
                            got.1,
                            cores[0].reg(9),
                            want.1,
                        );
                    }
                    let fired = cores[0].mode() == Mode::IRQ || cores[0].reg(10) == 42;
                    assert_eq!(
                        fired,
                        count >= 1040,
                        "timer {timer}, routed {routed}, count {count}, run {nth}"
                    );
                }
            }
            #[cfg(feature = "cpu-arm-aprofile-lift")]
            for cpu in &cores[1..] {
                let stats = cpu.jit_stats().expect("a translating engine");
                assert!(stats.retired > 0, "nothing ran translated: {stats:?}");
            }
        }
    }

    /// The source is wiring. A core that never has one, one that had one
    /// and lost it before running, and one that keeps one its guest never
    /// asks save the same bytes; and the first two stay identical with a
    /// timer armed.
    #[test]
    fn a_source_is_not_in_the_saved_state_and_its_absence_changes_nothing() {
        let quiet = |engine| {
            let mut cfg = Config::CORTEX_A53_A32;
            cfg.cpu_id = 2;
            let bytes = image(&arm(&[
                0xe281_1001, // 1: add r1,r1,#1
                0xe082_3001, //    add r3,r2,r1
                0xeaff_fffc, //    b   1b
            ]));
            Machine::new(cfg, &bytes, true)
                .cpu
                .with_engine(engine)
                .with_counter(19_200_000, 52)
                .unwrap()
        };
        for engine in engines() {
            let source = Arc::new(AtomicU64::new(77));
            let (plain, lost, kept) = (quiet(engine), quiet(engine), quiet(engine));
            lost.attach_counter(source.clone());
            lost.detach_counter();
            kept.attach_counter(source.clone());
            assert_eq!(snapshot(&plain), snapshot(&kept));
            for ticks in [1, 5, 300, 4000, 2] {
                source.fetch_add(1000, Ordering::Relaxed);
                for cpu in [&plain, &lost, &kept] {
                    cpu.run_budget(ticks);
                }
                assert_eq!(snapshot(&plain), snapshot(&lost), "{engine:?}");
                assert_eq!(snapshot(&plain), snapshot(&kept), "{engine:?}");
            }

            let plain = expiring(1, 40, engine, false);
            let lost = expiring(1, 40, engine, false);
            lost.attach_counter(source.clone());
            lost.detach_counter();
            for ticks in [1, 5, 30, 4000, 2] {
                plain.run_budget(ticks);
                lost.run_budget(ticks);
                assert_eq!(snapshot(&plain), snapshot(&lost), "{engine:?}");
            }
            assert_eq!(plain.reg(10), 42, "the core's own count fired the timer");
        }
    }

    /// A source that counts the times it is asked.
    #[derive(Debug)]
    struct Looks(AtomicU64);

    impl CounterSource for Looks {
        fn ticks(&self) -> u64 {
            self.0.fetch_add(1, Ordering::Relaxed)
        }
    }

    /// A count that reaches the comparator in the middle of a run is
    /// noticed in that run: with a timer enabled the source is asked every
    /// [`POLL`] cycles, by the interpreter and by a chain of blocks alike,
    /// and not at all once the handler has disabled the timers.
    ///
    /// The looks are at the same cycles under every engine, so even this
    /// source, which moves because it is looked at, leaves them identical.
    #[test]
    fn a_run_looks_at_the_source_every_poll_while_a_timer_is_enabled() {
        let mut want = None;
        for engine in engines() {
            let source = Arc::new(Looks(AtomicU64::new(1000)));
            let cpu = expiring(1, 40, engine, false);
            cpu.attach_counter(source.clone());
            cpu.run_budget(30 * POLL);
            assert_ne!(cpu.reg(10), 42, "{engine:?}: forty looks have not passed");
            cpu.run_budget(30 * POLL);
            assert_eq!(cpu.reg(10), 42, "{engine:?}: the timer never fired");
            let asked = source.0.load(Ordering::Relaxed);
            assert!((1040..1050).contains(&asked), "{engine:?}: {asked} looks");
            cpu.run_budget(30 * POLL);
            assert_eq!(source.0.load(Ordering::Relaxed), asked, "{engine:?}");
            let got = (asked, cpu.reg(8), cpu.reg(9), snapshot(&cpu));
            assert!(
                *want.get_or_insert_with(|| got.clone()) == got,
                "{engine:?}"
            );
        }
    }
}
