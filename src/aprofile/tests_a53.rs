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
fn cp14_identifies_the_a53_without_advertising_debug_event_support() {
    let probe = cpu(&[
        0xee10_0e10, // DBGDIDR
        0xee17_1ef2, // DBGDEVID
        0xee17_2ef1, // DBGDEVID1
        0xee17_3ef0, // DBGDEVID2
        0xee10_4f51, // ID_DFR0
        0xee12_5e50, // DBGDSAR
        0xee10_6e16, // DBGWFAR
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
        assert_eq!(probe.reg(reg), 0);
    }
}

#[test]
fn cp14_discovery_respects_user_access_and_read_only_ids() {
    let user = cpu(&[
        0xee10_0e10, // DBGDIDR is accessible from EL0
        0xee17_1ef2, // DBGDEVID requires privilege
    ]);
    user.step(); // reset
    user.step(); // reset vector
    assert_eq!(user.pc(), START);
    user.enter_user_mode();
    user.step();
    assert_eq!(user.mode(), Mode::USER);
    assert_eq!(user.reg(0), 0x3516_c000);
    user.step();
    assert_eq!(user.mode(), Mode::UNDEFINED);

    let write = cpu(&[0xee00_6e10]); // MCR p14,0,r6,c0,c0,0
    write.run_budget(32);
    assert_eq!(write.mode(), Mode::UNDEFINED);
    let a9 = Machine::new(Config::CORTEX_A9, &image(&arm(&[0xee10_0e10])), true);
    a9.cpu.run_budget(32);
    assert_eq!(a9.cpu.mode(), Mode::UNDEFINED);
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
