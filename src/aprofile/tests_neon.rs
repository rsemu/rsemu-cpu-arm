//! Synthetic vector programs assembled with llvm-mc -triple=armv8a-none-eabi
//! -mcpu=cortex-a53 -show-encoding. Lane results use scalar arithmetic on
//! the test constants, independently of the emulator's lane operations.

use super::*;

fn user(program: &[u8]) -> Machine {
    let m = Machine::new(Config::CORTEX_A53_A32_SIMD, &image(program), true);
    m.cpu.enter_user_mode();
    m.cpu.set_pc(START);
    m
}

#[test]
fn three_registers_use_integer_lanes_and_the_old_destination() {
    let cases = [
        (0xf201_0112, 0x0080_0100_0201_0102), // vand d0,d1,d2
        (0xf211_0112, 0x8000_0000_0000_fe7d), // vbic
        (0xf221_0112, 0xff80_0100_02ff_ff7f), // vorr
        (0xf231_0112, 0x80ff_ffff_ff01_ffff), // vorn
        (0xf301_0112, 0xff00_0000_00fe_fe7d), // veor
        (0xf311_0112, 0x8080_0100_02ff_ff02), // vbsl
        (0xf321_0112, 0x8080_ff00_ff01_ff02), // vbit
        (0xf331_0112, 0xff00_0100_0200_ff7d), // vbif
        (0xf201_0802, 0xff00_0200_0400_0081), // vadd.i8
        (0xf311_0802, 0x0100_0000_ff02_fe7d), // vsub.i16
        (0xf221_0912, 0x0001_0000_8384_7dfe), // vmul.i32
        (0xf201_0902, 0x7f00_0000_03ff_fefe), // vmla.i8
        (0xf311_0902, 0x3f00_ff00_fe01_8102), // vmls.i16
        (0xf301_0812, 0x00ff_ffff_ff00_0000), // vceq.i8
        (0xf201_0812, 0x00ff_ff00_ffff_ffff), // vtst.8
        (0xf201_0312, 0x00ff_ffff_ffff_00ff), // vcge.s8
        (0xf201_0302, 0x0000_0000_00ff_00ff), // vcgt.s8
        (0xf301_0312, 0xffff_ffff_ff00_ffff), // vcge.u8
        (0xf301_0302, 0xff00_0000_0000_ffff), // vcgt.u8
        (0xf201_0602, 0x7f80_0100_0201_017f), // vmax.s8
        (0xf201_0612, 0x8080_0100_02ff_ff02), // vmin.s8
        (0xf301_0602, 0x8080_0100_02ff_ff7f), // vmax.u8
        (0xf301_0612, 0x7f80_0100_0201_0102), // vmin.u8
    ];
    let m = user(&arm(&cases.map(|(word, _)| word)));
    let cpu = m.cpu;
    let mut before = cpu.vfp().unwrap();
    before.set_d(0, 0xff00_ff00_ff00_ff00);
    before.set_d(1, 0x8080_0100_0201_ff7f);
    before.set_d(2, 0x7f80_0100_02ff_0102);
    for (word, expected) in cases {
        cpu.set_vfp(before);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::USER, "{word:08x}");
        let mut after = before;
        after.set_d(0, expected);
        assert_eq!(cpu.vfp().unwrap(), after, "{word:08x}");
    }
}

#[test]
fn modified_immediates_and_high_q_aliases_survive_restore() {
    let cpu = user(&arm(&[
        0xf3c2_2e55, // vmov.i8 q9,#0xa5
        0xf3c2_e25a, // vmov.i32 q15,#0xaa00
        0xf382_1e3a, // vmov.i64 d1,#0xff00ff00ff00ff00
        0xf287_2c1f, // vmov.i32 d2,#0x7fff
        0xf287_4f10, // vmov.f32 d4,#1
        0xf285_6a35, // vmvn.i16 d6,#0x5500
        0xf285_6b15, // vorr.i16 d6,#0x5500
        0xf387_693f, // vbic.i16 d6,#0xff
        0xf24e_e8e2, // vadd.i8 q15,q15,q9
        0xf372_e8ee, // vsub.i64 q15,q9,q15
    ]))
    .cpu;
    for _ in 0..6 {
        cpu.step();
    }
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(1), 0xff00_ff00_ff00_ff00);
    assert_eq!(v.d(2), 0x0000_7fff_0000_7fff);
    assert_eq!(v.s(8), 0x3f80_0000);
    assert_eq!(v.d(6), 0xaaff_aaff_aaff_aaff);
    let checkpoint = a53::snapshot(&cpu);
    cpu.step();
    assert_eq!(cpu.vfp().unwrap().d(6), u64::MAX);
    cpu.step();
    assert_eq!(cpu.vfp().unwrap().d(6), 0xff00_ff00_ff00_ff00);
    cpu.step();
    for i in [30, 31] {
        assert_eq!(cpu.vfp().unwrap().d(i), 0xa5a5_4fa5_a5a5_4fa5);
    }
    cpu.step();
    for i in [30, 31] {
        assert_eq!(cpu.vfp().unwrap().d(i), 0x0000_5600_0000_5600);
    }
    let end = a53::snapshot(&cpu);
    a53::restore(&cpu, &checkpoint);
    for _ in 0..4 {
        cpu.step();
    }
    assert_eq!(a53::snapshot(&cpu), end);
}

#[test]
fn thumb2_condition_and_u_bit_and_arm_memory_transfers() {
    let a32 = arm(&[
        0xf421_0a0d, // vld1.8 {d0,d1},[r1]!
        0xf200_0840, // vadd.i8 q0,q0,q0
        0xf402_0a0d, // vst1.8 {d0,d1},[r2]!
        0xeaff_fffe,
    ]);
    let t32 = thumb(&[
        0xffc2, 0x2e55, // vmov.i8 q9,#0xa5
        0xffc2, 0xe25a, // vmov.i32 q15,#0xaa00
        0xf921, 0x0a0d, // vld1.8 {d0,d1},[r1]!
        0xef00, 0x0840, // vadd.i8 q0,q0,q0
        0xf902, 0x0a0d, // vst1.8 {d0,d1},[r2]!
        0xff42, 0x21fe, // veor q9,q9,q15
        0xbf08, // it eq
        0xefc0, 0xee50, // vmoveq.i8 q15,#0 (skipped)
        0xe7fe,
    ]);
    for program in [a32, t32] {
        let m = user(&program);
        let bytes: [u8; 16] = core::array::from_fn(|i| ((i + 1) * 31) as u8);
        m.space
            .write_bytes(0x10001, &bytes, MemAttrs::DEBUG)
            .unwrap();
        m.cpu.set_reg(1, 0x10001);
        m.cpu.set_reg(2, 0x20003);
        m.cpu.run_budget(100);
        assert_eq!(m.cpu.mode(), Mode::USER);
        assert_eq!(m.cpu.reg(1), 0x10011);
        assert_eq!(m.cpu.reg(2), 0x20013);
        if m.cpu.cpsr() & psr::T != 0 {
            let v = m.cpu.vfp().unwrap();
            assert_eq!(v.d(19), 0xa5a5_0fa5_a5a5_0fa5);
            assert_eq!(v.d(31), 0x0000_aa00_0000_aa00);
        }
        let mut result = [0; 16];
        m.space
            .read_bytes(0x20003, &mut result, MemAttrs::DEBUG)
            .unwrap();
        assert_eq!(result, bytes.map(|b| b.wrapping_mul(2)));
    }
}

#[test]
fn setend_reverses_each_element_and_register_index_preserves_data() {
    let m = user(&arm(&[
        0xf101_0200, // setend be
        0xf421_374f, // vld1.16 {d3},[r1]
        0xf421_578f, // vld1.32 {d5},[r1]
        0xf421_77cf, // vld1.64 {d7},[r1]
        0xf461_8a0d, // vld1.8 {d24,d25},[r1]!
        0xf442_8a03, // vst1.8 {d24,d25},[r2],r3
        0xeaff_fffe,
    ]));
    m.space
        .write_bytes(
            0x8001,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            MemAttrs::DEBUG,
        )
        .unwrap();
    m.cpu.set_reg(1, 0x8001);
    m.cpu.set_reg(2, 0x8014);
    m.cpu.set_reg(3, 0x38);
    m.cpu.run_budget(120);
    let v = m.cpu.vfp().unwrap();
    assert_eq!(v.d(3), 0x0607_0405_0203_0001);
    assert_eq!(v.d(5), 0x0405_0607_0001_0203);
    assert_eq!(v.d(7), 0x0001_0203_0405_0607);
    assert_eq!(v.d(25), 0x0f0e_0d0c_0b0a_0908);
    assert_eq!(m.cpu.reg(1), 0x8011);
    assert_eq!(m.cpu.reg(2), 0x804c);
    assert_eq!(m.word(0x8014), 0x0302_0100);
    assert_eq!(m.word(0x8020), 0x0f0e_0d0c);
}

#[test]
fn alignment_and_bus_faults_preserve_the_base() {
    for (instruction, base) in [
        (0xf421_823d, 0x10010),         // vld1.8 {d8..d11},[r1:256]!
        (0xf401_c61d, 0x10003),         // vst1.8 {d12..d14},[r1:64]!
        (0xf421_870d, RAM_SIZE as u32), // vld1.8 {d8},[r1]!
        (0xf441_f71d, RAM_SIZE as u32), // vst1.8 {d31},[r1:64]!
    ] {
        let cpu = user(&arm(&[instruction])).cpu;
        cpu.set_reg(1, base);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::ABORT);
        assert_eq!(cpu.reg(1), base);
        assert_eq!(cpu.cp15v7().unwrap().data_fault().1, base);
    }
}

#[test]
fn unsupported_or_invalid_operations_remain_undefined() {
    let words = [
        0xf302_0954, // vmul.p8
        0xf202_0d44, // vadd.f32
        0xf3b0_0042, // vrev64.8
        0xf200_1840, // odd Q destination
        0xf201_0840, // odd Q source
        0xf280_0f71, // unallocated modified immediate
        0xf421_872d, // invalid VLD1 alignment for one register
        0xf46f_8a0d, // PC base
        0xf461_fa0d, // D31 plus two
    ];
    let cpu = user(&arm(&words)).cpu;
    for (i, word) in words.into_iter().enumerate() {
        cpu.enter_user_mode();
        cpu.set_pc(START + 4 * i as u32);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::UNDEFINED, "{word:08x}");
    }
}

#[test]
fn access_controls_and_preset_isolation() {
    let word = arm(&[0xf280_0e51]); // vmov.i8 q0,#1
    let cpu = user(&word).cpu;
    for cpacr in [0, 0x0050_0000, 0x8030_0000, 0x80f0_0000, 0x40f0_0000] {
        cpu.enter_user_mode();
        cpu.set_pc(START);
        cpu.cp15v7().unwrap().set_cpacr(cpacr);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::UNDEFINED);
        assert_eq!(cpu.vfp().unwrap().d(0), 0);
    }
    cpu.enter_user_mode();
    cpu.set_pc(START);
    let mut v = cpu.vfp().unwrap();
    v.fpexc = 0;
    cpu.set_vfp(v);
    cpu.step();
    assert_eq!(cpu.mode(), Mode::UNDEFINED);

    for part in [
        Config::CORTEX_A53_A32,
        Config::CORTEX_A9,
        Config::ARM1176JZFS,
    ] {
        let m = Machine::new(part, &image(&word), true);
        m.cpu.enter_user_mode();
        m.cpu.set_pc(START);
        m.cpu.step();
        assert_eq!(m.cpu.mode(), Mode::UNDEFINED);
    }

    let id = Machine::new(
        Config::CORTEX_A53_A32_SIMD,
        &image(&arm(&[
            0xeef6_0a10, // vmrs r0,mvfr1
            0xeaff_fffe,
        ])),
        true,
    )
    .cpu;
    id.step();
    id.cp15v7().unwrap().set_cpacr(0x0050_0000);
    id.run_budget(100);
    assert_eq!(id.reg(0), vfp::MVFR1_VFP_ONLY);
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
#[test]
fn translated_alu_falls_back_on_vector_operations() {
    let program = arm(&[
        0xf280_0e51, // vmov.i8 q0,#1
        0xe281_1001, // add r1,r1,#1
        0xe282_2002, // add r2,r2,#2
        0xf200_0840, // vadd.i8 q0,q0,q0
        0xeaff_fffb, // b add
    ]);
    let run = |engine| {
        let cpu = user(&program).cpu.with_engine(engine);
        cpu.run_budget(5_000);
        if engine != Engine::Interp {
            assert!(cpu.jit_stats().unwrap().retired > 0);
        }
        a53::snapshot(&cpu)
    };
    let expected = run(Engine::Interp);
    for engine in [Engine::Jit, Engine::JitHost] {
        assert_eq!(run(engine), expected);
    }
}
