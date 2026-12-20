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
        (0xf4a1_78bd, 0x10002),         // vld1.32 {d7[1]},[r1:32]!
        (0xf4e1_8fdd, 0x10008),         // vld4.32 all lanes [r1:128]!
        (0xf4e1_c9dd, 0x10004),         // vld2.32 {d28[1],d30[1]},[r1:64]!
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
        0xeeef_0b90, // VDUP odd Q destination
        0xf3fd_dbad, // VTBL four registers starting at D29
        0xf3f8_ec6f, // VDUP invalid scalar size
        0xf3ff_fc6f, // VDUP odd Q destination
        0xf2b1_3802, // VEXT eight-byte offset on D
        0xf2b9_4d44, // VEXT odd Q source
        0xeeee_0bb0, // VDUP invalid element width
        0xee6f_fbf0, // VMOV with R15
        0xee9f_0b90, // unsigned VMOV.32 is reserved
        0xee22_4bd0, // reserved scalar size
        0xf202_0b54, // VPADD with Q registers
        0xf302_0a44, // VPMAX with Q registers
        0xf231_0b12, // VPADD with 64-bit lanes
        0xf331_0a12, // VPMIN with 64-bit lanes
        0xf288_1a11, // VMOVL odd Q destination
        0xf3be_0301, // VSHLL.64
        0xf288_0a51, // VSHLL reserved bit 6
        0xf3b2_1201, // VMOVN odd Q source
        0xf288_1851, // VRSHRN odd Q source
        0xf3b6_0001, // VSWP size field must be zero
        0xf3ba_0101, // VUZP.32 on D
        0xf3ba_0181, // VZIP.32 on D
        0xf3be_0081, // VTRN.64
        0xf3b2_0141, // VUZP odd Q source
        0xf302_0954, // vmul.p8
        0xf202_0d44, // vadd.f32
        0xf3b0_0043, // VREV64.8 odd Q source
        0xf3b4_0101, // VREV16.16 elements fill their group
        0xf3b8_0081, // VREV32.32 elements fill their group
        0xf3bc_0001, // VREV64.64 elements fill their group
        0xf3b0_0181, // reserved VREV group
        0xf200_1840, // odd Q destination
        0xf201_0840, // odd Q source
        0xf280_0f71, // unallocated modified immediate
        0xf4a1_701d, // VLD1.8 cannot request alignment
        0xf4a1_742f, // VLD1.16 requests stride 2
        0xf4a1_781f, // reserved VLD1.32 alignment
        0xf4a1_0e1f, // VLD3 all lanes with alignment
        0xf4a1_0fcf, // VLD4 all lanes with size 11, A clear
        0xf4e1_fc2f, // VLD1 all lanes two registers from D31
        0xf481_0c0f, // no all-lane store
        0xf4e1_e9df, // VLD2.32 stride two starting at D30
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

#[test]
fn duplicate_and_scalar_moves_preserve_other_lanes_and_extend_by_signedness() {
    let cpu = user(&arm(&[
        0xeeee_0b90, // vdup.8 q15,r0
        0xee81_1bb0, // vdup.16 d17,r1
        0xee83_2b10, // vdup.32 d3,r2
        0xee6f_3bf0, // vmov.8 d31[7],r3
        0xee22_4bb0, // vmov.16 d18[2],r4
        0xeeff_5bf0, // vmov.u8 r5,d31[7]
        0xee7f_6bf0, // vmov.s8 r6,d31[7]
        0xeeb2_7bb0, // vmov.u16 r7,d18[2]
        0xee32_8bb0, // vmov.s16 r8,d18[2]
        0xee33_9b10, // vmov.32 r9,d3[1] through VFP
        0x0eee_3b90, // vdupeq.8 q15,r3 (skipped)
        0xeaff_fffe,
    ]))
    .cpu;
    for (n, value) in [0x1234_56ab, 0xabcd_5478, 0x1234_5678, 0x88, 0xffff_8037]
        .into_iter()
        .enumerate()
    {
        cpu.set_reg(n as u8, value);
    }
    cpu.run_budget(120);
    assert_eq!(cpu.mode(), Mode::USER);
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(30), 0xabab_abab_abab_abab);
    assert_eq!(v.d(31), 0x88ab_abab_abab_abab);
    assert_eq!(v.d(17), 0x5478_5478_5478_5478);
    assert_eq!(v.d(18), 0x0000_8037_0000_0000);
    assert_eq!(v.d(3), 0x1234_5678_1234_5678);
    assert_eq!(cpu.reg(5), 0x88);
    assert_eq!(cpu.reg(6), 0xffff_ff88);
    assert_eq!(cpu.reg(7), 0x8037);
    assert_eq!(cpu.reg(8), 0xffff_8037);
    assert_eq!(cpu.reg(9), 0x1234_5678);
}

#[test]
fn t32_core_transfers_and_disabled_unit() {
    let code = thumb(&[
        0xeeee, 0x1b90, // vdup.8 q15,r1
        0xee0f, 0x2bf0, // vmov.16 d31[1],r2
        0xee5f, 0x3bd0, // vmov.s8 r3,d31[2]
        0xee9f, 0x4bf0, // vmov.u16 r4,d31[1]
        0xe7fe,
    ]);
    let cpu = user(&code).cpu;
    cpu.set_reg(1, 0x22);
    cpu.set_reg(2, 0x10ff);
    cpu.run_budget(100);
    assert_eq!(cpu.mode(), Mode::USER);
    assert_eq!(cpu.vfp().unwrap().d(31), 0x2222_2222_10ff_2222);
    assert_eq!(cpu.reg(3), u32::MAX);
    assert_eq!(cpu.reg(4), 0x10ff);

    for cpacr in [0, 0x80f0_0000] {
        let off = user(&code).cpu;
        off.cp15v7().unwrap().set_cpacr(cpacr);
        off.run_budget(100);
        assert_eq!(off.mode(), Mode::UNDEFINED);
    }
}

#[test]
fn byte_table_lookups_handle_overlapping_indices_and_out_of_range_values() {
    let cpu = user(&arm(&[
        0xf3b1_0802, // vtbl.8 d0,{d1},d2
        0xf3b4_3943, // vtbx.8 d3,{d4,d5},d3
        0xf3fc_dbad, // vtbl.8 d29,{d28,d29,d30,d31},d29
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    let indices = u64::from_le_bytes([0, 7, 8, 15, 16, 23, 31, 255]);
    v.set_d(0, u64::MAX);
    v.set_d(1, 0x1716_1514_1312_1110);
    v.set_d(2, indices);
    v.set_d(3, indices);
    v.set_d(4, 0x2726_2524_2322_2120);
    v.set_d(5, 0x3736_3534_3332_3130);
    v.set_d(28, v.d(1));
    v.set_d(29, indices);
    v.set_d(30, v.d(4));
    v.set_d(31, v.d(5));
    cpu.set_vfp(v);
    for _ in 0..3 {
        cpu.step();
    }
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(0).to_le_bytes(), [0x10, 0x17, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        v.d(3).to_le_bytes(),
        [0x20, 0x27, 0x30, 0x37, 16, 23, 31, 255]
    );
    assert_eq!(
        v.d(29).to_le_bytes(),
        [0x10, 0x17, 0, 255, 0x20, 0x27, 0x37, 0]
    );
}

#[test]
fn vector_lane_duplication_and_extraction_read_the_entire_old_input() {
    let cpu = user(&arm(&[
        0xf3ff_ec6f, // vdup.8 q15,d31[7]
        0xf3b6_7c22, // vdup.16 d7,d18[1]
        0xf3bc_8c47, // vdup.32 q4,d7[1]
        0xf2b1_3702, // vext.8 d3,d1,d2,#7
        0xf2b8_4d44, // vext.8 q2,q4,q2,#13
        0xf2b2_2048, // vext.8 q1,q1,q4,#0
        0xf2b8_4844, // vext.8 q2,q4,q2,#8
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(31, 0x9100_0000_0000_0000);
    v.set_d(18, 0x1234_5678_2211_99aa);
    v.set_d(1, 0x0706_0504_0302_0100);
    v.set_d(2, 0x0f0e_0d0c_0b0a_0908);
    v.set_d(4, v.d(1));
    v.set_d(5, v.d(2));
    cpu.set_vfp(v);
    for _ in 0..6 {
        cpu.step();
    }
    let v = cpu.vfp().unwrap();
    for i in [30, 31] {
        assert_eq!(v.d(i), 0x9191_9191_9191_9191);
    }
    for i in [7, 8, 9] {
        assert_eq!(v.d(i), 0x2211_2211_2211_2211);
    }
    assert_eq!(v.d(3), 0x0e0d_0c0b_0a09_0807);
    assert_eq!(v.d(4), 0x0403_0201_0022_1122);
    assert_eq!(v.d(5), 0x0c0b_0a09_0807_0605);
    cpu.step();
    assert_eq!(cpu.vfp().unwrap().d(4), v.d(9));
    assert_eq!(cpu.vfp().unwrap().d(5), v.d(4));
}

#[test]
fn thumb2_tables_and_scalar_duplication() {
    let cpu = user(&thumb(&[
        0xffb1, 0x5a04, // vtbl.8 d5,{d1,d2,d3},d4
        0xffb2, 0x5844, // vtbx.8 d5,{d2},d4
        0xffbe, 0x2c45, // vdup.16 q1,d5[3]
        0xefb2, 0x0344, // vext.8 q0,q1,q2,#3
        0xe7fe,
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(1, 0x0101_0101_0101_0101);
    v.set_d(2, 0x0202_0202_0202_0202);
    v.set_d(3, 0x0303_0303_0303_0303);
    v.set_d(4, u64::from_le_bytes([0, 7, 8, 15, 16, 23, 0, 20]));
    cpu.set_vfp(v);
    cpu.run_budget(100);
    assert_eq!(cpu.mode(), Mode::USER);
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(5).to_le_bytes(), [2, 2, 2, 2, 3, 3, 2, 3]);
    assert_eq!(v.d(2), 0x0302_0302_0302_0302);
    assert_eq!(v.d(3), v.d(2));
    assert_eq!(v.d(0), 0x0203_0203_0203_0203);
    assert_eq!(v.d(1).to_le_bytes(), [3, 2, 3, 2, 3, 0, 7, 8]);
}

#[test]
fn reversals_preserve_element_order_within_each_lane() {
    let cases = [
        (0xf3b0_0001, 0xefcd_ab89_6745_2301), // vrev64.8 d0,d1
        (0xf3b4_0001, 0xcdef_89ab_4567_0123), // vrev64.16
        (0xf3b8_0001, 0x89ab_cdef_0123_4567), // vrev64.32
        (0xf3b0_0081, 0x6745_2301_efcd_ab89), // vrev32.8
        (0xf3b4_0081, 0x4567_0123_cdef_89ab), // vrev32.16
        (0xf3b0_0101, 0x2301_6745_ab89_efcd), // vrev16.8
    ];
    let cpu = user(&arm(&cases.map(|(op, _)| op))).cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(1, 0x0123_4567_89ab_cdef);
    cpu.set_vfp(v);
    for (op, expected) in cases {
        cpu.step();
        v.set_d(0, expected);
        assert_eq!(cpu.vfp().unwrap(), v, "{op:08x}");
        assert_eq!(cpu.mode(), Mode::USER);
    }
}

#[test]
fn thumb2_reversals_can_update_a_high_q_in_place() {
    let cpu = user(&thumb(&[
        0xfff0, 0xe06c, // vrev64.8 q15,q14
        0xfff0, 0xe16e, // vrev16.8 q15,q15
        0xe7fe,
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(28, 0x0123_4567_89ab_cdef);
    v.set_d(29, 0xabcd_efab_cdef_abcd);
    cpu.set_vfp(v);
    cpu.run_budget(100);
    v.set_d(30, 0xcdef_89ab_4567_0123);
    v.set_d(31, 0xabcd_cdef_efab_abcd);
    assert_eq!(cpu.mode(), Mode::USER);
    assert_eq!(cpu.vfp().unwrap(), v);
}

#[test]
fn pairwise_integer_ops_reduce_each_source_before_concatenation() {
    let cases = [
        (0xf201_0b12, 0x9181_7e00_03ff_fd80), // vpadd.i8 d0,d1,d2
        (0xf211_0b12, 0x9280_7fff_8082_7eff), // vpadd.i16
        (0xf221_0b12, 0x1100_0180_0001_ff80), // vpadd.i32
        (0xf301_0a02, 0x907f_feff_0280_ff80), // vpmax.u8
        (0xf301_0a12, 0x0102_8001_017f_fe00), // vpmin.u8
        (0xf201_0a02, 0x017f_fe01_027f_ff00), // vpmax.s8
        (0xf201_0a12, 0x9002_80ff_0180_fe80), // vpmin.s8
    ];
    let cpu = user(&arm(&cases.map(|(op, _)| op))).cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(1, 0x0102_7f80_feff_8000);
    v.set_d(2, 0x9001_027f_80fe_ff01);
    cpu.set_vfp(v);
    for (op, expected) in cases {
        cpu.step();
        v.set_d(0, expected);
        assert_eq!(cpu.vfp().unwrap(), v, "{op:08x}");
        assert_eq!(cpu.mode(), Mode::USER);
    }

    let cpu = user(&thumb(&[
        0xef5e, 0xfbbf, // vpadd.i16 d31,d30,d31
        0xe7fe,
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(30, 0x0102_7f80_feff_8000);
    v.set_d(31, 0x9001_027f_80fe_ff01);
    cpu.set_vfp(v);
    cpu.run_budget(100);
    v.set_d(31, 0x9280_7fff_8082_7eff);
    assert_eq!(cpu.mode(), Mode::USER);
    assert_eq!(cpu.vfp().unwrap(), v);
}

#[test]
fn widening_and_narrowing_read_both_halves_before_writeback() {
    // The destination overlaps a source in each case. Narrowing rounds
    // before truncation, so an all-ones input can produce zero.
    let wide = [
        (0xf288_0a11, 0xff80_007f_ffff_0001_fffe_0002_0024_0000u128), // vmovl.s8 q0,d1
        (0xf388_0a11, 0x0080_007f_00ff_0001_00fe_0002_0024_0000),     // vmovl.u8
        (0xf38f_0a11, 0x4000_3f80_7f80_0080_7f00_0100_1200_0000),     // vshll.u8 #7
        (0xf294_0a11, 0xfff8_07f0_ffff_f010_ffff_e020_0002_4000),     // vshll.s16 #4
        (0xf3b6_0301, 0x807f_0000_ff01_0000_fe02_0000_2400_0000),     // vshll.i16 #16
        (0xf2a0_0a11, 0xffff_ffff_807f_ff01_ffff_ffff_fe02_2400),     // vmovl.s32
        (0xf3ba_0301, 0x807f_ff01_0000_0000_fe02_2400_0000_0000),     // vshll.i32 #32
    ];
    let narrow = [
        (0xf3b2_1200, 0x7f01_0200_fe80_ffff), // vmovn.i16 d1,q0
        (0xf288_1810, 0x80ff_fe24_ffff_ff7f), // vshrn.i16 #8
        (0xf288_1850, 0x80ff_fe24_0000_0080), // vrshrn.i16 #8
        (0xf29c_1810, 0xfff0_2240_eff8_f7ff), // vshrn.i32 #4
        (0xf2a0_1850, 0x807f_ff02_fffe_ff81), // vrshrn.i64 #32
    ];
    let mut code = arm(&wide.map(|(op, _)| op));
    code.extend(arm(&narrow.map(|(op, _)| op)));
    let cpu = user(&code).cpu;
    let mut input = cpu.vfp().unwrap();
    input.set_d(0, 0xfffe_ff80_ffff_7fff);
    input.set_d(1, 0x807f_ff01_fe02_2400);
    for (op, result) in wide {
        cpu.set_vfp(input);
        cpu.step();
        let mut expected = input;
        expected.set_d(0, result as u64);
        expected.set_d(1, (result >> 64) as u64);
        assert_eq!(cpu.vfp().unwrap(), expected, "{op:08x}");
        assert_eq!(cpu.mode(), Mode::USER);
    }
    for (op, result) in narrow {
        cpu.set_vfp(input);
        cpu.step();
        let mut expected = input;
        expected.set_d(1, result);
        assert_eq!(cpu.vfp().unwrap(), expected, "{op:08x}");
        assert_eq!(cpu.mode(), Mode::USER);
    }
}

#[test]
fn thumb2_widen_then_narrow_high_registers() {
    let cpu = user(&thumb(&[
        0xffd0, 0xea3f, // vmovl.u16 q15,d31
        0xfff6, 0xf22e, // vmovn.i32 d31,q15
        0xe7fe,
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(31, 0x89ab_cdef_8765_4321);
    cpu.set_vfp(v);
    cpu.run_budget(100);
    v.set_d(30, 0x0000_8765_0000_4321);
    assert_eq!(cpu.mode(), Mode::USER);
    assert_eq!(cpu.vfp().unwrap(), v);
}

#[test]
fn single_lane_transfers_preserve_other_bytes_and_apply_setend() {
    let m = user(&arm(&[
        0xf101_0200, // setend be
        0xf4a1_70ad, // vld1.8 {d7[5]},[r1]!
        0xf4a1_7403, // vld1.16 {d7[0]},[r1],r3
        0xf4a1_788f, // vld1.32 {d7[1]},[r1]
        0xf482_788d, // vst1.32 {d7[1]},[r2]!
        0xf482_70a3, // vst1.8 {d7[5]},[r2],r3
        0xeaff_fffe,
    ]));
    let cpu = &m.cpu;
    cpu.set_reg(1, 0x8000);
    cpu.set_reg(2, 0x8010);
    cpu.set_reg(3, 2);
    m.space
        .write_bytes(0x8000, &[0, 1, 2, 3, 4, 5, 6], MemAttrs::DEBUG)
        .unwrap();
    let mut v = cpu.vfp().unwrap();
    v.set_d(7, u64::MAX);
    cpu.set_vfp(v);
    cpu.step();
    cpu.step();
    assert_eq!(cpu.vfp().unwrap().d(7), 0xffff_00ff_ffff_ffff);
    cpu.run_budget(80);
    assert_eq!(cpu.mode(), Mode::USER);
    assert_eq!(cpu.reg(1), 0x8003);
    assert_eq!(cpu.reg(2), 0x8016);
    assert_eq!(cpu.vfp().unwrap().d(7), 0x0304_0506_ffff_0102);
    assert_eq!(m.word(0x8010), 0x0605_0403);
    assert_eq!(m.word(0x8014), 5);
}

#[test]
fn all_lane_loads_advance_by_one_structure_and_respect_register_spacing() {
    let m = user(&arm(&[
        0xf4e1_1c6d, // vld1.16 {d17[],d18[]},[r1]!
        0xf4a1_0d6d, // vld2.16 {d0[],d2[]},[r1]!
        0xf4e1_0ead, // vld3.32 {d16[],d18[],d20[]},[r1]!
        0xf4e1_8f0d, // vld4.8 {d24[],d25[],d26[],d27[]},[r1]!
        0xeaff_fffe,
    ]));
    m.space
        .write_bytes(0x8000, &(0..22).collect::<Vec<_>>(), MemAttrs::DEBUG)
        .unwrap();
    let cpu = &m.cpu;
    cpu.set_reg(1, 0x8000);
    cpu.step();
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(17), 0x0100_0100_0100_0100);
    assert_eq!(v.d(17), v.d(18));
    assert_eq!(cpu.reg(1), 0x8002);
    cpu.run_budget(120);
    assert_eq!(cpu.mode(), Mode::USER);
    let v = cpu.vfp().unwrap();
    assert_eq!(cpu.reg(1), 0x8016);
    assert_eq!(v.d(0), 0x0302_0302_0302_0302);
    assert_eq!(v.d(1), 0);
    assert_eq!(v.d(2), 0x0504_0504_0504_0504);
    assert_eq!(v.d(16), 0x0908_0706_0908_0706);
    assert_eq!(v.d(17), 0x0100_0100_0100_0100);
    assert_eq!(v.d(18), 0x0d0c_0b0a_0d0c_0b0a);
    assert_eq!(v.d(20), 0x1110_0f0e_1110_0f0e);
    for reg in 24..28 {
        assert_eq!(v.d(reg).to_le_bytes(), [reg - 6; 8]);
    }
}

#[test]
fn lane_structure_transfers_support_high_registers_and_strides() {
    for (code, expected) in [
        (
            thumb(&[
                0xf9e1, 0xc9dd, // vld2.32 {d28[1],d30[1]},[r1:64]!
                0xf9c2, 0xc9dd, // vst2.32 {d28[1],d30[1]},[r2:64]!
                0xf9e1, 0xd2ed, // vld3.8 {d29[7],d30[7],d31[7]},[r1]!
                0xf9c2, 0xd2ed, // vst3.8 {d29[7],d30[7],d31[7]},[r2]!
                0xe7fe,
            ]),
            11u32,
        ),
        (
            arm(&[
                0xf4a1_17ad, // vld4.16 {d1[2],d3[2],d5[2],d7[2]},[r1]!
                0xf482_17ad, // vst4.16 {d1[2],d3[2],d5[2],d7[2]},[r2]!
                0xeaff_fffe,
            ]),
            8,
        ),
    ] {
        let m = user(&code);
        let bytes = (1..=expected as u8).collect::<Vec<_>>();
        m.space
            .write_bytes(0x8000, &bytes, MemAttrs::DEBUG)
            .unwrap();
        m.cpu.set_reg(1, 0x8000);
        m.cpu.set_reg(2, 0x8010);
        m.cpu.run_budget(120);
        assert_eq!(m.cpu.mode(), Mode::USER);
        assert_eq!(m.cpu.reg(1), 0x8000 + expected);
        assert_eq!(m.cpu.reg(2), 0x8010 + expected);
        let v = m.cpu.vfp().unwrap();
        if expected == 11 {
            assert_eq!(v.d(28), 0x0403_0201_0000_0000);
            assert_eq!(v.d(30), 0x0a07_0605_0000_0000);
            assert_eq!(v.d(31), 11 << 56);
        } else {
            assert_eq!(v.d(3), 0x0403_0000_0000);
            assert_eq!(v.d(4), 0);
            assert_eq!(v.d(7), 0x0807_0000_0000);
        }
        let mut result = alloc::vec![0;bytes.len()];
        m.space
            .read_bytes(0x8010, &mut result, MemAttrs::DEBUG)
            .unwrap();
        assert_eq!(result, bytes);
    }
}

#[test]
fn structure_fault_reports_first_unmapped_element_without_writeback() {
    let cpu = user(&arm(&[0xf4a1_17ad])).cpu; // vld4.16 {d1[2],d3[2],d5[2],d7[2]},[r1]!
    let base = RAM_SIZE as u32 - 4;
    cpu.set_reg(1, base);
    cpu.step();
    assert_eq!(cpu.mode(), Mode::ABORT);
    assert_eq!(cpu.reg(1), base);
    assert_eq!(cpu.cp15v7().unwrap().data_fault().1, RAM_SIZE as u32);
}

#[test]
fn permutations_write_both_d_registers_in_lane_order() {
    let cases = [
        (
            0xf3b2_0001,
            [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
        ), // vswp d0,d1
        (
            0xf3b2_0081,
            [0, 8, 2, 10, 4, 12, 6, 14, 1, 9, 3, 11, 5, 13, 7, 15],
        ), // vtrn.8
        (
            0xf3b6_0081,
            [0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15],
        ), // vtrn.16
        (
            0xf3ba_0081,
            [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15],
        ), // vtrn.32
        (
            0xf3b2_0101,
            [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15],
        ), // vuzp.8
        (
            0xf3b2_0181,
            [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15],
        ), // vzip.8
        (
            0xf3b6_0101,
            [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15],
        ), // vuzp.16
        (
            0xf3b6_0181,
            [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15],
        ), // vzip.16
    ];
    let cpu = user(&arm(&cases.map(|(word, _)| word))).cpu;
    let mut before = cpu.vfp().unwrap();
    before.set_d(0, 0x0706_0504_0302_0100);
    before.set_d(1, 0x0f0e_0d0c_0b0a_0908);
    for (word, bytes) in cases {
        cpu.set_vfp(before);
        cpu.step();
        let mut expected = before;
        expected.set_d(0, u64::from_le_bytes(bytes[..8].try_into().unwrap()));
        expected.set_d(1, u64::from_le_bytes(bytes[8..].try_into().unwrap()));
        assert_eq!(cpu.mode(), Mode::USER);
        assert_eq!(cpu.vfp().unwrap(), expected, "{word:08x}");
    }
}

#[test]
fn thumb2_permutations_cross_d_register_boundaries_in_q_registers() {
    let cpu = user(&thumb(&[
        0xfffa, 0xc1ee, // vzip.32 q14,q15
        0xfffa, 0xc16e, // vuzp.32 q14,q15
        0xfff6, 0xc0ee, // vtrn.16 q14,q15
        0xfff2, 0xc06e, // vswp q14,q15
        0xe7fe,
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(28, 0x0003_0002_0001_0000);
    v.set_d(29, 0x0007_0006_0005_0004);
    v.set_d(30, 0x000b_000a_0009_0008);
    v.set_d(31, 0x000f_000e_000d_000c);
    cpu.set_vfp(v);
    cpu.step();
    cpu.step();
    cpu.step();
    let zipped = cpu.vfp().unwrap();
    assert_eq!(zipped.d(28), 0x0009_0008_0001_0000);
    assert_eq!(zipped.d(29), 0x000b_000a_0003_0002);
    assert_eq!(zipped.d(30), 0x000d_000c_0005_0004);
    assert_eq!(zipped.d(31), 0x000f_000e_0007_0006);
    cpu.step();
    assert_eq!(cpu.vfp().unwrap(), v);
    cpu.run_budget(60);
    v.set_d(28, 0x000b_0003_0009_0001);
    v.set_d(29, 0x000f_0007_000d_0005);
    v.set_d(30, 0x000a_0002_0008_0000);
    v.set_d(31, 0x000e_0006_000c_0004);
    assert_eq!(cpu.vfp().unwrap(), v);
    assert_eq!(cpu.mode(), Mode::USER);
}
