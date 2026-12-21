//! Synthetic programs for the saturating, shifting, widening and
//! floating-point Advanced SIMD operations and the Armv8 scalar additions,
//! assembled with llvm-mc -triple=armv8a-none-eabi -mcpu=cortex-a53
//! -show-encoding. The integer expectations come from plain lane arithmetic
//! over the test constants, following the operation descriptions in DDI
//! 0406C A8.8, independently of the emulator's lane helpers; the
//! floating-point ones use operands whose results are exact.

use super::*;

const QC: u32 = 1 << 27;

fn user(program: &[u8]) -> Machine {
    let m = Machine::new(Config::CORTEX_A53_A32_SIMD, &image(program), true);
    m.cpu.enter_user_mode();
    m.cpu.set_pc(START);
    m
}

/// Run each word from the same register file and compare all of it: an
/// operation must change its destination, `FPSCR.QC`, and nothing else.
fn each(cases: &[(u32, [u64; 2], bool)], before: vfp::VfpRegs) {
    let words: Vec<u32> = cases.iter().map(|case| case.0).collect();
    let cpu = user(&arm(&words)).cpu;
    for &(word, [low, high], saturated) in cases {
        cpu.set_vfp(before);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::USER, "{word:08x}");
        let mut after = before;
        after.set_d(0, low);
        after.set_d(1, high);
        if saturated {
            after.fpscr |= QC;
        }
        assert_eq!(cpu.vfp().unwrap(), after, "{word:08x}");
    }
}

fn narrow_cases(cases: &[(u32, u64, bool)], high: u64) -> Vec<(u32, [u64; 2], bool)> {
    cases
        .iter()
        .map(|&(w, low, q)| (w, [low, high], q))
        .collect()
}

fn regs(cpu: &Arm, d: &[u64]) -> vfp::VfpRegs {
    let mut v = cpu.vfp().unwrap();
    for (i, &value) in d.iter().enumerate() {
        v.set_d(i as u8, value);
    }
    v
}

fn blank(d: &[u64]) -> vfp::VfpRegs {
    regs(&user(&arm(&[0xeaff_fffe])).cpu, d)
}

#[test]
fn saturating_halving_and_shifting_lanes_report_saturation_in_qc() {
    let cases = [
        (0xf201_0012, 0xff80_0200_0400_007f, true), // vqadd.s8 d0,d1,d2
        (0xf311_0012, 0xffff_0200_0500_ffff, true), // vqadd.u16 d0,d1,d2
        (0xf221_0212, 0x8000_0000_ff02_fe7d, true), // vqsub.s32 d0,d1,d2
        (0xf331_0212, 0x00ff_ffff_ff02_fe7d, false), // vqsub.u64 d0,d1,d2
        (0xf201_0002, 0xff80_0100_0200_0040, false), // vhadd.s8 d0,d1,d2
        (0xf301_0102, 0x8080_0100_0280_8041, false), // vrhadd.u8 d0,d1,d2
        (0xf311_0202, 0x0080_0000_ff81_7f3e, false), // vhsub.u16 d0,d1,d2
        (0xf301_0702, 0x0100_0000_00fe_fe7d, false), // vabd.u8 d0,d1,d2
        (0xf211_0712, 0xfe00_ff00_fffe_0083, false), // vaba.s16 d0,d1,d2
        (0xf211_0b02, 0x80ff_0002_000c_fffe, false), // vqdmulh.s16 d0,d1,d2
        (0xf321_0b02, 0x80ff_8000_000c_07fd, false), // vqrdmulh.s32 d0,d1,d2
        (0xf301_0912, 0x8000_0100_04ff_fffe, false), // vmul.p8 d0,d1,d2
        (0xf202_0401, 0x00ff_0200_0800_fefc, false), // vshl.s8 d0,d1,d2
        (0xf312_0411, 0x0000_0100_0100_ffff, true), // vqshl.u16 d0,d1,d2
        (0xf222_0501, 0x8080_0100_0807_fdfc, false), // vrshl.s32 d0,d1,d2
        (0xf232_0511, 0x8000_0000_0000_0000, true), // vqrshl.s64 d0,d1,d2
    ];
    let before = blank(&[
        0xff00_ff00_ff00_ff00,
        0x8080_0100_0201_ff7f,
        0x7f80_0100_02ff_0102,
    ]);
    each(&narrow_cases(&cases, before.d(1)), before);
}

#[test]
fn immediate_shifts_insert_accumulate_and_saturate() {
    let cases = [
        (0xf28d_0011, 0xf0f0_0000_0000_ff0f, false), // vshr.s8 d0,d1,#3
        (0xf380_0091, 0x0000_0000_0000_0000, false), // vshr.u64 d0,d1,#64
        (0xf39c_0111, 0x0708_ff10_ff20_0ef7, false), // vsra.u16 d0,d1,#4
        (0xf2bf_0211, 0xc040_0080_0100_ffc0, false), // vrshr.s32 d0,d1,#1
        (0xf388_0311, 0x0001_ff00_ff00_0000, false), // vrsra.u8 d0,d1,#8
        (0xf38d_0411, 0xf010_e000_e000_ff0f, false), // vsri.8 d0,d1,#3
        (0xf395_0511, 0x1000_2000_4020_efe0, false), // vsli.16 d0,d1,#5
        (0xf2a6_0511, 0x2000_4000_807f_dfc0, false), // vshl.i32 d0,d1,#6
        (0xf38a_0611, 0x0000_0400_0804_00ff, true),  // vqshlu.s8 d0,d1,#2
        (0xf3a8_0711, 0xffff_ffff_ffff_ffff, true),  // vqshl.u32 d0,d1,#8
        (0xf281_0791, 0x8000_0000_0000_0000, true),  // vqshl.s64 d0,d1,#1
    ];
    let before = blank(&[0xff00_ff00_ff00_ff00, 0x8080_0100_0201_ff7f]);
    each(&narrow_cases(&cases, before.d(1)), before);
}

#[test]
fn two_register_integer_operations_count_negate_and_compare_with_zero() {
    let cases = [
        (0xf3b0_0281, 0x0100_0001_0003_017e, false), // vpaddl.u8 d0,d1
        (0xf3b4_0601, 0xff00_8080_ff01_0080, false), // vpadal.s16 d0,d1
        (0xf3b0_0401, 0x0000_0607_0506_0700, false), // vcls.s8 d0,d1
        (0xf3b8_0481, 0x0000_0000_0000_0006, false), // vclz.i32 d0,d1
        (0xf3b0_0501, 0x0101_0100_0101_0807, false), // vcnt.8 d0,d1
        (0xf3b0_0581, 0x7f7f_feff_fdfe_0080, false), // vmvn d0,d1
        (0xf3b0_0701, 0x7f7f_0100_0201_017f, true),  // vqabs.s8 d0,d1
        (0xf3b4_0781, 0x7f80_ff00_fdff_0081, false), // vqneg.s16 d0,d1
        (0xf3b9_0301, 0x7f7f_ff00_0201_ff7f, false), // vabs.s32 d0,d1
        (0xf3b1_0381, 0x8080_ff00_feff_0181, false), // vneg.s8 d0,d1
        (0xf3b1_0001, 0x0000_ff00_ffff_00ff, false), // vcgt.s8 d0,d1,#0
        (0xf3b5_0081, 0x0000_ffff_ffff_0000, false), // vcge.s16 d0,d1,#0
        (0xf3b9_0101, 0x0000_0000_0000_0000, false), // vceq.i32 d0,d1,#0
        (0xf3b1_0181, 0xffff_00ff_0000_ff00, false), // vcle.s8 d0,d1,#0
        (0xf3b5_0201, 0xffff_0000_0000_ffff, false), // vclt.s16 d0,d1,#0
    ];
    let before = blank(&[0xff00_ff00_ff00_ff00, 0x8080_0100_0201_ff7f]);
    each(&narrow_cases(&cases, before.d(1)), before);
}

#[test]
fn narrowing_saturates_each_wide_lane_into_the_low_register() {
    let cases = [
        (0xf3b2_0282, 0xff80_007f_807f_7f7f, true), // vqmovn.s16 d0,q1
        (0xf3b2_02c2, 0xffff_00ff_ffff_ffff, true), // vqmovn.u16 d0,q1
        (0xf3b6_0242, 0x0000_1234_0000_ffff, true), // vqmovun.s32 d0,q1
        (0xf3bc_0912, 0xffff_ffff_ffff_ffff, true), // vqshrn.u64 d0,q1,#4
        (0xf38d_0852, 0x0000_00ff_00ff_3020, true), // vqrshrun.s16 d0,q1,#3
        (0xf298_0852, 0x0000_0012_0080_8001, false), // vrshrn.i32 d0,q1,#8
        (0xf288_0812, 0xffff_0012_807f_0100, false), // vshrn.i16 d0,q1,#8
    ];
    let before = blank(&[
        0x1111_1111_1111_1111,
        0x2222_2222_2222_2222,
        0x8000_7fff_0180_00ff,
        0xffff_ff80_0000_1234,
    ]);
    each(&narrow_cases(&cases, before.d(1)), before);
}

#[test]
fn long_wide_high_half_and_scalar_forms_read_every_operand_first() {
    let cases = [
        (
            0xf282_0003,
            [0x0004_0000_0000_0081, 0xffff_ff00_0002_0000],
            false,
        ), // vaddl.s8 q0,d2,d3
        (
            0xf392_0203,
            [0xffff_ff02_0000_fe7d, 0x0000_0100_0000_0000],
            false,
        ), // vsubl.u16 q0,d2,d3
        (
            0xf382_0503,
            [0x0001_0100_0101_0081, 0x8000_8000_ffff_0000],
            false,
        ), // vabal.u8 q0,d2,d3
        (
            0xf292_0703,
            [0x0000_00fe_0000_0183, 0x0000_ff00_0000_0000],
            false,
        ), // vabdl.s16 q0,d2,d3
        (
            0xf292_0803,
            [0x0007_0101_0002_7e02, 0x407f_4000_0000_0000],
            false,
        ), // vmlal.s16 q0,d2,d3
        (
            0xf3a2_0a03,
            [0xfffa_fc03_7c7e_8206, 0x3fff_bf00_fffe_0000],
            false,
        ), // vmlsl.u32 q0,d2,d3
        (
            0xf382_0c03,
            [0x0004_00ff_00ff_00fe, 0x3f80_4000_0001_0000],
            false,
        ), // vmull.u8 q0,d2,d3
        (
            0xf282_0e03,
            [0x0004_00ff_00ff_00fe, 0x3f80_4000_0001_0000],
            false,
        ), // vmull.p8 q0,d2,d3
        (
            0xf292_0d03,
            [0x000c_01fe_fffe_fbfc, 0x80ff_8000_0002_0000],
            false,
        ), // vqdmull.s16 q0,d2,d3
        (
            0xf2a2_0903,
            [0x000d_07ff_070b_fc00, 0x00ff_0001_0001_0000],
            false,
        ), // vqdmlal.s32 q0,d2,d3
        (
            0xf292_0b03,
            [0xfff4_fe04_0004_0408, 0x7fff_ffff_fffd_0000],
            true,
        ), // vqdmlsl.s16 q0,d2,d3
        (
            0xf2a2_0104,
            [0x8080_00ff_c202_ff7e, 0x7f80_0100_42ff_8102],
            false,
        ), // vaddw.s32 q0,q1,d4
        (
            0xf382_0304,
            [0x7fc0_0100_0102_fe80, 0x7f40_0100_027f_0102],
            false,
        ), // vsubw.u8 q0,q1,d4
        (
            0xf392_084a,
            [0x8080_0100_0401_fd7f, 0x7f80_0100_00ff_0502],
            false,
        ), // vmul.i16 q0,q1,d2[1]
        (
            0xf3a2_0062,
            [0x0002_0002_4182_7f04, 0x8000_8000_8000_0200],
            false,
        ), // vmla.i32 q0,q1,d2[1]
        (
            0xf392_0c4a,
            [0xfe01_0004_0008_fffd, 0x01fe_0004_000c_0004],
            false,
        ), // vqdmulh.s16 q0,q1,d2[1]
        (
            0xf291_0a6a,
            [0x0000_7f80_0000_0000, 0xc040_7f80_3fc0_0000],
            false,
        ), // vmull.s16 q0,d1,d2[3]
        (
            0xf3a1_0262,
            [0x8080_8081_ff03_0004, 0xc03f_4040_ff7f_0000],
            false,
        ), // vmlal.u32 q0,d1,d2[1]
        (
            0xf2a1_0b42,
            [0xffff_fbfc_0102_0000, 0x0201_fd7d_0081_0000],
            false,
        ), // vqdmull.s32 q0,d1,d2[0]
        (
            0xf282_0404,
            [0x9157_9ddf_c081_c2ff, 0x7fff_8000_ffff_0000],
            false,
        ), // vaddhn.i16 d0,q1,q2
        (
            0xf3a2_0604,
            [0x6d4b_aa87_407f_80ff, 0x7fff_8000_ffff_0000],
            false,
        ), // vrsubhn.i64 d0,q1,q2
        (
            0xf291_046a,
            [0x8081_0002_8083_0004, 0x7fff_8000_ffff_0000],
            false,
        ), // vmls.i16 d0,d1,d2[3]
        (
            0xf2a1_0d62,
            [0x8080_8080_0000_ff00, 0x7fff_8000_ffff_0000],
            false,
        ), // vqrdmulh.s32 d0,d1,d2[1]
    ];
    let before = blank(&[
        0x0001_0002_0003_0004,
        0x7fff_8000_ffff_0000,
        0x8080_0100_0201_ff7f,
        0x7f80_0100_02ff_0102,
        0x4000_8000_c000_ffff,
        0x1234_5678_9abc_def0,
    ]);
    each(&cases, before);
}

const fn pair(low: f32, high: f32) -> u64 {
    (high.to_bits() as u64) << 32 | low.to_bits() as u64
}

#[test]
fn single_precision_lanes_use_the_standard_rounding_and_exact_results() {
    let all = u32::MAX as u64;
    let cases = [
        (0xf201_0d02, pair(1.75, 1.0)),   // vadd.f32 d0,d1,d2
        (0xf221_0d02, pair(1.25, -5.0)),  // vsub.f32
        (0xf301_0d12, pair(0.375, -6.0)), // vmul.f32
        (0xf201_0d12, pair(1.375, -5.0)), // vmla.f32
        (0xf221_0d12, pair(0.625, 7.0)),  // vmls.f32
        (0xf201_0c12, pair(1.375, -5.0)), // vfma.f32
        (0xf221_0c12, pair(0.625, 7.0)),  // vfms.f32
        (0xf321_0d02, pair(1.25, 5.0)),   // vabd.f32
        (0xf201_0e02, 0),                 // vceq.f32
        (0xf301_0e02, all),               // vcge.f32
        (0xf321_0e02, all),               // vcgt.f32
        (0xf301_0e12, all),               // vacge.f32
        (0xf321_0e12, all),               // vacgt.f32
        (0xf201_0f02, pair(1.5, 3.0)),    // vmax.f32
        (0xf221_0f02, pair(0.25, -2.0)),  // vmin.f32
        (0xf301_0f12, pair(1.5, 3.0)),    // vmaxnm.f32
        (0xf321_0f12, pair(0.25, -2.0)),  // vminnm.f32
        (0xf301_0d02, pair(-0.5, 3.25)),  // vpadd.f32
        (0xf301_0f02, pair(1.5, 3.0)),    // vpmax.f32
        (0xf321_0f02, pair(-2.0, 0.25)),  // vpmin.f32
        (0xf201_0f12, pair(1.625, 8.0)),  // vrecps.f32: 2 - a*b
        (0xf221_0f12, pair(1.3125, 4.5)), // vrsqrts.f32: (3 - a*b) / 2
        (
            0xf2b0_0f11,
            pair(f32::from_bits(0x1_8000), f32::from_bits(0xfffe_0000)),
        ), // vcvt.s32.f32 #16
        (0xf3ba_0581, pair(1.0, -2.0)),   // vrintz.f32
        (0xf3b9_0701, pair(1.5, 2.0)),    // vabs.f32
        (0xf3b9_0781, pair(-1.5, 2.0)),   // vneg.f32
        (0xf3b9_0401, all),               // vcgt.f32 #0
        (0xf3b9_0581, all << 32),         // vcle.f32 #0
        (0xf2a1_0142, pair(1.375, 0.5)),  // vmla.f32 d0,d1,d2[0]
    ];
    let before = blank(&[pair(1.0, 1.0), pair(1.5, -2.0), pair(0.25, 3.0)]);
    let cases = cases.map(|(word, low)| (word, [low, before.d(1)], false));
    each(&cases, before);
}

#[test]
fn directed_rounding_ignores_fpscr_and_only_vrintx_reports_inexact() {
    let int = |low: i32, high: i32| (high as u32 as u64) << 32 | low as u32 as u64;
    let cases = [
        (0xf3ba_0401, pair(2.0, -2.0), 0),  // vrintn.f32 d0,d1
        (0xf3ba_0501, pair(2.0, -3.0), 0),  // vrinta.f32
        (0xf3ba_0581, pair(1.0, -2.0), 0),  // vrintz.f32
        (0xf3ba_0681, pair(1.0, -3.0), 0),  // vrintm.f32
        (0xf3ba_0781, pair(2.0, -2.0), 0),  // vrintp.f32
        (0xf3ba_0481, pair(2.0, -2.0), 16), // vrintx.f32 sets IXC
        (0xf3bb_0001, int(2, -3), 16),      // vcvta.s32.f32
        (0xf3bb_0101, int(2, -2), 16),      // vcvtn.s32.f32
        (0xf3bb_0281, int(2, 0), 17),       // vcvtp.u32.f32: -2 is invalid
        (0xf3bb_0301, int(1, -3), 16),      // vcvtm.s32.f32
        (0xf3bb_0701, int(1, -2), 16),      // vcvt.s32.f32 truncates
        (0xf3bb_0781, int(1, 0), 17),       // vcvt.u32.f32
    ];
    let cpu = user(&arm(&cases.map(|case| case.0))).cpu;
    // Round towards zero in FPSCR: the vector forms must not consult it.
    let mut before = regs(&cpu, &[0, pair(1.5, -2.5)]);
    before.fpscr = 3 << 22;
    for (word, expected, flags) in cases {
        cpu.set_vfp(before);
        cpu.step();
        let mut after = before;
        after.set_d(0, expected);
        after.fpscr |= flags;
        assert_eq!(cpu.vfp().unwrap(), after, "{word:08x}");
    }
}

#[test]
fn estimates_and_integer_conversions_follow_the_published_tables() {
    let cases = [
        // FPRecipEstimate(1.0) = 511/512; halving the operand halves it.
        (0xf3bb_0501, pair(1.0, 2.0), 0x3eff_8000_3f7f_8000u64), // vrecpe.f32 d0,d1
        (0xf3bb_0581, pair(1.0, 4.0), 0x3eff_8000_3f7f_8000),    // vrsqrte.f32
        // The fixed-point forms saturate below their domain.
        (0xf3bb_0401, 0x7fff_ffff_8000_0000, 0xffff_ffff_ff80_0000), // vrecpe.u32
        (0xf3bb_0481, 0x3fff_ffff_4000_0000, 0xffff_ffff_ff80_0000), // vrsqrte.u32
        (0xf3bb_0601, 0xffff_fffc_0000_0003, pair(3.0, -4.0)),       // vcvt.f32.s32
        (
            0xf3bb_0681,
            0x8000_0000_0000_0003,
            pair(3.0, 2_147_483_648.0),
        ), // vcvt.f32.u32
        (
            0xf3bf_0e11,
            0xffff_fffc_0000_0003,
            pair(1.5, 2_147_483_648.0),
        ), // vcvt.f32.u32 #1
    ];
    let cpu = user(&arm(&cases.map(|case| case.0))).cpu;
    for (word, input, expected) in cases {
        cpu.set_vfp(regs(&cpu, &[0, input]));
        cpu.step();
        assert_eq!(cpu.mode(), Mode::USER, "{word:08x}");
        assert_eq!(cpu.vfp().unwrap().d(0), expected, "{word:08x}");
    }
}

#[test]
fn half_precision_vectors_widen_and_narrow_four_lanes() {
    let cpu = user(&arm(&[
        0xf3b6_0702, // vcvt.f32.f16 q0,d2
        0xf3b6_0602, // vcvt.f16.f32 d0,q1
    ]))
    .cpu;
    // 1.0, -2.0, infinity and the smallest subnormal half.
    cpu.set_vfp(regs(&cpu, &[0, 0, 0x0001_7c00_c000_3c00]));
    cpu.step();
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(0), pair(1.0, -2.0));
    assert_eq!(v.d(1), pair(f32::INFINITY, f32::from_bits(0x3380_0000)));
    assert_eq!(v.fpscr & 0x9f, 0);

    // 65536.0 overflows a half; a NaN keeps its quiet bit.
    cpu.set_vfp(regs(
        &cpu,
        &[0, 7, pair(1.0, -2.0), pair(65536.0, f32::NAN)],
    ));
    cpu.step();
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(0), 0x7e00_7c00_c000_3c00);
    assert_eq!(v.d(1), 7);
    assert_eq!(v.fpscr & 0x9f, 0x14, "overflow and inexact");
}

/// A load, the D registers it fills, and how far it moves the base.
type Load = (u32, &'static [(u8, u64)], u32);

#[test]
fn structure_loads_deinterleave_and_stores_interleave() {
    let loads: [Load; 7] = [
        // vld2.8 {d0,d1},[r1]!
        (
            0xf421_080d,
            &[(0, 0x0e0c_0a08_0604_0200), (1, 0x0f0d_0b09_0705_0301)],
            16,
        ),
        // vld2.16 {d0,d2},[r1],r2
        (
            0xf421_0942,
            &[(0, 0x0d0c_0908_0504_0100), (2, 0x0f0e_0b0a_0706_0302)],
            0x30,
        ),
        // vld2.32 {d0,d1,d2,d3},[r1]!
        (
            0xf421_038d,
            &[
                (0, 0x0b0a_0908_0302_0100),
                (1, 0x1b1a_1918_1312_1110),
                (2, 0x0f0e_0d0c_0706_0504),
                (3, 0x1f1e_1d1c_1716_1514),
            ],
            32,
        ),
        // vld3.8 {d0,d1,d2},[r1]!
        (
            0xf421_040d,
            &[
                (0, 0x1512_0f0c_0906_0300),
                (1, 0x1613_100d_0a07_0401),
                (2, 0x1714_110e_0b08_0502),
            ],
            24,
        ),
        // vld3.16 {d0,d2,d4},[r1]
        (
            0xf421_054f,
            &[
                (0, 0x1312_0d0c_0706_0100),
                (2, 0x1514_0f0e_0908_0302),
                (4, 0x1716_1110_0b0a_0504),
            ],
            0,
        ),
        // vld4.8 {d0,d1,d2,d3},[r1]!
        (
            0xf421_000d,
            &[
                (0, 0x1c18_1410_0c08_0400),
                (1, 0x1d19_1511_0d09_0501),
                (2, 0x1e1a_1612_0e0a_0602),
                (3, 0x1f1b_1713_0f0b_0703),
            ],
            32,
        ),
        // vld4.32 {d0,d2,d4,d6},[r1]!
        (
            0xf421_018d,
            &[
                (0, 0x1312_1110_0302_0100),
                (2, 0x1716_1514_0706_0504),
                (4, 0x1b1a_1918_0b0a_0908),
                (6, 0x1f1e_1d1c_0f0e_0d0c),
            ],
            32,
        ),
    ];
    let m = user(&arm(&loads.map(|case| case.0)));
    m.space
        .write_bytes(0x8000, &(0..48).collect::<Vec<_>>(), MemAttrs::DEBUG)
        .unwrap();
    let clear = regs(&m.cpu, &[0; 8]);
    for (word, expected, advance) in loads {
        m.cpu.set_vfp(clear);
        m.cpu.set_reg(1, 0x8000);
        m.cpu.set_reg(2, 0x30);
        m.cpu.step();
        assert_eq!(m.cpu.mode(), Mode::USER, "{word:08x}");
        assert_eq!(m.cpu.reg(1), 0x8000 + advance, "{word:08x}");
        let mut after = clear;
        for &(reg, value) in expected {
            after.set_d(reg, value);
        }
        assert_eq!(m.cpu.vfp().unwrap(), after, "{word:08x}");
    }

    let stores: [(u32, &[u8]); 3] = [
        // vst2.8 {d0,d1},[r1]!
        (
            0xf401_080d,
            &[
                0x00, 0x10, 0x01, 0x11, 0x02, 0x12, 0x03, 0x13, 0x04, 0x14, 0x05, 0x15, 0x06, 0x16,
                0x07, 0x17,
            ],
        ),
        // vst3.16 {d0,d1,d2},[r1]!
        (
            0xf401_044d,
            &[
                0x00, 0x01, 0x10, 0x11, 0x20, 0x21, 0x02, 0x03, 0x12, 0x13, 0x22, 0x23, 0x04, 0x05,
                0x14, 0x15, 0x24, 0x25, 0x06, 0x07, 0x16, 0x17, 0x26, 0x27,
            ],
        ),
        // vst4.32 {d0,d1,d2,d3},[r1]!
        (
            0xf401_008d,
            &[
                0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23, 0x30, 0x31,
                0x32, 0x33, 0x04, 0x05, 0x06, 0x07, 0x14, 0x15, 0x16, 0x17, 0x24, 0x25, 0x26, 0x27,
                0x34, 0x35, 0x36, 0x37,
            ],
        ),
    ];
    let m = user(&arm(&stores.map(|case| case.0)));
    m.cpu.set_vfp(regs(
        &m.cpu,
        &[
            0x0706_0504_0302_0100,
            0x1716_1514_1312_1110,
            0x2726_2524_2322_2120,
            0x3736_3534_3332_3130,
        ],
    ));
    for (word, expected) in stores {
        m.cpu.set_reg(1, 0x9000);
        m.cpu.step();
        assert_eq!(m.cpu.mode(), Mode::USER, "{word:08x}");
        assert_eq!(m.cpu.reg(1), 0x9000 + expected.len() as u32, "{word:08x}");
        let mut stored = alloc::vec![0; expected.len()];
        m.space
            .read_bytes(0x9000, &mut stored, MemAttrs::DEBUG)
            .unwrap();
        assert_eq!(stored, expected, "{word:08x}");
    }
}

#[test]
fn structure_alignment_faults_leave_the_base_and_registers_alone() {
    for (word, base) in [
        (0xf421_082f, 0x8008), // vld2.8 {d0,d1},[r1:128]
        (0xf421_041f, 0x8004), // vld3.8 {d0,d1,d2},[r1:64]
    ] {
        let cpu = user(&arm(&[word])).cpu;
        let before = regs(&cpu, &[1, 2, 3]);
        cpu.set_vfp(before);
        cpu.set_reg(1, base);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::ABORT, "{word:08x}");
        assert_eq!(cpu.reg(1), base);
        assert_eq!(cpu.vfp().unwrap(), before);
    }
}

#[test]
fn armv8_scalar_selects_extrema_and_directed_rounding() {
    let f = |x: f32| u64::from(x.to_bits());
    let d = f64::to_bits;
    // (word, d1, d2, FPSCR in, d0 out, cumulative flags out); s2 is the low
    // half of d1 and s4 of d2. CPSR carries Z and V.
    let cases = [
        (0xfe01_0a02, f(1.0), f(2.0), 0, f(1.0), 0), // vseleq.f32 s0,s2,s4
        (0xfe11_0b02, d(1.0), d(2.0), 0, d(1.0), 0), // vselvs.f64 d0,d1,d2
        (0xfe21_0a02, f(1.0), f(2.0), 0, f(2.0), 0), // vselge.f32: N != V
        (0xfe31_0b02, d(1.0), d(2.0), 0, d(2.0), 0), // vselgt.f64: Z is set
        (0xfe81_0a02, f(f32::NAN), f(1.0), 0, f(1.0), 0), // vmaxnm.f32
        (0xfe81_0b42, d(-2.0), d(3.0), 0, d(-2.0), 0), // vminnm.f64
        (0xfeb8_0a41, f(2.5), 0, 0, f(3.0), 0),      // vrinta.f32 s0,s2
        (0xfeb9_0b41, d(2.5), 0, 0, d(2.0), 0),      // vrintn.f64 d0,d1
        (0xfeba_0a41, f(1.25), 0, 0, f(2.0), 0),     // vrintp.f32
        (0xfebb_0b41, d(-1.25), 0, 0, d(-2.0), 0),   // vrintm.f64
        (0xeeb6_0ac1, f(-1.75), 0, 0, f(-1.0), 0),   // vrintz.f32
        (0xeeb6_0b41, d(1.25), 0, 1 << 22, d(2.0), 0), // vrintr.f64 towards plus
        (0xeeb7_0a41, f(2.5), 0, 0, f(2.0), 16),     // vrintx.f32 sets IXC
        (0xfebc_0ac1, f(2.5), 0, 0, 3, 16),          // vcvta.s32.f32 s0,s2
        (0xfebd_0b41, d(2.5), 0, 0, 2, 16),          // vcvtn.u32.f64 s0,d1
        (0xfebe_0bc1, d(-1.25), 0, 0, 0xffff_ffff, 16), // vcvtp.s32.f64
        (0xfebf_0a41, f(2.5), 0, 0, 2, 16),          // vcvtm.u32.f32
        (0xeeb2_0b41, 0xc000_3c00, 0, 0, d(1.0), 0), // vcvtb.f64.f16 d0,s2
        (0xeeb2_0bc1, 0xc000_3c00, 0, 0, d(-2.0), 0), // vcvtt.f64.f16
        (0xeeb3_0b41, d(1.0), 0, 0, 0x3c00, 0),      // vcvtb.f16.f64 s0,d1
        (0xeeb3_0bc1, d(-2.0), 0, 0, 0xc000_0000, 0), // vcvtt.f16.f64
    ];
    let cpu = user(&arm(&cases.map(|case| case.0))).cpu;
    for (word, d1, d2, fpscr, expected, flags) in cases {
        let mut before = regs(&cpu, &[0, d1, d2]);
        before.fpscr = fpscr;
        cpu.set_vfp(before);
        cpu.set_cpsr(cpu.cpsr() & 0x0fff_ffff | psr::Z | psr::V);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::USER, "{word:08x}");
        let mut after = before;
        after.set_d(0, expected);
        after.fpscr |= flags;
        assert_eq!(cpu.vfp().unwrap(), after, "{word:08x}");
    }
}

#[test]
fn thumb2_reaches_the_same_operations_through_its_own_prefixes() {
    let cpu = user(&thumb(&[
        0xef01, 0x0012, // vqadd.s8 d0,d1,d2
        0xefe6, 0x0570, // vshl.i32 q8,q8,#6
        0xfe01, 0x2a02, // vseleq.f32 s4,s2,s4
        0xfeb8, 0x3b41, // vrinta.f64 d3,d1
        0xe7fe,
    ]))
    .cpu;
    let mut v = cpu.vfp().unwrap();
    v.set_d(1, 0x4004_0000_0000_007f); // 2.5 as a double, 0x7f as a byte
    v.set_d(2, 0x0000_0000_0000_0001);
    v.set_d(16, 0x8000_0001_0000_0003);
    cpu.set_vfp(v);
    cpu.run_budget(100);
    assert_eq!(cpu.mode(), Mode::USER);
    let v = cpu.vfp().unwrap();
    assert_eq!(v.d(0), 0x4004_0000_0000_007f);
    assert_ne!(v.fpscr & QC, 0);
    assert_eq!(v.d(16), 0x0000_0040_0000_00c0);
    // The veneer leaves Z clear, so the select takes its second operand.
    assert_eq!(v.d(2), 1);
    assert_eq!(v.d(3), 3.0f64.to_bits());
}

#[test]
fn identification_follows_the_part_and_qc_is_writable_only_with_simd() {
    let program = arm(&[
        0xeef0_0a10, // vmrs r0,fpsid
        0xeef6_1a10, // vmrs r1,mvfr1
        0xeef5_2a10, // vmrs r2,mvfr2
        0xeee1_3a10, // vmsr fpscr,r3
        0xeef1_4a10, // vmrs r4,fpscr
        0xeaff_fffe,
    ]);
    for (part, mvfr1, mvfr2, qc) in [
        (Config::CORTEX_A53_A32_SIMD, 0x1211_1111, 0x43, QC),
        (Config::CORTEX_A53_A32, 0x1200_0011, 0x40, 0),
    ] {
        let cpu = Machine::new(part, &image(&program), true).cpu;
        cpu.step();
        cpu.cp15v7().unwrap().set_cpacr(0x00f0_0000);
        let mut v = cpu.vfp().unwrap();
        v.fpexc = 1 << 30;
        cpu.set_vfp(v);
        cpu.set_reg(3, QC);
        cpu.run_budget(100);
        assert_eq!(cpu.reg(0), 0x4103_4034);
        assert_eq!(cpu.reg(1), mvfr1);
        assert_eq!(cpu.reg(2), mvfr2);
        assert_eq!(cpu.reg(4), qc);
    }
}

#[test]
fn cryptographic_and_half_precision_arithmetic_stay_undefined() {
    let words = [
        0xf3b0_0302, // aese.8 q0,q1
        0xf2a1_0e02, // vmull.p64 q0,d1,d2
        0xf202_0c44, // sha1c.32 q0,q1,q2
        0xf211_0d02, // vadd.f16 d0,d1,d2
        0xf3b7_0701, // vcvt.s16.f16 d0,d1
        0xf3be_0241, // vqmovun from a 128-bit lane
        0xf211_0c12, // vfma.f16 d0,d1,d2
        0xfe01_0902, // vseleq.f16 s0,s2,s4
    ];
    let cpu = user(&arm(&words)).cpu;
    for (i, word) in words.into_iter().enumerate() {
        cpu.enter_user_mode();
        cpu.set_pc(START + 4 * i as u32);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::UNDEFINED, "{word:08x}");
    }
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
#[test]
fn translated_blocks_hand_the_new_encodings_to_the_interpreter() {
    let program = arm(&[
        0xe281_1001, // add r1,r1,#1
        0xeeb6_0ac1, // vrintz.f32 s0,s2
        0xfeb8_3b41, // vrinta.f64 d3,d1
        0xe351_0002, // cmp r1,#2
        0xfe02_2a80, // vseleq.f32 s4,s5,s0
        0xf201_6012, // vqadd.s8 d6,d1,d2
        0xf2e6_0570, // vshl.i32 q8,q8,#6
        0xe282_2002, // add r2,r2,#2
        0xeaff_fff6, // b start
    ]);
    let run = |engine| {
        let cpu = user(&program).cpu.with_engine(engine);
        let mut v = cpu.vfp().unwrap();
        v.set_d(1, 0x4004_0000_c020_007f); // 2.5; s2 = -2.50001
        v.set_d(2, 0x3f80_0000_0000_0001);
        v.set_d(16, 3);
        cpu.set_vfp(v);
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
