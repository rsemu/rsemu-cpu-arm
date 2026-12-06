use super::*;
use alloc::string::ToString;

/// Each word was produced by `arm-none-eabi-as -mfpu=vfpv3 -mcpu=cortex-a9`
/// and the text is its `objdump -d` (lower case, tabs as spaces). The
/// immediate `VMOV` is printed as a value here where objdump prints the
/// raw byte, so those rows carry the value instead.
const LISTING: &[(u32, &str)] = &[
    (0xee31_0b02, "vadd.f64 d0, d1, d2"),
    (0xee30_0a81, "vadd.f32 s0, s1, s2"),
    (0xee71_0bef, "vsub.f64 d16, d17, d31"),
    (0xee62_1aa3, "vmul.f32 s3, s5, s7"),
    (0xee24_3b45, "vnmul.f64 d3, d4, d5"),
    (0xee81_0b02, "vdiv.f64 d0, d1, d2"),
    (0xee00_0a81, "vmla.f32 s0, s1, s2"),
    (0xee01_0b42, "vmls.f64 d0, d1, d2"),
    (0xee10_0ac1, "vnmla.f32 s0, s1, s2"),
    (0xee11_0b02, "vnmls.f64 d0, d1, d2"),
    (0xeeb0_1bc2, "vabs.f64 d1, d2"),
    (0xeef1_0a41, "vneg.f32 s1, s2"),
    (0xeeb1_1be1, "vsqrt.f64 d1, d17"),
    (0xeeb0_1b42, "vmov.f64 d1, d2"),
    (0xeef0_0a41, "vmov.f32 s1, s2"),
    (0xeeb7_0a00, "vmov.f32 s0, #1.0"),
    (0xeeb8_0b04, "vmov.f64 d0, #-2.5"),
    (0xeef4_1b00, "vmov.f64 d17, #0.125"),
    (0xeeb4_0b41, "vcmp.f64 d0, d1"),
    (0xeeb4_0ae0, "vcmpe.f32 s0, s1"),
    (0xeeb5_0b40, "vcmp.f64 d0, #0.0"),
    (0xeef5_1ac0, "vcmpe.f32 s3, #0.0"),
    (0xeeb7_0ae0, "vcvt.f64.f32 d0, s1"),
    (0xeef7_0be1, "vcvt.f32.f64 s1, d17"),
    (0xeebd_0bc1, "vcvt.s32.f64 s0, d1"),
    (0xeebd_0b41, "vcvtr.s32.f64 s0, d1"),
    (0xeebc_0ae0, "vcvt.u32.f32 s0, s1"),
    (0xeebc_0a60, "vcvtr.u32.f32 s0, s1"),
    (0xeeb8_0be0, "vcvt.f64.s32 d0, s1"),
    (0xeeb8_0a60, "vcvt.f32.u32 s0, s1"),
    (0xeebe_0b46, "vcvt.s16.f64 d0, d0, #4"),
    (0xeebf_0ac0, "vcvt.u32.f32 s0, s0, #32"),
    (0xeeba_3bef, "vcvt.f64.s32 d3, d3, #1"),
    (0xeebb_1a40, "vcvt.f32.u16 s2, s2, #16"),
    (0xeeb2_0a60, "vcvtb.f32.f16 s0, s1"),
    (0xeeb3_0ae0, "vcvtt.f16.f32 s0, s1"),
    (0xed90_0b02, "vldr d0, [r0, #8]"),
    (0xed51_0a01, "vldr s1, [r1, #-4]"),
    (0xedcd_1b00, "vstr d17, [sp]"),
    (0xed9f_0b04, "vldr d0, [pc, #16]"),
    (0xecb0_0b20, "vldmia r0!, {d0-d15}"),
    (0xec90_0a04, "vldmia r0, {s0-s3}"),
    (0xed60_0b20, "vstmdb r0!, {d16-d31}"),
    (0xed2d_8b10, "vpush {d8-d15}"),
    (0xecbd_8a10, "vpop {s16-s31}"),
    (0xecb0_0b21, "fldmiax r0!, {d0-d15}"),
    (0xeca0_0b21, "fstmiax r0!, {d0-d15}"),
    (0xee00_1a10, "vmov s0, r1"),
    (0xee1f_2a90, "vmov r2, s31"),
    (0xec42_1b10, "vmov d0, r1, r2"),
    (0xec52_1b3f, "vmov r1, r2, d31"),
    (0xec42_1a10, "vmov s0, s1, r1, r2"),
    (0xec52_1a1f, "vmov r1, r2, s30, s31"),
    (0xee21_3b90, "vmov.32 d17[1], r3"),
    (0xee11_3b90, "vmov.32 r3, d17[0]"),
    (0xeef1_0a10, "vmrs r0, fpscr"),
    (0xeef1_fa10, "vmrs apsr_nzcv, fpscr"),
    (0xeee1_1a10, "vmsr fpscr, r1"),
    (0xeef8_0a10, "vmrs r0, fpexc"),
    (0xeee8_0a10, "vmsr fpexc, r0"),
    (0xeef0_1a10, "vmrs r1, fpsid"),
    (0xeef7_2a10, "vmrs r2, mvfr0"),
    (0xeef6_2a10, "vmrs r2, mvfr1"),
    (0x0e31_0b02, "vaddeq.f64 d0, d1, d2"),
    (0xece0_0b20, "vstmia r0!, {d16-d31}"),
];

#[test]
fn the_listing_matches_binutils() {
    for &(word, text) in LISTING {
        let insn = decode(word).unwrap_or_else(|| panic!("{word:08x} did not decode"));
        let cond = Cond(field(word, 31, 28) as u8);
        let got = insn.display(cond).to_string().to_lowercase();
        assert_eq!(got, text, "{word:08x}");
    }
}

#[test]
fn the_fused_and_simd_forms_do_not_decode() {
    // vfma.f64 d0, d1, d2 (VFPv4).
    assert_eq!(decode(0xeea1_0b02), None);
    // vmov.8 d0[1], r1 (Advanced SIMD scalar).
    assert_eq!(decode(0xee40_1b30), None);
    // vdup.32 d0, r1.
    assert_eq!(decode(0xee80_1b10), None);
    // Not the VFP space at all: an MCR to p15.
    assert_eq!(decode(0xee01_0f10), None);
    // vldmia with zero registers.
    assert_eq!(decode(0xecb0_0b00), None);
}

#[test]
fn every_constant_prints_exactly() {
    // Every one of the 256 constants, checked against the bits it expands
    // to: the printed decimal parses back to the same value.
    for imm8 in 0..=255u8 {
        let text = Imm(imm8).to_string();
        let parsed: f64 = text[1..].parse().expect("a decimal");
        let bits = super::super::vfp::expand_imm(imm8, true);
        assert_eq!(parsed.to_bits(), bits, "imm8 {imm8:#04x} printed {text}");
    }
}
