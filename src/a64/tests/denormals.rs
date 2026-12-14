//! DDI 0487 `FPToFixed`, `FPMulAdd` and `BFMulAddH` unpack inputs before
//! scaling or handling NaNs. Check the data and the cumulative flags together.

use super::super::fp::{
    fpcr::{DN, FZ, FZ16},
    fpsr::{IDC, IOC, IXC},
};
use super::*;

fn run(word: u32, fpcr: u64, fpsr: u64, inputs: &[(u32, u128)]) -> Harness {
    let h = Harness::new(Config::max(), &[word]);
    enable_fp(&h);
    let mut regs = h.cpu.sysregs();
    regs.fpcr = fpcr;
    regs.fpsr = fpsr;
    h.cpu.set_sysregs(regs);
    for &(n, value) in inputs {
        h.cpu.set_v(n, value);
    }
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "{word:08x}");
    h
}

#[test]
fn vector_fixed_conversions_retain_input_flags_across_lanes() {
    // FCVTZS V19.2D, V5.2D, #34. Both Apple silicon cases in rsemu/rsemu#263.
    // The flushed lane is first the high one, then the low one. The second
    // case also saturates the high lane and reports invalid.
    for (v5, fpcr, want, fpsr) in [
        (
            0x8000_3800_0000_0000_af98_b7e3_3888_e93d,
            0x0140_0000,
            0,
            0x90,
        ),
        (
            0x4cef_9a18_1002_e564_0001_ffff_0002_0040,
            0x0300_0000,
            0x7fff_ffff_ffff_ffff << 64,
            0x91,
        ),
    ] {
        let h = run(0x4f5e_fcb3, fpcr, IXC, &[(5, v5)]);
        assert_eq!(h.cpu.v(19), want);
        assert_eq!(h.cpu.sysregs().fpsr, fpsr);
    }
}

#[test]
fn scalar_and_general_register_fixed_conversions_use_the_same_unpack() {
    for word in [
        0x1e19_8020, // FCVTZU W0, S1, #32
        0x9e58_7820, // FCVTZS X0, D1, #34
        0x5f20_fc20, // FCVTZS S0, S1, #32
    ] {
        for (fpcr, flags) in [(FZ, IDC), (0, IXC)] {
            let h = run(word, fpcr, 0, &[(1, 1)]);
            assert_eq!(h.cpu.x(0), 0);
            assert_eq!(h.cpu.v(0), 0);
            assert_eq!(h.cpu.sysregs().fpsr, flags, "{word:08x}");
        }
    }
    // FCVTZU H0, H1, #2. Only FZ16 flushes a half, and does so silently.
    for (fpcr, flags) in [(FZ, IXC), (FZ16, 0)] {
        let h = run(0x7f1e_fc20, fpcr, 0, &[(1, 1)]);
        assert_eq!(h.cpu.v(0), 0);
        assert_eq!(h.cpu.sysregs().fpsr, flags);
    }
}

#[test]
fn complex_multiply_add_unpacks_the_accumulator_before_a_signaling_nan() {
    // FCMLA V13.2D, V15.2D, V30.2D, #270. The report in rsemu/rsemu#263
    // gives V15 and V30. Only the accumulator can be subnormal here. V15.D[1]
    // supplies the signaling NaN in both products.
    for (acc, flags) in [(0, 0x0800_001d), (1, 0x0800_009d), (1 << 64, 0x0800_009d)] {
        let h = run(
            0x6ede_dded,
            FZ,
            0x0800_001c,
            &[
                (13, acc),
                (15, 0xfff4_0000_0000_0000_4d2c_3386_5ee2_95f7),
                (30, 0x003f_0101_ff00_40ff_1f00_ff00_00ff_ff7f),
            ],
        );
        assert_eq!(h.cpu.v(13), 0xfffc_0000_0000_0000_fffc_0000_0000_0000);
        assert_eq!(h.cpu.sysregs().fpsr, flags);
    }
}

#[test]
fn bfloat_multiply_add_reports_flushed_inputs_alongside_nan_flags() {
    // BFMLALB/T V2.4S, V1.8H, V3.8H or V3.H[0]. Each selected BFloat16
    // becomes a single by appending 16 zero bits. FZ16 alone has no effect.
    let snan = 0x7f81_7f81_7f81_7f81_7f81_7f81_7f81_7f81;
    let quiet = 0x7fc1_0000_7fc1_0000_7fc1_0000_7fc1_0000;
    for (word, subnormal) in [
        (0x2ec3_fc22, 1),
        (0x6ec3_fc22, 1 << 16),
        (0x0fc3_f022, 1),
        (0x4fc3_f022, 1 << 16),
    ] {
        for (fpcr, flags) in [(FZ16, IOC), (FZ, IOC | IDC)] {
            let h = run(word, fpcr, 0, &[(1, subnormal), (3, snan)]);
            assert_eq!(h.cpu.v(2), quiet);
            assert_eq!(h.cpu.sysregs().fpsr, flags, "{word:08x}");
        }
    }
}

#[test]
fn fused_nan_override_uses_the_flushed_zero() {
    // FMADD S0, S1, S2, S3. Infinity times a nonzero subnormal leaves the
    // addend's quiet NaN alone. Once flushed, infinity times zero overrides
    // the payload with the default NaN and sets invalid.
    let qnan = 0x7fc0_1234;
    for (fpcr, result, flags) in [
        (0, qnan, 0),
        (FZ, 0x7fc0_0000, IDC | IOC),
        (FZ | DN, 0x7fc0_0000, IDC | IOC),
    ] {
        let h = run(0x1f02_0c20, fpcr, 0, &[(1, 0x7f80_0000), (2, 1), (3, qnan)]);
        assert_eq!(h.cpu.v(0), result);
        assert_eq!(h.cpu.sysregs().fpsr, flags);
    }
    // FMADD H0, H1, H2, H3. FZ16 flushes without setting IDC.
    let h = run(0x1fc2_0c20, FZ16, 0, &[(1, 1), (2, 0x7c00), (3, 0x7e01)]);
    assert_eq!(h.cpu.v(0), 0x7e00);
    assert_eq!(h.cpu.sysregs().fpsr, IOC);
}
