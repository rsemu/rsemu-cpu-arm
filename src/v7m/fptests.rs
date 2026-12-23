//! Unit tests for the FPv4-SP / FPv5-SP / FPv5-DP extension.
//!
//! Three kinds, deliberately separated:
//!
//! 1. **Mechanism tests** — one decode rule, one exception sequence, one
//!    `FPSCR` bit — in the [`Harness`] style `super::tests` uses.
//! 2. **A ledger of expected results** ([`LEDGER`]): a table of
//!    `(operation, operands, FPSCR mode bits) -> (result bits, cumulative
//!    flags)`, each row taken from DDI 0403E's pseudocode and IEEE 754-2019
//!    and checked in by hand. `ROADMAP.md` §0: accuracy is measured, never
//!    asserted — and for floating point the measurement is a table, because
//!    the ARMv5TE core the differential harness usually runs against has no
//!    VFP to be an oracle.
//! 3. **A differential against the A64 core's floating-point wrapper**, where
//!    that feature is compiled in. Both wrappers sit on the same
//!    [`rsemu_float`], but they were written separately from two different
//!    manuals, and the Arm-specific rules — `FPProcessNaNs3`'s order,
//!    `FPMulAdd`'s `∞ × 0` override, `FPMaxNum`'s substitution, the four-way
//!    compare — are exactly where two transcriptions of the same pseudocode
//!    drift apart. That makes it a real oracle for the paperwork even though
//!    it is not one for the arithmetic.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::Device;
use rsemu_core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};
use rsemu_float::{Env, Flags, Round};

use super::fp::{self, fpscr};
use super::fpisa;
use super::isa::{Insn, decode};
use super::sys::{Exception, exc_return, fpccr, fsr};
use super::{ArmV7m, Config, FpUnit};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// Where the vector table goes.
const VECTORS: u32 = 0;
/// Where the harness starts executing.
const ENTRY: u32 = 0x200;
/// Where an exception handler the test installs goes.
const HANDLER: u32 = 0x300;
/// The initial stack pointer. Eight-byte aligned, so no frame ever needs the
/// alignment pad and a size assertion can be exact.
const STACK: u32 = 0x1000;
/// How much RAM a harness gets.
const RAM: u64 = 0x4000;

/// A core with RAM, a vector table, and code at [`ENTRY`].
struct Harness {
    cpu: Arc<ArmV7m>,
    ram: Arc<RamStore>,
}

impl Harness {
    fn new(cfg: Config, code: &[u16]) -> Harness {
        let ram = Arc::new(RamStore::new(RAM));
        ram.write_at(u64::from(VECTORS), &STACK.to_le_bytes())
            .unwrap();
        ram.write_at(u64::from(VECTORS) + 4, &(ENTRY | 1).to_le_bytes())
            .unwrap();
        // Every other vector parks at a `B .` unless the test overwrites it.
        ram.write_at(0x100, &0xe7feu16.to_le_bytes()).unwrap();
        for n in 2..48u64 {
            ram.write_at(n * 4, &0x101u32.to_le_bytes()).unwrap();
        }
        for (i, half) in code.iter().enumerate() {
            ram.write_at(u64::from(ENTRY) + (i as u64) * 2, &half.to_le_bytes())
                .unwrap();
        }
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .unwrap();
        let cpu = Arc::new(ArmV7m::new(cfg));
        cpu.attach_space(Arc::new(space));
        cpu.step();
        Harness { cpu, ram }
    }

    /// A Cortex-M4F with the coprocessor already enabled, which is the state
    /// every test that is not *about* `CPACR` wants to start in.
    fn m4f(code: &[u16]) -> Harness {
        let h = Harness::new(Config::CORTEX_M4F, code);
        h.enable_fp();
        h
    }

    /// A Cortex-M7 with the FPv5 single-precision unit, coprocessor enabled.
    fn m7f(code: &[u16]) -> Harness {
        let h = Harness::new(Config::CORTEX_M7F, code);
        h.enable_fp();
        h
    }

    /// `CPACR.CP10 = CP11 = 0b11`, which is what a C runtime's `SystemInit`
    /// writes before the first `VMOV`.
    fn enable_fp(&self) {
        self.cpu.with_sys(|s| s.cpacr = 0xf << 20);
    }

    /// Enable the UsageFault handler, so a fault vectors to *it* rather than
    /// escalating to a HardFault and hiding which fault it was.
    fn enable_usage_fault(&self) {
        self.cpu
            .with_sys(|s| s.shcsr |= super::sys::shcsr::USGFAULTENA);
    }

    /// Install a handler for every exception the harness vectors.
    fn handler(&self, code: &[u16]) {
        for (i, half) in code.iter().enumerate() {
            self.ram
                .write_at(u64::from(HANDLER) + (i as u64) * 2, &half.to_le_bytes())
                .unwrap();
        }
        for n in 2..48u64 {
            self.ram
                .write_at(n * 4, &(HANDLER | 1).to_le_bytes())
                .unwrap();
        }
    }

    fn word(&self, addr: u32) -> u32 {
        let mut v = 0u32;
        for k in 0..4 {
            v |= u32::from(self.ram.read_u8(u64::from(addr) + k).unwrap()) << (8 * k);
        }
        v
    }

    fn set_word(&self, addr: u32, value: u32) {
        self.ram
            .write_at(u64::from(addr), &value.to_le_bytes())
            .unwrap();
    }

    fn steps(&self, n: usize) {
        for _ in 0..n {
            self.cpu.step();
        }
    }
}

/// Split a thirty-two-bit encoding into the two halfwords a fetch sees.
const fn wide(encoding: u32) -> [u16; 2] {
    [(encoding >> 16) as u16, encoding as u16]
}

/// Concatenate wide encodings into a halfword stream.
fn program(words: &[u32]) -> Vec<u16> {
    let mut out = Vec::new();
    for w in words {
        out.extend_from_slice(&wide(*w));
    }
    out
}

// The encodings the tests below use, spelled once. Every one is from DDI
// 0403E A7.7's field layout for that instruction; the comment is what an
// assembler would have been given.
/// `VMOV S0, R0`.
const VMOV_S0_R0: u32 = 0xee00_0a10;
/// `VMOV S1, R1`.
const VMOV_S1_R1: u32 = 0xee00_1a90;
/// `VMOV R0, S2`.
const VMOV_R0_S2: u32 = 0xee11_0a10;
/// `VMOV R0, S0`.
const VMOV_R0_S0: u32 = 0xee10_0a10;
/// `VADD.F32 S2, S0, S1`.
const VADD_S2_S0_S1: u32 = 0xee30_1a20;
/// `VSUB.F32 S2, S0, S1`.
const VSUB_S2_S0_S1: u32 = 0xee30_1a60;
/// `VMUL.F32 S2, S0, S1`.
const VMUL_S2_S0_S1: u32 = 0xee20_1a20;
/// `VDIV.F32 S2, S0, S1`.
const VDIV_S2_S0_S1: u32 = 0xee80_1a20;
/// `VMLA.F32 S2, S0, S1`.
const VMLA_S2_S0_S1: u32 = 0xee00_1a20;
/// `VFMA.F32 S2, S0, S1`.
const VFMA_S2_S0_S1: u32 = 0xeea0_1a20;
/// `VCVT.S32.F32 S2, S0` — round toward zero.
const VCVT_S32_S2_S0: u32 = 0xeebd_1ac0;
/// `VCMP.F32 S0, S1`.
const VCMP_S0_S1: u32 = 0xeeb4_0a60;
/// `VMRS APSR_nzcv, FPSCR`.
const VMRS_APSR: u32 = 0xeef1_fa10;
/// `VMRS R0, FPSCR`.
const VMRS_R0: u32 = 0xeef1_0a10;
/// `VMSR FPSCR, R0`.
const VMSR_R0: u32 = 0xeee1_0a10;
/// `VMOV.F32 S0, #1.0`.
const VMOV_S0_ONE: u32 = 0xeeb7_0a00;
/// `VLDR S0, [R0]`.
const VLDR_S0_R0: u32 = 0xed90_0a00;
/// `VSTR S0, [R0]`.
const VSTR_S0_R0: u32 = 0xed80_0a00;
/// `VPUSH {S0-S15}`.
const VPUSH_S0_S15: u32 = 0xed2d_0a10;
/// `VPOP {S0-S15}`.
const VPOP_S0_S15: u32 = 0xecbd_0a10;
/// `VMAXNM.F32 S2, S0, S1` — FPv5.
const VMAXNM_S2_S0_S1: u32 = 0xfe80_1a20;

/// `SVC #0`.
const SVC0: u16 = 0xdf00;
/// `B .`.
const PARK: u16 = 0xe7fe;
/// `BX LR`.
const BX_LR: u16 = 0x4770;

// ---------------------------------------------------------------------------
// CPACR gating
// ---------------------------------------------------------------------------

#[test]
fn a_vfp_instruction_is_nocp_until_cpacr_enables_the_coprocessor() {
    // `CPACR` is zero out of reset even on a part that has the unit, so the
    // very first `VMOV` faults — which is how a C runtime that forgot its
    // `SystemInit` fails, and it must fail exactly this way.
    let h = Harness::new(Config::CORTEX_M4F, &wide(VMOV_S0_R0));
    h.enable_usage_fault();
    h.cpu.step();
    assert_eq!(h.cpu.xpsr() & 0x1ff, u32::from(Exception::USAGE_FAULT.0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP != 0));
}

#[test]
fn enabling_cpacr_from_guest_code_lets_the_next_instruction_run() {
    // The sequence a C runtime's `SystemInit` runs, executed rather than
    // poked: build `0xE000ED88` with `MOVW`/`MOVT`, `0x00F00000` with a
    // modified immediate, store, then use the FPU.
    let mut halves = Vec::new();
    halves.extend_from_slice(&wide(0xf64e_5088)); // MOVW r0, #0xED88
    halves.extend_from_slice(&wide(0xf2ce_0000)); // MOVT r0, #0xE000
    halves.extend_from_slice(&wide(0xf44f_0170)); // MOV.W r1, #0x00F00000
    halves.extend_from_slice(&wide(0xf8c0_1000)); // STR.W r1, [r0]
    halves.extend_from_slice(&wide(VMOV_S0_R0));
    halves.push(PARK);
    let h = Harness::new(Config::CORTEX_M4F, &halves);
    h.steps(4);
    assert_eq!(
        h.cpu.with_sys(|s| s.cpacr),
        0x00f0_0000,
        "CPACR.CP10 and CP11 both full access"
    );
    h.cpu.set_reg(0, 0x4213_3700);
    h.steps(1);
    assert_eq!(h.cpu.xpsr() & 0x1ff, 0, "still in Thread mode: no fault");
    assert_eq!(h.cpu.s(0), 0x4213_3700);
}

#[test]
fn cpacr_is_raz_wi_on_a_part_with_no_floating_point_unit() {
    // A plain Cortex-M4: writing `CPACR` must not make the coprocessor
    // appear, because firmware probes for the FPU exactly this way.
    let h = Harness::new(Config::CORTEX_M4, &wide(VMOV_S0_R0));
    h.cpu.with_sys(|s| {
        s.write_word(0xe000_ed88, 0x00f0_0000);
    });
    assert_eq!(h.cpu.with_sys(|s| s.cpacr), 0);
    assert_eq!(h.cpu.with_sys(|s| s.read_word(0xe000_ef40, false)), Some(0));
    h.cpu.step();
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP != 0));
}

#[test]
fn the_feature_registers_name_the_part() {
    let m4f = Harness::new(Config::CORTEX_M4F, &[PARK]);
    assert_eq!(
        m4f.cpu.with_sys(|s| s.read_word(0xe000_ef40, false)),
        Some(0x1011_0021)
    );
    assert_eq!(
        m4f.cpu.with_sys(|s| s.read_word(0xe000_ef48, false)),
        Some(0),
        "MVFR2.FPMisc is zero on FPv4: no VSEL, no VRINT"
    );
    let m7f = Harness::new(Config::CORTEX_M7F, &[PARK]);
    assert_eq!(
        m7f.cpu.with_sys(|s| s.read_word(0xe000_ef48, false)),
        Some(0x0000_0040),
        "MVFR2.FPMisc == 4 on FPv5"
    );
    // `FPCCR` comes up with both preservation bits set.
    assert_eq!(
        m4f.cpu.with_sys(|s| s.read_word(0xe000_ef34, false)),
        Some(fpccr::ASPEN | fpccr::LSPEN)
    );
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

/// Run `code` with `r0` and `r1` preloaded into `S0` and `S1`, and answer
/// what the program left in `r0`.
fn compute(cfg: Config, a: u32, b: u32, fpscr_mode: u32, body: &[u32]) -> (u32, u32) {
    let mut words = alloc::vec![VMSR_R0, VMOV_S0_R0, VMOV_S1_R1];
    words.extend_from_slice(body);
    words.push(VMOV_R0_S2);
    let mut halves = program(&words);
    halves.push(PARK);
    let h = Harness::new(cfg, &halves);
    h.enable_fp();
    // The three set-up registers are written directly rather than with a
    // literal pool, which would need one to be in range.
    h.cpu.set_reg(0, fpscr_mode);
    h.steps(1); // VMSR
    h.cpu.set_reg(0, a);
    h.cpu.set_reg(1, b);
    // `VMOV S0` and `VMOV S1`, then the body, then `VMOV R0, S2`.
    h.steps(3 + body.len());
    (h.cpu.reg(0), h.cpu.fpscr())
}

#[test]
fn single_precision_add_produces_the_ieee_sum() {
    let (r, _) = compute(
        Config::CORTEX_M4F,
        0x3fc0_0000, // 1.5
        0x4010_0000, // 2.25
        0,
        &[VADD_S2_S0_S1],
    );
    assert_eq!(r, 0x4070_0000, "3.75");
}

#[test]
fn vdiv_and_vcvt_round_as_fpscr_says() {
    // 7.0 / 2.0 is exact whatever the mode, and `VCVT` with round-toward-zero
    // truncates it.
    let (quotient, _) = compute(
        Config::CORTEX_M4F,
        0x40e0_0000, // 7.0
        0x4000_0000, // 2.0
        3 << fpscr::RMODE_SHIFT,
        &[VDIV_S2_S0_S1],
    );
    assert_eq!(quotient, 0x4060_0000, "3.5");

    // 1.0 / 3.0 is where the mode shows: toward zero and toward negative
    // truncate, toward positive rounds up, ties-even gives the nearest.
    let third = |mode: u32| {
        compute(
            Config::CORTEX_M4F,
            0x3f80_0000,
            0x4040_0000,
            mode << fpscr::RMODE_SHIFT,
            &[VDIV_S2_S0_S1],
        )
        .0
    };
    assert_eq!(third(0b00), 0x3eaa_aaab, "ties to even rounds up here");
    assert_eq!(third(0b01), 0x3eaa_aaab, "toward +inf");
    assert_eq!(third(0b10), 0x3eaa_aaaa, "toward -inf");
    assert_eq!(third(0b11), 0x3eaa_aaaa, "toward zero");

    // `VCVT.S32.F32` always truncates, whatever `FPSCR.RMode` says.
    let (int, flags) = compute(
        Config::CORTEX_M4F,
        0x4060_0000, // 3.5
        0,
        0,
        &[0xeebd_0ac0, 0xeeb0_1a40], // VCVT.S32.F32 S0, S0 ; VMOV.F32 S2, S0
    );
    assert_eq!(int, 3);
    assert!(flags & fpscr::IXC != 0, "3.5 -> 3 is inexact");
}

#[test]
fn a_chained_multiply_accumulate_rounds_twice_and_a_fused_one_does_not() {
    // `VMLA` is `FPAdd(Sd, FPMul(Sn, Sm))`: the product is rounded, and here
    // the rounding is exactly what cancels. `VFMA` keeps the whole product,
    // so the difference survives. Getting this wrong is invisible to every
    // test that uses round numbers.
    let one_plus_ulp = 0x3f80_0001u32;
    let product_rounded = 0x3f80_0002u32;

    let setup = |op: u32| {
        let mut halves = program(&[
            VMOV_S0_R0, // S0 = 1 + 2^-23
            VMOV_S1_R1, // S1 = 1 + 2^-23
        ]);
        halves.extend_from_slice(&wide(0xee01_2a10)); // VMOV S2, R2
        halves.extend_from_slice(&wide(op));
        halves.extend_from_slice(&wide(VMOV_R0_S2));
        halves.push(PARK);
        let h = Harness::new(Config::CORTEX_M4F, &halves);
        h.enable_fp();
        h.cpu.set_reg(0, one_plus_ulp);
        h.cpu.set_reg(1, one_plus_ulp);
        h.cpu.set_reg(2, product_rounded | 0x8000_0000); // -(1 + 2^-22)
        h.steps(5);
        h.cpu.reg(0)
    };

    assert_eq!(setup(VMLA_S2_S0_S1), 0, "chained: the product was rounded");
    assert_eq!(
        setup(VFMA_S2_S0_S1),
        0x2880_0000,
        "fused: 2^-46 survives, rounded once"
    );
}

#[test]
fn vcmp_writes_the_four_way_result_and_vmrs_moves_it_to_apsr() {
    let run = |a: u32, b: u32| {
        let mut halves = program(&[VMOV_S0_R0, VMOV_S1_R1, VCMP_S0_S1, VMRS_APSR]);
        halves.push(PARK);
        let h = Harness::new(Config::CORTEX_M4F, &halves);
        h.enable_fp();
        h.cpu.set_reg(0, a);
        h.cpu.set_reg(1, b);
        h.steps(4);
        (h.cpu.fpscr() >> 28, h.cpu.xpsr() >> 28)
    };
    // Less: N only. Equal: Z and C. Greater: C only. Unordered: C and V —
    // which is what makes `BVS` the "was a NaN involved" test.
    assert_eq!(run(0x3f80_0000, 0x4000_0000), (0b1000, 0b1000));
    assert_eq!(run(0x3f80_0000, 0x3f80_0000), (0b0110, 0b0110));
    assert_eq!(run(0x4000_0000, 0x3f80_0000), (0b0010, 0b0010));
    assert_eq!(run(0x7fc0_0000, 0x3f80_0000), (0b0011, 0b0011));
}

#[test]
fn flush_to_zero_and_default_nan_are_fpscr_bits_the_arithmetic_honours() {
    let tiny = 0x0000_0001u32; // the smallest positive subnormal
    // With `FZ` clear the subnormal is used exactly.
    let (exact, flags) = compute(Config::CORTEX_M4F, tiny, 0x3f80_0000, 0, &[VMUL_S2_S0_S1]);
    assert_eq!(exact, tiny);
    assert_eq!(flags & fpscr::IDC, 0);

    // With `FZ` set it is replaced by a zero of the same sign, and `IDC`
    // records that it was.
    let (flushed, flags) = compute(
        Config::CORTEX_M4F,
        tiny,
        0x3f80_0000,
        fpscr::FZ,
        &[VMUL_S2_S0_S1],
    );
    assert_eq!(flushed, 0);
    assert!(flags & fpscr::IDC != 0);

    // `DN` clear propagates the operand NaN's payload; `DN` set replaces it
    // with the default NaN.
    let payload = 0x7fc0_1234u32;
    let (kept, _) = compute(
        Config::CORTEX_M4F,
        payload,
        0x3f80_0000,
        0,
        &[VADD_S2_S0_S1],
    );
    assert_eq!(kept, payload);
    let (default, _) = compute(
        Config::CORTEX_M4F,
        payload,
        0x3f80_0000,
        fpscr::DN,
        &[VADD_S2_S0_S1],
    );
    assert_eq!(default, 0x7fc0_0000);
}

#[test]
fn the_fpv5_group_is_undefined_on_an_fpv4_part_and_runs_on_an_fpv5_one() {
    // An FPv4-SP part has no `VMAXNM`, and firmware probes for FPv5 by
    // executing one — so it must take an UNDEFINSTR UsageFault, not `NOCP`
    // and not a silent success.
    let h = Harness::m4f(&wide(VMAXNM_S2_S0_S1));
    h.enable_usage_fault();
    h.cpu.step();
    assert_eq!(h.cpu.xpsr() & 0x1ff, u32::from(Exception::USAGE_FAULT.0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR != 0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP == 0));

    // The same encoding on a Cortex-M7F runs, and a quiet NaN loses to a
    // number — which is what separates `VMAXNM` from `VMAX`.
    let mut halves = program(&[VMOV_S0_R0, VMOV_S1_R1, VMAXNM_S2_S0_S1, VMOV_R0_S2]);
    halves.push(PARK);
    let h = Harness::m7f(&halves);
    h.cpu.set_reg(0, 0x7fc0_0000);
    h.cpu.set_reg(1, 0x3f80_0000);
    h.steps(4);
    assert_eq!(h.cpu.reg(0), 0x3f80_0000);
}

#[test]
fn a_disabled_coprocessor_is_nocp_even_for_an_instruction_the_part_lacks() {
    // The coprocessor check comes before the instruction check, so a `VMAXNM`
    // on a *disabled* FPv4 part reports `NOCP` rather than UNDEFINSTR.
    let h = Harness::new(Config::CORTEX_M4F, &wide(VMAXNM_S2_S0_S1));
    h.cpu.step();
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP != 0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR == 0));
}

#[test]
fn a_double_precision_encoding_is_undefined_on_a_single_precision_part() {
    // `VADD.F64 D2, D0, D1` — coprocessor eleven. The FPU is present and
    // enabled, so this is a defined instruction the part does not implement:
    // UNDEFINED, not `NOCP`.
    let h = Harness::m4f(&wide(0xee30_1b01));
    h.cpu.step();
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR != 0));
}

// ---------------------------------------------------------------------------
// Memory and the transfers
// ---------------------------------------------------------------------------

#[test]
fn vldr_and_vstr_move_a_word_and_reject_an_unaligned_address() {
    let mut halves = program(&[VLDR_S0_R0, VSTR_S0_R0]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.set_word(0x800, 0x1234_5678);
    h.cpu.set_reg(0, 0x800);
    h.steps(1);
    assert_eq!(h.cpu.s(0), 0x1234_5678);
    h.cpu.set_reg(0, 0x804);
    h.steps(1);
    assert_eq!(h.word(0x804), 0x1234_5678);

    // An extension-register access is never allowed to be unaligned, whatever
    // `CCR.UNALIGN_TRP` says.
    let h = Harness::m4f(&wide(VLDR_S0_R0));
    h.cpu.set_reg(0, 0x802);
    h.cpu.step();
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNALIGNED != 0));
}

#[test]
fn vpush_and_vpop_round_trip_sixteen_registers() {
    let mut halves = program(&[VPUSH_S0_S15, VPOP_S0_S15]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    for k in 0..16u8 {
        h.cpu.set_s(k, 0x1000_0000 + u32::from(k));
    }
    let sp = h.cpu.reg(13);
    h.steps(1);
    assert_eq!(h.cpu.reg(13), sp - 0x40, "sixteen words below the old SP");
    assert_eq!(h.word(sp - 0x40), 0x1000_0000);
    assert_eq!(h.word(sp - 4), 0x1000_000f);
    for k in 0..16u8 {
        h.cpu.set_s(k, 0);
    }
    h.steps(1);
    assert_eq!(h.cpu.reg(13), sp);
    for k in 0..16u8 {
        assert_eq!(h.cpu.s(k), 0x1000_0000 + u32::from(k));
    }
}

// The doubleword data movement. An FPv4-SP-D16 unit has D0-D15 as views of
// S-register pairs, and the instructions that only move bits through them are
// present (module docs of `fpisa`). Encodings are GNU as 2.45 output for
// `-mcpu=cortex-m4 -mfpu=fpv4-sp-d16`, which accepts every one of them.
/// `VLDR D1, [R0]`.
const VLDR_D1_R0: u32 = 0xed90_1b00;
/// `VSTR D1, [R0, #8]`.
const VSTR_D1_R0_8: u32 = 0xed80_1b02;
/// `VPUSH {D8-D15}`.
const VPUSH_D8_D15: u32 = 0xed2d_8b10;
/// `VPOP {D8-D15}`.
const VPOP_D8_D15: u32 = 0xecbd_8b10;
/// `VMOV D2, R2, R3`.
const VMOV_D2_R2_R3: u32 = 0xec43_2b12;
/// `VMOV R4, R5, D2`.
const VMOV_R4_R5_D2: u32 = 0xec55_4b12;
/// `VLDMIA R0!, {D0-D1}`.
const VLDMIA_R0_D0_D1: u32 = 0xecb0_0b04;

#[test]
fn doubleword_loads_and_stores_move_two_singles_on_a_single_precision_part() {
    // GCC copies an eight-byte constant through `d7` on an M4F; an STM32U5 HAL
    // build hit this in `HAL_UART_MspInit` before it was decoded.
    let mut halves = program(&[VLDR_D1_R0, VSTR_D1_R0_8]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.set_word(0x800, 0x1111_1111);
    h.set_word(0x804, 0x2222_2222);
    h.cpu.set_reg(0, 0x800);
    h.steps(1);
    assert_eq!(
        h.cpu.s(2),
        0x1111_1111,
        "D1's low half is S2, the lower address"
    );
    assert_eq!(h.cpu.s(3), 0x2222_2222, "D1's high half is S3");
    h.steps(1);
    assert_eq!(h.word(0x808), 0x1111_1111);
    assert_eq!(h.word(0x80c), 0x2222_2222);
}

#[test]
fn doubleword_lists_and_transfers_map_onto_the_single_precision_file() {
    let mut halves = program(&[
        VPUSH_D8_D15,
        VPOP_D8_D15,
        VMOV_D2_R2_R3,
        VMOV_R4_R5_D2,
        VLDMIA_R0_D0_D1,
    ]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    for k in 16..32u8 {
        h.cpu.set_s(k, 0x5000_0000 + u32::from(k));
    }
    let sp = h.cpu.reg(13);
    h.steps(1);
    assert_eq!(
        h.cpu.reg(13),
        sp - 0x40,
        "eight doublewords are sixteen words"
    );
    assert_eq!(h.word(sp - 0x40), 0x5000_0010, "D8 is S16:S17");
    for k in 16..32u8 {
        h.cpu.set_s(k, 0);
    }
    h.steps(1);
    assert_eq!(h.cpu.reg(13), sp);
    assert_eq!(h.cpu.s(31), 0x5000_001f);

    h.cpu.set_reg(2, 0xaaaa_aaaa);
    h.cpu.set_reg(3, 0xbbbb_bbbb);
    h.steps(2);
    assert_eq!((h.cpu.s(4), h.cpu.s(5)), (0xaaaa_aaaa, 0xbbbb_bbbb));
    assert_eq!((h.cpu.reg(4), h.cpu.reg(5)), (0xaaaa_aaaa, 0xbbbb_bbbb));

    for (k, v) in [0x11u32, 0x22, 0x33, 0x44].iter().enumerate() {
        h.set_word(0x900 + 4 * k as u32, *v);
    }
    h.cpu.set_reg(0, 0x900);
    h.steps(1);
    assert_eq!(
        [h.cpu.s(0), h.cpu.s(1), h.cpu.s(2), h.cpu.s(3)],
        [0x11, 0x22, 0x33, 0x44]
    );
    assert_eq!(h.cpu.reg(0), 0x910, "writeback past four words");
}

#[test]
fn doubleword_moves_disassemble_as_doublewords_and_d16_up_is_undefined() {
    let text = |w: u32| alloc::format!("{}", fpisa::decode((w >> 16) as u16, w as u16).unwrap());
    assert_eq!(text(VLDR_D1_R0), "VLDR d1, [r0]");
    assert_eq!(text(VPUSH_D8_D15), "VPUSH {d8-d15}");
    assert_eq!(text(VMOV_D2_R2_R3), "VMOV d2, r2, r3");
    // `VLDR D16, [R0]` sets the D bit: a register a -D16 unit does not have.
    assert!(fpisa::decode(0xedd0, 0x0b00).is_none());
    // `VLDMIA R0, {D15-D16}` runs off the end of the file.
    assert!(fpisa::decode(0xec90, 0xfb04).is_none());
}

#[test]
fn vmrs_and_vmsr_reach_fpscr_and_the_mode_bits_stick() {
    let mut halves = program(&[VMSR_R0, VMRS_R0]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    // Every writable bit, plus `AHP` and a trap enable, neither of which this
    // core implements: they must read back as zero so a guest can tell.
    h.cpu.set_reg(0, 0xffff_ffff);
    h.steps(2);
    assert_eq!(h.cpu.reg(0), fpscr::WRITABLE);
    assert_eq!(h.cpu.reg(0) & fpscr::AHP, 0, "AHP is RES0 on this core");
}

#[test]
fn vmov_immediate_expands_the_way_the_manual_says() {
    // `VFPExpandImm`, checked against the four values an assembler prints.
    assert_eq!(fp::expand_imm(0x70), 0x3f80_0000, "1.0");
    assert_eq!(fp::expand_imm(0xf0), 0xbf80_0000, "-1.0");
    assert_eq!(fp::expand_imm(0x00), 0x4000_0000, "2.0");
    assert_eq!(fp::expand_imm(0x1f), 0x40f8_0000, "7.75");

    let mut halves = program(&[VMOV_S0_ONE, VMOV_R0_S0]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.steps(2);
    assert_eq!(h.cpu.reg(0), 0x3f80_0000);
}

// ---------------------------------------------------------------------------
// The exception model
// ---------------------------------------------------------------------------

#[test]
fn an_exception_taken_with_fpca_set_pushes_the_extended_frame() {
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.handler(&[PARK]);
    let sp_before = h.cpu.reg(13);
    h.steps(1);
    assert!(
        h.cpu.regs().control & super::sys::control::FPCA != 0,
        "a VFP instruction claims a floating-point context"
    );
    h.steps(1); // the SVC
    assert_eq!(
        sp_before - h.cpu.reg(13),
        exc_return::EXTENDED_FRAME,
        "26 words"
    );
    assert_eq!(
        h.cpu.reg(14) & exc_return::FP_FRAME,
        0,
        "EXC_RETURN[4] clear means the frame carries S0-S15"
    );
    assert_eq!(
        h.cpu.regs().control & super::sys::control::FPCA,
        0,
        "the handler starts with no floating-point context of its own"
    );
}

#[test]
fn without_fpca_the_frame_is_the_plain_eight_words() {
    let h = Harness::m4f(&[SVC0, PARK]);
    h.handler(&[PARK]);
    let sp_before = h.cpu.reg(13);
    h.steps(1);
    assert_eq!(sp_before - h.cpu.reg(13), exc_return::BASIC_FRAME);
    assert_ne!(h.cpu.reg(14) & exc_return::FP_FRAME, 0);
}

#[test]
fn lazy_stacking_reserves_the_frame_but_defers_the_store() {
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.handler(&[PARK]);
    h.cpu.set_reg(0, 0xdead_beef);
    let sp_before = h.cpu.reg(13);
    // Pre-fill the whole frame area with a sentinel, so "the core did not
    // write here" is something the test can actually see.
    for k in 0..26u32 {
        h.set_word(sp_before - exc_return::EXTENDED_FRAME + k * 4, 0x5a5a_5a5a);
    }
    h.steps(2);

    let frame = h.cpu.reg(13);
    assert_eq!(sp_before - frame, exc_return::EXTENDED_FRAME);
    assert!(
        h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT != 0),
        "a push is owed"
    );
    assert_eq!(
        h.cpu.with_sys(|s| s.fpcar),
        frame + exc_return::FP_OFFSET,
        "FPCAR points at the S0 slot"
    );
    assert!(
        h.cpu.with_sys(|s| s.fpccr & fpccr::THREAD != 0),
        "the reservation was made from Thread mode"
    );
    // The eight core words *were* written; the sixteen S slots were not.
    assert_eq!(h.word(frame), 0xdead_beef, "R0");
    for k in 0..16u32 {
        assert_eq!(
            h.word(frame + exc_return::FP_OFFSET + k * 4),
            0x5a5a_5a5a,
            "S{k} was reserved, not written"
        );
    }
}

/// The "ready" bits a reservation records compare the interrupted code's
/// priority with each fault's, as `UpdateFPCCR()` does.
///
/// DDI 0403E.b B1.5.6, `UpdateFPCCR()`: "if ExecutionPriority() > -1 then
/// FPCCR.HFRDY = '1'; else FPCCR.HFRDY = '0'; if SHCSR.BUSFAULTENA == '1' &&
/// ExecutionPriority() > UInt(SHPR1.PRI_5) then FPCCR.BFRDY = '1'; else
/// FPCCR.BFRDY = '0'; if SHCSR.MEMFAULTENA == '1' && ExecutionPriority() >
/// UInt(SHPR1.PRI_4) then FPCCR.MMRDY = '1'; else FPCCR.MMRDY = '0';". The
/// core recorded only whether each fault was *enabled*, and `HFRDY` as "not
/// under `FAULTMASK`" — so it said a BusFault could be pended by code that
/// outranked BusFault, and a HardFault by the HardFault handler itself.
#[test]
fn a_reservation_records_which_faults_the_interrupted_code_could_pend() {
    use super::sys::shcsr;
    let ready = fpccr::HFRDY | fpccr::BFRDY | fpccr::MMRDY;

    // Thread mode under `BASEPRI` 0x20, with BusFault at 0x40 (it cannot
    // preempt) and MemManage at 0x10 (it can).
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.handler(&[PARK]);
    h.cpu.with_sys(|s| {
        s.shcsr |= shcsr::BUSFAULTENA | shcsr::MEMFAULTENA;
        s.priority[5] = 0x40;
        s.priority[4] = 0x10;
    });
    let mut regs = h.cpu.regs();
    regs.basepri = 0x20;
    h.cpu.set_regs(regs);
    h.steps(2);
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    let ccr = h.cpu.with_sys(|s| s.fpccr);
    assert_ne!(ccr & fpccr::LSPACT, 0, "the frame was reserved");
    assert_eq!(
        ccr & ready,
        fpccr::HFRDY | fpccr::MMRDY,
        "HardFault and MemManage could have been pended; BusFault could not"
    );

    // With nothing masked, all three.
    let h = Harness::m4f(&halves);
    h.handler(&[PARK]);
    h.cpu
        .with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA | shcsr::MEMFAULTENA);
    h.steps(2);
    assert_eq!(h.cpu.with_sys(|s| s.fpccr) & ready, ready);

    // In the HardFault handler, preempted by NMI: the execution priority is
    // -1, which is not above -1.
    let h = Harness::m4f(&[0xde00]); // UDF: a HardFault, UsageFault being off
    let mut handler = program(&[VMOV_S0_R0]);
    handler.push(PARK);
    h.handler(&handler);
    h.steps(2);
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    h.cpu.with_sys(|s| s.set_pending(Exception::NMI, true));
    h.steps(1);
    assert_eq!(h.cpu.current_exception(), Exception::NMI);
    let ccr = h.cpu.with_sys(|s| s.fpccr);
    assert_ne!(ccr & fpccr::LSPACT, 0, "the frame was reserved");
    assert_eq!(ccr & ready, 0, "nothing can be pended from HardFault");
}

#[test]
fn the_first_vfp_instruction_in_the_handler_performs_the_deferred_push() {
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    // The handler's first instruction is itself a VFP one, which is the
    // event that has to resolve the reservation.
    h.handler(&program(&[VMOV_S0_R0]));
    h.cpu.set_reg(0, 0x1111_2222);
    let sp_before = h.cpu.reg(13);
    for k in 0..26u32 {
        h.set_word(sp_before - exc_return::EXTENDED_FRAME + k * 4, 0x5a5a_5a5a);
    }
    h.steps(2);
    let frame = h.cpu.reg(13);
    h.cpu.set_reg(0, 0x3333_4444);
    h.steps(1);

    assert!(
        h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT == 0),
        "the debt is paid"
    );
    assert_eq!(
        h.word(frame + exc_return::FP_OFFSET),
        0x1111_2222,
        "S0 as the interrupted code left it, not as the handler set it"
    );
    assert_eq!(h.cpu.s(0), 0x3333_4444, "the handler's own write stands");
    // `FPSCR` lands in the last populated word of the frame.
    assert_ne!(h.word(frame + exc_return::FP_OFFSET + 0x40), 0x5a5a_5a5a);
}

#[test]
fn an_exception_return_with_lspact_still_set_discards_the_reservation() {
    // The handler never touches the FPU, so `S0`-`S15` were never written to
    // the frame and never need reading back — which is the whole point.
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.handler(&[BX_LR]);
    h.cpu.set_reg(0, 0xabcd_0123);
    let sp_before = h.cpu.reg(13);
    h.steps(2);
    let frame = h.cpu.reg(13);
    // Corrupt the (never written) S0 slot: a core that restored it anyway
    // would pick this up, which is exactly the bug to catch.
    h.set_word(frame + exc_return::FP_OFFSET, 0xffff_ffff);
    h.steps(1); // BX LR, the exception return

    assert_eq!(h.cpu.reg(13), sp_before, "the whole 26 words came back");
    assert_eq!(h.cpu.s(0), 0xabcd_0123, "S0 was never disturbed");
    assert!(h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT == 0));
    assert!(
        h.cpu.regs().control & super::sys::control::FPCA != 0,
        "the interrupted context owns a floating-point context again"
    );
}

#[test]
fn eager_stacking_writes_the_registers_at_entry() {
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.handler(&[PARK]);
    // `FPCCR.LSPEN = 0`: the architecture's other configuration, and the one
    // a latency-insensitive system picks for simplicity.
    h.cpu.with_sys(|s| s.fpccr &= !fpccr::LSPEN);
    h.cpu.set_reg(0, 0x0f0f_0f0f);
    h.steps(2);
    let frame = h.cpu.reg(13);
    assert!(h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT == 0));
    assert_eq!(h.word(frame + exc_return::FP_OFFSET), 0x0f0f_0f0f);
}

/// The interrupted code's `FPSCR`: `N` and `C` as a `VCMP` might leave them,
/// two cumulative flags, default NaN and round-toward-plus-infinity — every
/// field different from [`HANDLER_FPSCR`], so a value that leaked either
/// way is visible.
const THREAD_FPSCR: u32 = fpscr::N | fpscr::C | fpscr::DN | (1 << fpscr::RMODE_SHIFT) | 0x11;
/// The `FPDSCR` the tests below give a handler: flush-to-zero, round toward
/// zero, no flags.
const HANDLER_FPSCR: u32 = fpscr::FZ | (3 << fpscr::RMODE_SHIFT);

/// A core that has run `VMSR FPSCR, R0` with [`THREAD_FPSCR`] and
/// `VMOV S0, R0`, and is about to take an `SVC` into `handler`. `FPDSCR` is
/// [`HANDLER_FPSCR`]; `LSPEN` is as given.
fn thread_with_fp_context(handler: &[u16], lazy: bool) -> Harness {
    let mut halves = program(&[VMSR_R0, VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.handler(handler);
    h.cpu.with_sys(|s| {
        s.fpdscr = HANDLER_FPSCR;
        if !lazy {
            s.fpccr &= !fpccr::LSPEN;
        }
    });
    h.cpu.set_reg(0, THREAD_FPSCR);
    h.steps(2);
    assert_eq!(h.cpu.fpscr(), THREAD_FPSCR);
    h
}

/// Exception entry hands the handler no floating-point context, but it does
/// not touch `FPSCR`: `FPDSCR` is loaded by the handler's *first
/// floating-point instruction* (`ExecuteFPCheck`, DDI 0403E.b B1.5.7), after
/// the deferred push. Until then the register file is still the interrupted
/// context's, and under lazy stacking the reserved frame holds nothing — so
/// a core that loaded `FPDSCR` at entry lost the interrupted `FPSCR`
/// outright: a handler that never used the FPU returned to code whose
/// `VCMP` result had become `FPDSCR`'s flags (#206).
#[test]
fn a_handler_that_never_touches_the_fpu_leaves_fpscr_as_it_found_it() {
    for lazy in [true, false] {
        let h = thread_with_fp_context(&[BX_LR], lazy);
        h.steps(1); // the SVC
        assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
        assert_eq!(
            h.cpu.fpscr(),
            THREAD_FPSCR,
            "lazy {lazy}: entry is not the handler's first FP instruction"
        );
        h.steps(1); // BX LR
        assert_eq!(h.cpu.current_exception(), Exception::THREAD);
        assert_eq!(h.cpu.fpscr(), THREAD_FPSCR, "lazy {lazy}");
        assert_eq!(h.cpu.s(0), THREAD_FPSCR, "lazy {lazy}");
    }
}

/// The handler's first floating-point instruction sees `FPDSCR`, the frame
/// gets the interrupted `FPSCR` (by the deferred push, or at entry when
/// `LSPEN` is clear), and the return brings it back.
#[test]
fn fpdscr_is_loaded_by_the_handlers_first_fp_instruction_and_the_frame_carries_the_old_one() {
    for lazy in [true, false] {
        // `VMRS R0, FPSCR`, then clobber S0 and FPSCR (`VMSR FPSCR, R0` with
        // the value just read, plus `Z`) and return.
        let mut handler = program(&[VMRS_R0, VMOV_S0_R0]);
        handler.extend_from_slice(&[0xf040, 0x4080]); // ORR R0, R0, #0x40000000
        handler.extend_from_slice(&program(&[VMSR_R0]));
        handler.push(BX_LR);
        let h = thread_with_fp_context(&handler, lazy);
        h.steps(1); // the SVC
        let frame = h.cpu.reg(13);
        h.steps(1); // VMRS
        assert_eq!(h.cpu.reg(0), HANDLER_FPSCR, "lazy {lazy}: FPDSCR");
        assert_eq!(
            h.word(frame + exc_return::FP_OFFSET + 0x40),
            THREAD_FPSCR,
            "lazy {lazy}: the interrupted context's FPSCR is in the frame"
        );
        assert_eq!(
            h.word(frame + exc_return::FP_OFFSET),
            THREAD_FPSCR,
            "lazy {lazy}: and its S0"
        );
        h.steps(4); // VMOV, ORR, VMSR, BX LR
        assert_eq!(h.cpu.current_exception(), Exception::THREAD);
        assert_eq!(h.cpu.fpscr(), THREAD_FPSCR, "lazy {lazy}");
        assert_eq!(h.cpu.s(0), THREAD_FPSCR, "lazy {lazy}");
    }
}

/// A tail-chained handler is a new `ExceptionTaken` without a new frame, and
/// the reservation the first one did not resolve is still the interrupted
/// code's: the second handler's first floating-point instruction must push
/// the interrupted `FPSCR`, not one already replaced by `FPDSCR`.
#[test]
fn a_tail_chained_handler_that_uses_the_fpu_preserves_the_interrupted_fpscr() {
    // Thread: VMSR, VMOV, SVC. SVCall: BX LR, with PendSV pended meanwhile,
    // so it tail-chains. PendSV: VMRS R0, FPSCR; VMOV S0, R0; BX LR.
    let mut halves = program(&[VMSR_R0, VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    h.cpu.with_sys(|s| s.fpdscr = HANDLER_FPSCR);
    let mut pendsv = program(&[VMRS_R0, VMOV_S0_R0]);
    pendsv.push(BX_LR);
    h.handler(&pendsv);
    // SVCall's vector goes to a lone `BX LR` placed after PendSV's handler.
    let svc_handler = HANDLER + 0x40;
    h.ram
        .write_at(u64::from(svc_handler), &BX_LR.to_le_bytes())
        .unwrap();
    h.set_word(11 * 4, svc_handler | 1);
    h.cpu.set_reg(0, THREAD_FPSCR);
    h.steps(3); // VMSR, VMOV, SVC
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    h.cpu.with_sys(|s| s.set_pending(Exception::PEND_SV, true));
    h.steps(1); // BX LR: tail-chains
    assert_eq!(h.cpu.current_exception(), Exception::PEND_SV);
    assert!(h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT != 0));
    h.steps(1); // VMRS
    assert_eq!(h.cpu.reg(0), HANDLER_FPSCR);
    h.steps(2); // VMOV, BX LR
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.fpscr(), THREAD_FPSCR);
    assert_eq!(h.cpu.s(0), THREAD_FPSCR);
}

/// A fault on the deferred push is reported as one: `BFSR.LSPERR` with no
/// fault address, as the Security Extension's path already reported it,
/// not the `PRECISERR` and `BFAR` of an ordinary store by the instruction
/// that triggered the push (DDI 0403E.b B3.2.16).
#[test]
fn a_refused_deferred_push_is_lsperr() {
    let h = thread_with_fp_context(&program(&[VMOV_S0_R0]), true);
    // BusFault enabled, and above SVCall so it can preempt the handler.
    h.cpu.with_sys(|s| {
        s.shcsr |= super::sys::shcsr::BUSFAULTENA;
        s.priority[usize::from(Exception::SVCALL.0)] = 0x80;
    });
    h.steps(1); // the SVC
    assert!(h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT != 0));
    // Point the reservation at nothing: the handler may write `FPCAR`.
    h.cpu.with_sys(|s| s.fpcar = 0x8000_0000);
    h.steps(1); // VMOV: the push faults
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    let cfsr = h.cpu.with_sys(|s| s.cfsr);
    assert_eq!(
        cfsr & 0xff00,
        fsr::BF_LSPERR,
        "LSPERR alone, BFAR not valid"
    );
}

#[test]
fn the_whole_frame_round_trips_through_a_handler_that_uses_the_fpu() {
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(SVC0);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    // The handler clobbers S0 and returns.
    let mut handler = program(&[VMOV_S0_R0]);
    handler.push(BX_LR);
    h.handler(&handler);
    h.cpu.set_reg(0, 0x1357_9bdf);
    h.steps(2);
    h.cpu.set_reg(0, 0);
    h.steps(2); // the handler's VMOV, then the return
    assert_eq!(
        h.cpu.s(0),
        0x1357_9bdf,
        "the interrupted context's S0 came back"
    );
}

#[test]
fn an_exception_return_naming_an_fp_frame_faults_on_a_part_with_no_fpu() {
    // A stray `EXC_RETURN` with bit 4 clear is not something a Cortex-M4
    // without the option can ever have produced.
    let h = Harness::new(Config::CORTEX_M4, &[SVC0, BX_LR, PARK]);
    h.handler(&[BX_LR]);
    h.steps(1);
    h.cpu.set_reg(14, exc_return::THREAD_MSP_FP);
    h.steps(1);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_INVPC != 0));
}

// ---------------------------------------------------------------------------
// Snapshots
// ---------------------------------------------------------------------------

/// Save one core's whole device chunk.
fn snapshot(h: &Harness) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", super::CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer
            .chunk("cpu", super::CLASS.name, super::CLASS.version)
            .unwrap();
        Device::save(h.cpu.as_ref(), &mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

#[test]
fn fp_state_is_part_of_the_snapshot() {
    let mut halves = program(&[VMOV_S0_R0]);
    halves.push(PARK);
    let h = Harness::m4f(&halves);
    for k in 0..32u8 {
        h.cpu.set_s(k, 0xc0de_0000 + u32::from(k));
    }
    h.cpu
        .set_fpscr(fpscr::DN | fpscr::FZ | (2 << fpscr::RMODE_SHIFT));
    h.cpu.with_sys(|s| {
        s.fpccr |= fpccr::LSPACT;
        s.fpcar = 0x2000_0120;
        s.fpdscr = 3 << fpscr::RMODE_SHIFT;
    });

    let bytes = snapshot(&h);

    let fresh = Harness::m4f(&[PARK]);
    let reader = StateReader::new(&bytes).unwrap();
    let migrations = Migrations::new();
    let chunk = reader
        .load("cpu", super::CLASS.name, super::CLASS.version, &migrations)
        .unwrap();
    Device::load(fresh.cpu.as_ref(), &mut chunk.reader()).unwrap();

    for k in 0..32u8 {
        assert_eq!(fresh.cpu.s(k), 0xc0de_0000 + u32::from(k));
    }
    assert_eq!(fresh.cpu.fpscr(), h.cpu.fpscr());
    assert_eq!(fresh.cpu.with_sys(|s| s.fpccr), h.cpu.with_sys(|s| s.fpccr));
    assert_eq!(fresh.cpu.with_sys(|s| s.fpcar), 0x2000_0120);
    assert_eq!(fresh.cpu.with_sys(|s| s.fpdscr), 3 << fpscr::RMODE_SHIFT);
}

#[test]
fn a_part_without_the_unit_writes_the_same_snapshot_it_always_did() {
    // The floating-point block is written only where there is one, so a
    // Cortex-M3 or an FPU-less M4 keeps the chunk layout version 1 of this
    // class has always produced.
    let plain = Harness::new(Config::CORTEX_M4, &[PARK]);
    let withfp = Harness::new(Config::CORTEX_M4F, &[PARK]);
    // Three system words plus thirty-three register words.
    assert_eq!(
        snapshot(&withfp).len() - snapshot(&plain).len(),
        (3 + 33) * 4
    );
}

// ---------------------------------------------------------------------------
// Decode and disassembly
// ---------------------------------------------------------------------------

/// Disassemble one wide encoding.
fn disasm(encoding: u32) -> String {
    let [hw1, hw2] = wide(encoding);
    format!("{}", decode(hw1, hw2))
}

#[test]
fn the_decoder_and_the_disassembler_agree_because_they_are_one_description() {
    assert_eq!(disasm(VADD_S2_S0_S1), "VADD.F32 s2, s0, s1");
    assert_eq!(disasm(VSUB_S2_S0_S1), "VSUB.F32 s2, s0, s1");
    assert_eq!(disasm(VMUL_S2_S0_S1), "VMUL.F32 s2, s0, s1");
    assert_eq!(disasm(VDIV_S2_S0_S1), "VDIV.F32 s2, s0, s1");
    assert_eq!(disasm(VMLA_S2_S0_S1), "VMLA.F32 s2, s0, s1");
    assert_eq!(disasm(VFMA_S2_S0_S1), "VFMA.F32 s2, s0, s1");
    assert_eq!(disasm(0xeeb1_0ac0), "VSQRT.F32 s0, s0");
    assert_eq!(disasm(0xeeb0_0ac0), "VABS.F32 s0, s0");
    assert_eq!(disasm(0xeeb1_0a40), "VNEG.F32 s0, s0");
    assert_eq!(disasm(VCMP_S0_S1), "VCMP.F32 s0, s1");
    assert_eq!(disasm(0xeeb5_0a40), "VCMP.F32 s0, #0.0");
    assert_eq!(disasm(0xeeb5_0ac0), "VCMPE.F32 s0, #0.0");
    assert_eq!(disasm(VCVT_S32_S2_S0), "VCVT.S32.F32 s2, s0");
    assert_eq!(disasm(0xeeb8_0ac0), "VCVT.F32.S32 s0, s0");
    assert_eq!(disasm(VMOV_S0_R0), "VMOV s0, r0");
    assert_eq!(disasm(VMOV_R0_S2), "VMOV r0, s2");
    assert_eq!(disasm(VMRS_APSR), "VMRS APSR_nzcv, FPSCR");
    assert_eq!(disasm(VMSR_R0), "VMSR FPSCR, r0");
    assert_eq!(disasm(VLDR_S0_R0), "VLDR s0, [r0]");
    assert_eq!(disasm(VSTR_S0_R0), "VSTR s0, [r0]");
    assert_eq!(disasm(VPUSH_S0_S15), "VPUSH {s0-s15}");
    assert_eq!(disasm(VPOP_S0_S15), "VPOP {s0-s15}");
    assert_eq!(disasm(VMAXNM_S2_S0_S1), "VMAXNM.F32 s2, s0, s1");
    assert_eq!(disasm(0xfebd_0ac0), "VCVTN.S32.F32 s0, s0");
    assert_eq!(disasm(0xfeb8_0a40), "VRINTA.F32 s0, s0");
    assert_eq!(disasm(0xfeb9_0a40), "VRINTN.F32 s0, s0");
    assert_eq!(disasm(0xfe00_0a00), "VSELEQ.F32 s0, s0, s0");
    assert_eq!(disasm(0xfe10_0a00), "VSELVS.F32 s0, s0, s0");
    assert_eq!(disasm(0xfe20_0a00), "VSELGE.F32 s0, s0, s0");
    assert_eq!(disasm(0xfe30_0a00), "VSELGT.F32 s0, s0, s0");
}

#[test]
fn the_odd_register_halves_land_in_the_right_place() {
    // `Vd:D`, `Vn:N` and `Vm:M` each put the *low* bit of a single-precision
    // number in a separate field, and putting it back the wrong way round is
    // the classic transcription slip. `VADD.F32 s3, s5, s7`.
    assert_eq!(disasm(0xee72_1aa3), "VADD.F32 s3, s5, s7");
    // `VLDR s1, [r2, #8]` — the `D` bit is bit 22 here too, and the immediate
    // is scaled by four.
    assert_eq!(disasm(0xedd2_0a02), "VLDR s1, [r2, #8]");
    assert_eq!(disasm(0xed12_0a02), "VLDR s0, [r2, #-8]");
}

#[test]
fn a_coprocessor_encoding_the_fpu_does_not_claim_stays_a_coprocessor_encoding() {
    // Coprocessor fourteen, which nothing here implements.
    assert!(matches!(
        decode(0xee00, 0x0e10),
        Insn::Coproc { cp: 14, .. }
    ));
    // Coprocessor eleven is the double-precision half of the FPU, and decodes
    // whatever the part: whether it then runs is the configuration's call
    // (`FpInsn::needs_dp`), as it is for the FPv5 group.
    assert!(matches!(
        decode(0xee30, 0x1b01),
        Insn::Fp(f) if f.needs_dp()
    ));
}

#[test]
fn every_decoded_form_prints_something_and_nothing_panics() {
    // A sweep of the three encoding windows: no panic, and anything that
    // decodes must also disassemble. This is the cheap version of a fuzz
    // target, and `fuzz/` has the other one.
    let mut decoded = 0u32;
    for hw1 in [0xee00u16, 0xeeb0, 0xec00, 0xed00, 0xfe00] {
        for low in 0..0x1000u16 {
            for hw1 in [hw1, hw1 | 0x00f0] {
                let hw2 = (low << 4) | 0x000a;
                if let Some(fp) = fpisa::decode(hw1, hw2) {
                    decoded += 1;
                    let text = format!("{fp}");
                    assert!(!text.is_empty());
                }
            }
        }
    }
    assert!(decoded > 1000, "the sweep decoded {decoded} encodings");
}

// ---------------------------------------------------------------------------
// The ledger
// ---------------------------------------------------------------------------

/// Which operation a ledger row names.
#[derive(Debug, Clone, Copy)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    /// `FPMulAdd(a, b, c)` — the addend first, as Arm spells it.
    MulAdd(u32),
    MaxNum,
    MinNum,
    ToSigned,
    ToUnsigned,
    FromSigned,
    RoundInt,
    HalfToSingle,
    SingleToHalf,
}

/// One row: an operation, its operands, the `FPSCR` mode bits it runs under,
/// and the result and cumulative flags it must produce.
struct Row {
    op: Op,
    a: u32,
    b: u32,
    mode: u32,
    result: u32,
    flags: u32,
}

const fn row(op: Op, a: u32, b: u32, mode: u32, result: u32, flags: u32) -> Row {
    Row {
        op,
        a,
        b,
        mode,
        result,
        flags,
    }
}

/// Rounding-mode shorthand for the table.
const RN: u32 = 0;
/// Toward `+∞`.
const RP: u32 = 1 << fpscr::RMODE_SHIFT;
/// Toward `−∞`.
const RM: u32 = 2 << fpscr::RMODE_SHIFT;
/// Toward zero.
const RZ: u32 = 3 << fpscr::RMODE_SHIFT;

/// The ledger.
///
/// Every expected value is IEEE 754-2019 §5's result for the operation at
/// binary32, with DDI 0403E A7.7's Arm-specific choices where IEEE leaves one
/// open — which NaN survives, what an out-of-range conversion gives, when
/// underflow is signalled. Nothing here was produced by running this code:
/// the point of a ledger is that it is written down independently and then
/// checked.
static LEDGER: &[Row] = &[
    // --- exact arithmetic --------------------------------------------------
    row(Op::Add, 0x3fc0_0000, 0x4010_0000, RN, 0x4070_0000, 0),
    row(Op::Sub, 0x4070_0000, 0x4010_0000, RN, 0x3fc0_0000, 0),
    row(Op::Mul, 0x4000_0000, 0x4040_0000, RN, 0x40c0_0000, 0),
    row(Op::Div, 0x40e0_0000, 0x4000_0000, RN, 0x4060_0000, 0),
    row(Op::Sqrt, 0x4110_0000, 0, RN, 0x4040_0000, 0),
    // --- the four rounding directions on 1/3 -------------------------------
    row(
        Op::Div,
        0x3f80_0000,
        0x4040_0000,
        RN,
        0x3eaa_aaab,
        fpscr::IXC,
    ),
    row(
        Op::Div,
        0x3f80_0000,
        0x4040_0000,
        RP,
        0x3eaa_aaab,
        fpscr::IXC,
    ),
    row(
        Op::Div,
        0x3f80_0000,
        0x4040_0000,
        RM,
        0x3eaa_aaaa,
        fpscr::IXC,
    ),
    row(
        Op::Div,
        0x3f80_0000,
        0x4040_0000,
        RZ,
        0x3eaa_aaaa,
        fpscr::IXC,
    ),
    // --- the exceptional cases ---------------------------------------------
    // 1/0 is division by zero, not invalid, and gives a correctly signed
    // infinity (IEEE 754-2019 §7.3).
    row(
        Op::Div,
        0x3f80_0000,
        0x0000_0000,
        RN,
        0x7f80_0000,
        fpscr::DZC,
    ),
    row(
        Op::Div,
        0xbf80_0000,
        0x0000_0000,
        RN,
        0xff80_0000,
        fpscr::DZC,
    ),
    // 0/0 and inf-inf are invalid and give the default NaN.
    row(
        Op::Div,
        0x0000_0000,
        0x0000_0000,
        RN,
        0x7fc0_0000,
        fpscr::IOC,
    ),
    row(
        Op::Sub,
        0x7f80_0000,
        0x7f80_0000,
        RN,
        0x7fc0_0000,
        fpscr::IOC,
    ),
    // sqrt of a negative is invalid; sqrt(-0) is -0 and raises nothing.
    row(Op::Sqrt, 0xbf80_0000, 0, RN, 0x7fc0_0000, fpscr::IOC),
    row(Op::Sqrt, 0x8000_0000, 0, RN, 0x8000_0000, 0),
    // Overflow to infinity under round-to-nearest, and to the largest finite
    // magnitude under round-toward-zero — both with overflow and inexact.
    row(
        Op::Mul,
        0x7f7f_ffff,
        0x4000_0000,
        RN,
        0x7f80_0000,
        fpscr::OFC | fpscr::IXC,
    ),
    row(
        Op::Mul,
        0x7f7f_ffff,
        0x4000_0000,
        RZ,
        0x7f7f_ffff,
        fpscr::OFC | fpscr::IXC,
    ),
    // Gradual underflow: the smallest normal halved is the largest subnormal
    // *exactly*, so nothing is raised at all. `UFC` is set for a result that
    // is tiny **and** inexact, not for one that is merely tiny (DDI 0403E
    // A2.5.4), and a core that raised it here would be over-reporting.
    row(Op::Mul, 0x0080_0000, 0x3f00_0000, RN, 0x0040_0000, 0),
    // Tiny *and* inexact: `2^-126 × (0.5 + 2^-24)` is `2^-127 + 2^-150`,
    // which is below the smallest normal and half an ulp past a subnormal,
    // so it rounds to even and both flags fire.
    row(
        Op::Mul,
        0x0080_0000,
        0x3f00_0001,
        RN,
        0x0040_0000,
        fpscr::UFC | fpscr::IXC,
    ),
    // --- NaN propagation ---------------------------------------------------
    // A signaling NaN is quietened and propagated, with invalid raised.
    row(
        Op::Add,
        0x7fa0_0000,
        0x3f80_0000,
        RN,
        0x7fe0_0000,
        fpscr::IOC,
    ),
    // A quiet NaN propagates untouched and raises nothing.
    row(Op::Add, 0x7fc0_1234, 0x3f80_0000, RN, 0x7fc0_1234, 0),
    // With two NaNs the signaling one wins, whichever operand it is.
    row(
        Op::Add,
        0x7fc0_1234,
        0x7fa0_5678,
        RN,
        0x7fe0_5678,
        fpscr::IOC,
    ),
    // --- FPMulAdd's two Arm-specific rules ---------------------------------
    // The addend is searched for a NaN first: with a quiet NaN in the addend
    // and a signaling one in op1, the *signaling* one still wins, because the
    // search is by kind and then by position.
    row(
        Op::MulAdd(0x3f80_0000),
        0x7fa0_00ff,
        0x3f80_0000,
        RN,
        0x7fe0_00ff,
        fpscr::IOC,
    ),
    // A quiet-NaN addend with an `inf * 0` product gives the *default* NaN,
    // not the addend: the propagation is overridden.
    row(
        Op::MulAdd(0x7fc0_abcd),
        0x7f80_0000,
        0x0000_0000,
        RN,
        0x7fc0_0000,
        fpscr::IOC,
    ),
    // Under FZ even a quiet-NaN result records the other operand's
    // replacement by zero. Infinity times that zero also raises invalid.
    row(
        Op::MulAdd(0x7fc0_abcd),
        0,
        1,
        fpscr::FZ,
        0x7fc0_abcd,
        fpscr::IDC,
    ),
    row(
        Op::MulAdd(0x7fc0_abcd),
        0x7f80_0000,
        1,
        fpscr::FZ,
        0x7fc0_0000,
        fpscr::IDC | fpscr::IOC,
    ),
    // The ordinary fused case: one rounding over the whole product.
    row(
        Op::MulAdd(0xbf80_0002),
        0x3f80_0001,
        0x3f80_0001,
        RN,
        0x2880_0000,
        0,
    ),
    // --- min/max -----------------------------------------------------------
    // A quiet NaN loses to a number; a signaling one does not, and raises.
    row(Op::MaxNum, 0x7fc0_0000, 0x3f80_0000, RN, 0x3f80_0000, 0),
    row(Op::MinNum, 0x7fc0_0000, 0x3f80_0000, RN, 0x3f80_0000, 0),
    row(
        Op::MaxNum,
        0x7fa0_0000,
        0x3f80_0000,
        RN,
        0x7fe0_0000,
        fpscr::IOC,
    ),
    // -0 is less than +0 for both.
    row(Op::MinNum, 0x8000_0000, 0x0000_0000, RN, 0x8000_0000, 0),
    row(Op::MaxNum, 0x8000_0000, 0x0000_0000, RN, 0x0000_0000, 0),
    // --- integer conversion ------------------------------------------------
    row(Op::ToSigned, 0x4060_0000, 0, RZ, 3, fpscr::IXC),
    row(Op::ToSigned, 0xc060_0000, 0, RZ, (-3i32) as u32, fpscr::IXC),
    row(Op::ToSigned, 0x4060_0000, 0, RN, 4, fpscr::IXC),
    row(Op::ToSigned, 0x40a0_0000, 0, RN, 5, 0),
    // Out of range saturates; a NaN gives zero. Both are invalid.
    row(Op::ToSigned, 0x7f80_0000, 0, RZ, 0x7fff_ffff, fpscr::IOC),
    row(Op::ToSigned, 0xff80_0000, 0, RZ, 0x8000_0000, fpscr::IOC),
    row(Op::ToSigned, 0x7fc0_0000, 0, RZ, 0, fpscr::IOC),
    row(Op::ToUnsigned, 0xbf80_0000, 0, RZ, 0, fpscr::IOC),
    row(Op::ToUnsigned, 0x4f80_0000, 0, RZ, 0xffff_ffff, fpscr::IOC),
    // 2^31 exactly: representable unsigned, out of range signed.
    row(Op::ToUnsigned, 0x4f00_0000, 0, RZ, 0x8000_0000, 0),
    row(Op::ToSigned, 0x4f00_0000, 0, RZ, 0x7fff_ffff, fpscr::IOC),
    // Integer to float, with the rounding a 24-bit significand forces.
    row(Op::FromSigned, 1, 0, RN, 0x3f80_0000, 0),
    // `2^24 - 1` needs exactly twenty-four significand bits, which binary32
    // has, so it converts exactly; `2^24 + 1` needs twenty-five and does not.
    row(Op::FromSigned, 0x00ff_ffff, 0, RN, 0x4b7f_ffff, 0),
    row(Op::FromSigned, 0x0100_0001, 0, RN, 0x4b80_0000, fpscr::IXC),
    row(Op::FromSigned, 0x8000_0000, 0, RN, 0xcf00_0000, 0),
    // --- round to integral -------------------------------------------------
    row(Op::RoundInt, 0x3fc0_0000, 0, RN, 0x4000_0000, 0),
    row(Op::RoundInt, 0x4020_0000, 0, RN, 0x4000_0000, 0),
    row(Op::RoundInt, 0x3fc0_0000, 0, RZ, 0x3f80_0000, 0),
    row(Op::RoundInt, 0x3fc0_0000, 0, RM, 0x3f80_0000, 0),
    row(Op::RoundInt, 0x3fc0_0000, 0, RP, 0x4000_0000, 0),
    // --- half precision ----------------------------------------------------
    row(Op::HalfToSingle, 0x3c00, 0, RN, 0x3f80_0000, 0),
    row(Op::HalfToSingle, 0x0001, 0, RN, 0x3380_0000, 0),
    row(Op::HalfToSingle, 0x7c00, 0, RN, 0x7f80_0000, 0),
    row(Op::SingleToHalf, 0x3f80_0000, 0, RN, 0x3c00, 0),
    // 3.125 has four significant fraction bits, so it survives the narrowing
    // exactly; π does not, and rounds to nearest.
    row(Op::SingleToHalf, 0x4048_0000, 0, RN, 0x4240, 0),
    row(Op::SingleToHalf, 0x4049_0fdb, 0, RN, 0x4248, fpscr::IXC),
    // Too large for a half: overflow to infinity, with inexact.
    row(
        Op::SingleToHalf,
        0x7f00_0000,
        0,
        RN,
        0x7c00,
        fpscr::OFC | fpscr::IXC,
    ),
];

#[test]
fn the_ledger_holds() {
    for (i, r) in LEDGER.iter().enumerate() {
        let env = fp::env(r.mode);
        let (value, flags) = match r.op {
            Op::Add => fp::add(r.a, r.b, env),
            Op::Sub => fp::sub(r.a, r.b, env),
            Op::Mul => fp::mul(r.a, r.b, env),
            Op::Div => fp::div(r.a, r.b, env),
            Op::Sqrt => fp::sqrt(r.a, env),
            Op::MulAdd(addend) => fp::mul_add(addend, r.a, r.b, env),
            Op::MaxNum => fp::max_min_num(r.a, r.b, false, env),
            Op::MinNum => fp::max_min_num(r.a, r.b, true, env),
            Op::ToSigned => fp::to_fixed(r.a, 32, false, 0, env),
            Op::ToUnsigned => fp::to_fixed(r.a, 32, true, 0, env),
            Op::FromSigned => fp::from_fixed(r.a, 32, false, 0, env),
            Op::RoundInt => fp::round_int(r.a, env, false),
            Op::HalfToSingle => fp::half_to_single(r.a as u16, env),
            Op::SingleToHalf => {
                let (v, f) = fp::single_to_half(r.a, env);
                (u32::from(v), f)
            }
        };
        let mut cumulative = 0u32;
        fp::accumulate(&mut cumulative, flags);
        assert_eq!(
            (value, cumulative),
            (r.result, r.flags),
            "ledger row {i}: {:?} of {:08x}, {:08x} at mode {:08x}",
            r.op,
            r.a,
            r.b,
            r.mode
        );
    }
}

#[test]
fn the_ledger_runs_through_the_interpreter_too() {
    // The table above exercises the wrapper; this runs the two-operand half
    // of it through real instructions, so an encoding that reached the wrong
    // helper cannot hide behind a correct helper.
    for (i, r) in LEDGER.iter().enumerate() {
        let op = match r.op {
            Op::Add => VADD_S2_S0_S1,
            Op::Sub => VSUB_S2_S0_S1,
            Op::Mul => VMUL_S2_S0_S1,
            Op::Div => VDIV_S2_S0_S1,
            _ => continue,
        };
        let (value, fpscr_after) = compute(Config::CORTEX_M4F, r.a, r.b, r.mode, &[op]);
        assert_eq!(value, r.result, "ledger row {i} through the interpreter");
        assert_eq!(
            fpscr_after & fpscr::CUMULATIVE,
            r.flags,
            "ledger row {i}: cumulative flags"
        );
    }
}

// ---------------------------------------------------------------------------
// Differential against the A64 core's wrapper
// ---------------------------------------------------------------------------

/// A corpus of interesting single-precision bit patterns.
///
/// Not random: the values that separate two transcriptions of the same
/// pseudocode are the boundaries — zeros of both signs, the smallest and
/// largest subnormal, the smallest and largest normal, both infinities, and
/// both kinds of NaN with a payload.
#[cfg(feature = "cpu-arm-a64")]
const CORPUS: &[u32] = &[
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x807f_ffff,
    0x0080_0000,
    0x7f7f_ffff,
    0x3f80_0000,
    0xbf80_0000,
    0x4000_0000,
    0x3f80_0001,
    0x4049_0fdb,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_1234,
    0x7fa0_5678,
    0xffc0_0001,
];

#[test]
#[cfg(feature = "cpu-arm-a64")]
fn the_arm_rules_agree_with_the_a64_core_which_transcribed_them_separately() {
    use crate::a64::fp as a64;

    // `FPSCR` and `FPCR` put `RMode`, `FZ` and `DN` in the same places, which
    // is not a coincidence: `FPSCR` is the AArch32 view of the same register.
    for mode in [0, RP, RM, RZ, fpscr::FZ, fpscr::DN, fpscr::FZ | fpscr::DN] {
        let ours = fp::env(mode);
        let theirs = a64::env(u64::from(mode), a64::Prec::Single);
        assert_eq!(ours, theirs, "the environments differ at mode {mode:08x}");

        for &a in CORPUS {
            let (v, f) = fp::sqrt(a, ours);
            let (v2, f2) = a64::sqrt(a64::Prec::Single, u64::from(a), theirs);
            assert_eq!((u64::from(v), f), (v2, f2), "VSQRT {a:08x} at {mode:08x}");

            let (v, f) = fp::round_int(a, ours, false);
            let (v2, f2) = a64::round_int(a64::Prec::Single, u64::from(a), theirs, false);
            assert_eq!((u64::from(v), f), (v2, f2), "VRINT {a:08x} at {mode:08x}");

            for &b in CORPUS {
                for (name, ours_r, theirs_r) in [
                    (
                        "VADD",
                        fp::add(a, b, ours),
                        a64::add(a64::Prec::Single, u64::from(a), u64::from(b), theirs),
                    ),
                    (
                        "VMUL",
                        fp::mul(a, b, ours),
                        a64::mul(a64::Prec::Single, u64::from(a), u64::from(b), theirs),
                    ),
                    (
                        "VDIV",
                        fp::div(a, b, ours),
                        a64::div(a64::Prec::Single, u64::from(a), u64::from(b), theirs),
                    ),
                    (
                        "VMAXNM",
                        fp::max_min_num(a, b, false, ours),
                        a64::max_min_num(
                            a64::Prec::Single,
                            u64::from(a),
                            u64::from(b),
                            false,
                            theirs,
                        ),
                    ),
                    (
                        "VMINNM",
                        fp::max_min_num(a, b, true, ours),
                        a64::max_min_num(
                            a64::Prec::Single,
                            u64::from(a),
                            u64::from(b),
                            true,
                            theirs,
                        ),
                    ),
                ] {
                    assert_eq!(
                        (u64::from(ours_r.0), ours_r.1),
                        theirs_r,
                        "{name} {a:08x}, {b:08x} at mode {mode:08x}"
                    );
                }

                // `FPMulAdd`, where the operand order and the `inf * 0`
                // override live. A third operand from the corpus would make
                // this cubic, so the addend rotates through it instead.
                for &c in &[0x3f80_0000u32, 0x7fc0_abcd, 0x7fa0_0001, 0x0000_0000] {
                    let (v, f) = fp::mul_add(c, a, b, ours);
                    let (v2, f2) = a64::mul_add(
                        a64::Prec::Single,
                        u64::from(c),
                        u64::from(a),
                        u64::from(b),
                        theirs,
                    );
                    assert_eq!(
                        (u64::from(v), f),
                        (v2, f2),
                        "VFMA {c:08x} + {a:08x} * {b:08x} at mode {mode:08x}"
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(feature = "cpu-arm-a64")]
fn the_four_way_compare_agrees_with_the_a64_cores() {
    use crate::a64::fp as a64;
    for &a in CORPUS {
        for &b in CORPUS {
            for signal_all in [false, true] {
                let env = fp::env(0);
                let (nzcv, flags) = fp::compare(a, b, signal_all, env);
                let (their_nzcv, their_flags) = a64::compare(
                    a64::Prec::Single,
                    u64::from(a),
                    u64::from(b),
                    signal_all,
                    a64::env(0, a64::Prec::Single),
                );
                // `FPSCR`'s flags are in bits 31:28, the same order `Nzcv`
                // uses; the A64 type spells them as four booleans.
                let mut expected = 0u32;
                if their_nzcv.n() {
                    expected |= fpscr::N;
                }
                if their_nzcv.z() {
                    expected |= fpscr::Z;
                }
                if their_nzcv.c() {
                    expected |= fpscr::C;
                }
                if their_nzcv.v() {
                    expected |= fpscr::V;
                }
                assert_eq!(
                    (nzcv, flags),
                    (expected, their_flags),
                    "VCMP{} {a:08x}, {b:08x}",
                    if signal_all { "E" } else { "" }
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Housekeeping
// ---------------------------------------------------------------------------

#[test]
fn the_environment_maps_every_fpscr_mode_bit() {
    assert_eq!(fp::rounding(0), Round::TiesEven);
    assert_eq!(fp::rounding(RP), Round::TowardPositive);
    assert_eq!(fp::rounding(RM), Round::TowardNegative);
    assert_eq!(fp::rounding(RZ), Round::TowardZero);
    assert_eq!(fp::env(0), Env::ARM);
    assert_eq!(fp::env(fpscr::DN).nan, Env::ARM_DEFAULT_NAN.nan);
    assert!(fp::env(fpscr::FZ).flush_outputs);
    assert!(fp::env(fpscr::FZ).subnormal_inputs.reports());
}

/// A result `FPSCR.FZ` flushed sets `UFC` and not `IXC`.
///
/// DDI 0403E.b, A2.5 pseudocode, `FPRound`: "// Deal with flush-to-zero. if
/// fpscr_val<24> == '1' && N != 16 && exponent < minimum_exp then result =
/// FPZero(sign, N); FPSCR.UFC = '1'; // Flush-to-zero never generates a
/// trapped exception else ..." — the rounding, and the `IXC` it would set, are
/// in the `else`.
#[test]
fn a_flushed_result_sets_ufc_alone() {
    let fz = fp::env(fpscr::FZ);
    let min = f32::MIN_POSITIVE.to_bits();
    let third = 0.3f32.to_bits();
    for (what, (v, f)) in [
        ("an exact product", fp::mul(min, 0.5f32.to_bits(), fz)),
        ("an inexact one", fp::mul(min, third, fz)),
        ("a quotient", fp::div(min, 3.0f32.to_bits(), fz)),
        ("a fused product", fp::mul_add(0, min, third, fz)),
    ] {
        assert_eq!(v, 0, "{what}: flushed to zero");
        let mut value = 0u32;
        fp::accumulate(&mut value, f);
        assert_eq!(value, fpscr::UFC, "{what}");
    }
    // Without `FZ` the inexact product is a subnormal and says both.
    let (_, f) = fp::mul(min, third, fp::env(0));
    assert_eq!(f, Flags::UNDERFLOW | Flags::INEXACT);
}

#[test]
fn the_flags_reach_fpscr_in_the_architectures_order() {
    let mut v = 0u32;
    fp::accumulate(&mut v, Flags::INVALID);
    assert_eq!(v, fpscr::IOC);
    fp::accumulate(&mut v, Flags::DIV_BY_ZERO);
    assert_eq!(v, fpscr::IOC | fpscr::DZC);
    fp::accumulate(&mut v, Flags::OVERFLOW | Flags::UNDERFLOW | Flags::INEXACT);
    assert_eq!(v, fpscr::CUMULATIVE & !fpscr::IDC);
    fp::accumulate(&mut v, Flags::DENORMAL);
    assert_eq!(v, fpscr::CUMULATIVE);
}

#[test]
fn a_config_without_the_unit_reports_none() {
    assert_eq!(Config::CORTEX_M4.ext.fp, FpUnit::None);
    assert_eq!(Config::CORTEX_M4F.ext.fp, FpUnit::V4Sp);
    assert_eq!(Config::CORTEX_M7F.ext.fp, FpUnit::V5Sp);
    assert!(!FpUnit::V4Sp.has_v5());
    assert!(FpUnit::V5Sp.has_v5());
    assert_eq!(FpUnit::None.mvfr(), [0; 3]);
}

#[test]
fn the_part_property_selects_the_unit() {
    use rsemu_core::props::{Props, Value};
    let props = Props::new().with("part", Value::from("cortex-m4f"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().ext.fp, FpUnit::V4Sp);

    // `fp = false` models the same silicon with the option left out.
    let props = Props::new()
        .with("part", Value::from("cortex-m7f"))
        .with("fp", Value::from(false));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().ext.fp, FpUnit::None);
}

#[test]
fn a_fixed_point_vcvt_with_more_fraction_bits_than_bits_is_no_instruction() {
    // `VCVT.S16.F32 s12, s12, #fbits` with `imm5` at thirty-one: sixteen
    // minus thirty-one fraction bits, UNPREDICTABLE, and refused rather than
    // computed — the subtraction used to overflow, a panic in a debug build.
    assert_eq!(fpisa::decode(0xeebe, 0x6a6f), None);
    assert!(matches!(decode(0xeebe, 0x6a6f), Insn::Coproc { .. }));
    // The largest in range, `imm5` sixteen, is zero fraction bits.
    assert!(matches!(
        fpisa::decode(0xeebe, 0x6a48),
        Some(fpisa::FpInsn::CvtFixed { frac: 0, .. })
    ));
}

// ---------------------------------------------------------------------------
// Double precision: FPv5-DP-D16, the Cortex-M7 unit an STM32H7 has
// ---------------------------------------------------------------------------
//
// Every encoding below is `llvm-mc -triple=thumbv7em -mattr=+fp-armv8d16
// --show-encoding` output, and every expected value is IEEE 754-2019 worked
// by hand (with a host `f64` only where round-to-nearest makes it the same
// number, to keep the expectations readable — the implementation never
// sees one).

/// `VMOV D0, R0, R1`.
const VMOV_D0_R0_R1: u32 = 0xec41_0b10;
/// `VMOV D1, R2, R3`.
const VMOV_D1_R2_R3: u32 = 0xec43_2b11;
/// `VMOV D2, R4, R5`.
const VMOV_D2_R4_R5: u32 = 0xec45_4b12;
/// `VMOV R0, R1, D2`.
const VMOV_R0_R1_D2: u32 = 0xec51_0b12;
/// `VADD.F64 D2, D0, D1`.
const VADD_D2_D0_D1: u32 = 0xee30_2b01;
/// `VSUB.F64 D2, D0, D1`.
const VSUB_D2_D0_D1: u32 = 0xee30_2b41;
/// `VMUL.F64 D2, D0, D1`.
const VMUL_D2_D0_D1: u32 = 0xee20_2b01;
/// `VDIV.F64 D2, D0, D1`.
const VDIV_D2_D0_D1: u32 = 0xee80_2b01;
/// `VMLA.F64 D2, D0, D1`.
const VMLA_D2_D0_D1: u32 = 0xee00_2b01;
/// `VFMA.F64 D2, D0, D1`.
const VFMA_D2_D0_D1: u32 = 0xeea0_2b01;
/// `VNMUL.F64 D2, D0, D1`.
const VNMUL_D2_D0_D1: u32 = 0xee20_2b41;
/// `VSQRT.F64 D2, D0`.
const VSQRT_D2_D0: u32 = 0xeeb1_2bc0;
/// `VNEG.F64 D2, D0`.
const VNEG_D2_D0: u32 = 0xeeb1_2b40;
/// `VABS.F64 D2, D0`.
const VABS_D2_D0: u32 = 0xeeb0_2bc0;
/// `VMOV.F64 D2, D0`.
const VMOV_D2_D0: u32 = 0xeeb0_2b40;
/// `VCMP.F64 D0, D1`.
const VCMP_D0_D1: u32 = 0xeeb4_0b41;
/// `VCMPE.F64 D0, D1`.
const VCMPE_D0_D1: u32 = 0xeeb4_0bc1;
/// `VCMP.F64 D0, #0.0`.
const VCMP_D0_ZERO: u32 = 0xeeb5_0b40;
/// `VCVT.F32.F64 S4, D0`.
const VCVT_S4_D0: u32 = 0xeeb7_2bc0;
/// `VCVT.F64.F32 D2, S0`.
const VCVT_D2_S0: u32 = 0xeeb7_2ac0;
/// `VCVT.S32.F64 S4, D0` — round toward zero.
const VCVT_S32_S4_D0: u32 = 0xeebd_2bc0;
/// `VCVTR.S32.F64 S4, D0` — the `FPSCR` mode.
const VCVTR_S32_S4_D0: u32 = 0xeebd_2b40;
/// `VCVT.U32.F64 S4, D0`.
const VCVT_U32_S4_D0: u32 = 0xeebc_2bc0;
/// `VCVT.F64.S32 D2, S0`.
const VCVT_D2_S32_S0: u32 = 0xeeb8_2bc0;
/// `VCVT.F64.U32 D2, S0`.
const VCVT_D2_U32_S0: u32 = 0xeeb8_2b40;
/// `VCVT.S16.F64 D0, D0, #4`.
const VCVT_S16_D0_4: u32 = 0xeebe_0b46;
/// `VCVT.F64.S16 D0, D0, #4`.
const VCVT_D0_S16_4: u32 = 0xeeba_0b46;
/// `VCVT.U32.F64 D0, D0, #8`.
const VCVT_U32_D0_8: u32 = 0xeebf_0bcc;
/// `VRINTA.F64 D2, D0`.
const VRINTA_D2_D0: u32 = 0xfeb8_2b40;
/// `VRINTM.F64 D2, D0`.
const VRINTM_D2_D0: u32 = 0xfebb_2b40;
/// `VRINTX.F64 D2, D0`.
const VRINTX_D2_D0: u32 = 0xeeb7_2b40;
/// `VRINTR.F64 D2, D0`.
const VRINTR_D2_D0: u32 = 0xeeb6_2b40;
/// `VRINTZ.F64 D2, D0`.
const VRINTZ_D2_D0: u32 = 0xeeb6_2bc0;
/// `VCVTA.S32.F64 S4, D0`.
const VCVTA_S4_D0: u32 = 0xfebc_2bc0;
/// `VCVTM.S32.F64 S4, D0`.
const VCVTM_S4_D0: u32 = 0xfebf_2bc0;
/// `VSELEQ.F64 D2, D0, D1`.
const VSELEQ_D2_D0_D1: u32 = 0xfe00_2b01;
/// `VMAXNM.F64 D2, D0, D1`.
const VMAXNM_D2_D0_D1: u32 = 0xfe80_2b01;
/// `VMINNM.F64 D2, D0, D1`.
const VMINNM_D2_D0_D1: u32 = 0xfe80_2b41;
/// `VMOV.F64 D2, #1.0`.
const VMOV_D2_ONE: u32 = 0xeeb7_2b00;
/// `VMOV.F64 D2, #-0.125`.
const VMOV_D2_MINUS_EIGHTH: u32 = 0xeebc_2b00;
/// `VMOV.32 D2[1], R0`.
const VMOV_D2_1_R0: u32 = 0xee22_0b10;
/// `VMOV.32 R0, D0[1]`.
const VMOV_R0_D0_1: u32 = 0xee30_0b10;

/// `+1.0`.
const ONE: u64 = 0x3ff0_0000_0000_0000;
/// The default NaN at double precision.
const DNAN: u64 = 0x7ff8_0000_0000_0000;

/// Host `f64` bits, for the round-to-nearest expectations only.
fn dbl(v: f64) -> u64 {
    v.to_bits()
}

/// A Cortex-M7 with the double-precision unit, coprocessor enabled.
fn m7fd(code: &[u16]) -> Harness {
    let h = Harness::new(Config::CORTEX_M7FD, code);
    h.enable_fp();
    h
}

/// Run `body` on a Cortex-M7 with FPv5-DP-D16, with `D0 = a`, `D1 = b`,
/// `D2 = c` and `FPSCR = mode` beforehand, and answer `D2` and `FPSCR`'s
/// flags afterwards. `D2`'s low half is `S4`, where the conversions to a single or
/// an integer leave their result.
fn compute64(a: u64, b: u64, c: u64, mode: u32, body: &[u32]) -> (u64, u32) {
    let mut words = alloc::vec![VMSR_R0, VMOV_D0_R0_R1, VMOV_D1_R2_R3, VMOV_D2_R4_R5];
    words.extend_from_slice(body);
    words.push(VMOV_R0_R1_D2);
    let mut halves = program(&words);
    halves.push(PARK);
    let h = m7fd(&halves);
    h.enable_usage_fault();
    h.cpu.set_reg(0, mode);
    h.steps(1);
    for (n, v) in [a, b, c].into_iter().enumerate() {
        h.cpu.set_reg(2 * n as u8, v as u32);
        h.cpu.set_reg(2 * n as u8 + 1, (v >> 32) as u32);
    }
    h.steps(4 + body.len());
    assert_eq!(h.cpu.xpsr() & 0x1ff, 0, "no fault: still in Thread mode");
    let d2 = u64::from(h.cpu.reg(0)) | (u64::from(h.cpu.reg(1)) << 32);
    // The mode bits went in as `mode`; what comes out is what the
    // instructions wrote — the condition flags and the cumulative bits.
    (d2, h.cpu.fpscr() & (fpscr::FLAGS | fpscr::CUMULATIVE))
}

/// [`compute64`] with no third operand and round-to-nearest.
fn op64(a: u64, b: u64, body: &[u32]) -> (u64, u32) {
    compute64(a, b, 0, 0, body)
}

#[test]
fn double_precision_encodings_decode_as_the_assembler_writes_them() {
    // `llvm-mc --show-encoding` for each, in this core's spelling.
    let table: &[(u32, &str)] = &[
        (0xee38_8b07, "VADD.F64 d8, d8, d7"),
        (0xee32_1b43, "VSUB.F64 d1, d2, d3"),
        (0xee2e_fb0d, "VMUL.F64 d15, d14, d13"),
        (0xee81_0b02, "VDIV.F64 d0, d1, d2"),
        (0xeeb1_4b45, "VNEG.F64 d4, d5"),
        (0xeeb0_6bc7, "VABS.F64 d6, d7"),
        (0xeeb1_8bc9, "VSQRT.F64 d8, d9"),
        (0xeea2_1b03, "VFMA.F64 d1, d2, d3"),
        (0xeea2_1b43, "VFMS.F64 d1, d2, d3"),
        (0xee92_1b43, "VFNMA.F64 d1, d2, d3"),
        (0xee92_1b03, "VFNMS.F64 d1, d2, d3"),
        (0xee02_1b03, "VMLA.F64 d1, d2, d3"),
        (0xee02_1b43, "VMLS.F64 d1, d2, d3"),
        (0xee12_1b43, "VNMLA.F64 d1, d2, d3"),
        (0xee12_1b03, "VNMLS.F64 d1, d2, d3"),
        (0xee22_1b43, "VNMUL.F64 d1, d2, d3"),
        (0xeeb4_1b42, "VCMP.F64 d1, d2"),
        (0xeeb4_1bc2, "VCMPE.F64 d1, d2"),
        (0xeeb5_3b40, "VCMP.F64 d3, #0.0"),
        (0xeeb5_3bc0, "VCMPE.F64 d3, #0.0"),
        (0xeeb8_2b04, "VMOV.F64 d2, #0xc004000000000000"),
        (0xeeb7_2b00, "VMOV.F64 d2, #0x3ff0000000000000"),
        (0xeeb0_3b44, "VMOV.F64 d3, d4"),
        (0xeeb7_0ae0, "VCVT.F64.F32 d0, s1"),
        (0xeef7_0bc2, "VCVT.F32.F64 s1, d2"),
        (0xeefd_1bc4, "VCVT.S32.F64 s3, d4"),
        (0xeefc_1bc4, "VCVT.U32.F64 s3, d4"),
        (0xeefd_1b44, "VCVTR.S32.F64 s3, d4"),
        (0xeefc_1b44, "VCVTR.U32.F64 s3, d4"),
        (0xeeb8_5be3, "VCVT.F64.S32 d5, s7"),
        (0xeeb8_5b63, "VCVT.F64.U32 d5, s7"),
        (0xeebe_6b66, "VCVT.S16.F64 d6, d6, #3"),
        (0xeebf_6bc6, "VCVT.U32.F64 d6, d6, #20"),
        (0xeeba_6be0, "VCVT.F64.S32 d6, d6, #31"),
        (0xeebb_6b67, "VCVT.F64.U16 d6, d6, #1"),
        (0xeeb6_1b42, "VRINTR.F64 d1, d2"),
        (0xeeb6_1bc2, "VRINTZ.F64 d1, d2"),
        (0xeeb7_1b42, "VRINTX.F64 d1, d2"),
        (0xfeb8_1b42, "VRINTA.F64 d1, d2"),
        (0xfeb9_1b42, "VRINTN.F64 d1, d2"),
        (0xfeba_1b42, "VRINTP.F64 d1, d2"),
        (0xfebb_1b42, "VRINTM.F64 d1, d2"),
        (0xfefc_0bc2, "VCVTA.S32.F64 s1, d2"),
        (0xfefd_0b42, "VCVTN.U32.F64 s1, d2"),
        (0xfefe_0bc2, "VCVTP.S32.F64 s1, d2"),
        (0xfeff_0b42, "VCVTM.U32.F64 s1, d2"),
        (0xfe02_1b03, "VSELEQ.F64 d1, d2, d3"),
        (0xfe12_1b03, "VSELVS.F64 d1, d2, d3"),
        (0xfe22_1b03, "VSELGE.F64 d1, d2, d3"),
        (0xfe32_1b03, "VSELGT.F64 d1, d2, d3"),
        (0xfe82_1b03, "VMAXNM.F64 d1, d2, d3"),
        (0xfe82_1b43, "VMINNM.F64 d1, d2, d3"),
    ];
    for &(encoding, text) in table {
        assert_eq!(disasm(encoding), text, "{encoding:#010x}");
        let [hw1, hw2] = wide(encoding);
        let insn = fpisa::decode(hw1, hw2).unwrap();
        assert!(insn.needs_dp(), "{text} is double-precision arithmetic");
    }
    // The scalar moves are data movement, which a single-precision unit has
    // too: `D3[1]` is `S7`, `D15[1]` is `S31`.
    for (encoding, text) in [
        (0xee23_4b10u32, "VMOV.32 d3[1], r4"),
        (0xee16_5b10, "VMOV.32 r5, d6[0]"),
        (0xee2f_4b10, "VMOV.32 d15[1], r4"),
        (0xee3f_5b10, "VMOV.32 r5, d15[1]"),
    ] {
        assert_eq!(disasm(encoding), text, "{encoding:#010x}");
        let [hw1, hw2] = wide(encoding);
        assert!(!fpisa::decode(hw1, hw2).unwrap().needs_dp(), "{text}");
    }
    assert!(matches!(
        fpisa::decode(0xee23, 0x4b10),
        Some(fpisa::FpInsn::MovCore {
            to_fp: true,
            rt: 4,
            n: 7,
            scalar: true
        })
    ));
}

#[test]
fn a_double_register_above_d15_is_undefined() {
    // `VADD.F64 d8, d8, d7` with the top bit of each register number set in
    // turn — `D`, `N`, `M` — names D24 or D23, which a `-D16` unit does not
    // have. So does a scalar `VMOV` to D16 and up.
    let [hw1, hw2] = wide(0xee38_8b07);
    assert!(fpisa::decode(hw1, hw2).is_some());
    assert_eq!(fpisa::decode(hw1 | 0x40, hw2), None, "D");
    assert_eq!(fpisa::decode(hw1, hw2 | 0x80), None, "N");
    assert_eq!(fpisa::decode(hw1, hw2 | 0x20), None, "M");
    assert_eq!(fpisa::decode(0xee23, 0x4b90), None, "VMOV.32 d19[1], r4");
    // `VCVT.F32.F64 s1, d2`: the `D` bit is the low bit of the *single*
    // destination here, so setting it is `s1`, not D18.
    assert_eq!(disasm(0xeef7_0bc2), "VCVT.F32.F64 s1, d2");
    // The half-precision conversions have no `.F64` form on ARMv7-M.
    assert_eq!(fpisa::decode(0xeeb2, 0x0b40), None);
}

#[test]
fn double_precision_is_undefined_on_both_single_precision_parts() {
    // On an FPv4-SP and an FPv5-SP part alike: a defined instruction the
    // part does not implement, so UNDEFINSTR, not `NOCP`.
    for cfg in [Config::CORTEX_M4F, Config::CORTEX_M7F] {
        for encoding in [VADD_D2_D0_D1, VCVT_D2_S0, VMOV_D2_ONE, VSELEQ_D2_D0_D1] {
            let h = Harness::new(cfg, &wide(encoding));
            h.enable_fp();
            h.enable_usage_fault();
            h.cpu.step();
            assert_eq!(h.cpu.xpsr() & 0x1ff, u32::from(Exception::USAGE_FAULT.0));
            assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR != 0));
            assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP == 0));
        }
    }
    // The scalar move is not arithmetic and works on a single-precision
    // part: `VMOV.32 D2[1], R0` is `S5`.
    let mut halves = program(&[VMOV_D2_1_R0]);
    halves.push(PARK);
    let h = Harness::m7f(&halves);
    h.cpu.set_reg(0, 0x1234_5678);
    h.cpu.step();
    assert_eq!(h.cpu.s(5), 0x1234_5678);
}

#[test]
fn a_disabled_coprocessor_is_nocp_for_double_precision_too() {
    let h = Harness::new(Config::CORTEX_M7FD, &wide(VADD_D2_D0_D1));
    h.enable_usage_fault();
    h.cpu.step();
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP != 0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR == 0));
}

#[test]
fn the_feature_registers_name_the_double_precision_part() {
    // Cortex-M7 TRM, the FPU's `MVFR0`–`MVFR2`: `D_Precision` (bits 11:8) is
    // two with the double-precision unit and zero without it.
    let h = Harness::new(Config::CORTEX_M7FD, &[PARK]);
    let read = |addr| h.cpu.with_sys(|s| s.read_word(addr, false));
    assert_eq!(read(0xe000_ef40), Some(0x1011_0221), "MVFR0");
    assert_eq!(read(0xe000_ef44), Some(0x1200_0011), "MVFR1");
    assert_eq!(read(0xe000_ef48), Some(0x0000_0040), "MVFR2");
    let h = Harness::new(Config::CORTEX_M7F, &[PARK]);
    let read = |addr| h.cpu.with_sys(|s| s.read_word(addr, false));
    assert_eq!(read(0xe000_ef40), Some(0x1011_0021), "MVFR0, single only");

    // And through `VMRS`, as firmware reads them.
    let mut halves = program(&[0xeef7_0a10, 0xeef6_1a10, 0xeef5_2a10]);
    halves.push(PARK);
    let h = m7fd(&halves);
    h.steps(3);
    assert_eq!(
        [h.cpu.reg(0), h.cpu.reg(1), h.cpu.reg(2)],
        FpUnit::V5Dp.mvfr()
    );
    assert!(FpUnit::V5Dp.has_v5() && FpUnit::V5Dp.has_dp());
    assert!(!FpUnit::V5Sp.has_dp() && !FpUnit::V4Sp.has_dp());
}

#[test]
fn the_part_property_selects_the_double_precision_unit() {
    use rsemu_core::props::{Props, Value};
    let props = Props::new().with("part", Value::from("cortex-m7fd"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().ext.fp, FpUnit::V5Dp);
    assert_eq!(cpu.config().cpuid, Config::CORTEX_M7.cpuid);
    let props = Props::new().with("part", Value::from("cortex-m7f"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().ext.fp, FpUnit::V5Sp, "cortex-m7f stays single");
    let props = Props::new()
        .with("part", Value::from("cortex-m7fd"))
        .with("fp", Value::from(false));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().ext.fp, FpUnit::None);
}

#[test]
fn the_issue_s_vadd_f64_runs() {
    // `vadd.f64 d8, d8, d7` (ee38 8b07), the instruction MicroPython built
    // `-mfpu=fpv5-d16` faulted on, with `d8`/`d7` loaded by `VLDR` as there.
    let mut halves = program(&[
        0xed90_8b00, // vldr d8, [r0]
        0xed90_7b02, // vldr d7, [r0, #8]
        0xee38_8b07, // vadd.f64 d8, d8, d7
    ]);
    halves.push(PARK);
    let h = m7fd(&halves);
    h.enable_usage_fault();
    h.set_word(0x800, 0);
    h.set_word(0x804, 0x3ff8_0000); // 1.5
    h.set_word(0x808, 0);
    h.set_word(0x80c, 0x4004_0000); // 2.5
    h.cpu.set_reg(0, 0x800);
    h.steps(3);
    assert_eq!(h.cpu.xpsr() & 0x1ff, 0, "no UsageFault");
    assert_eq!((h.cpu.s(16), h.cpu.s(17)), (0, 0x4010_0000), "d8 = 4.0");
}

#[test]
fn double_precision_arithmetic_produces_the_ieee_results() {
    let (a, b) = (dbl(1.5), dbl(2.25));
    assert_eq!(op64(a, b, &[VADD_D2_D0_D1]), (dbl(3.75), 0));
    assert_eq!(op64(a, b, &[VSUB_D2_D0_D1]), (dbl(-0.75), 0));
    assert_eq!(op64(a, b, &[VMUL_D2_D0_D1]), (dbl(3.375), 0));
    assert_eq!(op64(dbl(3.375), b, &[VDIV_D2_D0_D1]), (a, 0));
    assert_eq!(op64(a, b, &[VNMUL_D2_D0_D1]), (dbl(-3.375), 0));
    assert_eq!(op64(dbl(2.0), 0, &[VSQRT_D2_D0]).0, 0x3ff6_a09e_667f_3bcd);
    assert_eq!(op64(dbl(2.0), 0, &[VSQRT_D2_D0]).1, fpscr::IXC);
    // The exceptional cases, one cumulative bit each.
    assert_eq!(
        op64(ONE, 0, &[VDIV_D2_D0_D1]),
        (0x7ff0_0000_0000_0000, fpscr::DZC)
    );
    assert_eq!(op64(0, 0, &[VDIV_D2_D0_D1]), (DNAN, fpscr::IOC));
    assert_eq!(
        op64(dbl(-1.0), 0, &[VSQRT_D2_D0]),
        (DNAN, fpscr::IOC),
        "the square root of a negative number"
    );
    assert_eq!(
        op64(0x7fef_ffff_ffff_ffff, dbl(2.0), &[VMUL_D2_D0_D1]),
        (0x7ff0_0000_0000_0000, fpscr::OFC | fpscr::IXC),
        "the largest finite double, doubled"
    );
    // The smallest normal halved is exact as a subnormal: no underflow,
    // because underflow is tininess *and* inexactness without `FZ`.
    assert_eq!(
        op64(0x0010_0000_0000_0000, dbl(0.5), &[VMUL_D2_D0_D1]),
        (0x0008_0000_0000_0000, 0)
    );
    // `VMOV`, `VNEG` and `VABS` are bit operations: a signaling NaN stays
    // signaling and nothing is raised.
    let snan = 0x7ff0_0000_0000_0001u64;
    assert_eq!(op64(snan, 0, &[VMOV_D2_D0]), (snan, 0));
    assert_eq!(op64(snan, 0, &[VNEG_D2_D0]), (snan | 1 << 63, 0));
    assert_eq!(op64(snan | 1 << 63, 0, &[VABS_D2_D0]), (snan, 0));
    // `VMOV.F64` immediate is `VFPExpandImm` at double precision.
    assert_eq!(op64(0, 0, &[VMOV_D2_ONE]).0, ONE);
    assert_eq!(op64(0, 0, &[VMOV_D2_MINUS_EIGHTH]).0, 0xbfc0_0000_0000_0000);
}

#[test]
fn double_precision_rounds_in_every_fpscr_mode() {
    // 1/3: ties-to-even, toward minus infinity and toward zero all truncate
    // the binary expansion here; toward plus infinity rounds up. Its
    // negation separates toward-minus from toward-zero.
    let third =
        |a: u64, mode: u32| compute64(a, dbl(3.0), 0, mode << fpscr::RMODE_SHIFT, &[VDIV_D2_D0_D1]);
    assert_eq!(third(ONE, 0b00), (0x3fd5_5555_5555_5555, fpscr::IXC));
    assert_eq!(third(ONE, 0b01), (0x3fd5_5555_5555_5556, fpscr::IXC));
    assert_eq!(third(ONE, 0b10), (0x3fd5_5555_5555_5555, fpscr::IXC));
    assert_eq!(third(ONE, 0b11), (0x3fd5_5555_5555_5555, fpscr::IXC));
    let minus_one = dbl(-1.0);
    assert_eq!(third(minus_one, 0b10).0, 0xbfd5_5555_5555_5556);
    assert_eq!(third(minus_one, 0b11).0, 0xbfd5_5555_5555_5555);
    // Overflow in a directed mode stops at the largest finite value when the
    // direction is toward zero.
    let max = 0x7fef_ffff_ffff_ffffu64;
    let (v, f) = compute64(max, dbl(2.0), 0, RZ, &[VMUL_D2_D0_D1]);
    assert_eq!((v, f), (max, fpscr::OFC | fpscr::IXC));
}

#[test]
fn a_chained_double_multiply_accumulate_rounds_twice_and_a_fused_one_does_not() {
    // (1 + 2^-52)^2 = 1 + 2^-51 + 2^-104. `VMLA` rounds the product to
    // 1 + 2^-51 first, which the addend cancels exactly; `VFMA` keeps the
    // 2^-104.
    let a = 0x3ff0_0000_0000_0001u64;
    let addend = 0xbff0_0000_0000_0002u64; // -(1 + 2^-51)
    assert_eq!(compute64(a, a, addend, 0, &[VMLA_D2_D0_D1]).0, 0);
    assert_eq!(
        compute64(a, a, addend, 0, &[VFMA_D2_D0_D1]).0,
        0x3970_0000_0000_0000,
        "2^-104"
    );
}

#[test]
fn flush_to_zero_and_default_nan_apply_to_doubles() {
    let tiny = 1u64; // the smallest positive subnormal double
    // `FZ` clear: used exactly. Set: a zero of the same sign, with `IDC`.
    assert_eq!(compute64(tiny, ONE, 0, 0, &[VMUL_D2_D0_D1]), (tiny, 0));
    assert_eq!(
        compute64(tiny, ONE, 0, fpscr::FZ, &[VMUL_D2_D0_D1]),
        (0, fpscr::IDC)
    );
    assert_eq!(
        compute64(tiny | 1 << 63, ONE, 0, fpscr::FZ, &[VMUL_D2_D0_D1]).0,
        1 << 63
    );
    // A result below the normal range is flushed too, raising `UFC` alone.
    assert_eq!(
        compute64(
            0x0010_0000_0000_0000,
            dbl(0.5),
            0,
            fpscr::FZ,
            &[VMUL_D2_D0_D1]
        ),
        (0, fpscr::UFC)
    );
    // Under `FZ` a subnormal compares equal to zero.
    let (_, f) = compute64(tiny, 0, 0, fpscr::FZ, &[VCMP_D0_ZERO, VMRS_APSR]);
    assert_eq!(f >> 28, 0b0110, "equal");

    // `DN` clear propagates the payload, quietened; set, the default NaN.
    let qnan = 0x7ff8_0000_0000_1234u64;
    let snan = 0x7ff0_0000_0000_1234u64;
    assert_eq!(compute64(qnan, ONE, 0, 0, &[VADD_D2_D0_D1]), (qnan, 0));
    assert_eq!(
        compute64(ONE, snan, 0, 0, &[VADD_D2_D0_D1]),
        (qnan, fpscr::IOC)
    );
    assert_eq!(
        compute64(qnan, ONE, 0, fpscr::DN, &[VADD_D2_D0_D1]),
        (DNAN, 0)
    );
    // A signaling NaN wins over a quiet one, whichever operand it is.
    assert_eq!(
        compute64(qnan | 0x55, snan, 0, 0, &[VADD_D2_D0_D1]),
        (qnan, fpscr::IOC)
    );
}

#[test]
fn double_vcmp_is_four_way_and_vcmpe_signals_on_a_quiet_nan() {
    let run = |a: u64, b: u64, op: u32| {
        let (_, f) = compute64(a, b, 0, 0, &[op]);
        (f >> 28, f & fpscr::CUMULATIVE)
    };
    assert_eq!(run(ONE, dbl(2.0), VCMP_D0_D1), (0b1000, 0));
    assert_eq!(run(ONE, ONE, VCMP_D0_D1), (0b0110, 0));
    assert_eq!(run(dbl(2.0), ONE, VCMP_D0_D1), (0b0010, 0));
    assert_eq!(run(DNAN, ONE, VCMP_D0_D1), (0b0011, 0));
    assert_eq!(run(DNAN, ONE, VCMPE_D0_D1), (0b0011, fpscr::IOC));
    assert_eq!(
        run(0x7ff0_0000_0000_0001, ONE, VCMP_D0_D1),
        (0b0011, fpscr::IOC),
        "a signaling NaN raises invalid even for VCMP"
    );
    assert_eq!(run(1 << 63, 0, VCMP_D0_ZERO), (0b0110, 0), "-0 == +0");
}

#[test]
fn the_precision_conversions_round_and_raise_as_fpscr_says() {
    // Single to double is exact: 0.1f widened.
    let (v, f) = compute64(0x3dcc_cccd, 0, 0, 0, &[VCVT_D2_S0]);
    assert_eq!((v, f), (0x3fb9_9999_a000_0000, 0));
    // A signaling single NaN comes back quiet, payload shifted up 29 bits.
    let (v, f) = compute64(0x7f80_0001, 0, 0, 0, &[VCVT_D2_S0]);
    assert_eq!((v, f), (0x7ff8_0000_2000_0000, fpscr::IOC));
    // A subnormal single under `FZ` is flushed on the way in.
    let (v, f) = compute64(0x0000_0001, 0, 0, fpscr::FZ, &[VCVT_D2_S0]);
    assert_eq!((v, f), (0, fpscr::IDC));

    // Double to single rounds: 0.1 is just above 0x3dcccccc.
    let narrow = |a: u64, mode: u32| {
        let (v, f) = compute64(a, 0, 0, mode, &[VCVT_S4_D0]);
        (v as u32, f)
    };
    let tenth = dbl(0.1);
    assert_eq!(narrow(tenth, RN), (0x3dcc_cccd, fpscr::IXC));
    assert_eq!(narrow(tenth, RZ), (0x3dcc_cccc, fpscr::IXC));
    assert_eq!(narrow(tenth, RM), (0x3dcc_cccc, fpscr::IXC));
    assert_eq!(narrow(tenth, RP), (0x3dcc_cccd, fpscr::IXC));
    // Out of the single range: infinity, overflow and inexact.
    assert_eq!(
        narrow(dbl(1e300), RN),
        (0x7f80_0000, fpscr::OFC | fpscr::IXC)
    );
    // Below it: zero, underflow and inexact; under `FZ`, `UFC` alone.
    assert_eq!(narrow(dbl(1e-300), RN), (0, fpscr::UFC | fpscr::IXC));
    assert_eq!(narrow(dbl(1e-300), fpscr::FZ), (0, fpscr::UFC));
    // `DN` replaces a NaN being narrowed.
    assert_eq!(narrow(0x7ff8_0000_2000_0000, fpscr::DN).0, 0x7fc0_0000);
    assert_eq!(narrow(0x7ff8_0000_2000_0000, 0).0, 0x7fc0_0001);
}

#[test]
fn double_to_integer_conversions_saturate_and_round_as_the_manual_says() {
    let int = |a: u64, mode: u32, op: u32| {
        let (v, f) = compute64(a, 0, 0, mode, &[op]);
        (v as u32, f & fpscr::CUMULATIVE)
    };
    let m25 = dbl(-2.5);
    // `VCVT` truncates whatever the mode; `VCVTR` uses it.
    assert_eq!(int(m25, RP, VCVT_S32_S4_D0), (-2i32 as u32, fpscr::IXC));
    assert_eq!(int(m25, RN, VCVTR_S32_S4_D0), (-2i32 as u32, fpscr::IXC));
    assert_eq!(int(m25, RM, VCVTR_S32_S4_D0), (-3i32 as u32, fpscr::IXC));
    // Out of range saturates with invalid alone; a NaN is zero.
    assert_eq!(int(dbl(3e9), RN, VCVT_S32_S4_D0), (0x7fff_ffff, fpscr::IOC));
    assert_eq!(int(dbl(3e9), RN, VCVT_U32_S4_D0), (3_000_000_000, 0));
    assert_eq!(int(dbl(-1.0), RN, VCVT_U32_S4_D0), (0, fpscr::IOC));
    assert_eq!(int(DNAN, RN, VCVT_S32_S4_D0), (0, fpscr::IOC));
    // The explicit-mode forms ignore `FPSCR.RMode`.
    assert_eq!(int(m25, RZ, VCVTA_S4_D0), (-3i32 as u32, fpscr::IXC));
    assert_eq!(int(dbl(2.5), RP, VCVTM_S4_D0), (2, fpscr::IXC));

    // Integer to double is exact for every 32-bit value.
    let from = |s0: u32, op: u32| compute64(u64::from(s0), 0, 0, 0, &[op]);
    assert_eq!(
        from(-7i32 as u32, VCVT_D2_S32_S0),
        (0xc01c_0000_0000_0000, 0)
    );
    assert_eq!(
        from(u32::MAX, VCVT_D2_U32_S0),
        (0x41ef_ffff_ffe0_0000, 0),
        "4294967295.0"
    );
}

#[test]
fn double_fixed_point_conversions_extend_into_the_whole_register() {
    // `VCVT.S16.F64 d0, d0, #4` of -1.5 is -24, written sign-extended to
    // sixty-four bits (`D[d] = SignExtend(result, 64)`); converting back
    // reads the low sixteen bits.
    let mut halves = program(&[
        VMOV_D0_R0_R1,
        VCVT_S16_D0_4,
        0xec51_0b10, // vmov r0, r1, d0
        VCVT_D0_S16_4,
        0xec53_2b10, // vmov r2, r3, d0
        VMOV_D0_R0_R1,
    ]);
    halves.push(PARK);
    let h = m7fd(&halves);
    let m15 = dbl(-1.5);
    h.cpu.set_reg(0, m15 as u32);
    h.cpu.set_reg(1, (m15 >> 32) as u32);
    h.steps(5);
    assert_eq!((h.cpu.reg(0), h.cpu.reg(1)), (0xffff_ffe8, 0xffff_ffff));
    assert_eq!(
        u64::from(h.cpu.reg(2)) | u64::from(h.cpu.reg(3)) << 32,
        m15,
        "and back"
    );
    // `VCVT.U32.F64 d0, d0, #8` of 1.5 is 384, zero-extended, exact.
    let mut halves = program(&[VMOV_D0_R0_R1, VCVT_U32_D0_8, 0xec51_0b10]);
    halves.push(PARK);
    let h = m7fd(&halves);
    let v = dbl(1.5);
    h.cpu.set_reg(0, v as u32);
    h.cpu.set_reg(1, (v >> 32) as u32);
    h.steps(3);
    assert_eq!((h.cpu.reg(0), h.cpu.reg(1)), (384, 0));
    assert_eq!(h.cpu.fpscr() & fpscr::CUMULATIVE, 0);
}

#[test]
fn double_round_to_integral_honours_each_mode_and_only_vrintx_is_inexact() {
    let r = |a: f64, mode: u32, op: u32| {
        let (v, f) = compute64(dbl(a), 0, 0, mode, &[op]);
        (v, f & fpscr::CUMULATIVE)
    };
    assert_eq!(r(2.5, RN, VRINTA_D2_D0), (dbl(3.0), 0), "ties away");
    assert_eq!(r(2.5, RP, VRINTM_D2_D0), (dbl(2.0), 0), "toward -inf");
    assert_eq!(r(2.5, RN, VRINTR_D2_D0), (dbl(2.0), 0), "ties even, exact");
    assert_eq!(r(2.5, RN, VRINTX_D2_D0), (dbl(2.0), fpscr::IXC));
    assert_eq!(r(2.5, RP, VRINTX_D2_D0), (dbl(3.0), fpscr::IXC));
    assert_eq!(r(-2.5, RP, VRINTZ_D2_D0), (dbl(-2.0), 0));
    // A value already integral, and one too large to have a fraction.
    assert_eq!(r(4.0, RN, VRINTX_D2_D0), (dbl(4.0), 0));
    assert_eq!(r(1e300, RN, VRINTX_D2_D0), (dbl(1e300), 0));
}

#[test]
fn double_vsel_and_vmaxnm_pick_whole_doublewords() {
    // `VSELEQ` reads `APSR.Z`, set here by a `VCMP.F64` and moved over.
    let (a, b) = (0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64);
    let (v, _) = compute64(a, a, 0, 0, &[VCMP_D0_D1, VMRS_APSR, VSELEQ_D2_D0_D1]);
    assert_eq!(v, a, "equal: Dn");
    let (v, _) = compute64(a, b, 0, 0, &[VCMP_D0_D1, VMRS_APSR, VSELEQ_D2_D0_D1]);
    assert_eq!(v, b, "unequal: Dm");
    // A quiet NaN loses to a number in either position; a signaling one is
    // invalid and propagates.
    assert_eq!(op64(DNAN, ONE, &[VMAXNM_D2_D0_D1]), (ONE, 0));
    assert_eq!(op64(ONE, DNAN, &[VMINNM_D2_D0_D1]), (ONE, 0));
    assert_eq!(op64(dbl(-0.0), 0, &[VMAXNM_D2_D0_D1]), (0, 0), "+0 > -0");
    assert_eq!(
        op64(0x7ff0_0000_0000_0001, ONE, &[VMAXNM_D2_D0_D1]),
        (0x7ff8_0000_0000_0001, fpscr::IOC)
    );
}

#[test]
fn scalar_moves_reach_the_right_half_of_a_doubleword() {
    let mut halves = program(&[VMOV_D0_R0_R1, VMOV_R0_D0_1, VMOV_D2_1_R0]);
    halves.push(PARK);
    let h = m7fd(&halves);
    h.cpu.set_reg(0, 0xaaaa_aaaa);
    h.cpu.set_reg(1, 0xbbbb_bbbb);
    h.steps(3);
    assert_eq!(h.cpu.reg(0), 0xbbbb_bbbb, "d0[1] is s1");
    assert_eq!(h.cpu.s(5), 0xbbbb_bbbb, "d2[1] is s5");
    assert_eq!(h.cpu.s(4), 0, "and s4 is untouched");
}

/// Double-precision boundary values, the [`CORPUS`] of the single-precision
/// differential at the other width.
#[cfg(feature = "cpu-arm-a64")]
const CORPUS64: &[u64] = &[
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x800f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x3ff0_0000_0000_0001,
    0x4009_21fb_5444_2d18,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_1234,
    0x7ff4_0000_0000_5678,
    0xfff8_0000_0000_0001,
];

#[test]
#[cfg(feature = "cpu-arm-a64")]
fn the_double_precision_rules_agree_with_the_a64_core() {
    use crate::a64::fp as a64;
    use fpisa::{DataOp, UnaryOp};
    let p = a64::Prec::Double;
    for mode in [0, RP, RM, RZ, fpscr::FZ, fpscr::DN, fpscr::FZ | fpscr::DN] {
        let ours = fp::env(mode);
        let theirs = a64::env(u64::from(mode), p);
        assert_eq!(ours, theirs, "the environments differ at mode {mode:08x}");
        for &a in CORPUS64 {
            assert_eq!(
                fp::unary64(UnaryOp::Sqrt, a, ours),
                a64::sqrt(p, a, theirs),
                "VSQRT.F64 {a:016x} at {mode:08x}"
            );
            assert_eq!(
                fp::unary64(UnaryOp::RintR, a, ours),
                a64::round_int(p, a, theirs, false),
                "VRINTR.F64 {a:016x} at {mode:08x}"
            );
            for &b in CORPUS64 {
                for (name, ours_r, theirs_r) in [
                    (
                        "VADD",
                        fp::data64(DataOp::Add, 0, a, b, ours),
                        a64::add(p, a, b, theirs),
                    ),
                    (
                        "VMUL",
                        fp::data64(DataOp::Mul, 0, a, b, ours),
                        a64::mul(p, a, b, theirs),
                    ),
                    (
                        "VDIV",
                        fp::data64(DataOp::Div, 0, a, b, ours),
                        a64::div(p, a, b, theirs),
                    ),
                    (
                        "VMAXNM",
                        fp::data64(DataOp::Maxnm, 0, a, b, ours),
                        a64::max_min_num(p, a, b, false, theirs),
                    ),
                    (
                        "VMINNM",
                        fp::data64(DataOp::Minnm, 0, a, b, ours),
                        a64::max_min_num(p, a, b, true, theirs),
                    ),
                ] {
                    assert_eq!(
                        ours_r, theirs_r,
                        "{name}.F64 {a:016x}, {b:016x} at {mode:08x}"
                    );
                }
                for &c in &[ONE, 0x7ff8_0000_0000_abcd, 0x7ff4_0000_0000_0001, 0] {
                    assert_eq!(
                        fp::data64(DataOp::Fma, c, a, b, ours),
                        a64::mul_add(p, c, a, b, theirs),
                        "VFMA.F64 {c:016x} + {a:016x} * {b:016x} at {mode:08x}"
                    );
                }
                let (nzcv, flags) = fp::compare64(a, b, true, ours);
                let (their_nzcv, their_flags) = a64::compare(p, a, b, true, theirs);
                let expected = u32::from(their_nzcv.n()) << 31
                    | u32::from(their_nzcv.z()) << 30
                    | u32::from(their_nzcv.c()) << 29
                    | u32::from(their_nzcv.v()) << 28;
                assert_eq!(
                    (nzcv, flags),
                    (expected, their_flags),
                    "VCMPE.F64 {a:016x}, {b:016x} at {mode:08x}"
                );
            }
        }
    }
}

#[test]
fn a_single_fixed_point_result_is_extended_to_the_word_and_never_overflows() {
    // `VCVT.S16.F32 s0, s0, #4` of -1.5 is -24, and `Sd` gets it
    // sign-extended to thirty-two bits — `S[d] = SignExtend(result, 32)`
    // (DDI 0403E A7.7) — not the bare halfword 0x0000FFE8. Converting back
    // reads the low sixteen bits only.
    const VMOV_S2_S0: u32 = 0xeeb0_1a40;
    let (v, f) = compute(
        Config::CORTEX_M4F,
        (-1.5f32).to_bits(),
        0,
        0,
        &[0xeebe_0a46, VMOV_S2_S0],
    );
    assert_eq!((v, f & fpscr::CUMULATIVE), (0xffff_ffe8, 0));
    let (v, _) = compute(
        Config::CORTEX_M4F,
        0x7777_ffe8,
        0,
        0,
        &[0xeeba_0a46, VMOV_S2_S0],
    );
    assert_eq!(v, (-1.5f32).to_bits());
    // `VCVT.S32.F32 s0, s0, #32` of 3e38: the real `3e38 * 2^32` is out of
    // range, so the result saturates with invalid alone. Scaling in binary32
    // first would have overflowed to an infinity and raised overflow and
    // inexact as well, which the pseudocode's infinite-precision scaling
    // never does.
    let (v, f) = compute(
        Config::CORTEX_M4F,
        3e38f32.to_bits(),
        0,
        0,
        &[0xeebe_0ac0, VMOV_S2_S0],
    );
    assert_eq!((v, f & fpscr::CUMULATIVE), (0x7fff_ffff, fpscr::IOC));
}

// ---------------------------------------------------------------------------
// The access observer (`core::exec::observe`)
// ---------------------------------------------------------------------------

mod watch {
    use rsemu_core::exec::ExitingCore;
    use rsemu_core::exec::observe::{
        AccessKinds, AccessLog, AccessWatch, MemAccess, MemAccessKind,
    };

    use super::*;
    use MemAccessKind::{Load, Store};

    fn watch_all(h: &Harness) -> Arc<AccessLog> {
        let log = Arc::new(AccessLog::new());
        assert!(
            h.cpu
                .set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone())))
        );
        log
    }

    fn rec(kind: MemAccessKind, pc: u32, address: u32, words: &[u32]) -> MemAccess {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        MemAccess::new(kind, u64::from(pc), u64::from(address), &bytes)
            .with_physical(u64::from(address))
    }

    /// What the test puts in `S<k>`.
    const fn s(k: u32) -> u32 {
        0x1000_0000 + k
    }

    #[test]
    fn an_extension_register_is_one_record_of_its_own_width() {
        const BUF: u32 = 0x800;
        let h = Harness::m4f(&program(&[
            0xed2d_0b04, // vpush {d0, d1}
            0xecbd_0b04, // vpop  {d0, d1}
            0xed2d_0a03, // vpush {s0, s1, s2}
            0xed80_2b02, // vstr  d2, [r0, #8]
            0xed90_2b00, // vldr  d2, [r0]
            0xedc0_0a00, // vstr  s1, [r0]
        ]));
        h.cpu.set_reg(0, BUF);
        h.cpu.with_state(|state| {
            for k in 0..6 {
                state.fp.set_s(k as u8, s(k));
            }
        });
        let log = watch_all(&h);
        h.steps(6);
        assert_eq!(
            log.take(),
            [
                rec(Store, ENTRY, STACK - 16, &[s(0), s(1)]),
                rec(Store, ENTRY, STACK - 8, &[s(2), s(3)]),
                rec(Load, ENTRY + 4, STACK - 16, &[s(0), s(1)]),
                rec(Load, ENTRY + 4, STACK - 8, &[s(2), s(3)]),
                rec(Store, ENTRY + 8, STACK - 12, &[s(0)]),
                rec(Store, ENTRY + 8, STACK - 8, &[s(1)]),
                rec(Store, ENTRY + 8, STACK - 4, &[s(2)]),
                rec(Store, ENTRY + 12, BUF + 8, &[s(4), s(5)]),
                rec(Load, ENTRY + 16, BUF, &[0, 0]),
                rec(Store, ENTRY + 20, BUF, &[s(1)]),
            ]
        );
    }

    #[test]
    fn a_lazily_preserved_context_is_reported_when_it_is_written() {
        let mut halves = program(&[VMOV_S0_R0]);
        halves.push(SVC0);
        halves.push(PARK);
        let h = Harness::m4f(&halves);
        let mut handler = program(&[VMOV_S0_R0]);
        handler.push(PARK);
        h.handler(&handler);
        h.cpu.set_reg(0, 0xdead_beef);
        let log = watch_all(&h);
        h.steps(2);
        // The entry reserved the floating-point part of the frame and wrote
        // the eight core words: those are the `SVC`'s.
        let frame = h.cpu.reg(13);
        let seen = log.take();
        assert_eq!(seen.len(), 8);
        assert!(
            seen.iter()
                .all(|a| a.is_store() && a.pc() == u64::from(ENTRY + 4)),
            "{seen:?}"
        );
        // The handler's first floating-point instruction is what writes
        // `S0`-`S15` and `FPSCR`, a word each.
        h.steps(1);
        let seen = log.take();
        let at = frame + exc_return::FP_OFFSET;
        let want: Vec<_> = (0..17u32)
            .map(|k| {
                let value = if k == 0 { 0xdead_beef } else { 0 };
                rec(Store, HANDLER, at + k * 4, &[value])
            })
            .collect();
        assert_eq!(seen, want);
        assert!(h.cpu.with_sys(|s| s.fpccr & fpccr::LSPACT == 0));
    }
}
