//! Tests for the AArch64 core.
//!
//! The interesting ones are not "does `ADD` add". They are the places DDI 0487
//! is surprising and an implementation is likely to be wrong: the `SP`/`XZR`
//! encoding distinction, the carry flag on a subtract, the shift amount taken
//! modulo the operand width, `MOVK` keeping what it does not write, a bitfield
//! move that is really three instructions in a trench coat, an exclusive pair
//! losing its reservation, an interrupt that EL0 cannot mask, an end-to-end
//! translation-table walk, and an extension that must *not* decode on a part
//! without it.
//!
//! Instructions are assembled by the encoders below rather than pasted in as
//! hex, so a test says what it means; `isa`'s own tests already prove those
//! encoders agree with the decoder on a set of independently known words.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::{Device, ResetKind};
use rsemu_core::error::Result;
use rsemu_core::props::Props;
use rsemu_core::space::{AddressSpace, RamStore, Region};
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};
use rsemu_core::value::Width;

use super::isa::{Cond, Features, Nzcv};
use super::mmu::desc;
use super::sysreg::{El, SysReg, daif, ec, sctlr};
use super::{CLASS, Config, Cpu, X_NAMES, x_by_name};

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

const fn movz(sf: u32, rd: u32, imm: u32, shift: u32) -> u32 {
    (sf << 31) | 0x5280_0000 | ((shift / 16) << 21) | ((imm & 0xffff) << 5) | rd
}
const fn movk(sf: u32, rd: u32, imm: u32, shift: u32) -> u32 {
    (sf << 31) | 0x7280_0000 | ((shift / 16) << 21) | ((imm & 0xffff) << 5) | rd
}
const fn movn(sf: u32, rd: u32, imm: u32, shift: u32) -> u32 {
    (sf << 31) | 0x1280_0000 | ((shift / 16) << 21) | ((imm & 0xffff) << 5) | rd
}
const fn addsub_imm(base: u32, sf: u32, rd: u32, rn: u32, imm: u32) -> u32 {
    (sf << 31) | base | ((imm & 0xfff) << 10) | (rn << 5) | rd
}
const fn add_imm(sf: u32, rd: u32, rn: u32, imm: u32) -> u32 {
    addsub_imm(0x1100_0000, sf, rd, rn, imm)
}
const fn adds_imm(sf: u32, rd: u32, rn: u32, imm: u32) -> u32 {
    addsub_imm(0x3100_0000, sf, rd, rn, imm)
}
const fn subs_imm(sf: u32, rd: u32, rn: u32, imm: u32) -> u32 {
    addsub_imm(0x7100_0000, sf, rd, rn, imm)
}
const fn log_imm(base: u32, sf: u32, rd: u32, rn: u32, n: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31) | base | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
}
const fn shifted(base: u32, sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, amount: u32) -> u32 {
    (sf << 31) | base | (shift << 22) | (rm << 16) | (amount << 10) | (rn << 5) | rd
}
const fn subs_reg(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    shifted(0x6b00_0000, sf, rd, rn, rm, 0, 0)
}
const fn orr_reg(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    shifted(0x2a00_0000, sf, rd, rn, rm, 0, 0)
}
const fn bitfield(base: u32, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31) | base | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
}
const fn ldr_x(rt: u32, rn: u32, offset: u32) -> u32 {
    0xf940_0000 | ((offset / 8) << 10) | (rn << 5) | rt
}
const fn str_x(rt: u32, rn: u32, offset: u32) -> u32 {
    0xf900_0000 | ((offset / 8) << 10) | (rn << 5) | rt
}
const fn ldrb(rt: u32, rn: u32, offset: u32) -> u32 {
    0x3940_0000 | (offset << 10) | (rn << 5) | rt
}
const fn strb(rt: u32, rn: u32, offset: u32) -> u32 {
    0x3900_0000 | (offset << 10) | (rn << 5) | rt
}
const fn ldrsb_x(rt: u32, rn: u32, offset: u32) -> u32 {
    0x3980_0000 | (offset << 10) | (rn << 5) | rt
}
const fn str_x_pre(rt: u32, rn: u32, imm9: i32) -> u32 {
    0xf800_0c00 | (((imm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt
}
const fn ldr_x_post(rt: u32, rn: u32, imm9: i32) -> u32 {
    0xf840_0400 | (((imm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt
}
const fn stp_x_pre(rt: u32, rt2: u32, rn: u32, imm: i32) -> u32 {
    0xa980_0000 | ((((imm / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt
}
const fn ldp_x_post(rt: u32, rt2: u32, rn: u32, imm: i32) -> u32 {
    0xa8c0_0000 | ((((imm / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt
}
const fn b(offset: i32) -> u32 {
    0x1400_0000 | (((offset / 4) as u32) & 0x03ff_ffff)
}
const fn bl(offset: i32) -> u32 {
    0x9400_0000 | (((offset / 4) as u32) & 0x03ff_ffff)
}
const fn b_cond(cond: Cond, offset: i32) -> u32 {
    0x5400_0000 | ((((offset / 4) as u32) & 0x7ffff) << 5) | (cond.0 as u32)
}
const fn tbnz(bitpos: u32, rt: u32, offset: i32) -> u32 {
    0x3700_0000
        | ((bitpos >> 5) << 31)
        | ((bitpos & 31) << 19)
        | ((((offset / 4) as u32) & 0x3fff) << 5)
        | rt
}
const fn ret(rn: u32) -> u32 {
    0xd65f_0000 | (rn << 5)
}
const fn svc(imm: u32) -> u32 {
    0xd400_0001 | (imm << 5)
}
const fn brk(imm: u32) -> u32 {
    0xd420_0000 | (imm << 5)
}
const ERET: u32 = 0xd69f_03e0;
const NOP: u32 = 0xd503_201f;
const fn mrs(key: u16, rt: u32) -> u32 {
    0xd520_0000 | ((key as u32) << 5) | rt
}
const fn msr(key: u16, rt: u32) -> u32 {
    0xd500_0000 | ((key as u32) << 5) | rt
}
const fn csel(sf: u32, rd: u32, rn: u32, rm: u32, cond: Cond) -> u32 {
    (sf << 31) | 0x1a80_0000 | (rm << 16) | ((cond.0 as u32) << 12) | (rn << 5) | rd
}
const fn csinc(sf: u32, rd: u32, rn: u32, rm: u32, cond: Cond) -> u32 {
    (sf << 31) | 0x1a80_0400 | (rm << 16) | ((cond.0 as u32) << 12) | (rn << 5) | rd
}
const fn udiv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1ac0_0800 | (rm << 16) | (rn << 5) | rd
}
const fn sdiv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1ac0_0c00 | (rm << 16) | (rn << 5) | rd
}
const fn lslv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1ac0_2000 | (rm << 16) | (rn << 5) | rd
}
const fn madd(sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    (sf << 31) | 0x1b00_0000 | (rm << 16) | (ra << 10) | (rn << 5) | rd
}
const fn clz(sf: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x5ac0_1000 | (rn << 5) | rd
}
const fn rev_x(rd: u32, rn: u32) -> u32 {
    0xdac0_0c00 | (rn << 5) | rd
}
const fn ldxr_x(rt: u32, rn: u32) -> u32 {
    0xc840_7c00 | (rn << 5) | rt
}
const fn stxr_x(rs: u32, rt: u32, rn: u32) -> u32 {
    0xc800_7c00 | (rs << 16) | (rn << 5) | rt
}
/// `LDXP Xt, Xt2, [Xn]`, whose `Rs` field reads as all ones.
const fn ldxp_x(rt: u32, rt2: u32, rn: u32) -> u32 {
    0xc87f_0000 | (rt2 << 10) | (rn << 5) | rt
}
/// `STXP Ws, Xt, Xt2, [Xn]`.
const fn stxp_x(rs: u32, rt: u32, rt2: u32, rn: u32) -> u32 {
    0xc820_0000 | (rs << 16) | (rt2 << 10) | (rn << 5) | rt
}
/// `LDXP Wt, Wt2, [Xn]`.
const fn ldxp_w(rt: u32, rt2: u32, rn: u32) -> u32 {
    0x887f_0000 | (rt2 << 10) | (rn << 5) | rt
}
/// `STXP Ws, Wt, Wt2, [Xn]`.
const fn stxp_w(rs: u32, rt: u32, rt2: u32, rn: u32) -> u32 {
    0x8820_0000 | (rs << 16) | (rt2 << 10) | (rn << 5) | rt
}
/// `CAS<size> Ws, Wt, [Xn]`, `size` being the base-2 logarithm of the access
/// in bytes — so `0` is `CASB` and `3` is `CAS` on a doubleword.
const fn cas(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x08a0_7c00 | (rs << 16) | (rn << 5) | rt
}
const fn cas_x(rs: u32, rt: u32, rn: u32) -> u32 {
    cas(3, rs, rt, rn)
}
/// `LD<op><size> Ws, Wt, [Xn]`: `opc` names the read-modify-write and `o3`
/// with a zero `opc` is `SWP`.
const fn lse(size: u32, o3: u32, opc: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x3820_0000 | (rs << 16) | (o3 << 15) | (opc << 12) | (rn << 5) | rt
}
const fn ldadd_x(rs: u32, rt: u32, rn: u32) -> u32 {
    lse(3, 0, 0, rs, rt, rn)
}
const fn tlbi_vmalle1() -> u32 {
    0xd508_871f
}

/// The `MRS`/`MSR` key for a named system register.
fn key(reg: SysReg) -> u16 {
    super::sysreg::SYSREGS
        .iter()
        .find(|s| s.reg == reg)
        .expect("the register is in the table")
        .enc
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------

/// How much RAM every test gets, at physical zero.
const RAM: u64 = 1 << 20;

struct Harness {
    cpu: Cpu,
    ram: Arc<RamStore>,
}

impl Harness {
    /// A core of the given configuration with `program` at physical zero.
    fn new(cfg: Config, program: &[u32]) -> Harness {
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        let cpu = Cpu::new(cfg);
        cpu.attach_space(Arc::new(space));
        let h = Harness { cpu, ram };
        h.write_program(0, program);
        h
    }

    /// The default part for a test that does not care which: a Cortex-A53,
    /// which has `FEAT_CRC32` and deliberately no `FEAT_LSE`.
    fn a53(program: &[u32]) -> Harness {
        Harness::new(Config::cortex_a53(), program)
    }

    fn write_program(&self, at: u64, program: &[u32]) {
        for (i, word) in program.iter().enumerate() {
            self.write32(at + 4 * i as u64, *word);
        }
    }

    fn write32(&self, at: u64, word: u32) {
        for (i, byte) in word.to_le_bytes().iter().enumerate() {
            self.ram.write_u8(at + i as u64, *byte).expect("in range");
        }
    }

    fn write64(&self, at: u64, value: u64) {
        for (i, byte) in value.to_le_bytes().iter().enumerate() {
            self.ram.write_u8(at + i as u64, *byte).expect("in range");
        }
    }

    fn read64(&self, at: u64) -> u64 {
        let mut value = 0u64;
        for i in 0..8 {
            value |= u64::from(self.ram.read_u8(at + i).expect("in range")) << (8 * i);
        }
        value
    }

    fn steps(&self, n: usize) {
        for _ in 0..n {
            self.cpu.step();
        }
    }

    fn flags(&self) -> Nzcv {
        self.cpu.sysregs().nzcv
    }
}

// ---------------------------------------------------------------------------
// Integer data processing
// ---------------------------------------------------------------------------

#[test]
fn move_wide_builds_a_constant_a_piece_at_a_time() {
    let h = Harness::a53(&[
        movz(1, 0, 0xbeef, 0),
        movk(1, 0, 0xdead, 16),
        movk(1, 0, 0xcafe, 32),
        movk(1, 0, 0x1234, 48),
    ]);
    h.steps(4);
    assert_eq!(h.cpu.x(0), 0x1234_cafe_dead_beef);
}

/// `MOVZ` zeroes the rest of the register and `MOVK` does not — which is the
/// whole difference between them and the one an implementation gets wrong.
#[test]
fn movz_zeroes_and_movk_keeps() {
    let h = Harness::a53(&[movz(1, 0, 0xffff, 0), movz(1, 0, 1, 32)]);
    h.steps(2);
    assert_eq!(h.cpu.x(0), 0x0000_0001_0000_0000);
}

#[test]
fn movn_moves_the_inverse() {
    let h = Harness::a53(&[movn(1, 0, 0, 0), movn(0, 1, 0, 0)]);
    h.steps(2);
    assert_eq!(h.cpu.x(0), u64::MAX);
    // A 32-bit result zero-extends into the 64-bit register.
    assert_eq!(h.cpu.x(1), 0x0000_0000_ffff_ffff);
}

/// `SUBS` sets `C` when there was **no** borrow, which is the opposite of the
/// intuition most people bring from other architectures.
#[test]
fn subs_sets_carry_when_there_was_no_borrow() {
    let h = Harness::a53(&[
        movz(1, 0, 5, 0),
        movz(1, 1, 3, 0),
        subs_reg(1, 2, 0, 1), // 5 - 3: no borrow
        subs_reg(1, 3, 1, 0), // 3 - 5: borrow
    ]);
    h.steps(3);
    assert_eq!(h.cpu.x(2), 2);
    assert!(h.flags().c(), "5 - 3 does not borrow, so C is set");
    h.steps(1);
    assert_eq!(h.cpu.x(3), (-2i64) as u64);
    assert!(!h.flags().c(), "3 - 5 borrows, so C is clear");
    assert!(h.flags().n());
}

/// The `SP`/`XZR` distinction, which DDI 0487 C1.2.5 makes a property of the
/// *encoding* and this core makes a property of the format.
#[test]
fn register_31_is_sp_in_an_add_immediate_and_zero_elsewhere() {
    let h = Harness::a53(&[
        add_imm(1, 31, 31, 0x100), // add sp, sp, #0x100
        orr_reg(1, 0, 31, 31),     // orr x0, xzr, xzr
        add_imm(1, 1, 31, 8),      // add x1, sp, #8
    ]);
    h.cpu.set_sp(0x2000);
    h.steps(3);
    assert_eq!(h.cpu.sp(), 0x2100, "Rd and Rn of ADD immediate are SP");
    assert_eq!(h.cpu.x(0), 0, "Rn of a logical shifted register is XZR");
    assert_eq!(h.cpu.x(1), 0x2108);
}

/// `ADDS` writes `XZR`, not `SP` — the flag-setting form has a different
/// operand rule, which is why the two are different formats here.
#[test]
fn the_flag_setting_form_writes_the_zero_register() {
    let h = Harness::a53(&[adds_imm(1, 31, 31, 1)]);
    h.cpu.set_sp(0x2000);
    h.steps(1);
    assert_eq!(h.cpu.sp(), 0x2000, "ADDS must not have written SP");
    assert!(!h.flags().z());
}

#[test]
fn a_logical_immediate_is_a_replicated_bit_pattern() {
    // N=0, immr=0, imms=0b110000: an 8-bit element with one bit set,
    // replicated across 64 bits.
    let h = Harness::a53(&[
        movn(1, 0, 0, 0),
        log_imm(0x1200_0000, 1, 1, 0, 0, 0, 0b110000), // and x1, x0, #0x0101…01
    ]);
    h.steps(2);
    assert_eq!(h.cpu.x(1), 0x0101_0101_0101_0101);
}

/// `UBFM` is `LSR`, `LSL`, `UBFX` and `UXTB` depending on its two immediates,
/// and `SBFM` is their signed relatives. One implementation, four aliases.
#[test]
fn bitfield_moves_cover_the_shift_and_extend_aliases() {
    let h = Harness::a53(&[
        movz(1, 0, 0xff80, 0),
        bitfield(0x5300_0000, 1, 1, 0, 8, 63), // ubfm x1, x0, #8, #63  = lsr #8
        bitfield(0x1300_0000, 1, 2, 0, 0, 7),  // sbfm x2, x0, #0, #7   = sxtb
        bitfield(0x5300_0000, 1, 3, 0, 0, 7),  // ubfm x3, x0, #0, #7   = uxtb
    ]);
    h.steps(4);
    assert_eq!(h.cpu.x(1), 0xff);
    assert_eq!(
        h.cpu.x(2),
        0xffff_ffff_ffff_ff80,
        "sign-extended from bit 7"
    );
    assert_eq!(h.cpu.x(3), 0x80);
}

/// A variable shift takes its amount modulo the operand width, so a shift by
/// 64 is a no-op rather than a zero.
/// DDI 0487 C6: the 32-bit bitfield moves require `immr<5>` and `imms<5>` to
/// be zero, and a word with either set is `UNDEFINED`.
///
/// `DecodeBitMasks` does not catch it, which is why this is a separate check
/// and not a consequence of one: that function asks whether the *element*
/// fits the operand, and a six-bit field naming bit 55 of a 32-bit register
/// produces an eight-bit element that fits perfectly well. Found by the
/// `llvm-mc` differential, where it was the last thing in the whole encoding
/// space this core accepted and an assembler did not.
#[test]
fn a_thirty_two_bit_bitfield_move_may_not_name_a_bit_above_thirty_one() {
    // `ubfm w29, w30, #0, #55`, assembled by llvm-mc and rejected by it.
    let h = Harness::a53(&[0x5300_dfdd]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);

    // `immr` above 31 is the same rule on the other field.
    let h = Harness::a53(&[bitfield(0x5300_0000, 0, 0, 1, 32, 3)]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);

    // The 64-bit variant may name every bit it has.
    let h = Harness::a53(&[bitfield(0x5300_0000, 1, 0, 1, 32, 55)]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1, 0);
}

#[test]
fn a_variable_shift_wraps_at_the_operand_width() {
    let h = Harness::a53(&[
        movz(1, 0, 1, 0),
        movz(1, 1, 64, 0),
        lslv(1, 2, 0, 1),
        movz(1, 3, 32, 0),
        lslv(0, 4, 0, 3), // 32-bit: shift by 32 is also a no-op
    ]);
    h.steps(5);
    assert_eq!(h.cpu.x(2), 1);
    assert_eq!(h.cpu.x(4), 1);
}

/// A64 has no divide-by-zero exception: the result is defined to be zero.
#[test]
fn division_by_zero_produces_zero_rather_than_a_trap() {
    let h = Harness::a53(&[
        movz(1, 0, 100, 0),
        udiv(1, 1, 0, 31), // udiv x1, x0, xzr
        sdiv(1, 2, 0, 31),
    ]);
    h.steps(3);
    assert_eq!(h.cpu.x(1), 0);
    assert_eq!(h.cpu.x(2), 0);
    assert_eq!(h.cpu.pc(), 12, "no exception was taken");
}

#[test]
fn multiply_accumulate_and_the_bit_counters() {
    let h = Harness::a53(&[
        movz(1, 0, 7, 0),
        movz(1, 1, 6, 0),
        movz(1, 2, 5, 0),
        madd(1, 3, 0, 1, 2), // 5 + 7*6
        clz(1, 4, 0),
        rev_x(5, 0),
    ]);
    h.steps(6);
    assert_eq!(h.cpu.x(3), 47);
    assert_eq!(h.cpu.x(4), 61);
    assert_eq!(h.cpu.x(5), 0x0700_0000_0000_0000);
}

#[test]
fn conditional_select_reads_the_flags() {
    let h = Harness::a53(&[
        movz(1, 0, 1, 0),
        movz(1, 1, 2, 0),
        subs_reg(1, 31, 0, 0),       // cmp x0, x0 -> Z
        csel(1, 2, 0, 1, Cond::EQ),  // equal, so x0
        csinc(1, 3, 0, 1, Cond::NE), // not equal fails, so x1 + 1
    ]);
    h.steps(5);
    assert_eq!(h.cpu.x(2), 1);
    assert_eq!(h.cpu.x(3), 3);
}

// ---------------------------------------------------------------------------
// Branches
// ---------------------------------------------------------------------------

#[test]
fn branches_and_the_link_register() {
    let h = Harness::a53(&[
        bl(8),            // 0x00: call 0x08
        b(-4),            // 0x04: spin (not reached until the return)
        movz(1, 0, 9, 0), // 0x08
        ret(30),          // 0x0c
    ]);
    h.steps(3);
    assert_eq!(h.cpu.x(30), 4, "BL links to the following instruction");
    assert_eq!(h.cpu.x(0), 9);
    assert_eq!(h.cpu.pc(), 4, "RET went to X30");
}

#[test]
fn conditional_and_bit_test_branches() {
    let h = Harness::a53(&[
        movz(1, 0, 0, 0),
        subs_imm(1, 31, 0, 0), // cmp x0, #0 -> Z
        b_cond(Cond::NE, 8),   // not taken
        movz(1, 1, 1, 0),      // executed
        movz(1, 2, 0x8000, 0), // 0x10
        tbnz(15, 2, 8),        // bit 15 is set, so skip
        movz(1, 3, 0xdead, 0), // skipped
        movz(1, 4, 0x1234, 0),
    ]);
    h.steps(8);
    assert_eq!(h.cpu.x(1), 1);
    assert_eq!(h.cpu.x(3), 0);
    assert_eq!(h.cpu.x(4), 0x1234);
}

// ---------------------------------------------------------------------------
// Loads and stores
// ---------------------------------------------------------------------------

#[test]
fn loads_and_stores_cover_the_widths_and_the_sign_extension() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0), // the address
        movn(1, 1, 0x7f, 0),   // 0xffff…ff80
        strb(1, 0, 0),
        ldrb(2, 0, 0),
        ldrsb_x(3, 0, 0),
        str_x(1, 0, 8),
        ldr_x(4, 0, 8),
    ]);
    h.steps(7);
    assert_eq!(h.cpu.x(2), 0x80, "LDRB zero-extends");
    assert_eq!(h.cpu.x(3), 0xffff_ffff_ffff_ff80, "LDRSB sign-extends");
    assert_eq!(h.cpu.x(4), u64::MAX - 0x7f);
}

#[test]
fn indexed_accesses_write_the_base_back() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        movz(1, 1, 0x1111, 0),
        str_x_pre(1, 0, -8), // str x1, [x0, #-8]!
        ldr_x_post(2, 0, 8), // ldr x2, [x0], #8
    ]);
    h.steps(4);
    assert_eq!(
        h.cpu.x(0),
        0x8000,
        "pre-index wrote back, post-index added 8"
    );
    assert_eq!(h.cpu.x(2), 0x1111);
    assert_eq!(h.read64(0x7ff8), 0x1111);
}

#[test]
fn a_register_pair_is_pushed_and_popped() {
    let h = Harness::a53(&[
        movz(1, 29, 0xaaaa, 0),
        movz(1, 30, 0xbbbb, 0),
        stp_x_pre(29, 30, 31, -16), // stp x29, x30, [sp, #-16]!
        movz(1, 29, 0, 0),
        movz(1, 30, 0, 0),
        ldp_x_post(29, 30, 31, 16), // ldp x29, x30, [sp], #16
    ]);
    h.cpu.set_sp(0x8000);
    h.steps(6);
    assert_eq!(h.cpu.sp(), 0x8000);
    assert_eq!(h.cpu.x(29), 0xaaaa);
    assert_eq!(h.cpu.x(30), 0xbbbb);
    assert_eq!(h.read64(0x7ff0), 0xaaaa);
}

/// An unaligned access is performed when `SCTLR_EL1.A` is clear and faults
/// when it is set.
#[test]
fn alignment_checking_is_a_control_bit() {
    let h = Harness::a53(&[movz(1, 0, 0x8001, 0), ldr_x(1, 0, 0)]);
    h.write64(0x8000, 0x1122_3344_5566_7788);
    h.steps(2);
    assert_eq!(h.cpu.x(1) & 0xff, 0x77, "the unaligned load was performed");

    let h = Harness::a53(&[movz(1, 0, 0x8001, 0), ldr_x(1, 0, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.sctlr |= sctlr::A;
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200, "an alignment fault vectored");
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(regs.esr_el1 & 0x3f, 0b100001, "DFSC says alignment");
    assert_eq!(regs.esr_el1 & (1 << 6), 0, "WnR clear: it was a load");

    // And the same fault on a store reports a write, because `WnR` is decided
    // where the access is made rather than by the fault kind.
    let h = Harness::a53(&[movz(1, 0, 0x8001, 0), str_x(1, 0, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.sctlr |= sctlr::A;
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_ne!(h.cpu.sysregs().esr_el1 & (1 << 6), 0, "WnR set: a store");
}

/// An exclusive access must be aligned whatever `SCTLR_EL1.A` says, which is
/// the one alignment rule that is not a control bit.
#[test]
fn an_exclusive_access_is_always_alignment_checked() {
    let h = Harness::a53(&[movz(1, 0, 0x8004, 0), ldxr_x(1, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    assert_eq!(regs.sctlr & sctlr::A, 0, "alignment checking is off");
    h.cpu.set_sysregs(regs);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_eq!(h.cpu.sysregs().esr_el1 & 0x3f, 0b100001);
}

/// Both interrupts pending: the fast one wins.
#[test]
fn fiq_is_taken_before_irq() {
    let h = Harness::a53(&[NOP]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    h.cpu.set_interrupt(super::Lines::IRQ, true);
    h.cpu.set_interrupt(super::Lines::FIQ, true);
    h.steps(1);
    assert_eq!(
        h.cpu.pc(),
        0x4300,
        "the FIQ vector, not the IRQ one at 0x4280"
    );
}

// ---------------------------------------------------------------------------
// Exclusives and atomics
// ---------------------------------------------------------------------------

#[test]
fn a_store_exclusive_succeeds_after_its_load_and_fails_after_a_store() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        ldxr_x(1, 0),
        stxr_x(2, 1, 0), // succeeds
        stxr_x(3, 1, 0), // the monitor is gone, so this fails
    ]);
    h.steps(4);
    assert_eq!(h.cpu.x(2), 0, "the first store-exclusive succeeded");
    assert_eq!(h.cpu.x(3), 1, "the second found no reservation");
}

/// An ordinary store into the reserved granule breaks the reservation, which
/// is what makes the pair detect interference at all.
#[test]
fn an_intervening_store_breaks_the_reservation() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        ldxr_x(1, 0),
        str_x(1, 0, 0),
        stxr_x(2, 1, 0),
    ]);
    h.steps(4);
    assert_eq!(h.cpu.x(2), 1);
}

/// A restore drops the global half of the reservation as well as the local.
///
/// `State::exclusive` is in the chunk; the slot this core holds in the space's
/// `ExclusiveMonitor` is derived and is not. So a rewind can restore a
/// reservation on **A** while the broadcast claim is still live for a later
/// granule — and `ExclusiveMonitor::holds` takes no address, by design. A
/// `STXR` to A then passes both checks and succeeds, even though a foreign
/// store to A happened in between: the guest is told its atomic held when it
/// did not.
///
/// DDI 0487 B2.9 permits a monitor to be cleared spuriously, which is exactly
/// what dropping it on restore is, and it costs one `STXR` failure per
/// restore.
#[test]
fn a_restore_drops_the_global_reservation_too() -> Result<()> {
    // Reserve A, then stop.
    let h = Harness::a53(&[movz(1, 0, 0x8000, 0), ldxr_x(1, 0)]);
    h.steps(2);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name)?;
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
        h.cpu.save(&mut chunk)?;
    }
    let bytes = w.to_vec()?;

    // Move the broadcast claim onto a different granule, which is what any
    // further execution before a rewind would do.
    h.write_program(0, &[movz(1, 0, 0x8100, 0), ldxr_x(1, 0)]);
    h.cpu.set_pc(0);
    h.steps(2);

    // Rewind: architecturally the core holds A again.
    let reader = StateReader::new(&bytes)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    h.cpu.load(&mut cr)?;
    cr.end()?;

    // A foreign write into A. It goes straight at the RAM rather than through
    // a guest `STR`, deliberately: a guest store would break this core's own
    // *local* reservation, and then the `STXR` would fail for that reason
    // whether or not the global claim were stale — a test that cannot fail.
    // Written this way, only the global half can refuse.
    h.write64(0x8000, 7);

    h.write_program(0, &[movz(1, 0, 0x8000, 0), stxr_x(2, 1, 0)]);
    h.cpu.set_pc(0);
    h.steps(2);

    assert_eq!(
        h.cpu.x(2),
        1,
        "a restore must not leave a stale broadcast claim standing"
    );
    Ok(())
}

/// A reset drops the global half too — the cheaper half of the same rule.
///
/// `State::new` drops the architectural reservation and nothing dropped the
/// broadcast one. Its fix is one line and, until this test existed, unguarded:
/// the `load` test beside it stays green with the `reset` line deleted.
#[test]
fn a_reset_drops_the_global_reservation_too() {
    let h = Harness::a53(&[movz(1, 0, 0x8000, 0), ldxr_x(1, 0)]);
    h.steps(2);
    assert_eq!(
        h.cpu.space().expect("attached").monitor().outstanding(),
        1,
        "precondition: the reservation is live in the space"
    );
    h.cpu.reset(ResetKind::Cold);
    assert_eq!(
        h.cpu.space().expect("attached").monitor().outstanding(),
        0,
        "a reset must drop the broadcast claim, not just the architectural one"
    );
}

/// A `STXR` at an address the `LDXR` never reserved must fail, even though the
/// global monitor is perfectly happy.
///
/// DDI 0487 B2.9 gives a PE two monitors and requires a store-exclusive to
/// pass **both**. The global one only ever says "nobody has written since";
/// which granule was claimed is the local one's job, and a `STXR` that
/// consulted only the global monitor would store anywhere the core had once
/// taken a reservation.
#[test]
fn a_store_exclusive_elsewhere_fails_even_with_the_global_monitor_intact() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        movz(1, 3, 0x9000, 0),
        ldxr_x(1, 0),    // reserve the granule at 0x8000
        stxr_x(2, 1, 3), // store to 0x9000 — a different granule
    ]);
    h.steps(4);
    assert_eq!(h.cpu.x(2), 1, "nothing reserved 0x9000");
    assert_eq!(h.read64(0x9000), 0, "and nothing was written there");
}

/// The pair's granule covers **both** halves, which is why it is sixteen bytes
/// and not eight.
///
/// `LDXP`/`STXP` of two doublewords is one 16-byte access aligned to its total
/// size, so an observer's store to the *upper* half is a store to the
/// reservation granule. An eight-byte granule would watch only the first
/// doubleword and let the second be overwritten under the pair.
#[test]
fn a_store_to_the_upper_half_of_a_pair_breaks_its_reservation() {
    let h = Harness::a53(&[movz(1, 0, 0x8000, 0), ldxp_x(1, 2, 0), stxp_x(3, 1, 2, 0)]);
    h.steps(2); // the pair is reserved
    let space = h.cpu.space().expect("attached");
    space
        .write(
            0x8008,
            rsemu_core::value::Width::U64,
            0x5555,
            rsemu_core::space::MemAttrs::DEFAULT,
        )
        .expect("the write lands");
    h.steps(2);
    assert_eq!(
        h.cpu.x(3),
        1,
        "the store-exclusive pair must fail: its second doubleword was written"
    );
    assert_eq!(h.read64(0x8008), 0x5555, "and that value stands");
}

/// `CLREX` and an exception give up **both** halves of the reservation.
///
/// DDI 0487 lets either monitor be cleared without the other, and the guest
/// cannot tell the difference here: the local half already fails the `STXR`.
/// What it costs is a slot left live in the space's table, which every store in
/// the machine then walks past. The two halves are one piece of state and they
/// are dropped together.
#[test]
fn clrex_and_an_exception_drop_the_global_half_too() {
    /// `CLREX`, with the default `CRm` of `0b1111`.
    const CLREX: u32 = 0xd503_3f5f;
    /// `SVC #0`.
    const SVC: u32 = 0xd400_0001;

    for ender in [CLREX, SVC] {
        let h = Harness::a53(&[movz(1, 0, 0x8000, 0), ldxr_x(1, 0), ender]);
        let mut regs = h.cpu.sysregs();
        regs.vbar_el1 = 0x4000;
        h.cpu.set_sysregs(regs);
        h.steps(2);
        let space = h.cpu.space().expect("attached");
        assert_eq!(
            space.monitor().outstanding(),
            1,
            "the ldxr published its reservation"
        );
        h.steps(1);
        assert_eq!(
            space.monitor().outstanding(),
            0,
            "and {ender:#x} took it back"
        );
    }
}

/// The global monitor is keyed on the **physical** address, which is the only
/// key two cores with different translation regimes can collide on.
#[test]
fn the_reservation_is_watched_by_physical_address() {
    // `map_tables` puts virtual 0x20_0000 on physical `target` — two numbers
    // that are nothing like each other — and identity-maps the program.
    const TARGET: u64 = 0x3_0000;
    let h = Harness::a53(&[
        movz(1, 0, 0x20, 16), // x0 = 0x0020_0000
        ldxr_x(1, 0),
        stxr_x(2, 1, 0),
    ]);
    map_tables(&h, TARGET, desc::AF);
    h.steps(2); // the ldxr takes the reservation

    // Another observer writes the same *physical* granule, naming it the way
    // it sees it. A monitor keyed on the virtual address would not notice.
    let space = h.cpu.space().expect("attached");
    space
        .write(
            TARGET,
            rsemu_core::value::Width::U64,
            7,
            rsemu_core::space::MemAttrs::DEFAULT,
        )
        .expect("the write lands");
    h.steps(1);
    assert_eq!(
        h.cpu.x(2),
        1,
        "the store-exclusive must fail: the physical granule was written"
    );
    assert_eq!(h.read64(TARGET), 7, "and the other observer's value stands");
}

/// Two cores, one address space, one granule — the *global* monitor, which is
/// separate state from the local one and is the half a multiprocessor needs.
///
/// DDI 0487 B2.9: a store by another observer to the same reservation granule
/// clears the global monitor, and a `STXR` passes only if both monitors agree.
/// While each core kept its reservation privately, the sibling's store did
/// nothing and this `STXR` returned 0 — overwriting an update the other core
/// had already made. `machines/arm64-virt-smp` runs two processors and its
/// kernel spinlocks are exactly this sequence.
#[test]
fn a_sibling_cores_store_breaks_this_cores_reservation() {
    /// The contended granule, and where the sibling's program lives.
    const WORD: u64 = 0x8000;
    const SIBLING: u64 = 0x400;

    let ram = Arc::new(RamStore::new(RAM));
    let space = Arc::new(AddressSpace::new("mem", 64));
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .expect("the map fits");
    let write = |at: u64, program: &[u32]| {
        for (i, word) in program.iter().enumerate() {
            for (k, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(at + 4 * i as u64 + k as u64, *byte)
                    .expect("in range");
            }
        }
    };
    // Core 0 reserves, is preempted, and then tries to store.
    write(
        0,
        &[movz(1, 0, WORD as u32, 0), ldxr_x(1, 0), stxr_x(2, 1, 0)],
    );
    // Core 1 writes the same granule with an ordinary store, and stops.
    write(
        SIBLING,
        &[movz(1, 0, WORD as u32, 0), movz(1, 1, 7, 0), str_x(1, 0, 0)],
    );

    let a = Cpu::new(Config::cortex_a53());
    let b = Cpu::new(Config::cortex_a53().with_reset_vector(SIBLING));
    a.attach_space(Arc::clone(&space));
    b.attach_space(Arc::clone(&space));

    for _ in 0..2 {
        a.step();
    }
    for _ in 0..3 {
        b.step();
    }
    a.step();

    assert_eq!(
        a.x(2),
        1,
        "the store-exclusive must fail: core 1 stored into the granule"
    );
    let mut word = 0u64;
    for i in 0..8 {
        word |= u64::from(ram.read_u8(WORD + i).expect("in range")) << (8 * i);
    }
    assert_eq!(word, 7, "and core 1's value must still be there");
}

/// The lattice, executed: `CAS` is `FEAT_LSE`, so it runs on a Neoverse N1 and
/// must raise `UNDEFINED` on a Cortex-A53.
#[test]
fn lse_atomics_exist_only_on_a_part_that_has_them() {
    let program = [
        movz(1, 0, 0x8000, 0),
        movz(1, 1, 0x1111, 0), // the comparand
        movz(1, 2, 0x2222, 0), // the new value
        str_x(1, 0, 0),        // memory holds 0x1111
        cas_x(1, 2, 0),
        ldr_x(3, 0, 0),
    ];
    let h = Harness::new(Config::neoverse_n1(), &program);
    h.steps(6);
    assert_eq!(h.cpu.x(1), 0x1111, "Rs takes the old value");
    assert_eq!(h.cpu.x(3), 0x2222, "the swap happened");

    let h = Harness::a53(&program);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.steps(5);
    assert_eq!(
        h.cpu.pc(),
        0x4200,
        "CAS did not decode, so UNDEFINED vectored"
    );
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
}

#[test]
fn an_atomic_read_modify_write_returns_the_old_value() {
    let h = Harness::new(
        Config::neoverse_n1(),
        &[
            movz(1, 0, 0x8000, 0),
            movz(1, 1, 5, 0),
            str_x(1, 0, 0),
            movz(1, 2, 3, 0),
            ldadd_x(2, 3, 0),
            ldr_x(4, 0, 0),
        ],
    );
    h.steps(6);
    assert_eq!(h.cpu.x(3), 5, "the old value");
    assert_eq!(h.cpu.x(4), 8, "the new one");
}

/// `ID_AA64ISAR0_EL1` must agree with what actually decodes, because that is
/// the register a guest reads before deciding to use `CAS`.
#[test]
fn the_id_registers_agree_with_the_decoder() {
    for cfg in [Config::cortex_a53(), Config::neoverse_n1()] {
        let h = Harness::new(cfg, &[mrs(key(SysReg::IdAa64Isar0), 0)]);
        h.steps(1);
        let atomic = (h.cpu.x(0) >> 20) & 0xf;
        assert_eq!(atomic != 0, cfg.features.lse);
        let crc = (h.cpu.x(0) >> 16) & 0xf;
        assert_eq!(crc != 0, cfg.features.crc32);
        assert_eq!(
            super::isa::decode(cas_x(1, 2, 0), cfg.features).is_some(),
            cfg.features.lse
        );
    }
}

// ---------------------------------------------------------------------------
// `FEAT_LSE` at the byte and the halfword
// ---------------------------------------------------------------------------
//
// The four widths are one feature, and these are the two a compiler reaches
// for that the word and doubleword forms cannot stand in for: LLVM's
// outline-atomics lowering of a `u8` atomic emits `casb`/`swpb` outright once
// `HWCAP_ATOMICS` is set. Every word below is `llvm-mc -triple=aarch64
// -mattr=+lse`'s encoding of the assembly in its comment, so none of it was
// derived from the masks in `isa.rs`.

/// `casb w1, w2, [x3]`.
const CASB: u32 = 0x08a1_7c62;
/// `casalb w1, w2, [x3]`.
const CASALB: u32 = 0x08e1_fc62;
/// `caslh w1, w2, [x3]`.
const CASLH: u32 = 0x48a1_fc62;
/// `casah w1, w2, [x3]`.
const CASAH: u32 = 0x48e1_7c62;
/// `swpb w1, w2, [x3]`.
const SWPB: u32 = 0x3821_8062;
/// `swpalh w1, w2, [x3]`.
const SWPALH: u32 = 0x78e1_8062;
/// `ldsmaxb w1, w2, [x3]`.
const LDSMAXB: u32 = 0x3821_4062;
/// `lduminh w1, w2, [x3]`.
const LDUMINH: u32 = 0x7821_7062;
/// `ldaddb w1, w2, [x3]`.
const LDADDB: u32 = 0x3821_0062;
/// `ldclrlh w1, w2, [x3]`.
const LDCLRLH: u32 = 0x7861_1062;

/// Those ten words must decode to the rows their comments name, and the
/// encoders above must agree with them — which is what makes every test below
/// a test of the interpreter rather than of one hand-computed mask.
#[test]
fn the_byte_and_halfword_atomic_encodings_decode() {
    let features = Config::neoverse_n1().features;
    let cases: &[(u32, u32, &str)] = &[
        (CASB, cas(0, 1, 2, 3), "casb"),
        (CASALB, cas(0, 1, 2, 3) | (1 << 22) | (1 << 15), "casalb"),
        (CASLH, cas(1, 1, 2, 3) | (1 << 15), "caslh"),
        (CASAH, cas(1, 1, 2, 3) | (1 << 22), "casah"),
        (SWPB, lse(0, 1, 0, 1, 2, 3), "swpb"),
        (
            SWPALH,
            lse(1, 1, 0, 1, 2, 3) | (1 << 23) | (1 << 22),
            "swpalh",
        ),
        (LDSMAXB, lse(0, 0, 4, 1, 2, 3), "ldsmaxb"),
        (LDUMINH, lse(1, 0, 7, 1, 2, 3), "lduminh"),
        (LDADDB, lse(0, 0, 0, 1, 2, 3), "ldaddb"),
        (LDCLRLH, lse(1, 0, 1, 1, 2, 3) | (1 << 22), "ldclrlh"),
    ];
    for (word, built, name) in cases {
        assert_eq!(*word, *built, "{name}: the encoder disagrees with llvm-mc");
        assert!(
            super::isa::decode(*word, features).is_some(),
            "{name} ({word:08x}) does not decode"
        );
        // ...and disassembles back to exactly the text `llvm-mc` printed,
        // which is where the width letter has to land after the ordering.
        let text = super::disasm::disassemble(*word, 0, features).text;
        assert_eq!(text, alloc::format!("{name}\tw1, w2, [x3]"));
    }
}

/// All twenty new rows are `FEAT_LSE`, so a Cortex-A53 refuses every one of
/// them — and a Neoverse N1 takes every one.
///
/// The lattice for `CAS` was already tested; this is the half of it that was
/// wrong, because `ID_AA64ISAR0_EL1.Atomic` is a single field that grants the
/// whole extension. A part that reported `0b0010` and refused `CASB` was
/// describing a part nobody makes.
#[test]
fn the_byte_and_halfword_atomics_are_the_same_feature_as_the_rest() {
    let a53 = Config::cortex_a53().features;
    let n1 = Config::neoverse_n1().features;
    let mut words = alloc::vec![cas(0, 1, 2, 3), cas(1, 1, 2, 3)];
    for size in [0, 1] {
        for opc in 0..8 {
            words.push(lse(size, 0, opc, 1, 2, 3));
        }
        words.push(lse(size, 1, 0, 1, 2, 3));
    }
    assert_eq!(words.len(), 20, "one word per new row");
    for word in words {
        assert!(
            super::isa::decode(word, n1).is_some(),
            "{word:08x} is FEAT_LSE and an N1 has it"
        );
        assert!(
            super::isa::decode(word, a53).is_none(),
            "{word:08x} decoded on a part without FEAT_LSE"
        );
    }
}

/// `CASB` compares the **byte**, not the register.
///
/// `Rs` is a `W` register and only its low eight bits take part; the rest is
/// ignored on the way in and overwritten on the way out. An implementation
/// that compared all thirty-two bits would never swap, which is why the
/// comparand here carries rubbish above the byte — the symmetric input, where
/// `Rs` holds nothing but the byte, passes either way.
#[test]
fn a_byte_compare_and_swap_compares_only_the_byte() {
    let swapped = |comparand: u64| {
        let h = Harness::new(
            Config::neoverse_n1(),
            &[
                movz(1, 0, 0x8000, 0),
                cas(0, 2, 3, 0),
                ldr_x(4, 0, 0),
                ldr_x(5, 0, 0),
            ],
        );
        h.write64(0x8000, 0x0000_0000_0000_a5f0);
        h.cpu.set_x(2, comparand);
        h.cpu.set_x(3, 0x99);
        h.steps(3);
        (h.cpu.x(4), h.cpu.x(2))
    };
    let (memory, old) = swapped(0x3456_12f0);
    assert_eq!(
        memory, 0x0000_a599,
        "the byte swapped, its neighbour did not"
    );
    assert_eq!(old, 0xf0, "Rs takes the old byte, zero-extended");

    // The control: one bit lower in the byte and nothing swaps, which is what
    // says the comparison happened at all.
    let (memory, old) = swapped(0x3456_12f1);
    assert_eq!(memory, 0x0000_a5f0, "no swap");
    assert_eq!(old, 0xf0, "and Rs still takes the old byte");
}

/// `LDSMAXB` takes the maximum of two **signed bytes**.
///
/// `0x80` is `-128` at the element width and `+128` at the register's, so the
/// two widths disagree about the answer — which is exactly why this is the
/// case worth writing down. `LDUMAXB` is the unsigned mirror, and its
/// discriminating input is an operand whose high bits would have won.
#[test]
fn the_byte_atomics_compare_at_the_element_width() {
    let run = |word: u32, memory: u64, operand: u64| {
        let h = Harness::new(
            Config::neoverse_n1(),
            &[movz(1, 0, 0x8000, 0), word, ldr_x(4, 0, 0)],
        );
        h.write64(0x8000, memory);
        h.cpu.set_x(2, operand);
        h.steps(3);
        (h.cpu.x(4), h.cpu.x(3))
    };
    // `LDSMAXB W2, W3, [X0]`: max(-128, 1) is 1.
    let (memory, old) = run(lse(0, 0, 4, 2, 3, 0), 0xbb80, 1);
    assert_eq!(memory, 0xbb01, "the signed maximum of -128 and 1 is 1");
    assert_eq!(old, 0x80, "and Rt takes the old byte");
    // `LDSMINB W2, W3, [X0]`: min(-128, 1) is -128, so nothing moves.
    let (memory, _) = run(lse(0, 0, 5, 2, 3, 0), 0xbb80, 1);
    assert_eq!(memory, 0xbb80, "the signed minimum of -128 and 1 is -128");
    // `LDUMAXB W2, W3, [X0]`: the operand's ninth bit is not part of it, so
    // max(0xff, 0x00) is 0xff. Unmasked, `0x100` would have won and stored a
    // zero byte.
    let (memory, _) = run(lse(0, 0, 6, 2, 3, 0), 0xbbff, 0x100);
    assert_eq!(memory, 0xbbff, "the operand contributes its low byte only");
}

/// The halfword forms move two bytes and leave the next two alone, and
/// `LDSMINH` compares at sixteen bits for the same reason `LDSMAXB` compares
/// at eight.
#[test]
fn the_halfword_atomics_move_a_halfword() {
    let h = Harness::new(
        Config::neoverse_n1(),
        &[
            movz(1, 0, 0x8000, 0),
            lse(1, 1, 0, 2, 3, 0), // SWPH W2, W3, [X0]
            ldr_x(4, 0, 0),
        ],
    );
    h.write64(0x8000, 0xaaaa_bbbb);
    h.cpu.set_x(2, 0x1111_2222);
    h.steps(3);
    assert_eq!(h.cpu.x(4), 0xaaaa_2222, "one halfword, and only one");
    assert_eq!(h.cpu.x(3), 0xbbbb, "the old halfword, zero-extended");

    // `LDSMINH W2, W3, [X0]` with `0x8000` in memory: min(-32768, 1) is
    // -32768. At the register width the loaded halfword would be +32768 and
    // the minimum would be 1.
    let h = Harness::new(
        Config::neoverse_n1(),
        &[movz(1, 0, 0x8000, 0), lse(1, 0, 5, 2, 3, 0), ldr_x(4, 0, 0)],
    );
    h.write64(0x8000, 0xcccc_8000);
    h.cpu.set_x(2, 1);
    h.steps(3);
    assert_eq!(h.cpu.x(4), 0xcccc_8000, "the halfword is negative");
}

/// A byte atomic still breaks a reservation, because it is a store.
///
/// The global monitor is what makes guest atomics work across cores, and an
/// instruction that wrote memory without going through `Exec::store` would be
/// invisible to it — so this asserts the plumbing rather than the arithmetic.
#[test]
fn a_byte_atomic_breaks_a_reservation_like_any_other_store() {
    // The control first, because "the store-exclusive failed" is what this
    // harness reports for half a dozen reasons that have nothing to do with
    // the atomic — a reservation never taken, an alignment fault, the wrong
    // granule. With a `NOP` where the atomic goes, the pair must *succeed*.
    let pair = |middle: u32| {
        let h = Harness::new(
            Config::neoverse_n1(),
            &[movz(1, 0, 0x8000, 0), ldxr_x(1, 0), middle, stxr_x(4, 5, 0)],
        );
        h.cpu.set_x(2, 1);
        h.steps(4);
        h.cpu.x(4)
    };
    assert_eq!(pair(NOP), 0, "the reservation stood over a NOP");
    // `LDADDB W2, W3, [X0]` into the reserved granule: a store, so it breaks
    // the monitor exactly as an ordinary one does.
    assert_eq!(pair(lse(0, 0, 0, 2, 3, 0)), 1, "the store-exclusive failed");
}

// ---------------------------------------------------------------------------
// Exception levels
// ---------------------------------------------------------------------------

/// `SVC` from EL1 with `SP_EL1` selected takes the `0x200` group, saves
/// `PSTATE` into `SPSR_EL1` and the *following* address into `ELR_EL1`, and
/// `ERET` puts both back.
#[test]
fn a_supervisor_call_from_el1_vectors_and_returns() {
    let h = Harness::a53(&[svc(7), movz(1, 0, 0x1234, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    // The handler: record a marker and return.
    h.write_program(0x4200, &[movz(1, 1, 0xabcd, 0), ERET]);

    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4200, "current EL with SP_ELx, synchronous");
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::SVC64);
    assert_eq!(regs.esr_el1 & 0xffff, 7, "the ISS carries the immediate");
    assert_eq!(regs.elr_el1, 4, "SVC returns past itself");
    assert_eq!(regs.spsr_el1 & 0xf, 0b0101, "EL1h");
    assert_eq!(regs.daif, daif::ALL, "every mask is set on entry");

    h.steps(2);
    assert_eq!(h.cpu.x(1), 0xabcd);
    assert_eq!(h.cpu.pc(), 4, "ERET went back to ELR_EL1");
    assert_eq!(h.cpu.sysregs().daif, 0, "ERET restored the masks");
    h.steps(1);
    assert_eq!(h.cpu.x(0), 0x1234);
}

/// The same call from EL0 takes a *different* vector group, and the return
/// puts the core back at EL0 on `SP_EL0`.
#[test]
fn a_supervisor_call_from_el0_takes_the_lower_el_vector() {
    let h = Harness::a53(&[svc(0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.el = El::El0;
    regs.spsel = false;
    regs.sp_el0 = 0x9000;
    regs.sp_el1 = 0xa000;
    h.cpu.set_sysregs(regs);
    h.write_program(0x4400, &[ERET]);

    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4400, "lower EL using AArch64, synchronous");
    assert_eq!(h.cpu.el(), El::El1);
    assert_eq!(h.cpu.sp(), 0xa000, "the handler runs on SP_EL1");
    assert_eq!(h.cpu.sysregs().spsr_el1 & 0xf, 0b0000, "EL0t");

    h.steps(1);
    assert_eq!(h.cpu.el(), El::El0);
    assert_eq!(h.cpu.sp(), 0x9000, "back on SP_EL0");
}

/// DDI 0487 D1.3: `PSTATE.I` masks an IRQ only at the level it targets. Taken
/// from EL0 it is not maskable, and a core that got this wrong would never
/// preempt a userspace loop.
#[test]
fn el0_cannot_mask_an_interrupt_that_targets_el1() {
    let h = Harness::a53(&[NOP]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.el = El::El1;
    regs.spsel = true;
    regs.daif = daif::ALL;
    h.cpu.set_sysregs(regs);
    h.cpu.set_interrupt(super::Lines::IRQ, true);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "at EL1 with I set, the IRQ is masked");

    let mut regs = h.cpu.sysregs();
    regs.el = El::El0;
    regs.spsel = false;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(0);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4480, "lower EL, IRQ vector, taken anyway");
}

#[test]
fn an_el0_write_to_an_el1_register_is_undefined() {
    let h = Harness::a53(&[msr(key(SysReg::Vbar), 0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.el = El::El0;
    regs.spsel = false;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4400);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
    assert_eq!(h.cpu.sysregs().vbar_el1, 0x4000, "the write did not happen");
}

#[test]
fn breakpoint_returns_to_itself_and_a_syscall_returns_past_itself() {
    let h = Harness::a53(&[brk(3)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::BRK64);
    assert_eq!(regs.elr_el1, 0, "BRK's preferred return is the BRK itself");
}

#[test]
fn a_pc_with_its_low_bits_set_raises_a_pc_alignment_fault() {
    let h = Harness::a53(&[NOP]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(2);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::PC_ALIGN);
    assert_eq!(h.cpu.sysregs().far_el1, 2);
}

// ---------------------------------------------------------------------------
// The MMU
// ---------------------------------------------------------------------------

/// Build a three-level table hierarchy: virtual 0..2 MiB identity-mapped as a
/// block so the program keeps running, and virtual 0x20_0000 mapped to
/// physical `target` through a level-3 page.
fn map_tables(h: &Harness, target: u64, leaf_attrs: u64) {
    const L1: u64 = 0x1_0000;
    const L2: u64 = 0x1_1000;
    const L3: u64 = 0x1_2000;
    h.write64(L1, L2 | desc::VALID | desc::TABLE);
    // Level-2 entry 0: a 2 MiB identity block covering the program.
    h.write64(L2, desc::VALID | desc::AF);
    // Level-2 entry 1: a table for virtual 0x20_0000.
    h.write64(L2 + 8, L3 | desc::VALID | desc::TABLE);
    h.write64(L3, target | desc::VALID | desc::TABLE | leaf_attrs);
    let mut regs = h.cpu.sysregs();
    regs.ttbr0 = L1;
    // T0SZ = T1SZ = 25 (39-bit halves), TG1 = 0b10 (4 KiB).
    regs.tcr = 25 | (25 << 16) | (0b10 << 30);
    regs.vbar_el1 = 0x4000;
    regs.sctlr |= sctlr::M;
    h.cpu.set_sysregs(regs);
}

/// `STTR Xt, [Xn, #simm]` — the unprivileged store.
const fn sttr_x(rt: u32, rn: u32, imm9: i32) -> u32 {
    0xf800_0800 | (((imm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt
}

/// `LDTR Xt, [Xn, #simm]`.
const fn ldtr_x(rt: u32, rn: u32, imm9: i32) -> u32 {
    0xf840_0800 | (((imm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt
}

#[test]
fn an_unprivileged_store_at_el1_is_checked_with_el0s_permissions() {
    // The whole point of `STTR`, and the reason a kernel is built out of it:
    // a page the kernel may write and a process may not must fault when the
    // kernel reaches it *on the process's behalf*. A core that treated it as
    // an ordinary store would let `copy_to_user` write anywhere.
    let h = Harness::a53(&[
        movz(1, 0, 0x20, 16), // x0 = 0x0020_0000
        str_x(1, 0, 0),       // an ordinary store: permitted at EL1
        sttr_x(1, 0, 0),      // the same address, EL0's permissions
    ]);
    // `AF` alone is `AP == 0b00`: read/write at EL1, nothing at EL0.
    map_tables(&h, 0x8000, desc::AF);
    h.write64(0x8000, 0);
    h.cpu.set_x(1, 0x1234);

    h.steps(2);
    assert_eq!(
        h.read64(0x8000),
        0x1234,
        "the privileged store went through"
    );

    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4200, "and the unprivileged one faulted");
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(regs.esr_el1 & 0x3f, 0b001111, "permission fault, level 3");
    assert_ne!(regs.esr_el1 & (1 << 6), 0, "WnR set: it was a write");
    assert_eq!(regs.far_el1, 0x20_0000);
}

#[test]
fn an_unprivileged_access_to_a_page_el0_may_reach_goes_through() {
    // The other half: `AP[1]` grants EL0 access, and then `LDTR` and `STTR`
    // are ordinary loads and stores.
    let h = Harness::a53(&[movz(1, 0, 0x20, 16), sttr_x(1, 0, 0), ldtr_x(2, 0, 0)]);
    map_tables(&h, 0x8000, desc::AF | (1 << desc::AP_SHIFT));
    h.cpu.set_x(1, 0xfeed_face);
    h.steps(3);
    assert_eq!(h.cpu.pc(), 12, "no exception was taken");
    assert_eq!(h.read64(0x8000), 0xfeed_face);
    assert_eq!(h.cpu.x(2), 0xfeed_face);
}

#[test]
fn the_unprivileged_forms_decode_and_disassemble_as_themselves() {
    // Bits 11:10 are what separates them from `STUR`/`LDUR`, and a table that
    // masked those bits off would decode `sttr` as `stur` and silently drop
    // the permission check.
    assert_eq!(sttr_x(31, 0, 0), 0xf800_081f, "sttr xzr, [x0]");
    let text = |word: u32| super::disasm::disassemble(word, 0, Features::ALL).text;
    assert_eq!(text(0xf800_081f), "sttr\txzr, [x0]");
    assert_eq!(text(0xf840_0801), "ldtr\tx1, [x0]");
    assert_eq!(
        text(0xf800_001f),
        "stur\txzr, [x0]",
        "and the unscaled form"
    );
}

#[test]
fn the_mmu_translates_a_load_through_three_levels() {
    let h = Harness::a53(&[
        movz(1, 0, 0x20, 16), // x0 = 0x0020_0000
        ldr_x(1, 0, 0),
    ]);
    map_tables(&h, 0x8000, desc::AF);
    h.write64(0x8000, 0x0bad_c0de);
    h.steps(2);
    assert_eq!(h.cpu.x(1), 0x0bad_c0de);
    let (hits, misses) = h.cpu.tlb_stats();
    assert!(misses > 0 && hits + misses > 0);
}

#[test]
fn an_unmapped_address_raises_a_translation_fault_naming_its_level() {
    let h = Harness::a53(&[
        movz(1, 0, 0x40, 16), // x0 = 0x0040_0000, level-2 entry 2: absent
        ldr_x(1, 0, 0),
    ]);
    map_tables(&h, 0x8000, desc::AF);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(regs.esr_el1 & 0x3f, 0b000110, "translation fault, level 2");
    assert_eq!(regs.far_el1, 0x40_0000);
    assert_eq!(regs.esr_el1 & (1 << 6), 0, "WnR clear: it was a read");
}

#[test]
fn a_write_to_a_read_only_page_reports_wnr() {
    let h = Harness::a53(&[
        movz(1, 0, 0x20, 16),
        str_x(0, 0, 0), // store into a read-only page
    ]);
    // AP = 0b10: read-only at EL1.
    map_tables(&h, 0x8000, desc::AF | (2 << desc::AP_SHIFT));
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 & 0x3f, 0b001111, "permission fault, level 3");
    assert_ne!(regs.esr_el1 & (1 << 6), 0, "WnR set: it was a write");
}

/// A `TLBI` must make the core see a table the guest just rewrote. Without the
/// generation bump the old translation would still be cached, which is the
/// classic emulator bug this test exists for.
#[test]
fn tlbi_makes_a_rewritten_descriptor_visible() {
    let h = Harness::a53(&[
        movz(1, 0, 0x20, 16),
        ldr_x(1, 0, 0),
        tlbi_vmalle1(),
        ldr_x(2, 0, 0),
    ]);
    map_tables(&h, 0x8000, desc::AF);
    h.write64(0x8000, 1);
    h.write64(0x9000, 2);
    h.steps(2);
    assert_eq!(h.cpu.x(1), 1);
    // Repoint the level-3 descriptor at a different page, then invalidate.
    h.write64(0x1_2000, 0x9000 | desc::VALID | desc::TABLE | desc::AF);
    h.steps(2);
    assert_eq!(h.cpu.x(2), 2);
}

/// `Cpu::flush_tlb` is the host's `TLBI`: a descriptor rewritten in RAM is
/// invisible until it, and visible after it, for the code page and the data
/// page alike, on every engine — the compiled ones fetch through a block
/// cache and load through a shadow TLB, and both have to let go.
#[test]
fn flush_tlb_makes_a_descriptor_the_host_rewrote_visible() {
    // Virtual 0x20_0000 is code and 0x20_1000 data; each is first mapped to
    // one physical page and then to another with different contents.
    const L3: u64 = 0x1_2000;
    let leaf = |pa: u64| pa | desc::VALID | desc::TABLE | desc::AF;
    let code = |imm: u32| {
        [
            movz(1, 1, imm, 0), // movz x1, #imm
            0xf940_0062,        // ldr x2, [x3]
            0x9100_04a5,        // add x5, x5, #1
            0x17ff_fffd,        // b 0x20_0000
        ]
    };
    let build = |engine: &str| {
        let props = Props::new()
            .with("cpu", "cortex-a53")
            .with("engine", engine);
        let cpu = Cpu::from_props(&props).expect("a part");
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        cpu.attach_space(Arc::new(space));
        let put = move |at: u64, value: u64, bytes: usize| {
            for (b, byte) in value.to_le_bytes().iter().take(bytes).enumerate() {
                ram.write_u8(at + b as u64, *byte).expect("in range");
            }
        };
        for (page, imm) in [(0x8000, 1), (0x9000, 2)] {
            for (i, word) in code(imm).iter().enumerate() {
                put(page + 4 * i as u64, u64::from(*word), 4);
            }
        }
        put(0xa000, 0x1111, 8);
        put(0xb000, 0x2222, 8);
        put(0x1_0000, 0x1_1000 | desc::VALID | desc::TABLE, 8);
        put(0x1_1000, desc::VALID | desc::AF, 8);
        put(0x1_1008, L3 | desc::VALID | desc::TABLE, 8);
        put(L3, leaf(0x8000), 8);
        put(L3 + 8, leaf(0xa000), 8);
        let mut regs = cpu.sysregs();
        regs.ttbr0 = 0x1_0000;
        regs.tcr = 25 | (25 << 16) | (0b10 << 30);
        regs.vbar_el1 = 0x4000;
        regs.sctlr |= sctlr::M;
        cpu.set_sysregs(regs);
        cpu.set_pc(0x20_0000);
        cpu.set_x(3, 0x20_1000);
        (cpu, put)
    };
    for engine in engines() {
        let (cpu, put) = build(engine);
        drive_by_run(&cpu, 600, 600);
        assert_eq!((cpu.x(1), cpu.x(2)), (1, 0x1111), "{engine}");
        // Repoint both leaves. Without maintenance the old translations are
        // still the ones in use.
        put(L3, leaf(0x9000), 8);
        put(L3 + 8, leaf(0xb000), 8);
        drive_by_run(&cpu, 600, 600);
        assert_eq!((cpu.x(1), cpu.x(2)), (1, 0x1111), "{engine}: no flush yet");
        let rounds = cpu.x(5);
        cpu.flush_tlb();
        drive_by_run(&cpu, 600, 600);
        assert_eq!(
            (cpu.x(1), cpu.x(2)),
            (2, 0x2222),
            "{engine}: after the flush"
        );
        assert!(cpu.x(5) > rounds + 20, "{engine}: the loop kept going");
        assert_eq!(cpu.pc() >> 12, 0x200, "{engine}: and never faulted");
    }
}

/// The debug seam: permission-free, side-effect free, and the identity when
/// the MMU is off.
#[test]
fn debug_translation_joins_the_shared_seam() {
    use rsemu_core::device::DebugTranslation;

    let h = Harness::a53(&[NOP]);
    assert_eq!(
        Device::debug_translate(&h.cpu, 0x1234),
        DebugTranslation::Identity,
        "with the MMU off there is nothing to translate"
    );

    // A leaf with no access flag and no EL0 permission: an ordinary access
    // would fault, and the debug walk still answers.
    map_tables(&h, 0x8000, 0);
    assert_eq!(
        Device::debug_translate(&h.cpu, 0x20_0123),
        DebugTranslation::Mapped(0x8123)
    );
    assert_eq!(
        Device::debug_translate(&h.cpu, 0x40_0000),
        DebugTranslation::Unmapped
    );
    // And it charged nothing.
    assert_eq!(h.cpu.cycles(), 0);
}

// ---------------------------------------------------------------------------
// The device surface
// ---------------------------------------------------------------------------

#[test]
fn properties_select_a_part_and_reject_an_unknown_one() -> Result<()> {
    let props = Props::new()
        .with("cpu", "neoverse-n1")
        .with("reset", 0x8000u64);
    let cpu = Cpu::from_props(&props)?;
    assert!(cpu.config().features.lse);
    assert_eq!(cpu.pc(), 0x8000);

    let bad = Props::new().with("cpu", "cortex-a9");
    assert!(Cpu::from_props(&bad).is_err());
    // A typo'd property is an error, not a silent no-op.
    let typo = Props::new().with("resest", 4u64);
    assert!(Cpu::from_props(&typo).is_err());
    Ok(())
}

#[test]
fn a_reset_returns_the_core_to_its_power_on_state() {
    let h = Harness::a53(&[movz(1, 0, 5, 0), movz(1, 1, 6, 0)]);
    h.steps(2);
    assert_eq!(h.cpu.x(0), 5);
    Device::reset(&h.cpu, ResetKind::Cold);
    assert_eq!(h.cpu.x(0), 0);
    assert_eq!(h.cpu.pc(), 0);
    assert_eq!(h.cpu.el(), El::El1);
    assert_eq!(h.cpu.sysregs().daif, daif::ALL);
}

#[test]
fn save_and_load_round_trip_to_an_identical_state() -> Result<()> {
    let h = Harness::a53(&[movz(1, 0, 0x1234, 0), movz(1, 1, 0x5678, 0), svc(1)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.ttbr0 = 0x1_0000;
    regs.tpidr_el0 = 0xfeed;
    h.cpu.set_sysregs(regs);
    h.cpu.set_sp(0x9000);
    h.cpu.set_interrupt(super::Lines::FIQ, true);
    h.steps(3);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name)?;
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
        h.cpu.save(&mut chunk)?;
    }
    let bytes = w.to_vec()?;

    let restored = Cpu::new(h.cpu.config());
    let reader = StateReader::new(&bytes)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    restored.load(&mut cr)?;
    cr.end()?;

    assert_eq!(restored.pc(), h.cpu.pc());
    assert_eq!(restored.x(0), h.cpu.x(0));
    assert_eq!(restored.sysregs(), h.cpu.sysregs());
    assert_eq!(restored.interrupts(), h.cpu.interrupts());

    let mut shape2 = MachineShape::new();
    shape2.add_device("cpu", CLASS.name)?;
    let mut w2 = StateWriter::new(shape2);
    {
        let mut chunk = w2.chunk("cpu", CLASS.name, CLASS.version)?;
        restored.save(&mut chunk)?;
    }
    assert_eq!(w2.to_vec()?, bytes, "a round trip must be a fixed point");
    Ok(())
}

#[test]
fn the_disassembler_reads_the_same_memory_the_core_fetches_from() {
    let h = Harness::a53(&[movz(1, 0, 0x2a, 0), ret(30)]);
    let listing = h.cpu.disassemble_physical(0, 2);
    assert_eq!(listing.len(), 2);
    assert_eq!(listing[0].text, "movz\tx0, #0x2a");
    assert_eq!(listing[1].text, "ret\tx30");
    // Through the MMU, at the virtual address `pc` reports.
    map_tables(&h, 0x8000, desc::AF);
    let listing = h.cpu.disassemble_virtual(0, 1);
    assert_eq!(listing[0].text, "movz\tx0, #0x2a");
}

#[test]
fn register_names_round_trip() {
    assert_eq!(X_NAMES.len(), 31);
    for (i, name) in X_NAMES.iter().enumerate() {
        assert_eq!(x_by_name(name), Some(i as u32));
    }
    assert_eq!(x_by_name("lr"), Some(30));
    assert_eq!(x_by_name("w5"), Some(5));
    // Neither of these is a general register, and pretending otherwise would
    // hand a caller a number that means different things in different
    // encodings.
    assert_eq!(x_by_name("sp"), None);
    assert_eq!(x_by_name("xzr"), None);
    assert_eq!(x_by_name("x31"), None);
}

#[test]
fn the_isa_description_covers_every_row() {
    let text = super::describe_isa();
    for op in super::isa::Op::ALL {
        assert!(text.contains(op.summary()), "{op:?} is not described");
    }
    for spec in super::sysreg::SYSREGS {
        assert!(text.contains(spec.reg.name()));
    }
}

/// A bus access nothing answers becomes an external-abort data abort rather
/// than a plausible-looking zero.
#[test]
fn an_access_off_the_end_of_the_map_is_an_external_abort() {
    let h = Harness::a53(&[movz(1, 0, 0x40, 16), ldr_x(1, 0, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200);
    assert_eq!(h.cpu.sysregs().esr_el1 & 0x3f, 0b010000);
    assert_eq!(h.cpu.bus_faults(), 1);
}

/// Cycles are charged per bus access, not per instruction: a load costs the
/// fetch plus the access, and a walk costs its descriptor reads on top.
#[test]
fn cycles_count_bus_accesses() {
    let h = Harness::a53(&[NOP, ldr_x(1, 31, 0)]);
    h.cpu.set_sp(0x8000);
    h.steps(1);
    assert_eq!(h.cpu.cycles(), 1, "a NOP is one fetch");
    h.steps(1);
    assert_eq!(h.cpu.cycles(), 3, "a load is a fetch and an access");

    let h = Harness::a53(&[movz(1, 0, 0x20, 16), ldr_x(1, 0, 0)]);
    map_tables(&h, 0x8000, desc::AF);
    h.steps(2);
    // Two fetches (the first through a level-2 block, the second from the TLB)
    // plus the load, plus the walks: strictly more than the four a core
    // without an MMU would charge.
    assert!(h.cpu.cycles() > 4, "the table walks were charged");
}

#[test]
fn the_sysreg_and_instruction_tables_are_reachable_from_the_registry() -> Result<()> {
    let mut reg = rsemu_core::registry::Registry::new();
    super::register(&mut reg)?;
    assert!(reg.get(CLASS.name).is_some());
    // The schema exists and names the same class.
    let _ = super::schema();
    Ok(())
}

#[test]
fn currentel_and_the_pstate_views_read_back() {
    let h = Harness::a53(&[
        mrs(key(SysReg::CurrentEl), 0),
        mrs(key(SysReg::DaifReg), 1),
        movz(1, 2, 0xf000, 16), // NZCV, all four set
        msr(key(SysReg::NzcvReg), 2),
        mrs(key(SysReg::NzcvReg), 3),
    ]);
    h.steps(5);
    assert_eq!(h.cpu.x(0), 1 << 2, "EL1");
    assert_eq!(h.cpu.x(1), daif::ALL);
    assert_eq!(h.cpu.x(3), 0xf000_0000);
    assert!(h.cpu.sysregs().nzcv.n());
}

#[test]
fn wfi_stalls_until_an_interrupt_arrives() {
    let h = Harness::a53(&[0xd503_207f, movz(1, 0, 1, 0)]);
    h.steps(1);
    assert!(h.cpu.is_waiting());
    let before = h.cpu.pc();
    h.steps(3);
    assert_eq!(h.cpu.pc(), before, "still stalled");
    h.cpu.set_interrupt(super::Lines::IRQ, true);
    h.steps(1);
    assert!(!h.cpu.is_waiting());
}

/// The user-mode seam: with `SYSCALL` armed, an `SVC` leaves the core instead
/// of vectoring, and the resume address is past the instruction.
#[test]
fn an_armed_svc_exits_instead_of_vectoring() {
    use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};

    let h = Harness::a53(&[svc(42), movz(1, 0, 1, 0)]);
    h.cpu.set_exit_mask(ExitMask::USER);
    let (_, exit) = h.cpu.step_to_exit();
    let exit = exit.expect("the SVC exited");
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(h.cpu.pc(), 4, "resumed past the SVC");
    assert_eq!(h.cpu.el(), El::El1, "no exception was taken");
}

/// An exit on the first instruction of a budget is reported, whatever that
/// step charged: `run_to_exit_ticks` collects the exit before it reads a
/// zero-tick step as "nothing to run". An `SVC`, and a fetch from an unmapped
/// page — the step the A-profile core once lost.
#[test]
fn run_to_exit_ticks_reports_an_exit_on_the_first_step() {
    use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};

    let h = Harness::a53(&[0xd400_0001]); // svc #0
    h.cpu.set_exit_mask(ExitMask::USER);
    let run = h.cpu.run_to_exit_ticks(100);
    assert_eq!(run.exit.map(|e| e.reason), Some(ExitReason::SYSCALL));
    assert!(run.consumed.ticks >= 1 && run.consumed.ticks < 100);

    let h = Harness::a53(&[NOP]);
    map_tables(&h, 0x8000, desc::AF);
    h.cpu.set_pc(0x40_0000); // past the level-3 table: unmapped
    h.cpu.set_exit_mask(ExitMask::USER);
    let run = h.cpu.run_to_exit_ticks(100);
    let exit = run.exit.expect("the fetch fault left the core");
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.pc, 0x40_0000);
}

/// The `exc` trace channel counts each exception delivered into the guest
/// once, synchronous ones under their `ESR_EL1.EC` name and interrupts apart —
/// and not one the exit mask handed to the host, which the guest never saw.
/// A reset is not a reason to forget them: the counters are wiring.
#[test]
fn every_exception_taken_is_counted_once_for_the_exc_channel() {
    use rsemu_core::exec::{ExitMask, ExitingCore};
    let _exc = rsemu_core::trace::counting_exceptions();
    let h = Harness::a53(&[svc(1), brk(2), msr(key(SysReg::Vbar), 0), NOP, svc(3)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    // An SVC and a BRK at EL1, each stepped on its own: the handler slots
    // are zeroed words, so letting the core run on would take an
    // `UNDEFINED` per step and count those too.
    h.steps(1);
    h.cpu.set_pc(4);
    h.steps(1);
    // An EL0 write to an EL1 register: `UNDEFINED`, so EC 0 from below.
    let mut regs = h.cpu.sysregs();
    regs.el = El::El0;
    regs.spsel = false;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(8);
    h.steps(1);
    // Both interrupts at once, unmasked at EL1: FIQ wins, then IRQ.
    let mut regs = h.cpu.sysregs();
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(12);
    h.cpu.set_interrupt(super::Lines::IRQ, true);
    h.cpu.set_interrupt(super::Lines::FIQ, true);
    h.steps(1);
    h.cpu.set_interrupt(super::Lines::FIQ, false);
    let mut regs = h.cpu.sysregs();
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    h.cpu.set_interrupt(super::Lines::IRQ, false);
    // An SVC the exit mask takes out of the core: not the guest's.
    h.cpu.set_exit_mask(ExitMask::USER);
    h.cpu.set_pc(16);
    let (_, exit) = h.cpu.step_to_exit();
    assert!(exit.is_some(), "the SVC left the core");
    h.cpu.reset(ResetKind::Cold);

    let rows: Vec<_> = h
        .cpu
        .exceptions()
        .expect("an AArch64 core counts")
        .into_iter()
        .map(|r| (r.name, r.asynchronous, r.count))
        .collect();
    if cfg!(feature = "trace") {
        assert_eq!(
            rows,
            [
                ("unknown".into(), false, 1),
                ("svc-a64".into(), false, 1),
                ("brk".into(), false, 1),
                ("irq".into(), true, 1),
                ("fiq".into(), true, 1),
            ]
        );
    } else {
        assert!(rows.is_empty(), "no counters compiled in");
    }
}

/// An exception class without a short name reads as its number, and the
/// names that are spelled are the Arm ARM's classes.
#[test]
fn an_unnamed_exception_class_reads_as_its_number() {
    assert_eq!(
        super::exception_class_name(ec::DABT_LOWER),
        "data-abort-lower"
    );
    assert_eq!(super::exception_class_name(ec::SYSREG), "sysreg-trap");
    assert_eq!(super::exception_class_name(0x0a), "ec-0x0a");
    assert_eq!(super::exception_class_name(0x3f), "ec-0x3f");
}

#[test]
fn every_named_part_constructs_and_names_itself() {
    let mut seen: Vec<u64> = Vec::new();
    for (name, build) in Config::PARTS {
        let cfg = build();
        assert!(Config::by_name(name).is_some());
        seen.push(cfg.midr);
        // Every part must at least decode the base set.
        assert!(super::isa::decode(NOP, cfg.features).is_some());
    }
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), Config::PARTS.len(), "MIDRs must be distinct");
    assert!(Features::NONE.has(super::isa::Feat::Base));
}

#[test]
fn a_memory_read_with_debug_attributes_does_not_charge_the_core() {
    let h = Harness::a53(&[NOP]);
    let space = h.cpu.space().expect("attached");
    let attrs = rsemu_core::space::MemAttrs::DEBUG;
    assert!(space.read(0, Width::U32, attrs).is_ok());
    assert_eq!(h.cpu.cycles(), 0);
}

// ---------------------------------------------------------------------------
// Scalar floating point
// ---------------------------------------------------------------------------
//
// The interesting cases here are the ones a reasonable guess gets wrong:
// `CPACR_EL1` traps the *first* floating-point instruction a guest executes
// and does not report `UNDEFINED` while doing it; `FMOV` between the register
// files insists the two widths match; a scalar write zeroes the rest of the
// destination; and the two `MOVI`-shaped `FMOV` forms that reach the top half
// of a vector register are the only writes that do not.

/// Assemble the `ptype` field for a precision.
const PT_S: u32 = 0b00;
const PT_D: u32 = 0b01;

const fn fp_two_src(base: u32, ptype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    base | (ptype << 22) | (rm << 16) | (rn << 5) | rd
}
const fn fadd(ptype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_two_src(0x1e20_2800, ptype, rd, rn, rm)
}
const fn fmul(ptype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_two_src(0x1e20_0800, ptype, rd, rn, rm)
}
const fn fdiv(ptype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_two_src(0x1e20_1800, ptype, rd, rn, rm)
}
const fn fmov_to_fp(sf: u32, ptype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1e27_0000 | (ptype << 22) | (rn << 5) | rd
}
const fn fmov_to_gp(sf: u32, ptype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1e26_0000 | (ptype << 22) | (rn << 5) | rd
}
const fn fmov_hi_to_gp(rd: u32, rn: u32) -> u32 {
    0x9eae_0000 | (rn << 5) | rd
}
const fn fmov_gp_to_hi(rd: u32, rn: u32) -> u32 {
    0x9eaf_0000 | (rn << 5) | rd
}
const fn fcmp(ptype: u32, rn: u32, rm: u32) -> u32 {
    0x1e20_2000 | (ptype << 22) | (rm << 16) | (rn << 5)
}
const fn fcvtzs(sf: u32, ptype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1e38_0000 | (ptype << 22) | (rn << 5) | rd
}
const fn scvtf(sf: u32, ptype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1e22_0000 | (ptype << 22) | (rn << 5) | rd
}
const fn fcvt(dst: u32, src: u32, rd: u32, rn: u32) -> u32 {
    0x1e22_4000 | (src << 22) | (dst << 15) | (rn << 5) | rd
}
const fn fmov_imm(ptype: u32, rd: u32, imm8: u32) -> u32 {
    0x1e20_1000 | (ptype << 22) | (imm8 << 13) | rd
}
const fn ldr_v_imm(size: u32, opc1: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    (size << 30) | 0x3d40_0000 | (opc1 << 23) | (imm12 << 10) | (rn << 5) | rt
}
const fn str_v_imm(size: u32, opc1: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    (size << 30) | 0x3d00_0000 | (opc1 << 23) | (imm12 << 10) | (rn << 5) | rt
}

/// Enable EL0 and EL1 access to SIMD and floating point, the way firmware does.
fn enable_fp(h: &Harness) {
    let mut regs = h.cpu.sysregs();
    regs.cpacr = 3 << 20;
    h.cpu.set_sysregs(regs);
}

/// Bits of a `binary64` value, written with a host float only so the test
/// reads as arithmetic. The core never sees one.
fn d(value: f64) -> u64 {
    value.to_bits()
}

/// `CPACR_EL1.FPEN` resets to zero, so the first floating-point instruction a
/// guest executes traps — and it traps with exception class 0x07, which Linux
/// tells apart from an undefined instruction to decide whether to restore a
/// process's FP registers. Reporting `UNKNOWN` instead would turn a lazily
/// switched FPU into a SIGILL.
#[test]
fn floating_point_is_trapped_until_cpacr_enables_it() {
    let h = Harness::a53(&[fadd(PT_D, 0, 0, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x2000;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::FP_ACCESS);
    // ISS is zero for an A64 access (CV clear, COND RES0), and the return
    // address is the faulting instruction rather than the one after it: a
    // handler that enables access must be able to re-execute it.
    assert_eq!(regs.esr_el1 & 0x01ff_ffff, 0);
    assert_eq!(regs.elr_el1, 0);
    // Taken from EL1 with SP_EL1 selected: the `0x200` group.
    assert_eq!(h.cpu.pc(), 0x2200);

    // With `FPEN` set to `0b11` the same instruction retires.
    let h = Harness::a53(&[fadd(PT_D, 0, 0, 0)]);
    enable_fp(&h);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1, 0);
    assert_eq!(h.cpu.pc(), 4);
}

/// `FPEN == 0b01` traps at EL0 only, and `0b10` traps at both — the encoding
/// that looks like it should mean something different and does not.
#[test]
fn the_fpen_field_has_two_encodings_that_trap_everywhere() {
    for (fpen, el1_traps, el0_traps) in [
        (0b00u64, true, true),
        (0b01, false, true),
        (0b10, true, true),
        (0b11, false, false),
    ] {
        let mut regs = super::sysreg::SysRegs::new();
        regs.cpacr = fpen << 20;
        regs.el = El::El1;
        assert_eq!(regs.fp_access_trapped(), el1_traps, "EL1, FPEN {fpen:#b}");
        regs.el = El::El0;
        assert_eq!(regs.fp_access_trapped(), el0_traps, "EL0, FPEN {fpen:#b}");
    }
}

/// A part without `FEAT_FP` must not decode a floating-point instruction at
/// all, and must say so in `ID_AA64PFR0_EL1`. That is how a guest probes.
#[test]
fn floating_point_exists_only_on_a_part_that_has_it() {
    let bare = Config::armv8_0();
    assert!(!bare.features.fp);
    assert!(super::isa::decode(fadd(PT_D, 0, 0, 0), bare.features).is_none());
    // `ID_AA64PFR0_EL1.FP` is bits 19:16, and `0b1111` is *not implemented*.
    assert_eq!((bare.id_aa64pfr0() >> 16) & 0xf, 0xf);
    assert_eq!((Config::cortex_a53().id_aa64pfr0() >> 16) & 0xf, 0);

    // On the bare part it is UNDEFINED even with `CPACR_EL1` wide open, which
    // is the distinction between "not allowed" and "not there".
    let h = Harness::new(bare, &[fadd(PT_D, 0, 0, 0)]);
    enable_fp(&h);
    let mut regs = h.cpu.sysregs();
    regs.cpacr = 3 << 20;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
}

/// Arithmetic through the whole path: a general register into a `D` register,
/// three operations, and back out.
#[test]
fn scalar_arithmetic_runs_through_the_register_file() {
    let h = Harness::a53(&[
        movz(1, 0, 0x4000, 48), // 2.0
        movz(1, 1, 0x4008, 48), // 3.0
        fmov_to_fp(1, PT_D, 0, 0),
        fmov_to_fp(1, PT_D, 1, 1),
        fadd(PT_D, 2, 0, 1), // 5.0
        fmul(PT_D, 3, 0, 1), // 6.0
        fdiv(PT_D, 4, 1, 0), // 1.5
        fmov_to_gp(1, PT_D, 2, 2),
        fmov_to_gp(1, PT_D, 3, 3),
        fmov_to_gp(1, PT_D, 4, 4),
    ]);
    enable_fp(&h);
    h.steps(10);
    assert_eq!(h.cpu.x(2), d(5.0));
    assert_eq!(h.cpu.x(3), d(6.0));
    assert_eq!(h.cpu.x(4), d(1.5));
    // The `V` registers hold what the arithmetic put there, with nothing above.
    assert_eq!(h.cpu.v(2), u128::from(d(5.0)));
}

/// DDI 0487 C1.2.2: a scalar write zeroes the rest of the destination
/// register. It is guest-visible and software relies on it — and
/// `FMOV Vd.D[1], Xn` is the one write that does not.
#[test]
fn a_scalar_write_zeroes_the_rest_and_the_high_move_does_not() {
    let h = Harness::a53(&[
        movz(1, 0, 0x4000, 48),
        fmov_to_fp(1, PT_D, 0, 0),
        fmov_gp_to_hi(0, 0), // V0.D[1] = the same bits
        fadd(PT_S, 1, 0, 0), // a 32-bit write to V1
        fmov_hi_to_gp(1, 0), // read V0.D[1] back
    ]);
    enable_fp(&h);
    h.cpu.set_v(1, u128::MAX);
    h.steps(5);
    // `FMOV Vd.D[1], Xn` merged: both halves of V0 are set.
    assert_eq!(h.cpu.v(0), (u128::from(d(2.0)) << 64) | u128::from(d(2.0)));
    assert_eq!(h.cpu.x(1), d(2.0));
    // The 32-bit `FADD` cleared everything above its result.
    assert_eq!(h.cpu.v(1) >> 32, 0);
}

/// `FMOV` between the register files moves bits and rounds nothing, so the
/// widths must agree: `W`↔`S` and `X`↔`D` exist and `X`↔`S` does not.
#[test]
fn fmov_between_the_files_refuses_mismatched_widths() {
    // `FMOV X0, S0` — 64-bit general, 32-bit floating point.
    let h = Harness::a53(&[fmov_to_gp(1, PT_S, 0, 0)]);
    enable_fp(&h);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);

    // `FMOV W0, S0` is the allocated pair, and it zero-extends into `X0`.
    let h = Harness::a53(&[fmov_to_gp(0, PT_S, 0, 0)]);
    enable_fp(&h);
    h.cpu.set_v(0, 0xffff_ffff_dead_beef);
    h.steps(1);
    assert_eq!(h.cpu.x(0), 0xdead_beef);
}

/// The unallocated `ptype` is `UNDEFINED`, and so is half precision, which
/// needs `FEAT_FP16` this core does not have — even though `FCVT` to and from
/// half works, because that is Armv8.0-A.
#[test]
fn half_precision_arithmetic_is_undefined_but_conversion_is_not() {
    const PT_H: u32 = 0b11;
    const PT_BAD: u32 = 0b10;
    for ptype in [PT_H, PT_BAD] {
        let h = Harness::a53(&[fadd(ptype, 0, 0, 0)]);
        enable_fp(&h);
        h.steps(1);
        assert_eq!(
            h.cpu.sysregs().esr_el1 >> 26,
            ec::UNKNOWN,
            "ptype {ptype:#b} must not do arithmetic"
        );
    }
    // `FCVT H0, D0` then `FCVT D1, H0`: 1.5 survives the round trip, and the
    // intermediate really is the binary16 encoding.
    let h = Harness::a53(&[
        movz(1, 0, 0x3ff8, 48),
        fmov_to_fp(1, PT_D, 0, 0),
        fcvt(PT_H, PT_D, 1, 0),
        fmov_to_gp(0, PT_S, 1, 1),
        fcvt(PT_D, PT_H, 2, 1),
        fmov_to_gp(1, PT_D, 2, 2),
    ]);
    enable_fp(&h);
    h.steps(6);
    assert_eq!(h.cpu.x(1) & 0xffff, 0x3e00, "1.5 as binary16");
    assert_eq!(h.cpu.x(2), d(1.5));
    // A conversion to the precision it came from is unallocated.
    let h = Harness::a53(&[fcvt(PT_D, PT_D, 0, 0)]);
    enable_fp(&h);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
}

/// `FCMP` writes `NZCV` in a pattern no integer comparison produces: unordered
/// sets `C` **and** `V`, which is what makes `B.VS` the "was there a NaN" test.
#[test]
fn a_floating_point_compare_sets_c_and_v_when_unordered() {
    let h = Harness::a53(&[
        movz(1, 0, 0x7ff8, 48), // a quiet NaN
        fmov_to_fp(1, PT_D, 0, 0),
        fcmp(PT_D, 0, 0),
    ]);
    enable_fp(&h);
    h.steps(3);
    assert_eq!(h.flags(), Nzcv::new(false, false, true, true));
    // The comparison of a NaN with itself is unordered rather than equal, and
    // `FCMP` does not raise on a quiet one.
    assert_eq!(h.cpu.sysregs().fpsr, 0);
}

/// `FPSR` is sticky and `FPCR` selects the rounding direction, both through
/// the ordinary system-register path.
#[test]
fn fpcr_selects_the_rounding_and_fpsr_accumulates() {
    let h = Harness::a53(&[
        movz(1, 0, 0x3ff0, 48), // 1.0
        movz(1, 1, 0x4008, 48), // 3.0
        fmov_to_fp(1, PT_D, 0, 0),
        fmov_to_fp(1, PT_D, 1, 1),
        fdiv(PT_D, 2, 0, 1),
        fmov_to_gp(1, PT_D, 2, 2),
    ]);
    enable_fp(&h);
    h.steps(6);
    assert_eq!(h.cpu.x(2), 0x3fd5_5555_5555_5555, "1/3, round to nearest");
    // Inexact, and nothing else.
    assert_eq!(h.cpu.sysregs().fpsr, 1 << 4);

    // Round toward +infinity. Arm's encoding is `01`, which is x86's
    // round-toward-*negative* — the mistake this asserts against.
    let h = Harness::new(
        Config::cortex_a53(),
        &[
            movz(1, 0, 0x3ff0, 48),
            movz(1, 1, 0x4008, 48),
            fmov_to_fp(1, PT_D, 0, 0),
            fmov_to_fp(1, PT_D, 1, 1),
            fdiv(PT_D, 2, 0, 1),
            fmov_to_gp(1, PT_D, 2, 2),
        ],
    );
    let mut regs = h.cpu.sysregs();
    regs.cpacr = 3 << 20;
    regs.fpcr = 1 << 22;
    h.cpu.set_sysregs(regs);
    h.steps(6);
    assert_eq!(h.cpu.x(2), 0x3fd5_5555_5555_5556);
}

/// The bits of `FPCR` this core does not implement are RES0: a guest that
/// writes an exception-enable bit reads back zero and can tell. `AHP` is
/// implemented on every part with floating point, and `FZ16` only with
/// `FEAT_FP16`, which a Cortex-A53 does not have.
#[test]
fn the_unimplemented_fpcr_bits_read_back_as_zero() {
    let h = Harness::a53(&[
        movn(1, 0, 0, 0), // all ones
        msr(key(SysReg::Fpcr), 0),
        mrs(key(SysReg::Fpcr), 1),
        msr(key(SysReg::Fpsr), 0),
        mrs(key(SysReg::Fpsr), 2),
    ]);
    enable_fp(&h);
    h.steps(5);
    assert_eq!(h.cpu.x(1), super::fp::fpcr::WRITABLE);
    assert_eq!(h.cpu.x(2), super::fp::fpsr::WRITABLE);
    assert_eq!(h.cpu.x(1) & (1 << 26), 1 << 26, "AHP sticks");
    assert_eq!(h.cpu.x(1) & (1 << 19), 0, "FZ16 does not");
}

/// A conversion out of range saturates and a NaN converts to zero, both with
/// invalid raised — which is `IntOverflow::SaturateNanZero` reaching the guest.
#[test]
fn a_float_to_integer_conversion_saturates() {
    let h = Harness::a53(&[
        movz(1, 0, 0x7ff0, 48), // +inf
        fmov_to_fp(1, PT_D, 0, 0),
        fcvtzs(1, PT_D, 1, 0),
        movz(1, 2, 0x7ff8, 48), // a quiet NaN
        fmov_to_fp(1, PT_D, 2, 2),
        fcvtzs(1, PT_D, 3, 2),
        scvtf(1, PT_D, 4, 1), // i64::MAX back to a double
        fmov_to_gp(1, PT_D, 4, 4),
    ]);
    enable_fp(&h);
    h.steps(8);
    assert_eq!(h.cpu.x(1), 0x7fff_ffff_ffff_ffff);
    assert_eq!(h.cpu.x(3), 0);
    // `i64::MAX` is not representable in `binary64`, so `SCVTF` rounds it up
    // to 2^63 — a value that would not fit back in a signed integer.
    assert_eq!(h.cpu.x(4), 0x43e0_0000_0000_0000);
    assert_eq!(h.cpu.sysregs().fpsr & 1, 1, "invalid was raised");
}

/// `FMOV` with an immediate expands eight bits into the destination's format,
/// so the same encoding is a different number at each precision.
#[test]
fn the_move_immediate_expands_per_precision() {
    let h = Harness::a53(&[
        fmov_imm(PT_D, 0, 0x70),
        fmov_to_gp(1, PT_D, 0, 0),
        fmov_imm(PT_S, 1, 0x70),
        fmov_to_gp(0, PT_S, 1, 1),
    ]);
    enable_fp(&h);
    h.steps(4);
    assert_eq!(h.cpu.x(0), d(1.0));
    assert_eq!(h.cpu.x(1), u64::from(1.0f32.to_bits()));
}

/// A 128-bit load and store move all sixteen bytes, and the `Q` width is the
/// one spelled across two non-adjacent fields.
#[test]
fn a_quadword_load_and_store_move_the_whole_register() {
    let h = Harness::a53(&[
        ldr_v_imm(0, 1, 0, 31, 0), // ldr q0, [sp]
        str_v_imm(0, 1, 0, 31, 1), // str q0, [sp, #16]
        ldr_v_imm(3, 0, 1, 31, 2), // ldr d1, [sp, #16]
    ]);
    enable_fp(&h);
    h.cpu.set_sp(0x800);
    h.write64(0x800, 0x0011_2233_4455_6677);
    h.write64(0x808, 0x8899_aabb_ccdd_eeff);
    h.steps(3);
    assert_eq!(
        h.cpu.v(0),
        (0x8899_aabb_ccdd_eeffu128 << 64) | 0x0011_2233_4455_6677
    );
    assert_eq!(h.read64(0x810), 0x0011_2233_4455_6677);
    assert_eq!(h.read64(0x818), 0x8899_aabb_ccdd_eeff);
    // The `D` load took only the low half and zeroed the rest.
    assert_eq!(h.cpu.v(1), 0x0011_2233_4455_6677);
}

/// A `Q` access must be aligned to sixteen bytes when `SCTLR_EL1.A` is set,
/// and the width it is checked against is the access the guest asked for
/// rather than the eight-byte pieces the bus sees.
#[test]
fn a_quadword_access_is_checked_against_sixteen_bytes() {
    let h = Harness::a53(&[ldr_v_imm(0, 1, 0, 0, 0)]);
    enable_fp(&h);
    let mut regs = h.cpu.sysregs();
    regs.sctlr |= sctlr::A;
    regs.cpacr = 3 << 20;
    h.cpu.set_sysregs(regs);
    h.cpu.set_x(0, 8); // eight-byte aligned, not sixteen
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(h.cpu.sysregs().far_el1, 8);
}

/// The disassembler prints the SIMD&FP register file at the width the encoding
/// names, which is the whole reason A64's floating-point mnemonics carry no
/// suffix.
#[test]
fn the_disassembler_names_the_floating_point_width() {
    let text = |word: u32| super::disasm::disassemble(word, 0, Features::ALL).text;
    assert_eq!(text(fadd(PT_D, 0, 1, 2)), "fadd\td0, d1, d2");
    assert_eq!(text(fadd(PT_S, 0, 1, 2)), "fadd\ts0, s1, s2");
    assert_eq!(text(fcvt(PT_D, PT_S, 0, 1)), "fcvt\td0, s1");
    assert_eq!(text(fcvtzs(1, PT_D, 0, 1)), "fcvtzs\tx0, d1");
    assert_eq!(text(fcvtzs(0, PT_S, 0, 1)), "fcvtzs\tw0, s1");
    assert_eq!(text(scvtf(1, PT_D, 0, 1)), "scvtf\td0, x1");
    assert_eq!(text(fmov_hi_to_gp(0, 1)), "fmov\tx0, v1.d[1]");
    assert_eq!(text(fmov_gp_to_hi(0, 1)), "fmov\tv0.d[1], x1");
    assert_eq!(text(ldr_v_imm(0, 1, 0, 1, 1)), "ldr\tq0, [x1, #0x10]");
    assert_eq!(text(ldr_v_imm(0, 0, 0, 1, 1)), "ldr\tb0, [x1, #0x1]");
    // An unallocated `ptype` prints the register as unknown rather than
    // guessing a width the encoding does not name.
    assert!(text(fadd(0b10, 0, 1, 2)).contains("v0.?"));
    // A part without floating point does not disassemble one at all.
    let bare = super::disasm::disassemble(fadd(PT_D, 0, 1, 2), 0, Features::NONE);
    assert!(bare.text.starts_with(".word"));
}

/// `LDNP`/`STNP` are the non-temporal pair, and the signed-word form has no
/// non-temporal counterpart — so `opc == 0b01` must stay UNDEFINED.
#[test]
fn the_non_temporal_pair_exists_and_its_signed_form_does_not() {
    use super::isa::{Op, decode};
    assert_eq!(decode(0x2900_0000, Features::ALL).unwrap().op, Op::StpWOff);
    assert_eq!(decode(0x2800_0000, Features::ALL).unwrap().op, Op::StnpW);
    assert_eq!(decode(0x2840_0000, Features::ALL).unwrap().op, Op::LdnpW);
    assert_eq!(decode(0xa840_0000, Features::ALL).unwrap().op, Op::LdnpX);
    assert_eq!(decode(0x2c40_0000, Features::ALL).unwrap().op, Op::LdnpV);
    // `LDPSW` exists; `LDNPSW` does not.
    assert_eq!(decode(0x6940_0000, Features::ALL).unwrap().op, Op::LdpswOff);
    assert!(decode(0x6840_0000, Features::ALL).is_none());
}

/// The state chunk carries the whole SIMD&FP file, `FPCR` and `FPSR`, and a
/// round trip is a fixed point.
#[test]
fn the_floating_point_state_survives_a_snapshot() -> Result<()> {
    let h = Harness::a53(&[]);
    enable_fp(&h);
    for i in 0..32u32 {
        h.cpu
            .set_v(i, (u128::from(i) << 100) | u128::from(0xdead_beefu32) << i);
    }
    let mut regs = h.cpu.sysregs();
    regs.fpcr = 1 << 22;
    regs.fpsr = 0x11;
    h.cpu.set_sysregs(regs);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name)?;
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
        h.cpu.save(&mut chunk)?;
    }
    let bytes = w.to_vec()?;

    let restored = Cpu::new(h.cpu.config());
    let reader = StateReader::new(&bytes)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    restored.load(&mut cr)?;
    cr.end()?;

    for i in 0..32u32 {
        assert_eq!(restored.v(i), h.cpu.v(i), "V{i}");
    }
    assert_eq!(restored.sysregs(), h.cpu.sysregs());

    let mut shape2 = MachineShape::new();
    shape2.add_device("cpu", CLASS.name)?;
    let mut w2 = StateWriter::new(shape2);
    {
        let mut chunk = w2.chunk("cpu", CLASS.name, CLASS.version)?;
        restored.save(&mut chunk)?;
    }
    assert_eq!(w2.to_vec()?, bytes, "a round trip must be a fixed point");
    Ok(())
}

/// The fixed-point conversions, which have no Rust spelling and so are not
/// covered by the built corpus: `SCVTF <Dd>, <Xn>, #fbits` reads the integer
/// as a fixed-point value with `fbits` fraction bits, and `FCVTZS` is its
/// inverse.
#[test]
fn the_fixed_point_conversions_scale_by_a_power_of_two() {
    const fn scvtf_fix(sf: u32, ptype: u32, rd: u32, rn: u32, fbits: u32) -> u32 {
        (sf << 31) | 0x1e02_0000 | (ptype << 22) | ((64 - fbits) << 10) | (rn << 5) | rd
    }
    const fn fcvtzs_fix(sf: u32, ptype: u32, rd: u32, rn: u32, fbits: u32) -> u32 {
        (sf << 31) | 0x1e18_0000 | (ptype << 22) | ((64 - fbits) << 10) | (rn << 5) | rd
    }
    let h = Harness::a53(&[
        movz(1, 0, 3, 0),
        scvtf_fix(1, PT_D, 0, 0, 1), // 3 with one fraction bit is 1.5
        fmov_to_gp(1, PT_D, 1, 0),
        fcvtzs_fix(1, PT_D, 2, 0, 2), // 1.5 with two fraction bits is 6
        movn(1, 3, 0, 0),             // -1
        scvtf_fix(1, PT_D, 1, 3, 4),  // -1 with four fraction bits is -1/16
        fmov_to_gp(1, PT_D, 4, 1),
    ]);
    enable_fp(&h);
    h.steps(7);
    assert_eq!(h.cpu.x(1), d(1.5));
    assert_eq!(h.cpu.x(2), 6);
    assert_eq!(h.cpu.x(4), d(-0.0625));

    // A 32-bit form may not name more than 32 fraction bits: DDI 0487 makes
    // the top bit of `scale` mandatory when `sf` is clear.
    let h = Harness::a53(&[scvtf_fix(0, PT_S, 0, 0, 33)]);
    enable_fp(&h);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
}

/// `CPACR_EL1.FPEN` traps an `MRS` of `FPCR` too, not only the instructions
/// that use the registers. A kernel saving floating-point context reads `FPSR`
/// before it reads a single `V` register, so a trap that let that read through
/// would make lazy context switching see the wrong process's state.
#[test]
fn the_access_trap_covers_fpcr_and_fpsr_as_well() {
    let h = Harness::a53(&[mrs(key(SysReg::Fpcr), 0)]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS);

    let h = Harness::a53(&[msr(key(SysReg::Fpsr), 0)]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS);

    // An unrelated system register is not trapped by it.
    let h = Harness::a53(&[mrs(key(SysReg::Midr), 0)]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1, 0);
    assert_eq!(h.cpu.x(0), Config::cortex_a53().midr);
}

// ---------------------------------------------------------------------------
// Advanced SIMD
// ---------------------------------------------------------------------------
//
// Every encoding below was assembled by `llvm-mc -triple=aarch64` and pasted
// in, rather than built from the masks in `isa.rs` — a word derived from the
// table cannot disagree with the table, and would test nothing about it. The
// *values* are ours, transcribed from DDI 0487 chapter C7, and the module
// documentation of `conformance.rs` says what that is and is not worth.
//
// The cases here are the ones a plausible implementation gets wrong: a carry
// crossing a lane boundary, a compare writing `1` instead of a mask, `Q`
// meaning three different things, `INS` merging where every other write
// replaces, `TBL` zeroing where `TBX` keeps, and the four arrangements the
// architecture reserves.

/// `add v0.16b, v1.16b, v2.16b`.
const ADD_16B: u32 = 0x4e22_8420;
/// `add v0.2d, v1.2d, v2.2d`.
const ADD_2D: u32 = 0x4ee2_8420;
/// `add v0.4s, v1.4s, v2.4s`.
const ADD_4S: u32 = 0x4ea2_8420;
/// `sub v0.8h, v1.8h, v2.8h`.
const SUB_8H: u32 = 0x6e62_8420;
/// `mul v0.4s, v1.4s, v2.4s`.
const MUL_4S: u32 = 0x4ea2_9c20;
/// `cmgt v0.4s, v1.4s, v2.4s`.
const CMGT_4S: u32 = 0x4ea2_3420;
/// `cmhi v0.4s, v1.4s, v2.4s`.
const CMHI_4S: u32 = 0x6ea2_3420;
/// `bsl v0.16b, v1.16b, v2.16b`.
const BSL: u32 = 0x6e62_1c20;
/// `bit v0.16b, v1.16b, v2.16b`.
const BIT: u32 = 0x6ea2_1c20;
/// `bif v0.16b, v1.16b, v2.16b`.
const BIF: u32 = 0x6ee2_1c20;
/// `movi d0, #0` — the encoding LLVM uses for a floating-point zero.
const MOVI_D0: u32 = 0x2f00_e400;
/// `movi v0.4s, #1, lsl #24`.
const MOVI_4S_LSL24: u32 = 0x4f00_6420;
/// `movi v0.4s, #255, msl #8`.
const MOVI_4S_MSL8: u32 = 0x4f07_c7e0;
/// `mvni v0.8h, #16`.
const MVNI_8H: u32 = 0x6f00_8600;
/// `movi v0.2d, #0x0000_0000_0000_00ff`.
const MOVI_2D: u32 = 0x6f00_e420;
/// `fmov v0.2d, #1.0`.
const FMOV_2D: u32 = 0x6f03_f600;
/// `orr v0.4s, #16, lsl #8`.
const ORR_IMM_4S: u32 = 0x4f00_3600;
/// `bic v0.4s, #255`.
const BIC_IMM_4S: u32 = 0x6f07_17e0;
/// `dup v0.4s, v1.s[3]`.
const DUP_ELEM: u32 = 0x4e1c_0420;
/// `dup v0.2d, x1`.
const DUP_GEN: u32 = 0x4e08_0c20;
/// `ins v0.b[5], w1`.
const INS_GEN: u32 = 0x4e0b_1c20;
/// `ins v0.d[1], v1.d[0]`.
const INS_ELEM: u32 = 0x6e18_0420;
/// `umov w0, v1.s[2]`.
const UMOV: u32 = 0x0e14_3c20;
/// `smov x0, v1.b[7]`.
const SMOV: u32 = 0x4e0f_2c20;
/// `zip1 v0.4s, v1.4s, v2.4s`.
const ZIP1: u32 = 0x4e82_3820;
/// `zip2 v0.4s, v1.4s, v2.4s`.
const ZIP2: u32 = 0x4e82_7820;
/// `uzp1 v0.4s, v1.4s, v2.4s`.
const UZP1: u32 = 0x4e82_1820;
/// `trn1 v0.4s, v1.4s, v2.4s`.
const TRN1: u32 = 0x4e82_2820;
/// `ext v0.16b, v1.16b, v2.16b, #5`.
const EXT: u32 = 0x6e02_2820;
/// `tbl v0.16b, { v1.16b }, v2.16b`.
const TBL: u32 = 0x4e02_0020;
/// `tbx v0.16b, { v1.16b, v2.16b }, v3.16b`.
const TBX: u32 = 0x4e03_3020;
/// `addv s0, v1.4s`.
const ADDV_4S: u32 = 0x4eb1_b820;
/// `saddlv h0, v1.8b`.
const SADDLV_8B: u32 = 0x0e30_3820;
/// `xtn v0.4h, v1.4s` and `xtn2 v0.8h, v1.4s`.
const XTN: u32 = 0x0e61_2820;
const XTN2: u32 = 0x4e61_2820;
/// `fcvtl v0.2d, v1.2s` and `fcvtl2 v0.2d, v1.4s`.
const FCVTL: u32 = 0x0e61_7820;
const FCVTL2: u32 = 0x4e61_7820;
/// `ushll v0.8h, v1.8b, #3`.
const USHLL: u32 = 0x2f0b_a420;
/// `shrn v0.8b, v1.8h, #4`.
const SHRN: u32 = 0x0f0c_8420;
/// `sshr v0.4s, v1.4s, #32` — a shift by the whole element width.
const SSHR_32: u32 = 0x4f20_0420;
/// `ushr v0.16b, v1.16b, #8` — likewise, unsigned.
const USHR_8: u32 = 0x6f08_0420;
/// `shl v0.2d, v1.2d, #63`.
const SHL_63: u32 = 0x4f7f_5420;
/// `sshl v0.4s, v1.4s, v2.4s`.
const SSHL: u32 = 0x4ea2_4420;
/// `umull v0.8h, v1.8b, v2.8b`.
const UMULL: u32 = 0x2e22_c020;
/// `uaddw v0.8h, v1.8h, v2.8b`.
const UADDW: u32 = 0x2e22_1020;
/// `fadd v0.4s, v1.4s, v2.4s`.
const FADD_4S: u32 = 0x4e22_d420;
/// `fdiv v0.2d, v1.2d, v2.2d`.
const FDIV_2D: u32 = 0x6e62_fc20;
/// `fmla v0.2d, v1.2d, v2.2d`.
const FMLA_2D: u32 = 0x4e62_cc20;
/// `fcmgt v0.4s, v1.4s, v2.4s` and `fcmeq v0.4s, v1.4s, v2.4s`.
const FCMGT_4S: u32 = 0x6ea2_e420;
const FCMEQ_4S: u32 = 0x4e22_e420;
/// `faddp v0.4s, v1.4s, v2.4s`.
const FADDP_4S: u32 = 0x6e22_d420;
/// `fneg v0.4s, v1.4s`.
const FNEG_4S: u32 = 0x6ea0_f820;
/// `fcvtzs v0.4s, v1.4s` and `ucvtf v0.4s, v1.4s`.
const FCVTZS_4S: u32 = 0x4ea1_b820;
const UCVTF_4S: u32 = 0x6e21_d820;
/// `fcmgt v0.4s, v1.4s, #0.0`.
const FCMGT_ZERO_4S: u32 = 0x4ea0_c820;
/// `neg v0.2d, v1.2d` and `abs v0.4s, v1.4s`.
const NEG_2D: u32 = 0x6ee0_b820;
const ABS_4S: u32 = 0x4ea0_b820;
/// `not v0.16b, v1.16b`, `rbit v0.16b, v1.16b`, `cnt v0.16b, v1.16b`.
const NOT_16B: u32 = 0x6e20_5820;
const RBIT_16B: u32 = 0x6e60_5820;
const CNT_16B: u32 = 0x4e20_5820;
/// `rev64 v0.16b, v1.16b`.
const REV64_16B: u32 = 0x4e20_0820;
/// `cls v0.4s, v1.4s` and `clz v0.4s, v1.4s`.
const CLS_4S: u32 = 0x4ea0_4820;
const CLZ_4S: u32 = 0x6ea0_4820;
/// `fmul v0.4s, v1.4s, v2.s[3]`.
const FMUL_ELEM: u32 = 0x4fa2_9820;
/// `ld1 { v0.16b }, [x1]`.
const LD1_16B: u32 = 0x4c40_7020;
/// `ld4 { v0.4s, v1.4s, v2.4s, v3.4s }, [x1]`.
const LD4_4S: u32 = 0x4c40_0820;
/// `st4 { v0.4s, v1.4s, v2.4s, v3.4s }, [x1], x2`.
const ST4_4S_POST: u32 = 0x4c82_0820;
/// `st1 { v0.d }[1], [x1]` — the encoding LLVM uses to spill a high half.
const ST1_D1: u32 = 0x4d00_8420;
/// `ld1 { v0.s }[2], [x1], #4`.
const LD1_S2_POST: u32 = 0x4ddf_8020;
/// `ld1r { v0.4s }, [x1]`.
const LD1R_4S: u32 = 0x4d40_c820;
/// `ld2r { v0.8b, v1.8b }, [x1]`.
const LD2R_8B: u32 = 0x0d60_c020;
/// `addp d0, v1.2d`.
const ADDP_D: u32 = 0x5ef1_b820;
/// `mov d0, v1.d[1]`.
const DUP_SCALAR: u32 = 0x5e18_0420;
/// `fcmge d0, d1, d2`.
const FCMGE_D: u32 = 0x7e62_e420;

/// A harness with SIMD&FP access already enabled, which is where every test
/// below starts: `CPACR_EL1` gates the whole register file, and proving that
/// once is enough.
fn simd(program: &[u32]) -> Harness {
    let h = Harness::new(Config::neoverse_n1(), program);
    enable_fp(&h);
    h
}

/// Every word above must decode to the row its comment names — and, more to
/// the point, to *a* row: the table's masks were computed by hand, and these
/// words were not.
#[test]
fn the_advanced_simd_encodings_decode() {
    let words = [
        ADD_16B,
        ADD_2D,
        ADD_4S,
        SUB_8H,
        MUL_4S,
        CMGT_4S,
        CMHI_4S,
        BSL,
        BIT,
        BIF,
        MOVI_D0,
        MOVI_4S_LSL24,
        MOVI_4S_MSL8,
        MVNI_8H,
        MOVI_2D,
        FMOV_2D,
        ORR_IMM_4S,
        BIC_IMM_4S,
        DUP_ELEM,
        DUP_GEN,
        INS_GEN,
        INS_ELEM,
        UMOV,
        SMOV,
        ZIP1,
        ZIP2,
        UZP1,
        TRN1,
        EXT,
        TBL,
        TBX,
        ADDV_4S,
        SADDLV_8B,
        XTN,
        XTN2,
        FCVTL,
        FCVTL2,
        USHLL,
        SHRN,
        SSHR_32,
        USHR_8,
        SHL_63,
        SSHL,
        UMULL,
        UADDW,
        FADD_4S,
        FDIV_2D,
        FMLA_2D,
        FCMGT_4S,
        FCMEQ_4S,
        FADDP_4S,
        FNEG_4S,
        FCVTZS_4S,
        UCVTF_4S,
        FCMGT_ZERO_4S,
        NEG_2D,
        ABS_4S,
        NOT_16B,
        RBIT_16B,
        CNT_16B,
        REV64_16B,
        CLS_4S,
        CLZ_4S,
        FMUL_ELEM,
        LD1_16B,
        LD4_4S,
        ST4_4S_POST,
        ST1_D1,
        LD1_S2_POST,
        LD1R_4S,
        LD2R_8B,
        ADDP_D,
        DUP_SCALAR,
        FCMGE_D,
    ];
    for word in words {
        let insn = super::isa::decode(word, Features::ALL)
            .unwrap_or_else(|| panic!("{word:08x} did not decode"));
        assert_eq!(insn.feat, super::isa::Feat::AdvSimd, "{word:08x}");
    }
}

/// The whole family is one feature, and a part without it must raise
/// `UNDEFINED` — the way a guest finds out.
#[test]
fn advanced_simd_exists_only_on_a_part_that_has_it() {
    let bare = Config::armv8_0();
    assert!(!bare.features.advsimd);
    assert!(super::isa::decode(ADD_4S, bare.features).is_none());
    // `ID_AA64PFR0_EL1.AdvSIMD` is bits 23:20, `0b1111` not implemented.
    assert_eq!((bare.id_aa64pfr0() >> 20) & 0xf, 0xf);
    assert_eq!((Config::cortex_a53().id_aa64pfr0() >> 20) & 0xf, 0);

    let h = Harness::new(bare, &[ADD_4S]);
    enable_fp(&h);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
}

/// DDI 0487 D17.2.67 requires `ID_AA64PFR0_EL1.FP` and `.AdvSIMD` to hold the
/// same value: a part has both or neither. This core reported an impossible
/// combination for one round, deliberately, because it had scalar floating
/// point and no vector instructions. It no longer does, and this is what
/// keeps the two flags from drifting apart again.
#[test]
fn every_part_agrees_about_fp_and_advsimd() {
    for (name, build) in Config::PARTS {
        let cfg = build();
        assert_eq!(
            cfg.features.fp, cfg.features.advsimd,
            "{name} has floating point and Advanced SIMD in disagreement"
        );
        let pfr0 = cfg.id_aa64pfr0();
        assert_eq!(
            (pfr0 >> 16) & 0xf,
            (pfr0 >> 20) & 0xf,
            "{name} reports FP and AdvSIMD differently"
        );
    }
}

/// `CPACR_EL1.FPEN` is a trap on the *register file*, so it covers the vector
/// instructions exactly as it covers the scalar ones — with exception class
/// 0x07 rather than `UNKNOWN`, which is how a kernel tells "this process
/// started using the FPU" from "this process executed rubbish".
#[test]
fn the_access_trap_covers_advanced_simd() {
    let h = Harness::new(Config::neoverse_n1(), &[ADD_4S]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x2000;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS);
}

/// A lane is an independent adder. The case that catches a 64-bit add wearing
/// a vector costume is a carry that would cross a boundary: `0xff + 0x01` in
/// every byte must stay `0x00` in every byte.
#[test]
fn a_carry_does_not_cross_a_lane_boundary() {
    let h = simd(&[ADD_16B, ADD_4S, SUB_8H]);
    h.cpu.set_v(1, u128::MAX);
    h.cpu.set_v(2, 0x0101_0101_0101_0101_0101_0101_0101_0101);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0, "sixteen independent byte adders");

    h.cpu.set_v(1, 0xffff_ffff_0000_0001_ffff_ffff_0000_0001);
    h.cpu.set_v(2, 0x0000_0001_0000_0001_0000_0001_0000_0001);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0000_0000_0002_0000_0000_0000_0002);

    h.cpu.set_v(1, 0);
    h.cpu.set_v(2, 0x0001_0001_0001_0001_0001_0001_0001_0001);
    h.steps(1);
    assert_eq!(h.cpu.v(0), u128::MAX, "0 - 1 in each halfword");
}

/// A 64-bit operation zeroes the top half of its destination; a 128-bit one
/// does not. DDI 0487 C1.2.2, and it is guest-visible.
#[test]
fn a_sixty_four_bit_operation_zeroes_the_top_half() {
    // `add v0.8b, v1.8b, v2.8b` is `ADD_16B` with `Q` clear.
    let h = simd(&[ADD_16B & !(1 << 30), ADD_16B]);
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 0x1111_1111_1111_1111_1111_1111_1111_1111);
    h.cpu.set_v(2, 0x2222_2222_2222_2222_2222_2222_2222_2222);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x3333_3333_3333_3333);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x3333_3333_3333_3333_3333_3333_3333_3333,
        "the 128-bit form fills the register"
    );
}

/// A vector compare writes a *mask* of all ones, not a one. Software feeds it
/// straight into `AND` and `BSL`, so a boolean here would be silently wrong
/// everywhere but a test for `!= 0`.
#[test]
fn a_compare_writes_a_mask_rather_than_a_boolean() {
    let h = simd(&[CMGT_4S, CMHI_4S]);
    // Signed: -1 is greater than -2 and not greater than 1.
    h.cpu.set_v(1, 0x0000_0001_ffff_ffff_ffff_ffff_0000_0002);
    h.cpu.set_v(2, 0x0000_0002_ffff_fffe_0000_0001_0000_0001);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0000_ffff_ffff_0000_0000_ffff_ffff);
    // Unsigned: the same operands answer differently, which is the whole
    // reason there are two instructions.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0000_ffff_ffff_ffff_ffff_ffff_ffff);
}

/// The three bitwise inserts differ only in where the mask comes from, and
/// mixing them up gives code that works whenever the mask happens to be all
/// ones. DDI 0487 C7: `BSL` takes it from the destination, `BIT` and `BIF`
/// from the second source, and `BIF` inverts it.
#[test]
fn the_bitwise_selects_take_their_mask_from_different_places() {
    let (a, b, d) = (0x00ff_u128, 0xff00_u128, 0x0f0f_u128);
    for (word, want) in [
        // BSL: pick `a` where `d` is set, `b` where it is clear.
        (BSL, (a & d) | (b & !d)),
        // BIT: insert `a` into `d` where `b` is set.
        (BIT, (a & b) | (d & !b)),
        // BIF: insert `a` into `d` where `b` is clear.
        (BIF, (a & !b) | (d & b)),
    ] {
        let h = simd(&[word]);
        h.cpu.set_v(0, d);
        h.cpu.set_v(1, a);
        h.cpu.set_v(2, b);
        h.steps(1);
        assert_eq!(h.cpu.v(0), want, "{word:08x}");
    }
}

/// `AdvSIMDExpandImm`, against the four shapes `cmode` names: a shifted byte,
/// a byte shifted with *ones* underneath it, the inverted form, and the
/// bytemask that makes `MOVI Dd, #0` — the encoding this whole round exists
/// to be able to run.
#[test]
fn the_modified_immediate_expands_as_the_pseudocode_says() {
    let cases: &[(u32, u128)] = &[
        (MOVI_D0, 0),
        (MOVI_4S_LSL24, 0x0100_0000_0100_0000_0100_0000_0100_0000),
        // `MSL #8`: the immediate is shifted left and *ones* shift in.
        (MOVI_4S_MSL8, 0x0000_ffff_0000_ffff_0000_ffff_0000_ffff),
        (MVNI_8H, 0xffef_ffef_ffef_ffef_ffef_ffef_ffef_ffef),
        (MOVI_2D, 0x0000_0000_0000_00ff_0000_0000_0000_00ff),
        // `FMOV Vd.2D, #1.0` expands the eight bits per precision.
        (FMOV_2D, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000),
    ];
    for (word, want) in cases {
        let h = simd(&[*word]);
        h.cpu.set_v(0, u128::MAX);
        h.steps(1);
        assert_eq!(h.cpu.v(0), *want, "{word:08x}");
    }

    // The immediate forms of `ORR` and `BIC` read the destination.
    let h = simd(&[ORR_IMM_4S, BIC_IMM_4S]);
    h.cpu.set_v(0, 0);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_1000_0000_1000_0000_1000_0000_1000);
    h.cpu.set_v(0, u128::MAX);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xffff_ff00_ffff_ff00_ffff_ff00_ffff_ff00);
}

/// `INS` is the one vector write that merges rather than replacing, which is
/// why it has its own encoding; `DUP` replaces; `UMOV` zero-extends and
/// `SMOV` sign-extends the same bits.
#[test]
fn the_lane_moves_merge_extend_and_replicate() {
    let h = simd(&[DUP_ELEM, DUP_GEN, INS_GEN, INS_ELEM, UMOV, SMOV]);
    h.cpu.set_v(1, 0xdead_beef_0000_0000_0000_0000_0000_0000);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0xdead_beef_dead_beef_dead_beef_dead_beef,
        "DUP from V1.S[3]"
    );

    h.cpu.set_x(1, 0x0123_4567_89ab_cdef);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);

    // `INS V0.B[5], W1` leaves every other byte alone.
    h.cpu.set_v(0, 0);
    h.cpu.set_x(1, 0xff);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xff << 40, "byte five and nothing else");

    // `INS V0.D[1], V1.D[0]` likewise.
    h.cpu.set_v(0, 0x1111_1111_1111_1111);
    h.cpu.set_v(1, 0x2222_2222_2222_2222);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x2222_2222_2222_2222_1111_1111_1111_1111);

    // `UMOV W0, V1.S[2]` zero-extends; `SMOV X0, V1.B[7]` sign-extends.
    h.cpu.set_v(1, 0x0000_0000_8000_0000_ff00_0000_0000_0000);
    h.steps(1);
    assert_eq!(h.cpu.x(0), 0x8000_0000);
    h.steps(1);
    assert_eq!(h.cpu.x(0), u64::MAX, "the byte was 0xff");
}

/// The permutes, against the shapes DDI 0487 draws: `ZIP` interleaves halves,
/// `UZP` takes alternate lanes of the concatenation, `TRN` takes alternate
/// lanes of each source.
#[test]
fn the_permutes_interleave_as_the_manual_draws_them() {
    let a = 0x0000_0003_0000_0002_0000_0001_0000_0000u128;
    let b = 0x0000_0013_0000_0012_0000_0011_0000_0010u128;
    for (word, want) in [
        (ZIP1, 0x0000_0011_0000_0001_0000_0010_0000_0000u128),
        (ZIP2, 0x0000_0013_0000_0003_0000_0012_0000_0002u128),
        (UZP1, 0x0000_0012_0000_0010_0000_0002_0000_0000u128),
        (TRN1, 0x0000_0012_0000_0002_0000_0010_0000_0000u128),
    ] {
        let h = simd(&[word]);
        h.cpu.set_v(1, a);
        h.cpu.set_v(2, b);
        h.steps(1);
        assert_eq!(h.cpu.v(0), want, "{word:08x}");
    }
}

/// `EXT` slides a byte window across the pair `Vn`:`Vm`.
#[test]
fn ext_slides_a_window_across_the_register_pair() {
    let h = simd(&[EXT]);
    h.cpu.set_v(1, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
    h.cpu.set_v(2, 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110);
    h.steps(1);
    // Sixteen bytes starting at offset five of the concatenation.
    assert_eq!(h.cpu.v(0), 0x1413_1211_100f_0e0d_0c0b_0a09_0807_0605);
}

/// `TBL` writes zero where the index is out of the table; `TBX` leaves the
/// destination alone there. That single difference is the whole reason both
/// exist, and an implementation that treated them alike would pass every test
/// whose indices are all in range.
#[test]
fn tbl_zeroes_out_of_range_and_tbx_keeps() {
    let h = simd(&[TBL]);
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
    // Byte 0 selects table entry 0; byte 1 selects entry 16, which is past
    // the end of a one-register table.
    h.cpu.set_v(2, 0x1000);
    h.steps(1);
    assert_eq!(h.cpu.v(0) & 0xffff, 0x0000, "out of range reads as zero");

    let h = simd(&[TBX]);
    h.cpu.set_v(0, u128::MAX);
    // A two-register table whose entry `n` holds `n`, so a lookup that
    // succeeds is visible as the index it was given.
    h.cpu.set_v(1, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
    h.cpu.set_v(2, 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110);
    // The index register of a two-register `TBX` is `Vm`, which is `V3`.
    h.cpu.set_v(3, 0x1f1f_1f1f_1f1f_1f1f_1f1f_1f1f_1f1f_2120);
    h.steps(1);
    // Entries 32 and 33 are past the end of a two-register table, so `TBX`
    // keeps what the destination held — which is where it differs from `TBL`.
    assert_eq!(h.cpu.v(0) & 0xffff, 0xffff);
    assert_eq!(
        h.cpu.v(0) >> 16 & 0xff,
        0x1f,
        "an index that is in range still reads the table"
    );
}

/// The reductions: `ADDV` folds the lanes at their own width and wraps there,
/// while `SADDLV` folds them into a lane twice as wide and does not.
#[test]
fn the_reductions_differ_in_where_they_wrap() {
    let h = simd(&[ADDV_4S, SADDLV_8B]);
    h.cpu.set_v(1, 0x0000_0004_0000_0003_0000_0002_0000_0001);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 10);

    // Eight bytes of 0x80 sum to 0x400 signed, which does not fit in a byte
    // and does fit in the halfword `SADDLV` writes.
    h.cpu.set_v(1, 0x8080_8080_8080_8080);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xfc00, "-1024 in sixteen bits");
}

/// `Q` means three different things, and this is the test that says so: on a
/// narrowing operation it picks the half of the *destination* to write, and
/// on a widening one the half of the *source* to read.
#[test]
fn q_selects_a_destination_half_when_narrowing_and_a_source_half_when_widening() {
    let h = simd(&[XTN, XTN2]);
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 0xdddd_4444_cccc_3333_bbbb_2222_aaaa_1111);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x4444_3333_2222_1111, "XTN clears the top half");
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x4444_3333_2222_1111_4444_3333_2222_1111,
        "XTN2 fills the top half and keeps the bottom"
    );

    // `FCVTL` reads the low half of its source, `FCVTL2` the high one — and
    // 1.0 in `binary32` is 0x3f800000, in `binary64` 0x3ff0000000000000.
    let h = simd(&[FCVTL, FCVTL2]);
    h.cpu.set_v(1, 0x4000_0000_c000_0000_bf80_0000_3f80_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xbff0_0000_0000_0000_3ff0_0000_0000_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x4000_0000_0000_0000_c000_0000_0000_0000);
}

/// A shift by an immediate takes its element width from `immh`, and the
/// architecture allows a right shift by the *whole* element — which Rust's
/// shift operators do not, so it is the case an obvious implementation
/// panics on in debug and wraps on in release.
#[test]
fn a_shift_by_the_whole_element_width_is_allowed() {
    let h = simd(&[SSHR_32, USHR_8, SHL_63]);
    h.cpu.set_v(1, 0x8000_0000_7fff_ffff_8000_0000_0000_0001);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0xffff_ffff_0000_0000_ffff_ffff_0000_0000,
        "an arithmetic shift by 32 leaves the sign in every bit"
    );

    h.cpu.set_v(1, u128::MAX);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0, "a logical shift by 8 empties every byte");

    h.cpu.set_v(1, 0x0000_0000_0000_0003_0000_0000_0000_0001);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x8000_0000_0000_0000_8000_0000_0000_0000);

    // `SRI Vd.2D, Vn.2D, #64` is the same case for the *insert*, where the
    // mask of kept bits is what the shift has no answer for.
    let h = simd(&[0x6f40_4420]);
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, u128::MAX);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        u128::MAX,
        "a shift by the whole width inserts nothing and keeps everything"
    );
}

// ---------------------------------------------------------------------------
// The non-saturating scalar shifts by an immediate
// ---------------------------------------------------------------------------
//
// A doubleword and nothing else — the architecture pins `immh<3>` and so does
// every row's mask — and both directions, which is what makes them a format of
// their own rather than rows of the saturating one. `libc.so.6`'s `strtold`
// builds a NaN payload with seventeen of them and `libm` seven more.
//
// Every word below is `llvm-mc -triple=aarch64`'s encoding of the assembly in
// its comment.

/// `shl d0, d1, #32`.
const SHL_D: u32 = 0x5f60_5420;
/// `sshr d0, d1, #64`.
const SSHR_D64: u32 = 0x5f40_0420;
/// `ushr d0, d1, #1`.
const USHR_D1: u32 = 0x7f7f_0420;
/// `ssra d0, d1, #7`.
const SSRA_D: u32 = 0x5f79_1420;
/// `usra d0, d1, #64`.
const USRA_D64: u32 = 0x7f40_1420;
/// `srshr d0, d1, #4`.
const SRSHR_D: u32 = 0x5f7c_2420;
/// `urshr d0, d1, #64`.
const URSHR_D64: u32 = 0x7f40_2420;
/// `srsra d0, d1, #1`.
const SRSRA_D: u32 = 0x5f7f_3420;
/// `ursra d0, d1, #3`.
const URSRA_D: u32 = 0x7f7d_3420;
/// `sri d0, d1, #64`.
const SRI_D64: u32 = 0x7f40_4420;
/// `sli d0, d1, #63`.
const SLI_D63: u32 = 0x7f7f_5420;

/// Every one of those decodes, and disassembles back to `llvm-mc`'s own text.
#[test]
fn the_scalar_shift_immediates_decode_and_print() {
    let features = Config::neoverse_n1().features;
    let cases: &[(u32, &str)] = &[
        (SHL_D, "shl\td0, d1, #32"),
        (SSHR_D64, "sshr\td0, d1, #64"),
        (USHR_D1, "ushr\td0, d1, #1"),
        (SSRA_D, "ssra\td0, d1, #7"),
        (USRA_D64, "usra\td0, d1, #64"),
        (SRSHR_D, "srshr\td0, d1, #4"),
        (URSHR_D64, "urshr\td0, d1, #64"),
        (SRSRA_D, "srsra\td0, d1, #1"),
        (URSRA_D, "ursra\td0, d1, #3"),
        (SRI_D64, "sri\td0, d1, #64"),
        (SLI_D63, "sli\td0, d1, #63"),
    ];
    for (word, text) in cases {
        assert!(
            super::isa::decode(*word, features).is_some(),
            "{word:08x} does not decode"
        );
        assert_eq!(super::disasm::disassemble(*word, 0, features).text, *text);
    }
}

/// `immh<3>` clear is `UNDEFINED` for all eleven, and the *mask* is what
/// refuses it: there is no rule in the interpreter to get wrong, because the
/// table never matches the row.
///
/// The control that makes this say anything is the pair — the same opcode with
/// `immh<3>` set decodes, so what is being tested is the width bit and not the
/// opcode.
#[test]
fn a_scalar_shift_immediate_below_a_doubleword_is_undefined() {
    let features = Config::neoverse_n1().features;
    for word in [SHL_D, SSHR_D64, SRI_D64, SLI_D63, SRSHR_D, USRA_D64] {
        assert!(super::isa::decode(word, features).is_some());
        // `immh` down from `1xxx` to `0001`, which names a byte everywhere
        // that a width is allowed and nothing at all here.
        let narrow = (word & !(0xf << 19)) | (1 << 19);
        assert!(
            super::isa::decode(narrow, features).is_none(),
            "{narrow:08x}: a scalar shift narrower than a doubleword decoded"
        );
    }
}

/// The arithmetic, on the inputs where the two directions and the two
/// roundings differ from each other.
///
/// The **top half of the destination is cleared**, which is what makes these
/// scalar rather than a one-lane vector operation, and it is asserted by
/// filling `V0` first: a lanewise implementation over `2D` would leave the
/// upper doubleword alone and no other assertion here would notice.
#[test]
fn the_scalar_shifts_by_an_immediate_do_the_arithmetic() {
    let cases: &[(u32, u128, u128, u128)] = &[
        // `SHL D0, D1, #32`: the bits above the doubleword go nowhere.
        (SHL_D, 0, 0x0000_0001_8000_0000, 0x8000_0000_0000_0000),
        // `SSHR D0, D1, #64`: a shift by the whole element width, which a
        // host `>>` has no answer for at all.
        (SSHR_D64, 0, 0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff),
        (USHR_D1, 0, u64::MAX as u128, 0x7fff_ffff_ffff_ffff),
        // `SSRA D0, D1, #7` accumulates into the destination: an arithmetic
        // shift right of a negative, plus what was already there.
        (SSRA_D, 100, 0x8000_0000_0000_0000, 0xff00_0000_0000_0064),
        // `USRA D0, D1, #64` shifts everything away and adds nothing.
        (USRA_D64, 7, u64::MAX as u128, 7),
        // `URSHR D0, D1, #64`: the rounding constant is added *before* the
        // shift, so at the full width it is the only thing left — a
        // non-rounding shift gives zero here.
        (URSHR_D64, 0, 0x8000_0000_0000_0000, 1),
        // ...and one below the full width, where the constant still decides.
        (SRSHR_D, 0, 0x0000_0000_0000_0008, 1),
        // `SRSRA D0, D1, #1` rounds and then accumulates: `(-3 + 1) >> 1` is
        // `-1`, and the two in the destination makes it one. Without the
        // accumulate it would be `-1`, and without the rounding `-2`.
        (SRSRA_D, 2, 0xffff_ffff_ffff_fffd, 1),
        (URSRA_D, 0, 0x0000_0000_0000_0004, 1),
        // `SRI D0, D1, #64` inserts nothing and keeps everything.
        (SRI_D64, u64::MAX as u128, 0, u64::MAX as u128),
        // `SLI D0, D1, #63` moves one bit up and keeps the other sixty-three.
        (SLI_D63, 0x5555_5555_5555_5555, 1, 0xd555_5555_5555_5555),
    ];
    for (word, dest, source, want) in cases {
        let h = simd(&[*word]);
        // The upper half of the destination, which every one of these must
        // clear whatever it held.
        h.cpu.set_v(0, (0xdead_beef_dead_beef << 64) | *dest);
        h.cpu.set_v(1, (0xfeed_face_feed_face << 64) | *source);
        h.steps(1);
        assert_eq!(
            h.cpu.v(0),
            *want,
            "{word:08x}: on {source:#x} into {dest:#x}"
        );
    }
}

/// `SSHL` shifts left or right depending on the *sign of a byte* in the
/// second operand, which is why A64 has no vector shift-right-by-register.
#[test]
fn sshl_shifts_right_when_its_amount_is_negative() {
    let h = simd(&[SSHL]);
    h.cpu.set_v(1, 0x0000_0010_0000_0010_ffff_fff0_0000_0010);
    // +2, -2, -2, and -33 — an amount past the element width, which
    // saturates to the sign rather than wrapping.
    h.cpu.set_v(2, 0x0000_0002_ffff_fffe_ffff_fffe_ffff_ffdf);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0040_0000_0004_ffff_fffc_0000_0000);
}

/// The widening three-register forms: `Q` picks the half of the narrow
/// sources, and `UADDW` reads its first source wide while `UMULL` reads both
/// narrow.
#[test]
fn the_widening_forms_read_the_half_q_selects() {
    let h = simd(&[UMULL, UADDW]);
    h.cpu.set_v(1, 0x0000_0000_0000_0000_0201_0201_0201_0201);
    h.cpu.set_v(2, 0x0000_0000_0000_0000_0304_0304_0304_0304);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0006_0004_0006_0004_0006_0004_0006_0004,
        "eight byte products in eight halfwords"
    );

    h.cpu.set_v(1, 0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff);
    h.cpu.set_v(2, 0x0000_0000_0000_0000_0101_0101_0101_0101);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0100_0100_0100_0100_0100_0100_0100_0100);
}

/// Floating point lanewise, through the same `rsemu_float` the scalar
/// instructions use — and one set of `FPSR` flags for the whole vector, not
/// one per lane.
#[test]
fn lanewise_floating_point_accumulates_one_set_of_flags() {
    let h = simd(&[FADD_4S, FDIV_2D, FMLA_2D, FNEG_4S]);
    // 1.0 + 2.0 in every lane.
    h.cpu.set_v(1, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000);
    h.cpu.set_v(2, 0x4000_0000_4000_0000_4000_0000_4000_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x4040_0000_4040_0000_4040_0000_4040_0000);

    // 1.0 / 0.0 in one lane and 1.0 / 2.0 in the other: the division by zero
    // is sticky for the whole instruction.
    h.cpu
        .set_v(1, u128::from(d(1.0)) << 64 | u128::from(d(1.0)));
    h.cpu.set_v(2, u128::from(d(2.0)) << 64);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        (u128::from(d(0.5)) << 64) | u128::from(d(f64::INFINITY))
    );
    assert_ne!(h.cpu.sysregs().fpsr & 0b10, 0, "FPSR.DZC is set");

    // `FMLA` reads the destination as the addend and is *fused*: the product
    // of two values whose exact result needs 106 bits rounds once.
    h.cpu.set_v(0, u128::from(d(1.0)));
    h.cpu.set_v(1, u128::from(d(3.0)));
    h.cpu.set_v(2, u128::from(d(4.0)));
    h.steps(1);
    assert_eq!(h.cpu.v(0) as u64, d(13.0));

    h.cpu.set_v(1, 0x3f80_0000_bf80_0000_0000_0000_8000_0000);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0xbf80_0000_3f80_0000_8000_0000_0000_0000,
        "FNEG flips the sign bit and nothing else, zeroes included"
    );
}

/// The lanewise comparisons are *predicates*, so they write a mask and leave
/// `NZCV` alone — and `FCMEQ` is quiet on a NaN where `FCMGT` signals, which
/// is IEEE 754 §5.11 and not a detail Arm invented.
#[test]
fn a_lanewise_compare_writes_a_mask_and_leaves_the_flags_alone() {
    let nan = 0x7fc0_0000u128;
    let one = 0x3f80_0000u128;
    let h = simd(&[FCMGT_4S, FCMEQ_4S, FCMGT_ZERO_4S]);
    h.cpu.set_v(1, (one << 96) | (nan << 64) | one);
    h.cpu.set_v(2, one << 96);
    let before = h.flags();
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0000_0000_0000_0000_0000_ffff_ffff);
    assert_eq!(h.flags(), before, "a vector compare does not touch NZCV");
    assert_ne!(h.cpu.sysregs().fpsr & 1, 0, "FCMGT signals on a quiet NaN");

    let mut regs = h.cpu.sysregs();
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0xffff_ffff_0000_0000_ffff_ffff_0000_0000,
        "lane one is zero against zero, which compares equal"
    );
    assert_eq!(h.cpu.sysregs().fpsr & 1, 0, "FCMEQ is quiet");

    h.cpu.set_v(1, (one << 96) | 0x8000_0000);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0xffff_ffff_0000_0000_0000_0000_0000_0000,
        "negative zero is not greater than zero"
    );
}

/// The lanewise conversions, both directions, saturating at the ends the way
/// the scalar ones do.
#[test]
fn the_lanewise_conversions_saturate_at_the_ends() {
    let h = simd(&[FCVTZS_4S, UCVTF_4S]);
    h.cpu.set_v(
        1,
        // 1.5, -1.5, +inf, -inf
        0xff80_0000_7f80_0000_bfc0_0000_3fc0_0000,
    );
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x8000_0000_7fff_ffff_ffff_ffff_0000_0001);

    h.cpu.set_v(1, 0x0000_0000_0000_0001_0000_0000_0000_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0000_3f80_0000_0000_0000_0000_0000);
}

/// The two-register integer miscellany, each on the case that separates it
/// from a plausible neighbour.
#[test]
fn the_bit_counters_and_reversals() {
    let h = simd(&[
        NOT_16B, RBIT_16B, CNT_16B, REV64_16B, CLS_4S, CLZ_4S, ABS_4S, NEG_2D,
    ]);
    h.cpu.set_v(1, 0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xf0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0xf0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0,
        "RBIT reverses within each byte, so 0x0f becomes 0xf0"
    );
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0404_0404_0404_0404_0404_0404_0404_0404,
        "four set bits in every byte"
    );

    h.cpu.set_v(1, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0809_0a0b_0c0d_0e0f_0001_0203_0405_0607,
        "REV64 reverses the bytes within each doubleword"
    );

    // `CLS` counts the bits after the sign that match it; `CLZ` counts zeroes.
    h.cpu.set_v(1, 0x0000_0001_ffff_ffff_8000_0000_0000_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_001e_0000_001f_0000_0000_0000_001f);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_001f_0000_0000_0000_0000_0000_0020);

    // `ABS` of `i32::MIN` is `i32::MIN`: the negation wraps, as guest
    // arithmetic does.
    h.cpu.set_v(1, 0x8000_0000_ffff_ffff_0000_0005_7fff_ffff);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x8000_0000_0000_0001_0000_0005_7fff_ffff);

    h.cpu.set_v(1, 0x0000_0000_0000_0002_ffff_ffff_ffff_ffff);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xffff_ffff_ffff_fffe_0000_0000_0000_0001);
}

/// The arrangements the architecture reserves. Each of these decodes and must
/// then raise `UNDEFINED`, because "reserved" is a property of the operand
/// shape rather than of the encoding — a mask cannot express it.
#[test]
fn the_reserved_arrangements_are_undefined() {
    // `V0.1D`: a lanewise operation on a single 64-bit lane.
    let add_1d = ADD_2D & !(1 << 30);
    // `MUL V0.2D`: there is no doubleword multiply.
    let mul_2d = MUL_4S | (1 << 23);
    // `INS` with `Q` clear: the instruction writes a lane of a 128-bit
    // register and the encoding fixes `Q`.
    let ins_q0 = INS_GEN & !(1 << 30);
    for word in [add_1d, mul_2d, ins_q0] {
        assert!(
            super::isa::decode(word, Features::ALL).is_some() || word == ins_q0,
            "{word:08x} should still decode"
        );
        let h = simd(&[word]);
        h.steps(1);
        assert_eq!(
            h.cpu.sysregs().esr_el1 >> 26,
            ec::UNKNOWN,
            "{word:08x} should be UNDEFINED"
        );
    }
}

/// The scalar SIMD forms are the lanewise rules over one lane, and they zero
/// the rest of the destination like every other scalar write.
#[test]
fn the_scalar_forms_are_one_lane_of_the_vector_ones() {
    let h = simd(&[ADDP_D, DUP_SCALAR, FCMGE_D]);
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 0x0000_0000_0000_0007_0000_0000_0000_0003);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 10, "the two doubleword lanes, added");

    h.cpu.set_v(0, u128::MAX);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 7, "MOV D0, V1.D[1]");

    h.cpu.set_v(1, u128::from(d(2.0)));
    h.cpu.set_v(2, u128::from(d(2.0)));
    h.steps(1);
    assert_eq!(h.cpu.v(0), u128::from(u64::MAX), "a mask, in a D register");
}

/// `LD1` moves whole registers; `LD4` de-interleaves; `ST4` puts it back; and
/// the post-indexed immediate is always the number of bytes moved, which is
/// why the encoding does not carry one.
#[test]
fn the_structure_loads_interleave_and_the_stores_undo_it() {
    let h = simd(&[LD1_16B, LD4_4S, ST4_4S_POST]);
    h.cpu.set_x(1, 0x1000);
    for i in 0..16u64 {
        h.write64(
            0x1000 + 8 * i,
            0x0706_0504_0302_0100 + 0x0808_0808_0808_0808 * i,
        );
    }
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);

    // Sixteen words, de-interleaved four ways: V0 takes words 0, 4, 8, 12.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x3332_3130_2322_2120_1312_1110_0302_0100);
    assert_eq!(h.cpu.v(3), 0x3f3e_3d3c_2f2e_2d2c_1f1e_1d1c_0f0e_0d0c);

    // Store it all back somewhere else and the memory must match.
    h.cpu.set_x(1, 0x2000);
    h.cpu.set_x(2, 0x40);
    h.steps(1);
    assert_eq!(h.cpu.x(1), 0x2040, "the post-index came from X2");
    // Four registers of sixteen bytes: sixty-four, and not a byte more.
    for i in 0..8u64 {
        assert_eq!(
            h.read64(0x1000 + 8 * i),
            h.read64(0x2000 + 8 * i),
            "doubleword {i}"
        );
    }
    assert_eq!(h.read64(0x2040), 0, "the store stopped at sixty-four bytes");
}

/// The single-element accesses: one lane in and out of memory, and the
/// replicating load that fills every lane from one element.
#[test]
fn the_single_element_accesses_touch_one_lane() {
    let h = simd(&[ST1_D1, LD1_S2_POST, LD1R_4S, LD2R_8B]);
    h.cpu.set_x(1, 0x1000);
    h.cpu.set_v(0, 0xdead_beef_cafe_f00d_0123_4567_89ab_cdef);
    h.steps(1);
    assert_eq!(
        h.read64(0x1000),
        0xdead_beef_cafe_f00d,
        "the high half only"
    );

    h.cpu.set_x(1, 0x1000);
    h.cpu.set_v(0, 0);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xcafe_f00d_0000_0000_0000_0000);
    assert_eq!(h.cpu.x(1), 0x1004, "the immediate is the element size");

    h.cpu.set_x(1, 0x1000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xcafe_f00d_cafe_f00d_cafe_f00d_cafe_f00d);

    // `LD2R` fills two registers from two consecutive elements.
    h.cpu.set_x(1, 0x1000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0d0d_0d0d_0d0d_0d0d);
    assert_eq!(h.cpu.v(1), 0xf0f0_f0f0_f0f0_f0f0);
}

/// The disassembler prints an arrangement, and prints `?` where the
/// architecture reserves one — the same honesty the scalar side shows for an
/// unallocated `ptype`.
#[test]
fn the_disassembler_names_the_arrangement() {
    let cases: &[(u32, &str)] = &[
        (ADD_4S, "add\tv0.4s, v1.4s, v2.4s"),
        (ADD_2D, "add\tv0.2d, v1.2d, v2.2d"),
        (MOVI_D0, "movi\td0, #0x0"),
        (MOVI_4S_LSL24, "movi\tv0.4s, #0x1, lsl #24"),
        (MOVI_4S_MSL8, "movi\tv0.4s, #0xff, msl #8"),
        (DUP_ELEM, "dup\tv0.4s, v1.s[3]"),
        (UMOV, "umov\tw0, v1.s[2]"),
        (XTN2, "xtn2\tv0.8h, v1.4s"),
        (FCVTL2, "fcvtl2\tv0.2d, v1.4s"),
        (EXT, "ext\tv0.16b, v1.16b, v2.16b, #0x5"),
        (TBX, "tbx\tv0.16b, { v1.16b, v2.16b }, v3.16b"),
        (LD4_4S, "ld4\t{ v0.4s, v1.4s, v2.4s, v3.4s }, [x1]"),
        (ST1_D1, "st1\t{ v0.d }[1], [x1]"),
        (LD1R_4S, "ld1r\t{ v0.4s }, [x1]"),
        (ADDP_D, "addp\td0, v1.2d"),
        (FMUL_ELEM, "fmul\tv0.4s, v1.4s, v2.s[3]"),
        // A reserved arrangement: the row decoded and the shape does not
        // exist, so the operands say so rather than inventing one.
        (ADD_2D & !(1 << 30), "add\tv0.?, v1.?, v2.?"),
    ];
    for (word, want) in cases {
        let text = super::disasm::disassemble(*word, 0, Features::ALL).text;
        assert_eq!(&text, want, "{word:08x}");
    }
}

/// Every Advanced SIMD encoding must either execute or raise `UNDEFINED` —
/// and in particular must not panic.
///
/// An interpreter that panics turns a guest's bad instruction into a host
/// crash, and this family is where that is easiest to write: three of its
/// encoding groups allow a shift by the *whole* element width, which Rust's
/// shift operators do not, and `SRI Vd.2D, Vn.2D, #64` was doing exactly that
/// until this test existed.
///
/// Enumerated from the table rather than sampled at random, which is what
/// makes it find that: every row is executed with each of its free fields all
/// zero, all one, and one bit at a time — so the extreme `immh`, the reserved
/// `size` and the out-of-range lane index are all reached by construction
/// rather than by luck. Deterministic and a few thousand words, so it runs on
/// every commit instead of being a fuzz target nobody sets up.
#[test]
fn no_advanced_simd_encoding_panics() {
    let h = simd(&[NOP]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x8000;
    h.cpu.set_sysregs(regs);
    // Recognisable patterns rather than zero, so a lane index selects
    // something and a shift amount is not always the same.
    for i in 0..32u32 {
        h.cpu.set_v(
            i,
            (u128::from(i) << 96) | 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100,
        );
        h.cpu.set_x(i, 0x1000 + u64::from(i) * 8);
    }

    let mut fills = alloc::vec::Vec::new();
    fills.push(0u32);
    fills.push(u32::MAX);
    for bit in 0..32 {
        fills.push(1 << bit);
        fills.push(!(1u32 << bit));
    }
    // Pairs as well as single bits: one bit alone rarely reaches a legal
    // operand, because most of these encodings need `Q` set before the rest
    // of the word means anything. `SRI Vd.2D, Vn.2D, #64` is exactly that —
    // `immh` at its maximum *and* `Q` — and a single-bit sweep misses it.
    for a in 0..32 {
        for b in (a + 1)..32 {
            fills.push((1u32 << a) | (1 << b));
        }
    }
    let mut state = 0x2026_0903u32;
    for _ in 0..16 {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
        fills.push(state.rotate_left(7) ^ state);
    }

    let mut executed = 0usize;
    for row in super::isa::TABLE {
        if row.feat != super::isa::Feat::AdvSimd {
            continue;
        }
        for fill in &fills {
            let word = row.bits | (fill & !row.mask);
            h.write32(0, word);
            h.cpu.set_pc(0);
            h.cpu.step();
            executed += 1;
        }
    }
    assert!(
        executed > 100_000,
        "the sweep covered only {executed} words, so the table lost its rows"
    );
}

// ---------------------------------------------------------------------------
// The exclusive pair
// ---------------------------------------------------------------------------
//
// Every encoding here was assembled by `llvm-mc -triple=aarch64` and the
// decoder was diffed against it over the whole load/store-exclusive encoding
// space — 265 536 words, nothing accepted here that llvm-mc rejects, and
// identical disassembly on every accepted pair. What follows is the
// *semantics*, which that diff says nothing about.

/// The 64-bit pair is a sixteen-byte access: both doublewords arrive, in
/// address order, and the reservation covers the whole of it.
#[test]
fn a_load_exclusive_pair_reads_both_halves_and_reserves_them() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        ldxp_x(1, 2, 0),
        stxp_x(3, 4, 5, 0),
        ldxp_x(6, 7, 0),
    ]);
    h.write64(0x8000, 0x1111_2222_3333_4444);
    h.write64(0x8008, 0x5555_6666_7777_8888);
    h.cpu.set_x(4, 0xaaaa_aaaa_aaaa_aaaa);
    h.cpu.set_x(5, 0xbbbb_bbbb_bbbb_bbbb);
    h.steps(4);
    assert_eq!(h.cpu.x(1), 0x1111_2222_3333_4444, "Rt is the low address");
    assert_eq!(h.cpu.x(2), 0x5555_6666_7777_8888, "Rt2 is the high one");
    assert_eq!(h.cpu.x(3), 0, "the store-exclusive pair succeeded");
    assert_eq!(h.cpu.x(6), 0xaaaa_aaaa_aaaa_aaaa);
    assert_eq!(h.cpu.x(7), 0xbbbb_bbbb_bbbb_bbbb);
}

/// Open the window before the final monitor notification by updating
/// the backing RAM directly. A stale pair must fail without storing
/// either element. The second attempt has no remaining reservation.
#[test]
fn a_changed_element_blocks_the_entire_exclusive_pair() {
    for offset in [0, 8] {
        let h = Harness::a53(&[
            movz(1, 0, 0x8000, 0),
            ldxp_x(1, 2, 0),
            stxp_x(3, 4, 5, 0),
            stxp_x(6, 4, 5, 0),
        ]);
        h.cpu.set_x(4, 123);
        h.cpu.set_x(5, 456);
        h.steps(2);
        h.write64(0x8000 + offset, 99);
        h.steps(2);
        assert_eq!(h.cpu.x(3), 1);
        assert_eq!(h.cpu.x(6), 1);
        assert_eq!(h.read64(0x8000 + offset), 99);
        assert_eq!(h.read64(0x8008 - offset), 0);
    }
}

#[test]
fn same_value_and_aba_stores_break_single_and_paired_exclusives() {
    use rsemu_core::space::MemAttrs;

    for (load, store) in [
        (ldxr_x(1, 0), stxr_x(3, 4, 0)),
        (ldxp_x(1, 2, 0), stxp_x(3, 4, 5, 0)),
    ] {
        for writes in [&[0][..], &[7, 0]] {
            let h = Harness::a53(&[movz(1, 0, 0x8000, 0), load, store]);
            h.cpu.set_x(4, 123);
            h.cpu.set_x(5, 456);
            h.steps(2);
            let space = h.cpu.space().unwrap();
            for &value in writes {
                space
                    .write(0x8000, Width::U64, value, MemAttrs::DEFAULT)
                    .unwrap();
            }
            h.steps(1);
            assert_eq!(h.cpu.x(3), 1);
            assert_eq!(h.read64(0x8000), 0);
            assert_eq!(h.read64(0x8008), 0);
            assert_eq!(space.monitor().outstanding(), 0);
        }
    }
}

/// The RAM comparison must never read a device again or replay a
/// successful first write. Record every access to both elements.
#[test]
fn an_exclusive_pair_issues_exactly_one_device_access_per_element() {
    use rsemu_core::space::{AccessConstraints, MemAttrs, MemOps, MemResult};
    use rsemu_core::sync::Mutex;

    #[derive(Debug)]
    struct DeviceLog(Mutex<Vec<(u64, Option<u64>)>>);

    impl MemOps for DeviceLog {
        fn read(&self, offset: u64, dst: &mut [u8], _: MemAttrs) -> MemResult {
            self.0.lock().push((offset, None));
            dst.copy_from_slice(&offset.to_le_bytes());
            Ok(())
        }

        fn write(&self, offset: u64, src: &[u8], _: MemAttrs) -> MemResult {
            let value = u64::from_le_bytes(src.try_into().unwrap());
            self.0.lock().push((offset, Some(value)));
            Ok(())
        }

        fn constraints(&self) -> AccessConstraints {
            AccessConstraints::ANY
        }
    }

    let h = Harness::a53(&[ldxp_x(1, 2, 0), stxp_x(3, 4, 5, 0)]);
    let space = h.cpu.space().unwrap();
    let log = Arc::new(DeviceLog(Mutex::new(Vec::new())));
    space
        .topology()
        .map(Region::io("device", 16, log.clone()), RAM)
        .unwrap();
    h.cpu.set_x(0, RAM);
    h.cpu.set_x(4, 123);
    h.cpu.set_x(5, 456);
    h.steps(2);
    assert_eq!((h.cpu.x(1), h.cpu.x(2), h.cpu.x(3)), (0, 8, 0));
    assert_eq!(
        log.0.lock().as_slice(),
        &[(0, None), (8, None), (0, Some(123)), (8, Some(456))]
    );
    assert_eq!(space.monitor().outstanding(), 0);
}

/// A store into *either* half of the pair breaks the reservation. The second
/// half is the interesting one: an implementation that watched only the
/// address the `LDXP` named would let this succeed.
#[test]
fn a_store_to_the_far_half_of_a_pair_breaks_its_reservation() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        ldxp_x(1, 2, 0),
        str_x(9, 0, 8), // the *upper* doubleword of the pair
        stxp_x(3, 4, 5, 0),
    ]);
    h.steps(4);
    assert_eq!(h.cpu.x(3), 1, "the reservation was gone");
    assert_eq!(h.read64(0x8000), 0, "and nothing was written");
}

/// The 32-bit pair is an eight-byte access with four-byte elements, and the
/// status register is 32 bits whatever the pair's width is.
#[test]
fn a_word_pair_writes_two_words_and_leaves_the_rest_alone() {
    let h = Harness::a53(&[movz(1, 0, 0x8000, 0), ldxp_w(1, 2, 0), stxp_w(3, 4, 5, 0)]);
    h.write64(0x8000, 0xdddd_dddd_cccc_cccc);
    h.cpu.set_x(4, 0xffff_ffff_1234_5678);
    h.cpu.set_x(5, 0xffff_ffff_9abc_def0);
    h.steps(3);
    assert_eq!(h.cpu.x(1), 0xcccc_cccc, "zero-extended, not sign-extended");
    assert_eq!(h.cpu.x(2), 0xdddd_dddd);
    assert_eq!(h.cpu.x(3), 0);
    assert_eq!(
        h.read64(0x8000),
        0x9abc_def0_1234_5678,
        "only the low words of each source were stored"
    );
}

/// DDI 0487 B2.9: an exclusive access is aligned to its **total** size. A
/// 64-bit pair at an address that is eight-byte aligned but not sixteen is the
/// case that separates "aligned to the element" from "aligned to the access",
/// and it is the one that decides whether the whole pair fits in one
/// reservation granule.
#[test]
fn a_doubleword_pair_needs_sixteen_byte_alignment() {
    let h = Harness::a53(&[movz(1, 0, 0x8008, 0), ldxp_x(1, 2, 0)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    assert_eq!(regs.sctlr & sctlr::A, 0, "alignment checking is off");
    h.cpu.set_sysregs(regs);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 0x4200, "a data abort");
    assert_eq!(h.cpu.sysregs().esr_el1 & 0x3f, 0b100001);

    // The same address is fine for a *word* pair, whose total size is eight.
    let h = Harness::a53(&[movz(1, 0, 0x8008, 0), ldxp_w(1, 2, 0)]);
    h.write64(0x8008, 0x0000_0009_0000_0007);
    h.steps(2);
    assert_eq!(h.cpu.x(1), 7);
    assert_eq!(h.cpu.x(2), 9);
}

/// A failed `STXP` writes nothing at all — neither half — which is the
/// property the whole retry loop is built on.
#[test]
fn a_failed_store_exclusive_pair_writes_neither_half() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        stxp_x(3, 4, 5, 0), // no reservation was ever taken
    ]);
    h.cpu.set_x(4, 0xdead);
    h.cpu.set_x(5, 0xbeef);
    h.steps(2);
    assert_eq!(h.cpu.x(3), 1);
    assert_eq!(h.read64(0x8000), 0);
    assert_eq!(h.read64(0x8008), 0);
}

/// The pair is a `Base` row: it is not `FEAT_LSE`, and it exists on a part
/// that has no `CASP` precisely because that is the only 128-bit atomic such a
/// part has.
#[test]
fn the_exclusive_pair_exists_on_an_armv8_0_part() {
    let h = Harness::new(
        Config::armv8_0(),
        &[movz(1, 0, 0x8000, 0), ldxp_x(1, 2, 0), stxp_x(3, 4, 5, 0)],
    );
    h.steps(3);
    assert_eq!(h.cpu.x(3), 0, "no exception, and the store succeeded");
}

/// The disassembler prints the pair the way an assembler spells it, which is
/// not the shape of any other exclusive: `LDXP` has two destinations and no
/// status register, `STXP` has three registers before the address, and the
/// status is always 32 bits even when the pair is not. Every string below is
/// `llvm-mc -triple=aarch64`'s own output for the word beside it.
#[test]
fn the_disassembler_spells_the_exclusive_pair() {
    let text = |word: u32| super::disasm::disassemble(word, 0, Features::ALL).text;
    assert_eq!(text(0x887f_0861), "ldxp	w1, w2, [x3]");
    assert_eq!(text(0x887f_8861), "ldaxp	w1, w2, [x3]");
    assert_eq!(text(0x8820_0861), "stxp	w0, w1, w2, [x3]");
    assert_eq!(text(0x8820_8861), "stlxp	w0, w1, w2, [x3]");
    assert_eq!(text(0xc87f_0861), "ldxp	x1, x2, [x3]");
    assert_eq!(text(0xc87f_8861), "ldaxp	x1, x2, [x3]");
    assert_eq!(text(0xc820_0861), "stxp	w0, x1, x2, [x3]");
    assert_eq!(text(0xc820_8861), "stlxp	w0, x1, x2, [x3]");
    // Register 31 in the base position is `SP`, not `XZR`.
    assert_eq!(text(0xc87f_0be1), "ldxp	x1, x2, [sp]");
    assert_eq!(text(0xc820_0be1), "stxp	w0, x1, x2, [sp]");
}

/// ...and it names every generic-timer register, which is what a monitor
/// listing a kernel's tick setup prints.
#[test]
fn the_disassembler_names_the_timer_registers() {
    let text = |word: u32| super::disasm::disassemble(word, 0, Features::ALL).text;
    assert_eq!(text(0xd53b_e000), "mrs	x0, cntfrq_el0");
    assert_eq!(text(0xd53b_e020), "mrs	x0, cntpct_el0");
    assert_eq!(text(0xd53b_e040), "mrs	x0, cntvct_el0");
    assert_eq!(text(0xd538_e100), "mrs	x0, cntkctl_el1");
    assert_eq!(text(0xd53b_e200), "mrs	x0, cntp_tval_el0");
    assert_eq!(text(0xd51b_e220), "msr	cntp_ctl_el0, x0");
    assert_eq!(text(0xd51b_e240), "msr	cntp_cval_el0, x0");
    assert_eq!(text(0xd51b_e33f), "msr	cntv_ctl_el0, xzr");
}

/// The pair encodings exist only for the 32-bit and 64-bit `size` values.
#[test]
fn there_is_no_byte_or_halfword_exclusive_pair() {
    for size in [0u32, 1] {
        let word = (size << 30) | 0x0820_0000;
        assert!(
            super::isa::decode(word, Features::ALL).is_none(),
            "{word:#010x} is UNALLOCATED"
        );
    }
}

// ---------------------------------------------------------------------------
// The generic timer
// ---------------------------------------------------------------------------

/// The `MSR` that arms the physical timer `n` counts from now, plus the `MRS`
/// that reads its control register back.
fn arm_physical_timer(counts: u32) -> [u32; 4] {
    [
        movz(1, 0, counts, 0),
        msr(key(SysReg::CntpTval), 0),
        movz(1, 1, 1, 0), // ENABLE, IMASK clear
        msr(key(SysReg::CntpCtl), 1),
    ]
}

/// The count is the core's own tick counter divided by `cntdiv`, and it is
/// exactly that — not an approximation of it and not a host clock.
#[test]
fn the_counter_is_the_core_clock_divided() {
    let cfg = Config::cortex_a53().with_counter(100_000_000, 4);
    let h = Harness::new(
        cfg,
        &[mrs(key(SysReg::Cntpct), 0), mrs(key(SysReg::Cntfrq), 1)],
    );
    h.steps(2);
    assert_eq!(h.cpu.x(0), h.cpu.cycles().wrapping_sub(1) / 4);
    assert_eq!(h.cpu.x(1), 100_000_000, "CNTFRQ_EL0 is what the board said");
    assert_eq!(h.cpu.counter(), h.cpu.cycles() / 4);
}

/// Without EL2 there is no `CNTVOFF_EL2`, so the virtual count *is* the
/// physical one and their difference must be zero.
#[test]
fn the_virtual_count_equals_the_physical_one() {
    let h = Harness::a53(&[mrs(key(SysReg::Cntpct), 0), mrs(key(SysReg::Cntvct), 1)]);
    h.steps(2);
    assert_eq!(h.cpu.x(1).wrapping_sub(h.cpu.x(0)), 1, "one access apart");
    let regs = h.cpu.sysregs();
    assert_eq!(regs.cntp_ctl, 0, "and neither timer is enabled at reset");
    assert_eq!(regs.cntv_ctl, 0);
}

/// `TVAL` is a signed 32-bit countdown: writing it sets the comparator
/// relative to *now*, and reading it back gives the distance that remains.
#[test]
fn a_tval_write_is_relative_and_a_tval_read_counts_down() {
    let h = Harness::a53(&[
        movz(1, 0, 1000, 0),
        msr(key(SysReg::CntpTval), 0),
        mrs(key(SysReg::CntpCval), 1),
        mrs(key(SysReg::CntpTval), 2),
    ]);
    h.steps(2);
    let at_write = h.cpu.counter();
    h.steps(2);
    assert_eq!(h.cpu.x(1), at_write + 1000, "CVAL is count + TVAL");
    // Two more accesses have been charged since, so the countdown has moved.
    assert_eq!(h.cpu.x(2), at_write + 1000 - h.cpu.counter());
}

/// `TVAL = -1` is a deadline one count in the past, which is how a driver asks
/// for "fire immediately". Zero-extending the write instead would put the
/// deadline four billion counts away and hang the guest.
#[test]
fn a_negative_tval_is_a_deadline_already_past() {
    let h = Harness::a53(&[
        movn(1, 0, 0, 0), // x0 = -1
        msr(key(SysReg::CntpTval), 0),
        mrs(key(SysReg::CntpCval), 1),
    ]);
    h.steps(2);
    let at_write = h.cpu.counter();
    h.steps(1);
    assert_eq!(h.cpu.x(1), at_write.wrapping_sub(1));
}

/// The comparison is signed, so a comparator on the far side of the counter's
/// wrap is *not* met. An unsigned `count >= cval` would say it was.
#[test]
fn the_timer_comparison_is_signed() {
    use super::sysreg::timer_condition_met;
    assert!(timer_condition_met(10, 10), "equal counts as met");
    assert!(timer_condition_met(9, 10));
    assert!(!timer_condition_met(11, 10));
    // Half the counter away in each direction.
    assert!(!timer_condition_met(1 << 63, 0), "far in the future");
    assert!(timer_condition_met(u64::MAX, 0), "one count in the past");
}

/// The whole point: a timer that expires takes an IRQ into the guest's own
/// vector table, without anything outside the core moving.
#[test]
fn an_expiring_timer_raises_an_irq_into_the_vector_table() {
    let program = arm_physical_timer(8);
    let mut full = program.to_vec();
    full.push(b(0)); // spin here until the timer fires
    let h = Harness::a53(&full);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    // Stop *at* the vector: past it is unwritten RAM, and a second exception
    // would say nothing about the first.
    for _ in 0..200 {
        if h.cpu.pc() >= 0x4000 {
            break;
        }
        h.steps(1);
    }
    assert_eq!(h.cpu.pc(), 0x4280, "the EL1h IRQ vector");
    let regs = h.cpu.sysregs();
    assert_eq!(regs.cntp_ctl, 0b001, "the stored bits are ENABLE alone");
    assert_eq!(
        super::sysreg::timer_ctl(regs.cntp_ctl, regs.cntp_cval, h.cpu.counter()),
        0b101,
        "and the register reads back with ISTATUS filled in"
    );
    assert_ne!(regs.daif & daif::I, 0, "and the entry masked interrupts");
}

/// The comparator's interrupt is taken on one instruction boundary, and it
/// is the same one however the run is cut into budgets.
///
/// The outputs are remembered between the cycles they change on rather than
/// worked out before every instruction (`exec::TimerHeld`), so a budget
/// that ends near the expiry is where that could go wrong: every cut within
/// two counts of it is tried, on both timers and two counter divisors, and
/// every small uniform slice. The oracle is the core stepped one instruction
/// at a time; `ELR_EL1` says which boundary the interrupt was taken on.
#[test]
fn an_expiry_is_taken_on_the_same_cycle_under_every_budget() {
    const TOTAL: u64 = 700;
    for (virt, div, counts) in [(false, 1, 61), (true, 1, 97), (false, 7, 23), (true, 52, 5)] {
        let (tval, ctl) = if virt {
            (SysReg::CntvTval, SysReg::CntvCtl)
        } else {
            (SysReg::CntpTval, SysReg::CntpCtl)
        };
        let build = || {
            let program = [
                movz(1, 0, counts, 0),
                msr(key(tval), 0),
                movz(1, 1, 1, 0),
                msr(key(ctl), 1),
                add_imm(1, 2, 2, 1), // 1: a loop, so the boundary is visible
                add_imm(1, 3, 3, 3),
                b(-8),
            ];
            let h = Harness::new(Config::cortex_a53().with_counter(1_000_000, div), &program);
            // The handler: disarm both timers and spin.
            h.write_program(
                0x4280,
                &[
                    msr(key(SysReg::CntpCtl), 31),
                    msr(key(SysReg::CntvCtl), 31),
                    add_imm(1, 4, 4, 1),
                    b(-4),
                ],
            );
            let mut regs = h.cpu.sysregs();
            regs.vbar_el1 = 0x4000;
            regs.daif = 0;
            h.cpu.set_sysregs(regs);
            h
        };
        let reference = build();
        // What a step charges is what a budget is spent in, so the oracle
        // counts that rather than reading the cycle counter back.
        let (mut used, mut entered) = (0, None);
        while used < TOTAL {
            let before = used;
            let n = reference.cpu.step();
            assert_ne!(n, 0);
            used += n;
            if entered.is_none() && reference.cpu.pc() == 0x4280 {
                entered = Some(before);
            }
        }
        let entered = entered.expect("the comparator never interrupted");
        let state = |h: &Harness| {
            let regs = h.cpu.sysregs();
            (
                h.cpu.pc(),
                h.cpu.cycles(),
                [h.cpu.x(2), h.cpu.x(3), h.cpu.x(4)],
                regs.elr_el1,
                regs.spsr_el1,
            )
        };
        let want = state(&reference);
        assert!(want.2[0] > 0 && want.2[2] > 0, "taken inside the loop");

        let room = 2 * div + 8;
        let mut slicings: Vec<Vec<u64>> = Vec::new();
        for cut in entered.saturating_sub(room).max(1)..entered + room {
            slicings.push(alloc::vec![cut, TOTAL - cut]);
            slicings.push(alloc::vec![cut, 1, 1, 1, TOTAL - cut - 3]);
        }
        for slice in [1, 2, 3, 5, 7, 13, 52, 53] {
            let mut budgets = alloc::vec![slice; (TOTAL / slice) as usize];
            budgets.push(TOTAL % slice);
            slicings.push(budgets);
        }
        for budgets in &slicings {
            let h = build();
            for &ticks in budgets {
                assert_eq!(h.cpu.run_budget(ticks), ticks);
            }
            assert_eq!(
                state(&h),
                want,
                "virtual {virt}, divisor {div}, budgets {:?}...",
                &budgets[..budgets.len().min(5)]
            );
        }
    }
}

/// `IMASK` gates the output without disarming the timer: `ISTATUS` still
/// reports that the condition was met, which is how a driver polls one.
#[test]
fn imask_stops_the_interrupt_but_not_the_status_bit() {
    let h = Harness::a53(&[
        movn(1, 0, 0, 0),
        msr(key(SysReg::CntpTval), 0), // already expired
        movz(1, 1, 0b11, 0),           // ENABLE | IMASK
        msr(key(SysReg::CntpCtl), 1),
        mrs(key(SysReg::CntpCtl), 2),
        NOP,
        NOP,
    ]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    h.steps(7);
    assert_eq!(h.cpu.x(2), 0b111, "ENABLE, IMASK and ISTATUS");
    assert_eq!(h.cpu.pc(), 7 * 4, "no interrupt was taken");
}

/// `ISTATUS` is read-only and computed. A guest that reads the control
/// register and writes it straight back must not store the status bit, or the
/// bit would then never change.
#[test]
fn istatus_is_not_stored_by_a_write() {
    let h = Harness::a53(&[
        movz(1, 3, 0x1000, 0),
        msr(key(SysReg::CntvCval), 3), // a deadline far in the future
        movz(1, 0, 0b101, 0),          // ENABLE, and ISTATUS set by hand
        msr(key(SysReg::CntvCtl), 0),
        mrs(key(SysReg::CntvCtl), 1),
    ]);
    h.steps(5);
    assert_eq!(h.cpu.sysregs().cntv_ctl, 0b001, "only ENABLE was kept");
    assert_eq!(
        h.cpu.x(1),
        0b001,
        "and the condition is not met, so no status"
    );
    let count = h.cpu.counter();
    assert!(!h.cpu.sysregs().timer_irq(count), "nothing is asserted");
}

/// `ISTATUS` reads as zero while `ENABLE` is clear, whatever the comparator
/// says — so a disabled timer cannot be polled for "would it have fired".
#[test]
fn a_disabled_timer_reports_no_status() {
    let h = Harness::a53(&[
        movn(1, 0, 0, 0),
        msr(key(SysReg::CntpTval), 0), // a deadline in the past
        mrs(key(SysReg::CntpCtl), 1),
    ]);
    h.steps(3);
    assert_eq!(h.cpu.x(1), 0);
}

/// A stalled `WFI` wakes on its own timer. This is the line a kernel tick
/// actually depends on: nothing outside the core moves, and the counter
/// advances because the stall itself charges an access.
#[test]
fn wfi_wakes_on_the_generic_timer() {
    let mut program = arm_physical_timer(6).to_vec();
    program.push(0xd503_207f); // WFI
    program.push(movz(1, 9, 0x1234, 0));
    let h = Harness::a53(&program);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    // Interrupts *masked*: DDI 0487 D1 wakes `WFI` on a pending interrupt even
    // when `PSTATE.I` would stop it being taken, and this is the case that
    // tells a wake-up event apart from an interrupt.
    regs.daif = daif::ALL;
    h.cpu.set_sysregs(regs);
    h.steps(5);
    assert!(h.cpu.is_waiting());
    for _ in 0..50 {
        if !h.cpu.is_waiting() {
            break;
        }
        h.steps(1);
    }
    assert!(!h.cpu.is_waiting(), "the timer ended the stall");
    assert_eq!(
        h.cpu.pc(),
        6 * 4,
        "and the instruction after the WFI ran, rather than a vector: the \
         wake-up event is not the interrupt, and PSTATE.I still masks it"
    );
}

/// A `WFI` that is *interrupted* has still completed. The exception is taken
/// and the stall is over, so an `ERET` back resumes at the instruction after
/// the `WFI` rather than going to sleep again.
///
/// The interrupt used to be decided before the wake-up event, so `State::wfi`
/// stayed set across the exception entry. The core mostly got away with it —
/// the next step saw the same condition still asserted and cleared the flag on
/// the way past, which is why `tests/a64/timer.rs` passes with the bug in
/// place. It did not get away with it when the condition was gone by then, or
/// when a snapshot was taken in that window: the restored core went to sleep
/// at the instruction after the `WFI` and stayed there.
///
/// So this asserts the flag *at the instant the exception is taken*, which is
/// the only place the difference is visible.
#[test]
fn a_wfi_ended_by_a_taken_interrupt_does_not_stall_again() {
    let h = Harness::a53(&[0xd503_207f, movz(1, 9, 0x1234, 0), NOP]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0; // and this time the interrupt *is* taken
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert!(h.cpu.is_waiting());

    h.cpu.set_interrupt(super::Lines::IRQ, true);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4280, "the IRQ was taken");
    assert!(
        !h.cpu.is_waiting(),
        "and the WFI is over, not merely deferred"
    );
    assert_eq!(
        h.cpu.sysregs().elr_el1,
        4,
        "ELR is the instruction after the WFI"
    );

    // The handler returns, and the core goes on rather than back to sleep.
    h.cpu.set_interrupt(super::Lines::IRQ, false);
    h.write_program(0x4280, &[ERET]);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4);
    h.steps(1);
    assert_eq!(h.cpu.x(9), 0x1234, "the instruction after the WFI ran");
}

/// `CNTKCTL_EL1` resets to zero, so EL0 reaches none of the timer — and the
/// refusal is a **trap** with `ESR_EL1.EC` 0x18 carrying the encoding, not an
/// UNDEFINED. A kernel virtualising the counter reads the register it must
/// emulate straight out of the syndrome.
#[test]
fn el0_cannot_read_the_counter_until_cntkctl_says_so() {
    let h = Harness::a53(&[mrs(key(SysReg::Cntvct), 7), mrs(key(SysReg::Cntvct), 7)]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.el = El::El0;
    regs.spsel = false;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4400, "the lower-EL synchronous vector");
    let esr = h.cpu.sysregs().esr_el1;
    assert_eq!(esr >> 26, ec::SYSREG, "trapped, not UNDEFINED");
    let iss = esr & 0x01ff_ffff;
    // DDI 0487 D17.2.37: Op0 21:20, Op2 19:17, Op1 16:14, CRn 13:10, Rt 9:5,
    // CRm 4:1, Direction 0. `CNTVCT_EL0` is 3, 3, c14, c0, 2 and the
    // destination is x7.
    assert_eq!((iss >> 20) & 3, 3, "Op0");
    assert_eq!((iss >> 17) & 7, 2, "Op2");
    assert_eq!((iss >> 14) & 7, 3, "Op1");
    assert_eq!((iss >> 10) & 0xf, 14, "CRn");
    assert_eq!((iss >> 5) & 0x1f, 7, "Rt");
    assert_eq!((iss >> 1) & 0xf, 0, "CRm");
    assert_eq!(iss & 1, 1, "a read");
    assert_eq!(h.cpu.sysregs().elr_el1, 0, "ELR points *at* the MRS");

    // With the bit set it goes through, and the wrong bit does not do.
    let mut regs = h.cpu.sysregs();
    regs.el = El::El0;
    regs.spsel = false;
    regs.cntkctl = super::sysreg::cntkctl::EL0PCTEN;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(0);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4400, "EL0PCTEN is the wrong gate for CNTVCT");

    let mut regs = h.cpu.sysregs();
    regs.el = El::El0;
    regs.spsel = false;
    regs.cntkctl = super::sysreg::cntkctl::EL0VCTEN;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(0);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "and with EL0VCTEN it is an ordinary read");
    assert_eq!(h.cpu.x(7), h.cpu.counter());
}

/// Run one instruction at EL0 with the given `SCTLR_EL1`, and report where it
/// went and what `ESR_EL1` says.
fn at_el0_with_sctlr(word: u32, sctlr_value: u64) -> (u64, u64) {
    let h = Harness::a53(&[word]);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.el = El::El0;
    regs.spsel = false;
    regs.sctlr = sctlr_value;
    h.cpu.set_sysregs(regs);
    h.cpu.set_x(3, 0x100);
    h.steps(1);
    (h.cpu.pc(), h.cpu.sysregs().esr_el1)
}

/// `WFI` at EL0 traps to EL1 unless `SCTLR_EL1.nTWI` lets it through.
///
/// DDI 0487C.a D10.2.100, `SCTLR_EL1.nTWI`: "0 Any attempt to execute a WFI
/// instruction at EL0 is trapped EL1, if the instruction would otherwise have
/// caused the PE to enter a low-power state. 1 This control does not cause
/// any instructions to be trapped." C6.2 `WFI`: "if !InterruptPending() then
/// if PSTATE.EL == EL0 then AArch64.CheckForWFxTrap(EL1, FALSE); ...
/// WaitForInterrupt();", and `AArch64.WFxTrap`: "exception.syndrome<24:20> =
/// ConditionSyndrome(); exception.syndrome<0> = if is_wfe then '1' else '0';"
/// with a preferred return of `ThisInstrAddr()`.
///
/// The bit was not looked at, so a kernel that clears it — to keep a user
/// program from parking the processor, or to see it try — got neither.
#[test]
fn el0_wfi_follows_sctlr_ntwi() {
    use super::sysreg::sctlr;
    const WFI: u32 = 0xd503_207f;
    let run = |sctlr_value: u64, el: El| {
        let h = Harness::a53(&[WFI]);
        let mut regs = h.cpu.sysregs();
        regs.vbar_el1 = 0x4000;
        regs.el = el;
        regs.spsel = el != El::El0;
        regs.sctlr = sctlr_value;
        h.cpu.set_sysregs(regs);
        h.steps(1);
        (h.cpu.pc(), h.cpu.sysregs(), h.cpu.is_waiting())
    };
    // Clear: trapped, with the trapped instruction as the return address.
    let (pc, regs, waiting) = run(0, El::El0);
    assert_eq!(pc, 0x4400, "a synchronous exception from a lower level");
    assert!(!waiting, "and the core did not go to sleep");
    assert_eq!(regs.esr_el1 >> 26, ec::WF);
    assert_eq!((regs.esr_el1 >> 25) & 1, 1, "IL: a 32-bit instruction");
    assert_eq!(
        regs.esr_el1 & 0x01ff_ffff,
        (1 << 24) | (0b1110 << 20),
        "CV set, COND 0b1110, TI 0 for WFI"
    );
    assert_eq!(regs.elr_el1, 0, "the WFI itself");
    // Set: an ordinary WFI, which stalls.
    let (pc, _, waiting) = run(sctlr::NTWI, El::El0);
    assert_eq!(pc, 4);
    assert!(waiting);
    // The control is EL0's: EL1 waits whatever the bit says.
    let (pc, _, waiting) = run(0, El::El1);
    assert_eq!(pc, 4);
    assert!(waiting);
}

/// DDI 0487C.a C5.1.4, table C5-1: `IC IVAU` and `DC CVAU`/`CVAC`/`CIVAC` are,
/// "When SCTLR_EL1.UCI == 1, accessible from EL0 or higher". D1.15.2: with
/// `UCI` clear, "any attempt to execute a cache maintenance instruction at EL0
/// is trapped to EL1", reported "using EC value 0x18".
///
/// Both halves used to be UNDEFINED, which is a `SIGILL` for every user-space
/// program that writes code and then flushes the instruction cache.
#[test]
fn el0_cache_maintenance_follows_sctlr_uci() {
    use super::sysreg::sctlr;
    // `SYS #3, C7, C<m>, #1, X3`.
    let cache_op = |crm: u32| 0xd50b_7023 | (crm << 8);
    for crm in [5, 10, 11, 14] {
        let (pc, esr) = at_el0_with_sctlr(cache_op(crm), sctlr::UCI);
        assert_eq!((pc, esr), (4, 0), "CRm {crm} with UCI set is a no-op");

        let (pc, esr) = at_el0_with_sctlr(cache_op(crm), 0);
        assert_eq!(pc, 0x4400, "CRm {crm} with UCI clear traps");
        assert_eq!(esr >> 26, ec::SYSREG);
        let iss = esr & 0x01ff_ffff;
        assert_eq!((iss >> 20) & 3, 1, "Op0");
        assert_eq!((iss >> 17) & 7, 1, "Op2");
        assert_eq!((iss >> 14) & 7, 3, "Op1");
        assert_eq!((iss >> 10) & 0xf, 7, "CRn");
        assert_eq!((iss >> 5) & 0x1f, 3, "Rt");
        assert_eq!((iss >> 1) & 0xf, u64::from(crm), "CRm");
        assert_eq!(iss & 1, 0, "a write");
    }
    // The set-and-way and TLB operations are EL1's whatever `UCI` says:
    // `DC ISW, X3` and `TLBI VMALLE1`.
    for word in [0xd508_7643, 0xd508_871f] {
        let (pc, esr) = at_el0_with_sctlr(word, sctlr::UCI);
        assert_eq!(pc, 0x4400);
        assert_eq!(esr >> 26, ec::UNKNOWN);
    }
}

/// DDI 0487C.a D1.15.2: "SCTLR_EL1.UMA traps EL0 execution of MSR and MRS
/// instructions that access the PSTATE.{D, A, I, F} masks to EL1", and
/// C6.2.174's decode: "if op1 == '011' && PSTATE.EL == EL0 && (IsInHost() ||
/// SCTLR_EL1.UMA == '0') then AArch64.SystemRegisterTrap(EL1, '00', op2, op1,
/// '0100', '11111', CRm, '0')". All three forms, both ways: the register
/// forms used to go through at EL0 unconditionally, and the immediate form
/// was UNDEFINED unconditionally.
#[test]
fn el0_access_to_the_interrupt_masks_follows_sctlr_uma() {
    use super::sysreg::sctlr;
    let daifset = 0xd503_40df | (0xf << 8); // `MSR DAIFSet, #15`
    for (word, rt, read) in [
        (mrs(key(SysReg::DaifReg), 3), 3, 1),
        (msr(key(SysReg::DaifReg), 3), 3, 0),
        (daifset, 31, 0),
    ] {
        let (pc, esr) = at_el0_with_sctlr(word, 0);
        assert_eq!(pc, 0x4400, "{word:#x} traps with UMA clear");
        assert_eq!(esr >> 26, ec::SYSREG, "{word:#x}");
        assert_eq!((esr >> 5) & 0x1f, rt, "{word:#x}: Rt");
        assert_eq!(esr & 1, read, "{word:#x}: direction");
        assert_eq!((esr >> 14) & 7, 3, "{word:#x}: Op1");
        assert_eq!((esr >> 10) & 0xf, 4, "{word:#x}: CRn");

        let (pc, esr) = at_el0_with_sctlr(word, sctlr::UMA);
        assert_eq!((pc, esr), (4, 0), "{word:#x} goes through with UMA set");
    }
    // `SPSel` is never EL0's: `MSR SPSel, #1` stays UNDEFINED.
    let (pc, esr) = at_el0_with_sctlr(0xd500_41bf, sctlr::UMA);
    assert_eq!(pc, 0x4400);
    assert_eq!(esr >> 26, ec::UNKNOWN);
}

/// DDI 0487C.a D1.15.2: "SCTLR_EL1.UCT traps EL0 accesses to the CTR_EL0 to
/// EL1: 1: EL0 accesses to the CTR_EL0 are not trapped to EL1. 0: EL0 accesses
/// to the CTR_EL0 are trapped to EL1."
#[test]
fn el0_reads_ctr_el0_only_with_sctlr_uct() {
    use super::sysreg::sctlr;
    let word = mrs(key(SysReg::Ctr), 3);
    let (pc, esr) = at_el0_with_sctlr(word, 0);
    assert_eq!(pc, 0x4400);
    assert_eq!(esr >> 26, ec::SYSREG);
    assert_eq!(esr & 1, 1, "a read");
    let (pc, esr) = at_el0_with_sctlr(word, sctlr::UCT);
    assert_eq!((pc, esr), (4, 0));
}

/// EL1 is never gated by `CNTKCTL_EL1` — the level that owns the gate is not
/// subject to it.
#[test]
fn el1_reaches_the_timer_with_cntkctl_clear() {
    let h = Harness::a53(&[mrs(key(SysReg::Cntvct), 0), mrs(key(SysReg::CntpCtl), 1)]);
    assert_eq!(h.cpu.sysregs().cntkctl, 0);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 8, "no trap");
}

/// `TPIDRRO_EL0` is the register whose name is about EL0: the kernel writing
/// it at EL1 is the entire purpose of it. This used to raise UNDEFINED,
/// because "read-only at EL0" and "read-only everywhere" were the same
/// [`super::sysreg::Access`] variant.
#[test]
fn el1_may_write_the_read_only_thread_pointer() {
    let h = Harness::a53(&[movz(1, 0, 0x1234, 0), msr(key(SysReg::TpidrroEl0), 0)]);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 8, "no exception");
    assert_eq!(h.cpu.sysregs().tpidrro_el0, 0x1234);
}

/// ...while a register that really is read-only at every level still refuses
/// the write, which is what keeps the fix above from being a hole.
#[test]
fn nothing_may_write_the_cache_type_register() {
    for reg in [SysReg::Ctr, SysReg::Dczid, SysReg::Cntpct, SysReg::Cntvct] {
        let h = Harness::a53(&[msr(key(reg), 0)]);
        let mut regs = h.cpu.sysregs();
        regs.vbar_el1 = 0x4000;
        h.cpu.set_sysregs(regs);
        h.steps(1);
        assert_eq!(h.cpu.pc(), 0x4200, "{reg:?} accepted a write");
        assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
    }
}

/// A `cntdiv` of zero would be a division by zero on the first `MRS`, so it is
/// refused where the board says it rather than clamped where the guest would
/// never see it.
#[test]
fn a_zero_counter_divisor_is_refused() {
    let props = Props::new().with("cntdiv", 0u64);
    let err = Cpu::from_props(&props).expect_err("cntdiv = 0 is refused");
    assert!(alloc::format!("{err}").contains("cntdiv"), "{err}");
}

/// `CNTFRQ_EL0` is 32 bits wide, so a board naming a wider frequency is
/// refused rather than handed to a guest that would read one value and write
/// another back.
#[test]
fn a_counter_frequency_wider_than_the_register_is_refused() {
    let props = Props::new().with("cntfrq", 1u64 << 33);
    let err = Cpu::from_props(&props).expect_err("it does not fit in CNTFRQ_EL0");
    assert!(alloc::format!("{err}").contains("cntfrq"), "{err}");

    // A `Config` built by hand has nowhere to report to, so it is masked.
    let h = Harness::new(
        Config::cortex_a53().with_counter(1 << 33, 1),
        &[mrs(key(SysReg::Cntfrq), 0)],
    );
    h.steps(1);
    assert_eq!(h.cpu.x(0), 0);
}

/// The timer registers are guest state and go in the snapshot: a machine saved
/// with a timer forty counts from firing must come back forty counts from
/// firing, not a whole period from it.
#[test]
fn the_timer_survives_a_snapshot() -> Result<()> {
    let h = Harness::new(
        Config::cortex_a53().with_counter(24_000_000, 8),
        &arm_physical_timer(4096),
    );
    let mut regs = h.cpu.sysregs();
    regs.cntkctl = super::sysreg::cntkctl::EL0VCTEN;
    h.cpu.set_sysregs(regs);
    h.steps(4);
    assert_ne!(h.cpu.sysregs().cntp_cval, 0);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name)?;
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
        h.cpu.save(&mut chunk)?;
    }
    let bytes = w.to_vec()?;

    let restored = Cpu::new(h.cpu.config());
    let reader = StateReader::new(&bytes)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    restored.load(&mut cr)?;
    cr.end()?;
    assert_eq!(restored.sysregs(), h.cpu.sysregs());
    assert_eq!(restored.counter(), h.cpu.counter());
    Ok(())
}

// ---------------------------------------------------------------------------
// Saturating and rounding arithmetic, and `FPSR.QC`
// ---------------------------------------------------------------------------
//
// Every word below is `llvm-mc -triple=aarch64`'s encoding of the assembly in
// its doc comment. None of them was derived from the masks in `isa.rs`, which
// is the only reason `the_saturating_encodings_decode` says anything those
// masks do not already say about themselves.

/// `sqadd v0.16b, v1.16b, v2.16b`.
const SQADD_16B: u32 = 0x4e22_0c20;
/// `uqadd v0.16b, v1.16b, v2.16b`.
const UQADD_16B: u32 = 0x6e22_0c20;
/// `sqsub v0.8h, v1.8h, v2.8h`.
const SQSUB_8H: u32 = 0x4e62_2c20;
/// `uqsub v0.4s, v1.4s, v2.4s`.
const UQSUB_4S: u32 = 0x6ea2_2c20;
/// `sqadd v0.2d, v1.2d, v2.2d`.
const SQADD_2D: u32 = 0x4ee2_0c20;
/// `srhadd v0.16b, v1.16b, v2.16b`.
const SRHADD_16B: u32 = 0x4e22_1420;
/// `urhadd v0.16b, v1.16b, v2.16b`.
const URHADD_16B: u32 = 0x6e22_1420;
/// `shadd v0.16b, v1.16b, v2.16b`.
const SHADD_16B: u32 = 0x4e22_0420;
/// `uhadd v0.16b, v1.16b, v2.16b`.
const UHADD_16B: u32 = 0x6e22_0420;
/// `shsub v0.16b, v1.16b, v2.16b`.
const SHSUB_16B: u32 = 0x4e22_2420;
/// `uhsub v0.16b, v1.16b, v2.16b`.
const UHSUB_16B: u32 = 0x6e22_2420;
/// `sqshl v0.16b, v1.16b, v2.16b`.
const SQSHL_16B: u32 = 0x4e22_4c20;
/// `uqshl v0.16b, v1.16b, v2.16b`.
const UQSHL_16B: u32 = 0x6e22_4c20;
/// `srshl v0.2d, v1.2d, v2.2d`.
const SRSHL_2D: u32 = 0x4ee2_5420;
/// `urshl v0.2d, v1.2d, v2.2d`.
const URSHL_2D: u32 = 0x6ee2_5420;
/// `sqrshl v0.16b, v1.16b, v2.16b`.
const SQRSHL_16B: u32 = 0x4e22_5c20;
/// `uqrshl v0.16b, v1.16b, v2.16b`.
const UQRSHL_16B: u32 = 0x6e22_5c20;
/// `sqdmulh v0.8h, v1.8h, v2.8h`.
const SQDMULH_8H: u32 = 0x4e62_b420;
/// `sqrdmulh v0.8h, v1.8h, v2.8h`.
const SQRDMULH_8H: u32 = 0x6e62_b420;
/// `suqadd v0.16b, v1.16b`.
const SUQADD_16B: u32 = 0x4e20_3820;
/// `usqadd v0.16b, v1.16b`.
const USQADD_16B: u32 = 0x6e20_3820;
/// `sqabs v0.16b, v1.16b`.
const SQABS_16B: u32 = 0x4e20_7820;
/// `sqneg v0.16b, v1.16b`.
const SQNEG_16B: u32 = 0x6e20_7820;
/// `sqxtn v0.8b, v1.8h`.
const SQXTN_8B: u32 = 0x0e21_4820;
/// `sqxtn2 v0.16b, v1.8h`.
const SQXTN2_16B: u32 = 0x4e21_4820;
/// `uqxtn v0.8b, v1.8h`.
const UQXTN_8B: u32 = 0x2e21_4820;
/// `sqxtun v0.8b, v1.8h`.
const SQXTUN_8B: u32 = 0x2e21_2820;
/// `sqshl v0.16b, v1.16b, #3`.
const SQSHL_16B_IMM: u32 = 0x4f0b_7420;
/// `uqshl v0.16b, v1.16b, #3`.
const UQSHL_16B_IMM: u32 = 0x6f0b_7420;
/// `sqshlu v0.16b, v1.16b, #3`.
const SQSHLU_16B_IMM: u32 = 0x6f0b_6420;
/// `srshr v0.16b, v1.16b, #3`.
const SRSHR_16B_IMM: u32 = 0x4f0d_2420;
/// `urshr v0.16b, v1.16b, #3`.
const URSHR_16B_IMM: u32 = 0x6f0d_2420;
/// `srsra v0.16b, v1.16b, #3`.
const SRSRA_16B_IMM: u32 = 0x4f0d_3420;
/// `ursra v0.16b, v1.16b, #3`.
const URSRA_16B_IMM: u32 = 0x6f0d_3420;
/// `rshrn v0.8b, v1.8h, #3`.
const RSHRN_8B_IMM: u32 = 0x0f0d_8c20;
/// `sqshrn v0.8b, v1.8h, #3`.
const SQSHRN_8B_IMM: u32 = 0x0f0d_9420;
/// `uqshrn v0.8b, v1.8h, #3`.
const UQSHRN_8B_IMM: u32 = 0x2f0d_9420;
/// `sqrshrn v0.8b, v1.8h, #3`.
const SQRSHRN_8B_IMM: u32 = 0x0f0d_9c20;
/// `uqrshrn v0.8b, v1.8h, #3`.
const UQRSHRN_8B_IMM: u32 = 0x2f0d_9c20;
/// `sqshrun v0.8b, v1.8h, #3`.
const SQSHRUN_8B_IMM: u32 = 0x2f0d_8420;
/// `sqrshrun v0.8b, v1.8h, #3`.
const SQRSHRUN_8B_IMM: u32 = 0x2f0d_8c20;
/// `sqdmull v0.4s, v1.4h, v2.4h`.
const SQDMULL_4S: u32 = 0x0e62_d020;
/// `sqdmull2 v0.4s, v1.8h, v2.8h`.
const SQDMULL2_4S: u32 = 0x4e62_d020;
/// `sqdmlal v0.4s, v1.4h, v2.4h`.
const SQDMLAL_4S: u32 = 0x0e62_9020;
/// `sqdmlsl v0.4s, v1.4h, v2.4h`.
const SQDMLSL_4S: u32 = 0x0e62_b020;
/// `sqadd b0, b1, b2`.
const SQADD_B: u32 = 0x5e22_0c20;
/// `uqadd b0, b1, b2`.
const UQADD_B: u32 = 0x7e22_0c20;
/// `sqadd d0, d1, d2`.
const SQADD_D: u32 = 0x5ee2_0c20;
/// `sqsub b0, b1, b2`.
const SQSUB_B: u32 = 0x5e22_2c20;
/// `sqshl b0, b1, b2`.
const SQSHL_B: u32 = 0x5e22_4c20;
/// `sqrshl h0, h1, h2`.
const SQRSHL_H: u32 = 0x5e62_5c20;
/// `uqrshl s0, s1, s2`.
const UQRSHL_S: u32 = 0x7ea2_5c20;
/// `sqdmulh h0, h1, h2`.
const SQDMULH_H: u32 = 0x5e62_b420;
/// `sqrdmulh s0, s1, s2`.
const SQRDMULH_S: u32 = 0x7ea2_b420;
/// `suqadd b0, b1`.
const SUQADD_B: u32 = 0x5e20_3820;
/// `usqadd b0, b1`.
const USQADD_B: u32 = 0x7e20_3820;
/// `sqabs b0, b1`.
const SQABS_B: u32 = 0x5e20_7820;
/// `sqneg d0, d1`.
const SQNEG_D: u32 = 0x7ee0_7820;
/// `sqxtn b0, h1`.
const SQXTN_B: u32 = 0x5e21_4820;
/// `uqxtn s0, d1`.
const UQXTN_S: u32 = 0x7ea1_4820;
/// `sqxtun h0, s1`.
const SQXTUN_H: u32 = 0x7e61_2820;
/// `sqdmull s0, h1, h2`.
const SQDMULL_S: u32 = 0x5e62_d020;
/// `sqdmlal d0, s1, s2`.
const SQDMLAL_D: u32 = 0x5ea2_9020;
/// `sqdmlsl s0, h1, h2`.
const SQDMLSL_S: u32 = 0x5e62_b020;
/// `sqshl b0, b1, #3`.
const SQSHL_B_IMM: u32 = 0x5f0b_7420;
/// `uqshl d0, d1, #3`.
const UQSHL_D_IMM: u32 = 0x7f43_7420;
/// `sqshlu h0, h1, #3`.
const SQSHLU_H_IMM: u32 = 0x7f13_6420;
/// `sqshrn b0, h1, #3`.
const SQSHRN_B_IMM: u32 = 0x5f0d_9420;
/// `uqshrn b0, h1, #3`.
const UQSHRN_B_IMM: u32 = 0x7f0d_9420;
/// `sqrshrn s0, d1, #3`.
const SQRSHRN_S_IMM: u32 = 0x5f3d_9c20;
/// `uqrshrn h0, s1, #3`.
const UQRSHRN_H_IMM: u32 = 0x7f1d_9c20;
/// `sqshrun b0, h1, #3`.
const SQSHRUN_B_IMM: u32 = 0x7f0d_8420;
/// `sqrshrun b0, h1, #3`.
const SQRSHRUN_B_IMM: u32 = 0x7f0d_8c20;
/// `sshl d0, d1, d2`.
const SSHL_D: u32 = 0x5ee2_4420;
/// `ushl d0, d1, d2`.
const USHL_D: u32 = 0x7ee2_4420;
/// `srshl d0, d1, d2`.
const SRSHL_D: u32 = 0x5ee2_5420;
/// `urshl d0, d1, d2`.
const URSHL_D: u32 = 0x7ee2_5420;

/// `FPSR.QC`, bit 27 — the flag this whole group exists around.
const QC: u64 = super::fp::fpsr::QC;

/// Every saturating and rounding encoding decodes, and to a row of the right
/// feature.
#[test]
fn the_saturating_encodings_decode() {
    let words = [
        SQADD_16B,
        UQADD_16B,
        SQSUB_8H,
        UQSUB_4S,
        SQADD_2D,
        SRHADD_16B,
        URHADD_16B,
        SHADD_16B,
        UHADD_16B,
        SHSUB_16B,
        UHSUB_16B,
        SQSHL_16B,
        UQSHL_16B,
        SRSHL_2D,
        URSHL_2D,
        SQRSHL_16B,
        UQRSHL_16B,
        SQDMULH_8H,
        SQRDMULH_8H,
        SUQADD_16B,
        USQADD_16B,
        SQABS_16B,
        SQNEG_16B,
        SQXTN_8B,
        SQXTN2_16B,
        UQXTN_8B,
        SQXTUN_8B,
        SQSHL_16B_IMM,
        UQSHL_16B_IMM,
        SQSHLU_16B_IMM,
        SRSHR_16B_IMM,
        URSHR_16B_IMM,
        SRSRA_16B_IMM,
        URSRA_16B_IMM,
        RSHRN_8B_IMM,
        SQSHRN_8B_IMM,
        UQSHRN_8B_IMM,
        SQRSHRN_8B_IMM,
        UQRSHRN_8B_IMM,
        SQSHRUN_8B_IMM,
        SQRSHRUN_8B_IMM,
        SQDMULL_4S,
        SQDMULL2_4S,
        SQDMLAL_4S,
        SQDMLSL_4S,
        SQADD_B,
        UQADD_B,
        SQADD_D,
        SQSUB_B,
        SQSHL_B,
        SQRSHL_H,
        UQRSHL_S,
        SQDMULH_H,
        SQRDMULH_S,
        SUQADD_B,
        USQADD_B,
        SQABS_B,
        SQNEG_D,
        SQXTN_B,
        UQXTN_S,
        SQXTUN_H,
        SQDMULL_S,
        SQDMLAL_D,
        SQDMLSL_S,
        SQSHL_B_IMM,
        UQSHL_D_IMM,
        SQSHLU_H_IMM,
        SQSHRN_B_IMM,
        UQSHRN_B_IMM,
        SQRSHRN_S_IMM,
        UQRSHRN_H_IMM,
        SQSHRUN_B_IMM,
        SQRSHRUN_B_IMM,
        SSHL_D,
        USHL_D,
        SRSHL_D,
        URSHL_D,
    ];
    for word in words {
        let insn = super::isa::decode(word, Features::ALL)
            .unwrap_or_else(|| panic!("{word:08x} did not decode"));
        assert_eq!(insn.feat, super::isa::Feat::AdvSimd, "{word:08x}");
    }
}

/// ...and disassembles back to exactly the text `llvm-mc` printed for it.
///
/// The decode check above proves only that *a* row matched. This is the half
/// that catches a row matching the wrong instruction, a width read out of the
/// wrong field, and a shift amount computed in the wrong direction — the last
/// of which is a real hazard here, because `SQSHL Vd, Vn, #3` and
/// `SQSHRN Vd, Vn, #3` spell their amounts in one field read two ways.
#[test]
fn the_disassembler_spells_the_saturating_group() {
    let cases: &[(u32, &str)] = &[
        (SQADD_16B, "sqadd\tv0.16b, v1.16b, v2.16b"),
        (UQADD_16B, "uqadd\tv0.16b, v1.16b, v2.16b"),
        (SQSUB_8H, "sqsub\tv0.8h, v1.8h, v2.8h"),
        (UQSUB_4S, "uqsub\tv0.4s, v1.4s, v2.4s"),
        (SQADD_2D, "sqadd\tv0.2d, v1.2d, v2.2d"),
        (SRHADD_16B, "srhadd\tv0.16b, v1.16b, v2.16b"),
        (URHADD_16B, "urhadd\tv0.16b, v1.16b, v2.16b"),
        (SHADD_16B, "shadd\tv0.16b, v1.16b, v2.16b"),
        (UHADD_16B, "uhadd\tv0.16b, v1.16b, v2.16b"),
        (SHSUB_16B, "shsub\tv0.16b, v1.16b, v2.16b"),
        (UHSUB_16B, "uhsub\tv0.16b, v1.16b, v2.16b"),
        (SQSHL_16B, "sqshl\tv0.16b, v1.16b, v2.16b"),
        (UQSHL_16B, "uqshl\tv0.16b, v1.16b, v2.16b"),
        (SRSHL_2D, "srshl\tv0.2d, v1.2d, v2.2d"),
        (URSHL_2D, "urshl\tv0.2d, v1.2d, v2.2d"),
        (SQRSHL_16B, "sqrshl\tv0.16b, v1.16b, v2.16b"),
        (UQRSHL_16B, "uqrshl\tv0.16b, v1.16b, v2.16b"),
        (SQDMULH_8H, "sqdmulh\tv0.8h, v1.8h, v2.8h"),
        (SQRDMULH_8H, "sqrdmulh\tv0.8h, v1.8h, v2.8h"),
        (SUQADD_16B, "suqadd\tv0.16b, v1.16b"),
        (USQADD_16B, "usqadd\tv0.16b, v1.16b"),
        (SQABS_16B, "sqabs\tv0.16b, v1.16b"),
        (SQNEG_16B, "sqneg\tv0.16b, v1.16b"),
        (SQXTN_8B, "sqxtn\tv0.8b, v1.8h"),
        (SQXTN2_16B, "sqxtn2\tv0.16b, v1.8h"),
        (UQXTN_8B, "uqxtn\tv0.8b, v1.8h"),
        (SQXTUN_8B, "sqxtun\tv0.8b, v1.8h"),
        (SQSHL_16B_IMM, "sqshl\tv0.16b, v1.16b, #3"),
        (UQSHL_16B_IMM, "uqshl\tv0.16b, v1.16b, #3"),
        (SQSHLU_16B_IMM, "sqshlu\tv0.16b, v1.16b, #3"),
        (SRSHR_16B_IMM, "srshr\tv0.16b, v1.16b, #3"),
        (URSHR_16B_IMM, "urshr\tv0.16b, v1.16b, #3"),
        (SRSRA_16B_IMM, "srsra\tv0.16b, v1.16b, #3"),
        (URSRA_16B_IMM, "ursra\tv0.16b, v1.16b, #3"),
        (RSHRN_8B_IMM, "rshrn\tv0.8b, v1.8h, #3"),
        (SQSHRN_8B_IMM, "sqshrn\tv0.8b, v1.8h, #3"),
        (UQSHRN_8B_IMM, "uqshrn\tv0.8b, v1.8h, #3"),
        (SQRSHRN_8B_IMM, "sqrshrn\tv0.8b, v1.8h, #3"),
        (UQRSHRN_8B_IMM, "uqrshrn\tv0.8b, v1.8h, #3"),
        (SQSHRUN_8B_IMM, "sqshrun\tv0.8b, v1.8h, #3"),
        (SQRSHRUN_8B_IMM, "sqrshrun\tv0.8b, v1.8h, #3"),
        (SQDMULL_4S, "sqdmull\tv0.4s, v1.4h, v2.4h"),
        (SQDMULL2_4S, "sqdmull2\tv0.4s, v1.8h, v2.8h"),
        (SQDMLAL_4S, "sqdmlal\tv0.4s, v1.4h, v2.4h"),
        (SQDMLSL_4S, "sqdmlsl\tv0.4s, v1.4h, v2.4h"),
        (SQADD_B, "sqadd\tb0, b1, b2"),
        (UQADD_B, "uqadd\tb0, b1, b2"),
        (SQADD_D, "sqadd\td0, d1, d2"),
        (SQSUB_B, "sqsub\tb0, b1, b2"),
        (SQSHL_B, "sqshl\tb0, b1, b2"),
        (SQRSHL_H, "sqrshl\th0, h1, h2"),
        (UQRSHL_S, "uqrshl\ts0, s1, s2"),
        (SQDMULH_H, "sqdmulh\th0, h1, h2"),
        (SQRDMULH_S, "sqrdmulh\ts0, s1, s2"),
        (SUQADD_B, "suqadd\tb0, b1"),
        (USQADD_B, "usqadd\tb0, b1"),
        (SQABS_B, "sqabs\tb0, b1"),
        (SQNEG_D, "sqneg\td0, d1"),
        (SQXTN_B, "sqxtn\tb0, h1"),
        (UQXTN_S, "uqxtn\ts0, d1"),
        (SQXTUN_H, "sqxtun\th0, s1"),
        (SQDMULL_S, "sqdmull\ts0, h1, h2"),
        (SQDMLAL_D, "sqdmlal\td0, s1, s2"),
        (SQDMLSL_S, "sqdmlsl\ts0, h1, h2"),
        (SQSHL_B_IMM, "sqshl\tb0, b1, #3"),
        (UQSHL_D_IMM, "uqshl\td0, d1, #3"),
        (SQSHLU_H_IMM, "sqshlu\th0, h1, #3"),
        (SQSHRN_B_IMM, "sqshrn\tb0, h1, #3"),
        (UQSHRN_B_IMM, "uqshrn\tb0, h1, #3"),
        (SQRSHRN_S_IMM, "sqrshrn\ts0, d1, #3"),
        (UQRSHRN_H_IMM, "uqrshrn\th0, s1, #3"),
        (SQSHRUN_B_IMM, "sqshrun\tb0, h1, #3"),
        (SQRSHRUN_B_IMM, "sqrshrun\tb0, h1, #3"),
        (SSHL_D, "sshl\td0, d1, d2"),
        (USHL_D, "ushl\td0, d1, d2"),
        (SRSHL_D, "srshl\td0, d1, d2"),
        (URSHL_D, "urshl\td0, d1, d2"),
    ];
    for (word, want) in cases {
        let text = super::disasm::disassemble(*word, 0, Features::ALL).text;
        assert_eq!(&text, want, "{word:08x}");
    }
}

/// `FPSR.QC` used to be storage: writable, readable, and set by nothing at
/// all. This is what it means now.
///
/// Three properties, and each has been wrong in some implementation: the flag
/// is set by a clamp and not by an add, it is **sticky** — a later instruction
/// that does not saturate leaves it alone — and only a guest write to `FPSR`
/// clears it.
#[test]
fn saturation_sets_the_cumulative_flag_and_only_a_write_clears_it() {
    let h = simd(&[SQADD_16B, SQADD_16B, SQADD_16B]);
    // 1 + 1 in every lane: no clamp, no flag.
    h.cpu.set_v(1, 0x0101_0101_0101_0101_0101_0101_0101_0101);
    h.cpu.set_v(2, 0x0101_0101_0101_0101_0101_0101_0101_0101);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0202_0202_0202_0202_0202_0202_0202_0202);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0, "nothing clamped");

    // 127 + 1 in the *top* lane only: the flag is cumulative over the whole
    // register, so one lane of sixteen is enough to raise it — and that is the
    // information no lane's result carries, because a clamped 0x7f and an
    // honest 0x7f are the same byte.
    h.cpu.set_v(1, 0x7f << 120);
    h.cpu.set_v(2, 1 << 120);
    h.steps(1);
    assert_eq!(h.cpu.v(0) >> 120, 0x7f, "clamped, not wrapped to -128");
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0, "QC is set");

    // Sticky: an instruction that does not saturate does not clear it.
    h.cpu.set_v(1, 0);
    h.cpu.set_v(2, 0);
    h.steps(1);
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0, "still set");

    // Only a write to `FPSR` clears it, exactly like the exception flags.
    let mut regs = h.cpu.sysregs();
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0);
}

/// The halving and rounding-halving adds are in this group for the rounding
/// and **must not** touch `QC`: they cannot leave the element's range, and a
/// core that set the flag on them would make a guest's saturation check lie.
#[test]
fn the_halving_adds_never_raise_the_flag() {
    let h = simd(&[UHADD_16B, SRHADD_16B, URHADD_16B, SHSUB_16B]);
    let ones = u128::MAX;
    h.cpu.set_v(1, ones);
    h.cpu.set_v(2, ones);
    h.steps(1);
    assert_eq!(h.cpu.v(0), ones, "0xff + 0xff halved keeps the carry");
    // 0x7f + 0x7f rounds to 0x7f, and truncating would give 0x7e.
    h.cpu.set_v(1, 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f);
    h.cpu.set_v(2, 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f);
    h.steps(2);
    assert_eq!(h.cpu.v(0), 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f);
    // `SHSUB` reads both operands signed, so 0 - (-128) is 128 and halving it
    // gives 0x40. An unsigned reading would be 0 - 128 = -128, halved to 0xc0,
    // which is the difference the operands are chosen to show.
    h.cpu.set_v(1, 0);
    h.cpu.set_v(2, 0x8080_8080_8080_8080_8080_8080_8080_8080);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x4040_4040_4040_4040_4040_4040_4040_4040);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0, "no halving add sets QC");
}

/// The scalar forms clamp at the width the *encoding* names, not at the
/// doubleword every other scalar row in this core uses.
///
/// This is the distinction `Fmt::SimdScalarThreeSz` exists for: `SQADD B0` and
/// `SQADD D0` are the same row shape with a live `size`, and a core that read
/// the width from the row would clamp a byte add at 2⁶³.
#[test]
fn a_scalar_saturating_add_clamps_at_the_width_its_encoding_names() {
    let h = simd(&[SQADD_B, SQADD_D, UQADD_B, SQSUB_B]);
    h.cpu.set_v(1, 0x7f);
    h.cpu.set_v(2, 0x01);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7f, "a byte clamps at 127");
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
    // The same bit patterns as doublewords are nowhere near the boundary, and
    // the result fills the low eight *bytes* — the rest of the register is
    // zeroed, as every scalar SIMD write does.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x80);
    // Unsigned, the same 0x7f + 1 does not clamp at all.
    let mut regs = h.cpu.sysregs();
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x80);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0);
    // And a signed subtract off the bottom clamps at -128.
    h.cpu.set_v(1, 0x80);
    h.cpu.set_v(2, 0x01);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x80, "-128 - 1 clamps at -128");
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
}

/// `SUQADD` reads the **destination** as its signed accumulator and `Vn` as an
/// unsigned addend; `USQADD` reads them the other way round.
///
/// Swapping the two readings is invisible on more inputs than it looks: any
/// pair whose two readings sum to the same number hides it, and `-1 + 254`
/// against `255 + -2` is exactly such a pair. So each case below is chosen so
/// that the swapped reading gives a *different* answer.
#[test]
fn the_mixed_signedness_accumulates_read_the_destination_as_the_accumulator() {
    let h = simd(&[SUQADD_16B, SUQADD_16B, USQADD_16B, USQADD_16B]);
    // Vd = -1 (signed), Vn = 2 (unsigned): -1 + 2 = 1. This is the case that
    // separates the two readings — swapped, it would be 255 + 2 and clamp to
    // 127 with the flag raised.
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 0x0202_0202_0202_0202_0202_0202_0202_0202);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0101_0101_0101_0101_0101_0101_0101_0101,
        "signed accumulator, unsigned addend"
    );
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0);
    // Vd = -1 (signed), Vn = 0xfe (unsigned, 254): 253, which does *not* fit a
    // signed byte, so it clamps to 127 and raises the flag. Note that this
    // pair is symmetric — swapped it is 255 + -2, which is 253 as well — so it
    // says something about the *clamp* and nothing about the reading. The
    // conformance guest's first draft of this instruction had only a case of
    // this shape, and the mutation run is what noticed.
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 0xfefe_fefe_fefe_fefe_fefe_fefe_fefe_fefe);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f);
    assert_ne!(
        h.cpu.sysregs().fpsr & QC,
        0,
        "253 does not fit a signed byte"
    );
    // `USQADD` is the mirror: Vd = 1 (unsigned), Vn = 0xff (signed, -1), so
    // the sum is 0.
    let mut regs = h.cpu.sysregs();
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    h.cpu.set_v(0, 0x0101_0101_0101_0101_0101_0101_0101_0101);
    h.cpu.set_v(1, u128::MAX);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0, "unsigned accumulator, signed addend");
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0);
    // ...and one step further it clamps at *zero* rather than wrapping, which
    // is the bound only an unsigned destination has.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0);
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0, "0 + -1 clamps at zero");
}

/// The doubling multiply-high saturates at exactly one input pair, and it is
/// the one a plain `(a * b) >> N` never reaches: `-2^(N-1)` squared, doubled,
/// is one past the widest positive element.
#[test]
fn the_doubling_multiply_high_saturates_at_the_two_most_negative() {
    let h = simd(&[SQDMULH_H, SQDMULH_H, SQRDMULH_S]);
    h.cpu.set_v(1, 0x8000);
    h.cpu.set_v(2, 0x8000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7fff, "clamped to the widest positive");
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
    // One step away it is exact and raises nothing: 0x4000 * 0x8000 * 2 is
    // -2^30, whose top halfword is 0xc000.
    let mut regs = h.cpu.sysregs();
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    h.cpu.set_v(1, 0x4000);
    h.cpu.set_v(2, 0x8000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xc000);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0);
    // `SQRDMULH` adds half a lane before the shift, so its answer differs from
    // `SQDMULH`'s at exactly the inputs whose doubled product lands on a half:
    // 2^30 times 1, doubled, is 2^31, whose top word is 0 truncated and 1
    // rounded. Multiplying by 2 instead would give 1 either way, which is a
    // case that cannot fail.
    h.cpu.set_v(1, 0x4000_0000);
    h.cpu.set_v(2, 0x0000_0001);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 1, "rounded up from exactly a half");
}

/// `SQXTN` writes the low half of its destination and zeroes the top;
/// `SQXTN2` writes the top half and *keeps* the low one. That is the same `Q`
/// rule `XTN` follows, and it now has three more instructions relying on it.
#[test]
fn the_extract_narrows_choose_a_destination_half_and_clamp() {
    let h = simd(&[SQXTN_8B, SQXTN2_16B, UQXTN_8B, SQXTUN_8B]);
    // Eight halfwords: 0x1234 does not fit a signed byte, -1 does.
    let source = 0x1234_1234_1234_1234_ffff_ffff_ffff_ffffu128;
    h.cpu.set_v(1, source);
    h.cpu.set_v(0, u128::MAX);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x7f7f_7f7f_ffff_ffff,
        "the top four clamp, the low four are -1, and the top half is zeroed"
    );
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
    // `SQXTN2` merges into the half `Q` selects.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7f7f_7f7f_ffff_ffff_7f7f_7f7f_ffff_ffff);
    // Unsigned reads the same bits as 0xffff, which does not fit a byte.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xffff_ffff_ffff_ffff);
    // `SQXTUN` reads the source signed and bounds the result *unsigned*, so
    // -1 clamps down to zero and 0x1234 clamps up to 255 — neither of which a
    // single signedness flag can express, and both of which differ from what
    // `SQXTN` above produced from the same bits.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xffff_ffff_0000_0000);
}

/// A saturating shift by an immediate shifts **left**, and a narrowing one
/// shifts right — out of the same `immh`:`immb` field, read two different
/// ways. Getting the direction wrong gives a shift of the right magnitude in
/// the wrong direction, which no decode check can see.
#[test]
fn the_immediate_shifts_read_one_field_in_two_directions() {
    let h = simd(&[SQSHL_16B_IMM, SQSHLU_16B_IMM, SQSHRN_8B_IMM, SRSHR_16B_IMM]);
    // `SQSHL Vd.16B, Vn.16B, #3` of 0x11 is 0x88, which does not fit a signed
    // byte, so it clamps to 0x7f.
    h.cpu.set_v(1, 0x1111_1111_1111_1111_1111_1111_1111_1111);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f);
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
    // `SQSHLU` bounds the same value unsigned, so 0x88 fits.
    let mut regs = h.cpu.sysregs();
    regs.fpsr = 0;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x8888_8888_8888_8888_8888_8888_8888_8888);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0);
    // `SQSHRN Vd.8B, Vn.8H, #3` shifts *right*: 0x1111 >> 3 is 0x222, which
    // does not fit a signed byte.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7f7f_7f7f_7f7f_7f7f);
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
    // `SRSHR` rounds and saturates at nothing. 0x1c shifted right three places
    // is 3.5, which rounds to 4 and truncates to 3 — an input chosen so that
    // dropping the rounding changes the answer.
    h.cpu.set_v(1, 0x1c1c_1c1c_1c1c_1c1c_1c1c_1c1c_1c1c_1c1c);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0404_0404_0404_0404_0404_0404_0404_0404);
}

/// The doubling long multiply saturates **twice**, in order: the product
/// first, then the accumulation. A core that clamps only the sum gets the
/// single input pair where the product itself overflows wrong.
#[test]
fn the_doubling_long_multiply_saturates_the_product_and_then_the_sum() {
    let h = simd(&[SQDMULL_4S, SQDMLAL_4S, SQDMLSL_4S]);
    // 0x8000 squared, doubled, is 2^31 — one past a signed word.
    h.cpu.set_v(1, 0x8000_8000_8000_8000);
    h.cpu.set_v(2, 0x8000_8000_8000_8000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffff);
    assert_ne!(h.cpu.sysregs().fpsr & QC, 0);
    // Accumulating that clamped product into an already-large destination
    // clamps a second time.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffff);
    // Subtracting the same clamped product from that destination is exact, so
    // only the product's own saturation is in play here.
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0);
}

/// The widths this group does not have, each `UNDEFINED` rather than quietly
/// picking a shape. `llvm-mc` rejects every one of these words too, which is
/// what the enumerated sweep over the group established.
#[test]
fn the_reserved_widths_of_the_saturating_group_are_undefined() {
    // A doubleword halving add: there is no `SHADD Vd.2D`.
    let doubleword = |word: u32| word | (3 << 22);
    // `SQDMULH` exists at the halfword and the word only.
    let byte = |word: u32| word & !(3 << 22);
    let cases = [
        doubleword(SHADD_16B),
        doubleword(SRHADD_16B),
        doubleword(SHSUB_16B),
        doubleword(SQDMULH_H),
        byte(SQDMULH_H),
        byte(SQDMULL_4S),
        doubleword(SQDMULL_4S),
    ];
    for word in cases {
        assert!(
            super::isa::decode(word, Features::ALL).is_none() || {
                let h = simd(&[word]);
                h.steps(1);
                h.cpu.sysregs().esr_el1 >> 26 == ec::UNKNOWN
            },
            "{word:08x} should not execute"
        );
    }
}

// ---------------------------------------------------------------------------
// The halving narrows: `ADDHN`, `RADDHN`, `SUBHN`, `RSUBHN`
// ---------------------------------------------------------------------------
//
// The group a real glibc stops on. Its `strlen` compares sixteen bytes with
// `CMEQ`, folds the sixteen-byte mask down to eight with `ADDHN v2.8b, v1.8h,
// v1.8h`, and moves the result to a general register — so every dynamically
// linked program on this architecture executes it before it reaches `main`.
//
// Every word below is `llvm-mc -triple=aarch64`'s encoding of the assembly in
// its doc comment.

/// `addhn v0.8b, v1.8h, v2.8h`.
const ADDHN_8B: u32 = 0x0e22_4020;
/// `addhn2 v0.16b, v1.8h, v2.8h`.
const ADDHN2_16B: u32 = 0x4e22_4020;
/// `addhn v0.4h, v1.4s, v2.4s`.
const ADDHN_4H: u32 = 0x0e62_4020;
/// `addhn v0.2s, v1.2d, v2.2d`.
const ADDHN_2S: u32 = 0x0ea2_4020;
/// `addhn2 v0.4s, v1.2d, v2.2d`.
const ADDHN2_4S: u32 = 0x4ea2_4020;
/// `raddhn v0.8b, v1.8h, v2.8h`.
const RADDHN_8B: u32 = 0x2e22_4020;
/// `raddhn2 v0.16b, v1.8h, v2.8h`.
const RADDHN2_16B: u32 = 0x6e22_4020;
/// `raddhn v0.4h, v1.4s, v2.4s`.
const RADDHN_4H: u32 = 0x2e62_4020;
/// `subhn v0.8b, v1.8h, v2.8h`.
const SUBHN_8B: u32 = 0x0e22_6020;
/// `subhn2 v0.16b, v1.8h, v2.8h`.
const SUBHN2_16B: u32 = 0x4e22_6020;
/// `subhn v0.2s, v1.2d, v2.2d`.
const SUBHN_2S: u32 = 0x0ea2_6020;
/// `rsubhn v0.8b, v1.8h, v2.8h`.
const RSUBHN_8B: u32 = 0x2e22_6020;
/// `rsubhn2 v0.16b, v1.8h, v2.8h`.
const RSUBHN2_16B: u32 = 0x6e22_6020;
/// `rsubhn v0.2s, v1.2d, v2.2d`.
const RSUBHN_2S: u32 = 0x2ea2_6020;
/// `addhn v2.8b, v1.8h, v1.8h` — the word glibc's `strlen` stopped on.
const ADDHN_STRLEN: u32 = 0x0e21_4022;

/// Every halving-narrow word decodes, and to an Advanced SIMD row.
#[test]
fn the_halving_narrow_encodings_decode() {
    let words = [
        ADDHN_8B,
        ADDHN2_16B,
        ADDHN_4H,
        ADDHN_2S,
        ADDHN2_4S,
        RADDHN_8B,
        RADDHN2_16B,
        RADDHN_4H,
        SUBHN_8B,
        SUBHN2_16B,
        SUBHN_2S,
        RSUBHN_8B,
        RSUBHN2_16B,
        RSUBHN_2S,
        ADDHN_STRLEN,
    ];
    for word in words {
        let insn = super::isa::decode(word, Features::ALL)
            .unwrap_or_else(|| panic!("{word:08x} did not decode"));
        assert_eq!(insn.feat, super::isa::Feat::AdvSimd, "{word:08x}");
    }
}

/// ...and disassembles back to exactly the text `llvm-mc` printed.
///
/// The operand shapes are the point: `size` names the **destination** here and
/// the sources are one width wider, which is the reverse of what the same
/// field means for `SADDL` three rows above it in the same encoding group. A
/// core that shared a helper between the two would print
/// `addhn v0.8h, v1.8b, v2.8b` and be consistently wrong in both readers.
#[test]
fn the_disassembler_spells_the_halving_narrows() {
    let cases: &[(u32, &str)] = &[
        (ADDHN_8B, "addhn\tv0.8b, v1.8h, v2.8h"),
        (ADDHN2_16B, "addhn2\tv0.16b, v1.8h, v2.8h"),
        (ADDHN_4H, "addhn\tv0.4h, v1.4s, v2.4s"),
        (ADDHN_2S, "addhn\tv0.2s, v1.2d, v2.2d"),
        (ADDHN2_4S, "addhn2\tv0.4s, v1.2d, v2.2d"),
        (RADDHN_8B, "raddhn\tv0.8b, v1.8h, v2.8h"),
        (RADDHN2_16B, "raddhn2\tv0.16b, v1.8h, v2.8h"),
        (RADDHN_4H, "raddhn\tv0.4h, v1.4s, v2.4s"),
        (SUBHN_8B, "subhn\tv0.8b, v1.8h, v2.8h"),
        (SUBHN2_16B, "subhn2\tv0.16b, v1.8h, v2.8h"),
        (SUBHN_2S, "subhn\tv0.2s, v1.2d, v2.2d"),
        (RSUBHN_8B, "rsubhn\tv0.8b, v1.8h, v2.8h"),
        (RSUBHN2_16B, "rsubhn2\tv0.16b, v1.8h, v2.8h"),
        (RSUBHN_2S, "rsubhn\tv0.2s, v1.2d, v2.2d"),
        (ADDHN_STRLEN, "addhn\tv2.8b, v1.8h, v1.8h"),
    ];
    for (word, want) in cases {
        let text = super::disasm::disassemble(*word, 0, Features::ALL).text;
        assert_eq!(&text, want, "{word:08x}");
    }
}

/// What the instruction computes: the **top** half of a sum of elements twice
/// the destination's width.
#[test]
fn a_halving_narrow_keeps_the_top_half_of_the_sum() {
    let h = simd(&[ADDHN_8B, ADDHN_4H, ADDHN_2S, SUBHN_8B]);
    // 0x0180 + 0x0180 is 0x0300, whose top byte is 3. Keeping the *low* half
    // would give 0, and shifting by the wrong amount would take the answer
    // out of the wrong place — so the low half is deliberately non-zero.
    h.cpu.set_v(1, 0x0180_0180_0180_0180_0180_0180_0180_0180);
    h.cpu.set_v(2, 0x0180_0180_0180_0180_0180_0180_0180_0180);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0303_0303_0303_0303, "top half, and Q clear");

    // The same rule one width up: 0x0001_8000 doubled is 0x0003_0000.
    h.cpu.set_v(1, 0x0001_8000_0001_8000_0001_8000_0001_8000);
    h.cpu.set_v(2, 0x0001_8000_0001_8000_0001_8000_0001_8000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0003_0003_0003_0003);

    // And at the widest the group has: doubleword sources, word results.
    h.cpu.set_v(1, 0x0000_0001_8000_0000_0000_0001_8000_0000);
    h.cpu.set_v(2, 0x0000_0001_8000_0000_0000_0001_8000_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0000_0003_0000_0003);

    // `SUBHN` is the same shape with the other operation: 0x0300 - 0x0180 is
    // 0x0180, whose top byte is 1.
    h.cpu.set_v(1, 0x0300_0300_0300_0300_0300_0300_0300_0300);
    h.cpu.set_v(2, 0x0180_0180_0180_0180_0180_0180_0180_0180);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0101_0101_0101_0101);
}

/// The `R` forms add half a destination-element before taking the top half,
/// and the `U` bit that selects that is **not** a signedness bit.
///
/// Both cases here distinguish the two: an implementation that read `U` the
/// way every one of its neighbours in this encoding group reads it would
/// compute `ADDHN` for `RADDHN` and be wrong by one on exactly these inputs.
#[test]
fn the_rounding_forms_round_and_the_rounding_constant_wraps() {
    let h = simd(&[
        ADDHN_8B, RADDHN_8B, ADDHN_8B, RADDHN_8B, SUBHN_8B, RSUBHN_8B,
    ]);
    // 0x0080 + 0x0100 is 0x0180: exactly half way, so truncation gives 1 and
    // rounding gives 2.
    h.cpu.set_v(1, 0x0080_0080_0080_0080_0080_0080_0080_0080);
    h.cpu.set_v(2, 0x0100_0100_0100_0100_0100_0100_0100_0100);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0101_0101_0101_0101, "truncated");
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0202_0202_0202_0202, "rounded up");

    // The rounding constant is added at the *wide* width and is allowed to
    // wrap there. 0xffff + 0xffff is 0xfffe, whose top byte is 0xff; adding
    // 0x80 wraps it to 0x007e, whose top byte is 0. A core that widened the
    // sum to avoid the wrap would answer 0xff for both.
    h.cpu.set_v(1, u128::MAX);
    h.cpu.set_v(2, u128::MAX);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0xffff_ffff_ffff_ffff, "wrapped, top byte 0xff");
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0,
        "the rounding constant carried out of the top"
    );

    // `RSUBHN` rounds the same way: 0x0180 - 0x0100 is 0x0080, the half.
    h.cpu.set_v(1, 0x0180_0180_0180_0180_0180_0180_0180_0180);
    h.cpu.set_v(2, 0x0100_0100_0100_0100_0100_0100_0100_0100);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0, "truncated");
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0101_0101_0101_0101, "rounded up");
}

/// `Q` selects the half of the **destination** that is written and leaves the
/// other alone — the `XTN2` rule, not the `UMULL2` one.
#[test]
fn the_two_forms_merge_into_the_top_half_and_keep_the_low_one() {
    let h = simd(&[ADDHN_8B, ADDHN2_16B, RADDHN2_16B, SUBHN2_16B, RSUBHN2_16B]);
    h.cpu.set_v(1, 0x0180_0180_0180_0180_0180_0180_0180_0180);
    h.cpu.set_v(2, 0x0180_0180_0180_0180_0180_0180_0180_0180);
    h.cpu.set_v(0, u128::MAX);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0303_0303_0303_0303, "the top half is zeroed");
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0303_0303_0303_0303_0303_0303_0303_0303,
        "the low half survives"
    );
    // The sources are read from the same place either way: `Q` is not an
    // operand selector here, which is what separates this from `UMULL2`.
    h.cpu.set_v(0, 0);
    h.steps(1);
    assert_eq!(h.cpu.v(0) >> 64, 0x0303_0303_0303_0303);
    assert_eq!(h.cpu.v(0) as u64, 0, "the low half is still what it was");
    // And the two subtracting forms, of two equal operands, write zeros over
    // the top half without disturbing the low one.
    h.cpu.set_v(0, u128::MAX);
    h.steps(2);
    assert_eq!(h.cpu.v(0), 0xffff_ffff_ffff_ffff);
}

/// None of the four saturates, so none of them may touch `FPSR.QC` — the same
/// property the halving adds have and for the same reason: the top half of a
/// sum cannot leave the destination's range.
#[test]
fn a_halving_narrow_never_raises_the_cumulative_flag() {
    let h = simd(&[ADDHN_8B, RADDHN_8B, SUBHN_8B, RSUBHN_8B]);
    h.cpu.set_v(1, u128::MAX);
    h.cpu.set_v(2, u128::MAX);
    h.steps(4);
    assert_eq!(h.cpu.sysregs().fpsr & QC, 0, "no halving narrow sets QC");
}

/// `size == 0b11` would make the sources 128-bit elements, which the register
/// file does not have. `llvm-mc` rejects these four words too.
#[test]
fn a_doubleword_destination_has_no_halving_narrow() {
    for word in [ADDHN_8B, RADDHN_8B, SUBHN_8B, RSUBHN_8B] {
        let reserved = word | (3 << 22);
        let h = simd(&[reserved]);
        h.steps(1);
        assert_eq!(
            h.cpu.sysregs().esr_el1 >> 26,
            ec::UNKNOWN,
            "{reserved:08x} should be UNDEFINED"
        );
    }
}

/// The idiom a real `strlen` uses, run as the library runs it: `CMEQ` over
/// sixteen bytes, `ADDHN` to fold the mask to eight, and an `FMOV` out to a
/// general register.
///
/// This is the whole reason the group is here, so the test is the sequence
/// rather than the instruction: a nonzero answer means "one of these sixteen
/// bytes was zero", and *which* byte it was has to survive the fold.
#[test]
fn the_strlen_idiom_folds_a_sixteen_byte_mask_to_eight() {
    // `cmeq v1.16b, v0.16b, #0`, then the fold, then `fmov x2, d2`.
    const CMEQ_ZERO_16B: u32 = 0x4e20_9801;
    const FMOV_X2_D2: u32 = 0x9e66_0042;
    // Twice, because the sequence is run twice below and this harness has no
    // loop: the program is the tape and stepping past its end is not a rerun.
    let h = simd(&[
        CMEQ_ZERO_16B,
        ADDHN_STRLEN,
        FMOV_X2_D2,
        CMEQ_ZERO_16B,
        ADDHN_STRLEN,
        FMOV_X2_D2,
    ]);

    // No zero byte anywhere: the mask is all clear and the fold is zero, which
    // is what lets the loop take the next sixteen bytes.
    h.cpu.set_v(0, u128::MAX);
    h.steps(3);
    assert_eq!(h.cpu.v(1), 0, "nothing matched");
    assert_eq!(h.cpu.v(2), 0);
    assert_eq!(h.cpu.x(2), 0, "the loop continues");

    // One zero byte, at index 5. `CMEQ` sets that byte to 0xff, and byte 5 is
    // the *high* byte of halfword 2, so that halfword reads 0xff00; doubling
    // it wraps to 0xfe00, whose top byte is 0xfe. The odd byte of a pair
    // therefore folds to 0xfe and the even one to 0x01 — which is why the
    // library's `rbit`/`clz` afterwards counts in *half*-byte steps, and why
    // this assertion is on the exact value rather than on "nonzero".
    h.cpu.set_v(0, !(0xffu128 << (5 * 8)));
    h.steps(3);
    assert_eq!(h.cpu.v(1), 0xffu128 << (5 * 8), "byte 5 matched");
    let fold = h.cpu.x(2);
    assert_ne!(fold, 0, "the loop stops");
    assert_eq!(fold, 0xfe << (2 * 8), "and byte 2 of the fold says where");
    assert_eq!(h.cpu.v(2), u128::from(fold), "the top half was zeroed");
}

// ---------------------------------------------------------------------------
// PSCI `CPU_ON`: one core starting another
// ---------------------------------------------------------------------------

/// `smc #0`.
const SMC0: u32 = 0xd400_0003;

/// Two processors in one cluster, sharing one address space, the way a board
/// builds them: identical but for `mpidr`, and only the first one `start`ed.
fn cluster_pair(program: &[u32]) -> (Cpu, Cpu, Arc<RamStore>) {
    cluster_pair_on("interp", program)
}

/// The same, on a named engine.
///
/// `CPU_ON` is applied at an instruction boundary in **two** places — the
/// interpreter's `step` and the run loop's `advance` — and the translated
/// engine reaches only the second. A mutation that removed it from `advance`
/// survived every interpreter test there is, which is what this exists for.
fn cluster_pair_on(engine: &str, program: &[u32]) -> (Cpu, Cpu, Arc<RamStore>) {
    let hosts = Arc::new(rsemu_core::hosts::HostObjects::new());
    let make = |mpidr: u64, start: bool| {
        let props = Props::new()
            .with("psci", "smc")
            .with("cpus", 2u64)
            .with("mpidr", mpidr)
            .with("start", start)
            .with("engine", engine)
            .with_hosts(Arc::clone(&hosts));
        Cpu::from_props(&props).expect("a core this board can build")
    };
    let ram = Arc::new(RamStore::new(RAM));
    let space = AddressSpace::new("mem", 64);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .expect("the map fits");
    let space = Arc::new(space);
    let boot = make(0x8000_0000, true);
    let second = make(0x8000_0001, false);
    boot.attach_space(Arc::clone(&space));
    second.attach_space(space);
    for (i, word) in program.iter().enumerate() {
        for (b, byte) in word.to_le_bytes().iter().enumerate() {
            ram.write_u8(4 * i as u64 + b as u64, *byte)
                .expect("in range");
        }
    }
    (boot, second, ram)
}

/// The whole of what `CPU_ON` buys, end to end: a processor that was not
/// running is running, at the address the caller named, with the caller's
/// context id in `X0`.
///
/// A spin table can do this much. What it cannot do is the state the started
/// processor arrives in — the architectural reset state, `MMU` off, whatever
/// the secondary was doing before discarded — and it cannot do `CPU_OFF` at
/// all.
#[test]
fn cpu_on_starts_a_sibling_at_the_address_the_caller_named() {
    // `SMC` everywhere the boot processor steps, and a `NOP` at 0x100 for the
    // secondary to land on.
    let mut program = [SMC0; 0x41];
    program[0x40] = NOP;
    let (boot, second, _ram) = cluster_pair(&program);

    // A processor that has not been started retires nothing and charges
    // nothing — it is not stalled, there is simply nothing running on it.
    assert_eq!(second.step(), 0);
    assert_eq!(second.pc(), 0, "still at its reset vector");

    // `CPU_ON(0xc4000003, target = 1, entry = 0x100, context = 0xfeedface)`.
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 0x100);
    boot.set_x(3, 0xfeed_face);
    boot.step();
    assert_eq!(boot.x(0), 0, "PSCI_SUCCESS");
    assert_eq!(boot.pc(), 4, "and the caller carries on");

    // The target applies it at its *own* next instruction boundary, which is
    // the whole point of the four atomics: nothing reached into it.
    second.step();
    assert_eq!(second.pc(), 0x104, "it ran the NOP at the entry point");
    assert_eq!(second.x(0), 0xfeed_face, "with the context id in X0");
    assert_eq!(second.el(), El::El1, "and in the architectural reset state");

    // A second `CPU_ON` for a processor that is running.
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.step();
    assert_eq!(boot.x(0) as i64, -4, "PSCI_ALREADY_ON");
}

/// `AFFINITY_INFO` used to be a constant `ON`. A kernel reads it in a loop
/// after `CPU_ON` and after `CPU_OFF`, so a constant makes an offline
/// processor look hung — and this is the sequence that shows both halves.
#[test]
fn affinity_info_follows_the_processor_it_is_asked_about() {
    let (boot, second, _ram) = cluster_pair(&[SMC0, SMC0, SMC0, SMC0]);
    let ask = |x1: u64| {
        boot.set_x(0, 0xc400_0004);
        boot.set_x(1, x1);
        boot.step();
        boot.x(0)
    };
    assert_eq!(ask(0), 0, "the boot processor is ON");
    assert_eq!(ask(1), 1, "and the secondary is OFF");
    let _ = &second;
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 0x100);
    boot.set_x(3, 0);
    boot.step();
    assert_eq!(ask(1), 0, "and ON once it has been started");
}

/// A `CPU_OFF` from the secondary stops it, and the boot processor sees it go
/// — the half a spin table has no mechanism for at all.
#[test]
fn cpu_off_stops_a_secondary_and_the_boot_processor_may_not_stop_itself() {
    let (boot, second, _ram) = cluster_pair(&[SMC0, SMC0, SMC0, SMC0]);
    // Start the secondary at the `SMC` in the second word, with `CPU_OFF`'s
    // own function id as the context — so the very first thing it does is
    // switch itself off, which is also the tersest possible check that the
    // context id really does arrive in `X0`.
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 4);
    boot.set_x(3, 0x8400_0002);
    boot.step();
    second.step();
    assert_eq!(second.pc(), 8, "it started at 4 and retired the SMC there");
    // ...and then nothing, ever again, until someone calls `CPU_ON`.
    assert_eq!(second.step(), 0);
    assert_eq!(second.pc(), 8);

    // The boot processor is the last one running, so it is refused.
    boot.set_x(0, 0x8400_0002);
    boot.step();
    assert_eq!(boot.x(0) as i64, -3, "PSCI_DENIED");

    // And `CPU_ON` brings the secondary back, which is what a kernel's
    // hotplug path does next.
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 8);
    boot.set_x(3, 7);
    boot.step();
    second.step();
    // Running again, from the address the second `CPU_ON` named. `X0` is not
    // checked here because the instruction it landed on is itself an `SMC`,
    // which overwrote the context id with its own result — the context's
    // arrival is asserted above, where the instruction it lands on is a
    // `NOP`.
    assert_eq!(second.pc(), 12);
}

/// A processor that is switched off consumes its scheduler budget and retires
/// nothing.
///
/// Returning zero instead would look like a core that cannot make progress,
/// and the machine's run loop would stop advancing the domain's clock — so a
/// board with one parked secondary would run at whatever rate the *scheduler*
/// felt like rather than at the rate the board declared.
#[test]
fn an_unpowered_core_consumes_its_budget_and_executes_nothing() {
    let (_boot, second, _ram) = cluster_pair(&[NOP, NOP, NOP, NOP]);
    assert_eq!(second.run_budget(1000), 1000, "the whole quantum");
    assert_eq!(second.pc(), 0, "and not one instruction");
    // The counter runs anyway: it is in the always-on domain, and a processor
    // whose `CNTPCT_EL0` stood still while it was off would hand a kernel a
    // timestamp behind every one of its siblings' the moment it started.
    assert_eq!(second.cycles(), 1000, "but the counter advanced");
    assert_eq!(second.run(1000), 1000);
    assert_eq!(second.pc(), 0);
    assert_eq!(second.cycles(), 2000);
}

/// The power state is architectural, so it round-trips through a snapshot: a
/// machine saved before the kernel called `CPU_ON` restores with one
/// processor running, not two.
#[test]
fn the_power_state_survives_a_snapshot() -> Result<()> {
    let (boot, second, _ram) = cluster_pair(&[SMC0, NOP, NOP, NOP]);
    // A `CPU_ON` that has been *asked for* and not yet applied is the state
    // most easily lost: it lives in two atomics and a flag and in nothing the
    // register file can see.
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 4);
    boot.set_x(3, 0x1234);
    boot.step();

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name)?;
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
        second.save(&mut chunk)?;
    }
    let bytes = w.to_vec()?;

    let restored = {
        let hosts = Arc::new(rsemu_core::hosts::HostObjects::new());
        let props = Props::new()
            .with("psci", "smc")
            .with("cpus", 2u64)
            .with("mpidr", 0x8000_0001u64)
            .with("start", false)
            .with_hosts(hosts);
        Cpu::from_props(&props)?
    };
    let reader = StateReader::new(&bytes)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    restored.load(&mut cr)?;
    cr.end()?;
    // The request survived: the restored core applies it at its next step,
    // exactly as the original would have.
    restored.attach_space(second.space().expect("a space"));
    restored.step();
    assert_eq!(restored.pc(), 8);
    assert_eq!(restored.x(0), 0x1234);
    Ok(())
}

/// Two processors with one `MPIDR_EL1` is a board that cannot mean anything.
#[test]
fn a_cluster_refuses_two_processors_with_one_affinity() {
    let hosts = Arc::new(rsemu_core::hosts::HostObjects::new());
    let props = || {
        Props::new()
            .with("mpidr", 0x8000_0001u64)
            .with_hosts(Arc::clone(&hosts))
    };
    // Kept alive: the roster holds a `Weak`, so a core that has been dropped
    // is not a core that occupies an affinity.
    let _first = Cpu::from_props(&props()).expect("the first one joins");
    let err = Cpu::from_props(&props()).expect_err("the affinity is taken");
    assert!(alloc::format!("{err}").contains("already has"), "{err}");
    // A different cluster is a different board, and the affinity is free
    // there — which is what makes `cluster` a property rather than a global.
    let other = Props::new()
        .with("mpidr", 0x8000_0001u64)
        .with("cluster", "other")
        .with_hosts(hosts);
    assert!(Cpu::from_props(&other).is_ok());
}

/// A restarted processor comes back in the **architectural reset state** — and
/// its counter does not come back with it.
///
/// Two rules that pull in opposite directions and are both DDI 0487's. A warm
/// boot is a reset as far as the register file, `PSTATE` and the translation
/// registers are concerned, because the kernel's secondary entry point does
/// its own setup and is entitled to assume nothing. But the system counter is
/// in the **always-on power domain** (D11.1.2): it does not stop when a
/// processor is switched off and it does not restart when one is switched on,
/// so `CNTPCT_EL0` must not go backwards across a `CPU_OFF`/`CPU_ON` pair.
///
/// A mutation that dropped the reset survived the first version of these
/// tests, because a secondary that has never run is already in the reset
/// state — so this one dirties it first.
#[test]
fn a_restarted_processor_is_reset_but_its_counter_is_not() {
    // `movz x1, #0x1234`, `msr tpidr_el0, x1`, then `SMC`s to switch off with.
    let dirty = movz(1, 1, 0x1234, 0);
    let stash = msr(key(SysReg::TpidrEl0), 1);
    // The boot processor steps through the four `SMC`s at the bottom; the
    // secondary's half starts at byte 16 and is what it is started into.
    let (boot, second, _ram) = cluster_pair(&[SMC0, SMC0, SMC0, SMC0, dirty, stash, SMC0, SMC0]);

    // Start it at byte 16 and let it dirty a general and a system register.
    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 16);
    boot.set_x(3, 0);
    boot.step();
    second.step();
    second.step();
    assert_eq!(second.x(1), 0x1234);
    assert_eq!(second.sysregs().tpidr_el0, 0x1234);
    let counter = second.counter();

    // Off, then on again somewhere else.
    second.set_x(0, 0x8400_0002);
    second.step();
    assert_eq!(second.step(), 0, "off");
    // While it is off the machine keeps running, and so does the counter.
    second.run_budget(10_000);
    assert!(
        second.counter() >= counter,
        "a switched-off processor's counter went backwards"
    );
    let counter = second.counter();

    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, 28);
    boot.set_x(3, 0);
    boot.step();
    second.step();
    assert_eq!(second.x(1), 0, "the register file is back to reset");
    assert_eq!(
        second.sysregs().tpidr_el0,
        0,
        "and so are the system registers"
    );
    assert!(
        second.counter() >= counter,
        "but not the counter, which is in the always-on domain"
    );
}

/// `CPU_ON` on the **translated** engine, which takes the other of the two
/// routes into the core.
///
/// `Cpu::step` applies a pending start and so does `Cpu::advance`, and only
/// the second is reachable when blocks are being translated: a run loop on
/// that engine never calls `step` at all. Removing the call from `advance`
/// passes every other test in this file.
#[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
#[test]
fn cpu_on_reaches_a_sibling_running_the_translated_engine() {
    // `movz x9, #0x2a` at the entry point, then a branch to itself: enough for
    // the engine to lift a block, and something the register file can show.
    let entry = 0x100u64;
    let mut program = [SMC0; 0x42];
    program[0x40] = movz(1, 9, 0x2a, 0);
    program[0x41] = b(0);
    let (boot, second, _ram) = cluster_pair_on("jit", &program);
    assert_eq!(second.engine(), super::Engine::Jit);

    assert_eq!(
        second.run_budget(1000),
        1000,
        "off, and consuming its budget"
    );
    assert_eq!(second.pc(), 0);

    boot.set_x(0, 0xc400_0003);
    boot.set_x(1, 1);
    boot.set_x(2, entry);
    boot.set_x(3, 0x5a);
    // One instruction on the boot processor: a budget would run several
    // `SMC`s and the last one's result is what `X0` would hold.
    boot.step();
    assert_eq!(boot.x(0), 0, "PSCI_SUCCESS");

    // The run loop, not `step`: this is the path the mutation removed.
    second.run_budget(4000);
    assert_eq!(second.x(9), 0x2a, "it ran the code CPU_ON pointed it at");
    assert_eq!(second.x(0), 0x5a, "with the context id in X0");
}

// ---------------------------------------------------------------------------
// The scalar integer conversions, and `SHLL`
// ---------------------------------------------------------------------------
//
// Two more groups chosen the way the halving narrows were: by what real
// software executes. A Lua interpreter's number conversion stops on
// `SCVTF D0, D0` — an integer already in a *vector* register, converted
// without a trip through a general one, which is a different encoding from the
// `SCVTF Dd, Xn` this core has always had — and `sha256sum` out of suckless
// `sbase` stops on `SHLL v18.4s, v4.4h, #16`.
//
// Every word below is `llvm-mc -triple=aarch64`'s encoding of the assembly in
// its doc comment.

/// `scvtf d0, d1`.
const SCVTF_D: u32 = 0x5e61_d820;
/// `scvtf s0, s1`.
const SCVTF_S: u32 = 0x5e21_d820;
/// `ucvtf d0, d1`.
const UCVTF_D: u32 = 0x7e61_d820;
/// `ucvtf s0, s1`.
const UCVTF_S: u32 = 0x7e21_d820;
/// `fcvtzs d0, d1`.
const FCVTZS_D: u32 = 0x5ee1_b820;
/// `fcvtzs s0, s1`.
const FCVTZS_S: u32 = 0x5ea1_b820;
/// `fcvtzu s0, s1`.
const FCVTZU_S: u32 = 0x7ea1_b820;
/// `fcvtns s0, s1`.
const FCVTNS_S: u32 = 0x5e21_a820;
/// `fcvtnu d0, d1`.
const FCVTNU_D: u32 = 0x7e61_a820;
/// `fcvtms s0, s1`.
const FCVTMS_S: u32 = 0x5e21_b820;
/// `fcvtmu d0, d1`.
const FCVTMU_D: u32 = 0x7e61_b820;
/// `fcvtps s0, s1`.
const FCVTPS_S: u32 = 0x5ea1_a820;
/// `fcvtpu d0, d1`.
const FCVTPU_D: u32 = 0x7ee1_a820;
/// `fcvtas s0, s1`.
const FCVTAS_S: u32 = 0x5e21_c820;
/// `fcvtau d0, d1`.
const FCVTAU_D: u32 = 0x7e61_c820;
/// `scvtf d0, d0` — the word a Lua interpreter stopped on.
const SCVTF_LUA: u32 = 0x5e61_d800;

/// `shll v0.8h, v1.8b, #8`.
const SHLL_8H: u32 = 0x2e21_3820;
/// `shll2 v0.8h, v1.16b, #8`.
const SHLL2_8H: u32 = 0x6e21_3820;
/// `shll v0.4s, v1.4h, #16`.
const SHLL_4S: u32 = 0x2e61_3820;
/// `shll2 v0.4s, v1.8h, #16`.
const SHLL2_4S: u32 = 0x6e61_3820;
/// `shll v0.2d, v1.2s, #32`.
const SHLL_2D: u32 = 0x2ea1_3820;
/// `shll2 v0.2d, v1.4s, #32`.
const SHLL2_2D: u32 = 0x6ea1_3820;
/// `shll v18.4s, v4.4h, #16` — the word `sha256sum` stopped on.
const SHLL_SHA256: u32 = 0x2e61_3892;

/// Every word decodes, and to an Advanced SIMD row.
#[test]
fn the_scalar_conversion_and_shll_encodings_decode() {
    let words = [
        SCVTF_D,
        SCVTF_S,
        UCVTF_D,
        UCVTF_S,
        FCVTZS_D,
        FCVTZS_S,
        FCVTZU_S,
        FCVTNS_S,
        FCVTNU_D,
        FCVTMS_S,
        FCVTMU_D,
        FCVTPS_S,
        FCVTPU_D,
        FCVTAS_S,
        FCVTAU_D,
        SCVTF_LUA,
        SHLL_8H,
        SHLL2_8H,
        SHLL_4S,
        SHLL2_4S,
        SHLL_2D,
        SHLL2_2D,
        SHLL_SHA256,
    ];
    for word in words {
        let insn = super::isa::decode(word, Features::ALL)
            .unwrap_or_else(|| panic!("{word:08x} did not decode"));
        assert_eq!(insn.feat, super::isa::Feat::AdvSimd, "{word:08x}");
    }
}

/// ...and disassembles back to exactly the text `llvm-mc` printed.
///
/// `SHLL`'s amount is the interesting column: it is not in the encoding at
/// all — the architecture allocates only "the source element's own width" —
/// so the disassembler prints what `size` implies, and a core that read an
/// immediate field would print whatever happened to be in `Rm`.
#[test]
fn the_disassembler_spells_the_scalar_conversions_and_shll() {
    let cases: &[(u32, &str)] = &[
        (SCVTF_D, "scvtf\td0, d1"),
        (SCVTF_S, "scvtf\ts0, s1"),
        (UCVTF_D, "ucvtf\td0, d1"),
        (UCVTF_S, "ucvtf\ts0, s1"),
        (FCVTZS_D, "fcvtzs\td0, d1"),
        (FCVTZS_S, "fcvtzs\ts0, s1"),
        (FCVTZU_S, "fcvtzu\ts0, s1"),
        (FCVTNS_S, "fcvtns\ts0, s1"),
        (FCVTNU_D, "fcvtnu\td0, d1"),
        (FCVTMS_S, "fcvtms\ts0, s1"),
        (FCVTMU_D, "fcvtmu\td0, d1"),
        (FCVTPS_S, "fcvtps\ts0, s1"),
        (FCVTPU_D, "fcvtpu\td0, d1"),
        (FCVTAS_S, "fcvtas\ts0, s1"),
        (FCVTAU_D, "fcvtau\td0, d1"),
        (SCVTF_LUA, "scvtf\td0, d0"),
        (SHLL_8H, "shll\tv0.8h, v1.8b, #8"),
        (SHLL2_8H, "shll2\tv0.8h, v1.16b, #8"),
        (SHLL_4S, "shll\tv0.4s, v1.4h, #16"),
        (SHLL2_4S, "shll2\tv0.4s, v1.8h, #16"),
        (SHLL_2D, "shll\tv0.2d, v1.2s, #32"),
        (SHLL2_2D, "shll2\tv0.2d, v1.4s, #32"),
        (SHLL_SHA256, "shll\tv18.4s, v4.4h, #16"),
    ];
    for (word, want) in cases {
        let text = super::disasm::disassemble(*word, 0, Features::ALL).text;
        assert_eq!(&text, want, "{word:08x}");
    }
}

/// The conversion itself, at both widths and both signednesses.
///
/// The `S` cases are where a core that read the wrong width goes wrong
/// quietly: `SCVTF S0, S1` converts the **32-bit** integer in `S1`, so
/// `0xffffffff` is -1 and not 4294967295 — and `UCVTF` on the same bits is
/// 4294967295, which is the pair that pins both the width and the sign.
#[test]
fn a_scalar_conversion_reads_the_width_its_encoding_names() {
    let h = simd(&[SCVTF_D, SCVTF_S, UCVTF_S, UCVTF_D]);
    h.cpu.set_v(1, 5);
    h.steps(1);
    assert_eq!(h.cpu.v(0), u128::from(d(5.0)), "the doubleword integer 5");

    h.cpu.set_v(1, 0xffff_ffff);
    h.steps(1);
    assert_eq!(h.cpu.v(0), u128::from((-1.0f32).to_bits()), "-1 as a word");
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        u128::from(4_294_967_295.0f32.to_bits()),
        "and 4294967295 unsigned"
    );

    // The doubleword unsigned form, on a value whose top bit is set.
    h.cpu.set_v(1, 1u128 << 63);
    h.steps(1);
    assert_eq!(h.cpu.v(0), u128::from(d(9_223_372_036_854_775_808.0)));
}

/// Every rounding mode the group spells, on the one input that tells them
/// apart, plus the tie that separates `FCVTNS` from `FCVTAS`.
#[test]
fn the_rounding_modes_of_the_scalar_conversions_differ_where_they_should() {
    let h = simd(&[FCVTZS_S, FCVTNS_S, FCVTMS_S, FCVTPS_S, FCVTAS_S]);
    // 2.5: toward zero 2, ties-to-even 2, toward -inf 2, toward +inf 3,
    // ties-away 3. A single mode used for all five would agree on four of
    // them and be wrong on one, whichever it was.
    let want = [2u128, 2, 2, 3, 3];
    for (n, expect) in want.iter().enumerate() {
        h.cpu.set_v(1, u128::from(2.5f32.to_bits()));
        h.steps(1);
        assert_eq!(h.cpu.v(0), *expect, "instruction {n}");
    }
    // And -2.5, where toward -inf and toward zero part company.
    let h = simd(&[FCVTZS_S, FCVTNS_S, FCVTMS_S, FCVTPS_S, FCVTAS_S]);
    let want: [i32; 5] = [-2, -2, -3, -2, -3];
    for (n, expect) in want.iter().enumerate() {
        h.cpu.set_v(1, u128::from((-2.5f32).to_bits()));
        h.steps(1);
        assert_eq!(h.cpu.v(0), u128::from(*expect as u32), "instruction {n}");
    }
    // 3.5 is the input that separates **toward zero** from ties-to-even,
    // which 2.5 cannot: an even tie rounds down either way there, so a
    // `FCVTZS` implemented with the wrong mode agrees on every case above.
    let h = simd(&[FCVTZS_S, FCVTNS_S, FCVTMS_S, FCVTPS_S, FCVTAS_S]);
    let want = [3u128, 4, 3, 4, 4];
    for (n, expect) in want.iter().enumerate() {
        h.cpu.set_v(1, u128::from(3.5f32.to_bits()));
        h.steps(1);
        assert_eq!(h.cpu.v(0), *expect, "instruction {n}");
    }
    // The unsigned halves are separate rows with separate modes, and 3.5
    // separates them too: a `FCVTZU` that rounded to nearest would agree with
    // `FCVTNU` everywhere the signed cases above look.
    let h = simd(&[FCVTZU_S, FCVTNU_D]);
    h.cpu.set_v(1, u128::from(3.5f32.to_bits()));
    h.steps(1);
    assert_eq!(h.cpu.v(0), 3, "FCVTZU truncates");
    h.cpu.set_v(1, u128::from(d(3.5)));
    h.steps(1);
    assert_eq!(h.cpu.v(0), 4, "and FCVTNU rounds to even");
}

/// A scalar destination is written at its own width and **zeroes the rest of
/// the register**, which is the rule for every scalar SIMD result and the one
/// a `write` that merged would break silently.
#[test]
fn a_scalar_conversion_zeroes_the_rest_of_its_destination() {
    let h = simd(&[SCVTF_S, FCVTZU_S]);
    h.cpu.set_v(0, u128::MAX);
    h.cpu.set_v(1, 1);
    h.steps(1);
    assert_eq!(h.cpu.v(0), u128::from(1.0f32.to_bits()));
    // ...and the unsigned convert-to-integer of a negative number clamps at
    // zero and raises `Invalid`, which is `fp::to_int`'s rule rather than
    // this group's — asserted here because this is the first encoding that
    // reaches it with a scalar operand.
    h.cpu.set_v(1, u128::from((-1.0f32).to_bits()));
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0);
    assert_ne!(h.cpu.sysregs().fpsr & 1, 0, "FPSR.IOC");
}

/// `SHLL` puts each source element into the **top** half of a destination
/// element twice as wide, which is what shifting left by the source's own
/// width means.
#[test]
fn shll_moves_each_lane_into_the_top_half_of_a_wider_one() {
    let h = simd(&[SHLL_8H, SHLL_4S, SHLL_2D]);
    h.cpu.set_v(1, 0x0102_0304_0506_0708);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0100_0200_0300_0400_0500_0600_0700_0800);

    h.cpu.set_v(1, 0x0001_0002_0003_0004);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x0001_0000_0002_0000_0003_0000_0004_0000);

    h.cpu.set_v(1, 0x0000_0001_ffff_ffff);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0000_0001_0000_0000_ffff_ffff_0000_0000,
        "unsigned: the top word is not sign-extended"
    );
}

/// `Q` selects the half of the **source** — the `UMULL2` rule, not the
/// `XTN2` one — and the destination is written whole either way.
#[test]
fn shll2_reads_the_top_half_of_its_source() {
    let h = simd(&[SHLL_8H, SHLL2_8H, SHLL2_4S, SHLL2_2D]);
    let source = 0x1112_1314_1516_1718_0102_0304_0506_0708u128;
    h.cpu.set_v(1, source);
    h.cpu.set_v(0, u128::MAX);
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x0100_0200_0300_0400_0500_0600_0700_0800,
        "the low eight bytes"
    );
    h.steps(1);
    assert_eq!(
        h.cpu.v(0),
        0x1100_1200_1300_1400_1500_1600_1700_1800,
        "and the top eight"
    );
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x1112_0000_1314_0000_1516_0000_1718_0000);
    h.steps(1);
    assert_eq!(h.cpu.v(0), 0x1112_1314_0000_0000_1516_1718_0000_0000);
}

/// `size == 0b11` would make the destination a 128-bit element, which does
/// not exist. `llvm-mc` rejects these words too.
#[test]
fn a_quadword_destination_has_no_shll() {
    for word in [SHLL_8H, SHLL2_8H] {
        let reserved = word | (3 << 22);
        let h = simd(&[reserved]);
        h.steps(1);
        assert_eq!(
            h.cpu.sysregs().esr_el1 >> 26,
            ec::UNKNOWN,
            "{reserved:08x} should be UNDEFINED"
        );
    }
}

// ---------------------------------------------------------------------------
// The read cache (`mmu::Tlb::read_phys`)
// ---------------------------------------------------------------------------

/// The same program on two cores whose RAM is the same store mapped two ways:
/// plainly, which is a page the read cache serves, and through an alias, which
/// it must refuse — an alias can slide without the topology generation moving
/// — so every read takes `AddressSpace::read`. A guest cannot tell them apart,
/// and neither may anything this core counts.
fn cached_and_uncached(program: &[u32], data: &[(u64, u64)]) -> (Cpu, Cpu) {
    let build = |direct: bool| {
        let ram = Arc::new(RamStore::new(RAM));
        for (n, word) in program.iter().enumerate() {
            for (k, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(4 * n as u64 + k as u64, *byte).unwrap();
            }
        }
        for (at, value) in data {
            for (k, byte) in value.to_le_bytes().iter().enumerate() {
                ram.write_u8(*at + k as u64, *byte).unwrap();
            }
        }
        let space = AddressSpace::new("mem", 64);
        let region: rsemu_core::space::RegionRef = Region::ram("ram", ram).into();
        if direct {
            space.topology().map(region, 0).unwrap();
        } else {
            let window = Region::alias("window", region, 0, RAM).unwrap();
            space.topology().map(window, 0).unwrap();
        }
        let cpu = Cpu::new(Config::cortex_a53());
        cpu.attach_space(Arc::new(space));
        cpu
    };
    (build(true), build(false))
}

/// Everything a read can leave behind.
fn observed(cpu: &Cpu) -> ([u64; 31], u64, u64, u64) {
    let mut x = [0u64; 31];
    for (n, slot) in x.iter_mut().enumerate() {
        *slot = cpu.x(n as u32);
    }
    (x, cpu.pc(), cpu.cycles(), cpu.bus_faults())
}

#[test]
fn a_read_served_from_the_cache_is_the_read_the_space_makes() {
    // A loop that loads eight bytes of instructions out of its data, stores
    // them over the two instructions ahead of it, executes those, and loads a
    // doubleword back -- so the page being fetched from is also being written
    // and the fetch has to see the store.
    let patch = u64::from(add_imm(1, 10, 10, 5)) | (u64::from(add_imm(1, 10, 10, 7)) << 32);
    let program = [
        movz(1, 5, 0x200, 0),  // 00: x5 = 0x200
        ldr_x(7, 5, 0),        // 04: x7 = the patch
        str_x(7, 6, 0),        // 08: over the instructions at 10 and 14
        add_imm(1, 10, 10, 1), // 0c
        add_imm(1, 10, 10, 1), // 10: becomes `add x10, x10, #5`
        add_imm(1, 10, 10, 1), // 14: becomes `add x10, x10, #7`
        ldr_x(11, 5, 8),       // 18
        add_imm(1, 12, 12, 3), // 1c
        b(-0x1c),              // 20: back to 04
    ];
    let (fast, slow) = cached_and_uncached(&program, &[(0x200, patch), (0x208, 0x1122_3344)]);
    for cpu in [&fast, &slow] {
        // The store goes through x6, which names the instruction at 10.
        cpu.set_x(6, 0x10);
    }
    for step in 0..64 {
        assert_eq!(fast.step(), slow.step(), "accesses charged by step {step}");
        assert_eq!(observed(&fast), observed(&slow), "after step {step}");
    }
    // Eight passes reached the patched pair, and each fetched it as patched.
    assert_eq!(fast.x(10), 8 * (1 + 5 + 7));
    assert_eq!(fast.x(11), 0x1122_3344);
    assert_eq!(fast.x(12), 8 * 3);
}

#[test]
fn a_core_moved_to_another_space_reads_that_space() {
    // Two spaces built the same way stand at the same topology generation, so
    // the generation alone cannot tell a cache it has been moved.
    let build = |imm: u32| {
        let ram = Arc::new(RamStore::new(RAM));
        for (k, byte) in movz(1, 3, imm, 0).to_le_bytes().iter().enumerate() {
            ram.write_u8(k as u64, *byte).unwrap();
        }
        let space = AddressSpace::new("mem", 64);
        space.topology().map(Region::ram("ram", ram), 0).unwrap();
        Arc::new(space)
    };
    let (first, second) = (build(0x11), build(0x22));
    assert_eq!(first.generation(), second.generation());
    let cpu = Cpu::new(Config::cortex_a53());
    cpu.attach_space(first);
    cpu.step();
    assert_eq!(cpu.x(3), 0x11);
    cpu.attach_space(second);
    cpu.set_pc(0);
    cpu.step();
    assert_eq!(cpu.x(3), 0x22);
}

#[test]
fn a_fetch_and_a_load_of_one_page_are_each_the_read_the_space_makes() {
    // Fetches and loads are remembered separately, and this is the program
    // that would tell if either were served the other's answer: literal loads
    // from the page the loop is fetched from, and a load from a data page
    // sixty-four pages on, which is the same slot of a page-indexed cache.
    let program = [
        0x5800_00c5,           // 00: ldr x5, 0x18
        ldr_x(6, 1, 0),        // 04
        add_imm(1, 10, 10, 1), // 08
        0x1800_0067,           // 0c: ldr w7, 0x18
        b(-0x10),              // 10
        NOP,                   // 14
        0x1234_5678,           // 18: .quad 0x9abcdef012345678
        0x9abc_def0,
    ];
    let (fast, slow) = cached_and_uncached(&program, &[(0x4_0000, 0xfeed)]);
    for cpu in [&fast, &slow] {
        cpu.set_x(1, 0x4_0000);
    }
    for step in 0..60 {
        assert_eq!(fast.step(), slow.step(), "accesses charged by step {step}");
        assert_eq!(observed(&fast), observed(&slow), "after step {step}");
    }
    assert_eq!(fast.x(5), 0x9abc_def0_1234_5678);
    assert_eq!(fast.x(6), 0xfeed);
    assert_eq!(fast.x(7), 0x1234_5678);
    assert_eq!(fast.x(10), 12);
}

#[test]
fn memory_mapped_without_execute_answers_a_load_and_refuses_a_fetch() {
    use rsemu_core::space::Perms;

    // One page, read first as data and then branched to. The load is what
    // the page's mapping permits and the fetch is not, so the answer
    // remembered for the load must not be the one the fetch gets — and the
    // refusal must not stop the next load either.
    const AT: u64 = 0x10_0000;
    let h = Harness::a53(&[
        ldr_x(1, 0, 0),      // 00
        0xd61f_0000,         // 04: br x0
        add_imm(1, 9, 9, 1), // 08
    ]);
    let page = Arc::new(RamStore::new(0x1000));
    page.write_at(0, &movz(1, 3, 9, 0).to_le_bytes())
        .expect("in range");
    h.cpu
        .space()
        .expect("the harness mapped RAM")
        .topology()
        .map_with_perms(Region::ram("data", page), AT, Perms::RW)
        .unwrap();
    h.cpu.set_x(0, AT);
    for pass in 0..2 {
        h.cpu.set_pc(0);
        h.cpu.set_x(1, 0);
        let faults = h.cpu.bus_faults();
        h.steps(3);
        assert_eq!(
            h.cpu.x(1),
            u64::from(movz(1, 3, 9, 0)),
            "pass {pass}: the load read the page"
        );
        assert_eq!(h.cpu.x(3), 0, "pass {pass}: nothing on it ran");
        assert_eq!(h.cpu.bus_faults(), faults + 1, "pass {pass}");
        let sys = h.cpu.sysregs();
        assert_eq!(sys.esr_el1 >> 26, ec::IABT_SAME, "pass {pass}");
        assert_eq!(sys.esr_el1 & 0x3f, 0b01_0000, "pass {pass}: external");
        assert_eq!(sys.elr_el1, AT, "pass {pass}");
    }
}

// ---------------------------------------------------------------------------
// The store cache (`mmu::Tlb::write_phys`)
// ---------------------------------------------------------------------------
//
// A store to plain RAM reaches its store through the core's own `AccessCache`
// rather than through `AddressSpace::write`. Everything that call does still
// has to happen — the bytes, the dirty page, the space's exclusive monitor —
// and so does everything this core does around it: the local reservation, the
// write permission a walk checks, the page noted for the block cache. Every
// test in this file that stores into `Harness`'s RAM now goes that way; these
// are the ones that compare it with the space directly, and the events that
// make a remembered store path wrong.

/// One of the two machines [`store_pair`] builds.
struct Stored {
    cpu: Cpu,
    ram: Arc<RamStore>,
    space: Arc<AddressSpace>,
}

/// [`cached_and_uncached`] for a test that needs the RAM and the space as
/// well: the same program on a core whose RAM is mapped plainly, which the
/// store cache serves, and on one whose RAM is behind an alias, which it must
/// refuse — so every store there is `AddressSpace::write`, the definition.
fn store_pair(cfg: Config, program: &[u32], data: &[(u64, u64)]) -> [Stored; 2] {
    [true, false].map(|direct| {
        let ram = Arc::new(RamStore::new(RAM));
        for (n, word) in program.iter().enumerate() {
            for (k, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(4 * n as u64 + k as u64, *byte).unwrap();
            }
        }
        for (at, value) in data {
            for (k, byte) in value.to_le_bytes().iter().enumerate() {
                ram.write_u8(*at + k as u64, *byte).unwrap();
            }
        }
        ram.clear_dirty();
        let space = AddressSpace::new("mem", 64);
        let region: rsemu_core::space::RegionRef = Region::ram("ram", Arc::clone(&ram)).into();
        if direct {
            space.topology().map(region, 0).unwrap();
        } else {
            let window = Region::alias("window", region, 0, RAM).unwrap();
            space.topology().map(window, 0).unwrap();
        }
        let space = Arc::new(space);
        let cpu = Cpu::new(cfg);
        cpu.attach_space(Arc::clone(&space));
        Stored { cpu, ram, space }
    })
}

/// Every byte of a store, and the pages it has marked dirty.
fn contents(ram: &RamStore) -> (Vec<u8>, Vec<u64>) {
    let mut bytes = alloc::vec![0u8; RAM as usize];
    ram.read_at(0, &mut bytes).expect("in range");
    let mut dirty = Vec::new();
    ram.for_each_dirty_page(|page| dirty.push(page));
    (bytes, dirty)
}

#[test]
fn a_store_made_through_the_cache_is_the_store_the_space_makes() {
    // Every kind of store the interpreter makes, round a loop: a doubleword,
    // a byte, a pair with writeback, a doubleword split into bytes across a
    // page boundary, an exclusive that succeeds, one that fails because a
    // plain store hit its granule in between, a compare-and-swap and an
    // atomic add.
    let program = [
        movz(1, 5, 0x2000, 0),     // 00
        add_imm(1, 7, 7, 0x123),   // 04: the value stored, different each pass
        str_x(7, 5, 0),            // 08
        strb(7, 5, 0x11),          // 0c
        stp_x_pre(7, 10, 6, -16),  // 10: x6 is a stack
        str_x(7, 9, 0),            // 14: x9 is three bytes short of a page
        ldxr_x(11, 5),             // 18
        stxr_x(12, 7, 5),          // 1c: holds
        ldxr_x(11, 5),             // 20
        str_x(7, 5, 8),            // 24: into the reserved granule
        stxr_x(13, 7, 5),          // 28: lost
        ldr_x(14, 5, 0),           // 2c
        cas_x(14, 10, 5),          // 30: swaps, x14 being what is there
        ldadd_x(7, 15, 5),         // 34
        add_imm(1, 10, 10, 1),     // 38
        ldp_x_post(16, 17, 6, 16), // 3c
        b(-0x3c),                  // 40: back to 04
    ];
    let [fast, slow] = store_pair(Config::neoverse_n1(), &program, &[]);
    for m in [&fast, &slow] {
        m.cpu.set_x(6, 0x8000);
        m.cpu.set_x(9, 0x2ffd);
    }
    for step in 0..400 {
        assert_eq!(
            fast.cpu.step(),
            slow.cpu.step(),
            "accesses charged by step {step}"
        );
        assert_eq!(
            observed(&fast.cpu),
            observed(&slow.cpu),
            "after step {step}"
        );
    }
    assert_eq!(fast.cpu.sysregs().esr_el1, 0, "nothing faulted");
    assert_eq!(fast.cpu.x(12), 0, "the undisturbed exclusive stored");
    assert_eq!(fast.cpu.x(13), 1, "the disturbed one did not");
    assert!(fast.cpu.x(10) > 20, "the loop went round");
    let (bytes, dirty) = contents(&fast.ram);
    let (want_bytes, want_dirty) = contents(&slow.ram);
    assert!(bytes == want_bytes, "the same bytes in RAM");
    assert_eq!(dirty, want_dirty, "and the same pages marked dirty");
    // 0x2000 (twice over, with the split store's first three bytes), 0x3000
    // (its other five) and the stack's page.
    assert_eq!(dirty, [2, 3, 7]);
}

#[test]
fn a_cached_store_breaks_a_reservation_held_in_the_spaces_monitor() {
    use rsemu_core::space::MonitorSlot;

    // Another master's reservation on the granule a plain store hits must be
    // gone afterwards, and one on a granule it does not hit must stand — on
    // the cached path exactly as through the space.
    let program = [str_x(1, 0, 0), strb(1, 0, 0x40), b(-8)];
    for m in store_pair(Config::cortex_a53(), &program, &[]) {
        m.cpu.set_x(0, 0x2000);
        let word = MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot");
        let byte = MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot");
        let miss = MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot");
        // The second pass is certainly served by a warm cache.
        for pass in 0..2 {
            word.reserve(0x2000);
            byte.reserve(0x2040);
            miss.reserve(0x2080);
            for _ in 0..3 {
                m.cpu.step();
            }
            assert!(!word.holds(), "pass {pass}: the doubleword store broke it");
            assert!(!byte.holds(), "pass {pass}: the byte store broke it");
            assert!(miss.holds(), "pass {pass}: nothing was stored there");
        }
    }
}

#[test]
fn a_store_a_walk_refuses_aborts_the_same_and_stores_nothing() {
    // The second of the two leaf pages is read-only at EL1 (`AP[2]`, bit 7 of
    // the descriptor). A load of it succeeds and a store aborts with a
    // permission fault that says it was a write — decided by the walk, in
    // front of the cache — with the same syndrome, the same fault address and
    // the same accesses charged whichever way the RAM is mapped.
    let program = [ldr_x(2, 0, 0), str_x(1, 0, 8), str_x(1, 0, 8)];
    let mut data = alloc::vec![(0x9000u64, 0x77u64), (0x9008, 0x88)];
    data.extend(walk_tables(WALK_TABLES, 0x8000, 0x9000).map(|(at, value)| {
        let read_only = if at == 0x2008 { 1 << 7 } else { 0 };
        (WALK_TABLES + at, value | read_only)
    }));
    let machines = store_pair(Config::cortex_a53(), &program, &data);
    for m in &machines {
        walk_from(&m.cpu, WALK_TABLES);
        m.cpu.set_x(0, 0x20_1000);
        m.cpu.set_x(1, 0xdead);
    }
    let [fast, slow] = &machines;
    for step in 0..2 {
        assert_eq!(fast.cpu.step(), slow.cpu.step(), "charged by step {step}");
        assert_eq!(observed(&fast.cpu), observed(&slow.cpu), "step {step}");
    }
    let (a, b) = (fast.cpu.sysregs(), slow.cpu.sysregs());
    assert_eq!(
        (a.esr_el1, a.far_el1, a.elr_el1, a.spsr_el1),
        (b.esr_el1, b.far_el1, b.elr_el1, b.spsr_el1)
    );
    assert_eq!(fast.cpu.x(2), 0x77, "the load was permitted");
    assert_eq!(a.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(a.esr_el1 & 0x3f, 0b00_1111, "a level-3 permission fault");
    assert_ne!(a.esr_el1 & (1 << 6), 0, "on a write");
    assert_eq!(a.far_el1, 0x20_1008);
    assert_eq!(a.elr_el1, 4);
    for m in &machines {
        let mut b = [0u8; 8];
        m.ram.read_at(0x9008, &mut b).expect("in range");
        assert_eq!(u64::from_le_bytes(b), 0x88, "nothing was stored");
    }
}

/// Memory as a device, for the one test that needs a store to be a call.
#[derive(Debug)]
struct StoreLog(rsemu_core::sync::Mutex<Vec<(u64, Vec<u8>)>>);

impl rsemu_core::space::MemOps for StoreLog {
    fn read(
        &self,
        _offset: u64,
        dst: &mut [u8],
        _attrs: rsemu_core::space::MemAttrs,
    ) -> rsemu_core::space::MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(
        &self,
        offset: u64,
        src: &[u8],
        _attrs: rsemu_core::space::MemAttrs,
    ) -> rsemu_core::space::MemResult {
        self.0.lock().push((offset, src.to_vec()));
        Ok(())
    }
}

#[test]
fn a_store_after_a_remap_lands_where_the_space_now_says() {
    use rsemu_core::space::Perms;

    // A region of its own above the harness's RAM, replaced between stores.
    // The address stays and what is behind it does not, so a store that kept
    // the path it resolved the first time would write into memory the machine
    // no longer has.
    const AT: u64 = 0x10_0000;
    let h = Harness::a53(&[str_x(1, 0, 0), b(-4)]);
    h.cpu.set_x(0, AT);
    h.cpu.set_x(1, 0x1234_5678);
    let space = h.cpu.space().expect("the harness mapped RAM");
    let word = |store: &RamStore| {
        let mut b = [0u8; 8];
        store.read_at(0, &mut b).expect("in range");
        u64::from_le_bytes(b)
    };
    // One pass of the loop, from wherever the last one left the core.
    let again = || {
        h.cpu.set_pc(0);
        h.cpu.step()
    };

    let first = Arc::new(RamStore::new(0x1000));
    let mut mapped = space
        .topology()
        .map(Region::ram("first", Arc::clone(&first)), AT)
        .unwrap();
    again();
    assert_eq!(word(&first), 0x1234_5678, "the cache is warm");
    first.write_at(0, &[0; 8]).expect("in range");

    // Another store in its place.
    let second = Arc::new(RamStore::new(0x1000));
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology
            .map(Region::ram("second", Arc::clone(&second)), AT)
            .unwrap();
    }
    again();
    assert_eq!(word(&second), 0x1234_5678, "the new store took it");
    assert_eq!(word(&first), 0, "and the old one did not");
    second.write_at(0, &[0; 8]).expect("in range");

    // The same store without write permission: an external abort, nothing
    // written, and the page still noted for the block cache's benefit.
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology
            .map_with_perms(Region::ram("second", Arc::clone(&second)), AT, Perms::RX)
            .unwrap();
    }
    let faults = h.cpu.bus_faults();
    again();
    assert_eq!(h.cpu.bus_faults(), faults + 1);
    let sys = h.cpu.sysregs();
    assert_eq!(sys.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(
        sys.esr_el1 & 0x3f,
        0b01_0000,
        "a synchronous external abort"
    );
    assert_ne!(sys.esr_el1 & (1 << 6), 0, "on a write");
    assert_eq!(sys.far_el1, AT);
    assert_eq!(word(&second), 0);

    // A device: the store is a call to it.
    let device = Arc::new(StoreLog(rsemu_core::sync::Mutex::new(Vec::new())));
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology
            .map(Region::io("device", 0x1000, device.clone()), AT)
            .unwrap();
    }
    again();
    assert_eq!(
        *device.0.lock(),
        [(0u64, 0x1234_5678u64.to_le_bytes().to_vec())]
    );
    assert_eq!(word(&second), 0, "the store it replaced is left alone");

    // Nothing at all.
    space.topology().unmap(mapped).unwrap();
    let faults = h.cpu.bus_faults();
    again();
    assert_eq!(h.cpu.bus_faults(), faults + 1, "a store into a hole aborts");
}

#[test]
fn a_core_moved_to_another_space_stores_into_that_space() {
    // The stores' twin of `a_core_moved_to_another_space_reads_that_space`.
    let build = || {
        let ram = Arc::new(RamStore::new(RAM));
        for (k, byte) in str_x(1, 0, 0).to_le_bytes().iter().enumerate() {
            ram.write_u8(k as u64, *byte).unwrap();
        }
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .unwrap();
        (Arc::new(space), ram)
    };
    let word = |ram: &RamStore| {
        let mut b = [0u8; 8];
        ram.read_at(0x2000, &mut b).expect("in range");
        u64::from_le_bytes(b)
    };
    let ((first, first_ram), (second, second_ram)) = (build(), build());
    assert_eq!(first.generation(), second.generation());
    let cpu = Cpu::new(Config::cortex_a53());
    cpu.attach_space(first);
    cpu.set_x(0, 0x2000);
    cpu.set_x(1, 0x11);
    cpu.step();
    assert_eq!(word(&first_ram), 0x11);
    cpu.attach_space(second);
    cpu.set_pc(0);
    cpu.set_x(1, 0x22);
    cpu.step();
    assert_eq!(word(&second_ram), 0x22, "the new space's RAM took it");
    assert_eq!(word(&first_ram), 0x11, "and the old one's was left alone");
}

#[test]
fn every_engine_leaves_the_memory_the_interpreter_leaves() {
    // A copy loop with a store every iteration and a patch of its own code
    // every pass of the outer loop, run by stepping the interpreter and by
    // each engine's run loop: the registers, the accesses charged, every byte
    // of RAM and the set of dirty pages must come out the same, and the
    // patched instruction must be the one that runs.
    let program = [
        movz(1, 5, 0x4000, 0),   // 00
        movz(1, 8, 0x18, 0),     // 04: where the patched instruction is
        ldr_x(7, 5, 0),          // 08: the patch, from data
        add_imm(1, 6, 5, 0x100), // 0c
        str_x(10, 6, 0),         // 10
        strb(10, 6, 0x21),       // 14
        add_imm(1, 10, 10, 1),   // 18: becomes `add x10, x10, #3`
        subs_imm(1, 11, 10, 40), // 1c
        b_cond(Cond::NE, -0x10), // 20: back to 0c
        0xb900_0107,             // 24: str w7, [x8] — the patch goes in
        add_imm(1, 12, 12, 1),   // 28
        movz(1, 10, 1, 0),       // 2c
        b(-0x24),                // 30: back to 0c
    ];
    const TICKS: u64 = 4000;
    let build = |engine: &str| {
        let (cpu, _second, ram) = cluster_pair_on(engine, &program);
        for (k, byte) in add_imm(1, 10, 10, 3).to_le_bytes().iter().enumerate() {
            ram.write_u8(0x4000 + k as u64, *byte).unwrap();
        }
        ram.clear_dirty();
        (cpu, ram)
    };
    let (stepped, want_ram) = build("interp");
    drive_by_step(&stepped, TICKS);
    assert!(stepped.x(12) > 2, "the patch was applied and run");
    let want = (observed(&stepped), contents(&want_ram));
    for engine in engines() {
        for chunk in [TICKS, 250, 7] {
            let (run, ram) = build(engine);
            drive_by_run(&run, TICKS, chunk);
            let got = (observed(&run), contents(&ram));
            assert!(got == want, "{engine}, {chunk} ticks at a time");
        }
    }
}

// ---------------------------------------------------------------------------
// The walk's own read cache
// ---------------------------------------------------------------------------
//
// A translation-table walk reads its descriptors through `Tlb::read_descriptor`
// — the same remembered-store read the interpreter's loads make, with a cache
// of its own. These are the three ways that cache could serve something stale,
// and the one way it could change what a walk costs.

/// Where the three tests below put their translation tables: level 1, with
/// level 2 a page above it and level 3 a page above that.
const WALK_TABLES: u64 = 0x1_0000;

/// A three-level hierarchy as `(offset, descriptor)` pairs relative to the
/// level-1 table at `base`: virtual 0..2 MiB identity-mapped as a block so the
/// program keeps running, and virtual `0x20_0000` and `0x20_1000` mapped to
/// physical `first` and `second` through level-3 pages.
fn walk_tables(base: u64, first: u64, second: u64) -> [(u64, u64); 5] {
    let (l2, l3) = (base + 0x1000, base + 0x2000);
    let leaf = desc::VALID | desc::TABLE | desc::AF;
    [
        (0, l2 | desc::VALID | desc::TABLE),
        (0x1000, desc::VALID | desc::AF),
        (0x1008, l3 | desc::VALID | desc::TABLE),
        (0x2000, first | leaf),
        (0x2008, second | leaf),
    ]
}

/// Turn the MMU on over a hierarchy whose level-1 table is at `base`.
fn walk_from(cpu: &Cpu, base: u64) {
    let mut regs = cpu.sysregs();
    regs.ttbr0 = base;
    // T0SZ = T1SZ = 25 (39-bit halves), TG1 = 0b10 (4 KiB).
    regs.tcr = 25 | (25 << 16) | (0b10 << 30);
    regs.sctlr |= sctlr::M;
    cpu.set_sysregs(regs);
}

/// A walk whose descriptors come out of the cache charges, faults and answers
/// exactly as one whose descriptors come from `AddressSpace::read`.
///
/// The same pairing `a_read_served_from_the_cache_is_the_read_the_space_makes`
/// uses: one core's RAM is mapped plainly, which the cache serves, and the
/// other's through an alias, which it must refuse. The loop invalidates every
/// translation on every pass, so each pass walks three times — the fetch, the
/// load and the store — over two leaf pages.
#[test]
fn a_walk_served_from_the_cache_is_the_walk_the_space_makes() {
    let program = [
        ldr_x(1, 0, 0),      // 00: a load through the level-3 page
        add_imm(1, 1, 1, 1), // 04
        str_x(1, 0, 8),      // 08: and a store through it
        tlbi_vmalle1(),      // 0c: every translation is gone
        0xca09_0000,         // 10: eor x0, x0, x9 — the other page
        b(-0x14),            // 14
    ];
    let mut data = alloc::vec![(0x8000u64, 0x10u64), (0x9000, 0x20)];
    data.extend(
        walk_tables(WALK_TABLES, 0x8000, 0x9000).map(|(at, value)| (WALK_TABLES + at, value)),
    );
    let (fast, slow) = cached_and_uncached(&program, &data);
    for cpu in [&fast, &slow] {
        walk_from(cpu, WALK_TABLES);
        cpu.set_x(0, 0x20_0000);
        cpu.set_x(9, 0x1000);
    }
    for step in 0..96 {
        assert_eq!(fast.step(), slow.step(), "accesses charged by step {step}");
        assert_eq!(observed(&fast), observed(&slow), "after step {step}");
    }
    assert_eq!(fast.sysregs().esr_el1, 0, "nothing faulted");
    // Sixteen passes, alternating pages; the last loaded the second page's
    // doubleword and added one to it.
    assert_eq!(fast.x(1), 0x21, "the last pass was on the second page");
    assert!(
        fast.tlb_stats().1 >= 3 * 16,
        "every pass should have walked for its fetch, its load and its store"
    );
}

/// A walk must read the tables that are mapped **now**.
///
/// The tables live in a region of their own, which is unmapped and replaced
/// by another store between two walks. The address is the same and the bytes
/// are not, so a walk that kept the store it found the first time would
/// translate through tables the machine no longer has.
#[test]
fn a_walk_reads_tables_that_were_mapped_in_since_the_last_one() {
    const TABLES: u64 = 0x10_0000;
    let store = |first: u64| {
        let store = Arc::new(RamStore::new(0x4000));
        for (at, value) in walk_tables(TABLES, first, first) {
            for (k, byte) in value.to_le_bytes().iter().enumerate() {
                store.write_u8(at + k as u64, *byte).unwrap();
            }
        }
        store
    };
    let h = Harness::a53(&[
        movz(1, 0, 0x20, 16),
        ldr_x(1, 0, 0),
        tlbi_vmalle1(),
        ldr_x(2, 0, 0),
    ]);
    h.write64(0x8000, 1);
    h.write64(0x9000, 2);
    let space = h.cpu.space().expect("the harness mapped RAM");
    let old = space
        .topology()
        .map(Region::ram("tables", store(0x8000)), TABLES)
        .unwrap();
    walk_from(&h.cpu, TABLES);
    h.steps(2);
    assert_eq!(h.cpu.x(1), 1, "through the first tables");
    {
        let mut topology = space.topology();
        topology.unmap(old).unwrap();
        topology
            .map(Region::ram("tables", store(0x9000)), TABLES)
            .unwrap();
    }
    h.steps(2);
    assert_eq!(h.cpu.sysregs().esr_el1, 0, "nothing faulted");
    assert_eq!(h.cpu.x(2), 2, "through the tables that replaced them");
}

/// A core moved to another address space walks that space's tables.
///
/// Two spaces built the same way stand at the same topology generation, which
/// is the only thing a remembered store is checked against — so moving the
/// core has to drop what it remembered, for the walk's cache exactly as
/// `a_core_moved_to_another_space_reads_that_space` shows for the loads'.
#[test]
fn a_core_moved_to_another_space_walks_that_spaces_tables() {
    let build = |first: u64| {
        let ram = Arc::new(RamStore::new(RAM));
        let put = |at: u64, value: u64| {
            for (k, byte) in value.to_le_bytes().iter().enumerate() {
                ram.write_u8(at + k as u64, *byte).unwrap();
            }
        };
        put(0, u64::from(ldr_x(1, 0, 0)));
        put(0x8000, 1);
        put(0x9000, 2);
        for (at, value) in walk_tables(WALK_TABLES, first, first) {
            put(WALK_TABLES + at, value);
        }
        let space = AddressSpace::new("mem", 64);
        space.topology().map(Region::ram("ram", ram), 0).unwrap();
        Arc::new(space)
    };
    let (first, second) = (build(0x8000), build(0x9000));
    assert_eq!(first.generation(), second.generation());
    let cpu = Cpu::new(Config::cortex_a53());
    cpu.attach_space(first);
    walk_from(&cpu, WALK_TABLES);
    cpu.set_x(0, 0x20_0000);
    cpu.step();
    assert_eq!(cpu.x(1), 1);
    cpu.attach_space(second);
    cpu.set_pc(0);
    cpu.step();
    assert_eq!(cpu.x(1), 2);
}

// ---------------------------------------------------------------------------
// The run loop: many steps under one lock
// ---------------------------------------------------------------------------
//
// `Cpu::advance` used to be one step per acquisition of the execution lock and
// is now a loop under one. Everything the old round trip did between two steps
// is observable from outside the core — a wire driven, a reset taken, a core
// that switched itself off — so each of these compares a core driven through
// the run loop against one driven a `step` at a time, which still makes the
// round trip per instruction and is the definition.

/// Every engine this build can run, by the name a machine file uses.
fn engines() -> &'static [&'static str] {
    if cfg!(all(feature = "cpu-arm-a64-lift", feature = "jit")) {
        &["interp", "jit", "jit-host"]
    } else {
        &["interp"]
    }
}

/// A sink that records where the core stood each time a wire moved, and can
/// ask for a reset when it does.
struct EdgeLog {
    cpu: rsemu_core::sync::Mutex<alloc::sync::Weak<Cpu>>,
    /// `(pc, cycles, high)` at each delivered edge.
    seen: rsemu_core::sync::Mutex<Vec<(u64, u64, bool)>>,
    reset_on_high: bool,
}

impl rsemu_core::wire::WireSink for EdgeLog {
    fn set_level(
        &self,
        _src: rsemu_core::wire::WireId,
        _line: u32,
        level: rsemu_core::wire::Level,
    ) {
        // Reaching back into the core from a wire callback is exactly what the
        // re-entrancy contract permits and what a board's reset controller
        // does. It deadlocks if the run loop drove the wire with its own lock
        // held, which is the first thing these tests check.
        let cpu = self.cpu.lock().upgrade();
        let Some(cpu) = cpu else {
            return;
        };
        let high = level == rsemu_core::wire::Level::High;
        // Read before the log is locked: the core's lock ranks below it.
        let edge = (cpu.pc(), cpu.cycles(), high);
        self.seen.lock().push(edge);
        if high && self.reset_on_high {
            cpu.request_reset();
        }
    }
}

/// Take `port` of `cpu` out onto a wire with an [`EdgeLog`] on the end of it.
fn watch(cpu: &Arc<Cpu>, port: &str, reset_on_high: bool) -> Arc<EdgeLog> {
    use rsemu_core::wire::{Wire, WireId, WireSink, WireSource};
    let log = Arc::new(EdgeLog {
        cpu: rsemu_core::sync::Mutex::new(Arc::downgrade(cpu)),
        seen: rsemu_core::sync::Mutex::new(Vec::new()),
        reset_on_high,
    });
    let id = WireId(1);
    let wire = Wire::builder()
        .source(id)
        .sink(Arc::clone(&log) as Arc<dyn WireSink>, 0)
        .build_shared();
    cpu.connect(port, WireSource::new(wire, id))
        .expect("a port this core drives");
    log
}

/// Charge `ticks` accesses one `step` at a time: the round trip per
/// instruction that the run loop is measured against.
fn drive_by_step(cpu: &Cpu, ticks: u64) {
    let mut used = 0;
    while used < ticks {
        let n = cpu.step();
        if n == 0 {
            break;
        }
        used += n;
    }
}

/// Charge `ticks` accesses through the run loop, `chunk` at a time.
fn drive_by_run(cpu: &Cpu, ticks: u64, chunk: u64) {
    let mut left = ticks;
    while left > 0 {
        let now = chunk.min(left);
        assert_eq!(cpu.run_budget(now), now, "a running core uses its budget");
        left -= now;
    }
}

/// A loop that moves the physical timer's comparator `x10` counts on from the
/// count, then idles for twelve instructions.
///
/// With seven in `x10` the output falls at the `MSR` and rises part-way
/// through the `NOP`s, every iteration. With `2^63 + 9` it is the other way
/// up: the comparator lands just short of half the circle behind the count,
/// so the output *rises* at the `MSR` and falls nine counts later.
fn timer_wave() -> Vec<u32> {
    let mut program = alloc::vec![
        0xd53b_e029, // mrs x9, cntpct_el0
        0x8b0a_0129, // add x9, x9, x10
        0xd51b_e249, // msr cntp_cval_el0, x9
    ];
    program.extend([NOP; 12]);
    program.push(b(-60));
    program
}

fn timer_wave_core(engine: &str, ahead: u64) -> (Arc<Cpu>, Arc<EdgeLog>) {
    let props = Props::new().with("engine", engine);
    let cpu = Arc::new(Cpu::from_props(&props).expect("a core this build can run"));
    let h = Harness::new(Config::cortex_a53(), &timer_wave());
    cpu.attach_space(h.cpu.space().expect("the harness mapped RAM"));
    cpu.set_x(10, ahead);
    let mut sys = cpu.sysregs();
    // Enabled and unmasked. `PSTATE.I` stays set, so nothing is ever *taken*
    // and the loop runs undisturbed while the output moves.
    sys.cntp_ctl = 1;
    cpu.set_sysregs(sys);
    let log = watch(&cpu, "cntp", false);
    (cpu, log)
}

/// The timer's wire moves after the same instruction whether the core is
/// stepped or run, on every engine and however the run is cut into budgets.
///
/// The run loop skips driving the outputs after a step that cannot have
/// changed one. This is the test that it skips nothing else: every edge, in
/// order, with the PC and the access count the core stood at when it was
/// delivered.
#[test]
fn a_run_moves_the_timer_wire_where_a_stepped_core_does() {
    timer_wave_agrees(7);
}

/// The same for an output that **falls** in the middle of a block.
///
/// `Count - CompareValue >= 0` is a signed comparison, so it stops holding
/// 2^63 counts after it starts, and a comparator written just short of that
/// far behind the count gives an output that is asserting now and is not nine
/// counts later. A block used to be told an asserting output could not fall
/// (`SysRegs::timer_edge`), so it ran on to the end of its chain and the wire
/// dropped up to a thousand instructions after the interpreter's did.
#[test]
fn a_run_drops_the_timer_wire_where_a_stepped_core_does() {
    timer_wave_agrees((1 << 63) + 9);
}

fn timer_wave_agrees(ahead: u64) {
    const TICKS: u64 = 900;
    let (stepped, want) = timer_wave_core("interp", ahead);
    drive_by_step(&stepped, TICKS);
    let want = want.seen.lock().clone();
    let rises = want.iter().filter(|e| e.2).count();
    let falls = want.len() - rises;
    assert!(
        rises > 20 && falls > 20,
        "the wave should have moved the wire both ways many times: {want:?}"
    );
    for engine in engines() {
        for chunk in [TICKS, 64, 7, 1] {
            let (run, got) = timer_wave_core(engine, ahead);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(*got.seen.lock(), want, "{engine}, {chunk} ticks at a time");
            assert_eq!(run.pc(), stepped.pc(), "{engine}, {chunk}");
            assert_eq!(run.cycles(), stepped.cycles(), "{engine}, {chunk}");
            assert_eq!(run.x(9), stepped.x(9), "{engine}, {chunk}");
        }
    }
}

/// `SYSTEM_OFF`, then arithmetic: `x0` is the function id, and the core
/// carries on after the call because what the board does about the request is
/// the board's business.
fn power_program() -> Vec<u32> {
    alloc::vec![
        add_imm(1, 5, 5, 1),
        add_imm(1, 5, 5, 1),
        SMC0,
        add_imm(1, 6, 6, 1),
        add_imm(1, 6, 6, 1),
        add_imm(1, 6, 6, 1),
        b(-12),
    ]
}

fn power_core(engine: &str, reset_on_high: bool) -> (Arc<Cpu>, Arc<EdgeLog>) {
    let (boot, _second, _ram) = cluster_pair_on(engine, &power_program());
    let boot = Arc::new(boot);
    boot.set_x(0, 0x8400_0008);
    let log = watch(&boot, "poweroff", reset_on_high);
    (boot, log)
}

/// A power request is pulsed onto its wire after the call that made it and
/// before the next instruction — not at the end of the budget.
#[test]
fn a_run_pulses_poweroff_after_the_call_that_asked_for_it() {
    const TICKS: u64 = 200;
    let (stepped, want) = power_core("interp", false);
    drive_by_step(&stepped, TICKS);
    let want = want.seen.lock().clone();
    assert_eq!(
        want.iter().map(|e| (e.0, e.2)).collect::<Vec<_>>(),
        [(12, true), (12, false)],
        "one pulse, delivered with the core standing just past the SMC"
    );
    for engine in engines() {
        for chunk in [TICKS, 3, 1] {
            let (run, got) = power_core(engine, false);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(*got.seen.lock(), want, "{engine}, {chunk}");
            assert_eq!(run.pc(), stepped.pc(), "{engine}, {chunk}");
            assert_eq!(run.x(6), stepped.x(6), "{engine}, {chunk}");
            assert_eq!(run.cycles(), stepped.cycles(), "{engine}, {chunk}");
        }
    }
}

/// A reset requested from a wire callback is taken before the next
/// instruction, in the middle of a budget.
///
/// The sink asks for a reset when `poweroff` rises — a board's reset
/// controller in miniature. A stepped core takes it at its next `step`; a run
/// has to take it at the same boundary rather than when its budget ends, or
/// the instructions in between run on a core that should not exist any more.
/// `x6` is what they would have incremented, and reset zeroes it.
#[test]
fn a_run_takes_a_reset_requested_from_a_wire_at_the_next_instruction() {
    // Short enough that the reset core does not get back round to the SMC.
    const TICKS: u64 = 4;
    for engine in engines() {
        let (stepped, _) = power_core("interp", true);
        drive_by_step(&stepped, TICKS);
        let (run, got) = power_core(engine, true);
        drive_by_run(&run, TICKS, TICKS);
        assert_eq!(got.seen.lock().len(), 2, "{engine}: the pulse arrived");
        assert_eq!(
            run.x(6),
            0,
            "{engine}: nothing ran between the call and the reset"
        );
        assert_eq!(run.x(5), stepped.x(5), "{engine}");
        assert_eq!(run.pc(), stepped.pc(), "{engine}");
        assert_eq!(run.cycles(), stepped.cycles(), "{engine}");
    }
}

/// A core that switches itself off in the middle of a budget stops on that
/// instruction, and the rest of the budget is charged to the counter without
/// anything running.
#[test]
fn a_run_stops_at_the_instruction_that_switched_the_core_off() {
    for engine in engines() {
        // The secondary starts at word 1 with `CPU_OFF`'s id as its context:
        // two additions, the call, and then code that must never run.
        let program = [
            SMC0,
            add_imm(1, 5, 5, 1),
            add_imm(1, 5, 5, 1),
            SMC0,
            add_imm(1, 6, 6, 1),
            b(0),
        ];
        let (boot, second, _ram) = cluster_pair_on(engine, &program);
        boot.set_x(0, 0xc400_0003);
        boot.set_x(1, 1);
        boot.set_x(2, 4);
        boot.set_x(3, 0x8400_0002);
        boot.step();
        let before = second.cycles();
        assert_eq!(second.run_budget(500), 500, "{engine}");
        assert_eq!(second.pc(), 16, "{engine}: it stopped just past the call");
        assert_eq!(second.x(5), 2, "{engine}: having run what came before it");
        assert_eq!(second.x(6), 0, "{engine}: and nothing after");
        assert_eq!(
            second.cycles() - before,
            500,
            "{engine}: the counter runs while the core is off"
        );
    }
}

/// A raised exit flag stops a run at the next boundary rather than at the end
/// of the budget (`ROADMAP.md` §4.7).
#[test]
fn a_raised_exit_flag_stops_an_interpreted_run_after_one_instruction() {
    let h = Harness::a53(&[add_imm(1, 5, 5, 1), b(-4)]);
    let cursor = rsemu_core::sched::TickCursor::new();
    h.cpu.attach_cursor(&cursor);
    cursor.exit_flag().raise();
    assert_eq!(h.cpu.run_budget(1000), 1, "one instruction, then out");
    assert_eq!(h.cpu.x(5), 1);
    cursor.exit_flag().clear();
    assert_eq!(
        h.cpu.run_budget(1000),
        1000,
        "and the whole budget once clear"
    );
}

/// Memory as a device that answers reads from what it holds, for the tests
/// that need a load or a fetch to be a call.
#[derive(Debug)]
struct ReadLog {
    bytes: rsemu_core::sync::Mutex<Vec<u8>>,
    reads: rsemu_core::sync::AtomicU64,
}

impl rsemu_core::space::MemOps for ReadLog {
    fn read(
        &self,
        offset: u64,
        dst: &mut [u8],
        attrs: rsemu_core::space::MemAttrs,
    ) -> rsemu_core::space::MemResult {
        if !attrs.debug {
            self.reads.fetch_add(1, rsemu_core::sync::Ordering::Relaxed);
        }
        let bytes = self.bytes.lock();
        let at = offset as usize;
        dst.copy_from_slice(&bytes[at..at + dst.len()]);
        Ok(())
    }

    fn write(
        &self,
        _offset: u64,
        _src: &[u8],
        _attrs: rsemu_core::space::MemAttrs,
    ) -> rsemu_core::space::MemResult {
        Ok(())
    }
}

#[test]
fn a_load_and_a_fetch_after_a_remap_come_from_where_the_space_now_says() {
    use rsemu_core::space::Perms;

    // The reads' twin of the store test above. A region of its own above the
    // harness's RAM holds one instruction, which the program loads as data
    // and then branches to; each block replaces what is behind the address,
    // so a load or a fetch that kept the way it found the first time would
    // read memory the machine no longer has.
    const AT: u64 = 0x10_0000;
    let h = Harness::a53(&[
        ldr_x(1, 0, 0), // 00
        0xd61f_0000,    // 04: br x0
    ]);
    h.cpu.set_x(0, AT);
    let space = h.cpu.space().expect("the harness mapped RAM");
    // `movz x3, #n`, then a branch to itself.
    let code = |n: u32| {
        let mut bytes = alloc::vec![0u8; 0x1000];
        bytes[0..4].copy_from_slice(&movz(1, 3, n, 0).to_le_bytes());
        bytes[4..8].copy_from_slice(&b(0).to_le_bytes());
        bytes
    };
    let holding = |n: u32| {
        let store = Arc::new(RamStore::new(0x1000));
        store.write_at(0, &code(n)).expect("fits");
        store
    };
    let low = |n: u32| u64::from(movz(1, 3, n, 0)) | (u64::from(b(0)) << 32);
    // The load, the branch and the instruction branched to; what was loaded
    // and what ran.
    let again = || {
        h.cpu.set_pc(0);
        h.cpu.set_x(1, 0);
        h.cpu.set_x(3, 0);
        h.steps(3);
        (h.cpu.x(1), h.cpu.x(3))
    };

    let first = holding(1);
    let mut mapped = space
        .topology()
        .map(Region::ram("first", Arc::clone(&first)), AT)
        .unwrap();
    assert_eq!(again(), (low(1), 1));
    // The remembered way holds no copy of the bytes: what another master
    // has stored since is what is loaded and what runs.
    first.write_at(0, &code(5)).expect("fits");
    assert_eq!(again(), (low(5), 5), "the cache is warm, and not a copy");

    // Another store in its place.
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology.map(Region::ram("second", holding(2)), AT).unwrap();
    }
    assert_eq!(again(), (low(2), 2), "both came from the new store");

    // The same bytes without execute permission: the load is answered and
    // the fetch is an external abort.
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology
            .map_with_perms(Region::ram("third", holding(3)), AT, Perms::RW)
            .unwrap();
    }
    let faults = h.cpu.bus_faults();
    assert_eq!(again(), (low(3), 0), "loaded, and not run");
    assert_eq!(h.cpu.bus_faults(), faults + 1);
    let sys = h.cpu.sysregs();
    assert_eq!(sys.esr_el1 >> 26, ec::IABT_SAME);
    assert_eq!(sys.elr_el1, AT);

    // Without read permission either: the load is the abort.
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology
            .map_with_perms(Region::ram("third", holding(3)), AT, Perms::WRITE)
            .unwrap();
    }
    let faults = h.cpu.bus_faults();
    h.cpu.set_pc(0);
    h.cpu.step();
    assert_eq!(h.cpu.bus_faults(), faults + 1);
    let sys = h.cpu.sysregs();
    assert_eq!(sys.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(sys.far_el1, AT);

    // A device: the load and the fetch are each a call to it, every time.
    let device = Arc::new(ReadLog {
        bytes: rsemu_core::sync::Mutex::new(code(4)),
        reads: rsemu_core::sync::AtomicU64::new(0),
    });
    {
        let mut topology = space.topology();
        topology.unmap(mapped).unwrap();
        mapped = topology
            .map(Region::io("device", 0x1000, device.clone()), AT)
            .unwrap();
    }
    for pass in 1..=3 {
        assert_eq!(again(), (low(4), 4));
        assert_eq!(
            device.reads.load(rsemu_core::sync::Ordering::Relaxed),
            2 * pass,
            "one load and one fetch a pass"
        );
    }

    // Nothing at all.
    space.topology().unmap(mapped).unwrap();
    let faults = h.cpu.bus_faults();
    h.cpu.set_pc(0);
    h.cpu.step();
    assert_eq!(h.cpu.bus_faults(), faults + 1, "a load from a hole aborts");
}

mod advertised;
mod by_elem;
mod casp;
#[cfg(target_has_atomic = "64")]
mod counter;
mod denormals;
mod ext;
mod fp_elem;
mod pauth;
mod recip;
mod simd_arithmetic;
mod sp_tbi;
mod user_exits;
mod zva;

#[test]
fn a_host_can_abandon_a_pair_without_executing_a_guest_instruction() {
    let h = Harness::a53(&[
        movz(1, 0, 0x8000, 0),
        ldxr_x(1, 0),
        stxr_x(2, 1, 0),
        ldxr_x(1, 0),
        stxr_x(2, 1, 0),
    ]);
    h.steps(2);
    h.cpu.set_x(1, 123);
    let space = h.cpu.space().unwrap();
    assert_eq!(space.monitor().outstanding(), 1);
    let before = (h.cpu.pc(), h.cpu.cycles());
    h.cpu.clear_exclusive();
    h.cpu.clear_exclusive();
    assert_eq!((h.cpu.pc(), h.cpu.cycles()), before);
    assert_eq!(space.monitor().outstanding(), 0);
    h.steps(1);
    assert_eq!(h.cpu.x(2), 1);
    assert_eq!(h.read64(0x8000), 0);
    h.steps(1);
    h.cpu.set_x(1, 456);
    h.steps(1);
    assert_eq!(h.cpu.x(2), 0);
    assert_eq!(h.read64(0x8000), 456);
}
