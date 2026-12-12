//! The Armv8.x optional extensions on the core: each instruction run through
//! the interpreter against a standard's vector, the `UNDEFINED` a part
//! without the feature must raise, the ID register fields, and the
//! disassembly `llvm-mc` gives for the same words.
//!
//! The arithmetic is pinned again, without a guest, in `crypto`'s own tests.

use super::*;

use super::super::crypto;
use super::super::crypto::tests::{block, expand_key_128};
use super::super::disasm::disassemble;
use super::super::isa;

// -- encoders (DDI 0487 C4.1, the encoding index) ----------------------------

/// `AESE`/`AESD`/`AESMC`/`AESIMC Vd.16B, Vn.16B`: `opcode` 0b00100..0b00111.
const fn aes(opcode: u32, rd: u32, rn: u32) -> u32 {
    0x4e28_0800 | (opcode << 12) | (rn << 5) | rd
}
const AESE: u32 = 4;
const AESD: u32 = 5;
const AESMC: u32 = 6;
const AESIMC: u32 = 7;
/// `EOR Vd.16B, Vn.16B, Vm.16B`.
const fn eor16(rd: u32, rn: u32, rm: u32) -> u32 {
    0x6e20_1c00 | (rm << 16) | (rn << 5) | rd
}
/// `EXT Vd.16B, Vn.16B, Vm.16B, #imm4`.
const fn ext16(rd: u32, rn: u32, rm: u32, imm4: u32) -> u32 {
    0x6e00_0000 | (rm << 16) | (imm4 << 11) | (rn << 5) | rd
}
/// `PMULL{2}`: `size` 0 for bytes, 3 for doublewords.
const fn pmull(q: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0e20_e000 | ((q as u32) << 30) | (size << 22) | (rm << 16) | (rn << 5) | rd
}

/// A core of `cfg` with `program` loaded and the SIMD&FP trap open.
fn fp_core(cfg: Config, program: &[u32]) -> Harness {
    let h = Harness::new(cfg, program);
    enable_fp(&h);
    h
}

/// Whether the one instruction stepped raised `UNDEFINED`: it was taken as
/// an exception rather than retired (an `ESR_EL1` of zero is also EC
/// `UNKNOWN`, so the syndrome alone cannot say).
fn undefined(h: &Harness) -> bool {
    h.cpu.pc() != 4 && h.cpu.sysregs().esr_el1 >> 26 == ec::UNKNOWN
}

/// The first instruction of `program` raises `UNDEFINED` on `cfg`.
fn undefs_on(cfg: Config, word: u32) -> bool {
    let h = fp_core(cfg, &[word]);
    h.steps(1);
    undefined(&h)
}

// -- FEAT_AES ----------------------------------------------------------------

/// FIPS 197 appendix C.1, AES-128, run as the instruction sequence a
/// compiler's intrinsics produce: nine `AESE`+`AESMC` rounds, a last `AESE`,
/// and the final round key added with `EOR`. Then decrypted with `AESD` and
/// `AESIMC` under the equivalent inverse key schedule (FIPS 197 5.3.5), whose
/// middle keys are the round keys through InvMixColumns.
#[test]
fn aes_128_runs_fips_197_c1_through_the_instructions() {
    let rk = expand_key_128(block("000102030405060708090a0b0c0d0e0f"));
    let mut program = Vec::new();
    // V1..V11 hold rk[0]..rk[10]; V12..V20 hold the decryption keys.
    for i in 0..9 {
        program.push(aes(AESE, 0, 1 + i));
        program.push(aes(AESMC, 0, 0));
    }
    program.push(aes(AESE, 0, 10));
    program.push(eor16(0, 0, 11));
    let encrypt = program.len();
    program.push(aes(AESD, 0, 11));
    for i in 1..=9 {
        program.push(aes(AESIMC, 0, 0));
        program.push(aes(AESD, 0, 11 + i));
    }
    program.push(eor16(0, 0, 1));
    let h = fp_core(Config::max(), &program);
    h.cpu.set_v(0, block("00112233445566778899aabbccddeeff"));
    for (i, k) in rk.iter().enumerate() {
        h.cpu.set_v(1 + i as u32, *k);
    }
    for i in 1..=9u32 {
        h.cpu
            .set_v(11 + i, crypto::aes_inv_mix_columns(rk[10 - i as usize]));
    }
    h.steps(encrypt);
    assert_eq!(h.cpu.v(0), block("69c4e0d86a7b0430d8cdb78070b4c55a"));
    h.steps(program.len() - encrypt);
    assert_eq!(h.cpu.v(0), block("00112233445566778899aabbccddeeff"));
    assert_eq!(h.cpu.pc(), 4 * program.len() as u64);
}

#[test]
fn aese_reads_its_destination_and_aesmc_does_not() {
    // `AESE V0, V0` is AddRoundKey with itself: a zero state.
    let h = fp_core(Config::max(), &[aes(AESE, 0, 0), aes(AESMC, 1, 2)]);
    h.cpu.set_v(0, 0x1234);
    h.cpu.set_v(1, u128::MAX);
    h.cpu.set_v(2, 0);
    h.steps(2);
    assert_eq!(h.cpu.v(0), crypto::aes_sub_bytes(0));
    assert_eq!(h.cpu.v(1), 0, "MixColumns of zero, whatever Vd held");
}

// -- PMULL -------------------------------------------------------------------

/// One GF(2^128) multiply the way GCM implementations build it from four
/// `PMULL`s: the 256-bit product of bit-reflected operands, then reduced in
/// software by `x^128 + x^7 + x^2 + x + 1`.
fn ghash_mul(x: u128, hkey: u128) -> u128 {
    // GCM's bit order: the first byte's top bit is x^0, so the element as
    // a polynomial is the big-endian value, bit-reversed.
    let a = u128::from_be_bytes(x.to_le_bytes()).reverse_bits();
    let b = u128::from_be_bytes(hkey.to_le_bytes()).reverse_bits();
    let program = [
        pmull(false, 3, 2, 0, 1), // a0*b0
        pmull(true, 3, 3, 0, 1),  // a1*b1
        ext16(4, 1, 1, 8),        // b with its halves swapped
        pmull(false, 3, 5, 0, 4), // a0*b1
        pmull(true, 3, 6, 0, 4),  // a1*b0
    ];
    let h = fp_core(Config::max(), &program);
    h.cpu.set_v(0, a);
    h.cpu.set_v(1, b);
    h.steps(program.len());
    let mid = h.cpu.v(5) ^ h.cpu.v(6);
    let lo = h.cpu.v(2) ^ (mid << 64);
    let hi = h.cpu.v(3) ^ (mid >> 64);
    // Fold bits 254..128 down: x^128 = x^7 + x^2 + x + 1.
    let (mut hi, mut lo) = (hi, lo);
    for i in (0..128).rev() {
        if (hi >> i) & 1 != 0 {
            hi ^= 1 << i;
            // x^(128+i) -> x^i * (x^7 + x^2 + x + 1), which may spill back
            // into `hi` only for i >= 121, and those bits are lower than i.
            let poly: u128 = 0x87;
            lo ^= poly << i;
            if i > 0 {
                hi ^= poly >> (128 - i);
            }
        }
    }
    u128::from_le_bytes(lo.reverse_bits().to_be_bytes())
}

/// The GCM specification's test case 2 (McGrew and Viega, the vectors NIST
/// SP 800-38D points to): a zero key and a zero block, so
/// `H = 66e94bd4ef8a2c3b884cfa59ca342b2e`, the ciphertext block is
/// `0388dace60b6a392f328c2b971b2fe78`, and GHASH over it and the length
/// block is `f38cbb1ad69223dcc3457ae5b6b0f885` — the tag
/// `ab6e47d42cec13bdf53a67b21257bddf` with `E(K, Y0)` folded out.
#[test]
fn pmull_computes_the_gcm_test_case_2_ghash() {
    let hkey = block("66e94bd4ef8a2c3b884cfa59ca342b2e");
    let c = block("0388dace60b6a392f328c2b971b2fe78");
    let len = block("00000000000000000000000000000080");
    let y = ghash_mul(c, hkey);
    let y = ghash_mul(y ^ len, hkey);
    assert_eq!(y, block("f38cbb1ad69223dcc3457ae5b6b0f885"));
    assert_eq!(
        y ^ block("58e2fccefa7e3061367f1d57a4e7455a"),
        block("ab6e47d42cec13bdf53a67b21257bddf")
    );
}

#[test]
fn pmull_on_bytes_is_eight_carry_less_products() {
    let h = fp_core(
        Config::cortex_a53(),
        &[pmull(false, 0, 2, 0, 1), pmull(true, 0, 3, 0, 1)],
    );
    let a = 0xff01_8040_2010_0803_0201_00ff_7f80_c0e0u128;
    let b = 0x03ff_02fe_1122_3344_5566_7788_99aa_bbccu128;
    h.cpu.set_v(0, a);
    h.cpu.set_v(1, b);
    h.steps(2);
    for (reg, half) in [(2, 0u32), (3, 1)] {
        let mut want = 0u128;
        for lane in 0..8 {
            let x = simd_byte(a, 8 * half + lane);
            let y = simd_byte(b, 8 * half + lane);
            want |= crypto::clmul(x, y) << (16 * lane);
        }
        assert_eq!(
            h.cpu.v(reg),
            want,
            "PMULL{}",
            if half == 1 { "2" } else { "" }
        );
    }
}

fn simd_byte(v: u128, i: u32) -> u64 {
    ((v >> (8 * i)) & 0xff) as u64
}

// -- the lattice ---------------------------------------------------------------

/// Each extension's instructions `UNDEF` on a part without it, and the
/// 8-bit `PMULL` — Armv8.0 Advanced SIMD — does not.
#[test]
fn a_part_without_an_extension_refuses_its_instructions() {
    let a53 = Config::cortex_a53();
    for word in [
        aes(AESE, 0, 1),
        aes(AESD, 0, 1),
        aes(AESMC, 0, 1),
        aes(AESIMC, 0, 1),
        pmull(false, 3, 0, 1, 2),
        pmull(true, 3, 0, 1, 2),
    ] {
        assert!(undefs_on(a53, word), "{word:08x} on a Cortex-A53");
        assert!(!undefs_on(Config::max(), word), "{word:08x} on max");
    }
    assert!(!undefs_on(a53, pmull(false, 0, 0, 1, 2)));
    // `size` 0b01 and 0b10 are reserved for `PMULL`.
    assert!(undefs_on(Config::max(), pmull(false, 1, 0, 1, 2)));
    assert!(undefs_on(Config::max(), pmull(false, 2, 0, 1, 2)));
}

/// The SIMD&FP trap covers the cryptographic instructions: they use the
/// register file.
#[test]
fn the_crypto_instructions_take_the_fp_access_trap() {
    let h = Harness::new(Config::max(), &[aes(AESE, 0, 1)]);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::FP_ACCESS);
}

#[test]
fn id_aa64isar0_reports_aes_and_pmull() {
    let field = |f: Features| (f.id_aa64isar0() >> 4) & 0xf;
    assert_eq!(field(Config::max().features), 0b0010);
    assert_eq!(field(Config::cortex_a53().features), 0);
    let mut aes_only = Features::NONE;
    aes_only.aes = true;
    assert_eq!(field(aes_only), 0b0001);
    let mut pmull_only = Features::NONE;
    pmull_only.pmull = true;
    assert_eq!(field(pmull_only), 0, "no encoding for PMULL without AES");
}

// -- the disassembler ------------------------------------------------------------

/// Every extension row's text, against what `llvm-mc -disassemble` prints
/// for the same word (LLVM 22, `-mattr=+v8.5a,+crypto,...`).
const LLVM: &[(u32, &str)] = &[
    (0x4e28_4820, "aese\tv0.16b, v1.16b"),
    (0x4e28_5862, "aesd\tv2.16b, v3.16b"),
    (0x4e28_68a4, "aesmc\tv4.16b, v5.16b"),
    (0x4e28_7be6, "aesimc\tv6.16b, v31.16b"),
    (0x0e22_e020, "pmull\tv0.8h, v1.8b, v2.8b"),
    (0x4e22_e020, "pmull2\tv0.8h, v1.16b, v2.16b"),
    (0x0ee2_e020, "pmull\tv0.1q, v1.1d, v2.1d"),
    (0x4ee2_e020, "pmull2\tv0.1q, v1.2d, v2.2d"),
];

#[test]
fn every_extension_row_disassembles_as_llvm_does() {
    for (word, want) in LLVM {
        let got = disassemble(*word, 0, Features::ALL).text;
        assert_eq!(&got, want, "{word:08x}");
    }
    // Every extension row has a case above: a row added without one is a
    // spelling nobody checked.
    for row in isa::TABLE.iter().filter(|r| r.is_extension()) {
        assert!(
            LLVM.iter()
                .any(|(w, _)| isa::decode(*w, Features::ALL).is_some_and(|r| r.op == row.op)),
            "{:?} has no disassembly case",
            row.op
        );
    }
}
