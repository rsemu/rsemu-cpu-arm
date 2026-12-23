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
            want |= crypto::clmul::<8>(x, y) << (16 * lane);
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

// -- FEAT_SHA1 and FEAT_SHA256 --------------------------------------------------

/// `SHA1C`/`SHA1P`/`SHA1M`/`SHA1SU0`/`SHA256H`/`SHA256H2`/`SHA256SU1`:
/// the three-register group, `opcode` in bits 14:12.
const fn sha3reg(opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x5e00_0000 | (rm << 16) | (opcode << 12) | (rn << 5) | rd
}
/// `SHA1H`/`SHA1SU1`/`SHA256SU0`: the two-register group.
const fn sha2reg(opcode: u32, rd: u32, rn: u32) -> u32 {
    0x5e28_0800 | (opcode << 12) | (rn << 5) | rd
}
/// `ADD Vd.4S, Vn.4S, Vm.4S`.
const fn add4s(rd: u32, rn: u32, rm: u32) -> u32 {
    0x4ea0_8400 | (rm << 16) | (rn << 5) | rd
}
/// `MOV Vd.16B, Vn.16B` (`ORR` with both sources the same).
const fn mov16(rd: u32, rn: u32) -> u32 {
    0x4ea0_1c00 | (rn << 16) | (rn << 5) | rd
}

/// The padded one-block message `"abc"` (FIPS 180-4 5.1.1), as sixteen
/// big-endian words, four to a register.
fn abc_block() -> [u128; 4] {
    let mut w = [0u32; 16];
    w[0] = 0x6162_6380;
    w[15] = 0x18;
    let mut out = [0u128; 4];
    for (g, reg) in out.iter_mut().enumerate() {
        for e in 0..4 {
            *reg |= u128::from(w[4 * g + e]) << (32 * e);
        }
    }
    out
}

fn words4(w: [u32; 4]) -> u128 {
    w.iter()
        .enumerate()
        .fold(0, |acc, (e, x)| acc | (u128::from(*x) << (32 * e)))
}

/// FIPS 180-4 appendix A.1's SHA-1 of `"abc"`, one whole compression
/// through the instructions, in the order a compiler's intrinsics emit:
/// the schedule by `SHA1SU0`/`SHA1SU1`, twenty groups of four rounds by
/// `SHA1C`, `SHA1P`, `SHA1M`, `SHA1P`, each carrying `e` with `SHA1H`.
#[test]
fn sha1_compresses_fips_180_4s_abc_through_the_instructions() {
    // V0 = abcd, V1 = e, V2 = next e, V3 = W+K, V4.. = the twenty schedule
    // groups, V30 = the round constant, which the test loads per group.
    let mut schedule = Vec::new();
    for g in 0..16 {
        let (out, a, b, c, d) = (8 + g, 4 + g, 5 + g, 6 + g, 7 + g);
        schedule.push(mov16(out, a));
        schedule.push(sha3reg(3, out, b, c)); // SHA1SU0
        schedule.push(sha2reg(1, out, d)); // SHA1SU1
    }
    let h = fp_core(Config::max(), &schedule);
    for (g, w) in abc_block().iter().enumerate() {
        h.cpu.set_v(4 + g as u32, *w);
    }
    let h0 = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let e0 = 0xc3d2_e1f0u32;
    h.cpu.set_v(0, words4(h0));
    h.cpu.set_v(1, u128::from(e0));
    h.steps(schedule.len());

    let mut pc = 4 * schedule.len() as u64;
    for g in 0..20u32 {
        let (k, f) = match g / 5 {
            0 => (0x5a82_7999u32, 0),
            1 => (0x6ed9_eba1, 1),
            2 => (0x8f1b_bcdc, 2),
            _ => (0xca62_c1d6, 1),
        };
        let group = [
            add4s(3, 4 + g, 30),
            sha2reg(0, 2, 0),    // SHA1H S2, S0
            sha3reg(f, 0, 1, 3), // SHA1C/P/M Q0, S1, V3.4S
            mov16(1, 2),
        ];
        h.write_program(pc, &group);
        h.cpu.set_v(30, words4([k; 4]));
        h.steps(group.len());
        pc += 4 * group.len() as u64;
    }
    let digest_abcd: Vec<u32> = (0..4)
        .map(|e| ((h.cpu.v(0) >> (32 * e)) as u32).wrapping_add(h0[e]))
        .collect();
    let digest_e = (h.cpu.v(1) as u32).wrapping_add(e0);
    assert_eq!(
        digest_abcd,
        [0xa999_3e36, 0x4706_816a, 0xba3e_2571, 0x7850_c26c]
    );
    assert_eq!(digest_e, 0x9cd0_d89d);
    assert_eq!(h.cpu.v(2) >> 32, 0, "SHA1H is a scalar write");
}

/// FIPS 180-4 4.2.2, the SHA-256 constants.
const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// FIPS 180-4 appendix B.1's SHA-256 of `"abc"`, one whole compression
/// through `SHA256SU0`/`SHA256SU1` and sixteen `SHA256H`/`SHA256H2` pairs.
#[test]
fn sha256_compresses_fips_180_4s_abc_through_the_instructions() {
    // V0 = abcd, V1 = efgh, V2 = W+K, V3 = the old abcd, V4..V19 = the
    // sixteen schedule groups, V30 = four round constants.
    let mut schedule = Vec::new();
    for g in 0..12 {
        let (out, a, b, c, d) = (8 + g, 4 + g, 5 + g, 6 + g, 7 + g);
        schedule.push(mov16(out, a));
        schedule.push(sha2reg(2, out, b)); // SHA256SU0
        schedule.push(sha3reg(6, out, c, d)); // SHA256SU1
    }
    let h = fp_core(Config::max(), &schedule);
    for (g, w) in abc_block().iter().enumerate() {
        h.cpu.set_v(4 + g as u32, *w);
    }
    let init = [
        0x6a09_e667u32,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    h.cpu.set_v(0, words4([init[0], init[1], init[2], init[3]]));
    h.cpu.set_v(1, words4([init[4], init[5], init[6], init[7]]));
    h.steps(schedule.len());

    let mut pc = 4 * schedule.len() as u64;
    for g in 0..16u32 {
        let group = [
            add4s(2, 4 + g, 30),
            mov16(3, 0),
            sha3reg(4, 0, 1, 2), // SHA256H Q0, Q1, V2.4S
            sha3reg(5, 1, 3, 2), // SHA256H2 Q1, Q3, V2.4S
        ];
        h.write_program(pc, &group);
        let k = 4 * g as usize;
        h.cpu
            .set_v(30, words4([K256[k], K256[k + 1], K256[k + 2], K256[k + 3]]));
        h.steps(group.len());
        pc += 4 * group.len() as u64;
    }
    let digest: Vec<u32> = (0..8)
        .map(|i| {
            let reg = h.cpu.v(i / 4);
            ((reg >> (32 * (i % 4))) as u32).wrapping_add(init[i as usize])
        })
        .collect();
    assert_eq!(
        digest,
        [
            0xba78_16bf,
            0x8f01_cfea,
            0x4141_40de,
            0x5dae_2223,
            0xb003_61a3,
            0x9617_7a9c,
            0xb410_ff61,
            0xf200_15ad
        ]
    );
}

// -- FEAT_SHA512 and FEAT_SHA3 ------------------------------------------------

/// The SHA-512 three-register group: `SHA512H` 0, `SHA512H2` 1,
/// `SHA512SU1` 2, `RAX1` 3.
const fn sha512_3(op: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0xce60_8000 | (rm << 16) | (op << 10) | (rn << 5) | rd
}
const fn sha512su0(rd: u32, rn: u32) -> u32 {
    0xcec0_8000 | (rn << 5) | rd
}
/// `EOR3` (`bcax` false) or `BCAX Vd, Vn, Vm, Va`.
const fn four(bcax: bool, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0xce00_0000 | ((bcax as u32) << 21) | (rm << 16) | (ra << 10) | (rn << 5) | rd
}
const fn xar(rd: u32, rn: u32, rm: u32, imm6: u32) -> u32 {
    0xce80_0000 | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
}
/// `ADD Vd.2D, Vn.2D, Vm.2D`.
const fn add2d(rd: u32, rn: u32, rm: u32) -> u32 {
    0x4ee0_8400 | (rm << 16) | (rn << 5) | rd
}

/// Run `code` at `pc` on `h`, one step per word.
fn run_at(h: &Harness, pc: u64, code: &[u32]) {
    h.write_program(pc, code);
    h.cpu.set_pc(pc);
    h.steps(code.len());
}

mod fcma;
mod flagm;
pub(super) mod fp16;
mod frintts;
mod i8mm;
mod jscvt;
mod rcpc;
mod rdm_dot;
mod sb_dpb;
mod sha512_sha3;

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
        sha3reg(0, 0, 1, 2),
        sha2reg(0, 0, 1),
        sha3reg(4, 0, 1, 2),
        sha2reg(2, 0, 1),
        sha512_3(0, 0, 1, 2),
        sha512su0(0, 1),
        sha512_3(3, 0, 1, 2),
        four(false, 0, 1, 2, 3),
        xar(0, 1, 2, 3),
        0x2e42_8420,
        0x7e83_8c41,
        0x2f52_d820,
        0x7f42_d020,
        0x0e82_9420,
        0x6f92_e020,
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
fn id_aa64isar0_reports_sha1_and_sha256() {
    let isar0 = Config::max().features.id_aa64isar0();
    assert_eq!((isar0 >> 8) & 0xf, 1, "SHA1");
    assert_eq!((isar0 >> 12) & 0xf, 2, "SHA2: SHA-256 and SHA-512");
    assert_eq!((isar0 >> 32) & 0xf, 1, "SHA3");
    let mut only = Features::NONE;
    only.sha256 = true;
    assert_eq!((only.id_aa64isar0() >> 12) & 0xf, 1);
    only.sha256 = false;
    only.sha512 = true;
    assert_eq!(only.id_aa64isar0(), 0, "no encoding for SHA-512 alone");
    assert_eq!(Config::neoverse_n1().features.id_aa64isar0() & 0xfff0, 0);
}

/// A feature an ID field can only report beside another never appears
/// without it on a part a guest can be given, so every part's ID registers
/// describe exactly what it decodes.
#[test]
fn no_named_part_has_a_feature_its_id_registers_cannot_report() {
    for (name, build) in Config::PARTS {
        let f = build().features;
        assert!(!f.pmull || f.aes, "{name}: PMULL without AES");
        assert!(!f.sha512 || f.sha256, "{name}: SHA-512 without SHA-256");
        assert!(!f.sha256 || f.sha1, "{name}: SHA-256 without SHA-1");
        assert!(!f.lrcpc2 || f.lrcpc, "{name}: LRCPC2 without LRCPC");
        assert!(!f.flagm2 || f.flagm, "{name}: FlagM2 without FlagM");
        assert!(!f.fhm || f.fp16, "{name}: FHM without FP16");
        let simd_ext =
            f.aes || f.sha1 || f.rdm || f.dotprod || f.fcma || f.i8mm || f.fp16 || f.bf16;
        assert!(
            !simd_ext || f.advsimd,
            "{name}: a SIMD extension without SIMD"
        );
    }
}

/// Every engine runs a loop of extension instructions to the interpreter's
/// state. The lifter ends a block in front of each (`lift`'s module
/// documentation), so this is the test that the hand-over is exact: the
/// general registers, the vector registers the crypto rows wrote, the flags
/// `CFINV` flipped, the memory `STLUR` wrote, and the cycle count, in
/// chunks of every size.
#[test]
fn every_engine_agrees_with_the_interpreter_on_extension_code() {
    let program = [
        0x9100_0421u32, // add x1, x1, #1
        0x4e28_4820,    // aese v0.16b, v1.16b
        0x4e28_6800,    // aesmc v0.16b, v0.16b
        0x8b01_0042,    // add x2, x2, x1
        0x5e00_4062,    // sha256h q2, q3, v0.4s
        0x0ee2_e004,    // pmull v4.1q, v0.1d, v2.1d
        0x9e66_0083,    // fmov x3, d4
        0xca03_0084,    // eor x4, x4, x3
        0xd500_401f,    // cfinv
        0x9a87_24e7,    // cinc x7, x7, lo
        0xf8bf_c0c5,    // ldapr x5, [x6]
        0x8b04_00a5,    // add x5, x5, x4
        0xd900_00c5,    // stlur x5, [x6]
        0x17ff_fff3,    // b 0
    ];
    const TICKS: u64 = 3000;
    let build = |engine: &str| {
        let props = Props::new().with("cpu", "max").with("engine", engine);
        let cpu = Cpu::from_props(&props).expect("the max part");
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        cpu.attach_space(Arc::new(space));
        for (i, word) in program.iter().enumerate() {
            for (b, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(4 * i as u64 + b as u64, *byte)
                    .expect("in range");
            }
        }
        let mut regs = cpu.sysregs();
        regs.cpacr = 3 << 20;
        cpu.set_sysregs(regs);
        cpu.set_x(6, 0x8000);
        cpu.set_v(1, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
        cpu.set_v(3, 0x1234_5678_9abc_def0_0fed_cba9_8765_4321);
        (cpu, ram)
    };
    let state = |cpu: &Cpu, ram: &RamStore| {
        let v: Vec<u128> = (0..5).map(|i| cpu.v(i)).collect();
        let mem = (0..8).fold(0u64, |acc, i| {
            acc | (u64::from(ram.read_u8(0x8000 + i).expect("in range")) << (8 * i))
        });
        (observed(cpu), v, cpu.sysregs().nzcv, mem)
    };
    let (stepped, ram) = build("interp");
    drive_by_step(&stepped, TICKS);
    assert!(stepped.x(1) > 50, "the loop went round: {}", stepped.x(1));
    let want = state(&stepped, &ram);
    for engine in engines() {
        for chunk in [TICKS, 97, 5] {
            let (run, ram) = build(engine);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(state(&run, &ram), want, "{engine}, {chunk} ticks at a time");
        }
    }
}

/// The Neoverse N1 Technical Reference Manual's reset values for the two
/// registers, in its configuration without the cryptographic unit.
#[test]
fn neoverse_n1_reports_its_trm_isar_values() {
    let n1 = Config::neoverse_n1();
    assert_eq!(n1.id_aa64isar0(), 0x0000_1000_1021_0000);
    assert_eq!(n1.id_aa64isar1(), 0x0000_0000_0010_0001);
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
///
/// The offsets are below ten on purpose: the base disassembler prints an
/// immediate of ten or more in hex (`#0xf`) where `llvm-mc` prints decimal,
/// for every load and store alike, and the extension rows in base formats
/// inherit that.
const LLVM: &[(u32, &str)] = &[
    (0x4e28_4820, "aese\tv0.16b, v1.16b"),
    (0x4e28_5862, "aesd\tv2.16b, v3.16b"),
    (0x4e28_68a4, "aesmc\tv4.16b, v5.16b"),
    (0x4e28_7be6, "aesimc\tv6.16b, v31.16b"),
    (0x0e22_e020, "pmull\tv0.8h, v1.8b, v2.8b"),
    (0x4e22_e020, "pmull2\tv0.8h, v1.16b, v2.16b"),
    (0x0ee2_e020, "pmull\tv0.1q, v1.1d, v2.1d"),
    (0x4ee2_e020, "pmull2\tv0.1q, v1.2d, v2.2d"),
    (0x5e02_0020, "sha1c\tq0, s1, v2.4s"),
    (0x5e03_1041, "sha1p\tq1, s2, v3.4s"),
    (0x5e04_2062, "sha1m\tq2, s3, v4.4s"),
    (0x5e05_3083, "sha1su0\tv3.4s, v4.4s, v5.4s"),
    (0x5e06_40a4, "sha256h\tq4, q5, v6.4s"),
    (0x5e07_50c5, "sha256h2\tq5, q6, v7.4s"),
    (0x5e08_60e6, "sha256su1\tv6.4s, v7.4s, v8.4s"),
    (0x5e28_0907, "sha1h\ts7, s8"),
    (0x5e28_1928, "sha1su1\tv8.4s, v9.4s"),
    (0x5e28_2949, "sha256su0\tv9.4s, v10.4s"),
    (0xce62_8020, "sha512h\tq0, q1, v2.2d"),
    (0xce63_8441, "sha512h2\tq1, q2, v3.2d"),
    (0xce64_8862, "sha512su1\tv2.2d, v3.2d, v4.2d"),
    (0xcec0_8083, "sha512su0\tv3.2d, v4.2d"),
    (0xce66_8ca4, "rax1\tv4.2d, v5.2d, v6.2d"),
    (0xce02_18a1, "eor3\tv1.16b, v5.16b, v2.16b, v6.16b"),
    (0xce23_38e2, "bcax\tv2.16b, v7.16b, v3.16b, v14.16b"),
    (0xce84_2c83, "xar\tv3.2d, v4.2d, v4.2d, #11"),
    (0x2e42_8420, "sqrdmlah\tv0.4h, v1.4h, v2.4h"),
    (0x6e83_8c41, "sqrdmlsh\tv1.4s, v2.4s, v3.4s"),
    (0x7e42_8420, "sqrdmlah\th0, h1, h2"),
    (0x7e83_8c41, "sqrdmlsh\ts1, s2, s3"),
    (0x2f52_d820, "sqrdmlah\tv0.4h, v1.4h, v2.h[5]"),
    (0x6f93_f041, "sqrdmlsh\tv1.4s, v2.4s, v19.s[0]"),
    (0x7f42_d020, "sqrdmlah\th0, h1, v2.h[0]"),
    (0x7fa3_f841, "sqrdmlsh\ts1, s2, v3.s[3]"),
    (0x0e82_9420, "sdot\tv0.2s, v1.8b, v2.8b"),
    (0x4e82_9420, "sdot\tv0.4s, v1.16b, v2.16b"),
    (0x2e82_9420, "udot\tv0.2s, v1.8b, v2.8b"),
    (0x0f82_e020, "sdot\tv0.2s, v1.8b, v2.4b[0]"),
    (0x4fa2_e820, "sdot\tv0.4s, v1.16b, v2.4b[3]"),
    (0x6f92_e020, "udot\tv0.4s, v1.16b, v18.4b[0]"),
    (0x38bf_c020, "ldaprb\tw0, [x1]"),
    (0x78bf_c3e1, "ldaprh\tw1, [sp]"),
    (0xb8bf_c062, "ldapr\tw2, [x3]"),
    (0xf8bf_c083, "ldapr\tx3, [x4]"),
    (0x1900_7020, "stlurb\tw0, [x1, #7]"),
    (0x195f_f3e1, "ldapurb\tw1, [sp, #-1]"),
    (0x1980_0062, "ldapursb\tx2, [x3]"),
    (0x19c0_0083, "ldapursb\tw3, [x4]"),
    (0x591f_d0a4, "stlurh\tw4, [x5, #-3]"),
    (0x5940_0000, "ldapurh\tw0, [x0]"),
    (0x5980_00c5, "ldapursh\tx5, [x6]"),
    (0x59c0_00e6, "ldapursh\tw6, [x7]"),
    (0x9900_7107, "stlur\tw7, [x8, #7]"),
    (0x9940_0128, "ldapur\tw8, [x9]"),
    (0x9980_0149, "ldapursw\tx9, [x10]"),
    (0xd900_716a, "stlur\tx10, [x11, #7]"),
    (0xd940_018b, "ldapur\tx11, [x12]"),
    (0xd500_401f, "cfinv"),
    (0xd500_403f, "xaflag"),
    (0xd500_405f, "axflag"),
    (0xba1f_8425, "rmif\tx1, #63, #5"),
    (0x3a00_092d, "setf8\tw9"),
    (0x3a00_494d, "setf16\tw10"),
    (0xd503_30ff, "sb"),
    (0xd50b_7c20, "dc\tcvap, x0"),
    (0x1e7e_0041, "fjcvtzs\tw1, d2"),
    (0x1e28_4062, "frint32z\ts2, s3"),
    (0x1e68_c083, "frint32x\td3, d4"),
    (0x1e29_40a4, "frint64z\ts4, s5"),
    (0x1e69_c0c5, "frint64x\td5, d6"),
    (0x0e21_e8e6, "frint32z\tv6.2s, v7.2s"),
    (0x6e61_e907, "frint32x\tv7.2d, v8.2d"),
    (0x4e21_f928, "frint64z\tv8.4s, v9.4s"),
    (0x2e21_f800, "frint64x\tv0.2s, v0.2s"),
    (0x6ec0_c420, "fcmla\tv0.2d, v1.2d, v0.2d, #0"),
    (0x2e82_d441, "fcmla\tv1.2s, v2.2s, v2.2s, #180"),
    (0x6ec3_f462, "fcadd\tv2.2d, v3.2d, v3.2d, #270"),
    (0x6e85_f4a4, "fcadd\tv4.4s, v5.4s, v5.4s, #270"),
    (0x6f87_1a00, "fcmla\tv0.4s, v16.4s, v7.s[1], #0"),
    (0x6f82_50c1, "fcmla\tv1.4s, v6.4s, v2.s[0], #180"),
    (0x4e82_a420, "smmla\tv0.4s, v1.16b, v2.16b"),
    (0x6e82_a420, "ummla\tv0.4s, v1.16b, v2.16b"),
    (0x4e82_ac20, "usmmla\tv0.4s, v1.16b, v2.16b"),
    (0x0e82_9c20, "usdot\tv0.2s, v1.8b, v2.8b"),
    (0x4e82_9c20, "usdot\tv0.4s, v1.16b, v2.16b"),
    (0x4fa2_f820, "usdot\tv0.4s, v1.16b, v2.4b[3]"),
    (0x0fa2_f020, "usdot\tv0.2s, v1.8b, v2.4b[1]"),
    (0x4f22_f820, "sudot\tv0.4s, v1.16b, v2.4b[3]"),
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
                .chain(fp16::LLVM_HALF)
                .any(|(w, _)| isa::decode(*w, Features::ALL).is_some_and(|r| r.op == row.op)),
            "{:?} has no disassembly case",
            row.op
        );
    }
}
