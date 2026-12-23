//! The Armv8 AArch32 CRC32 instructions and Cryptographic Extension
//! (rsemu/rsemu#330), driven through the instructions against the public
//! standards' vectors: the CRC-32 and CRC-32C check values of `"123456789"`,
//! FIPS 197 appendix C.1, FIPS 180-4's `"abc"` digests. Encodings come from
//! `llvm-mc -triple=armv8a` / `thumbv8a` `-mattr=+crc,+crypto,+neon
//! -show-encoding`.

use super::*;

/// A core in User mode at the program, past its reset.
fn started(cfg: Config, program: &[u8]) -> Arm {
    let cpu = Machine::new(cfg, &image(program), true).cpu;
    cpu.enter_user_mode();
    cpu.set_pc(START);
    cpu
}

/// Feed `data` through byte, halfword and word steps, as a real routine
/// does: words while they last, then a halfword, then a byte.
fn crc_through_the_instructions(cfg: Config, castagnoli: bool, t32: bool, data: &[u8]) -> u32 {
    // crc32{b,h,w} r0, r0, r1 and the Castagnoli three.
    let program = if t32 {
        let c = if castagnoli { 0xfad0 } else { 0xfac0 };
        thumb(&[c, 0xf081, c, 0xf091, c, 0xf0a1])
    } else {
        let c = if castagnoli { 0x200 } else { 0 };
        arm(&[0xe100_0041 | c, 0xe120_0041 | c, 0xe140_0041 | c])
    };
    let cpu = started(cfg, &program);
    let base = if t32 {
        cpu.step();
        cpu.step();
        cpu.pc()
    } else {
        START
    };
    let state = cpu.cpsr();
    cpu.set_reg(0, u32::MAX);
    let mut rest = data;
    while !rest.is_empty() {
        let size = match rest.len() {
            4.. => 2u32,
            2 | 3 => 1,
            _ => 0,
        };
        let (now, later) = rest.split_at(1 << size);
        let mut value = [0u8; 4];
        value[..now.len()].copy_from_slice(now);
        // Whatever lies above the element must be ignored.
        cpu.set_reg(
            1,
            u32::from_le_bytes(value) | (0xa5a5_a500u32 << (8 * now.len() - 8) << 8),
        );
        cpu.set_cpsr(state);
        cpu.set_pc(base + 4 * size);
        cpu.step();
        rest = later;
    }
    !cpu.reg(0)
}

#[test]
fn crc32_and_crc32c_reach_their_check_values_in_both_instruction_sets() {
    for t32 in [false, true] {
        for len in [9, 8, 7, 6, 5] {
            let data = &b"123456789"[..len];
            let reference = |poly: u32| {
                !data.iter().fold(u32::MAX, |crc, b| {
                    (0..8).fold(crc ^ u32::from(*b), |c, _| {
                        (c >> 1) ^ (poly & (c & 1).wrapping_neg())
                    })
                })
            };
            let run = |c| crc_through_the_instructions(Config::CORTEX_A53_A32, c, t32, data);
            assert_eq!(run(false), reference(0xedb8_8320), "crc32 t32={t32} {len}");
            assert_eq!(run(true), reference(0x82f6_3b78), "crc32c t32={t32} {len}");
        }
        // The catalogue's check values for the two polynomials.
        let run = |c| crc_through_the_instructions(Config::CORTEX_A53_A32, c, t32, b"123456789");
        assert_eq!(run(false), 0xcbf4_3926);
        assert_eq!(run(true), 0xe306_9283);
    }
}

#[test]
fn crc32_is_armv8s_and_its_unpredictable_forms_are_undefined() {
    // An Armv7 part and an ARMv6 one leave the encoding undefined.
    for cfg in [
        Config::CORTEX_A9,
        Config::ARM1176JZFS,
        Config::ARM926EJS_MMU,
    ] {
        let cpu = started(cfg, &arm(&[0xe102_1043])); // crc32b r1,r2,r3
        cpu.step();
        assert_eq!(cpu.mode(), Mode::UNDEFINED, "{:?}", cfg.system);
    }
    let words = [
        0xe162_1043u32, // sz = 0b11
        0xe102_f043,    // Rd = PC
        0xe10f_1043,    // Rn = PC
        0xe102_104f,    // Rm = PC
    ];
    let cpu = started(Config::CORTEX_A53_A32, &arm(&words));
    for (i, word) in words.into_iter().enumerate() {
        cpu.enter_user_mode();
        cpu.set_pc(START + 4 * i as u32);
        cpu.step();
        assert_eq!(cpu.mode(), Mode::UNDEFINED, "{word:08x}");
    }
    let halves = [
        [0xfac2u16, 0xf1b3], // sz = 0b11
        [0xfac2, 0xff83],    // Rd = PC
        [0xfacf, 0xf183],    // Rn = PC
        [0xfac2, 0xf18f],    // Rm = PC
    ];
    for pair in halves {
        let cpu = started(Config::CORTEX_A53_A32, &thumb(&pair));
        for _ in 0..3 {
            cpu.step();
        }
        assert_eq!(cpu.mode(), Mode::UNDEFINED, "{pair:04x?}");
    }
    // A condition that fails skips it, like any other A32 instruction.
    let cpu = started(Config::CORTEX_A53_A32, &arm(&[0x0102_1043])); // crc32beq r1,r2,r3
    cpu.set_cpsr(cpu.cpsr() & 0x0fff_ffff);
    cpu.set_reg(1, 7);
    cpu.set_reg(3, 1);
    cpu.step();
    assert_eq!(cpu.reg(1), 7);
}

#[test]
fn every_a53_preset_reports_crc32_and_none_reports_crypto_unasked() {
    // mrc p15,0,r0,c0,c2,5
    let isar5 = |cpu: &Arm| {
        cpu.run_budget(100);
        cpu.reg(0)
    };
    let read = arm(&[0xee10_0fb2, 0xeaff_fffe]);
    let plain = Machine::new(Config::CORTEX_A53_A32, &image(&read), true).cpu;
    assert_eq!(isar5(&plain), 0x0001_0000);
    let f = plain.features();
    assert!(f.crc32 && !f.advsimd && !f.aes && !f.pmull && !f.sha1 && !f.sha2);
    assert_eq!(f.id_isar5(), 0x0001_0000);
    assert!(plain.with_crypto(true).is_err(), "no vector unit to extend");

    for cfg in [Config::CORTEX_A9, Config::ARM1176JZFS] {
        let cpu = Machine::new(cfg, &image(&read), true).cpu;
        assert_eq!(cpu.features(), Features::default());
        assert!(cpu.with_crypto(true).is_err());
    }
    assert_eq!(
        Machine::new(Config::CORTEX_A9, &image(&read), true)
            .cpu
            .features()
            .id_isar5(),
        0
    );
}

#[cfg(feature = "cpu-arm-aprofile-neon")]
mod extension {
    use super::*;
    use crate::crypto::tests::{block, expand_key_128};

    /// `op q0, q1, q2` (or `op q0, q2`; `vmull.p64 q0, d2, d4`), one slot each.
    const OPS: [u32; 15] = [
        0xf3b0_0304, // aese.8 q0, q2
        0xf3b0_0344, // aesd.8 q0, q2
        0xf3b0_0384, // aesmc.8 q0, q2
        0xf3b0_03c4, // aesimc.8 q0, q2
        0xf202_0c44, // sha1c.32 q0, q1, q2
        0xf212_0c44, // sha1p.32 q0, q1, q2
        0xf222_0c44, // sha1m.32 q0, q1, q2
        0xf3b9_02c4, // sha1h.32 q0, q2
        0xf232_0c44, // sha1su0.32 q0, q1, q2
        0xf3ba_0384, // sha1su1.32 q0, q2
        0xf302_0c44, // sha256h.32 q0, q1, q2
        0xf312_0c44, // sha256h2.32 q0, q1, q2
        0xf3ba_03c4, // sha256su0.32 q0, q2
        0xf322_0c44, // sha256su1.32 q0, q1, q2
        0xf2a2_0e04, // vmull.p64 q0, d2, d4
    ];
    const AESE: usize = 0;
    const AESD: usize = 1;
    const AESMC: usize = 2;
    const AESIMC: usize = 3;
    const SHA1C: usize = 4;
    const SHA1H: usize = 7;
    const SHA1SU0: usize = 8;
    const SHA1SU1: usize = 9;
    const SHA256H: usize = 10;
    const SHA256H2: usize = 11;
    const SHA256SU0: usize = 12;
    const SHA256SU1: usize = 13;
    const PMULL: usize = 14;

    /// The SIMD part with the extension, in User mode with the unit on.
    fn crypto_core(program: &[u8]) -> Arm {
        let cpu = Machine::new(Config::CORTEX_A53_A32_SIMD, &image(program), true)
            .cpu
            .with_crypto(true)
            .expect("the SIMD part can have it");
        cpu.enter_user_mode();
        cpu.set_pc(START);
        cpu
    }

    /// Runs one of [`OPS`] at a time on chosen register values.
    struct Rig(Arm);

    impl Rig {
        fn new() -> Rig {
            Rig(crypto_core(&arm(&OPS)))
        }

        fn op(&self, slot: usize, d: u128, n: u128, m: u128) -> u128 {
            let cpu = &self.0;
            let mut v = cpu.vfp().unwrap();
            for (q, x) in [d, n, m].into_iter().enumerate() {
                v.set_d(2 * q as u8, x as u64);
                v.set_d(2 * q as u8 + 1, (x >> 64) as u64);
            }
            let before = v;
            cpu.set_vfp(v);
            cpu.set_pc(START + 4 * slot as u32);
            cpu.step();
            assert_eq!(cpu.mode(), Mode::USER, "slot {slot}");
            let after = cpu.vfp().unwrap();
            let q0 = u128::from(after.d(0)) | (u128::from(after.d(1)) << 64);
            // Nothing but Q0 moves: no flags, no other register.
            let mut expected = before;
            expected.set_d(0, after.d(0));
            expected.set_d(1, after.d(1));
            assert_eq!(after, expected, "slot {slot}");
            q0
        }
    }

    fn words4(w: [u32; 4]) -> u128 {
        w.iter()
            .enumerate()
            .fold(0, |acc, (e, x)| acc | (u128::from(*x) << (32 * e)))
    }

    fn add4(a: u128, b: [u32; 4]) -> u128 {
        words4(core::array::from_fn(|e| {
            ((a >> (32 * e)) as u32).wrapping_add(b[e])
        }))
    }

    /// The one padded block of `"abc"`, as four registers of big-endian
    /// message words.
    fn abc_block() -> [u128; 4] {
        let mut w = [0u32; 16];
        w[0] = 0x6162_6380;
        w[15] = 0x18;
        core::array::from_fn(|g| words4([w[4 * g], w[4 * g + 1], w[4 * g + 2], w[4 * g + 3]]))
    }

    /// FIPS 197 appendix C.1 both ways, in the order a guest's AES-128 runs
    /// it: `AESE`+`AESMC` nine times, `AESE` and a last key; then the
    /// equivalent inverse cipher with `AESD`+`AESIMC` over keys `AESIMC`
    /// itself prepared.
    #[test]
    fn aes_128_encrypts_and_decrypts_fips_197_c1() {
        let rig = Rig::new();
        let rk = expand_key_128(block("000102030405060708090a0b0c0d0e0f"));
        let plain = block("00112233445566778899aabbccddeeff");
        let mut s = plain;
        for k in &rk[..9] {
            s = rig.op(AESE, s, 0, *k);
            s = rig.op(AESMC, 0, 0, s);
        }
        s = rig.op(AESE, s, 0, rk[9]) ^ rk[10];
        assert_eq!(s, block("69c4e0d86a7b0430d8cdb78070b4c55a"));

        let mut dk = [0u128; 11];
        dk[0] = rk[10];
        dk[10] = rk[0];
        for i in 1..10 {
            dk[i] = rig.op(AESIMC, 0, 0, rk[10 - i]);
        }
        for k in &dk[..9] {
            s = rig.op(AESD, s, 0, *k);
            s = rig.op(AESIMC, 0, 0, s);
        }
        s = rig.op(AESD, s, 0, dk[9]) ^ dk[10];
        assert_eq!(s, plain);
    }

    /// FIPS 180-4 appendix A.1: SHA-1 of `"abc"`, one compression.
    #[test]
    fn sha1_compresses_fips_180_4s_abc_through_the_instructions() {
        let rig = Rig::new();
        let mut w = abc_block().to_vec();
        for g in 4..20 {
            let t = rig.op(SHA1SU0, w[g - 4], w[g - 3], w[g - 2]);
            w.push(rig.op(SHA1SU1, t, 0, w[g - 1]));
        }
        let h0 = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        let e0 = 0xc3d2_e1f0u32;
        let (mut abcd, mut e) = (words4(h0), u128::from(e0));
        for (g, w) in w.iter().enumerate() {
            // SHA1C, SHA1P, SHA1M are consecutive slots.
            let (k, f) = match g / 5 {
                0 => (0x5a82_7999u32, 0),
                1 => (0x6ed9_eba1, 1),
                2 => (0x8f1b_bcdc, 2),
                _ => (0xca62_c1d6, 1),
            };
            // Junk above the scalar operands: SHA1H reads one word of Qm,
            // and the hashes one word of Qn.
            let next = rig.op(SHA1H, u128::MAX, u128::MAX, abcd | (0x1234 << 64));
            assert_eq!(next >> 32, 0, "SHA1H writes the whole register");
            abcd = rig.op(SHA1C + f, abcd, e | (0xdead_beef << 32), add4(*w, [k; 4]));
            e = next;
        }
        assert_eq!(
            add4(abcd, h0),
            words4([0xa999_3e36, 0x4706_816a, 0xba3e_2571, 0x7850_c26c])
        );
        assert_eq!((e as u32).wrapping_add(e0), 0x9cd0_d89d);
    }

    /// FIPS 180-4 4.2.2, the SHA-256 constants.
    const K256: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// FIPS 180-4 appendix B.1: SHA-256 of `"abc"`, one compression.
    #[test]
    fn sha256_compresses_fips_180_4s_abc_through_the_instructions() {
        let rig = Rig::new();
        let mut w = abc_block().to_vec();
        for g in 4..16 {
            let t = rig.op(SHA256SU0, w[g - 4], 0, w[g - 3]);
            w.push(rig.op(SHA256SU1, t, w[g - 2], w[g - 1]));
        }
        let init = [
            [0x6a09_e667u32, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a],
            [0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19],
        ];
        let (mut abcd, mut efgh) = (words4(init[0]), words4(init[1]));
        for (g, w) in w.iter().enumerate() {
            let wk = add4(*w, core::array::from_fn(|e| K256[4 * g + e]));
            let old = abcd;
            abcd = rig.op(SHA256H, abcd, efgh, wk);
            efgh = rig.op(SHA256H2, efgh, old, wk);
        }
        assert_eq!(
            add4(abcd, init[0]),
            words4([0xba78_16bf, 0x8f01_cfea, 0x4141_40de, 0x5dae_2223])
        );
        assert_eq!(
            add4(efgh, init[1]),
            words4([0xb003_61a3, 0x9617_7a9c, 0xb410_ff61, 0xf200_15ad])
        );
    }

    /// `VMULL.P64` against the shift-and-xor definition, and two products
    /// that can be checked by eye.
    #[test]
    fn vmull_p64_is_the_carry_less_product_of_two_d_registers() {
        let rig = Rig::new();
        let slow = |a: u64, b: u64| {
            (0..64)
                .filter(|i| b >> i & 1 != 0)
                .fold(0u128, |acc, i| acc ^ (u128::from(a) << i))
        };
        // The upper halves of the source Q registers take no part.
        let mul = |a: u64, b: u64| {
            rig.op(
                PMULL,
                u128::MAX,
                u128::from(a) | (0x1111 << 64),
                u128::from(b) | (0x2222 << 64),
            )
        };
        // (x + 1)^2 = x^2 + 1, and all-ones squared spreads to every other bit.
        assert_eq!(mul(3, 3), 5);
        assert_eq!(mul(u64::MAX, u64::MAX), u128::MAX / 3);
        // GHASH's reduction constant times x^63.
        assert_eq!(mul(0x87, 1 << 63), 0x87 << 63);
        let mut x = 0x0123_4567_89ab_cdefu64;
        for _ in 0..64 {
            x = x
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            let y = x.rotate_left(29) ^ 0x9e37_79b9_7f4a_7c15;
            assert_eq!(mul(x, y), slow(x, y), "{x:016x} * {y:016x}");
        }
    }

    /// One straight line through every instruction with high and aliased
    /// registers, in A32 and in T32: the two encodings must agree, and the
    /// A32 side is pinned by the tests above.
    #[test]
    fn t32_executes_what_a32_does() {
        let a32 = arm(&[
            0xf3f0_0322, // aese.8 q8, q9
            0xf3f0_03a0, // aesmc.8 q8, q8
            0xf3f0_4362, // aesd.8 q10, q9
            0xf3f0_63e4, // aesimc.8 q11, q10
            0xf3f9_82e0, // sha1h.32 q12, q8
            0xf248_0ce2, // sha1c.32 q8, q12, q9
            0xf250_2ce4, // sha1p.32 q9, q8, q10
            0xf262_4ce6, // sha1m.32 q10, q9, q11
            0xf274_6ce0, // sha1su0.32 q11, q10, q8
            0xf3fa_83a6, // sha1su1.32 q12, q11
            0xf348_ace0, // sha256h.32 q13, q12, q8
            0xf35a_cce2, // sha256h2.32 q14, q13, q9
            0xf3fa_e3ec, // sha256su0.32 q15, q14
            0xf32e_0cea, // sha256su1.32 q0, q15, q13
            0xf2af_2ea1, // vmull.p64 q1, d31, d17
            0xf2a0_4e02, // vmull.p64 q2, d0, d2
            0xe102_1043, // crc32b r1, r2, r3
            0xe121_2243, // crc32ch r2, r1, r3
            0xe142_3041, // crc32w r3, r2, r1
            0xe143_4242, // crc32cw r4, r3, r2
            0xe124_5043, // crc32h r5, r4, r3
            0xe105_6244, // crc32cb r6, r5, r4
        ]);
        let t32 = thumb(&[
            0xfff0, 0x0322, 0xfff0, 0x03a0, 0xfff0, 0x4362, 0xfff0, 0x63e4, 0xfff9, 0x82e0, 0xef48,
            0x0ce2, 0xef50, 0x2ce4, 0xef62, 0x4ce6, 0xef74, 0x6ce0, 0xfffa, 0x83a6, 0xff48, 0xace0,
            0xff5a, 0xcce2, 0xfffa, 0xe3ec, 0xff2e, 0x0cea, 0xefaf, 0x2ea1, 0xefa0, 0x4e02, 0xfac2,
            0xf183, 0xfad1, 0xf293, 0xfac2, 0xf3a1, 0xfad3, 0xf4a2, 0xfac4, 0xf593, 0xfad5, 0xf684,
        ]);
        let run = |program: &[u8], veneer: usize| {
            let cpu = crypto_core(program);
            let mut v = cpu.vfp().unwrap();
            let mut x = 0x243f_6a88_85a3_08d3u64;
            for d in 0..32 {
                x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(d + 1);
                v.set_d(d as u8, x.rotate_left(17));
            }
            cpu.set_vfp(v);
            for r in 1..7 {
                cpu.set_reg(r, 0x9e37_79b9u32.wrapping_mul(u32::from(r)));
            }
            for _ in 0..veneer + 22 {
                cpu.step();
            }
            assert_eq!(cpu.mode(), Mode::USER);
            let regs: [u32; 6] = core::array::from_fn(|r| cpu.reg(r as u8 + 1));
            (cpu.vfp().unwrap(), regs)
        };
        let (a, t) = (run(&a32, 0), run(&t32, 2));
        assert_eq!(a, t);
        // And it did something: every destination moved.
        let idle = crypto_core(&a32).vfp().unwrap();
        assert_ne!(a.0, idle);
    }

    /// The part the Raspberry Pi machines name has the vector unit and the
    /// CRCs but not the extension: its instructions are undefined there and
    /// `ID_ISAR5` says so.
    #[test]
    fn the_simd_preset_alone_has_no_cryptographic_extension() {
        let mut program = OPS.to_vec();
        program.push(0xee10_0fb2); // mrc p15,0,r0,c0,c2,5
        let bare = Machine::new(Config::CORTEX_A53_A32_SIMD, &image(&arm(&program)), true).cpu;
        let f = bare.features();
        assert!(f.advsimd && f.crc32 && !f.aes && !f.pmull && !f.sha1 && !f.sha2);
        for (i, word) in OPS.into_iter().enumerate() {
            bare.enter_user_mode();
            bare.set_pc(START + 4 * i as u32);
            let before = bare.vfp().unwrap();
            bare.step();
            assert_eq!(bare.mode(), Mode::UNDEFINED, "{word:08x}");
            assert_eq!(bare.vfp().unwrap(), before);
        }
        bare.set_pc(START + 4 * OPS.len() as u32);
        bare.step();
        assert_eq!(bare.reg(0), 0x0001_0000);

        let with = crypto_core(&arm(&program));
        let f = with.features();
        assert!(f.advsimd && f.crc32 && f.aes && f.pmull && f.sha1 && f.sha2);
        assert_eq!(f.id_isar5(), 0x0001_1120);
        with.set_cpsr((with.cpsr() & !0x1f) | 0x13);
        with.set_pc(START + 4 * OPS.len() as u32);
        with.step();
        assert_eq!(with.reg(0), 0x0001_1120);
        // Asked for and then declined again.
        let without = with.with_crypto(false).unwrap();
        assert_eq!(without.features().id_isar5(), 0x0001_0000);
    }

    /// CP10/CP11 access and `FPEXC.EN` gate these exactly as they gate the
    /// rest of Advanced SIMD.
    #[test]
    fn the_extension_obeys_the_advanced_simd_access_controls() {
        let cpu = crypto_core(&arm(&OPS));
        for (i, word) in OPS.into_iter().enumerate() {
            for cpacr in [0, 0x0050_0000, 0x8030_0000, 0x80f0_0000, 0x40f0_0000] {
                cpu.enter_user_mode();
                cpu.set_pc(START + 4 * i as u32);
                cpu.cp15v7().unwrap().set_cpacr(cpacr);
                let before = cpu.vfp().unwrap();
                cpu.step();
                assert_eq!(cpu.mode(), Mode::UNDEFINED, "{word:08x} {cpacr:08x}");
                assert_eq!(cpu.vfp().unwrap(), before);
            }
            cpu.enter_user_mode();
            cpu.set_pc(START + 4 * i as u32);
            let mut v = cpu.vfp().unwrap();
            let enabled = v.fpexc;
            v.fpexc = 0;
            cpu.set_vfp(v);
            cpu.step();
            assert_eq!(cpu.mode(), Mode::UNDEFINED, "{word:08x} FPEXC.EN clear");
            v.fpexc = enabled;
            cpu.set_vfp(v);
        }
    }

    /// DDI 0487 F6.1: a wrong `size`, an odd Q register and a clear `Q` are
    /// UNDEFINED, and so are the neighbouring holes.
    #[test]
    fn reserved_fields_and_odd_q_registers_are_undefined() {
        let words = [
            0xf3b0_1304u32, // aese q<odd d>
            0xf3b0_0305,    // aese odd Qm
            0xf3b4_0304,    // aese size = 01
            0xf3b8_0304,    // aese size = 10
            0xf3bc_03c4,    // aesimc size = 11
            0xf3b4_0344,    // aesd size = 01
            0xf3b8_0384,    // aesmc size = 10
            0xf3b5_02c4,    // sha1h size = 01
            0xf3b1_02c4,    // sha1h size = 00
            0xf3bd_02c4,    // sha1h size = 11
            0xf3b9_0284,    // sha1h's neighbour, B = 01010
            0xf3b9_12c4,    // sha1h odd Qd
            0xf3b9_02c5,    // sha1h odd Qm
            0xf3b6_0384,    // sha1su1 size = 01
            0xf3b2_03c4,    // sha256su0 size = 00
            0xf3ba_1384,    // sha1su1 odd Qd
            0xf3ba_03c5,    // sha256su0 odd Qm
            0xf202_0c04,    // sha1c with Q clear
            0xf232_0c04,    // sha1su0 with Q clear
            0xf302_0c04,    // sha256h with Q clear
            0xf332_0c44,    // U = 1, size = 11
            0xf202_1c44,    // sha1c odd Qd
            0xf203_0c44,    // sha1c odd Qn
            0xf202_0c45,    // sha1c odd Qm
            0xf312_1c44,    // sha256h2 odd Qd
            0xf323_0c44,    // sha256su1 odd Qn
            0xf322_0c45,    // sha256su1 odd Qm
            0xf2a2_1e04,    // vmull.p64 odd Qd
            0xf2b2_0e04,    // vmull size = 11
            0xf3a2_0e04,    // vmull.p64 with U set
            0xf292_0e04,    // vmull.p16
        ];
        let cpu = crypto_core(&arm(&words));
        for (i, word) in words.into_iter().enumerate() {
            cpu.enter_user_mode();
            cpu.set_pc(START + 4 * i as u32);
            let before = cpu.vfp().unwrap();
            cpu.step();
            assert_eq!(cpu.mode(), Mode::UNDEFINED, "{word:08x}");
            assert_eq!(cpu.vfp().unwrap(), before, "{word:08x}");
        }
    }

    #[test]
    fn the_crypto_part_name_is_the_simd_part_with_the_extension() {
        let named = |part: &str| {
            Arm::from_props(&rsemu_core::props::Props::new().with("cpu", part)).unwrap()
        };
        let crypto = named("cortex-a53-a32-crypto");
        assert_eq!(crypto.config().arch, Arch::CORTEX_A53_A32_SIMD);
        assert_eq!(crypto.features().id_isar5(), 0x0001_1120);
        let simd = named("cortex-a53-a32-simd");
        assert_eq!(simd.config().arch, Arch::CORTEX_A53_A32_SIMD);
        assert_eq!(simd.features().id_isar5(), 0x0001_0000);
        assert_eq!(named("cortex-a53-a32").features().id_isar5(), 0x0001_0000);
    }
}
