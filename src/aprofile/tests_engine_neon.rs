//! A32 and Thumb-2 Advanced SIMD in blocks, including the cases that
//! must leave the block for the interpreter before making an access.

use super::*;

const SIMD: Config = Config::CORTEX_A53_A32_SIMD;

/// Whole-register copy. Reload the bases from r4 and r5 each round, so
/// the same loop can be run on different alignments and across a fault.
fn copy_loop(thumb_state: bool, ops: &[u32]) -> Vec<u8> {
    let mut program = arm(&UNIT_ON);
    if thumb_state {
        let mut halves = alloc::vec![
            0x4621, // mov r1, r4
            0x462a, // mov r2, r5
            0x2b20, // cmp r3, #32
            0xbf18, // it ne
            0xf926, 0x023d, // vld1ne.8 {d0-d3}, [r6:256]! (skipped)
        ];
        for &word in ops {
            halves.extend([((word >> 16) as u16 & 0xff) | 0xf900, word as u16]);
        }
        let back = -((halves.len() as i32 + 2) * 2);
        halves.push(0xe000 | ((back >> 1) as u16 & 0x7ff));
        program.extend(thumb(&halves));
    } else {
        let mut words = alloc::vec![
            0xe1a0_1004, // mov r1, r4
            0xe1a0_2005, // mov r2, r5
        ];
        words.extend_from_slice(ops);
        words.push(0xea00_0000 | ((-(words.len() as i32 + 2)) as u32 & 0xff_ffff));
        program.extend(arm(&words));
    }
    let mut bytes = image(&program);
    bytes[0x19000..0x1a000].fill(0);
    with_handlers(&mut bytes);
    bytes
}

fn init(m: &Machine, from: u32, to: u32) {
    seeded(m);
    m.cpu.set_reg(3, 32);
    m.cpu.set_reg(4, from);
    m.cpu.set_reg(5, to);
    m.cpu.set_reg(6, 1);
}

#[test]
fn whole_register_transfers_run_in_blocks_at_every_size_and_cut() {
    let mut ops = Vec::new();
    for size in 0..4 {
        // One to four D registers, ending at D31. No writeback, the
        // register list's size and an offset register. All alignments.
        for (ty, d, align, rm) in [
            (7, 15, 0, 15),
            (10, 14, 2, 3),
            (6, 13, 1, 13),
            (2, 12, 3, 3),
        ] {
            let fields = d << 12 | ty << 8 | size << 6 | align << 4 | rm;
            ops.extend([0xf461_0000 | fields, 0xf442_0000 | fields]);
            // Round the 24-byte advance up to 32 before the next pair.
            if ty == 6 {
                // VLD1/VST1 of one more D with immediate writeback.
                ops.extend([0xf421_070d, 0xf402_070d]);
            }
        }
    }
    for in_thumb in [false, true] {
        let bytes = copy_loop(in_thumb, &ops);
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(SIMD, &bytes, Engine::Interp);
            let target = machine(SIMD, &bytes, engine);
            for m in [&reference, &target] {
                init(m, 0x18fc0, 0x19fc0);
            }
            // JitHost waits for sixteen visits to a PC before compiling.
            compare_with_memory(&reference, &target, 16_000);
            for budget in 1..=72 {
                compare_with_memory(&reference, &target, budget);
            }
            // A short budget can leave a PC on the engine's cold list.
            compare_with_memory(&reference, &target, 140_000);
            let before = target.cpu.jit_stats().unwrap();
            compare_with_memory(&reference, &target, 40_000);
            let after = target.cpu.jit_stats().unwrap();
            assert_eq!(target.cpu.reg(8), 0, "no undefined instruction");
            assert_eq!(target.cpu.reg(9), 0, "no abort");
            assert!(after.retired > before.retired + 1000);
            assert!(
                after.interpreted - before.interpreted < 4,
                "{engine:?} thumb={in_thumb} {before:?} {after:?}"
            );
            assert_translated(&target.cpu, engine);
            assert_inlined(&target.cpu, engine);
        }
    }
}

#[test]
fn unaligned_or_faulting_lists_and_disabled_simd_match_the_interpreter() {
    for in_thumb in [false, true] {
        let bytes = copy_loop(
            in_thumb,
            &[
                0xf421_020f,
                0xf402_020f, // vld1.8 / vst1.8, no alignment hint
                0xf421_023d,
                0xf402_023d, // with :256 and writeback
            ],
        );
        for engine in [Engine::Jit, Engine::JitHost] {
            let (reference, ram_a) = machine_over(SIMD, &bytes, Engine::Interp);
            let (target, ram_b) = machine_over(SIMD, &bytes, engine);
            for m in [&reference, &target] {
                init(m, 0x18fe0, 0x19fe0);
            }
            compare_with_memory(&reference, &target, 8000);
            assert_inlined(&target.cpu, engine);
            for (from, to) in [
                (0x18ffd, 0x19fff),   // unaligned bytes, spanning pages
                (0x18ff4, 0x19ff8),   // word aligned but not :256
                (0x1f_fff0, 0x19000), // abort midway through a load
                (0x18000, 0x1f_fff0), // abort midway through a store
            ] {
                for m in [&reference, &target] {
                    m.cpu.set_reg(4, from);
                    m.cpu.set_reg(5, to);
                }
                let before = target.cpu.reg(9);
                for n in 1..=24 {
                    compare_with_memory(&reference, &target, 3 * n);
                }
                assert!(target.cpu.reg(9) > before);
                let tail = |ram: &RamStore| {
                    let mut buf = [0; 16];
                    ram.read_at(RAM_SIZE - 16, &mut buf).unwrap();
                    buf
                };
                assert_eq!(tail(&ram_a), tail(&ram_b));
            }
            for enabled in [false, true, false, true] {
                for m in [&reference, &target] {
                    m.cpu.set_reg(4, 0x18000);
                    m.cpu.set_reg(5, 0x19000);
                    let mut v = m.cpu.vfp().unwrap();
                    v.fpexc = if enabled { fpexc::EN } else { 0 };
                    m.cpu.set_vfp(v);
                }
                compare(&reference, &target, 64);
                let traps = target.cpu.reg(8);
                compare_with_memory(&reference, &target, 2000);
                assert_eq!(target.cpu.reg(8) == traps, enabled);
            }
        }
    }
}

#[test]
fn byte_lanes_keep_their_order_in_big_endian_ram() {
    let bytes = copy_loop(false, &[0xf421_020f, 0xf402_020f]);
    for engine in [Engine::Jit, Engine::JitHost] {
        for at in [0x18000, 0x19000] {
            let reference = machine(SIMD, &bytes, Engine::Interp);
            let target = machine(SIMD, &bytes, engine);
            for m in [&reference, &target] {
                init(m, 0x18000, 0x19000);
                let ram = Arc::new(RamStore::new(4096));
                ram.write_at(0, &bytes[at..at + 4096]).unwrap();
                let region = Region::ram("be", ram).with_endian(Endian::Big);
                m.space
                    .topology()
                    .map_with_priority(region, at as u64, 1)
                    .unwrap();
            }
            compare_with_memory(&reference, &target, 5000);
            assert_ne!(target.cpu.reg(1), 0);
        }
    }
}

#[test]
fn a_cached_simd_block_obeys_cpacr_even_when_vfp_is_enabled() {
    let bytes = copy_loop(false, &[0xf421_020f, 0xf402_020f]);
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = machine(SIMD, &bytes, Engine::Interp);
        let target = machine(SIMD, &bytes, engine);
        for m in [&reference, &target] {
            init(m, 0x18000, 0x19000);
        }
        compare_with_memory(&reference, &target, 8000);
        assert_inlined(&target.cpu, engine);
        for cpacr in [0x80f0_0000, 0x40f0_0000, 0x0070_0000, 0x00f0_0000] {
            for m in [&reference, &target] {
                m.cpu.cp15v7().unwrap().set_cpacr(cpacr);
            }
            // Let any exception already taken return.
            compare(&reference, &target, 64);
            let before = target.cpu.reg(8);
            compare_with_memory(&reference, &target, 5000);
            assert_eq!(target.cpu.reg(8) == before, cpacr == 0x00f0_0000);
        }
    }
}

/// The core-register transfers share VFP's window. The others encode the
/// A32 U bit at bit 28 of the T32 instruction. Vary the inputs on every
/// trip around the loop, including the sign bits of narrow lanes.
fn register_loop(in_thumb: bool) -> Vec<u8> {
    let ops = [
        0xeeee_1b90, // vdup.8 q15,r1
        0xee81_2bb0, // vdup.16 d17,r2
        0xee83_3b10, // vdup.32 d3,r3
        0xee6f_3bf0, // vmov.8 d31[7],r3
        0xee22_4bb0, // vmov.16 d18[2],r4
        0xeeff_5bf0, // vmov.u8 r5,d31[7]
        0xee7f_6bf0, // vmov.s8 r6,d31[7]
        0xeeb2_7bb0, // vmov.u16 r7,d18[2]
        0xee32_abb0, // vmov.s16 r10,d18[2]
        0xf3c2_2e55, // vmov.i8 q9,#0xa5
        0xf382_1e3a, // vmov.i64 d1,#0xff00ff00ff00ff00
        0xf287_2c1f, // vmov.i32 d2,#0x7fff
        0xf285_6a35, // vmvn.i16 d6,#0x5500
        0xf285_6b15, // vorr.i16 d6,#0x5500
        0xf387_693f, // vbic.i16 d6,#0xff
        0xf201_0112, // vand d0,d1,d2
        0xf213_0111, // vbic d0,d3,d1
        0xf220_2150, // vorr q1,q0,q0
        0xf231_0112, // vorn d0,d1,d2
        0xf342_21fe, // veor q9,q9,q15
        0xf311_0112, // vbsl d0,d1,d2
        0xf321_0112, // vbit d0,d1,d2
        0xf331_0112, // vbif d0,d1,d2
        0xf3bf_0c41, // vdup.8 q0,d1[7]
        0xf3be_2c42, // vdup.16 q1,d2[3]
        0xf3bc_4c43, // vdup.32 q2,d3[1]
    ];
    register_program(in_thumb, &ops)
}

fn register_program(in_thumb: bool, ops: &[u32]) -> Vec<u8> {
    let mut program = arm(&UNIT_ON);
    if in_thumb {
        let mut halves = alloc::vec![0x3101, 0x3203, 0x3305, 0x3407];
        for &word in ops {
            let high = match word >> 24 {
                0xf2 => 0xef00,
                0xf3 => 0xff00,
                _ => 0xee00,
            };
            halves.extend([high | ((word >> 16) as u16 & 0xff), word as u16]);
        }
        halves.extend([
            0x2900, // cmp r1,#0
            0xbf0c, // ite eq
            0xffc0, 0xee50, // vmoveq.i8 q15,#0 (skipped)
            0xeeee, 0x3b90, // vdupne.8 q15,r3
        ]);
        let back = -((halves.len() as i32 + 2) * 2);
        halves.push(0xe000 | ((back >> 1) as u16 & 0x7ff));
        program.extend(thumb(&halves));
    } else {
        let mut words = alloc::vec![0xe291_1001, 0xe282_2003, 0xe283_3005, 0xe284_4007];
        words.extend_from_slice(ops);
        words.extend([0x0eee_4b90, 0x1eee_3b90]); // vdupeq / vdupne
        words.push(0xea00_0000 | ((-(words.len() as i32 + 2)) as u32 & 0xff_ffff));
        program.extend(arm(&words));
    }
    let mut bytes = image(&program);
    with_handlers(&mut bytes);
    bytes
}

#[test]
fn duplicates_lane_moves_and_logical_ops_match_at_every_cut() {
    for in_thumb in [false, true] {
        let bytes = register_loop(in_thumb);
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(SIMD, &bytes, Engine::Interp);
            let target = machine(SIMD, &bytes, engine);
            for m in [&reference, &target] {
                seeded(m);
                for n in 1..=4 {
                    m.cpu.set_reg(n, 0xa55a_ff80 + u32::from(n));
                }
            }
            compare(&reference, &target, 2048);
            let before = target.cpu.jit_stats().unwrap();
            compare(&reference, &target, 10_000);
            let after = target.cpu.jit_stats().unwrap();
            assert_eq!(target.cpu.reg(8), 0, "nothing undefined");
            // A 32-bit Thumb instruction charges two halfword fetches.
            assert!(
                after.retired > before.retired + 5000,
                "{engine:?} thumb={in_thumb} {before:?} {after:?}"
            );
            assert!(
                after.interpreted - before.interpreted < 4,
                "{engine:?} thumb={in_thumb}: {after:?}"
            );
            assert_translated(&target.cpu, engine);
            for i in 0..200 {
                compare(&reference, &target, 1 + i % 39);
            }
        }
    }
}

#[test]
fn packed_arithmetic_shifts_and_extract_match_at_every_cut() {
    for size in 0..4 {
        let bits = 8 << size;
        let mut ops = Vec::new();
        for q in [0, 64] {
            // D0/D2 or Q0/Q1. Mix independent and overlapping destinations.
            let fields = size << 20 | q | 2;
            ops.push(0xf200_0800 | fields); // vadd d0,d0,d2
            ops.push(0xf300_2800 | fields); // vsub d2,d0,d2
            if size < 3 {
                ops.push(0xf300_4810 | fields); // vceq d4,d0,d2
                ops.push(0xf200_6810 | fields); // vtst d6,d0,d2
            }
            // Exercise insert and accumulate with nonzero old lanes.
            for count in [0, 1, bits / 2, bits - 1] {
                let imm = bits + count;
                let fields = ((imm & 63) << 16) | ((imm & 64) << 1) | q | 2;
                for op in [
                    0xf280_8510, // vshl
                    0xf380_a510, // vsli
                    0xf380_c410, // vsri
                    0xf280_e010, // vshr.s
                    0xf380_4010, // vshr.u
                    0xf280_6110, // vsra.s
                    0xf380_8110, // vsra.u
                ] {
                    ops.push(op | fields);
                }
            }
            // Destructive VEXT, including passing from the upper D of
            // Qn into the low D of Qm in the middle of a result word.
            for offset in 0..if q == 0 { 8 } else { 16 } {
                let fields = offset << 8 | q | 2;
                ops.push(0xf2b0_2000 | fields); // d == m
                ops.push(0xf2b0_0000 | fields); // d == n
            }
        }
        for in_thumb in [false, true] {
            let bytes = register_program(in_thumb, &ops);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(SIMD, &bytes, Engine::Interp);
                let target = machine(SIMD, &bytes, engine);
                // JitHost steps the first 16 visits to each PC. Warm
                // even the longest Thumb loop before varying inputs.
                compare(&reference, &target, 16_384);
                let mut seed = 20261230u64;
                for i in 0..8 {
                    let mut v = reference.cpu.vfp().unwrap();
                    for d in &mut v.d {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        *d = seed;
                    }
                    if i == 0 {
                        v.d[..4].copy_from_slice(&[
                            0xff00_0180_807f_ff00,
                            0,
                            0xff00_ff80_0101_0101,
                            u64::MAX,
                        ]);
                    }
                    for m in [&reference, &target] {
                        m.cpu.set_vfp(v);
                    }
                    for budget in 1..=30 {
                        compare(&reference, &target, budget);
                    }
                }
                let before = target.cpu.jit_stats().unwrap();
                compare(&reference, &target, 5000);
                let after = target.cpu.jit_stats().unwrap();
                assert_eq!(target.cpu.reg(8), 0, "nothing undefined");
                assert_translated(&target.cpu, engine);
                assert!(
                    after.interpreted - before.interpreted < 4,
                    "{engine:?} thumb={in_thumb} size={size}: {after:?}"
                );
            }
        }
    }
}

/// The interpreter operates one lane at a time. The IR compares an
/// entire D register at once. Check that a borrow in a low lane never
/// changes a higher one, including across the D halves of Q registers.
#[test]
fn packed_ordering_keeps_signed_unsigned_and_equal_lanes_separate() {
    for size in 0..3 {
        let mut ops = Vec::new();
        for q in [0, 64] {
            // D0 and D2 (or Q0 and Q1), output to D4 through D18.
            for (i, op) in [
                0xf200_0300, // vcgt.s
                0xf300_0300, // vcgt.u
                0xf200_0310, // vcge.s
                0xf300_0310, // vcge.u
                0xf200_0600, // vmax.s
                0xf300_0600, // vmax.u
                0xf200_0610, // vmin.s
                0xf300_0610, // vmin.u
            ]
            .into_iter()
            .enumerate()
            {
                let d = 4 + 2 * i as u32;
                ops.push(op | size << 20 | (d & 16) << 18 | (d & 15) << 12 | q | 2);
            }
            ops.push(0xf300_2602 | size << 20 | q); // vmax.u d2,d0,d2
            ops.push(0xf200_0312 | size << 20 | q); // vcge.s d0,d0,d2
        }
        for in_thumb in [false, true] {
            let bytes = register_program(in_thumb, &ops);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(SIMD, &bytes, Engine::Interp);
                let target = machine(SIMD, &bytes, engine);
                compare(&reference, &target, 4096);
                let mut seed = 0x7bad_f00d_5eed_1111u64;
                for round in 0..24 {
                    let mut v = reference.cpu.vfp().unwrap();
                    for d in &mut v.d {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        *d = seed;
                    }
                    if round == 0 {
                        v.d[..4].copy_from_slice(&[
                            0xff00_7f80_8000_0000,
                            0,
                            0x00ff_8080_7fff_ffff,
                            u64::MAX,
                        ]);
                    } else if round == 1 {
                        v.d.copy_within(0..2, 2);
                    }
                    reference.cpu.set_vfp(v);
                    target.cpu.set_vfp(v);
                    for _ in 0..32 {
                        compare(&reference, &target, 1);
                    }
                }
                // One-tick cuts inside the Thumb IT group require
                // interpreter re-entry. Measure coverage separately,
                // in a continuous run after the randomized cuts.
                let before = target.cpu.jit_stats().unwrap();
                compare(&reference, &target, 8192);
                let after = target.cpu.jit_stats().unwrap();
                assert_eq!(target.cpu.reg(8), 0, "nothing undefined");
                assert_translated(&target.cpu, engine);
                assert!(
                    after.interpreted - before.interpreted < 4,
                    "{engine:?} thumb={in_thumb} size={size}: {before:?} -> {after:?}"
                );
            }
        }
    }
}
