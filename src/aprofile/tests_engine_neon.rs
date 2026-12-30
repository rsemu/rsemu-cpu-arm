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
