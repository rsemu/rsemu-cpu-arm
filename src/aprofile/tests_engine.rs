//! Differential checks on the same RAM, CP15 and program fixtures as
//! tests_derived. The single-step and budgeted interpreter are the oracles.

use super::*;
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

fn machine(image: &[u8], engine: Engine) -> Machine {
    let mut m = Machine::new(Config::ARM1176JZFS, image, true);
    m.cpu = m.cpu.with_engine(engine);
    m
}

fn snapshot(cpu: &Arm) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        cpu.save(&mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

fn restore(cpu: &Arm, bytes: &[u8]) {
    let reader = StateReader::new(bytes).unwrap();
    let migrations = Migrations::new();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &migrations)
        .unwrap();
    cpu.load(&mut chunk.reader()).unwrap();
}

fn compare(a: &Machine, b: &Machine, ticks: u64) {
    assert_eq!(a.cpu.run_budget(ticks), b.cpu.run_budget(ticks));
    assert_eq!(a.cpu.regs(), b.cpu.regs(), "budget {ticks}");
    assert_eq!(a.cpu.cycles(), b.cpu.cycles(), "budget {ticks}");
    assert_eq!(snapshot(&a.cpu), snapshot(&b.cpu), "budget {ticks}");
}

fn assert_translated(cpu: &Arm, engine: Engine) {
    let stats = cpu.jit_stats().unwrap();
    assert!(
        stats.retired > 0 && stats.blocks > 0 && stats.translated > 0,
        "{engine:?}: {stats:?}"
    );
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    if engine == Engine::JitHost {
        assert!(stats.compiled > 0, "{stats:?}");
    }
}

#[test]
fn arm_and_thumb_branches_flags_media_and_snapshot_boundaries() {
    let arm_ops = arm(&[
        0xe281_1001, // add r1,r1,#1
        0xe1b0_2011, // movs r2,r1,lsl r0
        0xe0b0_0001, // adcs r0,r0,r1
        0xe0d3_3062, // sbcs r3,r3,r2,rrx
        0xe6bf_4f31, // rev r4,r1
        0xe6af_5474, // sxtb r5,r4,ror #8
        0xe681_6812, // pkhbt r6,r1,r2,lsl #16
        0xe16f_7f15, // clz r7,r5
        0xe311_0001, // tst r1,#1
        0x1288_8001, // addne r8,r8,#1
        0x0aff_fff4, // beq start
        0xeaff_fff3, // b start
    ]);
    let thumb_ops = thumb(&[
        0x3101, // adds r1,#1
        0x1840, // adds r0,r0,r1
        0x00c2, // lsls r2,r0,#3
        0x404a, // eors r2,r1
        0x0883, // lsrs r3,r0,#2
        0x415c, // adcs r4,r3
        0x46a0, // mov r8,r4
        0x2900, // cmp r1,#0
        0xd1f6, // bne start
        0xe7f5, // b start
    ]);
    for program in [arm_ops, thumb_ops] {
        let bytes = image(&program);
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(&bytes, Engine::Interp);
            let target = machine(&bytes, engine);
            compare(&reference, &target, 4096);
            for n in 0..96 {
                compare(&reference, &target, n % 17 + 1);
            }
            assert_translated(&target.cpu, engine);
            let saved = snapshot(&target.cpu);
            target.cpu.run(8192);
            restore(&target.cpu, &saved);
            restore(&reference.cpu, &saved);
            compare(&reference, &target, 8192);
        }
    }
}

#[test]
fn stores_mmu_walks_and_data_aborts_use_the_interpreter() {
    let mut paged = image(&mmu_program());
    tables(&mut paged, (0b11 << 4) | 0b10);
    let mixed = image(&mixed_program());
    let abort = image(&arm(&[
        0xe3a0_1401, // mov r1,#0x01000000, unmapped
        0xe591_0000, // ldr r0,[r1]
    ]));
    for (n, bytes) in [mixed, paged, abort].iter().enumerate() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(bytes, Engine::Interp);
            let target = machine(bytes, engine);
            for ticks in [1, 9, 15, 27, 4096, 11, 8192] {
                compare(&reference, &target, ticks);
            }
            assert!(target.cpu.jit_stats().unwrap().interpreted > 0);
            if n == 1 {
                assert_ne!(target.cpu.reg(6), 0, "read from translated pages");
                assert!(target.cpu.tlb_stats().1 > 0);
            }
            if n == 2 {
                assert_ne!(target.cpu.bus_faults().0, 0);
            }
            for offset in (0x10000..0x11000).step_by(4) {
                assert_eq!(reference.word(offset), target.word(offset));
            }
        }
    }
}

/// Four short functions that would evict each other in a direct-mapped
/// table. The second layout also exercises promotion within a single set.
/// Rewriting a displaced entry must still invalidate its translation.
#[test]
fn colliding_sources_stay_hot_and_recheck_their_words() {
    for stride in [0x8004, 0x8014] {
        let pcs = [0, 1, 2, 3].map(|k| START ^ (stride * k));
        let mut bytes = image(&[]);
        for (i, &pc) in pcs.iter().enumerate() {
            put_word(&mut bytes, pc, 0xe280_0001); // add r0,r0,#1
            put_word(&mut bytes, pc + 4, 0xe281_1001); // add r1,r1,#1
            // A32 B, with the architectural PC eight bytes ahead.
            let offset = pcs[(i + 1) % pcs.len()].wrapping_sub(pc + 16) >> 2;
            put_word(&mut bytes, pc + 8, 0xea00_0000 | (offset & 0x00ff_ffff));
        }
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(&bytes, Engine::Interp);
            let target = machine(&bytes, engine);
            compare(&reference, &target, 16384);
            assert_translated(&target.cpu, engine);
            let warm = target.cpu.jit_stats().unwrap();
            compare(&reference, &target, 16384);
            let hot = target.cpu.jit_stats().unwrap();
            assert!(hot.retired > warm.retired);
            assert_eq!(
                hot.translated, warm.translated,
                "{engine:?} stride {stride:#x}"
            );
            for m in [&reference, &target] {
                m.space
                    .write(
                        u64::from(pcs[1] + 4),
                        Width::U32,
                        0xe281_1007,
                        MemAttrs::DEFAULT,
                    )
                    .unwrap();
            }
            compare(&reference, &target, 8192);
            assert!(target.cpu.reg(1) > target.cpu.reg(0));
            assert!(target.cpu.jit_stats().unwrap().translated > hot.translated);
        }
    }
}

#[test]
fn pending_inputs_and_modified_code_are_seen_before_reentry() {
    let words = [
        0xe280_0001, // add r0,r0,#1
        0xe281_1001, // add r1,r1,#1
        0xe022_2001, // eor r2,r2,r1
        0xeaff_fffb, // b start
    ];
    let mut bytes = image(&arm(&words));
    put_word(&mut bytes, 0x80, 0xe289_9001); // irq: add r9,r9,#1
    put_word(&mut bytes, 0x84, 0xe25e_f004); // subs pc,lr,#4
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = machine(&bytes, Engine::Interp);
        let target = machine(&bytes, engine);
        compare(&reference, &target, 4096);
        assert_translated(&target.cpu, engine);
        for m in [&reference, &target] {
            m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
            m.cpu.set_irq(true);
        }
        // The preceding branch can leave as many as two cycles of debt.
        compare(&reference, &target, 4);
        for m in [&reference, &target] {
            m.cpu.set_irq(false);
            m.cpu.send_event();
            // Rewrite a later instruction while keeping the entry word.
            m.space
                .write(
                    u64::from(START + 4),
                    Width::U32,
                    0xe281_1007,
                    MemAttrs::DEFAULT,
                )
                .unwrap();
        }
        compare(&reference, &target, 4096);
        assert_eq!(target.cpu.reg(9), 1);
        assert!(target.cpu.event_pending());
        assert!(target.cpu.reg(1) > target.cpu.reg(0) * 2);
        reference.cpu.request_reset();
        target.cpu.request_reset();
        compare(&reference, &target, 1024);
    }
}

#[test]
fn packed_arithmetic_publishes_ge_and_sticky_q() {
    // Each instruction is followed by a cut, to check the live slots
    // independently as well as the interaction between consecutive ops.
    let words = [
        0xe651_0f92, // uadd8 r0,r1,r2
        0xe681_0fb2, // sel r0,r1,r2
        0xe611_0f32, // sasx r0,r1,r2
        0xe671_0f32, // uhasx r0,r1,r2
        0xe682_0071, // sxtab16 r0,r2,r1
        0xe6cf_0071, // uxtb16 r0,r1
        0xe6a7_0011, // ssat r0,#8,r1
        0xe6e0_0251, // usat r0,#0,r1,asr #4
        0xe6a7_0f31, // ssat16 r0,#8,r1
        0xe6ef_0f31, // usat16 r0,#15,r1
        0xe700_3211, // smlad r0,r1,r2,r3
        0xe700_3271, // smlsdx r0,r1,r2,r3
        0xe741_0312, // smlald r0,r1,r2,r3
        0xe741_0372, // smlsldx r0,r1,r2,r3
        0xe750_f211, // smmul r0,r1,r2
        0xe750_32f1, // smmlsr r0,r1,r2,r3
        0xe780_3211, // usada8 r0,r1,r2,r3
        0xe041_0392, // umaal r0,r1,r2,r3
        0xeaff_ffec, // b start
    ];
    let bytes = image(&arm(&words));
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = machine(&bytes, Engine::Interp);
        let target = machine(&bytes, engine);
        for m in [&reference, &target] {
            m.cpu.step();
            m.cpu.set_pc(START);
            m.cpu.set_reg(1, 0x8000_8000);
            m.cpu.set_reg(2, 0x80ff_800f);
            m.cpu.set_reg(3, 0xfe01_80fe);
        }
        for _ in 0..64 {
            compare(&reference, &target, 1);
        }
        compare(&reference, &target, 4096);
        assert_ne!(target.cpu.cpsr() & psr::Q, 0);
        assert_translated(&target.cpu, engine);
        let interpreted = target.cpu.jit_stats().unwrap().interpreted;
        compare(&reference, &target, 4096);
        assert_eq!(target.cpu.jit_stats().unwrap().interpreted, interpreted);
    }
}

#[test]
fn random_predicates_barrel_shifts_and_carry_chains_match_at_ir_exits() {
    let mut seed = 0xe4a6_94f3u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for _ in 0..12 {
        let mut words = Vec::new();
        let mut halves = Vec::new();
        for i in 0..24 {
            let mut w = random();
            let mode = (w >> 26) % 3;
            let cond = if mode == 2 { 14 } else { (w >> 6) % 15 };
            let op = (w >> 21) & 15;
            let s = if (8..=11).contains(&op) {
                1
            } else {
                w >> 20 & 1
            };
            let rd = if (8..=11).contains(&op) {
                0
            } else {
                w >> 12 & 7
            };
            let rn = if op == 13 || op == 15 { 0 } else { w >> 16 & 7 };
            let operand = match mode {
                0 => 0x0200_0000 | (w & 0xfff), // rotated immediate
                1 => w & 0xfe7,                 // Rm shifted by an immediate
                _ => 0x10 | (w & 0x767),        // Rm shifted by Rs
            };
            words.push(cond << 28 | op << 21 | s << 20 | rn << 16 | rd << 12 | operand);
            w = random();
            let half = if i % 2 == 0 {
                (w & 0x3fff) as u16
            } else {
                0x4000 | (w & 0x3ff) as u16
            };
            halves.push(if half & 0xffc0 == 0x4340 {
                0x4148
            } else {
                half
            });
        }
        words.push(0xeaff_ffe6); // b start
        halves.push(0xe7e6); // b start
        for program in [arm(&words), thumb(&halves)] {
            let bytes = image(&program);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(&bytes, Engine::Interp);
                let target = machine(&bytes, engine);
                for reg in 0..8 {
                    let v = random();
                    reference.cpu.set_reg(reg, v);
                    target.cpu.set_reg(reg, v);
                }
                compare(&reference, &target, 4096);
                for _ in 0..24 {
                    compare(&reference, &target, u64::from(random() % 39 + 1));
                }
                assert_translated(&target.cpu, engine);
            }
        }
    }
}

#[path = "tests_engine_t2.rs"]
mod thumb2;

/// A process can spend most of its life in the dynamic loader. Delay
/// dispatch while the loop is cold, then translate it without compiling
/// its one-off exit to the next part of the program.
#[test]
fn process_loops_warm_up_without_compiling_the_cold_exit() {
    let bytes = image(&arm(&[
        0xe281_1001, // add r1,r1,#1
        0xe351_00c0, // cmp r1,#192
        0x1aff_fffc, // bne start
        0xe282_2001, // add r2,r2,#1
        0xeaff_fffd, // b .-4
    ]));
    let reference = machine(&bytes, Engine::Interp);
    let target = machine(&bytes, Engine::JitHost);
    for cpu in [&reference.cpu, &target.cpu] {
        cpu.set_exit_mask(ExitMask::USER);
        cpu.enter_user_mode();
        let mut regs = cpu.regs();
        regs.r[15] = START;
        cpu.set_regs(regs);
    }
    compare(&reference, &target, 256);
    assert_eq!(target.cpu.jit_stats().unwrap().translated, 0);
    // Each iteration costs five ticks. The final untaken branch
    // saves two ticks, enough to see the first increment of r2.
    // Use one budget so the dispatcher always starts at the loop
    // head once warm, with no re-entry in the middle of the block.
    compare(&reference, &target, 192 * 5 - 256);
    assert_eq!(target.cpu.regs().r[2], 1);
    let stats = target.cpu.jit_stats().unwrap();
    assert_eq!(stats.translated, 1, "{stats:?}");
    assert!(stats.retired > 100, "{stats:?}");
    compare(&reference, &target, 8192);
    assert!(target.cpu.jit_stats().unwrap().translated > stats.translated);
}

#[test]
fn execution_diagnostics_are_read_only_and_match_the_running_backend() {
    use rsemu_core::{Device, Diagnostic};
    let bytes = image(&mixed_program());
    for engine in [Engine::Interp, Engine::Jit, Engine::JitHost] {
        let m = machine(&bytes, engine);
        m.cpu.run_budget(8192);
        let before = snapshot(&m.cpu);
        let fields = m.cpu.diagnostics();
        assert_eq!(fields, m.cpu.diagnostics());
        assert_eq!(snapshot(&m.cpu), before);
        assert!(fields.contains(&Diagnostic::new("cycles", m.cpu.cycles())));
        assert!(fields.contains(&Diagnostic::new("tlb_entries", m.cpu.tlb_entries())));
        assert!(fields.contains(&Diagnostic::new("tlb_hits", m.cpu.tlb_stats().0)));
        if let Some(stats) = m.cpu.jit_stats() {
            assert!(fields.contains(&Diagnostic::new("jit_translated", stats.translated)));
            assert!(fields.contains(&Diagnostic::new("jit_fast_stores", m.cpu.jit_inlined().1)));
        } else {
            assert!(fields.iter().all(|field| !field.name.starts_with("jit_")));
        }
    }
}

/// An interpreter-only system register access splits this hot loop
/// into tiny pieces, as happens in interrupt handlers. A whole machine
/// should spend fewer dispatches retrying them than a process where a
/// short run may just be waiting for a data mapping.
#[test]
fn short_fragments_back_off_longer_in_a_whole_machine() {
    let bytes = image(&arm(&[
        0xe281_1001, // add r1,r1,#1
        0xee10_2f10, // mrc p15,0,r2,c0,c0,0 (MIDR)
        0xeaff_fffc, // b start
    ]));
    let dispatches = |mask| {
        let reference = machine(&bytes, Engine::Interp);
        let target = machine(&bytes, Engine::JitHost);
        for cpu in [&reference.cpu, &target.cpu] {
            cpu.set_exit_mask(mask);
        }
        compare(&reference, &target, 8192);
        assert!(target.cpu.regs().r[1] > 500);
        let stats = target.cpu.jit_stats().unwrap();
        assert!(stats.retired > 0, "{stats:?}");
        stats.blocks
    };
    let whole = dispatches(ExitMask::NONE);
    let process = dispatches(ExitMask::NONE.with(ExitReason::SYSCALL));
    assert!(whole < process, "whole {whole}, process {process}");
}
