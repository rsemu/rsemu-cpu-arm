//! VFP instructions in blocks (`lift_vfp.rs`), held to the interpreter:
//! streams of them drawn at random over every part with a unit, in both
//! instruction sets, and then the conditions a run has to meet to hold one
//! in a block at all, each on its own.

use super::*;
use crate::aprofile::vfp::{VfpRegs, fpexc, fpscr};
use crate::aprofile::vfpisa::{self, VfpInsn};

/// Both coprocessors granted everywhere and the unit enabled, from ARM
/// state: five instructions.
const UNIT_ON: [u32; 5] = [
    0xee11_0f50, // mrc  p15, 0, r0, c1, c0, 2     @ CPACR
    0xe380_060f, // orr  r0, r0, #0xf00000
    0xee01_0f50, // mcr  p15, 0, r0, c1, c0, 2
    0xe3a0_0101, // mov  r0, #0x40000000
    0xeee8_0a10, // vmsr fpexc, r0
];

/// The parts with a unit: VFPv3 with thirty-two doubles, the same beside
/// Advanced SIMD, and VFPv2 with sixteen on a part with no Thumb-2.
fn units() -> Vec<Config> {
    alloc::vec![
        Config::CORTEX_A9,
        #[cfg(feature = "cpu-arm-aprofile-neon")]
        Config::CORTEX_A53_A32_SIMD,
        Config::ARM1176JZFS,
    ]
}

/// Handlers that count and go on at the next instruction: an Undefined
/// Instruction in r8, from either instruction set (every instruction that
/// can take one here is four bytes); a Data Abort in r9; an IRQ in r9.
fn with_handlers(bytes: &mut [u8]) {
    put_word(bytes, 0x04, 0xea00_010d); // b 0x440
    put_word(bytes, 0x440, 0xe14f_c000); // mrs   r12, spsr
    put_word(bytes, 0x444, 0xe31c_0020); // tst   r12, #0x20
    put_word(bytes, 0x448, 0x128e_e002); // addne lr, lr, #2
    put_word(bytes, 0x44c, 0xe288_8001); // add   r8, r8, #1
    put_word(bytes, 0x450, 0xe1b0_f00e); // movs  pc, lr
    with_abort_handler(bytes);
    put_word(bytes, 0x18, 0xea00_0110); // b 0x460
    put_word(bytes, 0x460, 0xe289_9001); // add  r9, r9, #1
    put_word(bytes, 0x464, 0xe25e_f004); // subs pc, lr, #4
}

/// Doubles worth computing with: the ordinary, and every kind that raises
/// an exception or takes a corner.
fn double(random: &mut impl FnMut() -> u32) -> u64 {
    let wide = |random: &mut dyn FnMut() -> u32| (u64::from(random()) << 32) | u64::from(random());
    match random() % 12 {
        0 => 0,
        1 => 1 << 63,
        2 => 0x7ff0_0000_0000_0000 | (u64::from(random() & 1) << 63),
        // NaNs, quiet and signalling, with a payload.
        3 => 0x7ff0_0000_0000_0001 | (wide(random) & 0x800f_ffff_ffff_ffff),
        // Subnormals.
        4 => wide(random) & 0x800f_ffff_ffff_ffff,
        // Small integers, exactly.
        5 => f64::from(random() % 2000).to_bits() | (u64::from(random() & 1) << 63),
        // And eighths, which a conversion has to round.
        6 => (f64::from(random() % 2000) / 8.0).to_bits() | (u64::from(random() & 1) << 63),
        // Near the ends of the range.
        7 => (wide(random) & 0x800f_ffff_ffff_ffff) | 0x7fe0_0000_0000_0000,
        8 => (wide(random) & 0x800f_ffff_ffff_ffff) | 0x0010_0000_0000_0000,
        // Two singles, each ordinary.
        9 => {
            let single = |r: u32| (f32::from((r % 4000) as u16) / 8.0).to_bits();
            (u64::from(single(random())) << 32) | u64::from(single(random()))
        }
        _ => wide(random),
    }
}

/// One word of the VFP space, as A32 has it under the condition `AL`.
fn vfp_word(random: &mut impl FnMut() -> u32, thumb2: bool) -> u32 {
    loop {
        let r = random();
        let base = [10, 11, 13][(random() % 3) as usize] << 16;
        let word = match random() % 17 {
            // The data-processing space, all of it.
            0..=3 => 0xee00_0a00 | (r & 0x00ff_f1ef),
            // The conversions to and from an integer, in the rounding
            // mode and toward zero.
            4 => 0xeeb8_0a40 | (r & 0x0045_f1af),
            // The part of it the moves, the comparisons, the square root
            // and the conversions are in.
            5 | 6 => 0xeeb0_0a40 | (r & 0x004f_f1af),
            // The comparisons, quiet and signalling, half of them with
            // zero: what they raise depends on which, for a quiet NaN.
            7 => {
                let zero = if random().is_multiple_of(2) {
                    0x0001_0000
                } else {
                    r & 0x2f
                };
                0xeeb4_0a40 | (r & 0x0040_f180) | zero
            }
            // A single to or from a core register: r0-r7, and now and then
            // the PC, which it may not name.
            8 => {
                let pc = if random().is_multiple_of(8) {
                    0xf000
                } else {
                    0
                };
                0xee00_0a10 | (r & 0x001f_7080) | pc
            }
            // `VMRS` and `VMSR`, of `FPSCR` half the time — to the flags
            // when the register is the PC — and of any register the rest.
            9 => {
                let reg = if random().is_multiple_of(2) {
                    1 << 16
                } else {
                    r & 0x000f_0000
                };
                let pc = if random().is_multiple_of(3) {
                    0xf000
                } else {
                    0
                };
                0xeee0_0a10 | (r & 0x0010_7000) | reg | pc
            }
            // `VLDR`/`VSTR`: off a base, and — a load — off the PC.
            10 | 11 => {
                let mut word = 0xed00_0a00 | (r & 0x00d0_f100) | base | (random() % 24);
                if word & (1 << 20) != 0 && random().is_multiple_of(8) {
                    word |= 0xf << 16;
                }
                word
            }
            // `VLDM`/`VSTM`/`VPUSH`/`VPOP`, the `X` forms among them.
            12 | 13 => {
                let puw = [0x0080_0000, 0x00a0_0000, 0x0120_0000][(random() % 3) as usize];
                // Off the PC too, now and then: a load of the code.
                let base = if random().is_multiple_of(8) {
                    (0xf << 16) | (1 << 20)
                } else {
                    base
                };
                0xec00_0a00 | puw | (r & 0x0050_f100) | base | (random() % 9)
            }
            // Two core registers, r0-r7 each — or the PC.
            14 => {
                let pc = match random() % 12 {
                    0 => 0xf000,
                    1 => 0xf << 16,
                    _ => 0,
                };
                0xec40_0a10 | (r & 0x0017_712f) | pc
            }
            // A word of a double, including the high bank on D32.
            15 => 0xee00_0b10 | (r & 0x003f_7080),
            // And the unconditional space, which is not VFP's own.
            _ => 0xfe00_0a00 | (r & 0x00ff_f1ef),
        };
        // A write of a system register only now and then: one usually
        // turns the unit off, or makes every instruction after it
        // UNDEFINED.
        if matches!(
            vfpisa::decode(word),
            Some(VfpInsn::Sys { to_core: false, .. })
        ) && !random().is_multiple_of(16)
        {
            continue;
        }
        // Thumb's unconditional space begins `0xfc`-`0xfe` too.
        let _ = thumb2;
        return word;
    }
}

/// A stream of VFP instructions among integer ones, some under a
/// condition, round and round. In ARM state, or in Thumb state behind a
/// veneer.
fn float_stream(random: &mut impl FnMut() -> u32, in_thumb: bool) -> Vec<u8> {
    let count = 12 + random() % 16;
    if !in_thumb {
        let mut words = UNIT_ON.to_vec();
        let top = words.len();
        words.extend([
            0xe3a0_da19, // mov sp,  #0x19000
            0xe3a0_ba1a, // mov r11, #0x1a000
            0xe3a0_aa1b, // mov r10, #0x1b000
        ]);
        for _ in 0..count {
            match random() % 10 {
                // cmp rn, rm
                0 => words.push(0xe150_0000 | ((random() & 7) << 16) | (random() & 7)),
                // add rd, rn, rm
                1 => words.push(
                    0xe080_0000 | ((random() & 7) << 16) | ((random() & 7) << 12) | (random() & 7),
                ),
                // A base register a byte or two off: every access through
                // it is an Alignment fault from here on.
                2 if random().is_multiple_of(16) => words.push(0xe28a_a001 + (random() & 1)),
                n => {
                    let word = vfp_word(random, false);
                    // Under a condition, now and then; never one put on
                    // the unconditional space, which would make it
                    // something else.
                    if n < 6 && word >> 28 == 0xe {
                        words.push((word & 0x0fff_ffff) | ((random() % 14) << 28));
                    } else {
                        words.push(word);
                    }
                }
            }
        }
        let back = (top as i32 - words.len() as i32 - 2) as u32 & 0x00ff_ffff;
        words.push(0xea00_0000 | back);
        return arm(&words);
    }
    let mut halves = alloc::vec![
        0xf44f, 0x3cc8, // mov.w r12, #0x19000
        0x46e5, //         mov   sp, r12
        0xf44f, 0x3bd0, // mov.w r11, #0x1a000
        0xf44f, 0x3ad8, // mov.w r10, #0x1b000
    ];
    let mut left = count;
    while left > 0 {
        left -= 1;
        match random() % 10 {
            // cmp rn, rm
            0 => halves.push(0x4280 | ((random() as u16 & 7) << 3) | (random() as u16 & 7)),
            // adds rd, rn, #imm3
            1 => halves.push(0x1c00 | (random() as u16 & 0x1ff)),
            // adds r2, #1 or #2: see the ARM stream.
            2 if random().is_multiple_of(16) => {
                halves.extend([0xf10a, 0x0a01 + (random() as u16 & 1)]);
            }
            // An `IT` block of one to four of them.
            3 | 4 => {
                let mask = (random() % 15 + 1) as u16;
                halves.push(0xbf00 | ((random() % 14) as u16) << 4 | mask);
                for _ in 0..4 - mask.trailing_zeros() {
                    let word = loop {
                        let word = vfp_word(random, true);
                        if word >> 28 == 0xe {
                            break word;
                        }
                    };
                    halves.extend([(word >> 16) as u16, word as u16]);
                }
            }
            _ => {
                let word = vfp_word(random, true);
                halves.extend([(word >> 16) as u16, word as u16]);
            }
        }
    }
    let back = -((halves.len() as i32 + 2) * 2);
    halves.push(0xe000 | ((back >> 1) as u16 & 0x7ff));
    let mut bytes = arm(&UNIT_ON);
    bytes.extend(thumb(&halves));
    bytes
}

/// A register file of [`double`]s, and an `FPSCR` with any rounding mode,
/// default NaN, flush-to-zero, flags and cumulative bits — and, one time in
/// sixteen, a vector length, under which no data-processing instruction
/// executes.
fn float_state(random: &mut impl FnMut() -> u32) -> VfpRegs {
    let mut regs = VfpRegs::new();
    for d in &mut regs.d {
        *d = double(random);
    }
    regs.fpscr = random() & fpscr::WRITABLE & !(fpscr::LEN | fpscr::STRIDE);
    // With nothing raised yet, half the time, so that what is raised
    // shows.
    if random().is_multiple_of(2) {
        regs.fpscr &= !fpscr::CUMULATIVE;
    }
    if random().is_multiple_of(16) {
        regs.fpscr |= random() & (fpscr::LEN | fpscr::STRIDE);
    }
    regs
}

#[test]
fn random_vfp_streams_match_the_interpreter_wherever_they_are_cut() {
    let mut seed = 0x51ab_9e37u32;
    let mut random = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 4 ^ seed << 9
    };
    let units = units();
    let (mut lifted, mut interpreted, mut interrupts) = (0u64, 0u64, 0u64);
    for round in 0..240 {
        let cfg = units[round % units.len()];
        let in_thumb = cfg.arch.ext.thumb2 && round % 2 == 0;
        let mut bytes = image(&float_stream(&mut random, in_thumb));
        with_handlers(&mut bytes);
        let state = float_state(&mut random);
        let mut values = [0u32; 8];
        for v in &mut values {
            *v = random();
        }
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for m in [&reference, &target] {
                m.cpu.set_vfp(state);
                for (reg, v) in values.into_iter().enumerate() {
                    m.cpu.set_reg(reg as u8, v);
                }
            }
            compare_with_memory(&reference, &target, 3000);
            // Only now: the first run began with the reset, which masks.
            for m in [&reference, &target] {
                m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
            }
            for n in 0..40 {
                if n % 8 == 5 {
                    // An interrupt wherever the stream happens to be.
                    for m in [&reference, &target] {
                        m.cpu.set_irq(true);
                    }
                    compare(&reference, &target, 1);
                    for m in [&reference, &target] {
                        m.cpu.set_irq(false);
                    }
                }
                compare(&reference, &target, u64::from(random() % 39 + 1));
            }
            assert!(
                memory(&reference) == memory(&target),
                "round {round}: memory"
            );
            let stats = target.cpu.jit_stats().unwrap();
            lifted += stats.retired;
            interpreted += stats.interpreted;
            interrupts += u64::from(target.cpu.reg(9));
        }
    }
    // A good part of what ran was in blocks; the rest is what a block does
    // not hold, what traps, and the handlers that count the traps.
    assert!(
        lifted > 300_000,
        "{lifted} instructions ran translated, {interpreted} did not"
    );
    assert!(interrupts > 500, "{interrupts} interrupts and aborts");
}

/// Compiled-code-shaped double arithmetic in Thumb-2: a scaled sum over
/// two arrays through `VLDR`/`VSTR`, a running maximum through `VCMP`,
/// `VMRS` and a conditional `VMOV`, a call that saves `d8`/`d9` with
/// `VPUSH`/`VPOP`, and a divide, a square root, a multiply-subtract, the
/// conversions and the moves to and from core registers each time round.
fn doubles_program() -> Vec<u8> {
    let mut bytes = arm(&UNIT_ON);
    bytes.extend(thumb(&[
        0xf44f, 0x3cc8, // 00: mov.w   r12, #0x19000
        0x46e5, // 04: mov     sp, r12
        0xf44f, 0x3bd0, // 06: mov.w   r11, #0x1a000
        0x2200, // 0a: movs    r2, #0x0
        0xeb0b, 0x00c2, // 0c: add.w   r0, r11, r2, lsl #3
        0xed90, 0x0b00, // 10: vldr    d0, [r0]
        0xed90, 0x1b20, // 14: vldr    d1, [r0, #128]
        0xee20, 0x0b08, // 18: vmul.f64 d0, d0, d8
        0xee31, 0x1b00, // 1c: vadd.f64 d1, d1, d0
        0xed80, 0x1b20, // 20: vstr    d1, [r0, #128]
        0xeeb4, 0x1b4a, // 24: vcmp.f64 d1, d10
        0xeef1, 0xfa10, // 28: vmrs    APSR_nzcv, fpscr
        0xbfc8, // 2c: it      gt
        0xeeb0, 0xab41, // 2e: vmovgt.f64 d10, d1
        0xf000, 0xf820, // 32: bl      0x76
        0xee81, 0x2b09, // 36: vdiv.f64 d2, d1, d9
        0xeefd, 0x3bc2, // 3a: vcvt.s32.f64 s7, d2
        0xee13, 0x3a90, // 3e: vmov    r3, s7
        0xee02, 0x3a90, // 42: vmov    s5, r3
        0xeeb8, 0x4be2, // 46: vcvt.f64.s32 d4, s5
        0xeeb1, 0x5bc4, // 4a: vsqrt.f64 d5, d4
        0xeeb1, 0x6b45, // 4e: vneg.f64 d6, d5
        0xec55, 0x4b16, // 52: vmov    r4, r5, d6
        0xec45, 0x4b17, // 56: vmov    d7, r4, r5
        0xeeb7, 0x3bc7, // 5a: vcvt.f32.f64 s6, d7
        0xeeb0, 0xcb04, // 5e: vmov.f64 d12, #2.500000e+00
        0xee00, 0xcb41, // 62: vmls.f64 d12, d0, d1
        0xed90, 0xda01, // 66: vldr    s26, [r0, #4]
        0xed80, 0xda21, // 6a: vstr    s26, [r0, #132]
        0x3201, // 6e: adds    r2, #0x1
        0xf002, 0x020f, // 70: and     r2, r2, #0xf
        0xe7ca, // 74: b       0xc
        0xb510, // 76: push    {r4, lr}
        0xed2d, 0x8b04, // 78: vpush   {d8, d9}
        0xee38, 0x8b09, // 7c: vadd.f64 d8, d8, d9
        0xecbd, 0x8b04, // 80: vpop    {d8, d9}
        0xbd10, // 84: pop     {r4, pc}
    ]));
    bytes
}

/// The unit's registers as small numbers that stay ordinary for a while.
fn seeded(m: &Machine) {
    let mut regs = m.cpu.vfp().expect("a unit");
    for (n, d) in regs.d.iter_mut().enumerate() {
        *d = (1.5 + n as f64 * 0.25).to_bits();
    }
    m.cpu.set_vfp(regs);
}

/// A word at the top of the D bank, and two singles spanning D0 and
/// D1. Read back both the written and untouched lanes at every cut.
#[test]
fn word_and_single_pair_moves_run_in_arm_and_thumb_blocks() {
    let ops = [
        0xee0f_1b90, // vmov.32 d31[0], r1
        0xee2f_2b90, // vmov.32 d31[1], r2
        0xee1f_3b90, // vmov.32 r3, d31[0]
        0xee3f_4b90, // vmov.32 r4, d31[1]
        0xec44_3a30, // vmov s1, s2, r3, r4
        0xec56_5a30, // vmov r5, r6, s1, s2
        0xec46_5a1f, // vmov s30, s31, r5, r6
        0xec52_1a1f, // vmov r1, r2, s30, s31
    ];
    for cfg in parts() {
        for in_thumb in [false, true] {
            let mut program = arm(&UNIT_ON);
            if in_thumb {
                let mut halves = alloc::vec![0x3101, 0x3203]; // adds r1,#1 and adds r2,#3
                for word in ops {
                    halves.extend([(word >> 16) as u16, word as u16]);
                }
                halves.push(0xe7ec); // b 0
                program.extend(thumb(&halves));
            } else {
                program.extend(arm(&[0xe281_1001, 0xe282_2003]));
                program.extend(arm(&ops));
                program.extend(arm(&[0xeaff_fff4])); // b 0
            }
            let mut bytes = image(&program);
            with_handlers(&mut bytes);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                seeded(&reference);
                seeded(&target);
                compare(&reference, &target, 8192);
                let before = target.cpu.jit_stats().unwrap();
                compare(&reference, &target, 8192);
                let after = target.cpu.jit_stats().unwrap();
                assert!(
                    after.interpreted - before.interpreted < 4,
                    "{engine:?}: {after:?}"
                );
                assert_eq!(target.cpu.reg(8), 0);
                assert_translated(&target.cpu, engine);
                for ticks in 1..=64 {
                    compare(&reference, &target, ticks);
                }
            }
        }
    }
}

#[test]
fn invalid_word_and_single_pair_moves_still_trap() {
    for cfg in units() {
        for word in [
            0xee00_fb10, // vmov.32 d0[0], pc
            0xee10_fb10, // vmov.32 pc, d0[0]
            0xec42_1a3f, // pair starts at s31
            0xec52_1a3f,
            0xec51_1a10, // same target twice
            0xec42_fa10, // PC as source
            0xec5f_1a10, // PC as destination
        ] {
            let (block, _) = crate::aprofile::lift::lift(&cfg.arch, START, false, true, 0, &[word]);
            assert!(block.is_none(), "{word:#x}");
        }
    }
    let (block, _) = crate::aprofile::lift::lift(
        &Config::ARM1176JZFS.arch,
        START,
        false,
        true,
        0,
        &[0xee1f_3b90],
    );
    assert!(block.is_none(), "D31 on a 16-register unit");
}

/// Double-precision code runs in blocks, to the interpreter's result at
/// every cut — and *in blocks*: once it is warm, next to nothing of it is
/// handed to the interpreter.
#[test]
fn doubles_run_in_blocks_and_match_at_every_cut() {
    for cfg in parts() {
        let mut bytes = image(&doubles_program());
        with_handlers(&mut bytes);
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for m in [&reference, &target] {
                seeded(m);
            }
            compare_with_memory(&reference, &target, 4096);
            for m in [&reference, &target] {
                m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
            }
            for n in 0..400u64 {
                if n % 16 == 7 {
                    for m in [&reference, &target] {
                        m.cpu.set_irq(true);
                    }
                    compare(&reference, &target, 1);
                    for m in [&reference, &target] {
                        m.cpu.set_irq(false);
                    }
                }
                compare_with_memory(&reference, &target, n % 23 + 1);
            }
            let before = target.cpu.jit_stats().unwrap();
            compare_with_memory(&reference, &target, 40_000);
            let after = target.cpu.jit_stats().unwrap();
            assert_eq!(target.cpu.reg(8), 0, "nothing was undefined");
            assert!(target.cpu.reg(9) > 5, "interrupts were taken");
            let (ran, left) = (
                after.retired - before.retired,
                after.interpreted - before.interpreted,
            );
            assert!(
                ran > 10_000 && left * 100 < ran,
                "{engine:?}: {ran} instructions in blocks, {left} interpreted"
            );
            assert_translated(&target.cpu, engine);
            assert_inlined(&target.cpu, engine);
        }
    }
}

/// A loop of a double and a single addition, a load and a store, in ARM
/// state so that every part with a unit runs it, behind a prologue that
/// writes `grant` into `CPACR`'s two fields for the unit and enables it.
fn gated_program(grant: u32) -> Vec<u8> {
    let mut words = UNIT_ON.to_vec();
    // orr r0, r0, #(grant << 20)
    words[1] = 0xe380_0600 | grant;
    words.extend([
        0xe3a0_ba1a, // 14: mov      r11, #0x1a000
        0xee30_0b01, // 18: vadd.f64 d0, d0, d1
        0xee32_2a22, // 1c: vadd.f32 s4, s4, s5
        0xed9b_3b00, // 20: vldr     d3, [r11]
        0xed8b_2a02, // 24: vstr     s4, [r11, #8]
        0xe281_1001, // 28: add      r1, r1, #1
        0xeaff_fffa, // 2c: b        18
    ]);
    arm(&words)
}

/// Run a [`gated_program`] with `change` applied to both machines between
/// every two budgets, `k` counting them: the same block's address is come
/// to again and again in whatever states `change` makes.
fn gated(cfg: Config, grant: u32, mut change: impl FnMut(&Machine, u64)) -> (u32, u32) {
    let mut bytes = image(&gated_program(grant));
    with_handlers(&mut bytes);
    let mut seen = (0, 0);
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = machine(cfg, &bytes, Engine::Interp);
        let target = machine(cfg, &bytes, engine);
        for m in [&reference, &target] {
            seeded(m);
        }
        // Warm, in the state the prologue leaves.
        compare_with_memory(&reference, &target, 1000);
        for k in 0..240u64 {
            for m in [&reference, &target] {
                change(m, k);
            }
            compare_with_memory(&reference, &target, k * 5 % 37 + 3);
        }
        assert_translated(&target.cpu, engine);
        seen = (target.cpu.reg(8), target.cpu.reg(1));
    }
    seen
}

/// A block that holds a VFP instruction was lifted for a run in which the
/// unit is on, and is not run in one where it is off: with `FPEXC.EN`
/// clear the instruction is the trap a lazy context switch is built on.
#[test]
fn a_block_of_doubles_is_not_run_with_the_unit_disabled() {
    for cfg in units() {
        let (undefined, rounds) = gated(cfg, 0xf, |m, k| {
            let mut regs = m.cpu.vfp().expect("a unit");
            regs.fpexc = if k / 3 % 2 == 0 { 0 } else { fpexc::EN };
            m.cpu.set_vfp(regs);
        });
        assert!(undefined > 100, "{undefined} traps");
        assert!(rounds > 100, "{rounds} rounds");
    }
}

/// Nor under a vector length, where a data-processing instruction is
/// UNDEFINED and a load or a store is not.
#[test]
fn a_block_of_doubles_is_not_run_under_a_vector_length() {
    for cfg in units() {
        for field in [fpscr::LEN, fpscr::STRIDE] {
            let (undefined, rounds) = gated(cfg, 0xf, |m, k| {
                let mut regs = m.cpu.vfp().expect("a unit");
                regs.fpscr &= !field;
                if k / 3 % 2 == 0 {
                    regs.fpscr |= field & (field >> 1);
                }
                m.cpu.set_vfp(regs);
            });
            assert!(undefined > 100, "{undefined} traps");
            assert!(rounds > 100, "{rounds} rounds");
        }
    }
}

/// Nor at a privilege `CPACR` does not grant the unit to: a block lifted
/// for privileged code is not user code's.
#[test]
fn a_block_of_doubles_is_not_run_at_a_privilege_without_the_unit() {
    for cfg in units() {
        let (undefined, rounds) = gated(cfg, 0x5, |m, k| {
            let mode = if k / 3 % 2 == 0 { 0x10 } else { 0x13 };
            m.cpu.set_cpsr((m.cpu.cpsr() & !0x1f) | mode);
        });
        assert!(undefined > 100, "{undefined} traps");
        assert!(rounds > 100, "{rounds} rounds");
    }
}

/// Nor with only one of the two coprocessors granted: the instruction that
/// names the other traps, and a run is lifted for the unit only when no
/// instruction of it can.
#[test]
fn a_block_of_doubles_is_not_run_with_one_coprocessor_denied() {
    for cfg in units() {
        for grant in [0x3, 0xc] {
            // Enabled from outside: the instruction that enables it is
            // one of the first coprocessor's, and traps without it.
            let (undefined, rounds) = gated(cfg, grant, |m, _| {
                let mut regs = m.cpu.vfp().expect("a unit");
                regs.fpexc = fpexc::EN;
                m.cpu.set_vfp(regs);
            });
            assert!(undefined > 100, "{grant:#x}: {undefined} traps");
            assert!(rounds > 100, "{rounds} rounds");
        }
    }
}

#[cfg(feature = "cpu-arm-aprofile-neon")]
#[path = "tests_engine_neon.rs"]
mod neon;
