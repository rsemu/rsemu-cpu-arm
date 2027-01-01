//! Thumb-2 under the translating engines, against the interpreter.
//!
//! The programs run on parts with Thumb-2, where a block holds 16-bit and
//! 32-bit instructions and `IT` blocks. Every comparison is of the whole
//! saved state after the same budgets, so `ITSTATE` in `CPSR` is in it: a
//! budget that ends between two instructions of an `IT` block has to leave
//! what the interpreter leaves.

use super::*;

fn parts() -> Vec<Config> {
    alloc::vec![
        Config::CORTEX_A9,
        #[cfg(feature = "cpu-arm-aprofile-neon")]
        Config::CORTEX_A53_A32_SIMD,
    ]
}

fn machine(cfg: Config, image: &[u8], engine: Engine) -> Machine {
    let mut m = Machine::new(cfg, image, true);
    m.cpu = m.cpu.with_engine(engine);
    m
}

/// Compiler-shaped integer code: `MOVW`/`MOVT`, shifted operands, a bit-field
/// extract, an `ITE` with a 16-bit and a 32-bit arm, `CBNZ`, a leaf call
/// through `BL` and `BX LR`, a register-controlled rotate.
fn integer_program() -> Vec<u8> {
    thumb(&[
        0xf649, 0x6437, // 00: movw    r4, #40503
        0xf6c7, 0x14b9, // 04: movt    r4, #31161
        0x2500, // 08: movs    r5, #0
        0x2600, // 0a: movs    r6, #0
        0x3501, // 0c: adds    r5, #1
        0xea85, 0x10d4, // 0e: eor.w   r0, r5, r4, lsr #7
        0xeb00, 0x00c0, // 12: add.w   r0, r0, r0, lsl #3
        0xf3c0, 0x1148, // 16: ubfx    r1, r0, #5, #9
        0x29c8, // 1a: cmp     r1, #200
        0xbf8c, // 1c: ite     hi
        0x1876, // 1e: addhi   r6, r6, r1
        0xeba6, 0x06d0, // 20: subls.w r6, r6, r0, lsr #3
        0xf015, 0x0f30, // 24: tst.w   r5, #48
        0xd001, // 28: beq.n   2e
        0xf000, 0xf80b, // 2a: bl      44
        0xb2c2, // 2e: uxtb    r2, r0
        0xb902, // 30: cbnz    r2, 34
        0x3601, // 32: adds    r6, #1
        0xea44, 0x2402, // 34: orr.w   r4, r4, r2, lsl #8
        0x41d4, // 38: rors    r4, r2
        0xf5b5, 0x3f80, // 3a: cmp.w   r5, #65536
        0xbf08, // 3e: it      eq
        0x2500, // 40: moveq   r5, #0
        0xe7e3, // 42: b.n     c
        0xea6f, 0x03a0, // 44: mvn.w   r3, r0, asr #2
        0xf003, 0x23ff, // 48: and.w   r3, r3, #4278255360
        0x18f6, // 4c: adds    r6, r6, r3
        0x4770, // 4e: bx      lr
    ])
}

/// `IT` blocks of every length, whose arms are 16-bit encodings that set the
/// flags outside a block and must not inside one, a compare inside a block
/// (which does), and a 32-bit arm.
fn it_program() -> Vec<u8> {
    thumb(&[
        0x3101, // 00: adds    r1, #1
        0x07ca, // 02: lsls    r2, r1, #31
        0xbf4c, // 04: ite     mi
        0x1840, // 06: addmi   r0, r0, r1
        0x1a40, // 08: subpl   r0, r0, r1
        0x2900, // 0a: cmp     r1, #0
        0xbf1e, // 0c: ittt    ne
        0x4048, // 0e: eorne   r0, r1
        0x00c3, // 10: lslne   r3, r0, #3
        0x4283, // 12: cmpne   r3, r0
        0xbf8b, // 14: itete   hi
        0x3401, // 16: addhi   r4, #1
        0x3501, // 18: addls   r5, #1
        0xea84, 0x0405, // 1a: eorhi.w r4, r4, r5
        0x4265, // 1e: negls   r5, r4
        0xf011, 0x0f07, // 20: tst.w   r1, #7
        0xbf08, // 24: it      eq
        0x4606, // 26: moveq   r6, r0
        0xbfe8, // 28: it      al
        0x3701, // 2a: addal   r7, #1
        0xe7e8, // 2c: b.n     0
    ])
}

#[test]
fn thumb2_blocks_match_the_interpreter_at_every_cut() {
    for cfg in parts() {
        for program in [integer_program(), it_program()] {
            let bytes = image(&program);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                compare(&reference, &target, 4096);
                // Every phase of the loop against every small budget, which
                // is where a budget ends inside an `IT` block.
                let mut inside = 0;
                for n in 0..400 {
                    compare(&reference, &target, n % 7 + 1);
                    inside += u32::from(reference.cpu.cpsr() & psr::IT != 0);
                }
                assert!(inside > 0, "no budget ended inside an IT block");
                assert_translated(&target.cpu, engine);
                let saved = snapshot(&target.cpu);
                target.cpu.run(8192);
                restore(&target.cpu, &saved);
                restore(&reference.cpu, &saved);
                compare(&reference, &target, 8192);
            }
        }
    }
}

/// Entry to a translated block requires an empty ITSTATE. Leave room
/// for both narrow and wide arms, even near the source window's end.
#[test]
fn an_it_sequence_across_the_translation_window_stays_in_blocks() {
    for at in 27..32 {
        let mut halves = alloc::vec![0x3101; at - 1]; // adds r1,#1
        halves.extend([
            0x07ca, // lsls r2,r1,#31
            0xbf4b, // itete mi
            0x3401, // addmi r4,#1
            0x3501, // addpl r5,#1
            0xea84, 0x0405, // eormi.w r4,r4,r5
            0x4265, // negpl r5,r4
            0x3601, // adds r6,#1
        ]);
        halves.push(0xe000 | ((-(halves.len() as i32 + 2)) as u16 & 0x7ff));
        let bytes = image(&thumb(&halves));
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(Config::CORTEX_A9, &bytes, Engine::Interp);
            let target = machine(Config::CORTEX_A9, &bytes, engine);
            compare(&reference, &target, 2048);
            let before = target.cpu.jit_stats().unwrap();
            compare(&reference, &target, 8192);
            let after = target.cpu.jit_stats().unwrap();
            assert_translated(&target.cpu, engine);
            assert!(
                after.interpreted - before.interpreted < 4,
                "{engine:?} IT at {at}: {before:?} -> {after:?}"
            );
            for ticks in 1..=80 {
                compare(&reference, &target, ticks);
            }
        }
    }
}

/// An interrupt taken between two instructions of an `IT` block saves the
/// block's state in `SPSR`, and the return resumes the block where it was.
#[test]
fn an_interrupt_inside_an_it_block_is_taken_with_its_state() {
    let mut bytes = image(&it_program());
    put_word(&mut bytes, 0x80, 0xe289_9001); // irq: add r9,r9,#1
    put_word(&mut bytes, 0x84, 0xe14f_a000); //      mrs r10,spsr
    put_word(&mut bytes, 0x88, 0xe18b_b00a); //      orr r11,r11,r10
    put_word(&mut bytes, 0x8c, 0xe25e_f004); //      subs pc,lr,#4
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            compare(&reference, &target, 4096);
            for m in [&reference, &target] {
                m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
            }
            for n in 0..300u64 {
                for m in [&reference, &target] {
                    m.cpu.set_irq(true);
                }
                // Entry, and no further: the line drops before the handler
                // unmasks by returning.
                compare(&reference, &target, 1);
                for m in [&reference, &target] {
                    m.cpu.set_irq(false);
                }
                compare(&reference, &target, 40 + n % 23);
            }
            assert!(target.cpu.reg(9) > 100, "interrupts were taken");
            assert_ne!(
                target.cpu.reg(11) & psr::IT,
                0,
                "none was taken inside an IT block"
            );
            assert_translated(&target.cpu, engine);
        }
    }
}

/// A branch that is not the last instruction of its `IT` block is
/// UNPREDICTABLE, and what this core does is take it with the block still
/// open: the instruction at the target runs under the block's condition and
/// without setting the flags. A block is lifted for an entry outside an `IT`
/// block, so one that branches to its own start from inside one must not be
/// linked to itself.
#[test]
fn a_branch_out_of_an_open_it_block_does_not_reenter_the_block_it_left() {
    let bytes = image(&thumb(&[
        0x0863, // 00: lsrs    r3, r4, #1     @ C = r4[0], outside a block
        0xf145, 0x0500, // 02: adc.w   r5, r5, #0
        0x2201, // 06: movs    r2, #1
        0x42d2, // 08: cmn     r2, r2         @ C clear, NE
        0xbf1c, // 0a: itt     ne
        0xe7f8, // 0c: bne     0
        0x46c0, // 0e: nopne
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for m in [&reference, &target] {
                m.cpu.set_reg(4, 1);
            }
            compare(&reference, &target, 4096);
            for n in 0..64 {
                compare(&reference, &target, n % 5 + 1);
            }
            // The carry reached `r5` once, on the way in.
            assert_eq!(target.cpu.reg(5), 1);
            assert_translated(&target.cpu, engine);
        }
    }
}

/// A stream of instructions drawn from the Thumb-2 forms the lifter takes,
/// the ones it leaves to the interpreter and the UNPREDICTABLE mixtures of
/// both, ending in a branch back to its start.
fn random_stream(random: &mut impl FnMut() -> u32) -> Vec<u16> {
    // Instructions first, so that a branch can be aimed at the start of one.
    enum Item {
        Plain(Vec<u16>),
        /// `CBZ`/`CBNZ` or `B<cond>` over the next `skip` instructions.
        Forward {
            base: u16,
            compare: bool,
            skip: usize,
        },
        /// A branch to an address in a register or on the stack, to the
        /// start of the instruction `skip` past the next.
        Indirect {
            how: u32,
            skip: usize,
        },
        /// `TBB` or `TBH` on a one-bit index, each entry a `skip`.
        Table {
            half: bool,
            rm: u16,
            skips: [usize; 2],
        },
    }
    let low = |w: u32| w & 7;
    // Not the stack pointer or r11, which the loads and stores go through.
    let any = |w: u32| [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14][(w % 13) as usize];
    const DP: [u32; 10] = [0, 1, 2, 3, 4, 8, 10, 11, 13, 14];
    let plain = |random: &mut dyn FnMut() -> u32| -> Vec<u16> {
        let w = random();
        let x = random();
        let (rd, rn, rm) = (any(w >> 4), any(w >> 8), any(w >> 12));
        let s = (w >> 16) & 1;
        match w % 27 {
            // Shift by immediate, add, subtract, and the 8-bit immediates.
            0..=2 => alloc::vec![(x & 0x3fff) as u16],
            // The register ALU; `MUL` among them, which is not lifted.
            3 | 4 => alloc::vec![0x4000 | (x & 0x3ff) as u16],
            // `ADD`, `CMP` and `MOV` on the high registers, never into the
            // PC but sometimes from it.
            5 => {
                let op = 0x4400 | ((x % 3) << 8);
                let rm = if x & 0x8000 == 0 { 15 } else { x >> 3 & 15 };
                alloc::vec![(op | (rm << 3) | low(x)) as u16]
            }
            // `SXTH`, `SXTB`, `UXTH`, `UXTB`; `REV`, `REV16`, `REVSH`.
            6 => alloc::vec![(0xb200 | (x & 0xff)) as u16],
            7 => {
                let op = [0u32, 1, 3][(x >> 8) as usize % 3];
                alloc::vec![(0xba00 | (op << 6) | (x & 0x3f)) as u16]
            }
            // Data processing with a modified immediate.
            8..=10 => {
                let op = DP[(x % 10) as usize];
                let test = matches!(op, 0 | 4 | 8 | 13) && x & 0x100 != 0;
                let (rd, s) = if test { (15, 1) } else { (rd, s) };
                let rn = if matches!(op, 2 | 3) && x & 0x200 != 0 {
                    15
                } else {
                    rn
                };
                alloc::vec![
                    (0xf000 | ((x >> 10 & 1) << 10) | (op << 5) | (s << 4) | rn) as u16,
                    (((x >> 12 & 7) << 12) | (rd << 8) | (x >> 16 & 0xff)) as u16,
                ]
            }
            // Data processing with a shifted register.
            11..=13 => {
                let op = DP[(x % 10) as usize];
                let test = matches!(op, 0 | 4 | 8 | 13) && x & 0x100 != 0;
                let (rd, s) = if test { (15, 1) } else { (rd, s) };
                let rn = if matches!(op, 2 | 3) && x & 0x200 != 0 {
                    15
                } else {
                    rn
                };
                alloc::vec![
                    (0xea00 | (op << 5) | (s << 4) | rn) as u16,
                    (((x >> 12 & 7) << 12) | (rd << 8) | ((x >> 16 & 0xf) << 4) | rm) as u16,
                ]
            }
            // `MOVW`, `MOVT`, `ADDW`, `SUBW`, and `ADR` now and then.
            14 | 15 => {
                let op = [0xf240u32, 0xf2c0, 0xf200, 0xf2a0][(x & 3) as usize];
                let rn = if x & 0xc == 0 { 15 } else { rn };
                alloc::vec![
                    (op | ((x >> 10 & 1) << 10) | rn) as u16,
                    (((x >> 12 & 7) << 12) | (rd << 8) | (x >> 16 & 0xff)) as u16,
                ]
            }
            // `SBFX`, `UBFX`, `BFI` and `BFC`.
            16 | 17 => {
                let lsb = x >> 8 & 31;
                let span = (x >> 16) % (32 - lsb);
                let (op, rn, last) = match x & 3 {
                    0 => (0xf340, rn, span),
                    1 => (0xf3c0, rn, span),
                    2 => (0xf360, rn, lsb + span),
                    _ => (0xf360, 15, lsb + span),
                };
                alloc::vec![
                    (op | rn) as u16,
                    (((lsb >> 2) << 12) | (rd << 8) | ((lsb & 3) << 6) | last) as u16,
                ]
            }
            // Shifts by a register, with and without the flags.
            18 => alloc::vec![
                (0xfa00 | ((x & 3) << 5) | (s << 4) | rn) as u16,
                (0xf000 | (rd << 8) | rm) as u16,
            ],
            // The extends with a rotation, with and without an addend.
            19 => {
                let rn = if x & 0x100 == 0 { 15 } else { rn };
                alloc::vec![
                    (0xfa00 | ((x % 6) << 4) | rn) as u16,
                    (0xf080 | (rd << 8) | ((x >> 4 & 3) << 4) | rm) as u16,
                ]
            }
            // `REV`, `REV16`, `RBIT`, `REVSH` and `CLZ`.
            20 => {
                let (group, op) = if x & 4 == 0 {
                    (0xfa90, x & 3)
                } else {
                    (0xfab0, 0)
                };
                alloc::vec![
                    (group | rm) as u16,
                    (0xf080 | (rd << 8) | (op << 4) | rm) as u16,
                ]
            }
            // `MUL`, `MLA`, `MLS`, the long multiplies and the divides:
            // their cost is the multiplier's, and a divisor may be zero.
            21 => {
                let (a, b) = [
                    (0xfb00, 0xf000),
                    (0xfb00, 0x0000),
                    (0xfb00, 0x0010),
                    (0xfba0, 0x0000),
                    (0xfb80, 0x0000),
                    (0xfbe0, 0x0000),
                    (0xfbc0, 0x0000),
                    (0xfbb0, 0xf0f0),
                    (0xfb90, 0xf0f0),
                ][(x % 9) as usize];
                let ra = if b & 0xf000 == 0 { any(x >> 8) } else { 0 };
                // The halves of a long result are two registers.
                let ra = if a >= 0xfb80 && ra == rd {
                    any(u32::from(ra != 0) ^ 1)
                } else {
                    ra
                };
                alloc::vec![(a | rn) as u16, (b | (ra << 12) | (rd << 8) | rm) as u16]
            }
            // Loads and stores against the stack pointer, which nothing
            // else here writes: every width, aligned and not, the pairs,
            // and `PUSH`/`POP` of low registers.
            22..=25 => {
                let rt = low(x >> 4);
                match x % 8 {
                    0 => alloc::vec![
                        (0x9000 | ((x >> 8 & 1) << 11) | (rt << 8) | (x >> 16 & 0x3f)) as u16
                    ],
                    1 | 2 => {
                        let op = [
                            0xf8dd_u32, 0xf8cd, 0xf89d, 0xf88d, 0xf8bd, 0xf8ad, 0xf99d, 0xf9bd,
                        ][(x >> 8) as usize % 8];
                        // Mostly aligned, so that most are the block's.
                        let offset = (x >> 16 & 0xff) & if x & 0x1000 == 0 { !3 } else { !0 };
                        alloc::vec![op as u16, ((rt << 12) | offset) as u16]
                    }
                    3 => {
                        let load = x >> 8 & 1;
                        let rt2 = low(x >> 9);
                        let (rt, rt2) = if load == 1 && rt == rt2 {
                            (rt, (rt + 1) & 7)
                        } else {
                            (rt, rt2)
                        };
                        alloc::vec![
                            (0xe9cd | (load << 4)) as u16,
                            ((rt << 12) | (rt2 << 8) | (x >> 16 & 0x3f)) as u16,
                        ]
                    }
                    // A post-indexed byte through a base parked in the data.
                    4 => alloc::vec![
                        (0xf81b - ((x >> 8 & 1) << 4)) as u16,
                        ((rt << 12) | 0x0b01) as u16
                    ],
                    5 => alloc::vec![(0xb400 | (x >> 16 & 0xff).max(1)) as u16],
                    6 => alloc::vec![(0xbc00 | (x >> 16 & 0xff).max(1)) as u16],
                    _ => alloc::vec![0xe92d, (x >> 16 & 0x15f5).max(1) as u16],
                }
            }
            // Parallel arithmetic, every shape and kind.
            _ => {
                let shape = [0xfa80u32, 0xfa90, 0xfaa0, 0xfac0, 0xfad0, 0xfae0][(x % 6) as usize];
                let kind = [0u32, 1, 2, 4, 5, 6][(x >> 4) as usize % 6];
                alloc::vec![
                    (shape | rn) as u16,
                    (0xf000 | (rd << 8) | (kind << 4) | rm) as u16,
                ]
            }
        }
    };
    let mut items = Vec::new();
    while items.len() < 26 {
        let w = random();
        match w % 16 {
            // An `IT` block: the mask says how long, and its instructions
            // are mostly ones that belong in it.
            0..=2 => {
                let cond = (w >> 4) % 15;
                let mask = (w >> 8) % 15 + 1;
                items.push(Item::Plain(alloc::vec![
                    (0xbf00 | (cond << 4) | mask) as u16
                ]));
            }
            3 => {
                let base = 0xb100 | ((w >> 4 & 1) << 11) | low(w >> 8);
                items.push(Item::Forward {
                    base: base as u16,
                    compare: true,
                    skip: (w >> 12) as usize % 3,
                });
            }
            4 => {
                let base = 0xd000 | (((w >> 4) % 14) << 8);
                items.push(Item::Forward {
                    base: base as u16,
                    compare: false,
                    skip: (w >> 12) as usize % 3,
                });
            }
            5 => items.push(Item::Indirect {
                how: (w >> 4) % 5,
                skip: (w >> 12) as usize % 3,
            }),
            6 if w & 0x10 == 0 => items.push(Item::Table {
                half: w & 0x20 != 0,
                rm: low(w >> 8) as u16,
                skips: [(w >> 12) as usize % 3, (w >> 16) as usize % 3],
            }),
            _ => items.push(Item::Plain(plain(random))),
        }
    }
    let size = |item: &Item| match item {
        Item::Plain(halves) => halves.len(),
        Item::Forward { .. } => 1,
        Item::Indirect { how, .. } => [4, 4, 4, 6, 7][*how as usize],
        Item::Table { half, .. } => 5 + usize::from(*half),
    };
    let mut halves = Vec::new();
    for (n, item) in items.iter().enumerate() {
        match item {
            Item::Plain(h) => halves.extend_from_slice(h),
            Item::Forward {
                base,
                compare,
                skip,
            } => {
                // From this instruction plus four to the start of the one
                // `skip` past the next, in halfwords.
                let over: usize = items[n + 1..].iter().take(1 + skip).map(size).sum();
                let distance = (over as u16).saturating_sub(1);
                halves.push(if *compare {
                    base | (distance << 3)
                } else {
                    base | distance
                });
            }
            Item::Indirect { how, skip } => {
                // `mov ip, pc` reads its own address plus four; the group
                // ends `tail` halfwords after that, and the target is odd:
                // it is Thumb code.
                let over: usize = items[n + 1..].iter().take(*skip).map(size).sum();
                let tail = size(item) - 2;
                halves.push(0x46fc); // mov ip, pc
                halves.push(0xf10c); // add.w ip, ip, #...
                halves.push(0x0c00 | ((tail + over) * 2 + 1) as u16);
                match how {
                    0 => halves.push(0x4760),                             // bx ip
                    1 => halves.push(0x47e0),                             // blx ip
                    2 => halves.push(0x46e7),                             // mov pc, ip
                    3 => halves.extend([0xf84d, 0xcd04, 0xbd00]), // str ip, [sp, #-4]! ; pop {pc}
                    _ => halves.extend([0xf84d, 0xcd04, 0xf85d, 0xfb04]), // ... ; ldr pc, [sp], #4
                }
            }
            Item::Table { half, rm, skips } => {
                let entries = usize::from(*half) + 1;
                let over = |skip: usize| -> usize {
                    items[n + 1..].iter().take(skip).map(size).sum::<usize>() + entries
                };
                halves.push(0xf000 | rm); // and.w rm, rm, #1
                halves.push((rm << 8) | 1);
                halves.push(0xe8df); // tbb/tbh [pc, rm]
                halves.push(0xf000 | (u16::from(*half) << 4) | rm);
                if *half {
                    halves.push(over(skips[0]) as u16);
                    halves.push(over(skips[1]) as u16);
                } else {
                    halves.push((over(skips[0]) | (over(skips[1]) << 8)) as u16);
                }
            }
        }
    }
    // Room for a forward branch from the last instruction to land in.
    halves.extend([0x46c0; 4]); // nop (mov r8, r8)
    let back = -((halves.len() as i32 + 2) * 2);
    halves.push(0xe000 | ((back >> 1) as u16 & 0x7ff));
    halves
}

#[test]
fn random_thumb2_streams_match_at_ir_exits() {
    let mut seed = 0x2f6e_2b1du32;
    let mut random = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 4 ^ seed << 9
    };
    let parts = parts();
    let mut lifted = 0u64;
    for round in 0..160 {
        let halves = random_stream(&mut random);
        let mut bytes = image(&thumb(&halves));
        put_word(&mut bytes, 0x80, 0xe289_9001); // irq: add r9,r9,#1
        put_word(&mut bytes, 0x84, 0xe25e_f004); //      subs pc,lr,#4
        let cfg = parts[round % parts.len()];
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for m in [&reference, &target] {
                m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
            }
            let mut values = [0u32; 13];
            for v in &mut values {
                *v = random();
            }
            for (reg, v) in values.into_iter().enumerate() {
                reference.cpu.set_reg(reg as u8, v);
                target.cpu.set_reg(reg as u8, v);
            }
            for m in [&reference, &target] {
                m.cpu.set_reg(13, 0x1_9000);
                m.cpu.set_reg(11, 0x1_a000);
            }
            compare_with_memory(&reference, &target, 2048);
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
            lifted += target.cpu.jit_stats().unwrap().retired;
        }
    }
    assert!(
        lifted > 100_000,
        "only {lifted} instructions ran translated"
    );
}

// ---------------------------------------------------------------------------
// Loads and stores
// ---------------------------------------------------------------------------

/// A function body of loads and stores of every width around a frame.
fn memory_program() -> Vec<u8> {
    memory_program_with_store(260)
}

fn memory_program_with_store(offset: u16) -> Vec<u8> {
    thumb(&[
        0xf44f, 0x4000, // 00: mov.w   r0, #32768
        0x4685, // 04: mov     sp, r0
        0xf44f, 0x3780, // 06: mov.w   r7, #65536
        0x2500, // 0a: movs    r5, #0
        0xb570, // 0c: push    {r4, r5, r6, lr}
        0xb084, // 0e: sub     sp, #16
        0xeb07, 0x0485, // 10: add.w   r4, r7, r5, lsl #2
        0x6820, // 14: ldr     r0, [r4, #0]
        0x6861, // 16: ldr     r1, [r4, #4]
        0x9001, // 18: str     r0, [sp, #4]
        0x1840, // 1a: adds    r0, r0, r1
        0x60a0, // 1c: str     r0, [r4, #8]
        0x89a2, // 1e: ldrh    r2, [r4, #12]
        0x7be3, // 20: ldrb    r3, [r4, #15]
        0x441a, // 22: add     r2, r3
        0x8262, // 24: strh    r2, [r4, #18]
        0xf857, 0x1023, // 26: ldr.w   r1, [r7, r3, lsl #2]
        0x9801, // 2a: ldr     r0, [sp, #4]
        0x4048, // 2c: eors    r0, r1
        0xf8c4, offset, // 2e: str.w   r0, [r4, #offset]
        0xf994, 0x1015, // 32: ldrsb.w r1, [r4, #21]
        0x75e1, // 36: strb    r1, [r4, #23]
        0xe9d4, 0x0106, // 38: ldrd    r0, r1, [r4, #24]
        0xe9c4, 0x1008, // 3c: strd    r1, r0, [r4, #32]
        0xb004, // 40: add     sp, #16
        0xe8bd, 0x4070, // 42: ldmia.w sp!, {r4, r5, r6, lr}
        0x3501, // 46: adds    r5, #1
        0xf3c5, 0x0509, // 48: ubfx    r5, r5, #0, #10
        0xe7de, // 4a: b.n     c
    ])
}

/// The literal and match loops of a byte-wise decompressor: post-indexed
/// byte loads and stores.
fn copy_program() -> Vec<u8> {
    thumb(&[
        0xf44f, 0x3880, // 00: mov.w   r8, #65536
        0xf44f, 0x39c0, // 04: mov.w   r9, #98304
        0x4640, // 08: mov     r0, r8
        0x4649, // 0a: mov     r1, r9
        0xf508, 0x5780, // 0c: add.w   r7, r8, #4096
        0xf810, 0x2b01, // 10: ldrb.w  r2, [r0], #1
        0xf002, 0x0307, // 14: and.w   r3, r2, #7
        0x3301, // 18: adds    r3, #1
        0xf810, 0x4b01, // 1a: ldrb.w  r4, [r0], #1
        0xf801, 0x4b01, // 1e: strb.w  r4, [r1], #1
        0x3b01, // 22: subs    r3, #1
        0xd1f9, // 24: bne.n   1a
        0x08d3, // 26: lsrs    r3, r2, #3
        0x3302, // 28: adds    r3, #2
        0x7804, // 2a: ldrb    r4, [r0, #0]
        0xf004, 0x043f, // 2c: and.w   r4, r4, #63
        0x3401, // 30: adds    r4, #1
        0x1b0d, // 32: subs    r5, r1, r4
        0x454d, // 34: cmp     r5, r9
        0xbf38, // 36: it      cc
        0x464d, // 38: movcc   r5, r9
        0xf815, 0x6b01, // 3a: ldrb.w  r6, [r5], #1
        0xf801, 0x6b01, // 3e: strb.w  r6, [r1], #1
        0x3b01, // 42: subs    r3, #1
        0xd1f9, // 44: bne.n   3a
        0x42b8, // 46: cmp     r0, r7
        0xd3e2, // 48: bcc.n   10
        0xe7dd, // 4a: b.n     8
    ])
}

/// Every byte of RAM a program could have written.
fn memory(m: &Machine) -> Vec<u32> {
    (0x8000 - 0x100..0x8000)
        .chain(0x1_0000..0x1_2000)
        .chain(0x1_8000..0x1_c000)
        .step_by(4)
        .map(|at| m.word(at))
        .collect()
}

fn compare_with_memory(a: &Machine, b: &Machine, ticks: u64) {
    compare(a, b, ticks);
    assert!(memory(a) == memory(b), "memory after a budget of {ticks}");
}

#[test]
fn thumb2_loads_and_stores_match_the_interpreter_at_every_cut() {
    for cfg in parts() {
        for program in [memory_program(), copy_program()] {
            let bytes = image(&program);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                compare_with_memory(&reference, &target, 4096);
                // A budget that ends between two accesses of one instruction
                // is the cut that matters here: the pair of `LDRD`, the four
                // of `PUSH`.
                for n in 0..300 {
                    compare_with_memory(&reference, &target, n % 11 + 1);
                }
                compare_with_memory(&reference, &target, 20_000);
                let stats = target.cpu.jit_stats().unwrap();
                assert!(
                    stats.retired > 4 * stats.interpreted,
                    "the accesses were not translated: {stats:?}"
                );
            }
        }
    }
}

/// A word or halfword at an odd address costs one tick per byte. A
/// budget may end in that instruction, including on a native back edge.
#[test]
fn ordinary_unaligned_transfers_stay_in_the_block_and_charge_each_byte() {
    let bytes = image(&thumb(&[
        0xf44f, 0x3780, // 00: mov.w r7, #65536
        0x3501, // 04: adds r5, #1
        0xf8d7, 0x0001, // 06: ldr.w r0, [r7, #1]
        0x1940, // 0a: adds r0, r0, r5
        0xf8c7, 0x0103, // 0c: str.w r0, [r7, #259]
        0xf8b7, 0x1105, // 10: ldrh.w r1, [r7, #261]
        0xf8a7, 0x1003, // 14: strh.w r1, [r7, #3]
        0xf9b7, 0x2003, // 18: ldrsh.w r2, [r7, #3]
        0xe7f2, // 1c: b.n 4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            compare_with_memory(&reference, &target, 30_000);
            let stats = target.cpu.jit_stats().unwrap();
            // Allow for the native engine's initial visits in the
            // interpreter. Once warm all five transfers should stay in IR.
            assert!(stats.retired > 20 * stats.interpreted, "{stats:?}");
            for ticks in (1..=37).cycle().take(150) {
                compare_with_memory(&reference, &target, ticks);
            }
        }
    }
}

/// User-mode hosts can attach an exclusive monitor even on a solo core.
/// Ordinary loads never notify it. The aligned store makes the values
/// observable and keeps the loop dependent on both unaligned reads.
#[test]
fn unaligned_loads_stay_translated_with_an_external_monitor() {
    use crate::aprofile::monitor::SharedMonitor;

    let bytes = image(&thumb(&[
        0xf44f, 0x3780, // 00: mov.w r7, #65536
        0xf8d7, 0x0001, // 04: ldr.w r0, [r7, #1]
        0xf9b7, 0x1003, // 08: ldrsh.w r1, [r7, #3]
        0x1840, // 0c: adds r0, r0, r1
        0x6038, // 0e: str r0, [r7]
        0xe7f8, // 10: b.n 4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let build = |engine| {
                let m = machine(cfg, &bytes, engine);
                m.cpu.attach_global_monitor(Arc::new(SharedMonitor::new(1)));
                m
            };
            let reference = build(Engine::Interp);
            let target = build(engine);
            compare_with_memory(&reference, &target, 30_000);
            let stats = target.cpu.jit_stats().unwrap();
            assert!(stats.retired > 20 * stats.interpreted, "{stats:?}");
            for ticks in 1..=37 {
                compare_with_memory(&reference, &target, ticks);
            }
        }
    }
}

/// A split transfer cannot borrow its first byte's physical address for a
/// second page. Page 1 maps to frame 37, or faults after the first byte.
/// Warm the last kibibyte on both sides of the read/write TLB first.
#[test]
fn an_unaligned_store_can_fault_after_writing_the_first_byte() {
    let mut program = paged_program(&[]);
    program.truncate(8 * 4); // enable translation, r10 = 0x100000
    program.extend(arm(&[
        0xe3a0_20d7, // mov r2, #0xd7
        0xe59a_1ff0, // ldr r1, [r10, #0xff0]
        0xe58a_1ff0, // str r1, [r10, #0xff0]
        0xe58a_2fff, // str r2, [r10, #0xfff]
        0xe59a_3fff, // ldr r3, [r10, #0xfff]
        0xeaff_fffa, // b   back to the warmup load
    ]));
    for fault in [false, true] {
        let mut bytes = paged_image(&program, 0x032);
        if fault {
            put_word(&mut bytes, 0x8004, 0);
        }
        let cfg = Config::CORTEX_A9;
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for ticks in [1024, 1, 6, 7, 9, 253, 2000] {
                compare(&reference, &target, ticks);
                for at in [0x100ffc, 0x101000, 0x125000] {
                    assert_eq!(reference.word(at), target.word(at), "at {at:#x}");
                }
            }
            assert_eq!(target.word(0x100ffc) >> 24, 0xd7);
            assert_eq!(target.cpu.reg(9) != 0, fault);
            if !fault {
                assert_eq!(target.cpu.reg(3), 0xd7);
            }
        }
    }
}

/// Strict alignment and the older rotate-on-load rule are still the
/// interpreter's, even with an ordinary RAM address and a warm block.
#[test]
fn unaligned_words_respect_alignment_faults_and_legacy_rotation() {
    let mut bytes = image(&arm(&[
        0xe3a0_a801, // mov r10, #0x10000
        0xe59a_0001, // ldr r0, [r10, #1]
        0xe58a_0023, // str r0, [r10, #0x23]
        0xeaff_fffc, // b   back to the load
    ]));
    put_word(&mut bytes, 0x10000, 0x12345678);
    with_abort_handler(&mut bytes);
    for (cfg, value, aborts) in [
        (Config::ARM926EJS, 0x78123456, false),
        (Config::CORTEX_A9.with_alignment_faults(true), 0, true),
    ] {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            compare_with_memory(&reference, &target, 4096);
            assert_eq!(target.cpu.reg(0), value);
            assert_eq!(target.cpu.reg(9) != 0, aborts);
        }
    }
}

/// An access to a hole still goes to the interpreter at the original
/// boundary after a run of unaligned transfers.
#[test]
fn an_access_a_block_cannot_serve_is_the_interpreters() {
    let mut bytes = image(&thumb(&[
        0xf44f, 0x3780, // 00: mov.w   r7, #65536
        0x3501, // 04: adds    r5, #1
        0xf8d7, 0x0001, // 06: ldr.w   r0, [r7, #1]      @ unaligned
        0xf8c7, 0x0102, // 0a: str.w   r0, [r7, #258]    @ unaligned
        0xf8b7, 0x1003, // 0e: ldrh.w  r1, [r7, #3]      @ unaligned
        0xe9d7, 0x2302, // 12: ldrd    r2, r3, [r7, #8]
        0x1949, // 16: adds    r1, r1, r5
        0xf5b5, 0x7f80, // 18: cmp.w   r5, #256
        0xd1f2, // 1c: bne.n   4
        0xf04f, 0x7680, // 1e: mov.w   r6, #0x1000000    @ nothing there
        0x60b5, // 22: str     r5, [r7, #8]
        0x6830, // 24: ldr     r0, [r6, #0]              @ aborts
        0xe7ed, // 26: b.n     4
    ]));
    // The Data Abort handler counts and returns past the load.
    put_word(&mut bytes, 0x10, 0xea00_001a); // b 0x80
    put_word(&mut bytes, 0x80, 0xe289_9001); // add r9,r9,#1
    put_word(&mut bytes, 0x84, 0xe25e_f006); // subs pc,lr,#6
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for n in 0..400 {
                compare_with_memory(&reference, &target, n % 13 + 1);
            }
            compare_with_memory(&reference, &target, 30_000);
            assert!(target.cpu.reg(9) > 0, "the abort was taken");
            assert_eq!(reference.cpu.bus_faults(), target.cpu.bus_faults());
            assert_translated(&target.cpu, engine);
        }
    }
}

/// A store into the block that is running, and into the one it chains to,
/// is executed as written from the next instruction boundary on.
#[test]
fn a_block_that_rewrites_itself_runs_the_new_code() {
    let bytes = image(&thumb(&[
        0xa705, // 00: add     r7, pc, #20        @ 0x18, the patch table
        0x2500, // 02: movs    r5, #0
        0x3501, // 04: adds    r5, #1             @ the loop
        0xf005, 0x0401, // 06: and.w   r4, r5, #1
        0xf837, 0x0014, // 0a: ldrh.w  r0, [r7, r4, lsl #1]
        0xa101, // 0e: add     r1, pc, #4         @ 0x14
        0x8008, // 10: strh    r0, [r1, #0]       @ rewrites the next but one
        0x46c0, // 12: nop
        0x3601, // 14: adds    r6, #1             @ or `adds r6, #3`
        0xe7f5, // 16: b.n     4
        0x3601, // 18: .short  adds r6, #1
        0x3603, // 1a: .short  adds r6, #3
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for n in 0..200 {
                compare(&reference, &target, n % 9 + 1);
            }
            compare(&reference, &target, 20_000);
            // Alternating by one and by three, so not a multiple of either
            // count alone.
            let (r5, r6) = (target.cpu.reg(5), target.cpu.reg(6));
            assert!(r5 > 100 && r6 > r5 && r6 < 3 * r5, "r5 {r5} r6 {r6}");
            assert_translated(&target.cpu, engine);
            // The store is generated code's own, where there is any.
            assert_inlined(&target.cpu, engine);
        }
    }
}

/// With the MMU on a block's accesses go through the TLB: a page that is
/// not in it yet is walked by the interpreter, and one that is not mapped
/// aborts there.
#[test]
fn translated_accesses_use_the_tlb_and_leave_walks_and_aborts_alone() {
    let mut paged = image(&mmu_program());
    tables(&mut paged, (0b11 << 4) | 0b10);
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = Machine::new(Config::ARM926EJS_MMU, &paged, true);
        let mut target = Machine::new(Config::ARM926EJS_MMU, &paged, true);
        target.cpu = target.cpu.with_engine(engine);
        for ticks in [1, 9, 15, 27, 4096, 11, 8192, 3, 20_000] {
            compare(&reference, &target, ticks);
            for offset in (0x10_0000..0x14_0000).step_by(0x400) {
                assert_eq!(reference.word(offset + 0x20), target.word(offset + 0x20));
            }
        }
        assert_eq!(
            reference.cpu.tlb_stats().1,
            target.cpu.tlb_stats().1,
            "walks"
        );
        let stats = target.cpu.jit_stats().unwrap();
        assert!(stats.retired > 4 * stats.interpreted, "{stats:?}");
    }
}

/// A device is the interpreter's: its accesses are made with the cycle count
/// where the interpreter has it, in the order the program makes them, between
/// instructions a block ran. And a store a block makes into RAM breaks an
/// exclusive reservation as the interpreter's does.
#[test]
fn device_accesses_and_exclusives_keep_their_place() {
    /// Records what it is asked, and when the asking core's own counter
    /// would say it was: the value written carries the loop count.
    #[derive(Debug)]
    struct Recorder(sync::Mutex<Vec<(u64, bool, u32)>>);
    impl MemOps for Recorder {
        fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            let mut log = self.0.lock();
            let n = log.len() as u32;
            log.push((offset, false, n));
            dst.copy_from_slice(&n.wrapping_mul(0x0101_0101).to_le_bytes()[..dst.len()]);
            Ok(())
        }
        fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
            let mut value = [0u8; 4];
            value[..src.len()].copy_from_slice(src);
            self.0
                .lock()
                .push((offset, true, u32::from_le_bytes(value)));
            Ok(())
        }
    }
    let bytes = image(&thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000   @ the device
        0xf44f, 0x3780, // 04: mov.w   r7, #65536
        0x3501, // 08: adds    r5, #1
        0x603d, // 0a: str     r5, [r7, #0]
        0x6035, // 0c: str     r5, [r6, #0]          @ device
        0x6870, // 0e: ldr     r0, [r6, #4]          @ device
        0x1940, // 10: adds    r0, r0, r5
        0x6078, // 12: str     r0, [r7, #4]
        0xe857, 0x1f02, // 14: ldrex   r1, [r7, #8]
        0x60bd, // 18: str     r5, [r7, #8]          @ breaks the reservation
        0xe847, 0x5202, // 1a: strex   r2, r5, [r7, #8]
        0x4414, // 1e: add     r4, r2
        0xe857, 0x1f03, // 20: ldrex   r1, [r7, #12]
        0x613d, // 24: str     r5, [r7, #16]         @ a neighbour
        0xe847, 0x5303, // 26: strex   r3, r5, [r7, #12]
        0x441c, // 2a: add     r4, r3
        0xe7ec, // 2c: b.n     8
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let build = |engine| {
                let m = machine(cfg, &bytes, engine);
                let device = Arc::new(Recorder(sync::Mutex::with_rank(
                    LockRank::DEVICE,
                    Vec::new(),
                )));
                m.space
                    .topology()
                    .map(
                        Region::io("recorder", 0x1000, Arc::clone(&device) as Arc<dyn MemOps>),
                        0x0200_0000,
                    )
                    .expect("maps");
                (m, device)
            };
            // One lock at a time: both are of the device rank.
            let log = |device: &Recorder| device.0.lock().clone();
            let (reference, seen) = build(Engine::Interp);
            let (target, got) = build(engine);
            for n in 0..300 {
                compare_with_memory(&reference, &target, n % 13 + 1);
                assert!(log(&seen) == log(&got), "the device's log");
            }
            compare_with_memory(&reference, &target, 20_000);
            assert!(log(&seen) == log(&got), "the device's log");
            assert!(got.0.lock().len() > 100);
            // r4 counts the `STREX`es that failed, and the one whose
            // reservation a block's store wrote over always does. (Whether
            // the neighbouring store breaks the other is the monitor's
            // granule; the engines agreeing on it is the comparison above.)
            let (r4, r5) = (target.cpu.reg(4), target.cpu.reg(5));
            assert!(r5 > 100 && r4 + 1 >= r5, "r4 {r4} r5 {r5}");
            assert_translated(&target.cpu, engine);
            // And where there is generated code, it is generated code that
            // made the store that broke it. (The program's only loads are
            // of the device and exclusive.)
            let (loads, stores) = target.cpu.jit_inlined();
            assert_eq!(loads, 0);
            assert_eq!(stores > 0, NATIVE && engine == Engine::JitHost);
        }
    }
}

/// A store into a mapping that is not writable RAM is not a block's to make.
#[test]
fn a_store_to_read_only_memory_is_the_interpreters() {
    let bytes = image(&thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000   @ the ROM
        0x3501, // 04: adds    r5, #1
        0x6830, // 06: ldr     r0, [r6, #0]
        0x6035, // 08: str     r5, [r6, #0]
        0x6831, // 0a: ldr     r1, [r6, #0]
        0x1840, // 0c: adds    r0, r0, r1
        0xe7f9, // 0e: b.n     4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let build = |engine| {
                let m = machine(cfg, &bytes, engine);
                let rom = Arc::new(rsemu_core::space::RomStore::new(alloc::vec![0x5a; 0x1000]));
                m.space
                    .topology()
                    .map(
                        Region::rom("rom", rom, rsemu_core::space::RomWrite::Ignore),
                        0x0200_0000,
                    )
                    .expect("maps");
                m
            };
            let reference = build(Engine::Interp);
            let target = build(engine);
            for n in 0..200 {
                compare(&reference, &target, n % 7 + 1);
            }
            compare(&reference, &target, 10_000);
            assert_eq!(reference.cpu.bus_faults(), target.cpu.bus_faults());
            assert_eq!(target.cpu.reg(1), 0x5a5a_5a5a, "the ROM is unchanged");
        }
    }
}

// ---------------------------------------------------------------------------
// Calls, returns, switches, conditional accesses, multiplies and divides
// ---------------------------------------------------------------------------

/// Calls with a frame returning through `POP {.., pc}`, leaves returning
/// with `BX lr`, a call through a register and a return through a reloaded
/// LR.
fn call_program() -> Vec<u8> {
    thumb(&[
        0xf44f, 0x4000, // 00: mov.w   r0, #32768
        0x4685, // 04: mov     sp, r0
        0x2400, // 06: movs    r4, #0
        0x2600, // 08: movs    r6, #0
        0xf20f, 0x0732, // 0a: addw    r7, pc, #50
        0xf047, 0x0701, // 0e: orr.w   r7, r7, #1
        0x3401, // 12: adds    r4, #1
        0x4620, // 14: mov     r0, r4
        0xf000, 0xf808, // 16: bl      2a
        0x1836, // 1a: adds    r6, r6, r0
        0xf014, 0x0f03, // 1c: tst.w   r4, #3
        0xd1f7, // 20: bne.n   12
        0x4630, // 22: mov     r0, r6
        0x47b8, // 24: blx     r7
        0x4046, // 26: eors    r6, r0
        0xe7f3, // 28: b.n     12
        0xb530, // 2a: push    {r4, r5, lr}
        0x4604, // 2c: mov     r4, r0
        0xf000, 0xf806, // 2e: bl      3e
        0x4605, // 32: mov     r5, r0
        0x1ce0, // 34: adds    r0, r4, #3
        0xf000, 0xf806, // 36: bl      46
        0x4428, // 3a: add     r0, r5
        0xbd30, // 3c: pop     {r4, r5, pc}
        0xea80, 0x00d0, // 3e: eor.w   r0, r0, r0, lsr #3
        0x3007, // 42: adds    r0, #7
        0x4770, // 44: bx      lr
        0xb580, // 46: push    {r7, lr}
        0x0081, // 48: lsls    r1, r0, #2
        0x4408, // 4a: add     r0, r1
        0xf7ff, 0xfff7, // 4c: bl      3e
        0xf8dd, 0xe004, // 50: ldr.w   lr, [sp, #4]
        0xf85d, 0x7b08, // 54: ldr.w   r7, [sp], #8
        0x4770, // 58: bx      lr
    ])
}

/// Two dense switches, through `TBB` and through `TBH`.
fn switch_program() -> Vec<u8> {
    thumb(&[
        0x2400, // 00: movs    r4, #0
        0x2600, // 02: movs    r6, #0
        0x3401, // 04: adds    r4, #1
        0xea84, 0x00d4, // 06: eor.w   r0, r4, r4, lsr #3
        0xf000, 0x0007, // 0a: and.w   r0, r0, #7
        0xe8df, 0xf000, // 0e: tbb     [pc, r0]
        0x0604, // 12: (table)
        0x0b09, // 14: (table)
        0x060e, // 16: (table)
        0x0410, // 18: (table)
        0x3601, // 1a: adds    r6, #1
        0xe00a, // 1c: b.n     34
        0xea86, 0x0684, // 1e: eor.w   r6, r6, r4, lsl #2
        0xe007, // 22: b.n     34
        0x1b36, // 24: subs    r6, r6, r4
        0xe005, // 26: b.n     34
        0xeb06, 0x0646, // 28: add.w   r6, r6, r6, lsl #1
        0xe002, // 2c: b.n     34
        0x43f6, // 2e: mvns    r6, r6
        0xe000, // 30: b.n     34
        0xba36, // 32: rev     r6, r6
        0xf3c6, 0x1101, // 34: ubfx    r1, r6, #4, #2
        0xe8df, 0xf011, // 38: tbh     [pc, r1, lsl #1]
        0x0004, // 3c: (table)
        0x0006, // 3e: (table)
        0x0009, // 40: (table)
        0x000c, // 42: (table)
        0x3603, // 44: adds    r6, #3
        0xe7dd, // 46: b.n     4
        0xeb06, 0x1674, // 48: add.w   r6, r6, r4, ror #5
        0xe7da, // 4c: b.n     4
        0xf486, 0x46aa, // 4e: eor.w   r6, r6, #21760
        0xe7d7, // 52: b.n     4
        0x3e01, // 54: subs    r6, #1
        0xe7d5, // 56: b.n     4
    ])
}

/// Conditional loads and stores in `IT` blocks.
fn conditional_program() -> Vec<u8> {
    thumb(&[
        0xf44f, 0x3780, // 00: mov.w   r7, #65536
        0x2500, // 04: movs    r5, #0
        0x2600, // 06: movs    r6, #0
        0x3501, // 08: adds    r5, #1
        0xf005, 0x00ff, // 0a: and.w   r0, r5, #255
        0xf857, 0x1020, // 0e: ldr.w   r1, [r7, r0, lsl #2]
        0xf015, 0x0f04, // 12: tst.w   r5, #4
        0xbf14, // 16: ite     ne
        0xf847, 0x5020, // 18: strne.w r5, [r7, r0, lsl #2]
        0x687a, // 1c: ldreq   r2, [r7, #4]
        0x4291, // 1e: cmp     r1, r2
        0xbf84, // 20: itt     hi
        0x60b9, // 22: strhi   r1, [r7, #8]
        0x7a7b, // 24: ldrbhi  r3, [r7, #9]
        0x08a8, // 26: lsrs    r0, r5, #2
        0xbf2a, // 28: itet    cs
        0x89b9, // 2a: ldrhcs  r1, [r7, #12]
        0x743d, // 2c: strbcc  r5, [r7, #16]
        0x1876, // 2e: addcs   r6, r6, r1
        0x2b00, // 30: cmp     r3, #0
        0xbf08, // 32: it      eq
        0xf8d7, 0x3400, // 34: ldreq.w r3, [r7, #1024]
        0x441e, // 38: add     r6, r3
        0xea96, 0x0f45, // 3a: teq     r6, r5, lsl #1
        0xbf44, // 3e: itt     mi
        0xf8c7, 0x6400, // 40: strmi.w r6, [r7, #1024]
        0x81be, // 44: strhmi  r6, [r7, #12]
        0xe7df, // 46: b.n     8
    ])
}

/// `MUL`, `UDIV` with `MLS`, `UMULL`, `MLA`, `SDIV`, `MULS` and `SMULL`.
fn multiply_program() -> Vec<u8> {
    thumb(&[
        0xf647, 0x18b1, // 00: movw    r8, #31153
        0xf6c9, 0x6837, // 04: movt    r8, #40503
        0x270a, // 08: movs    r7, #10
        0x2500, // 0a: movs    r5, #0
        0x2601, // 0c: movs    r6, #1
        0x3501, // 0e: adds    r5, #1
        0xfb05, 0xf008, // 10: mul.w   r0, r5, r8
        0xea80, 0x30d0, // 14: eor.w   r0, r0, r0, lsr #15
        0xf240, 0x31e8, // 18: movw    r1, #1000
        0xfbb0, 0xf2f1, // 1c: udiv    r2, r0, r1
        0xfb02, 0x0311, // 20: mls     r3, r2, r1, r0
        0xfba0, 0x1208, // 24: umull   r1, r2, r0, r8
        0x441e, // 28: add     r6, r3
        0x4416, // 2a: add     r6, r2
        0xfb06, 0x1607, // 2c: mla     r6, r6, r7, r1
        0xfb96, 0xf0f7, // 30: sdiv    r0, r6, r7
        0x4368, // 34: muls    r0, r5
        0xfb80, 0x2306, // 36: smull   r2, r3, r0, r6
        0x405e, // 3a: eors    r6, r3
        0xe7e7, // 3c: b.n     e
    ])
}

/// ARM and Thumb code calling each other every way there is: `BLX` through
/// a register and to an immediate in both directions, `BX`, a jump table
/// through the ALU, `MOV pc` and `LDR pc` under a condition, `POP {.., pc}`
/// into either state, and conditional loads, stores, multiplies and
/// register-controlled shifts in ARM state.
fn interworking_program() -> Vec<u8> {
    let mut program = arm(&[
        0xe3a0_d902, // 00: mov     sp, #32768
        0xe3a0_4000, // 04: mov     r4, #0
        0xe3a0_6000, // 08: mov     r6, #0
        0xe3a0_7801, // 0c: mov     r7, #65536
        0xe284_4001, // 10: add     r4, r4, #1
        0xe28f_00bc, // 14: add     r0, pc, #188
        0xe380_0001, // 18: orr     r0, r0, #1
        0xe12f_ff30, // 1c: blx     r0
        0xe086_6000, // 20: add     r6, r6, r0
        0xe1a0_0004, // 24: mov     r0, r4
        0xfa00_002f, // 28: blx     ec
        0xe026_6000, // 2c: eor     r6, r6, r0
        0xe28f_106c, // 30: add     r1, pc, #108
        0xe1a0_e00f, // 34: mov     lr, pc
        0xe12f_ff11, // 38: bx      r1
        0xe204_2003, // 3c: and     r2, r4, #3
        0xe08f_f102, // 40: add     pc, pc, r2, lsl #2
        0xe320_f000, // 44: nop     {0}
        0xea00_0002, // 48: b       58
        0xea00_0003, // 4c: b       60
        0xea00_0007, // 50: b       74
        0xea00_000c, // 54: b       8c
        0xe286_6001, // 58: add     r6, r6, #1
        0xea00_000b, // 5c: b       90
        0xe314_0004, // 60: tst     r4, #4
        0xe28f_3024, // 64: add     r3, pc, #36
        0x11a0_f003, // 68: movne   pc, r3
        0xe246_6003, // 6c: sub     r6, r6, #3
        0xea00_0006, // 70: b       90
        0xe28f_3014, // 74: add     r3, pc, #20
        0xe587_3020, // 78: str     r3, [r7, #32]
        0xe314_0008, // 7c: tst     r4, #8
        0x0597_f020, // 80: ldreq   pc, [r7, #32]
        0xe1e0_6006, // 84: mvn     r6, r6
        0xe597_f020, // 88: ldr     pc, [r7, #32]
        0xeb00_0009, // 8c: bl      b8
        0xe356_0000, // 90: cmp     r6, #0
        0x4587_6004, // 94: strmi   r6, [r7, #4]
        0x5597_5004, // 98: ldrpl   r5, [r7, #4]
        0x1006_0694, // 9c: mulne   r6, r4, r6
        0xeaff_ffda, // a0: b       10
        0xe310_0001, // a4: tst     r0, #1
        0x1597_2008, // a8: ldrne   r2, [r7, #8]
        0x0587_0008, // ac: streq   r0, [r7, #8]
        0x1086_6012, // b0: addne   r6, r6, r2, lsl r0
        0xe12f_ff1e, // b4: bx      lr
        0xe92d_4030, // b8: push    {r4, r5, lr}
        0xe28f_0014, // bc: add     r0, pc, #20
        0xe380_0001, // c0: orr     r0, r0, #1
        0xe1a0_e00f, // c4: mov     lr, pc
        0xe12f_ff10, // c8: bx      r0
        0xe085_4096, // cc: umull   r4, r5, r6, r0
        0xe086_6005, // d0: add     r6, r6, r5
        0xe8bd_8030, // d4: pop     {r4, r5, pc}
    ]);
    let halves: [u16; 16] = [
        0xb510, // d8: push    {r4, lr}
        0x4604, // da: mov     r4, r0
        0xf7ff, 0xefe2, // dc: blx     a4
        0xf000, 0xf802, // e0: bl      e8
        0x19a0, // e4: adds    r0, r4, r6
        0xbd10, // e6: pop     {r4, pc}
        0x3401, // e8: adds    r4, #1
        0x46f7, // ea: mov     pc, lr
        0x0040, // ec: lsls    r0, r0, #1
        0xbf28, // ee: it      cs
        0x4770, // f0: bxcs    lr
        0x3005, // f2: adds    r0, #5
        0x4770, // f4: bx      lr
        0xbf00, // f6: nop
    ];
    program.extend(halves.iter().flat_map(|h| h.to_le_bytes()));
    program
}

#[test]
fn calls_switches_and_guarded_instructions_match_at_every_cut() {
    for cfg in parts() {
        for (n, program) in [
            call_program(),
            switch_program(),
            conditional_program(),
            multiply_program(),
            interworking_program(),
        ]
        .into_iter()
        .enumerate()
        {
            let bytes = image(&program);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                compare_with_memory(&reference, &target, 4096);
                // Every phase against every small budget: between the
                // accesses of a `POP` that returns, between a table load and
                // its branch, between a multiply's cycles.
                let mut states = [false; 2];
                for k in 0..500 {
                    compare_with_memory(&reference, &target, k % 13 + 1);
                    states[usize::from(reference.cpu.is_thumb())] = true;
                }
                compare_with_memory(&reference, &target, 30_000);
                // A part without the divide takes the Undefined Instruction
                // exception and stays in its vector.
                if reference.cpu.pc() < 0x20 {
                    assert!(n == 3, "program {n} left for a vector");
                    continue;
                }
                assert!(states[1], "program {n} never stopped in Thumb state");
                assert!(n != 4 || states[0], "never stopped in ARM state");
                let stats = target.cpu.jit_stats().unwrap();
                assert!(
                    stats.retired > 20 * stats.interpreted,
                    "program {n} was not translated: {stats:?}"
                );
                // The two that keep everything in registers can be put back
                // where they were: memory is not in a core's snapshot.
                if n == 1 || n == 3 {
                    let saved = snapshot(&target.cpu);
                    target.cpu.run(8192);
                    restore(&target.cpu, &saved);
                    restore(&reference.cpu, &saved);
                    compare(&reference, &target, 8192);
                }
            }
        }
    }
}

/// A multiply's cost is the multiplier's: one cycle and one more for each
/// further byte of `Rs` that is not all sign -- or, for the unsigned long
/// forms, not all zero. A block charges exactly that.
#[test]
fn a_multiply_in_a_block_costs_what_its_multiplier_says() {
    // muls r0, r1 ; mul r2, r1, r3 ; umull r4, r5, r1, r3 ; smull r6, r7, r1, r3
    // mla r2, r1, r3, r2 ; mls r2, r1, r3, r2 ; umlal r4, r5, r1, r3 ; b .-26
    let halves = [
        0x4348, 0xfb01, 0xf203, 0xfba1, 0x4503, 0xfb81, 0x6703, 0xfb01, 0x2203, 0xfb01, 0x2213,
        0xfbe1, 0x4503, 0xe7f1,
    ];
    let bytes = image(&thumb(&halves));
    let multipliers = [
        0u32,
        1,
        0x7f,
        0x80,
        0xff,
        0x100,
        0x7fff,
        0x8000,
        0xffff,
        0x1_0000,
        0x7f_ffff,
        0x80_0000,
        0xff_ffff,
        0x100_0000,
        0x7fff_ffff,
        0x8000_0000,
        0xff00_0000,
        0xff80_0000,
        0xffff_0000,
        0xffff_8000,
        0xffff_ff00,
        0xffff_ff80,
        0xffff_ffff,
        0x1234_5678,
    ];
    let mut costs = alloc::collections::BTreeSet::new();
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            for &rs in &multipliers {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                // Through the veneer, then the multiplier in every role.
                compare(&reference, &target, 20);
                for m in [&reference, &target] {
                    m.cpu.set_reg(0, rs);
                    m.cpu.set_reg(1, 0x0003_0201);
                    m.cpu.set_reg(3, rs);
                }
                let before = reference.cpu.cycles();
                // Often enough for the engine to have translated the loop.
                compare(&reference, &target, 3000);
                costs.insert(reference.cpu.cycles() - before);
                for k in 0..40 {
                    compare(&reference, &target, k % 5 + 1);
                }
                assert_translated(&target.cpu, engine);
            }
        }
    }
    assert!(
        costs.len() > 4,
        "the multipliers all cost the same: {costs:?}"
    );
}

/// A divide by zero gives zero and the one signed overflow wraps; neither is
/// something the host's divide may be asked for.
#[test]
fn a_divide_in_a_block_has_the_architectures_corners() {
    // udiv r2, r0, r1 ; sdiv r3, r0, r1 ; adds r4, r2, r3 ; b .-10
    let halves = [0xfbb0, 0xf2f1, 0xfb90, 0xf3f1, 0x18d4, 0xe7f9];
    let bytes = image(&thumb(&halves));
    let values = [
        0u32,
        1,
        2,
        7,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0xffff_fff9,
    ];
    for cfg in parts() {
        // Not every part with Thumb-2 has the divide.
        let probe = machine(cfg, &bytes, Engine::Interp);
        probe.cpu.run(12);
        if probe.cpu.pc() < 0x20 {
            continue;
        }
        for engine in [Engine::Jit, Engine::JitHost] {
            for &n in &values {
                for &m in &values {
                    let reference = machine(cfg, &bytes, Engine::Interp);
                    let target = machine(cfg, &bytes, engine);
                    compare(&reference, &target, 20);
                    for machine in [&reference, &target] {
                        machine.cpu.set_reg(0, n);
                        machine.cpu.set_reg(1, m);
                    }
                    compare(&reference, &target, 1000);
                    let want = n.checked_div(m).unwrap_or(0);
                    assert_eq!(target.cpu.reg(2), want, "{n:#x} / {m:#x}");
                    let want = match m {
                        0 => 0,
                        _ => (n as i32).wrapping_div(m as i32) as u32,
                    };
                    assert_eq!(target.cpu.reg(3), want, "{n:#x} / {m:#x} signed");
                    assert_translated(&target.cpu, engine);
                }
            }
        }
    }
}

/// A return or an indirect call to an address the state it selects cannot
/// fetch from, into a hole, or into the middle of an `IT` block's code, is
/// taken by the block and what follows is the interpreter's.
#[test]
fn an_indirect_branch_to_anywhere_is_what_the_interpreter_makes_of_it() {
    // At 0x28, and round again while r1 says so; behind it ARM code that an
    // unaligned fetch would read as something else.
    let bytes = image(&thumb(&[
        0x3001, // 28: adds r0, #1
        0x4708, // 2a: bx   r1
        0x2001, 0xe28f, // 2c: add r2, pc, #1
        0x3001, 0xe283, // 30: add r3, r3, #1
        0x4002, 0xe084, // 34: add r4, r4, r2
        0xff15, 0xe12f, // 38: bx  r5 -- back to the loop, so each target is hot
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            for target_pc in [
                0x28u32, // Thumb code, as ARM
                0x2b,    // the middle of an instruction
                0x2c,    // ARM code
                0x2d,    // ARM code, as Thumb
                0x2e,    // ARM state at an address that is not a word's
                0x32,
                0x0010_0000, // past the end of memory
                0x0010_0001,
                0xffff_fffe,
                0xffff_ffff,
            ] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                // Round the loop behind the `BX` until it is translated.
                for m in [&reference, &target] {
                    m.cpu.set_reg(1, 0x29);
                    m.cpu.set_reg(5, 0x29);
                }
                compare(&reference, &target, 400);
                for m in [&reference, &target] {
                    m.cpu.set_reg(1, target_pc);
                }
                for k in 0..24 {
                    compare(&reference, &target, k % 3 + 1);
                }
                compare(&reference, &target, 3000);
                for k in 0..24 {
                    compare(&reference, &target, k % 5 + 1);
                }
            }
        }
    }
}

/// The flags of a long multiply are the 64-bit result's: a product whose
/// low word is zero is not zero.
#[test]
fn a_long_multiply_sets_its_flags_from_all_sixty_four_bits() {
    let program = arm(&[
        0xe094_5391, // 20: umulls r5, r4, r1, r3
        0x0286_6001, // 24: addeq  r6, r6, #1
        0x4287_7001, // 28: addmi  r7, r7, #1
        0xe0d4_5391, // 2c: smulls r5, r4, r1, r3
        0x0286_6001, // 30: addeq  r6, r6, #1
        0x4287_7001, // 34: addmi  r7, r7, #1
        0xeaff_fff8, // 38: b      20
    ]);
    let bytes = image(&program);
    let mut parts = parts();
    parts.push(Config::ARM1176JZFS);
    for cfg in parts {
        for engine in [Engine::Jit, Engine::JitHost] {
            for (a, b) in [
                (0x1_0000u32, 0x1_0000u32),
                (0x8000_0000, 2),
                (0, 5),
                (0xffff_ffff, 0xffff_ffff),
                (0x8000_0000, 0x8000_0000),
                (0x4000_0000, 0xffff_fffc),
            ] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                for m in [&reference, &target] {
                    m.cpu.set_reg(1, a);
                    m.cpu.set_reg(3, b);
                }
                compare(&reference, &target, 3000);
                for k in 0..30 {
                    compare(&reference, &target, k % 5 + 1);
                }
                assert_translated(&target.cpu, engine);
            }
        }
    }
}

/// A source the guard has passed is entered again in the same run without
/// being read again -- unless the run stored into it. Here one block rewrites
/// another, which the run has already been through, and branches to it.
#[test]
fn a_store_into_a_block_the_run_has_been_through_is_seen_at_its_next_entry() {
    let halves = [
        0xf04f, 0x0328, // 00: mov.w r3, #40       the patched instruction
        0xf243, 0x0101, // 04: movw  r1, #12289    adds r0, #1
        0xf243, 0x0202, // 08: movw  r2, #12290    adds r0, #2
        0x3001, // 0c: adds r0, #1 -- at 0x34, and rewritten each round
        0xe7ff, // 0e: b    10
        0x3401, // 10: adds r4, #1
        0xf014, 0x0f01, // 12: tst.w r4, #1
        0xbf14, // 16: ite  ne
        0x8199, // 18: strhne r1, [r3, #12]
        0x819a, // 1a: strheq r2, [r3, #12]
        0xe7f6, // 1c: b    c
    ];
    let bytes = image(&thumb(&halves));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            // Long budgets: many rounds in one run.
            for _ in 0..8 {
                compare(&reference, &target, 5000);
            }
            for k in 0..60 {
                compare(&reference, &target, k % 9 + 1);
            }
            compare(&reference, &target, 5000);
            assert_translated(&target.cpu, engine);
            assert!(target.cpu.reg(0) > 1000, "the loop did not run");
        }
    }
}

/// ARM state: conditional loads, stores and block transfers, multiplies
/// under a condition, and every conditional way into the PC, in a random
/// order under random flags.
#[test]
fn random_arm_streams_with_guarded_instructions_match_at_ir_exits() {
    let mut seed = 0x51c0_ffeeu32;
    let mut random = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 4 ^ seed << 9
    };
    let mut parts = parts();
    parts.push(Config::ARM1176JZFS);
    let mut lifted = 0u64;
    for round in 0..120 {
        let mut words: Vec<u32> = Vec::new();
        while words.len() < 40 {
            let w = random();
            let x = random();
            let cond = if w & 3 == 0 { 14 } else { (w >> 2) % 15 } << 28;
            let low = |v: u32| v & 7;
            // Where this group ends, for the ones that jump: a group is
            // followed by at least four more words.
            match (w >> 8) % 16 {
                // Flags to predicate the rest on.
                0 | 1 => words.push(0xe150_0000 | (low(x) << 16) | low(x >> 4)), // cmp
                // ldr/str/ldrb/strb, immediate offset from r11.
                2..=4 => {
                    let byte = x >> 8 & 1;
                    let load = x >> 9 & 1;
                    let offset =
                        (x >> 16 & 0xff) & if byte == 1 || x & 0x40 != 0 { !0 } else { !3 };
                    words.push(
                        cond | 0x0580_b000 | (byte << 22) | (load << 20) | (low(x) << 12) | offset,
                    );
                }
                // ldrh/strh/ldrsb/ldrsh.
                5 => {
                    let op = [0x01c0_b0b0u32, 0x01d0_b0b0, 0x01d0_b0d0, 0x01d0_b0f0]
                        [(x >> 8 & 3) as usize];
                    words.push(cond | op | (low(x) << 12) | ((x >> 16 & 7) << 1));
                }
                // A scaled register offset, post-indexed through r10.
                6 => {
                    let load = x >> 9 & 1;
                    words.push(cond | 0x0680_a100 | (load << 20) | (low(x) << 12) | 9);
                }
                // push/pop of low registers.
                7 => {
                    let list = (x >> 16 & 0xff).max(1);
                    words.push(
                        cond | if x & 0x100 == 0 {
                            0x092d_0000
                        } else {
                            0x08bd_0000
                        } | list,
                    );
                }
                // mul, mla, umull, smull, umlal, smlal, with and without S.
                8 | 9 => {
                    let op = (x >> 8) % 6;
                    let s = (x >> 12 & 1) << 20;
                    let (rd, rn) = (low(x), low(x >> 4));
                    let (rm, rs) = (low(x >> 16), low(x >> 20));
                    words.push(match op {
                        0 => cond | s | (rd << 16) | (rs << 8) | 0x90 | rm,
                        1 => {
                            cond | 0x0020_0000 | s | (rd << 16) | (rn << 12) | (rs << 8) | 0x90 | rm
                        }
                        _ => {
                            let rdlo = if rd == rn { (rn + 1) & 7 } else { rn };
                            cond | ((op + 2) << 21)
                                | s
                                | (rd << 16)
                                | (rdlo << 12)
                                | (rs << 8)
                                | 0x90
                                | rm
                        }
                    });
                }
                // A register-controlled shift under a condition.
                10 => words.push(
                    cond | 0x0080_0010
                        | ((x >> 8 & 1) << 20)
                        | (low(x) << 16)
                        | (low(x >> 4) << 12)
                        | (low(x >> 16) << 8)
                        | ((x >> 20 & 3) << 5)
                        | low(x >> 24),
                ),
                // add<c> pc, pc, #4*skip: forward through the ALU.
                11 => words.push(cond | 0x028f_f000 | (((x >> 8) % 3) * 4)),
                // add ip, pc, #n ; bx<c>/blx<c> ip.
                12 => {
                    let skip = (x >> 8) % 3;
                    words.push(0xe28f_c000 | (skip * 4));
                    words.push(cond | if x & 1 == 0 { 0x012f_ff1c } else { 0x012f_ff3c });
                }
                // ldr<c> pc, [pc] ; b over ; the address.
                13 => {
                    let skip = (x >> 8) % 3;
                    let here = 0x20 + words.len() as u32 * 4;
                    words.push(cond | 0x059f_f000);
                    words.push(0xea00_0000);
                    words.push(here + 12 + skip * 4);
                }
                // add ip, pc, #n ; str ip, [sp, #-4]! ; ldm<c> sp!, {pc}.
                14 => {
                    let skip = (x >> 8) % 3;
                    words.push(0xe28f_c004 + skip * 4);
                    words.push(0xe52d_c004);
                    words.push(cond | 0x08bd_8000);
                    // Not taken: drop the word again.
                    words.push(0xe28d_d004); // add sp, sp, #4
                }
                // A plain move or add, so the registers keep moving.
                _ => words.push(
                    cond | 0x0080_0000
                        | (low(x) << 16)
                        | (low(x >> 4) << 12)
                        | (x >> 8 & 0xf00)
                        | low(x >> 24),
                ),
            }
        }
        // Room for a forward jump from the last group to land in.
        words.extend([0xe1a0_0000; 4]); // nop
        let back = (words.len() as u32 + 2).wrapping_neg() & 0x00ff_ffff;
        words.push(0xea00_0000 | back);
        let mut bytes = image(&arm(&words));
        put_word(&mut bytes, 0x80, 0xe289_9001); // irq: add r9,r9,#1
        put_word(&mut bytes, 0x84, 0xe25e_f004); //      subs pc,lr,#4
        let cfg = parts[round % parts.len()];
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            let mut values = [0u32; 9];
            for v in &mut values {
                *v = random();
            }
            for m in [&reference, &target] {
                m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
                for (reg, v) in values.into_iter().enumerate() {
                    m.cpu.set_reg(reg as u8, v);
                }
                m.cpu.set_reg(9, 4);
                m.cpu.set_reg(10, 0x1_a800);
                m.cpu.set_reg(11, 0x1_a000);
                m.cpu.set_reg(13, 0x1_9000);
            }
            compare_with_memory(&reference, &target, 2048);
            for n in 0..40 {
                if n % 8 == 5 {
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
            lifted += target.cpu.jit_stats().unwrap().retired;
        }
    }
    assert!(
        lifted > 100_000,
        "only {lifted} instructions ran translated"
    );
}

/// ARM state: the four block-transfer modes, writeback before and after,
/// scaled register offsets, the halfword and doubleword forms and a literal.
#[test]
fn arm_loads_and_stores_match_the_interpreter_at_every_cut() {
    let bytes = image(&arm(&[
        0xe3a0_d906, // 00: mov   sp, #0x18000
        0xe3a0_7801, // 04: mov   r7, #0x10000
        0xe3a0_5000, // 08: mov   r5, #0
        0xe285_5001, // 0c: add   r5, r5, #1
        0xe80d_00a3, // 10: stmda sp, {r0, r1, r5, r7}
        0xe81d_005c, // 14: ldmda sp, {r2, r3, r4, r6}
        0xe98d_4024, // 18: stmib sp, {r2, r5, lr}
        0xe99d_0103, // 1c: ldmib sp, {r0, r1, r8}
        0xe92d_4070, // 20: push  {r4, r5, r6, lr}
        0xe8bd_4610, // 24: pop   {r4, r9, sl, lr}
        0xe887_0021, // 28: stm   r7, {r0, r5}
        0xe91d_000c, // 2c: ldmdb sp, {r2, r3}
        0xe797_0105, // 30: ldr   r0, [r7, r5, lsl #2]
        0xe527_0004, // 34: str   r0, [r7, #-4]!
        0xe497_1004, // 38: ldr   r1, [r7], #4
        0xe1d7_20b6, // 3c: ldrh  r2, [r7, #6]
        0xe157_30f2, // 40: ldrsh r3, [r7, #-2]
        0xe197_40d5, // 44: ldrsb r4, [r7, r5]
        0xe1c7_24b0, // 48: strh  r2, [r7, #64]
        0xe5c7_5051, // 4c: strb  r5, [r7, #81]
        0xe1c7_20d8, // 50: ldrd  r2, [r7, #8]
        0xe1c7_26f0, // 54: strd  r2, [r7, #96]
        0xe59f_600c, // 58: ldr   r6, [pc, #12]
        0xe088_8006, // 5c: add   r8, r8, r6
        0xe797_00c5, // 60: ldr   r0, [r7, r5, asr #1]  @ unaligned, mostly
        0xe205_50ff, // 64: and   r5, r5, #255
        0xeaff_ffe7, // 68: b     c
        0x1234_5678, // 6c: .word 0x12345678
    ]));
    let mut parts = parts();
    parts.push(Config::ARM1176JZFS);
    parts.push(Config::ARM926EJS_MMU);
    for cfg in parts {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for n in 0..300 {
                compare_with_memory(&reference, &target, n % 11 + 1);
            }
            compare_with_memory(&reference, &target, 20_000);
            let stats = target.cpu.jit_stats().unwrap();
            assert!(stats.retired > 4 * stats.interpreted, "{stats:?}");
        }
    }
}

/// A literal load in Thumb state is from `Align(PC, 4)`, whichever halfword
/// the instruction sits on.
#[test]
fn a_thumb_literal_load_is_from_the_aligned_pc() {
    let bytes = image(&thumb(&[
        0x3501, // 00: adds    r5, #1
        0x4805, // 02: ldr     r0, [pc, #20]     @ 18, from a halfword
        0xf8df, 0x1010, // 04: ldr.w   r1, [pc, #16]
        0xbf00, // 08: nop
        0x4a03, // 0a: ldr     r2, [pc, #12]     @ 18
        0xf8df, 0x300c, // 0c: ldr.w   r3, [pc, #12]     @ 1c
        0x1846, // 10: adds    r6, r0, r1
        0x18b6, // 12: adds    r6, r6, r2
        0x18f6, // 14: adds    r6, r6, r3
        0xe7f3, // 16: b.n     0
        0x3344, 0x1122, // 18: .word   0x11223344
        0x7788, 0x5566, // 1c: .word   0x55667788
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for n in 0..100 {
                compare(&reference, &target, n % 9 + 1);
            }
            compare(&reference, &target, 5000);
            assert_eq!(target.cpu.reg(2), 0x1122_3344);
            assert_eq!(target.cpu.reg(3), 0x5566_7788);
            let stats = target.cpu.jit_stats().unwrap();
            assert!(stats.retired > 4 * stats.interpreted, "{stats:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// The jump table and the inline tick flush (rsemu-jit 0.2.6)
// ---------------------------------------------------------------------------

/// Whether this build's `jit-host` runs native code, which is where a jump
/// table is.
const NATIVE: bool = cfg!(any(
    all(
        feature = "jit-x86",
        target_os = "linux",
        target_arch = "x86_64"
    ),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
));

/// That `engine` entered blocks through the jump table, where it has one.
fn assert_jumped(cpu: &Arm, engine: Engine) {
    if NATIVE && engine == Engine::JitHost {
        assert!(cpu.jit_jumped() > 0, "no block was entered by a jump");
    } else {
        assert_eq!(cpu.jit_jumped(), 0, "{engine:?} has no jump table");
    }
}

/// An IRQ handler out of every program's way, and the vector sent to it.
fn with_irq_handler(bytes: &mut [u8]) {
    put_word(bytes, 0x18, 0xea00_00fa); // b 0x408
    put_word(bytes, 0x408, 0xe289_9001); // add  r9, r9, #1
    put_word(bytes, 0x40c, 0xe25e_f004); // subs pc, lr, #4
}

/// Calls, returns and switches -- the exits a jump table serves -- under
/// every budget from one tick to thirteen, each of them long enough to stop
/// at every boundary of the program, with an interrupt taken at the
/// boundary each third budget ends on.
#[test]
fn jumps_match_the_interpreter_under_every_small_budget_and_interrupt() {
    for cfg in parts() {
        for (n, program) in [call_program(), switch_program(), interworking_program()]
            .into_iter()
            .enumerate()
        {
            let mut bytes = image(&program);
            with_irq_handler(&mut bytes);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                // Long runs first: the chains a table is filled and used in.
                for _ in 0..4 {
                    compare_with_memory(&reference, &target, 6000);
                }
                assert_jumped(&target.cpu, engine);
                for m in [&reference, &target] {
                    m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
                }
                for budget in 1..=13u64 {
                    for round in 0..90 {
                        let interrupt = round % 3 == 2;
                        for m in [&reference, &target] {
                            m.cpu.set_irq(interrupt);
                        }
                        compare(&reference, &target, budget);
                        if interrupt {
                            // Entry and no further: the handler would
                            // otherwise return into the raised line.
                            for m in [&reference, &target] {
                                m.cpu.set_irq(false);
                            }
                            compare(&reference, &target, 1);
                        }
                    }
                    // And a run that jumps, between the short ones.
                    compare_with_memory(&reference, &target, 3000 + budget);
                }
                assert!(target.cpu.reg(9) > 200, "program {n}: no interrupts");
                assert_translated(&target.cpu, engine);
            }
        }
    }
}

/// One address entered in ARM state and in Thumb state, turn about, inside
/// one run: the word there is an ARM instruction whose low half is a Thumb
/// one. The two are different blocks, and a jump to the address is to the
/// one for the state the exit left.
#[test]
fn one_address_entered_in_both_states_is_two_blocks() {
    let bytes = image(&arm(&[
        0xe285_5001, // 00: add  r5, r5, #1
        0xeb00_0001, // 04: bl   10          @ ARM state
        0xfa00_0000, // 08: blx  10          @ Thumb state
        0xeaff_fffb, // 0c: b    0
        0xe284_4770, // 10: add  r4, r4, #0x1c00000   @ Thumb: bx lr
        0xe12f_ff1e, // 14: bx   lr
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for _ in 0..6 {
                compare(&reference, &target, 5000);
            }
            for k in 0..120 {
                compare(&reference, &target, k % 13 + 1);
            }
            compare(&reference, &target, 5000);
            // Once a round, and never from the Thumb entry.
            assert_eq!(
                target.cpu.reg(4),
                target.cpu.reg(5).wrapping_mul(0x1c0_0000),
                "r5 = {}",
                target.cpu.reg(5)
            );
            assert!(target.cpu.reg(5) > 1000, "the loop did not run");
            assert_translated(&target.cpu, engine);
            assert_jumped(&target.cpu, engine);
        }
    }
}

/// A block the run has jumped to is rewritten by another every fourth
/// round, and reached again through a third. In the rounds between it is
/// entered by a jump; in the round of the store the entry between the store
/// and the rewritten block is the one that learns of the store, and what
/// was known of the rewritten block before it must not be used after.
#[test]
fn a_store_into_a_block_the_run_has_jumped_to_is_seen_through_another_block() {
    let halves = [
        0xf04f, 0x0328, // 00: mov.w r3, #40
        0xf243, 0x0101, // 04: movw  r1, #12289    adds r0, #1
        0xf243, 0x0202, // 08: movw  r2, #12290    adds r0, #2
        0x3001, // 0c: adds r0, #1 -- rewritten every fourth round
        0xe7ff, // 0e: b    10
        0x3401, // 10: adds r4, #1
        0xf014, 0x0f03, // 12: tst.w r4, #3
        0xd105, // 16: bne  24
        0xf014, 0x0f04, // 18: tst.w r4, #4
        0xbf14, // 1c: ite  ne
        0x8199, // 1e: strhne r1, [r3, #12]
        0x819a, // 20: strheq r2, [r3, #12]
        0xe7ff, // 22: b    24
        0x3501, // 24: adds r5, #1
        0xe7f1, // 26: b    c
    ];
    let bytes = image(&thumb(&halves));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for _ in 0..8 {
                compare(&reference, &target, 5000);
            }
            for k in 0..80 {
                compare(&reference, &target, k % 13 + 1);
            }
            compare(&reference, &target, 5000);
            assert_translated(&target.cpu, engine);
            assert_jumped(&target.cpu, engine);
            let rounds = target.cpu.reg(5);
            assert!(rounds > 1000, "the loop did not run");
            // One and two, four rounds each, on top of what the veneer left.
            let added = target.cpu.reg(0).wrapping_sub(START + 9);
            assert!(added.abs_diff(rounds / 2 * 3) <= 8, "{added} in {rounds}");
        }
    }
}

/// A block entered by a jump that stores into an instruction of its own,
/// further on: the run ends at the boundary after the store, as it does
/// when the block was stepped to, because a jump leaves the host knowing
/// which bytes the block it entered was made from.
#[test]
fn a_block_entered_by_a_jump_that_rewrites_itself_runs_the_new_code() {
    let halves = [
        0xf04f, 0x0328, // 00: mov.w r3, #40
        0xf243, 0x0101, // 04: movw  r1, #12289    adds r0, #1
        0xf240, 0x0203, // 08: movw  r2, #3        the other is adds r0, #2
        0x3401, // 0c: adds r4, #1
        0xf014, 0x0f03, // 0e: tst.w r4, #3
        0xbf04, // 12: itt  eq
        0x8319, // 14: strheq r1, [r3, #24]
        0x4051, // 16: eoreq  r1, r2
        0x3002, // 18: adds r0, #2 -- rewritten every fourth round, ahead of itself
        0xe7ff, // 1a: b    1c
        0x3501, // 1c: adds r5, #1
        0xe7f5, // 1e: b    c
    ];
    let bytes = image(&thumb(&halves));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for _ in 0..8 {
                compare(&reference, &target, 5000);
            }
            for k in 0..80 {
                compare(&reference, &target, k % 13 + 1);
            }
            compare(&reference, &target, 5000);
            assert_translated(&target.cpu, engine);
            assert_jumped(&target.cpu, engine);
            if NATIVE && engine == Engine::JitHost {
                assert!(target.cpu.jit_inlined().1 > 0, "the store was a call");
            }
            assert!(target.cpu.reg(5) > 1000, "the loop did not run");
        }
    }
}

/// Two entries whose sources share a slot of the engine's source table put
/// each other out of it at every call. Whichever way a block is reached, it
/// is the one for the bytes at its address.
#[test]
fn entries_that_share_a_source_slot_do_not_run_each_others_blocks() {
    let mut bytes = image(&thumb(&[
        0xf240, 0x1101, // 00: movw  r1, #0x101
        0xf244, 0x1203, // 04: movw  r2, #0x4103
        0x3401, // 08: adds  r4, #1
        0x4788, // 0a: blx   r1
        0x1836, // 0c: adds  r6, r6, r0
        0x4790, // 0e: blx   r2
        0x4046, // 10: eors  r6, r0
        0xe7f9, // 12: b     8
    ]));
    // 0x100 and 0x4102 in Thumb state: one slot.
    put(&mut bytes, 0x100, &[0xe0, 0x1c, 0x70, 0x47]); // adds r0, r4, #3 ; bx lr
    put(&mut bytes, 0x4102, &[0xa0, 0x00, 0x70, 0x47]); // lsls r0, r4, #2 ; bx lr
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for _ in 0..6 {
                compare(&reference, &target, 5000);
            }
            for k in 0..120 {
                compare(&reference, &target, k % 13 + 1);
            }
            compare(&reference, &target, 5000);
            assert!(target.cpu.reg(4) > 500, "the loop did not run");
            assert_translated(&target.cpu, engine);
        }
    }
}

/// The address a call goes to is mapped to another frame, holding other
/// code, every eighth round: the translation regime's own change, made by
/// the program between two runs of blocks. The block for the address is
/// the one for the frame it is mapped to now.
#[test]
fn a_call_target_remapped_between_runs_runs_the_code_it_maps_to() {
    let mut bytes = image(&arm(&[
        0xe3a0_0901, // 00: mov   r0, #0x4000
        0xee02_0f10, // 04: mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
        0xe3a0_0001, // 08: mov   r0, #1
        0xee03_0f10, // 0c: mcr   p15, 0, r0, c3, c0, 0   @ domain 0: client
        0xee11_0f10, // 10: mrc   p15, 0, r0, c1, c0, 0
        0xe380_0001, // 14: orr   r0, r0, #1
        0xee01_0f10, // 18: mcr   p15, 0, r0, c1, c0, 0   @ M
        0xe1a0_0000, // 1c: nop
        0xe1a0_0000, // 20: nop
        0xe3a0_a601, // 24: mov   r10, #0x100000
        0xe3a0_8902, // 28: mov   r8, #0x8000
        0xe598_2000, // 2c: ldr   r2, [r8]        @ the page's descriptor
        0xe598_3004, // 30: ldr   r3, [r8, #4]    @ and the next page's
        0xe284_4001, // 34: add   r4, r4, #1
        0xe1a0_e00f, // 38: mov   lr, pc
        0xe12f_ff1a, // 3c: bx    r10
        0xe086_6000, // 40: add   r6, r6, r0
        0xe314_0007, // 44: tst   r4, #7
        0x1aff_fff9, // 48: bne   34
        0xe588_3000, // 4c: str   r3, [r8]        @ the other frame
        0xee08_0f17, // 50: mcr   p15, 0, r0, c8, c7, 0   @ invalidate the TLBs
        0xe022_2003, // 54: eor   r2, r2, r3
        0xe022_3003, // 58: eor   r3, r2, r3
        0xe022_2003, // 5c: eor   r2, r2, r3
        0xeaff_fff3, // 60: b     34
    ]));
    tables(&mut bytes, (0b11 << 4) | 0b10);
    // Page 0 of the megabyte is frame 0x100000 and page 1 is 0x125000.
    put_word(&mut bytes, 0x10_0000, 0xe284_0001); // add r0, r4, #1
    put_word(&mut bytes, 0x10_0004, 0xe12f_ff1e); // bx  lr
    put_word(&mut bytes, 0x12_5000, 0xe264_0007); // rsb r0, r4, #7
    put_word(&mut bytes, 0x12_5004, 0xe12f_ff1e); // bx  lr
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = Machine::new(Config::ARM926EJS_MMU, &bytes, true);
        let mut target = Machine::new(Config::ARM926EJS_MMU, &bytes, true);
        target.cpu = target.cpu.with_engine(engine);
        for _ in 0..6 {
            compare(&reference, &target, 5000);
        }
        for k in 0..200 {
            compare(&reference, &target, k % 13 + 1);
        }
        compare(&reference, &target, 5000);
        assert!(target.cpu.reg(4) > 500, "the loop did not run");
        assert_translated(&target.cpu, engine);
    }
}

/// Each thing that makes a block boundary one a jump may not cross, one at
/// a time, asked of the host itself: several of them only another thread
/// can bring about in the middle of a run.
#[cfg(feature = "std")]
#[test]
fn a_jump_key_is_refused_wherever_a_step_would_not_go_straight_on() {
    use super::super::exec::engine::JumpProbe;
    for cfg in parts() {
        let m = machine(cfg, &image(&integer_program()), Engine::JitHost);
        m.cpu.set_cpsr(m.cpu.cpsr() & !(psr::I | psr::F));
        let ask = |probe| m.cpu.jump_key_probe(probe, &mut || ());
        let clear = ask(JumpProbe::Clear).expect("nothing in the way");
        // The instruction set and the validation of the sources are the key.
        let thumb = ask(JumpProbe::Thumb).expect("Thumb state is a key");
        assert_ne!(thumb, clear);
        let later = ask(JumpProbe::NextEpoch).expect("a later epoch is a key");
        assert_ne!(later, clear);
        assert_ne!(later, thumb);
        for probe in [
            JumpProbe::WroteCode,
            JumpProbe::InItBlock,
            JumpProbe::Stopped,
            JumpProbe::Spent,
            JumpProbe::RegimeMoved,
        ] {
            assert_eq!(ask(probe), None, "{probe:?}");
        }
        // The inputs another thread drives while the core runs.
        let with = |between: &mut dyn FnMut()| m.cpu.jump_key_probe(JumpProbe::Clear, between);
        assert_eq!(with(&mut || m.cpu.set_irq(true)), None, "IRQ");
        m.cpu.set_irq(false);
        assert_eq!(with(&mut || m.cpu.set_fiq(true)), None, "FIQ");
        m.cpu.set_fiq(false);
        assert_eq!(with(&mut || m.cpu.send_event()), None, "an event");
        assert!(m.cpu.event_pending());
        m.cpu.run_budget(1);
        // A change of the address map: nothing a block was made from stands.
        let mut more = Some(Region::ram("more", Arc::new(RamStore::new(0x1000))));
        let mut map = || {
            let region = more.take().expect("asked once");
            // From another thread, as it would be: this one holds the core.
            std::thread::scope(|scope| {
                scope.spawn(|| m.space.topology().map(region, 0x4000_0000).expect("maps"));
            });
        };
        assert_eq!(with(&mut map), None, "a remap");
        // And with all of it over, a boundary is a boundary again.
        assert_eq!(ask(JumpProbe::Clear), Some(clear));
    }
}

// ---------------------------------------------------------------------------
// Loads and stores generated code makes itself (rsemu-jit's `SubpageTlb`, shadowing
// the core's)
// ---------------------------------------------------------------------------

/// That `engine` made loads and stores in generated code, where it has
/// any, and that an engine without did not.
fn assert_inlined(cpu: &Arm, engine: Engine) {
    let (loads, stores) = cpu.jit_inlined();
    if NATIVE && engine == Engine::JitHost {
        assert!(
            loads > 0 && stores > 0,
            "{loads} loads and {stores} stores were made in generated code"
        );
    } else {
        assert_eq!((loads, stores), (0, 0), "{engine:?} has no generated code");
    }
}

/// [`machine`], and the RAM it runs over.
fn machine_over(cfg: Config, image: &[u8], engine: Engine) -> (Machine, Arc<RamStore>) {
    let ram = Arc::new(RamStore::new(RAM_SIZE));
    ram.write_at(0, image).expect("fits");
    let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .expect("maps");
    let cpu = Arm::new(cfg).with_engine(engine);
    cpu.attach_space(Arc::clone(&space));
    (Machine { cpu, space }, ram)
}

/// The pages of `ram` written since its log was cleared.
fn dirty(ram: &RamStore) -> Vec<u64> {
    let mut pages = Vec::new();
    ram.for_each_dirty_page(|page| pages.push(page));
    pages
}

/// A data abort handler that counts in r9 and goes on at the next
/// instruction, out of every program's way.
fn with_abort_handler(bytes: &mut [u8]) {
    put_word(bytes, 0x10, 0xea00_00fa); // b 0x400
    put_word(bytes, 0x400, 0xe289_9001); // add  r9, r9, #1
    put_word(bytes, 0x404, 0xe25e_f004); // subs pc, lr, #4
}

/// A store generated code makes is the core's own in everything but the
/// call: the RAM's dirty log has it, and a machine's global monitor is told
/// of it, as of the interpreter's, store for store.
#[test]
fn a_store_made_in_generated_code_owes_what_the_cores_own_does() {
    use crate::aprofile::monitor::GlobalMonitor;
    use rsemu_core::space::RequesterId;
    use rsemu_core::sync::{AtomicU64, Ordering};

    /// Every store it is told of, folded in order, and how many.
    #[derive(Debug, Default)]
    struct Told(AtomicU64, AtomicU64);
    impl GlobalMonitor for Told {
        fn mark(&self, _: RequesterId, _: u64, _: u32) {}
        fn store_exclusive(&self, _: RequesterId, _: u64, _: u32) -> bool {
            true
        }
        fn observe_store(&self, _: RequesterId, pa: u64, size: u32) {
            let folded = self.0.load(Ordering::Relaxed);
            self.0.store(
                folded
                    .rotate_left(7)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(pa * 8 + u64::from(size)),
                Ordering::Relaxed,
            );
            self.1.fetch_add(1, Ordering::Relaxed);
        }
    }
    let told = |t: &Told| (t.0.load(Ordering::Relaxed), t.1.load(Ordering::Relaxed));
    // Make the STR.W at 0x2e unaligned. Its four callbacks must stay
    // interleaved with the other stores just as in the interpreter.
    for cfg in parts() {
        for program in [
            memory_program(),
            copy_program(),
            memory_program_with_store(261),
        ] {
            let bytes = image(&program);
            for engine in [Engine::Jit, Engine::JitHost] {
                let build = |engine| {
                    let (m, ram) = machine_over(cfg, &bytes, engine);
                    let monitor = Arc::new(Told::default());
                    m.cpu
                        .attach_global_monitor(Arc::clone(&monitor) as Arc<dyn GlobalMonitor>);
                    ram.clear_dirty();
                    (m, ram, monitor)
                };
                let (reference, ram, seen) = build(Engine::Interp);
                let (target, target_ram, got) = build(engine);
                compare_with_memory(&reference, &target, 4096);
                for n in 0..300 {
                    compare_with_memory(&reference, &target, n % 11 + 1);
                    assert_eq!(told(&seen), told(&got), "the global monitor");
                }
                // A page the run has not written yet, written first by
                // generated code or by nobody.
                for ram in [&ram, &target_ram] {
                    ram.clear_dirty();
                }
                compare_with_memory(&reference, &target, 20_000);
                assert_eq!(told(&seen), told(&got), "the global monitor");
                assert!(told(&got).1 > 1000);
                assert_eq!(dirty(&ram), dirty(&target_ram), "the dirty log");
                assert!(!dirty(&target_ram).is_empty());
                assert_inlined(&target.cpu, engine);
            }
        }
    }
}

/// Each device access must reach the recorder even when generated
/// code reads and writes the next kibibyte directly.
#[test]
fn a_device_beside_an_inlined_subpage_still_observes_every_access() {
    #[derive(Debug)]
    struct Recorder(sync::Mutex<Vec<(u64, bool, u32)>>);
    impl MemOps for Recorder {
        fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            let mut log = self.0.lock();
            let n = log.len() as u32;
            log.push((offset, false, n));
            dst.copy_from_slice(&n.wrapping_mul(0x0101_0101).to_le_bytes()[..dst.len()]);
            Ok(())
        }
        fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
            let mut value = [0u8; 4];
            value[..src.len()].copy_from_slice(src);
            self.0
                .lock()
                .push((offset, true, u32::from_le_bytes(value)));
            Ok(())
        }
    }
    let bytes = image(&thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000   @ the device
        0x3501, // 04: adds    r5, #1
        0x6035, // 06: str     r5, [r6, #0]          @ device
        0x6870, // 08: ldr     r0, [r6, #4]          @ device
        0xf506, 0x6780, // 0a: add.w   r7, r6, #1024    @ RAM, in the same page
        0x603d, // 0e: str     r5, [r7, #0]
        0x6879, // 10: ldr     r1, [r7, #4]
        0x1840, // 12: adds    r0, r0, r1
        0x60b8, // 14: str     r0, [r7, #8]
        0xe7f5, // 16: b.n     4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let build = |engine| {
                let m = machine(cfg, &bytes, engine);
                let device = Arc::new(Recorder(sync::Mutex::with_rank(
                    LockRank::DEVICE,
                    Vec::new(),
                )));
                let mut topology = m.space.topology();
                topology
                    .map(
                        Region::io("recorder", 0x400, Arc::clone(&device) as Arc<dyn MemOps>),
                        0x0200_0000,
                    )
                    .expect("maps");
                topology
                    .map(
                        Region::ram("beside", Arc::new(RamStore::new(0xc00))),
                        0x0200_0400,
                    )
                    .expect("maps");
                drop(topology);
                (m, device)
            };
            let log = |device: &Recorder| device.0.lock().clone();
            let (reference, seen) = build(Engine::Interp);
            let (target, got) = build(engine);
            for n in 0..300 {
                compare(&reference, &target, n % 13 + 1);
                assert!(log(&seen) == log(&got), "the device's log");
            }
            compare(&reference, &target, 20_000);
            assert!(log(&seen) == log(&got), "the device's log");
            assert!(got.0.lock().len() > 1000);
            for at in [0x0200_0400, 0x0200_0404, 0x0200_0408] {
                assert_eq!(reference.word(at), target.word(at));
            }
            assert_ne!(target.word(0x0200_0408), 0);
            assert_translated(&target.cpu, engine);
            assert_inlined(&target.cpu, engine);
        }
    }
}

/// While a second core shares the space's exclusive monitor, a store to
/// RAM is one that takes the monitor's guard, so none is generated code's.
#[test]
fn nothing_is_made_in_generated_code_while_the_monitor_is_shared() {
    use rsemu_core::space::MonitorSlot;
    let bytes = image(&memory_program());
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            // Alone first: the tables fill, and outlive what follows.
            compare_with_memory(&reference, &target, 4096);
            assert_inlined(&target.cpu, engine);
            let before = target.cpu.jit_inlined();
            let siblings: Vec<_> = [&reference, &target]
                .into_iter()
                .map(|m| MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot"))
                .collect();
            assert!(target.space.monitor().is_shared());
            for n in 0..100 {
                compare_with_memory(&reference, &target, n % 11 + 1);
            }
            compare_with_memory(&reference, &target, 20_000);
            assert_eq!(target.cpu.jit_inlined(), before);
            assert_translated(&target.cpu, engine);
            drop(siblings);
            compare_with_memory(&reference, &target, 20_000);
            let after = target.cpu.jit_inlined();
            if NATIVE && engine == Engine::JitHost {
                assert!(after.0 > before.0 && after.1 > before.1);
            }
            let peer = MonitorSlot::new(Arc::clone(&target.space), 4).unwrap();
            peer.reserve(0x7ff0); // the push at the top of the loop
            compare_with_memory(&reference, &target, 4096);
            assert!(!peer.holds());
            assert_eq!(target.cpu.jit_inlined(), after);
        }
    }
}

/// What a page of addresses is mapped to changes between two runs: RAM,
/// other RAM, a device. Generated code reads and writes what is there now.
#[test]
fn a_data_page_remapped_between_runs_is_read_where_it_is_now() {
    #[derive(Debug)]
    struct Counter(sync::Mutex<u32>);
    impl MemOps for Counter {
        fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            let mut n = self.0.lock();
            *n = n.wrapping_mul(5).wrapping_add(offset as u32 + 1);
            dst.copy_from_slice(&n.to_le_bytes()[..dst.len()]);
            Ok(())
        }
        fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
            let mut n = self.0.lock();
            *n = n
                .wrapping_mul(7)
                .wrapping_add(offset as u32 + u32::from(src[0]));
            Ok(())
        }
    }
    let bytes = image(&thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000
        0x3501, // 04: adds    r5, #1
        0x6830, // 06: ldr     r0, [r6, #0]
        0x1940, // 08: adds    r0, r0, r5
        0x6070, // 0a: str     r0, [r6, #4]
        0x68b1, // 0c: ldr     r1, [r6, #8]
        0x1864, // 0e: adds    r4, r4, r1
        0xe7f8, // 10: b.n     4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            // Three things to map there, for each machine: two stores of
            // different contents and a device.
            let build = |engine| {
                let m = machine(cfg, &bytes, engine);
                let stores = [0x11u8, 0x77].map(|fill| {
                    let ram = Arc::new(RamStore::new(0x1000));
                    ram.write_at(0, &[fill; 0x1000]).expect("fits");
                    ram
                });
                let device = Arc::new(Counter(sync::Mutex::with_rank(LockRank::DEVICE, 0)));
                (m, stores, device)
            };
            let (reference, stores, device) = build(Engine::Interp);
            let (target, target_stores, target_device) = build(engine);
            let mut mapped = None;
            for round in 0..60u32 {
                let mut ids = Vec::new();
                for (m, stores, device) in [
                    (&reference, &stores, &device),
                    (&target, &target_stores, &target_device),
                ] {
                    let region = match round % 3 {
                        2 => Region::io("there", 0x1000, Arc::clone(device) as Arc<dyn MemOps>),
                        n => Region::ram("there", Arc::clone(&stores[n as usize])),
                    };
                    let mut topology = m.space.topology();
                    if let Some((a, b)) = mapped {
                        topology
                            .unmap(if ids.is_empty() { a } else { b })
                            .expect("was mapped");
                    }
                    ids.push(topology.map(region, 0x0200_0000).expect("maps"));
                }
                mapped = Some((ids[0], ids[1]));
                compare(&reference, &target, 3000);
                for k in 0..20 {
                    compare(&reference, &target, (k + u64::from(round)) % 9 + 1);
                }
                for (ours, theirs) in stores.iter().zip(&target_stores) {
                    let (mut a, mut b) = ([0u8; 16], [0u8; 16]);
                    ours.read_at(0, &mut a).expect("in range");
                    theirs.read_at(0, &mut b).expect("in range");
                    assert_eq!(a, b, "round {round}");
                }
                // One lock at a time: both are of the device rank.
                let count = |device: &Counter| *device.0.lock();
                assert_eq!(count(&device), count(&target_device));
            }
            let count = *target_device.0.lock();
            assert_ne!(count, 0);
            assert_translated(&target.cpu, engine);
            assert_inlined(&target.cpu, engine);
        }
    }
}

/// With `CPSR.E` set a load is of the other byte order, which is the
/// interpreter's to make: generated code is given a page for the order the
/// memory is in.
#[test]
fn an_access_under_the_other_byte_order_is_the_interpreters() {
    let bytes = image(&arm(&[
        0xe3a0_7801, // 00: mov    r7, #0x10000
        0xe285_5001, // 04: add    r5, r5, #1
        0xe597_0000, // 08: ldr    r0, [r7]
        0xe587_0010, // 0c: str    r0, [r7, #16]
        0xf101_0200, // 10: setend be
        0xe597_1000, // 14: ldr    r1, [r7]
        0xe587_1014, // 18: str    r1, [r7, #20]
        0xe1d7_20b2, // 1c: ldrh   r2, [r7, #2]
        0xf101_0000, // 20: setend le
        0xe080_4001, // 24: add    r4, r0, r1
        0xeaff_fff5, // 28: b      4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for n in 0..200 {
                compare_with_memory(&reference, &target, n % 7 + 1);
            }
            compare_with_memory(&reference, &target, 20_000);
            assert!(target.cpu.reg(5) > 1000, "the loop did not run");
            assert_eq!(target.cpu.reg(0), target.cpu.reg(1).swap_bytes());
            assert_ne!(target.cpu.reg(0), target.cpu.reg(1));
            assert_eq!(target.word(0x1_0010), target.word(0x1_0000));
            assert_eq!(target.word(0x1_0014), target.word(0x1_0000));
            assert_translated(&target.cpu, engine);
            assert_inlined(&target.cpu, engine);
        }
    }
}

/// The MMU on over [`paged_image`]'s tables, then loads and stores at every
/// kibibyte of sixteen pages of megabyte 1, round and round, with `tail`
/// each time round them all. r8 is `TTBR0` and r7 the domain register's
/// value, for a tail to change.
fn paged_program(tail: &[u32]) -> Vec<u8> {
    let mut words = alloc::vec![
        0xe3a0_0901, //    mov   r0, #0x4000
        0xee02_0f10, //    mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
        0xe3a0_0005, //    mov   r0, #5
        0xee03_0f10, //    mcr   p15, 0, r0, c3, c0, 0   @ domains 0 and 1: client
        0xee11_0f10, //    mrc   p15, 0, r0, c1, c0, 0
        0xe380_0001, //    orr   r0, r0, #1
        0xee01_0f10, //    mcr   p15, 0, r0, c1, c0, 0   @ M
        0xe3a0_a601, //    mov   r10, #0x100000
        0xe3a0_1000, //    mov   r1, #0
        0xe3a0_8901, //    mov   r8, #0x4000
        0xe3a0_7005, //    mov   r7, #5
        0xe08a_3501, // 1: add   r3, r10, r1, lsl #10
        0xe593_4010, //    ldr   r4, [r3, #0x10]
        0xe084_4001, //    add   r4, r4, r1
        0xe583_4020, //    str   r4, [r3, #0x20]
        0xe5d3_5031, //    ldrb  r5, [r3, #0x31]
        0xe086_6005, //    add   r6, r6, r5
        0xe1c3_64b2, //    strh  r6, [r3, #0x42]
        0xe281_1001, //    add   r1, r1, #1
        0xe211_103f, //    ands  r1, r1, #63
        0x1aff_fff5, //    bne   1b
    ];
    words.extend(tail);
    let back = (tail.len() as u32 + 12).wrapping_neg() & 0x00ff_ffff;
    words.push(0xea00_0000 | back); //    b     1b
    arm(&words)
}

/// [`tables`] with megabyte 1 in domain 1, a second pair of tables at
/// `0xc000` that maps page `n` of it to frame `41 n + 7 mod 256` instead,
/// and a data abort handler.
fn paged_image(program: &[u8], small_page: u32) -> Vec<u8> {
    let mut m = image(program);
    tables(&mut m, small_page);
    put_word(&mut m, 0x4004, 0x8000 | (1 << 5) | 0b01);
    put_word(&mut m, 0xc000, (0b11 << 10) | 0b10);
    put_word(&mut m, 0xc004, 0x8400 | (1 << 5) | 0b01);
    for n in 0..256u32 {
        let frame = 0x10_0000 + ((n * 41 + 7) & 0xff) * 0x1000;
        put_word(&mut m, 0x8400 + n * 4, frame | small_page);
    }
    with_abort_handler(&mut m);
    m
}

/// Everything [`paged_program`] could have written, in every frame.
fn frames(m: &Machine) -> Vec<u32> {
    (0x10_0000..0x20_0000)
        .step_by(0x400)
        .flat_map(|at| [at + 0x20, at + 0x40])
        .map(|at| m.word(at))
        .collect()
}

/// Run a [`paged_image`] under each translating engine against the
/// interpreter, at long budgets and at every cut, and hand back each
/// target for what the caller has to say of it.
fn paged(cfg: Config, bytes: &[u8], mut then: impl FnMut(&Machine, Engine)) {
    for engine in [Engine::Jit, Engine::JitHost] {
        let reference = Machine::new(cfg, bytes, true);
        let mut target = Machine::new(cfg, bytes, true);
        target.cpu = target.cpu.with_engine(engine);
        for ticks in [1, 9, 15, 27, 4096, 11, 8192, 3, 20_000] {
            compare(&reference, &target, ticks);
            assert!(frames(&reference) == frames(&target), "budget {ticks}");
        }
        for n in 0..300 {
            compare(&reference, &target, n % 17 + 1);
        }
        compare(&reference, &target, 30_000);
        assert!(frames(&reference) == frames(&target));
        assert_eq!(
            reference.cpu.tlb_stats().1,
            target.cpu.tlb_stats().1,
            "walks"
        );
        assert_translated(&target.cpu, engine);
        then(&target, engine);
    }
}

/// The parts with an MMU these tests page, each with a small-page
/// descriptor's low bits for "read and write at any privilege" and for
/// "privileged only": VMSAv5's four subpage fields, VMSAv7's one.
fn paging_parts() -> [(Config, u32, u32); 2] {
    [
        (Config::ARM926EJS_MMU, 0xff2, 0x552),
        (Config::CORTEX_A9, 0x032, 0x012),
    ]
}

/// Toggle bit 18 of the data base after each pass. The two sets of
/// pages alias at 256 entries but fit in the larger tables.
#[test]
fn a_larger_tlb_keeps_both_sets_of_pages_warm() {
    let bytes = paged_image(&paged_program(&[0xe22a_a701]), 0x032); // eor r10, r10, #0x40000
    for entries in [256, 512, 4096] {
        for engine in [Engine::Jit, Engine::JitHost] {
            let build = |engine| {
                let mut m = Machine::new(Config::CORTEX_A9, &bytes, true);
                m.cpu = m.cpu.with_engine(engine).with_tlb_entries(entries).unwrap();
                m
            };
            let reference = build(Engine::Interp);
            let target = build(engine);
            compare(&reference, &target, 40_000);
            let misses = target.cpu.tlb_stats().1;
            for ticks in [1, 23, 4096, 20_000] {
                compare(&reference, &target, ticks);
            }
            assert!(frames(&reference) == frames(&target));
            assert_eq!(reference.cpu.tlb_stats().1, target.cpu.tlb_stats().1);
            if entries == 256 {
                assert!(target.cpu.tlb_stats().1 > misses);
            } else {
                assert_eq!(target.cpu.tlb_stats().1, misses);
                assert_inlined(&target.cpu, engine);
            }
        }
    }
}

/// The core starts translating with a peer present. Walks during
/// that time must still be useful once the peer detaches.
#[test]
fn paged_direct_access_resumes_without_a_new_walk_when_a_sibling_leaves() {
    use rsemu_core::space::MonitorSlot;

    for (cfg, open, _) in paging_parts() {
        let bytes = paged_image(&paged_program(&[]), open);
        let reference = Machine::new(cfg, &bytes, true);
        let mut target = Machine::new(cfg, &bytes, true);
        let peer = MonitorSlot::new(Arc::clone(&target.space), 4).unwrap();
        target.cpu = target.cpu.with_engine(Engine::JitHost);
        compare(&reference, &target, 30_000);
        assert_eq!(target.cpu.jit_inlined(), (0, 0));
        let walks = target.cpu.tlb_stats().1;
        drop(peer);
        compare(&reference, &target, 30_000);
        assert_eq!(target.cpu.tlb_stats().1, walks);
        assert!(frames(&reference) == frames(&target));
        assert_inlined(&target.cpu, Engine::JitHost);
    }
}

/// With the MMU on, a page all four kibibytes of which are in the core's
/// TLB is generated code's, at the frame the tables give.
#[test]
fn a_page_resident_throughout_is_generated_codes() {
    for (cfg, open, _) in paging_parts() {
        paged(
            cfg,
            &paged_image(&paged_program(&[]), open),
            |target, engine| {
                assert_eq!(target.cpu.reg(9), 0, "nothing aborts");
                assert_inlined(&target.cpu, engine);
            },
        );
    }
}

/// The translation tables, the domains' access and the address space
/// identifier change under the program's feet every time round, each the
/// way a guest changes it. A page generated code was given under the old
/// state is not one it reads under the new.
#[test]
fn a_change_of_translation_takes_generated_codes_pages_away() {
    // The other tables.
    let ttbr = [
        0xe228_8902, // eor r8, r8, #0x8000
        0xee02_8f10, // mcr p15, 0, r8, c2, c0, 0
    ];
    // Domain 1 from client to no access and back: every access aborts.
    let domain = [
        0xe227_7004, // eor r7, r7, #4
        0xee03_7f10, // mcr p15, 0, r7, c3, c0, 0
    ];
    // The tables and the identifier together, with nothing invalidated:
    // what a context switch over non-global pages is.
    let asid = [
        0xe228_8902, // eor r8, r8, #0x8000
        0xe227_7001, // eor r7, r7, #1
        0xee0d_7f30, // mcr p15, 0, r7, c13, c0, 1   @ CONTEXTIDR
        0xee02_8f10, // mcr p15, 0, r8, c2, c0, 0
    ];
    // The tables, and the TLBs invalidated.
    let flushed = [
        0xe228_8902, // eor r8, r8, #0x8000
        0xee02_8f10, // mcr p15, 0, r8, c2, c0, 0
        0xee08_0f17, // mcr p15, 0, r0, c8, c7, 0
    ];
    for (cfg, open, _) in paging_parts() {
        let v7 = open == 0x032;
        let tails: [(&[u32], u32, bool); 4] = [
            (&ttbr, open, true),
            (&domain, open, true),
            (&flushed, open, true),
            // Not global.
            (&asid, open | 1 << 11, v7),
        ];
        for (n, (tail, small_page, applies)) in tails.into_iter().enumerate() {
            if !applies {
                continue;
            }
            paged(
                cfg,
                &paged_image(&paged_program(tail), small_page),
                |target, engine| {
                    assert_eq!(target.cpu.reg(9) > 0, n == 1, "tail {n}: aborts");
                    assert_inlined(&target.cpu, engine);
                },
            );
        }
    }
}

/// Pages only privileged code may touch, and a program that goes round them
/// privileged and then in User mode, where every access aborts. A page
/// generated code was given at one privilege is not one it has at the
/// other.
#[test]
fn a_page_given_to_privileged_code_is_not_user_codes() {
    for (cfg, _, privileged) in paging_parts() {
        // Each time round, a supervisor call whose handler returns to the
        // other of the two modes.
        let mut bytes = paged_image(&paged_program(&[0xef00_0000]), privileged);
        put_word(&mut bytes, 0x8, 0xea00_0100); // b 0x410
        put_word(&mut bytes, 0x410, 0xe14f_0000); // mrs  r0, spsr
        put_word(&mut bytes, 0x414, 0xe220_0003); // eor  r0, r0, #3
        put_word(&mut bytes, 0x418, 0xe161_f000); // msr  spsr_c, r0
        put_word(&mut bytes, 0x41c, 0xe1b0_f00e); // movs pc, lr
        paged(cfg, &bytes, |target, engine| {
            assert!(target.cpu.reg(9) > 100, "User mode's accesses abort");
            assert_inlined(&target.cpu, engine);
        });
    }
}

/// VMSAv5 gives each kibibyte its own permissions. Inline the first
/// three while continuing to take every fault on the fourth.
#[test]
fn a_forbidden_subpage_aborts_beside_three_inlined_subpages() {
    let bytes = paged_image(&paged_program(&[]), 0x3f2);
    paged(Config::ARM926EJS_MMU, &bytes, |target, engine| {
        assert!(target.cpu.reg(9) > 100, "the fourth kibibyte aborts");
        assert_inlined(&target.cpu, engine);
    });
}

/// Swap the middle two translations in every frame. A probe that
/// assumes 4 KiB contiguity would read and write the wrong location.
#[test]
fn tiny_pages_in_a_different_physical_order_are_inlined_independently() {
    let mut bytes = paged_image(&paged_program(&[]), 0xff2);
    // Megabyte 1 through a fine table. Permute both frames and subpages.
    put_word(&mut bytes, 0x4004, 0xa000 | (1 << 5) | 0b11);
    for n in 0..1024u32 {
        let (page, k) = (n >> 2, n & 3);
        let frame = 0x10_0000 + ((page * 37) & 0xff) * 0x1000;
        let k = [0, 2, 1, 3][k as usize];
        put_word(
            &mut bytes,
            0xa000 + n * 4,
            (frame + k * 0x400) | (0b11 << 4) | 0b11,
        );
    }
    paged(Config::ARM926EJS_MMU, &bytes, |target, engine| {
        assert_eq!(target.cpu.reg(9), 0, "nothing aborts");
        assert_inlined(&target.cpu, engine);
    });
}

/// Random loads and stores of every width, aligned and not, from three
/// bases: plain RAM, a pointer that moves from page to page, and one that
/// is — by the round — a device beside RAM in one page, a hole, or more
/// RAM. With exclusive pairs and block transfers among them, interrupts
/// between them, and — two rounds in three — the MMU on, over small pages.
#[test]
fn random_loads_and_stores_match_wherever_they_land() {
    #[derive(Debug)]
    struct Recorder(sync::Mutex<Vec<(u64, bool, u32)>>);
    impl MemOps for Recorder {
        fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            let mut log = self.0.lock();
            let n = log.len() as u32;
            log.push((offset, false, n));
            dst.copy_from_slice(&n.wrapping_mul(0x0101_0101).to_le_bytes()[..dst.len()]);
            Ok(())
        }
        fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
            let mut value = [0u8; 4];
            value[..src.len()].copy_from_slice(src);
            self.0
                .lock()
                .push((offset, true, u32::from_le_bytes(value)));
            Ok(())
        }
    }
    let mut seed = 0x0dd5_eed5u32;
    let mut random = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 4 ^ seed << 9
    };
    let mut flat = parts();
    flat.push(Config::ARM1176JZFS);
    let (mut lifted, mut inlined) = (0u64, (0u64, 0u64));
    for round in 0..90usize {
        let world = round % 3;
        let (cfg, exclusives) = match world {
            0 => (flat[round / 3 % flat.len()], true),
            1 => (Config::ARM926EJS_MMU, false),
            _ => (Config::CORTEX_A9, true),
        };
        let mut words: Vec<u32> = Vec::new();
        if world != 0 {
            words.extend([
                0xe3a0_0901, // mov r0, #0x4000
                0xee02_0f10, // mcr p15, 0, r0, c2, c0, 0
                0xe3a0_0005, // mov r0, #5
                0xee03_0f10, // mcr p15, 0, r0, c3, c0, 0
                0xee11_0f10, // mrc p15, 0, r0, c1, c0, 0
                0xe380_0001, // orr r0, r0, #1
                0xee01_0f10, // mcr p15, 0, r0, c1, c0, 0
            ]);
        }
        let top = words.len();
        while words.len() < top + 36 {
            let w = random();
            let x = random();
            let low = |v: u32| v & 7;
            let base = [10, 10, 11, 11, 11, 12][(w >> 16) as usize % 6];
            match (w >> 8) % 16 {
                // ldr/str/ldrb/strb, immediate offset.
                0..=4 => {
                    let byte = x >> 8 & 1;
                    let load = x >> 9 & 1;
                    let offset =
                        (x >> 16 & 0x7ff) & if byte == 1 || x & 0xc0 == 0 { !0 } else { !3 };
                    words.push(
                        0xe580_0000
                            | (byte << 22)
                            | (load << 20)
                            | (base << 16)
                            | (low(x) << 12)
                            | offset,
                    );
                }
                // strh/ldrh/ldrsb/ldrsh, immediate offset.
                5 | 6 => {
                    let offset = (x >> 16 & 0xff) & if x & 0x40 != 0 { !0 } else { !1 };
                    let op = [0x00b0, 0x10_00b0, 0x10_00d0, 0x10_00f0][(x >> 8 & 3) as usize];
                    words.push(
                        0xe1c0_0000
                            | op
                            | (base << 16)
                            | (low(x) << 12)
                            | ((offset & 0xf0) << 4)
                            | (offset & 0xf),
                    );
                }
                // ldr/str at a register offset: a word of the page.
                7 | 8 => {
                    words.push(0xe200_8fff | (low(x) << 16)); // and r8, rs, #0x3fc
                    words.push(
                        0xe780_0008 | ((x >> 9 & 1) << 20) | (base << 16) | (low(x >> 4) << 12),
                    );
                }
                // On to the next kibibyte, within two pages.
                9 | 10 => {
                    words.push(0xe28b_bb01); // add r11, r11, #0x400
                    words.push(0xe3cb_ba02); // bic r11, r11, #0x2000
                }
                // push and pop.
                11 => {
                    words.push(0xe92d_0000 | (x & 0xff) | 1);
                    words.push(0xe8bd_0000 | (x >> 8 & 0xff) | 2);
                }
                // An exclusive pair, with whatever comes between.
                12 if exclusives => words.push(0xe19a_0f9f | (low(x) << 12)), // ldrex
                13 if exclusives => {
                    let rd = low(x);
                    words.push(0xe18a_0f90 | (rd << 12) | ((rd + 1) & 7)); // strex
                }
                14 => words.push(0xe080_0000 | (low(x) << 16) | (low(x >> 4) << 12) | low(x >> 8)),
                _ => words.push(0xe020_0000 | (low(x) << 16) | (low(x >> 4) << 12) | low(x >> 8)),
            }
        }
        let back = (words.len() as u32 - top as u32 + 2).wrapping_neg() & 0x00ff_ffff;
        words.push(0xea00_0000 | back);
        let mut bytes = if world == 0 {
            let mut bytes = image(&arm(&words));
            with_abort_handler(&mut bytes);
            bytes
        } else {
            let mut bytes = paged_image(&arm(&words), if world == 1 { 0xff2 } else { 0x032 });
            // The megabytes of the third base, as sections.
            for megabyte in [0x020u32, 0x030] {
                put_word(
                    &mut bytes,
                    0x4000 + megabyte * 4,
                    (megabyte << 20) | (0b11 << 10) | 0b10,
                );
            }
            bytes
        };
        with_irq_handler(&mut bytes);
        let third = [0x0200_0000, 0x0300_0000, 0x1_b000][round / 3 % 3];
        let mut values = [0u32; 8];
        for v in &mut values {
            *v = random();
        }
        for engine in [Engine::Jit, Engine::JitHost] {
            let build = |engine| {
                let m = machine(cfg, &bytes, engine);
                let device = Arc::new(Recorder(sync::Mutex::with_rank(
                    LockRank::DEVICE,
                    Vec::new(),
                )));
                let mut topology = m.space.topology();
                topology
                    .map(
                        Region::io("recorder", 0x400, Arc::clone(&device) as Arc<dyn MemOps>),
                        0x0200_0000,
                    )
                    .expect("maps");
                topology
                    .map(
                        Region::ram("beside", Arc::new(RamStore::new(0xc00))),
                        0x0200_0400,
                    )
                    .expect("maps");
                drop(topology);
                m.cpu.set_cpsr(m.cpu.cpsr() & !psr::I);
                for (reg, v) in values.into_iter().enumerate() {
                    m.cpu.set_reg(reg as u8, v);
                }
                m.cpu.set_reg(9, 0);
                m.cpu.set_reg(10, 0x1_a800);
                m.cpu
                    .set_reg(11, if world == 0 { 0x1_8000 } else { 0x10_0000 });
                m.cpu.set_reg(12, third);
                m.cpu.set_reg(13, 0x1_9000);
                (m, device)
            };
            let log = |device: &Recorder| device.0.lock().clone();
            // Everything the program reaches that `memory` does not.
            let rest = |m: &Machine| -> Vec<u32> {
                (0x0200_0400..0x0200_0800)
                    .chain(0x10_0000..0x10_1000)
                    .chain(0x12_5000..0x12_6000)
                    .chain(0x14_a000..0x14_b000)
                    .step_by(4)
                    .map(|at| m.word(at))
                    .collect()
            };
            let (reference, seen) = build(Engine::Interp);
            let (target, got) = build(engine);
            compare_with_memory(&reference, &target, 4096);
            assert!(log(&seen) == log(&got), "round {round}: the device's log");
            for n in 0..40 {
                if n % 8 == 5 {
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
            compare(&reference, &target, 4096);
            assert!(
                memory(&reference) == memory(&target),
                "round {round}: memory"
            );
            assert!(rest(&reference) == rest(&target), "round {round}: memory");
            assert!(log(&seen) == log(&got), "round {round}: the device's log");
            assert_eq!(
                reference.cpu.tlb_stats().1,
                target.cpu.tlb_stats().1,
                "round {round}: walks"
            );
            lifted += target.cpu.jit_stats().unwrap().retired;
            if engine == Engine::JitHost {
                let (loads, stores) = target.cpu.jit_inlined();
                inlined = (inlined.0 + loads, inlined.1 + stores);
            } else {
                assert_eq!(target.cpu.jit_inlined(), (0, 0));
            }
        }
    }
    assert!(
        lifted > 100_000,
        "only {lifted} instructions ran translated"
    );
    if NATIVE {
        assert!(
            inlined.0 > 20_000 && inlined.1 > 20_000,
            "generated code made {inlined:?} loads and stores"
        );
    } else {
        assert_eq!(inlined, (0, 0));
    }
}

/// A block that stores into another block's page and then into itself,
/// ahead: the first store sends every source back to be compared, and the
/// second still ends the run at the next boundary, because the block that
/// is running is always among the code a store is checked against.
#[test]
fn a_store_into_the_running_block_after_one_into_another_page_ends_the_run() {
    let mut bytes = image(&arm(&[
        0xe3a0_7a01, // 00: mov   r7, #0x1000
        0xe59f_1020, // 04: ldr   r1, [pc, #32]     @ 2c
        0xe285_5001, // 08: add   r5, r5, #1
        0xe1a0_e00f, // 0c: mov   lr, pc
        0xe12f_ff17, // 10: bx    r7                @ code in another page
        0xe587_3008, // 14: str   r3, [r7, #8]      @ into that page
        0xe58f_1000, // 18: str   r1, [pc, #0]      @ into 20, ahead
        0xe1a0_0000, // 1c: nop
        0xe286_6001, // 20: add   r6, r6, #1        @ or `add r6, r6, #3`
        0xe221_1002, // 24: eor   r1, r1, #2        @ the other of the two
        0xeaff_fff6, // 28: b     8
        0xe286_6001, // 2c: .word add r6, r6, #1
    ]));
    put_word(&mut bytes, 0x1000, 0xe288_8001); // add r8, r8, #1
    put_word(&mut bytes, 0x1004, 0xe12f_ff1e); // bx  lr
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            for _ in 0..4 {
                compare(&reference, &target, 5000);
            }
            for n in 0..100 {
                compare(&reference, &target, n % 9 + 1);
            }
            compare(&reference, &target, 5000);
            let (r5, r6) = (target.cpu.reg(5), target.cpu.reg(6));
            assert!(r5 > 1000 && r6 > r5 && r6 < 3 * r5, "r5 {r5} r6 {r6}");
            assert_eq!(target.cpu.reg(8), r5);
            assert_translated(&target.cpu, engine);
        }
    }
}

#[cfg(feature = "std")]
#[path = "tests_engine_guards.rs"]
mod guards;

#[cfg(all(feature = "std", feature = "cpu-arm-aprofile-vfp"))]
#[path = "tests_engine_vfp.rs"]
mod float;

/// DSB and DMB each order host memory, ISB needs no host data fence.
/// Check the emitted IR as well as the guest-visible steps. Single-thread
/// execution alone would not detect a missing fence.
#[test]
fn arm_and_thumb_barriers_and_clz_stay_in_blocks() {
    use rsemu_ir::Opcode;
    let a32 = [
        0xe281_1001, // add r1, r1, #1
        0xf57f_f05b, // dmb ish
        0xe16f_2f11, // clz r2, r1
        0xf57f_f04f, // dsb sy
        0xf57f_f06f, // isb
        0xeaff_fff9, // b 0
    ];
    let t32 = [
        0x3101, // adds r1, #1
        0xf3bf, 0x8f5b, // dmb ish
        0xfab1, 0xf281, // clz r2, r1
        0xf3bf, 0x8f4f, // dsb sy
        0xf3bf, 0x8f6f, // isb
        0xe7f5, // b 0
    ];
    for cfg in parts() {
        for (in_thumb, words, bytes) in [
            (false, a32.to_vec(), image(&arm(&a32))),
            (true, t32.map(u32::from).to_vec(), image(&thumb(&t32))),
        ] {
            let (block, count, used) =
                crate::aprofile::lift::lift(&cfg.arch, START, in_thumb, false, 0, &words)
                    .0
                    .unwrap();
            assert_eq!((count, used), (6, words.len()));
            let occurrences = |op| block.insts().iter().filter(|i| i.op == op).count();
            assert_eq!(occurrences(Opcode::FENCE), 2);
            assert_eq!(occurrences(Opcode::CLZ), 1);
            for engine in [Engine::Jit, Engine::JitHost] {
                let reference = machine(cfg, &bytes, Engine::Interp);
                let target = machine(cfg, &bytes, engine);
                compare(&reference, &target, 8192);
                let before = target.cpu.jit_stats().unwrap();
                compare(&reference, &target, 8192);
                let after = target.cpu.jit_stats().unwrap();
                assert!(
                    after.interpreted - before.interpreted < 4,
                    "{engine:?}: {after:?}"
                );
                assert_translated(&target.cpu, engine);
                for ticks in 1..=48 {
                    compare(&reference, &target, ticks);
                }
            }
        }
    }
}

#[test]
fn hints_inside_and_outside_it_keep_their_boundaries_without_leaving_the_block() {
    let bytes = image(&thumb(&[
        0x3101, // 00: adds r1, #1
        0x07ca, // 02: lsls r2, r1, #31
        0xbf4c, // 04: ite mi
        0xbf00, // 06: nopmi
        0x3001, // 08: addpl r0, #1
        0xf892, 0xf040, // 0a: pld [r2, #64] (alternates mapped and unmapped)
        0xf992, 0xf080, // 0e: pli [r2, #128]
        0xf3af, 0x8000, // 12: nop.w
        0xbf10, // 16: yield
        0xe7f2, // 18: b 0
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            compare(&reference, &target, 8192);
            let before = target.cpu.jit_stats().unwrap();
            compare(&reference, &target, 8192);
            let after = target.cpu.jit_stats().unwrap();
            assert_translated(&target.cpu, engine);
            assert!(
                after.interpreted - before.interpreted < 4,
                "{engine:?}: {before:?} -> {after:?}"
            );
            for ticks in 1..=80 {
                compare(&reference, &target, ticks);
            }
        }
    }
}

#[test]
fn arm_preloads_stay_in_blocks_but_waits_still_reach_the_event_register() {
    let bytes = image(&arm(&[
        0xe3a0_1000, // 00: mov r1, #0
        0xe281_1001, // 04: add r1, r1, #1
        0xe320_f000, // 08: nop
        0xf5d2_f040, // 0c: pld [r2, #64]
        0xf4d2_f080, // 10: pli [r2, #128]
        0xe320_f001, // 14: yield
        0xe320_f0f2, // 18: dbg #2
        0xe351_0c01, // 1c: cmp r1, #256
        0x1aff_fff7, // 20: bne 4
        0xe320_f004, // 24: sev
        0xe320_f002, // 28: wfe
        0xe320_f002, // 2c: wfe
        0xe320_f003, // 30: wfi
        0xe3a0_3001, // 34: mov r3, #1
        0xeaff_fffe, // 38: b .
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = machine(cfg, &bytes, Engine::Interp);
            let target = machine(cfg, &bytes, engine);
            compare(&reference, &target, 4096);
            let stats = target.cpu.jit_stats().unwrap();
            assert!(stats.retired > 1500, "{engine:?}: {stats:?}");
            assert!(target.cpu.is_halted());
            assert_eq!(target.cpu.pc(), START + 0x30, "only the second WFE sleeps");
            reference.cpu.send_event();
            target.cpu.send_event();
            compare(&reference, &target, 50);
            assert!(target.cpu.is_halted());
            assert_eq!(target.cpu.pc(), START + 0x34, "WFI sleeps");
            reference.cpu.set_irq(true);
            target.cpu.set_irq(true);
            compare(&reference, &target, 50);
            assert_eq!(target.cpu.reg(3), 1);
        }
    }
}
