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
            // `MUL`, `MLA` and `UMULL`: interpreted, their cost being the
            // multiplier's.
            21 => {
                let (a, b) =
                    [(0xfb00, 0xf000), (0xfb00, 0x0000), (0xfba0, 0x0000)][(x % 3) as usize];
                let ra = if b == 0 { any(x >> 8) } else { 0 };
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
            _ => items.push(Item::Plain(plain(random))),
        }
    }
    let size = |item: &Item| match item {
        Item::Plain(halves) => halves.len(),
        Item::Forward { .. } => 1,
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
        0xf8c4, 0x0104, // 2e: str.w   r0, [r4, #260]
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

/// What a block may not do for itself goes to the interpreter with nothing
/// done: an unaligned access (which an ARMv7 part splits into bytes), one to a
/// hole (a Data Abort), a load of the PC.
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
