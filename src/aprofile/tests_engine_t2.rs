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
    let any = |w: u32| [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14][(w % 14) as usize];
    const DP: [u32; 10] = [0, 1, 2, 3, 4, 8, 10, 11, 13, 14];
    let plain = |random: &mut dyn FnMut() -> u32| -> Vec<u16> {
        let w = random();
        let x = random();
        let (rd, rn, rm) = (any(w >> 4), any(w >> 8), any(w >> 12));
        let s = (w >> 16) & 1;
        match w % 23 {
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
            compare(&reference, &target, 2048);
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
            lifted += target.cpu.jit_stats().unwrap().retired;
        }
    }
    assert!(
        lifted > 100_000,
        "only {lifted} instructions ran translated"
    );
}
