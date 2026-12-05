//! The differential harness: the ARMv7-M lifter against the ARMv7-M
//! interpreter, forever.
//!
//! CLAUDE.md, "CPU cores": *the IR frontend comes later and is differentially
//! tested against the interpreter forever. **The interpreter is the oracle.***
//! `differential` already compares this core against the A-profile one over
//! the sixteen-bit instructions the two share; this compares the core against
//! itself, under two engines.
//!
//! # The comparison
//!
//! One program, two or three cores built the same way on identical address
//! spaces — `engine = "interp"`, `"jit"` and `"jit-host"` — run in lockstep
//! through the same sequence of budgets, and after every budget everything
//! any of them can be seen to have done is compared:
//!
//! * the **snapshot** each writes through [`Device::save`] — every register,
//!   `xPSR`, both stack pointers, the masks, `CONTROL`, the cycle count and
//!   the scheduler debt, the whole NVIC/SCB/SysTick/MPU/DWT block, the
//!   floating-point unit, sleep and lockup, the exclusive monitor and the
//!   fault counters; equal bytes are an equal state hash;
//! * **every byte of memory** the program can reach;
//! * the **cycles each `run` reported**, which is what a scheduler is told.
//!
//! The unit is a budget, not a block, because a budget is what a machine
//! hands a core: comparing there checks that a block leaves at exactly the
//! boundary the interpreter stops at, with exactly the debt. The budgets are
//! drawn short and long so that some end inside blocks and some run chains.
//!
//! # The corpus
//!
//! * [`random_program`]: a seeded generator of Thumb-2 streams, drawn from
//!   the whole decoder and filtered to what keeps a program running — data
//!   processing on every register but the two that hold data pointers, every
//!   addressing mode off those pointers and the stack, `IT` blocks, forward
//!   branches of every kind, and now and then an instruction outside the
//!   subset or an access that faults. Around it, a prologue that sets every
//!   flag and register, and on most seeds arms SysTick to interrupt every few
//!   dozen cycles and sets `CCR.UNALIGN_TRP` and `CCR.DIV_0_TRP`; a HardFault
//!   handler that steps over the faulting instruction and returns; and a
//!   SysTick handler that counts. So faults, exception entry and return
//!   through a lifted `BX LR`, and interrupts landing between any two
//!   instructions of a block are all in every seed.
//! * Directed cases, in the tests below, one per rule worth naming.
//! * The built conformance corpus (`conformance`), run in lockstep the same
//!   way wherever there is a `clang`.
//!
//! No emulator source of any licence was consulted (`ROADMAP.md` §1).

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::core::device::{Device, ResetKind};
use crate::core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};
use crate::core::state::{ChunkWriter, MachineShape, StateWriter};

use super::isa::{Insn, decode, is_32bit};
use super::{ArmV7m, Config, Engine};

/// Where the program is: a vector table, then code.
pub(super) const CODE_BASE: u32 = 0x0000_0000;
/// How big the code region is.
pub(super) const CODE_SIZE: u64 = 0x1_0000;
/// Where data lives, and the stack at its top.
pub(super) const DATA_BASE: u32 = 0x2000_0000;
/// How big the data region is.
pub(super) const DATA_SIZE: u64 = 0x1_0000;

/// One core under one engine, on its own copy of the memory.
pub(super) struct Rig {
    pub(super) cpu: ArmV7m,
    pub(super) code: Arc<RamStore>,
    pub(super) data: Arc<RamStore>,
}

/// A program, and how to run it.
#[derive(Clone)]
pub(super) struct Case {
    pub(super) name: String,
    pub(super) code: Vec<u8>,
    pub(super) data: Vec<u8>,
    pub(super) part: Config,
    pub(super) idle_skip: bool,
    /// The budgets, in order; the run repeats them until `total` cycles.
    pub(super) slices: Vec<u64>,
    pub(super) total: u64,
}

/// Build one core.
pub(super) fn rig(case: &Case, engine: Engine) -> Rig {
    let code = Arc::new(RamStore::new(CODE_SIZE));
    code.write_at(0, &case.code).expect("the program fits");
    let data = Arc::new(RamStore::new(DATA_SIZE));
    data.write_at(0, &case.data).expect("the data fits");
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
    {
        let mut topo = space.topology();
        topo.map(Region::ram("code", Arc::clone(&code)), u64::from(CODE_BASE))
            .expect("code fits");
        topo.map(Region::ram("data", Arc::clone(&data)), u64::from(DATA_BASE))
            .expect("data fits");
    }
    let cpu = ArmV7m::new(case.part).with_engine(engine);
    cpu.attach_space(Arc::new(space));
    Device::reset(&cpu, ResetKind::Cold);
    cpu.set_idle_skip(case.idle_skip);
    Rig { cpu, code, data }
}

/// Everything about a rig the comparison looks at, as bytes.
fn observe(rig: &Rig) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut writer = StateWriter::new(MachineShape::new());
    {
        let mut chunk: ChunkWriter<'_> = writer
            .chunk("cpu", super::CLASS.name, super::CLASS.version)
            .expect("a chunk");
        Device::save(&rig.cpu, &mut chunk).expect("saves");
    }
    let snapshot = writer.to_vec().expect("serialises");
    let mut code = vec![0u8; CODE_SIZE as usize];
    rig.code.read_at(0, &mut code).expect("reads");
    let mut data = vec![0u8; DATA_SIZE as usize];
    rig.data.read_at(0, &mut data).expect("reads");
    (snapshot, code, data)
}

/// The engines compared against the interpreter.
pub(super) const SUBJECTS: [Engine; 2] = [Engine::Jit, Engine::JitHost];

/// What a lockstep run did.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Verdict {
    /// Budgets compared.
    pub(super) slices: u64,
    /// Guest instructions the subjects retired inside blocks.
    pub(super) lifted: u64,
    /// And left to the interpreter.
    pub(super) interpreted: u64,
    /// Of `lifted`, those whose boundaries were taken a run at a time.
    pub(super) batched: u64,
    /// Accesses the subjects' generated code served itself.
    pub(super) inlined: u64,
}

/// Run `case` on the interpreter and on every engine in [`SUBJECTS`], and
/// compare after every budget. `stop` is asked after each budget whether the
/// program is done.
pub(super) fn compare_until(case: &Case, stop: impl Fn(&Rig) -> bool) -> Result<Verdict, String> {
    let oracle = rig(case, Engine::Interp);
    let subjects: Vec<Rig> = SUBJECTS.iter().map(|&e| rig(case, e)).collect();
    let mut verdict = Verdict::default();
    let mut spent = 0u64;
    let mut k = 0usize;
    while spent < case.total {
        let slice = case.slices[k % case.slices.len()];
        k += 1;
        let pc = oracle.cpu.pc();
        let want_used = oracle.cpu.run(slice);
        let want = observe(&oracle);
        for (engine, subject) in SUBJECTS.iter().zip(&subjects) {
            let used = subject.cpu.run(slice);
            let got = observe(subject);
            if used != want_used || got != want {
                return Err(divergence(
                    case, *engine, k, slice, pc, &oracle, subject, want_used, used,
                ));
            }
        }
        verdict.slices += 1;
        spent += want_used.max(1);
        if stop(&oracle) {
            break;
        }
    }
    for subject in &subjects {
        if let Some(stats) = subject.cpu.jit_stats() {
            verdict.lifted += stats.retired;
            verdict.interpreted += stats.interpreted;
            verdict.batched += stats.batched;
            verdict.inlined += stats.inlined;
        }
    }
    Ok(verdict)
}

/// [`compare_until`] for the whole of `case.total`.
pub(super) fn compare(case: &Case) -> Result<Verdict, String> {
    compare_until(case, |_| false)
}

#[allow(clippy::too_many_arguments)]
fn divergence(
    case: &Case,
    engine: Engine,
    slice: usize,
    budget: u64,
    pc: u32,
    oracle: &Rig,
    subject: &Rig,
    want_used: u64,
    used: u64,
) -> String {
    let a = oracle.cpu.regs();
    let b = subject.cpu.regs();
    let (sa, ca, da) = observe(oracle);
    let (sb, cb, db) = observe(subject);
    let first = |x: &[u8], y: &[u8]| x.iter().zip(y).position(|(p, q)| p != q);
    format!(
        "{}: {engine:?} diverged in budget {slice} ({budget} cycles, entered at {pc:#010x})\n\
         used: interp {want_used}, {engine:?} {used}\n\
         cycles: interp {}, {engine:?} {}\n\
         interp: {a}\n\
         {engine:?}: {b}\n\
         snapshot first differs at {:?}; code at {:?}; data at {:?}\n\
         cfsr: interp {:#010x}, {engine:?} {:#010x}\n\
         stats: {:?}",
        case.name,
        oracle.cpu.cycles(),
        subject.cpu.cycles(),
        first(&sa, &sb),
        first(&ca, &cb),
        first(&da, &db).map(|o| o as u64 + u64::from(DATA_BASE)),
        oracle.cpu.with_sys(|s| s.cfsr),
        subject.cpu.with_sys(|s| s.cfsr),
        subject.cpu.jit_stats(),
    )
}

// ---------------------------------------------------------------------------
// An assembler, of the few instructions the scaffolding needs
// ---------------------------------------------------------------------------

/// A Thumb program being written.
#[derive(Default)]
pub(super) struct Asm {
    pub(super) halves: Vec<u16>,
}

impl Asm {
    /// The address of the next halfword, with the program based at `base`.
    pub(super) fn here(&self, base: u32) -> u32 {
        base + 2 * self.halves.len() as u32
    }

    pub(super) fn h(&mut self, h: u16) -> &mut Self {
        self.halves.push(h);
        self
    }

    pub(super) fn w(&mut self, first: u16, second: u16) -> &mut Self {
        self.halves.push(first);
        self.halves.push(second);
        self
    }

    /// `MOVW rd, #imm16` and, where the top half is not zero, `MOVT`.
    pub(super) fn mov32(&mut self, rd: u8, value: u32) -> &mut Self {
        let half = |top: bool, imm: u32| -> (u16, u16) {
            let base: u16 = if top { 0xf2c0 } else { 0xf240 };
            let first = base | ((((imm >> 11) & 1) as u16) << 10) | ((imm >> 12) & 0xf) as u16;
            let second =
                ((((imm >> 8) & 7) as u16) << 12) | (u16::from(rd) << 8) | (imm & 0xff) as u16;
            (first, second)
        };
        let (a, b) = half(false, value & 0xffff);
        self.w(a, b);
        if value >> 16 != 0 {
            let (a, b) = half(true, value >> 16);
            self.w(a, b);
        }
        self
    }

    /// `STR rt, [rn, #imm]`, word-scaled `imm` below 128.
    pub(super) fn str_imm(&mut self, rt: u8, rn: u8, imm: u32) -> &mut Self {
        self.h(0x6000 | (((imm / 4) as u16) << 6) | (u16::from(rn) << 3) | u16::from(rt))
    }

    /// `MSR APSR_nzcvq, rn`.
    pub(super) fn msr_apsr(&mut self, rn: u8) -> &mut Self {
        self.w(0xf380 | u16::from(rn), 0x8800)
    }

    /// `B .`
    pub(super) fn spin(&mut self) -> &mut Self {
        self.h(0xe7fe)
    }

    pub(super) fn bytes(&self) -> Vec<u8> {
        self.halves.iter().flat_map(|h| h.to_le_bytes()).collect()
    }
}

/// A small xorshift generator: the corpus is a function of its seed.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub(super) fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// Where the scaffolding lives in the code region.
const FAULT_HANDLER: u32 = 0x80;
const TICK_HANDLER: u32 = 0xc0;
const ENTRY: u32 = 0x100;
/// Where the SysTick handler counts.
const TICKS: u32 = DATA_BASE + 0xfff0;
/// The two data pointers the stream addresses memory through, which nothing
/// in it overwrites but a write-back.
const PTR_A: u8 = 6;
const PTR_B: u8 = 7;

/// The vector table, the handlers, and `entry` as the reset vector.
pub(super) fn scaffold() -> Asm {
    let mut a = Asm::default();
    // The vector table: the stack at the top of data, reset at ENTRY, every
    // fault to FAULT_HANDLER, SysTick to TICK_HANDLER, and the rest of the
    // first thirty-two to the fault handler too.
    let mut table = vec![0u32; 32];
    table[0] = DATA_BASE + DATA_SIZE as u32 - 0x100;
    table[1] = ENTRY | 1;
    for (n, slot) in table.iter_mut().enumerate().skip(2) {
        *slot = FAULT_HANDLER | 1;
        if n == 15 {
            *slot = TICK_HANDLER | 1;
        }
    }
    for word in &table {
        a.h(*word as u16).h((*word >> 16) as u16);
    }
    while a.here(CODE_BASE) < FAULT_HANDLER {
        a.spin();
    }
    // Step over the faulting instruction and return: read the stacked PC,
    // add the instruction's width, write it back. Escalated faults included,
    // since every configurable fault is HardFault until SHCSR enables it.
    a.h(0x9906) // ldr r1, [sp, #24]
        .h(0x880a) // ldrh r2, [r1]
        .h(0x0ad3) // lsrs r3, r2, #11
        .h(0x2b1d) // cmp r3, #0x1d
        .h(0xd301) // bcc narrow
        .h(0x3104) // adds r1, #4
        .h(0xe000) // b store
        .h(0x3102) // narrow: adds r1, #2
        .h(0x9106) // store: str r1, [sp, #24]
        .h(0x4770); // bx lr
    while a.here(CODE_BASE) < TICK_HANDLER {
        a.spin();
    }
    a.mov32(0, TICKS)
        .h(0x6801) // ldr r1, [r0]
        .h(0x3101) // adds r1, #1
        .h(0x6001) // str r1, [r0]
        .h(0x4770); // bx lr
    while a.here(CODE_BASE) < ENTRY {
        a.spin();
    }
    a
}

/// What a random instruction may be, given the registers the stream keeps.
fn acceptable(insn: Insn, rng: &mut Rng) -> bool {
    let keep = |r: u8| matches!(r & 0xf, 6 | 7 | 13 | 15);
    let base_ok = |r: u8| matches!(r & 0xf, 6 | 7 | 13);
    match insn {
        Insn::DataProc { op, rd, .. } => op.is_test() || !keep(rd),
        Insn::ShiftReg { rd, .. }
        | Insn::Adr { rd, .. }
        | Insn::MovImm16 { rd, .. }
        | Insn::Mul { rd, .. }
        | Insn::Misc { rd, .. }
        | Insn::Bitfield { rd, .. }
        | Insn::Extend { rd, .. } => !keep(rd),
        Insn::Div { rd, .. } => !keep(rd),
        Insn::MulLong { rdlo, rdhi, .. } => !keep(rdlo) && !keep(rdhi),
        Insn::LoadStore {
            load,
            rt,
            rn,
            offset,
            wback,
            unpriv,
            ..
        } => {
            let regs = matches!(offset, super::isa::MemOffset::Reg { .. });
            (!load || !keep(rt))
                && (base_ok(rn) || rng.chance(3))
                && (!regs || rng.chance(30))
                && (!wback || (rn & 0xf != 13 && rn & 0xf != rt & 0xf))
                && (!unpriv || rng.chance(20))
        }
        Insn::LoadLiteral { rt, .. } => !keep(rt),
        Insn::LoadStoreDual {
            load,
            rt,
            rt2,
            rn,
            wback,
            ..
        } => {
            (!load || (!keep(rt) && !keep(rt2) && rt != rt2))
                && base_ok(rn)
                && (!wback || (rn & 0xf != 13 && rn != rt && rn != rt2))
        }
        Insn::LoadStoreMultiple {
            load,
            rn,
            list,
            wback,
            ..
        } => {
            let banned = if load { 0xe0c0 } else { 0xa000 };
            list != 0
                && list & banned == 0
                && (rn & 0xf == 13 || base_ok(rn))
                && (!wback || list & (1 << (rn & 0xf)) == 0)
        }
        // Occasionally something outside the subset, which the engine has to
        // leave to the interpreter: the ones that keep the program running.
        Insn::Barrier { .. } | Insn::Hint { .. } | Insn::ClearExclusive => rng.chance(20),
        Insn::Mrs { rd, .. } => !keep(rd) && rng.chance(10),
        Insn::Sat { rd, .. } | Insn::Sel { rd, .. } | Insn::Simd { rd, .. } => {
            !keep(rd) && rng.chance(10)
        }
        _ => false,
    }
}

/// One random instruction the stream may hold, as halfwords.
fn random_insn(rng: &mut Rng) -> (Vec<u16>, Insn) {
    loop {
        let wide = rng.chance(45);
        let first = if wide {
            (((0b11101 + rng.below(3)) as u16) << 11) | (rng.next() as u16 & 0x7ff)
        } else {
            let h = rng.next() as u16;
            if is_32bit(h) {
                continue;
            }
            h
        };
        let second = if wide { rng.next() as u16 } else { 0 };
        let insn = decode(first, second);
        // Control flow is placed by the generator, not drawn: a random one
        // would leave the program.
        if matches!(
            insn,
            Insn::Branch { .. }
                | Insn::BranchLink { .. }
                | Insn::Bx { .. }
                | Insn::Blx { .. }
                | Insn::Cbz { .. }
                | Insn::TableBranch { .. }
                | Insn::It { .. }
        ) {
            continue;
        }
        if acceptable(insn, rng) {
            let halves = if wide {
                vec![first, second]
            } else {
                vec![first]
            };
            return (halves, insn);
        }
    }
}

/// One random program, seeded.
pub(super) fn random_program(seed: u64, part: Config) -> Case {
    let mut rng = Rng::new(seed);
    let mut a = scaffold();

    // System setup: CCR's trap bits and SysTick.
    let ccr = (if rng.chance(40) { 1 << 3 } else { 0 }) | (if rng.chance(40) { 1 << 4 } else { 0 });
    a.mov32(0, 0xe000_ed14).mov32(1, ccr).str_imm(1, 0, 0);
    if rng.chance(75) {
        let reload = 20 + rng.below(200) as u32;
        a.mov32(0, 0xe000_e010)
            .mov32(1, reload)
            .str_imm(1, 0, 4)
            .mov32(1, 0)
            .str_imm(1, 0, 8)
            .mov32(1, 7)
            .str_imm(1, 0, 0);
    }
    // Flags, then every register.
    a.mov32(0, (rng.next() as u32) & 0xf800_0000).msr_apsr(0);
    for r in 0u8..13 {
        let value = match r {
            PTR_A => DATA_BASE + 0x4000,
            PTR_B => DATA_BASE + 0x8000,
            _ => match rng.below(4) {
                0 => rng.below(64) as u32,
                1 => DATA_BASE + rng.below(DATA_SIZE - 0x200) as u32,
                _ => rng.next() as u32,
            },
        };
        a.mov32(r, value);
    }

    // The stream: instructions, placed branches and `IT` blocks.
    let count = 40 + rng.below(160) as usize;
    let mut stream: Vec<Vec<u16>> = Vec::new();
    let mut fixups: Vec<(usize, u8)> = Vec::new();
    while stream.len() < count {
        match rng.below(20) {
            0 => {
                // An `IT` block of one to four instructions.
                let cond = rng.below(14) as u16;
                let n = 1 + rng.below(4) as u16;
                let mut mask = 0u16;
                for k in 0..n.saturating_sub(1) {
                    let then = rng.chance(50);
                    let bit = if then { cond & 1 } else { !cond & 1 };
                    mask |= bit << (3 - k);
                }
                mask |= 1 << (4 - n);
                stream.push(vec![0xbf00 | (cond << 4) | mask]);
                for _ in 0..n {
                    stream.push(random_insn(&mut rng).0);
                }
            }
            1 => {
                // A forward branch over the next few instructions, of a kind
                // drawn at random; the offset is patched once they exist.
                let kind = rng.below(4) as u8;
                fixups.push((stream.len(), kind));
                stream.push(vec![0, 0]);
            }
            _ => stream.push(random_insn(&mut rng).0),
        }
    }
    // Patch the branches: each skips one to three instructions.
    let starts: Vec<u32> = {
        let mut at = a.here(CODE_BASE);
        let mut v = Vec::new();
        for insn in &stream {
            v.push(at);
            at += 2 * insn.len() as u32;
        }
        v.push(at);
        v
    };
    for (i, kind) in fixups {
        let skip = 1 + rng.below(3) as usize;
        let target = starts[(i + 1 + skip).min(starts.len() - 1)];
        let from = starts[i] + 4;
        let offset = target.wrapping_sub(from);
        stream[i] = match kind {
            // `CBZ`/`CBNZ r0-r5`, padded to a word with a `NOP`.
            0 => {
                let rn = rng.below(6) as u16;
                let nz = rng.below(2) as u16;
                let off = offset / 2;
                vec![
                    0xb100
                        | (nz << 11)
                        | (((off >> 5) & 1) as u16) << 9
                        | ((off & 0x1f) as u16) << 3
                        | rn,
                    0xbf00,
                ]
            }
            // `B<c>`, padded.
            1 => {
                let cond = rng.below(14) as u16;
                vec![0xd000 | (cond << 8) | ((offset / 2) & 0xff) as u16, 0xbf00]
            }
            // `B`, padded.
            2 => vec![0xe000 | ((offset / 2) & 0x7ff) as u16, 0xbf00],
            // `BL`, which also moves LR.
            _ => {
                let imm = offset / 2;
                let imm11 = (imm & 0x7ff) as u16;
                let imm10 = ((imm >> 11) & 0x3ff) as u16;
                // J1 = J2 = 1 with S = 0: a small forward offset.
                vec![0xf000 | imm10, 0xf800 | imm11]
            }
        };
    }
    for insn in &stream {
        for &h in insn {
            a.h(h);
        }
    }
    a.spin();

    let mut data = vec![0u8; DATA_SIZE as usize];
    for byte in &mut data {
        *byte = rng.next() as u8;
    }
    let slices = (0..16).map(|_| 1 + rng.below(300)).collect();
    Case {
        name: format!("random seed {seed}"),
        code: a.bytes(),
        data,
        part,
        idle_skip: rng.chance(50),
        slices,
        total: 30_000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn agreed(case: &Case) -> Verdict {
        match compare(case) {
            Ok(v) => v,
            Err(d) => panic!("{d}"),
        }
    }

    /// A program of `body`, after the scaffold, ending in `B .`.
    fn directed(name: &str, body: &[u16], slices: &[u64]) -> Case {
        let mut a = scaffold();
        a.mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        for &h in body {
            a.h(h);
        }
        a.spin();
        Case {
            name: name.into(),
            code: a.bytes(),
            data: (0..DATA_SIZE).map(|i| (i * 7 + 3) as u8).collect(),
            part: Config::CORTEX_M4,
            idle_skip: false,
            slices: slices.to_vec(),
            total: 5_000,
        }
    }

    #[test]
    fn the_scaffold_assembles_what_it_says() {
        let a = scaffold();
        let at = |addr: u32| a.halves[(addr / 2) as usize];
        assert!(matches!(
            decode(at(FAULT_HANDLER), 0),
            Insn::LoadStore { load: true, .. }
        ));
        assert!(matches!(
            decode(at(FAULT_HANDLER + 18), 0),
            Insn::Bx { rm: 14 }
        ));
        assert!(matches!(
            decode(at(TICK_HANDLER), at(TICK_HANDLER + 2)),
            Insn::MovImm16 { rd: 0, .. }
        ));
    }

    #[test]
    fn straight_line_arithmetic_agrees_at_every_budget() {
        // movs r0,#5; adds r0,#3; lsls r1,r0,#4; subs r2,r1,r0; muls r2,r1;
        // eors r0,r2; rsbs r3,r0,#0; adcs r3,r1; sbcs r3,r2; rors r3,r0
        let body = [
            0x2005, 0x3003, 0x0101, 0x1a0a, 0x434a, 0x4050, 0x4243, 0x414b, 0x4193, 0x41c3,
        ];
        for slices in [&[1u64][..], &[2, 3], &[7], &[100]] {
            agreed(&directed("arithmetic", &body, slices));
        }
    }

    #[test]
    fn loads_stores_and_multiple_transfers_agree() {
        let body = [
            0x6830, // ldr r0, [r6]
            0x6871, // ldr r1, [r6, #4]
            0x8932, // ldrh r2, [r6, #8]
            0x56b3, // ldrsb r3, [r6, r2]... (register offset)
            0x6038, // str r0, [r7]
            0xc70f, // stmia r7!, {r0-r3}
            0xb40f, // push {r0-r3}
            0xbc0f, // pop {r0-r3}
            0xe8b6, 0x000f, // ldmia.w r6!, {r0-r3}
            0xe9d6, 0x0102, // ldrd r0, r1, [r6, #8]
            0xf856, 0x0f04, // ldr.w r0, [r6, #4]!
        ];
        for slices in [&[1u64][..], &[5], &[1000]] {
            agreed(&directed("memory", &body, slices));
        }
    }

    #[test]
    fn it_blocks_select_and_skip_exactly() {
        let body = [
            0x2800, // cmp r0, #0
            0xbf0c, // ite eq
            0x2101, // moveq r1, #1
            0x2102, // movne r1, #2
            0x2901, // cmp r1, #1
            0xbf1e, // ittt ne
            0x6832, // ldrne r2, [r6]
            0x3201, // addne r2, #1
            0x6032, // strne r2, [r6]
            0x4288, // cmp r0, r1
            0xbfb8, // it lt
            0x4608, // movlt r0, r1
        ];
        for slices in [&[1u64][..], &[2], &[3], &[1000]] {
            agreed(&directed("it", &body, slices));
        }
    }

    #[test]
    fn a_fault_in_a_block_is_taken_where_the_interpreter_takes_it() {
        // Through a pointer to nothing: a precise BusFault, escalated, which
        // the handler steps over. Then an LDM that faults on its third word:
        // the first two registers keep what they loaded and the base is put
        // back (DDI 0403E.b B1.5.10).
        let mut body = Vec::new();
        let mut a = Asm::default();
        a.mov32(5, 0x4000_0000);
        body.extend_from_slice(&a.halves);
        body.extend_from_slice(&[
            0x6828, // ldr r0, [r5]
            0x3001, // adds r0, #1
        ]);
        let mut a = Asm::default();
        a.mov32(5, DATA_BASE + DATA_SIZE as u32 - 8);
        body.extend_from_slice(&a.halves);
        body.extend_from_slice(&[
            0xcd07, // ldmia r5!, {r0-r2}
            0x3001, // adds r0, #1
        ]);
        for slices in [&[1u64][..], &[3], &[50], &[1000]] {
            agreed(&directed("faults", &body, slices));
        }
    }

    /// `body` as halfwords, from an assembler.
    fn halves(build: impl FnOnce(&mut Asm)) -> Vec<u16> {
        let mut a = Asm::default();
        build(&mut a);
        a.halves
    }

    #[test]
    fn the_mpu_on_admits_its_pages_and_faults_where_it_says() {
        // PMSAv7 (DDI 0403E.b B3.5): code and data full access, and four
        // kilobytes at PTR_B no access at all; PRIVDEFENA, then the barriers
        // the architecture asks for. The load through PTR_B is a MemManage,
        // escalated, stepped over; everything around it runs in blocks the
        // engine admitted against the MPU.
        let body = halves(|a| {
            a.mov32(0, 0xe000_ed94);
            for (n, base, rasr) in [
                (0, 0x0000_0000, 0x0300_001f),
                (1, DATA_BASE, 0x0300_001f),
                (2, DATA_BASE + 0x8000, 0x0000_0017),
            ] {
                a.mov32(1, n)
                    .str_imm(1, 0, 4)
                    .mov32(1, base)
                    .str_imm(1, 0, 8)
                    .mov32(1, rasr)
                    .str_imm(1, 0, 12);
            }
            a.mov32(1, 5).str_imm(1, 0, 0);
            a.w(0xf3bf, 0x8f4f).w(0xf3bf, 0x8f6f); // dsb; isb
            a.h(0x6832) // ldr r2, [r6]
                .h(0x683b) // ldr r3, [r7]: no access
                .h(0x3201) // adds r2, #1
                .h(0x6032); // str r2, [r6]
        });
        for slices in [&[1u64][..], &[9], &[1000]] {
            agreed(&directed("mpu", &body, slices));
        }
    }

    #[test]
    fn a_bit_band_store_and_load_agree() {
        // The alias of bit 2 of the word at PTR_A (DDI 0403E.b B3.1).
        let body = halves(|a| {
            a.mov32(5, 0x2200_0000 + 0x4000 * 32);
            a.h(0x2101) // movs r1, #1
                .h(0x60a9) // str r1, [r5, #8]
                .h(0x68aa) // ldr r2, [r5, #8]
                .h(0x6833); // ldr r3, [r6]
        });
        for slices in [&[1u64][..], &[4], &[1000]] {
            agreed(&directed("bit-band", &body, slices));
        }
    }

    #[test]
    fn a_store_that_pends_an_exception_ends_its_block_there() {
        // `ICSR.PENDSVSET` (DDI 0403E.b B3.2.4): PendSV is taken at the next
        // boundary, mid-block, and the scaffold's handler steps over one
        // instruction — so where it is taken shows in r2.
        let body = halves(|a| {
            a.mov32(0, 0xe000_ed04).mov32(1, 1 << 28);
            a.h(0x6001) // str r1, [r0]
                .h(0x3201)
                .h(0x3201)
                .h(0x3201)
                .h(0x3201); // adds r2, #1 four times
        });
        for slices in [&[1u64][..], &[5], &[1000]] {
            agreed(&directed("pendsv", &body, slices));
        }
    }

    #[test]
    fn every_pc_writing_load_agrees() {
        // BLX to a function that pushes LR and returns with `POP {pc}`; BLX
        // to one that dispatches through TBB and returns with `BX LR`; and
        // an `LDR pc` through memory.
        let mut a = scaffold();
        a.mov32(PTR_A, DATA_BASE + 0x4000);
        a.mov32(4, 0x801)
            .h(0x47a0) // blx r4
            .h(0x3001) // adds r0, #1
            .h(0x2101) // movs r1, #1
            .mov32(4, 0x841)
            .h(0x47a0) // blx r4
            .h(0x3002) // adds r0, #2
            .mov32(1, 0x861)
            .h(0x6031) // str r1, [r6]
            .w(0xf8d6, 0xf000); // ldr.w pc, [r6]
        while a.here(CODE_BASE) < 0x800 {
            a.spin();
        }
        a.h(0xb510).h(0x3005).h(0xbd10); // push {r4, lr}; adds r0, #5; pop {r4, pc}
        while a.here(CODE_BASE) < 0x840 {
            a.spin();
        }
        a.w(0xe8df, 0xf001) // tbb [pc, r1]
            .h(0x0202) // the table: both entries two halfwords on
            .h(0xbf00)
            .h(0x3007) // adds r0, #7
            .h(0x4770); // bx lr
        while a.here(CODE_BASE) < 0x860 {
            a.spin();
        }
        a.h(0x3009).spin(); // adds r0, #9; b .
        let case = Case {
            name: "pc-writes".into(),
            code: a.bytes(),
            data: vec![0; DATA_SIZE as usize],
            part: Config::CORTEX_M4,
            idle_skip: false,
            slices: vec![1],
            total: 400,
        };
        for slices in [&[1u64][..], &[2], &[7], &[1000]] {
            agreed(&Case {
                slices: slices.to_vec(),
                ..case.clone()
            });
        }
        let r = rig(&case, Engine::Jit);
        r.cpu.run(400);
        assert_eq!(
            r.cpu.reg(0),
            5 + 1 + 7 + 2 + 9,
            "the program took every path"
        );
    }

    /// How a [`looped`] program sets the core up before its loop.
    #[derive(Clone, Copy, Default)]
    struct Setup {
        /// `SYST_RVR`, with SysTick enabled and interrupting; none for zero.
        reload: u32,
        /// Whether SysTick interrupts when it wraps (`TICKINT`).
        tickint: bool,
        /// `DEMCR.TRCENA` and `DWT_CTRL.CYCCNTENA`.
        cyccnt: bool,
        /// `CCR`.
        ccr: u32,
        /// `r5`, which the loops read the System Control Space through.
        r5: u32,
    }

    /// A program that sets the core up as `setup` says, then runs `body`
    /// closed by a backward `B` forever. `extra` is placed after the loop
    /// for `body` to call into (it is assembled at `CALLEES`).
    fn looped(name: &str, setup: Setup, body: &[u16], extra: &[u16]) -> Case {
        let mut a = scaffold();
        a.mov32(0, 0xe000_ed14).mov32(1, setup.ccr).str_imm(1, 0, 0);
        if setup.cyccnt {
            a.mov32(0, 0xe000_edfc)
                .mov32(1, 1 << 24)
                .str_imm(1, 0, 0)
                .mov32(0, 0xe000_1000)
                .mov32(1, 1)
                .str_imm(1, 0, 0);
        }
        if setup.reload != 0 {
            a.mov32(0, 0xe000_e010)
                .mov32(1, setup.reload)
                .str_imm(1, 0, 4)
                .mov32(1, 0)
                .str_imm(1, 0, 8)
                .mov32(1, if setup.tickint { 7 } else { 5 })
                .str_imm(1, 0, 0);
        }
        a.mov32(0, 0x1234_5678)
            .mov32(1, 3)
            .mov32(2, 0x8000_0001)
            .mov32(3, 77)
            .mov32(4, 0x00ff_00ff)
            .mov32(5, setup.r5)
            .mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        let head = a.here(CODE_BASE);
        for &h in body {
            a.h(h);
        }
        let from = a.here(CODE_BASE) + 4;
        a.h(0xe000 | ((head.wrapping_sub(from) >> 1) & 0x7ff) as u16);
        assert!(
            a.here(CODE_BASE) <= CALLEES,
            "the loop overruns its callees"
        );
        while a.here(CODE_BASE) < CALLEES {
            a.spin();
        }
        for &h in extra {
            a.h(h);
        }
        Case {
            name: name.into(),
            code: a.bytes(),
            data: (0..DATA_SIZE).map(|i| (i * 7 + 3) as u8).collect(),
            part: Config::CORTEX_M4,
            idle_skip: false,
            slices: vec![1000],
            total: 3_000,
        }
    }

    /// Where [`looped`] puts what its loop calls.
    const CALLEES: u32 = 0x600;

    /// `BL` from the instruction at `from` to `to`, as two halfwords
    /// (DDI 0403E.b A7.7.18, encoding T1).
    fn bl(from: u32, to: u32) -> [u16; 2] {
        let off = to.wrapping_sub(from + 4);
        let s = (off >> 24) & 1;
        let i1 = (off >> 23) & 1;
        let i2 = (off >> 22) & 1;
        let j1 = (!(i1 ^ s)) & 1;
        let j2 = (!(i2 ^ s)) & 1;
        [
            (0xf000 | (s << 10) | ((off >> 12) & 0x3ff)) as u16,
            (0xd000 | (j1 << 13) | (j2 << 11) | ((off >> 1) & 0x7ff)) as u16,
        ]
    }

    /// Thirty data-processing instructions with no access among them, so
    /// that one block runs all of them between two host boundaries.
    fn alu_run() -> Vec<u16> {
        let ops = [
            0x3001, // adds r0, #1
            0x1809, // adds r1, r1, r0
            0x404a, // eors r2, r1
            0x00c3, // lsls r3, r0, #3
            0x1a8c, // subs r4, r1, r2
            0x431c, // orrs r4, r3
        ];
        (0..30).map(|i| ops[i % ops.len()]).collect()
    }

    /// Every budget from one cycle to `n`, so that some budget ends at
    /// every boundary of a block.
    fn every_budget(case: &Case, n: u64) {
        for slice in 1..=n {
            agreed(&Case {
                slices: vec![slice, 3 * slice + 1],
                total: 400,
                ..case.clone()
            });
        }
    }

    #[test]
    fn a_long_block_takes_its_interrupt_at_the_interpreter_s_instruction() {
        // SysTick wrapping every `reload` cycles against a 33-cycle loop:
        // over the reloads drawn, the exception becomes pending at the end of
        // every instruction in the block, some of them at the first cycle of
        // a run the host would have taken whole. Idle tracking off and on,
        // and with TICKINT clear the wrap only counts.
        let mut batched = 0;
        for reload in (1..=70).chain([97, 250, 1000]) {
            for (idle_skip, tickint) in [(false, true), (true, true), (false, false)] {
                let case = Case {
                    idle_skip,
                    slices: vec![1000, 37, 1],
                    ..looped(
                        &format!("systick {reload} idle {idle_skip} tickint {tickint}"),
                        Setup {
                            reload,
                            tickint,
                            ..Setup::default()
                        },
                        &alu_run(),
                        &[],
                    )
                };
                batched += agreed(&case).batched;
            }
        }
        assert!(batched > 0, "no run was taken whole");
    }

    #[test]
    fn a_long_block_stops_at_every_budget() {
        let case = looped(
            "budgets",
            Setup {
                reload: 41,
                tickint: true,
                cyccnt: true,
                ..Setup::default()
            },
            &alu_run(),
            &[],
        );
        every_budget(&case, 80);
        every_budget(
            &Case {
                idle_skip: true,
                ..case
            },
            40,
        );
    }

    #[test]
    fn the_cycle_counter_and_systick_read_mid_block_agree() {
        // `DWT_CYCCNT` and `SYST_CVR` read and stored in the middle of a run
        // of arithmetic: the counters a batched epilogue advances, observed
        // at the one point a block can observe them.
        let mut body = alu_run();
        body.truncate(12);
        body.extend_from_slice(&[
            0x682b, // ldr r3, [r5]
            0x6033, // str r3, [r6]
        ]);
        body.extend(alu_run().into_iter().take(10));
        body.extend_from_slice(&[
            0x682b, // ldr r3, [r5]
            0x607b, // str r3, [r7, #4]
        ]);
        let mut batched = 0;
        for (r5, reload) in [(0xe000_1004, 0), (0xe000_1004, 53), (0xe000_e018, 53)] {
            for idle_skip in [false, true] {
                let case = Case {
                    idle_skip,
                    slices: vec![1000, 29, 3],
                    ..looped(
                        "counters",
                        Setup {
                            reload,
                            tickint: true,
                            cyccnt: true,
                            r5,
                            ..Setup::default()
                        },
                        &body,
                        &[],
                    )
                };
                batched += agreed(&case).batched;
                every_budget(&case, 30);
            }
        }
        assert!(batched > 0, "no run was taken whole");
    }

    #[test]
    fn calls_and_returns_agree() {
        // A loop calling a function that pushes LR, calls a leaf, and
        // returns with `POP {pc}`; the leaf returns with `BX LR`. Under
        // SysTick, so exception entry and return land among them too.
        let mut a = Asm::default();
        let f = CALLEES;
        let g = CALLEES + 0x40;
        a.h(0xb510) // push {r4, lr}
            .h(0x3001)
            .h(0x1809)
            .h(0x404a)
            .h(0x00c3);
        let call = bl(f + 10, g);
        a.h(call[0]).h(call[1]).h(0xbd10); // bl g; pop {r4, pc}
        while a.here(f) < g {
            a.spin();
        }
        a.h(0x1a8c).h(0x431c).h(0x4770); // subs; orrs; bx lr
        let callees = a.halves;
        for reload in [0, 61, 97] {
            for idle_skip in [false, true] {
                let s = Setup {
                    reload,
                    tickint: true,
                    cyccnt: reload != 0,
                    ..Setup::default()
                };
                // `BL` is relative and the loop's head is wherever `looped`
                // puts it, so the call goes where its placeholder — the only
                // pair of `NOP`s in the program — was assembled.
                let body = [0x3001, 0x1809, 0xbf00, 0xbf00, 0x404a, 0x00c3];
                let mut case = looped("calls", s, &body, &callees);
                let words: Vec<u16> = case
                    .code
                    .chunks(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let at = words
                    .windows(2)
                    .position(|w| w == [0xbf00, 0xbf00])
                    .expect("the placeholder");
                let call = bl(2 * at as u32, f);
                case.code[2 * at..2 * at + 2].copy_from_slice(&call[0].to_le_bytes());
                case.code[2 * at + 2..2 * at + 4].copy_from_slice(&call[1].to_le_bytes());
                case.idle_skip = idle_skip;
                case.slices = vec![1000, 17, 2];
                agreed(&case);
                every_budget(&case, 25);
                let r = rig(&case, Engine::Jit);
                r.cpu.run(2000);
                // SysTick leaves the loop at least a third of the core.
                assert!(
                    r.cpu.reg(0) > 0x1234_5678 + 5,
                    "the loop ran: r0 {:#x}, pc {:#x}",
                    r.cpu.reg(0),
                    r.cpu.pc()
                );
            }
        }
    }

    #[test]
    fn divides_agree_by_zero_with_and_without_the_trap() {
        // r1 = r0 & 3 is zero every fourth iteration: with `CCR.DIV_0_TRP`
        // a UsageFault, escalated and stepped over; without it a zero.
        let body = [
            0x3001, // adds r0, #1
            0x2103, // movs r1, #3
            0x4001, // ands r1, r0
            0xfbb4, 0xf2f1, // udiv r2, r4, r1
            0xfb94, 0xf3f1, // sdiv r3, r4, r1
            0x18a4, // adds r4, r4, r2
            0x1ae4, // subs r4, r4, r3
            0x404a, // eors r2, r1
        ];
        for ccr in [0, 1 << 4] {
            for reload in [0, 29] {
                let case = looped(
                    "divides",
                    Setup {
                        reload,
                        tickint: true,
                        ccr,
                        ..Setup::default()
                    },
                    &body,
                    &[],
                );
                agreed(&Case {
                    slices: vec![1000, 13, 1],
                    ..case.clone()
                });
                every_budget(&case, 30);
            }
        }
    }

    #[test]
    fn plain_memory_served_by_generated_code_agrees() {
        // Loads and stores of every width over RAM, round and round, so that
        // after the first pass the host backend serves them from its TLB;
        // under SysTick, with DWT_CYCCNT counting, at every budget to 40.
        let body = [
            0x6830, // ldr r0, [r6]
            0x3001, // adds r0, #1
            0x6030, // str r0, [r6]
            0x7933, // ldrb r3, [r6, #4]
            0x817b, // strh r3, [r7, #10]
            0x893a, // ldrh r2, [r7, #8]
            0xc70f, // stmia r7!, {r0-r3}
            0x3f10, // subs r7, #16
            0xcf0f, // ldmia r7!, {r0-r3}
            0x3f10, // subs r7, #16
            0xb40f, // push {r0-r3}
            0xbc0f, // pop {r0-r3}
            0xe9d6, 0x0102, // ldrd r0, r1, [r6, #8]
            0xe9c7, 0x0104, // strd r0, r1, [r7, #16]
        ];
        let mut inlined = 0;
        for reload in [0, 53] {
            for idle_skip in [false, true] {
                let case = Case {
                    idle_skip,
                    slices: vec![1000, 31, 2],
                    ..looped(
                        "plain memory",
                        Setup {
                            reload,
                            tickint: true,
                            cyccnt: true,
                            ..Setup::default()
                        },
                        &body,
                        &[],
                    )
                };
                inlined += agreed(&case).inlined;
                every_budget(&case, 40);
            }
        }
        #[cfg(all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"))]
        assert!(inlined > 0, "no access was served by generated code");
        let _ = inlined;
    }

    #[test]
    fn an_ldm_that_faults_after_inlined_loads_binds_what_they_loaded() {
        // The transfer's first two words are RAM, which the host backend
        // serves itself once the loop has been round; the third is past the
        // end of it and faults. The handler steps over the `LDM`, so the
        // registers it bound are what the program then stores (DDI 0403E.b
        // B1.5.10).
        let body = halves(|a| {
            a.mov32(5, DATA_BASE + DATA_SIZE as u32 - 8);
            a.h(0x6830) // ldr r0, [r6]
                .h(0x3001) // adds r0, #1
                .h(0x6030) // str r0, [r6]
                .h(0x6068) // str r0, [r5, #4]
                .h(0xcd07) // ldmia r5!, {r0-r2}
                .h(0x6071) // str r1, [r6, #4]
                .h(0x60b0); // str r0, [r6, #8]
        });
        for reload in [0, 61] {
            let case = Case {
                slices: vec![1000, 7],
                ..looped(
                    "ldm after inlined loads",
                    Setup {
                        reload,
                        tickint: true,
                        ..Setup::default()
                    },
                    &body,
                    &[],
                )
            };
            agreed(&case);
            every_budget(&case, 30);
        }
    }

    #[test]
    fn a_store_generated_code_makes_into_its_own_code_is_seen() {
        // The loop rewrites the immediate of its own first instruction —
        // `adds r1, #n` with n the low three bits of a counter — with a
        // halfword store the host backend serves itself once it is warm.
        // The interpreter fetches every instruction afresh; a translated
        // core must leave its block and drop the translation.
        let body = halves(|a| {
            a.h(0x3101) // head: adds r1, #1, rewritten
                .h(0x3001) // adds r0, #1
                .h(0x2207) // movs r2, #7
                .h(0x4002) // ands r2, r0
                .mov32(3, 0x3100)
                .h(0x431a) // orrs r2, r3
                .h(0x802a); // strh r2, [r5]
        });
        // Where the loop's head lands does not depend on `r5`'s value
        // below 0x10000, so one probe finds it.
        let probe = looped("probe", Setup::default(), &body, &[]);
        let head = {
            let words: Vec<u16> = probe
                .code
                .chunks(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let at = words
                .windows(2)
                .position(|w| w == [0x3101, 0x3001])
                .expect("the loop's head");
            2 * at as u32
        };
        for reload in [0, 47] {
            let case = Case {
                slices: vec![1000, 13, 1],
                ..looped(
                    "self-modifying",
                    Setup {
                        reload,
                        tickint: true,
                        r5: head,
                        ..Setup::default()
                    },
                    &body,
                    &[],
                )
            };
            agreed(&case);
            every_budget(&case, 20);
        }
    }

    #[test]
    fn random_programs_agree() {
        let mut lifted = 0;
        let mut interpreted = 0;
        let seeds: u64 = std::env::var("RSEMU_V7M_LIFT_SEEDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(150);
        for seed in 0..seeds {
            let part = if seed % 3 == 0 {
                Config::CORTEX_M3
            } else if seed % 3 == 1 {
                Config::CORTEX_M4
            } else {
                Config::CORTEX_M4F
            };
            let case = random_program(seed, part);
            let v = agreed(&case);
            lifted += v.lifted;
            interpreted += v.interpreted;
            if std::env::var("RSEMU_V7M_LIFT_TRACE").is_ok() {
                let r = rig(&case, Engine::Interp);
                r.cpu.run(case.total);
                let end = (case.code.len() as u32).wrapping_sub(2);
                let mut ticks = [0u8; 4];
                r.data
                    .read_at(u64::from(TICKS - DATA_BASE), &mut ticks)
                    .expect("reads");
                std::println!(
                    "seed {seed}: pc {:#06x} (end {end:#06x}) cfsr {:#010x} ticks {} locked {}",
                    r.cpu.pc(),
                    r.cpu.with_sys(|s| s.cfsr),
                    u32::from_le_bytes(ticks),
                    r.cpu.is_locked_up()
                );
            }
        }
        std::println!("random programs: {lifted} instructions lifted, {interpreted} interpreted");
        assert!(
            lifted > interpreted,
            "the corpus barely exercises the lifter"
        );
    }
}
