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
//! # Behind a firewall
//!
//! A case may put an `st.firewall` in the core's bus path ([`Fence`]), as an
//! STM32L496 or L4S5 has it: the core's space is nothing but the firewall's
//! `bus` filter over the memory, and the firewall's snapshot and the reset
//! pulses it sent are compared with the core's. What the filter publishes
//! clear is served from the memory behind it by the core's caches and by
//! `jit-host`'s software TLB, and everything else — the call gate, the
//! segments while closed, every fetch that may close it — still reaches the
//! filter, so the cases below hold the three engines to the filter's
//! verdicts as well as to each other.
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
    /// The firewall in the core's bus path, for a case with a [`Fence`].
    #[cfg(feature = "dev-stm32-firewall")]
    fenced: Option<fence::Fenced>,
}

/// An `st.firewall` between the core and its memory, armed as this says
/// before the core leaves reset.
///
/// The segment registers are what `FW_CSSA` through `FW_VDSL` are written
/// with: the two flash segments' starts are offsets from [`CODE_BASE`] (the
/// code region stands for the flash) and the volatile one's from
/// [`DATA_BASE`]. The firewall's own registers are at [`fence::REGS`], where
/// a program writes `FW_CR`.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "dev-stm32-firewall"), allow(dead_code))]
pub(super) struct Fence {
    /// `FW_CSSA`, `FW_CSL`, `FW_NVDSSA`, `FW_NVDSL`, `FW_VDSSA`, `FW_VDSL`.
    pub(super) segments: [u32; 6],
    /// Whether `FWDIS` is cleared, which switches the firewall on.
    pub(super) enabled: bool,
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
    /// A firewall in the core's bus path, if any.
    pub(super) fence: Option<Fence>,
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
    let space = space.into_shared();
    #[cfg(feature = "dev-stm32-firewall")]
    let (space, fenced) = match case.fence {
        Some(f) => {
            let (bus, fenced) = fence::build(f, space);
            (bus, Some(fenced))
        }
        None => (space, None),
    };
    #[cfg(not(feature = "dev-stm32-firewall"))]
    assert!(case.fence.is_none(), "a fence needs `dev-stm32-firewall`");
    let cpu = ArmV7m::new(case.part).with_engine(engine);
    cpu.attach_space(space);
    Device::reset(&cpu, ResetKind::Cold);
    cpu.set_idle_skip(case.idle_skip);
    Rig {
        cpu,
        code,
        data,
        #[cfg(feature = "dev-stm32-firewall")]
        fenced,
    }
}

/// The firewall half of a [`Rig`].
#[cfg(feature = "dev-stm32-firewall")]
pub(super) mod fence {
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use crate::core::device::Device;
    use crate::core::space::{AddressSpace, Mapping, MemAttrs, Perms};
    use crate::core::state::{ChunkWriter, MachineShape, StateWriter};
    use crate::core::sync::{AtomicU32, Ordering};
    use crate::core::value::Width;
    use crate::core::wire::{Level, Wire, WireId, WireIdAllocator, WireSink, WireSource};
    use crate::dev::stm32::firewall::{CLASS, Firewall};

    use super::{CODE_BASE, DATA_BASE, Fence};

    /// Where the firewall's registers are, in the memory behind it as on
    /// the part (RM0351 §4.4).
    pub(in super::super) const REGS: u32 = 0x4001_1c00;

    /// Counts rising edges on the firewall's reset line: what a violation
    /// sends, and with no board here, all it does.
    #[derive(Debug, Default)]
    struct Pulses(AtomicU32);

    impl WireSink for Pulses {
        fn set_level(&self, _src: WireId, _line: u32, level: Level) {
            if level.is_high() {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// What a fenced rig keeps of its firewall.
    pub(in super::super) struct Fenced {
        pub(in super::super) fw: Arc<Firewall>,
        pulses: Arc<Pulses>,
        /// The memory behind the filter, which the filter holds weakly.
        _mem: Arc<AddressSpace>,
    }

    impl Fenced {
        /// The reset pulses the firewall has sent.
        pub(in super::super) fn resets(&self) -> u32 {
            self.pulses.0.load(Ordering::Relaxed)
        }

        /// The firewall's snapshot and its pulse count, as bytes.
        pub(in super::super) fn observe(&self) -> Vec<u8> {
            let mut writer = StateWriter::new(MachineShape::new());
            {
                let mut chunk: ChunkWriter<'_> = writer
                    .chunk("fw", CLASS.name, CLASS.version)
                    .expect("a chunk");
                Device::save(self.fw.as_ref(), &mut chunk).expect("saves");
            }
            let mut bytes = writer.to_vec().expect("serialises");
            bytes.extend_from_slice(&self.resets().to_le_bytes());
            bytes
        }
    }

    /// Put a firewall in front of `mem`, armed as `fence` says, and return
    /// the space the core sees: nothing but the filter.
    pub(in super::super) fn build(
        fence: Fence,
        mem: Arc<AddressSpace>,
    ) -> (Arc<AddressSpace>, Fenced) {
        let fw = Arc::new(Firewall::build(
            u64::from(CODE_BASE),
            u64::from(DATA_BASE),
            1 << 32,
        ));
        mem.topology()
            .map(
                Device::region(fw.as_ref(), "regs").expect("regs"),
                u64::from(REGS),
            )
            .expect("the registers fit");
        fw.attach_bus(&mem);
        for (k, value) in fence.segments.iter().enumerate() {
            mem.write(
                u64::from(REGS) + 4 * k as u64,
                Width::U32,
                u64::from(*value),
                MemAttrs::DEFAULT,
            )
            .expect("a segment register");
        }
        let ids = WireIdAllocator::new();
        let id = ids.alloc();
        let pulses = Arc::new(Pulses::default());
        let wire = Wire::builder()
            .source(id)
            .sink(Arc::clone(&pulses) as Arc<dyn WireSink>, 0)
            .build_shared();
        Device::connect(fw.as_ref(), "reset", WireSource::new(wire, id)).expect("reset");
        fw.set_fwdis(!fence.enabled);
        let bus = AddressSpace::new("cpubus", 32).into_shared();
        bus.topology()
            .map_with(
                Mapping::new(Device::region(fw.as_ref(), "bus").expect("bus"), 0)
                    .with_perms(Perms::RWX),
            )
            .expect("the filter covers the bus");
        (
            bus,
            Fenced {
                fw,
                pulses,
                _mem: mem,
            },
        )
    }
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
    #[allow(unused_mut)]
    let mut snapshot = writer.to_vec().expect("serialises");
    #[cfg(feature = "dev-stm32-firewall")]
    if let Some(fenced) = &rig.fenced {
        snapshot.extend(fenced.observe());
    }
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
    /// Blocks that went back to their own entry with no call.
    pub(super) self_linked: u64,
    /// Blocks the `jit-host` subject executed as host code.
    pub(super) compiled: u64,
    /// Reset pulses the oracle's firewall sent, for a case with a [`Fence`].
    #[cfg(feature = "dev-stm32-firewall")]
    pub(super) resets: u32,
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
    #[cfg(feature = "dev-stm32-firewall")]
    if let Some(fenced) = &oracle.fenced {
        verdict.resets = fenced.resets();
    }
    for (engine, subject) in SUBJECTS.iter().zip(&subjects) {
        if let Some(stats) = subject.cpu.jit_stats() {
            if *engine == Engine::JitHost {
                verdict.compiled += stats.compiled;
            }
            verdict.lifted += stats.retired;
            verdict.interpreted += stats.interpreted;
            verdict.batched += stats.batched;
            verdict.inlined += stats.inlined;
            verdict.self_linked += stats.self_linked;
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
        // The DSP extension and the saturations, lifted since; on a part
        // without the extension the interpreter's UNDEFINED.
        Insn::Sat { rd, .. }
        | Insn::Sel { rd, .. }
        | Insn::Simd { rd, .. }
        | Insn::SatQ { rd, .. }
        | Insn::Usad { rd, .. }
        | Insn::Pkh { rd, .. } => !keep(rd),
        Insn::HalfMul { op, rd, ra, .. } => {
            !keep(rd) && (op != super::isa::HalfMulOp::Smlal || (!keep(ra) && ra != rd))
        }
        Insn::DualMul { op, rd, ra, .. } => {
            let long = matches!(
                op,
                super::isa::DualMulOp::Smlald | super::isa::DualMulOp::Smlsld
            );
            !keep(rd) && (!long || (!keep(ra) && ra != rd))
        }
        // Now and then a floating-point instruction, which on a part without
        // the unit — or with it disabled, as these programs leave it — is
        // the interpreter's `NOCP`.
        #[cfg(feature = "cpu-arm-v7m-fp")]
        Insn::Fp(f) => rng.chance(20) && fp_acceptable(f, rng),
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
        fence: None,
    }
}

// ---------------------------------------------------------------------------
// Floating point and the DSP extension
// ---------------------------------------------------------------------------

/// Single-precision values worth having in a register: both zeros, both
/// infinities, quiet and signaling NaNs with payloads and both signs, the
/// subnormal extremes, the normal extremes, the values a rounding mode
/// decides between, the edges of every integer a `VCVT` can produce, and the
/// edges of half precision.
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) const FP_EDGES: [u32; 40] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // the default NaN
    0xffc0_1234, // a quiet NaN, negative, with a payload
    0x7f80_0001, // a signaling NaN
    0xff81_2345, // a signaling NaN, negative, with a payload
    0x0000_0001, // the least subnormal
    0x807f_ffff, // the greatest subnormal, negative
    0x0040_0000, // a subnormal
    0x0080_0000, // the least normal
    0x7f7f_ffff, // the greatest finite
    0xff7f_ffff,
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x3f00_0000, // 0.5
    0x3fc0_0000, // 1.5
    0x4020_0000, // 2.5
    0xbfc0_0000, // -1.5
    0x3eaa_aaab, // 1/3, inexact everywhere
    0x4f00_0000, // 2^31
    0xcf00_0000, // -2^31
    0xcf00_0001, // just below -2^31
    0x4f80_0000, // 2^32
    0x4effffff,  // just below 2^31
    0x477f_ff00, // 65535
    0x477f_e000, // 65504, the greatest half
    0x477f_f000, // 65520, which rounds to a half infinity
    0x3380_0000, // 2^-24, the least half subnormal
    0x3880_0000, // 2^-14, the least half normal
    0x3300_0000, // 2^-25, below every half
    0x5f80_0000, // 2^64
    0x0080_0001,
    0x0100_0000,
    0x7e80_0000, // near overflow when doubled
    0x4b80_0000, // 2^24, where integers stop being exact
    0x4b80_0001,
    0x4040_0000, // 3
    0xc0a0_0000, // -5
];

/// `FPSCR`'s half-precision values worth having in a halfword, in pairs.
#[cfg(feature = "cpu-arm-v7m-fp")]
const HALF_EDGES: [u32; 6] = [
    0x7c00_fc00, // +inf, -inf
    0x7e00_7d01, // a quiet NaN, a signaling NaN
    0x0001_83ff, // the least subnormal, a negative subnormal
    0x7bff_0400, // the greatest, the least normal
    0x3c00_8000, // 1, -0
    0x3555_c000, // 1/3, -2
];

/// A data region whose words near the two pointers are edge values: what a
/// `VLDR` or `VLDM` off them loads.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn fp_data(rng: &mut Rng) -> Vec<u8> {
    let mut data = vec![0u8; DATA_SIZE as usize];
    for word in data.chunks_mut(4) {
        let v = match rng.below(10) {
            0..=5 => FP_EDGES[rng.below(FP_EDGES.len() as u64) as usize],
            6 => HALF_EDGES[rng.below(HALF_EDGES.len() as u64) as usize],
            _ => rng.next() as u32,
        };
        word.copy_from_slice(&v.to_le_bytes());
    }
    data
}

impl Asm {
    /// A 32-bit encoding, first halfword in the high half.
    pub(super) fn wide(&mut self, encoding: u32) -> &mut Self {
        self.w((encoding >> 16) as u16, encoding as u16)
    }
}

#[cfg(feature = "cpu-arm-v7m-fp")]
impl Asm {
    /// `VMOV S<s>, R<r>`.
    pub(super) fn vmov_s_r(&mut self, s: u8, r: u8) -> &mut Self {
        let vn = u16::from(s >> 1);
        let n = u16::from(s & 1);
        self.w(0xee00 | vn, (u16::from(r) << 12) | 0x0a10 | (n << 7))
    }

    /// `VMSR FPSCR, R<r>`.
    pub(super) fn vmsr(&mut self, r: u8) -> &mut Self {
        self.w(0xeee1, (u16::from(r) << 12) | 0x0a10)
    }

    /// `CPACR.CP10`/`CP11` to full access, or to none: through `r0` and
    /// `r1`.
    pub(super) fn cpacr(&mut self, on: bool) -> &mut Self {
        self.mov32(0, 0xe000_ed88)
            .mov32(1, if on { 0xf << 20 } else { 0 })
            .str_imm(1, 0, 0)
    }
}

/// Whether a random floating-point instruction may be in a stream.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn fp_acceptable(f: super::fpisa::FpInsn, rng: &mut Rng) -> bool {
    use super::fpisa::FpInsn;
    let keep = |r: u8| matches!(r & 0xf, 6 | 7 | 13 | 15);
    let base_ok = |r: u8| matches!(r & 0xf, 6 | 7 | 13);
    match f {
        FpInsn::Mem { load, rn, .. } => {
            base_ok(rn) || (load && rn & 0xf == 15) || (rn & 0xf != 15 && rng.chance(3))
        }
        FpInsn::Multi {
            rn,
            writeback,
            count,
            ..
        } => {
            count <= 16
                && match rn & 0xf {
                    6 | 7 => true,
                    13 => !writeback || rng.chance(30),
                    15 => false,
                    _ => rng.chance(3) && !writeback,
                }
        }
        FpInsn::MovCore {
            to_fp: false, rt, ..
        } => !keep(rt),
        FpInsn::MovCore2 {
            to_fp: false,
            rt,
            rt2,
            ..
        } => !keep(rt) && !keep(rt2),
        FpInsn::Sys {
            to_core: true, rt, ..
        } => rt & 0xf == 15 || !keep(rt),
        // A random `FPSCR`: a new rounding mode, flush-to-zero and default
        // NaN on or off, cumulative bits set or cleared.
        FpInsn::Sys { to_core: false, .. } => rng.chance(40),
        _ => true,
    }
}

/// One random floating-point instruction, as halfwords: the coprocessor
/// space drawn at random and kept where it decodes to one.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn random_fp_insn(rng: &mut Rng) -> Vec<u16> {
    loop {
        let first = match rng.below(10) {
            0..=6 => 0xee00 | (rng.next() as u16 & 0xff),
            7 => 0xed00 | (rng.next() as u16 & 0xff),
            8 => 0xec00 | (rng.next() as u16 & 0xff),
            _ => 0xfe00 | (rng.next() as u16 & 0xff),
        };
        let cp = if rng.chance(85) { 0x0a00 } else { 0x0b00 };
        let second = (rng.next() as u16 & 0xf0ff) | cp;
        if let Insn::Fp(f) = decode(first, second)
            && fp_acceptable(f, rng)
        {
            return vec![first, second];
        }
    }
}

/// The scaffold, with a SysTick handler that uses the floating-point unit
/// where `tick_fp` asks: `VADD.F32 s0, s0, s1` before it counts, which is
/// the first floating-point instruction after an exception entry and so the
/// one that makes the lazy state preservation the entry deferred.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn fp_scaffold(tick_fp: bool) -> Asm {
    let mut a = scaffold();
    if tick_fp {
        // The handler ends at its `BX LR` and spins follow it, so it moves
        // two halfwords on to make room in front.
        let at = (TICK_HANDLER / 2) as usize;
        let end = at
            + a.halves[at..]
                .iter()
                .position(|&h| h == 0x4770)
                .expect("the handler returns");
        let handler: Vec<u16> = a.halves[at..=end].to_vec();
        a.halves[at] = 0xee30;
        a.halves[at + 1] = 0x0a20;
        a.halves[at + 2..end + 3].copy_from_slice(&handler);
    }
    a
}

/// One random program that leans on the floating-point unit, seeded.
///
/// The FPU enabled on most seeds and disabled on some, and toggled through
/// `CPACR` mid-stream on a few, so `NOCP` is taken at random points;
/// `FPCCR`'s `ASPEN`/`LSPEN` drawn; `FPSCR` drawn — every rounding mode,
/// flush-to-zero and default NaN on and off — and redrawn by random `VMSR`s
/// in the stream; every register loaded with an edge value; SysTick on most
/// seeds, with a handler that uses the FPU on some, so lazy state
/// preservation is triggered at random points; and the stream itself random
/// floating-point encodings drawn from the whole coprocessor space, among
/// the integer instructions, in `IT` blocks, and with `VMRS APSR_nzcv`
/// feeding conditional branches.
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) fn random_fp_program(seed: u64, part: Config) -> Case {
    let mut rng = Rng::new(seed ^ 0xf10a_7f10_a7f1_0a7f);
    let tick_fp = rng.chance(40);
    let mut a = fp_scaffold(tick_fp);

    let ccr = (if rng.chance(40) { 1 << 3 } else { 0 }) | (if rng.chance(40) { 1 << 4 } else { 0 });
    a.mov32(0, 0xe000_ed14).mov32(1, ccr).str_imm(1, 0, 0);
    a.cpacr(!rng.chance(8));
    if rng.chance(30) {
        // FPCCR: ASPEN and LSPEN, each on or off.
        let fpccr =
            (if rng.chance(70) { 1 << 31 } else { 0 }) | (if rng.chance(70) { 1 << 30 } else { 0 });
        a.mov32(0, 0xe000_ef34).mov32(1, fpccr).str_imm(1, 0, 0);
    }
    let rmode = (rng.below(4) as u32) << 22;
    let fz = if rng.chance(30) { 1 << 24 } else { 0 };
    let dn = if rng.chance(30) { 1 << 25 } else { 0 };
    let sticky = if rng.chance(30) {
        rng.next() as u32 & 0x9f
    } else {
        0
    };
    a.mov32(0, rmode | fz | dn | sticky).vmsr(0);
    for s in 0..32u8 {
        let v = FP_EDGES[rng.below(FP_EDGES.len() as u64) as usize];
        a.mov32(0, v).vmov_s_r(s, 0);
    }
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
    a.mov32(0, (rng.next() as u32) & 0xf800_0000).msr_apsr(0);
    for r in 0u8..13 {
        let value = match r {
            PTR_A => DATA_BASE + 0x4000,
            PTR_B => DATA_BASE + 0x8000,
            _ => match rng.below(4) {
                0 => rng.below(64) as u32,
                1 => FP_EDGES[rng.below(FP_EDGES.len() as u64) as usize],
                _ => rng.next() as u32,
            },
        };
        a.mov32(r, value);
    }

    let count = 60 + rng.below(140) as usize;
    let mut stream: Vec<Vec<u16>> = Vec::new();
    let mut fixups: Vec<usize> = Vec::new();
    while stream.len() < count {
        match rng.below(40) {
            0..=1 => {
                // An `IT` block of floating-point and integer instructions.
                let cond = rng.below(14) as u16;
                let n = 1 + rng.below(4) as u16;
                let mut mask = 0u16;
                for k in 0..n.saturating_sub(1) {
                    let bit = if rng.chance(50) { cond & 1 } else { !cond & 1 };
                    mask |= bit << (3 - k);
                }
                mask |= 1 << (4 - n);
                stream.push(vec![0xbf00 | (cond << 4) | mask]);
                for _ in 0..n {
                    stream.push(if rng.chance(70) {
                        random_fp_insn(&mut rng)
                    } else {
                        random_insn(&mut rng).0
                    });
                }
            }
            2 => {
                // `VCMP`, `VMRS APSR_nzcv`, and a conditional branch over the
                // next one to three instructions.
                stream.push(random_fp_insn(&mut rng));
                stream.push(vec![0xeef1, 0xfa10]);
                fixups.push(stream.len());
                stream.push(vec![0, 0]);
            }
            3 if rng.chance(15) => {
                // `CPACR` off or on, mid-stream, through r0 and r1.
                let mut t = Asm::default();
                t.cpacr(rng.chance(60));
                stream.push(t.halves);
            }
            4..=13 => stream.push(random_insn(&mut rng).0),
            _ => stream.push(random_fp_insn(&mut rng)),
        }
    }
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
    for i in fixups {
        let skip = 1 + rng.below(3) as usize;
        let target = starts[(i + 1 + skip).min(starts.len() - 1)];
        let offset = target.wrapping_sub(starts[i] + 4);
        let cond = rng.below(14) as u16;
        stream[i] = vec![0xd000 | (cond << 8) | ((offset / 2) & 0xff) as u16, 0xbf00];
    }
    for insn in &stream {
        for &h in insn {
            a.h(h);
        }
    }
    a.spin();

    let data = fp_data(&mut rng);
    let slices = (0..16).map(|_| 1 + rng.below(300)).collect();
    Case {
        name: format!("random floating-point seed {seed}"),
        code: a.bytes(),
        data,
        part,
        idle_skip: rng.chance(50),
        slices,
        total: 30_000,
        fence: None,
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
            fence: None,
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
    fn plain_memory_under_a_changing_mpu_and_privilege_agrees() {
        // Generated code serves plain RAM with the MPU on, from a table
        // filled only with pages the MPU allows whole and tagged by
        // privilege. A loop that loads and stores through a page whose
        // region it rewrites every round — privileged-only, unprivileged
        // read-only, read-only for all, the region off, and sub-regions that
        // split the page — with no barrier, so the access right after the
        // change is in the same block; and an `SVC` every round whose
        // handler flips `CONTROL.nPRIV`, so the loop runs privileged and
        // not by turns (an unprivileged store to the MPU is a BusFault the
        // scaffold steps over, so the region is rewritten every other round
        // and the table pairs up with each privilege). SysTick interrupts
        // the loop at every point of it for some reloads.
        const SVC_HANDLER: u32 = 0x700;
        const TABLE: u32 = DATA_BASE + 0x100;
        let table = [
            0x0100_0017u32,
            0x0200_0017,
            0x0600_0017,
            0x0000_0016,
            0x0000_0219,
        ];
        let mut inlined = 0;
        for reload in [0u32, 7, 23, 61, 400] {
            let mut a = scaffold();
            if reload != 0 {
                a.mov32(0, 0xe000_e010)
                    .mov32(1, reload)
                    .str_imm(1, 0, 4)
                    .mov32(1, 0)
                    .str_imm(1, 0, 8)
                    .mov32(1, 7)
                    .str_imm(1, 0, 0);
            }
            a.mov32(3, TABLE);
            for (k, &rasr) in table.iter().enumerate() {
                a.mov32(1, rasr).str_imm(1, 3, 4 * k as u32);
            }
            a.mov32(0, 0xe000_ed94);
            for (n, base, rasr) in [
                (0, 0x0000_0000, 0x0300_001f),
                (1, DATA_BASE, 0x0300_001f),
                (2, DATA_BASE + 0x4000, 0x0300_0017),
            ] {
                a.mov32(1, n)
                    .str_imm(1, 0, 4)
                    .mov32(1, base)
                    .str_imm(1, 0, 8)
                    .mov32(1, rasr)
                    .str_imm(1, 0, 12);
            }
            a.mov32(1, 5).str_imm(1, 0, 0);
            a.mov32(4, 0)
                .mov32(PTR_A, DATA_BASE + 0x4000)
                .mov32(PTR_B, DATA_BASE + 0x8000);
            let head = a.here(CODE_BASE);
            a.h(0x6832) // ldr r2, [r6]
                .h(0x3201) // adds r2, #1
                .h(0x6032) // str r2, [r6]
                .w(0xf8d6, 0x2400) // ldr.w r2, [r6, #0x400]
                .h(0x603a) // str r2, [r7]
                .h(0x3404) // adds r4, #4
                .h(0x2c14) // cmp r4, #20
                .h(0xbf28) // it hs
                .h(0x2400) // movhs r4, #0
                .h(0x5919) // ldr r1, [r3, r4]
                .h(0x60c1) // str r1, [r0, #12]: MPU_RASR
                .h(0x6832) // ldr r2, [r6]
                .h(0x6072) // str r2, [r6, #4]
                .h(0xdf00); // svc #0
            let from = a.here(CODE_BASE) + 4;
            a.h(0xe000 | ((head.wrapping_sub(from) >> 1) & 0x7ff) as u16);
            while a.here(CODE_BASE) < SVC_HANDLER {
                a.spin();
            }
            a.w(0xf3ef, 0x8014) // mrs r0, control
                .h(0x2101) // movs r1, #1
                .h(0x4048) // eors r0, r1
                .w(0xf380, 0x8814) // msr control, r0
                .h(0x4770); // bx lr
            // The SVCall vector.
            a.halves[22] = (SVC_HANDLER | 1) as u16;
            a.halves[23] = 0;
            let case = Case {
                name: format!("mpu churn systick {reload}"),
                code: a.bytes(),
                data: (0..DATA_SIZE).map(|i| (i * 7 + 3) as u8).collect(),
                part: Config::CORTEX_M4,
                idle_skip: false,
                slices: vec![1000, 37, 1, 4000],
                total: 30_000,
                fence: None,
            };
            inlined += agreed(&case).inlined;
            if reload == 23 {
                every_budget(&case, 40);
            }
        }
        #[cfg(all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"))]
        assert!(inlined > 0, "generated code served nothing with the MPU on");
        let _ = inlined;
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
            fence: None,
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
            fence: None,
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
        // Only a host backend hands a run over whole: the portable engine's
        // `ir::Interp` replays every boundary, so without one there is
        // nothing to count and the agreement above is the whole test.
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        assert!(batched > 0, "no run was taken whole");
        let _ = batched;
    }

    /// Wherever this build has a host backend — aarch64 macOS as much as the
    /// two Linux hosts — a machine file's `engine = "jit-host"` resolves to
    /// it, and the subject the lockstep compares really runs native blocks
    /// rather than quietly falling back to the portable engine (a code
    /// buffer the host refused to map, say `MAP_JIT` without the
    /// entitlement, would do exactly that and still agree). Everywhere else
    /// the request resolves to the interpreter and nothing runs as host code.
    #[test]
    fn the_host_backend_is_the_engine_in_use() {
        let host = cfg!(any(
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
        let want = if host {
            Engine::JitHost
        } else {
            Engine::Interp
        };
        assert_eq!(Engine::JitHost.effective(), want);
        let v = agreed(&looped("host engine", Setup::default(), &alu_run(), &[]));
        assert_eq!(v.compiled > 0, host, "host code run by jit-host: {v:?}");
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
        // Only a host backend hands a run over whole: the portable engine's
        // `ir::Interp` replays every boundary, so without one there is
        // nothing to count and the agreement above is the whole test.
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        assert!(batched > 0, "no run was taken whole");
        let _ = batched;
    }

    #[test]
    fn a_loop_that_goes_back_to_itself_agrees_round_by_round() {
        // A loop of nothing but arithmetic and its backward `B`, which a host
        // backend may go round without a call (`FastMem::links`): owing each
        // round's run and its chain step, and paying them when the link is
        // not taken. Rounds of every short length; SysTick reloads that put
        // its pend at the end of every instruction of a round, interrupting
        // and not, with DWT_CYCCNT counting; idle tracking off and on; and
        // every budget to 60, so that a budget, a pend or the chain's block
        // count ends a run of rounds at every point of one.
        let mut linked = 0;
        for len in [1usize, 2, 5, 11] {
            let body: Vec<u16> = alu_run().into_iter().take(len).collect();
            for reload in [0u32, 3, 7, 13, 29, 64, 1000] {
                for (idle_skip, tickint) in [(false, true), (true, true), (false, false)] {
                    let case = Case {
                        idle_skip,
                        slices: vec![1000, 37, 1, 4000],
                        total: 12_000,
                        ..looped(
                            &format!("self {len} systick {reload} idle {idle_skip} {tickint}"),
                            Setup {
                                reload,
                                tickint,
                                cyccnt: true,
                                ..Setup::default()
                            },
                            &body,
                            &[],
                        )
                    };
                    linked += agreed(&case).self_linked;
                    if reload == 13 || reload == 0 {
                        every_budget(&case, 60);
                    }
                }
            }
        }
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        assert!(linked > 0, "no block went back to itself without a call");
        let _ = linked;
    }

    #[test]
    fn a_loop_with_a_conditional_back_edge_agrees_round_by_round() {
        // `movs r5, #n; inner: <alu>; subs r5, #1; bne inner`, closed by
        // the backward `B` to the `movs`: the inner block's back edge is a
        // `brcond` whose taken side is the `goto_tb` to its own entry, which
        // a host backend goes round without a call, with the branch's flush
        // moved onto both of its edges. Inner trip counts that leave the
        // loop on its first round and after many; SysTick reloads that pend
        // at every instruction of a round, so interrupts arrive at the back
        // edge and in the fall-through, interrupting and not, with
        // DWT_CYCCNT counting; idle tracking off and on; every budget to 60
        // for some of them.
        let mut linked = 0;
        for len in [1usize, 3, 7] {
            for trips in [1u16, 2, 9, 200] {
                let mut body: Vec<u16> = alloc::vec![0x2500 | trips.min(255)];
                body.extend(alu_run().into_iter().take(len));
                body.push(0x3d01); // subs r5, #1
                // bne inner: `inner` is the second halfword of the body.
                let back = -((body.len() as i32) + 1);
                body.push(0xd100 | (back as u16 & 0xff));
                for reload in [0u32, 5, 13, 64, 1000] {
                    for (idle_skip, tickint) in [(false, true), (true, true), (false, false)] {
                        let case = Case {
                            idle_skip,
                            slices: vec![1000, 37, 1, 4000],
                            total: 12_000,
                            ..looped(
                                &format!(
                                    "cond {len} trips {trips} systick {reload} idle {idle_skip} {tickint}"
                                ),
                                Setup {
                                    reload,
                                    tickint,
                                    cyccnt: true,
                                    ..Setup::default()
                                },
                                &body,
                                &[],
                            )
                        };
                        linked += agreed(&case).self_linked;
                        if reload == 13 && !idle_skip && trips != 200 {
                            every_budget(&case, 60);
                        }
                    }
                }
            }
        }
        #[cfg(all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"))]
        assert!(
            linked > 0,
            "no conditional loop went back to itself without a call"
        );
        let _ = linked;
    }

    #[test]
    fn loads_that_do_not_leave_generated_code_agree_at_every_budget() {
        // Under a host backend a load the TLB serves makes no call: its tick
        // is replayed with its region's, and a miss replays the region up to
        // it first. Loads from SRAM at 0x2000_0000 and literal loads from the
        // code at 0x0 share a TLB slot, so the two take turns missing in the
        // middle of every region; SysTick reloads that pend at every point
        // of the loop, idle tracking off and on, every budget to 60.
        let body = [
            0x682a, // ldr r2, [r5]
            0x3201, // adds r2, #1
            0x686b, // ldr r3, [r5, #4]
            0x6831, // ldr r1, [r6]
            0x1889, // adds r1, r1, r2
            0x4801, // ldr r0, [pc, #4]
            0x4048, // eors r0, r1
            0x682b, // ldr r3, [r5]
            0x18c9, // adds r1, r1, r3
            0x60b1, // str r1, [r6, #8]
        ];
        let mut inlined = 0;
        for reload in [0u32, 7, 19, 64] {
            for idle_skip in [false, true] {
                let case = Case {
                    idle_skip,
                    slices: vec![1000, 37, 1, 4000],
                    total: 12_000,
                    ..looped(
                        &format!("deferred loads systick {reload} idle {idle_skip}"),
                        Setup {
                            reload,
                            tickint: true,
                            cyccnt: true,
                            r5: DATA_BASE + 0x100,
                            ..Setup::default()
                        },
                        &body,
                        &[],
                    )
                };
                inlined += agreed(&case).inlined;
                if !idle_skip {
                    every_budget(&case, 60);
                }
            }
        }
        let _ = inlined;
    }

    #[test]
    fn owed_epilogues_are_run_before_anything_reads_them() {
        // A host backend's runs of arithmetic close their steps without
        // running the steps' epilogues, and run them once, later — before
        // anything can read what they count. So between those runs: a read
        // of `SYST_CVR`, `DWT_CYCCNT` or `DWT_PCSR` (the open step's
        // address) through the private peripheral bus; loads the
        // interpreter's path makes that are not on it, a bit-band alias and
        // an unaligned word, which take the open step but not the owed
        // epilogue; and RAM stores generated code makes itself. Under
        // SysTick reloads that put the wrap, and its pend, at every point
        // of the loop, with the idle tracker off and on, at every budget.
        let body = halves(|a| {
            for h in alu_run().into_iter().take(8) {
                a.h(h);
            }
            a.h(0x682b) // ldr r3, [r5]
                .h(0x6033); // str r3, [r6]
            for h in alu_run().into_iter().take(6) {
                a.h(h);
            }
            // The alias of bit 0 of the word at PTR_A (DDI 0403E.b B3.1).
            a.mov32(3, 0x2200_0000 + 0x4000 * 32);
            a.h(0x681b) // ldr r3, [r3]
                .h(0x607b); // str r3, [r7, #4]
            for h in alu_run().into_iter().take(5) {
                a.h(h);
            }
            a.h(0xf8d6)
                .h(0x3001) // ldr.w r3, [r6, #1]
                .h(0x60bb); // str r3, [r7, #8]
        });
        let mut batched = 0;
        for r5 in [0xe000_e018, 0xe000_1004, 0xe000_101c] {
            for reload in [0, 23, 53, 97] {
                for idle_skip in [false, true] {
                    let case = Case {
                        idle_skip,
                        slices: vec![1000, 41, 7],
                        ..looped(
                            "owed",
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
                    every_budget(&case, 24);
                }
            }
        }
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        assert!(batched > 0, "no run was taken whole");
        let _ = batched;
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
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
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

    // -----------------------------------------------------------------
    // Behind a firewall
    // -----------------------------------------------------------------

    /// The flash segments' starts, as offsets from [`CODE_BASE`], and the
    /// volatile one's from [`DATA_BASE`]. The code segment is one whole
    /// translation page, so blocks are admitted in it while it is open.
    #[cfg(feature = "dev-stm32-firewall")]
    const FW_CSSA: u32 = 0x2000;
    #[cfg(feature = "dev-stm32-firewall")]
    const FW_NVDSSA: u32 = 0x3000;
    #[cfg(feature = "dev-stm32-firewall")]
    const FW_VDSSA: u32 = 0x2000;

    /// `FW_CR`'s bits (RM0351 §4.4.7).
    #[cfg(feature = "dev-stm32-firewall")]
    const FPA: u32 = 1;
    #[cfg(feature = "dev-stm32-firewall")]
    const VDS: u32 = 2;
    #[cfg(feature = "dev-stm32-firewall")]
    const VDE: u32 = 4;

    /// The segments every firewall case arms: a 4 KiB code segment, a
    /// 256-byte non-volatile one in the next page and a 256-byte volatile
    /// one in SRAM.
    #[cfg(feature = "dev-stm32-firewall")]
    fn fence(enabled: bool) -> Fence {
        Fence {
            segments: [FW_CSSA, 0x1000, FW_NVDSSA, 0x100, FW_VDSSA, 0x100],
            enabled,
        }
    }

    /// What a firewall case's program does.
    #[cfg(feature = "dev-stm32-firewall")]
    #[derive(Clone, Copy, Default)]
    struct Walk {
        /// Call the protected routine through its gate every pass.
        gate: bool,
        /// What the routine writes to `FW_CR` on its way out: `FPA`, or not.
        cr: u32,
        /// `FW_CR` written before the loop, for `VDS` and `VDE`.
        setup_cr: u32,
        /// Load the non-volatile segment from outside every pass.
        nvds_outside: bool,
        /// Load and store the volatile segment from outside every pass.
        vds_outside: bool,
        /// SysTick's reload, zero for none.
        reload: u32,
    }

    /// A program behind the firewall: a loop over plain RAM outside every
    /// segment, with whatever `walk` adds, and a protected routine at the
    /// code segment's call gate that reads both data segments, writes the
    /// volatile one, writes `FW_CR` and returns.
    #[cfg(feature = "dev-stm32-firewall")]
    fn fenced(name: &str, enabled: bool, walk: Walk) -> Case {
        let gate = CODE_BASE + FW_CSSA;
        let mut a = scaffold();
        if walk.reload != 0 {
            a.mov32(0, 0xe000_e010)
                .mov32(1, walk.reload)
                .str_imm(1, 0, 4)
                .mov32(1, 0)
                .str_imm(1, 0, 8)
                .mov32(1, 7)
                .str_imm(1, 0, 0);
        }
        a.mov32(2, fence::REGS + 0x20)
            .mov32(3, walk.setup_cr)
            .str_imm(3, 2, 0)
            .mov32(3, walk.cr | walk.setup_cr)
            .mov32(4, DATA_BASE + FW_VDSSA)
            .mov32(5, CODE_BASE + FW_NVDSSA)
            .mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        let head = a.here(CODE_BASE);
        a.h(0x6830) // ldr r0, [r6]
            .h(0x3001) // adds r0, #1
            .h(0x6030) // str r0, [r6]
            .h(0x7931) // ldrb r1, [r6, #4]
            .h(0x8179) // strh r1, [r7, #10]
            .h(0xc703) // stmia r7!, {r0, r1}
            .h(0x3f08); // subs r7, #8
        if walk.nvds_outside {
            a.h(0x6829); // ldr r1, [r5]
        }
        if walk.vds_outside {
            a.h(0x6861) // ldr r1, [r4, #4]
                .h(0x6021); // str r1, [r4]
        }
        if walk.gate {
            let from = a.here(CODE_BASE);
            let [x, y] = bl(from, gate + 4);
            a.h(x).h(y);
        }
        let from = a.here(CODE_BASE) + 4;
        a.h(0xe000 | ((head.wrapping_sub(from) >> 1) & 0x7ff) as u16);
        while a.here(CODE_BASE) < gate {
            a.spin();
        }
        // The dummy word, then the gate's two words, then the routine.
        a.spin()
            .spin()
            .h(0xbf00) // nop
            .h(0xbf00)
            .h(0xbf00)
            .h(0xbf00)
            .h(0x6830) // ldr r0, [r6]
            .h(0x3001) // adds r0, #1
            .h(0x6030) // str r0, [r6]
            .h(0x6829) // ldr r1, [r5]
            .h(0x1809) // adds r1, r1, r0
            .h(0x6021) // str r1, [r4]
            .h(0x6861) // ldr r1, [r4, #4]
            .h(0x6013) // str r3, [r2]
            .h(0x4770); // bx lr
        Case {
            name: name.into(),
            code: a.bytes(),
            data: (0..DATA_SIZE).map(|i| (i * 5 + 1) as u8).collect(),
            part: Config::CORTEX_M4,
            idle_skip: false,
            slices: vec![1000, 37, 3, 250],
            total: 6_000,
            fence: Some(fence(enabled)),
        }
    }

    /// `case` agreed at its own budgets and at every budget to `n`.
    #[cfg(feature = "dev-stm32-firewall")]
    fn fenced_agree(case: &Case, n: u64) -> Verdict {
        let v = agreed(case);
        every_budget(case, n);
        v
    }

    /// Whether this build has a host backend whose generated code serves
    /// plain memory itself.
    #[cfg(feature = "dev-stm32-firewall")]
    const INLINES: bool = cfg!(all(
        feature = "jit-x86",
        target_os = "linux",
        target_arch = "x86_64"
    ));

    #[cfg(feature = "dev-stm32-firewall")]
    #[test]
    fn plain_memory_behind_a_disabled_or_closed_firewall_is_served_inline() {
        // Disabled, the filter publishes everything clear; closed, every
        // page outside the segments. Either way generated code serves the
        // loop's RAM from the memory behind the filter, and nothing is
        // judged that the filter would have judged differently.
        for enabled in [false, true] {
            for reload in [0, 97] {
                let walk = Walk {
                    reload,
                    ..Walk::default()
                };
                let v = fenced_agree(&fenced("fenced plain memory", enabled, walk), 30);
                assert_eq!(v.resets, 0);
                assert!(!INLINES || v.inlined > 0, "nothing inlined: {v:?}");
            }
        }
    }

    #[cfg(feature = "dev-stm32-firewall")]
    #[test]
    fn the_call_gate_opens_the_firewall_and_fpa_closes_it_again() {
        // Every pass enters the protected routine through its gate — two
        // fetches the filter sees, whatever the engine — reads both data
        // segments and writes the volatile one while open, sets `FPA` and
        // returns, which closes it. In all four `VDS`/`VDE` settings.
        for setup_cr in [0, VDS, VDE, VDS | VDE] {
            let walk = Walk {
                gate: true,
                cr: FPA,
                setup_cr,
                ..Walk::default()
            };
            let case = fenced("fenced gate", true, walk);
            let v = fenced_agree(&case, 40);
            assert_eq!(v.resets, 0, "a legal walk reset the part");
            assert!(!INLINES || v.inlined > 0, "nothing inlined: {v:?}");
            // And the routine ran: it bumps the counter the loop bumps too,
            // so the word went up by two a pass rather than one.
            let r = rig(&case, Engine::JitHost);
            r.cpu.run(case.total);
            let mut word = [0u8; 4];
            r.data.read_at(0x4000, &mut word).expect("reads");
            let first = (0..4u64)
                .map(|i| (0x4000 + i) * 5 + 1)
                .fold(0u32, |w, b| (w >> 8) | (u32::from(b as u8) << 24));
            assert!(
                u32::from_le_bytes(word).wrapping_sub(first) > 40,
                "the routine did not go round"
            );
        }
    }

    #[cfg(feature = "dev-stm32-firewall")]
    #[test]
    fn a_protected_segment_read_from_outside_resets_after_the_gate_was_open() {
        // While open, every load and store is clear, so the non-volatile
        // segment's page is served from the memory behind the filter; once
        // `FPA` closes the firewall the same load from outside is a
        // violation, which only the filter can see. A translated core whose
        // table outlived the close would read it.
        for (nvds_outside, vds_outside, setup_cr) in [
            (true, false, 0),
            (false, true, 0),
            (false, true, VDS),
            (false, true, VDE),
        ] {
            let walk = Walk {
                gate: true,
                cr: FPA,
                setup_cr,
                nvds_outside,
                vds_outside,
                ..Walk::default()
            };
            let v = fenced_agree(&fenced("fenced violation", true, walk), 40);
            if setup_cr & VDS == 0 {
                assert!(v.resets > 0, "no violation: {v:?}");
            } else {
                assert_eq!(v.resets, 0, "a shared segment reset the part");
            }
        }
        // And from outside with the gate never walked.
        let walk = Walk {
            nvds_outside: true,
            ..Walk::default()
        };
        let v = fenced_agree(&fenced("fenced closed violation", true, walk), 30);
        assert!(v.resets > 0, "no violation: {v:?}");
    }

    #[cfg(feature = "dev-stm32-firewall")]
    #[test]
    fn leaving_without_fpa_or_on_an_interrupt_resets_where_the_filter_says() {
        // No `FPA` on the way out: the return's fetch is the violation.
        let walk = Walk {
            gate: true,
            cr: 0,
            ..Walk::default()
        };
        let v = fenced_agree(&fenced("fenced exit without fpa", true, walk), 40);
        assert!(v.resets > 0, "no violation: {v:?}");
        // SysTick taking the core out of the open routine, with and without
        // `FPA` set ahead of it, at reloads that land in the routine and in
        // the gate itself.
        for cr in [0, FPA] {
            for reload in [23, 41, 60] {
                let walk = Walk {
                    gate: true,
                    cr,
                    reload,
                    ..Walk::default()
                };
                agreed(&fenced("fenced interrupt", true, walk));
            }
        }
    }

    #[cfg(feature = "dev-stm32-firewall")]
    #[test]
    fn random_programs_agree_behind_a_closed_firewall() {
        // The random corpus, behind an enabled firewall whose volatile
        // segment sits in the middle of what the programs' first data
        // pointer reaches, so their accesses are clear, refused and
        // straddling at random.
        let mut resets = 0;
        for seed in 0..40 {
            let case = Case {
                fence: Some(Fence {
                    segments: [0xc000, 0x100, 0xd000, 0x100, 0x4040, 0x40],
                    enabled: true,
                }),
                ..random_program(seed, Config::CORTEX_M4)
            };
            resets += agreed(&case).resets;
        }
        assert!(resets > 0, "no program touched the segment");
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

    // -- floating point and the DSP extension ------------------------------

    /// Every floating-point form the lift covers, encoded by `llvm-mc
    /// -triple=thumbv7em -mattr=+vfp4d16sp`, over `S0`–`S31` loaded from an
    /// edge table: every arithmetic and conversion form, both compares and
    /// both of their zero forms, the half-precision pairs, the transfers and
    /// the core-register moves.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    const FP_FORMS: &[u32] = &[
        0xee73_1a8f, // vadd.f32 s3, s7, s30
        0xee73_1acf, // vsub.f32 s3, s7, s30
        0xee63_1a8f, // vmul.f32 s3, s7, s30
        0xee63_1acf, // vnmul.f32 s3, s7, s30
        0xeec3_1a8f, // vdiv.f32 s3, s7, s30
        0xee43_1a8f, // vmla.f32 s3, s7, s30
        0xee43_1acf, // vmls.f32 s3, s7, s30
        0xee53_1acf, // vnmla.f32 s3, s7, s30
        0xee53_1a8f, // vnmls.f32 s3, s7, s30
        0xeee3_1a8f, // vfma.f32 s3, s7, s30
        0xeee3_1acf, // vfms.f32 s3, s7, s30
        0xeed3_1acf, // vfnma.f32 s3, s7, s30
        0xeed3_1a8f, // vfnms.f32 s3, s7, s30
        0xeeb1_2ae4, // vsqrt.f32 s4, s9
        0xeeb0_2ae4, // vabs.f32 s4, s9
        0xeeb1_2a64, // vneg.f32 s4, s9
        0xeeb0_2a64, // vmov.f32 s4, s9
        0xeef4_2a64, // vcmp.f32 s5, s9
        0xeef1_fa10, // vmrs APSR_nzcv, fpscr
        0xeef4_2ae4, // vcmpe.f32 s5, s9
        0xeef5_2a40, // vcmp.f32 s5, #0
        0xeef5_2ac0, // vcmpe.f32 s5, #0
        0xeebd_3ae5, // vcvt.s32.f32 s6, s11
        0xeebd_3a65, // vcvtr.s32.f32 s6, s11
        0xeebc_4ae1, // vcvt.u32.f32 s8, s3
        0xeebc_4a61, // vcvtr.u32.f32 s8, s3
        0xeeb8_5ae6, // vcvt.f32.s32 s10, s13
        0xeeb8_5a66, // vcvt.f32.u32 s10, s13
        0xeebe_6a66, // vcvt.s16.f32 s12, s12, #3
        0xeebf_6ac6, // vcvt.u32.f32 s12, s12, #20
        0xeeba_6ae0, // vcvt.f32.s32 s12, s12, #31
        0xeebb_6a40, // vcvt.f32.u16 s12, s12, #16
        0xeef3_6a47, // vcvtb.f16.f32 s13, s14
        0xeef3_6ac7, // vcvtt.f16.f32 s13, s14
        0xeef2_7a48, // vcvtb.f32.f16 s15, s16
        0xeef2_7ac8, // vcvtt.f32.f16 s15, s16
        0xeebf_2a08, // vmov.f32 s4, #-1.5
        0xec51_0a19, // vmov r0, r1, s18, s19
        0xec43_2a19, // vmov s18, s19, r2, r3
        0xee1a_2a10, // vmov r2, s20
        0xedd6_8a02, // vldr s17, [r6, #8]
        0xed47_8a03, // vstr s17, [r7, #-12]
        0xed96_9b04, // vldr d9, [r6, #16]
        0xed87_9b06, // vstr d9, [r7, #24]
        0xed2d_8a08, // vpush {s16-s23}
        0xecbd_8a08, // vpop {s16-s23}
    ];

    /// The edge table, repeated over the data region from `PTR_A` on.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn edge_data() -> Vec<u8> {
        let table: Vec<u32> = FP_EDGES.iter().chain(&HALF_EDGES).copied().collect();
        let mut data = vec![0u8; DATA_SIZE as usize];
        for (k, word) in data.chunks_mut(4).enumerate() {
            word.copy_from_slice(&table[k % table.len()].to_le_bytes());
        }
        data
    }

    /// A program on a Cortex-M4F (or `part`) that enables the FPU, sets
    /// `FPSCR` to `fpscr`, and runs `body` after the pointers are set.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn fp_case(name: &str, part: Config, fpscr: u32, body: &[u16], slices: &[u64]) -> Case {
        let mut a = fp_scaffold(false);
        a.cpacr(true).mov32(0, fpscr).vmsr(0);
        a.mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        for &h in body {
            a.h(h);
        }
        a.spin();
        Case {
            name: name.into(),
            code: a.bytes(),
            data: edge_data(),
            part,
            idle_skip: false,
            slices: slices.to_vec(),
            total: 14_000,
            fence: None,
        }
    }

    /// Forty passes of [`FP_FORMS`], each over the next three words of the
    /// edge table, storing every register and `FPSCR` after each.
    #[cfg(feature = "cpu-arm-v7m-fp")]
    fn fp_forms_loop() -> Vec<u16> {
        let mut a = Asm::default();
        a.mov32(5, 40);
        let head = a.halves.len();
        a.wide(0xec96_0a20) // vldmia r6, {s0-s31}
            .h(0x360c); // adds r6, #12
        for &f in FP_FORMS {
            a.wide(f);
        }
        a.wide(0xeef1_fa10) // vmrs APSR_nzcv, fpscr
            .wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
            .wide(0xeef1_0a10) // vmrs r0, fpscr
            .h(0x6038) // str r0, [r7]
            .h(0x3704) // adds r7, #4
            .h(0x3d01); // subs r5, #1
        let back = (a.halves.len() + 2 - head) as i32;
        a.h(0xd100 | ((-back) as u16 & 0xff)); // bne head
        a.halves
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn every_floating_point_form_agrees_in_every_fpscr_mode() {
        // All four rounding modes, flush-to-zero off and on, default NaN off
        // and on, each with a few sticky bits already set.
        let body = fp_forms_loop();
        let mut lifted = 0;
        for mode in 0..16u32 {
            let fpscr = ((mode & 3) << 22)
                | (((mode >> 2) & 1) << 24)
                | (((mode >> 3) & 1) << 25)
                | if mode % 5 == 0 { 0x11 } else { 0 };
            let case = fp_case(
                &format!("fp forms, fpscr {fpscr:#010x}"),
                Config::CORTEX_M4F,
                fpscr,
                &body,
                &[1000, 7, 333],
            );
            lifted += agreed(&case).lifted;
        }
        assert!(lifted > 10_000, "only {lifted} instructions were lifted");
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn floating_point_blocks_stop_at_every_budget() {
        let case = fp_case(
            "fp forms, every budget",
            Config::CORTEX_M4F,
            1 << 22,
            &fp_forms_loop(),
            &[1],
        );
        every_budget(&case, 60);
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn the_fpv5_forms_agree_on_an_fpv5_part_and_fault_on_an_fpv4_one() {
        // `VSEL`, `VMAXNM`/`VMINNM`, `VRINT*` and `VCVTA/N/P/M`, drawn from
        // the random streams' encoder, over edge values; on a Cortex-M4F
        // every one is UNDEFINED and stepped over.
        let mut rng = Rng::new(5);
        let mut a = Asm::default();
        a.mov32(5, 30);
        let head = a.halves.len();
        a.wide(0xec96_0a20).h(0x360c); // vldmia r6, {s0-s31}; adds r6, #12
        let mut n = 0;
        while n < 40 {
            let first = 0xfe00 | (rng.next() as u16 & 0xff);
            let second = (rng.next() as u16 & 0xf0ff) | 0x0a00;
            if let Insn::Fp(f) = decode(first, second)
                && f.needs_v5()
            {
                a.w(first, second);
                n += 1;
            }
        }
        a.wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
            .h(0x3d01); // subs r5, #1
        let back = (a.halves.len() + 2 - head) as i32;
        a.h(0xd100 | ((-back) as u16 & 0xff));
        for part in [Config::CORTEX_M7F, Config::CORTEX_M4F] {
            for mode in 0..4u32 {
                agreed(&fp_case("fpv5", part, mode << 22, &a.halves, &[500, 3]));
            }
        }
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn nocp_and_lazy_state_preservation_are_the_interpreter_s() {
        // The FPU switched off and on through `CPACR` between floating-point
        // instructions, so some are `NOCP` (escalated, stepped over) and
        // some run; and SysTick every few dozen cycles into a handler whose
        // first instruction is floating point, so lazy state preservation is
        // made at every point of the loop — with `LSPEN` on (lazy) and off
        // (the frame written at entry), and `ASPEN` off on one pass, where
        // `CONTROL.FPCA` is never set and no frame carries the registers.
        let mut a = Asm::default();
        a.mov32(5, 25);
        let head = a.halves.len();
        a.wide(0xec96_0a20) // vldmia r6, {s0-s31}
            .h(0x360c) // adds r6, #12
            .wide(0xee73_1a8f) // vadd.f32 s3, s7, s30
            .wide(0xeec3_1a8f); // vdiv.f32 s3, s7, s30
        a.cpacr(false);
        a.wide(0xee63_1a8f) // vmul.f32 s3, s7, s30: NOCP
            .wide(0xee1a_2a10); // vmov r2, s20: NOCP
        a.cpacr(true);
        a.wide(0xeee3_1a8f) // vfma.f32 s3, s7, s30
            .wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
            .h(0x3d01); // subs r5, #1
        let back = (a.halves.len() + 2 - head) as i32;
        a.h(0xd100 | ((-back) as u16 & 0xff));
        let body = a.halves;
        for (reload, fpccr) in [
            (37, 0xc000_0000u32),
            (53, 0x8000_0000),
            (41, 0x4000_0000),
            (29, 0),
        ] {
            let mut a = fp_scaffold(true);
            a.cpacr(true)
                .mov32(0, 0xe000_ef34)
                .mov32(1, fpccr)
                .str_imm(1, 0, 0)
                .mov32(0, 0xe000_e010)
                .mov32(1, reload)
                .str_imm(1, 0, 4)
                .mov32(1, 0)
                .str_imm(1, 0, 8)
                .mov32(1, 7)
                .str_imm(1, 0, 0)
                .mov32(PTR_A, DATA_BASE + 0x4000)
                .mov32(PTR_B, DATA_BASE + 0x8000);
            for &h in &body {
                a.h(h);
            }
            a.spin();
            let case = Case {
                name: format!("nocp and lazy stacking, reload {reload}, fpccr {fpccr:#x}"),
                code: a.bytes(),
                data: edge_data(),
                part: Config::CORTEX_M4F,
                idle_skip: false,
                slices: vec![1000, 13, 1],
                total: 12_000,
                fence: None,
            };
            agreed(&case);
        }
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn a_vldm_that_faults_part_way_binds_what_it_loaded() {
        // Four words from eight bytes below the end of RAM: the third faults,
        // and `exec` has already bound `S0` and `S1` (and leaves the base).
        // Twice round a loop, so that under a host backend the first two
        // loads are served by generated code the second time.
        let mut a = Asm::default();
        a.mov32(5, 2);
        let head = a.halves.len();
        a.mov32(4, DATA_BASE + DATA_SIZE as u32 - 8)
            .wide(0xecb4_0a04) // vldmia r4!, {s0-s3}
            .wide(0xee30_0a20) // vadd.f32 s0, s0, s1
            .h(0x3d01); // subs r5, #1
        let back = (a.halves.len() + 2 - head) as i32;
        a.h(0xd100 | ((-back) as u16 & 0xff));
        for slices in [&[1u64][..], &[3], &[50], &[1000]] {
            agreed(&fp_case(
                "vldm fault",
                Config::CORTEX_M4F,
                0,
                &a.halves,
                slices,
            ));
        }
    }

    /// Integer edge values for the DSP extension's operands.
    const DSP_EDGES: [u32; 16] = [
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0,
        1,
        0x7fff_7fff,
        0x8000_8000,
        0x00ff_00ff,
        0xff00_ff00,
        0x8080_7f7f,
        0x7f80_017f,
        0x4000_0000,
        0xc000_0000,
        0x0000_8000,
        0x0001_0000,
        0x1234_5678,
    ];

    #[test]
    fn the_dsp_extension_agrees_on_q_and_ge_at_their_edges() {
        // Every DSP family over edge operands, with `Q` and `GE` set to
        // something different before each pass (`MSR APSR_nzcvqg`), then
        // read back with `MRS` — which the interpreter executes, after the
        // block wrote its slots back. Some inside `IT` blocks, selected or
        // skipped. Encodings from `llvm-mc -triple=thumbv7em -mattr=+dsp`.
        let ops: &[u32] = &[
            0xfa82_f081, // qadd r0, r1, r2
            0xfa82_f0a1, // qsub r0, r1, r2
            0xfa82_f091, // qdadd r0, r1, r2
            0xfa82_f0b1, // qdsub r0, r1, r2
            0xf304_0307, // ssat r3, #8, r4
            0xf304_130f, // ssat r3, #16, r4, lsl #4
            0xf324_03c0, // ssat r3, #1, r4, asr #3
            0xf384_0308, // usat r3, #8, r4
            0xf3a4_035f, // usat r3, #31, r4, asr #1
            0xf324_0307, // ssat16 r3, #8, r4
            0xf3a4_0304, // usat16 r3, #4, r4
            0xfa91_f002, // sadd16 r0, r1, r2
            0xfaa1_f382, // sel r3, r1, r2
            0xfac1_f002, // ssub8 r0, r1, r2
            0xfaa1_f382, // sel r3, r1, r2
            0xfa81_f042, // uadd8 r0, r1, r2
            0xfad1_f042, // usub16 r0, r1, r2
            0xfaa1_f002, // sasx r0, r1, r2
            0xfae1_f042, // usax r0, r1, r2
            0xfa81_f012, // qadd8 r0, r1, r2
            0xfad1_f052, // uqsub16 r0, r1, r2
            0xfa81_f022, // shadd8 r0, r1, r2
            0xfad1_f062, // uhsub16 r0, r1, r2
            0xfaa1_f382, // sel r3, r1, r2
            0xfb11_4302, // smlabb r3, r1, r2, r4
            0xfb11_4332, // smlatt r3, r1, r2, r4
            0xfb11_f312, // smulbt r3, r1, r2
            0xfb31_4302, // smlawb r3, r1, r2, r4
            0xfb31_f312, // smulwt r3, r1, r2
            0xfb21_4302, // smlad r3, r1, r2, r4
            0xfb21_4312, // smladx r3, r1, r2, r4
            0xfb41_4302, // smlsd r3, r1, r2, r4
            0xfb21_f302, // smuad r3, r1, r2
            0xfb41_f312, // smusdx r3, r1, r2
            0xfb51_4312, // smmlar r3, r1, r2, r4
            0xfb61_4302, // smmls r3, r1, r2, r4
            0xfb51_f302, // smmul r3, r1, r2
            0xfb71_4302, // usada8 r3, r1, r2, r4
            0xfb71_f302, // usad8 r3, r1, r2
            0xeac1_0322, // pkhtb r3, r1, r2, asr #32
            0xeac1_1342, // pkhbt r3, r1, r2, lsl #5
            0xfa21_f392, // sxtab16 r3, r1, r2, ror #8
            0xfa3f_f3a2, // uxtb16 r3, r2, ror #16
            0xfa41_f3b2, // sxtab r3, r1, r2, ror #24
            0xfa11_f382, // uxtah r3, r1, r2
            0xfbc1_3482, // smlalbb r3, r4, r1, r2
            0xfbc1_34c2, // smlald r3, r4, r1, r2
            0xfbd1_34d2, // smlsldx r3, r4, r1, r2
        ];
        let mut a = Asm::default();
        a.mov32(5, 40);
        let head = a.halves.len();
        a.h(0xce16) // ldmia r6!, {r1, r2, r4}
            .w(0xf381, 0x8c00); // msr apsr_nzcvqg, r1
        for (k, &op) in ops.iter().enumerate() {
            match k % 7 {
                // Conditional: `IT` on a flag the `MSR` drew, so the
                // instruction is selected on some passes and skipped on
                // others — and the multiplies, which charge a cycle of their
                // own, branched around.
                3 => {
                    a.h(0xbf48); // it mi
                }
                5 => {
                    a.h(0xbf0c); // ite eq
                    a.wide(op);
                    a.wide(ops[(k + 11) % ops.len()]);
                    continue;
                }
                _ => {}
            }
            a.wide(op);
        }
        a.w(0xf3ef, 0x8000) // mrs r0, apsr
            .h(0x6038) // str r0, [r7]
            .h(0x607b) // str r3, [r7, #4]
            .h(0x3708) // adds r7, #8
            .h(0x3d01); // subs r5, #1
        // `bne head`, too far for the sixteen-bit form: `beq` over a `b.w`.
        a.h(0xd001); // beq over
        let from = a.here(0) + 4;
        let off = (head as u32 * 2).wrapping_sub(from);
        let s = (off >> 24) & 1;
        let j1 = (!(((off >> 23) & 1) ^ s)) & 1;
        let j2 = (!(((off >> 22) & 1) ^ s)) & 1;
        a.w(
            (0xf000 | (s << 10) | ((off >> 12) & 0x3ff)) as u16,
            (0x9000 | (j1 << 13) | (j2 << 11) | ((off >> 1) & 0x7ff)) as u16,
        );
        let mut data = vec![0u8; DATA_SIZE as usize];
        let mut rng = Rng::new(17);
        for word in data.chunks_mut(4) {
            let v = if rng.chance(80) {
                DSP_EDGES[rng.below(DSP_EDGES.len() as u64) as usize]
            } else {
                rng.next() as u32
            };
            word.copy_from_slice(&v.to_le_bytes());
        }
        let mut code = scaffold();
        code.mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        for &h in &a.halves {
            code.h(h);
        }
        code.spin();
        let case = Case {
            name: "dsp edges".into(),
            code: code.bytes(),
            data,
            part: Config::CORTEX_M4,
            idle_skip: false,
            slices: vec![1000],
            total: 12_000,
            fence: None,
        };
        for slices in [&[1000u64][..], &[1], &[17], &[5, 300]] {
            let v = agreed(&Case {
                slices: slices.to_vec(),
                ..case.clone()
            });
            assert!(v.lifted > v.interpreted, "{v:?}");
        }
        // And on a Cortex-M3, where every one of them is UNDEFINED.
        agreed(&Case {
            part: Config::CORTEX_M3,
            ..case
        });
    }

    #[test]
    fn a_skipped_multiply_charges_only_its_own_cycle() {
        // `UMULL` and `SMLABB` charge a cycle beyond their own when they
        // execute and none when an `IT` block skips them; both ways round.
        let body = [
            0x2800, // cmp r0, #0
            0xbf14, // ite ne
            0xfba1, 0x3402, // umullne r3, r4, r1, r2
            0xfb11, 0x4302, // smlabbeq r3, r1, r2, r4
            0x3001, // adds r0, #1
            0x2800, // cmp r0, #0
            0xbf0c, // ite eq
            0xfba1, 0x3402, // umulleq r3, r4, r1, r2
            0xfb11, 0x4302, // smlabbne r3, r1, r2, r4
        ];
        for slices in [&[1u64][..], &[2], &[1000]] {
            agreed(&directed("skipped multiplies", &body, slices));
        }
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn random_floating_point_programs_agree() {
        let mut lifted = 0;
        let mut interpreted = 0;
        let seeds: u64 = std::env::var("RSEMU_V7M_LIFT_SEEDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(120);
        for seed in 0..seeds {
            let part = if seed % 4 == 3 {
                Config::CORTEX_M7F
            } else {
                Config::CORTEX_M4F
            };
            let case = random_fp_program(seed, part);
            let v = agreed(&case);
            lifted += v.lifted;
            interpreted += v.interpreted;
            if std::env::var("RSEMU_V7M_LIFT_TRACE").is_ok() {
                let r = rig(&case, Engine::Interp);
                r.cpu.run(case.total);
                let end = (case.code.len() as u32).wrapping_sub(2);
                std::println!(
                    "seed {seed}: pc {:#06x} (end {end:#06x}) cfsr {:#010x} locked {} {v:?}",
                    r.cpu.pc(),
                    r.cpu.with_sys(|s| s.cfsr),
                    r.cpu.is_locked_up()
                );
            }
        }
        std::println!(
            "random floating-point programs: {lifted} instructions lifted, {interpreted} interpreted"
        );
        assert!(
            lifted > interpreted,
            "the corpus barely exercises the lifter"
        );
    }
}
