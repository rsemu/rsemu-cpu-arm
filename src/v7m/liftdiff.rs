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
mod tests;
