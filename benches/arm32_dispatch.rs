//! A-profile throughput with the interpreter or translated engines.
//!
//! Build with `cpu-arm-aprofile-lift,jit-x86` (or `jit-arm64`) and pass
//! `--engine jit-host` to exercise native code. The default is `interp`.
//! Add `--stats` for TLB and engine counters from the first measured run.
//! Use `--quantum <ticks>` to vary how often a scheduler hands control to
//! the core. The `irq` workload always uses its own interrupt period.
//! Counters go to stderr after timing, leaving the table on stdout intact.
//! The same interpreter calibration and final fingerprint check apply to
//! every backend.
//!
//! `harness = false` because libtest's bench harness is nightly-only and this
//! project is stable, and no `criterion` because the dependency policy is
//! absolute.
//!
//! # What is timed
//!
//! [`Arm::run_budget`], called with a fixed quantum until a fixed number of
//! quanta have passed — the call the scheduler makes, so the per-quantum costs
//! (the lock, the debt, sampling the interrupt lines) are in the number.
//! `Arm::step` is deliberately *not* what is timed: a core that hoists work
//! out of the instruction loop would show nothing through it.
//!
//! # A fixed number of guest instructions
//!
//! The core counts cycles, not instructions, so each workload is first run
//! once *untimed* through [`Arm::step`], with this file's own copy of
//! `run_budget`'s loop (the allowance and the debt it carries), counting the
//! steps until at least `--insns` have run at a quantum boundary. That gives
//! the number of quanta, the number of instructions in them, and a fingerprint
//! of the machine at the end: every register, the cycle counter and all of
//! RAM. Each timed run then replays the same quanta through `run_budget` on a
//! fresh machine and must end on the same fingerprint — so a timed run that
//! diverged from the stepped one is a failure, not a number, and the
//! fingerprints printed are comparable between two builds of the core.
//!
//! # The workloads
//!
//! Written here rather than fetched (CLAUDE.md, "Testing"). Every encoding was
//! assembled with `llvm-mc -triple=armv5te` or `-triple=armv7a` and carries
//! its source beside it. All of them loop forever; the run length is the
//! harness's.
//!
//! * **`arm-alu`** — eleven data-processing instructions and a backward
//!   branch, in ARM state on an ARM926EJ-S: immediate, shifted-register and
//!   register-shifted operands, with and without `S`. No data access at all,
//!   so it is fetch, decode and the ALU.
//! * **`a9-alu`** — the same words on a Cortex-A9, which decodes through the
//!   ARMv6/v7 tables and tests for the VFP space first.
//! * **`thumb-alu`** — the same shape in 16-bit Thumb on the ARM926EJ-S.
//! * **`v6-alu`**, **`v6-thumb`** and **`v6-media`** — ARM, Thumb-1 and
//!   packed arithmetic on the ARM1176JZF-S.
//! * **`t2-alu`** — the same in Thumb-2 on the Cortex-A9: 32-bit encodings
//!   (two fetches each), a bit-field extract, a `MOVW`, and an `IT` block.
//! * **`mem`** — word, byte and halfword loads and stores with immediate and
//!   register offsets, and a six-register `PUSH`/`POP`, MMU off.
//! * **`call`** — conditional execution (half the conditional instructions
//!   fail their test), `BL`/`BX LR`, and a nested call returning through
//!   `POP {…, PC}`.
//! * **`mmu-v5`** — the ARM926EJ-S with its MMU on: code under a section, and
//!   a load/store loop striding across 64 small pages mapped through a coarse
//!   table to shuffled frames, so every data access is a different page and
//!   the data and fetch TLBs both work.
//! * **`mmu-wide`** visits 256 pages at 4 KiB intervals. Compare
//!   `--tlb-entries 256` and `--tlb-entries 1024` with `--stats`.
//! * **`mmu-v7`** — the same loop on the Cortex-A9's VMSAv7 short-descriptor
//!   tables.
//! * **`irq`** — a three-instruction loop interrupted every 250 ticks: the
//!   line is raised before each quantum, the handler saves five registers,
//!   acknowledges by writing a device register that drops the line, and
//!   returns with `LDM … ^`. Exception entry, the mode switch and banking in
//!   both directions, an MMIO write, and a short quantum.
//! * **`a53-armed`** and **`a53-timer`** (with `cpu-arm-aprofile-vfp`, which
//!   the part needs) — an ARM loop on the AArch32 Cortex-A53 with its generic
//!   timer running: the virtual timer enabled and unmasked with a deadline
//!   that never comes, which is what every instruction of a Linux guest runs
//!   under, and the same with the timer expiring every 97 counts of a
//!   52-cycle counter and its handler re-arming it through `CNTV_TVAL`. The
//!   second is also a check: the stepped run and the budgeted one must take
//!   each interrupt on the same cycle to end on the same fingerprint.
//!
//! * **`t2-int`**, **`t2-mem`**, **`t2-lz`** and **`t2-sha`** (with
//!   `cpu-arm-aprofile-neon`) — Thumb-2 as a compiler emits it for a Linux
//!   userland, on the Cortex-A53 preset with Advanced SIMD that such a
//!   userland needs: integer code with a bit-field extract, `IT` blocks,
//!   `CBNZ` and a leaf call; a function body of word, halfword, byte and
//!   doubleword loads and stores around a `PUSH`/`POP` frame; the literal and
//!   match loops of a byte-wise decompressor; and the SHA-256 round, rotates
//!   through shifted operands with one load and one store a round.
//! * **`t2-unaligned`** copies and updates words and halfwords at odd addresses.
//! * **`t2-hints`** -- a running sum over a word array, prefetching
//!   ahead of the cursor, with a narrow alignment NOP before the load.
//! * **`t2-call`**, **`t2-switch`**, **`t2-cond`** and **`t2-mul`** (the same
//!   part) -- what compiled code has between its hot loops: calls with a
//!   frame returning through `POP {.., pc}`, leaves returning with `BX lr`
//!   and a call through a register; dense switches through `TBB` and `TBH`;
//!   conditional loads and stores in `IT` blocks; and a multiplicative hash
//!   reduced modulo a constant with `MUL`, `UDIV`/`MLS`, `UMULL`, `MLA`
//!   and `SDIV`.
//!
//! * **`t2-copy`**, **`t2-neon`**, **`t2-lanes`**, **`t2-order`**, **`t2-vfp`** and **`t2-fcall`** (the same
//!   part) -- what a hard-float userland spends its time in beside integer
//!   code: a word copy and fill through `LDM`/`STM` with writeback; the same
//!   through `VLD1`/`VST1` of four doubleword registers, as an armhf C
//!   library copies; packed arithmetic, comparisons, min/max, masks, shifts and byte
//!   extraction on Q registers; double-precision arithmetic over two arrays with
//!   `VLDR`/`VSTR`, `VMUL`, `VADD`, `VCMP` with `VMRS` and a conditional
//!   `VMOV`; and calls between functions that save `D8`/`D9` with
//!   `VPUSH`/`VPOP` beside `PUSH`/`POP {.., pc}`. The last four end on a
//!   fingerprint that takes in the floating-point registers and `FPSCR`.
//!
//! ```text
//! cargo bench --bench arm32_dispatch --features cpu-arm-aprofile
//! cargo bench --bench arm32_dispatch --features cpu-arm-aprofile -- --insns 50000000 --reps 9
//! cargo bench --bench arm32_dispatch --features cpu-arm-aprofile -- --only mmu-v5
//! cargo bench --bench arm32_dispatch --features cpu-arm-aprofile -- --smoke
//! cargo bench --bench arm32_dispatch --features cpu-arm-aprofile-lift,cpu-arm-aprofile-neon,jit-x86 -- --engine jit-host
//! ```

use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;

use rsemu_core::space::{
    AddressSpace, MemAttrs, MemOps, MemResult, RamStore, Region, UnassignedPolicy,
};
use rsemu_core::value::{Endian, Width};
use rsemu_cpu_arm::aprofile::{Arm, Config, Engine, Regs, cp::TLB_ENTRIES};

/// RAM is mapped at zero, where the vectors are.
const RAM_SIZE: u64 = 2 << 20;
/// Every program is loaded just above the eight vectors.
const START: u64 = 0x20;
/// Where the vector table sends an IRQ: [`START`] plus the handler's offset
/// in the `irq` program.
const IRQ_HANDLER_OFFSET: usize = 0x60;
/// The first-level translation table (16 KiB, so 16 KiB aligned).
const L1: u64 = 0x4000;
/// The one second-level table, for the megabyte the `mmu` loop strides over.
const L2: u64 = 0x8000;
/// The megabyte mapped through [`L2`], virtual and physical.
const PAGED: u64 = 0x10_0000;
/// The interrupt-acknowledge register of the `irq` workload.
const ACK: u64 = 0x1000_0000;

/// The scheduler's quantum for everything but `irq`.
const QUANTUM: u64 = 10_000;
/// `irq`'s quantum, which is also its interrupt period.
const IRQ_QUANTUM: u64 = 250;

fn main() {
    let args = Args::parse(std::env::args().skip(1));
    println!(
        "rsemu arm32 {:?} benchmark — at least {} guest instructions per run, {} runs, quantum {} ticks (irq: {IRQ_QUANTUM})\n",
        args.engine, args.insns, args.reps, args.quantum
    );
    println!(
        "{:<10} {:>10} {:>10} {:>10} {:>12} {:>9}  fingerprint",
        "workload", "median", "min", "max", "insns", "cyc/insn"
    );
    println!(
        "{:<10} {:>10} {:>10} {:>10} {:>12} {:>9}",
        "", "MIPS", "MIPS", "MIPS", "", ""
    );
    let mut matched = false;
    for mut w in workloads() {
        if args.only.as_deref().is_some_and(|only| only != w.name) {
            continue;
        }
        matched = true;
        if !w.interrupts {
            w.quantum = args.quantum;
        }
        w.tlb_entries = args.tlb_entries;
        let plan = calibrate(&w, args.insns);
        let mut mips: Vec<f64> = (0..args.reps)
            .map(|n| timed(&w, &plan, args.engine, n == 0 && args.stats))
            .collect();
        mips.sort_by(f64::total_cmp);
        println!(
            "{:<10} {:>10.2} {:>10.2} {:>10.2} {:>12} {:>9.3}  {:016x}",
            w.name,
            mips[mips.len() / 2],
            mips[0],
            mips[mips.len() - 1],
            plan.insns,
            plan.cycles as f64 / plan.insns as f64,
            plan.fingerprint,
        );
    }
    assert!(matched, "unknown or disabled workload: {:?}", args.only);
}

// ---------------------------------------------------------------------------
// Running one
// ---------------------------------------------------------------------------

/// What the untimed, stepped run established about a workload.
struct Plan {
    /// How many quanta a run is.
    quanta: u64,
    /// How many guest instructions (and exception entries) those quanta hold.
    insns: u64,
    /// The cycles they charged.
    cycles: u64,
    /// The machine's state at the end.
    fingerprint: u64,
}

/// Run `w` through `Arm::step`, counting, until at least `insns` have run.
fn calibrate(w: &Workload, insns: u64) -> Plan {
    let m = Machine::new(w, Engine::Interp);
    let (mut steps, mut debt, mut quanta) = (0u64, 0u64, 0u64);
    while steps < insns {
        if w.interrupts {
            m.cpu.set_irq(true);
        }
        // `Arm::run_budget`, restated: an overshoot is owed to the next
        // budget, and a budget smaller than what is owed executes nothing.
        if debt >= w.quantum {
            debt -= w.quantum;
        } else {
            let allowance = w.quantum - debt;
            let mut used = 0u64;
            while used < allowance {
                let n = m.cpu.step();
                assert_ne!(n, 0, "{}: the core has no address space", w.name);
                steps += 1;
                used += n;
            }
            debt = used - allowance;
        }
        quanta += 1;
    }
    m.check(w);
    Plan {
        quanta,
        insns: steps,
        cycles: m.cpu.cycles(),
        fingerprint: m.fingerprint(w.float),
    }
}

/// Replay `plan` through `Arm::run_budget` on a fresh machine and report
/// millions of guest instructions per second.
fn timed(w: &Workload, plan: &Plan, engine: Engine, stats: bool) -> f64 {
    let m = Machine::new(w, engine);
    let start = Instant::now();
    for _ in 0..plan.quanta {
        if w.interrupts {
            m.cpu.set_irq(true);
        }
        let used = m.cpu.run_budget(w.quantum);
        assert_eq!(used, w.quantum, "{}: the core stopped early", w.name);
    }
    let elapsed = start.elapsed();
    assert_eq!(
        m.fingerprint(w.float),
        plan.fingerprint,
        "{}: run_budget and step disagree about where the machine ends up",
        w.name
    );
    if stats {
        let (hits, walks) = m.cpu.tlb_stats();
        eprintln!("{}: tlb_hits={hits} tlb_misses={walks}", w.name);
        #[cfg(feature = "cpu-arm-aprofile-lift")]
        if let Some(jit) = m.cpu.jit_stats() {
            let (loads, stores) = m.cpu.jit_inlined();
            eprintln!(
                "{}: blocks={} compiled={} translated={} jumped={} retired={} interpreted={} inline_loads={loads} inline_stores={stores}",
                w.name,
                jit.blocks,
                jit.compiled,
                jit.translated,
                m.cpu.jit_jumped(),
                jit.retired,
                jit.interpreted
            );
        }
    }
    plan.insns as f64 / elapsed.as_secs_f64() / 1e6
}

// ---------------------------------------------------------------------------
// The machine
// ---------------------------------------------------------------------------

/// The `irq` workload's interrupt controller, all of it: any write drops the
/// core's IRQ line.
///
/// The line is an atomic outside the core's lock precisely so that a device
/// can do this from inside a write the core itself issued.
#[derive(Debug)]
struct Ack {
    cpu: OnceLock<Weak<Arm>>,
}

impl MemOps for Ack {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        if let Some(cpu) = self.cpu.get().and_then(Weak::upgrade) {
            cpu.set_irq(false);
        }
        Ok(())
    }
}

struct Machine {
    cpu: Arc<Arm>,
    ram: Arc<RamStore>,
}

impl Machine {
    fn new(w: &Workload, engine: Engine) -> Machine {
        let ram = Arc::new(RamStore::new(RAM_SIZE));
        let word = |at: u64, value: u32| {
            ram.write_value(at, Width::U32, u64::from(value), Endian::Little)
                .expect("fits");
        };
        // The vectors: reset to the program, IRQ to the `irq` program's
        // handler, everything else to itself — a workload that faults spins
        // there, and `check` notices.
        //   b 0x20 ; b . (x5) ; b 0x80 ; b .
        for (n, v) in [
            0xea00_0006u32,
            0xeaff_fffe,
            0xeaff_fffe,
            0xeaff_fffe,
            0xeaff_fffe,
            0xeaff_fffe,
            0xea00_0018,
            0xeaff_fffe,
        ]
        .into_iter()
        .enumerate()
        {
            word(n as u64 * 4, v);
        }
        for (n, byte) in w.program.iter().enumerate() {
            ram.write_u8(START + n as u64, *byte).expect("fits");
        }
        // Something other than zero for the loads to read.
        for at in (0x1_0000..0x2_0000u64).chain(PAGED..PAGED + (1 << 20)) {
            ram.write_u8(at, (at.wrapping_mul(31) >> 3) as u8)
                .expect("fits");
        }
        if let Some(tables) = w.tables {
            // Megabyte 0 — the code, the stack and the tables themselves — is
            // an identity section; megabyte 1 goes through the second-level
            // table, page `n` to frame `37 n mod 256` so that a translation
            // which was skipped would read the wrong memory.
            word(L1, tables.section);
            word(L1 + 4, L2 as u32 | 0b01);
            for n in 0..256u64 {
                let frame = PAGED + ((n * 37) & 0xff) * 0x1000;
                word(L2 + n * 4, frame as u32 | tables.small_page);
            }
        }

        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        let ack = Arc::new(Ack {
            cpu: OnceLock::new(),
        });
        {
            let mut topo = space.topology();
            topo.map(Region::ram("ram", Arc::clone(&ram)), 0)
                .expect("ram maps");
            topo.map(
                Region::io("ack", 0x1000, Arc::clone(&ack) as Arc<dyn MemOps>),
                ACK,
            )
            .expect("ack maps");
        }
        let cpu = Arm::new(w.config)
            .with_tlb_entries(w.tlb_entries)
            .expect("invalid TLB size")
            .with_engine(engine);
        let cpu = match w.counter {
            Some((frequency, divisor)) => cpu
                .with_counter(frequency, divisor)
                .expect("the part has a generic timer"),
            None => cpu,
        };
        let cpu = Arc::new(cpu);
        cpu.attach_space(Arc::new(space));
        ack.cpu.set(Arc::downgrade(&cpu)).expect("set once");
        Machine { cpu, ram }
    }

    /// Refuse to time a workload that is not doing what its description says.
    fn check(&self, w: &Workload) {
        let regs = self.cpu.regs();
        // `r[15]` between steps is the next instruction's address.
        assert!(
            u64::from(regs.pc()) >= START,
            "{}: the guest is spinning in a vector at {:#x}",
            w.name,
            regs.pc()
        );
        assert_eq!(
            regs.is_thumb(),
            w.thumb,
            "{}: wrong instruction set",
            w.name
        );
        if w.tables.is_some() {
            let (hits, misses) = self.cpu.tlb_stats();
            assert!(
                hits > misses && misses > 0,
                "{}: the MMU is not on ({hits} hits, {misses} misses)",
                w.name
            );
        }
        if w.interrupts || w.counts_irqs {
            assert!(regs.r[9] > 0, "{}: no interrupt was ever taken", w.name);
        }
    }

    /// FNV-1a over every register, the cycle counter and all of RAM; and
    /// with `float`, over the floating-point registers and `FPSCR` after
    /// them. (Only then, so that the rows that were here before those
    /// registers were looked at keep the fingerprints they had.)
    fn fingerprint(&self, float: bool) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |bytes: &[u8]| {
            for b in bytes {
                h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let Regs {
            r,
            cpsr,
            banked_sp_lr,
            banked_r8_r12,
            spsr,
        } = self.cpu.regs();
        for v in r
            .iter()
            .chain([cpsr].iter())
            .chain(banked_sp_lr.iter().flatten())
            .chain(banked_r8_r12.iter().flatten())
            .chain(spsr.iter())
        {
            eat(&v.to_le_bytes());
        }
        eat(&self.cpu.cycles().to_le_bytes());
        let mut page = [0u8; 4096];
        for at in (0..RAM_SIZE).step_by(page.len()) {
            self.ram.read_at(at, &mut page).expect("in range");
            eat(&page);
        }
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if float && let Some(vfp) = self.cpu.vfp() {
            for d in vfp.d {
                eat(&d.to_le_bytes());
            }
            eat(&vfp.fpscr.to_le_bytes());
        }
        #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
        let _ = float;
        h
    }
}

// ---------------------------------------------------------------------------
// The workloads
// ---------------------------------------------------------------------------

/// The two descriptors a workload's translation tables are built from, which
/// is all that differs between VMSAv5 and VMSAv7 here.
#[derive(Clone, Copy)]
struct Tables {
    /// The first-level section descriptor for megabyte 0.
    section: u32,
    /// The low bits of a second-level small-page descriptor.
    small_page: u32,
}

impl Tables {
    /// VMSAv5 (ARM ARM B4.7): a section with `AP = 0b11` in domain 0, and a
    /// small page whose four subpages are all `AP = 0b11`.
    const V5: Tables = Tables {
        section: (0b11 << 10) | 0b10,
        small_page: 0xff0 | 0b10,
    };
    /// VMSAv7 short descriptors (DDI 0406C B3.5.1): a section with
    /// `AP[2:0] = 0b011` in domain 0, and an executable small page with the
    /// same permission. `SCTLR.AFE` is clear, so `AP[0]` is a permission bit.
    const V7: Tables = Tables {
        section: (0b11 << 10) | 0b10,
        small_page: (0b11 << 4) | 0b10,
    };
}

struct Workload {
    name: &'static str,
    config: Config,
    tlb_entries: usize,
    program: Vec<u8>,
    /// Ends in Thumb state.
    thumb: bool,
    /// Build translation tables; the program switches the MMU on itself.
    tables: Option<Tables>,
    /// Raise IRQ before every quantum.
    interrupts: bool,
    /// The generic timer's `CNTFRQ` and divisor, on a part that has one.
    counter: Option<(u32, u32)>,
    /// The program counts the interrupts it takes in `r9`.
    counts_irqs: bool,
    /// The program uses the floating-point registers, so they are part of
    /// where it ends up.
    float: bool,
    quantum: u64,
}

impl Workload {
    fn new(name: &'static str, config: Config, program: Vec<u8>) -> Workload {
        Workload {
            name,
            config,
            tlb_entries: TLB_ENTRIES,
            program,
            thumb: false,
            tables: None,
            interrupts: false,
            counter: None,
            counts_irqs: false,
            float: false,
            quantum: QUANTUM,
        }
    }
}

/// ARM words, little-endian.
fn arm(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Thumb halfwords, little-endian, after an ARM-state veneer that enters
/// them: a core leaves reset in ARM state.
fn thumb(halves: &[u16]) -> Vec<u8> {
    let mut out = arm(&[
        0xe28f_0001, // add r0, pc, #1
        0xe12f_ff10, // bx  r0
    ]);
    out.extend(halves.iter().flat_map(|h| h.to_le_bytes()));
    out
}

#[allow(clippy::too_many_lines)] // One listing per workload.
fn workloads() -> Vec<Workload> {
    let alu = arm(&[
        0xe3a0_0000, //    mov  r0, #0
        0xe3a0_1001, //    mov  r1, #1
        0xe080_0001, // 1: add  r0, r0, r1
        0xe020_2181, //    eor  r2, r0, r1, lsl #3
        0xe042_3120, //    sub  r3, r2, r0, lsr #2
        0xe383_4cff, //    orr  r4, r3, #0xff00
        0xe094_53e2, //    adds r5, r4, r2, ror #7
        0xe0a5_6000, //    adc  r6, r5, r0
        0xe006_7155, //    and  r7, r6, r5, asr r1
        0xe281_1001, //    add  r1, r1, #1
        0xe351_0000, //    cmp  r1, #0
        0x1aff_fff5, //    bne  1b
        0xeaff_fff4, //    b    1b
    ]);
    let thumb_alu = thumb(&[
        0x2000, //    movs r0, #0
        0x2101, //    movs r1, #1
        0x1840, // 1: adds r0, r0, r1
        0x00c2, //    lsls r2, r0, #3
        0x404a, //    eors r2, r1
        0x0883, //    lsrs r3, r0, #2
        0x1ad3, //    subs r3, r2, r3
        0x4303, //    orrs r3, r0
        0x415c, //    adcs r4, r3
        0x46a0, //    mov  r8, r4
        0x3101, //    adds r1, #1
        0x2900, //    cmp  r1, #0
        0xd1f4, //    bne  1b
        0xe7f3, //    b    1b
    ]);
    let t2_alu = thumb(&[
        0xf04f, 0x0000, //    mov.w  r0, #0
        0xf04f, 0x0101, //    mov.w  r1, #1
        0xeb00, 0x0001, // 1: add.w  r0, r0, r1
        0xea80, 0x02c1, //    eor.w  r2, r0, r1, lsl #3
        0xeba2, 0x0390, //    sub.w  r3, r2, r0, lsr #2
        0xf443, 0x447f, //    orr    r4, r3, #0xff00
        0xeb14, 0x15f2, //    adds.w r5, r4, r2, ror #7
        0xeb45, 0x0600, //    adc.w  r6, r5, r0
        0xf3c6, 0x1707, //    ubfx   r7, r6, #4, #8
        0xf241, 0x2934, //    movw   r9, #0x1234
        0x3101, //            adds   r1, #1
        0xf011, 0x0f01, //    tst.w  r1, #1
        0xbf18, //            it     ne
        0xeb08, 0x0801, //    addne.w r8, r8, r1
        0x2900, //            cmp    r1, #0
        0xf47f, 0xafe7, //    bne.w  1b
        0xe7e5, //            b      1b
    ]);
    let media = arm(&[
        0xe281_1001, // 1: add r1,r1,#1
        0xe6bf_2f31, // rev r2,r1
        0xe651_0f92, // uadd8 r0,r1,r2
        0xe681_3fb2, // sel r3,r1,r2
        0xe6a7_4013, // ssat r4,#8,r3
        0xe700_3211, // smlad r0,r1,r2,r3
        0xe6af_5474, // sxtb r5,r4,ror #8
        0xe681_6812, // pkhbt r6,r1,r2,lsl #16
        0xeaff_fff6, // b 1b
    ]);
    let mem = arm(&[
        0xe3a0_d802, //    mov   sp, #0x20000
        0xe3a0_a801, //    mov   r10, #0x10000
        0xe3a0_1000, //    mov   r1, #0
        0xe201_2d3f, // 1: and   r2, r1, #0xfc0
        0xe08a_3002, //    add   r3, r10, r2
        0xe593_4000, //    ldr   r4, [r3]
        0xe593_5004, //    ldr   r5, [r3, #4]
        0xe084_4005, //    add   r4, r4, r5
        0xe583_4008, //    str   r4, [r3, #8]
        0xe5d3_600d, //    ldrb  r6, [r3, #13]
        0xe5c3_600e, //    strb  r6, [r3, #14]
        0xe1d3_71b0, //    ldrh  r7, [r3, #16]
        0xe1c3_71b2, //    strh  r7, [r3, #18]
        0xe79a_8002, //    ldr   r8, [r10, r2]
        0xe92d_41f0, //    push  {r4-r8, lr}
        0xe8bd_41f0, //    pop   {r4-r8, lr}
        0xe281_1040, //    add   r1, r1, #0x40
        0xeaff_fff0, //    b     1b
    ]);
    let call = arm(&[
        0xe3a0_d802, //    mov   sp, #0x20000
        0xe3a0_0000, //    mov   r0, #0
        0xe3a0_1000, //    mov   r1, #0
        0xe281_1001, // 1: add   r1, r1, #1
        0xe311_0001, //    tst   r1, #1
        0x1280_0003, //    addne r0, r0, #3
        0x0240_0001, //    subeq r0, r0, #1
        0xe311_0006, //    tst   r1, #6
        0x01a0_2001, //    moveq r2, r1
        0x11a0_2000, //    movne r2, r0
        0xe352_0064, //    cmp   r2, #100
        0xa283_3001, //    addge r3, r3, #1
        0xb283_3002, //    addlt r3, r3, #2
        0xeb00_0002, //    bl    2f
        0xe311_0008, //    tst   r1, #8
        0x1b00_0002, //    blne  3f
        0xeaff_fff1, //    b     1b
        0xe084_4000, // 2: add   r4, r4, r0
        0xe12f_ff1e, //    bx    lr
        0xe92d_4010, // 3: push  {r4, lr}
        0xebff_fffb, //    bl    2b
        0xe8bd_8010, //    pop   {r4, pc}
    ]);
    let mmu = |mask: u32| {
        arm(&[
            0xe3a0_0901,        //    mov   r0, #0x4000
            0xee02_0f10,        //    mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
            0xe3a0_0001,        //    mov   r0, #1
            0xee03_0f10,        //    mcr   p15, 0, r0, c3, c0, 0   @ domain 0: client
            0xee11_0f10,        //    mrc   p15, 0, r0, c1, c0, 0
            0xe380_0001,        //    orr   r0, r0, #1
            0xee01_0f10,        //    mcr   p15, 0, r0, c1, c0, 0   @ M
            0xe1a0_0000,        //    nop
            0xe1a0_0000,        //    nop
            0xe3a0_a601,        //    mov   r10, #0x100000
            0xe3a0_1000,        //    mov   r1, #0
            0xe08a_3601,        // 1: add   r3, r10, r1, lsl #12
            0xe593_4010,        //    ldr   r4, [r3, #0x10]
            0xe084_4001,        //    add   r4, r4, r1
            0xe583_4020,        //    str   r4, [r3, #0x20]
            0xe5d3_5031,        //    ldrb  r5, [r3, #0x31]
            0xe086_6005,        //    add   r6, r6, r5
            0xe281_1001,        //    add   r1, r1, #1
            0xe201_1000 | mask, //    and   r1, r1, #mask
            0xeaff_fff6,        //    b     1b
        ])
    };
    let mut irq = arm(&[
        0xe3a0_d802, //    mov   sp, #0x20000
        0xe321_f0d2, //    msr   cpsr_c, #0xd2           @ IRQ mode, masked
        0xe3a0_d803, //    mov   sp, #0x30000
        0xe321_f013, //    msr   cpsr_c, #0x13           @ SVC, IRQ unmasked
        0xe3a0_a201, //    mov   r10, #0x10000000
        0xe280_0001, // 1: add   r0, r0, #1
        0xe021_1000, //    eor   r1, r1, r0
        0xeaff_fffc, //    b     1b
    ]);
    irq.resize(IRQ_HANDLER_OFFSET, 0);
    irq.extend(arm(&[
        0xe24e_e004, //    sub   lr, lr, #4
        0xe92d_400f, //    push  {r0-r3, lr}
        0xe58a_0000, //    str   r0, [r10]               @ acknowledge
        0xe289_9001, //    add   r9, r9, #1
        0xe8fd_800f, //    ldm   sp!, {r0-r3, pc}^
    ]));

    // The generic timer's virtual comparator, `first` counts from now, and a
    // handler that re-arms it 97 counts on.
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    let timer = |first: u32| {
        let mut program = arm(&[
            0xe3a0_d802, //    mov   sp, #0x20000
            0xe321_f0d2, //    msr   cpsr_c, #0xd2           @ IRQ mode, masked
            0xe3a0_d803, //    mov   sp, #0x30000
            0xe321_f013, //    msr   cpsr_c, #0x13           @ SVC, IRQ unmasked
            first,       //    mov   r0, #<first>
            0xee0e_0f13, //    mcr   p15, 0, r0, c14, c3, 0  @ CNTV_TVAL
            0xe3a0_0001, //    mov   r0, #1
            0xee0e_0f33, //    mcr   p15, 0, r0, c14, c3, 1  @ CNTV_CTL: ENABLE
            0xe3a0_1001, //    mov   r1, #1
            0xe080_0001, // 1: add   r0, r0, r1
            0xe020_2181, //    eor   r2, r0, r1, lsl #3
            0xe042_3120, //    sub   r3, r2, r0, lsr #2
            0xe383_4cff, //    orr   r4, r3, #0xff00
            0xe094_53e2, //    adds  r5, r4, r2, ror #7
            0xe0a5_6000, //    adc   r6, r5, r0
            0xe281_1001, //    add   r1, r1, #1
            0xeaff_fff7, //    b     1b
        ]);
        program.resize(IRQ_HANDLER_OFFSET, 0);
        program.extend(arm(&[
            0xe24e_e004, //    sub   lr, lr, #4
            0xe92d_4001, //    push  {r0, lr}
            0xe3a0_0061, //    mov   r0, #97
            0xee0e_0f13, //    mcr   p15, 0, r0, c14, c3, 0  @ CNTV_TVAL
            0xe289_9001, //    add   r9, r9, #1
            0xe8fd_8001, //    ldm   sp!, {r0, pc}^
        ]));
        program
    };

    #[allow(unused_mut)] // Without the features the Cortex-A53 rows need.
    let mut all = vec![
        Workload::new("arm-alu", Config::ARM926EJS_MMU, alu.clone()),
        Workload::new("v6-alu", Config::ARM1176JZFS, alu.clone()),
        Workload::new("v6-media", Config::ARM1176JZFS, media),
        Workload {
            thumb: true,
            ..Workload::new("v6-thumb", Config::ARM1176JZFS, thumb_alu.clone())
        },
        Workload::new("a9-alu", Config::CORTEX_A9, alu),
        Workload {
            thumb: true,
            ..Workload::new("thumb-alu", Config::ARM926EJS_MMU, thumb_alu)
        },
        Workload {
            thumb: true,
            ..Workload::new("t2-alu", Config::CORTEX_A9, t2_alu)
        },
        Workload::new("mem", Config::ARM926EJS_MMU, mem),
        Workload::new("call", Config::ARM926EJS_MMU, call),
        Workload {
            tables: Some(Tables::V5),
            ..Workload::new("mmu-v5", Config::ARM926EJS_MMU, mmu(63))
        },
        Workload {
            tables: Some(Tables::V7),
            ..Workload::new("mmu-v7", Config::CORTEX_A9, mmu(63))
        },
        Workload {
            tables: Some(Tables::V7),
            ..Workload::new("mmu-wide", Config::CORTEX_A9, mmu(255))
        },
        Workload {
            interrupts: true,
            quantum: IRQ_QUANTUM,
            ..Workload::new("irq", Config::ARM926EJS_MMU, irq)
        },
    ];
    #[cfg(feature = "cpu-arm-aprofile-vfp")]
    all.extend([
        Workload {
            counter: Some((19_200_000, 52)),
            //                 mvn r0, #0x80000000: a deadline 2^31 counts on.
            ..Workload::new("a53-armed", Config::CORTEX_A53_A32, timer(0xe3e0_0102))
        },
        Workload {
            counter: Some((19_200_000, 52)),
            counts_irqs: true,
            //                 mov r0, #97
            ..Workload::new("a53-timer", Config::CORTEX_A53_A32, timer(0xe3a0_0061))
        },
    ]);
    // The Thumb-2 rows: what a Linux userland built for the part is made of,
    // on the preset such a userland needs. Assembled with GNU `as
    // -march=armv7-a -mthumb`; the addresses are offsets into the listing.
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    {
        // t2-int: what a compiler makes of integer code -- a counted loop with a
        // hash step, a bit-field extract, compare-and-branch, an IT block and a
        // leaf call.
        let t2_int = thumb(&[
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
        ]);
        // t2-mem: loads and stores the way compiled code issues them -- a frame, a
        // walk over an array of words with a running sum, a struct update through
        // offsets, halfword and byte fields.
        let t2_mem = thumb(&[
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
            0xe7de, // 4c: b.n     c
        ]);
        let t2_unaligned = thumb(&[
            0xf44f, 0x3780, // 00: mov.w r7, #65536
            0x3501, // 04: adds r5, #1
            0xf8d7, 0x0001, // 06: ldr.w r0, [r7, #1]
            0x1940, // 0a: adds r0, r0, r5
            0xf8c7, 0x0103, // 0c: str.w r0, [r7, #259]
            0xf8b7, 0x1105, // 10: ldrh.w r1, [r7, #261]
            0xf8a7, 0x1003, // 14: strh.w r1, [r7, #3]
            0xf9b7, 0x2003, // 18: ldrsh.w r2, [r7, #3]
            0xe7f2, // 1c: b.n 4
        ]);
        let t2_hints = thumb(&[
            0xf44f, 0x3780, // 00: mov.w   r7, #65536
            0x2500, // 04: movs    r5, #0
            0xeb07, 0x0485, // 06: add.w   r4, r7, r5, lsl #2
            0xf894, 0xf040, // 0a: pld     [r4, #64]
            0xbf00, // 0e: nop
            0x6820, // 10: ldr     r0, [r4]
            0x1836, // 12: adds    r6, r6, r0
            0x3501, // 14: adds    r5, #1
            0xf3c5, 0x0509, // 16: ubfx    r5, r5, #0, #10
            0xe7f4, // 1a: b.n     6
        ]);
        // t2-lz: the inner loops of a byte-wise decompressor -- read a token, copy
        // literals a byte at a time, then copy a match from earlier in the output.
        let t2_lz = thumb(&[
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
        ]);
        // t2-sha: the SHA-256 compression round as a compiler emits it for Thumb-2 --
        // rotates through shifted operands, the choice and majority functions, a
        // schedule word loaded and a state word stored each round.
        let t2_sha = thumb(&[
            0xf44f, 0x3c80, // 00: mov.w   ip, #65536
            0xf44f, 0x3ea0, // 04: mov.w   lr, #81920
            0x2700, // 08: movs    r7, #0
            0xf85c, 0x8027, // 0a: ldr.w   r8, [ip, r7, lsl #2]
            0xea4f, 0x19b4, // 0e: mov.w   r9, r4, ror #6
            0xea89, 0x29f4, // 12: eor.w   r9, r9, r4, ror #11
            0xea89, 0x6974, // 16: eor.w   r9, r9, r4, ror #25
            0xea04, 0x0a05, // 1a: and.w   sl, r4, r5
            0xea26, 0x0b04, // 1e: bic.w   fp, r6, r4
            0xea8a, 0x0a0b, // 22: eor.w   sl, sl, fp
            0x44d1, // 26: add     r9, sl
            0x44c1, // 28: add     r9, r8
            0x444b, // 2a: add     r3, r9
            0xea4f, 0x0ab0, // 2c: mov.w   sl, r0, ror #2
            0xea8a, 0x3a70, // 30: eor.w   sl, sl, r0, ror #13
            0xea8a, 0x5ab0, // 34: eor.w   sl, sl, r0, ror #22
            0xea81, 0x0b02, // 38: eor.w   fp, r1, r2
            0xea0b, 0x0b00, // 3c: and.w   fp, fp, r0
            0xea01, 0x0802, // 40: and.w   r8, r1, r2
            0xea8b, 0x0b08, // 44: eor.w   fp, fp, r8
            0x44da, // 48: add     sl, fp
            0x44d1, // 4a: add     r9, sl
            0x462e, // 4c: mov     r6, r5
            0x4625, // 4e: mov     r5, r4
            0x461c, // 50: mov     r4, r3
            0x4613, // 52: mov     r3, r2
            0x460a, // 54: mov     r2, r1
            0x4601, // 56: mov     r1, r0
            0x4648, // 58: mov     r0, r9
            0xf84e, 0x0027, // 5a: str.w   r0, [lr, r7, lsl #2]
            0x3701, // 5e: adds    r7, #1
            0xf007, 0x073f, // 60: and.w   r7, r7, #63
            0xe7d1, // 64: b.n     a
        ]);
        // t2-call: calls the way compiled code makes them -- BL into a function
        // with a frame (PUSH {.., lr} / POP {.., pc}), leaf functions that
        // return with BX lr, a call through a register, and a return through
        // a reloaded LR.
        let t2_call = thumb(&[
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
        ]);
        // t2-switch: two dense switches, one through a byte table (TBB) and one
        // through a halfword table (TBH), each case a few instructions and a
        // branch to the join.
        let t2_switch = thumb(&[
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
        ]);
        // t2-cond: conditional loads and stores in IT blocks -- then/else
        // pairs, a guarded update, a load that is usually skipped.
        let t2_cond = thumb(&[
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
        ]);
        // t2-mul: a multiplicative hash reduced modulo a constant -- MUL, UDIV
        // with MLS for the remainder, UMULL, MLA, SDIV, a flag-setting MULS
        // and SMULL.
        let t2_mul = thumb(&[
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
        ]);
        // t2-copy: a word copy and a word fill the way a small `memcpy` and
        // `memset` are written -- `LDM`/`STM` with writeback, four registers
        // a time.
        let t2_copy = thumb(&[
            0xf44f, 0x3880, // 00: mov.w   r8, #0x10000
            0xf44f, 0x39c0, // 04: mov.w   r9, #0x18000
            0x2700, // 08: movs    r7, #0x0
            0x4640, // 0a: mov     r0, r8
            0x4649, // 0c: mov     r1, r9
            0xf44f, 0x6280, // 0e: mov.w   r2, #0x400
            0xc878, // 12: ldm     r0!, {r3, r4, r5, r6}
            0xc178, // 14: stm     r1!, {r3, r4, r5, r6}
            0x3a10, // 16: subs    r2, #0x10
            0xd1fb, // 18: bne     0x12
            0x3701, // 1a: adds    r7, #0x1
            0x463b, // 1c: mov     r3, r7
            0x463c, // 1e: mov     r4, r7
            0x463d, // 20: mov     r5, r7
            0x463e, // 22: mov     r6, r7
            0x4640, // 24: mov     r0, r8
            0xf44f, 0x7200, // 26: mov.w   r2, #0x200
            0xc078, // 2a: stm     r0!, {r3, r4, r5, r6}
            0x3a10, // 2c: subs    r2, #0x10
            0xd1fc, // 2e: bne     0x2a
            0xe7eb, // 30: b       0xa
        ]);
        // t2-neon: the same copy and fill as an armhf C library makes them
        // -- `VLD1`/`VST1` of four doubleword registers with writeback,
        // thirty-two bytes a time, the fill through the aligned form.
        let t2_neon = thumb(&[
            0xee11, 0x0f50, // 00: mrc     p15, #0x0, r0, c1, c0, #0x2
            0xf440, 0x0070, // 04: orr     r0, r0, #0xf00000
            0xee01, 0x0f50, // 08: mcr     p15, #0x0, r0, c1, c0, #0x2
            0xf04f, 0x4080, // 0c: mov.w   r0, #0x40000000
            0xeee8, 0x0a10, // 10: vmsr    fpexc, r0
            0xf44f, 0x3880, // 14: mov.w   r8, #0x10000
            0xf44f, 0x39c0, // 18: mov.w   r9, #0x18000
            0x2700, // 1c: movs    r7, #0x0
            0x4640, // 1e: mov     r0, r8
            0x4649, // 20: mov     r1, r9
            0xf44f, 0x6280, // 22: mov.w   r2, #0x400
            0xf920, 0x020d, // 26: vld1.8  {d0, d1, d2, d3}, [r0]!
            0xf901, 0x020d, // 2a: vst1.8  {d0, d1, d2, d3}, [r1]!
            0x3a20, // 2e: subs    r2, #0x20
            0xd1f9, // 30: bne     0x26
            0x3701, // 32: adds    r7, #0x1
            0xeee0, 0x7b10, // 34: vdup.8  q0, r7
            0xef20, 0x2150, // 38: vorr    q1, q0, q0
            0x4640, // 3c: mov     r0, r8
            0xf44f, 0x7200, // 3e: mov.w   r2, #0x200
            0xf900, 0x021d, // 42: vst1.8  {d0, d1, d2, d3}, [r0:64]!
            0x3a20, // 46: subs    r2, #0x20
            0xd1fb, // 48: bne     0x42
            0xe7e8, // 4a: b       0x1e
        ]);
        // Shift and combine packed data across Q register boundaries.
        let t2_lanes = thumb(&[
            0xee11, 0x0f50, // mrc p15, #0, r0, c1, c0, #2
            0xf440, 0x0070, // orr r0, r0, #0xf00000
            0xee01, 0x0f50, // mcr p15, #0, r0, c1, c0, #2
            0xf04f, 0x4080, // mov.w r0, #0x40000000
            0xeee8, 0x0a10, // vmsr fpexc, r0
            0x2701, // movs r7, #1
            0xeee0, 0x7b10, // vdup.8 q0, r7
            0xff87, 0x2e5f, // vmov.i8 q1, #0xff
            0xff80, 0x4850, // vmov.i16 q2, #0x80
            0xef00, 0x0842, // vadd.i8 q0, q0, q1
            0xff12, 0x2844, // vsub.i16 q1, q1, q2
            0xef24, 0x4840, // vadd.i32 q2, q2, q0
            0xefb0, 0x2542, // vext.8 q1, q0, q1, #5
            0xff9c, 0x6052, // vshr.u16 q3, q1, #4
            0xef8b, 0x8554, // vshl.i8 q4, q2, #3
            0xef00, 0xa856, // vtst.8 q5, q0, q3
            0xff18, 0xc85a, // vceq.i16 q6, q4, q5
            0xff1c, 0xa152, // vbsl q5, q6, q1
            0xefba, 0x0b44, // vext.8 q0, q5, q2, #11
            0xff34, 0x4840, // vsub.i64 q2, q2, q0
            0xe7e8, // b back to vadd
        ]);
        let t2_order = thumb(&[
            0xee11, 0x0f50, // mrc p15, #0, r0, c1, c0, #2
            0xf440, 0x0070, // orr r0, r0, #0xf00000
            0xee01, 0x0f50, // mcr p15, #0, r0, c1, c0, #2
            0xf04f, 0x4080, // mov.w r0, #0x40000000
            0xeee8, 0x0a10, // vmsr fpexc, r0
            0x2701, // movs r7, #1
            0xeee0, 0x7b10, // vdup.8 q0, r7
            0xff87, 0x2e5f, // vmov.i8 q1, #0xff
            0xff80, 0x4850, // vmov.i16 q2, #0x80
            0xef00, 0x0842, // vadd.i8 q0, q0, q1
            0xef00, 0x6644, // vmax.s8 q3, q0, q2
            0xff02, 0x8650, // vmin.u8 q4, q1, q0
            0xff16, 0xa348, // vcgt.u16 q5, q3, q4
            0xef18, 0xc356, // vcge.s16 q6, q4, q3
            0xef26, 0x4652, // vmin.s32 q2, q3, q1
            0xff28, 0x2644, // vmax.u32 q1, q4, q2
            0xef02, 0xe340, // vcgt.s8 q7, q1, q0
            0xff64, 0x0352, // vcge.u32 q8, q2, q1
            0xff1c, 0xa15e, // vbsl q5, q6, q7
            0xff0a, 0x0170, // veor q0, q5, q8
            0xe7e8, // b back to vadd
        ]);
        // t2-vfp: double-precision code under the hard-float ABI -- a scaled
        // sum over two arrays with `VLDR`/`VSTR`, `VMUL`/`VADD`, a running
        // maximum through `VCMP`, `VMRS` and a conditional `VMOV`, and a
        // `VDIV` and a `VSUB` a pass. The arrays are filled first with
        // integers converted, so every value is an ordinary number.
        let t2_vfp = thumb(&[
            0xee11, 0x0f50, // 00: mrc     p15, #0x0, r0, c1, c0, #0x2
            0xf440, 0x0070, // 04: orr     r0, r0, #0xf00000
            0xee01, 0x0f50, // 08: mcr     p15, #0x0, r0, c1, c0, #0x2
            0xf04f, 0x4080, // 0c: mov.w   r0, #0x40000000
            0xeee8, 0x0a10, // 10: vmsr    fpexc, r0
            0xf44f, 0x3880, // 14: mov.w   r8, #0x10000
            0xf44f, 0x39c0, // 18: mov.w   r9, #0x18000
            0x2200, // 1c: movs    r2, #0x0
            0xeb02, 0x0342, // 1e: add.w   r3, r2, r2, lsl #1
            0x3301, // 22: adds    r3, #0x1
            0xee00, 0x3a10, // 24: vmov    s0, r3
            0xeeb8, 0x0bc0, // 28: vcvt.f64.s32 d0, s0
            0xeb08, 0x00c2, // 2c: add.w   r0, r8, r2, lsl #3
            0xed80, 0x0b00, // 30: vstr    d0, [r0]
            0xf5c2, 0x737a, // 34: rsb.w   r3, r2, #0x3e8
            0xee00, 0x3a10, // 38: vmov    s0, r3
            0xeeb8, 0x1bc0, // 3c: vcvt.f64.s32 d1, s0
            0xeb09, 0x01c2, // 40: add.w   r1, r9, r2, lsl #3
            0xed81, 0x1b00, // 44: vstr    d1, [r1]
            0x3201, // 48: adds    r2, #0x1
            0x2a80, // 4a: cmp     r2, #0x80
            0xd1e7, // 4c: bne     0x1e
            0xeeb7, 0x8b08, // 4e: vmov.f64 d8, #1.500000e+00
            0xeeb6, 0xbb00, // 52: vmov.f64 d11, #5.000000e-01
            0xee38, 0x9b48, // 56: vsub.f64 d9, d8, d8
            0x4640, // 5a: mov     r0, r8
            0x4649, // 5c: mov     r1, r9
            0x2280, // 5e: movs    r2, #0x80
            0xeeb0, 0xab49, // 60: vmov.f64 d10, d9
            0xed90, 0x0b00, // 64: vldr    d0, [r0]
            0xed91, 0x1b00, // 68: vldr    d1, [r1]
            0xee20, 0x0b08, // 6c: vmul.f64 d0, d0, d8
            0xee31, 0x1b00, // 70: vadd.f64 d1, d1, d0
            0xee21, 0x1b0b, // 74: vmul.f64 d1, d1, d11
            0xed81, 0x1b00, // 78: vstr    d1, [r1]
            0xee39, 0x9b01, // 7c: vadd.f64 d9, d9, d1
            0xeeb4, 0x1b4a, // 80: vcmp.f64 d1, d10
            0xeef1, 0xfa10, // 84: vmrs    APSR_nzcv, fpscr
            0xbfc8, // 88: it      gt
            0xeeb0, 0xab41, // 8a: vmovgt.f64 d10, d1
            0x3008, // 8e: adds    r0, #0x8
            0x3108, // 90: adds    r1, #0x8
            0x3a01, // 92: subs    r2, #0x1
            0xd1e6, // 94: bne     0x64
            0xee89, 0x9b0a, // 96: vdiv.f64 d9, d9, d10
            0xee39, 0x9b48, // 9a: vsub.f64 d9, d9, d8
            0xe7dc, // 9e: b       0x5a
        ]);
        // t2-fcall: calls between functions that keep doubles in callee-saved
        // registers -- `PUSH`/`VPUSH` on the way in, `VPOP`/`POP {.., pc}` on
        // the way out, a `VLDR` and a `VMOV` in the leaf.
        let t2_fcall = thumb(&[
            0xee11, 0x0f50, // 00: mrc     p15, #0x0, r0, c1, c0, #0x2
            0xf440, 0x0070, // 04: orr     r0, r0, #0xf00000
            0xee01, 0x0f50, // 08: mcr     p15, #0x0, r0, c1, c0, #0x2
            0xf04f, 0x4080, // 0c: mov.w   r0, #0x40000000
            0xeee8, 0x0a10, // 10: vmsr    fpexc, r0
            0xf44f, 0x4000, // 14: mov.w   r0, #0x8000
            0x4685, // 18: mov     sp, r0
            0xf44f, 0x3780, // 1a: mov.w   r7, #0x10000
            0x2200, // 1e: movs    r2, #0x0
            0xeb02, 0x0342, // 20: add.w   r3, r2, r2, lsl #1
            0x3301, // 24: adds    r3, #0x1
            0xee00, 0x3a10, // 26: vmov    s0, r3
            0xeeb8, 0x0bc0, // 2a: vcvt.f64.s32 d0, s0
            0xeb07, 0x00c2, // 2e: add.w   r0, r7, r2, lsl #3
            0xed80, 0x0b00, // 32: vstr    d0, [r0]
            0x3201, // 36: adds    r2, #0x1
            0x2a82, // 38: cmp     r2, #0x82
            0xd1f1, // 3a: bne     0x20
            0x2400, // 3c: movs    r4, #0x0
            0xeeb7, 0x8b00, // 3e: vmov.f64 d8, #1.000000e+00
            0xeeb0, 0x9b00, // 42: vmov.f64 d9, #2.000000e+00
            0x3401, // 46: adds    r4, #0x1
            0xf004, 0x007f, // 48: and     r0, r4, #0x7f
            0xf000, 0xf801, // 4c: bl      0x52
            0xe7f9, // 50: b       0x46
            0xb570, // 52: push    {r4, r5, r6, lr}
            0xed2d, 0x8b04, // 54: vpush   {d8, d9}
            0x4604, // 58: mov     r4, r0
            0xeb07, 0x05c0, // 5a: add.w   r5, r7, r0, lsl #3
            0xf505, 0x5680, // 5e: add.w   r6, r5, #0x1000
            0xed95, 0x8b00, // 62: vldr    d8, [r5]
            0xf000, 0xf80e, // 66: bl      0x86
            0xeeb0, 0x9b40, // 6a: vmov.f64 d9, d0
            0x1c60, // 6e: adds    r0, r4, #0x1
            0xf000, 0xf809, // 70: bl      0x86
            0xee30, 0x0b09, // 74: vadd.f64 d0, d0, d9
            0xee30, 0x0b48, // 78: vsub.f64 d0, d0, d8
            0xed86, 0x0b00, // 7c: vstr    d0, [r6]
            0xecbd, 0x8b04, // 80: vpop    {d8, d9}
            0xbd70, // 84: pop     {r4, r5, r6, pc}
            0xb510, // 86: push    {r4, lr}
            0xed2d, 0x8b02, // 88: vpush   {d8}
            0xeb07, 0x04c0, // 8c: add.w   r4, r7, r0, lsl #3
            0xed94, 0x8b02, // 90: vldr    d8, [r4, #8]
            0xeeb0, 0x0b48, // 94: vmov.f64 d0, d8
            0xecbd, 0x8b02, // 98: vpop    {d8}
            0xbd10, // 9c: pop     {r4, pc}
        ]);
        all.extend(
            [
                ("t2-int", t2_int),
                ("t2-mem", t2_mem),
                ("t2-unaligned", t2_unaligned),
                ("t2-hints", t2_hints),
                ("t2-lz", t2_lz),
                ("t2-sha", t2_sha),
                ("t2-call", t2_call),
                ("t2-switch", t2_switch),
                ("t2-cond", t2_cond),
                ("t2-mul", t2_mul),
                ("t2-copy", t2_copy),
            ]
            .map(|(name, program)| Workload {
                thumb: true,
                ..Workload::new(name, Config::CORTEX_A53_A32_SIMD, program)
            }),
        );
        all.extend(
            [
                ("t2-neon", t2_neon),
                ("t2-lanes", t2_lanes),
                ("t2-order", t2_order),
                ("t2-vfp", t2_vfp),
                ("t2-fcall", t2_fcall),
            ]
            .map(|(name, program)| Workload {
                thumb: true,
                float: true,
                ..Workload::new(name, Config::CORTEX_A53_A32_SIMD, program)
            }),
        );
    }
    all
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

struct Args {
    engine: Engine,
    tlb_entries: usize,
    quantum: u64,
    insns: u64,
    reps: usize,
    only: Option<String>,
    stats: bool,
}

impl Args {
    fn parse(mut argv: impl Iterator<Item = String>) -> Args {
        let mut args = Args {
            engine: Engine::Interp,
            tlb_entries: TLB_ENTRIES,
            quantum: QUANTUM,
            insns: 20_000_000,
            reps: 5,
            only: None,
            stats: false,
        };
        while let Some(arg) = argv.next() {
            match arg.as_str() {
                "--engine" => {
                    args.engine = match argv.next().as_deref() {
                        Some("interp") => Engine::Interp,
                        #[cfg(feature = "cpu-arm-aprofile-lift")]
                        Some("jit") => Engine::Jit,
                        #[cfg(feature = "cpu-arm-aprofile-lift")]
                        Some("jit-host") => Engine::JitHost,
                        _ => panic!("unknown or disabled engine"),
                    };
                }
                "--tlb-entries" => {
                    args.tlb_entries = argv
                        .next()
                        .and_then(|v| v.parse().ok())
                        .expect("--tlb-entries <count>");
                }
                "--quantum" => {
                    args.quantum = argv
                        .next()
                        .and_then(|v| v.parse().ok())
                        .filter(|n| *n > 0)
                        .expect("--quantum <positive ticks>");
                }
                "--insns" => {
                    args.insns = argv
                        .next()
                        .and_then(|v| v.parse().ok())
                        .expect("--insns <n>");
                }
                "--reps" => {
                    args.reps = argv
                        .next()
                        .and_then(|v| v.parse().ok())
                        .filter(|n| *n > 0)
                        .expect("--reps <n>");
                }
                "--stats" => args.stats = true,
                "--only" => args.only = Some(argv.next().expect("--only <workload>")),
                // What a test run of the bench target wants: prove every
                // workload runs and agrees with itself, quickly.
                "--smoke" => {
                    args.insns = 20_000;
                    args.reps = 1;
                }
                // `cargo bench` passes `--bench`; nothing else is expected.
                _ => {}
            }
        }
        args
    }
}
