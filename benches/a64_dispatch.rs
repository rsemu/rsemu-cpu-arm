//! What the AArch64 frontend's mechanisms bought, measured one at a time.
//!
//! The third of these, after [`jit_dispatch`](../jit_dispatch/index.html) for
//! RISC-V and `x86_dispatch` for x86, and deliberately the same shape: a
//! cumulative ladder of `ROADMAP.md` §9.1's speed mechanisms, each workload
//! checked against the interpreter before it is timed, `harness = false`
//! because libtest's bench harness is nightly-only and this project is stable,
//! and no `criterion` because the dependency policy is absolute.
//!
//! # Three tables, and the second one is why this file was written
//!
//! **The ladder** is what the other two cores measure — a dispatcher, a
//! frontend and a host, driven directly, with the cache, the software TLB, the
//! block shape and the code generator switched on in turn.
//!
//! **The quantum** is A64's own, and it exists because the largest number in
//! this whole subsystem turned out to live there rather than in the ladder. A
//! real core does not run a dispatcher, it runs `Cpu::run_budget`, and a
//! translated block used to be admitted only if its *worst case* fitted what
//! was left of the quantum (`cpu::arm::a64::engine`'s `admit`). That guard
//! answered for a PC it knew nothing about with the cold worst case — 64
//! instructions of a split, walked pair access, 5 188 ticks — against an
//! `arm64-virt` quantum of 10 000, so over half of every quantum was
//! interpreted an instruction at a time and never recovered, because the PC
//! after an interpreted instruction is in the middle of a block and so was
//! cold too.
//!
//! `ir::IrHost::spent` deleted the guard: a block now leaves at the
//! instruction boundary the quantum runs out on. The second table is what
//! makes that visible rather than described — throughput against budget, per
//! engine — and the flat left-hand end is the result. It is the row that would
//! have caught the defect, which is the argument for it staying here.
//!
//! **The whole core** is the same route — `Cpu::run_budget`, every engine —
//! at one budget and in the other unit: guest *instructions* per second,
//! which is what `ROADMAP.md`'s phase-5 gate is written in and what the
//! quantum table's bus accesses are not. It is also the only table every
//! workload below appears in.
//!
//! # The ladder's configurations
//!
//! | | translation | block shape | stores | memory | engine |
//! | --- | --- | --- | --- | --- | --- |
//! | `interpreter` | none — `Cpu::step`, the oracle | — | — | `AddressSpace` | — |
//! | `lift-each` | re-lift every block, no cache | basic block | end the block | `AddressSpace` | `ir::Interp` |
//! | `cached` | block cache, exits chained | basic block | end the block | `AddressSpace` | `ir::Interp` |
//! | `cached+tlb` | block cache, exits chained | basic block | end the block | `jit::Tlb` | `ir::Interp` |
//! | `+extended` | " | a load no longer ends a block | end the block | `jit::Tlb` | `ir::Interp` |
//! | `+superblock` | " | direct branches merged, with side exits | end the block | `jit::Tlb` | `ir::Interp` |
//! | `+guard` | " | " | **the host watches the code page** | `jit::Tlb` | `ir::Interp` |
//! | `+compiled` | " | " | " | `jit::Tlb`, **inlined** | `jit::x86` |
//!
//! `+guard` is [`lift::Smc`], and it is the column this file was extended for.
//! Every row before it ends a block at every store, which on a real arm64
//! Linux boot bounded a block at 6.44 guest instructions against a frontend
//! limit of 64 and made every per-block cost in the profile a cost per 6.44
//! guest instructions. `Smc::HostGuard` moves the check to the host, which
//! sees the guest-*physical* page of every store and compares it against the
//! one the running block came from — the comparison `cpu::x86::lift`'s
//! in-block guard cannot make, which is why that one is refused under paging
//! and this one is not. It emits no IR at all, so the column is the block
//! shape and nothing else.
//!
//! `lift-each` is the honest starting point rather than the interpreter: a
//! translator that re-lifts every block is *slower* than the interpreter it
//! replaces, and the cache is what turns that around. Reporting the cache's
//! win against the interpreter would credit it with the lifter's speed too.
//!
//! `+compiled` only exists where the build has a backend — `jit-x86` is
//! `cfg`-gated to an x86-64 Linux host — and elsewhere it repeats
//! `+superblock`.
//!
//! # The workloads
//!
//! Five A64 programs, written here rather than fetched, because a commercial
//! ROM cannot be committed (CLAUDE.md, "Testing"). Every encoding below was
//! assembled with `llvm-mc -triple=aarch64` and is named in the comment beside
//! it.
//!
//! * **`alu-loop`** — six arithmetic instructions and a backward `B`. One
//!   block, chained to itself, touching no memory: the block cache's best case
//!   and a case the TLB never sees. The back edge is direct, so a trace
//!   unrolls it to the instruction limit.
//! * **`memcpy`** — a byte-at-a-time copy. Two accesses per iteration, and one
//!   of them is a **store**, so this is the workload that prices the store
//!   rule (`cpu::arm::a64::lift`, "What a store does to the block it is in")
//!   and the one `+guard` was added for. Its buffers are in the data window,
//!   pages away from the code, so the guard never fires and the column
//!   measures the block shape rather than the invalidation path.
//! * **`load-heavy`** — four loads and a branch, the pointers in four
//!   different pages. Under the basic-block shape that is one guest
//!   instruction per block: the TLB's best case and the cache's worst, which
//!   are the same fact, and the row `+extended` was written for.
//! * **`literal`** — two PC-relative loads from the literal pool that follows
//!   the loop, which is how compiled A64 code reaches most of its constants
//!   and addresses. The page being fetched from is the page being loaded
//!   from, on alternate accesses: the row that prices whatever the core
//!   remembers about a page per *kind* of access.
//! * **`chain`** — four blocks in a cycle, so exits are patched in four
//!   directions and a chained edge is a real edge rather than a self-loop.
//!
//! Five more exist for the **whole core** — the second and third tables —
//! and four of them run there only, because each needs something the ladder's
//! bare host does not model: a translation regime, the SIMD&FP register file,
//! or an exception entry.
//!
//! * **`call-ret`** — `BL`/`RET` pairs two deep with a frame pushed and popped
//!   by `STP`/`LDP`. Every return is an *indirect* branch, so this is the row
//!   that prices a block exit the chain cannot patch. Bare and integer-only,
//!   so the ladder runs it too.
//! * **`paged`** — the MMU on, 4 KiB pages, and a load, a store and a byte
//!   load on a different page each iteration, sixty-four pages round. The data
//!   is mapped away from its physical address, so a translation that is
//!   skipped reads the wrong page rather than the right one by accident.
//! * **`simd-fp`** — scalar double arithmetic, a fused multiply-add, an
//!   integer conversion and two vector operations. None of it is in the lifted
//!   subset, so under either translating engine this row is the cost of
//!   *reaching* the interpreter from the run loop.
//! * **`svc`** — an `SVC` and its `ERET`: a synchronous exception entry and
//!   return every three instructions.
//! * **`timer-irq`** — an arithmetic loop interrupted by the generic timer
//!   every sixty-four ticks, the handler re-arming it through
//!   `CNTP_TVAL_EL0`. The row that prices interrupt sampling, and the one
//!   where a block must leave on exactly the instruction the interpreter would
//!   have taken the interrupt after.
//!
//! Every cell of the core tables is checked against the interpreter engine's
//! final state at the same budget before it is reported.
//!
//! ```text
//! cargo bench --features jit-x86,cpu-arm-a64-lift --bench a64_dispatch
//! cargo bench --features jit-x86,cpu-arm-a64-lift --bench a64_dispatch -- --only paged,svc --tables core
//! cargo bench --features jit-x86,cpu-arm-a64-lift --bench a64_dispatch -- --tables core --engines interp
//! cargo bench --features jit-x86,cpu-arm-a64-lift --bench a64_dispatch -- --insns 20000000
//! cargo bench --features jit-x86,cpu-arm-a64-lift --bench a64_dispatch -- --smoke
//! ```

use std::sync::Arc;
use std::time::{Duration, Instant};

use rsemu_core::error::Result;
use rsemu_core::space::{AddressSpace, MemAttrs, MemResult, RamStore, Region, UnassignedPolicy};
use rsemu_core::value::Width;
use rsemu_cpu_arm::a64::lift::{self, Mode, Origin, PC, SLOT_COUNT, Shape, Smc, World, x_slot};
use rsemu_cpu_arm::a64::{Config, Cpu, Engine};
use rsemu_ir::{AccessKind, Align, InsnStart, IrHost, MemOp, RegSlot};
use rsemu_jit::{
    BlockCache, Context, DirtyPages, Dispatcher, Epoch, FastMem, Frontend, MemPlan, StoreLog, Tlb,
    Translation,
};

/// Where the program is loaded and RAM is mapped. Zero, because the ladder
/// runs bare — `Origin::Bare` makes the guest PC the physical address, and a
/// block's own PC arithmetic then means what it says.
const BASE: u64 = 0;
/// Two mebibytes: a page of code, the copy loop's window after it, and room
/// above for `paged`'s translation tables and its working set.
const RAM_SIZE: u64 = 0x20_0000;
/// Where the data window starts.
const DATA: u64 = 4096;

fn main() {
    let args = Args::parse(std::env::args().skip(1));
    println!(
        "rsemu a64 dispatch benchmark — {} guest instructions per run, best of {}\n",
        args.insns, args.reps
    );
    if args.table("ladder") {
        ladder(&args);
        println!();
    }
    if args.table("quantum") {
        quantum(&args);
        println!();
    }
    if args.table("core") {
        core(&args);
    }
}

// ---------------------------------------------------------------------------
// Table one: the mechanism ladder
// ---------------------------------------------------------------------------

fn ladder(args: &Args) {
    println!(
        "{:<12} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}",
        "workload",
        "interpreter",
        "lift-each",
        "cached",
        "cached+tlb",
        "+extended",
        "+superblock",
        "+guard",
        "+compiled",
    );
    for w in workloads()
        .into_iter()
        .filter(|w| w.ladder && args.wants(w.name))
    {
        let basic = Shape::BasicBlock;
        let ends = Smc::EndBlock;
        let guarded = Smc::HostGuard;
        let interp = best(args.reps, || run_interpreter(&w, args.insns));
        let cold = best(args.reps, || {
            run_translated(&w, args.insns, false, false, basic, ends, false)
        });
        let cached = best(args.reps, || {
            run_translated(&w, args.insns, true, false, basic, ends, false)
        });
        let tlb = best(args.reps, || {
            run_translated(&w, args.insns, true, true, basic, ends, false)
        });
        let extended = best(args.reps, || {
            run_translated(&w, args.insns, true, true, Shape::Extended, ends, false)
        });
        let trace = best(args.reps, || {
            run_translated(&w, args.insns, true, true, Shape::Trace, ends, false)
        });
        let guard = best(args.reps, || {
            run_translated(&w, args.insns, true, true, Shape::Trace, guarded, false)
        });
        let compiled = best(args.reps, || {
            run_translated(&w, args.insns, true, true, Shape::Trace, guarded, true)
        });
        println!(
            "{:<12} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}",
            w.name,
            mips(args.insns, interp),
            mips(args.insns, cold),
            mips(args.insns, cached),
            mips(args.insns, tlb),
            mips(args.insns, extended),
            mips(args.insns, trace),
            mips(args.insns, guard),
            mips(args.insns, compiled),
        );
        println!(
            "{:<12} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}",
            "",
            "1.00x",
            ratio(interp, cold),
            ratio(interp, cached),
            ratio(interp, tlb),
            ratio(interp, extended),
            ratio(interp, trace),
            ratio(interp, guard),
            ratio(interp, compiled),
        );
    }
    println!(
        "\nEvery row was checked against the interpreter's final register file \
         before it was timed."
    );
}

// ---------------------------------------------------------------------------
// Table two: the quantum
// ---------------------------------------------------------------------------

/// The three engines a core can be built on, by the name a machine file uses.
const ENGINES: [(&str, Engine); 3] = [
    ("interp", Engine::Interp),
    ("jit", Engine::Jit),
    ("jit-host", Engine::JitHost),
];

/// The scheduler budgets swept, in bus accesses.
///
/// `machines/arm64-virt.machine` runs on **10 000**, which is the column that
/// matters; the rest bracket it so that the shape of the curve is visible.
/// Below the old guard's 1 088-tick cold bound in bare mode no block could be
/// admitted at all and the run collapsed to the interpreter, which is what
/// this table was written to make visible; with the seam the left-hand columns
/// should now cost a chain that ends early rather than a run that is
/// interpreted.
const BUDGETS: [u64; 6] = [64, 256, 1_024, 4_096, 10_000, 65_536];

fn quantum(args: &Args) {
    println!("the quantum: throughput against `Cpu::run_budget`'s budget\n");
    println!(
        "Millions of *bus accesses* per second — the currency the scheduler and \
         the seam\nboth speak, one per instruction plus one per memory access. \
         Read across a row.\n"
    );
    print!("{:<12} {:>10}", "engine", "workload");
    for budget in BUDGETS {
        print!(" {budget:>11}");
    }
    println!();
    for (name, engine) in ENGINES {
        if !args.engine(name) {
            continue;
        }
        for w in workloads().into_iter().filter(|w| args.wants(w.name)) {
            print!("{name:<12} {:>10}", w.name);
            for budget in BUDGETS {
                let want = run_core(&w, args.insns, Engine::Interp, budget).1;
                let took = best(args.reps, || {
                    let (took, got) = run_core(&w, args.insns, engine, budget);
                    assert_eq!(
                        got, want,
                        "{}: {engine:?} and the interpreter disagree at budget {budget}",
                        w.name
                    );
                    took
                });
                print!(" {:>11}", mts(args.insns, took));
            }
            println!();
        }
    }
    println!(
        "\nA budget below a block's worst case used to be interpreted outright; \
         with\n`IrHost::spent` the left-hand columns are blocks that leave \
         early instead."
    );
}

// ---------------------------------------------------------------------------
// Table three: the whole core, in guest instructions
// ---------------------------------------------------------------------------

/// The budget the third table runs on: `BUDGETS`' own `arm64-virt` column.
const CORE_BUDGET: u64 = 10_000;

/// Every workload through `Cpu::run_budget`, per engine, in guest
/// **instructions** per second — the unit `ROADMAP.md`'s phase-5 gate is
/// written in, which the quantum table's bus accesses are not.
fn core(args: &Args) {
    println!(
        "the whole core: guest instructions per second through `Cpu::run_budget`, \
         budget {CORE_BUDGET}\n"
    );
    println!(
        "{:<12} {:>12} {:>12} {:>12} {:>12}",
        "workload", "insns/tick", "interp", "jit", "jit-host"
    );
    for w in workloads().into_iter().filter(|w| args.wants(w.name)) {
        // How many instructions `args.insns` ticks are, counted by the oracle.
        let retired = count_insns(&w, args.insns);
        let want = run_core(&w, args.insns, Engine::Interp, CORE_BUDGET).1;
        print!(
            "{:<12} {:>12.3}",
            w.name,
            retired as f64 / args.insns as f64
        );
        for (name, engine) in ENGINES {
            if !args.engine(name) {
                print!(" {:>12}", "-");
                continue;
            }
            let took = best(args.reps, || {
                let (took, got) = run_core(&w, args.insns, engine, CORE_BUDGET);
                assert_eq!(
                    got, want,
                    "{}: {engine:?} and the interpreter disagree",
                    w.name
                );
                took
            });
            print!(" {:>12}", mips(retired, took));
        }
        println!();
    }
    println!(
        "\nEvery cell reached the interpreter engine's final state before it was \
         reported."
    );
}

/// How many steps the interpreter takes to charge `ticks` bus accesses.
///
/// A step is an instruction or an exception entry; the entries in the two
/// workloads that take any are counted as instructions, which overstates
/// `svc` by a third of a step per iteration, `timer-irq` by under two percent,
/// and no other row at all.
fn count_insns(w: &Workload, ticks: u64) -> u64 {
    let (space, _ram) = machine(w);
    let cpu = seeded_cpu(w, space, Engine::Interp);
    let mut steps = 0u64;
    let mut used = 0u64;
    while used < ticks {
        used += cpu.step();
        steps += 1;
    }
    steps
}

/// Everything a run leaves behind that an engine could get wrong, folded into
/// one word: the general registers, `SP`, `PC`, the access count, the first
/// eight vector registers and the exception syndrome registers.
fn digest(cpu: &Cpu) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    };
    for n in 0..31 {
        mix(cpu.x(n));
    }
    mix(cpu.sp());
    mix(cpu.pc());
    mix(cpu.cycles());
    for n in 0..8 {
        let v = cpu.v(n);
        mix(v as u64);
        mix((v >> 64) as u64);
    }
    let sys = cpu.sysregs();
    mix(sys.esr_el1);
    mix(sys.elr_el1);
    mix(sys.spsr_el1);
    mix(sys.cntp_cval);
    h
}

/// Run one workload through a whole core, in quanta of `budget` ticks.
///
/// Ticks rather than instructions, because that is the currency the scheduler
/// and the seam both speak; the loop stops on the instruction count so that
/// every cell of the table does the same guest work.
fn run_core(w: &Workload, insns: u64, engine: Engine, budget: u64) -> (Duration, u64) {
    let (space, _ram) = machine(w);
    let cpu = seeded_cpu(w, space, engine);
    // Exactly `insns` ticks, however they are cut into quanta — `run_budget`
    // consumes precisely what it is given and carries any overrun as debt, so
    // every cell of a row does the same guest work and the only variable is
    // the quantum. A loop that ran `insns / budget` *whole* quanta would give
    // the widest budget three times the work and read as three times slower.
    let start = Instant::now();
    let mut left = insns;
    while left > 0 {
        let ticks = budget.min(left);
        cpu.run_budget(ticks);
        left -= ticks;
    }
    let took = start.elapsed();
    assert!(
        w.traps || cpu.sysregs().esr_el1 == 0,
        "{}: the guest trapped under {engine:?}",
        w.name
    );
    (took, digest(&cpu))
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

/// Millions of guest instructions per second, as a string.
fn mips(insns: u64, took: Duration) -> String {
    let secs = took.as_secs_f64();
    if secs <= 0.0 {
        return "-".into();
    }
    format!("{:.1} Mi/s", insns as f64 / secs / 1e6)
}

/// Millions of guest bus accesses per second, as a string.
fn mts(ticks: u64, took: Duration) -> String {
    let secs = took.as_secs_f64();
    if secs <= 0.0 {
        return "-".into();
    }
    format!("{:.1} Mt/s", ticks as f64 / secs / 1e6)
}

/// How much faster than the baseline, as a string.
fn ratio(base: Duration, other: Duration) -> String {
    if other.as_secs_f64() <= 0.0 {
        return "-".into();
    }
    format!("{:.2}x", base.as_secs_f64() / other.as_secs_f64())
}

/// The best of `reps` timed runs, after one warm-up.
fn best(reps: usize, mut f: impl FnMut() -> Duration) -> Duration {
    let _ = f();
    (0..reps.max(1)).map(|_| f()).min().unwrap_or_default()
}

// ---------------------------------------------------------------------------
// The workloads
// ---------------------------------------------------------------------------

struct Workload {
    name: &'static str,
    program: Vec<u32>,
    regs: [u64; 31],
    /// Whether the ladder's bare host can run it: integer only, translation
    /// off, and nothing that traps.
    ladder: bool,
    /// Whether the guest takes synchronous exceptions on purpose, which leaves
    /// a syndrome behind that is not a failure.
    traps: bool,
    /// Code that lives away from the program — an exception vector.
    extra: Vec<(u64, Vec<u32>)>,
    /// What a boot loader would have left in the system registers and in
    /// memory: the stack pointer, page tables, a vector base.
    setup: fn(&Cpu),
}

impl Workload {
    /// A workload the ladder can run: bare, integer, trap-free.
    fn bare(name: &'static str, program: Vec<u32>, regs: [u64; 31]) -> Workload {
        Workload {
            name,
            program,
            regs,
            ladder: true,
            traps: false,
            extra: Vec::new(),
            setup: |_| {},
        }
    }
}

/// Where `call-ret`'s stack starts, growing down inside the data window.
const STACK_TOP: u64 = BASE + DATA + 0x800;
/// `VBAR_EL1` for the two workloads that take exceptions.
const VBAR: u64 = 0x800;
/// Synchronous, from the current level with `SP_ELx` (DDI 0487 D1.10.2).
const VECTOR_SYNC: u64 = VBAR + 0x200;
/// IRQ, from the current level with `SP_ELx`.
const VECTOR_IRQ: u64 = VBAR + 0x280;
/// The translation tables `paged` runs on: level 1, level 2, and two level-3
/// tables — one identity-mapping the first two mebibytes, one mapping the
/// working set.
const TABLES: u64 = 0x8_0000;
/// The virtual address of `paged`'s working set: level-2 entry 2.
const PAGED_VA: u64 = 0x40_0000;
/// And the physical one — deliberately not the same number.
const PAGED_PA: u64 = 0x10_0000;
/// How many pages the working set is. A quarter of the core's TLB, so it is
/// all hits once warm; the row measures the hit path, which is what a real
/// guest spends its time on.
const PAGED_PAGES: u64 = 64;

fn setup_stack(cpu: &Cpu) {
    cpu.set_sp(STACK_TOP);
}

fn setup_paged(cpu: &Cpu) {
    // DDI 0487 D8.3: descriptor bit 0 is valid, bit 1 is table-or-page, bit 10
    // is the access flag.
    const VALID: u64 = 1;
    const TABLE: u64 = 1 << 1;
    const AF: u64 = 1 << 10;
    let (l1, l2, l3_code, l3_data) = (TABLES, TABLES + 0x1000, TABLES + 0x2000, TABLES + 0x3000);
    let space = cpu.space().expect("the core has its space");
    let put = |addr: u64, value: u64| {
        space
            .write(addr, Width::U64, value, MemAttrs::DEFAULT)
            .expect("inside RAM");
    };
    put(l1, l2 | VALID | TABLE);
    put(l2, l3_code | VALID | TABLE);
    put(l2 + 2 * 8, l3_data | VALID | TABLE);
    for i in 0..512u64 {
        put(l3_code + i * 8, (i << 12) | VALID | TABLE | AF);
    }
    for i in 0..PAGED_PAGES {
        put(l3_data + i * 8, (PAGED_PA + (i << 12)) | VALID | TABLE | AF);
    }
    let mut sys = cpu.sysregs();
    sys.ttbr0 = l1;
    // T0SZ = T1SZ = 25 (39-bit halves), TG0 = 0b00 and TG1 = 0b10: the 4 KiB
    // granule in both halves.
    sys.tcr = 25 | (25 << 16) | (0b10 << 30);
    // SCTLR_EL1.M.
    sys.sctlr |= 1;
    cpu.set_sysregs(sys);
}

fn setup_simd(cpu: &Cpu) {
    let mut sys = cpu.sysregs();
    // CPACR_EL1.FPEN = 0b11: no trap on the SIMD&FP register file.
    sys.cpacr |= 3 << 20;
    cpu.set_sysregs(sys);
    cpu.set_v(0, u128::from(2.0f64.to_bits()));
    cpu.set_v(1, u128::from(1.5f64.to_bits()));
    cpu.set_v(6, 0x0000_0001_0000_0001_0000_0001_0000_0001);
}

fn setup_vectors(cpu: &Cpu) {
    let mut sys = cpu.sysregs();
    sys.vbar_el1 = VBAR;
    cpu.set_sysregs(sys);
}

fn setup_timer(cpu: &Cpu) {
    let mut sys = cpu.sysregs();
    sys.vbar_el1 = VBAR;
    // Interrupts unmasked, and the physical timer enabled with a comparator
    // already behind the count, so the first instruction boundary takes it.
    sys.daif = 0;
    sys.cntp_ctl = 1;
    sys.cntp_cval = 0;
    cpu.set_sysregs(sys);
}

fn workloads() -> Vec<Workload> {
    // x1 = source, x2 = destination, x20/x21 the constants the loop adds back.
    let mut memcpy_regs = [0u64; 31];
    memcpy_regs[1] = BASE + DATA;
    memcpy_regs[2] = BASE + DATA + 2048;
    memcpy_regs[20] = BASE + DATA;
    memcpy_regs[21] = BASE + DATA + 2048;
    // Four pointers in four different pages, so the TLB answers about several
    // entries rather than one.
    let mut load_regs = [0u64; 31];
    load_regs[1] = BASE + DATA + 0x11;
    load_regs[2] = BASE + DATA + 0x1000;
    load_regs[3] = BASE + DATA + 0x2000;
    load_regs[4] = BASE + DATA + 0x3000;
    // x1 walks the working set a page at a time; x20 is its base.
    let mut paged_regs = [0u64; 31];
    paged_regs[1] = PAGED_VA;
    paged_regs[20] = PAGED_VA;
    // x9 is what the handler re-arms the timer with: sixty-four counts on.
    let mut timer_regs = [0u64; 31];
    timer_regs[9] = 64;
    vec![
        Workload::bare(
            "alu-loop",
            vec![
                0x9100_054a, // add  x10, x10, #1
                0x9100_0d4b, // add  x11, x10, #3
                0x8b0a_016c, // add  x12, x11, x10
                0xd37f_f98d, // lsl  x13, x12, #1
                0xca0b_01ae, // eor  x14, x13, x11
                0xcb0a_01cf, // sub  x15, x14, x10
                0x17ff_fffa, // b    .-24
            ],
            [0; 31],
        ),
        Workload::bare(
            // A byte copy that wraps its pointers back inside the window, so
            // it runs forever without leaving RAM.
            "memcpy",
            vec![
                0x3940_0025, // ldrb w5, [x1]
                0x3900_0045, // strb w5, [x2]
                0x9100_0421, // add  x1, x1, #1
                0x9100_0442, // add  x2, x2, #1
                0x9200_1c21, // and  x1, x1, #0x7ff
                0x9200_1c42, // and  x2, x2, #0x7ff
                0x8b14_0021, // add  x1, x1, x20
                0x8b15_0042, // add  x2, x2, x21
                0x17ff_fff8, // b    .-32
            ],
            memcpy_regs,
        ),
        Workload::bare(
            "load-heavy",
            vec![
                0x3940_0025, // ldrb w5, [x1]
                0x3940_0046, // ldrb w6, [x2]
                0x3940_0067, // ldrb w7, [x3]
                0x3940_0088, // ldrb w8, [x4]
                0x17ff_fffc, // b    .-16
            ],
            load_regs,
        ),
        Workload::bare(
            // Two loads from the literal pool that follows the loop, so every
            // instruction is a fetch from a page the next one loads from.
            "literal",
            vec![
                0x5800_00c5, // ldr  x5, lit
                0x8b05_014a, // add  x10, x10, x5
                0x1800_0086, // ldr  w6, lit
                0xca06_016b, // eor  x11, x11, x6
                0x17ff_fffc, // b    .-16
                0xd503_201f, // .p2align 3
                0x1234_5678, // lit: .quad 0x9abcdef012345678
                0x9abc_def0,
            ],
            [0; 31],
        ),
        Workload::bare(
            // Four blocks in a cycle: each `B` ends a block under the two
            // non-merging shapes, so the exits are patched four ways.
            "chain",
            vec![
                0x9100_054a, // add  x10, x10, #1
                0x1400_0002, // b    .+8
                0x9100_056b, // add  x11, x11, #1   ; never reached
                0x9100_058c, // add  x12, x12, #1
                0x1400_0002, // b    .+8
                0x9100_05ad, // add  x13, x13, #1   ; never reached
                0x9100_05ce, // add  x14, x14, #1
                0x17ff_fffa, // b    .-24
            ],
            [0; 31],
        ),
        Workload {
            // Two calls an iteration, one of them through a frame. Runs in
            // the ladder too: it is bare and integer-only.
            setup: setup_stack,
            ..Workload::bare(
                "call-ret",
                vec![
                    0x9400_0004, // bl   f
                    0x9400_0005, // bl   g
                    0x9100_054a, // add  x10, x10, #1
                    0x17ff_fffd, // b    .-12
                    0x8b0a_016b, // f: add x11, x11, x10
                    0xd65f_03c0, // ret
                    0xa9bf_7bfd, // g: stp x29, x30, [sp, #-16]!
                    0x9100_03fd, // mov  x29, sp
                    0x97ff_fffc, // bl   f
                    0xa8c1_7bfd, // ldp  x29, x30, [sp], #16
                    0xd65f_03c0, // ret
                ],
                [0; 31],
            )
        },
        Workload {
            ladder: false,
            setup: setup_paged,
            ..Workload::bare(
                "paged",
                vec![
                    0xf940_0025, // ldr  x5, [x1]
                    0x9100_04a5, // add  x5, x5, #1
                    0xf900_0425, // str  x5, [x1, #8]
                    0x3940_4426, // ldrb w6, [x1, #17]
                    0x9140_0421, // add  x1, x1, #1, lsl #12
                    0x9240_4421, // and  x1, x1, #0x3ffff
                    0x8b14_0021, // add  x1, x1, x20
                    0x17ff_fff9, // b    .-28
                ],
                paged_regs,
            )
        },
        Workload {
            ladder: false,
            setup: setup_simd,
            ..Workload::bare(
                "simd-fp",
                vec![
                    0x1e61_2800, // fadd  d0, d0, d1
                    0x1e61_0802, // fmul  d2, d0, d1
                    0x1f41_0043, // fmadd d3, d2, d1, d0
                    0x9e62_0144, // scvtf d4, x10
                    0x4ea6_84a5, // add   v5.4s, v5.4s, v6.4s
                    0x6e25_1ce7, // eor   v7.16b, v7.16b, v5.16b
                    0x1e61_3800, // fsub  d0, d0, d1
                    0x9100_054a, // add   x10, x10, #1
                    0x17ff_fff8, // b     .-32
                ],
                [0; 31],
            )
        },
        Workload {
            ladder: false,
            traps: true,
            setup: setup_vectors,
            extra: vec![(
                VECTOR_SYNC,
                vec![
                    0x9100_056b, // add  x11, x11, #1
                    0xd69f_03e0, // eret
                ],
            )],
            ..Workload::bare(
                "svc",
                vec![
                    0x9100_054a, // add  x10, x10, #1
                    0xd400_0001, // svc  #0
                    0x17ff_fffe, // b    .-8
                ],
                [0; 31],
            )
        },
        Workload {
            ladder: false,
            setup: setup_timer,
            extra: vec![(
                VECTOR_IRQ,
                vec![
                    0xd51b_e209, // msr  cntp_tval_el0, x9
                    0x9100_05ad, // add  x13, x13, #1
                    0xd69f_03e0, // eret
                ],
            )],
            ..Workload::bare(
                "timer-irq",
                vec![
                    0x9100_054a, // add  x10, x10, #1
                    0x8b0a_016b, // add  x11, x11, x10
                    0xca0b_018c, // eor  x12, x12, x11
                    0x17ff_fffd, // b    .-12
                ],
                timer_regs,
            )
        },
    ]
}

// ---------------------------------------------------------------------------
// The machines
// ---------------------------------------------------------------------------

fn machine(w: &Workload) -> (Arc<AddressSpace>, Arc<RamStore>) {
    let ram = Arc::new(RamStore::new(RAM_SIZE));
    for (n, word) in w.program.iter().enumerate() {
        for (k, byte) in word.to_le_bytes().iter().enumerate() {
            ram.write_u8(n as u64 * 4 + k as u64, *byte).expect("fits");
        }
    }
    for (at, words) in &w.extra {
        for (n, word) in words.iter().enumerate() {
            for (k, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(at + n as u64 * 4 + k as u64, *byte)
                    .expect("fits");
            }
        }
    }
    // Something for the copy loop to move.
    for i in 0..4096u64 {
        ram.write_u8(DATA + i, (i * 31) as u8).expect("fits");
    }
    let space = AddressSpace::new("mem", 64).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), BASE)
        .expect("one region maps");
    (Arc::new(space), ram)
}

fn config() -> Config {
    Config::cortex_a53().with_reset_vector(BASE)
}

fn seeded_cpu(w: &Workload, space: Arc<AddressSpace>, engine: Engine) -> Cpu {
    let cpu = Cpu::new(config()).with_engine(engine);
    cpu.attach_space(space);
    for (n, value) in w.regs.iter().enumerate().skip(1) {
        cpu.set_x(n as u32, *value);
    }
    (w.setup)(&cpu);
    cpu
}

fn run_interpreter(w: &Workload, insns: u64) -> Duration {
    let (space, _ram) = machine(w);
    let cpu = seeded_cpu(w, space, Engine::Interp);
    let start = Instant::now();
    for _ in 0..insns {
        cpu.step();
    }
    let took = start.elapsed();
    assert_eq!(cpu.sysregs().esr_el1, 0, "{}: the guest trapped", w.name);
    took
}

/// The translated path, with the cache, the TLB, the shape and the code
/// generator switched independently.
///
/// Checked against the interpreter before it is timed: the two must reach the
/// same register file after the same number of guest instructions, or the
/// number below is measuring a guest that stopped working.
fn run_translated(
    w: &Workload,
    insns: u64,
    cache: bool,
    tlb: bool,
    shape: Shape,
    smc: Smc,
    compiled: bool,
) -> Duration {
    let (space, _ram) = machine(w);
    let mut front = Lifter::new(Arc::clone(&space), shape, smc);
    let mut host = BenchHost::new(w, space, tlb);
    // "No cache" is one block per call plus a flush between, which also
    // removes chaining — a translator that re-lifts has no predecessor to
    // patch. Its cache is sized to one block so the flush is not what is timed.
    let mut disp = Dispatcher::with_cache(BlockCache::with_capacity(if cache { 1024 } else { 1 }));
    if compiled {
        disp = with_backend(disp);
    }
    let mut budget = if cache { BLOCK_BUDGET } else { 1 };

    let start = Instant::now();
    let mut done = 0u64;
    let mut pc = BASE;
    while done < insns {
        let run = disp
            .run(&mut front, &mut host, pc, budget)
            .expect("the dispatcher runs");
        assert!(
            run.insns > 0,
            "{}: the dispatcher made no progress ({:?})",
            w.name,
            run.stop
        );
        done += run.insns as u64;
        pc = run.pc;
        if !cache {
            disp.cache_mut().flush();
        } else if run.blocks > 0 {
            // Re-aim at what is left. A budget in *blocks* means a trace can
            // overshoot the target by an order of magnitude, and a run that
            // did thirteen times the work in the same time is not a slow run.
            let per_block = (run.insns as u64 / run.blocks as u64).max(1);
            budget = usize::try_from((insns.saturating_sub(done) / per_block) + 1)
                .unwrap_or(BLOCK_BUDGET)
                .clamp(1, BLOCK_BUDGET);
        }
    }
    let took = start.elapsed();
    if std::env::var("RSEMU_BENCH_STATS").is_ok() {
        eprintln!(
            "{} {shape:?}/{smc:?}: {done} insns, {:?}",
            w.name,
            disp.stats()
        );
    }

    // The check. `done` is at least `insns`, so the oracle runs the same
    // number the translated path actually retired.
    let (oracle_space, _oracle_ram) = machine(w);
    let cpu = seeded_cpu(w, oracle_space, Engine::Interp);
    for _ in 0..done {
        cpu.step();
    }
    for n in 0..31u32 {
        assert_eq!(
            cpu.x(n),
            host.slots[x_slot(n).0 as usize],
            "{}: x{n} disagrees after {done} instructions under {shape:?}/{smc:?}",
            w.name
        );
    }
    // Scaled to the instruction target, because a configuration cannot always
    // stop exactly on it: what is reported is time *per guest instruction*.
    Duration::from_secs_f64(took.as_secs_f64() * insns as f64 / done as f64)
}

/// Attach the host code generator, where this build has one.
#[cfg(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
fn with_backend(disp: Dispatcher) -> Dispatcher {
    match rsemu_jit::host::Engine::new() {
        Some(engine) => disp.with_backend(engine),
        None => disp,
    }
}

#[cfg(not(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
)))]
fn with_backend(disp: Dispatcher) -> Dispatcher {
    disp
}

/// The largest number of blocks one dispatcher call is asked for.
const BLOCK_BUDGET: usize = 4096;

// ---------------------------------------------------------------------------
// The frontend and the host
// ---------------------------------------------------------------------------

struct Lifter {
    world: World,
    shape: Shape,
    smc: Smc,
    space: Arc<AddressSpace>,
}

impl Lifter {
    fn new(space: Arc<AddressSpace>, shape: Shape, smc: Smc) -> Lifter {
        Lifter {
            world: World {
                features: config().features,
                origin: Origin::Bare,
                strict_align: false,
                // This host keeps no system registers, so no `MRS` is lifted
                // for it: the workloads read none.
                mode: Mode::Unstated,
                // Nor `SCTLR_EL1`, so no stack-alignment check either.
                sp_align: false,
            },
            shape,
            smc,
            space,
        }
    }
}

impl<H: ?Sized> Frontend<H> for Lifter {
    fn epoch(&mut self) -> Epoch {
        Epoch {
            topology: self.space.generation(),
            translation: 0,
        }
    }
    fn key(&mut self) -> u64 {
        lift::key(&self.world, self.shape, self.smc)
    }
    fn pc_slot(&self) -> RegSlot {
        PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        let space = Arc::clone(&self.space);
        let mut src = |addr: u64| {
            space
                .read(addr, Width::U32, MemAttrs::DEFAULT)
                .ok()
                .map(|v| v as u32)
        };
        let lifted = lift::lift(
            &self.world,
            pc,
            &mut src,
            lift::MAX_INSNS,
            self.shape,
            self.smc,
        )?;
        Ok(Translation {
            page: pc & !rsemu_jit::PAGE_MASK,
            insns: lifted.insns,
            block: lifted.block,
        })
    }
}

/// EL1 with translation off, which is the world the ladder lifts in.
const MACHINE: Context = Context {
    level: 1,
    translating: false,
};

struct BenchHost {
    slots: [u64; SLOT_COUNT as usize],
    space: Arc<AddressSpace>,
    /// `None` runs every access through the address space, which is the
    /// baseline the TLB row is compared against.
    tlb: Option<Tlb>,
    dirty: DirtyPages,
}

impl BenchHost {
    fn new(w: &Workload, space: Arc<AddressSpace>, tlb: bool) -> BenchHost {
        let mut slots = [0u64; SLOT_COUNT as usize];
        for (n, value) in w.regs.iter().enumerate().skip(1) {
            slots[x_slot(n as u32).0 as usize] = *value;
        }
        // The one piece of `Workload::setup` the ladder's workloads use.
        slots[lift::SP.0 as usize] = STACK_TOP;
        BenchHost {
            slots,
            tlb: tlb.then(|| Tlb::new(Arc::clone(&space))),
            space,
            dirty: DirtyPages::new(),
        }
    }

    fn once(&mut self, addr: u64, width: Width, value: Option<u64>) -> MemResult<u64> {
        match (&mut self.tlb, value) {
            (Some(tlb), None) => tlb.read(
                AccessKind::Load,
                addr,
                addr,
                width,
                MACHINE,
                MemAttrs::DEFAULT,
            ),
            (Some(tlb), Some(v)) => tlb
                .write(addr, addr, width, v, MACHINE, MemAttrs::DEFAULT)
                .map(|()| 0),
            (None, None) => self.space.read(addr, width, MemAttrs::DEFAULT),
            (None, Some(v)) => self
                .space
                .write(addr, width, v, MemAttrs::DEFAULT)
                .map(|()| 0),
        }
    }

    fn access(&mut self, mem: &MemOp, addr: u64, value: Option<u64>) -> MemResult<u64> {
        let bytes = mem.size.bytes();
        if addr.is_multiple_of(bytes) {
            if value.is_some() {
                self.dirty.note(addr, bytes);
            }
            return self.once(addr, mem.size, value);
        }
        if mem.align == Align::Fault {
            return Err(rsemu_core::error::BusError::BadAccess);
        }
        match value {
            None => {
                let mut got = 0u64;
                for i in 0..bytes {
                    let byte = self.once(addr.wrapping_add(i), Width::U8, None)?;
                    got |= (byte & 0xff) << (8 * i);
                }
                Ok(got)
            }
            Some(v) => {
                self.dirty.note(addr, bytes);
                for i in 0..bytes {
                    self.once(addr.wrapping_add(i), Width::U8, Some(v >> (8 * i)))?;
                }
                Ok(0)
            }
        }
    }
}

impl IrHost for BenchHost {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        u128::from(self.slots[slot.0 as usize])
    }
    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots[slot.0 as usize] = value as u64;
    }
    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        self.access(mem, addr, None)
    }
    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        self.access(mem, addr, Some(value)).map(|_| ())
    }
    fn charge(&mut self, _ticks: u64) {}
    fn insn_start(&mut self, _mark: &InsnStart) {}
}

impl StoreLog for BenchHost {
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
        self.dirty.drain_dirty(sink);
    }
}

/// The seam the compiled column measures: the backend inlines an aligned
/// access into a mask, a compare, an add and a `mov`, out of *this* host's own
/// TLB.
///
/// `note_fast_store` is not free in the same way a charge would be: the dirty
/// log is what the dispatcher drains to invalidate a rewritten page, so a
/// benchmark that skipped it would be measuring a machine that cannot run
/// self-modifying code — and on A64 that is not hypothetical, because the
/// `memcpy` workload's store ends its own block.
impl FastMem for BenchHost {
    fn load_plan(&mut self) -> Option<MemPlan> {
        self.tlb
            .as_ref()
            .map(|tlb| tlb.plan(AccessKind::Load, MACHINE))
    }

    fn store_plan(&mut self) -> Option<MemPlan> {
        self.tlb
            .as_ref()
            .map(|tlb| tlb.plan(AccessKind::Store, MACHINE))
    }

    fn note_fast_store(&mut self, addr: u64, bytes: u64) {
        if let Some(tlb) = self.tlb.as_mut() {
            tlb.note_fast_store(addr, bytes);
        }
        self.dirty.note(addr, bytes);
    }
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

struct Args {
    insns: u64,
    reps: usize,
    /// `--only a,b`: the workloads to run. Empty means all of them.
    only: Vec<String>,
    /// `--tables ladder,quantum,core`. Empty means all of them.
    tables: Vec<String>,
    /// `--engines interp,jit,jit-host`, for the two core tables. Empty means
    /// all of them.
    engines: Vec<String>,
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Args {
        let mut out = Args {
            insns: 5_000_000,
            reps: 3,
            only: Vec::new(),
            tables: Vec::new(),
            engines: Vec::new(),
        };
        let mut args = args.peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--insns" => {
                    if let Some(v) = args.next().and_then(|v| v.parse().ok()) {
                        out.insns = v;
                    }
                }
                "--reps" => {
                    if let Some(v) = args.next().and_then(|v| v.parse().ok()) {
                        out.reps = v;
                    }
                }
                "--only" => {
                    if let Some(v) = args.next() {
                        out.only = v.split(',').map(str::to_owned).collect();
                    }
                }
                "--tables" => {
                    if let Some(v) = args.next() {
                        out.tables = v.split(',').map(str::to_owned).collect();
                    }
                }
                "--engines" => {
                    if let Some(v) = args.next() {
                        out.engines = v.split(',').map(str::to_owned).collect();
                    }
                }
                "--smoke" => out.insns = 20_000,
                _ => {}
            }
        }
        out
    }

    fn wants(&self, workload: &str) -> bool {
        self.only.is_empty() || self.only.iter().any(|w| w == workload)
    }

    fn engine(&self, name: &str) -> bool {
        self.engines.is_empty() || self.engines.iter().any(|e| e == name)
    }

    fn table(&self, name: &str) -> bool {
        self.tables.is_empty() || self.tables.iter().any(|t| t == name)
    }
}
