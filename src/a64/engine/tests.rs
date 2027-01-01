use super::*;
use crate::a64::mmu::desc;
use crate::a64::sysreg::El;
use crate::a64::{Cpu, Engine};
use alloc::format;
use alloc::vec::Vec;
use rsemu_core::space::{MonitorSlot, Perms, RamStore, Region};

/// How much RAM a test core gets, at address zero.
const RAM: u64 = 0x4_0000;

/// Where the exception vectors live in a test that installs one.
const VBAR: u64 = 0x800;

/// The offset of the "current EL with `SP_ELx`, IRQ" vector.
///
/// **`0x280`, not `0x200`.** The first four slots of the table are the
/// `SP_EL0` ones, and a core that has selected `SP_ELx` — which is the
/// reset state — uses the second four. A handler written at `0x200` is
/// the *synchronous* one, so an IRQ lands on a zeroed word, takes an
/// `UNDEFINED` exception, and reaches the handler by the wrong door with
/// `ELR_EL1` naming the vector rather than the interrupted instruction.
const IRQ_VECTOR: u64 = 0x280;

/// A counting loop whose scratch word is on a **different page** from its
/// code, so the store does not invalidate the block it is in and the cache
/// can actually warm.
///
/// Every instruction is inside the lifted subset and the back edge is a
/// direct `B`, so a trace merges it.
///
/// It sets the **flags** and moves the **stack pointer** as well as the
/// register file, and it reads both back **in a later block** — the store
/// ends the block, so the `CSEL` and the `MOV Xd, SP` after it resolve
/// their operands through `Opcode::GET_SLOT` rather than through a
/// temporary. That last part is what a mutation pass demanded: dropping
/// the flags from `advance`'s write-back survived a loop that merely
/// *set* them, because the interpreted tail of each quantum recomputed
/// them before anything looked. A value that is only ever written is a
/// value no test can miss being wrong.
const LOOP: [u32; 10] = [
    0xd282_0007, // movz x7, #0x1000     ; the scratch page
    0xd280_0025, // movz x5, #1
    0x9100_04a5, // add  x5, x5, #1      ; the loop starts here
    0xf100_0cbf, // cmp  x5, #3          ; writes all four flags
    0x9100_43ff, // add  sp, sp, #16
    0xf900_00e5, // str  x5, [x7]        ; ends the block
    0x9a87_00a9, // csel x9, x5, x7, eq  ; reads the flags out of the slot
    0x9100_03ea, // mov  x10, sp         ; reads the stack pointer likewise
    0xf940_00e6, // ldr  x6, [x7]
    0x17ff_fff9, // b    .-28
];

/// The same loop with its scratch word **inside** the code page, which is
/// the self-modifying-code fixture: every block invalidates itself.
const NEAR_LOOP: [u32; 10] = [
    0xd280_0807, // movz x7, #0x40
    0xd280_0025, // movz x5, #1
    0x9100_04a5, // add  x5, x5, #1
    0xf100_0cbf, // cmp  x5, #3
    0x9100_43ff, // add  sp, sp, #16
    0xf900_00e5, // str  x5, [x7]
    0x9a87_00a9, // csel x9, x5, x7, eq
    0x9100_03ea, // mov  x10, sp
    0xf940_00e6, // ldr  x6, [x7]
    0x17ff_fff9, // b    .-28
];

/// A core with `program` at zero and [`RAM`] bytes of RAM under it.
fn core(engine: Engine, program: &[u32]) -> Cpu {
    core_mapped(engine, program, Perms::RWX)
}

/// [`core`], with the RAM mapped on `perms` rather than on everything.
fn core_mapped(engine: Engine, program: &[u32], perms: Perms) -> Cpu {
    let ram = Arc::new(RamStore::new(RAM));
    write_words(&ram, 0, program);
    let space = AddressSpace::new("mem", 64);
    space
        .topology()
        .map_with_perms(Region::ram("ram", ram), 0, perms)
        .expect("nothing else is mapped");
    let cpu = Cpu::new(Config::cortex_a53().with_reset_vector(0)).with_engine(engine);
    cpu.attach_space(Arc::new(space));
    cpu
}

/// `words` into `store`, little-endian, starting at `at`.
fn write_words(store: &RamStore, at: u64, words: &[u32]) {
    for (i, word) in words.iter().enumerate() {
        for (j, byte) in word.to_le_bytes().iter().enumerate() {
            store
                .write_u8(at + (i * 4 + j) as u64, *byte)
                .expect("in range");
        }
    }
}

/// Run both cores on the same budgets and compare everything a guest, a
/// snapshot or a state hash can see.
fn agree_on(engine: Engine, program: &[u32], budget: u64, quanta: usize) -> (Cpu, Cpu) {
    agree_built(engine, |e| core(e, program), budget, quanta)
}

/// [`agree_on`], over a fixture that builds its own address space.
///
/// The permission cases need two mappings with different [`Perms`] rather
/// than one flat RAM, and every column [`agree_on`] compares is exactly the
/// set they care about — an instruction abort is `ESR_EL1`, `ELR_EL1`,
/// `FAR_EL1` and a PC.
fn agree_built(
    engine: Engine,
    build: impl Fn(Engine) -> Cpu,
    budget: u64,
    quanta: usize,
) -> (Cpu, Cpu) {
    let interp = build(Engine::Interp);
    let jit = build(engine);
    for n in 0..quanta {
        let a = interp.run_budget(budget);
        let b = jit.run_budget(budget);
        assert_eq!(
            a, b,
            "quantum {n}: {engine:?} and the interpreter consumed different budgets"
        );
    }
    for n in 0..31 {
        assert_eq!(
            interp.x(n),
            jit.x(n),
            "x{n} under {engine:?}: the interpreter says {:#018x}, the JIT says {:#018x}",
            interp.x(n),
            jit.x(n),
        );
    }
    assert_eq!(interp.pc(), jit.pc(), "the program counter");
    assert_eq!(interp.sp(), jit.sp(), "the stack pointer");
    assert_eq!(
        interp.sysregs().nzcv,
        jit.sysregs().nzcv,
        "PSTATE.NZCV. A compiled block must set the flags an interpreted \
             one sets, and A64 spells `CMP` as `SUBS`"
    );
    assert_eq!(
        interp.cycles(),
        jit.cycles(),
        "the cycle counter. A compiled block must charge exactly what an \
             interpreted one charges (ROADMAP.md §0)"
    );
    assert_eq!(
        interp.cycle_debt(),
        jit.cycle_debt(),
        "the carried overrun. A block that ran past the budget where an \
             instruction would not have puts the two engines on different \
             instructions for the rest of the run"
    );
    assert_eq!(interp.sysregs().esr_el1, jit.sysregs().esr_el1, "ESR_EL1");
    assert_eq!(interp.sysregs().elr_el1, jit.sysregs().elr_el1, "ELR_EL1");
    assert_eq!(interp.sysregs().far_el1, jit.sysregs().far_el1, "FAR_EL1");
    (interp, jit)
}

/// Every case runs against both JIT engines: the host code generator is a
/// third implementation of the same block, and the claim is about all three.
fn agree(program: &[u32], budget: u64, quanta: usize) -> (Cpu, Cpu) {
    let out = agree_on(Engine::Jit, program, budget, quanta);
    agree_on(Engine::JitHost, program, budget, quanta);
    out
}

/// Two instructions on an executable page, ending in a branch into the
/// *next* page — which is mapped without [`Perms::EXEC`].
///
/// The branch leaves the page, so the block ends and the refusal lands at a
/// **chained** boundary, through `Frontend::enter` and
/// `Frontend::translate` rather than through [`advance`]'s prologue.
const INTO_NX: [u32; 2] = [
    0xd282_0007, // movz x7, #0x1000
    0x1400_03ff, // b    .+0xffc          ; from 0x4 to 0x1000
];

/// What sits on the page that may not be fetched.
///
/// Every word is inside the lifted subset and none of it traps, so a lifter
/// that never asks about execute permission produces a real block out of it
/// and runs it — which is exactly the divergence.
const NX_PAGE: [u32; 3] = [
    0x9100_04a5, // add x5, x5, #1
    0x9100_04a5, // add x5, x5, #1
    0x1400_0000, // b   .
];

/// A core whose first page may be fetched and whose second may not.
///
/// Two stores and two mappings rather than one store and two permissions,
/// because permission is a property of the mapping — and this is the shape
/// a board with a data-only aperture beside its ROM actually has.
fn split_core(engine: Engine) -> Cpu {
    let code = Arc::new(RamStore::new(0x1000));
    write_words(&code, 0, &INTO_NX);
    let data = Arc::new(RamStore::new(0x1000));
    write_words(&data, 0, &NX_PAGE);
    let space = AddressSpace::new("mem", 64);
    {
        let mut topo = space.topology();
        topo.map_with_perms(Region::ram("code", code), 0, Perms::RX)
            .expect("nothing else is mapped");
        topo.map_with_perms(Region::ram("nx", data), 0x1000, Perms::RW)
            .expect("it does not overlap the code");
    }
    let cpu = Cpu::new(Config::cortex_a53().with_reset_vector(0)).with_engine(engine);
    cpu.attach_space(Arc::new(space));
    cpu
}

/// [`Perms::EXEC`] is enforced against a *translated* block, not only
/// against an interpreted fetch.
///
/// `MemAttrs::purpose` makes a fetch a fetch and `FlatLeaf::read` refuses
/// one on a mapping without [`Perms::EXEC`] — but only the interpreter's
/// fetch *is* that read. A lift reads ahead of the guest and therefore
/// reads with `MemAttrs::DEBUG`, which by design never asks for `EXEC`, and
/// [`admit`] consults the *MMU* rather than the mapping. Before
/// `jit::executable_run` this fixture ran the whole loop under the JIT
/// while the interpreter aborted on its first instruction.
///
/// The reset vector itself is on the refusing mapping here, so the refusal
/// is in [`advance`]'s prologue: the very first lift.
#[test]
fn a_mapping_without_exec_refuses_a_translated_block_too() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let (interp, jit) = agree_built(engine, |e| core_mapped(e, &LOOP, Perms::RW), 4096, 4);
        assert_ne!(
            interp.sysregs().esr_el1,
            0,
            "the interpreter never aborted, so this compared two working \
                 cores under {engine:?}"
        );
        assert_eq!(
            interp.x(5),
            0,
            "the loop body ran on a mapping that refuses a fetch"
        );
        assert_eq!(
            jit.jit_stats().expect("a jit core").blocks,
            0,
            "a block ran out of a mapping whose fetch the interpreter \
                 refuses, under {engine:?}"
        );
    }
}

/// The same claim at a **chained** boundary, which is the only way to reach
/// `Frontend::enter` and the one path [`advance`]'s prologue does not
/// cover.
#[test]
fn a_chain_into_a_non_executable_page_aborts_where_the_interpreter_does() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let (interp, jit) = agree_built(engine, split_core, 4096, 4);
        assert_ne!(
            interp.sysregs().esr_el1,
            0,
            "the interpreter never aborted under {engine:?}"
        );
        assert_eq!(
            interp.x(5),
            0,
            "the non-executable page ran under the interpreter, so the \
                 fixture is not testing what it says it is"
        );
        let stats = jit.jit_stats().expect("a jit core");
        assert!(
            stats.blocks > 0,
            "the executable page never produced a block, so nothing was \
                 chained *from* and the boundary is untested: {stats:?}"
        );
    }
}

#[test]
fn a_translated_core_and_an_interpreted_one_agree_on_every_column() {
    // The budget has to exceed a *cold* block's worst case or `admit`
    // declines every block and never learns the real one, which is the
    // shape of the guard rather than a defect: the tail of a quantum is
    // interpreted so that both engines stop on the same instruction.
    let (interp, jit) = agree(&LOOP, 4096, 8);
    assert!(interp.cycles() > 100, "the loop ran");
    let stats = jit.jit_stats().expect("a jit core");
    let fields = rsemu_core::Device::diagnostics(&jit);
    assert_eq!(fields, rsemu_core::Device::diagnostics(&jit));
    assert!(fields.contains(&rsemu_core::Diagnostic::new("jit_retired", stats.retired)));
    assert!(fields.contains(&rsemu_core::Diagnostic::new(
        "tlb_misses",
        jit.tlb_stats().1
    )));
    assert!(
        rsemu_core::Device::diagnostics(&interp)
            .iter()
            .all(|f| !f.name.starts_with("jit_"))
    );
    assert!(
        stats.blocks > 0,
        "no block ran, so this compared two interpreters"
    );
    assert!(
        stats.retired > stats.interpreted,
        "most instructions were interpreted, which is not a translated run: {stats:?}"
    );
    assert!(stats.chained > 0, "no exit was ever patched: {stats:?}");
    assert!(
        stats.retired > stats.blocks,
        "a trace retires more than one instruction per block, so a \
             `retired` that counted anything else would be below this: {stats:?}"
    );
    // The flags and the stack pointer both moved, which is what makes
    // `advance`'s write-back of them load-bearing rather than decorative.
    assert_ne!(interp.sp(), 0, "the loop moved the stack pointer");
    assert_ne!(interp.sysregs().nzcv.0, 0, "the loop set the flags");
}

#[test]
fn a_block_that_writes_its_own_page_invalidates_its_translation() {
    // Both JIT engines, and separately: under `jit-host` the store is
    // **inlined**, so it reaches the block cache through
    // `Exec::note_fast_store` rather than through `IrHost::store`, and a
    // mutation pass found that path could stop reporting without anything
    // noticing while the portable one still did.
    for engine in [Engine::Jit, Engine::JitHost] {
        let (_, jit) = agree_on(engine, &NEAR_LOOP, 4096, 8);
        let stats = jit.jit_stats().expect("a jit core");
        // Proportional rather than merely non-zero: under `jit-host` all
        // but a handful of these stores are **inlined**, so a
        // `note_fast_store` that stopped reporting its page would still
        // leave the one or two that took the call — and `smc > 0` would
        // hold while the mechanism was dead. A mutation pass found exactly
        // that.
        assert!(
            stats.smc * 2 > stats.blocks,
            "a store into the block's own page invalidated almost no \
                 translation under {engine:?}: {stats:?}"
        );
    }
    let (_, jit) = agree(&NEAR_LOOP, 4096, 8);
    let stats = jit.jit_stats().expect("a jit core");
    // Correctness — the two engines agreeing — is what `agree` asserted.
    // This is the *mechanism*: without the store log reaching the block
    // cache the two would still agree here, because these bytes are data
    // rather than instructions, and the check would quietly test nothing.
    assert!(
        stats.smc > 0,
        "a store into the block's own page invalidated no translation: {stats:?}"
    );
    assert!(stats.translated > stats.smc / 2, "{stats:?}");
}

#[test]
fn the_two_engines_agree_over_budgets_no_block_fits_in() {
    // Three ticks is less than any block of this program charges, so
    // every block leaves at its first boundary — and the run must still
    // consume exactly what an interpreted core consumes, and stop on the
    // same instruction.
    agree(&LOOP, 3, 40);
}

#[test]
fn a_quantum_too_small_for_a_whole_block_still_retires_inside_one() {
    // The defect [`IrHost::spent`] closes, in one assertion, and the whole
    // reason this core adopted the seam.
    //
    // 2 594 ticks is half of what a cold block used to be *guessed* to
    // cost — sixty-four instructions of a pair access, split into bytes,
    // each byte walking four levels — and every quantum on
    // `machines/arm64-virt.machine` ends in a stretch below it. The old
    // guard declined every block there, the interpreter took one
    // instruction, and the PC after it was in the middle of a block and so
    // was uncosted too, so the tail never recovered: **`retired` here was
    // zero**, and over half of every real quantum was interpreted an
    // instruction at a time.
    //
    // Now the block runs and leaves at the boundary the allowance runs
    // out on, so a short quantum retires in blocks like a long one.
    let (interp, jit) = agree(&LOOP, 2_594, 40);
    assert!(interp.cycles() > 100, "the loop ran");
    let stats = jit.jit_stats().expect("a jit core");
    assert!(
        stats.retired > 8 * stats.interpreted,
        "a budget smaller than a whole block sent the run to the \
             interpreter: {stats:?}"
    );
}

/// An arithmetic loop that touches no memory at all.
///
/// Every instruction charges exactly one tick — its own fetch — so a
/// budget sweep over this program lands the seam's boundary on a different
/// instruction at every budget, with no access cost to blur it. On a
/// program *with* accesses the accesses dominate and most budgets land in
/// the same place.
const ALU_LOOP: [u32; 5] = [
    0x9100_04a5, // add  x5, x5, #1
    0x8b05_00c6, // add  x6, x6, x5
    0xca05_0108, // eor  x8, x8, x5
    0xcb06_00e7, // sub  x7, x7, x6
    0x17ff_fffc, // b    .-16
];

#[test]
fn a_block_that_only_computes_leaves_on_the_interpreters_instruction() {
    // Swept across every budget, because the failure is not "wrong answer"
    // but "stopped one instruction later than the interpreter would" —
    // which shows in `cycles` and `cycle_debt` and in nothing else. One
    // tick per instruction here, so every one of these budgets stops the
    // block at a different boundary.
    for budget in 1..=64u64 {
        agree_on(Engine::Jit, &ALU_LOOP, budget, 12);
    }
    // Above a trace's own bound — this loop unrolls to `MAX_INSNS`, so its
    // block charges 64 ticks and nothing else — so that whole blocks run
    // too.
    let (_, jit) = agree_on(Engine::Jit, &ALU_LOOP, 256, 40);
    let stats = jit.jit_stats().expect("a jit core");
    assert!(stats.retired > stats.interpreted, "no block ran: {stats:?}");
}

#[test]
fn a_paged_core_reaches_the_interpreter_for_an_unliftable_pc_without_lifting() {
    // [`Subset`]'s negative answer, under a paged MMU — the world where
    // the table used to hold a *tick bound* and where the sentinel for
    // "nothing here" collided with what an empty block honestly bounds at
    // (four, the entry walk). A guard that recorded the one as the other
    // admitted the `mrs`, reached the dispatcher, lifted nothing and
    // interpreted anyway, every time round the loop, with every column
    // still agreeing; a mutation pass found exactly that. Recording a
    // boolean makes the collision unrepresentable.
    // Back to the `mrs` every iteration, so the sentinel is met again and
    // again rather than once — and `0xd538_0000`, a real `MRS`, because
    // an encoding that names no system register is UNDEFINED and would
    // send the core round a vector table instead of round this loop.
    let program = [
        0xd538_0000, // mrs x0, midr_el1   ; outside the subset
        0x9100_0421, // add x1, x1, #1
        0x9100_0442, // add x2, x2, #1
        0x17ff_fffd, // b   .-12
    ];
    let interp = core(Engine::Interp, &program);
    let jit = core(Engine::Jit, &program);
    enable_mmu(&interp);
    enable_mmu(&jit);
    for _ in 0..40 {
        assert_eq!(interp.run_budget(128), jit.run_budget(128));
    }
    for n in 0..31 {
        assert_eq!(interp.x(n), jit.x(n), "x{n}");
    }
    assert_eq!(interp.cycles(), jit.cycles(), "the cycle counter");
    let stats = jit.jit_stats().expect("a jit core");
    assert!(stats.interpreted > 8, "the `mrs` came round: {stats:?}");
    assert!(
        stats.blocks > 8,
        "no block ran, so nothing here is about the sentinel: {stats:?}"
    );
    assert!(
        stats.translated <= 8,
        "the `mrs` cost a fresh translation every time it came round: \
             {stats:?}"
    );
}

/// Warm a core, snapshot it, rewrite an instruction under it, restore, and
/// carry on — which is what a debugger does to publish a patch and what a
/// rewind does every time.
///
/// `ROADMAP.md` §4.5: derived state is never serialized and is always
/// invalidated. A block cache is derived state by that definition, and a
/// `load` replaces the memory a block was lifted from — so a core that
/// kept its blocks runs instructions the snapshot does not contain, and
/// nothing else notices, because `jit::dispatch`'s invalidation watches
/// *guest stores* and a restore is not one. Measured before the fix: a
/// patched instruction in a hot loop still ran stale 107 times out of
/// 66 667 iterations.
fn patch_across(engine: Engine, restore: bool) -> (Cpu, Cpu) {
    use super::super::CLASS;
    use rsemu_core::device::{Device, ResetKind};
    use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};
    // Named rather than inherited: the test module compiles in a
    // `no_std` build too, where the prelude has no `Vec`.
    use alloc::vec::Vec;

    let interp = core(Engine::Interp, &LOOP);
    let jit = core(engine, &LOOP);
    // Warm: by now the loop is lifted, compiled and chained.
    for _ in 0..8 {
        assert_eq!(interp.run_budget(4096), jit.run_budget(4096));
    }
    assert!(
        jit.jit_stats().expect("a jit core").retired > 100,
        "the loop never warmed up under {engine:?}"
    );
    let mut saved: Vec<Vec<u8>> = Vec::new();
    for cpu in [&interp, &jit] {
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name).expect("one device");
        let mut w = StateWriter::new(shape);
        {
            let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version).expect("a chunk");
            cpu.save(&mut chunk).expect("the core saves");
        }
        saved.push(w.to_vec().expect("a snapshot"));
        // `add x5, x5, #1` becomes `add x5, x5, #2`, in the page the warm
        // blocks were lifted from.
        let space = cpu.space().expect("the core has its space");
        space
            .write(8, Width::U32, 0x9100_08a5, MemAttrs::DEFAULT)
            .expect("in RAM");
    }
    for (bytes, cpu) in saved.iter().zip([&interp, &jit]) {
        if restore {
            let reader = StateReader::new(bytes).expect("a reader");
            let chunk = reader
                .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
                .expect("the chunk");
            let mut cr = chunk.reader();
            cpu.load(&mut cr).expect("the core loads");
            cr.end().expect("the whole chunk");
        } else {
            cpu.reset(ResetKind::Warm);
        }
    }
    for _ in 0..8 {
        assert_eq!(
            interp.run_budget(4096),
            jit.run_budget(4096),
            "the two engines consumed different amounts after the patch"
        );
    }
    (interp, jit)
}

#[test]
fn a_snapshot_restore_throws_the_block_cache_away() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let (interp, jit) = patch_across(engine, true);
        for n in 0..31 {
            assert_eq!(
                interp.x(n),
                jit.x(n),
                "x{n} under {engine:?}: a block lifted before the restore \
                     ran afterwards"
            );
        }
        assert_eq!(interp.cycles(), jit.cycles(), "the cycle counter");
        assert_ne!(interp.x(5), 0, "the patched loop ran at all");
    }
}

#[test]
fn a_reset_throws_the_block_cache_away_too() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let (interp, jit) = patch_across(engine, false);
        for n in 0..31 {
            assert_eq!(
                interp.x(n),
                jit.x(n),
                "x{n} under {engine:?}: a block lifted before the reset \
                     ran afterwards"
            );
        }
        assert_eq!(interp.cycles(), jit.cycles(), "the cycle counter");
        assert_ne!(interp.x(5), 0, "the patched loop ran at all");
    }
}

/// A one-register block that pulses this core's reset pin when it is
/// written: a board's power controller taking its reset command
/// (`wire pwr.reset -> cpu.reset` on `arm64-virt`).
#[derive(Debug)]
struct ResetOnWrite {
    cpu: rsemu_core::sync::Mutex<alloc::sync::Weak<Cpu>>,
}

impl rsemu_core::space::MemOps for ResetOnWrite {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], attrs: MemAttrs) -> MemResult {
        if attrs.debug {
            return Ok(());
        }
        // Cloned out, so the pin is driven with this device's lock
        // released.
        let cpu = self.cpu.lock().upgrade();
        if let Some(cpu) = cpu {
            cpu.request_reset();
        }
        Ok(())
    }
}

/// Where [`RESETTER`]'s second store lands if it runs.
const RESET_MARK: u64 = 0x400;

/// A store that resets the core, with a store into RAM behind it that a
/// reset core never makes. RAM is what survives the reset to say so.
const RESETTER: [u32; 6] = [
    0xd2a0_0087, // movz x7, #0x4, lsl #16 ; the device, just past the RAM
    0xd280_8006, // movz x6, #0x400
    0xd280_003c, // movz x28, #1
    0xf900_00fc, // str  x28, [x7]         ; pulses reset
    0xf900_00dc, // str  x28, [x6]         ; must not run
    0x1400_0000, // b    .
];

/// [`RESETTER`] at zero with [`ResetOnWrite`] mapped just past the RAM.
fn resetting_core(engine: Engine) -> (Arc<Cpu>, Arc<RamStore>) {
    let ram = Arc::new(RamStore::new(RAM));
    write_words(&ram, 0, &RESETTER);
    let dev = Arc::new(ResetOnWrite {
        cpu: rsemu_core::sync::Mutex::with_rank(
            rsemu_core::sync::LockRank::LEAF,
            alloc::sync::Weak::new(),
        ),
    });
    let space = AddressSpace::new("mem", 64);
    {
        let mut topo = space.topology();
        topo.map_with_perms(Region::ram("ram", Arc::clone(&ram)), 0, Perms::RWX)
            .expect("nothing else is mapped");
        topo.map(
            Region::io(
                "resetter",
                0x1000,
                Arc::clone(&dev) as Arc<dyn rsemu_core::space::MemOps>,
            ),
            RAM,
        )
        .expect("it does not overlap the RAM");
    }
    let cpu = Arc::new(Cpu::new(Config::cortex_a53().with_reset_vector(0)).with_engine(engine));
    cpu.attach_space(Arc::new(space));
    *dev.cpu.lock() = Arc::downgrade(&cpu);
    (cpu, ram)
}

/// The reset latch is the interpreter's to fold in before every
/// instruction, and a translated run folds it in once, before the chain.
/// A store that pulses the pin therefore has to end the run at its own
/// boundary, or the rest of the chain executes on a core that was reset
/// before it.
#[test]
fn a_store_that_resets_the_core_is_taken_where_the_interpreter_takes_it() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let (interp, interp_ram) = resetting_core(Engine::Interp);
        let (jit, jit_ram) = resetting_core(engine);
        for n in 0..8 {
            let a = interp.run_budget(1000);
            let b = jit.run_budget(1000);
            assert_eq!(a, b, "quantum {n}: different budgets under {engine:?}");
            assert_eq!(interp.pc(), jit.pc(), "pc, quantum {n} under {engine:?}");
            assert_eq!(
                interp.cycles(),
                jit.cycles(),
                "cycles, quantum {n} under {engine:?}"
            );
        }
        assert_eq!(
            interp_ram.read_u8(RESET_MARK).expect("in range"),
            0,
            "the fixture: the interpreter resets before the second store"
        );
        assert_eq!(
            jit_ram.read_u8(RESET_MARK).expect("in range"),
            0,
            "{engine:?} ran the store behind the one that reset the core"
        );
    }
}

#[test]
fn the_timer_levels_are_published_when_a_quantum_ends_in_a_block() {
    // `advance`'s "once per call, whatever the call did" line, which was
    // unreachable while the budget guard existed: a quantum's tail was
    // always interpreted, and `Exec::step` publishes on the way past. The
    // seam makes a run that is nothing but blocks possible, so the line is
    // now the only thing that raises a timer interrupt such a run reaches.
    //
    // The comparator is set behind the counter, so the level is high the
    // moment any tick is charged; the loop touches no memory, so the whole
    // quantum is one chain of blocks and `Exec::step` is never called.
    let jit = core(Engine::Jit, &ALU_LOOP);
    // Routed out of the core, which is what a board with a GIC does and
    // what makes `publish_timer_levels` do anything at all.
    jit.lines.route_timer(Lines::TIMER_PHYS);
    let mut regs = jit.sysregs();
    // Enabled, unmasked, and a comparator the counter is already past.
    regs.cntp_ctl = 1;
    regs.cntp_cval = 1;
    jit.set_sysregs(regs);
    assert_eq!(jit.lines.timer_level(), 0, "nothing published yet");
    jit.run_budget(4096);
    let stats = jit.jit_stats().expect("a jit core");
    assert_eq!(
        stats.interpreted, 0,
        "the quantum reached the interpreter, so this proves nothing: \
             {stats:?}"
    );
    assert_eq!(
        jit.lines.timer_level(),
        Lines::TIMER_PHYS,
        "a run made entirely of blocks never published the timer level"
    );
}

#[test]
fn clearing_the_subset_table_forgets_every_answer_at_once() {
    // The invalidation is a counter rather than a sweep, because a guest
    // store into a page a translation came from clears the whole table and
    // a Linux boot does that thousands of times. A counter that did not
    // advance would keep serving *negative* answers for instructions that
    // have been overwritten, which is exactly the answer an overwrite can
    // invalidate.
    let mut subset = Subset::new();
    subset.put(0x1000, 7, false);
    assert_eq!(subset.get(0x1000, 7), Some(false));
    assert_eq!(subset.get(0x1000, 8), None, "the key is part of the answer");
    subset.clear();
    assert_eq!(
        subset.get(0x1000, 7),
        None,
        "a cleared table answers nothing"
    );
    subset.put(0x1000, 7, true);
    assert_eq!(subset.get(0x1000, 7), Some(true), "and can be filled again");
}

#[test]
fn an_instruction_outside_the_subset_is_interpreted_without_a_wasted_lift() {
    // `mrs x0, midr_el1` is outside the subset; [`Subset`] remembers that
    // so the next pass reaches the interpreter directly.
    //
    // **0xd538_0000, not 0xd530_0000**, which is what this test used to
    // say. The latter names no allocated system register, so it is
    // UNDEFINED rather than merely unlifted: it trapped, and with
    // `VBAR_EL1` at zero the core spent the whole run going round an
    // exception vector full of zero words. The two engines agreed about
    // that perfectly, and the test passed while exercising none of what it
    // names.
    let program = [0xd538_0000, 0xd280_0025, 0x17ff_fffe];
    let (_, jit) = agree(&program, 4096, 4);
    // *Without a wasted lift*, which is the half of the sentence no
    // comparison can assert: admitting a PC known to hold nothing still
    // reaches the right answer, through a dispatcher round trip and a
    // fresh `lift` that fails at its first instruction — every time round
    // the loop. A mutation pass that ignored the negative answer left this
    // test green, so what is asserted is the count rather than the
    // outcome.
    let stats = jit.jit_stats().expect("a jit core");
    assert!(
        stats.interpreted > 4,
        "the `mrs` was reached more than once: {stats:?}"
    );
    assert!(
        stats.translated <= 4,
        "the `mrs` cost a fresh translation every time it came round: \
             {stats:?}"
    );
}

#[test]
fn the_two_engines_agree_at_every_budget_across_the_seam() {
    // Where a quantum ends, swept rather than sampled.
    //
    // [`IrHost::spent`] puts that boundary at a *guest instruction*, so it
    // is a different instruction for every budget and there is no cliff to
    // sample near. The assertion that matters is therefore not "some small
    // budget works" but "every budget works" — and the columns `agree_on`
    // compares include `cycle_debt`, the carried overrun, which is exactly
    // what a block that left one instruction late would move.
    for budget in 1..=96u64 {
        agree_on(Engine::Jit, &LOOP, budget, 12);
    }
    // The host code generator over the same sweep, sampled coarsely
    // because it compiles every distinct block and the cliff is the same
    // one.
    for budget in (1..=96u64).step_by(3) {
        agree_on(Engine::JitHost, &LOOP, budget, 12);
    }
}

#[test]
fn a_paged_core_agrees_at_every_budget_across_the_seam_too() {
    // The paged world charges a four-level walk in front of every fetch
    // and every access, so the same budget buys a fifth of the
    // instructions — a different boundary at every budget again, and it is
    // the world a real guest runs in.
    for budget in (1..=256u64).step_by(5) {
        let interp = core(Engine::Interp, &LOOP);
        let jit = core(Engine::Jit, &LOOP);
        enable_mmu(&interp);
        enable_mmu(&jit);
        for n in 0..12 {
            assert_eq!(
                interp.run_budget(budget),
                jit.run_budget(budget),
                "budget {budget}, quantum {n}: the two engines consumed \
                     different amounts"
            );
        }
        assert_eq!(
            interp.pc(),
            jit.pc(),
            "budget {budget}: the program counter"
        );
        assert_eq!(
            interp.cycles(),
            jit.cycles(),
            "budget {budget}: the cycle counter"
        );
        assert_eq!(
            interp.cycle_debt(),
            jit.cycle_debt(),
            "budget {budget}: the carried overrun"
        );
        for n in 0..31 {
            assert_eq!(interp.x(n), jit.x(n), "budget {budget}: x{n}");
        }
    }
}

/// Turn a core's MMU on over a three-level hierarchy that identity-maps
/// the first two mebibytes as a block.
///
/// Bare mode makes `Exec::translate_fetch` the identity, so **every**
/// paging rule this engine has is untested without this: the walk it
/// charges at each block boundary, `key_origin` putting a physical page in
/// the cache key, and the trap a failed entry fetch delivers. A mutation
/// pass found all three survived a bare-mode-only suite.
fn enable_mmu(cpu: &Cpu) {
    const L1: u64 = 0x2_0000;
    const L2: u64 = 0x2_1000;
    let space = cpu.space().expect("the core has its space");
    let put = |addr: u64, value: u64| {
        space
            .write(addr, Width::U64, value, MemAttrs::DEFAULT)
            .expect("inside RAM");
    };
    const L3: u64 = 0x2_2000;
    put(L1, L2 | desc::VALID | desc::TABLE);
    // A 2 MiB identity block at level 2, which covers all of this RAM.
    put(L2, desc::VALID | desc::AF);
    // Level-2 entry 1: a table, so that virtual `RO_PAGE` can be a
    // **read-only** 4 KiB page over physical 0x3_0000. `AP[2]` — bit 7 —
    // is what makes it read-only at both levels.
    put(L2 + 8, L3 | desc::VALID | desc::TABLE);
    put(
        L3,
        0x3_0000 | desc::VALID | desc::TABLE | desc::AF | (2 << desc::AP_SHIFT),
    );
    // Level-3 entry 1: virtual `MOVED_PAGE`, writable, over physical
    // 0x3_1000 — the page `a_remapping_after_a_tlbi_is_seen_by_a_compiled_load`
    // moves out from under a cached translation.
    put(L3 + 8, 0x3_1000 | desc::VALID | desc::TABLE | desc::AF);
    let mut sys = cpu.sysregs();
    sys.ttbr0 = L1;
    // T0SZ = T1SZ = 25 (39-bit halves), TG1 = 0b10 (the 4 KiB granule).
    sys.tcr = 25 | (25 << 16) | (0b10 << 30);
    sys.sctlr |= sctlr::M;
    cpu.set_sysregs(sys);
}

/// A block sets the flags and the stack pointer and then the core stalls,
/// so what a snapshot sees is what the **write-back** left rather than
/// what an interpreted tail recomputed.
///
/// The loops above cannot make this claim and a mutation pass proved it:
/// dropping `PSTATE.NZCV` from `advance`'s write-back survived both of
/// them, because the tail of every quantum is interpreted and a loop runs
/// its `CMP` again before anything looks. Here nothing runs again — `WFI`
/// stalls the core and every later step charges a tick and changes
/// nothing — so the last write of each column is the one under test.
const SETTLE: [u32; 4] = [
    0xd280_0025, // movz x5, #1
    0xf100_0cbf, // cmp  x5, #3          ; N set, Z C V clear
    0x9100_43ff, // add  sp, sp, #16
    0xd503_207f, // wfi
];

#[test]
fn a_block_publishes_every_column_it_changed_before_the_core_settles() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &SETTLE);
        let jit = core(engine, &SETTLE);
        for _ in 0..4 {
            interp.run_budget(4096);
            jit.run_budget(4096);
        }
        assert!(interp.is_waiting(), "the core reached the `wfi`");
        assert_eq!(
            interp.sysregs().nzcv,
            jit.sysregs().nzcv,
            "PSTATE.NZCV under {engine:?}: a block set the flags and \
                 nothing ran again to set them a second time"
        );
        assert_ne!(interp.sysregs().nzcv.0, 0, "the compare set something");
        assert_eq!(interp.sp(), jit.sp(), "sp under {engine:?}");
        assert_eq!(interp.sp(), 16, "the stack pointer moved once");
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        assert!(
            jit.jit_stats().expect("a jit core").blocks > 0,
            "no block ran under {engine:?}"
        );
    }
}

#[test]
fn a_store_the_interpreter_made_invalidates_a_translation_too() {
    // `STLR` is outside the lifted subset, so this store is executed by
    // the interpreter and reported through `Exec::wrote` rather than
    // through `StoreLog` — a **different** drain, on a path the block
    // path never takes. A mutation pass found that switching it off left
    // every test passing, because nothing else in the tree ever made an
    // interpreted store into a page a translation had come from.
    let program = [
        0xd280_0807, // movz x7, #0x40      ; inside this code page
        0xd280_0025, // movz x5, #1
        0x9100_04a5, // add  x5, x5, #1     ; the loop starts here
        0xc89f_fce5, // stlr x5, [x7]       ; interpreted, into our own page
        0xf940_00e6, // ldr  x6, [x7]
        0x17ff_fffd, // b    .-12
    ];
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        for n in 0..8 {
            assert_eq!(
                interp.run_budget(4096),
                jit.run_budget(4096),
                "quantum {n} under {engine:?}"
            );
        }
        for n in 0..31 {
            assert_eq!(interp.x(n), jit.x(n), "x{n} under {engine:?}");
        }
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        let stats = jit.jit_stats().expect("a jit core");
        assert!(stats.blocks > 0, "no block ran under {engine:?}");
        assert!(
            stats.interpreted > 0,
            "the `stlr` was never interpreted under {engine:?}"
        );
        assert!(
            stats.smc_interpreted > 0,
            "the interpreted store invalidated no translation under \
                 {engine:?}: {stats:?}"
        );
        assert_eq!(
            stats.smc, 0,
            "no block in this program stores, so the other drain must be \
                 idle: {stats:?}"
        );
    }
}

#[test]
fn an_unaligned_pc_aborts_the_same_way_in_both_engines() {
    // The entry fetch is the *fetch* path, alignment check included: a
    // translated core that resolved a PC without asking would lift a block
    // from a misaligned address instead of raising. `Exec::fetch` raises
    // `PC_ALIGN` before it translates anything, and so does
    // `Exec::translate_fetch`.
    // The bytes at offset 2 spell a `NOP`, deliberately: a translated core
    // that skipped the check would **lift and run** one rather than
    // raising, and a program whose misaligned bytes happened not to decode
    // would hide that behind an ordinary `Stop::Unsupported`. A mutation
    // pass found exactly that hiding place.
    let program = [0x201f_0000u32, 0x0000_d503, 0x1400_0000];
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
            cpu.set_pc(2);
        }
        for n in 0..2 {
            assert_eq!(
                interp.run_budget(4096),
                jit.run_budget(4096),
                "quantum {n} under {engine:?}"
            );
        }
        assert_eq!(
            interp.sysregs().esr_el1,
            jit.sysregs().esr_el1,
            "ESR_EL1 under {engine:?}"
        );
        assert_eq!(interp.sysregs().far_el1, 2, "the faulting address");
        assert_eq!(interp.sysregs().far_el1, jit.sysregs().far_el1);
        assert_eq!(interp.pc(), jit.pc(), "the pc under {engine:?}");
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
    }
}

#[test]
fn a_chain_into_a_misaligned_pc_aborts_where_the_interpreter_does() {
    // The same check at a **chained** boundary: a `BR` to an address two
    // bytes into a word has to raise `PC_ALIGN` there, and has to cost the
    // run what it costs an interpreted core. The second half is what this
    // found: the fetch charges nothing, `Exec::step` reports such a step
    // as one tick, and a chain that ended in one reported only the ticks
    // of the blocks before it — see `deliver`.
    //
    // As above, the bytes at the misaligned address spell a `NOP`, so a
    // core that skipped the check would run one instead of faulting.
    let mut program = [0xd503_201fu32; 10]; // nop
    program[0] = 0xd280_0441; // movz x1, #0x22
    program[1] = 0x9100_04a5; // add  x5, x5, #1
    program[2] = 0xd61f_0020; // br   x1
    program[8] = 0x201f_0000; // 0x20: the low half of a NOP, two bytes up
    program[9] = 0x0000_d503; // 0x24: and its high half
    for paged in [false, true] {
        for engine in [Engine::Jit, Engine::JitHost] {
            let interp = core(Engine::Interp, &program);
            let jit = core(engine, &program);
            for cpu in [&interp, &jit] {
                if paged {
                    enable_mmu(cpu);
                }
                let mut sys = cpu.sysregs();
                sys.vbar_el1 = VBAR;
                cpu.set_sysregs(sys);
                // `b .` at the synchronous vector, so the syndrome the
                // fault left is still there when the run ends.
                cpu.space()
                    .expect("the core has its space")
                    .write(VBAR + 0x200, Width::U32, 0x1400_0000, MemAttrs::DEFAULT)
                    .expect("inside RAM");
            }
            for n in 0..2 {
                assert_eq!(
                    interp.run_budget(4096),
                    jit.run_budget(4096),
                    "quantum {n} under {engine:?}, paged {paged}"
                );
            }
            assert_eq!(
                interp.sysregs().esr_el1 >> 26,
                crate::a64::sysreg::ec::PC_ALIGN,
                "the interpreter took a PC alignment fault, paged {paged}"
            );
            assert_eq!(interp.sysregs().far_el1, 0x22, "the faulting address");
            assert_eq!(interp.x(5), 1, "the block before the branch ran once");
            for (what, a, b) in [
                ("ESR_EL1", interp.sysregs().esr_el1, jit.sysregs().esr_el1),
                ("FAR_EL1", interp.sysregs().far_el1, jit.sysregs().far_el1),
                ("ELR_EL1", interp.sysregs().elr_el1, jit.sysregs().elr_el1),
                ("x5", interp.x(5), jit.x(5)),
                ("the pc", interp.pc(), jit.pc()),
                ("cycles", interp.cycles(), jit.cycles()),
            ] {
                assert_eq!(a, b, "{what} under {engine:?}, paged {paged}");
            }
        }
    }
}

#[test]
fn an_entry_fetch_that_faults_is_charged_exactly_once() {
    // The walk `admit` made is the one the trap is delivered from: asking
    // the interpreter to fetch again would walk again, and the two engines
    // would then disagree about the cycle counter by one walk. That is the
    // four ticks of drift the RISC-V engine records having found on a
    // cached corpus, and this is the case that would produce it.
    //
    // **One `advance` each, not a quantum.** `run_budget` stops as soon as
    // the budget is spent, so it equalises the tick total by construction
    // and a double charge disappears into where the run stops rather than
    // into the counter. `Cpu::run(1)` performs exactly one step and
    // reports what it cost, which is the number under test. A mutation
    // pass found this test could not fail until it was written this way.
    let program = [0x1410_0000u32]; // b .+4 MiB, out of the mapped block
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        enable_mmu(&interp);
        enable_mmu(&jit);
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
            cpu.set_pc(0x40_0000);
        }
        let want = interp.run(1);
        let got = jit.run(1);
        assert_eq!(
            want, got,
            "one faulting entry fetch cost {want} ticks interpreted and \
                 {got} translated, under {engine:?}"
        );
        assert!(want > 1, "the walk was charged at all: {want}");
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        assert_ne!(interp.sysregs().esr_el1, 0, "the fetch faulted");
        assert_eq!(
            interp.sysregs().esr_el1,
            jit.sysregs().esr_el1,
            "ESR_EL1 under {engine:?}"
        );
        assert_eq!(interp.sysregs().far_el1, jit.sysregs().far_el1, "FAR_EL1");
        assert_eq!(interp.pc(), jit.pc(), "the pc under {engine:?}");
    }
}

/// Whether this build has a host code generator, which is the only thing
/// that inlines an access.
const HOST_BACKEND: bool = cfg!(any(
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

/// The virtual page `enable_mmu` maps read-only.
const RO_PAGE: u64 = 0x20_0000;

/// The virtual page `enable_mmu` maps writably, and that a test remaps.
const MOVED_PAGE: u64 = 0x20_1000;

#[test]
fn a_compiled_store_to_a_read_only_page_faults() {
    // The **load** set and the **store** set are not interchangeable, and
    // this is the case that says so: a load fills the load set for this
    // page, and a store served through that entry would write a page the
    // walk refuses. A store entry exists only because a walk *for a store*
    // succeeded, which is what checked `AP[2]`.
    //
    // Reached from a block, not from the interpreter: the load and the
    // store are both in the lifted subset, and the store is compiled and
    // would be inlined if its plan were the wrong one.
    let program = [
        0xd2a0_0407, // movz x7, #0x20, lsl #16   ; the read-only page
        0xf940_00e5, // ldr  x5, [x7]             ; fills the load set
        0xf900_00e5, // str  x5, [x7]             ; must fault
        0x1400_0000, // b    .
    ];
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        enable_mmu(&interp);
        enable_mmu(&jit);
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
        }
        for n in 0..3 {
            assert_eq!(
                interp.run_budget(8192),
                jit.run_budget(8192),
                "quantum {n} under {engine:?}"
            );
        }
        assert_ne!(interp.sysregs().esr_el1, 0, "the store faulted");
        assert_eq!(
            interp.sysregs().far_el1,
            RO_PAGE,
            "the faulting address is the read-only page"
        );
        assert_eq!(
            interp.sysregs().esr_el1,
            jit.sysregs().esr_el1,
            "ESR_EL1 under {engine:?}: a compiled store went through a \
                 page the walk refuses"
        );
        assert_eq!(interp.sysregs().far_el1, jit.sysregs().far_el1, "FAR_EL1");
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        // and the page really is untouched in both.
        for cpu in [&interp, &jit] {
            let space = cpu.space().expect("the core has its space");
            assert_eq!(
                space
                    .read(0x3_0000, Width::U64, MemAttrs::DEFAULT)
                    .expect("mapped"),
                0,
                "a refused store wrote the page anyway, under {engine:?}"
            );
        }
    }
}

/// The `exc` channel counts a trap a **block** raised exactly as it
/// counts the interpreter's: the store fault reaches the guest through
/// `deliver`, which funnels into `Exec::enter_exception` like
/// `Exec::step` does, and nothing on the translated path counts twice.
#[test]
fn a_fault_from_a_block_is_counted_like_an_interpreted_one() {
    use rsemu_core::device::Device as _;
    let _exc = rsemu_core::trace::counting_exceptions();
    let program = [
        0xd2a0_0407, // movz x7, #0x20, lsl #16   ; the read-only page
        0xf940_00e5, // ldr  x5, [x7]
        0xf900_00e5, // str  x5, [x7]             ; faults, from a block
        0x1400_0000, // b    .
    ];
    let rows = |cpu: &Cpu| -> alloc::vec::Vec<_> {
        cpu.exceptions()
            .expect("an AArch64 core counts")
            .into_iter()
            .map(|r| (r.name, r.asynchronous, r.count))
            .collect()
    };
    for engine in [Engine::Interp, Engine::Jit, Engine::JitHost] {
        let cpu = core(engine, &program);
        enable_mmu(&cpu);
        let mut sys = cpu.sysregs();
        sys.vbar_el1 = VBAR;
        cpu.set_sysregs(sys);
        // "Current EL with SP_ELx, synchronous": a handler that stops,
        // so the one fault is the only exception the run takes.
        let space = cpu.space().expect("the core has its space");
        space
            .write(VBAR + 0x200, Width::U32, 0x1400_0000, MemAttrs::DEFAULT)
            .expect("inside RAM");
        for _ in 0..3 {
            cpu.run_budget(8192);
        }
        assert_eq!(cpu.pc(), VBAR + 0x200, "parked in the handler, {engine:?}");
        if engine != Engine::Interp {
            assert!(
                cpu.jit_stats().expect("a jit core").blocks > 0,
                "nothing was translated, so the block path is untested"
            );
        }
        let got = rows(&cpu);
        if cfg!(feature = "trace") {
            assert_eq!(
                got,
                [("data-abort-same".into(), false, 1)],
                "under {engine:?}"
            );
        } else {
            assert!(got.is_empty(), "no counters compiled in");
        }
    }
}

#[test]
fn a_remapping_after_a_tlbi_is_seen_by_a_compiled_load() {
    // The shadow's stamp is `SysRegs::translation_gen`, which is what a
    // `TLBI` and every write to `TTBR0_EL1`, `TTBR1_EL1`, `TCR_EL1` and
    // `SCTLR_EL1` bump — and it is the *only* thing standing between a
    // compiled load and a page the guest has since moved. A mutation pass
    // found that a fill which stamped zero instead survived everything
    // else in this file, because nothing else ever remapped a page under a
    // cached translation.
    let program = [
        0xd282_0007, // movz x7, #0x1000
        0xf2a0_0407, // movk x7, #0x20, lsl #16   ; x7 = MOVED_PAGE
        0xf940_00e5, // ldr  x5, [x7]
        0x17ff_ffff, // b    .-4                  ; so the load repeats
    ];
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        for cpu in [&interp, &jit] {
            enable_mmu(cpu);
            let space = cpu.space().expect("the core has its space");
            space
                .write(0x3_1000, Width::U64, 0x1111, MemAttrs::DEFAULT)
                .expect("inside RAM");
            space
                .write(0x3_2000, Width::U64, 0x2222, MemAttrs::DEFAULT)
                .expect("inside RAM");
        }
        for _ in 0..4 {
            interp.run_budget(8192);
            jit.run_budget(8192);
        }
        assert_eq!(interp.x(7), MOVED_PAGE, "the program addressed the page");
        assert_eq!(interp.x(5), 0x1111, "the first mapping was read");
        assert_eq!(interp.x(5), jit.x(5), "x5 under {engine:?}");

        // Move the page and invalidate, exactly as a `TLBI` does: the
        // generation is the whole of the invalidation here.
        for cpu in [&interp, &jit] {
            let space = cpu.space().expect("the core has its space");
            space
                .write(
                    0x2_2000 + 8,
                    Width::U64,
                    0x3_2000 | desc::VALID | desc::TABLE | desc::AF,
                    MemAttrs::DEFAULT,
                )
                .expect("inside RAM");
            let mut sys = cpu.sysregs();
            sys.translation_gen = sys.translation_gen.wrapping_add(1);
            cpu.set_sysregs(sys);
        }
        let before = jit.jit_stats().expect("a jit core").fast_loads;
        for _ in 0..4 {
            interp.run_budget(8192);
            jit.run_budget(8192);
        }
        assert_eq!(interp.x(5), 0x2222, "the interpreter saw the new mapping");
        assert_eq!(
            interp.x(5),
            jit.x(5),
            "x5 under {engine:?}: a compiled load read a page the guest \
                 had already moved out from under it"
        );
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        // And the inlined path is live on *both* sides of the bump, which
        // is what makes the comparison above about the stamp rather than
        // about a shadow that quietly stopped working: a fill that stamped
        // the wrong generation would be invisible to the plan, every
        // access would take the call, and the answers would still agree.
        let stats = jit.jit_stats().expect("a jit core");
        if engine == Engine::JitHost && HOST_BACKEND {
            assert!(before > 0, "nothing was inlined before the remap");
            assert!(
                stats.fast_loads > before,
                "nothing was inlined after the remap: {stats:?}"
            );
        }
    }
}

#[test]
fn a_compiled_store_breaks_an_exclusive_reservation() {
    // The exclusives are outside the lifted subset, so a `LDXR`/`STXR`
    // pair is interpreted — but a **compiled** store between them still
    // has to break the reservation, and an inlined one does not go through
    // `Exec::store`, which is where that normally happens. A mutation pass
    // found that dropping it from `Exec::note_fast_store` survived
    // everything else here.
    let program = [
        0xd282_0007, // movz x7, #0x1000        ; the scratch page
        0xc85f_7ce5, // ldxr x5, [x7]           ; interpreted; takes it
        0x9100_04c6, // add  x6, x6, #1
        0xf900_00e6, // str  x6, [x7]           ; compiled, and inlined
        0xc808_7ce6, // stxr w8, x6, [x7]       ; interpreted; must fail
        0x17ff_fffc, // b    .-16                ; round again, so the
                     //                            store is inlined from
                     //                            the second pass on
    ];
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        for _ in 0..4 {
            interp.run_budget(4096);
            jit.run_budget(4096);
        }
        assert_eq!(
            interp.x(8),
            1,
            "the store-exclusive failed, because the store between the \
                 pair broke the reservation"
        );
        assert_eq!(
            interp.x(8),
            jit.x(8),
            "x8 under {engine:?}: a compiled store left the reservation \
                 standing, so a `STXR` that must fail succeeded"
        );
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        // The store has to be the *inlined* one, or this tests
        // `Exec::store`'s reservation rule rather than
        // `Exec::note_fast_store`'s — which is the one with no other
        // coverage.
        let stats = jit.jit_stats().expect("a jit core");
        if engine == Engine::JitHost && HOST_BACKEND {
            assert!(
                stats.fast_stores > 0,
                "the store between the pair was never inlined: {stats:?}"
            );
        }
    }
}

/// `note_fast_store` in isolation: the store has already happened through
/// a host pointer, and everything the guest can still observe about it is
/// owed from here.
///
/// Driven directly rather than through a run, because a run cannot be made
/// *pure*: `run_budget` always interprets a handful of instructions at its
/// entry, one of them is the loop's store, and an interpreted store reaches
/// the monitor through `SpaceView::write_span` — which would let a missing
/// hook here pass unnoticed. One call, no run, no ambiguity.
#[test]
fn note_fast_store_tells_the_global_monitor_itself() {
    let cpu = core(Engine::JitHost, &LOOP);
    let space = cpu.space().expect("the core has a space");
    let cfg = cpu.config();
    let lines = Lines::default();
    let mut state = State::new(&cfg);
    let mut tlb = Tlb::new();
    tlb.attach_shadow(Arc::clone(&space));

    // One ordinary store first, so the software TLB and the shadow beside
    // it hold an entry for the page: an inlined store is only ever issued
    // against an entry generated code has already resolved.
    let mut exec = Exec::new(
        &mut state,
        &mut tlb,
        &space,
        &cfg,
        &lines,
        ExitMask::NONE,
        None,
    );
    exec.store(0x1000, 8, 0).expect("the page is RAM");

    let sibling = MonitorSlot::new(Arc::clone(&space), 4).expect("a free slot");
    sibling.reserve(0x1000);
    assert!(sibling.holds(), "the reservation was taken");
    exec.note_fast_store(0x1000, 8);
    assert!(
        !sibling.holds(),
        "an inlined store did not reach the global monitor, so a sibling's \
             `STXR` would succeed against a word this core had overwritten"
    );
}

/// A loop that **writes** two system registers and then reads them back,
/// with two more reads beside them.
///
/// The writes are `MSR`s, which the interpreter takes; the reads are
/// lifted. So every pass crosses from an interpreted instruction that
/// changed a register into a block that reads it out of a slot, and the
/// value changes every pass — which is what a host that filled those
/// slots once per core, rather than once per run, would get wrong.
const SYSTEM_READS: [u32; 10] = [
    0xd280_0025, // movz x5, #1
    0x9100_04a5, // add  x5, x5, #1      ; the loop starts here
    0xd518_d085, // msr  tpidr_el1, x5   ; interpreted
    0xd518_4105, // msr  sp_el0, x5      ; interpreted
    0xd538_d086, // mrs  x6, tpidr_el1
    0xd538_4107, // mrs  x7, sp_el0
    0xd53b_4228, // mrs  x8, daif
    0xd538_4249, // mrs  x9, currentel
    0x8b07_00ca, // add  x10, x6, x7
    0x17ff_fff8, // b    .-32
];

#[test]
fn a_lifted_system_read_sees_what_an_interpreted_write_just_left() {
    // Over every small budget, so a quantum ends on each instruction of
    // the loop in turn — between the two writes, between a write and its
    // read, and in the middle of the reads.
    for budget in 1..=24 {
        agree(&SYSTEM_READS, budget, 40);
    }
    let (interp, jit) = agree(&SYSTEM_READS, 4096, 6);
    assert_ne!(interp.x(6), 0, "the loop ran");
    assert_eq!(interp.x(6), interp.x(5), "TPIDR_EL1 read back");
    assert_eq!(interp.x(7), interp.x(5), "SP_EL0 read back");
    assert_eq!(interp.x(9), 4, "CurrentEL at EL1");
    assert_eq!(interp.x(8), interp.sysregs().daif, "DAIF");
    // The mechanism, apart from the agreement: only the two writes of
    // each pass are interpreted, so six of its eight instructions retire
    // inside a block. Before `MRS` was lifted all eight were the
    // interpreter's but the two adds and the branch.
    let stats = jit.jit_stats().expect("a jit core");
    assert!(
        stats.retired > 2 * stats.interpreted,
        "the system reads are still interpreted: {stats:?}"
    );
}

/// One page of code that is reached at **both** exception levels.
///
/// `MRS CurrentEL` is a constant in a block lifted at EL1 and an
/// `UNDEFINED` exception at EL0, so this is the smallest program whose
/// two meanings a block cache keyed without the level would confuse.
/// The handler at the lower-level synchronous vector counts in `x2`.
fn both_levels() -> Vec<u32> {
    let mut program = vec![
        0xd538_4240, // mrs  x0, currentel
        0x9100_0421, // add  x1, x1, #1
        0x17ff_fffe, // b    .-8
    ];
    // "Lower exception level, AArch64, synchronous" is the vector table's
    // ninth slot: `VBAR_EL1 + 0x400`.
    program.resize(((VBAR + 0x400) / 4) as usize, 0);
    program.extend([
        0x9100_0442, // add  x2, x2, #1
        0x1400_0000, // b    .
    ]);
    program
}

#[test]
fn a_block_lifted_at_one_exception_level_is_not_run_at_the_other() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let program = both_levels();
        let interp = core(Engine::Interp, &program);
        let jit = core(engine, &program);
        let step = |what: &str| {
            for n in 0..4 {
                assert_eq!(
                    (
                        interp.run_budget(200),
                        interp.pc(),
                        interp.cycles(),
                        interp.cycle_debt()
                    ),
                    (
                        jit.run_budget(200),
                        jit.pc(),
                        jit.cycles(),
                        jit.cycle_debt()
                    ),
                    "{what}, quantum {n} under {engine:?}"
                );
            }
            for n in 0..3 {
                assert_eq!(interp.x(n), jit.x(n), "{what}: x{n} under {engine:?}");
            }
            assert_eq!(
                (interp.sysregs().el, interp.sysregs().esr_el1),
                (jit.sysregs().el, jit.sysregs().esr_el1),
                "{what}: the level and the syndrome under {engine:?}"
            );
        };
        // At EL1 the loop is a block, and the read is the constant 4.
        step("at EL1");
        assert_eq!(jit.x(0), 4);
        assert!(jit.x(1) > 16, "the loop ran as blocks");
        assert_eq!(jit.x(2), 0, "nothing trapped");
        // Drop both cores to EL0 at the loop's first instruction, with
        // the block cache as warm as the loop left it.
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.el = El::El0;
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
            cpu.set_pc(0);
        }
        let before = jit.x(1);
        step("at EL0");
        assert_eq!(
            jit.x(1),
            before,
            "the loop ran on at EL0 under {engine:?}: a block lifted at \
                 EL1 was found by a lookup at EL0"
        );
        assert!(jit.x(2) > 0, "the read was not UNDEFINED at EL0");
        assert_eq!(jit.sysregs().el, El::El1, "the exception was taken");
    }
}

/// Everything [`again`] is tested against: a paged core's state, standing
/// in a run whose first block [`admit`] has just admitted at `0x8`.
///
/// Each test below changes **one** thing a boundary can find changed and
/// asks [`again`]; `check` then asks [`admit`] the same question from the
/// same state and holds the two answers together, so a shortcut that
/// answered where it should have asked is caught by the oracle rather
/// than by a hand-written expectation.
struct Boundary {
    cpu: Cpu,
    state: State,
    tlb: Tlb,
    /// Shared, so a test can raise a line from inside `check`'s closure
    /// — after the run's first block has been admitted, which a line
    /// raised any earlier would have prevented.
    lines: Arc<Lines>,
    subset: Subset,
    /// The block key the run's first block was admitted under, and the
    /// one [`admit`] answered the boundary with where it answered
    /// [`Admit::Ready`] — for the condition that changes nothing *but*
    /// the key.
    keys: Option<(u64, Option<u64>)>,
}

impl Boundary {
    const ENTRY: u64 = 0x8;

    fn new() -> Boundary {
        let cpu = core(Engine::Jit, &LOOP);
        enable_mmu(&cpu);
        let mut state = State::new(&cpu.config());
        state.sys = cpu.sysregs();
        // Unmasked, so that a raised line is a pending interrupt.
        state.sys.daif = 0;
        Boundary {
            cpu,
            state,
            tlb: Tlb::new(),
            lines: Arc::new(Lines::default()),
            subset: Subset::new(),
            keys: None,
        }
    }

    /// Admit the run's first block, apply `change`, and ask both
    /// functions about a boundary at `pc`.
    ///
    /// Returns what [`again`] said and how many ticks [`admit`] charged
    /// to answer the same question.
    fn check(
        &mut self,
        pc: u64,
        change: impl FnOnce(&mut Exec<'_>, &mut Subset, u64),
    ) -> (Again, u64) {
        let space = self.cpu.space().expect("the core has a space");
        let cfg = self.cpu.config();
        let mut exec = Exec::new(
            &mut self.state,
            &mut self.tlb,
            &space,
            &cfg,
            &self.lines,
            ExitMask::NONE,
            None,
        );
        let Admit::Ready(at) = admit(&cfg, &mut self.subset, &mut exec, Boundary::ENTRY) else {
            panic!("the fixture's entry is a block");
        };
        assert_ne!(exec.used, 0, "the entry translation walked: the MMU is on");
        change(&mut exec, &mut self.subset, at.key);

        let said = again(&at, &self.subset, &exec, pc);
        let before = exec.used;
        let full = admit(&cfg, &mut self.subset, &mut exec, pc);
        let charged = exec.used - before;
        self.keys = Some((
            at.key,
            match &full {
                Admit::Ready(now) => Some(now.key),
                _ => None,
            },
        ));
        match said {
            Again::Same => {
                let Admit::Ready(now) = full else {
                    panic!("the shortcut admitted a boundary `admit` answers {full:?} for");
                };
                assert_eq!(
                    (now.world, now.key, now.page, now.base, now.generation),
                    (at.world, at.key, at.page, at.base, at.generation),
                    "the shortcut kept an `Admitted` that `admit` would have replaced"
                );
                assert!(!now.leave, "and `admit` would have handed the run back");
                assert_eq!(
                    charged, 0,
                    "the shortcut skipped a translation that charges"
                );
            }
            Again::Interpret => {
                assert!(
                    matches!(full, Admit::Interpret),
                    "the shortcut declined a boundary `admit` answers {full:?} for"
                );
                assert_eq!(
                    charged, 0,
                    "the shortcut skipped a translation that charges"
                );
            }
            Again::Ask => {}
        }
        (said, charged)
    }
}

#[test]
fn a_boundary_that_changed_nothing_is_answered_without_admit() {
    // Every aligned PC on the entry's page, the entry itself included —
    // a loop's back edge is a boundary onto its own first instruction.
    for pc in (0..0x1000).step_by(4) {
        let (said, _) = Boundary::new().check(pc, |_, _, _| {});
        assert_eq!(said, Again::Same, "pc {pc:#x}");
    }
}

#[test]
fn a_boundary_on_another_page_defeats_the_shortcut() {
    // The page after, its last word, the page "before" the fixture's
    // (which is the top of the address space), and a page far enough
    // away to share the entry's slot in a 256-entry direct-mapped set.
    for pc in [0x1000, 0x1ffc, 0u64.wrapping_sub(0x1000), 0x10_0008] {
        let (said, _) = Boundary::new().check(pc, |_, _, _| {});
        assert_eq!(said, Again::Ask, "pc {pc:#x}");
    }
    // And it is not a formality: the page after is cold, so `admit`
    // walks for it and charges the walk.
    let (_, charged) = Boundary::new().check(0x1000, |_, _, _| {});
    assert_ne!(
        charged, 0,
        "the cold page's walk is ticks the shortcut would have lost"
    );
}

#[test]
fn a_misaligned_pc_defeats_the_shortcut() {
    // `Exec::translate_fetch` raises the PC alignment fault before it
    // translates, so a misaligned PC on the very same page is `admit`'s.
    for low in 1..4 {
        let (said, _) = Boundary::new().check(Boundary::ENTRY + low, |_, _, _| {});
        assert_eq!(said, Again::Ask, "low bits {low}");
    }
}

#[test]
fn a_change_of_exception_level_defeats_the_shortcut() {
    // The level is part of a fetch entry's tag, so the entry the first
    // block's translation left does not answer for EL0: `admit` walks.
    let (said, charged) = Boundary::new().check(Boundary::ENTRY, |exec, _, _| {
        exec.st.sys.el = El::El0;
    });
    assert_eq!(said, Again::Ask);
    assert_ne!(charged, 0, "EL0's translation of the same page is a walk");
}

#[test]
fn a_change_of_stack_pointer_selection_defeats_the_shortcut() {
    // `PSTATE.SP` tags no translation, so `admit` finds the same entry
    // and charges nothing — and still answers with a **different block**:
    // an `MRS SP_EL0` lifted at EL1h reads a slot, and at EL1t it reads
    // the selected stack pointer, so the two are keyed apart. A shortcut
    // that kept the old key would run the wrong one.
    let mut b = Boundary::new();
    let (said, charged) = b.check(Boundary::ENTRY, |exec, _, _| {
        exec.st.sys.spsel = !exec.st.sys.spsel;
    });
    assert_eq!(said, Again::Ask);
    assert_eq!(charged, 0, "the translation is the same one");
    let (was, now) = b.keys.expect("`check` records them");
    assert!(
        now.is_some_and(|now| now != was),
        "the block key did not move with `PSTATE.SP`: {was:#x} then {now:#x?}"
    );
}

#[test]
fn a_new_translation_generation_defeats_the_shortcut() {
    // What a `TLBI` does, and a write to `TTBR0_EL1`, `TTBR1_EL1`,
    // `TCR_EL1` or `SCTLR_EL1`: every cached translation is stale, so the
    // same PC on the same page at the same level walks again.
    let (said, charged) = Boundary::new().check(Boundary::ENTRY, |exec, _, _| {
        exec.st.sys.translation_gen = exec.st.sys.translation_gen.wrapping_add(1);
    });
    assert_eq!(said, Again::Ask);
    assert_ne!(charged, 0, "the walk after a `TLBI` is ticks");
}

#[test]
fn a_pending_interrupt_defeats_the_shortcut() {
    for line in [Lines::IRQ, Lines::FIQ] {
        let mut b = Boundary::new();
        let lines = Arc::clone(&b.lines);
        let (said, _) = b.check(Boundary::ENTRY, |_, _, _| lines.set(line, true));
        assert_eq!(said, Again::Interpret, "line {line:#x}");
    }
    // Masked at the level it would be taken to, it is not pending, and
    // the boundary is an ordinary one again.
    let mut b = Boundary::new();
    let lines = Arc::clone(&b.lines);
    let (said, _) = b.check(Boundary::ENTRY, |exec, _, _| {
        lines.set(Lines::IRQ, true);
        exec.st.sys.daif = super::super::sysreg::daif::I;
    });
    assert_eq!(said, Again::Same);
}

#[test]
fn a_stalled_wfi_defeats_the_shortcut() {
    let (said, _) = Boundary::new().check(Boundary::ENTRY, |exec, _, _| exec.st.wfi = true);
    assert_eq!(said, Again::Interpret);
}

#[test]
fn a_pc_known_to_be_outside_the_subset_defeats_the_shortcut() {
    let pc = Boundary::ENTRY + 4;
    let (said, _) = Boundary::new().check(pc, |_, subset, key| subset.put(pc, key, false));
    assert_eq!(said, Again::Interpret);
    // An answer for another PC, or a *yes* for this one, is not that.
    let (said, _) = Boundary::new().check(pc, |_, subset, key| {
        subset.put(pc + 4, key, false);
        subset.put(pc, key, true);
    });
    assert_eq!(said, Again::Same);
    // Nor is an answer recorded under another block key.
    let (said, _) = Boundary::new().check(pc, |_, subset, key| subset.put(pc, key ^ 1, false));
    assert_eq!(said, Again::Same);
}

/// A loop of blocks that never leaves its page: two computed branches,
/// which a trace cannot merge, so every pass is two block boundaries.
const SAME_PAGE: [u32; 6] = [
    0x1000_0069, // adr  x9, .+12        ; 0x00 -> 0x0c
    0x1000_008a, // adr  x10, .+16       ; 0x04 -> 0x14
    0xd61f_0120, // br   x9
    0x9100_04a5, // add  x5, x5, #1      ; 0x0c
    0xd61f_0140, // br   x10
    0x17ff_fffd, // b    .-12            ; 0x14 -> 0x08
];

#[test]
fn a_chain_that_stays_on_its_page_translates_its_entry_once_a_run() {
    // The mechanism, as distinct from the agreement: without the shortcut
    // every block boundary is one lookup in `mmu::Tlb`, and with it only
    // a run's first is. The program makes no load and no store, so every
    // lookup the core counts is an entry translation.
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &SAME_PAGE);
        let jit = core(engine, &SAME_PAGE);
        enable_mmu(&interp);
        enable_mmu(&jit);
        for n in 0..6 {
            assert_eq!(
                (
                    interp.run_budget(997),
                    interp.pc(),
                    interp.cycles(),
                    interp.cycle_debt()
                ),
                (
                    jit.run_budget(997),
                    jit.pc(),
                    jit.cycles(),
                    jit.cycle_debt()
                ),
                "quantum {n} under {engine:?}"
            );
        }
        for n in 0..31 {
            assert_eq!(interp.x(n), jit.x(n), "x{n} under {engine:?}");
        }
        let stats = jit.jit_stats().expect("a jit core");
        let (hits, misses) = jit.tlb_stats();
        assert!(stats.blocks > 100, "the loop ran as blocks: {stats:?}");
        assert!(
            (hits + misses) * 4 < stats.blocks,
            "{} lookups for {} blocks under {engine:?}: every boundary \
                 still translates its entry",
            hits + misses,
            stats.blocks
        );
    }
}

/// Whether two plans name the same set under the same tag.
fn same_plan(a: Option<MemPlan>, b: Option<MemPlan>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            ::core::ptr::eq(a.set.base, b.set.base) && a.set.mask == b.set.mask && a.tag == b.tag
        }
        _ => false,
    }
}

#[test]
fn both_plans_at_once_are_the_two_plans_asked_one_at_a_time() {
    // `FastMem::mem_plans` is the pair a backend used to take with two
    // calls, and "exactly what the two calls would have returned" is the
    // whole of its contract — so it is held against them in every world
    // that changes an answer: no shadow at all, bare and paged, each
    // exception level, and a translation generation that has moved since
    // the shadow last synchronised, which is the one case where the first
    // of the two calls does something the second does not.
    for shadow in [false, true] {
        for paged in [false, true] {
            for el in [El::El1, El::El0] {
                for bump in [0u64, 1, 1 << rsemu_jit::STAMP_BITS] {
                    let cpu = core(Engine::JitHost, &LOOP);
                    if paged {
                        enable_mmu(&cpu);
                    }
                    let space = cpu.space().expect("the core has a space");
                    let cfg = cpu.config();
                    let lines = Lines::default();
                    // Move the CPU's registration into the test harness.
                    let slot = cpu.session.lock().monitor.take().unwrap();
                    let world = |tlb: &mut Tlb, monitor: Option<&MonitorSlot>| {
                        let mut state = State::new(&cfg);
                        state.sys = cpu.sysregs();
                        state.sys.el = el;
                        let mut exec = Exec::new(
                            &mut state,
                            tlb,
                            &space,
                            &cfg,
                            &lines,
                            ExitMask::NONE,
                            monitor,
                        );
                        // One access each way, so the shadow has been
                        // synchronised once and holds something.
                        let _ = exec.load(0x1000, 8);
                        let _ = exec.store(0x1000, 8, 0);
                        exec.st.sys.translation_gen =
                            exec.st.sys.translation_gen.wrapping_add(bump);
                        let mut host = Host::new(&mut exec, 0, 1000, 0);
                        (host.mem_plans(), host.load_plan(), host.store_plan())
                    };
                    let fresh = || {
                        let mut tlb = Tlb::new();
                        if shadow {
                            tlb.attach_shadow(Arc::clone(&space));
                        }
                        tlb
                    };
                    // Two tables, so that neither question is answered
                    // from a shadow the other has already synchronised.
                    let (pair, load, store) = world(&mut fresh(), None);
                    assert!(matches!(pair, (None, None)));
                    assert!(load.is_none() && store.is_none());
                    let ((loads, stores), _, _) = world(&mut fresh(), Some(&slot));
                    let mut apart = fresh();
                    let (_, load, store) = world(&mut apart, Some(&slot));
                    let what = format!("shadow {shadow}, paged {paged}, {el:?}, bump {bump}");
                    assert_eq!(loads.is_some(), shadow, "{what}");
                    assert_eq!(stores.is_some(), shadow, "{what}");
                    assert_eq!(loads.map(|p| p.tag), load.map(|p| p.tag), "{what}");
                    assert_eq!(stores.map(|p| p.tag), store.map(|p| p.tag), "{what}");
                    assert_eq!(loads.map(|p| p.set.mask), load.map(|p| p.set.mask));
                    assert_eq!(stores.map(|p| p.set.mask), store.map(|p| p.set.mask));
                    // And on one table, asked back to back, they are the
                    // same sets as well as the same tags.
                    let mut state = State::new(&cfg);
                    state.sys = cpu.sysregs();
                    state.sys.el = el;
                    let mut exec = Exec::new(
                        &mut state,
                        &mut apart,
                        &space,
                        &cfg,
                        &lines,
                        ExitMask::NONE,
                        Some(&slot),
                    );
                    let mut host = Host::new(&mut exec, 0, 1000, 0);
                    let (loads, stores) = host.mem_plans();
                    assert!(same_plan(loads, host.load_plan()), "{what}: the load plan");
                    assert!(
                        same_plan(stores, host.store_plan()),
                        "{what}: the store plan"
                    );
                    if let (Some(l), Some(s)) = (loads, stores) {
                        assert!(
                            !::core::ptr::eq(l.set.base, s.set.base),
                            "{what}: one set was published as both"
                        );

                        // Both interfaces withhold the warm shadow for
                        // the lifetime of any other registration.
                        let sibling = MonitorSlot::new(Arc::clone(&space), 4).unwrap();
                        assert!(host.load_plan().is_none());
                        assert!(host.store_plan().is_none());
                        assert!(matches!(host.mem_plans(), (None, None)));
                        drop(sibling);
                        let (load, store) = host.mem_plans();
                        assert!(same_plan(load, Some(l)));
                        assert!(same_plan(store, Some(s)));
                    }
                }
            }
        }
    }
}

/// What [`FastMem::slot_store_plan`] promises, asked of the method it is
/// a promise about: for every slot, a `write_slot` is the cell at
/// `base + 8 × slot` changing — and the array is the one an in-place read
/// comes out of, which the backend insists on before it runs a block that
/// stores its own exit.
#[test]
fn a_slot_write_is_a_store_into_the_published_array_and_nothing_else() {
    let cpu = core(Engine::JitHost, &LOOP);
    let space = cpu.space().expect("the core has a space");
    let cfg = cpu.config();
    let lines = Lines::default();
    let mut state = State::new(&cfg);
    let mut tlb = Tlb::new();
    let mut exec = Exec::new(
        &mut state,
        &mut tlb,
        &space,
        &cfg,
        &lines,
        ExitMask::NONE,
        None,
    );
    let mut host = Host::new(&mut exec, 0, 1000, 0);
    let plan = host.slot_store_plan().expect("this host publishes one");
    assert_eq!(plan.len, lift::SLOT_COUNT as usize, "every slot is a cell");
    let read = host.slot_plan().expect("and reads in place").base;
    assert!(
        ::core::ptr::eq(read, plan.base.cast_const()),
        "the two plans name two arrays, and the backend runs no storing block"
    );
    let (used, cycles, allowance) = (host.exec.used, host.exec.st.cycles, host.allowance);
    for slot in 0..lift::SLOT_COUNT {
        let value = 0xdead_beef_0000_0000 | u64::from(slot);
        // The high half is what "truncated to sixty-four bits" is about.
        host.write_slot(RegSlot(slot), (u128::from(slot) << 64) | u128::from(value));
        assert_eq!(host.slots[slot as usize], value, "slot {slot}");
        assert_eq!(host.read_slot(RegSlot(slot)), u128::from(value));
    }
    assert_eq!(
        (host.exec.used, host.exec.st.cycles, host.allowance),
        (used, cycles, allowance),
        "a slot write charged or retired something"
    );
    assert!(host.trap.is_none() && host.mark.is_none() && host.dirty.is_empty());
}

#[test]
fn reattaching_one_cpu_drops_its_reservation_without_entering_shared_mode() {
    let program = [
        0xd282_0007, // movz x7, #0x1000
        0xc85f_7ce5, // ldxr x5, [x7]
        0xc808_7ce6, // stxr w8, x6, [x7]
    ];
    let cpu = core(Engine::JitHost, &program);
    let space = cpu.space().unwrap();
    cpu.step();
    cpu.step();
    assert_eq!(space.monitor().outstanding(), 1);

    cpu.attach_space(Arc::clone(&space));
    assert_eq!(space.monitor().outstanding(), 0);
    assert!(space.monitor().has_registrations());
    assert!(!space.monitor().is_shared());
    assert!(cpu.session.lock().state.exclusive.is_none());
    cpu.step();
    assert_eq!(cpu.x(8), 1, "the old reservation survived reattachment");

    drop(cpu);
    assert!(!space.monitor().has_registrations());
}

#[test]
fn a_warm_block_switches_to_shared_ram_accesses_when_a_sibling_joins() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let cpu = core(engine, &LOOP);
        let interp = core(Engine::Interp, &LOOP);
        let space = cpu.space().expect("the core has a space");
        // Warm both shadow sets and the compiled loop before a second
        // registration. Joining the space leaves its mappings unchanged.
        for _ in 0..4 {
            assert_eq!(cpu.run_budget(4096), interp.run_budget(4096));
        }
        let before = cpu.jit_stats().expect("a translated core");
        let native = engine == Engine::JitHost && HOST_BACKEND;
        if native {
            assert!(
                before.fast_loads > 0 && before.fast_stores > 0,
                "{before:?}"
            );
        }

        let sibling = MonitorSlot::new(Arc::clone(&space), 4).expect("a free slot");
        sibling.reserve(0x1000); // LOOP's scratch word
        assert!(sibling.holds());
        assert_eq!(cpu.run_budget(4096), interp.run_budget(4096));
        assert!(!sibling.holds(), "the store missed the global monitor");
        assert_eq!(cpu.pc(), interp.pc());
        assert_eq!(cpu.cycles(), interp.cycles());
        assert_eq!(cpu.x(6), interp.x(6), "scratch word read back by the loop");

        let after = cpu.jit_stats().expect("a translated core");
        assert!(after.blocks > before.blocks);
        if native {
            assert!(
                after.compiled > before.compiled,
                "the loop left native code"
            );
        }
        assert_eq!(after.fast_loads, before.fast_loads);
        assert_eq!(after.fast_stores, before.fast_stores);

        drop(sibling);
        assert!(
            space.monitor().is_shared(),
            "ordinary stores remain guarded"
        );
        assert_eq!(cpu.run_budget(4096), interp.run_budget(4096));
        let solo = cpu.jit_stats().unwrap();
        if native {
            assert!(solo.fast_loads > after.fast_loads);
            assert!(solo.fast_stores > after.fast_stores);
        }
        let next = MonitorSlot::new(Arc::clone(&space), 4).unwrap();
        next.reserve(0x1000);
        assert_eq!(cpu.run_budget(4096), interp.run_budget(4096));
        assert!(!next.holds());
        assert_eq!(cpu.pc(), interp.pc());
        assert_eq!(cpu.x(6), interp.x(6));
        let shared = cpu.jit_stats().unwrap();
        assert_eq!(shared.fast_loads, solo.fast_loads);
        assert_eq!(shared.fast_stores, solo.fast_stores);
    }
}

#[test]
fn a_compiled_access_is_served_from_the_inlined_probe() {
    // The claim `FastMem` makes, asserted rather than assumed: a compiled
    // load and a compiled store resolve through the shadow this core fills
    // in lockstep with its own TLB, without calling back. Only the host
    // code generator inlines anything, so the portable backend must have
    // served none — which is the other half of the claim, because a
    // non-zero count there would mean the number came from somewhere other
    // than generated code.
    for engine in [Engine::Jit, Engine::JitHost] {
        for paged in [false, true] {
            let interp = core(Engine::Interp, &LOOP);
            let jit = core(engine, &LOOP);
            if paged {
                enable_mmu(&interp);
                enable_mmu(&jit);
            }
            for n in 0..8 {
                assert_eq!(
                    interp.run_budget(8192),
                    jit.run_budget(8192),
                    "quantum {n} under {engine:?}, paged {paged}"
                );
            }
            assert_eq!(
                interp.cycles(),
                jit.cycles(),
                "the cycle counter under {engine:?}, paged {paged}: an \
                     inlined access must charge exactly what the call it \
                     replaced charged"
            );
            for n in 0..31 {
                assert_eq!(interp.x(n), jit.x(n), "x{n} under {engine:?}");
            }
            let stats = jit.jit_stats().expect("a jit core");
            if engine == Engine::JitHost && HOST_BACKEND {
                assert!(
                    stats.fast_loads > 0,
                    "no compiled load was inlined, paged {paged}: {stats:?}"
                );
                assert!(
                    stats.fast_stores > 0,
                    "no compiled store was inlined, paged {paged}: {stats:?}"
                );
            } else {
                assert_eq!(
                    (stats.fast_loads, stats.fast_stores),
                    (0, 0),
                    "the portable backend inlines nothing: {stats:?}"
                );
            }
        }
    }
}

#[test]
fn the_two_engines_agree_with_the_mmu_on() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &LOOP);
        let jit = core(engine, &LOOP);
        enable_mmu(&interp);
        enable_mmu(&jit);
        // Bigger than a *paged* cold block's worst case, which is four
        // times a bare one's because every access can walk: a smaller
        // budget declines every block and the run is a pair of
        // interpreters agreeing with each other.
        for n in 0..8 {
            assert_eq!(
                interp.run_budget(8192),
                jit.run_budget(8192),
                "quantum {n} under {engine:?}"
            );
        }
        for n in 0..31 {
            assert_eq!(interp.x(n), jit.x(n), "x{n} under {engine:?}");
        }
        assert_eq!(interp.pc(), jit.pc(), "the pc under {engine:?}");
        assert_eq!(interp.sp(), jit.sp(), "sp under {engine:?}");
        assert_eq!(
            interp.sysregs().nzcv,
            jit.sysregs().nzcv,
            "PSTATE.NZCV under {engine:?}"
        );
        assert_eq!(
            interp.cycles(),
            jit.cycles(),
            "the cycle counter under {engine:?}. A translated core owes the \
                 entry fetch's walk on every block execution, chained ones \
                 included"
        );
        let (hits, misses) = jit.tlb_stats();
        assert!(
            hits + misses > 0,
            "the MMU was never asked under {engine:?}"
        );
        let stats = jit.jit_stats().expect("a jit core");
        assert!(stats.blocks > 0, "no block ran under {engine:?}");
    }
}

/// A loop that leaves its own page for an instruction outside the subset,
/// which is the shape a real guest reaches an `MRS` in: a `BL` into
/// another function, and the first thing that function does is read
/// `SP_EL0`.
///
/// The page matters. `mmu::Tlb` is indexed by 4 KiB virtual page whatever
/// the mapping's granule, so a branch to `PAGE_TWO` is a **TLB miss** and
/// the entry translation of the instruction there costs a walk — which is
/// the whole of what this fixture is for. A loop that stayed on one page
/// charges nothing at that boundary and cannot show the defect.
const OFF_PAGE: [u32; 3] = [
    0x9100_0421, // add x1, x1, #1
    0x9100_0442, // add x2, x2, #1
    0x1400_03fe, // b   0x1000            ; +0xff8, onto the next page
];

/// Where [`OFF_PAGE`] branches to, and back from.
const PAGE_TWO: u64 = 0x1000;

/// What sits there: an `MRS` the frontend does not lift, then the way back.
const PAGE_TWO_CODE: [u32; 2] = [
    0xd538_0000, // mrs x0, midr_el1      ; outside the subset
    0x17ff_fbff, // b   -0x1004           ; back to the top
];

#[test]
fn a_declined_chained_boundary_charges_its_walk_with_the_instruction_it_belongs_to() {
    // `Frontend::enter` charges the entry translation of a chained
    // successor **before** the frontend has said whether it will run one,
    // and for an instruction outside the lifted subset it never does. The
    // walk is charged, nothing executes, and `advance` used to return
    // there — putting `Cpu::run_budget`'s `used < allowance` test between
    // an instruction's translation and its fetch. The interpreter has no
    // such point: `Exec::step` charges the walk and the fetch together, so
    // its budget test stands in front of both.
    //
    // So for the budgets whose quantum ends in that window the two engines
    // stop on different instructions and carry a different `State::debt` —
    // both of which the machine's state hash covers. It self-corrects at
    // the next quantum, which is why a small run never sees it and why the
    // sweep below is over *every* budget rather than a chosen one: budget
    // 6 is the first that lands there, and on an arm64 Linux boot the same
    // window is met about twenty times in twenty-five seconds.
    for budget in 1..=64u64 {
        let interp = core(Engine::Interp, &OFF_PAGE);
        let jit = core(Engine::Jit, &OFF_PAGE);
        for cpu in [&interp, &jit] {
            let space = cpu.space().expect("the core has its space");
            for (n, word) in PAGE_TWO_CODE.iter().enumerate() {
                space
                    .write(
                        PAGE_TWO + 4 * n as u64,
                        Width::U32,
                        u64::from(*word),
                        MemAttrs::DEFAULT,
                    )
                    .expect("inside RAM");
            }
            enable_mmu(cpu);
        }
        for n in 0..8 {
            assert_eq!(
                (
                    interp.run_budget(budget),
                    interp.pc(),
                    interp.cycles(),
                    interp.cycle_debt()
                ),
                (
                    jit.run_budget(budget),
                    jit.pc(),
                    jit.cycles(),
                    jit.cycle_debt()
                ),
                "budget {budget}, quantum {n}: the two engines stopped in \
                     different places. A chained boundary the frontend declined \
                     charged that instruction's walk and then handed the run \
                     loop a budget test the interpreter takes on the other side \
                     of it"
            );
        }
    }
}

#[test]
fn the_generic_timer_is_taken_at_the_same_instruction_by_both_engines() {
    // The interrupt below is raised by **this core's own tick counting**,
    // which is the case the test after this one cannot cover: a line
    // asserted from outside changes between quanta and both engines see it
    // at the same boundary by construction, while the generic timer's
    // comparator is reached *inside* a run. An interpreted core samples it
    // once per instruction; a chain that ran on to its natural end takes
    // the same interrupt tens of ticks later, at a different `ELR_EL1`,
    // and everything the guest does with that return address follows it.
    //
    // `ALU_LOOP` touches no memory, so a warm quantum is one long chain
    // with no store to end it — which is exactly the window in which a
    // real guest's timer fires while it is doing work rather than parked
    // in `WFI`. That is why an arm64 Linux boot agrees for twenty-three
    // seconds and then does not.
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &ALU_LOOP);
        let jit = core(engine, &ALU_LOOP);
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.daif = 0;
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
            // The same handler `an_interrupt_is_taken_at_the_same_instruction`
            // installs, and for the same three reasons: mask the source,
            // then stop, so `ELR_EL1` records where the interrupt was
            // taken instead of converging on the handler's own address.
            let space = cpu.space().expect("the core has its space");
            for (n, word) in [0xd503_42dfu64, 0x1400_0000].iter().enumerate() {
                space
                    .write(
                        VBAR + IRQ_VECTOR + 4 * n as u64,
                        Width::U32,
                        *word,
                        MemAttrs::DEFAULT,
                    )
                    .expect("inside RAM");
            }
        }
        // Warm both, so the translated core is running a chain rather than
        // lifting one when the comparator is reached.
        for _ in 0..2 {
            interp.run_budget(4096);
            jit.run_budget(4096);
        }
        let cfg = Config::cortex_a53();
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            // Enabled and unmasked, with a deadline well inside the next
            // quantum's chain rather than at its edge.
            sys.cntp_ctl = 1;
            sys.cntp_cval = cfg.counter_at(cpu.cycles()) + 37;
            cpu.set_sysregs(sys);
        }
        for n in 0..4 {
            assert_eq!(
                interp.run_budget(4096),
                jit.run_budget(4096),
                "quantum {n} after the timer was armed, under {engine:?}"
            );
        }
        assert_eq!(
            interp.sysregs().elr_el1,
            jit.sysregs().elr_el1,
            "ELR_EL1 under {engine:?}: the two engines took the generic \
                 timer's interrupt at different instructions"
        );
        assert_ne!(
            interp.sysregs().elr_el1,
            0,
            "the interrupt was never taken, so this proves nothing"
        );
        assert_eq!(interp.pc(), jit.pc(), "the pc under {engine:?}");
        assert_eq!(
            interp.cycles(),
            jit.cycles(),
            "the cycle counter under {engine:?}"
        );
        for n in 0..31 {
            assert_eq!(interp.x(n), jit.x(n), "x{n} under {engine:?}");
        }
        let stats = jit.jit_stats().expect("a jit core");
        assert!(stats.blocks > 0, "no block ran under {engine:?}");
    }
}

/// The same claim where **every access the block makes is served inline**.
///
/// This is the question `docs/platforms/pc64.md` recorded as open for this
/// core: x86's `FastMem::note_fast_load` charged its bus clocks without
/// publishing this core's position, and since *"a lazily-advanced device's
/// own event is delivered by a publication and by nothing else"* a block
/// whose accesses were all inlined stood still as far as every timer on
/// that board was concerned. `cpu::riscv::engine` had it too, from the
/// CLINT.
///
/// **It cannot arise here, for two reasons, and this test is the second
/// one measured rather than argued.**
///
/// * `Cpu::attach_cursor` takes the safe point's exit flag out of the
///   cursor and nothing else: this core never calls `TickCursor::set`,
///   under any engine. So there is no position to lose and no
///   lazily-advanced device an A64 board can put behind one — none of
///   `a64-mini`, `arm64-virt` or `arm64-virt-smp` implements
///   `Device::attach_lazy` on anything it declares.
/// * The event this core does have is its **own generic timer**, and it is
///   delivered by [`IrHost::spent`]'s `self.exec.st.cycles >=
///   self.timer_edge` rather than by a publication — asked at every guest
///   instruction boundary, and reached by an inlined access because
///   [`FastMem::note_fast_load`] and `Exec::note_fast_store` charge
///   `State::cycles` exactly as the calls they replaced did.
///
/// The second is a property of two lines in the fast path, so it is worth a
/// test: a `note_fast_load` that stopped charging would leave every other
/// assertion in this file standing, because `cycles` is compared at the end
/// of a quantum and this loop's quanta would simply be longer on both
/// engines.
#[test]
fn the_generic_timer_is_taken_at_the_same_instruction_when_every_access_is_inlined() {
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &LOOP);
        let jit = core(engine, &LOOP);
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.daif = 0;
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
            // Mask the source and stop, so `ELR_EL1` records where the
            // interrupt was taken rather than converging on the handler.
            let space = cpu.space().expect("the core has its space");
            for (n, word) in [0xd503_42dfu64, 0x1400_0000].iter().enumerate() {
                space
                    .write(
                        VBAR + IRQ_VECTOR + 4 * n as u64,
                        Width::U32,
                        *word,
                        MemAttrs::DEFAULT,
                    )
                    .expect("inside RAM");
            }
        }
        // Warm both, so the translated core is running a chain out of a
        // warm shadow rather than lifting one and filling it.
        for _ in 0..2 {
            interp.run_budget(4096);
            jit.run_budget(4096);
        }
        let cfg = Config::cortex_a53();
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sysregs();
            sys.cntp_ctl = 1;
            sys.cntp_cval = cfg.counter_at(cpu.cycles()) + 37;
            cpu.set_sysregs(sys);
        }
        for n in 0..4 {
            assert_eq!(
                interp.run_budget(4096),
                jit.run_budget(4096),
                "quantum {n} after the timer was armed, under {engine:?}"
            );
        }
        assert_eq!(
            interp.sysregs().elr_el1,
            jit.sysregs().elr_el1,
            "ELR_EL1 under {engine:?}: the two engines took the generic \
                 timer's interrupt at different instructions, with every access \
                 of the block served inline"
        );
        assert_ne!(
            interp.sysregs().elr_el1,
            0,
            "the interrupt was never taken, so this proves nothing"
        );
        assert_eq!(interp.pc(), jit.pc(), "the pc under {engine:?}");
        assert_eq!(
            interp.cycles(),
            jit.cycles(),
            "the cycle counter under {engine:?}"
        );
        for n in 0..31 {
            assert_eq!(interp.x(n), jit.x(n), "x{n} under {engine:?}");
        }
        let stats = jit.jit_stats().expect("a jit core");
        assert!(stats.blocks > 0, "no block ran under {engine:?}");
        if engine == Engine::JitHost && HOST_BACKEND {
            assert!(
                stats.fast_loads > 0 && stats.fast_stores > 0,
                "nothing was served inline, so this proves nothing: {stats:?}"
            );
        }
    }
}

/// A loop that flushes its own translations, so the entry fetch after the
/// `TLBI` is a **cold walk** — the window [`Admitted::leave`] closes.
///
/// The `TLBI` is outside the lifted subset, so `advance` interprets it and
/// returns; the next call starts at `0x0c` with nothing in the fetch set,
/// walks, and charges for it. Everything after it is one chain of lifted
/// ALU, which is where the timer has to be able to fire.
const TLBI_LOOP: [u32; 8] = [
    0x9100_0400, // add  x0, x0, #1
    0x8b00_0021, // add  x1, x1, x0
    0xd508_871f, // tlbi vmalle1        ; every pass makes this page cold
    0x8b01_0042, // add  x2, x2, x1
    0x8b02_0063, // add  x3, x3, x2
    0x8b03_0084, // add  x4, x4, x3
    0x8b04_00a5, // add  x5, x5, x4
    0x17ff_fff9, // b    .-28
];

/// The body of the two tests below: arm the comparator at every offset
/// in a sweep, and require the two engines to take the interrupt at the
/// same instruction whichever cold walk the edge lands inside.
///
/// `Config::cortex_a53` divides the counter by one, so every tick is a
/// comparator and a walk is two or three of them wide. Somewhere in the
/// sweep the edge lands inside one — which is why this sweeps rather
/// than naming an offset.
fn timer_across_a_cold_walk(program: &[u32], tail: &[u32]) {
    for engine in [Engine::Jit, Engine::JitHost] {
        let mut taken = 0usize;
        for delta in 0..48u64 {
            let interp = core(Engine::Interp, program);
            let jit = core(engine, program);
            for cpu in [&interp, &jit] {
                let space = cpu.space().expect("the core has its space");
                // The second page, where there is one.
                for (n, word) in tail.iter().enumerate() {
                    space
                        .write(
                            0x1000 + 4 * n as u64,
                            Width::U32,
                            u64::from(*word),
                            MemAttrs::DEFAULT,
                        )
                        .expect("inside RAM");
                }
                // The same handler the test above installs: mask the
                // source, then stop, so `ELR_EL1` records where the
                // interrupt was taken rather than converging on the
                // handler's own address.
                for (n, word) in [0xd503_42dfu64, 0x1400_0000].iter().enumerate() {
                    space
                        .write(
                            VBAR + IRQ_VECTOR + 4 * n as u64,
                            Width::U32,
                            *word,
                            MemAttrs::DEFAULT,
                        )
                        .expect("inside RAM");
                }
                enable_mmu(cpu);
                let mut sys = cpu.sysregs();
                sys.daif = 0;
                sys.vbar_el1 = VBAR;
                cpu.set_sysregs(sys);
            }
            // Warm both, so the translated core is running a chain rather
            // than lifting one when the comparator is reached.
            for _ in 0..3 {
                interp.run_budget(4096);
                jit.run_budget(4096);
            }
            assert_eq!(
                interp.cycles(),
                jit.cycles(),
                "delta {delta} under {engine:?}: the two engines parted \
                     while warming, before the timer was ever armed"
            );
            let cfg = Config::cortex_a53();
            for cpu in [&interp, &jit] {
                let mut sys = cpu.sysregs();
                sys.cntp_ctl = 1;
                sys.cntp_cval = cfg.counter_at(cpu.cycles()) + delta;
                cpu.set_sysregs(sys);
            }
            for n in 0..3 {
                assert_eq!(
                    interp.run_budget(4096),
                    jit.run_budget(4096),
                    "delta {delta}, quantum {n} under {engine:?}"
                );
            }
            assert_eq!(
                interp.sysregs().elr_el1,
                jit.sysregs().elr_el1,
                "ELR_EL1 at delta {delta} under {engine:?}: the two engines \
                     took the generic timer's interrupt at different \
                     instructions"
            );
            assert_eq!(interp.pc(), jit.pc(), "the pc at delta {delta}");
            assert_eq!(
                interp.cycles(),
                jit.cycles(),
                "the cycle counter at delta {delta}"
            );
            assert_eq!(
                interp.cycle_debt(),
                jit.cycle_debt(),
                "the carried overrun at delta {delta}"
            );
            for n in 0..31 {
                assert_eq!(interp.x(n), jit.x(n), "x{n} at delta {delta}");
            }
            if interp.sysregs().elr_el1 != 0 {
                taken += 1;
            }
            let stats = jit.jit_stats().expect("a jit core");
            assert!(stats.blocks > 0, "no block ran at delta {delta}");
        }
        assert!(
            taken > 0,
            "the timer never fired under {engine:?}, so this proves nothing"
        );
    }
}

#[test]
fn the_generic_timer_is_taken_at_the_same_instruction_across_a_tlbi() {
    // The defect [`Admitted::leave`] exists for, and it is not the one the test
    // above covers. There the comparator is crossed by a tick a *block*
    // charged, and `IrHost::spent` sees it. Here it is crossed by the
    // entry translation `admit` charges **after** it has looked for a
    // pending interrupt and **before** `Host::new` computes the edge — and
    // `Exec::timer_edge` answers `u64::MAX` for a comparator already
    // crossed, so the run took that for its edge and no boundary inside it
    // ever left. The interrupt waited for the next chained boundary's
    // `admit`, two guest instructions further on.
    //
    // It takes a cold *instruction-fetch* translation to open, which on
    // this core only a `TLBI` produces — `mmu::Tlb` keeps fetch, load and
    // store entries in three separate sets, so no amount of data-side
    // pressure evicts a code page. `tests/engine_longrun.rs` reaches it
    // from a synthetic guest in 0.417 s and a forty-second arm64 Linux
    // boot does not reach it at all, which is why this sweeps the arming
    // offset instead of naming one: `Config::cortex_a53` divides the
    // counter by one, so every tick is a comparator and the walk is two or
    // three of them wide. Somewhere in the sweep the edge lands inside it.
    timer_across_a_cold_walk(&TLBI_LOOP, &[]);
}

/// [`TLBI_LOOP`] with its tail on the **next page**, so the walk the
/// timer has to be able to fire inside is a *chained* boundary's.
///
/// `TLBI_LOOP` reaches `admit` through [`advance`]'s prologue and
/// nothing else: one page, one entry translation per run. The `b` here
/// leaves the page mid-chain, so the successor's entry translation
/// happens inside `Frontend::enter` instead — the same window at the
/// other call site, and the one a single-page loop cannot reach.
const TLBI_PAGE_LOOP: [u32; 5] = [
    0x9100_0400, // add  x0, x0, #1
    0x8b00_0021, // add  x1, x1, x0
    0xd508_871f, // tlbi vmalle1        ; every pass makes both pages cold
    0x8b01_0042, // add  x2, x2, x1
    0x1400_03fc, // b    .+0xff0        ; to 0x1000, the next page
];

/// The other page of [`TLBI_PAGE_LOOP`], at `0x1000`.
const TLBI_PAGE_LOOP_TAIL: [u32; 4] = [
    0x8b02_0063, // add  x3, x3, x2
    0x8b03_0084, // add  x4, x4, x3
    0x8b04_00a5, // add  x5, x5, x4
    0x17ff_fbfd, // b    .-0x100c       ; back to 0
];

#[test]
fn the_generic_timer_is_taken_at_the_same_instruction_across_a_chained_page() {
    // The other call site, and — for the *timer* — the one that needs no
    // fix. `admit` runs from `advance`'s prologue and from
    // `Frontend::enter`, and only the first is on a single-page loop: a
    // chain that never leaves its page re-enters through a translation
    // that hits. Here it does not, so the walk happens inside `enter`,
    // after `Dispatcher::run` has already asked `IrHost::spent` for this
    // block. `Host::timer_edge` covers it anyway, and that is the point
    // worth pinning: it is an absolute cycle count, so a walk that pushes
    // the counter past it is caught by the very next boundary's
    // comparison rather than needing to be noticed when it happens.
    // `Admitted::leave` is what the same call site needs for a line a
    // walk's *reads* raise, which has no second chance — see
    // `a_walk_that_raises_an_interrupt_is_taken_where_the_interpreter_takes_it`.
    timer_across_a_cold_walk(&TLBI_PAGE_LOOP, &TLBI_PAGE_LOOP_TAIL);
}

/// A level-1 translation table that lives **in a device** rather than in
/// DRAM, and asserts this core's `IRQ` line on the `at`-th walk that reads
/// it.
///
/// The other half of the window [`Admitted::leave`] closes, and the half
/// the timer cannot reach. `TTBR0_EL1` is a guest-written register and
/// `mmu`'s walker masks it rather than range-checking it, and the
/// descriptors come back through the ordinary [`AddressSpace`] with
/// `MemAttrs::debug` clear, so whatever is mapped there answers.
///
/// Nothing on `arm64-virt` can *be* that thing today, and it is worth
/// being exact about why: a descriptor read is always [`Width::U64`], and
/// `arm.gic`'s distributor accepts `U8`..`U32` and its CPU interface only
/// `U32`, so a walk over `GICC_IAR` takes an external abort instead of
/// acknowledging an interrupt. That is a width constraint on one device on
/// one board, not a property of this core — `riscv.clint` and `pc.hpet`
/// both take the width their architecture's walk uses — so the engine
/// closes the window rather than leaning on it.
#[derive(Debug)]
struct TableThatRaises {
    cpu: rsemu_core::sync::Mutex<alloc::sync::Weak<Cpu>>,
    /// How many walks have read it, and which one raises.
    seen: rsemu_core::sync::AtomicU64,
    at: u64,
}

impl rsemu_core::space::MemOps for TableThatRaises {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        // Only index 0 is ever asked for: a level-1 entry covers 1 GiB and
        // every virtual address this fixture uses is in the first of them.
        let word = if offset == 0 {
            DEVICE_L2 | desc::VALID | desc::TABLE
        } else {
            0
        };
        for (i, byte) in dst.iter_mut().enumerate() {
            *byte = (word >> (8 * i)) as u8;
        }
        if attrs.debug {
            return Ok(());
        }
        if self.seen.fetch_add(1, rsemu_core::sync::Ordering::Relaxed) == self.at
            && let Some(cpu) = self.cpu.lock().upgrade()
        {
            cpu.set_interrupt(Lines::IRQ, true);
        }
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        Ok(())
    }
}

/// Where [`TableThatRaises`] is mapped, and therefore what `TTBR0_EL1`
/// points at: just past the RAM, so nothing overlaps.
const DEVICE_L1: u64 = RAM;

/// The level-2 table [`TableThatRaises`]'s one descriptor points at, in
/// RAM. Its entry 0 is a 2 MiB identity block, which covers every page
/// this fixture uses.
const DEVICE_L2: u64 = 0x3_0000;

/// A core running [`TLBI_PAGE_LOOP`] whose level-1 table is a device.
fn walking_core(engine: Engine, at: u64) -> Arc<Cpu> {
    let ram = Arc::new(RamStore::new(RAM));
    write_words(&ram, 0, &TLBI_PAGE_LOOP);
    write_words(&ram, 0x1000, &TLBI_PAGE_LOOP_TAIL);
    // The handler `timer_across_a_cold_walk` installs: mask the source,
    // then stop, so `ELR_EL1` records where the interrupt was taken.
    write_words(&ram, VBAR + IRQ_VECTOR, &[0xd503_42df, 0x1400_0000]);
    // Level 2, entry 0: a 2 MiB identity block.
    write_words(&ram, DEVICE_L2, &[(desc::VALID | desc::AF) as u32, 0]);
    let table = Arc::new(TableThatRaises {
        cpu: rsemu_core::sync::Mutex::with_rank(
            rsemu_core::sync::LockRank::LEAF,
            alloc::sync::Weak::new(),
        ),
        seen: rsemu_core::sync::AtomicU64::new(0),
        at,
    });
    let space = AddressSpace::new("mem", 64);
    {
        let mut topo = space.topology();
        topo.map_with_perms(Region::ram("ram", ram), 0, Perms::RWX)
            .expect("nothing else is mapped");
        topo.map(
            Region::io(
                "table",
                0x1000,
                Arc::clone(&table) as Arc<dyn rsemu_core::space::MemOps>,
            ),
            DEVICE_L1,
        )
        .expect("it does not overlap the RAM");
    }
    let cpu = Arc::new(Cpu::new(Config::cortex_a53().with_reset_vector(0)).with_engine(engine));
    cpu.attach_space(Arc::new(space));
    let mut sys = cpu.sysregs();
    sys.ttbr0 = DEVICE_L1;
    // T0SZ = T1SZ = 25 (39-bit halves), TG1 = 0b10 (the 4 KiB granule) —
    // `enable_mmu`'s, so the walk starts at level 1 and the device's one
    // descriptor is the top of it.
    sys.tcr = 25 | (25 << 16) | (0b10 << 30);
    sys.sctlr |= sctlr::M;
    sys.daif = 0;
    sys.vbar_el1 = VBAR;
    cpu.set_sysregs(sys);
    *table.cpu.lock() = Arc::downgrade(&cpu);
    cpu
}

#[test]
fn a_walk_that_raises_an_interrupt_is_taken_where_the_interpreter_takes_it() {
    // The half of the entry-translation window the generic timer cannot
    // demonstrate. A walk whose *ticks* cross the comparator is caught at
    // a chained boundary anyway, because `Host::timer_edge` is an absolute
    // cycle count and the very next comparison sees it; a walk whose
    // *reads* raise a line has no such second chance, and before
    // `Admitted::leave` nothing looked between `Exec::pending_interrupt`
    // and the block's first instruction. Sweeping which walk raises puts
    // the line on `advance`'s prologue translation and on a chained
    // boundary's in turn.
    for engine in [Engine::Jit, Engine::JitHost] {
        let mut taken = 0usize;
        for at in 0..8u64 {
            let interp = walking_core(Engine::Interp, at);
            let jit = walking_core(engine, at);
            for n in 0..6 {
                assert_eq!(
                    interp.run_budget(4096),
                    jit.run_budget(4096),
                    "walk {at}, quantum {n} under {engine:?}"
                );
            }
            assert_eq!(
                interp.sysregs().elr_el1,
                jit.sysregs().elr_el1,
                "ELR_EL1 at walk {at} under {engine:?}: the two engines took \
                     the interrupt at different instructions"
            );
            assert_eq!(interp.pc(), jit.pc(), "the pc at walk {at}");
            assert_eq!(
                interp.cycles(),
                jit.cycles(),
                "the cycle counter at walk {at}"
            );
            assert_eq!(
                interp.cycle_debt(),
                jit.cycle_debt(),
                "the carried overrun at walk {at}"
            );
            for n in 0..31 {
                assert_eq!(interp.x(n), jit.x(n), "x{n} at walk {at}");
            }
            if interp.sysregs().elr_el1 != 0 {
                taken += 1;
            }
            let stats = jit.jit_stats().expect("a jit core");
            assert!(stats.blocks > 0, "no block ran at walk {at}");
        }
        assert!(
            taken > 0,
            "the line never came up under {engine:?}, so this proves nothing"
        );
    }
}

#[test]
fn an_interrupt_is_taken_at_the_same_instruction_by_both_engines() {
    // Nothing in the lifted subset can raise one, so an interrupt is
    // looked for at every block boundary rather than every instruction —
    // and a translated core that skipped that check would take it up to
    // sixty-four instructions late. Asserted rather than argued.
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = core(Engine::Interp, &LOOP);
        let jit = core(engine, &LOOP);
        for cpu in [&interp, &jit] {
            // `PSTATE.DAIF` is all set out of reset, so an IRQ routed to
            // EL1 and taken at EL1 would be masked.
            let mut sys = cpu.sysregs();
            sys.daif = 0;
            sys.vbar_el1 = VBAR;
            cpu.set_sysregs(sys);
            // A handler that masks the line and **stops**, at the
            // "current EL with SP_ELx, IRQ" slot. Without one the guest
            // executes the zeroed vector, takes a second exception, and
            // overwrites `ELR_EL1` with the vector's own address — which
            // is the same fixed point whenever the first interrupt was
            // taken, so the column under test converges and the comparison
            // proves nothing. A mutation pass found exactly that: dropping
            // the interrupt check from `admit` survived until this handler
            // was here. `MSR DAIFSet, #2` before the `WFI` is the other
            // half: the line is level-triggered and nothing lowers it, so
            // an unmasked handler would be re-entered and `ELR_EL1` would
            // converge on the handler's own address instead. The `B .` is
            // the third half: `WFI` does **not** stall while a line is
            // asserted, masked or not — a pending interrupt is a wake-up
            // event whatever `PSTATE.I` says (DDI 0487 D1) — so a handler
            // that ended in one would run off into the zeroed page after
            // it.
            let space = cpu.space().expect("the core has its space");
            for (n, word) in [0xd503_42dfu64, 0x1400_0000].iter().enumerate() {
                space
                    .write(
                        VBAR + IRQ_VECTOR + 4 * n as u64,
                        Width::U32,
                        *word,
                        MemAttrs::DEFAULT,
                    )
                    .expect("inside RAM");
            }
        }
        for _ in 0..2 {
            interp.run_budget(4096);
            jit.run_budget(4096);
        }
        interp.set_interrupt(Lines::IRQ, true);
        jit.set_interrupt(Lines::IRQ, true);
        for n in 0..4 {
            assert_eq!(
                interp.run_budget(4096),
                jit.run_budget(4096),
                "quantum {n} after the interrupt, under {engine:?}"
            );
        }
        assert_eq!(interp.pc(), jit.pc(), "the pc under {engine:?}");
        assert_eq!(
            interp.sysregs().elr_el1,
            jit.sysregs().elr_el1,
            "ELR_EL1 under {engine:?}: the two engines took the interrupt at \
                 different instructions"
        );
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
        assert_ne!(interp.sysregs().elr_el1, 0, "the interrupt was taken");
        assert_eq!(
            interp.pc(),
            VBAR + IRQ_VECTOR + 4,
            "the core is spinning in the handler"
        );
        assert!(
            interp.sysregs().elr_el1 < 4 * LOOP.len() as u64,
            "ELR_EL1 is {:#x}, which is not an instruction of the program: \
                 the interrupt reached the handler by some other door and the \
                 column this test compares has converged on a fixed point",
            interp.sysregs().elr_el1
        );
    }
}

#[test]
fn a_chain_is_bounded_by_the_stated_safe_point_number() {
    // `Cpu::run_budget` tests the exit flag between calls to `advance`, so
    // a chain is how long a raised flag can go unhonoured. The bound is
    // `CHAIN` blocks, and this asserts the dispatcher is actually given it.
    assert_eq!(CHAIN, 16);
    assert_eq!(lift::MAX_INSNS, 64);
}

#[test]
fn the_subset_table_remembers_a_block_and_a_non_block_apart() {
    let mut subset = Subset::new();
    assert_eq!(subset.get(0x1000, 7), None, "unknown is not the same as no");
    subset.put(0x1000, 7, false);
    assert_eq!(subset.get(0x1000, 7), Some(false));
    // A different world at the same PC is a different answer.
    assert_eq!(subset.get(0x1000, 8), None);
    subset.put(0x1000, 7, true);
    assert_eq!(subset.get(0x1000, 7), Some(true));
    subset.clear();
    assert_eq!(subset.get(0x1000, 7), None);
}

#[test]
fn a_bare_block_and_a_paged_one_key_differently() {
    assert_eq!(key_origin(false, 0x4000), Origin::Bare);
    assert_eq!(
        key_origin(true, 0x4123),
        Origin::Paged { generation: 4 },
        "the key is the physical page, not the offset within it"
    );
}

/// `CASP` is outside the lifted subset like every other atomic, so a
/// translating core hands it to the interpreter between two blocks
/// (rsemu/rsemu#329). The pair holds `(n, !n)` and both halves are read back.
#[test]
fn a_compare_and_swap_pair_is_the_interpreters_under_every_engine() {
    const PAIR: u64 = 0x1000;
    let program = [
        0xd282_0007, // movz x7, #0x1000
        0xa940_0ce2, // ldp  x2, x3, [x7]     ; the loop starts here
        0x9100_0444, // add  x4, x2, #1
        0xaa24_03e5, // mvn  x5, x4
        0x4822_7ce4, // casp x2, x3, x4, x5, [x7]
        0x8b02_0129, // add  x9, x9, x2
        0x17ff_fffb, // b    .-20
    ];
    let build = |engine| {
        let ram = Arc::new(RamStore::new(RAM));
        write_words(&ram, 0, &program);
        write_words(&ram, PAIR + 8, &[u32::MAX, u32::MAX]);
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", ram), 0)
            .expect("nothing else is mapped");
        let cpu = Cpu::new(Config::neoverse_n1().with_reset_vector(0)).with_engine(engine);
        cpu.attach_space(Arc::new(space));
        cpu
    };
    for engine in [Engine::Jit, Engine::JitHost] {
        let (interp, jit) = agree_built(engine, build, 1000, 8);
        let read = |cpu: &Cpu, at: u64| {
            cpu.space()
                .expect("attached")
                .read(at, Width::U64, MemAttrs::DEFAULT)
                .expect("in range")
        };
        let n = read(&interp, PAIR);
        assert!(n > 100, "the loop ran");
        assert_eq!(read(&interp, PAIR + 8), !n);
        assert_eq!((read(&jit, PAIR), read(&jit, PAIR + 8)), (n, !n));
        let stats = jit.jit_stats().expect("a jit core");
        assert!(stats.blocks > 0 && stats.interpreted > 100, "{stats:?}");
    }
}
