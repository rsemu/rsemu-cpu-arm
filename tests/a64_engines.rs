//! One AArch64 board under all three execution engines, and the claim that
//! they are the same machine.
//!
//! `ROADMAP.md` §0: *"a bit-identical state hash … across the interpreter and
//! the JIT for the same guest"*. `src/cpu/arm/a64/differential.rs` asserts
//! something one level below that — a block, a register, a flag, a tick — and
//! `src/cpu/arm/a64/engine.rs`'s own tests assert it for a bare core; until
//! `engine = "jit"` reached the dispatcher there was no *machine* to hash.
//! There is now, and this is the assertion the roadmap actually wrote down. It
//! is `tests/riscv_virt_engines.rs` and `tests/x86_engines.rs` for the other
//! two cores, deliberately in the same shape:
//!
//! * the same board, the same guest, the same number of quanta, under
//!   `engine = "interp"`, `engine = "jit"` and `engine = "jit-host"`, hashes to
//!   the same number at **every** checkpoint — not at the end only, because a
//!   divergence that shows up at the last checkpoint is a different bug from
//!   one that shows up at the first;
//! * a snapshot taken under one engine restores under the other and carries on
//!   to the same hash, which is a property of the snapshot rather than of the
//!   engines: nothing engine-specific is in one.
//!
//! # What forty quanta cannot see, and where that lives now
//!
//! Two engine defects went through every test in this file. One first parted
//! from the interpreter at **15.04 s** of guest time and the other at
//! **23.46 s** (`docs/platforms/arm64-virt.md`); both moved *where a quantum
//! ends* rather than what an instruction computes, and forty quanta of the loop
//! below is about four hundred microseconds of guest time. Re-introducing
//! either one leaves this file green — that was measured, not assumed
//! (`docs/testing/long-run.md`).
//!
//! So this file is the cheap per-commit check that the engines are the same
//! machine at all, and [`tests/engine_longrun.rs`](../engine_longrun.rs) is the
//! gate: the same comparison, one quantum at a time, over minutes of a real
//! kernel boot, naming the first quantum anything parts. Keep both. This one
//! costs 80 ms and catches a broken engine immediately; that one costs minutes
//! and a fetched kernel and catches the rest.
//!
//! # Why the board is built here rather than taken from `machines/`
//!
//! `machines/arm64-virt.machine` wants a kernel image, which cannot be
//! committed here, and `machines/a64-mini.machine` wants a firmware. (Its
//! `engine` *is* a `param` — that is what `tests/engine_longrun.rs` overrides
//! for the kernel gate — but a board with no guest to run compares nothing.)
//! So this file builds the smallest machine that is entirely inside
//! the lifted subset: a clock, RAM and a core — which is also what makes the
//! comparison about the engines and nothing else.
//!
//! The guest is a loop rather than a program: an add, a store, a load, an
//! exclusive-or and a direct backward branch, with its scratch word on a
//! **different page** from its code so the store does not invalidate the block
//! it sits in. Every instruction is inside the lifted subset and the back edge
//! is a direct `B`, so the JIT really does translate, cache, chain and
//! re-serve blocks here — asserted through `Cpu::jit_stats`, not assumed.

#![cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]

mod common;

use std::sync::Arc;

use crate::common::machine::{Machine, build};
use rsemu_core::Captured;
use rsemu_core::space::MemAttrs;
use rsemu_core::value::Width;
use rsemu_cpu_arm::a64::Cpu;

/// The smallest AArch64 machine there is: a clock, RAM and a core.
const SOURCE: &str = r#"
machine "a64-engines" {
  param engine = "interp"
  param ram = 1M
  osc cpu = 100000000 Hz
  space mem { width = 64 }
  object cpu0 "cpu.arm.a64" {
    clock  = cpu
    space  = mem
    engine = engine
    cpu    = "cortex-a53"
    reset  = 0x00000000
  }
  object dram "ram" { size = ram }
  map mem 0x00000000 size ram = dram
}
"#;

/// Where the guest program is written, which is the board's reset vector.
const PROGRAM: u64 = 0;

/// A counting loop whose scratch word is on a different page from its code.
///
/// Every instruction is inside the lifted subset — `MOVZ`, `ADD` immediate, a
/// store, a load, a shifted-register `EOR` and a direct `B` — so a translated
/// core translates all of it, and the store ends each block, so the loop is a
/// **chain** of short blocks rather than one long one.
const LOOP: [u32; 7] = [
    0xd282_0007, // movz x7, #0x1000     ; the scratch page
    0xd280_0005, // movz x5, #0
    0x9100_04a5, // add  x5, x5, #1      ; the loop starts here
    0xf900_00e5, // str  x5, [x7]
    0xf940_00e6, // ldr  x6, [x7]
    0xca05_0108, // eor  x8, x8, x5
    0x17ff_fffc, // b    .-16
];

/// Build the board on `engine`, with the program in RAM.
///
/// `tag` names the machine, because two of them live in one process.
fn board(engine: &str, tag: &str) -> (Machine, Arc<Cpu>) {
    let cpus: Arc<Captured<Cpu>> = Arc::new(Captured::new());
    let kept = Arc::clone(&cpus);
    let mut bindings = crate::common::machine::catalog::bindings().expect("this build's bindings");
    bindings.replace("cpu.arm.a64", move |props| {
        let cpu = Arc::new(Cpu::from_props(props)?);
        kept.push(&cpu);
        Ok(cpu)
    });
    let options = crate::common::machine::BuildOptions::new()
        .with_classes(crate::common::machine::catalog::classes())
        .with_bindings(bindings)
        .with_param("engine", engine);
    let registry = crate::common::machine::catalog::registry().expect("this build's registry");
    let machine = build(&format!("a64-engines.{tag}"), SOURCE, &registry, &options)
        .unwrap_or_else(|e| panic!("the board does not build with engine={engine}: {e}"));
    let cpu = cpus.take().expect("the binding captured the core");

    // `build` realizes **and resets**, and a cold reset zeroes RAM, so the
    // program goes in afterwards.
    let space = cpu.space().expect("the core has its space");
    for (i, word) in LOOP.iter().enumerate() {
        space
            .write(
                PROGRAM + 4 * i as u64,
                Width::U32,
                u64::from(*word),
                MemAttrs::DEFAULT,
            )
            .expect("the program fits in RAM");
    }
    (machine, cpu)
}

/// Run `quanta` quanta, taking a state hash every `every` of them.
fn hashes(machine: &mut Machine, quanta: usize, every: usize) -> Vec<u64> {
    let mut out = Vec::new();
    for n in 0..quanta {
        machine.run_quantum().expect("the machine runs");
        if (n + 1) % every == 0 {
            out.push(machine.state_hash().expect("the machine hashes"));
        }
    }
    out
}

#[test]
fn every_engine_hashes_to_the_same_machine_at_every_checkpoint() {
    let (mut interp, _) = board("interp", "interp");
    let want = hashes(&mut interp, 40, 4);
    // A guard on the checkpoint arithmetic rather than on the guest: a change
    // that quietly took ten checkpoints down to one would still pass below.
    assert_eq!(want.len(), 10);

    for engine in ["jit", "jit-host"] {
        let (mut machine, cpu) = board(engine, engine);
        let got = hashes(&mut machine, 40, 4);
        for (n, (a, b)) in want.iter().zip(&got).enumerate() {
            assert_eq!(
                a, b,
                "checkpoint {n} under engine={engine}: {a:#018x} interpreted, {b:#018x} \
                 translated. ROADMAP.md §0 requires a bit-identical state hash across \
                 the interpreter and the JIT for the same guest"
            );
        }
        let stats = cpu.jit_stats().expect("a translated core has statistics");
        assert!(
            stats.blocks > 0,
            "engine={engine} executed no translated block at all, so the \
             comparison above compared two interpreters"
        );
        assert!(
            stats.retired > stats.interpreted,
            "engine={engine} retired {} instructions inside blocks against {} \
             interpreted, which is not a translated run",
            stats.retired,
            stats.interpreted
        );
        if engine == "jit" {
            assert_eq!(
                stats.compiled, 0,
                "the portable backend must compile nothing; `jit-host` is what asks \
                 for the code generator"
            );
        }
    }
}

#[test]
fn the_host_code_generator_actually_compiles_where_the_build_has_one() {
    let (mut machine, cpu) = board("jit-host", "hostcode");
    for _ in 0..40 {
        machine.run_quantum().expect("the machine runs");
    }
    let stats = cpu.jit_stats().expect("a translated core has statistics");
    assert!(stats.blocks > 0, "no block ran");
    let compiled = stats.compiled;
    if cfg!(any(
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
    )) {
        assert!(
            compiled > 0,
            "this build has a host code generator and it compiled nothing"
        );
    } else {
        assert_eq!(
            compiled, 0,
            "this build has no host code generator, so `jit-host` is `jit`"
        );
    }
}

#[test]
fn the_engine_property_is_read_rather_than_accepted_and_ignored() {
    // A value nothing implements must be refused by name, not silently
    // interpreted — an engine that is not the one you asked for is a
    // measurement that quietly means nothing.
    let options = crate::common::machine::BuildOptions::new()
        .with_classes(crate::common::machine::catalog::classes())
        .with_bindings(crate::common::machine::catalog::bindings().expect("this build's bindings"))
        .with_param("engine", "tier1");
    let registry = crate::common::machine::catalog::registry().expect("this build's registry");
    let err = build("a64-engines.bad", SOURCE, &registry, &options)
        .expect_err("`engine = \"tier1\"` names no engine");
    let text = format!("{err}");
    assert!(text.contains("engine"), "{text}");
    assert!(text.contains("interp"), "{text}");
    assert!(text.contains("jit"), "{text}");
}

#[test]
fn a_snapshot_crosses_from_one_engine_to_the_other_and_carries_on_the_same() {
    let (mut interp, _) = board("interp", "snap.interp");
    let (mut jit, _) = board("jit", "snap.jit");

    for _ in 0..12 {
        interp.run_quantum().expect("the machine runs");
    }
    let taken = interp.save().expect("the machine saves");
    jit.load(&taken).expect("the snapshot restores");
    assert_eq!(
        interp.state_hash().expect("hashes"),
        jit.state_hash().expect("hashes"),
        "a snapshot taken under the interpreter must restore under the JIT to \
         the same state"
    );
    assert_eq!(hashes(&mut interp, 20, 5), hashes(&mut jit, 20, 5));

    // And the other direction, which is the one that catches derived state —
    // a block cache filled from the old RAM — leaking into a snapshot.
    let taken = jit.save().expect("the machine saves");
    interp.load(&taken).expect("the snapshot restores");
    assert_eq!(
        interp.state_hash().expect("hashes"),
        jit.state_hash().expect("hashes")
    );
    assert_eq!(hashes(&mut jit, 20, 5), hashes(&mut interp, 20, 5));
}

/// A host's observer: stops the machine for every store of a multiple of five.
#[derive(Debug, Default)]
struct StopOnFives {
    seen: std::sync::Mutex<Vec<u64>>,
}

impl rsemu_core::exec::observe::AccessObserver for StopOnFives {
    fn access(
        &self,
        access: &rsemu_core::exec::observe::MemAccess,
    ) -> rsemu_core::exec::observe::Verdict {
        use rsemu_core::exec::observe::Verdict;
        let value = access.value().expect("a doubleword");
        self.seen.lock().unwrap().push(value);
        if value.is_multiple_of(5) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// A write watchpoint on the loop's scratch word, attached through the
/// machine, on `engine`. Returns the board, its core and the observer.
fn watched_board(engine: &str, tag: &str) -> (Machine, Arc<Cpu>, Arc<StopOnFives>) {
    use rsemu_core::exec::observe::{AccessKinds, AccessWatch, WatchSet};
    let (mut machine, cpu) = board(engine, tag);
    let observer = Arc::new(StopOnFives::default());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x1000..0x1008);
    let mut attached = 0;
    for index in 0..machine.devices().len() {
        let kinds = machine.devices()[index].device().access_watch_kinds();
        if kinds.contains(set.kinds()) {
            let watch = AccessWatch::new(set.clone(), observer.clone());
            assert!(machine.attach_access_watch(index, Some(watch)));
            attached += 1;
        }
    }
    assert_eq!(attached, 1, "the core, and nothing else, observes stores");
    (machine, cpu, observer)
}

/// `core::exec::observe`, "Stopping a core the machine runs": the machine's
/// run returns short of its deadline on the instruction an observer stopped
/// on, under every engine, at the same instant however the run is cut up.
#[test]
fn a_watch_attached_through_the_machine_stops_it_on_the_instruction() {
    use rsemu_core::clock::GlobalTime;
    use rsemu_core::exec::{Access, ExitReason};

    let deadline = GlobalTime::from_nanos(50_000_000);
    let mut reference = None;
    for (engine, stepped) in [
        ("interp", false),
        ("interp", true),
        ("jit", false),
        ("jit", true),
        ("jit-host", false),
    ] {
        let tag = format!("watch-{engine}-{stepped}");
        let (mut machine, cpu, observer) = watched_board(engine, &tag);
        let mut stops = Vec::new();
        for fives in 1..=3u64 {
            let found = loop {
                if stepped {
                    machine.run_quantum().expect("the machine runs");
                } else {
                    machine.run_until(deadline).expect("the machine runs");
                }
                let found = machine.take_access_stops();
                if !found.is_empty() {
                    break found;
                }
                assert!(machine.now() < deadline, "{tag}: ran to the deadline");
            };
            assert_eq!(found.len(), 1, "{tag}");
            let exit = found[0].exit;
            assert_eq!(exit.reason, ExitReason::WATCH, "{tag}");
            assert_eq!((exit.pc, exit.len), (PROGRAM + 12, 4), "{tag}: the str");
            assert_eq!(
                (exit.address, exit.access, exit.detail),
                (0x1000, Access::Write, 8),
                "{tag}"
            );
            assert_eq!(cpu.pc(), PROGRAM + 16, "{tag}: nothing ran after it");
            assert_eq!(cpu.x(5), 5 * fives, "{tag}");
            assert_eq!(cpu.x(6), 5 * fives - 1, "{tag}: the load has not run");
            assert!(machine.take_access_stops().is_empty(), "{tag}: once");
            stops.push((
                machine.now(),
                machine.state_hash().expect("the machine hashes"),
            ));
        }
        assert_eq!(
            *observer.seen.lock().unwrap(),
            (1..=15).collect::<Vec<u64>>(),
            "{tag}: every store, in order, and none past the last stop"
        );
        match &reference {
            None => reference = Some(stops),
            Some(want) => assert_eq!(&stops, want, "{tag} parted from the first run"),
        }
    }
}

/// A watch that is attached and taken away again leaves no trace: the
/// machine is the one that never had it.
#[test]
fn a_detached_watch_leaves_the_machine_as_it_was() {
    for engine in ["interp", "jit", "jit-host"] {
        let (mut plain, _) = board(engine, &format!("plain-{engine}"));
        let want = hashes(&mut plain, 20, 4);
        let (mut machine, _, observer) = watched_board(engine, &format!("detached-{engine}"));
        for index in 0..machine.devices().len() {
            assert!(machine.attach_access_watch(index, None));
        }
        assert_eq!(hashes(&mut machine, 20, 4), want, "{engine}");
        assert!(machine.take_access_stops().is_empty());
        assert!(observer.seen.lock().unwrap().is_empty());
    }
}
