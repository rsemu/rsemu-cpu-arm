//! A system counter the embedder attaches ([`Cpu::attach_counter`]): several
//! cores reading one count, the timers compared against it, and nothing of
//! it in the saved state.

use rsemu_core::sync::{AtomicU64, Ordering};

use super::*;
use crate::counter::{ClockCounter, CounterSource, POLL};

/// A core on `engine` over RAM of its own holding `program`.
fn core(engine: &str, cntfrq: u64, cntdiv: u64, program: &[u32]) -> Harness {
    let props = Props::new()
        .with("engine", engine)
        .with("cntfrq", cntfrq)
        .with("cntdiv", cntdiv);
    let cpu = Cpu::from_props(&props).expect("a core this build can run");
    let h = Harness::new(Config::cortex_a53(), program);
    cpu.attach_space(h.cpu.space().expect("the harness mapped RAM"));
    Harness { cpu, ram: h.ram }
}

fn saved(h: &Harness) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        h.cpu.save(&mut chunk).unwrap();
    }
    w.to_vec().unwrap()
}

/// Reads both counts and the frequency, round and round.
fn reader() -> [u32; 5] {
    [
        mrs(key(SysReg::Cntvct), 2),
        mrs(key(SysReg::Cntpct), 3),
        mrs(key(SysReg::Cntfrq), 5),
        add_imm(1, 4, 4, 1),
        b(-16),
    ]
}

/// Two cores handed one source read one count, whatever each has run: the
/// second never reads less than the first just did, on any engine, and
/// neither count is its own cycles.
#[test]
fn two_cores_sharing_a_source_read_one_monotonic_count() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for &engine in engines() {
        let source = Arc::new(AtomicU64::new(0));
        // Different divisors: derived from their own cycles the two counts
        // would not even run at the same rate.
        let a = core("interp", 1_000_000, 1, &reader());
        let b = core(engine, 1_000_000, 7, &reader());
        a.cpu.attach_counter(source.clone());
        b.cpu.attach_counter(source.clone());
        let mut last = 0u64;
        for round in 0..400 {
            for (h, long) in [(&a, 2000), (&b, 40)] {
                let count = source.fetch_add(next() % 1000, Ordering::Relaxed) + 1;
                source.store(count, Ordering::Relaxed);
                // At least one whole turn of the loop.
                h.cpu.run_budget(16 + next() % long);
                let (virt, phys) = (h.cpu.x(2), h.cpu.x(3));
                assert_eq!(virt, count, "{engine} round {round}: CNTVCT_EL0");
                assert_eq!(phys, count, "{engine} round {round}: CNTPCT_EL0");
                assert!(virt >= last, "{engine} round {round}: went backwards");
                last = virt;
                assert_eq!(a.cpu.counter(), count);
                assert_eq!(b.cpu.counter(), count);
                // A cell has no rate: the register is the board's.
                assert_eq!(h.cpu.x(5), 1_000_000);
            }
        }
        assert_ne!(a.cpu.cycles(), b.cpu.cycles());
        assert!(a.cpu.x(4) > 0 && b.cpu.x(4) > 0);
    }
}

/// A source that knows its rate is what `CNTFRQ_EL0` reads while it is
/// attached, and the count follows the clock it was given.
#[test]
fn a_clock_counter_gives_the_count_and_the_frequency() {
    #[derive(Debug, Default)]
    struct Stepped(AtomicU64);
    impl rsemu_core::sched::HostClock for Stepped {
        fn monotonic_nanos(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }
    for &engine in engines() {
        let clock = Arc::new(Stepped::default());
        let source = Arc::new(ClockCounter::new(clock.clone(), 24_000_000));
        let h = core(engine, 1_000_000, 3, &reader());
        h.cpu.attach_counter(source.clone());
        clock.0.store(2_000_000_000, Ordering::Relaxed);
        h.cpu.run_budget(64);
        assert_eq!(h.cpu.x(2), 48_000_000, "{engine}");
        assert_eq!(h.cpu.x(5), 24_000_000, "{engine}");
        assert_eq!(h.cpu.counter(), source.ticks());
        // Detached, the core counts for itself again and the register is
        // the board's again.
        let back = h.cpu.detach_counter().expect("the source");
        assert_eq!(back.hz(), Some(24_000_000));
        assert!(h.cpu.detach_counter().is_none());
        h.cpu.run_budget(64);
        assert_eq!(h.cpu.x(5), 1_000_000, "{engine}");
        assert_eq!(h.cpu.counter(), h.cpu.cycles() / 3);
        assert!(h.cpu.x(2) <= h.cpu.cycles() / 3, "{engine}");
    }
}

/// A core arming one timer `ahead` counts from now, in a loop, whose handler
/// disarms both and counts in `x4`.
fn expiring(engine: &str, virt: bool, ahead: u32) -> Harness {
    let (tval, ctl) = if virt {
        (SysReg::CntvTval, SysReg::CntvCtl)
    } else {
        (SysReg::CntpTval, SysReg::CntpCtl)
    };
    let h = core(
        engine,
        1_000_000,
        1,
        &[
            movz(1, 0, ahead, 0),
            msr(key(tval), 0),
            movz(1, 1, 1, 0),
            msr(key(ctl), 1),
            add_imm(1, 2, 2, 1), // 1:
            add_imm(1, 3, 3, 3),
            b(-8),
        ],
    );
    h.write_program(
        0x4280,
        &[
            msr(key(SysReg::CntpCtl), 31),
            msr(key(SysReg::CntvCtl), 31),
            add_imm(1, 4, 4, 1),
            b(-4),
        ],
    );
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0;
    h.cpu.set_sysregs(regs);
    h
}

/// With a source attached a timer fires when the *source's* count reaches
/// the comparator: not while it stands still, however long the core runs,
/// and at once when it gets there. Every engine takes the interrupt on the
/// instruction the interpreter does, and saves what the interpreter saves.
#[test]
fn a_timer_fires_against_the_attached_count_under_every_engine() {
    for virt in [false, true] {
        let source = Arc::new(AtomicU64::new(1000));
        let cores: Vec<Harness> = engines()
            .iter()
            .map(|engine| {
                let h = expiring(engine, virt, 40);
                h.cpu.attach_counter(source.clone());
                h
            })
            .collect();
        // Derived from its own cycles, forty counts would have passed in the
        // first of these.
        for count in [1000u64, 1000, 1010, 1039, 1039, 1040, 1040, 5000] {
            source.store(count, Ordering::Relaxed);
            // A run begins with a look at the source, so the first of these
            // is enough to take the interrupt, short as it is.
            for (nth, ticks) in [7, 3 * POLL + 5, 1, POLL - 1, 2 * POLL, 64]
                .into_iter()
                .enumerate()
            {
                let mut want = None;
                for (engine, h) in engines().iter().zip(&cores) {
                    h.cpu.run_budget(ticks);
                    let regs = h.cpu.sysregs();
                    let got = (
                        h.cpu.pc(),
                        h.cpu.cycles(),
                        [h.cpu.x(2), h.cpu.x(3), h.cpu.x(4)],
                        regs.elr_el1,
                        saved(h),
                    );
                    let want = want.get_or_insert_with(|| got.clone());
                    assert!(
                        got == *want,
                        "{engine}, virt {virt}, count {count}, budget {ticks}: \
                         pc {:#x} cycles {} x4 {} against pc {:#x} cycles {} x4 {}",
                        got.0,
                        got.1,
                        got.2[2],
                        want.0,
                        want.1,
                        want.2[2],
                    );
                }
                let fired = cores[0].cpu.pc() >= 0x4280;
                assert_eq!(
                    fired,
                    count >= 1040,
                    "virt {virt}, count {count}, run {nth}"
                );
            }
        }
        // The comparator was written against the source's count.
        let regs = cores[0].cpu.sysregs();
        let cval = if virt { regs.cntv_cval } else { regs.cntp_cval };
        assert_eq!(cval, 1040);
    }
}

/// The source is wiring. A core that never has one, one that had one and
/// lost it before running, and one that keeps one its guest never asks
/// save the same bytes; and the first two stay identical with a timer
/// armed.
#[test]
fn a_source_is_not_in_the_saved_state_and_its_absence_changes_nothing() {
    let quiet = [add_imm(1, 2, 2, 1), add_imm(1, 3, 3, 3), b(-8)];
    for &engine in engines() {
        let plain = core(engine, 1_000_000, 4, &quiet);
        let lost = core(engine, 1_000_000, 4, &quiet);
        let kept = core(engine, 1_000_000, 4, &quiet);
        let source = Arc::new(AtomicU64::new(77));
        lost.cpu.attach_counter(source.clone());
        lost.cpu.detach_counter();
        kept.cpu.attach_counter(source.clone());
        assert_eq!(saved(&plain), saved(&kept));
        for ticks in [1, 5, 300, 4000, 2] {
            source.fetch_add(1000, Ordering::Relaxed);
            for h in [&plain, &lost, &kept] {
                h.cpu.run_budget(ticks);
            }
            assert_eq!(saved(&plain), saved(&lost), "{engine}");
            assert_eq!(saved(&plain), saved(&kept), "{engine}");
        }

        let plain = expiring(engine, true, 40);
        let lost = expiring(engine, true, 40);
        lost.cpu.attach_counter(source.clone());
        lost.cpu.detach_counter();
        for ticks in [1, 5, 30, 4000, 2] {
            plain.cpu.run_budget(ticks);
            lost.cpu.run_budget(ticks);
            assert_eq!(saved(&plain), saved(&lost), "{engine}");
        }
        assert!(plain.cpu.x(4) > 0, "the core's own count fired the timer");
    }
}

/// An output the board took onto a wire moves after the same instruction
/// under every engine: the look at the source that finds it changed is
/// followed by one instruction and then the wire, as on the interpreter,
/// not by a chain of blocks.
#[test]
fn a_routed_output_follows_the_attached_count_where_the_interpreter_moves_it() {
    let source = Arc::new(AtomicU64::new(1000));
    let cores: Vec<_> = engines()
        .iter()
        .map(|engine| {
            let Harness { cpu, ram } = expiring(engine, false, 40);
            let cpu = Arc::new(cpu);
            cpu.attach_counter(source.clone());
            let log = watch(&cpu, "cntp", false);
            (cpu, log, ram)
        })
        .collect();
    let mut edges = 0;
    // Up at 1040, and down again half the circle later.
    for count in [
        1000u64,
        1039,
        1040,
        1041,
        1040 + (1 << 63),
        1 << 63,
        u64::MAX,
    ] {
        source.store(count, Ordering::Relaxed);
        for ticks in [3 * POLL + 5, 7, 1, POLL - 1, 2 * POLL, 64] {
            let mut want = None;
            for (engine, (cpu, log, _)) in engines().iter().zip(&cores) {
                assert_eq!(cpu.run_budget(ticks), ticks);
                let got = (cpu.pc(), cpu.cycles(), cpu.x(2), log.seen.lock().clone());
                let want = want.get_or_insert_with(|| got.clone());
                assert!(
                    got == *want,
                    "{engine}, count {count}, budget {ticks}: {:?} against {:?}",
                    got.3.last(),
                    want.3.last(),
                );
                edges = got.3.len();
            }
        }
    }
    let seen = cores[0].1.seen.lock().clone();
    let levels: Vec<bool> = seen.iter().map(|edge| edge.2).collect();
    // The comparison is signed: 2^63 itself is ahead of 1040 again, and
    // the top of the range behind it.
    assert_eq!(levels, [true, false, true, false], "{seen:?}");
    assert_eq!(edges, 4);
}

/// A source that counts the times it is asked.
#[derive(Debug)]
struct Looks(AtomicU64);

impl CounterSource for Looks {
    fn ticks(&self) -> u64 {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
}

/// A count that reaches the comparator in the middle of a run is noticed in
/// that run: with a timer enabled the source is asked every [`POLL`] cycles,
/// by the interpreter and by a chain of blocks alike, and not at all once
/// the handler has disabled the timers.
///
/// The looks are at the same cycles under every engine, so even this
/// source, which moves because it is looked at, leaves them identical.
#[test]
fn a_run_looks_at_the_source_every_poll_while_a_timer_is_enabled() {
    let mut want = None;
    for &engine in engines() {
        let source = Arc::new(Looks(AtomicU64::new(1000)));
        let h = expiring(engine, true, 40);
        h.cpu.attach_counter(source.clone());
        h.cpu.run_budget(30 * POLL);
        assert_eq!(h.cpu.x(4), 0, "{engine}: forty looks have not passed");
        h.cpu.run_budget(30 * POLL);
        assert!(h.cpu.x(4) > 0, "{engine}: the timer never fired");
        let asked = source.0.load(Ordering::Relaxed);
        assert!((1040..1050).contains(&asked), "{engine}: {asked} looks");
        h.cpu.run_budget(30 * POLL);
        assert_eq!(source.0.load(Ordering::Relaxed), asked, "{engine}");
        let got = (asked, h.cpu.sysregs().elr_el1, saved(&h));
        assert!(*want.get_or_insert_with(|| got.clone()) == got, "{engine}");
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(stats) = h.cpu.jit_stats() {
            assert!(stats.retired > 0, "{engine}: nothing ran translated");
        }
    }
}
