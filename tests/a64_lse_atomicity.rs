//! Whether an A64 atomic read-modify-write is indivisible against a sibling
//! core's — measured as updates that go missing.
//!
//! # The claim
//!
//! DDI 0487 B2.2.1 and B2.9: a `FEAT_LSE` atomic (`LDADD`, `SWP`, `CAS` and
//! the rest) is one single-copy-atomic access, and a `STXR` succeeds only if
//! nothing has written the reservation granule since the `LDXR`. Being
//! indivisible is the entire reason a guest reaches for either of them — a
//! spinlock, a refcount and a futex are exactly these two shapes.
//!
//! An emulator that issues the read and the write as separate bus accesses
//! keeps neither promise unless something holds the two together. Two cores
//! incrementing one word then interleave:
//!
//! ```text
//! core 0                        core 1
//! ldadd: read  [x0] -> 5
//!                               ldadd: read  [x0] -> 5
//! ldadd: write [x0] <- 6
//!                               ldadd: write [x0] <- 6
//! ```
//!
//! and one increment is simply gone.
//!
//! # Why this one is catchable where an ordering bug is not
//!
//! Most of the memory-model work in this tree cannot be gated by a test on an
//! x86-64 host, and `memory_model_litmus.rs` and `cpu::arm::a64::exec`'s
//! `host_fence` both say so: a host strong enough to hide the reordering hides
//! it before *and* after the fix. **A lost update is not a reordering.** It is
//! a value that no ordering of the two programs could have produced, so any
//! host that runs the two threads at once shows it, and the assertion can be an
//! equality rather than a printed count.
//!
//! That is why both counters are here. The atomic one is asserted exactly; the
//! plain one — three instructions, a load, an add and a store, on a word the
//! architecture promises nothing about — is *printed*, and it is the witness
//! that the two programs really did overlap. A run where the plain counter
//! reaches its full `2N` is a run where the host scheduler never let the two
//! threads collide, and it proves nothing whichever way the atomic counter
//! came out.
//!
//! # Measured, debug build, two host threads
//!
//! | | lost of 120 000 | runs that lost any |
//! | --- | --- | --- |
//! | `STADD`, before `Exec::lock_bus` | 3 410, 8 497, 8 850 | every one |
//! | `LDXR`/`STXR`, before it | 318 | most |
//! | `LDXR`/`STXR`, with the bus lock on `STXR` but the reservation taken after the read | 46 | most |
//! | `LDXR`/`STXR`, with both of those and the load-exclusive still unlocked | 1 to 3 | **33 of 60** |
//! | any of them, as the tree stands | 0 | 0 of 126 |
//!
//! Four separate windows, and the counts are worth keeping apart because they
//! measure how wide each one is. The `FEAT_LSE` window is a whole
//! read-modify-write. The `STXR` window is one monitor check and one store —
//! narrower, and two orders of magnitude rarer. The third is narrower still: a
//! sibling's store landing between a load-exclusive's *read* and the moment it
//! claims the granule, where the monitor cannot see it because the slot is not
//! live yet. The fourth is a few host instructions wide — the gap inside a
//! committing `STXR` between telling the monitor and writing the bytes, which
//! `Exec::exclusive`'s load arm draws — and it is the one this file exists to
//! keep closed.
//!
//! **Read that last row as a failure *rate*, not a count.** One lost update in
//! 120 000 is invisible to a single run and to three; it took twenty-four to
//! see it and sixty to price it, and it appeared only while the host was busy,
//! because what widens the window is a preemption inside it. A green run of
//! this file proves nothing on its own. If it ever fails again, the number to
//! report is how many runs of how many, not that it failed.
//!
//! # Which threading mode
//!
//! `ThreadingMode::Parallel`, and the same structural argument
//! `smp_single_copy_atomicity.rs` makes applies here: `Deterministic` runs
//! every runnable on one host thread, so its finest interleaving is one whole
//! instruction and nothing at all executes between an instruction's read and
//! its write. [`instruction_boundary_interleaving_never_loses_an_lse_update`]
//! is that mode's worst case — a context switch after every single instruction
//! — and it passed before any of this was fixed. It is here as the claim, not
//! as the gate. No machine file selects `parallel`; `--threading parallel`
//! does.
//!
//! # Two details of the layout that are deliberate
//!
//! The two counters share one 16-byte reservation granule, so every plain
//! store breaks whatever reservation is outstanding and the `LDXR`/`STXR` loop
//! really does go round again — 7 000-odd times in 120 000 here. A test whose
//! store-conditional always succeeds is not testing the retry path.
//!
//! The two cores run *the same program* from two different pages. Nothing in
//! the tree makes a core's behaviour depend on where its code sits, and it
//! halves what has to be read to see what the two are doing.
//!
//! # `std::thread` rather than `core::sync::Pool`
//!
//! The same call `smp_single_copy_atomicity.rs` and `x86_bus_lock.rs` make: a
//! test that exists to make two cores collide has to be able to say what a
//! thread is.

#![cfg(all(feature = "cpu-arm-a64", feature = "std"))]

use std::sync::Arc;

use rsemu_core::space::{AddressSpace, MemAttrs, RamStore, Region};
use rsemu_core::value::Width;
use rsemu_cpu_arm::a64::{Config, Cpu};

/// The word both cores increment atomically.
const WORD: u64 = 0x8000;
/// The word both cores increment with a plain load, add and store — in the
/// same reservation granule, deliberately.
const PLAIN: u64 = 0x8008;

/// Iterations a core.
const N: u64 = 60_000;

/// Where each core's copy of the loop starts.
const FIRST_AT: u64 = 0x0000;
const SECOND_AT: u64 = 0x1000;

const fn movz(rd: u32, imm: u32) -> u32 {
    0xd280_0000 | ((imm & 0xffff) << 5) | rd
}

const fn b_ne(back: i32) -> u32 {
    0x5400_0000 | (((back as u32) & 0x7_ffff) << 5) | 1
}

const fn cbnz_w(rt: u32, back: i32) -> u32 {
    0x3500_0000 | (((back as u32) & 0x7_ffff) << 5) | rt
}

/// `LDADD X1, XZR, [X0]` — the `STADD` spelling, which discards the old value.
const STADD: u32 = 0xf821_001f;
/// `LDXR X5, [X0]`.
const LDXR: u32 = 0xc840_7c05;
/// `STXR W6, X5, [X0]`.
const STXR: u32 = 0xc806_7c05;
/// `subs x2, x2, #1`.
const SUBS: u32 = 0xf100_0442;
/// `b .` — where a finished core parks.
const PARK: u32 = 0x1400_0000;

/// The prologue both programs share: the two addresses, the addend and the
/// iteration count.
fn prologue() -> [u32; 4] {
    [
        movz(0, WORD as u32),
        movz(3, PLAIN as u32),
        movz(1, 1),
        movz(2, N as u32),
    ]
}

/// The plain counter: three instructions, so a sibling has somewhere to land,
/// and what it does when it lands there is this file's witness.
const PLAIN_BODY: [u32; 3] = [
    0xf940_0064, // ldr x4, [x3]
    0x9100_0484, // add x4, x4, #1
    0xf900_0064, // str x4, [x3]
];

/// The `FEAT_LSE` program.
///
/// ```text
///   <prologue>
/// top:
///   ldr   x4, [x3]
///   add   x4, x4, #1
///   str   x4, [x3]
///   stadd x1, [x0]
///   subs  x2, x2, #1
///   b.ne  top
///   b .
/// ```
fn lse_program() -> Vec<u32> {
    let mut c = prologue().to_vec();
    c.extend_from_slice(&PLAIN_BODY);
    c.push(STADD);
    c.push(SUBS);
    c.push(b_ne(-5));
    c.push(PARK);
    c
}

/// The same increment in the Armv8.0 spelling: the exclusive pair, with the
/// retry loop it is defined around.
///
/// ```text
///   <prologue>
/// top:
///   ldr   x4, [x3]
///   add   x4, x4, #1
///   str   x4, [x3]
/// retry:
///   ldxr  x5, [x0]
///   add   x5, x5, #1
///   stxr  w6, x5, [x0]
///   cbnz  w6, retry
///   subs  x2, x2, #1
///   b.ne  top
///   b .
/// ```
fn llsc_program() -> Vec<u32> {
    let mut c = prologue().to_vec();
    c.extend_from_slice(&PLAIN_BODY);
    c.push(LDXR);
    c.push(0x9100_04a5); // add x5, x5, #1
    c.push(STXR);
    c.push(cbnz_w(6, -3));
    c.push(SUBS);
    c.push(b_ne(-8));
    c.push(PARK);
    c
}

/// One 64-bit space with a megabyte of RAM at zero, holding both copies of
/// `words`.
fn space(words: &[u32]) -> Arc<AddressSpace> {
    let space = Arc::new(AddressSpace::new("mem", 64));
    space
        .topology()
        .map(Region::ram("ram", Arc::new(RamStore::new(0x10_0000))), 0)
        .expect("1 MiB at zero");
    let mut bytes = Vec::new();
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for at in [FIRST_AT, SECOND_AT] {
        space
            .write_bytes(at, &bytes, MemAttrs::DEFAULT)
            .expect("the program lands");
    }
    space
}

/// A Neoverse N1 — `FEAT_LSE` is why, and a Cortex-A53 would take `UNDEFINED`
/// on the `STADD` — entered at `entry`.
fn core(space: &Arc<AddressSpace>, entry: u64) -> Arc<Cpu> {
    let cpu = Arc::new(Cpu::new(Config::neoverse_n1().with_reset_vector(entry)));
    cpu.attach_space(Arc::clone(space));
    cpu
}

/// Where a finished core parks: the last instruction of the program.
fn park(words: &[u32], entry: u64) -> u64 {
    entry + 4 * (words.len() as u64 - 1)
}

/// A step ceiling generous enough for any amount of `STXR` retrying.
fn ceiling(words: &[u32]) -> u64 {
    words.len() as u64 * N * 4
}

#[derive(Debug)]
struct Outcome {
    /// What the atomically incremented word holds. Anything but `2 * N` is a
    /// lost update.
    atomic: u64,
    /// What the plainly incremented word holds. Anything *below* `2 * N` is
    /// the proof that the two programs overlapped.
    plain: u64,
    /// How many locked transactions the space served.
    bus: u64,
}

fn outcome(space: &Arc<AddressSpace>) -> Outcome {
    let at = |a: u64| {
        space
            .read(a, Width::U64, MemAttrs::DEFAULT)
            .expect("the counter reads back")
    };
    Outcome {
        atomic: at(WORD),
        plain: at(PLAIN),
        bus: space.bus_lock().taken(),
    }
}

/// Both cores on **one** host thread, one instruction at a time, choosing
/// which of them runs next from a fixed pseudo-random sequence.
///
/// `ThreadingMode::Deterministic` with its quantum set to one. The choice is
/// randomised rather than strictly alternating for the reason
/// `smp_single_copy_atomicity.rs` gives: two loops of similar length
/// phase-lock under strict alternation, and a phase-locked schedule can sample
/// the same point of the other program every time and witness nothing. The
/// generator is a plain LCG with a fixed seed, so the schedule is identical on
/// every host and in every build.
fn interleaved(words: &[u32]) -> Outcome {
    let space = space(words);
    let cores = [core(&space, FIRST_AT), core(&space, SECOND_AT)];
    let parks = [park(words, FIRST_AT), park(words, SECOND_AT)];
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..2 * ceiling(words) {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let live = [cores[0].pc() != parks[0], cores[1].pc() != parks[1]];
        if !live[0] && !live[1] {
            break;
        }
        let which = ((seed >> 33) & 1) as usize;
        let which = if live[which] { which } else { 1 - which };
        cores[which].step();
    }
    for (cpu, at) in cores.iter().zip(parks) {
        assert_eq!(cpu.pc(), at, "a core never finished its loop");
    }
    outcome(&space)
}

/// Both cores on two host threads: the shape `ThreadingMode::Parallel` gives
/// them.
fn concurrent(words: &[u32]) -> Outcome {
    let space = space(words);
    let cores = [core(&space, FIRST_AT), core(&space, SECOND_AT)];
    let parks = [park(words, FIRST_AT), park(words, SECOND_AT)];
    run_cores(&cores, parks, ceiling(words));
    outcome(&space)
}

fn run_cores(cores: &[Arc<Cpu>; 2], parks: [u64; 2], ceiling: u64) {
    std::thread::scope(|s| {
        for (cpu, at) in cores.iter().zip(parks) {
            let cpu = Arc::clone(cpu);
            s.spawn(move || {
                for _ in 0..ceiling {
                    if cpu.pc() == at {
                        return;
                    }
                    cpu.step();
                }
                panic!("a core never finished its loop");
            });
        }
    });
}

fn report(what: &str, out: &Outcome) {
    println!(
        "{what}: atomic {} of {}, plain {} of {}, bus taken {}",
        out.atomic,
        2 * N,
        out.plain,
        2 * N,
        out.bus
    );
}

/// The structural claim for `FEAT_LSE`: one host thread cannot interleave
/// inside an instruction, however finely it cuts.
///
/// This passed before any of the fixes and is not the gate. What it rules out
/// is the possibility that the deterministic mode — the one whose state hash
/// is a golden — was ever exposed to this.
#[test]
fn instruction_boundary_interleaving_never_loses_an_lse_update() {
    let out = interleaved(&lse_program());
    report("interleaved lse", &out);
    assert!(
        out.plain < 2 * N,
        "the two programs never interleaved, so the run proves nothing"
    );
    assert_eq!(out.atomic, 2 * N, "an update was lost on one host thread");
}

/// The gate. `Exec::lock_bus` is what holds the read and the write of a
/// `FEAT_LSE` atomic together; without it this loses thousands.
#[test]
fn concurrent_cores_never_lose_an_lse_update() {
    let out = concurrent(&lse_program());
    report("concurrent lse", &out);
    assert_eq!(
        out.bus,
        2 * N,
        "every `STADD` should have taken the bus lock"
    );
    assert_eq!(out.atomic, 2 * N, "a sibling core's LSE atomic was lost");
}

/// The same structural claim for the exclusive pair.
#[test]
fn instruction_boundary_interleaving_never_loses_an_exclusive_update() {
    let out = interleaved(&llsc_program());
    report("interleaved ll/sc", &out);
    assert!(
        out.plain < 2 * N,
        "the two programs never interleaved, so the run proves nothing"
    );
    assert!(
        out.bus > 4 * N,
        "the fixed interleaving must force at least one retry"
    );
    assert_eq!(out.atomic, 2 * N, "an update was lost on one host thread");
}

/// The second gate, and it is three claims at once: a `STXR`'s monitor check
/// and its store are one transaction, a `LDXR`'s claim and its read are one
/// transaction (both the bus lock), and the claim comes before the read rather
/// than after it (`Exec::reserve_then_read`). Removing any one of the three
/// puts lost updates back, in descending order of how often — see the table at
/// the top, and note that the last one costs a single update in 120 000 and
/// needs dozens of runs to see.
#[test]
fn concurrent_cores_never_lose_an_exclusive_update() {
    let out = concurrent(&llsc_program());
    report("concurrent ll/sc", &out);
    // The host can run both loops in sequence. Each successful increment
    // takes two bus transactions, and each retry adds another pair.
    assert!(out.bus >= 4 * N, "both halves of each pair take the bus");
    assert_eq!(out.bus % 2, 0, "a retry must execute both halves");
    assert_eq!(
        out.atomic,
        2 * N,
        "two store-exclusives on one granule both succeeded"
    );
}

// ---------------------------------------------------------------------------
// A spinlock released by a plain store
// ---------------------------------------------------------------------------
//
// Everything above contends atomics against atomics. What a lock in a real
// kernel does is different: it is *taken* with an atomic and *released* with
// a plain store-release (Linux's arm64 `queued_spin_unlock` is an `STLRB`,
// its ticket unlock an `STLRH`), so a release can land between a waiting
// core's read and its write. Before `Exec::store_exchange` the waiter's write
// then put the lock back taken over the release, nobody ever freed it, and
// both cores spun for ever. A lost release shows as a core that never
// finishes, and a broken exclusion as a counter short of `2 * SPIN_N`.

/// The lock word, and the counter it protects, in different granules.
const LOCK: u64 = 0x9000;
const GUARDED: u64 = 0x9100;
/// Critical sections a core.
const SPIN_N: u64 = 20_000;

/// `STLR WZR, [X0]`: the release of a word.
const STLR_WZR: u32 = 0x889f_fc1f;
/// `STLRB WZR, [X0]`: the release of a byte, Linux's `queued_spin_unlock`.
const STLRB_WZR: u32 = 0x089f_fc1f;

/// The loop around an acquire: the counter incremented under the lock, the
/// release, and the count.
///
/// ```text
///   movz x0, LOCK ; movz x3, GUARDED ; movz x1, #1 ; movz x2, SPIN_N
/// top:
///   <acquire, spinning back to its own first instruction>
///   ldr x4, [x3] ; add x4, x4, #1 ; str x4, [x3]
///   stlr wzr, [x0]
///   subs x2, x2, #1 ; b.ne top ; b .
/// ```
fn spinlock_program(acquire: &[u32]) -> Vec<u32> {
    spinlock_program_releasing(acquire, STLR_WZR)
}

/// [`spinlock_program`] with `release` in place of the word's `STLR`.
fn spinlock_program_releasing(acquire: &[u32], release: u32) -> Vec<u32> {
    let mut c = vec![
        movz(0, LOCK as u32),
        movz(3, GUARDED as u32),
        movz(1, 1),
        movz(2, SPIN_N as u32),
    ];
    c.extend_from_slice(acquire);
    c.extend_from_slice(&PLAIN_BODY);
    c.push(release);
    c.push(SUBS);
    let back = -(acquire.len() as i32 + PLAIN_BODY.len() as i32 + 2);
    c.push(b_ne(back));
    c.push(PARK);
    c
}

/// Both cores on two host threads until both park, with a wall-clock bound
/// rather than a step count: how long a waiter spins is the host's business.
fn spin_concurrently(words: &[u32]) -> u64 {
    let space = space(words);
    let cores = [core(&space, FIRST_AT), core(&space, SECOND_AT)];
    let parks = [park(words, FIRST_AT), park(words, SECOND_AT)];
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    std::thread::scope(|s| {
        for (cpu, at) in cores.iter().zip(parks) {
            let cpu = Arc::clone(cpu);
            s.spawn(move || {
                while cpu.pc() != at {
                    for _ in 0..1024 {
                        cpu.step();
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "a core never finished: a release was lost and the lock stayed taken"
                    );
                }
            });
        }
    });
    space
        .read(GUARDED, Width::U64, MemAttrs::DEFAULT)
        .expect("the counter reads back")
}

/// `SWPAB` on a byte, released by `STLRB`: the acquire as one LSE atomic,
/// spun on until it reads zero. A byte is one host atomic in every build,
/// so this holds everywhere.
#[test]
fn a_byte_swp_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: swpab w1, w5, [x0] ; cbnz w5, acq
    let program = spinlock_program_releasing(&[0x38a1_8005, cbnz_w(5, -1)], STLRB_WZR);
    let total = spin_concurrently(&program);
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}

/// The halfword path used by ticket locks. Arm DDI 0487, C6.2,
/// SWPAH and STLRH: size = 01 selects a halfword in both instructions.
#[cfg(feature = "ram-wide")]
#[test]
fn a_halfword_swp_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: swpah w1, w5, [x0] ; cbnz w5, acq ... stlrh wzr, [x0]
    let program = spinlock_program_releasing(&[0x78a1_8005, cbnz_w(5, -1)], 0x489f_fc1f);
    let total = spin_concurrently(&program);
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}

/// `SWPA` on a word, released by `STLR`.
///
/// Only with `ram-wide`. Without it guest RAM is a row of byte cells with
/// no wider host atomic over them (`RamStore`, and the no-`unsafe` library
/// baseline is exactly that build), so a four-byte read-modify-write cannot
/// be made one host operation and stays the read and write under the bus
/// lock it always was: a plain store can still land between them. That is
/// the same reason a naturally aligned word load can tear there
/// (`rsemu-core/docs/techniques/parallel-execution.md`, "What does not work yet").
#[cfg(feature = "ram-wide")]
#[test]
fn a_swp_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: swpa w1, w5, [x0] ; cbnz w5, acq
    let total = spin_concurrently(&spinlock_program(&[0xb8a1_8005, cbnz_w(5, -1)]));
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}

/// A 64-bit exchange requires a single host access to the doubleword.
/// Other 32-bit hosts split the word in half even with `ram-wide`.
#[cfg(all(
    feature = "ram-wide",
    any(target_pointer_width = "64", target_arch = "wasm32")
))]
#[test]
fn a_doubleword_swp_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: swpa x1, x5, [x0] ; cbnz w5, acq ... stlr xzr, [x0]
    // The only possible lock values are 0 and 1, so testing W5 suffices.
    let program = spinlock_program_releasing(&[0xf8a1_8005, cbnz_w(5, -1)], 0xc89f_fc1f);
    let total = spin_concurrently(&program);
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}

/// `CASA`: the acquire as a compare-and-swap of zero for one.
#[test]
fn a_cas_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: movz w5, #0 ; casa w5, w1, [x0] ; cbnz w5, acq
    let total = spin_concurrently(&spinlock_program(&[
        0x5280_0005,
        0x88e5_7c01,
        cbnz_w(5, -2),
    ]));
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}

/// The exclusive pair: a release landing after the monitor was consulted
/// fails the store-exclusive rather than being overwritten.
#[test]
fn an_exclusive_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: ldaxr w5, [x0] ; cbnz w5, acq ; stxr w6, w1, [x0] ; cbnz w6, acq
    let total = spin_concurrently(&spinlock_program(&[
        0x885f_fc05,
        cbnz_w(5, -1),
        0x8806_7c01,
        cbnz_w(6, -3),
    ]));
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}

/// DDI 0487 C6.2, LDXP/STXP. One processor repeatedly tries to store back
/// exactly what it read. The other stores a descending sequence into the
/// second element and reads it back. A successful no-op STXP cannot
/// change the value, even when the ordinary store races the second write.
/// This also holds on byte-backed RAM. Any successful conditional store
/// writes the same bytes, and a racing ordinary store breaks its claim.
#[test]
fn a_paired_store_cannot_undo_an_ordinary_word_store() {
    for (load_pair, store_pair, offset) in [
        (0x887f_1404, 0x8826_1404, 4), // w4, w5
        (0xc87f_1404, 0xc826_1404, 8), // x4, x5
    ] {
        let mut words = prologue().to_vec();
        words.push(load_pair); // ldxp ..., [x0]
        words.push(store_pair); // stxp w6, ..., [x0]
        words.push(SUBS);
        words.push(b_ne(-3));
        words.push(PARK);
        let writer = [
            movz(0, WORD as u32 + offset),
            movz(2, N as u32),
            0xb900_0002, // str w2, [x0]
            0xb940_0004, // ldr w4, [x0]
            0x6b02_009f, // cmp w4, w2
            b_ne(3),     // early park with w2 nonzero
            SUBS,
            b_ne(-5),
            PARK,
        ];
        let space = space(&words);
        let bytes: Vec<_> = writer.iter().flat_map(|w| w.to_le_bytes()).collect();
        space
            .write_bytes(SECOND_AT, &bytes, MemAttrs::DEFAULT)
            .unwrap();
        let cores = [core(&space, FIRST_AT), core(&space, SECOND_AT)];
        let parks = [park(&words, FIRST_AT), park(&writer, SECOND_AT)];
        run_cores(&cores, parks, ceiling(&words));
        assert_eq!(space.bus_lock().taken(), 2 * N);
        assert_eq!(
            cores[1].x(2),
            0,
            "a plain store at pair offset {offset} read back stale"
        );
        assert_eq!(
            space.read(WORD + u64::from(offset), Width::U32, MemAttrs::DEFAULT),
            Ok(1),
            "the last plain store must survive"
        );
    }
}

// ---------------------------------------------------------------------------
// The compare-and-swap pair
// ---------------------------------------------------------------------------
//
// `CASP` is the one `FEAT_LSE` atomic wider than a host word here: sixteen
// bytes compared and written as a unit (DDI 0487 C6.2, "CASP"). Two claims,
// one a test each: two `CASP`s never interleave, and a plain store landing
// between a `CASP`'s read and its write is not overwritten.

/// The pair both cores advance, in a granule of its own.
const PAIR: u64 = 0x8010;

/// `CASPA X6, X7, X8, X9, [X0]`.
const CASPA: u32 = 0x4866_7c08;

/// A 128-bit value advanced by compare-and-swap, holding `(n, !n)`: a pair
/// whose halves came from two different updates breaks the invariant, and a
/// lost update leaves `n` short.
///
/// ```text
///   <prologue> ; movz x0, PAIR
/// top:
///   <the plain counter>
///   ldp   x6, x7, [x0]
/// retry:
///   mov   x10, x6
///   add   x8, x6, #1
///   mvn   x9, x8
///   caspa x6, x7, x8, x9, [x0]
///   cmp   x6, x10
///   b.ne  retry
///   subs  x2, x2, #1
///   b.ne  top
///   b .
/// ```
fn casp_program() -> Vec<u32> {
    let mut c = prologue().to_vec();
    c.push(movz(0, PAIR as u32));
    c.extend_from_slice(&PLAIN_BODY);
    c.push(0xa940_1c06); // ldp x6, x7, [x0]
    c.push(0xaa06_03ea); // mov x10, x6
    c.push(0x9100_04c8); // add x8, x6, #1
    c.push(0xaa28_03e9); // mvn x9, x8
    c.push(CASPA);
    c.push(0xeb0a_00df); // cmp x6, x10
    c.push(b_ne(-5));
    c.push(SUBS);
    c.push(b_ne(-11));
    c.push(PARK);
    c
}

/// Run [`casp_program`] on two cores with `run` and hand back the pair.
fn casp_counter(run: impl FnOnce(&[Arc<Cpu>; 2], [u64; 2], u64)) -> (u64, u64) {
    let words = casp_program();
    let space = space(&words);
    space
        .write(PAIR + 8, Width::U64, u64::MAX, MemAttrs::DEFAULT)
        .expect("the invariant holds at the start");
    let cores = [core(&space, FIRST_AT), core(&space, SECOND_AT)];
    let parks = [park(&words, FIRST_AT), park(&words, SECOND_AT)];
    run(&cores, parks, ceiling(&words) * 4);
    for (cpu, at) in cores.iter().zip(parks) {
        assert_eq!(cpu.pc(), at, "a core never finished its loop");
    }
    let at = |a: u64| {
        space
            .read(a, Width::U64, MemAttrs::DEFAULT)
            .expect("the pair reads back")
    };
    (at(PAIR), at(PAIR + 8))
}

/// One host thread, a context switch after any instruction: the pair is
/// never seen half-written and no update is lost.
#[test]
fn instruction_boundary_interleaving_never_loses_a_pair_update() {
    let pair = casp_counter(|cores, parks, ceiling| {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..2 * ceiling {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let live = [cores[0].pc() != parks[0], cores[1].pc() != parks[1]];
            if !live[0] && !live[1] {
                break;
            }
            let which = ((seed >> 33) & 1) as usize;
            let which = if live[which] { which } else { 1 - which };
            cores[which].step();
        }
    });
    assert_eq!(pair, (2 * N, !(2 * N)));
}

/// Two host threads: two `CASP`s on one pair are each one access.
#[test]
fn concurrent_cores_never_lose_a_pair_update() {
    let pair = casp_counter(run_cores);
    assert_eq!(pair, (2 * N, !(2 * N)), "a 16-byte swap was lost or torn");
}

/// `CASPA` as the acquire of a lock whose release is a plain `STLR` of its
/// first element: a release landing between the pair's read and its write
/// breaks the claim the write rechecks, so it is never put back taken.
#[test]
fn a_casp_spinlock_released_by_a_plain_store_loses_no_release() {
    // acq: movz x6, #0 ; movz x7, #0 ; movz x8, #1 ; movz x9, #0
    //      caspa x6, x7, x8, x9, [x0] ; cbnz w6, acq ... stlr xzr, [x0]
    let acquire = [
        movz(6, 0),
        movz(7, 0),
        movz(8, 1),
        movz(9, 0),
        CASPA,
        cbnz_w(6, -5),
    ];
    let program = spinlock_program_releasing(&acquire, 0xc89f_fc1f);
    let total = spin_concurrently(&program);
    assert_eq!(total, 2 * SPIN_N, "two cores were inside the lock at once");
}
