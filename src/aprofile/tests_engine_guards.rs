//! What keeps a load or a store made in generated code the core's own, one
//! guard and one event at a time.
//!
//! The first four are guards a mutation run found no test for: the page
//! taken out of the shadow when a walk is taken back, the store page that
//! has to be one the core's own blocks store to, the run that leaves
//! generated code when the address map moves under it, and the access flag.
//! The rest go through every event that changes what an address means or
//! whether it may be touched, as a guest or a machine brings it about, with
//! a page in generated code's hands at the time.

use ::core::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

use rsemu_core::device::{Device, ResetKind};
use rsemu_core::exec::ExitReason;
use rsemu_core::exec::observe::{
    AccessKinds, AccessObserver, AccessWatch, MemAccess, MemAccessKind, PendingAccess, Verdict,
    WatchSet,
};
use rsemu_core::space::{AccessConstraints, Clear, MappingId, Transparency};
use rsemu_core::sync::AtomicU64;

use super::*;

/// The MMU on over [`paged_image`]'s tables, as [`paged_program`] turns it
/// on: seven instructions.
const PROLOGUE: [u32; 7] = [
    0xe3a0_0901, // mov   r0, #0x4000
    0xee02_0f10, // mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
    0xe3a0_0005, // mov   r0, #5
    0xee03_0f10, // mcr   p15, 0, r0, c3, c0, 0   @ domains 0 and 1: client
    0xee11_0f10, // mrc   p15, 0, r0, c1, c0, 0
    0xe380_0001, // orr   r0, r0, #1
    0xee01_0f10, // mcr   p15, 0, r0, c1, c0, 0   @ M
];

// ---------------------------------------------------------------------------
// A walk taken back
// ---------------------------------------------------------------------------

/// Refuses the accesses it is told to, before they are made.
#[derive(Debug, Default)]
struct Refuser(Mutex<Vec<(MemAccessKind, u32)>>);

impl AccessObserver for Refuser {
    fn access(&self, _: &MemAccess) -> Verdict {
        Verdict::Continue
    }
    fn before(&self, access: &PendingAccess) -> Verdict {
        let refused = self
            .0
            .lock()
            .unwrap()
            .contains(&(access.kind(), access.address() as u32));
        if refused {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// A walk that completes a page — its fourth kibibyte — and is then taken
/// back, because a watch refused the access it was made for, leaves a page
/// that is not whole in the core's TLB. It is not generated code's either:
/// the access, let through later, walks again and is charged for it.
#[test]
fn a_walk_taken_back_takes_the_page_from_generated_code() {
    let mut words = PROLOGUE.to_vec();
    words.extend([
        0xe3a0_a601, // 3c: mov   r10, #0x100000
        0xe59a_4010, // 40: ldr   r4, [r10, #0x10]
        0xe58a_4020, // 44: str   r4, [r10, #0x20]
        0xe59a_4410, // 48: ldr   r4, [r10, #0x410]
        0xe58a_4420, // 4c: str   r4, [r10, #0x420]
        0xe59a_4810, // 50: ldr   r4, [r10, #0x810]
        0xe58a_4820, // 54: str   r4, [r10, #0x820]
        0xe59a_4c10, // 58: ldr   r4, [r10, #0xc10]
        0xe58a_5c20, // 5c: str   r5, [r10, #0xc20]
        0xe285_5001, // 60: add   r5, r5, #1
        0xeaff_fff5, // 64: b     40
    ]);
    const PAGE: u32 = 0x10_4000;
    for (cfg, open, _) in paging_parts() {
        let bytes = paged_image(&arm(&words), open);
        for engine in [Engine::Jit, Engine::JitHost] {
            for (kind, at, pc) in [
                (MemAccessKind::Load, PAGE + 0xc10, 0x58),
                (MemAccessKind::Store, PAGE + 0xc20, 0x5c),
            ] {
                let reference = Machine::new(cfg, &bytes, true);
                let mut target = Machine::new(cfg, &bytes, true);
                target.cpu = target.cpu.with_engine(engine);
                // Every instruction of the loop entered often enough to be
                // translated from, over another page.
                compare(&reference, &target, 4096);
                for n in 0..1500 {
                    compare(&reference, &target, n % 5 + 1);
                }
                assert_inlined(&target.cpu, engine);
                // The page, under a watch that refuses its last kibibyte.
                for m in [&reference, &target] {
                    let refuser = Arc::new(Refuser(Mutex::new(alloc::vec![(kind, at)])));
                    let watch = AccessWatch::new(WatchSet::new(), refuser)
                        .with_before_set(WatchSet::everything(AccessKinds::ALL));
                    assert!(m.cpu.set_access_watch(Some(watch)));
                    m.cpu.set_reg(10, PAGE);
                }
                // Twice: the second time round the other three kibibytes
                // are resident whatever the loop was doing when the page
                // changed, so the walk for the fourth completes the page.
                for round in 0..2 {
                    for m in [&reference, &target] {
                        let run = m.cpu.run_to_exit_ticks(10_000);
                        let exit = run.exit.expect("refused");
                        assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
                        assert_eq!((exit.pc, exit.address), (pc, u64::from(at)));
                        if round == 0 {
                            m.cpu.set_pc(pc as u32 + 4);
                        }
                    }
                    assert_eq!(reference.cpu.regs(), target.cpu.regs());
                    assert_eq!(reference.cpu.cycles(), target.cpu.cycles());
                }
                // Nobody watching: the access is made, by a walk.
                for m in [&reference, &target] {
                    assert!(m.cpu.set_access_watch(None));
                }
                let walks = reference.cpu.tlb_stats().1;
                for ticks in [1, 1, 2, 3, 1, 4096, 7, 20_000] {
                    compare(&reference, &target, ticks);
                    assert_eq!(reference.cpu.tlb_stats().1, target.cpu.tlb_stats().1);
                }
                assert!(reference.cpu.tlb_stats().1 > walks, "it walked");
                assert!(frames(&reference) == frames(&target));
                assert_eq!(target.cpu.reg(9), 0, "nothing aborts");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Memory behind a filter
// ---------------------------------------------------------------------------

/// A filter that forwards everything and counts what it is asked
/// (`core::space`'s `passage`).
#[derive(Debug)]
struct Filter {
    through: Arc<Transparency>,
    down: Arc<AddressSpace>,
    calls: AtomicU64,
}

impl MemOps for Filter {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.calls.fetch_add(1, Relaxed);
        self.down.read_bytes(offset, dst, attrs)
    }
    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        self.calls.fetch_add(1, Relaxed);
        self.down.write_bytes(offset, src, attrs)
    }
    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
    fn transparency(&self) -> Option<Arc<Transparency>> {
        Some(Arc::clone(&self.through))
    }
}

/// A core over RAM holding `image`, with sixteen kibibytes more at
/// `0x0200_0000` that are behind a filter: the filter and the RAM behind it.
fn machine_with_filter(
    cfg: Config,
    image: &[u8],
    engine: Engine,
) -> (Machine, Arc<Filter>, Arc<RamStore>) {
    let behind = Arc::new(RamStore::new(0x4000));
    for at in (0..0x4000u32).step_by(4) {
        behind
            .write_at(u64::from(at), &at.wrapping_mul(0x9e37_79b9).to_le_bytes())
            .expect("fits");
    }
    let down = AddressSpace::new("behind", 32).into_shared();
    down.topology()
        .map(Region::ram("behind", Arc::clone(&behind)), 0)
        .expect("maps");
    let through = Arc::new(Transparency::new());
    through.attach(&down);
    let filter = Arc::new(Filter {
        through,
        down,
        calls: AtomicU64::new(0),
    });
    // A space that knows its own handle: only such a one looks behind a
    // filter.
    let space = AddressSpace::new("cpu", 32)
        .with_unassigned(UnassignedPolicy::FAULT)
        .into_shared();
    {
        let mut topology = space.topology();
        topology
            .map(Region::ram("ram", ram_holding(image)), 0)
            .expect("maps");
        topology
            .map(
                Region::io("filter", 0x4000, Arc::clone(&filter) as Arc<dyn MemOps>),
                0x0200_0000,
            )
            .expect("maps");
    }
    let cpu = Arm::new(cfg).with_engine(engine);
    cpu.attach_space(Arc::clone(&space));
    (Machine { cpu, space }, filter, behind)
}

/// Memory behind a filter that publishes itself clear is memory the
/// interpreter reaches without asking the filter, and `rsemu-jit`'s table
/// would hand generated code its pages for loads and for stores. A block's
/// own store is made by the core only into RAM mapped in the core's space,
/// so the store pages are not generated code's: loads of that memory are
/// made in generated code, stores never, and the filter is asked exactly
/// when the interpreter asks it, whatever it publishes.
#[test]
fn a_store_behind_a_filter_is_never_generated_codes() {
    let bytes = image(&thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000
        0x3501, // 04: adds    r5, #1
        0x6830, // 06: ldr     r0, [r6, #0]
        0x1940, // 08: adds    r0, r0, r5
        0x6070, // 0a: str     r0, [r6, #4]
        0x68b1, // 0c: ldr     r1, [r6, #8]
        0x1864, // 0e: adds    r4, r4, r1
        0x6034, // 10: str     r4, [r6, #0]
        0xe7f7, // 12: b.n     4
    ]));
    for cfg in parts() {
        for engine in [Engine::Jit, Engine::JitHost] {
            let (reference, seen, behind) = machine_with_filter(cfg, &bytes, Engine::Interp);
            let (target, got, target_behind) = machine_with_filter(cfg, &bytes, engine);
            let calls = |filter: &Filter| filter.calls.load(Relaxed);
            let publish = |perms: Option<Perms>| {
                for filter in [&seen, &got] {
                    filter.through.publish(
                        perms
                            .map(|perms| Clear::new(0, 0x4000, perms))
                            .into_iter()
                            .collect(),
                    );
                }
            };
            let run = || {
                compare(&reference, &target, 4096);
                for n in 0..200 {
                    compare(&reference, &target, n % 11 + 1);
                    assert_eq!(calls(&seen), calls(&got), "the filter's calls");
                }
                compare(&reference, &target, 20_000);
                assert_eq!(calls(&seen), calls(&got), "the filter's calls");
                let (mut ours, mut theirs) = ([0u8; 64], [0u8; 64]);
                behind.read_at(0, &mut ours).expect("in range");
                target_behind.read_at(0, &mut theirs).expect("in range");
                assert_eq!(ours, theirs, "the memory behind the filter");
            };
            // Clear for loads and stores: nobody asks the filter.
            publish(Some(Perms::RW));
            run();
            assert_eq!(calls(&got), 0);
            let (loads, stores) = target.cpu.jit_inlined();
            assert_eq!(loads > 0, NATIVE && engine == Engine::JitHost);
            assert_eq!(stores, 0, "a store behind a filter");
            // Clear for loads only: every store is the filter's.
            publish(Some(Perms::READ));
            run();
            let asked = calls(&got);
            assert!(asked > 1000);
            assert_eq!(target.cpu.jit_inlined().1, 0);
            // Clear for nothing: so is every load, and none is inline.
            publish(None);
            let before = target.cpu.jit_inlined();
            run();
            assert!(calls(&got) > asked + 2000);
            assert_eq!(target.cpu.jit_inlined(), before);
            // And clear again.
            publish(Some(Perms::RW));
            let asked = calls(&got);
            run();
            assert_eq!(calls(&got), asked);
            assert_eq!(
                target.cpu.jit_inlined().0 > before.0,
                NATIVE && engine == Engine::JitHost
            );
            assert_eq!(target.cpu.jit_inlined().1, 0);
            assert_translated(&target.cpu, engine);
        }
    }
}

// ---------------------------------------------------------------------------
// The address map moving inside a run
// ---------------------------------------------------------------------------

/// A machine's global monitor that changes what is mapped at `0x0200_0000`
/// every `every` stores it is told of, from one of two stores to the other:
/// the address map moving under a run, at a point the guest's own execution
/// fixes.
#[derive(Debug)]
struct Remapper {
    space: Arc<AddressSpace>,
    stores: [Arc<RamStore>; 2],
    every: u64,
    told: AtomicU64,
    mapped: Mutex<MappingId>,
}

impl Remapper {
    fn attach(m: &Machine, every: u64) -> Arc<Remapper> {
        let stores = [0x11u8, 0x77].map(|fill| {
            let ram = Arc::new(RamStore::new(0x1000));
            ram.write_at(0, &[fill; 0x1000]).expect("fits");
            ram
        });
        let mapped = m
            .space
            .topology()
            .map(Region::ram("there", Arc::clone(&stores[0])), 0x0200_0000)
            .expect("maps");
        let remapper = Arc::new(Remapper {
            space: Arc::clone(&m.space),
            stores,
            every,
            told: AtomicU64::new(0),
            mapped: Mutex::new(mapped),
        });
        m.cpu.attach_global_monitor(
            Arc::clone(&remapper) as Arc<dyn crate::aprofile::monitor::GlobalMonitor>
        );
        remapper
    }
}

impl crate::aprofile::monitor::GlobalMonitor for Remapper {
    fn mark(&self, _: rsemu_core::space::RequesterId, _: u64, _: u32) {}
    fn store_exclusive(&self, _: rsemu_core::space::RequesterId, _: u64, _: u32) -> bool {
        true
    }
    fn observe_store(&self, _: rsemu_core::space::RequesterId, _: u64, _: u32) {
        let told = self.told.fetch_add(1, Relaxed) + 1;
        if !told.is_multiple_of(self.every) {
            return;
        }
        let next = &self.stores[(told / self.every % 2) as usize];
        // From another thread, as it would be, and over before the store
        // that brought it about returns: this one holds the core.
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut mapped = self.mapped.lock().unwrap();
                let mut topology = self.space.topology();
                topology.unmap(*mapped).expect("was mapped");
                *mapped = topology
                    .map(Region::ram("there", Arc::clone(next)), 0x0200_0000)
                    .expect("maps");
            });
        });
    }
}

/// The address map moves in the middle of a run — only another thread does
/// that, and here one does, at a store the program makes. Generated code
/// was given the page as it was mapped when the run began; the block the
/// store ends is the last of that run, and the next load reads what is
/// mapped there now. Once with the two blocks joined by a branch, which is
/// a step, and once by a branch through a register, which a jump serves.
#[test]
fn a_run_leaves_generated_code_when_the_address_map_moves() {
    let stepped = thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000
        0x3501, // 04: adds    r5, #1
        0x6075, // 06: str     r5, [r6, #4]          @ the map may move here
        0xe000, // 08: b.n     c
        0xbf00, // 0a: nop
        0x6830, // 0c: ldr     r0, [r6, #0]
        0x1824, // 0e: adds    r4, r4, r0
        0xe7f8, // 10: b.n     4
    ]);
    let jumped = thumb(&[
        0xf04f, 0x7600, // 00: mov.w   r6, #0x2000000
        0x467f, // 04: mov     r7, pc
        0x3709, // 06: adds    r7, #9                @ 10, in Thumb state
        0x3501, // 08: adds    r5, #1
        0x6075, // 0a: str     r5, [r6, #4]          @ the map may move here
        0x4738, // 0c: bx      r7
        0xbf00, // 0e: nop
        0x6830, // 10: ldr     r0, [r6, #0]
        0x1824, // 12: adds    r4, r4, r0
        0xe7f8, // 14: b.n     8
    ]);
    for cfg in parts() {
        for (n, program) in [&stepped, &jumped].into_iter().enumerate() {
            let bytes = image(program);
            for engine in [Engine::Jit, Engine::JitHost] {
                for every in [997, 64, 5] {
                    let reference = machine(cfg, &bytes, Engine::Interp);
                    let target = machine(cfg, &bytes, engine);
                    let (ours, theirs) = (
                        Remapper::attach(&reference, every),
                        Remapper::attach(&target, every),
                    );
                    // Long runs: the map moves many times inside each.
                    for ticks in [4096, 50_000, 9, 50_000, 200_000] {
                        compare(&reference, &target, ticks);
                    }
                    for k in 0..200 {
                        compare(&reference, &target, k % 13 + 1);
                    }
                    compare(&reference, &target, 100_000);
                    assert_eq!(ours.told.load(Relaxed), theirs.told.load(Relaxed));
                    assert!(theirs.told.load(Relaxed) > 20 * every);
                    for (a, b) in ours.stores.iter().zip(&theirs.stores) {
                        let (mut x, mut y) = ([0u8; 16], [0u8; 16]);
                        a.read_at(0, &mut x).expect("in range");
                        b.read_at(0, &mut y).expect("in range");
                        assert_eq!(x, y);
                        assert_ne!(x[4..8], [x[0]; 4], "both were stored to");
                    }
                    assert_translated(&target.cpu, engine);
                    if every > 5 {
                        assert_inlined(&target.cpu, engine);
                    }
                    if n == 1 && every == 997 {
                        assert_jumped(&target.cpu, engine);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The access flag
// ---------------------------------------------------------------------------

/// [`paged_program`] with `set` ORed into `SCTLR` beside `M`.
fn paged_program_with_sctlr(set: u32, tail: &[u32]) -> Vec<u8> {
    let mut bytes = paged_program(tail);
    // After `orr r0, r0, #1`, ahead of the loop: no branch crosses it.
    bytes.splice(24..24, set.to_le_bytes());
    bytes
}

/// A data abort handler that sets the access flag of the small page the
/// fault address is in — in the table at `0x8000` — counts in r9, and runs
/// the instruction again.
fn with_access_flag_handler(bytes: &mut [u8]) {
    for (n, word) in [
        0xe289_9001u32, // add  r9, r9, #1
        0xee16_cf10,    // mrc  p15, 0, r12, c6, c0, 0   @ DFAR
        0xe1a0_c62c,    // mov  r12, r12, lsr #12
        0xe20c_c0ff,    // and  r12, r12, #0xff
        0xe3a0_b902,    // mov  r11, #0x8000
        0xe79b_210c,    // ldr  r2, [r11, r12, lsl #2]
        0xe382_2010,    // orr  r2, r2, #0x10            @ AP[0]: the flag
        0xe78b_210c,    // str  r2, [r11, r12, lsl #2]
        0xe25e_f008,    // subs pc, lr, #8
    ]
    .into_iter()
    .enumerate()
    {
        put_word(bytes, 0x400 + 4 * n as u32, word);
    }
}

/// `SCTLR.AFE` on, and small pages whose access flag is clear (DDI 0406C
/// B3.7.1, B3.7.3): the first touch of each is an Access flag fault, taken
/// by the core, and the handler sets the flag the way an operating system
/// does. A page is generated code's only after that. Then, every time
/// round, the handler's work is undone for one page — the flag cleared and
/// the TLB told, each way a guest tells it — and that page faults once
/// more, before anything is read from it or written to it.
#[test]
fn a_page_whose_access_flag_is_clear_faults_before_it_is_generated_codes() {
    // `orr r0, r0, #0x20000000`: AFE.
    const AFE: u32 = 0xe380_0202;
    // The flag of page `r8 mod 16` cleared, r8 counting the rounds.
    let age = [
        0xe288_8001u32, // add  r8, r8, #1
        0xe208_c00f,    // and  r12, r8, #15
        0xe3a0_b902,    // mov  r11, #0x8000
        0xe79b_210c,    // ldr  r2, [r11, r12, lsl #2]
        0xe3c2_2010,    // bic  r2, r2, #0x10
        0xe78b_210c,    // str  r2, [r11, r12, lsl #2]
    ];
    // What the guest then tells the TLB: nothing, so the flag is not looked
    // at again; or one of the invalidations.
    let told: [Option<u32>; 7] = [
        None,
        Some(0xee08_0f17), // mcr p15, 0, r0, c8, c7, 0   @ TLBIALL
        Some(0xee08_0f37), // mcr p15, 0, r0, c8, c7, 1   @ TLBIMVA
        Some(0xee08_0f57), // mcr p15, 0, r0, c8, c7, 2   @ TLBIASID
        Some(0xee08_0f16), // mcr p15, 0, r0, c8, c6, 0   @ DTLBIALL
        Some(0xee08_0f36), // mcr p15, 0, r0, c8, c6, 1   @ DTLBIMVA
        Some(0xee08_0f33), // mcr p15, 0, r0, c8, c3, 1   @ TLBIMVAIS
    ];
    // AP[2:1] = 01, read and write at any privilege; AP[0], the flag, clear.
    const UNTOUCHED: u32 = 0x022;
    for tlbi in told {
        let mut tail = age.to_vec();
        tail.extend(tlbi);
        let mut bytes = paged_image(&paged_program_with_sctlr(AFE, &tail), UNTOUCHED);
        with_access_flag_handler(&mut bytes);
        paged(Config::CORTEX_A9, &bytes, |target, engine| {
            // r8 began as the table's address.
            let (faults, rounds) = (target.cpu.reg(9), target.cpu.reg(8) - 0x4000);
            assert!(rounds > 30, "{rounds} rounds");
            if tlbi.is_some() {
                // Sixteen first touches, and one for each round's page
                // since — but for the round under way.
                assert!(
                    faults >= 16 + rounds - 1 && faults <= 16 + rounds,
                    "{faults} faults in {rounds} rounds"
                );
            } else {
                // A translation in the TLB is not walked again; one the
                // TLB has since given its slot to something else is.
                assert!(
                    faults >= 16 && faults < 16 + rounds / 2,
                    "{faults} faults in {rounds} rounds"
                );
            }
            assert_inlined(&target.cpu, engine);
        });
    }
}

// ---------------------------------------------------------------------------
// Every event that changes what an address means
// ---------------------------------------------------------------------------

/// What a guest does to its translations beyond what
/// `a_change_of_translation_takes_generated_codes_pages_away` goes through,
/// each every time round the sixteen pages, with those pages in generated
/// code's hands: the MMU off and on, `SCTLR.AFE` over pages whose flag is
/// clear, a table entry rewritten with each of the invalidations after it,
/// and a table entry rewritten with none.
#[test]
fn every_change_of_regime_takes_generated_codes_pages_away() {
    // `SCTLR.M` the other way: megabyte 1 is then itself, not the frames the
    // table sends it to.
    let mmu = [
        0xee11_0f10u32, // mrc p15, 0, r0, c1, c0, 0
        0xe220_0001,    // eor r0, r0, #1
        0xee01_0f10,    // mcr p15, 0, r0, c1, c0, 0
    ];
    // `SCTLR.AFE` the other way.
    let afe = [
        0xee11_0f10u32, // mrc p15, 0, r0, c1, c0, 0
        0xe220_0202,    // eor r0, r0, #0x20000000
        0xee01_0f10,    // mcr p15, 0, r0, c1, c0, 0
    ];
    // Pages 0 and 1 of megabyte 1 exchange frames.
    let swap = [
        0xe3a0_b902u32, // mov r11, #0x8000
        0xe59b_0000,    // ldr r0, [r11]
        0xe59b_2004,    // ldr r2, [r11, #4]
        0xe58b_2000,    // str r2, [r11]
        0xe58b_0004,    // str r0, [r11, #4]
    ];
    for (cfg, open, _) in paging_parts() {
        let v7 = open == 0x032;
        let mut tails: Vec<(Vec<u32>, u32, bool)> = alloc::vec![
            (mmu.to_vec(), open, false),
            // Stale, as the architecture has it: the TLB is not told.
            (swap.to_vec(), open, false),
        ];
        if v7 {
            // Privileged read and write with the flag clear: every access
            // faults while AFE is set and none while it is not.
            tails.push((afe.to_vec(), 0x022, true));
        }
        let invalidations: &[u32] = if v7 {
            &[
                0xee08_0f17, // c8, c7, 0   TLBIALL
                0xee08_0f37, // c8, c7, 1   TLBIMVA
                0xee08_0f57, // c8, c7, 2   TLBIASID
                0xee08_0f16, // c8, c6, 0   DTLBIALL
                0xee08_0f36, // c8, c6, 1   DTLBIMVA
                0xee08_0f56, // c8, c6, 2   DTLBIASID
                0xee08_0f13, // c8, c3, 0   TLBIALLIS
                0xee08_0f33, // c8, c3, 1   TLBIMVAIS
                0xee08_0f53, // c8, c3, 2   TLBIASIDIS
            ]
        } else {
            &[
                0xee08_0f17, // c8, c7, 0   invalidate all
                0xee08_0f37, // c8, c7, 1   invalidate one
                0xee08_0f16, // c8, c6, 0   invalidate the data TLB
                0xee08_0f36, // c8, c6, 1   invalidate one of the data TLB
            ]
        };
        for &tlbi in invalidations {
            let mut tail = swap.to_vec();
            tail.push(tlbi);
            tails.push((tail, open, false));
        }
        for (n, (tail, small_page, aborts)) in tails.into_iter().enumerate() {
            paged(
                cfg,
                &paged_image(&paged_program(&tail), small_page),
                |target, engine| {
                    assert_eq!(target.cpu.reg(9) > 0, aborts, "{cfg:?} tail {n}: aborts");
                    assert_inlined(&target.cpu, engine);
                },
            );
        }
    }
}

/// `TTBCR.N` moves the top half of the address space from `TTBR0`'s table
/// to `TTBR1`'s (DDI 0406C B3.5.4), which here maps it to other frames: the
/// same pages, through the other table, every time round.
#[test]
fn the_split_between_the_two_tables_takes_generated_codes_pages_away() {
    let tail = [
        0xe3a0_0903u32, // mov r0, #0xc000
        0xee02_0f30,    // mcr p15, 0, r0, c2, c0, 1   @ TTBR1
        0xe222_2001,    // eor r2, r2, #1
        0xee02_2f50,    // mcr p15, 0, r2, c2, c0, 2   @ TTBCR.N: 0 or 1
    ];
    let mut program = paged_program(&tail);
    // `orr r10, r10, #0x80000000` after `mov r10, #0x100000`: megabyte
    // 0x801.
    program.splice(32..32, 0xe38a_a102u32.to_le_bytes());
    let mut bytes = paged_image(&program, 0x032);
    put_word(&mut bytes, 0x4000 + 0x801 * 4, 0x8000 | (1 << 5) | 0b01);
    put_word(&mut bytes, 0xc000 + 0x801 * 4, 0x8400 | (1 << 5) | 0b01);
    paged(Config::CORTEX_A9, &bytes, |target, engine| {
        assert_eq!(target.cpu.reg(9), 0, "nothing aborts");
        assert_eq!(target.cpu.reg(10), 0x8010_0000);
        assert_inlined(&target.cpu, engine);
    });
}

/// The ARM926EJ-S's Fast Context Switch Extension relocates an address
/// below 32 MiB by the process identifier (ARM ARM B8): with the MMU on, to
/// another megabyte of the table, and with it off, to another address
/// altogether. The identifier changes every time round.
#[test]
fn the_fast_context_switch_identifier_takes_generated_codes_pages_away() {
    let tail = [
        0xe222_2402u32, // eor r2, r2, #0x2000000
        0xee0d_2f10,    // mcr p15, 0, r2, c13, c0, 0   @ FCSE PID
    ];
    // With the MMU on: megabyte 0x20 is megabyte 0 again, where the code
    // is, and megabyte 0x21 is megabyte 1 through the other table.
    let mut bytes = paged_image(&paged_program(&tail), 0xff2);
    put_word(&mut bytes, 0x4000 + 0x20 * 4, (0b11 << 10) | 0b10);
    put_word(&mut bytes, 0x4000 + 0x21 * 4, 0x8400 | (1 << 5) | 0b01);
    paged(Config::ARM926EJS_MMU, &bytes, |target, engine| {
        assert_eq!(target.cpu.reg(9), 0, "nothing aborts");
        assert_inlined(&target.cpu, engine);
    });
    // With the MMU off: the same two megabytes again at 32 MiB, in RAM of
    // their own, which the identifier sends every access to.
    let mut words = alloc::vec![
        0xe3a0_a601u32, //    mov   r10, #0x100000
        0xe3a0_1000,    //    mov   r1, #0
        0xe08a_3501,    // 1: add   r3, r10, r1, lsl #10
        0xe593_4010,    //    ldr   r4, [r3, #0x10]
        0xe084_4001,    //    add   r4, r4, r1
        0xe583_4020,    //    str   r4, [r3, #0x20]
        0xe281_1001,    //    add   r1, r1, #1
        0xe211_103f,    //    ands  r1, r1, #63
        0x1aff_fff8,    //    bne   1b
    ];
    words.extend(tail);
    words.push(0xeaff_fff5); //    b     1b
    let bytes = image(&arm(&words));
    for engine in [Engine::Jit, Engine::JitHost] {
        let build = |engine| {
            let m = Machine::new(Config::ARM926EJS_MMU, &bytes, true);
            let mut other = bytes.clone();
            for byte in &mut other[0x10_0000..] {
                *byte = !*byte;
            }
            m.space
                .topology()
                .map(Region::ram("other", ram_holding(&other)), 0x0200_0000)
                .expect("maps");
            Machine {
                cpu: m.cpu.with_engine(engine),
                space: m.space,
            }
        };
        let reference = build(Engine::Interp);
        let target = build(engine);
        let both = |m: &Machine| -> Vec<u32> {
            [0x10_0000u32, 0x0210_0000]
                .into_iter()
                .flat_map(|base| (0..64).map(move |k| base + k * 0x400 + 0x20))
                .map(|at| m.word(at))
                .collect()
        };
        for ticks in [1, 9, 4096, 11, 8192, 3, 20_000] {
            compare(&reference, &target, ticks);
            assert!(both(&reference) == both(&target), "budget {ticks}");
        }
        for n in 0..300 {
            compare(&reference, &target, n % 17 + 1);
        }
        compare(&reference, &target, 30_000);
        assert!(both(&reference) == both(&target));
        assert_ne!(target.word(0x10_0020), target.word(0x0210_0020));
        assert_translated(&target.cpu, engine);
        assert_inlined(&target.cpu, engine);
    }
}

/// A snapshot loaded and a reset taken with pages in generated code's
/// hands: the core goes on from the state it is given, under the
/// translation that state has, and from the reset vector with the MMU off.
#[test]
fn a_restore_and_a_reset_take_generated_codes_pages_away() {
    // The other tables, every time round.
    let ttbr = [
        0xe228_8902u32, // eor r8, r8, #0x8000
        0xee02_8f10,    // mcr p15, 0, r8, c2, c0, 0
    ];
    for (cfg, open, _) in paging_parts() {
        let bytes = paged_image(&paged_program(&ttbr), open);
        for engine in [Engine::Jit, Engine::JitHost] {
            let reference = Machine::new(cfg, &bytes, true);
            let mut target = Machine::new(cfg, &bytes, true);
            target.cpu = target.cpu.with_engine(engine);
            compare(&reference, &target, 20_000);
            for round in 0..40u64 {
                // A state from part-way round the pages, under one pair of
                // tables; then on, into the other pair; then back.
                compare(&reference, &target, 700 + 37 * round);
                let saved = snapshot(&target.cpu);
                compare(&reference, &target, 1300 + 91 * round);
                restore(&target.cpu, &saved);
                restore(&reference.cpu, &saved);
                compare(&reference, &target, 5000);
                for k in 0..20 {
                    compare(&reference, &target, (k + round) % 9 + 1);
                }
                assert!(frames(&reference) == frames(&target), "round {round}");
            }
            assert_inlined(&target.cpu, engine);
            let before = target.cpu.jit_inlined();
            for round in 0..6u64 {
                for m in [&reference, &target] {
                    Device::reset(&m.cpu, ResetKind::Cold);
                }
                // The first instructions again, the MMU off for them.
                for k in 0..30 {
                    compare(&reference, &target, (k + round) % 5 + 1);
                }
                compare(&reference, &target, 9000 + 77 * round);
                assert!(frames(&reference) == frames(&target), "reset {round}");
            }
            if NATIVE && engine == Engine::JitHost {
                assert!(target.cpu.jit_inlined().0 > before.0);
            }
            assert_eq!(target.cpu.reg(9), 0, "nothing aborts");
        }
    }
}

/// An MMU that keeps no stamp makes no promise that its regime stands
/// between two instructions, and the core makes no access of a block's for
/// it: every one is the interpreter's. Generated code is given nothing the
/// core would not do itself, so it makes none either.
#[test]
fn an_mmu_that_keeps_no_stamp_gives_generated_code_nothing() {
    use crate::aprofile::cp::{Fault, Mmu, Pa, PhysMem, Regime, Va};

    /// The part's own MMU, without its stamp.
    #[derive(Debug)]
    struct Unstamped(Arc<crate::aprofile::cp15v7::Cp15v7>);
    impl Mmu for Unstamped {
        fn regime(&self) -> Regime {
            self.0.regime()
        }
        fn translating(&self) -> bool {
            self.0.translating()
        }
        fn translate(
            &self,
            mem: &dyn PhysMem,
            va: Va,
            kind: crate::aprofile::cp::AccessKind,
            privileged: bool,
        ) -> ::core::result::Result<Pa, Fault> {
            self.0.translate(mem, va, kind, privileged)
        }
        fn translate_debug(&self, mem: &dyn PhysMem, va: Va) -> ::core::result::Result<Pa, Fault> {
            self.0.translate_debug(mem, va)
        }
        fn report_abort(&self, va: Va, fault: Fault, kind: crate::aprofile::cp::AccessKind) {
            self.0.report_abort(va, fault, kind);
        }
    }
    let ttbr = [
        0xe228_8902u32, // eor r8, r8, #0x8000
        0xee02_8f10,    // mcr p15, 0, r8, c2, c0, 0
    ];
    let bytes = paged_image(&paged_program(&ttbr), 0x032);
    for engine in [Engine::Jit, Engine::JitHost] {
        let build = |engine| {
            let mut m = Machine::new(Config::CORTEX_A9, &bytes, true);
            m.cpu = m.cpu.with_engine(engine);
            let cp = Arc::clone(m.cpu.cp15v7().expect("a Cortex-A9 has its CP15"));
            m.cpu.attach_mmu(Arc::new(Unstamped(cp)));
            m
        };
        let reference = build(Engine::Interp);
        let target = build(engine);
        for ticks in [1, 9, 4096, 11, 8192, 3, 20_000] {
            compare(&reference, &target, ticks);
            assert!(frames(&reference) == frames(&target), "budget {ticks}");
        }
        for n in 0..300 {
            compare(&reference, &target, n % 17 + 1);
        }
        compare(&reference, &target, 30_000);
        assert!(frames(&reference) == frames(&target));
        assert_eq!(target.cpu.jit_inlined(), (0, 0));
    }
}
