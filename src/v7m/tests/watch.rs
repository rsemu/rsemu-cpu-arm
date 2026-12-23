//! The access observer (`core::exec::observe`) on the M profile: what a
//! record is for each kind of access this core makes, and how it stops.

use rsemu_core::exec::observe::{
    AccessKinds, AccessLog, AccessObserver, AccessWatch, MemAccess, MemAccessKind, Verdict,
    WatchSet,
};
use rsemu_core::exec::{Access as ExitAccess, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sched::Budget;

use super::*;
use MemAccessKind::{Load, Store};

/// A buffer in the harness's RAM, clear of the code and the stack.
const BUF: u32 = 0x800;

/// Watch every access of `h`'s core, into a log.
fn watch_all(h: &Harness) -> Arc<AccessLog> {
    let log = Arc::new(AccessLog::new());
    assert!(
        h.cpu
            .set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone())))
    );
    log
}

/// Step `n` times and take what was reported.
fn steps(h: &Harness, log: &AccessLog, n: usize) -> Vec<MemAccess> {
    for _ in 0..n {
        h.cpu.step();
    }
    log.take()
}

/// The record this core makes: there is no translation, so the physical
/// address is the address.
fn rec(kind: MemAccessKind, pc: u32, address: u32, bytes: &[u8]) -> MemAccess {
    MemAccess::new(kind, u64::from(pc), u64::from(address), bytes).with_physical(u64::from(address))
}

/// A record of one word.
fn word(kind: MemAccessKind, pc: u32, address: u32, value: u32) -> MemAccess {
    rec(kind, pc, address, &value.to_le_bytes())
}

#[test]
fn a_core_says_what_it_can_observe_and_keeps_what_it_is_given() {
    let h = Harness::m4(&[0xbf00]);
    assert_eq!(h.cpu.observable_accesses(), AccessKinds::ALL);
    assert_eq!(Device::access_watch_kinds(&*h.cpu), AccessKinds::ALL);
    assert!(h.cpu.access_watch().is_none());
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x800u64..0x810);
    assert!(
        h.cpu
            .set_access_watch(Some(AccessWatch::new(set.clone(), log.clone())))
    );
    assert_eq!(h.cpu.access_watch().unwrap().set(), &set);
    // A reset leaves it attached.
    Device::reset(&*h.cpu, rsemu_core::device::ResetKind::Cold);
    assert!(h.cpu.access_watch().is_some());
    // An empty set is no watch, and so is `None`.
    assert!(
        h.cpu
            .set_access_watch(Some(AccessWatch::new(WatchSet::new(), log)))
    );
    assert!(h.cpu.access_watch().is_none());
    assert!(h.cpu.set_access_watch(None));
    assert!(h.cpu.access_watch().is_none());
}

#[test]
fn scalar_loads_and_stores_are_reported_at_their_own_width() {
    let h = Harness::m4(&[
        0x6001, // str   r1, [r0]
        0x6802, // ldr   r2, [r0]
        0x7041, // strb  r1, [r0, #1]
        0x8842, // ldrh  r2, [r0, #2]
        0xf990, 0x3000, // ldrsb r3, [r0]
    ]);
    let log = watch_all(&h);
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x8899_aabb);
    assert_eq!(
        steps(&h, &log, 5),
        [
            rec(Store, ENTRY, BUF, &[0xbb, 0xaa, 0x99, 0x88]),
            rec(Load, ENTRY + 2, BUF, &[0xbb, 0xaa, 0x99, 0x88]),
            rec(Store, ENTRY + 4, BUF + 1, &[0xbb]),
            rec(Load, ENTRY + 6, BUF + 2, &[0x99, 0x88]),
            rec(Load, ENTRY + 8, BUF, &[0xbb]),
        ]
    );
    assert_eq!(h.cpu.reg(3), 0xffff_ffbb, "the bytes are before extension");
}

#[test]
fn a_multiple_transfer_is_a_record_a_register() {
    let h = Harness::m4(&[
        0xb530, // push  {r4, r5, lr}
        0xe9c0, 0x1202, // strd  r1, r2, [r0, #8]
        0xe9d0, 0x6702, // ldrd  r6, r7, [r0, #8]
        0xc00e, // stmia r0!, {r1, r2, r3}
        0xe890, 0x0070, // ldm.w r0, {r4, r5, r6}
        0xbd30, // pop   {r4, r5, pc}
    ]);
    let log = watch_all(&h);
    h.cpu.set_reg(0, BUF);
    for (r, v) in [(1, 0x11), (2, 0x22), (3, 0x33), (4, 0x44), (5, 0x55)] {
        h.cpu.set_reg(r, v);
    }
    h.cpu.set_reg(14, 0x101);
    let sp = STACK - 12;
    assert_eq!(
        steps(&h, &log, 1),
        [
            word(Store, ENTRY, sp, 0x44),
            word(Store, ENTRY, sp + 4, 0x55),
            word(Store, ENTRY, sp + 8, 0x101),
        ]
    );
    assert_eq!(
        steps(&h, &log, 2),
        [
            word(Store, ENTRY + 2, BUF + 8, 0x11),
            word(Store, ENTRY + 2, BUF + 12, 0x22),
            word(Load, ENTRY + 6, BUF + 8, 0x11),
            word(Load, ENTRY + 6, BUF + 12, 0x22),
        ]
    );
    assert_eq!(
        steps(&h, &log, 2),
        [
            word(Store, ENTRY + 10, BUF, 0x11),
            word(Store, ENTRY + 10, BUF + 4, 0x22),
            word(Store, ENTRY + 10, BUF + 8, 0x33),
            // `r0` was written back: the load starts past the three words.
            word(Load, ENTRY + 12, BUF + 12, 0x22),
            word(Load, ENTRY + 12, BUF + 16, 0),
            word(Load, ENTRY + 12, BUF + 20, 0),
        ]
    );
    assert_eq!(
        steps(&h, &log, 1),
        [
            word(Load, ENTRY + 16, sp, 0x44),
            word(Load, ENTRY + 16, sp + 4, 0x55),
            word(Load, ENTRY + 16, sp + 8, 0x101),
        ]
    );
    assert_eq!(h.cpu.pc(), 0x100);
}

#[test]
fn an_unaligned_access_is_one_record_and_a_literal_names_its_address() {
    let h = Harness::m4(&[
        0xf8c0, 0x1001, // str.w r1, [r0, #1]
        0xf8d0, 0x2001, // ldr.w r2, [r0, #1]
        0x4901, // ldr   r1, [pc, #4]
        0xbf00, 0xbf00, 0xbf00, 0x5678, 0x1234,
    ]);
    let log = watch_all(&h);
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x0403_0201);
    assert_eq!(
        steps(&h, &log, 3),
        [
            rec(Store, ENTRY, BUF + 1, &[1, 2, 3, 4]),
            rec(Load, ENTRY + 4, BUF + 1, &[1, 2, 3, 4]),
            word(Load, ENTRY + 8, ENTRY + 16, 0x1234_5678),
        ]
    );
}

#[test]
fn a_store_that_faults_reports_only_the_bytes_memory_holds() {
    // The store runs off the end of RAM after one byte: that byte is in
    // memory and is reported, and then the fault's frame is.
    let h = Harness::m4(&[0xf8c0, 0x1003]); // str.w r1, [r0, #3]
    let log = watch_all(&h);
    h.cpu.set_reg(0, RAM as u32 - 4);
    h.cpu.set_reg(1, 0x0403_0201);
    let seen = steps(&h, &log, 1);
    assert_eq!(seen[0], rec(Store, ENTRY, RAM as u32 - 1, &[1]));
    assert_eq!(
        seen.len(),
        1 + 8,
        "the byte, and the eight words of the frame"
    );
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);

    // One that faults outright reports nothing of its own, and neither does
    // a load.
    for insn in [0x6001u16, 0x6802] {
        let h = Harness::m4(&[insn]);
        let log = watch_all(&h);
        h.cpu.set_reg(0, 0x8000);
        let seen = steps(&h, &log, 1);
        assert_eq!(seen.len(), 8, "{insn:#x}: only the frame");
        assert!(seen.iter().all(|a| a.is_store() && a.address() < 0x1000));
    }
}

#[test]
fn an_exception_frame_is_eight_records_that_name_the_instruction() {
    // `SVC #7` ; `NOP`, with the SVCall vector at a `BX lr`.
    let h = Harness::m4(&[0xdf07, 0xbf00, 0xbf00]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    let log = watch_all(&h);
    for (r, v) in [(0, 0xa0), (1, 0xa1), (2, 0xa2), (3, 0xa3), (12, 0xac)] {
        h.cpu.set_reg(r, v);
    }
    h.cpu.set_reg(14, 0xffff_ffff);
    let frame = STACK - 32;
    let psr = h.cpu.xpsr();
    let pushed = [0xa0, 0xa1, 0xa2, 0xa3, 0xac, 0xffff_ffff, ENTRY + 2, psr];
    let seen = steps(&h, &log, 1);
    let want: Vec<_> = (0..8u32)
        .map(|k| word(Store, ENTRY, frame + k * 4, pushed[k as usize]))
        .collect();
    // The frame is pushed in the order the core issues it; compare as sets
    // of the same eight words.
    let mut sorted = seen.clone();
    sorted.sort_by_key(MemAccess::address);
    assert_eq!(sorted, want);
    // The return pops them, and that is the `BX lr`'s doing.
    let mut seen = steps(&h, &log, 1);
    seen.sort_by_key(MemAccess::address);
    let want: Vec<_> = (0..8u32)
        .map(|k| word(Load, 0x300, frame + k * 4, pushed[k as usize]))
        .collect();
    assert_eq!(seen, want);
    assert_eq!(h.cpu.pc(), ENTRY + 2);
}

#[test]
fn an_interrupts_frame_names_the_instruction_it_interrupted() {
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00]);
    h.cpu.with_sys(|s| s.enable[0] |= 1 << 19);
    let log = watch_all(&h);
    h.cpu.step();
    assert!(log.take().is_empty(), "a `NOP` touches nothing");
    h.cpu.pend_irq(3);
    let seen = steps(&h, &log, 1);
    assert_eq!(h.cpu.current_exception(), Exception(19));
    assert_eq!(seen.len(), 8);
    assert!(
        seen.iter()
            .all(|a| a.is_store() && a.pc() == u64::from(ENTRY + 2) && a.width() == 4),
        "{seen:?}"
    );
    // And the next instruction's accesses are its own again.
    h.cpu.set_pc(LOAD_GADGET);
    h.cpu.set_reg(1, BUF);
    assert_eq!(steps(&h, &log, 1), [word(Load, LOAD_GADGET, BUF, 0)]);
}

#[test]
fn a_store_exclusive_reports_only_when_it_stores() {
    let h = Harness::m4(&[
        0xe850, 0x2f00, // ldrex r2, [r0]
        0xe840, 0x1300, // strex r3, r1, [r0]
        0xe840, 0x1300, // strex r3, r1, [r0]   ; the monitor is open
    ]);
    let log = watch_all(&h);
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x77);
    assert_eq!(
        steps(&h, &log, 3),
        [word(Load, ENTRY, BUF, 0), word(Store, ENTRY + 4, BUF, 0x77)]
    );
    assert_eq!(h.cpu.reg(3), 1, "the second one failed");
}

#[test]
fn a_bit_band_alias_and_the_system_control_space_are_reported_as_addressed() {
    let h = Harness::m4(&[]);
    let log = watch_all(&h);
    // Bit 3 of the byte at `SRAM + 1`, through its alias.
    let alias = 0x2200_0000 + 32 + 3 * 4;
    h.write_via_cpu(alias, 0xff);
    assert_eq!(h.word(SRAM), 0x0800);
    assert_eq!(log.take(), [word(Store, STORE_GADGET, alias, 0xff)]);
    assert_eq!(h.read_via_cpu(alias), 1);
    assert_eq!(log.take(), [word(Load, LOAD_GADGET, alias, 1)]);
    // `VTOR`, in the System Control Space.
    h.write_via_cpu(0xe000_ed08, 0x2000_0000);
    assert_eq!(
        log.take(),
        [word(Store, STORE_GADGET, 0xe000_ed08, 0x2000_0000)]
    );
}

#[test]
fn only_the_armed_ranges_and_kinds_are_reported() {
    let h = Harness::m4(&[
        0x7001, // strb r1, [r0]
        0x6081, // str  r1, [r0, #8]
        0xf8c0, 0x1006, // str.w r1, [r0, #6]  ; overlaps the armed range
        0x6882, // ldr  r2, [r0, #8]
        0x6101, // str  r1, [r0, #16]
    ]);
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, u64::from(BUF) + 8..u64::from(BUF) + 16);
    assert!(
        h.cpu
            .set_access_watch(Some(AccessWatch::new(set, log.clone())))
    );
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x0403_0201);
    assert_eq!(
        steps(&h, &log, 5),
        [
            word(Store, ENTRY + 2, BUF + 8, 0x0403_0201),
            word(Store, ENTRY + 4, BUF + 6, 0x0403_0201),
        ]
    );
}

#[test]
fn a_big_endian_part_reports_the_bytes_memory_holds() {
    let ram = Arc::new(RamStore::new(RAM));
    ram.write_at(0, &STACK.to_be_bytes()).unwrap();
    ram.write_at(4, &(ENTRY | 1).to_be_bytes()).unwrap();
    for (i, half) in [0x6001u16, 0x8842, 0x7001].iter().enumerate() {
        ram.write_at(u64::from(ENTRY) + (i as u64) * 2, &half.to_le_bytes())
            .unwrap();
    }
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .unwrap();
    let cpu = ArmV7m::new(Config::CORTEX_M4.with_endian(Endian::Big));
    cpu.attach_space(Arc::new(space));
    cpu.step();
    let log = Arc::new(AccessLog::new());
    assert!(cpu.set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone()))));
    cpu.set_reg(0, BUF);
    cpu.set_reg(1, 0x1122_3344);
    for _ in 0..3 {
        cpu.step();
    }
    assert_eq!(
        log.take(),
        [
            rec(Store, ENTRY, BUF, &[0x11, 0x22, 0x33, 0x44]),
            rec(Load, ENTRY + 2, BUF + 2, &[0x33, 0x44]),
            rec(Store, ENTRY + 4, BUF, &[0x44]),
        ]
    );
    let mut held = [0u8; 4];
    for (k, byte) in held.iter_mut().enumerate() {
        *byte = ram.read_u8(u64::from(BUF) + k as u64).unwrap();
    }
    assert_eq!(held, [0x44, 0x22, 0x33, 0x44]);
}

/// An observer that logs and asks the core to stop for every store.
#[derive(Debug, Default)]
struct StopOnStore {
    log: AccessLog,
}

impl AccessObserver for StopOnStore {
    fn access(&self, access: &MemAccess) -> Verdict {
        let _ = self.log.access(access);
        if access.is_store() {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

fn stop_on_store(h: &Harness) -> Arc<StopOnStore> {
    let stopper = Arc::new(StopOnStore::default());
    assert!(h.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::ALL,
        stopper.clone()
    ))));
    stopper
}

#[test]
fn an_observer_that_asks_stops_the_core_after_the_instruction() {
    let h = Harness::m4(&[
        0x6802, // ldr  r2, [r0]
        0xb530, // push {r4, r5, lr}
        0xbf00, // nop
        0x6001, // str  r1, [r0]   ; faults the second time round
        0xbf00, // nop
        0xe7fe, // b .
    ]);
    let stopper = stop_on_store(&h);
    // No exit is armed: a watch exit does not ask the mask.
    assert_eq!(h.cpu.exit_mask(), ExitMask::NONE);
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(4, 0x44);
    h.cpu.set_reg(5, 0x55);
    h.cpu.set_reg(14, 0x101);

    let run = h.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("the push stopped the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (u64::from(ENTRY + 2), 2));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (u64::from(STACK - 12), ExitAccess::Write, 4),
        "the first access that asked, and its width"
    );
    assert_eq!(h.cpu.pc(), ENTRY + 4, "the instruction is complete");
    assert_eq!(h.cpu.reg(13), STACK - 12, "and so is its writeback");
    assert_eq!(stopper.log.take().len(), 4, "the load and all three words");
    assert_eq!(h.word(STACK - 4), 0x101, "nothing was torn");

    // Not a halt: it carries on, and stops when asked again.
    let run = h.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("the store");
    assert_eq!(
        (exit.reason, exit.pc, exit.len),
        (ExitReason::WATCH, u64::from(ENTRY + 6), 2)
    );
    assert_eq!(h.cpu.pc(), ENTRY + 8);
    let _ = stopper.log.take();

    // An instruction that leaves the core as a fault takes that exit, and
    // nothing is owed for it afterwards.
    h.cpu.set_exit_mask(ExitMask::USER);
    h.cpu.set_pc(ENTRY + 6);
    h.cpu.set_reg(0, 0x8000);
    let run = h.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("a fault");
    assert_eq!(
        (exit.reason, exit.pc),
        (ExitReason::FAULT, u64::from(ENTRY + 6))
    );
    assert!(stopper.log.take().is_empty());
    h.cpu.set_pc(ENTRY + 8);
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit, None);
}

#[test]
fn a_frame_an_observer_stops_on_leaves_the_core_in_the_handler() {
    // The frame an exception pushes is the access; the stop comes with the
    // entry complete and the handler's first instruction next.
    let h = Harness::m4(&[0xbf00, 0xdf07, 0xbf00]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0xe7fe);
    let stopper = stop_on_store(&h);
    let run = h.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("the frame stopped the core");
    assert_eq!(
        (exit.reason, exit.pc, exit.len),
        (ExitReason::WATCH, u64::from(ENTRY + 2), 2)
    );
    assert_eq!(exit.address, u64::from(STACK - 32));
    assert_eq!(h.cpu.pc(), 0x300);
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert_eq!(stopper.log.take().len(), 8, "the whole frame");
}

/// The route a machine-level host takes (`core::exec::observe`, "Stopping a
/// core the machine runs"): `Device::run` returns a tick count, so the exit
/// `run_to_exit` would have returned is kept for `take_access_stop`, and the
/// call executes nothing past the instruction that asked.
#[test]
fn a_core_the_machine_runs_stops_on_the_instruction_and_keeps_the_exit() {
    let program = [
        0xbf00, // nop
        0x6802, // ldr  r2, [r0]
        0xe9c0, 0x1202, // strd r1, r2, [r0, #8]
        0xbf00, 0xbf00, // nop ; nop
        0x6001, // str  r1, [r0]
        0xbf00, 0xbf00, // nop ; nop
        0xe7fe, // b .
    ];
    let mut totals = Vec::new();
    for budget in [10_000u64, 1, 2, 3, 5, 7] {
        let h = Harness::m4(&program);
        let stopper = Arc::new(StopOnStore::default());
        assert!(Device::attach_access_watch(
            &*h.cpu,
            Some(AccessWatch::everything(AccessKinds::ALL, stopper.clone()))
        ));
        assert!(h.cpu.access_watch().is_some(), "the same seam");
        assert_eq!(h.cpu.take_access_stop(), None, "nothing has stopped");
        h.cpu.set_reg(0, BUF);
        h.cpu.set_reg(1, 0x11);

        let run_to_stop = |total: &mut u64| loop {
            let used = Device::run(&*h.cpu, Budget::of(budget)).ticks;
            assert!(used <= budget, "never over the budget");
            *total += used;
            if let Some(exit) = h.cpu.take_access_stop() {
                return exit;
            }
            assert!(*total < 1000, "the core ran past the store");
        };
        let mut total = 0;
        let exit = run_to_stop(&mut total);
        assert_eq!(exit.reason, ExitReason::WATCH);
        assert_eq!((exit.pc, exit.len), (u64::from(ENTRY + 4), 4));
        assert_eq!(
            (exit.address, exit.access, exit.detail),
            (u64::from(BUF + 8), ExitAccess::Write, 4)
        );
        assert_eq!(h.cpu.pc(), ENTRY + 8, "complete, and nothing after it ran");
        assert_eq!(h.cpu.take_access_stop(), None, "handed out once");
        assert_eq!(stopper.log.take().len(), 3, "the load and both stores");
        let first = total + h.cpu.cycle_debt();

        // Not a halt: the next call carries on, and stops when asked again.
        let exit = run_to_stop(&mut total);
        assert_eq!(
            (exit.reason, exit.pc),
            (ExitReason::WATCH, u64::from(ENTRY + 12))
        );
        assert_eq!(h.cpu.pc(), ENTRY + 14);
        totals.push((first, total + h.cpu.cycle_debt()));

        // Detaching leaves the core an ordinary one that runs its budget
        // out.
        assert!(Device::attach_access_watch(&*h.cpu, None));
        h.cpu.set_pc(ENTRY);
        let debt = h.cpu.cycle_debt();
        assert_eq!(Device::run(&*h.cpu, Budget::of(64 + debt)).ticks, 64 + debt);
        assert_eq!(h.cpu.take_access_stop(), None);
    }
    assert!(
        totals.iter().all(|t| *t == totals[0]),
        "the ticks to each stop depend on the budgets: {totals:?}"
    );
}

/// Everything a guest could tell a watched run from an unwatched one by.
fn outcome(h: &Harness) -> (Regs, u64, Vec<u32>) {
    let words = (0..0x40).map(|k| h.word(BUF + k * 4)).collect();
    (h.cpu.regs(), h.cpu.cycles(), words)
}

/// A guest that loads, stores, pushes, pops, calls and takes an `SVC`.
const BUSY: [u16; 16] = [
    0x6001, // 200: str   r1, [r0]
    0x6802, // 202: ldr   r2, [r0]
    0x3201, // 204: adds  r2, #1
    0xb506, // 206: push  {r1, r2, lr}
    0xf8c0, 0x2005, // 208: str.w r2, [r0, #5]
    0xdf01, // 20c: svc   #1
    0xe9d0, 0x3400, // 20e: ldrd  r3, r4, [r0]
    0xbc06, // 212: pop   {r1, r2}
    0xf85d, 0xeb04, // 214: pop   {lr}
    0x3004, // 218: adds  r0, #4
    0x1909, // 21a: adds  r1, r1, r4
    0xe7f0, // 21c: b     200
    0xbf00,
];

fn busy() -> Harness {
    let h = Harness::m4(&BUSY);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770); // bx lr
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x1234_5678);
    h
}

#[test]
fn a_watch_changes_nothing_the_guest_can_see() {
    let plain = busy();
    let watched = busy();
    let log = watch_all(&watched);
    // And a third whose watch covers nothing the guest touches.
    let aside = busy();
    let mut set = WatchSet::new();
    set.watch(AccessKinds::ALL, 0x9000_0000u64..0x9000_0010);
    let quiet = Arc::new(AccessLog::new());
    assert!(
        aside
            .cpu
            .set_access_watch(Some(AccessWatch::new(set, quiet.clone())))
    );
    for round in 0..40 {
        assert_eq!(plain.cpu.run_budget(37), watched.cpu.run_budget(37));
        let _ = aside.cpu.run_budget(37);
        assert_eq!(outcome(&plain), outcome(&watched), "round {round}");
        assert_eq!(outcome(&plain), outcome(&aside), "round {round}");
    }
    assert!(log.len() > 100, "and it was watching: {}", log.len());
    assert!(quiet.is_empty());
}

#[test]
fn an_idle_loop_is_run_rather_than_skipped_while_it_is_watched() {
    // `ldr r2, [r0]` ; `b .-2`: a poll the idle tracker confirms and skips.
    let run = |watched: bool| {
        let h = Harness::m4(&[0x6802, 0xe7fd]);
        h.cpu.set_idle_skip(true);
        h.cpu.set_reg(0, BUF);
        let log = watched.then(|| watch_all(&h));
        for _ in 0..8 {
            assert_eq!(h.cpu.run_budget(1000), 1000);
        }
        (
            h.cpu.idle_stats().0,
            log.map_or(0, |log| log.len()),
            outcome(&h),
        )
    };
    let (skips, _, plain) = run(false);
    assert!(skips > 0, "the loop is one the tracker skips");
    let (skips, seen, watched) = run(true);
    assert_eq!(skips, 0);
    assert_eq!(plain, watched, "the same state either way");
    // Five cycles an iteration, one load in each.
    assert_eq!(seen, 8000 / 5, "every load was shown");
}

#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[test]
fn every_engine_reports_the_interpreters_records_in_its_order() {
    let run = |engine: Engine| {
        let mut h = busy();
        // The engine is a construction-time choice: rebuild the core on the
        // same memory.
        let cpu = Arc::new(ArmV7m::new(Config::CORTEX_M4).with_engine(engine));
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&h.ram)), 0)
            .unwrap();
        cpu.attach_space(Arc::new(space));
        cpu.step();
        cpu.set_reg(0, BUF);
        cpu.set_reg(1, 0x1234_5678);
        h.cpu = cpu;
        // Warm the translator before the watch arrives, so there are blocks
        // to throw away.
        for _ in 0..4 {
            let _ = h.cpu.run_budget(200);
        }
        let log = watch_all(&h);
        for _ in 0..10 {
            let _ = h.cpu.run_budget(200);
        }
        assert!(h.cpu.set_access_watch(None));
        for _ in 0..4 {
            let _ = h.cpu.run_budget(200);
        }
        (log.take(), outcome(&h))
    };
    let want = run(Engine::Interp);
    assert!(want.0.len() > 100);
    for engine in [Engine::Jit, Engine::JitHost] {
        assert_eq!(run(engine), want, "{engine:?}");
    }
}
