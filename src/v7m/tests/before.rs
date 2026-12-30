//! Stopping before an access on the M profile (`core::exec::observe`,
//! "Stopping before an access"): the contract's `Reference` tests on this
//! core, what each multi-access form leaves behind when one of its accesses
//! is refused, and the frames that cannot be refused.
//!
//! Every encoding was assembled with `llvm-mc -triple=thumbv7em
//! -mattr=+vfp4,+d16` and is named beside it.

use alloc::vec;
use std::sync::Mutex;

use rsemu_core::device::ResetKind;
use rsemu_core::exec::observe::{
    AccessKinds, AccessObserver, AccessWatch, MemAccess, MemAccessKind, PendingAccess, Verdict,
    WatchSet,
};
use rsemu_core::exec::{Access as ExitAccess, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sched::{Budget, Consumed};

#[cfg(feature = "cpu-arm-v7m-fp")]
use super::sys::fpccr;
use super::*;
use MemAccessKind::{Load, Store};

/// A buffer in the harness's RAM, clear of the code and the stack.
const BUF: u32 = 0x800;
/// Where the tests put a handler.
const HANDLER: u32 = 0x300;

const NOP: u16 = 0xbf00;
/// `str r1, [r0]`
const STR: u16 = 0x6001;
/// `str r1, [r0, #4]`
const STR_4: u16 = 0x6041;
/// `str r1, [r0, #8]`
const STR_8: u16 = 0x6081;
/// `ldr r2, [r0]`
const LDR: u16 = 0x6802;
/// `ldr r2, [r0, #4]`
const LDR_4: u16 = 0x6842;
/// `bx lr`
const BX_LR: u16 = 0x4770;
/// `svc #7`
const SVC: u16 = 0xdf07;
/// `b .`
const PARK: u16 = 0xe7fe;

/// Keeps what it is offered and what it is shown; refuses the accesses in
/// `refuse`, and stops after the fact on the addresses in `stop`.
#[derive(Debug, Default)]
struct Gate {
    refuse: Mutex<Vec<(MemAccessKind, u32)>>,
    stop: Vec<u32>,
    offered: Mutex<Vec<PendingAccess>>,
    seen: Mutex<Vec<MemAccess>>,
}

impl Gate {
    fn refusing(refuse: &[(MemAccessKind, u32)]) -> Gate {
        Gate {
            refuse: Mutex::new(refuse.to_vec()),
            ..Gate::default()
        }
    }

    fn refuse(&self, refuse: &[(MemAccessKind, u32)]) {
        *self.refuse.lock().unwrap() = refuse.to_vec();
    }

    fn offered(&self) -> Vec<PendingAccess> {
        ::core::mem::take(&mut *self.offered.lock().unwrap())
    }

    fn seen(&self) -> Vec<MemAccess> {
        ::core::mem::take(&mut *self.seen.lock().unwrap())
    }
}

impl AccessObserver for Gate {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().unwrap().push(*access);
        if self.stop.contains(&(access.address() as u32)) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }

    fn before(&self, access: &PendingAccess) -> Verdict {
        self.offered.lock().unwrap().push(*access);
        let refused = self
            .refuse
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

/// Attach `gate` to `h`'s core with the before-set over `before` and the
/// set over `after`, both for loads and stores.
fn gated(
    h: &Harness,
    gate: Gate,
    before: ::core::ops::Range<u32>,
    after: ::core::ops::Range<u32>,
) -> Arc<Gate> {
    let gate = Arc::new(gate);
    let (mut set, mut first) = (WatchSet::new(), WatchSet::new());
    set.watch(
        AccessKinds::ALL,
        u64::from(after.start)..u64::from(after.end),
    );
    first.watch(
        AccessKinds::ALL,
        u64::from(before.start)..u64::from(before.end),
    );
    let watch = AccessWatch::new(set, gate.clone()).with_before_set(first);
    assert!(h.cpu.set_access_watch(Some(watch)));
    gate
}

/// A gate over everything, before and after.
fn gate_all(h: &Harness, refuse: &[(MemAccessKind, u32)]) -> Arc<Gate> {
    let gate = Arc::new(Gate::refusing(refuse));
    let watch = AccessWatch::everything(AccessKinds::ALL, gate.clone())
        .with_before_set(WatchSet::everything(AccessKinds::ALL));
    assert!(h.cpu.set_access_watch(Some(watch)));
    gate
}

/// What a store of the word `value` the instruction at `pc` is about to
/// make is offered as: there is no translation, so the physical address is
/// the address.
fn store(pc: u32, address: u32, value: u32) -> PendingAccess {
    PendingAccess::store(u64::from(pc), u64::from(address), &value.to_le_bytes())
        .with_physical(u64::from(address))
}

/// The same for a load of `width` bytes.
fn load(pc: u32, address: u32, width: u8) -> PendingAccess {
    PendingAccess::load(u64::from(pc), u64::from(address), width).with_physical(u64::from(address))
}

/// A record of one word.
fn word(kind: MemAccessKind, pc: u32, address: u32, value: u32) -> MemAccess {
    MemAccess::new(
        kind,
        u64::from(pc),
        u64::from(address),
        &value.to_le_bytes(),
    )
    .with_physical(u64::from(address))
}

/// Step once and check the step was the refusal of `kind` at `address` by
/// the `len`-byte instruction at `pc`, which cost nothing and left the core
/// on it.
#[track_caller]
fn refused(h: &Harness, pc: u32, len: u8, kind: MemAccessKind, address: u32, width: u64) {
    let cycles = h.cpu.cycles();
    let (used, exit) = h.cpu.step_to_exit();
    let exit = exit.expect("refused");
    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
    assert_eq!((exit.pc, exit.len), (u64::from(pc), len));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (u64::from(address), kind.access(), width)
    );
    assert_eq!(exit.resume_pc(), u64::from(pc));
    assert_eq!(h.cpu.pc(), pc, "still on the instruction");
    assert_eq!(used, 0, "a refused instruction costs nothing");
    assert_eq!(h.cpu.cycles(), cycles);
}

/// Arm the pass and step the one instruction it lets through.
#[track_caller]
fn pass(h: &Harness) {
    assert!(h.cpu.set_access_pass(true));
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit, None);
    assert!(!h.cpu.access_pass(), "spent");
}

#[test]
fn a_core_says_what_it_can_refuse() {
    let h = Harness::m4(&[NOP]);
    assert_eq!(h.cpu.refusable_accesses(), AccessKinds::ALL);
    assert_eq!(Device::access_refuse_kinds(&*h.cpu), AccessKinds::ALL);
    assert!(!h.cpu.access_pass());
    // A watch that only offers is a watch.
    let gate = gated(&h, Gate::default(), BUF..BUF + 8, 0..0);
    let kept = h.cpu.access_watch().expect("attached");
    assert!(kept.set().is_empty() && !kept.before_set().is_empty());
    drop(gate);
}

#[test]
fn a_refused_store_is_not_made_and_the_core_stays_on_the_instruction() {
    let program = [STR, STR_4, STR_8, NOP];
    let h = Harness::m4(&program);
    let gate = gated(
        &h,
        Gate::refusing(&[(Store, BUF + 4), (Store, BUF + 8)]),
        BUF + 4..BUF + 12,
        0..0,
    );
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0xbeef);
    // What the first instruction costs a core nobody watches.
    let plain = Harness::m4(&program);
    plain.cpu.set_reg(0, BUF);
    let one = plain.cpu.step();

    let stopped = h.cpu.run_to_exit(Budget::of(100));
    let exit = stopped.exit.expect("refused");
    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
    assert_eq!((exit.pc, exit.len), (u64::from(ENTRY + 2), 2));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (u64::from(BUF + 4), ExitAccess::Write, 4),
        "the access that was refused, and its width"
    );
    assert_eq!(stopped.consumed, Consumed::new(one), "the first store only");
    assert_eq!(u64::from(h.cpu.pc()), exit.pc);
    assert_eq!(exit.resume_pc(), exit.pc);
    assert_eq!(h.word(BUF), 0xbeef);
    assert_eq!(h.word(BUF + 4), 0, "nothing was written");
    assert_eq!(gate.offered(), [store(ENTRY + 2, BUF + 4, 0xbeef)]);
    assert!(gate.seen().is_empty(), "the set is empty");

    // Asking again refuses again, at no cost, as often as it is asked.
    let cycles = h.cpu.cycles();
    for _ in 0..3 {
        let again = h.cpu.run_to_exit(Budget::of(100));
        assert_eq!(again.exit, Some(exit));
        assert_eq!(again.consumed, Consumed::new(0));
    }
    assert_eq!(h.cpu.cycles(), cycles);
    assert_eq!(h.cpu.cycle_debt(), 0);

    // The pass lets exactly one instruction through.
    assert!(h.cpu.set_access_pass(true));
    assert!(h.cpu.access_pass());
    let next = h.cpu.run_to_exit(Budget::of(100));
    assert_eq!(h.word(BUF + 4), 0xbeef);
    assert!(!h.cpu.access_pass(), "spent by the instruction");
    let exit = next.exit.expect("the next store is refused");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (
            ExitReason::WATCH_BEFORE,
            u64::from(ENTRY + 4),
            u64::from(BUF + 8)
        )
    );
    assert_eq!(next.consumed, Consumed::new(one));
    assert_eq!(h.word(BUF + 8), 0);

    // A pass taken back lets nothing through.
    assert!(h.cpu.set_access_pass(true));
    assert!(h.cpu.set_access_pass(false));
    assert_eq!(h.cpu.run_to_exit(Budget::of(100)).exit, Some(exit));
    assert_eq!(h.cpu.pc(), ENTRY + 4);
}

#[test]
fn a_refused_load_is_offered_without_bytes_and_reads_nothing() {
    let h = Harness::m4(&[LDR, LDR_4, NOP]);
    let gate = gated(
        &h,
        Gate::refusing(&[(Load, BUF + 4)]),
        BUF + 4..BUF + 8,
        0..u32::MAX,
    );
    h.set_word(BUF + 4, 0x5a5a_5a5a);
    h.cpu.set_reg(0, BUF);
    h.cpu.step();
    h.cpu.set_reg(2, 0x77);
    refused(&h, ENTRY + 2, 2, Load, BUF + 4, 4);
    assert_eq!(h.cpu.reg(2), 0x77, "the register was not written");
    let offered = gate.offered();
    assert_eq!(offered, [load(ENTRY + 2, BUF + 4, 4)]);
    assert_eq!(offered[0].bytes(), None, "a load has no bytes yet");
    assert_eq!(gate.seen(), [word(Load, ENTRY, BUF, 0)]);

    pass(&h);
    assert_eq!(h.cpu.reg(2), 0x5a5a_5a5a);
    assert!(gate.offered().is_empty(), "a pass offers nothing");
    assert_eq!(gate.seen(), [word(Load, ENTRY + 2, BUF + 4, 0x5a5a_5a5a)]);
}

#[test]
fn the_exit_names_the_refused_access_and_earlier_ones_of_the_instruction_stand() {
    // strd r1, r2, [r0, #8]!
    let h = Harness::m4(&[0xe9e0, 0x1202, NOP]);
    let gate = gated(
        &h,
        Gate {
            refuse: Mutex::new(vec![(Store, BUF + 12)]),
            stop: vec![BUF + 12],
            ..Gate::default()
        },
        BUF + 12..BUF + 16,
        0..u32::MAX,
    );
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x1111);
    h.cpu.set_reg(2, 0x2222);
    refused(&h, ENTRY, 4, Store, BUF + 12, 4);
    // The first register was stored and reported; the second was not, and
    // the base was not written back, so the instruction can be run again.
    let first = word(Store, ENTRY, BUF + 8, 0x1111);
    let second = word(Store, ENTRY, BUF + 12, 0x2222);
    assert_eq!((h.word(BUF + 8), h.word(BUF + 12)), (0x1111, 0));
    assert_eq!(h.cpu.reg(0), BUF, "no write-back");
    assert_eq!(gate.seen(), [first]);
    assert_eq!(gate.offered(), [store(ENTRY, BUF + 12, 0x2222)]);

    // The pass suspends the refusals and nothing else: the stop the observer
    // asks for after the fact is still honoured.
    assert!(h.cpu.set_access_pass(true));
    let passed = h.cpu.run_to_exit(Budget::of(100));
    let exit = passed.exit.expect("the observer asked");
    assert_eq!(
        (exit.reason, exit.pc),
        (ExitReason::WATCH, u64::from(ENTRY))
    );
    assert_eq!(
        (exit.address, exit.access),
        (u64::from(BUF + 12), ExitAccess::Write)
    );
    assert_eq!(h.cpu.pc(), ENTRY + 4, "past the instruction this time");
    assert_eq!(h.cpu.reg(0), BUF + 8);
    assert_eq!(h.word(BUF + 12), 0x2222);
    assert_eq!(gate.seen(), [first, second]);
    assert!(gate.offered().is_empty());
    assert!(!h.cpu.access_pass());
}

#[test]
fn a_multiple_transfer_refused_part_way_can_be_run_again() {
    let h = Harness::m4(&[
        0xb530, // push  {r4, r5, lr}
        0xe8f0, 0x6702, // ldrd  r6, r7, [r0], #8
        0xc807, // ldm   r0, {r0, r1, r2}
        0xc80e, // ldm   r0!, {r1, r2, r3}
        0xbd30, // pop   {r4, r5, pc}
    ]);
    let sp = STACK - 12;
    let gate = gate_all(&h, &[(Store, sp + 4)]);
    h.cpu.set_reg(4, 0x44);
    h.cpu.set_reg(5, 0x55);
    h.cpu.set_reg(14, 0x101);

    // `PUSH`: the first word is on the stack and the stack pointer is not
    // moved.
    refused(&h, ENTRY, 2, Store, sp + 4, 4);
    assert_eq!(h.word(sp), 0x44);
    assert_eq!(h.cpu.msp(), STACK);
    assert_eq!(
        gate.offered(),
        [store(ENTRY, sp, 0x44), store(ENTRY, sp + 4, 0x55)]
    );
    pass(&h);
    assert_eq!(h.cpu.msp(), sp);
    assert_eq!((h.word(sp + 4), h.word(sp + 8)), (0x55, 0x101));

    // `LDRD`: neither register is written until both words are read.
    for (k, v) in [0x10u32, 0x20, 0x30, 0x40].into_iter().enumerate() {
        h.set_word(BUF + 4 * k as u32, v);
    }
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(6, 6);
    h.cpu.set_reg(7, 7);
    gate.refuse(&[(Load, BUF + 4)]);
    refused(&h, ENTRY + 2, 4, Load, BUF + 4, 4);
    assert_eq!((h.cpu.reg(6), h.cpu.reg(7), h.cpu.reg(0)), (6, 7, BUF));
    pass(&h);
    assert_eq!(
        (h.cpu.reg(6), h.cpu.reg(7), h.cpu.reg(0)),
        (0x10, 0x20, BUF + 8)
    );

    // `LDM` with the base in the list: the base it loaded over is put back.
    h.cpu.set_reg(0, BUF);
    gate.refuse(&[(Load, BUF + 8)]);
    refused(&h, ENTRY + 6, 2, Load, BUF + 8, 4);
    assert_eq!(h.cpu.reg(0), BUF, "restored");
    assert_eq!(h.cpu.reg(1), 0x20, "what was loaded stands");
    // And with write-back: the base is where the instruction found it.
    h.cpu.set_pc(ENTRY + 8);
    gate.refuse(&[(Load, BUF + 4)]);
    refused(&h, ENTRY + 8, 2, Load, BUF + 4, 4);
    assert_eq!(h.cpu.reg(0), BUF);
    pass(&h);
    assert_eq!(h.cpu.reg(0), BUF + 12);
    assert_eq!(
        (h.cpu.reg(1), h.cpu.reg(2), h.cpu.reg(3)),
        (0x10, 0x20, 0x30)
    );

    // `POP {..., pc}`: the registers popped stand, the stack pointer and
    // the program counter do not move.
    gate.refuse(&[(Load, sp + 8)]);
    h.cpu.set_reg(4, 0);
    refused(&h, ENTRY + 10, 2, Load, sp + 8, 4);
    assert_eq!(h.cpu.msp(), sp);
    assert_eq!(h.cpu.reg(4), 0x44);
    pass(&h);
    assert_eq!((h.cpu.msp(), h.cpu.pc()), (STACK, 0x100));
}

#[test]
fn an_observer_refuses_by_the_value_a_store_is_about_to_write() {
    /// Refuses a store of nine and nothing else.
    #[derive(Debug)]
    struct NotNine;
    impl AccessObserver for NotNine {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
        fn before(&self, access: &PendingAccess) -> Verdict {
            if access.value() == Some(9) {
                Verdict::Stop
            } else {
                Verdict::Continue
            }
        }
    }
    let h = Harness::m4(&[STR, STR, NOP]);
    let watch = AccessWatch::new(WatchSet::new(), Arc::new(NotNine))
        .with_before_set(WatchSet::everything(AccessKinds::STORE));
    assert!(h.cpu.set_access_watch(Some(watch)));
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 7);
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit, None, "seven is let through");
    h.cpu.set_reg(1, 9);
    refused(&h, ENTRY + 2, 2, Store, BUF, 4);
    assert_eq!(h.word(BUF), 7, "the old value stands");
    pass(&h);
    assert_eq!(h.word(BUF), 9);
}

#[test]
fn an_access_that_faults_is_never_offered_and_the_fault_keeps_the_pass() {
    let h = Harness::m4(&[STR, 0xe9c0, 0x1200, STR, STR, NOP]); // strd r1, r2, [r0]
    let gate = gate_all(&h, &[(Store, BUF)]);
    h.cpu.with_sys(|s| {
        // Region 0: everything, read/write. Region 1: 256 bytes at 0xa00
        // with `AP` zero, which is no access to anybody.
        s.mpu_rbar[0] = 0;
        s.mpu_rasr[0] = (0b011 << 24) | (31 << 1) | 1;
        s.mpu_rbar[1] = 0xa00;
        s.mpu_rasr[1] = (7 << 1) | 1;
        s.mpu_ctrl = 0b101; // ENABLE | PRIVDEFENA
    });
    h.cpu.set_exit_mask(ExitMask::USER);
    h.cpu.set_reg(1, 5);
    h.cpu.set_reg(2, 6);

    // A MemManage fault: the access is not offered, though the before-set
    // covers it.
    h.cpu.set_reg(0, 0xa00);
    let (_, exit) = h.cpu.step_to_exit();
    let exit = exit.expect("a fault");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::FAULT, u64::from(ENTRY), 0xa00)
    );
    assert!(gate.offered().is_empty());

    // A pair whose second word faults: the first is offered and made, the
    // second faults without being offered.
    h.cpu.set_pc(ENTRY + 2);
    h.cpu.set_reg(0, 0xa00 - 4);
    let (_, exit) = h.cpu.step_to_exit();
    let exit = exit.expect("a fault");
    assert_eq!((exit.reason, exit.address), (ExitReason::FAULT, 0xa00));
    assert_eq!(gate.offered(), [store(ENTRY + 2, 0xa00 - 4, 5)]);
    assert_eq!(h.word(0xa00 - 4), 5);
    gate.seen();

    // An exit that leaves the core on the instruction keeps the pass, and
    // so does a budget that ends.
    h.cpu.set_pc(ENTRY);
    h.cpu.set_reg(0, 0xa00);
    assert!(h.cpu.set_access_pass(true));
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(h.cpu.access_pass(), "nothing retired");
    assert_eq!(h.cpu.run_to_exit(Budget::of(0)).exit, None);
    assert!(h.cpu.access_pass());

    // The instruction it was armed for then retires under it.
    h.cpu.set_pc(ENTRY + 6);
    h.cpu.set_reg(0, BUF);
    let run = h.cpu.run_to_exit(Budget::of(100));
    let exit = run.exit.expect("the next store is refused");
    assert_eq!(
        (exit.reason, exit.pc),
        (ExitReason::WATCH_BEFORE, u64::from(ENTRY + 8))
    );
    assert_eq!(h.word(BUF), 5);
    assert!(!h.cpu.access_pass());
    assert_eq!(gate.offered(), [store(ENTRY + 8, BUF, 5)]);
}

/// A bus error is the bus's answer to the access itself: nothing before the
/// access can tell it is coming, so the access is offered, and faults when
/// the observer lets it be made.
#[test]
fn an_access_the_bus_will_refuse_is_offered_first() {
    let h = Harness::m4(&[STR, NOP]);
    let gate = gate_all(&h, &[]);
    h.cpu.set_exit_mask(ExitMask::USER);
    h.cpu.set_reg(0, 0x8000);
    let faults = h.cpu.bus_faults().0;
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(gate.offered(), [store(ENTRY, 0x8000, 0)]);
    assert!(gate.seen().is_empty(), "and it was never made");
    assert_eq!(h.cpu.bus_faults(), (faults + 1, 0x8000));
}

#[test]
fn a_frame_push_cannot_be_refused_and_stops_the_core_after_the_delivery() {
    let h = Harness::m4(&[STR, NOP]);
    h.cpu.with_sys(|s| s.enable[0] |= 1 << 19);
    h.set_word(19 * 4, HANDLER | 1);
    h.set_word(HANDLER, u32::from(STR));
    let frame = STACK - 32;
    let gate = gated(
        &h,
        Gate::refusing(&[(Store, BUF), (Store, frame + 4)]),
        0..0x1_0000,
        0..0,
    );
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x11);
    refused(&h, ENTRY, 2, Store, BUF, 4);
    gate.offered();

    // The consumer passes the instruction — and an interrupt arrives first.
    assert!(h.cpu.set_access_pass(true));
    h.cpu.pend_irq(3);
    let stopped = h.cpu.run_to_exit(Budget::of(100));
    // Its frame was offered, as something that will happen regardless, and
    // names the instruction it interrupted; the stop the observer asked for
    // is taken after the fact.
    let offered = gate.offered();
    assert_eq!(offered.len(), 8, "the eight words: {offered:?}");
    assert!(offered.iter().all(|a| !a.can_refuse() && a.is_store()));
    assert_eq!(
        offered[1],
        store(ENTRY, frame + 4, 0x11).unrefusable(),
        "`r1`'s word"
    );
    let exit = stopped.exit.expect("stopped after the delivery");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::WATCH, u64::from(ENTRY), u64::from(frame + 4))
    );
    assert_eq!(h.cpu.pc(), HANDLER);
    assert_eq!(h.cpu.current_exception(), Exception(19));
    assert_eq!(h.word(frame + 4), 0x11, "pushed all the same");
    assert_eq!(h.word(frame + 24), ENTRY);
    // The delivery took the pass: it never reaches the handler's first
    // instruction, which it was not armed for...
    assert!(!h.cpu.access_pass());
    refused(&h, HANDLER, 2, Store, BUF, 4);
    // ...and the instruction it was armed for is offered again when the
    // guest comes back to it.
    assert_eq!(h.word(BUF), 0);
}

#[test]
fn an_exception_taken_by_the_instruction_spends_the_pass_and_an_exit_on_it_does_not() {
    let h = Harness::m4(&[SVC, 0xbe01, NOP]); // svc #7 ; bkpt #1
    h.set_word(11 * 4, HANDLER | 1);
    h.set_word(HANDLER, u32::from(BX_LR));
    let gate = gate_all(&h, &[]);
    assert!(h.cpu.set_access_pass(true));
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert!(!h.cpu.access_pass(), "the entry spent it");
    assert_eq!(gate.offered().len(), 8, "its frame, unrefusable");
    h.cpu.step();
    assert_eq!(h.cpu.pc(), ENTRY + 2);

    // A `BKPT` that leaves the core is still standing on it.
    h.cpu
        .set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
    assert!(h.cpu.set_access_pass(true));
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit.expect("a breakpoint").reason, ExitReason::BREAKPOINT);
    assert!(h.cpu.access_pass());
    // An `SVC` that leaves it has retired.
    h.cpu.set_pc(ENTRY);
    let (_, exit) = h.cpu.step_to_exit();
    assert_eq!(exit.expect("a system call").reason, ExitReason::SYSCALL);
    assert!(!h.cpu.access_pass());
}

/// The frame an exception return pops belongs to the instruction that
/// returns, so it can be refused — and the return, which has by then
/// deactivated the exception and changed stacks, is undone whole.
fn a_refused_return_leaves_the_handler_about_to_return(cfg: Config, handler: &[u16], steps: u32) {
    let program = [SVC, NOP, PARK];
    let setup = |h: &Harness| {
        h.set_word(11 * 4, HANDLER | 1);
        for (k, half) in handler.iter().enumerate() {
            let at = HANDLER + 2 * k as u32;
            let old = h.word(at & !3);
            let shift = 8 * (at & 2);
            h.set_word(
                at & !3,
                (old & !(0xffff << shift)) | (u32::from(*half) << shift),
            );
        }
        for r in 0..8 {
            h.cpu.set_reg(r, 0x100 + u32::from(r));
        }
    };
    let plain = Harness::new(cfg, &program);
    setup(&plain);
    let h = Harness::new(cfg, &program);
    setup(&h);
    let gate = gate_all(&h, &[]);
    let frame = STACK - 32;

    // Into the handler, and up to the instruction that returns.
    for _ in 0..steps {
        plain.cpu.step();
        h.cpu.step();
    }
    let returning = h.cpu.pc();
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL, "{cfg:?}");
    let before = (h.cpu.regs(), h.cpu.cycles());
    gate.offered();
    gate.seen();

    // Refused on the third word of the frame: nothing of the return stands.
    gate.refuse(&[(Load, frame + 8)]);
    let (used, exit) = h.cpu.step_to_exit();
    let exit = exit.expect("refused");
    assert_eq!(
        (exit.reason, exit.pc, exit.address, exit.access),
        (
            ExitReason::WATCH_BEFORE,
            u64::from(returning),
            u64::from(frame + 8),
            ExitAccess::Read
        ),
        "{cfg:?}"
    );
    assert_eq!(used, 0);
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert_eq!((h.cpu.regs(), h.cpu.cycles()), before, "{cfg:?}");
    assert!(
        gate.offered().contains(&load(returning, frame + 8, 4)),
        "{cfg:?}"
    );
    // Again, and again nothing.
    let (used, exit) = h.cpu.step_to_exit();
    assert_eq!(
        (used, exit.map(|e| e.reason)),
        (0, Some(ExitReason::WATCH_BEFORE))
    );
    assert_eq!((h.cpu.regs(), h.cpu.cycles()), before, "{cfg:?}");

    // Let through, it returns as it does on a core nobody watches.
    pass(&h);
    plain.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.pc(), ENTRY + 2);
    assert_eq!(h.cpu.msp(), STACK);
    assert_eq!(
        (h.cpu.regs(), h.cpu.cycles()),
        (plain.cpu.regs(), plain.cpu.cycles()),
        "{cfg:?}"
    );
}

#[test]
fn a_refused_exception_return_is_undone_whole() {
    // Each with how many steps bring the core to the instruction that
    // returns: the `SVC`, and what the handler does first.
    let forms: [(&[u16], u32); 3] = [
        (&[BX_LR], 1),
        (&[0xb510, 0xbd10], 2),         // push {r4, lr} ; pop {r4, pc}
        (&[0xb500, 0xf85d, 0xfb04], 2), // push {lr} ; ldr pc, [sp], #4
    ];
    for (handler, steps) in forms {
        a_refused_return_leaves_the_handler_about_to_return(Config::CORTEX_M4, handler, steps);
    }
    #[cfg(feature = "cpu-arm-v6m")]
    for (handler, steps) in &forms[..2] {
        a_refused_return_leaves_the_handler_about_to_return(Config::CORTEX_M0, handler, *steps);
    }
    #[cfg(feature = "cpu-arm-v8m")]
    for (handler, steps) in forms {
        a_refused_return_leaves_the_handler_about_to_return(Config::CORTEX_M33, handler, steps);
    }
}

#[test]
fn a_refused_store_exclusive_leaves_the_monitor_and_the_status_alone() {
    let h = Harness::m4(&[
        0xe850, 0x2f00, // ldrex r2, [r0]
        0xe840, 0x1300, // strex r3, r1, [r0]
        0xe840, 0x1300, // strex r3, r1, [r0]   ; no reservation
    ]);
    let gate = gate_all(&h, &[(Store, BUF)]);
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x77);
    h.cpu.set_reg(3, 0xff);
    h.cpu.step();
    gate.offered();
    refused(&h, ENTRY + 4, 4, Store, BUF, 4);
    assert_eq!((h.cpu.reg(3), h.word(BUF)), (0xff, 0));
    assert_eq!(gate.offered(), [store(ENTRY + 4, BUF, 0x77)]);
    pass(&h);
    assert_eq!((h.cpu.reg(3), h.word(BUF)), (0, 0x77), "it still held");
    // One that fails is not a store, and is not offered.
    h.cpu.step();
    assert_eq!(h.cpu.reg(3), 1);
    assert!(gate.offered().is_empty());
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn a_double_is_offered_whole_and_a_list_a_register_at_a_time() {
    let h = Harness::new(
        Config::CORTEX_M7FD,
        &[
            0xed80, 0x0b00, // vstr   d0, [r0]
            0xed90, 0x1b00, // vldr   d1, [r0]
            0xed2d, 0x0b04, // vpush  {d0, d1}
            0xecb0, 0x2b04, // vldmia r0!, {d2, d3}
        ],
    );
    h.cpu.with_sys(|s| s.cpacr = 0xf << 20);
    for (s, v) in [(0u8, 0x11u32), (1, 0x22), (2, 0x33), (3, 0x44)] {
        h.cpu.set_s(s, v);
    }
    let gate = gate_all(&h, &[(Store, BUF)]);
    h.cpu.set_reg(0, BUF);
    let double = |pc: u32, at: u32, lo: u32, hi: u32| {
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&lo.to_le_bytes());
        bytes[4..].copy_from_slice(&hi.to_le_bytes());
        PendingAccess::store(u64::from(pc), u64::from(at), &bytes).with_physical(u64::from(at))
    };

    refused(&h, ENTRY, 4, Store, BUF, 8);
    assert_eq!((h.word(BUF), h.word(BUF + 4)), (0, 0), "neither word");
    assert_eq!(gate.offered(), [double(ENTRY, BUF, 0x11, 0x22)]);
    pass(&h);
    assert_eq!((h.word(BUF), h.word(BUF + 4)), (0x11, 0x22));

    gate.refuse(&[(Load, BUF)]);
    refused(&h, ENTRY + 4, 4, Load, BUF, 8);
    assert_eq!(h.cpu.s(2), 0x33, "`d1` was not loaded");
    assert_eq!(gate.offered(), [load(ENTRY + 4, BUF, 8)]);
    pass(&h);

    // `VPUSH`: the first double is on the stack, the stack pointer is not
    // moved.
    let sp = STACK - 16;
    gate.refuse(&[(Store, sp + 8)]);
    gate.offered();
    gate.seen();
    refused(&h, ENTRY + 8, 4, Store, sp + 8, 8);
    assert_eq!(
        (h.word(sp), h.word(sp + 4), h.word(sp + 8)),
        (0x11, 0x22, 0)
    );
    assert_eq!(h.cpu.msp(), STACK);
    assert_eq!(
        gate.offered(),
        [
            double(ENTRY + 8, sp, 0x11, 0x22),
            double(ENTRY + 8, sp + 8, 0x11, 0x22)
        ]
    );
    assert_eq!(gate.seen().len(), 1, "the first double, one record");
    pass(&h);
    assert_eq!(h.cpu.msp(), sp);

    // `VLDM` with write-back, refused on its second register.
    gate.refuse(&[(Load, BUF + 8)]);
    refused(&h, ENTRY + 12, 4, Load, BUF + 8, 8);
    assert_eq!(h.cpu.reg(0), BUF);
    pass(&h);
    assert_eq!(h.cpu.reg(0), BUF + 16);
}

/// The floating-point context a handler's first floating-point instruction
/// pushes for the frame it interrupted: `LSPACT` is cleared before the
/// first word, so it cannot be run again, and is offered as unrefusable.
#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn a_lazily_pushed_context_cannot_be_refused() {
    // vmov.f32 s0, s1 ; svc #7
    let h = Harness::new(Config::CORTEX_M4F, &[0xeeb0, 0x0a60, SVC, NOP]);
    h.cpu.with_sys(|s| s.cpacr = 0xf << 20);
    h.set_word(11 * 4, HANDLER | 1);
    h.set_word(HANDLER, 0x0a60_eeb0); // vmov.f32 s0, s1
    h.set_word(HANDLER + 4, u32::from(PARK));
    h.cpu.set_s(1, 0x3f80_0000);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert_ne!(
        h.cpu.with_sys(|s| s.fpccr) & fpccr::LSPACT,
        0,
        "the push was deferred"
    );
    let reserved = h.cpu.with_sys(|s| s.fpcar);
    let gate = gate_all(&h, &[(Store, reserved + 4)]);
    let stopped = h.cpu.run_to_exit(Budget::of(100));
    let offered = gate.offered();
    assert_eq!(offered.len(), 17, "`s0`-`s15` and `FPSCR`");
    assert!(offered.iter().all(|a| !a.can_refuse()));
    let exit = stopped.exit.expect("stopped after the instruction");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (
            ExitReason::WATCH,
            u64::from(HANDLER),
            u64::from(reserved + 4)
        )
    );
    assert_eq!(h.cpu.pc(), HANDLER + 4, "the instruction completed");
    assert_eq!(h.word(reserved + 4), 0x3f80_0000, "`s1`, pushed");
    assert_eq!(h.cpu.with_sys(|s| s.fpccr) & fpccr::LSPACT, 0);
}

#[test]
fn a_pass_needs_no_watch_and_a_reset_or_a_restore_disarms_it() {
    let program = [NOP, NOP, STR, NOP];
    let h = Harness::m4(&program);
    let save = |h: &Harness| {
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name).unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
            Device::save(h.cpu.as_ref(), &mut chunk).unwrap();
        }
        writer.to_vec().unwrap()
    };
    let plain = save(&h);

    // Armed with nothing attached: no watch appears, and it is not state.
    assert!(Device::arm_access_pass(&*h.cpu, true));
    assert!(h.cpu.access_pass());
    assert!(h.cpu.access_watch().is_none());
    assert_eq!(save(&h), plain, "never saved");

    // Attaching and detaching a watch leaves it alone.
    let _gate = gate_all(&h, &[(Store, BUF)]);
    assert!(h.cpu.access_pass());
    assert!(h.cpu.set_access_watch(None));
    assert!(h.cpu.access_pass());
    assert!(h.cpu.access_watch().is_none());

    // One instruction spends it.
    h.cpu.step();
    assert!(!h.cpu.access_pass());
    assert_eq!(h.cpu.pc(), ENTRY + 2);

    // A reset disarms it, cold or warm, and leaves the watch.
    let _gate = gate_all(&h, &[(Store, BUF)]);
    for kind in [ResetKind::Cold, ResetKind::Warm] {
        assert!(h.cpu.set_access_pass(true));
        Device::reset(&*h.cpu, kind);
        assert!(!h.cpu.access_pass(), "{kind:?}");
        assert!(h.cpu.access_watch().is_some());
        h.cpu.step();
    }

    // So does a restore.
    assert!(h.cpu.set_access_pass(true));
    let reader = StateReader::new(&plain).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    Device::load(h.cpu.as_ref(), &mut chunk.reader()).unwrap();
    assert!(!h.cpu.access_pass());
    h.cpu.set_reg(0, BUF);
    h.cpu.set_pc(ENTRY + 4);
    refused(&h, ENTRY + 4, 2, Store, BUF, 4);
}

/// The route a machine-level host takes (`core::exec::observe`, "Stopping
/// before, inside `Device::run`"): the stops, the ticks to each and the
/// guest at the end are the same however the budgets fall, and a pass with
/// one tick is one instruction.
#[test]
fn the_stops_are_the_same_whole_or_a_tick_at_a_time() {
    let program = [
        NOP, STR,   // refused
        LDR_4, // refused
        0xe9e0, 0x1202, // strd r1, r2, [r0, #8]! ; refused on its second word
        0x3101, // adds r1, #1
        STR,    // made, and stopped on after the fact
        NOP, PARK,
    ];
    let end = ENTRY + 16;
    let drive = |budget: u64| {
        let h = Harness::m4(&program);
        let gate = Arc::new(Gate {
            refuse: Mutex::new(vec![(Store, BUF), (Load, BUF + 4), (Store, BUF + 12)]),
            stop: vec![BUF + 8],
            ..Gate::default()
        });
        let mut first = WatchSet::new();
        first.watch(AccessKinds::ALL, u64::from(BUF)..u64::from(BUF + 8));
        first.watch(AccessKinds::STORE, u64::from(BUF + 12)..u64::from(BUF + 16));
        let mut set = WatchSet::new();
        set.watch(AccessKinds::ALL, u64::from(BUF + 8)..u64::from(BUF + 16));
        assert!(Device::attach_access_watch(
            &*h.cpu,
            Some(AccessWatch::new(set, gate.clone()).with_before_set(first))
        ));
        h.cpu.set_reg(0, BUF);
        h.cpu.set_reg(1, 0x11);
        h.cpu.set_reg(2, 0x22);
        let (mut total, mut rounds) = (0u64, 0u32);
        let mut stops = Vec::new();
        while h.cpu.pc() != end {
            let used = Device::run(&*h.cpu, Budget::of(budget)).ticks;
            assert!(used <= budget, "never over the budget");
            total += used;
            rounds += 1;
            assert!(rounds < 1000, "the core never reached the end");
            let Some(exit) = h.cpu.take_access_stop() else {
                continue;
            };
            assert_eq!(h.cpu.take_access_stop(), None, "handed out once");
            let at = total + h.cpu.cycle_debt();
            stops.push((exit.reason, exit.pc, exit.address, exit.access, at));
            if exit.reason == ExitReason::WATCH_BEFORE {
                assert_eq!(u64::from(h.cpu.pc()), exit.pc);
                // Refused again for as long as nothing is armed, at no cost.
                let debt = h.cpu.cycle_debt();
                let again = Device::run(&*h.cpu, Budget::of(budget)).ticks;
                total += again;
                assert_eq!(h.cpu.take_access_stop(), Some(exit));
                assert_eq!(again + h.cpu.cycle_debt(), debt, "only what was owed");
                assert!(Device::arm_access_pass(&*h.cpu, true));
                // A pass and one tick is one instruction.
                loop {
                    let debt = h.cpu.cycle_debt();
                    let used = Device::run(&*h.cpu, Budget::of(1)).ticks;
                    total += used;
                    if !h.cpu.access_pass() {
                        break;
                    }
                    assert!(used == 1 && debt > 0, "only a debt delays it");
                }
                assert_eq!(
                    u64::from(h.cpu.pc()),
                    exit.pc + u64::from(exit.len),
                    "exactly the one"
                );
                if let Some(exit) = h.cpu.take_access_stop() {
                    let at = total + h.cpu.cycle_debt();
                    stops.push((exit.reason, exit.pc, exit.address, exit.access, at));
                }
            }
        }
        let words: Vec<u32> = (0..8).map(|k| h.word(BUF + 4 * k)).collect();
        (stops, h.cpu.regs().r[..13].to_vec(), words)
    };
    let whole = drive(10_000);
    let reasons: Vec<_> = whole.0.iter().map(|s| (s.0, s.1, s.2, s.3)).collect();
    let at = |pc: u32, address: u32| (u64::from(pc), u64::from(address));
    assert_eq!(
        reasons,
        [
            (
                ExitReason::WATCH_BEFORE,
                at(ENTRY + 2, BUF).0,
                at(0, BUF).1,
                ExitAccess::Write
            ),
            (
                ExitReason::WATCH_BEFORE,
                at(ENTRY + 4, 0).0,
                at(0, BUF + 4).1,
                ExitAccess::Read
            ),
            (
                ExitReason::WATCH_BEFORE,
                at(ENTRY + 6, 0).0,
                at(0, BUF + 12).1,
                ExitAccess::Write
            ),
            // Let through, its first store is one the observer stops on.
            (
                ExitReason::WATCH,
                at(ENTRY + 6, 0).0,
                at(0, BUF + 8).1,
                ExitAccess::Write
            ),
            (
                ExitReason::WATCH,
                at(ENTRY + 12, 0).0,
                at(0, BUF + 8).1,
                ExitAccess::Write
            ),
        ]
    );
    for budget in [1, 2, 3, 5, 7] {
        assert_eq!(drive(budget), whole, "a budget of {budget}");
    }
}

/// A guest that loads, stores, pushes, pops and takes an `SVC`.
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

fn busy(cfg: Config) -> Harness {
    let h = Harness::new(cfg, &BUSY);
    h.set_word(11 * 4, HANDLER | 1);
    h.set_word(HANDLER, u32::from(BX_LR));
    h.cpu.set_reg(0, BUF);
    h.cpu.set_reg(1, 0x1234_5678);
    h
}

/// Refusing every access once and letting it through changes nothing the
/// guest can see: the same registers, memory and cycles as a core nobody
/// watches — the exception frames and the return included.
#[test]
fn refusing_and_passing_changes_nothing_the_guest_can_see() {
    /// Refuses everything it is offered that can be refused.
    #[derive(Debug)]
    struct Never;
    impl AccessObserver for Never {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
        fn before(&self, access: &PendingAccess) -> Verdict {
            if access.can_refuse() {
                Verdict::Stop
            } else {
                Verdict::Continue
            }
        }
    }
    #[allow(unused_mut)]
    let mut parts = vec![Config::CORTEX_M4];
    #[cfg(feature = "cpu-arm-v8m")]
    parts.push(Config::CORTEX_M33);
    for cfg in parts {
        let plain = busy(cfg);
        let gated = busy(cfg);
        let watch = AccessWatch::new(WatchSet::new(), Arc::new(Never))
            .with_before_set(WatchSet::everything(AccessKinds::ALL));
        assert!(gated.cpu.set_access_watch(Some(watch)));
        let mut refusals = 0;
        for _ in 0..8 {
            let want = plain.cpu.run_budget(333);
            let mut got = 0;
            while got < want {
                let run = gated.cpu.run_to_exit(Budget::of(want - got));
                got += run.consumed.ticks;
                if let Some(exit) = run.exit {
                    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE, "{cfg:?}");
                    refusals += 1;
                    assert!(gated.cpu.set_access_pass(true));
                }
            }
            assert_eq!(got, want);
        }
        assert!(refusals > 100, "the loop was refused: {refusals}");
        let outcome = |h: &Harness| {
            let words: Vec<u32> = (0..0x40).map(|k| h.word(BUF + k * 4)).collect();
            (h.cpu.regs(), h.cpu.cycles(), h.cpu.cycle_debt(), words)
        };
        assert_eq!(outcome(&plain), outcome(&gated), "{cfg:?}");
    }
}

/// The same guest with each access of each instruction refused in turn —
/// the first, then with that one let through the second, and so on until
/// the instruction completes: every access is a place an instruction can be
/// abandoned and run again from, the frames an `SVC` pushes and its return
/// pops included.
#[test]
fn every_access_refused_in_turn_changes_nothing_the_guest_can_see() {
    use ::core::sync::atomic::Ordering::Relaxed;
    /// Lets the first `allow` refusable accesses through and refuses the
    /// next.
    #[derive(Debug, Default)]
    struct Nth {
        allow: AtomicU32,
        offered: AtomicU32,
        refused: AtomicU32,
    }
    impl AccessObserver for Nth {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
        fn before(&self, access: &PendingAccess) -> Verdict {
            if !access.can_refuse() || self.offered.fetch_add(1, Relaxed) < self.allow.load(Relaxed)
            {
                return Verdict::Continue;
            }
            self.refused.fetch_add(1, Relaxed);
            Verdict::Stop
        }
    }
    #[allow(unused_mut)]
    let mut parts = vec![Config::CORTEX_M4, Config::CORTEX_M7];
    #[cfg(feature = "cpu-arm-v8m")]
    parts.push(Config::CORTEX_M33);
    for cfg in parts {
        let plain = busy(cfg);
        let gated = busy(cfg);
        let nth = Arc::new(Nth::default());
        let watch = AccessWatch::new(WatchSet::new(), nth.clone())
            .with_before_set(WatchSet::everything(AccessKinds::ALL));
        assert!(gated.cpu.set_access_watch(Some(watch)));
        for step in 0..60 {
            let used = plain.cpu.step();
            let before = (gated.cpu.pc(), gated.cpu.cycles());
            let mut allow = 0;
            let got = loop {
                nth.allow.store(allow, Relaxed);
                nth.offered.store(0, Relaxed);
                let (got, exit) = gated.cpu.step_to_exit();
                let Some(refusal) = exit else {
                    break got;
                };
                assert_eq!(refusal.reason, ExitReason::WATCH_BEFORE);
                assert_eq!(got, 0);
                assert_eq!((gated.cpu.pc(), gated.cpu.cycles()), before, "{cfg:?}");
                allow += 1;
                assert!(allow < 32, "step {step} never completes");
            };
            assert_eq!(got, used, "{cfg:?}: step {step}");
            let outcome = |h: &Harness| {
                let words: Vec<u32> = (0..0x400).map(|k| h.word(k * 4)).collect();
                (h.cpu.regs(), h.cpu.cycles(), words)
            };
            assert_eq!(outcome(&plain), outcome(&gated), "{cfg:?}: step {step}");
        }
        assert!(nth.refused.load(Relaxed) > 80, "{cfg:?}");
    }
}

/// A translating engine interprets while a watch is attached, so it refuses
/// what the interpreter refuses; and a pass armed on a core nobody watches
/// costs it a stretch of interpreting, not its blocks.
#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[test]
fn every_engine_refuses_what_the_interpreter_does() {
    for engine in [Engine::Interp, Engine::Jit, Engine::JitHost] {
        let mut h = busy(Config::CORTEX_M4);
        let space = h.cpu.space().expect("attached");
        let cpu = Arc::new(ArmV7m::new(Config::CORTEX_M4).with_engine(engine));
        cpu.attach_space(space);
        cpu.step();
        cpu.set_reg(0, BUF);
        cpu.set_reg(1, 0x1234_5678);
        h.cpu = cpu;
        assert_eq!(h.cpu.refusable_accesses(), AccessKinds::ALL, "{engine:?}");
        for _ in 0..4 {
            h.cpu.run_budget(4096);
        }
        let _gate = gated(
            &h,
            Gate::refusing(&[(Load, STACK - 12)]),
            STACK - 12..STACK - 8,
            0..0,
        );
        let run = h.cpu.run_to_exit(Budget::of(4096));
        let exit = run.exit.expect("refused");
        // `pop {r1, r2}` with the stack where `push {r1, r2, lr}` left it.
        assert_eq!(
            (exit.reason, exit.pc, exit.address, exit.detail),
            (
                ExitReason::WATCH_BEFORE,
                u64::from(ENTRY + 0x12),
                u64::from(STACK - 12),
                4
            ),
            "{engine:?}"
        );
        assert_eq!(h.cpu.pc(), ENTRY + 0x12);

        // Detached, with the pass armed: one instruction, and then the
        // engine is back on its blocks.
        assert!(h.cpu.set_access_watch(None));
        assert!(h.cpu.set_access_pass(true));
        let before = h.cpu.jit_stats();
        for _ in 0..4 {
            h.cpu.run_budget(4096);
        }
        assert!(!h.cpu.access_pass());
        if let (Some(before), Some(now)) = (before, h.cpu.jit_stats()) {
            assert!(now.retired > before.retired, "{engine:?} left its blocks");
        }
    }
}
