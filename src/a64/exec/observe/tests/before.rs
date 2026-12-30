//! Stopping before an access on A64 (`core::exec::observe`, "Stopping
//! before an access"): the contract's `Reference` tests on this core, and
//! what each multi-access form leaves behind when one of its accesses is
//! refused.
//!
//! Every encoding below was assembled with `llvm-mc -triple=aarch64
//! -mattr=+lse` and is named in the comment beside it.

use alloc::vec;
use std::sync::Mutex;

use rsemu_core::exec::observe::PendingAccess;
use rsemu_core::sched::Consumed;
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::*;
use crate::a64::CLASS;

/// `str x1, [x0, #8]`
const STR_X1_8: u32 = 0xf900_0401;
/// `str x1, [x0, #16]`
const STR_X1_16: u32 = 0xf900_0801;
/// `ldr x2, [x0, #8]`
const LDR_X2_8: u32 = 0xf940_0402;
/// `stp x1, x3, [x0, #16]!`
const STP_PRE: u32 = 0xa981_0c01;
/// `ldp x4, x5, [x0], #16`
const LDP_POST: u32 = 0xa8c1_1404;
/// `b .`
const B_SELF: u32 = 0x1400_0000;

/// Keeps what it is offered and what it is shown; refuses the accesses in
/// `refuse`, and stops after the fact on the addresses in `stop`.
#[derive(Debug, Default)]
struct Gate {
    refuse: Mutex<Vec<(MemAccessKind, u64)>>,
    stop: Vec<u64>,
    offered: Mutex<Vec<PendingAccess>>,
    seen: Mutex<Vec<MemAccess>>,
}

impl Gate {
    fn refusing(refuse: &[(MemAccessKind, u64)]) -> Gate {
        Gate {
            refuse: Mutex::new(refuse.to_vec()),
            ..Gate::default()
        }
    }

    fn refuse(&self, refuse: &[(MemAccessKind, u64)]) {
        *self.refuse.lock().expect("not poisoned") = refuse.to_vec();
    }

    fn offered(&self) -> Vec<PendingAccess> {
        core::mem::take(&mut *self.offered.lock().expect("not poisoned"))
    }

    fn seen(&self) -> Vec<MemAccess> {
        core::mem::take(&mut *self.seen.lock().expect("not poisoned"))
    }
}

impl AccessObserver for Gate {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().expect("not poisoned").push(*access);
        if self.stop.contains(&access.address()) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }

    fn before(&self, access: &PendingAccess) -> Verdict {
        self.offered.lock().expect("not poisoned").push(*access);
        let refused = self
            .refuse
            .lock()
            .expect("not poisoned")
            .contains(&(access.kind(), access.address()));
        if refused {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// Attach `gate` to `rig` with the before-set over `before` and the set
/// over `after`, both for loads and stores.
fn gated(
    rig: &Rig,
    gate: Gate,
    before: core::ops::Range<u64>,
    after: core::ops::Range<u64>,
) -> Arc<Gate> {
    let gate = Arc::new(gate);
    let (mut set, mut first) = (WatchSet::new(), WatchSet::new());
    set.watch(AccessKinds::ALL, after);
    first.watch(AccessKinds::ALL, before);
    let watch = AccessWatch::new(set, gate.clone()).with_before_set(first);
    assert!(rig.cpu.set_access_watch(Some(watch)));
    gate
}

/// A rig with nothing attached and a gate over everything, before and
/// after.
fn gate_all(cfg: Config, program: &[u32], refuse: &[(MemAccessKind, u64)]) -> (Rig, Arc<Gate>) {
    let rig = Rig::unwatched(cfg, program);
    let gate = gated(&rig, Gate::refusing(refuse), 0..u64::MAX, 0..u64::MAX);
    (rig, gate)
}

/// What a store of `value` the instruction at `pc` is about to make is
/// offered as, on a core with the MMU off.
fn store(pc: u64, address: u64, value: u64) -> PendingAccess {
    PendingAccess::store_scalar(pc, address, 8, value).with_physical(address)
}

/// The same for a load of `width` bytes.
fn load(pc: u64, address: u64, width: u8) -> PendingAccess {
    PendingAccess::load(pc, address, width).with_physical(address)
}

/// Run until an exit and check it is the refusal of `kind` at `address` by
/// the instruction at `pc`, which cost nothing and left the core on it.
#[track_caller]
fn refused(rig: &Rig, pc: u64, kind: MemAccessKind, address: u64, width: u64) {
    let cycles = rig.cpu.cycles();
    let (used, exit) = rig.cpu.step_to_exit();
    let exit = exit.expect("refused");
    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
    assert_eq!((exit.pc, exit.len), (pc, 4));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (address, kind.access(), width)
    );
    assert_eq!(exit.resume_pc(), pc);
    assert_eq!(rig.cpu.pc(), pc, "still on the instruction");
    assert_eq!(used, 0, "a refused instruction costs nothing");
    assert_eq!(rig.cpu.cycles(), cycles);
}

/// Arm the pass and step the one instruction it lets through.
#[track_caller]
fn pass(rig: &Rig) {
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit, None);
    assert!(!rig.cpu.access_pass(), "spent");
}

#[test]
fn a_core_says_what_it_can_refuse() {
    let rig = Rig::unwatched(Config::cortex_a53(), &[NOP]);
    assert_eq!(rig.cpu.refusable_accesses(), AccessKinds::ALL);
    assert_eq!(Device::access_refuse_kinds(&rig.cpu), AccessKinds::ALL);
    assert!(!rig.cpu.access_pass());

    // A watch that only offers is a watch.
    let mut first = WatchSet::new();
    first.watch(AccessKinds::STORE, BUF..BUF + 8);
    let watch = AccessWatch::new(WatchSet::new(), rig.log.clone()).with_before_set(first.clone());
    assert!(rig.cpu.set_access_watch(Some(watch)));
    let kept = rig.cpu.access_watch().expect("attached");
    assert_eq!(kept.before_set(), &first);
    assert!(kept.set().is_empty());
}

#[test]
fn a_refused_store_is_not_made_and_the_core_stays_on_the_instruction() {
    let program = [STR_X1, STR_X1_8, STR_X1_16, NOP];
    let rig = Rig::unwatched(Config::cortex_a53(), &program);
    let gate = gated(
        &rig,
        Gate::refusing(&[(Store, BUF + 8), (Store, BUF + 16)]),
        BUF + 8..BUF + 24,
        0..0,
    );
    rig.cpu.set_x(1, 0xbeef);
    // What the first instruction costs a core nobody watches.
    let plain = Rig::unwatched(Config::cortex_a53(), &program);
    let one = plain.cpu.step();

    let stopped = rig.cpu.run_to_exit(Budget::of(100));
    let exit = stopped.exit.expect("refused");
    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
    assert_eq!((exit.pc, exit.len), (4, 4));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (BUF + 8, Access::Write, 8),
        "the access that was refused, and its width"
    );
    assert_eq!(stopped.consumed, Consumed::new(one), "the first store only");
    assert_eq!(rig.cpu.pc(), exit.pc);
    assert_eq!(rig.cpu.pc(), exit.resume_pc());
    assert_eq!(rig.read(BUF, 8), 0xbeefu64.to_le_bytes());
    assert_eq!(rig.read(BUF + 8, 8), [0; 8], "nothing was written");
    assert_eq!(gate.offered(), [store(4, BUF + 8, 0xbeef)]);
    assert!(gate.seen().is_empty(), "the set is empty");

    // Asking again refuses again, at no cost, as often as it is asked.
    let cycles = rig.cpu.cycles();
    for _ in 0..3 {
        let again = rig.cpu.run_to_exit(Budget::of(100));
        assert_eq!(again.exit, Some(exit));
        assert_eq!(again.consumed, Consumed::new(0));
    }
    assert_eq!(rig.cpu.cycles(), cycles);
    assert_eq!(rig.cpu.cycle_debt(), 0);

    // The pass lets exactly one instruction through.
    assert!(rig.cpu.set_access_pass(true));
    assert!(rig.cpu.access_pass());
    let next = rig.cpu.run_to_exit(Budget::of(100));
    assert_eq!(rig.read(BUF + 8, 8), 0xbeefu64.to_le_bytes());
    assert!(!rig.cpu.access_pass(), "spent by the instruction");
    let exit = next.exit.expect("the next store is refused");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::WATCH_BEFORE, 8, BUF + 16)
    );
    assert_eq!(next.consumed, Consumed::new(one));
    assert_eq!(rig.read(BUF + 16, 8), [0; 8]);

    // A pass taken back lets nothing through.
    assert!(rig.cpu.set_access_pass(true));
    assert!(rig.cpu.set_access_pass(false));
    assert_eq!(rig.cpu.run_to_exit(Budget::of(100)).exit, Some(exit));
    assert_eq!(rig.cpu.pc(), 8);
}

#[test]
fn a_refused_load_is_offered_without_bytes_and_reads_nothing() {
    let rig = Rig::unwatched(Config::cortex_a53(), &[LDR_X2, LDR_X2_8, NOP]);
    let gate = gated(
        &rig,
        Gate::refusing(&[(Load, BUF + 8)]),
        BUF + 8..BUF + 16,
        0..u64::MAX,
    );
    rig.write(BUF + 8, &[0x5a; 8]);
    rig.cpu.set_x(2, 0x77);
    rig.steps(1);
    rig.cpu.set_x(2, 0x77);
    refused(&rig, 4, Load, BUF + 8, 8);
    assert_eq!(rig.cpu.x(2), 0x77, "the register was not written");
    let offered = gate.offered();
    assert_eq!(offered, [load(4, BUF + 8, 8)]);
    assert_eq!(offered[0].bytes(), None, "a load has no bytes yet");
    assert_eq!(gate.seen(), [rec(Load, 0, BUF, &[0; 8])]);

    pass(&rig);
    assert_eq!(rig.cpu.x(2), 0x5a5a_5a5a_5a5a_5a5a);
    assert!(gate.offered().is_empty(), "a pass offers nothing");
    assert_eq!(gate.seen(), [rec(Load, 4, BUF + 8, &[0x5a; 8])]);
}

#[test]
fn the_exit_names_the_refused_access_and_earlier_ones_of_the_instruction_stand() {
    let rig = Rig::unwatched(Config::cortex_a53(), &[STP_PRE, NOP]);
    let gate = gated(
        &rig,
        Gate {
            refuse: Mutex::new(vec![(Store, BUF + 24)]),
            stop: vec![BUF + 24],
            ..Gate::default()
        },
        BUF + 24..BUF + 32,
        0..u64::MAX,
    );
    rig.cpu.set_x(1, 0x1111);
    rig.cpu.set_x(3, 0x2222);
    refused(&rig, 0, Store, BUF + 24, 8);
    // The first register was stored and reported; the second was not, and
    // the base was not written back, so the instruction can be run again.
    let first = rec(Store, 0, BUF + 16, &0x1111u64.to_le_bytes());
    let second = rec(Store, 0, BUF + 24, &0x2222u64.to_le_bytes());
    assert_eq!(rig.read(BUF + 16, 8), 0x1111u64.to_le_bytes());
    assert_eq!(rig.read(BUF + 24, 8), [0; 8]);
    assert_eq!(rig.cpu.x(0), BUF, "no write-back");
    assert_eq!(gate.seen(), [first]);
    assert_eq!(gate.offered(), [store(0, BUF + 24, 0x2222)]);

    // The pass suspends the refusals and nothing else: the stop the observer
    // asks for after the fact is still honoured.
    assert!(rig.cpu.set_access_pass(true));
    let passed = rig.cpu.run_to_exit(Budget::of(100));
    let exit = passed.exit.expect("the observer asked");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH, 0));
    assert_eq!((exit.address, exit.access), (BUF + 24, Access::Write));
    assert_eq!(rig.cpu.pc(), 4, "past the instruction this time");
    assert_eq!(rig.cpu.x(0), BUF + 16);
    assert_eq!(rig.read(BUF + 24, 8), 0x2222u64.to_le_bytes());
    assert_eq!(gate.seen(), [first, second]);
    assert!(gate.offered().is_empty());
    assert!(!rig.cpu.access_pass());
}

#[test]
fn a_load_pair_refused_on_its_second_register_writes_no_register() {
    let (rig, gate) = gate_all(Config::cortex_a53(), &[LDP_POST, NOP], &[(Load, BUF + 8)]);
    rig.write(BUF, &[0x11; 8]);
    rig.write(BUF + 8, &[0x22; 8]);
    rig.cpu.set_x(4, 4);
    rig.cpu.set_x(5, 5);
    refused(&rig, 0, Load, BUF + 8, 8);
    assert_eq!((rig.cpu.x(4), rig.cpu.x(5), rig.cpu.x(0)), (4, 5, BUF));
    assert_eq!(gate.offered(), [load(0, BUF, 8), load(0, BUF + 8, 8)]);
    assert_eq!(gate.seen(), [rec(Load, 0, BUF, &[0x11; 8])]);
    pass(&rig);
    assert_eq!(rig.cpu.x(4), 0x1111_1111_1111_1111);
    assert_eq!(rig.cpu.x(5), 0x2222_2222_2222_2222);
    assert_eq!(rig.cpu.x(0), BUF + 16);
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
    let rig = Rig::unwatched(Config::cortex_a53(), &[STR_X1, STR_X1, NOP]);
    let mut first = WatchSet::new();
    first.watch(AccessKinds::STORE, BUF..BUF + 8);
    let watch = AccessWatch::new(WatchSet::new(), Arc::new(NotNine)).with_before_set(first);
    assert!(rig.cpu.set_access_watch(Some(watch)));
    rig.cpu.set_x(1, 7);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit, None, "seven is let through");
    rig.cpu.set_x(1, 9);
    refused(&rig, 4, Store, BUF, 8);
    assert_eq!(rig.read(BUF, 8), 7u64.to_le_bytes(), "the old value stands");
    pass(&rig);
    assert_eq!(rig.read(BUF, 8), 9u64.to_le_bytes());
}

/// Where [`map`] puts its one page of data.
const VA: u64 = 0x20_0000;

/// Turn the MMU on: virtual [`VA`] on physical 0x3_0000, nothing in the
/// page after it, and the first two mebibytes mapped on themselves.
fn map(rig: &Rig) {
    const L1: u64 = 0x2_0000;
    const L2: u64 = 0x2_1000;
    const L3: u64 = 0x2_2000;
    let space = rig.cpu.space().expect("attached");
    let put = |addr: u64, value: u64| {
        space
            .write(addr, Width::U64, value, MemAttrs::DEFAULT)
            .expect("inside RAM");
    };
    put(L1, L2 | desc::VALID | desc::TABLE);
    put(L2, desc::VALID | desc::AF);
    put(L2 + 8, L3 | desc::VALID | desc::TABLE);
    put(L3, 0x3_0000 | desc::VALID | desc::TABLE | desc::AF);
    let mut sys = rig.cpu.sysregs();
    sys.ttbr0 = L1;
    sys.tcr = 25 | (25 << 16) | (0b10 << 30);
    sys.sctlr |= sctlr::M;
    rig.cpu.set_sysregs(sys);
}

/// The walk a refused instruction made is neither charged nor left in the
/// TLB: let through, the instruction walks and is charged exactly as on a
/// core nobody watches — and so is one that faults.
#[test]
fn a_refused_instruction_leaves_no_translation_behind() {
    let program = [STR_X1, LDR_X2, STP_X1_X2, NOP];
    let plain = Rig::unwatched(Config::cortex_a53(), &program);
    let (rig, _gate) = gate_all(Config::cortex_a53(), &program, &[(Store, VA), (Load, VA)]);
    for rig in [&plain, &rig] {
        map(rig);
        rig.cpu.set_exit_mask(ExitMask::USER);
        rig.cpu.set_x(0, VA);
    }
    let walked = plain.cpu.step();
    assert!(walked > 4, "the fetch and the store both walked: {walked}");
    refused(&rig, 0, Store, VA, 8);
    refused(&rig, 0, Store, VA, 8);
    assert!(rig.cpu.set_access_pass(true));
    assert_eq!(rig.cpu.step_to_exit(), (walked, None));
    // The load's page is not in the TLB yet either.
    let loaded = plain.cpu.step();
    refused(&rig, 4, Load, VA, 8);
    assert!(rig.cpu.set_access_pass(true));
    assert_eq!(rig.cpu.step_to_exit(), (loaded, None));
    assert_eq!(rig.cpu.cycles(), plain.cpu.cycles());

    // A pair whose second register faults, on pages nothing has walked:
    // the offer's own look at the translation is not charged twice.
    for rig in [&plain, &rig] {
        rig.cpu.flush_tlb();
        rig.cpu.set_x(0, VA + 0xff8);
    }
    let (faulted, exit) = plain.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    let (used, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(used, faulted);
    assert_eq!(rig.cpu.cycles(), plain.cpu.cycles());
    assert_eq!(rig.cpu.bus_faults(), plain.cpu.bus_faults());
}

#[test]
fn an_access_that_faults_is_never_offered_and_the_fault_keeps_the_pass() {
    let (rig, gate) = gate_all(
        Config::cortex_a53(),
        &[STR_X1, STP_X1_X2, LDR_X2, STR_X1, STR_X1, NOP],
        &[(Store, VA)],
    );
    map(&rig);
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_x(1, 5);
    rig.cpu.set_x(2, 6);

    // A translation fault: the access is not offered, though the observer
    // would refuse nothing here and the before-set covers it.
    rig.cpu.set_x(0, VA + 0x1000);
    let (_, exit) = rig.cpu.step_to_exit();
    let exit = exit.expect("a fault");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::FAULT, 0, VA + 0x1000)
    );
    assert!(gate.offered().is_empty());

    // A pair whose second register faults: the first is offered and made,
    // the second faults without being offered.
    rig.cpu.set_pc(4);
    rig.cpu.set_x(0, VA + 0xff8);
    let (_, exit) = rig.cpu.step_to_exit();
    let exit = exit.expect("a fault");
    assert_eq!(
        (exit.reason, exit.address),
        (ExitReason::FAULT, VA + 0x1000)
    );
    assert_eq!(
        gate.offered(),
        [PendingAccess::store_scalar(4, VA + 0xff8, 8, 5).with_physical(0x3_0ff8)]
    );
    assert_eq!(rig.read(0x3_0ff8, 8), 5u64.to_le_bytes());

    // An access that crosses into the unmapped page faults whole.
    rig.cpu.set_pc(8);
    rig.cpu.set_x(0, VA + 0xffc);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(gate.offered().is_empty());
    gate.seen();

    // An exit that leaves the core on the instruction keeps the pass, and
    // so does a budget that ends.
    rig.cpu.set_pc(0);
    rig.cpu.set_x(0, VA + 0x1000);
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(rig.cpu.access_pass(), "nothing retired");
    assert_eq!(rig.cpu.run_to_exit(Budget::of(0)).exit, None);
    assert!(rig.cpu.access_pass());

    // The instruction it was armed for then retires under it.
    rig.cpu.set_pc(0xc);
    rig.cpu.set_x(0, VA);
    let run = rig.cpu.run_to_exit(Budget::of(100));
    let exit = run.exit.expect("the next store is refused");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, 0x10));
    assert_eq!(rig.read(0x3_0000, 8), 5u64.to_le_bytes());
    assert!(!rig.cpu.access_pass());
    assert_eq!(
        gate.offered(),
        [PendingAccess::store_scalar(0x10, VA, 8, 5).with_physical(0x3_0000)]
    );
}

/// An external abort is the bus's answer to the access itself: nothing
/// before the access can tell it is coming, so the access is offered, and
/// faults when the observer lets it be made.
#[test]
fn an_access_the_bus_will_abort_is_offered_first() {
    let (rig, gate) = gate_all(Config::cortex_a53(), &[STR_X1, NOP], &[]);
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_x(0, RAM);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(gate.offered(), [store(0, RAM, 0)]);
    assert!(gate.seen().is_empty(), "and it was never made");
}

/// A64 pushes no frame when it takes an exception, so there is nothing to
/// offer as unrefusable — but the delivery takes the pass all the same.
#[test]
fn an_exception_taken_first_takes_the_pass() {
    let (rig, _gate) = gate_all(Config::cortex_a53(), &[STR_X1, NOP], &[(Store, BUF)]);
    // The handlers store to the same place.
    rig.write(0x4200, &STR_X1.to_le_bytes());
    rig.write(0x4280, &STR_X1.to_le_bytes());
    let mut regs = rig.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    regs.daif = 0;
    rig.cpu.set_sysregs(regs);
    refused(&rig, 0, Store, BUF, 8);

    // An interrupt delivered first spends it: the handler's store is
    // refused like any other.
    assert!(rig.cpu.set_access_pass(true));
    rig.cpu.set_interrupt(crate::a64::Lines::IRQ, true);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit, None);
    assert_eq!(rig.cpu.pc(), 0x4280, "the delivery");
    assert!(!rig.cpu.access_pass());
    rig.cpu.set_interrupt(crate::a64::Lines::IRQ, false);
    refused(&rig, 0x4280, Store, BUF, 8);

    // And so does a synchronous exception taken inside the guest.
    rig.write(0x100, &0xd400_0001u32.to_le_bytes()); // svc #0
    rig.cpu.set_pc(0x100);
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit, None);
    assert_eq!(rig.cpu.pc(), 0x4200);
    assert!(!rig.cpu.access_pass());
    refused(&rig, 0x4200, Store, BUF, 8);
}

#[test]
fn a_pass_needs_no_watch_and_a_reset_or_a_restore_disarms_it() -> rsemu_core::error::Result<()> {
    let rig = Rig::unwatched(Config::cortex_a53(), &[NOP, NOP, STR_X1, NOP]);
    let save = |rig: &Rig| -> rsemu_core::error::Result<Vec<u8>> {
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name)?;
        let mut w = StateWriter::new(shape);
        {
            let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
            rig.cpu.save(&mut chunk)?;
        }
        w.to_vec()
    };
    let plain = save(&rig)?;

    // Armed with nothing attached: no watch appears, and it is not state.
    assert!(Device::arm_access_pass(&rig.cpu, true));
    assert!(rig.cpu.access_pass());
    assert!(rig.cpu.access_watch().is_none());
    assert_eq!(save(&rig)?, plain, "never saved");

    // Attaching and detaching a watch leaves it alone.
    let _gate = gated(&rig, Gate::refusing(&[(Store, BUF)]), 0..u64::MAX, 0..0);
    assert!(rig.cpu.access_pass());
    assert!(rig.cpu.set_access_watch(None));
    assert!(rig.cpu.access_pass());
    assert!(rig.cpu.access_watch().is_none());

    // One instruction spends it.
    rig.cpu.step();
    assert!(!rig.cpu.access_pass());

    // A reset disarms it, and leaves the watch.
    let gate = gated(&rig, Gate::refusing(&[(Store, BUF)]), 0..u64::MAX, 0..0);
    drop(gate);
    assert!(rig.cpu.set_access_pass(true));
    rig.cpu.reset(ResetKind::Cold);
    assert!(!rig.cpu.access_pass());
    assert!(rig.cpu.access_watch().is_some());

    // So does a restore.
    assert!(rig.cpu.set_access_pass(true));
    let reader = StateReader::new(&plain)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    rig.cpu.load(&mut cr)?;
    cr.end()?;
    assert!(!rig.cpu.access_pass());
    rig.cpu.set_x(0, BUF);
    rig.cpu.set_pc(8);
    refused(&rig, 8, Store, BUF, 8);
    Ok(())
}

#[test]
fn a_before_set_the_core_cannot_honour_is_refused_and_an_after_set_alone_offers_nothing() {
    let rig = Rig::unwatched(Config::cortex_a53(), &[STR_X1, NOP]);
    // Everything can be refused here, so there is nothing to turn away;
    // what is left to check is that a watch with no before-set never
    // reaches `before`, whose default is to stop.
    #[derive(Debug)]
    struct Plain;
    impl AccessObserver for Plain {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
    }
    assert!(rig.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::ALL,
        Arc::new(Plain)
    ))));
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit, None);
    assert_eq!(rig.cpu.pc(), 4);
}

// ---------------------------------------------------------------------------
// The forms that make more than one transfer
// ---------------------------------------------------------------------------

#[test]
fn a_q_register_is_offered_whole_before_either_half_moves() {
    let (rig, gate) = gate_all(
        Config::cortex_a53(),
        &[
            STR_Q0,      // str q0, [x0]
            0x3dc0_0001, // ldr q1, [x0]
        ],
        &[(Store, BUF)],
    );
    rig.cpu.set_v(0, u128::from_le_bytes(ramp(1)));
    refused(&rig, 0, Store, BUF, 16);
    assert_eq!(rig.read(BUF, 16), [0; 16]);
    assert_eq!(
        gate.offered(),
        [PendingAccess::store(0, BUF, &ramp(1)).with_physical(BUF)]
    );
    pass(&rig);
    assert_eq!(rig.read(BUF, 16), ramp(1));
    gate.refuse(&[(Load, BUF)]);
    refused(&rig, 4, Load, BUF, 16);
    assert_eq!(rig.cpu.v(1), 0);
    assert_eq!(gate.offered(), [load(4, BUF, 16)]);
}

#[test]
fn a_structure_store_is_offered_a_record_at_a_time_and_the_earlier_ones_stand() {
    let (rig, gate) = gate_all(
        Config::cortex_a53(),
        &[
            0x4c00_a000, // st1 { v0.16b, v1.16b }, [x0]
            0x4cdf_a002, // ld1 { v2.16b, v3.16b }, [x0], #32
            0x0c00_8000, // st2 { v0.8b, v1.8b }, [x0]
        ],
        &[(Store, BUF + 16)],
    );
    rig.cpu.set_v(0, u128::from_le_bytes(ramp(1)));
    rig.cpu.set_v(1, u128::from_le_bytes(ramp(0x41)));
    refused(&rig, 0, Store, BUF + 16, 16);
    assert_eq!(rig.read(BUF, 16), ramp(1), "the first register stands");
    assert_eq!(rig.read(BUF + 16, 16), [0; 16]);
    assert_eq!(
        gate.offered(),
        [
            PendingAccess::store(0, BUF, &ramp(1)).with_physical(BUF),
            PendingAccess::store(0, BUF + 16, &ramp(0x41)).with_physical(BUF + 16),
        ]
    );
    assert_eq!(gate.seen(), [rec(Store, 0, BUF, &ramp(1))]);
    pass(&rig);
    assert_eq!(rig.read(BUF + 16, 16), ramp(0x41));
    gate.seen();

    // The load, refused on its second register, has not written the base
    // back.
    gate.refuse(&[(Load, BUF + 16)]);
    refused(&rig, 4, Load, BUF + 16, 16);
    assert_eq!(rig.cpu.x(0), BUF);
    assert_eq!(gate.offered(), [load(4, BUF, 16), load(4, BUF + 16, 16)]);
    pass(&rig);
    assert_eq!(rig.cpu.x(0), BUF + 32);
    assert_eq!(rig.cpu.v(3), u128::from_le_bytes(ramp(0x41)));

    // An interleaving store is offered the bytes memory is going to hold.
    rig.cpu.set_x(0, BUF + 0x40);
    gate.refuse(&[(Store, BUF + 0x48)]);
    gate.offered();
    refused(&rig, 8, Store, BUF + 0x48, 8);
    let woven: Vec<u8> = (0..8).flat_map(|i| [1 + i, 0x41 + i]).collect();
    assert_eq!(
        gate.offered(),
        [
            PendingAccess::store(8, BUF + 0x40, &woven[..8]).with_physical(BUF + 0x40),
            PendingAccess::store(8, BUF + 0x48, &woven[8..]).with_physical(BUF + 0x48),
        ]
    );
    assert_eq!(rig.read(BUF + 0x40, 16)[..8], woven[..8]);
    assert_eq!(rig.read(BUF + 0x48, 8), [0; 8]);
}

#[test]
fn dc_zva_is_offered_in_pieces_before_any_byte_is_zeroed() {
    let (rig, gate) = gate_all(
        Config::cortex_a53(),
        &[DC_ZVA_X0, NOP],
        &[(Store, BUF + 32)],
    );
    rig.write(BUF, &[0xa5; 64]);
    rig.cpu.set_x(0, BUF + 9);
    refused(&rig, 0, Store, BUF + 32, 32);
    assert_eq!(rig.read(BUF, 64), [0xa5; 64], "not even the first piece");
    assert_eq!(
        gate.offered(),
        [
            PendingAccess::store(0, BUF, &[0; 32]).with_physical(BUF),
            PendingAccess::store(0, BUF + 32, &[0; 32]).with_physical(BUF + 32),
        ]
    );
    assert!(gate.seen().is_empty());
    pass(&rig);
    assert_eq!(rig.read(BUF, 64), [0; 64]);
}

#[test]
fn a_refused_exclusive_leaves_the_reservation_as_it_found_it() {
    let (rig, gate) = gate_all(
        Config::cortex_a53(),
        &[
            0xc85f_7c02, // ldxr x2, [x0]
            0xc803_7c01, // stxr w3, x1, [x0]
            0xc803_7c01, // stxr w3, x1, [x0]   ; no reservation
            0xc87f_0c02, // ldxp x2, x3, [x0]
            0xc824_0801, // stxp w4, x1, x2, [x0]
        ],
        &[(Load, BUF)],
    );
    rig.write(BUF, &[0x11; 8]);
    rig.write(BUF + 8, &[0x22; 8]);
    rig.cpu.set_x(1, 0x77);
    rig.cpu.set_x(3, 0xff);

    // A refused load-exclusive reserves nothing: the store-exclusive after
    // it fails, and a store-exclusive that fails is not offered.
    refused(&rig, 0, Load, BUF, 8);
    rig.cpu.set_pc(4);
    gate.offered();
    rig.cpu.step();
    assert_eq!(rig.cpu.x(3), 1, "no reservation");
    assert!(gate.offered().is_empty(), "a failing one is not a store");

    // Made under a pass it reserves, and a store-exclusive refused then is
    // abandoned with the reservation standing and the status unwritten.
    rig.cpu.set_pc(0);
    pass(&rig);
    gate.refuse(&[(Store, BUF)]);
    rig.cpu.set_x(3, 0xff);
    refused(&rig, 4, Store, BUF, 8);
    assert_eq!(rig.cpu.x(3), 0xff);
    assert_eq!(rig.read(BUF, 8), [0x11; 8]);
    assert_eq!(gate.offered(), [store(4, BUF, 0x77)]);
    pass(&rig);
    assert_eq!(rig.cpu.x(3), 0, "the reservation was still there");
    assert_eq!(rig.read(BUF, 8), 0x77u64.to_le_bytes());

    // The pair is committed as one: a refusal of its second register
    // writes neither.
    rig.cpu.set_pc(0xc);
    gate.refuse(&[(Store, BUF + 8)]);
    rig.cpu.step();
    rig.cpu.set_x(4, 0xff);
    gate.offered();
    refused(&rig, 0x10, Store, BUF + 8, 8);
    assert_eq!(rig.cpu.x(4), 0xff);
    assert_eq!(rig.read(BUF, 8), 0x77u64.to_le_bytes());
    assert_eq!(rig.read(BUF + 8, 8), [0x22; 8]);
    assert_eq!(
        gate.offered(),
        [store(0x10, BUF, 0x77), store(0x10, BUF + 8, 0x77)]
    );
    pass(&rig);
    assert_eq!(rig.cpu.x(4), 0);
    assert_eq!(rig.read(BUF + 8, 8), 0x77u64.to_le_bytes());

    // A load-exclusive pair refused on its second half leaves no
    // reservation, as a fault there does.
    rig.cpu.set_pc(0xc);
    gate.refuse(&[(Load, BUF + 8)]);
    refused(&rig, 0xc, Load, BUF + 8, 8);
    rig.cpu.set_pc(0x10);
    rig.cpu.step();
    assert_eq!(rig.cpu.x(4), 1);
}

#[test]
fn a_refused_atomic_writes_neither_memory_nor_a_register() {
    let (rig, gate) = gate_all(
        Config::neoverse_n1(),
        &[
            0xc8a1_7c02, // cas   x1, x2, [x0]
            0xf821_0002, // ldadd x1, x2, [x0]
            0x4822_7c04, // casp  x2, x3, x4, x5, [x0]
        ],
        &[(Store, BUF)],
    );
    rig.write(BUF, &5u64.to_le_bytes());
    rig.cpu.set_x(1, 5);
    rig.cpu.set_x(2, 9);
    refused(&rig, 0, Store, BUF, 8);
    assert_eq!(rig.read(BUF, 8), 5u64.to_le_bytes());
    assert_eq!(rig.cpu.x(1), 5);
    assert_eq!(gate.offered(), [load(0, BUF, 8), store(0, BUF, 9)]);
    assert!(gate.seen().is_empty(), "nothing is reported of it");
    pass(&rig);
    assert_eq!(rig.read(BUF, 8), 9u64.to_le_bytes());
    gate.seen();

    // `LDADD`: nine and five, and `X2` keeps its nine until the add lands.
    refused(&rig, 4, Store, BUF, 8);
    assert_eq!(rig.read(BUF, 8), 9u64.to_le_bytes());
    assert_eq!(rig.cpu.x(2), 9);
    assert_eq!(gate.offered(), [load(4, BUF, 8), store(4, BUF, 14)]);
    gate.refuse(&[(Load, BUF)]);
    refused(&rig, 4, Load, BUF, 8);
    pass(&rig);
    assert_eq!(rig.read(BUF, 8), 14u64.to_le_bytes());
    assert_eq!(rig.cpu.x(2), 9);

    // `CASP`: both loads are offered before either is made, and both
    // stores before the pair is committed.
    rig.write(BUF + 8, &2u64.to_le_bytes());
    rig.cpu.set_x(2, 14);
    rig.cpu.set_x(3, 2);
    rig.cpu.set_x(4, 8);
    rig.cpu.set_x(5, 9);
    gate.refuse(&[(Store, BUF + 8)]);
    gate.offered();
    gate.seen();
    refused(&rig, 8, Store, BUF + 8, 8);
    assert_eq!(rig.read(BUF, 8), 14u64.to_le_bytes(), "neither half");
    assert_eq!(rig.read(BUF + 8, 8), 2u64.to_le_bytes());
    assert_eq!((rig.cpu.x(2), rig.cpu.x(3)), (14, 2));
    assert_eq!(
        gate.offered(),
        [
            load(8, BUF, 8),
            load(8, BUF + 8, 8),
            store(8, BUF, 8),
            store(8, BUF + 8, 9),
        ]
    );
    gate.refuse(&[(Load, BUF + 8)]);
    refused(&rig, 8, Load, BUF + 8, 8);
    assert!(gate.seen().is_empty(), "nor was the first half read");
    pass(&rig);
    assert_eq!(rig.read(BUF, 8), 8u64.to_le_bytes());
    assert_eq!(rig.read(BUF + 8, 8), 9u64.to_le_bytes());
}

// ---------------------------------------------------------------------------
// A core the machine runs
// ---------------------------------------------------------------------------

/// The route a machine-level host takes (`core::exec::observe`, "Stopping
/// before, inside `Device::run`"): the stops, the ticks to each and the
/// guest at the end are the same however the budgets fall, and a pass with
/// one tick is one instruction.
#[test]
fn the_stops_are_the_same_whole_or_a_tick_at_a_time() {
    let program = [
        NOP,
        STR_X1,      // refused
        LDR_X2_8,    // refused
        STP_PRE,     // refused on its second register
        0x9100_0421, // add x1, x1, #1
        STR_X1,      // made, and stopped on after the fact
        NOP,
        B_SELF,
    ];
    let drive = |budget: u64| {
        let rig = Rig::unwatched(Config::cortex_a53(), &program);
        let gate = gated(
            &rig,
            Gate {
                refuse: Mutex::new(vec![(Store, BUF), (Load, BUF + 8), (Store, BUF + 24)]),
                stop: vec![BUF + 16],
                ..Gate::default()
            },
            BUF..BUF + 16,
            BUF + 16..BUF + 32,
        );
        // The second register of the pair is in the before-set too.
        let mut first = WatchSet::new();
        first.watch(AccessKinds::ALL, BUF..BUF + 16);
        first.watch(AccessKinds::STORE, BUF + 24..BUF + 32);
        let mut set = WatchSet::new();
        set.watch(AccessKinds::ALL, BUF + 16..BUF + 32);
        assert!(Device::attach_access_watch(
            &rig.cpu,
            Some(AccessWatch::new(set, gate.clone()).with_before_set(first))
        ));
        rig.cpu.set_x(1, 0x11);
        rig.cpu.set_x(3, 0x33);
        let (mut total, mut rounds) = (0u64, 0u32);
        let mut stops = Vec::new();
        while rig.cpu.pc() != 0x1c {
            let used = Device::run(&rig.cpu, Budget::of(budget)).ticks;
            assert!(used <= budget, "never over the budget");
            total += used;
            rounds += 1;
            assert!(rounds < 1000, "the core never reached the end");
            let Some(exit) = rig.cpu.take_access_stop() else {
                continue;
            };
            assert_eq!(rig.cpu.take_access_stop(), None, "handed out once");
            let at = total + rig.cpu.cycle_debt();
            stops.push((exit.reason, exit.pc, exit.address, exit.access, at));
            if exit.reason == ExitReason::WATCH_BEFORE {
                assert_eq!(rig.cpu.pc(), exit.pc);
                // Refused again for as long as nothing is armed, at no cost.
                let debt = rig.cpu.cycle_debt();
                let again = Device::run(&rig.cpu, Budget::of(budget)).ticks;
                total += again;
                assert_eq!(rig.cpu.take_access_stop(), Some(exit));
                assert_eq!(again + rig.cpu.cycle_debt(), debt, "only what was owed");
                assert!(Device::arm_access_pass(&rig.cpu, true));
                // A pass and one tick is one instruction.
                let debt = rig.cpu.cycle_debt();
                loop {
                    let used = Device::run(&rig.cpu, Budget::of(1)).ticks;
                    total += used;
                    if !rig.cpu.access_pass() {
                        break;
                    }
                    assert!(used == 1 && debt > 0, "only a debt delays it");
                }
                assert_eq!(rig.cpu.pc(), exit.pc + 4, "exactly the one");
                if let Some(exit) = rig.cpu.take_access_stop() {
                    let at = total + rig.cpu.cycle_debt();
                    stops.push((exit.reason, exit.pc, exit.address, exit.access, at));
                }
            }
        }
        (stops, outcome(&rig).0, rig.read(BUF, 64))
    };
    let whole = drive(10_000);
    let reasons: Vec<_> = whole.0.iter().map(|s| (s.0, s.1, s.2, s.3)).collect();
    assert_eq!(
        reasons,
        [
            (ExitReason::WATCH_BEFORE, 0x04, BUF, Access::Write),
            (ExitReason::WATCH_BEFORE, 0x08, BUF + 8, Access::Read),
            (ExitReason::WATCH_BEFORE, 0x0c, BUF + 24, Access::Write),
            // Let through, its first store is one the observer stops on.
            (ExitReason::WATCH, 0x0c, BUF + 16, Access::Write),
            (ExitReason::WATCH, 0x14, BUF + 16, Access::Write),
        ]
    );
    for budget in [1, 2, 3, 5, 7] {
        assert_eq!(drive(budget), whole, "a budget of {budget}");
    }
}

/// A watch changes nothing the guest can see, and neither does refusing
/// every access once and letting it through: the same guest, the same
/// ticks.
#[test]
fn refusing_and_passing_changes_nothing_the_guest_can_see() {
    /// Refuses everything it is offered.
    #[derive(Debug)]
    struct Never;
    impl AccessObserver for Never {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
    }
    let plain = Rig::unwatched(Config::cortex_a53(), &MIXED);
    plain.cpu.set_v(1, 0x0102_0304);
    let gated = Rig::unwatched(Config::cortex_a53(), &MIXED);
    gated.cpu.set_v(1, 0x0102_0304);
    let mut first = WatchSet::new();
    first.watch(AccessKinds::ALL, 0..u64::MAX);
    assert!(gated.cpu.set_access_watch(Some(
        AccessWatch::new(WatchSet::new(), Arc::new(Never)).with_before_set(first)
    )));
    let mut refusals = 0;
    for _ in 0..8 {
        let want = plain.cpu.run_budget(333);
        let mut got = 0;
        while got < want {
            let run = gated.cpu.run_to_exit(Budget::of(want - got));
            got += run.consumed.ticks;
            if let Some(exit) = run.exit {
                assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
                refusals += 1;
                assert!(gated.cpu.set_access_pass(true));
            }
        }
        assert_eq!(got, want);
    }
    assert!(refusals > 100, "the loop was refused: {refusals}");
    // A pass still armed when the budget ran out is the only difference
    // there can be, and it is not the guest's.
    assert_eq!(outcome(&plain), outcome(&gated));
}

/// A translating engine interprets while a watch is attached, so it
/// refuses what the interpreter refuses; and a pass armed on a core nobody
/// watches costs it one interpreted instruction, not its blocks.
#[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
#[test]
fn every_engine_refuses_what_the_interpreter_does() {
    use crate::a64::Engine;
    for engine in [Engine::Interp, Engine::Jit, Engine::JitHost] {
        let mut rig = Rig::unwatched(Config::cortex_a53(), &MIXED);
        rig.cpu = {
            let cpu = Cpu::new(Config::cortex_a53().with_reset_vector(0)).with_engine(engine);
            cpu.attach_space(rig.cpu.space().expect("attached"));
            let mut regs = cpu.sysregs();
            regs.cpacr = 3 << 20;
            cpu.set_sysregs(regs);
            cpu
        };
        assert_eq!(rig.cpu.refusable_accesses(), AccessKinds::ALL, "{engine:?}");
        for _ in 0..4 {
            rig.cpu.run_budget(4096);
        }
        let gate = gated(
            &rig,
            Gate::refusing(&[(Store, 0x2003)]),
            0x2003..0x2004,
            0..0,
        );
        let run = rig.cpu.run_to_exit(Budget::of(4096));
        let exit = run.exit.expect("refused");
        // `stur x1, [x0, #3]` with `X0` on 0x2000.
        assert_eq!(
            (exit.reason, exit.pc, exit.address, exit.detail),
            (ExitReason::WATCH_BEFORE, 0x20, 0x2003, 8),
            "{engine:?}"
        );
        assert_eq!(rig.cpu.pc(), 0x20);
        assert_eq!(
            gate.offered().last(),
            Some(&PendingAccess::store_scalar(0x20, 0x2003, 8, rig.cpu.x(1)).with_physical(0x2003))
        );

        // Detached, with the pass armed: one instruction, and then the
        // engine is back on its blocks.
        assert!(rig.cpu.set_access_watch(None));
        assert!(rig.cpu.set_access_pass(true));
        let before = rig.cpu.jit_stats();
        for _ in 0..4 {
            rig.cpu.run_budget(4096);
        }
        assert!(!rig.cpu.access_pass());
        if let (Some(before), Some(now)) = (before, rig.cpu.jit_stats()) {
            assert!(now.retired > before.retired, "{engine:?} left its blocks");
        }
    }
}
