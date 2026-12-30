//! Stopping before an access on the AArch32 A profile (`core::exec::observe`,
//! "Stopping before an access"): the contract's `Reference` tests on this
//! core, and what each multi-access form leaves behind when one of its
//! accesses is refused.
//!
//! Every encoding was assembled with `llvm-mc -triple=armv7a` and is named
//! beside it.

use ::core::sync::atomic::AtomicU32;
use ::core::sync::atomic::Ordering::Relaxed;
use alloc::vec;
use std::sync::Mutex;

use rsemu_core::device::ResetKind;
use rsemu_core::exec::Exit;
use rsemu_core::exec::observe::PendingAccess;
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::*;

const STR_4: u32 = 0xe580_1004; // str r1, [r0, #4]
const LDR_4: u32 = 0xe590_2004; // ldr r2, [r0, #4]
const SVC: u32 = 0xef00_0007; // svc #7
const BKPT: u32 = 0xe120_0070; // bkpt #0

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

/// A gate over everything, before and after.
fn gate_all(rig: &Rig, refuse: &[(MemAccessKind, u32)]) -> Arc<Gate> {
    let gate = Arc::new(Gate::default());
    gate.refuse(refuse);
    let watch = AccessWatch::everything(AccessKinds::ALL, gate.clone())
        .with_before_set(WatchSet::everything(AccessKinds::ALL));
    assert!(rig.cpu.set_access_watch(Some(watch)));
    gate
}

/// What a store of `bytes` the instruction at `pc` is about to make is
/// offered as with the MMU off: the physical address is the address.
fn storing(pc: u32, address: u32, bytes: &[u8]) -> PendingAccess {
    PendingAccess::store(u64::from(pc), u64::from(address), bytes).with_physical(u64::from(address))
}

fn store(pc: u32, address: u32, value: u32) -> PendingAccess {
    storing(pc, address, &value.to_le_bytes())
}

/// The same for a load of `width` bytes.
fn load(pc: u32, address: u32, width: u8) -> PendingAccess {
    PendingAccess::load(u64::from(pc), u64::from(address), width).with_physical(u64::from(address))
}

/// One step that can leave the core: the cycles it charged and the exit.
/// What the last instruction ran over a budget is paid off first, so the
/// one tick asked for is one step.
fn step_to_exit(rig: &Rig) -> (u64, Option<Exit>) {
    let debt = rig.cpu.cycle_debt();
    if debt > 0 {
        let _ = rig.cpu.run_to_exit_ticks(debt);
    }
    let cycles = rig.cpu.cycles();
    let run = rig.cpu.run_to_exit_ticks(1);
    (rig.cpu.cycles() - cycles, run.exit)
}

/// Step once and check the step was the refusal of `kind` at `address` by
/// the instruction at `pc`, which cost nothing and left the core on it.
#[track_caller]
fn refused(rig: &Rig, pc: u32, kind: MemAccessKind, address: u32, width: u64) {
    let regs = rig.cpu.regs();
    let (used, exit) = step_to_exit(rig);
    let exit = exit.expect("refused");
    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
    assert_eq!(exit.pc, u64::from(pc));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (u64::from(address), kind.access(), width)
    );
    assert_eq!(exit.resume_pc(), u64::from(pc));
    assert_eq!(used, 0, "a refused instruction costs nothing");
    assert_eq!(rig.cpu.regs(), regs, "and leaves every register alone");
}

/// Arm the pass and step the one instruction it lets through.
#[track_caller]
fn pass(rig: &Rig) {
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = step_to_exit(rig);
    assert_eq!(exit, None);
    assert!(!rig.cpu.access_pass(), "spent");
}

fn word_at(rig: &Rig, at: u32) -> u32 {
    u32::from_le_bytes(rig.read(at, 4).try_into().unwrap())
}

#[test]
fn a_core_says_what_it_can_refuse() {
    let rig = Rig::a9(&[NOP]);
    assert_eq!(rig.cpu.refusable_accesses(), AccessKinds::ALL);
    assert_eq!(Device::access_refuse_kinds(&*rig.cpu), AccessKinds::ALL);
    assert!(!rig.cpu.access_pass());
    // A watch that only offers is a watch.
    let mut first = WatchSet::new();
    first.watch(AccessKinds::ALL, u64::from(BUF)..u64::from(BUF) + 8);
    let watch = AccessWatch::new(WatchSet::new(), Arc::new(Gate::default())).with_before_set(first);
    assert!(rig.cpu.set_access_watch(Some(watch)));
    let kept = rig.cpu.access_watch().expect("attached");
    assert!(kept.set().is_empty() && !kept.before_set().is_empty());
}

#[test]
fn a_refused_store_is_not_made_and_the_core_stays_on_the_instruction() {
    let rig = Rig::a9(&[NOP, STR_R1, LDR_R2, B_SELF]);
    let gate = gate_all(&rig, &[(Store, BUF)]);
    rig.cpu.set_reg(1, 0x1234_5678);
    rig.cpu.step();
    refused(&rig, CODE + 4, Store, BUF, 4);
    assert_eq!(gate.offered(), [store(CODE + 4, BUF, 0x1234_5678)]);
    assert_eq!(gate.seen(), [], "nothing happened to report");
    assert_eq!(word_at(&rig, BUF), 0, "and nothing was written");
    // Refused again for as long as nothing changes.
    refused(&rig, CODE + 4, Store, BUF, 4);
    assert_eq!(gate.offered().len(), 1);
    // The pass lets exactly that instruction through, unoffered, and it is
    // reported as any store is.
    pass(&rig);
    assert_eq!(gate.offered(), []);
    assert_eq!(gate.seen(), [word(Store, CODE + 4, BUF, 0x1234_5678)]);
    assert_eq!(word_at(&rig, BUF), 0x1234_5678);
    assert_eq!(rig.cpu.pc(), CODE + 8);
    // And the next instruction is offered again.
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    assert_eq!(gate.offered(), [load(CODE + 8, BUF, 4)]);
}

#[test]
fn a_refused_load_is_offered_without_bytes_and_reads_nothing() {
    let rig = Rig::a9(&[LDR_R2, 0xe1d0_30b2]); // ldrh r3, [r0, #2]
    rig.ram
        .write_at(u64::from(BUF), &0xaabb_ccddu32.to_le_bytes())
        .unwrap();
    let gate = gate_all(&rig, &[(Load, BUF)]);
    rig.cpu.set_reg(2, 0x55);
    refused(&rig, CODE, Load, BUF, 4);
    let offered = gate.offered();
    assert_eq!(offered, [load(CODE, BUF, 4)]);
    assert_eq!(offered[0].bytes(), None, "a load has no bytes yet");
    assert_eq!(rig.cpu.reg(2), 0x55);
    pass(&rig);
    assert_eq!(rig.cpu.reg(2), 0xaabb_ccdd);
    gate.refuse(&[(Load, BUF + 2)]);
    refused(&rig, CODE + 4, Load, BUF + 2, 2);
    assert_eq!(gate.offered(), [load(CODE + 4, BUF + 2, 2)]);
}

/// Each item of a multiple transfer is offered as it is about to be made;
/// the ones before a refusal stand, the base is as it was, and the
/// instruction runs again whole.
#[test]
fn a_multiple_transfer_refused_part_way_can_be_run_again() {
    let rig = Rig::a9(&[
        0xe8a0_000e, // stmia r0!, {r1, r2, r3}
        0xe930_0070, // ldmdb r0!, {r4, r5, r6}
        0xe1e0_20f8, // strd  r2, r3, [r0, #8]!
        0xe0c0_60d8, // ldrd  r6, r7, [r0], #8
        0xe92d_4030, // push  {r4, r5, lr}
        0xe8bd_4030, // pop   {r4, r5, lr}
        0xe100_2091, // swp   r2, r1, [r0]
    ]);
    for (r, v) in [(1, 0x11), (2, 0x22), (3, 0x33)] {
        rig.cpu.set_reg(r, v);
    }
    rig.cpu.set_reg(14, 0x66);
    let gate = gate_all(&rig, &[(Store, BUF + 8)]);

    // `STMIA` refused at its third word: two are in memory, the base has
    // not moved.
    refused(&rig, CODE, Store, BUF + 8, 4);
    assert_eq!(
        gate.offered(),
        [
            store(CODE, BUF, 0x11),
            store(CODE, BUF + 4, 0x22),
            store(CODE, BUF + 8, 0x33),
        ]
    );
    assert_eq!(
        gate.seen(),
        [
            word(Store, CODE, BUF, 0x11),
            word(Store, CODE, BUF + 4, 0x22)
        ],
        "the stores before it were made, and stand"
    );
    assert_eq!(
        rig.read(BUF, 12),
        [0x11, 0, 0, 0, 0x22, 0, 0, 0, 0, 0, 0, 0]
    );
    pass(&rig);
    assert_eq!(rig.cpu.reg(0), BUF + 12);
    assert_eq!(word_at(&rig, BUF + 8), 0x33);
    let _ = gate.seen();

    // `LDMDB` refused at its second word: no register is loaded, the base
    // has not moved.
    gate.refuse(&[(Load, BUF + 4)]);
    refused(&rig, CODE + 4, Load, BUF + 4, 4);
    assert_eq!(
        gate.offered(),
        [load(CODE + 4, BUF, 4), load(CODE + 4, BUF + 4, 4)]
    );
    assert_eq!(rig.cpu.reg(4), 0);
    pass(&rig);
    assert_eq!(
        (
            rig.cpu.reg(4),
            rig.cpu.reg(5),
            rig.cpu.reg(6),
            rig.cpu.reg(0)
        ),
        (0x11, 0x22, 0x33, BUF)
    );

    // `STRD` with writeback refused at its second word.
    gate.refuse(&[(Store, BUF + 12)]);
    refused(&rig, CODE + 8, Store, BUF + 12, 4);
    assert_eq!(word_at(&rig, BUF + 8), 0x22, "the first word stands");
    assert_eq!(rig.cpu.reg(0), BUF);
    pass(&rig);
    assert_eq!((rig.cpu.reg(0), word_at(&rig, BUF + 12)), (BUF + 8, 0x33));

    // `LDRD`, post-indexed, refused at its second word.
    gate.refuse(&[(Load, BUF + 12)]);
    refused(&rig, CODE + 12, Load, BUF + 12, 4);
    assert_eq!((rig.cpu.reg(6), rig.cpu.reg(7)), (0x33, 0));
    pass(&rig);
    assert_eq!(
        (rig.cpu.reg(6), rig.cpu.reg(7), rig.cpu.reg(0)),
        (0x22, 0x33, BUF + 16)
    );

    // `PUSH` and `POP`: the stack pointer moves when the last word has.
    gate.refuse(&[(Store, STACK - 4)]);
    refused(&rig, CODE + 16, Store, STACK - 4, 4);
    assert_eq!(rig.cpu.reg(13), STACK);
    assert_eq!(word_at(&rig, STACK - 12), 0x11);
    pass(&rig);
    assert_eq!(rig.cpu.reg(13), STACK - 12);
    gate.refuse(&[(Load, STACK - 8)]);
    refused(&rig, CODE + 20, Load, STACK - 8, 4);
    assert_eq!(rig.cpu.reg(13), STACK - 12);
    pass(&rig);
    assert_eq!(rig.cpu.reg(13), STACK);

    // `SWP` refused at its store: the load was made and stands, and the
    // register it would have gone to is as it was.
    let _ = (gate.offered(), gate.seen());
    rig.ram
        .write_at(u64::from(BUF + 16), &0x77u32.to_le_bytes())
        .unwrap();
    gate.refuse(&[(Store, BUF + 16)]);
    refused(&rig, CODE + 24, Store, BUF + 16, 4);
    assert_eq!(
        gate.offered(),
        [
            load(CODE + 24, BUF + 16, 4),
            store(CODE + 24, BUF + 16, 0x11)
        ]
    );
    assert_eq!(gate.seen(), [word(Load, CODE + 24, BUF + 16, 0x77)]);
    assert_eq!(rig.cpu.reg(2), 0x22);
    pass(&rig);
    assert_eq!((rig.cpu.reg(2), word_at(&rig, BUF + 16)), (0x77, 0x11));
}

#[test]
fn thumb_state_refuses_the_same_way() {
    let rig = Rig::thumb(&[
        0xb530, // push {r4, r5, lr}
        0x6001, // str  r1, [r0]
        0xe9e0, 0x1202, // strd r1, r2, [r0, #8]!
        0xbd30, // pop  {r4, r5, pc}
    ]);
    for (r, v) in [(1, 0x11), (2, 0x22), (4, 0x44), (5, 0x55)] {
        rig.cpu.set_reg(r, v);
    }
    rig.cpu.set_reg(14, CODE + 0x41);
    let gate = gate_all(&rig, &[(Store, STACK - 8)]);
    refused(&rig, CODE, Store, STACK - 8, 4);
    assert_eq!(rig.cpu.reg(13), STACK);
    pass(&rig);
    gate.refuse(&[(Store, BUF)]);
    refused(&rig, CODE + 2, Store, BUF, 4);
    pass(&rig);
    gate.refuse(&[(Store, BUF + 12)]);
    let _ = gate.offered();
    refused(&rig, CODE + 4, Store, BUF + 12, 4);
    assert_eq!(
        gate.offered(),
        [
            store(CODE + 4, BUF + 8, 0x11),
            store(CODE + 4, BUF + 12, 0x22)
        ]
    );
    assert_eq!(rig.cpu.reg(0), BUF, "no writeback");
    pass(&rig);
    assert_eq!(rig.cpu.reg(0), BUF + 8);
    // A pop into the PC refused at the PC's word: nothing is loaded, the
    // stack pointer and the instruction set are as they were.
    gate.refuse(&[(Load, STACK - 4)]);
    refused(&rig, CODE + 8, Load, STACK - 4, 4);
    assert_eq!(rig.cpu.reg(13), STACK - 12);
    pass(&rig);
    assert_eq!((rig.cpu.reg(13), rig.cpu.pc()), (STACK, CODE + 0x40));
}

#[test]
fn an_observer_refuses_by_the_value_a_store_is_about_to_write() {
    /// Refuses a store of anything but `0x11`.
    #[derive(Debug)]
    struct Only;
    impl AccessObserver for Only {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
        fn before(&self, access: &PendingAccess) -> Verdict {
            if access.bytes() == Some(&[0x11, 0, 0, 0][..]) {
                Verdict::Continue
            } else {
                Verdict::Stop
            }
        }
    }
    let rig = Rig::a9(&[STR_R1, 0xe281_1001, STR_4]); // add r1, r1, #1
    let mut first = WatchSet::new();
    first.watch(AccessKinds::STORE, u64::from(BUF)..u64::from(BUF) + 8);
    assert!(rig.cpu.set_access_watch(Some(
        AccessWatch::new(WatchSet::new(), Arc::new(Only)).with_before_set(first)
    )));
    rig.cpu.set_reg(1, 0x11);
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    rig.cpu.step();
    refused(&rig, CODE + 8, Store, BUF + 4, 4);
    assert_eq!((word_at(&rig, BUF), word_at(&rig, BUF + 4)), (0x11, 0));
}

/// A fault outranks the offer: an access the core's own checks abort is
/// aborted and never offered, and a core that leaves on the fault is still
/// on the instruction with its pass.
#[test]
fn an_access_that_faults_is_never_offered_and_the_fault_keeps_the_pass() {
    // An exclusive at an unaligned address is an alignment fault.
    let rig = Rig::a9(&[0xe190_2f9f, NOP]); // ldrex r2, [r0]
    let gate = gate_all(&rig, &[(Load, BUF + 1)]);
    rig.cpu.set_reg(0, BUF + 1);
    rig.cpu.set_exit_mask(ExitMask::USER);
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(gate.offered(), [], "not offered");
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(rig.cpu.access_pass(), "the instruction is still to run");
    assert_eq!(rig.cpu.pc(), CODE);
    // Moved on to an instruction that retires, it is spent.
    rig.cpu.set_pc(CODE + 4);
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    assert!(!rig.cpu.access_pass());

    // A translation fault, with the MMU on: the page is not mapped, and
    // the access is the abort it always was.
    let plain = paged(&[STR_R1, NOP]);
    let rig = paged(&[STR_R1, NOP]);
    for rig in [&plain, &rig] {
        rig.cpu.set_reg(0, 0x0030_0000);
        rig.cpu.set_exit_mask(ExitMask::USER);
    }
    let gate = gate_all(&rig, &[(Store, 0x0030_0000)]);
    let (used, exit) = step_to_exit(&rig);
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(gate.offered(), []);
    assert_eq!(
        (used, exit),
        step_to_exit(&plain),
        "at the cost it always had"
    );
}

/// What only the bus can refuse cannot be known before it is asked: such an
/// access is offered, and aborts when it is let through.
#[test]
fn an_access_the_bus_will_refuse_is_offered_first() {
    let rig = Rig::a9(&[STR_R1]);
    let gate = gate_all(&rig, &[(Store, HOLE)]);
    rig.cpu.set_reg(0, HOLE);
    rig.cpu.set_exit_mask(ExitMask::USER);
    refused(&rig, CODE, Store, HOLE, 4);
    assert_eq!(gate.offered().len(), 1);
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit.expect("an abort").reason, ExitReason::FAULT);
    assert!(rig.cpu.access_pass());
}

#[test]
fn an_exception_taken_by_the_instruction_spends_the_pass_and_an_exit_on_it_does_not() {
    let rig = Rig::a9(&[SVC, BKPT, NOP]);
    let _gate = gate_all(&rig, &[]);
    // An `SVC` the guest takes is a delivery.
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    assert_eq!(rig.cpu.pc(), 8, "vectored");
    assert!(!rig.cpu.access_pass());
    // A `BKPT` that leaves the core is still standing on it.
    rig.cpu.enter_user_mode();
    rig.cpu.set_pc(CODE + 4);
    rig.cpu
        .set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
    assert!(rig.cpu.set_access_pass(true));
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit.expect("a breakpoint").reason, ExitReason::BREAKPOINT);
    assert_eq!(rig.cpu.pc(), CODE + 4);
    assert!(rig.cpu.access_pass(), "kept for the instruction");
    // And an `SVC` that leaves the core has retired.
    rig.cpu.set_pc(CODE);
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit.expect("a system call").reason, ExitReason::SYSCALL);
    assert!(!rig.cpu.access_pass());
}

/// A store-exclusive that is going to store is offered before either
/// monitor is asked; refused, the reservation and the status register are
/// as they were, and let through it stores. One that is going to fail is
/// not offered.
#[test]
fn a_refused_store_exclusive_leaves_the_monitor_and_the_status_alone() {
    let rig = Rig::a9(&[
        0xe190_2f9f, // ldrex  r2, [r0]
        0xe180_3f91, // strex  r3, r1, [r0]
        0xe180_3f91, // strex  r3, r1, [r0]   ; the monitor is open
        0xe1b0_4f9f, // ldrexd r4, r5, [r0]
        0xe1a0_3f96, // strexd r3, r6, r7, [r0]
    ]);
    let gate = gate_all(&rig, &[(Store, BUF)]);
    for (r, v) in [(1, 0x77), (3, 0x55), (6, 0x66), (7, 0x99)] {
        rig.cpu.set_reg(r, v);
    }
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    let _ = (gate.offered(), gate.seen());
    refused(&rig, CODE + 4, Store, BUF, 4);
    refused(&rig, CODE + 4, Store, BUF, 4);
    assert_eq!(rig.cpu.reg(3), 0x55, "no status was written");
    assert_eq!(gate.offered(), [store(CODE + 4, BUF, 0x77); 2]);
    pass(&rig);
    assert_eq!((rig.cpu.reg(3), word_at(&rig, BUF)), (0, 0x77), "it stored");
    assert_eq!(gate.seen(), [word(Store, CODE + 4, BUF, 0x77)]);
    // The second one fails, and is not offered.
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    assert_eq!(rig.cpu.reg(3), 1);
    assert_eq!(gate.offered(), []);
    // A doubleword is two records, both offered before either is written.
    gate.refuse(&[]);
    let (_, exit) = step_to_exit(&rig);
    assert_eq!(exit, None);
    let _ = gate.offered();
    gate.refuse(&[(Store, BUF + 4)]);
    refused(&rig, CODE + 16, Store, BUF + 4, 4);
    assert_eq!(
        gate.offered(),
        [store(CODE + 16, BUF, 0x66), store(CODE + 16, BUF + 4, 0x99)]
    );
    assert_eq!(word_at(&rig, BUF), 0x77, "the first word was not written");
    pass(&rig);
    assert_eq!(rig.cpu.reg(3), 0);
    assert_eq!(rig.read(BUF, 8), [0x66, 0, 0, 0, 0x99, 0, 0, 0]);
}

/// An operand the core moves in pieces is offered as the record it is
/// reported as, before the first piece moves.
#[test]
fn an_unaligned_access_is_offered_whole() {
    let rig = Rig::a9(&[
        0xe580_1001, // str  r1, [r0, #1]
        0xe590_2001, // ldr  r2, [r0, #1]
    ]);
    let gate = gate_all(&rig, &[(Store, BUF + 1)]);
    rig.cpu.set_reg(1, 0x0403_0201);
    refused(&rig, CODE, Store, BUF + 1, 4);
    assert_eq!(gate.offered(), [storing(CODE, BUF + 1, &[1, 2, 3, 4])]);
    assert_eq!(rig.read(BUF, 8), [0; 8], "no byte of it moved");
    pass(&rig);
    assert_eq!(rig.read(BUF, 8), [0, 1, 2, 3, 4, 0, 0, 0]);
    gate.refuse(&[(Load, BUF + 1)]);
    refused(&rig, CODE + 4, Load, BUF + 1, 4);
    assert_eq!(gate.offered(), [load(CODE + 4, BUF + 1, 4)]);
    assert_eq!(gate.seen().len(), 1, "only the store that was made");
}

/// An extension register is offered as one record of its own width, and
/// the registers of a list all before the first is moved.
#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn an_extension_register_is_offered_whole_and_a_list_before_any_of_it_moves() {
    let s = |k: u32| 0x1000_0000 + k;
    let d = |k: u32| (u64::from(s(2 * k + 1)) << 32) | u64::from(s(2 * k));
    let words = |list: &[u32]| -> Vec<u8> { list.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let rig = Rig::a9(&[
        0xed80_2b02, // vstr  d2, [r0, #8]
        0xed2d_0b04, // vpush {d0, d1}
        0xecbd_0b04, // vpop  {d0, d1}
        0xed90_2b00, // vldr  d2, [r0]
    ]);
    let mut regs = rig.cpu.vfp().unwrap();
    for k in 0..3 {
        regs.set_d(k as u8, d(k));
    }
    rig.cpu.set_vfp(regs);
    // Refused by its second word's address: the record is the doubleword.
    let mut first = WatchSet::new();
    first.watch(AccessKinds::ALL, u64::from(BUF) + 12..u64::from(BUF) + 16);
    first.watch(AccessKinds::ALL, u64::from(STACK) - 8..u64::from(STACK));
    let gate = Arc::new(Gate::default());
    gate.refuse(&[(Store, BUF + 8), (Store, STACK - 8), (Load, STACK - 8)]);
    let watch = AccessWatch::everything(AccessKinds::ALL, gate.clone()).with_before_set(first);
    assert!(rig.cpu.set_access_watch(Some(watch)));
    refused(&rig, CODE, Store, BUF + 8, 8);
    assert_eq!(
        gate.offered(),
        [storing(CODE, BUF + 8, &words(&[s(4), s(5)]))]
    );
    assert_eq!(rig.read(BUF + 8, 8), [0; 8]);
    pass(&rig);
    assert_eq!(rig.read(BUF + 8, 8), words(&[s(4), s(5)]));
    // `VPUSH` refused at its second register: nothing of the list moved,
    // and the stack pointer has not.
    let _ = gate.seen();
    refused(&rig, CODE + 4, Store, STACK - 8, 8);
    assert_eq!(
        gate.offered(),
        [storing(CODE + 4, STACK - 8, &words(&[s(2), s(3)]))],
        "the first register is outside the before-set"
    );
    assert_eq!(gate.seen(), [], "and was not stored");
    assert_eq!(rig.read(STACK - 16, 16), [0; 16]);
    assert_eq!(rig.cpu.reg(13), STACK);
    pass(&rig);
    assert_eq!(rig.cpu.reg(13), STACK - 16);
    assert_eq!(rig.read(STACK - 16, 8), words(&[s(0), s(1)]));
    // `VPOP` the same, with the registers as they were.
    let mut cleared = rig.cpu.vfp().unwrap();
    cleared.set_d(0, 0);
    cleared.set_d(1, 0);
    rig.cpu.set_vfp(cleared);
    refused(&rig, CODE + 8, Load, STACK - 8, 8);
    assert_eq!(rig.cpu.vfp().unwrap().d(0), 0);
    assert_eq!(rig.cpu.reg(13), STACK - 16);
    pass(&rig);
    assert_eq!(rig.cpu.vfp().unwrap().d(1), d(1));
    assert_eq!(rig.cpu.reg(13), STACK);
}

/// A structure store is offered a record a register width of memory, as it
/// is reported, and all of them before a byte moves.
#[cfg(feature = "cpu-arm-aprofile-neon")]
#[test]
fn a_structure_access_is_offered_before_any_of_it_moves() {
    let rig = Rig::new(
        Config::CORTEX_A53_A32_SIMD,
        &[
            0xf400_084f, // vst2.16 {d0, d1}, [r0]
            0xf420_278f, // vld1.32 {d2}, [r0]
        ],
    );
    let mut regs = rig.cpu.vfp().unwrap();
    regs.set_d(0, 0x0706_0504_0302_0100);
    regs.set_d(1, 0x1716_1514_1312_1110);
    rig.cpu.set_vfp(regs);
    let gate = gate_all(&rig, &[(Store, BUF + 8)]);
    refused(&rig, CODE, Store, BUF + 8, 8);
    assert_eq!(
        gate.offered(),
        [
            storing(CODE, BUF, &[0, 1, 0x10, 0x11, 2, 3, 0x12, 0x13]),
            storing(CODE, BUF + 8, &[4, 5, 0x14, 0x15, 6, 7, 0x16, 0x17]),
        ]
    );
    assert_eq!(gate.seen(), []);
    assert_eq!(rig.read(BUF, 16), [0; 16], "nothing moved");
    pass(&rig);
    assert_eq!(gate.seen().len(), 2);
    gate.refuse(&[(Load, BUF)]);
    refused(&rig, CODE + 4, Load, BUF, 8);
    assert_eq!(gate.offered(), [load(CODE + 4, BUF, 8)]);
    assert_eq!(rig.cpu.vfp().unwrap().d(2), 0);
    pass(&rig);
    assert_eq!(rig.cpu.vfp().unwrap().d(2), 0x1312_0302_1110_0100);
}

fn snapshot(cpu: &Arm) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        Device::save(cpu, &mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

#[test]
fn a_pass_needs_no_watch_and_a_reset_or_a_restore_disarms_it() {
    let rig = Rig::a9(&[NOP, NOP, STR_R1, NOP]);
    let plain = snapshot(&rig.cpu);

    // Armed with nothing attached: no watch appears, and it is not state.
    assert!(Device::arm_access_pass(&*rig.cpu, true));
    assert!(rig.cpu.access_pass());
    assert!(rig.cpu.access_watch().is_none());
    assert_eq!(snapshot(&rig.cpu), plain, "never saved");

    // Attaching and detaching a watch leaves it alone.
    let _gate = gate_all(&rig, &[(Store, BUF)]);
    assert!(rig.cpu.access_pass());
    assert!(rig.cpu.set_access_watch(None));
    assert!(rig.cpu.access_pass());
    assert!(rig.cpu.access_watch().is_none());

    // One instruction spends it.
    rig.cpu.step();
    assert!(!rig.cpu.access_pass());
    assert_eq!(rig.cpu.pc(), CODE + 4);

    // A reset disarms it, cold or warm, and leaves the watch.
    let _gate = gate_all(&rig, &[(Store, BUF)]);
    for kind in [ResetKind::Cold, ResetKind::Warm] {
        assert!(rig.cpu.set_access_pass(true));
        Device::reset(&*rig.cpu, kind);
        assert!(!rig.cpu.access_pass(), "{kind:?}");
        assert!(rig.cpu.access_watch().is_some());
        rig.cpu.step();
    }

    // So does a restore.
    assert!(rig.cpu.set_access_pass(true));
    let reader = StateReader::new(&plain).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    Device::load(&*rig.cpu, &mut chunk.reader()).unwrap();
    assert!(!rig.cpu.access_pass());
    rig.cpu.set_reg(0, BUF);
    rig.cpu.set_pc(CODE + 8);
    refused(&rig, CODE + 8, Store, BUF, 4);
}

/// The route a machine-level host takes (`core::exec::observe`, "Stopping
/// before, inside `Device::run`"): the stops, the ticks to each and the
/// guest at the end are the same however the budgets fall, and a pass with
/// one tick is one instruction.
#[test]
fn the_stops_are_the_same_whole_or_a_tick_at_a_time() {
    let program = [
        NOP,
        STR_R1,      // refused
        LDR_4,       // refused
        0xe1e0_20f8, // strd r2, r3, [r0, #8]! ; refused on its second word
        0xe281_1001, // add r1, r1, #1
        STR_R1,      // made, and stopped on after the fact
        NOP,
        B_SELF,
    ];
    let end = CODE + 28;
    let drive = |budget: u64| {
        let rig = Rig::a9(&program);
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
            &*rig.cpu,
            Some(AccessWatch::new(set, gate.clone()).with_before_set(first))
        ));
        rig.cpu.set_reg(1, 0x11);
        rig.cpu.set_reg(3, 0x33);
        let (mut total, mut rounds) = (0u64, 0u32);
        let mut stops = Vec::new();
        while rig.cpu.pc() != end {
            let used = Device::run(&*rig.cpu, Budget::of(budget)).ticks;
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
                assert_eq!(u64::from(rig.cpu.pc()), exit.pc);
                // Refused again for as long as nothing is armed, at no cost.
                let debt = rig.cpu.cycle_debt();
                let again = Device::run(&*rig.cpu, Budget::of(budget)).ticks;
                total += again;
                assert_eq!(rig.cpu.take_access_stop(), Some(exit));
                assert_eq!(again + rig.cpu.cycle_debt(), debt, "only what was owed");
                assert!(Device::arm_access_pass(&*rig.cpu, true));
                // A pass and one tick is one instruction.
                loop {
                    let debt = rig.cpu.cycle_debt();
                    let used = Device::run(&*rig.cpu, Budget::of(1)).ticks;
                    total += used;
                    if !rig.cpu.access_pass() {
                        break;
                    }
                    assert!(used == 1 && debt > 0, "only a debt delays it");
                }
                assert_eq!(
                    u64::from(rig.cpu.pc()),
                    exit.pc + u64::from(exit.len),
                    "exactly the one"
                );
                if let Some(exit) = rig.cpu.take_access_stop() {
                    let at = total + rig.cpu.cycle_debt();
                    stops.push((exit.reason, exit.pc, exit.address, exit.access, at));
                }
            }
        }
        (stops, rig.cpu.regs(), rig.read(BUF, 32))
    };
    let whole = drive(10_000);
    let reasons: Vec<_> = whole.0.iter().map(|s| (s.0, s.1, s.2, s.3)).collect();
    let at =
        |reason, pc: u32, address: u32, access| (reason, u64::from(pc), u64::from(address), access);
    assert_eq!(
        reasons,
        [
            at(ExitReason::WATCH_BEFORE, CODE + 4, BUF, Access::Write),
            at(ExitReason::WATCH_BEFORE, CODE + 8, BUF + 4, Access::Read),
            at(ExitReason::WATCH_BEFORE, CODE + 12, BUF + 12, Access::Write),
            // Let through, its first store is one the observer stops on.
            at(ExitReason::WATCH, CODE + 12, BUF + 8, Access::Write),
            at(ExitReason::WATCH, CODE + 20, BUF + 8, Access::Write),
        ]
    );
    for budget in [1, 2, 3, 5, 7] {
        assert_eq!(drive(budget), whole, "a budget of {budget}");
    }
}

/// [`Rig::a9`] in Supervisor mode with `program` behind a prologue that
/// turns the MMU on over a table of two sections: the first megabyte,
/// where everything is, mapped onto itself, and the megabyte at
/// `0x0010_0000` mapped onto it too. Translations are kept a kibibyte at
/// a time, so every new page the program touches is a walk.
fn paged(program: &[u32]) -> Rig {
    const TABLE: u32 = 0x4000;
    let mut code = vec![
        0xee02_4f10, // mcr p15, 0, r4, c2, c0, 0   TTBR0
        0xee03_5f10, // mcr p15, 0, r5, c3, c0, 0   DACR
        0xee01_6f10, // mcr p15, 0, r6, c1, c0, 0   SCTLR: MMU on
        0xeaff_ffff, // b   . + 4                   the first translated fetch
    ];
    code.extend_from_slice(program);
    let rig = Rig::a9(&[]);
    for (i, word) in code.iter().enumerate() {
        rig.ram
            .write_at(u64::from(CODE) - 16 + 4 * i as u64, &word.to_le_bytes())
            .unwrap();
    }
    let section = (3u32 << 10) | 0b10;
    for index in 0..2u32 {
        rig.ram
            .write_at(u64::from(TABLE + 4 * index), &section.to_le_bytes())
            .unwrap();
    }
    rig.cpu.set_cpsr((rig.cpu.cpsr() & !0x1f) | 0x13);
    rig.cpu.set_reg(13, STACK);
    let sctlr = rig.cpu.cp15v7().expect("a Cortex-A9 has its CP15").sctlr();
    for (r, v) in [(4, TABLE), (5, 3), (6, sctlr | 1)] {
        rig.cpu.set_reg(r, v);
    }
    rig.cpu.set_pc(CODE - 16);
    for _ in 0..4 {
        rig.cpu.step();
    }
    assert_eq!(rig.cpu.pc(), CODE);
    assert!(rig.cpu.cp15v7().unwrap().mmu_enabled());
    rig
}

/// Lets the first `allow` accesses it is offered through and refuses the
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
        assert!(access.can_refuse(), "nothing here is a delivery");
        if self.offered.fetch_add(1, Relaxed) < self.allow.load(Relaxed) {
            return Verdict::Continue;
        }
        self.refused.fetch_add(1, Relaxed);
        Verdict::Stop
    }
}

/// Run `steps` instructions on two cores `build` makes, one watched by
/// nobody and one refused each access of each instruction in turn — the
/// first, then with that one let through the second, and so on until the
/// instruction completes — and check that every refusal costs nothing and
/// leaves the registers alone, and that after each instruction the two
/// agree on everything the guest can see: registers, cycles, memory.
/// Returns how many accesses were refused.
fn agree(name: &str, build: &dyn Fn() -> Rig, steps: u32) -> u32 {
    let (plain, gated) = (build(), build());
    let nth = Arc::new(Nth::default());
    let watch = AccessWatch::new(WatchSet::new(), nth.clone())
        .with_before_set(WatchSet::everything(AccessKinds::ALL));
    assert!(gated.cpu.set_access_watch(Some(watch)));
    let outcome = |rig: &Rig| {
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        let vfp = rig.cpu.vfp();
        #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
        let vfp = ();
        (
            rig.cpu.regs(),
            rig.cpu.cycles(),
            rig.read(0, RAM as usize),
            vfp,
        )
    };
    for step in 0..steps {
        let used = plain.cpu.step();
        let mut allow = 0;
        let got = loop {
            nth.allow.store(allow, Relaxed);
            nth.offered.store(0, Relaxed);
            let before = (gated.cpu.regs(), gated.cpu.cycles());
            let (got, exit) = step_to_exit(&gated);
            let Some(refusal) = exit else {
                break got;
            };
            assert_eq!(refusal.reason, ExitReason::WATCH_BEFORE, "{name}");
            assert_eq!(
                (gated.cpu.regs(), gated.cpu.cycles()),
                before,
                "{name}: step {step}, refused at {:#x}",
                refusal.address
            );
            allow += 1;
            assert!(allow < 64, "{name}: step {step} never completes");
        };
        assert_eq!(got, used, "{name}: step {step}");
        assert_eq!(outcome(&gated), outcome(&plain), "{name}: step {step}");
    }
    // And the pass lets a whole instruction through, whatever it does.
    nth.allow.store(0, Relaxed);
    assert!(gated.cpu.set_access_pass(true));
    let (used, exit) = step_to_exit(&gated);
    assert_eq!((used, exit), (plain.cpu.step(), None), "{name}");
    assert_eq!(outcome(&gated), outcome(&plain), "{name}: passed");
    nth.refused.load(Relaxed)
}

/// Every access is a place an instruction can be abandoned and run again
/// from, on every part, in both instruction sets, and with the MMU on —
/// where a refused instruction's table walks are taken back with it, so
/// that it is charged for them when it runs.
#[test]
fn every_access_refused_in_turn_changes_nothing_the_guest_can_see() {
    let busy = |cfg: Config| {
        move || {
            let rig = Rig::new(cfg, &BUSY);
            rig.cpu.set_reg(1, 0x1234_5678);
            rig
        }
    };
    for cfg in [Config::CORTEX_A9, Config::ARM926EJS, Config::ARM1176JZFS] {
        let refused = agree("busy", &busy(cfg), 60);
        assert!(refused > 60, "{cfg:?}: {refused}");
    }
    // With the MMU on, over fresh pages: `r0` walks a kibibyte a round.
    let mut paged_busy = BUSY;
    paged_busy[7] = 0xe280_0b01; // add r0, r0, #1024
    let refused = agree(
        "paged",
        &|| {
            let rig = paged(&paged_busy);
            rig.cpu.set_reg(0, 0x0010_0000 + BUF);
            rig.cpu.set_reg(1, 0x1234_5678);
            rig
        },
        60,
    );
    assert!(refused > 60, "{refused}");
    // The forms that move more than one thing, and the exclusives.
    let refused = agree(
        "forms",
        &|| {
            let rig = Rig::a9(&[
                0xe8a0_000e, // stmia  r0!, {r1, r2, r3}
                0xe930_0070, // ldmdb  r0!, {r4, r5, r6}
                0xe1e0_20f8, // strd   r2, r3, [r0, #8]!
                0xe0c0_60d8, // ldrd   r6, r7, [r0], #8
                0xe100_2091, // swp    r2, r1, [r0]
                0xe190_2f9f, // ldrex  r2, [r0]
                0xe180_3f91, // strex  r3, r1, [r0]
                0xe1b0_4f9f, // ldrexd r4, r5, [r0]
                0xe1a0_3f96, // strexd r3, r6, r7, [r0]
                0xe5b0_1003, // ldr    r1, [r0, #3]!
                0xe4c0_1004, // strb   r1, [r0], #4
                0xe92d_4030, // push   {r4, r5, lr}
                0xe8bd_8030, // pop    {r4, r5, pc}
            ]);
            for (r, v) in [(1, 0x11), (2, 0x22), (3, 0x33)] {
                rig.cpu.set_reg(r, v);
            }
            rig.cpu.set_reg(14, CODE);
            rig
        },
        20,
    );
    assert!(refused >= 24, "{refused}");
    let refused = agree(
        "thumb",
        &|| {
            let rig = Rig::thumb(&[
                0xb530, // push {r4, r5, lr}
                0x6001, // str  r1, [r0]
                0x6802, // ldr  r2, [r0]
                0xe9e0, 0x1202, // strd r1, r2, [r0, #8]!
                0xe8f0, 0x3402, // ldrd r3, r4, [r0], #8
                0xc80e, // ldmia r0!, {r1, r2, r3}
                0xe8d0, 0x1f4f, // ldrexb r1, [r0]
                0xe8c0, 0x2f43, // strexb r3, r2, [r0]
                0xbd30, // pop  {r4, r5, pc}
            ]);
            rig.cpu.set_reg(1, 0x11);
            rig.cpu.set_reg(14, CODE | 1);
            rig
        },
        18,
    );
    assert!(refused >= 14, "{refused}");
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn every_extension_register_access_refused_in_turn_changes_nothing() {
    let refused = agree(
        "vfp",
        &|| {
            let rig = Rig::a9(&[
                0xed80_2b02, // vstr  d2, [r0, #8]
                0xed2d_0b04, // vpush {d0, d1}
                0xed2d_0a03, // vpush {s0, s1, s2}
                0xecbd_0a03, // vpop  {s0, s1, s2}
                0xecbd_0b04, // vpop  {d0, d1}
                0xed90_2b00, // vldr  d2, [r0]
                0xedc0_0a00, // vstr  s1, [r0]
                0xecb0_0b04, // vldmia r0!, {d0, d1}
            ]);
            let mut regs = rig.cpu.vfp().unwrap();
            for k in 0..3 {
                regs.set_d(k, 0x1111_0000_2222_0000 + u64::from(k));
            }
            rig.cpu.set_vfp(regs);
            rig
        },
        8,
    );
    assert!(refused >= 13, "{refused}");
    #[cfg(feature = "cpu-arm-aprofile-neon")]
    {
        let refused = agree(
            "neon",
            &|| {
                let rig = Rig::new(
                    Config::CORTEX_A53_A32_SIMD,
                    &[
                        0xf400_0a0f, // vst1.8  {d0, d1}, [r0]
                        0xf420_278f, // vld1.32 {d2}, [r0]
                        0xf400_084f, // vst2.16 {d0, d1}, [r0]
                        0xf480_088f, // vst1.32 {d0[1]}, [r0]
                        0xf4a0_3c4f, // vld1.16 {d3[]}, [r0]
                    ],
                );
                let mut regs = rig.cpu.vfp().unwrap();
                regs.set_d(0, 0x0706_0504_0302_0100);
                regs.set_d(1, 0x1716_1514_1312_1110);
                rig.cpu.set_vfp(regs);
                rig
            },
            5,
        );
        assert!(refused >= 7, "{refused}");
    }
}

/// A translating engine interprets while a watch is attached or a pass is
/// armed, so it refuses what the interpreter refuses and ends where it
/// ends.
#[cfg(all(feature = "cpu-arm-aprofile-lift", feature = "jit"))]
#[test]
fn every_engine_refuses_what_the_interpreter_does() {
    let run = |engine: Engine| {
        let mut rig = Rig::a9(&BUSY);
        let cpu = Arc::try_unwrap(rig.cpu)
            .expect("the rig holds the only reference")
            .with_engine(engine);
        rig.cpu = Arc::new(cpu);
        rig.cpu.set_reg(1, 0x1234_5678);
        // Warm the translator before the watch arrives.
        for _ in 0..4 {
            let _ = rig.cpu.run_budget(200);
        }
        assert_eq!(rig.cpu.refusable_accesses(), AccessKinds::ALL);
        // The next unaligned store, wherever in the loop the warming left
        // the core: this round's or the next one's.
        let at = rig.cpu.reg(0);
        let gate = gate_all(&rig, &[(Store, at + 5), (Store, at + 9)]);
        let mut stops = Vec::new();
        for _ in 0..6 {
            let run = rig.cpu.run_to_exit_ticks(10_000);
            let exit = run.exit.expect("the unaligned store is refused");
            stops.push((exit.reason, exit.pc, exit.address, run.consumed.ticks));
            gate.refuse(&[(Store, rig.cpu.reg(0) + 9)]);
            // The pass runs its one instruction under any engine.
            assert!(rig.cpu.set_access_pass(true));
            let _ = rig.cpu.run_budget(1);
            assert!(!rig.cpu.access_pass());
        }
        assert!(rig.cpu.set_access_watch(None));
        for _ in 0..4 {
            let _ = rig.cpu.run_budget(200);
        }
        (stops, gate.offered().len(), outcome(&rig))
    };
    let want = run(Engine::Interp);
    assert_eq!(want.0.len(), 6);
    assert!(
        want.0
            .iter()
            .all(|stop| stop.0 == ExitReason::WATCH_BEFORE && stop.1 == u64::from(CODE + 16))
    );
    for engine in [Engine::Jit, Engine::JitHost] {
        assert_eq!(run(engine), want, "{engine:?}");
    }
}
