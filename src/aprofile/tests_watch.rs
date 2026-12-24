//! The access observer (`core::exec::observe`) on the AArch32 A profile:
//! what a record is for each kind of access, in ARM and Thumb state, and how
//! the core stops. Encodings were assembled with `llvm-mc -triple=armv7a`.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::Device;
use rsemu_core::exec::observe::{
    AccessKinds, AccessLog, AccessObserver, AccessWatch, MemAccess, MemAccessKind, Verdict,
    WatchSet,
};
use rsemu_core::exec::{Access, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sched::Budget;
use rsemu_core::space::{AddressSpace, RamStore, Region};

use super::*;
use MemAccessKind::{Load, Store};

mod before;

const RAM: u64 = 0x2_0000;
const CODE: u32 = 0x1000;
const BUF: u32 = 0x8000;
const STACK: u32 = 0x1_f000;
/// Nothing is mapped here: an access is an external abort.
const HOLE: u32 = 0x7000_0000;

const NOP: u32 = 0xe320_f000;
const B_SELF: u32 = 0xeaff_fffe;
const STR_R1: u32 = 0xe580_1000; // str r1, [r0]
const LDR_R2: u32 = 0xe590_2000; // ldr r2, [r0]

struct Rig {
    cpu: Arc<Arm>,
    ram: Arc<RamStore>,
}

impl Rig {
    /// `cfg` on 128 KiB of RAM at zero, in user mode the way a kernel leaves
    /// it, with `program` at [`CODE`], `r0` at [`BUF`] and nothing watched.
    fn new(cfg: Config, program: &[u32]) -> Rig {
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("cpu", 32);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("ram maps");
        let cpu = Arc::new(Arm::new(cfg));
        cpu.attach_space(Arc::new(space));
        for (i, word) in program.iter().enumerate() {
            ram.write_at(u64::from(CODE) + 4 * i as u64, &word.to_le_bytes())
                .unwrap();
        }
        cpu.enter_user_mode();
        cpu.set_pc(CODE);
        cpu.set_reg(13, STACK);
        cpu.set_reg(0, BUF);
        Rig { cpu, ram }
    }

    fn a9(program: &[u32]) -> Rig {
        Rig::new(Config::CORTEX_A9, program)
    }

    /// The same in Thumb state, with `halves` at [`CODE`].
    fn thumb(halves: &[u16]) -> Rig {
        let rig = Rig::a9(&[]);
        for (i, half) in halves.iter().enumerate() {
            rig.ram
                .write_at(u64::from(CODE) + 2 * i as u64, &half.to_le_bytes())
                .unwrap();
        }
        rig.cpu.set_cpsr(rig.cpu.cpsr() | psr::T);
        rig
    }

    fn watch_all(&self) -> Arc<AccessLog> {
        let log = Arc::new(AccessLog::new());
        assert!(
            self.cpu
                .set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone())))
        );
        log
    }

    fn steps(&self, log: &AccessLog, n: usize) -> Vec<MemAccess> {
        for _ in 0..n {
            self.cpu.step();
        }
        log.take()
    }

    fn read(&self, at: u32, len: usize) -> Vec<u8> {
        (0..len)
            .map(|k| self.ram.read_u8(u64::from(at) + k as u64).unwrap())
            .collect()
    }
}

/// The record this core makes with the MMU off: physical is the address.
fn rec(kind: MemAccessKind, pc: u32, address: u32, bytes: &[u8]) -> MemAccess {
    MemAccess::new(kind, u64::from(pc), u64::from(address), bytes).with_physical(u64::from(address))
}

fn word(kind: MemAccessKind, pc: u32, address: u32, value: u32) -> MemAccess {
    rec(kind, pc, address, &value.to_le_bytes())
}

#[test]
fn a_core_says_what_it_can_observe_and_keeps_what_it_is_given() {
    let rig = Rig::a9(&[NOP]);
    assert_eq!(rig.cpu.observable_accesses(), AccessKinds::ALL);
    assert_eq!(Device::access_watch_kinds(&*rig.cpu), AccessKinds::ALL);
    assert!(rig.cpu.access_watch().is_none());
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x800u64..0x810);
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(set.clone(), log.clone())))
    );
    assert_eq!(rig.cpu.access_watch().unwrap().set(), &set);
    Device::reset(&*rig.cpu, rsemu_core::device::ResetKind::Cold);
    assert!(
        rig.cpu.access_watch().is_some(),
        "a reset leaves it attached"
    );
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(WatchSet::new(), log)))
    );
    assert!(rig.cpu.access_watch().is_none(), "an empty set is no watch");
    assert!(rig.cpu.set_access_watch(None));
}

#[test]
fn scalar_loads_and_stores_are_reported_at_their_own_width() {
    let rig = Rig::a9(&[
        STR_R1,      // str   r1, [r0]
        LDR_R2,      // ldr   r2, [r0]
        0xe5c0_1001, // strb  r1, [r0, #1]
        0xe1d0_20b2, // ldrh  r2, [r0, #2]
        0xe1d0_30d0, // ldrsb r3, [r0]
        0xe59f_2004, // ldr   r2, [pc, #4]
        NOP,
        NOP,
        0x1234_5678,
    ]);
    let log = rig.watch_all();
    rig.cpu.set_reg(1, 0x8899_aabb);
    assert_eq!(
        rig.steps(&log, 6),
        [
            rec(Store, CODE, BUF, &[0xbb, 0xaa, 0x99, 0x88]),
            rec(Load, CODE + 4, BUF, &[0xbb, 0xaa, 0x99, 0x88]),
            rec(Store, CODE + 8, BUF + 1, &[0xbb]),
            rec(Load, CODE + 12, BUF + 2, &[0x99, 0x88]),
            rec(Load, CODE + 16, BUF, &[0xbb]),
            word(Load, CODE + 20, CODE + 32, 0x1234_5678),
        ]
    );
    assert_eq!(
        rig.cpu.reg(3),
        0xffff_ffbb,
        "the bytes are before extension"
    );
}

#[test]
fn a_multiple_transfer_is_a_record_a_register() {
    let rig = Rig::a9(&[
        0xe92d_4030, // push  {r4, r5, lr}
        0xe1c0_20f8, // strd  r2, r3, [r0, #8]
        0xe1c0_60d8, // ldrd  r6, r7, [r0, #8]
        0xe8a0_000e, // stmia r0!, {r1, r2, r3}
        0xe910_0070, // ldmdb r0, {r4, r5, r6}
        0xe100_2091, // swp   r2, r1, [r0]
        0xe8bd_4030, // pop   {r4, r5, lr}
    ]);
    let log = rig.watch_all();
    for (r, v) in [(1, 0x11), (2, 0x22), (3, 0x33), (4, 0x44), (5, 0x55)] {
        rig.cpu.set_reg(r, v);
    }
    rig.cpu.set_reg(14, 0x66);
    let sp = STACK - 12;
    assert_eq!(
        rig.steps(&log, 1),
        [
            word(Store, CODE, sp, 0x44),
            word(Store, CODE, sp + 4, 0x55),
            word(Store, CODE, sp + 8, 0x66),
        ]
    );
    assert_eq!(
        rig.steps(&log, 2),
        [
            word(Store, CODE + 4, BUF + 8, 0x22),
            word(Store, CODE + 4, BUF + 12, 0x33),
            word(Load, CODE + 8, BUF + 8, 0x22),
            word(Load, CODE + 8, BUF + 12, 0x33),
        ]
    );
    assert_eq!(
        rig.steps(&log, 2),
        [
            word(Store, CODE + 12, BUF, 0x11),
            word(Store, CODE + 12, BUF + 4, 0x22),
            word(Store, CODE + 12, BUF + 8, 0x33),
            word(Load, CODE + 16, BUF, 0x11),
            word(Load, CODE + 16, BUF + 4, 0x22),
            word(Load, CODE + 16, BUF + 8, 0x33),
        ]
    );
    // `r0` is now `BUF + 12`, which still holds the `strd`'s second word.
    assert_eq!(
        rig.steps(&log, 1),
        [
            word(Load, CODE + 20, BUF + 12, 0x33),
            word(Store, CODE + 20, BUF + 12, 0x11),
        ],
        "a swap is its load and then its store"
    );
    assert_eq!(
        rig.steps(&log, 1),
        [
            word(Load, CODE + 24, sp, 0x44),
            word(Load, CODE + 24, sp + 4, 0x55),
            word(Load, CODE + 24, sp + 8, 0x66),
        ]
    );
}

#[test]
fn an_unaligned_access_is_one_record_on_a_part_that_makes_one() {
    let program = [
        0xe580_1001, // str  r1, [r0, #1]
        0xe590_2001, // ldr  r2, [r0, #1]
        0xe1c0_10b3, // strh r1, [r0, #3]
    ];
    let rig = Rig::a9(&program);
    let log = rig.watch_all();
    rig.cpu.set_reg(1, 0x0403_0201);
    assert_eq!(
        rig.steps(&log, 3),
        [
            rec(Store, CODE, BUF + 1, &[1, 2, 3, 4]),
            rec(Load, CODE + 4, BUF + 1, &[1, 2, 3, 4]),
            rec(Store, CODE + 8, BUF + 3, &[1, 2]),
        ]
    );

    // An ARMv5 part issues the access at the address rounded down, and that
    // is the access there was: the load's rotation happens in the register.
    let rig = Rig::new(Config::ARM926EJS, &program);
    let log = rig.watch_all();
    rig.cpu.set_reg(1, 0x0403_0201);
    assert_eq!(
        rig.steps(&log, 2),
        [
            rec(Store, CODE, BUF, &[1, 2, 3, 4]),
            rec(Load, CODE + 4, BUF, &[1, 2, 3, 4]),
        ]
    );
    assert_eq!(rig.cpu.reg(2), 0x0104_0302);
}

#[test]
fn a_store_exclusive_reports_only_when_it_stores() {
    let rig = Rig::a9(&[
        0xe190_2f9f, // ldrex  r2, [r0]
        0xe180_3f91, // strex  r3, r1, [r0]
        0xe180_3f91, // strex  r3, r1, [r0]   ; the monitor is open
        0xe1b0_4f9f, // ldrexd r4, r5, [r0]
        0xe1a0_3f96, // strexd r3, r6, r7, [r0]
    ]);
    let log = rig.watch_all();
    rig.cpu.set_reg(1, 0x77);
    rig.cpu.set_reg(6, 0x66);
    rig.cpu.set_reg(7, 0x99);
    assert_eq!(
        rig.steps(&log, 3),
        [word(Load, CODE, BUF, 0), word(Store, CODE + 4, BUF, 0x77)]
    );
    assert_eq!(rig.cpu.reg(3), 1, "the second one failed");
    assert_eq!(
        rig.steps(&log, 2),
        [
            word(Load, CODE + 12, BUF, 0x77),
            word(Load, CODE + 12, BUF + 4, 0),
            word(Store, CODE + 16, BUF, 0x66),
            word(Store, CODE + 16, BUF + 4, 0x99),
        ]
    );
    assert_eq!(rig.cpu.reg(3), 0);
    assert_eq!(rig.read(BUF, 8), [0x66, 0, 0, 0, 0x99, 0, 0, 0]);
}

#[test]
fn thumb_state_reports_the_same_way() {
    let rig = Rig::thumb(&[
        0xb530, // push {r4, r5, lr}
        0x6001, // str  r1, [r0]
        0x6802, // ldr  r2, [r0]
        0xe9c0, 0x1202, // strd r1, r2, [r0, #8]
    ]);
    let log = rig.watch_all();
    for (r, v) in [(1, 0x11), (4, 0x44), (5, 0x55), (14, 0x66)] {
        rig.cpu.set_reg(r, v);
    }
    let sp = STACK - 12;
    assert_eq!(
        rig.steps(&log, 4),
        [
            word(Store, CODE, sp, 0x44),
            word(Store, CODE, sp + 4, 0x55),
            word(Store, CODE, sp + 8, 0x66),
            word(Store, CODE + 2, BUF, 0x11),
            word(Load, CODE + 4, BUF, 0x11),
            word(Store, CODE + 6, BUF + 8, 0x11),
            word(Store, CODE + 6, BUF + 12, 0x11),
        ]
    );
}

#[test]
fn a_store_that_faults_is_not_reported_and_only_the_armed_ranges_are() {
    let rig = Rig::a9(&[STR_R1, LDR_R2, B_SELF]);
    let log = rig.watch_all();
    rig.cpu.set_reg(0, HOLE);
    rig.cpu.set_exit_mask(ExitMask::USER);
    let exit = rig.cpu.run_to_exit_ticks(100).exit;
    assert_eq!(exit.unwrap().reason, ExitReason::FAULT);
    rig.cpu.set_pc(CODE + 4);
    let exit = rig.cpu.run_to_exit_ticks(100).exit;
    assert_eq!(exit.unwrap().reason, ExitReason::FAULT);
    assert!(log.is_empty());

    let rig = Rig::a9(&[
        0xe5c0_1000, // strb r1, [r0]
        0xe580_1008, // str  r1, [r0, #8]
        0xe580_1006, // str  r1, [r0, #6]   ; overlaps the armed range
        0xe590_2008, // ldr  r2, [r0, #8]
        0xe580_1010, // str  r1, [r0, #16]
    ]);
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, u64::from(BUF) + 8..u64::from(BUF) + 16);
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(set, log.clone())))
    );
    rig.cpu.set_reg(1, 0x0403_0201);
    assert_eq!(
        rig.steps(&log, 5),
        [
            word(Store, CODE + 4, BUF + 8, 0x0403_0201),
            word(Store, CODE + 8, BUF + 6, 0x0403_0201),
        ]
    );
}

#[test]
fn a_big_endian_data_order_reports_the_bytes_memory_holds() {
    // `SETEND BE` (A8.8.159), then a word store and a halfword load.
    let rig = Rig::a9(&[0xf101_0200, STR_R1, 0xe1d0_20b2]);
    let log = rig.watch_all();
    rig.cpu.set_reg(1, 0x1122_3344);
    assert_eq!(
        rig.steps(&log, 3),
        [
            rec(Store, CODE + 4, BUF, &[0x11, 0x22, 0x33, 0x44]),
            rec(Load, CODE + 8, BUF + 2, &[0x33, 0x44]),
        ]
    );
    assert_eq!(rig.read(BUF, 4), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(rig.cpu.reg(2), 0x3344);
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn an_extension_register_is_one_record_of_its_own_width() {
    let s = |k: u32| 0x1000_0000 + k;
    let d = |k: u32| (u64::from(s(2 * k + 1)) << 32) | u64::from(s(2 * k));
    let words = |list: &[u32]| -> Vec<u8> { list.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let rig = Rig::a9(&[
        0xed2d_0b04, // vpush {d0, d1}
        0xecbd_0b04, // vpop  {d0, d1}
        0xed2d_0a03, // vpush {s0, s1, s2}
        0xed80_2b02, // vstr  d2, [r0, #8]
        0xed90_2b00, // vldr  d2, [r0]
        0xedc0_0a00, // vstr  s1, [r0]
    ]);
    let mut regs = rig.cpu.vfp().unwrap();
    for k in 0..3 {
        regs.set_d(k as u8, d(k));
    }
    rig.cpu.set_vfp(regs);
    let log = rig.watch_all();
    assert_eq!(
        rig.steps(&log, 6),
        [
            rec(Store, CODE, STACK - 16, &words(&[s(0), s(1)])),
            rec(Store, CODE, STACK - 8, &words(&[s(2), s(3)])),
            rec(Load, CODE + 4, STACK - 16, &words(&[s(0), s(1)])),
            rec(Load, CODE + 4, STACK - 8, &words(&[s(2), s(3)])),
            rec(Store, CODE + 8, STACK - 12, &words(&[s(0)])),
            rec(Store, CODE + 8, STACK - 8, &words(&[s(1)])),
            rec(Store, CODE + 8, STACK - 4, &words(&[s(2)])),
            rec(Store, CODE + 12, BUF + 8, &words(&[s(4), s(5)])),
            rec(Load, CODE + 16, BUF, &[0; 8]),
            rec(Store, CODE + 20, BUF, &words(&[s(1)])),
        ]
    );
}

#[cfg(feature = "cpu-arm-aprofile-neon")]
#[test]
fn a_structure_access_is_a_record_a_register_width_of_memory() {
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
    let log = rig.watch_all();
    let d0 = [0, 1, 2, 3, 4, 5, 6, 7];
    let d1 = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17];
    assert_eq!(
        rig.steps(&log, 2),
        [
            rec(Store, CODE, BUF, &d0),
            rec(Store, CODE, BUF + 8, &d1),
            rec(Load, CODE + 4, BUF, &d0),
        ]
    );
    // The interleaving form: eight bytes of memory at a time, which is
    // elements of both registers in turn.
    assert_eq!(
        rig.steps(&log, 1),
        [
            rec(Store, CODE + 8, BUF, &[0, 1, 0x10, 0x11, 2, 3, 0x12, 0x13]),
            rec(
                Store,
                CODE + 8,
                BUF + 8,
                &[4, 5, 0x14, 0x15, 6, 7, 0x16, 0x17]
            ),
        ]
    );
    // The single-lane and replicating forms are a record an element.
    assert_eq!(
        rig.steps(&log, 2),
        [
            rec(Store, CODE + 12, BUF, &[4, 5, 6, 7]),
            rec(Load, CODE + 16, BUF, &[4, 5]),
        ]
    );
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

#[test]
fn an_observer_that_asks_stops_the_core_after_the_instruction() {
    let rig = Rig::a9(&[
        LDR_R2,
        0xe92d_4030, // push {r4, r5, lr}
        NOP,
        0xe8a0_000e, // stmia r0!, {r1, r2, r3} ; aborts on its second word
        NOP,
        B_SELF,
    ]);
    let stopper = Arc::new(StopOnStore::default());
    assert!(rig.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::ALL,
        stopper.clone()
    ))));
    // No exit is armed: a watch exit does not ask the mask.
    assert_eq!(rig.cpu.exit_mask(), ExitMask::NONE);

    let run = rig.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("the push stopped the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (u64::from(CODE + 4), 4));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (u64::from(STACK - 12), Access::Write, 4),
        "the first access that asked, and its width"
    );
    assert_eq!(rig.cpu.pc(), CODE + 8, "the instruction is complete");
    assert_eq!(rig.cpu.reg(13), STACK - 12, "and so is its writeback");
    assert_eq!(stopper.log.take().len(), 4, "the load and all three words");

    // An instruction that aborts after its first store leaves as the fault,
    // with the base register as it was, and the stop is dropped rather than
    // kept for the next instruction.
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_reg(0, RAM as u32 - 4);
    let run = rig.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("a fault");
    assert_eq!(
        (exit.reason, exit.pc),
        (ExitReason::FAULT, u64::from(CODE + 12))
    );
    assert_eq!(rig.cpu.reg(0), RAM as u32 - 4);
    assert_eq!(stopper.log.take().len(), 1, "the word that was written");
    rig.cpu.set_pc(CODE + 16);
    let exit = rig.cpu.run_to_exit_ticks(100).exit;
    assert_eq!(
        exit, None,
        "nothing is owed for an instruction that faulted"
    );
}

/// The route a machine-level host takes (`core::exec::observe`, "Stopping a
/// core the machine runs").
#[test]
fn a_core_the_machine_runs_stops_on_the_instruction_and_keeps_the_exit() {
    let program = [
        NOP,
        LDR_R2,
        0xe1c0_20f8, // strd r2, r3, [r0, #8]
        NOP,
        NOP,
        STR_R1,
        NOP,
        NOP,
        B_SELF,
    ];
    let mut totals = Vec::new();
    for budget in [10_000u64, 1, 2, 3, 5, 7] {
        let rig = Rig::a9(&program);
        let stopper = Arc::new(StopOnStore::default());
        assert!(Device::attach_access_watch(
            &*rig.cpu,
            Some(AccessWatch::everything(AccessKinds::ALL, stopper.clone()))
        ));
        assert!(rig.cpu.access_watch().is_some(), "the same seam");
        assert_eq!(rig.cpu.take_access_stop(), None, "nothing has stopped");

        let run_to_stop = |total: &mut u64| loop {
            let used = Device::run(&*rig.cpu, Budget::of(budget)).ticks;
            assert!(used <= budget, "never over the budget");
            *total += used;
            if let Some(exit) = rig.cpu.take_access_stop() {
                return exit;
            }
            assert!(*total < 1000, "the core ran past the store");
        };
        let mut total = 0;
        let exit = run_to_stop(&mut total);
        assert_eq!(exit.reason, ExitReason::WATCH);
        assert_eq!((exit.pc, exit.len), (u64::from(CODE + 8), 4));
        assert_eq!(
            (exit.address, exit.access, exit.detail),
            (u64::from(BUF + 8), Access::Write, 4)
        );
        assert_eq!(
            rig.cpu.pc(),
            CODE + 12,
            "complete, and nothing after it ran"
        );
        assert_eq!(rig.cpu.take_access_stop(), None, "handed out once");
        assert_eq!(stopper.log.take().len(), 3, "the load and both stores");
        let first = total + rig.cpu.cycle_debt();

        // Not a halt: the next call carries on, and stops when asked again.
        let exit = run_to_stop(&mut total);
        assert_eq!(
            (exit.reason, exit.pc),
            (ExitReason::WATCH, u64::from(CODE + 20))
        );
        assert_eq!(rig.cpu.pc(), CODE + 24);
        totals.push((first, total + rig.cpu.cycle_debt()));

        // Detaching leaves the core an ordinary one that runs its budget
        // out.
        assert!(Device::attach_access_watch(&*rig.cpu, None));
        rig.cpu.set_pc(CODE);
        let debt = rig.cpu.cycle_debt();
        assert_eq!(
            Device::run(&*rig.cpu, Budget::of(64 + debt)).ticks,
            64 + debt
        );
        assert_eq!(rig.cpu.take_access_stop(), None);
    }
    assert!(
        totals.iter().all(|t| *t == totals[0]),
        "the ticks to each stop depend on the budgets: {totals:?}"
    );
}

/// A guest that loads, stores, pushes, pops and transfers blocks, forever.
const BUSY: [u32; 10] = [
    STR_R1,      // 1000: str   r1, [r0]
    LDR_R2,      // 1004: ldr   r2, [r0]
    0xe282_2001, // 1008: add   r2, r2, #1
    0xe92d_4006, // 100c: push  {r1, r2, lr}
    0xe580_2005, // 1010: str   r2, [r0, #5]
    0xe1c0_40d0, // 1014: ldrd  r4, r5, [r0]
    0xe8bd_4006, // 1018: pop   {r1, r2, lr}
    0xe280_0004, // 101c: add   r0, r0, #4
    0xe081_1004, // 1020: add   r1, r1, r4
    0xeaff_fff5, // 1024: b     1000
];

fn outcome(rig: &Rig) -> (Regs, u64, Vec<u8>) {
    (rig.cpu.regs(), rig.cpu.cycles(), rig.read(BUF, 0x400))
}

#[test]
fn a_watch_changes_nothing_the_guest_can_see() {
    let plain = Rig::a9(&BUSY);
    let watched = Rig::a9(&BUSY);
    plain.cpu.set_reg(1, 0x1234_5678);
    watched.cpu.set_reg(1, 0x1234_5678);
    let log = watched.watch_all();
    for round in 0..40 {
        assert_eq!(plain.cpu.run_budget(37), watched.cpu.run_budget(37));
        assert_eq!(outcome(&plain), outcome(&watched), "round {round}");
    }
    assert!(log.len() > 100, "and it was watching: {}", log.len());
}

#[cfg(all(feature = "cpu-arm-aprofile-lift", feature = "jit"))]
#[test]
fn every_engine_reports_the_interpreters_records_in_its_order() {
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
        let log = rig.watch_all();
        for _ in 0..10 {
            let _ = rig.cpu.run_budget(200);
        }
        assert!(rig.cpu.set_access_watch(None));
        for _ in 0..4 {
            let _ = rig.cpu.run_budget(200);
        }
        (log.take(), outcome(&rig))
    };
    let want = run(Engine::Interp);
    assert!(want.0.len() > 100);
    for engine in [Engine::Jit, Engine::JitHost] {
        assert_eq!(run(engine), want, "{engine:?}");
    }
}
