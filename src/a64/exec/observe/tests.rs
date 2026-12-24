//! The access observer on A64: what a record is for each family of load and
//! store, what is not reported, stopping, and the two things a watch must
//! not change — the guest, and the answer a translating engine gives.
//!
//! Every encoding below was assembled with `llvm-mc -triple=aarch64` and is
//! named in the comment beside it.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::{Device, ResetKind};
use rsemu_core::exec::observe::{
    AccessKinds, AccessLog, AccessObserver, AccessWatch, MemAccess, MemAccessKind, Verdict,
    WatchSet,
};
use rsemu_core::exec::{Access, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sched::Budget;
use rsemu_core::space::{AddressSpace, MemAttrs, RamStore, Region};
use rsemu_core::value::Width;

use crate::a64::mmu::desc;
use crate::a64::sysreg::sctlr;
use crate::a64::{Config, Cpu};

use MemAccessKind::{Load, Store};

mod before;

/// How much RAM a rig has, at physical zero. Nothing is mapped above it, so
/// an access there takes an external abort.
const RAM: u64 = 1 << 20;
/// Where the tests keep their data.
const BUF: u64 = 0x2000;

const NOP: u32 = 0xd503_201f;
/// `str x1, [x0]`
const STR_X1: u32 = 0xf900_0001;
/// `ldr x2, [x0]`
const LDR_X2: u32 = 0xf940_0002;
/// `str q0, [x0]`
const STR_Q0: u32 = 0x3d80_0000;
/// `stp x1, x2, [x0]`
const STP_X1_X2: u32 = 0xa900_0801;

/// A core, its RAM, and the log attached to it.
struct Rig {
    cpu: Cpu,
    ram: Arc<RamStore>,
    log: Arc<AccessLog>,
}

impl Rig {
    /// A core of `cfg` with `program` at zero, `X0` on [`BUF`], the SIMD&FP
    /// trap open, and every load and store logged.
    fn new(cfg: Config, program: &[u32]) -> Rig {
        let rig = Rig::unwatched(cfg, program);
        assert!(rig.cpu.set_access_watch(Some(AccessWatch::everything(
            AccessKinds::ALL,
            rig.log.clone()
        ))));
        rig
    }

    /// [`Rig::new`] with nothing attached.
    fn unwatched(cfg: Config, program: &[u32]) -> Rig {
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        let cpu = Cpu::new(cfg.with_reset_vector(0));
        cpu.attach_space(Arc::new(space));
        let rig = Rig {
            cpu,
            ram,
            log: Arc::new(AccessLog::new()),
        };
        for (i, word) in program.iter().enumerate() {
            rig.write(4 * i as u64, &word.to_le_bytes());
        }
        let mut regs = rig.cpu.sysregs();
        regs.cpacr = 3 << 20;
        rig.cpu.set_sysregs(regs);
        rig.cpu.set_x(0, BUF);
        rig
    }

    /// A Cortex-A53: no `FEAT_LSE`.
    fn a53(program: &[u32]) -> Rig {
        Rig::new(Config::cortex_a53(), program)
    }

    /// A Neoverse N1, which has the atomics.
    fn n1(program: &[u32]) -> Rig {
        Rig::new(Config::neoverse_n1(), program)
    }

    fn write(&self, at: u64, bytes: &[u8]) {
        for (i, byte) in bytes.iter().enumerate() {
            self.ram.write_u8(at + i as u64, *byte).expect("in range");
        }
    }

    fn read(&self, at: u64, len: u64) -> Vec<u8> {
        (0..len)
            .map(|i| self.ram.read_u8(at + i).expect("in range"))
            .collect()
    }

    /// Step `n` instructions and hand back what was logged.
    fn steps(&self, n: usize) -> Vec<MemAccess> {
        for _ in 0..n {
            self.cpu.step();
        }
        self.log.take()
    }
}

/// The record an access of `bytes` at `address` by the instruction at `pc`
/// makes on a core with the MMU off, where the physical address is the
/// virtual one.
fn rec(kind: MemAccessKind, pc: u64, address: u64, bytes: &[u8]) -> MemAccess {
    MemAccess::new(kind, pc, address, bytes).with_physical(address)
}

/// `0, 1, 2, ...` from `first`: a vector register's worth of distinct bytes.
fn ramp(first: u8) -> [u8; 16] {
    core::array::from_fn(|i| first.wrapping_add(i as u8))
}

#[test]
fn a_core_says_what_it_can_observe_and_keeps_what_it_is_given() {
    let rig = Rig::unwatched(Config::cortex_a53(), &[STR_X1, STR_X1]);
    assert_eq!(rig.cpu.observable_accesses(), AccessKinds::ALL);
    assert!(rig.cpu.access_watch().is_none());

    // An empty set watches nothing, which is no watch at all.
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(WatchSet::new(), rig.log.clone())))
    );
    assert!(rig.cpu.access_watch().is_none());

    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, BUF..BUF + 8);
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(set.clone(), rig.log.clone())))
    );
    assert_eq!(rig.cpu.access_watch().expect("attached").set(), &set);

    // Configuration: a reset leaves it attached.
    rig.cpu.set_x(1, 7);
    assert_eq!(rig.steps(1).len(), 1);
    rig.cpu.reset(ResetKind::Cold);
    assert!(rig.cpu.access_watch().is_some());
    rig.cpu.set_x(0, BUF);
    assert_eq!(rig.steps(1).len(), 1, "the watch outlived the reset");

    assert!(rig.cpu.set_access_watch(None));
    assert!(rig.cpu.access_watch().is_none());
    rig.cpu.set_pc(0);
    assert!(rig.steps(1).is_empty(), "a detached core reports nothing");
}

#[test]
fn scalar_loads_and_stores_are_reported_at_their_own_width() {
    let rig = Rig::a53(&[
        0x3900_0001, // strb  w1, [x0]
        0x7900_0401, // strh  w1, [x0, #2]
        0xb900_0401, // str   w1, [x0, #4]
        0xf900_0401, // str   x1, [x0, #8]
        0x3940_0002, // ldrb  w2, [x0]
        0x7940_0403, // ldrh  w3, [x0, #2]
        0xb940_0404, // ldr   w4, [x0, #4]
        0xf940_0405, // ldr   x5, [x0, #8]
        0xb980_0406, // ldrsw x6, [x0, #4]
    ]);
    rig.cpu.set_x(1, 0x1122_3344_5566_f788);
    let le = 0x1122_3344_5566_f788u64.to_le_bytes();
    assert_eq!(
        rig.steps(9),
        [
            rec(Store, 0x00, BUF, &le[..1]),
            rec(Store, 0x04, BUF + 2, &le[..2]),
            rec(Store, 0x08, BUF + 4, &le[..4]),
            rec(Store, 0x0c, BUF + 8, &le),
            rec(Load, 0x10, BUF, &le[..1]),
            rec(Load, 0x14, BUF + 2, &le[..2]),
            rec(Load, 0x18, BUF + 4, &le[..4]),
            rec(Load, 0x1c, BUF + 8, &le),
            // The bytes are memory's, before the sign extension.
            rec(Load, 0x20, BUF + 4, &le[..4]),
        ]
    );
    assert_eq!(rig.cpu.x(6), 0x5566_f788);
    let first = rig.cpu.access_watch().expect("attached");
    assert_eq!(first.set().kinds(), AccessKinds::ALL);
}

#[test]
fn a_q_register_is_one_record_of_sixteen_bytes() {
    let rig = Rig::a53(&[
        STR_Q0,      // str q0, [x0]
        0x3dc0_0001, // ldr q1, [x0]
        0xad00_0400, // stp q0, q1, [x0]
        0xad40_0c02, // ldp q2, q3, [x0]
    ]);
    let q = ramp(0x10);
    rig.cpu.set_v(0, u128::from_le_bytes(q));
    let seen = rig.steps(2);
    assert_eq!(seen, [rec(Store, 0, BUF, &q), rec(Load, 4, BUF, &q)]);
    assert_eq!(seen[0].width(), 16);
    assert_eq!(seen[0].value_wide(), Some(u128::from_le_bytes(q)));
    // A pair is a record a register.
    assert_eq!(
        rig.steps(2),
        [
            rec(Store, 0x8, BUF, &q),
            rec(Store, 0x8, BUF + 16, &q),
            rec(Load, 0xc, BUF, &q),
            rec(Load, 0xc, BUF + 16, &q),
        ]
    );
    assert_eq!(rig.cpu.v(3), u128::from_le_bytes(q));
}

#[test]
fn a_pair_is_a_record_a_register_and_an_indexed_access_names_where_it_went() {
    let rig = Rig::a53(&[
        STP_X1_X2,   // stp x1, x2, [x0]
        0xa940_1003, // ldp x3, x4, [x0]
        0xa9bf_0801, // stp x1, x2, [x0, #-16]!
        0xa8c1_1003, // ldp x3, x4, [x0], #16
        0xf81f_8c01, // str x1, [x0, #-8]!
        0xf840_8402, // ldr x2, [x0], #8
    ]);
    let (a, b) = (0xaaaa_0000_1111_2222u64, 0xbbbb_3333_4444_5555u64);
    rig.cpu.set_x(1, a);
    rig.cpu.set_x(2, b);
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    assert_eq!(
        rig.steps(2),
        [
            rec(Store, 0, BUF, &a),
            rec(Store, 0, BUF + 8, &b),
            rec(Load, 4, BUF, &a),
            rec(Load, 4, BUF + 8, &b),
        ]
    );
    // Pre-index: the access is at the written-back address.
    assert_eq!(
        rig.steps(1),
        [rec(Store, 8, BUF - 16, &a), rec(Store, 8, BUF - 8, &b)]
    );
    assert_eq!(rig.cpu.x(0), BUF - 16);
    // Post-index: at the base as it was.
    assert_eq!(
        rig.steps(1),
        [rec(Load, 0xc, BUF - 16, &a), rec(Load, 0xc, BUF - 8, &b)]
    );
    assert_eq!(rig.cpu.x(0), BUF);
    assert_eq!(rig.steps(1), [rec(Store, 0x10, BUF - 8, &a)]);
    assert_eq!(rig.steps(1), [rec(Load, 0x14, BUF - 8, &a)]);
    assert_eq!(rig.cpu.x(0), BUF);
}

#[test]
fn a_literal_load_reports_the_address_the_program_counter_made() {
    let rig = Rig::a53(&[
        0x5800_0201, // ldr x1, #64    ; 0x40
        0x9c00_0201, // ldr q1, #64    ; 0x44, which is not sixteen-byte aligned
    ]);
    let data = ramp(0x60);
    rig.write(0x40, &data);
    rig.write(0x50, &data);
    let mut q = [0u8; 16];
    q[..12].copy_from_slice(&data[4..]);
    q[12..].copy_from_slice(&data[..4]);
    assert_eq!(
        rig.steps(2),
        [rec(Load, 0, 0x40, &data[..8]), rec(Load, 4, 0x44, &q)]
    );
}

#[test]
fn an_access_split_across_a_page_is_one_record() {
    let rig = Rig::a53(&[STR_X1, LDR_X2, STR_Q0]);
    rig.cpu.set_x(0, 0x2ffc);
    rig.cpu.set_x(1, 0x0807_0605_0403_0201);
    let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(
        rig.steps(2),
        [rec(Store, 0, 0x2ffc, &bytes), rec(Load, 4, 0x2ffc, &bytes)]
    );
    assert_eq!(rig.read(0x2ffc, 8), bytes);
    // And sixteen bytes that start in one page and end in the next.
    let q = ramp(0x80);
    rig.cpu.set_v(0, u128::from_le_bytes(q));
    rig.cpu.set_x(0, 0x2ff3);
    assert_eq!(rig.steps(1), [rec(Store, 8, 0x2ff3, &q)]);
}

#[test]
fn a_translated_access_carries_the_address_translation_gave_its_first_byte() {
    // Virtual 0x20_0000 on physical 0x3_0000 and the page after it on
    // physical 0x3_5000, with the first two mebibytes mapped on themselves.
    const L1: u64 = 0x2_0000;
    const L2: u64 = 0x2_1000;
    const L3: u64 = 0x2_2000;
    const VA: u64 = 0x20_0000;
    let rig = Rig::a53(&[STR_X1, LDR_X2, STR_X1]);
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
    put(L3 + 8, 0x3_5000 | desc::VALID | desc::TABLE | desc::AF);
    let mut sys = rig.cpu.sysregs();
    sys.ttbr0 = L1;
    sys.tcr = 25 | (25 << 16) | (0b10 << 30);
    sys.sctlr |= sctlr::M;
    rig.cpu.set_sysregs(sys.clone());

    rig.cpu.set_x(0, VA + 0x10);
    rig.cpu.set_x(1, 0x0807_0605_0403_0201);
    let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
    let cycles = rig.cpu.cycles();
    assert_eq!(
        rig.steps(2),
        [
            MemAccess::new(Store, 0, VA + 0x10, &bytes).with_physical(0x3_0010),
            MemAccess::new(Load, 4, VA + 0x10, &bytes).with_physical(0x3_0010),
        ]
    );
    assert_eq!(rig.read(0x3_0010, 8), bytes);

    // Finding the physical address charges nothing and walks nothing the
    // guest can see: an unwatched core is charged the same.
    let plain = Rig::unwatched(Config::cortex_a53(), &[STR_X1, LDR_X2, STR_X1]);
    for (at, len) in [(L1, 8), (L2, 16), (L3, 16)] {
        plain.write(at, &rig.read(at, len));
    }
    plain.cpu.set_sysregs(sys);
    plain.cpu.set_x(0, VA + 0x10);
    plain.cpu.set_x(1, 0x0807_0605_0403_0201);
    let before = plain.cpu.cycles();
    plain.steps(2);
    assert_eq!(rig.cpu.cycles() - cycles, plain.cpu.cycles() - before);
    assert_eq!(rig.cpu.tlb_stats(), plain.cpu.tlb_stats());

    // Split across the two pages: one record, and the physical address is
    // the first byte's.
    rig.cpu.set_x(0, VA + 0xffc);
    assert_eq!(
        rig.steps(1),
        [MemAccess::new(Store, 8, VA + 0xffc, &bytes).with_physical(0x3_0ffc)]
    );
    assert_eq!(rig.read(0x3_0ffc, 4), bytes[..4]);
    assert_eq!(rig.read(0x3_5000, 4), bytes[4..]);
}

#[test]
fn an_ignored_top_byte_stays_in_the_address_and_out_of_the_physical_one() {
    let rig = Rig::a53(&[STR_X1]);
    let mut sys = rig.cpu.sysregs();
    sys.tcr = 1 << 37; // TBI0
    rig.cpu.set_sysregs(sys);
    let tagged = 0xab00_0000_0000_0000 | BUF;
    rig.cpu.set_x(0, tagged);
    rig.cpu.set_x(1, 9);
    assert_eq!(
        rig.steps(1),
        [MemAccess::new(Store, 0, tagged, &9u64.to_le_bytes()).with_physical(BUF)]
    );
    assert_eq!(rig.read(BUF, 1), [9]);
}

#[test]
fn a_store_that_faults_is_not_reported() {
    let rig = Rig::a53(&[STR_X1, LDR_X2, STP_X1_X2, NOP]);
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_x(0, RAM);
    rig.cpu.set_x(1, 0x0807_0605_0403_0201);
    rig.cpu.set_x(2, 0x1817_1615_1413_1211);

    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(rig.log.take().is_empty(), "the store never happened");

    // Nor is a load that faults.
    rig.cpu.set_pc(4);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(rig.log.take().is_empty());

    // A pair that faults on its second register has stored its first, and
    // that is what memory holds.
    rig.cpu.set_pc(8);
    rig.cpu.set_x(0, RAM - 8);
    let (_, exit) = rig.cpu.step_to_exit();
    let exit = exit.expect("a fault");
    assert_eq!(
        (exit.reason, exit.address, exit.access),
        (ExitReason::FAULT, RAM, Access::Write)
    );
    let first = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(rig.log.take(), [rec(Store, 8, RAM - 8, &first)]);
    assert_eq!(rig.read(RAM - 8, 8), first);
}

#[test]
fn a_store_that_faults_part_way_reports_the_bytes_memory_holds() {
    let rig = Rig::a53(&[STR_X1, STR_Q0, LDR_X2]);
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_x(1, 0x0807_0605_0403_0201);

    // Eight bytes, four of them below the end of RAM.
    rig.cpu.set_x(0, RAM - 4);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(rig.log.take(), [rec(Store, 0, RAM - 4, &[1, 2, 3, 4])]);
    assert_eq!(rig.read(RAM - 4, 4), [1, 2, 3, 4]);

    // A Q register whose second half is out of reach.
    let q = ramp(0x30);
    rig.cpu.set_v(0, u128::from_le_bytes(q));
    rig.cpu.set_pc(4);
    rig.cpu.set_x(0, RAM - 8);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert_eq!(rig.log.take(), [rec(Store, 4, RAM - 8, &q[..8])]);

    // A load that faults part-way loaded nothing.
    rig.cpu.set_pc(8);
    rig.cpu.set_x(0, RAM - 4);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("a fault").reason, ExitReason::FAULT);
    assert!(rig.log.take().is_empty());
}

#[test]
fn a_store_exclusive_reports_only_when_it_stores() {
    let rig = Rig::a53(&[
        0xc85f_7c02, // ldxr x2, [x0]
        0xc803_7c01, // stxr w3, x1, [x0]
        0xc803_7c01, // stxr w3, x1, [x0]   ; no reservation
        0xc87f_0c02, // ldxp x2, x3, [x0]
        0xc824_0801, // stxp w4, x1, x2, [x0]
        0xc824_0801, // stxp w4, x1, x2, [x0] ; no reservation
        0xc89f_fc01, // stlr x1, [x0]
        0xc8df_fc02, // ldar x2, [x0]
    ]);
    let old = 0x0102_0304_0506_0708u64.to_le_bytes();
    rig.write(BUF, &old);
    rig.write(BUF + 8, &old);
    rig.cpu.set_x(1, 0x77);
    let new = 0x77u64.to_le_bytes();

    assert_eq!(
        rig.steps(2),
        [rec(Load, 0, BUF, &old), rec(Store, 4, BUF, &new)]
    );
    assert_eq!(rig.cpu.x(3), 0, "the store-exclusive succeeded");
    assert!(rig.steps(1).is_empty(), "a failed one stores nothing");
    assert_eq!(rig.cpu.x(3), 1);

    // The pair: a record a register, and none for a pair that failed.
    assert_eq!(
        rig.steps(2),
        [
            rec(Load, 0x0c, BUF, &new),
            rec(Load, 0x0c, BUF + 8, &old),
            rec(Store, 0x10, BUF, &new),
            rec(Store, 0x10, BUF + 8, &new),
        ]
    );
    assert_eq!(rig.cpu.x(4), 0);
    assert!(rig.steps(1).is_empty());
    assert_eq!(rig.cpu.x(4), 1);

    // The acquire and release forms are ordinary accesses.
    assert_eq!(
        rig.steps(2),
        [rec(Store, 0x18, BUF, &new), rec(Load, 0x1c, BUF, &new)]
    );
}

#[test]
fn a_compare_and_swap_reports_its_store_only_when_it_matches() {
    let rig = Rig::n1(&[
        0xc8a1_7c02, // cas x1, x2, [x0]
        0xc8a1_7c02, // cas x1, x2, [x0]
    ]);
    let five = 5u64.to_le_bytes();
    let nine = 9u64.to_le_bytes();
    rig.write(BUF, &five);
    rig.cpu.set_x(1, 5);
    rig.cpu.set_x(2, 9);
    assert_eq!(
        rig.steps(1),
        [rec(Load, 0, BUF, &five), rec(Store, 0, BUF, &nine)]
    );
    // `X1` still holds five and memory now holds nine: no match, no store.
    assert_eq!(rig.steps(1), [rec(Load, 4, BUF, &nine)]);
    assert_eq!(rig.cpu.x(1), 9);
    assert_eq!(rig.read(BUF, 8), nine);
}

/// `CASP` is a record a register, like `LDP` and `STP`: both loads, then
/// both stores, and no store for a pair that did not match.
#[test]
fn a_compare_and_swap_pair_reports_a_record_a_register() {
    let rig = Rig::n1(&[
        0x4822_7c04, // casp x2, x3, x4, x5, [x0]
        0x4822_7c04, // casp x2, x3, x4, x5, [x0]
        0x0822_7c04, // casp w2, w3, w4, w5, [x0]
    ]);
    let (one, two) = (1u64.to_le_bytes(), 2u64.to_le_bytes());
    let (eight, nine) = (8u64.to_le_bytes(), 9u64.to_le_bytes());
    rig.write(BUF, &one);
    rig.write(BUF + 8, &two);
    rig.cpu.set_x(2, 1);
    rig.cpu.set_x(3, 2);
    rig.cpu.set_x(4, 8);
    rig.cpu.set_x(5, 9);
    assert_eq!(
        rig.steps(1),
        [
            rec(Load, 0, BUF, &one),
            rec(Load, 0, BUF + 8, &two),
            rec(Store, 0, BUF, &eight),
            rec(Store, 0, BUF + 8, &nine),
        ]
    );
    // The comparand is stale now: the loads, and nothing else.
    assert_eq!(
        rig.steps(1),
        [rec(Load, 4, BUF, &eight), rec(Load, 4, BUF + 8, &nine)]
    );
    assert_eq!((rig.cpu.x(2), rig.cpu.x(3)), (8, 9));
    // The word form is two records of four bytes: `W2` holds the 8 and `W3`
    // must hold the zero above it.
    rig.cpu.set_x(3, 0);
    assert_eq!(
        rig.steps(1),
        [
            rec(Load, 8, BUF, &8u32.to_le_bytes()),
            rec(Load, 8, BUF + 4, &0u32.to_le_bytes()),
            rec(Store, 8, BUF, &8u32.to_le_bytes()),
            rec(Store, 8, BUF + 4, &9u32.to_le_bytes()),
        ]
    );
    assert_eq!(rig.read(BUF, 8), 0x9_0000_0008u64.to_le_bytes());
}

#[test]
fn an_atomic_reports_its_load_and_then_its_store() {
    let rig = Rig::n1(&[
        0xf821_0002, // ldadd x1, x2, [x0]
        0xb821_8002, // swp   w1, w2, [x0]
        0xf821_001f, // stadd x1, [x0]
    ]);
    rig.write(BUF, &0x1_0000_0005u64.to_le_bytes());
    rig.cpu.set_x(1, 3);
    assert_eq!(
        rig.steps(1),
        [
            rec(Load, 0, BUF, &0x1_0000_0005u64.to_le_bytes()),
            rec(Store, 0, BUF, &0x1_0000_0008u64.to_le_bytes()),
        ]
    );
    assert_eq!(rig.cpu.x(2), 0x1_0000_0005);
    // The word form is four bytes.
    assert_eq!(
        rig.steps(1),
        [
            rec(Load, 4, BUF, &8u32.to_le_bytes()),
            rec(Store, 4, BUF, &3u32.to_le_bytes()),
        ]
    );
    assert_eq!(
        rig.steps(1),
        [
            rec(Load, 8, BUF, &0x1_0000_0003u64.to_le_bytes()),
            rec(Store, 8, BUF, &0x1_0000_0006u64.to_le_bytes()),
        ]
    );
}

#[test]
fn a_structure_access_is_a_record_a_register_width_of_memory() {
    let rig = Rig::a53(&[
        0x4c00_7000, // st1  { v0.16b }, [x0]
        0x4c40_7001, // ld1  { v1.16b }, [x0]
        0x4c00_a000, // st1  { v0.16b, v1.16b }, [x0]
        0x4c00_8800, // st2  { v0.4s, v1.4s }, [x0]
        0x0c40_8002, // ld2  { v2.8b, v3.8b }, [x0]
        0x4d40_c801, // ld1r { v1.4s }, [x0]
        0x0d00_9000, // st1  { v0.s }[1], [x0]
    ]);
    let a = ramp(0x00);
    rig.cpu.set_v(0, u128::from_le_bytes(a));
    assert_eq!(
        rig.steps(2),
        [rec(Store, 0, BUF, &a), rec(Load, 4, BUF, &a)]
    );
    assert_eq!(
        rig.steps(1),
        [rec(Store, 8, BUF, &a), rec(Store, 8, BUF + 16, &a)]
    );

    // The interleaving forms: as many records as registers, each a
    // register's width of memory as memory holds it.
    let b = ramp(0x40);
    rig.cpu.set_v(1, u128::from_le_bytes(b));
    let seen = rig.steps(1);
    let image = rig.read(BUF, 32);
    assert_eq!(
        seen,
        [
            rec(Store, 0xc, BUF, &image[..16]),
            rec(Store, 0xc, BUF + 16, &image[16..]),
        ]
    );
    assert_eq!(image[..8], [0, 1, 2, 3, 0x40, 0x41, 0x42, 0x43]);
    assert_eq!(
        rig.steps(1),
        [
            rec(Load, 0x10, BUF, &image[..8]),
            rec(Load, 0x10, BUF + 8, &image[8..16]),
        ]
    );

    // A replicating load and a single lane are one element each.
    assert_eq!(rig.steps(1), [rec(Load, 0x14, BUF, &image[..4])]);
    assert_eq!(rig.steps(1), [rec(Store, 0x18, BUF, &a[4..8])]);
}

#[test]
fn only_the_armed_ranges_and_kinds_are_reported() {
    let program = [
        0x3900_0001, // strb w1, [x0]
        0xf900_0401, // str  x1, [x0, #8]
        0xf800_4001, // stur x1, [x0, #4]   ; overlaps the armed range
        0xf940_0405, // ldr  x5, [x0, #8]
        0xf900_0801, // str  x1, [x0, #16]
    ];
    let rig = Rig::unwatched(Config::cortex_a53(), &program);
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, BUF + 8..BUF + 16);
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(set, rig.log.clone())))
    );
    rig.cpu.set_x(1, 0x0807_0605_0403_0201);
    let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(
        rig.steps(5),
        [
            rec(Store, 0x4, BUF + 8, &bytes),
            rec(Store, 0x8, BUF + 4, &bytes),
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
    let rig = Rig::unwatched(
        Config::cortex_a53(),
        &[
            LDR_X2,      // ldr x2, [x0]
            0xa900_0c01, // stp x1, x3, [x0]
            NOP,
            STR_X1, // faults
            NOP,
        ],
    );
    let stopper = Arc::new(StopOnStore::default());
    assert!(rig.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::ALL,
        stopper.clone()
    ))));
    // No exit is armed: a watch exit does not ask the mask.
    assert_eq!(rig.cpu.exit_mask(), ExitMask::NONE);
    rig.cpu.set_x(1, 0x11);
    rig.cpu.set_x(3, 0x33);

    let run = rig.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("the store stopped the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (4, 4), "the instruction that stored");
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (BUF, Access::Write, 8),
        "the first access that asked, and its width"
    );
    assert_eq!(rig.cpu.pc(), 8, "the instruction is complete");
    assert_eq!(
        stopper.log.take(),
        [
            rec(Load, 0, BUF, &[0; 8]),
            rec(Store, 4, BUF, &0x11u64.to_le_bytes()),
            rec(Store, 4, BUF + 8, &0x33u64.to_le_bytes()),
        ],
        "its second store happened and was reported"
    );
    assert_eq!(rig.read(BUF + 8, 1), [0x33]);

    // An instruction that ends in a fault takes that exit, and the stop its
    // first bytes asked for is dropped rather than kept for the next one.
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_x(0, RAM - 4);
    let run = rig.cpu.run_to_exit(Budget::of(1000));
    let exit = run.exit.expect("a fault");
    assert_eq!((exit.reason, exit.pc), (ExitReason::FAULT, 0xc));
    assert_eq!(stopper.log.take().len(), 1, "the bytes that were written");
    rig.cpu.set_pc(0x10);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(
        exit, None,
        "nothing is owed for an instruction that faulted"
    );
}

/// The route a machine-level host takes (`core::exec::observe`, "Stopping a
/// core the machine runs"): `Device::run` returns a tick count, so the exit
/// `run_to_exit` would have returned is kept for `take_access_stop`, and the
/// call executes nothing past the instruction that asked.
#[test]
fn a_core_the_machine_runs_stops_on_the_instruction_and_keeps_the_exit() {
    let program = [
        NOP,
        LDR_X2,      // ldr x2, [x0]
        0xa900_0c01, // stp x1, x3, [x0]
        NOP,
        NOP,
        STR_X1, // str x1, [x0]
        NOP,
        NOP,
    ];
    // One long budget, and the same guest a few ticks at a time: the stop is
    // on the same instruction, with the same exit, after the same number of
    // ticks, however the budgets fall.
    let mut totals = Vec::new();
    for budget in [10_000u64, 1, 2, 3, 5, 7] {
        let rig = Rig::unwatched(Config::cortex_a53(), &program);
        let stopper = Arc::new(StopOnStore::default());
        assert_eq!(Device::access_watch_kinds(&rig.cpu), AccessKinds::ALL);
        assert!(Device::attach_access_watch(
            &rig.cpu,
            Some(AccessWatch::everything(AccessKinds::ALL, stopper.clone()))
        ));
        assert!(rig.cpu.access_watch().is_some(), "the same seam");
        assert_eq!(rig.cpu.take_access_stop(), None, "nothing has stopped");
        rig.cpu.set_x(1, 0x11);
        rig.cpu.set_x(3, 0x33);

        let run_to_stop = |total: &mut u64| loop {
            let used = Device::run(&rig.cpu, Budget::of(budget)).ticks;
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
        assert_eq!((exit.pc, exit.len), (8, 4), "the instruction that stored");
        assert_eq!(
            (exit.address, exit.access, exit.detail),
            (BUF, Access::Write, 8),
            "the first access that asked, and its width"
        );
        assert_eq!(rig.cpu.pc(), 0xc, "complete, and nothing after it ran");
        assert_eq!(rig.cpu.take_access_stop(), None, "handed out once");
        assert_eq!(stopper.log.take().len(), 3, "the load and both stores");
        let first = total + rig.cpu.cycle_debt();

        // Not a halt: the next call carries on, and stops when asked again.
        let exit = run_to_stop(&mut total);
        assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH, 0x14));
        assert_eq!(rig.cpu.pc(), 0x18);
        totals.push((first, total + rig.cpu.cycle_debt()));

        // A stop nobody takes is replaced, and detaching leaves the core an
        // ordinary one that runs its budget out.
        assert!(Device::attach_access_watch(&rig.cpu, None));
        rig.cpu.set_pc(0);
        assert_eq!(Device::run(&rig.cpu, Budget::of(64)).ticks, 64);
        assert_eq!(rig.cpu.take_access_stop(), None);
    }
    assert!(
        totals.iter().all(|t| *t == totals[0]),
        "the ticks to each stop depend on the budgets: {totals:?}"
    );
}

/// `dc zva, x0`
const DC_ZVA_X0: u32 = 0xd50b_7420;

#[test]
fn dc_zva_is_cut_into_ascending_records_of_the_widest_width() {
    // Sixty-four bytes is wider than a record, so the contract has it cut:
    // consecutive records of `MemAccess::MAX_WIDTH` bytes, lowest first.
    let rig = Rig::a53(&[DC_ZVA_X0, DC_ZVA_X0]);
    rig.write(BUF, &[0xa5; 0x100]);
    rig.cpu.set_x(0, BUF + 0x67);
    assert_eq!(
        rig.steps(1),
        [
            rec(Store, 0, BUF + 0x40, &[0; 32]),
            rec(Store, 0, BUF + 0x60, &[0; 32]),
        ]
    );
    assert_eq!(rig.read(BUF + 0x40, 0x40), [0; 0x40]);
    assert_eq!(rig.read(BUF + 0x3f, 1), [0xa5]);
    assert_eq!(rig.read(BUF + 0x80, 1), [0xa5]);

    // A set that covers part of the block is shown the records that touch
    // it, whole.
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, BUF + 0xe8..BUF + 0xe9);
    assert!(
        rig.cpu
            .set_access_watch(Some(AccessWatch::new(set, rig.log.clone())))
    );
    rig.cpu.set_x(0, BUF + 0xc0);
    assert_eq!(rig.steps(1), [rec(Store, 4, BUF + 0xe0, &[0; 32])]);
}

#[test]
fn a_dc_zva_that_faults_reports_what_it_wrote() {
    // Thirty-two bytes of RAM where the first megabyte ends, and nothing
    // behind the upper half of that block.
    let rig = Rig::a53(&[DC_ZVA_X0, DC_ZVA_X0]);
    let tail = Arc::new(RamStore::new(32));
    rig.cpu
        .space()
        .expect("attached")
        .topology()
        .map(Region::ram("tail", Arc::clone(&tail)), RAM)
        .expect("the map fits");
    rig.cpu.set_exit_mask(ExitMask::USER);
    rig.cpu.set_x(0, RAM + 0x30);
    let (_, exit) = rig.cpu.step_to_exit();
    let exit = exit.expect("an abort");
    assert_eq!((exit.reason, exit.pc), (ExitReason::FAULT, 0));
    assert_eq!(rig.log.take(), [rec(Store, 0, RAM, &[0; 32])]);

    // A block with nothing behind it at all stores nothing and reports
    // nothing; neither does one EL0 is not allowed.
    rig.cpu.set_pc(4);
    rig.cpu.set_x(0, RAM + 0x1000);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("an abort").reason, ExitReason::FAULT);
    assert!(rig.log.take().is_empty());

    let rig = Rig::a53(&[DC_ZVA_X0]);
    rig.write(BUF, &[0xa5; 0x40]);
    let mut regs = rig.cpu.sysregs();
    regs.el = crate::a64::sysreg::El::El0;
    regs.spsel = false;
    rig.cpu.set_sysregs(regs);
    rig.cpu.set_exit_mask(ExitMask::USER);
    let (_, exit) = rig.cpu.step_to_exit();
    assert_eq!(exit.expect("trapped").reason, ExitReason::FAULT);
    assert!(rig.log.take().is_empty());
    assert_eq!(rig.read(BUF, 0x40), [0xa5; 0x40]);
}

/// A loop over every kind of access the interpreter reports through its
/// ordinary path, with its data away from its code.
const MIXED: [u32; 12] = [
    0xd284_0000, // movz x0, #0x2000
    0xd282_4681, // movz x1, #0x1234
    0x9100_0421, // add  x1, x1, #1          ; the loop starts here
    0xf900_0001, // str  x1, [x0]
    0xa900_8801, // stp  x1, x2, [x0, #8]
    0xf940_0002, // ldr  x2, [x0]
    0x3d80_0800, // str  q0, [x0, #32]
    0x3dc0_0801, // ldr  q1, [x0, #32]
    0xf800_3001, // stur x1, [x0, #3]        ; unaligned
    0xa940_9003, // ldp  x3, x4, [x0, #8]
    0x4e21_8420, // add  v0.16b, v1.16b, v1.16b
    0x17ff_fff8, // b    .-32
];

/// Everything a guest or a snapshot can tell two runs apart by.
fn outcome(rig: &Rig) -> (Vec<u64>, u64, u64, u64, u128, Vec<u8>) {
    (
        (0..31).map(|n| rig.cpu.x(n)).collect(),
        rig.cpu.pc(),
        rig.cpu.cycles(),
        rig.cpu.cycle_debt(),
        rig.cpu.v(0),
        rig.read(BUF, 64),
    )
}

#[test]
fn a_watch_changes_nothing_the_guest_can_see() {
    let plain = Rig::unwatched(Config::cortex_a53(), &MIXED);
    plain.cpu.set_v(1, 0x0102_0304);
    let watched = Rig::a53(&MIXED);
    watched.cpu.set_v(1, 0x0102_0304);
    // And a watch on a range the program never touches.
    let elsewhere = Rig::unwatched(Config::cortex_a53(), &MIXED);
    elsewhere.cpu.set_v(1, 0x0102_0304);
    let mut set = WatchSet::new();
    set.watch(AccessKinds::ALL, 0x8_0000..0x8_1000);
    assert!(
        elsewhere
            .cpu
            .set_access_watch(Some(AccessWatch::new(set, elsewhere.log.clone())))
    );
    for _ in 0..8 {
        let used = plain.cpu.run_budget(333);
        assert_eq!(watched.cpu.run_budget(333), used);
        assert_eq!(elsewhere.cpu.run_budget(333), used);
    }
    assert!(plain.cpu.cycles() > 2000, "the loop ran");
    assert_eq!(outcome(&plain), outcome(&watched));
    assert_eq!(outcome(&plain), outcome(&elsewhere));
    assert!(watched.log.len() > 500, "and it was watched");
    assert!(elsewhere.log.is_empty());
    assert!(plain.log.is_empty());
}

/// The engines agree on the records as they agree on everything else: a
/// translating engine interprets while a watch is attached.
#[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
mod engines {
    use super::*;
    use crate::a64::Engine;

    /// `MIXED` with a `DC ZVA` in it: the block the other stores land in is
    /// zeroed every time round, from an address in the middle of it.
    const ZEROING: [u32; 9] = [
        0xd284_0100, // movz x0, #0x2008
        0xd282_4681, // movz x1, #0x1234
        0x9100_0421, // add  x1, x1, #1          ; the loop starts here
        0xf900_0001, // str  x1, [x0]
        0xa900_8801, // stp  x1, x2, [x0, #8]
        DC_ZVA_X0,   // dc   zva, x0
        0xf940_0002, // ldr  x2, [x0]
        0xf800_3001, // stur x1, [x0, #3]        ; unaligned
        0x17ff_fffa, // b    .-24
    ];

    /// A rig running `program` under `engine`, warmed up with nothing
    /// attached and then watched for four quanta.
    fn watched_run(engine: Engine, program: &[u32]) -> (Rig, Vec<MemAccess>) {
        let mut rig = Rig::unwatched(Config::cortex_a53(), program);
        rig.cpu = {
            // The same core on the engine under test: `with_engine` is a
            // construction property, so the rig is rebuilt around it.
            let cpu = Cpu::new(Config::cortex_a53().with_reset_vector(0)).with_engine(engine);
            cpu.attach_space(rig.cpu.space().expect("attached"));
            let mut regs = cpu.sysregs();
            regs.cpacr = 3 << 20;
            cpu.set_sysregs(regs);
            cpu
        };
        rig.cpu.set_v(1, 0x0102_0304);
        for _ in 0..4 {
            rig.cpu.run_budget(4096);
        }
        let warm = rig.cpu.jit_stats();
        if engine != Engine::Interp {
            let warm = warm.expect("a translating core");
            assert!(
                warm.blocks > 0 && warm.retired > 0,
                "{engine:?} never ran a block unwatched, so this would compare \
                 two interpreters: {warm:?}"
            );
        }
        assert!(rig.cpu.set_access_watch(Some(AccessWatch::everything(
            AccessKinds::ALL,
            rig.log.clone()
        ))));
        for _ in 0..4 {
            rig.cpu.run_budget(1000);
        }
        if let (Some(warm), Some(now)) = (warm, rig.cpu.jit_stats()) {
            assert_eq!(
                now.blocks, warm.blocks,
                "{engine:?} ran a block while a watch was attached"
            );
        }
        let seen = rig.log.take();
        (rig, seen)
    }

    #[test]
    fn every_engine_reports_the_interpreters_records_in_its_order() {
        for (engine, program, widest) in [
            (Engine::Jit, &MIXED[..], 16),
            (Engine::JitHost, &MIXED[..], 16),
            (Engine::Jit, &ZEROING[..], 32),
            (Engine::JitHost, &ZEROING[..], 32),
        ] {
            let (interp, expected) = watched_run(Engine::Interp, program);
            assert!(expected.len() > 500, "the watched run made accesses");
            assert!(expected.iter().any(|a| a.width() == widest));
            let (rig, seen) = watched_run(engine, program);
            assert_eq!(seen.len(), expected.len(), "{engine:?}");
            assert_eq!(seen, expected, "{engine:?}");
            assert_eq!(outcome(&rig), outcome(&interp), "{engine:?}");

            // Detached, the engine translates again and reports nothing.
            let blocks = rig.cpu.jit_stats().expect("a translating core").blocks;
            assert!(rig.cpu.set_access_watch(None));
            for _ in 0..4 {
                rig.cpu.run_budget(4096);
                interp.cpu.run_budget(4096);
            }
            assert!(
                rig.cpu.jit_stats().expect("a translating core").blocks > blocks,
                "{engine:?} did not go back to its blocks"
            );
            assert!(rig.log.is_empty());
            // The interpreter, still watched, ran the same quanta.
            assert_eq!(outcome(&rig), outcome(&interp), "{engine:?}");
        }
    }
}
