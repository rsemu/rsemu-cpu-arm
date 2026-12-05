//! The kept MPU answers (`exec::MpuSpans`, #127) against the region walk
//! they stand in for.
//!
//! Two layers. The first takes the cache alone against [`Sys::mpu_permits`]
//! over random PMSAv7 and PMSAv8 configurations, random accesses, both
//! privilege levels and priorities either side of zero, reconfiguring
//! through the MPU's own registers as it goes. The second runs a guest that
//! does the same from the inside — loads and stores of three widths,
//! `LDRT`/`STRT`, `LDM`, fetches, a drop to unprivileged Thread mode and
//! back through `SVC`, accesses under `FAULTMASK`, and stores to every MPU
//! register and alias — once a step at a time, where every step is a
//! stretch of its own and starts with nothing kept, and once as a single
//! `run_budget`, where everything is kept from one access to the next. The
//! two must end in the same state with the same faults taken. In a build
//! with debug assertions the cache also checks each answer it gives against
//! the walk on the live registers, so the second run is that check made a
//! few hundred thousand times over.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};

use super::exec::MpuSpans;
use super::sys::{Access, CPUID_CORTEX_M4, Exception, Sys};
use super::{ArmV7m, Config, Engine};

/// xorshift64*: the tests' only source of variety, so a seed is a case.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn word(&mut self) -> u32 {
        self.next() as u32
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

/// The MPU's registers in the System Control Space.
const MPU_CTRL: u32 = 0xe000_ed94;
const MPU_RNR: u32 = 0xe000_ed98;
const MPU_RBAR: u32 = 0xe000_ed9c;
/// `RASR` on PMSAv7, `RLAR` on PMSAv8.
const MPU_RASR: u32 = 0xe000_eda0;
/// The three alias pairs follow, eight bytes apart.
const MPU_ALIASES: u32 = 0xe000_eda4;

/// Where regions are put, and accesses aimed: around a few page and
/// sub-page lines, so that regions meet, overlap and split pages.
const ANCHORS: [u32; 10] = [
    0x0000_1000,
    0x0000_1400,
    0x0000_1800,
    0x0000_1c00,
    0x2000_1000,
    0x2000_1400,
    0x2000_1800,
    0x2000_1c00,
    0x2000_2000,
    0x2000_3000,
];

/// A PMSAv7 `RASR`: mostly enabled, mostly small, sometimes huge, with
/// random sub-regions, permissions, execute-never and attributes.

/// Whether `sys` is an Armv8-M system: the field exists only with
/// `cpu-arm-v8m`, and without it every part is Armv7-M.
fn is_v8m(sys: &Sys) -> bool {
    #[cfg(feature = "cpu-arm-v8m")]
    {
        sys.v8m
    }
    #[cfg(not(feature = "cpu-arm-v8m"))]
    {
        let _ = sys;
        false
    }
}

fn random_rasr(rng: &mut Rng) -> u32 {
    let enable = u32::from(rng.chance(85));
    let size = if rng.chance(85) {
        4 + rng.below(9) as u32 // 32 bytes to 8 KiB
    } else {
        rng.below(32) as u32 // anything, the reserved sizes included
    };
    let srd = if rng.chance(50) { 0 } else { rng.word() & 0xff };
    let ap = rng.below(8) as u32;
    let xn = u32::from(rng.chance(40));
    let attrs = rng.word() & 0x3f;
    (xn << 28) | (ap << 24) | (attrs << 16) | (srd << 8) | (size << 1) | enable
}

/// A PMSAv7 `RBAR` near an anchor; `region` is written with `VALID` when
/// given.
fn random_rbar_v7(rng: &mut Rng, region: Option<u32>) -> u32 {
    let base = rng.pick(&ANCHORS).wrapping_add((rng.below(64) as u32) << 5) & !0x1f;
    match region {
        Some(n) => base | (1 << 4) | n,
        None => base,
    }
}

/// A PMSAv8 `RBAR`/`RLAR` pair inside `window`: a base and a limit on
/// 32-byte lines, random access permissions, execute-never, shareability
/// and attribute index, mostly enabled.
fn random_v8_pair(rng: &mut Rng, window: (u32, u32)) -> (u32, u32) {
    let granules = (window.1 - window.0) >> 5;
    let first = rng.below(u64::from(granules)) as u32;
    let count = 1 + rng.below(u64::from((granules - first).min(64))) as u32;
    let base = window.0 + (first << 5);
    let limit = base + (count << 5) - 0x20;
    let rbar = base | ((rng.word() & 3) << 1) | (rng.word() & 1) | ((rng.word() & 3) << 3);
    let rlar = limit | ((rng.word() & 7) << 1) | u32::from(rng.chance(85));
    (rbar, rlar)
}

/// An address worth asking about in `sys`: an edge of a region or a
/// sub-region give or take a few bytes, an anchor, somewhere in System
/// space or the Peripheral region, or anywhere at all.
fn random_addr(rng: &mut Rng, sys: &Sys) -> u32 {
    match rng.below(6) {
        0 | 1 => {
            let n = rng.below(8) as usize;
            let base = sys.mpu_rbar[n] & !0x1f;
            let edge = if is_v8m(sys) {
                if rng.chance(50) {
                    base
                } else {
                    (sys.mpu_rasr[n] | 0x1f).wrapping_add(1)
                }
            } else {
                let bits = ((sys.mpu_rasr[n] >> 1) & 0x1f) + 1;
                let step = if (8..32).contains(&bits) {
                    1u32 << (bits - 3)
                } else {
                    32
                };
                base.wrapping_add(step.wrapping_mul(rng.below(9) as u32))
            };
            edge.wrapping_add(rng.below(9) as u32).wrapping_sub(4)
        }
        2 => rng
            .pick(&ANCHORS)
            .wrapping_add(rng.below(0x1000) as u32)
            .wrapping_sub(0x800),
        3 => 0xe000_0000 | (rng.word() & 0x1fff_ffff),
        4 => 0x4000_0000 | (rng.word() & 0x3fff_ffff),
        _ => rng.word(),
    }
}

/// A random MPU register write to `sys`, through the register map —
/// `CTRL`, `RNR`, `RBAR` (with and without `VALID` on PMSAv7), `RASR` or
/// `RLAR`, and the aliases.
fn reconfigure(rng: &mut Rng, sys: &mut Sys) {
    let v8 = is_v8m(sys);
    let (addr, value) = match rng.below(6) {
        0 => (MPU_CTRL, rng.word() & 7 | u32::from(rng.chance(80))),
        1 => (MPU_RNR, rng.below(8) as u32),
        2 | 3 => {
            let alias = if rng.chance(50) {
                0
            } else {
                1 + rng.below(3) as u32
            };
            let rbar = rng.chance(50);
            let addr = if alias == 0 {
                if rbar { MPU_RBAR } else { MPU_RASR }
            } else {
                MPU_ALIASES + 8 * (alias - 1) + if rbar { 0 } else { 4 }
            };
            let value = match (v8, rbar) {
                (false, true) => {
                    let region = rng.chance(30).then(|| rng.below(8) as u32);
                    random_rbar_v7(rng, region)
                }
                (false, false) => random_rasr(rng),
                (true, rbar) => {
                    let window = if rng.chance(50) {
                        (0x0000_1000, 0x0000_2000)
                    } else {
                        (0x2000_1000, 0x2000_4000)
                    };
                    let (b, l) = random_v8_pair(rng, window);
                    if rbar { b } else { l }
                }
            };
            (addr, value)
        }
        _ => {
            // A whole region at once: select it, then both registers.
            let n = rng.below(8) as u32;
            assert!(sys.write_word(MPU_RNR, n));
            if v8 {
                let (b, l) = random_v8_pair(rng, (0x2000_1000, 0x2000_4000));
                assert!(sys.write_word(MPU_RBAR, b));
                (MPU_RASR, l)
            } else {
                assert!(sys.write_word(MPU_RBAR, random_rbar_v7(rng, None)));
                (MPU_RASR, random_rasr(rng))
            }
        }
    };
    assert!(sys.write_word(addr, value), "{addr:#x} is an MPU register");
}

/// [`MpuSpans::fetch_run`] as it was before spans: an address in each
/// 32-byte granule asked about, outward from `pc`.
fn fetch_run_by_granule(
    sys: &Sys,
    pc: u32,
    run: (u32, u32),
    privileged: bool,
) -> Option<(u32, u32)> {
    let ok = |at: u32| sys.mpu_permits(at, Access::Fetch, privileged, 0);
    if !ok(pc) {
        return None;
    }
    let (first, end) = (u64::from(run.0), u64::from(run.0) + u64::from(run.1));
    let mut lo = u64::from(pc & !0x1f).max(first);
    let mut hi = (u64::from(pc & !0x1f) + 0x20).min(end);
    while lo > first && ok((lo - 1) as u32) {
        lo = (lo - 0x20).max(first);
    }
    while hi < end && ok(hi as u32) {
        hi = (hi + 0x20).min(end);
    }
    Some((lo as u32, (hi - lo) as u32))
}

const ACCESSES: [Access; 3] = [Access::Read, Access::Write, Access::Fetch];

/// Every answer the kept spans give is the region walk's — for both ends of
/// an access, at every priority — across random configurations changed as
/// it goes; every span is one answer throughout and lies on 32-byte lines
/// inside its page; and a fetch run found a span at a time is the one found
/// a granule at a time.
#[test]
fn the_kept_mpu_answers_are_the_region_walks() {
    #[cfg_attr(not(feature = "cpu-arm-v8m"), allow(unused_mut))]
    let mut parts = alloc::vec![false];
    #[cfg(feature = "cpu-arm-v8m")]
    parts.push(true);
    for v8 in parts {
        for seed in 0..300u64 {
            let mut rng = Rng::new(seed + if v8 { 1 << 32 } else { 0 });
            let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
            #[cfg(feature = "cpu-arm-v8m")]
            if v8 {
                sys = sys.with_v8m();
            }
            for _ in 0..12 {
                reconfigure(&mut rng, &mut sys);
            }
            sys.mpu_ctrl |= 1;
            let mut spans = MpuSpans::new();
            for step in 0..600 {
                if rng.chance(4) {
                    reconfigure(&mut rng, &mut sys);
                    // What a store to the System Control Space does.
                    spans.forget();
                }
                if !sys.mpu_enabled() {
                    // The cache is asked only with the MPU on.
                    sys.mpu_ctrl |= 1;
                    spans.forget();
                }
                let addr = random_addr(&mut rng, &sys);
                let access = rng.pick(&ACCESSES);
                let privileged = rng.chance(50);
                let bytes = rng.pick(&[1u32, 2, 4]);
                let prio = rng.pick(&[-3i32, -2, -1, 0, 1, 64, 255]);
                let last = addr.wrapping_add(bytes - 1);
                let want = sys.mpu_permits(addr, access, privileged, prio)
                    && sys.mpu_permits(last, access, privileged, prio);
                let mut asked = false;
                let got = spans.check(&sys, addr, bytes, access, privileged, || {
                    asked = true;
                    prio
                });
                let case = alloc::format!(
                    "v8 {v8} seed {seed} step {step}: {access:?} of {bytes} at {addr:#010x}, \
                     privileged {privileged}, priority {prio}, ctrl {:#x}",
                    sys.mpu_ctrl
                );
                assert_eq!(got, want, "{case}");
                // An access allowed without the priority — a data access,
                // or anything with `HFNMIENA` set — is allowed at every
                // priority.
                if got && !asked {
                    assert!(
                        access != Access::Fetch || sys.mpu_ctrl & 0b10 != 0,
                        "{case}"
                    );
                    for p in [-3, -1, 0, 255] {
                        assert!(
                            sys.mpu_permits(addr, access, privileged, p),
                            "{case} at {p}"
                        );
                    }
                }
                // What `Exec::plain` relies on.
                if spans.kept(addr, access, privileged) == Some(true) {
                    assert!(sys.mpu_permits(addr, access, privileged, 0), "{case}: kept");
                }

                // The span is one answer, on 32-byte lines, in the page.
                let (first, len) = sys.mpu_span(addr);
                assert!(len > 0 && first & 0x1f == 0 && len & 0x1f == 0, "{case}");
                assert!(addr.wrapping_sub(first) < len, "{case}: holds addr");
                assert_eq!(first & !0xfff, addr & !0xfff, "{case}: one page");
                assert!(u64::from(first) + u64::from(len) <= u64::from(addr & !0xfff) + 0x1000);
                for _ in 0..4 {
                    let other = first + rng.below(u64::from(len)) as u32;
                    for a in ACCESSES {
                        for p in [false, true] {
                            for prio in [-1, 0] {
                                assert_eq!(
                                    sys.mpu_permits(other, a, p, prio),
                                    sys.mpu_permits(first, a, p, prio),
                                    "{case}: span {first:#x}+{len:#x} at {other:#x}, \
                                     {a:?} privileged {p} priority {prio}"
                                );
                            }
                        }
                    }
                }

                // The fetch run, inside the page or inside a random range.
                let pc = addr & !1;
                let run = if rng.chance(50) {
                    (pc & !0xfff, 0x1000)
                } else {
                    let lo = pc.saturating_sub(rng.below(0x3000) as u32);
                    let len = (pc - lo).saturating_add(2 + rng.below(0x3000) as u32);
                    (lo, len)
                };
                assert_eq!(
                    spans.fetch_run(&sys, pc, run, privileged),
                    fetch_run_by_granule(&sys, pc, run, privileged),
                    "{case}: fetch run in {run:x?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The same from inside a guest
// ---------------------------------------------------------------------------

/// The guest, assembled with `arm-none-eabi-as -mcpu=cortex-m4` and linked
/// at `0x100`: a table-driven loop at `0x100`, the fault handler at `0x180`
/// and the `SVCall` handler at `0x200`.
///
/// The loop takes `{op, addr, value}` triples from `r4` up to `r7`, and
/// `TBB`s to the op, each of which ends folding `r3` into `r8`:
///
/// ```text
/// 0 ldr r3, [r1]        5 strt r2, [r1]
/// 1 str r2, [r1]        6 msr control, r5 ; ldr r3, [r1] ; str r2, [r1] ; svc #0
/// 2 ldrh r3, [r1]       7 cpsid f ; ldr r3, [r1] ; str r2, [r1] ; cpsie f
/// 3 strb r2, [r1]       8 blx r1
/// 4 ldrt r3, [r1]       9 ldm r1, {r3, r6} ; eor r3, r3, r6
/// ```
///
/// and parks at `b .` (`0x158`) at the end. The fault handler folds
/// `CFSR`, `HFSR`, `MMFAR` and `BFAR` into the word at `0x20000004`,
/// clearing the first two, counts the fault at `0x20000008`, and returns
/// past the faulting instruction — or, for a fetch from `0x1000` up, to
/// the `BLX` that made it. `SVCall` clears `CONTROL.nPRIV`.
const GUEST: [u16; 136] = [
    0x42bc, 0xd029, 0xcc07, 0xe8df, 0xf000, 0x0705, 0x0b09, 0x100d, //
    0x1913, 0x201e, 0x680b, 0xe01c, 0x600a, 0xe01a, 0x880b, 0xe018, //
    0x700a, 0xe016, 0xf851, 0x3e00, 0xe013, 0xf841, 0x2e00, 0xe010, //
    0xf385, 0x8814, 0x680b, 0x600a, 0xdf00, 0xe00a, 0xb671, 0x680b, //
    0x600a, 0xb661, 0xe005, 0x4788, 0xe003, 0xe891, 0x0048, 0xea83, //
    0x0306, 0xea83, 0x08f8, 0xe7d3, 0xe7fe, 0xbf00, 0xf3af, 0x8000, //
    0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, //
    0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, //
    0x4813, 0x6801, 0x6001, 0x6842, 0x6042, 0x68c3, 0xf8d0, 0xc010, //
    0x4051, 0x4059, 0xea81, 0x010c, 0xf04f, 0x5000, 0x6842, 0xea81, //
    0x1272, 0x6042, 0x6882, 0x3201, 0x6082, 0xf3ef, 0x8008, 0x6981, //
    0xf5b1, 0x5f80, 0xd304, 0x6941, 0xf021, 0x0101, 0x6181, 0x4770, //
    0x880a, 0x0ad2, 0x2a1d, 0xbf2c, 0x3104, 0x3102, 0x6181, 0x4770, //
    0xed28, 0xe000, 0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, //
    0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, //
    0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, 0xf3af, 0x8000, //
    0xf3ef, 0x8014, 0xf020, 0x0001, 0xf380, 0x8814, 0x4770, 0xbf00, //
];

/// Where the loop parks when the table is done.
const DONE: u32 = 0x158;
const SRAM: u32 = 0x2000_0000;
/// The op table, in SRAM.
const TABLE: u32 = SRAM + 0x400;
/// The most ops a table holds: up to the end of the first 4 KiB of SRAM.
const MAX_OPS: usize = (0xc00 / 12) as usize;

/// One `{op, addr, value}` triple.
type Op = (u32, u32, u32);

/// The machine the guest runs on: 8 KiB of RAM at zero — the vectors, the
/// guest and its stack below `0x1000`, and above it `BX LR` everywhere, the
/// code `BLX` lands on — and 8 KiB of SRAM: the fault digest and the table
/// below `0x20001000`, and above it the data the ops load and store.
/// Nothing else is mapped, so the rest of the address space is a bus fault.
fn guest_core(cfg: Config, engine: Engine, ops: &[Op]) -> Arc<ArmV7m> {
    let ram = Arc::new(RamStore::new(0x2000));
    let put =
        |store: &RamStore, at: u32, bytes: &[u8]| store.write_at(u64::from(at), bytes).unwrap();
    put(&ram, 0, &0x1000u32.to_le_bytes());
    put(&ram, 4, &0x101u32.to_le_bytes());
    for n in 2..48u32 {
        let handler: u32 = if n == u32::from(Exception::SVCALL.0) {
            0x201
        } else {
            0x181
        };
        put(&ram, n * 4, &handler.to_le_bytes());
    }
    for (i, half) in GUEST.iter().enumerate() {
        put(&ram, 0x100 + 2 * i as u32, &half.to_le_bytes());
    }
    for at in (0x1000..0x2000).step_by(2) {
        put(&ram, at, &0x4770u16.to_le_bytes());
    }
    let sram = Arc::new(RamStore::new(0x2000));
    for (i, &(op, addr, value)) in ops.iter().enumerate() {
        let at = TABLE - SRAM + 12 * i as u32;
        put(&sram, at, &op.to_le_bytes());
        put(&sram, at + 4, &addr.to_le_bytes());
        put(&sram, at + 8, &value.to_le_bytes());
    }
    for at in (0x1000..0x2000).step_by(4) {
        put(&sram, at, &(at.wrapping_mul(0x9e37_79b9)).to_le_bytes());
    }
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
    space.topology().map(Region::ram("ram", ram), 0).unwrap();
    space
        .topology()
        .map(Region::ram("sram", sram), u64::from(SRAM))
        .unwrap();
    let cpu = Arc::new(ArmV7m::new(cfg).with_engine(engine));
    cpu.attach_space(Arc::new(space));
    // The reset sequence; then the loop's registers.
    cpu.step();
    cpu.set_reg(4, TABLE);
    cpu.set_reg(7, TABLE + 12 * ops.len() as u32);
    cpu.set_reg(5, 1);
    let v8 = cpu.with_sys(|s| is_v8m(s));
    cpu.with_sys(|s| {
        // MemManage, BusFault, UsageFault and (v8) SecureFault handled
        // as themselves.
        s.shcsr |= 0xf << 16;
        if !v8 {
            // PMSAv7: the guest's own memory in the two highest regions,
            // which win wherever they overlap the six the ops program.
            s.mpu_rbar[6] = 0;
            s.mpu_rasr[6] = (0b011 << 24) | (11 << 1) | 1; // 4 KiB, RWX for all
            s.mpu_rbar[7] = SRAM;
            s.mpu_rasr[7] = (1 << 28) | (0b011 << 24) | (11 << 1) | 1; // 4 KiB, RW
        }
    });
    cpu
}

/// A random program for the guest. On PMSAv7 the ops program regions 0-5
/// and leave 6 and 7 alone; on PMSAv8, where overlapping regions fault,
/// they place regions only over the code above `0x1000` and the data above
/// `0x20001000`, and keep `PRIVDEFENA` set, so the guest's own memory is
/// the background region's. Accesses that could lock the core up — under
/// `FAULTMASK` with the MPU in force there — are not generated.
fn random_program(rng: &mut Rng, v8: bool) -> Vec<Op> {
    let mut ops = Vec::new();
    // What MPU_CTRL holds, as the ops leave it.
    let mut ctrl = 0u32;
    let data = |rng: &mut Rng| -> u32 {
        match rng.below(8) {
            0..=3 => 0x2000_1000 + rng.below(0x1000) as u32,
            4 => 0x2000_2000 + rng.below(0x2000) as u32, // unmapped
            5 => 0x4000_0000 + rng.below(0x100) as u32,
            6 => rng
                .pick(&ANCHORS)
                .wrapping_add(rng.below(64) as u32)
                .wrapping_sub(32),
            _ => 0x1000 + rng.below(0x1000) as u32, // the code, for loads
        }
    };
    let mpu_store = |rng: &mut Rng, ctrl: &mut u32, ops: &mut Vec<Op>| {
        let (addr, value) = match rng.below(5) {
            0 => {
                let mut v = rng.word() & 7 | u32::from(rng.chance(80));
                if v8 {
                    v |= 0b100;
                }
                *ctrl = v;
                (MPU_CTRL, v)
            }
            1 => (MPU_RNR, rng.below(if v8 { 8 } else { 6 }) as u32),
            _ => {
                let alias = rng.below(4) as u32;
                let rbar = rng.chance(50);
                let addr = if alias == 0 {
                    if rbar { MPU_RBAR } else { MPU_RASR }
                } else {
                    MPU_ALIASES + 8 * (alias - 1) + if rbar { 0 } else { 4 }
                };
                if v8 {
                    // Never half a region: switched off, based, then
                    // limited — a base or a limit left over from another
                    // window would stretch a region over the guest.
                    let window = if rng.chance(40) {
                        (0x0000_1000, 0x0000_2000)
                    } else {
                        (0x2000_1000, 0x2000_4000)
                    };
                    let (b, l) = random_v8_pair(rng, window);
                    let rbar_at = if rbar { addr } else { addr - 4 };
                    ops.push((1, rbar_at + 4, 0));
                    ops.push((1, rbar_at, b));
                    (rbar_at + 4, l)
                } else if rbar {
                    let region = rng.chance(30).then(|| rng.below(6) as u32);
                    (addr, random_rbar_v7(rng, region))
                } else {
                    (addr, random_rasr(rng))
                }
            }
        };
        ops.push((1, addr, value));
    };
    // Some regions first, and the MPU on.
    for _ in 0..16 {
        mpu_store(rng, &mut ctrl, &mut ops);
    }
    ctrl = 1 | (rng.word() & 6) | if v8 { 0b100 } else { 0 };
    ops.push((1, MPU_CTRL, ctrl));
    while ops.len() < MAX_OPS {
        let op = match rng.below(20) {
            0..=2 => {
                mpu_store(rng, &mut ctrl, &mut ops);
                continue;
            }
            3..=5 => (0, data(rng), 0),
            6..=7 => (1, store_addr(rng), rng.word()),
            8 => (2, data(rng), 0),
            9 => (3, 0x2000_1000 + rng.below(0x1000) as u32, rng.word()),
            10 => (4, data(rng), 0),
            11 => (5, 0x2000_1000 + rng.below(0x1000) as u32, rng.word()),
            12 if !v8 => (6, store_addr(rng), rng.word()),
            13 if ctrl & 0b11 != 0b11 => {
                // Under FAULTMASK: only where nothing can refuse — the MPU
                // off or bypassed there, and mapped RAM.
                (7, 0x2000_1000 + rng.below(0x1000) as u32, rng.word())
            }
            14..=16 => {
                let target = match rng.below(6) {
                    0..=3 => 0x1000 + (rng.below(0x800) as u32) * 2,
                    4 => 0x4000_0000 + (rng.below(0x80) as u32) * 2,
                    _ => 0x6000_0000 + (rng.below(0x80) as u32) * 2,
                };
                (8, target | 1, 0)
            }
            17 => (9, data(rng) & !3, 0),
            _ => (0, random_addr_in(rng), 0),
        };
        ops.push(op);
    }
    // A region's three stores can run past the end; the last of them go.
    ops.truncate(MAX_OPS);
    ops
}

/// Where a store may go: the data above `0x20001000` mostly, and sometimes
/// nowhere mapped or a peripheral — never the guest's code or table.
fn store_addr(rng: &mut Rng) -> u32 {
    match rng.below(10) {
        0 => 0x2000_2000 + rng.below(0x2000) as u32,
        1 => 0x4000_0000 + rng.below(0x100) as u32,
        _ => 0x2000_1000 + rng.below(0x1000) as u32,
    }
}

/// Somewhere a load may go that no other generator aims at: the System
/// Control Space's MPU block, and anywhere at all.
fn random_addr_in(rng: &mut Rng) -> u32 {
    if rng.chance(50) {
        0xe000_ed90 + 4 * rng.below(12) as u32
    } else {
        rng.word()
    }
}

/// Everything the guest's run leaves behind that the cache could have
/// changed: the registers, the fault digest and count, the data it stored,
/// and the fault status and MPU registers.
fn outcome(cpu: &ArmV7m) -> Vec<u32> {
    let mut out: Vec<u32> = cpu.regs().r.to_vec();
    out.push(cpu.regs().xpsr);
    let space = cpu.space().unwrap();
    for at in (SRAM..SRAM + 0x10)
        .chain(SRAM + 0x1000..SRAM + 0x2000)
        .step_by(4)
    {
        let word = space
            .read(
                u64::from(at),
                crate::core::value::Width::U32,
                crate::core::space::MemAttrs::DEBUG,
            )
            .unwrap();
        out.push(word as u32);
    }
    cpu.with_sys(|s| {
        out.extend([s.cfsr, s.hfsr, s.mmfar, s.bfar, s.mpu_ctrl, s.mpu_rnr]);
        out.extend(s.mpu_rbar);
        out.extend(s.mpu_rasr);
    });
    out
}

/// Run until the loop parks, a step at a time or in one budget.
fn finish(cpu: &ArmV7m, stepped: bool) {
    if stepped {
        for _ in 0..200_000 {
            if cpu.pc() == DONE || cpu.is_locked_up() {
                break;
            }
            cpu.step();
        }
    } else {
        cpu.run_budget(400_000);
    }
    assert!(!cpu.is_locked_up(), "the guest locked up");
    assert_eq!(cpu.pc(), DONE, "the guest finished its table");
}

#[test]
fn a_guest_under_a_changing_mpu_sees_the_same_with_and_without_kept_answers() {
    #[cfg_attr(not(feature = "cpu-arm-v8m"), allow(unused_mut))]
    let mut configs = alloc::vec![(Config::CORTEX_M4, false)];
    #[cfg(feature = "cpu-arm-v8m")]
    configs.extend([
        (Config::CORTEX_M33, true),
        (
            Config::CORTEX_M33.with_security(super::Security::TrustZone),
            true,
        ),
    ]);
    let mut faults = 0;
    for (cfg, v8) in configs {
        for seed in 0..24u64 {
            let mut rng = Rng::new(seed ^ 0x5eed);
            let ops = random_program(&mut rng, v8);
            let cold = guest_core(cfg, Engine::Interp, &ops);
            finish(&cold, true);
            let want = outcome(&cold);
            // `r0`-`r15`, `xPSR`, then the word at SRAM and the digest
            // before the count.
            faults += want[19];
            let warm = guest_core(cfg, Engine::Interp, &ops);
            finish(&warm, false);
            assert_eq!(outcome(&warm), want, "{cfg:?} seed {seed}: one budget");
            #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
            for engine in [Engine::Jit, Engine::JitHost] {
                let core = guest_core(cfg, engine, &ops);
                finish(&core, false);
                assert_eq!(outcome(&core), want, "{cfg:?} seed {seed}: {engine:?}");
            }
        }
    }
    // The programs do fault, and often: the point is the refusals.
    assert!(faults > 1000, "only {faults} faults taken");
}
