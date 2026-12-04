//! The Cortex-M7's level-1 memory system (`super::cache`): its registers,
//! the coherent model's promise that nothing changes, and the incoherent
//! model's stale and dirty lines — the behaviour a DMA driver that forgets
//! its maintenance trips over on the part.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::device::Device;
use crate::core::props::{Props, Value};
use crate::core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};
use crate::core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::cache::{self, CacheMode, L1};
use super::sys::{Exception, in_ppb};
use super::{ArmV7m, CLASS, Config};

/// Code, vectors and the two gadgets, in the Code region (write-through).
const ROM: u32 = 0;
/// RAM in the SRAM region (write-back, write-allocate), where a DTCM would
/// be.
const SRAM: u32 = 0x2000_0000;
/// RAM further up the SRAM region, where an STM32H7 has its AXI SRAM.
const AXI: u32 = 0x2400_0000;
const LEN: u64 = 0x1_0000;
const ENTRY: u32 = 0x200;
const STACK: u32 = 0x2000_8000;
/// `LDR r0,[r1]`, then `B .`.
const LOAD: u32 = 0x180;
/// `STR r0,[r1]`, then `B .`.
const STORE: u32 = 0x184;

struct Harness {
    cpu: Arc<ArmV7m>,
    sram: Arc<RamStore>,
    axi: Arc<RamStore>,
}

impl Harness {
    fn new(cfg: Config) -> Harness {
        let rom = Arc::new(RamStore::new(LEN));
        rom.write_at(0, &STACK.to_le_bytes()).unwrap();
        rom.write_at(4, &(ENTRY | 1).to_le_bytes()).unwrap();
        rom.write_at(0x100, &0xe7feu16.to_le_bytes()).unwrap();
        for n in 2..48u64 {
            rom.write_at(n * 4, &0x101u32.to_le_bytes()).unwrap();
        }
        rom.write_at(u64::from(ENTRY), &0xe7feu16.to_le_bytes())
            .unwrap();
        for (at, insn) in [(LOAD, 0x6808u16), (STORE, 0x6008)] {
            rom.write_at(u64::from(at), &insn.to_le_bytes()).unwrap();
            rom.write_at(u64::from(at) + 2, &0xe7feu16.to_le_bytes())
                .unwrap();
        }
        let sram = Arc::new(RamStore::new(LEN));
        let axi = Arc::new(RamStore::new(LEN));
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        let mut topo = space.topology();
        topo.map(Region::ram("rom", rom), u64::from(ROM)).unwrap();
        topo.map(Region::ram("sram", Arc::clone(&sram)), u64::from(SRAM))
            .unwrap();
        topo.map(Region::ram("axi", Arc::clone(&axi)), u64::from(AXI))
            .unwrap();
        drop(topo);
        let cpu = Arc::new(ArmV7m::new(cfg));
        cpu.attach_space(Arc::new(space));
        cpu.step();
        Harness { cpu, sram, axi }
    }

    /// An M7 with the incoherent cache and nothing else changed.
    fn incoherent() -> Harness {
        Harness::new(Config::CORTEX_M7.with_l1(L1 {
            mode: CacheMode::Incoherent,
            ..L1::CORTEX_M7
        }))
    }

    fn via(&self, gadget: u32, addr: u32, value: u32) -> u32 {
        let saved = self.cpu.regs();
        self.cpu.set_reg(0, value);
        self.cpu.set_reg(1, addr);
        self.cpu.set_pc(gadget);
        self.cpu.step();
        assert_eq!(
            self.cpu.current_exception(),
            Exception::THREAD,
            "the access to {addr:#x} faulted"
        );
        let out = self.cpu.reg(0);
        self.cpu.set_regs(saved);
        out
    }

    /// A load through the core.
    fn load(&self, addr: u32) -> u32 {
        self.via(LOAD, addr, 0)
    }

    /// A store through the core — to memory, or to a System Control Space
    /// register, which is how a maintenance operation is issued.
    fn store(&self, addr: u32, value: u32) {
        self.via(STORE, addr, value);
    }

    /// What memory holds, as another bus master would read it.
    fn memory(&self, addr: u32) -> u32 {
        let (store, at) = self.store_for(addr);
        let mut b = [0u8; 4];
        store.read_at(at, &mut b).unwrap();
        u32::from_le_bytes(b)
    }

    /// Write memory behind the core's back: a DMA engine.
    fn dma_write(&self, addr: u32, value: u32) {
        let (store, at) = self.store_for(addr);
        store.write_at(at, &value.to_le_bytes()).unwrap();
    }

    fn store_for(&self, addr: u32) -> (&RamStore, u64) {
        if addr >= AXI {
            (&self.axi, u64::from(addr - AXI))
        } else {
            (&self.sram, u64::from(addr - SRAM))
        }
    }

    fn scs(&self, addr: u32) -> u32 {
        assert!(in_ppb(addr));
        self.cpu.with_sys(|s| s.read_word(addr, true).unwrap())
    }

    fn enable_dcache(&self) {
        // What CMSIS `SCB_EnableDCache` does: invalidate every line by set
        // and way, then set `CCR.DC`.
        self.store(cache::CSSELR, 0);
        let ccsidr = self.scs(cache::CCSIDR);
        let sets = ((ccsidr >> 13) & 0x7fff) + 1;
        let ways = ((ccsidr >> 3) & 0x3ff) + 1;
        for set in 0..sets {
            for way in 0..ways {
                self.store(cache::DCISW, (set << 5) | (way << 30));
            }
        }
        let ccr = self.scs(0xe000_ed14);
        self.store(0xe000_ed14, ccr | cache::CCR_DC);
    }
}

#[test]
fn a_cortex_m7_reports_its_caches_and_a_cortex_m4_reports_none() {
    let m7 = Harness::new(Config::CORTEX_M7);
    assert_eq!(m7.load(cache::CLIDR), 0x0900_0003);
    assert_eq!(m7.load(cache::CTR), cache::CTR_CORTEX_M7);
    m7.store(cache::CSSELR, 0);
    assert_eq!(m7.load(cache::CCSIDR), 0xf00f_e019);
    m7.store(cache::CSSELR, 1);
    assert_eq!(m7.load(cache::CCSIDR), 0xf01f_e009);
    // CCR resets with BP and STKALIGN, as the TRM gives it.
    assert_eq!(m7.load(0xe000_ed14), 0x0004_0200);
    m7.store(0xe000_ed14, 0x0004_0200 | cache::CCR_DC | cache::CCR_IC);
    assert_eq!(m7.load(0xe000_ed14), 0x0007_0200);
    // No TCMs on the preset, both enable bits set.
    assert_eq!(m7.load(cache::ITCMCR), 1);

    let m4 = Harness::new(Config::CORTEX_M4);
    assert_eq!(m4.load(cache::CLIDR), 0);
    assert_eq!(m4.load(cache::CTR), 0);
    m4.store(0xe000_ed14, 0x0003_0200);
    assert_eq!(
        m4.load(0xe000_ed14),
        0x200,
        "DC and IC are RAZ/WI without a cache"
    );
}

#[test]
fn the_tcm_registers_report_the_sizes_the_board_gave() {
    let h = Harness::new(Config::CORTEX_M7.with_l1(L1 {
        itcm: 64 * 1024,
        dtcm: 128 * 1024,
        ..L1::CORTEX_M7
    }));
    assert_eq!(h.load(cache::ITCMCR), (0b0111 << 3) | 1);
    assert_eq!(h.load(cache::DTCMCR), (0b1000 << 3) | 1);
    // EN, RMW and RETEN are writable; SZ is not.
    h.store(cache::DTCMCR, 0xffff_ffff);
    assert_eq!(h.load(cache::DTCMCR), (0b1000 << 3) | 0b111);
}

#[test]
fn the_coherent_model_never_shows_stale_data() {
    let h = Harness::new(Config::CORTEX_M7);
    h.enable_dcache();
    assert_eq!(h.load(AXI + 0x40), 0);
    h.dma_write(AXI + 0x40, 0x1234_5678);
    assert_eq!(h.load(AXI + 0x40), 0x1234_5678);
    h.store(AXI + 0x44, 0xcafe);
    assert_eq!(h.memory(AXI + 0x44), 0xcafe);
    // The maintenance operations are accepted.
    h.store(cache::DCIMVAC, AXI + 0x40);
    h.store(cache::ICIALLU, 0);
}

#[test]
fn a_dma_written_buffer_is_stale_until_invalidated() {
    let h = Harness::incoherent();
    h.enable_dcache();
    h.dma_write(AXI + 0x40, 0x1111_1111);
    // The first load fills the line.
    assert_eq!(h.load(AXI + 0x40), 0x1111_1111);
    // The DMA engine writes memory; the core still reads its line.
    h.dma_write(AXI + 0x40, 0x2222_2222);
    h.dma_write(AXI + 0x5c, 0x3333_3333);
    assert_eq!(h.load(AXI + 0x40), 0x1111_1111);
    assert_eq!(h.load(AXI + 0x5c), 0, "the rest of the line is as stale");
    // DCIMVAC on any address in the line throws it away.
    h.store(cache::DCIMVAC, AXI + 0x50);
    assert_eq!(h.load(AXI + 0x40), 0x2222_2222);
    assert_eq!(h.load(AXI + 0x5c), 0x3333_3333);
}

#[test]
fn a_buffer_the_core_wrote_is_unseen_until_cleaned() {
    let h = Harness::incoherent();
    h.enable_dcache();
    h.store(AXI + 0x80, 0xdead_beef);
    assert_eq!(h.load(AXI + 0x80), 0xdead_beef);
    assert_eq!(
        h.memory(AXI + 0x80),
        0,
        "write-back: the bus has not seen it"
    );
    h.store(cache::DCCMVAC, AXI + 0x80);
    assert_eq!(h.memory(AXI + 0x80), 0xdead_beef);
    // Cleaned, not invalidated: a DMA write now is still hidden.
    h.dma_write(AXI + 0x80, 1);
    assert_eq!(h.load(AXI + 0x80), 0xdead_beef);
    // Clean-and-invalidate leaves the bus's value, and a dirty line that is
    // invalidated without a clean is lost, as on the part.
    h.store(AXI + 0x84, 7);
    h.store(cache::DCIMVAC, AXI + 0x84);
    assert_eq!(h.load(AXI + 0x80), 1);
    assert_eq!(h.load(AXI + 0x84), 0);
}

#[test]
fn a_disabled_cache_is_bypassed_and_keeps_its_lines() {
    let h = Harness::incoherent();
    // Not enabled: the bus every time.
    h.store(AXI, 5);
    assert_eq!(h.memory(AXI), 5);
    h.enable_dcache();
    assert_eq!(h.load(AXI), 5);
    h.dma_write(AXI, 6);
    let ccr = h.scs(0xe000_ed14);
    h.store(0xe000_ed14, ccr & !cache::CCR_DC);
    assert_eq!(h.load(AXI), 6);
    h.store(0xe000_ed14, ccr);
    assert_eq!(h.load(AXI), 5, "the line was still there");
}

#[test]
fn write_through_and_device_memory_reach_the_bus() {
    let h = Harness::incoherent();
    h.enable_dcache();
    // The Code region is write-through: a store reaches memory at once, and
    // the line is filled by the load only.
    let ccr = h.scs(0xe000_ed14);
    assert_eq!(h.load(0x0), STACK);
    // CACR.FORCEWT turns the SRAM region write-through too.
    h.store(cache::CACR, cache::CACR_FORCEWT);
    h.store(AXI + 0x100, 9);
    assert_eq!(h.memory(AXI + 0x100), 9);
    h.store(cache::CACR, 0);
    assert_eq!(h.scs(0xe000_ed14), ccr);
}

#[test]
fn an_mpu_region_that_is_not_cacheable_is_always_current() {
    let h = Harness::incoherent();
    // Region 0: the AXI RAM, 64 KiB, full access, TEX=001 C=0 B=0 — Normal
    // non-cacheable, the attribute a DMA buffer is given.
    h.store(0xe000_ed98, 0);
    h.store(0xe000_ed9c, AXI);
    h.store(0xe000_eda0, (0b011 << 24) | (0b001 << 19) | (15 << 1) | 1);
    // Enabled, with the default map behind it.
    h.store(0xe000_ed94, 0b101);
    h.enable_dcache();
    assert_eq!(h.load(AXI), 0);
    h.dma_write(AXI, 42);
    assert_eq!(h.load(AXI), 42);
    // The same RAM marked shareable write-back is not cached either, unless
    // CACR.SIWT asks for it write-through.
    h.store(
        0xe000_eda0,
        (0b011 << 24) | (1 << 18) | (0b001 << 19) | (0b11 << 16) | (15 << 1) | 1,
    );
    h.dma_write(AXI, 43);
    assert_eq!(h.load(AXI), 43);
    // And the SRAM outside the region still is cached, by the default map.
    h.load(SRAM + 0x100);
    h.dma_write(SRAM + 0x100, 1);
    assert_eq!(h.load(SRAM + 0x100), 0);
}

#[test]
fn the_dtcm_is_never_cached() {
    let h = Harness::new(Config::CORTEX_M7.with_l1(L1 {
        mode: CacheMode::Incoherent,
        dtcm: 64 * 1024,
        ..L1::CORTEX_M7
    }));
    h.enable_dcache();
    assert_eq!(h.load(SRAM + 0x200), 0);
    h.dma_write(SRAM + 0x200, 77);
    assert_eq!(h.load(SRAM + 0x200), 77);
    // While the AXI SRAM past it is.
    h.load(AXI + 0x200);
    h.dma_write(AXI + 0x200, 77);
    assert_eq!(h.load(AXI + 0x200), 0);
}

#[test]
fn eviction_writes_a_dirty_line_back() {
    let h = Harness::incoherent();
    h.enable_dcache();
    // Five lines in one set of a four-way cache: 128 sets of 32 bytes, so
    // addresses 4 KiB apart share a set.
    for n in 0..5u32 {
        h.store(AXI + n * 0x1000, 100 + n);
    }
    // The first was the victim, and went to the bus on its way out.
    assert_eq!(h.memory(AXI), 100);
    for n in 1..5u32 {
        assert_eq!(h.memory(AXI + n * 0x1000), 0);
    }
    // DCCISW over every way of set 0 writes the rest back.
    for way in 0..4u32 {
        h.store(cache::DCCISW, way << 30);
    }
    for n in 0..5u32 {
        assert_eq!(h.memory(AXI + n * 0x1000), 100 + n);
    }
}

#[test]
fn an_unaligned_access_goes_through_the_cache_byte_by_byte() {
    let h = Harness::incoherent();
    h.enable_dcache();
    h.store(AXI + 0x3e, 0xaabb_ccdd);
    assert_eq!(h.load(AXI + 0x3e), 0xaabb_ccdd);
    assert_eq!(h.memory(AXI + 0x3c), 0);
    h.store(cache::DCCMVAC, AXI + 0x20);
    h.store(cache::DCCMVAC, AXI + 0x40);
    assert_eq!(h.memory(AXI + 0x3c), 0xccdd_0000);
    assert_eq!(h.memory(AXI + 0x40), 0x0000_aabb);
}

fn snapshot(cpu: &ArmV7m) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        Device::save(cpu, &mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

fn restore(cpu: &ArmV7m, bytes: &[u8]) {
    let reader = StateReader::new(bytes).unwrap();
    let migrations = Migrations::new();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &migrations)
        .unwrap();
    Device::load(cpu, &mut chunk.reader()).unwrap();
}

#[test]
fn a_dirty_line_survives_a_snapshot() {
    let h = Harness::incoherent();
    h.enable_dcache();
    h.store(cache::CACR, cache::CACR_SIWT);
    h.store(AXI + 0x10, 0x5151_5151);
    let bytes = snapshot(&h.cpu);

    let other = Harness::incoherent();
    restore(&other.cpu, &bytes);
    assert_eq!(snapshot(&other.cpu), bytes, "the round trip is exact");
    assert_eq!(other.scs(cache::CACR), cache::CACR_SIWT);
    assert_eq!(other.load(AXI + 0x10), 0x5151_5151);
    assert_eq!(other.memory(AXI + 0x10), 0);
    other.store(cache::DCCMVAC, AXI + 0x10);
    assert_eq!(other.memory(AXI + 0x10), 0x5151_5151);
}

#[test]
fn a_part_without_a_cache_keeps_its_snapshot_shape() {
    // The coherent M7 writes its seven registers and no lines; an M4 writes
    // neither, so every snapshot taken before the cache existed still loads.
    let m4 = Harness::new(Config::CORTEX_M4);
    let m7 = Harness::new(Config::CORTEX_M7);
    let len = |c: &ArmV7m| snapshot(c).len();
    assert_eq!(len(&m7.cpu), len(&m4.cpu) + 7 * 4);
}

#[test]
fn the_properties_configure_the_memory_system() {
    let props = Props::new()
        .with("part", Value::from("cortex-m7"))
        .with("cache", Value::from("incoherent"))
        .with("dcache", Value::Size(8 * 1024))
        .with("itcm", Value::Size(64 * 1024))
        .with("dtcm", Value::Size(128 * 1024));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(
        cpu.config().l1,
        Some(L1 {
            mode: CacheMode::Incoherent,
            icache: 16 * 1024,
            dcache: 8 * 1024,
            itcm: 64 * 1024,
            dtcm: 128 * 1024,
        })
    );
    // A cache on a part that has none is refused, not dropped.
    let m4 = Props::new()
        .with("part", Value::from("cortex-m4"))
        .with("dcache", Value::Size(16 * 1024));
    assert!(ArmV7m::from_props(&m4).is_err());
    let odd = Props::new()
        .with("part", Value::from("cortex-m7"))
        .with("dcache", Value::Size(12 * 1024));
    assert!(ArmV7m::from_props(&odd).is_err());
}
