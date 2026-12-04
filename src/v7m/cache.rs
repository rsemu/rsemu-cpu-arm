//! The Cortex-M7's level-1 memory system: the instruction and data caches,
//! their maintenance operations, and the TCM interfaces.
//!
//! The architecture leaves caches optional and says how software sees one
//! (DDI 0403E.e B2.2, "Caches and memory hierarchy", and B3.2.2's
//! cache-maintenance registers at `0xE000EF50`–`0xE000EF78`); the Cortex-M7 is
//! the one core here that has them, alongside two tightly-coupled memories.
//! What a part has is [`L1`], given to the core as [`Config::l1`](super::Config::l1): `None` on
//! every other preset, so a Cortex-M3, M4 or M33 is exactly what it was —
//! `CLIDR`, `CTR` and `CCSIDR` read zero and `CCR.DC`/`IC` are RAZ/WI.
//!
//! # Two models
//!
//! **Coherent** ([`CacheMode::Coherent`], the default) is the cache a
//! correctly written program cannot tell from none. Every register software
//! uses to drive it is there — `CCR.DC`/`IC`, `CLIDR`, `CTR`, `CCSIDR` behind
//! `CSSELR`, the ten maintenance operations, `ITCMCR`/`DTCMCR`/`CACR` — and
//! CMSIS's `SCB_EnableDCache`, which reads the geometry back to walk every
//! set and way, runs as written. No line is held, so memory is always
//! current, and the load and store paths never look at any of it: a core
//! with this model runs exactly as fast as one without.
//!
//! **Incoherent** ([`CacheMode::Incoherent`]) holds the data cache's lines.
//! A load fills a line from the bus and later loads are served from it; a
//! store to a write-back line stays in the cache, dirty, until it is evicted
//! or cleaned. So another bus master — a DMA engine — that writes a buffer
//! the core has cached is invisible until `DCIMVAC` (or `DCISW`, or
//! `DCCIMVAC`) throws the stale line away, and a buffer the core wrote is
//! not in memory for that engine to read until `DCCMVAC` cleans it. That is
//! the class of bug this mode exists to reproduce: firmware that forgets the
//! maintenance works on the coherent model and fails here, as it does on the
//! part. The cost is paid only while it is switched on — `CCR.DC` set on a
//! part configured this way — when every data access takes the core's long
//! path (`Exec::read_data`), which is where the cache sits.
//!
//! The instruction cache is coherent in both models: `ICIALLU`, `ICIMVAU`
//! and `BPIALL` are accepted and do nothing, because no stale instruction is
//! ever held. Self-modifying code that forgets them works here and not on
//! the part; that is a stated gap, not an accident.
//!
//! # What is cached
//!
//! A line is cacheable by its memory attributes (DDI 0403E.e B3.1, Table
//! B3-1, the default map, and B3.5.7, the MPU's `TEX`/`C`/`B` encoding),
//! looked up as the MPU looks up a permission: the highest-numbered enabled
//! region that holds the address, or the default map when the MPU is off,
//! when no region matches, or while `HFNMIENA` disables it at a negative
//! priority. The level-1 cache uses the *inner* policy. Then the Cortex-M7's
//! own rules (*Arm Cortex-M7 Processor Technical Reference Manual*, DDI 0489,
//! "Memory system" and the `CACR` description):
//!
//! - Shareable Normal memory is not cached, unless `CACR.SIWT` is set, when it
//!   is cached write-through.
//! - `CACR.FORCEWT` makes every write-back region write-through.
//! - The TCMs are never cached: an address in the ITCM window
//!   (`0x00000000`) or the DTCM window (`0x20000000`) of a part that has one
//!   goes straight to the bus.
//!
//! Write-back regions allocate on a read miss and, where the region says
//! write-allocate, on a write miss too; write-through regions allocate on a
//! read miss only and every store reaches the bus. Replacement is
//! round-robin within a set, which the architecture leaves implementation
//! defined and which keeps a run deterministic.
//!
//! # The TCMs
//!
//! The memories themselves are the SoC's RAM, mapped by the board at the two
//! fixed windows (DDI 0489, "TCM interfaces": "The ITCM ... base address
//! 0x00000000", "The DTCM ... base address 0x20000000"). The core's part is
//! knowing they are there: `ITCMCR.SZ`/`DTCMCR.SZ` report their sizes and the
//! cache stays away from them. `ITCMCR.EN`/`DTCMCR.EN` read back what was
//! written and do not unmap anything, and nothing here charges a TCM access
//! differently from any other — this core charges one cycle per access
//! everywhere, which is already what a TCM costs.
//!
//! # Sources
//!
//! ARMv7-M Architecture Reference Manual, DDI 0403E.e: B2.2 (caches and the
//! maintenance operations' semantics), B3.2.2 Table B3-4 (the register
//! addresses), B4.8 (`CLIDR`, `CTR`, `CCSIDR`, `CSSELR`), B3.5.7 (the MPU's
//! memory-attribute encoding) and Table B3-1 (the default memory map).
//! Arm Cortex-M7 Processor Technical Reference Manual, DDI 0489: the cache
//! geometry (two-way instruction cache, four-way data cache, 32-byte lines),
//! the `CTR`, `CLIDR` and `CCR` reset values, the TCM base addresses, and the
//! implementation-defined `ITCMCR`, `DTCMCR`, `AHBPCR`, `CACR`, `AHBSCR` and
//! `ABFSR`. No emulator source of any licence was consulted (`ROADMAP.md`
//! §1).

use alloc::vec;
use alloc::vec::Vec;

use crate::core::error::{Error, Result};
use crate::core::space::{AddressSpace, MemAttrs, MemResult};
use crate::core::state::{ChunkReader, ChunkWriter, Sink, Source};
use crate::core::value::Width;

use super::sys::Sys;

/// How the data cache behaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// Maintenance is accepted and the cache holds nothing: memory is always
    /// current, as it is to a program that maintains the cache correctly.
    Coherent,
    /// The data cache holds lines, so a buffer another master writes is stale
    /// until invalidated and one the core writes is unseen until cleaned.
    Incoherent,
}

/// The level-1 memory system a Cortex-M7 was built with.
///
/// Sizes are in bytes. A cache is 4, 8, 16, 32 or 64 KiB or absent (zero),
/// a TCM a power of two from 4 KiB to 16 MiB or absent — the ranges DDI 0489
/// gives the configuration options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L1 {
    /// Whether the data cache holds lines.
    pub mode: CacheMode,
    /// The instruction cache's size.
    pub icache: u32,
    /// The data cache's size.
    pub dcache: u32,
    /// The ITCM's size, at `0x00000000`.
    pub itcm: u32,
    /// The DTCM's size, at `0x20000000`.
    pub dtcm: u32,
}

/// Where the ITCM is (DDI 0489, "TCM interfaces").
pub const ITCM_BASE: u32 = 0x0000_0000;
/// Where the DTCM is.
pub const DTCM_BASE: u32 = 0x2000_0000;

/// The line length of both caches: eight words (DDI 0489, "L1 caches").
pub const LINE: u32 = 32;
/// The data cache's associativity.
pub const DCACHE_WAYS: u32 = 4;
/// The instruction cache's associativity.
pub const ICACHE_WAYS: u32 = 2;

/// `CCR.DC`: the data cache is enabled (DDI 0403E.e B3.2.8).
pub const CCR_DC: u32 = 1 << 16;
/// `CCR.IC`: the instruction cache is enabled.
pub const CCR_IC: u32 = 1 << 17;
/// `CCR.BP`: branch prediction is enabled. RAO on a Cortex-M7 (DDI 0489,
/// "Configuration and Control Register").
pub const CCR_BP: u32 = 1 << 18;

/// `CTR` on a Cortex-M7 (DDI 0489, "Cache Type Register"): format `0b100`,
/// eight-word lines on both sides (`DminLine` = `IminLine` = 3) and an
/// eight-word writeback granule.
pub const CTR_CORTEX_M7: u32 = 0x8303_c003;

/// `ICIALLU` — invalidate the whole instruction cache.
pub const ICIALLU: u32 = 0xe000_ef50;
/// `ICIMVAU` — invalidate an instruction line by address.
pub const ICIMVAU: u32 = 0xe000_ef58;
/// `DCIMVAC` — invalidate a data line by address, discarding it if dirty.
pub const DCIMVAC: u32 = 0xe000_ef5c;
/// `DCISW` — invalidate a data line by set and way.
pub const DCISW: u32 = 0xe000_ef60;
/// `DCCMVAU` — clean a data line by address, to the point of unification.
pub const DCCMVAU: u32 = 0xe000_ef64;
/// `DCCMVAC` — clean a data line by address, to the point of coherency.
pub const DCCMVAC: u32 = 0xe000_ef68;
/// `DCCSW` — clean a data line by set and way.
pub const DCCSW: u32 = 0xe000_ef6c;
/// `DCCIMVAC` — clean and invalidate a data line by address.
pub const DCCIMVAC: u32 = 0xe000_ef70;
/// `DCCISW` — clean and invalidate a data line by set and way.
pub const DCCISW: u32 = 0xe000_ef74;
/// `BPIALL` — invalidate the branch predictor.
pub const BPIALL: u32 = 0xe000_ef78;

/// `CLIDR`, `CTR`, `CCSIDR` and `CSSELR` (DDI 0403E.e B4.8).
pub const CLIDR: u32 = 0xe000_ed78;
/// `CTR`.
pub const CTR: u32 = 0xe000_ed7c;
/// `CCSIDR`, the geometry of the cache `CSSELR` selects.
pub const CCSIDR: u32 = 0xe000_ed80;
/// `CSSELR`.
pub const CSSELR: u32 = 0xe000_ed84;

/// The Cortex-M7's implementation-defined control registers (DDI 0489,
/// "System control registers").
pub const ITCMCR: u32 = 0xe000_ef90;
/// `DTCMCR`.
pub const DTCMCR: u32 = 0xe000_ef94;
/// `AHBPCR`, the peripheral port's control.
pub const AHBPCR: u32 = 0xe000_ef98;
/// `CACR`, the L1 cache control register.
pub const CACR: u32 = 0xe000_ef9c;
/// `AHBSCR`, the AHB slave port's control.
pub const AHBSCR: u32 = 0xe000_efa0;
/// `ABFSR`, the auxiliary bus fault status register.
pub const ABFSR: u32 = 0xe000_efa8;

/// `CACR.SIWT`: shared memory is cached write-through.
pub const CACR_SIWT: u32 = 1 << 0;
/// `CACR.ECCDIS`.
pub const CACR_ECCDIS: u32 = 1 << 1;
/// `CACR.FORCEWT`: every cacheable region is write-through.
pub const CACR_FORCEWT: u32 = 1 << 2;

/// `xTCMCR.EN`, `RMW` and `RETEN`: the writable bits.
const TCMCR_WRITABLE: u32 = 0b111;

impl L1 {
    /// No caches and no TCMs.
    pub const NONE: L1 = L1 {
        mode: CacheMode::Coherent,
        icache: 0,
        dcache: 0,
        itcm: 0,
        dtcm: 0,
    };

    /// The preset: a 16 KiB instruction cache and a 16 KiB data cache,
    /// coherent, and no TCMs — a TCM's size is the SoC's to state, and a
    /// window the core believed in with nothing mapped behind it would be
    /// worse than none.
    pub const CORTEX_M7: L1 = L1 {
        icache: 16 * 1024,
        dcache: 16 * 1024,
        ..L1::NONE
    };

    /// Check every size against what the configuration options allow.
    ///
    /// # Errors
    ///
    /// [`Error::Property`] naming the property and the value refused.
    pub fn validate(&self) -> Result<()> {
        for (name, size) in [("icache", self.icache), ("dcache", self.dcache)] {
            if !matches!(size, 0 | 4096 | 8192 | 16384 | 32768 | 65536) {
                return Err(Error::Property(alloc::format!(
                    "property `{name}`: a Cortex-M7 cache is 4K, 8K, 16K, 32K or 64K, or 0 for none, not {size}"
                )));
            }
        }
        for (name, size) in [("itcm", self.itcm), ("dtcm", self.dtcm)] {
            if size != 0 && (!size.is_power_of_two() || !(4096..=16 << 20).contains(&size)) {
                return Err(Error::Property(alloc::format!(
                    "property `{name}`: a Cortex-M7 TCM is a power of two from 4K to 16M, or 0 for none, not {size}"
                )));
            }
        }
        Ok(())
    }

    /// `CLIDR`: one level, with an instruction cache, a data cache or both,
    /// and the levels of unification and coherency at 1 when there is any
    /// (DDI 0403E.e B4.8.1; DDI 0489 gives `0x09000003` for both caches).
    #[must_use]
    pub const fn clidr(&self) -> u32 {
        let ctype = (self.icache != 0) as u32 | (((self.dcache != 0) as u32) << 1);
        if ctype == 0 { 0 } else { 0x0900_0000 | ctype }
    }

    /// `CCSIDR` for one cache: write-through, write-back, read- and
    /// write-allocate capable, then the set count, the associativity and the
    /// line length, each minus one (DDI 0403E.e B4.8.3). Zero for a cache
    /// that is not there.
    #[must_use]
    pub const fn ccsidr(&self, instruction: bool) -> u32 {
        let (size, ways) = if instruction {
            (self.icache, ICACHE_WAYS)
        } else {
            (self.dcache, DCACHE_WAYS)
        };
        if size == 0 {
            return 0;
        }
        let sets = size / (ways * LINE);
        // LineSize is log2(words per line) - 2: eight words is 1.
        0xf000_0000 | ((sets - 1) << 13) | ((ways - 1) << 3) | 1
    }

    /// `xTCMCR.SZ` for a TCM of `size` bytes: `0b0000` for none, else
    /// log2(size) - 9, so 4 KiB is `0b0011` (DDI 0489, "TCM control
    /// registers").
    #[must_use]
    pub const fn tcm_sz(size: u32) -> u32 {
        if size == 0 {
            0
        } else {
            size.trailing_zeros() - 9
        }
    }

    /// Whether `addr` is in one of the TCM windows.
    #[inline]
    #[must_use]
    pub const fn in_tcm(&self, addr: u32) -> bool {
        addr.wrapping_sub(ITCM_BASE) < self.itcm || addr.wrapping_sub(DTCM_BASE) < self.dtcm
    }
}

/// The registers the Cortex-M7's level-1 memory system adds to the System
/// Control Space. Guest state, saved with the rest of [`Sys`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct L1Regs {
    /// `CSSELR`: which cache `CCSIDR` describes. Only `InD` is kept; there
    /// is one level.
    pub csselr: u32,
    /// `ITCMCR`'s writable bits.
    pub itcmcr: u32,
    /// `DTCMCR`'s writable bits.
    pub dtcmcr: u32,
    /// `AHBPCR.EN`.
    pub ahbpcr: u32,
    /// `CACR`: `SIWT`, `ECCDIS`, `FORCEWT`.
    pub cacr: u32,
    /// `AHBSCR`: `CTL`, `TPRI` and `INITCOUNT`, stored.
    pub ahbscr: u32,
    /// `ABFSR`. Nothing sets it: there are no asynchronous faults here.
    pub abfsr: u32,
}

impl L1Regs {
    /// The reset values. Both TCMs come up enabled, which is what the
    /// `INITTCMEN` pins of every Cortex-M7 part that has them select —
    /// firmware uses them from its first instruction.
    #[must_use]
    pub const fn reset() -> L1Regs {
        L1Regs {
            csselr: 0,
            itcmcr: 1,
            dtcmcr: 1,
            ahbpcr: 0,
            cacr: 0,
            ahbscr: 0,
            abfsr: 0,
        }
    }

    /// Write the registers into a snapshot.
    pub(super) fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        for v in [
            self.csselr,
            self.itcmcr,
            self.dtcmcr,
            self.ahbpcr,
            self.cacr,
            self.ahbscr,
            self.abfsr,
        ] {
            w.write_u32(v)?;
        }
        Ok(())
    }

    /// Read them back.
    pub(super) fn load(&mut self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.csselr = r.read_u32()? & 1;
        self.itcmcr = r.read_u32()? & TCMCR_WRITABLE;
        self.dtcmcr = r.read_u32()? & TCMCR_WRITABLE;
        self.ahbpcr = r.read_u32()? & 1;
        self.cacr = r.read_u32()? & 0b111;
        self.ahbscr = r.read_u32()?;
        self.abfsr = r.read_u32()?;
        Ok(())
    }
}

impl Sys {
    /// A read of one of the level-1 memory system's registers, or `None` if
    /// `word` is not one — or the part has none.
    pub(super) fn read_word_l1(&self, word: u32) -> Option<u32> {
        let l1 = self.l1?;
        Some(match word {
            CLIDR => l1.clidr(),
            CTR => CTR_CORTEX_M7,
            CCSIDR => l1.ccsidr(self.l1_regs.csselr & 1 != 0),
            CSSELR => self.l1_regs.csselr,
            ITCMCR => self.l1_regs.itcmcr | (L1::tcm_sz(l1.itcm) << 3),
            DTCMCR => self.l1_regs.dtcmcr | (L1::tcm_sz(l1.dtcm) << 3),
            // `AHBPCR.SZ` is the peripheral port's size, a build option the
            // SoC states and this model does not know: zero, "disabled".
            AHBPCR => self.l1_regs.ahbpcr,
            CACR => self.l1_regs.cacr,
            AHBSCR => self.l1_regs.ahbscr,
            ABFSR => self.l1_regs.abfsr,
            // The maintenance operations are write-only.
            ICIALLU..=BPIALL => 0,
            _ => return None,
        })
    }

    /// A write to one of them; `false` if `word` is not one.
    ///
    /// The maintenance operations land here and do nothing: the coherent
    /// model holds no line for them to act on, and the incoherent one is
    /// handled by the core before this is reached, because cleaning a line
    /// is a bus write and only the core has the bus.
    pub(super) fn write_word_l1(&mut self, word: u32, value: u32) -> bool {
        if self.l1.is_none() {
            return false;
        }
        let regs = &mut self.l1_regs;
        match word {
            CLIDR | CTR | CCSIDR => {}
            // `Level` is RAZ/WI with one level of cache.
            CSSELR => regs.csselr = value & 1,
            ITCMCR => regs.itcmcr = value & TCMCR_WRITABLE,
            DTCMCR => regs.dtcmcr = value & TCMCR_WRITABLE,
            AHBPCR => regs.ahbpcr = value & 1,
            CACR => regs.cacr = value & (CACR_SIWT | CACR_ECCDIS | CACR_FORCEWT),
            AHBSCR => regs.ahbscr = value & 0xffff_f803,
            // Write-one-to-clear.
            ABFSR => regs.abfsr &= !value,
            ICIALLU..=BPIALL => {}
            _ => return false,
        }
        true
    }

    /// Which `CCR` bits a write may set on this part beyond the
    /// architecture's: `DC` and `IC`, each only where the cache exists.
    pub(super) fn ccr_l1_writable(&self) -> u32 {
        self.l1.map_or(0, |l1| {
            (if l1.dcache != 0 { CCR_DC } else { 0 }) | (if l1.icache != 0 { CCR_IC } else { 0 })
        })
    }

    /// The `CCR` bits a part with a level-1 memory system reads as one:
    /// `BP`.
    pub(super) fn ccr_l1_fixed(&self) -> u32 {
        if self.l1.is_some() { CCR_BP } else { 0 }
    }

    /// The memory attributes at `addr`, as the level-1 cache reads them:
    /// how a line there may be held, or `None` if it may not.
    ///
    /// `priority` is the PE's execution priority, for `HFNMIENA`. Whether
    /// the access is *permitted* is the MPU check's business, made before
    /// this is asked.
    #[must_use]
    pub fn cache_policy(&self, addr: u32, priority: i32) -> Option<Policy> {
        let l1 = self.l1?;
        if l1.dcache == 0 || l1.in_tcm(addr) {
            return None;
        }
        let mpu_live = self.mpu_enabled() && !(priority < 0 && self.mpu_ctrl & 0b10 == 0);
        let policy = match mpu_live.then(|| self.mpu_region_rasr(addr)).flatten() {
            Some(rasr) => {
                let tex = (rasr >> 19) & 7;
                let s = rasr & (1 << 18) != 0;
                let cb = (rasr >> 16) & 3;
                let inner = match (tex, cb) {
                    (0b000, 0b10) => Policy::WriteThrough,
                    (0b000, 0b11) => Policy::WriteBack { allocate: false },
                    (0b001, 0b11) => Policy::WriteBack { allocate: true },
                    // `TEX = 1AA`: the inner policy is `CB`.
                    (0b100..=0b111, 0b01) => Policy::WriteBack { allocate: true },
                    (0b100..=0b111, 0b10) => Policy::WriteThrough,
                    (0b100..=0b111, 0b11) => Policy::WriteBack { allocate: false },
                    // Strongly-ordered, Device, Normal non-cacheable and the
                    // reserved encodings.
                    _ => return None,
                };
                if s {
                    // DDI 0489, `CACR.SIWT`: shared memory is not cached
                    // unless this asks for it write-through.
                    if self.l1_regs.cacr & CACR_SIWT == 0 {
                        return None;
                    }
                    Policy::WriteThrough
                } else {
                    inner
                }
            }
            // The default map (DDI 0403E.e Table B3-1), which is also the
            // background region the MPU falls back on: Code and the
            // 0x80000000 RAM region write-through, SRAM and the 0x60000000
            // RAM region write-back write-allocate, everything else Device
            // or Strongly-ordered.
            None => match addr >> 29 {
                0 | 4 => Policy::WriteThrough,
                1 | 3 => Policy::WriteBack { allocate: true },
                _ => return None,
            },
        };
        if self.l1_regs.cacr & CACR_FORCEWT != 0 {
            return Some(Policy::WriteThrough);
        }
        Some(policy)
    }
}

/// How a cacheable line is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Allocated on a read miss; every store also goes to the bus.
    WriteThrough,
    /// A store to a held line stays in the cache until the line is cleaned
    /// or evicted. `allocate`: a store miss fills the line first, rather
    /// than going to the bus.
    WriteBack {
        /// Write-allocate.
        allocate: bool,
    },
}

/// A line's tag word: its address, with these two flags in the low bits a
/// line address leaves clear.
const VALID: u32 = 1;
/// The line holds a store the bus has not seen.
const DIRTY: u32 = 2;

/// The incoherent model's data cache: the lines it holds, their contents,
/// and the replacement pointer of each set.
///
/// Guest state — a dirty line is data that exists nowhere else — so it is
/// saved and restored with the core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DCache {
    /// How many sets.
    sets: u32,
    /// One tag word per line, set-major: `set * ways + way`.
    tags: Vec<u32>,
    /// [`LINE`] bytes per line, in the same order.
    data: Vec<u8>,
    /// The way each set replaces next.
    victim: Vec<u8>,
}

impl DCache {
    /// An empty cache of `size` bytes.
    #[must_use]
    pub fn new(size: u32) -> DCache {
        let sets = size / (DCACHE_WAYS * LINE);
        let lines = (sets * DCACHE_WAYS) as usize;
        DCache {
            sets,
            tags: vec![0; lines],
            data: vec![0; lines * LINE as usize],
            victim: vec![0; sets as usize],
        }
    }

    /// Which set `addr` belongs to.
    #[inline]
    const fn set_of(&self, addr: u32) -> u32 {
        (addr / LINE) % self.sets
    }

    /// The slot holding `addr`'s line, if one does.
    fn lookup(&self, addr: u32) -> Option<usize> {
        let line = addr & !(LINE - 1);
        let first = (self.set_of(addr) * DCACHE_WAYS) as usize;
        (first..first + DCACHE_WAYS as usize)
            .find(|&k| self.tags[k] & !(LINE - 1) == line && self.tags[k] & VALID != 0)
    }

    /// The bytes of slot `k`.
    fn bytes(&self, k: usize) -> &[u8] {
        &self.data[k * LINE as usize..(k + 1) * LINE as usize]
    }

    /// Write a dirty slot back to the bus and mark it clean.
    ///
    /// A refused write-back is dropped: on the part it is an asynchronous
    /// bus fault (`ABFSR`), which this core does not raise, and the line
    /// was filled from the same address, so a refusal means the map moved
    /// underneath it.
    fn clean_slot(&mut self, space: &AddressSpace, k: usize, attrs: MemAttrs) {
        if self.tags[k] & (VALID | DIRTY) != VALID | DIRTY {
            return;
        }
        let line = self.tags[k] & !(LINE - 1);
        let _ = space.write_bytes(u64::from(line), self.bytes(k), attrs);
        self.tags[k] &= !DIRTY;
    }

    /// Fill a slot for `addr`'s line from the bus, evicting what the set's
    /// replacement pointer names. `None` if the bus refuses the fill — a
    /// region that does not take bursts, or nothing there — in which case
    /// nothing was evicted and the access goes to the bus uncached.
    fn allocate(&mut self, space: &AddressSpace, addr: u32, attrs: MemAttrs) -> Option<usize> {
        let line = addr & !(LINE - 1);
        let mut fill = [0u8; LINE as usize];
        space.read_bytes(u64::from(line), &mut fill, attrs).ok()?;
        let set = self.set_of(addr);
        let first = (set * DCACHE_WAYS) as usize;
        // An invalid way first; otherwise the round-robin pointer.
        let k = (first..first + DCACHE_WAYS as usize)
            .find(|&k| self.tags[k] & VALID == 0)
            .unwrap_or_else(|| {
                let way = self.victim[set as usize];
                self.victim[set as usize] = (way + 1) % DCACHE_WAYS as u8;
                first + usize::from(way)
            });
        self.clean_slot(space, k, attrs);
        self.tags[k] = line | VALID;
        self.data[k * LINE as usize..(k + 1) * LINE as usize].copy_from_slice(&fill);
        Some(k)
    }

    /// A cacheable load of `width` at `addr`, which does not cross a line.
    ///
    /// # Errors
    ///
    /// What the bus answers, when the line could not be filled and the load
    /// went to the bus.
    pub fn read(
        &mut self,
        space: &AddressSpace,
        addr: u32,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        let k = match self.lookup(addr) {
            Some(k) => k,
            None => match self.allocate(space, addr, attrs) {
                Some(k) => k,
                None => return space.read(u64::from(addr), width, attrs),
            },
        };
        let at = (addr % LINE) as usize;
        let endian = space.endian_at(u64::from(addr));
        endian.load(&self.bytes(k)[at..], width)
    }

    /// A cacheable store of `width` at `addr` under `policy`, which does not
    /// cross a line.
    ///
    /// # Errors
    ///
    /// What the bus answers, for a store that reaches it.
    pub fn write(
        &mut self,
        space: &AddressSpace,
        addr: u32,
        width: Width,
        value: u64,
        attrs: MemAttrs,
        policy: Policy,
    ) -> MemResult {
        let k = match (self.lookup(addr), policy) {
            (Some(k), _) => Some(k),
            (None, Policy::WriteBack { allocate: true }) => self.allocate(space, addr, attrs),
            (None, _) => None,
        };
        let Some(k) = k else {
            return space.write(u64::from(addr), width, value, attrs);
        };
        if policy == Policy::WriteThrough {
            // The bus first: a refused store changes nothing, here or there.
            space.write(u64::from(addr), width, value, attrs)?;
        }
        let at = k * LINE as usize + (addr % LINE) as usize;
        let endian = space.endian_at(u64::from(addr));
        endian.store(&mut self.data[at..], width, value)?;
        if policy != Policy::WriteThrough {
            self.tags[k] |= DIRTY;
        }
        Ok(())
    }

    /// A maintenance operation by address: clean the line holding `addr`
    /// if `clean`, then drop it if `invalidate`.
    pub fn by_address(
        &mut self,
        space: &AddressSpace,
        addr: u32,
        clean: bool,
        invalidate: bool,
        attrs: MemAttrs,
    ) {
        let Some(k) = self.lookup(addr) else {
            return;
        };
        if clean {
            self.clean_slot(space, k, attrs);
        }
        if invalidate {
            self.tags[k] = 0;
        }
    }

    /// A maintenance operation by set and way, in the operand format of
    /// DDI 0403E.e B2.2.7: the way in the top log2(ways) bits, the set from
    /// bit log2(line length) up. Bits naming a set or way that does not
    /// exist are ignored, as the architecture permits.
    pub fn by_set_way(
        &mut self,
        space: &AddressSpace,
        operand: u32,
        clean: bool,
        invalidate: bool,
        attrs: MemAttrs,
    ) {
        let way = operand >> (32 - DCACHE_WAYS.trailing_zeros());
        let set = (operand >> LINE.trailing_zeros()) & (self.sets - 1);
        let k = (set * DCACHE_WAYS + way) as usize;
        if clean {
            self.clean_slot(space, k, attrs);
        }
        if invalidate {
            self.tags[k] = 0;
        }
    }

    /// How many lines hold data — valid ones.
    #[must_use]
    pub fn valid_lines(&self) -> usize {
        self.tags.iter().filter(|t| **t & VALID != 0).count()
    }

    /// Write the lines that are valid, and every set's replacement pointer.
    pub(super) fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        w.write_u32(self.valid_lines() as u32)?;
        for (k, tag) in self.tags.iter().enumerate() {
            if tag & VALID != 0 {
                w.write_u32(k as u32)?;
                w.write_u32(*tag)?;
                w.write_all(self.bytes(k))?;
            }
        }
        w.write_bytes(&self.victim)?;
        Ok(())
    }

    /// Read them back into an empty cache of the same geometry.
    pub(super) fn load(&mut self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.tags.fill(0);
        self.data.fill(0);
        let n = r.read_u32()?;
        if n as usize > self.tags.len() {
            return Err(Error::State(alloc::format!(
                "data cache: {n} lines in a {}-line cache",
                self.tags.len()
            )));
        }
        for _ in 0..n {
            let k = r.read_u32()? as usize;
            let tag = r.read_u32()?;
            if k >= self.tags.len()
                || self.set_of(tag) as usize * DCACHE_WAYS as usize != k - k % DCACHE_WAYS as usize
            {
                return Err(Error::State(alloc::format!(
                    "data cache: line {k} cannot hold {tag:#x}"
                )));
            }
            self.tags[k] = tag & (!(LINE - 1) | VALID | DIRTY);
            let bytes = r.take(LINE as usize)?;
            self.data[k * LINE as usize..(k + 1) * LINE as usize].copy_from_slice(bytes);
        }
        let victim = r.read_bytes()?;
        if victim.len() != self.victim.len() {
            return Err(Error::State(alloc::format!(
                "data cache: {} replacement pointers for {} sets",
                victim.len(),
                self.victim.len()
            )));
        }
        self.victim.copy_from_slice(victim);
        for v in &mut self.victim {
            *v %= DCACHE_WAYS as u8;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cortex_m7_geometry_reads_as_the_trm_gives_it() {
        let l1 = L1::CORTEX_M7;
        assert_eq!(l1.clidr(), 0x0900_0003);
        // 16 KiB, four ways, 32-byte lines: 128 sets.
        assert_eq!(l1.ccsidr(false), 0xf00f_e019);
        // 16 KiB, two ways: 256 sets.
        assert_eq!(l1.ccsidr(true), 0xf01f_e009);
        assert_eq!(L1::NONE.clidr(), 0);
        assert_eq!(L1::NONE.ccsidr(false), 0);
    }

    #[test]
    fn tcm_sizes_encode_as_log2_less_nine() {
        assert_eq!(L1::tcm_sz(0), 0);
        assert_eq!(L1::tcm_sz(4096), 0b0011);
        assert_eq!(L1::tcm_sz(64 * 1024), 0b0111);
        assert_eq!(L1::tcm_sz(128 * 1024), 0b1000);
    }

    #[test]
    fn validation_refuses_a_size_the_core_cannot_be_built_with() {
        assert!(L1::CORTEX_M7.validate().is_ok());
        assert!(
            L1 {
                dcache: 12 * 1024,
                ..L1::CORTEX_M7
            }
            .validate()
            .is_err()
        );
        assert!(
            L1 {
                itcm: 3000,
                ..L1::CORTEX_M7
            }
            .validate()
            .is_err()
        );
        assert!(
            L1 {
                dtcm: 128 * 1024,
                ..L1::CORTEX_M7
            }
            .validate()
            .is_ok()
        );
    }
}
