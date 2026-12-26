//! The translated execution engine: [`lift`](super::lift)'s blocks run on
//! `jit`'s dispatcher, with the interpreter underneath everything they
//! cannot do.
//!
//! `engine = "jit"` and `engine = "jit-host"` on `cpu.arm.v7m` select it. It
//! is not a second semantics. `ROADMAP.md` §0 requires a bit-identical state
//! hash across the interpreter and a translated engine for the same guest, so
//! every column a guest, a device or a snapshot can see — registers, `xPSR`,
//! memory, the cycle count, SysTick and `DWT_CYCCNT`, where a fault is taken
//! and what it stacks, where an interrupt is taken, where the scheduler's
//! round ends, and what the idle-loop tracker was told — comes out the same.
//! `liftdiff` is what says so.
//!
//! # A step is more than an instruction, and the host is where the rest is
//!
//! The interpreter's step (`Exec::step`) is three things around an
//! instruction: a prologue that folds the interrupt inputs in and takes an
//! exception or sleeps instead; the instruction; and an epilogue that
//! advances SysTick and `DWT_CYCCNT` by the cycles the step charged. Its
//! caller then tells the idle-loop tracker about the step, drives the core's
//! outputs, and asks whether the stretch's allowance is spent.
//!
//! A block runs many instructions, and all of that still happens for each of
//! them, in [`Host`]:
//!
//! * **at every boundary** the step before it is *closed* — the
//!   counter and event updates ([`Exec::step_epilogue`]) and the idle
//!   tracker's step — and the next one *opened* ([`Exec::begin_insn`]);
//! * **every access** is the interpreter's own load or store
//!   ([`Exec::lifted_load`]), which charges its cycle, publishes the core's
//!   position, makes the access, collects a stall, asks the scheduler whether
//!   its stop moved, and feeds the spin detector and the idle tracker's
//!   hooks — so none of that has a second implementation here. The one
//!   exception is an aligned access to plain RAM under a host backend, which
//!   generated code makes itself through a software TLB and then pays the
//!   same cycle, publish and scheduler question for ([`FastMem`] on
//!   [`Host`] has the conditions);
//! * **the prologue is not repeated**, because it is provably a no-op at a
//!   boundary the block runs through: what it reads — the interrupt inputs,
//!   the pending and active sets, the masks — can only move under a block
//!   through an access that reached a device (the inputs' version moves), a
//!   store to the System Control Space, or SysTick wrapping in an epilogue,
//!   and each of those makes [`IrHost::spent`] true at the next boundary. The
//!   block leaves there, published, and the next step's prologue is the
//!   interpreter's.
//!
//! A backend that defers its bookkeeping (`jit::x86`) does not have to make
//! those closes one at a time. Between two accesses a block's boundaries have
//! nothing but charges among them, and the host says how far such a run can
//! go before any of them could stop it ([`IrHost::headroom`]): the allowance,
//! the clocks before SysTick would wrap into a pend, and the steps the idle
//! tracker would only count down through. A run inside that is handed over
//! whole ([`IrHost::stretch`]) and closed with one epilogue, which is the same
//! state because counting is additive everywhere short of a pending wrap.
//!
//! So a block leaves at exactly the boundaries the interpreter would have
//! done something at: the allowance spent ([`Exec::room`], which an access
//! may have lowered), an input moved, an exception pended, a store into the
//! block's own page, or an idle-tracker step that needs the registers.
//!
//! # Faults are delivered, not restarted
//!
//! An access that faults is the interpreter's, so its trap, its status bits
//! and its cycle are already the interpreter's when the block stops. The
//! state the block publishes is the faulting instruction's boundary — which
//! is what `Exec::execute_one` leaves for every instruction but one: an
//! `LDM` binds each register as it loads it and puts only the base back
//! (DDI 0403E.b B1.5.10). [`Host::loaded`] keeps what the instruction loaded
//! so the engine binds those too, and then the trap is taken with
//! `Exec::deliver` — the interpreter's own `take_trap`, at the instruction's
//! address.
//!
//! Restarting the instruction on the interpreter, which is what
//! `cpu::m68k::engine` does, would make every access before the fault twice:
//! a device register read twice, a refused access counted twice in
//! `State::faults`.
//!
//! # Floating point and the DSP extension
//!
//! `S0`–`S31`, `FPSCR`, `APSR.Q` and `APSR.GE` are slots like the registers,
//! filled when a run starts and written back with them. Their arithmetic is
//! a pure helper (`super::helpers`) into the interpreter's own function for
//! the form, called from generated code like any other value.
//!
//! What a floating-point instruction does before its arithmetic —
//! `ExecuteFPCheck`: the `NOCP` fault, a deferred lazy push, `CONTROL.FPCA`
//! — is not lifted. Whether it would do anything is a property of the core
//! no block can change ([`Exec::fp_ready`]), read when a run starts and made
//! part of every block's key, so a block lifted where it would stops in front
//! of the instruction; the interpreter executes it, and the next run is keyed
//! ready. A `VLDM` that faults part-way binds what it loaded, as `exec` does
//! (`correct_block_load`).
//!
//! # Self-modifying code
//!
//! A cached block is a translation of bytes, and the interpreter fetches
//! every instruction afresh. Three mechanisms keep the two the same:
//!
//! * every store this core makes — from a block or from the interpreter —
//!   reports what it touched (`Exec::watch_stores`), and the block cache
//!   drops every translation of a page written — under each address the
//!   bytes have. RAM can answer at two: an STM32 that has copied code into
//!   SRAM and pointed `SYSCFG_MEMRMP` at it runs it at zero and may rewrite
//!   it at `0x2000_0000`. The space says where its RAM has more than one
//!   name ([`Aliasing`], kept per topology generation, and nothing is lifted
//!   under a generation it is not known for), and a store to one name is
//!   noted at every other;
//! * a store into the running block's own page — through any of its names —
//!   leaves the block at the next boundary, where the instruction that made
//!   it ends;
//! * after an `ISB`, each page blocks were lifted from is compared, at its
//!   first entry, with the bytes they were lifted from ([`Sources`]), and a
//!   page that differs loses its blocks. A second bus master writing code
//!   this core has translated — DMA into RAM it executes from, or a flash
//!   controller erasing pages — is seen only there. The architecture
//!   requires the `ISB` before the new code is executed (DDI 0403E.b
//!   A3.7.3: an `ISB` "ensures that all instructions after the ISB are
//!   fetched from cache or memory after the ISB has completed"), so a guest
//!   that skips it gets what the architecture leaves it; the interpreter is
//!   more coherent than that and this engine is not. A reset empties the
//!   cache.
//!
//! The `ISB` used to empty the cache, which is the same answer at a price a
//! firmware that disables an interrupt (`STR`, `DSB`, `ISB`) around every
//! SPI transfer could not pay: issue #219 measured twelve thousand flushes a
//! second, and the whole working set relifted after each. A comparison is a
//! page's words read through the fetch path's span, once per page per
//! barrier, and nothing at all for a page entered again before the next.
//!
//! # Where a block may run at all
//!
//! [`admissible`]: the core is in Thumb state, its data cache holds no lines
//! (a Cortex-M7's incoherent model is interpreted), and every fetch from the
//! block's page is one the interpreter would make with no check failing and
//! no effect — the MPU (or with it off the default map's execute-never
//! regions) allows the whole page, and the page is plain memory a
//! [`ReadCache`] span covers. Then fetching an instruction is reading bytes,
//! and a block that does not fetch is indistinguishable from one that does.
//! A window a decoder publishes clear is such memory (`core::space`'s
//! `passage`): the STM32 boot alias at zero, which moving the window makes a
//! new topology generation, and so a flushed cache.
//!
//! A page refused because it is not plain memory is remembered under the
//! generation it was found in ([`Refused`]), and a core on it takes the
//! interpreter's own step with nothing of a block's around it — so code run
//! from a device costs what the interpreter costs.
//!
//! # Sources
//!
//! `exec.rs` is the oracle for every number here; DDI 0403E.b for the rules
//! quoted. No emulator source of any licence was opened (`ROADMAP.md` §1).

use ::core::cell::RefCell;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::error::{BusError, Result};
use rsemu_core::space::{AddressSpace, Aliasing, MemAttrs, MemResult, Perms, ReadCache};
use rsemu_core::value::Width;
#[cfg(debug_assertions)]
use rsemu_ir::verify;
use rsemu_ir::{AccessKind, InsnStart, IrHost, MemOp, RegSlot, Stretch};
use rsemu_jit::{
    BlockCache, Context, DirtyPages, Dispatcher, Entry, Epoch, FastMem, Frontend, MemPlan,
    SlotPlan, SlotStorePlan, Stop, StoreLog, Tlb, Translation,
};

use super::exec::{Exec, MpuKey, Pends, Trap, pend_bits, sevonpend_armed};
use super::isa::{Insn, decode_for, is_32bit};
use super::lift::{self, Features};
use super::sys::{Exception, SYST_CSR};
use super::{Arch, Engine, Extensions, Lines, xpsr};

/// How many blocks one call to [`advance`] may run.
///
/// Not the bound on how long a safe point waits — the dispatcher honours a
/// raised exit flag at every block boundary, chained ones included — but on
/// how long the core goes without a pass through its step loop's own
/// bookkeeping: [`CHAIN`] × [`lift::MAX_INSNS`] is 32 768 instructions, a
/// few hundred microseconds of a Cortex-M4 and never more than the budget
/// the run was given. Everything that loop acts on ends a run sooner: an
/// input or a topology that moved (asked after every access), a pend, a
/// spent allowance. Sixteen, the other engines' number, cost a call-heavy
/// loop — a block of one to three instructions per `BL`, `PUSH`, `POP {pc}`
/// and `BX LR` — about a twelfth of its time leaving and re-entering; sixty-
/// four then cost a loop that goes round through its direct self-link
/// (`FastMem::links`) a fifteenth of its host instructions, and the call
/// loop a fortieth.
const CHAIN: usize = 1024;

/// How many blocks the cache holds. Cortex-M firmware is small — a megabyte
/// of flash at the most on the parts this runs — and eight thousand blocks
/// cover more code than that holds.
const BLOCKS: usize = 8192;

/// How much memory `engine = "jit-host"` reserves for generated code.
#[cfg(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
const CODE_BUFFER: u64 = 32 << 20;

/// More than any lifted instruction charges between its boundary and an exit
/// that follows it: its own cycle and a branch's two
/// (`lift`'s "Ticks"). What [`Host::headroom`]'s SysTick term keeps back.
const EXIT_TICKS: u64 = 8;

/// How many pages per access type the software TLB a host backend reads
/// holds: a megabyte of each, more than the SRAM of any part this runs, and
/// small enough that emptying it ([`Fast::empty`]) is a few kilobytes.
#[cfg(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
const TLB_ENTRIES: u64 = 256;

/// How far ahead of the core's position [`Host`] keeps the cursor's deadline
/// before it lets generated code serve memory (`Exec::fast_room`): more than
/// a block can charge between two of the host's chances to look — at a
/// block's entry, which is all a block whose loads defer their bookkeeping
/// gives it ([`FastMem::defers_loads`]). `MAX_INSNS` instructions, each at
/// most its cycle, a branch's two and a load or store of each of the
/// thirty-two words a `VLDM` can move, is under 1 200.
const FAST_MARGIN: u64 = 2048;

/// No page: page addresses have their low twelve bits clear.
const NO_PAGE: u32 = 1;

/// The world the TLB is tagged with. An M-profile core has no translation,
/// so the only thing an access's answer can depend on that a block cannot
/// change is the privilege it is made at — and that only with the MPU on,
/// which is what decides by privilege (DDI 0403E.b B3.5.3). With it off
/// every access shares one world; with it on, privileged and unprivileged
/// accesses are tagged apart, so an entry filled at one level is never
/// served at the other. What the MPU itself decides is the configuration
/// [`MpuKey`] fingerprints, and a change to that empties the table.
#[inline]
fn world(mpu: bool, privileged: bool) -> Context {
    Context {
        level: if mpu { 1 + u8::from(privileged) } else { 0 },
        translating: false,
    }
}

/// How many entry PCs [`Unlifted`] remembers. Direct-mapped and lossy: a
/// miss costs one lift that produces nothing.
const UNLIFTED_SLOTS: usize = 4096;

/// What a translated core has done.
///
/// A statistic and never a behaviour — the engines are indistinguishable to
/// the guest — so nothing here is in a snapshot.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stats {
    /// Distinct blocks lifted.
    pub lifted: u64,
    /// Blocks executed.
    pub blocks: u64,
    /// Blocks entered through a patched exit rather than a lookup.
    pub chained: u64,
    /// Blocks executed as host code.
    pub compiled: u64,
    /// Guest instructions retired inside blocks.
    pub retired: u64,
    /// Guest instructions the interpreter executed in a block's place.
    pub interpreted: u64,
    /// Faults a block took and delivered.
    pub faults: u64,
    /// Translations dropped because their page was written.
    pub invalidated: u64,
    /// Interworking branches a block handed to `BXWritePC`.
    pub deferred: u64,
    /// Of [`Stats::retired`], the instructions whose boundaries were taken
    /// a run at a time (`IrHost::stretch`) rather than one by one.
    pub batched: u64,
    /// Loads and stores of plain memory generated code made itself, through
    /// the software TLB, rather than through the interpreter's own path.
    pub inlined: u64,
    /// Of [`Stats::blocks`], those that went back to their own entry with no
    /// call into the host at all (`FastMem::links`).
    pub self_linked: u64,
    /// Pages whose bytes were compared with the ones their blocks were
    /// lifted from, at their first entry after an `ISB`, and found the same.
    /// A page found different counts its blocks in
    /// [`Stats::invalidated`] instead.
    pub rechecked: u64,
}

/// Entry PCs whose first instruction the frontend refuses.
#[derive(Debug)]
struct Unlifted {
    slots: Vec<(u64, u64)>,
}

impl Unlifted {
    fn new() -> Unlifted {
        Unlifted {
            slots: alloc::vec![(u64::MAX, 0); UNLIFTED_SLOTS],
        }
    }

    #[inline]
    fn slot(pc: u32) -> usize {
        (pc as usize >> 1) & (UNLIFTED_SLOTS - 1)
    }

    /// Whether `(pc, key)` is remembered.
    #[inline]
    fn holds(&self, pc: u32, key: u64) -> bool {
        self.slots[Self::slot(pc)] == (u64::from(pc), key)
    }

    fn note(&mut self, pc: u32, key: u64) {
        self.slots[Self::slot(pc)] = (u64::from(pc), key);
    }

    fn clear(&mut self) {
        self.slots.fill((u64::MAX, 0));
    }
}

/// How many pages [`Refused`] remembers.
const REFUSED_PAGES: usize = 8;

/// Instruction pages that are not plain memory, and the topology generation
/// each was found so under: pages [`admissible`] refuses whatever else is
/// true of the core, because no [`ReadCache`] span covers them — code run
/// from a device, a hole, a decoder that publishes nothing.
///
/// What [`advance`] asks before anything else, so that a core spending its
/// time on such a page pays the interpreter's own step and nothing more:
/// no prologue split from its instruction, no key, no admission, no lift
/// (issue #220 measured that path at 1.38 times the interpreter's cost).
/// Only that reason is kept, because it is the one that is both expensive
/// to find and lasting: a page's being plain memory changes only with the
/// generation, which tags every entry. Direct-mapped and lossy; a miss
/// costs one admission.
#[derive(Debug)]
struct Refused {
    slots: [(u32, u64); REFUSED_PAGES],
}

impl Refused {
    fn new() -> Refused {
        Refused {
            slots: [(NO_PAGE, 0); REFUSED_PAGES],
        }
    }

    #[inline]
    fn slot(page: u32) -> usize {
        (page >> 12) as usize & (REFUSED_PAGES - 1)
    }

    /// Whether the page holding `pc` was found not plain memory under
    /// `generation`.
    #[inline]
    fn holds(&self, pc: u32, generation: u64) -> bool {
        let page = pc & !(lift::PAGE - 1);
        self.slots[Self::slot(page)] == (page, generation)
    }

    fn note(&mut self, pc: u32, generation: u64) {
        let page = pc & !(lift::PAGE - 1);
        self.slots[Self::slot(page)] = (page, generation);
    }
}

/// How many instruction pages [`Sources`] keeps the bytes of before the
/// runtime starts over ([`advance`]): four megabytes of copies, more code
/// than any part this runs has to execute.
const SOURCE_PAGES: usize = 1024;

/// A page's bytes, as 64-bit words.
const PAGE_WORDS: usize = (lift::PAGE / 8) as usize;

/// How many pages [`Sources`] remembers as matching under the current
/// barrier without a lookup.
const CHECKED_SLOTS: usize = 8;

/// The bytes one instruction page held when the blocks lifted from it were.
#[derive(Debug)]
struct Source {
    words: Vec<u64>,
    /// The barrier ([`Sources::barrier`]) at which the page last held them.
    checked: u64,
    /// A block was lifted from the page when it no longer held them: the
    /// page's blocks are not all translations of one set of bytes, and the
    /// next check drops them whatever the page holds.
    stale: bool,
}

/// What every page holding translations held when they were lifted, so that
/// an `ISB` costs a comparison rather than the cache (module docs,
/// "Self-modifying code").
///
/// The invariant, kept per page: every resident block lifted from a page
/// with an entry that is not [`Source::stale`] was lifted from exactly the
/// entry's bytes, and a page with no entry has no resident blocks. So a
/// page whose bytes still equal its entry's holds only current
/// translations, whoever wrote what in between — and a page that differs
/// loses its blocks and its entry together. An entry is made by the first
/// lift from a page and dropped wherever the page's blocks are (a store
/// this core made, a check that failed, a flush); a lift from a page whose
/// entry no longer matches marks it stale. A block evicted for room leaves
/// the entry describing the rest, which is still true of them.
///
/// Derived state, as the block cache is: a reset, a snapshot load and a new
/// address space throw the runtime away, and a new topology generation
/// empties it ([`Sources::sync`]) as it empties the cache.
#[derive(Debug)]
struct Sources {
    pages: BTreeMap<u32, Source>,
    /// How many `ISB`s this core has executed: a page is checked at its
    /// first entry under each.
    barrier: u64,
    /// The topology generation the entries were read under.
    generation: u64,
    /// A bit per hashed page: *this page may have an entry*. Lets a store
    /// this core made — drained page by page at every boundary — find that
    /// a stack or data page has nothing here in a load and a test.
    filter: [u64; 64],
    /// Pages found matching under the current barrier, direct-mapped:
    /// `(page, barrier)`, so a run on a page already checked costs a
    /// compare. [`NO_PAGE`] for none.
    checked: [(u32, u64); CHECKED_SLOTS],
    /// Pages compared after a barrier.
    rechecked: u64,
}

impl Sources {
    fn new() -> Sources {
        Sources {
            pages: BTreeMap::new(),
            barrier: 0,
            generation: 0,
            filter: [0; 64],
            checked: [(NO_PAGE, 0); CHECKED_SLOTS],
            rechecked: 0,
        }
    }

    #[inline]
    fn filter_bit(page: u32) -> (usize, u64) {
        let n = (page >> 12) as usize & (64 * 64 - 1);
        (n / 64, 1 << (n % 64))
    }

    #[inline]
    fn checked_slot(page: u32) -> usize {
        (page >> 12) as usize & (CHECKED_SLOTS - 1)
    }

    /// Forget everything: no page holds translations.
    fn clear(&mut self) {
        self.pages.clear();
        self.filter = [0; 64];
        self.checked = [(NO_PAGE, 0); CHECKED_SLOTS];
    }

    /// An `ISB`: every page is checked again at its next entry.
    fn barrier(&mut self) {
        self.barrier += 1;
    }

    /// Empty the table if the space's topology moved since it was read: the
    /// block cache empties itself at the same generation (`Lifter::epoch`),
    /// and a page's address may now name other bytes.
    #[inline]
    fn sync(&mut self, space: &AddressSpace) {
        let generation = space.generation();
        if self.generation != generation {
            self.generation = generation;
            self.clear();
        }
    }

    /// The page at `page`'s words, read the way a fetch reads them: `None`
    /// where no span covers the whole page.
    fn read(fetches: &mut ReadCache, space: &AddressSpace, page: u32) -> Option<Vec<u64>> {
        let span = fetches.span_at(space, u64::from(page), Perms::EXEC)?;
        (0..PAGE_WORDS)
            .map(|i| span.read_value(8 * i as u64, Width::U64))
            .collect()
    }

    /// Whether the page at `page` holds `words`.
    fn holds(fetches: &mut ReadCache, space: &AddressSpace, page: u32, words: &[u64]) -> bool {
        let Some(span) = fetches.span_at(space, u64::from(page), Perms::EXEC) else {
            return false;
        };
        words.len() == PAGE_WORDS
            && words
                .iter()
                .enumerate()
                .all(|(i, &w)| span.read_value(8 * i as u64, Width::U64) == Some(w))
    }

    /// Before a block is lifted from `pc`'s page: remember what the page
    /// holds if nothing is remembered, and mark the entry stale if it no
    /// longer holds that. Read before the lift, so that a write landing
    /// between the two leaves an entry older than the block, which the next
    /// check catches — never one newer.
    fn before_lift(&mut self, fetches: &mut ReadCache, space: &AddressSpace, pc: u32) {
        self.sync(space);
        let page = pc & !(lift::PAGE - 1);
        match self.pages.get_mut(&page) {
            Some(source) => {
                if !source.stale && !Self::holds(fetches, space, page, &source.words) {
                    source.stale = true;
                    self.checked[Self::checked_slot(page)] = (NO_PAGE, 0);
                }
            }
            None => {
                let (words, stale) = match Self::read(fetches, space, page) {
                    Some(words) => (words, false),
                    None => (Vec::new(), true),
                };
                self.pages.insert(
                    page,
                    Source {
                        words,
                        checked: self.barrier,
                        stale,
                    },
                );
                let (w, bit) = Self::filter_bit(page);
                self.filter[w] |= bit;
            }
        }
    }

    /// Whether the blocks lifted from `page` are translations of what it
    /// holds now, as far as an `ISB` asks: answered from the last check
    /// when there has been no barrier since, and by comparing the bytes when
    /// there has. `false` means the page's blocks must go, with its entry
    /// ([`Sources::forget`]).
    #[inline]
    fn current(&mut self, fetches: &mut ReadCache, space: &AddressSpace, page: u32) -> bool {
        let slot = Self::checked_slot(page);
        if self.checked[slot] == (page, self.barrier) && self.generation == space.generation() {
            return true;
        }
        self.check(fetches, space, page)
    }

    #[inline(never)]
    fn check(&mut self, fetches: &mut ReadCache, space: &AddressSpace, page: u32) -> bool {
        self.sync(space);
        let barrier = self.barrier;
        let Some(source) = self.pages.get_mut(&page) else {
            // No entry, no blocks.
            return true;
        };
        if source.checked != barrier || source.stale {
            if source.stale || !Self::holds(fetches, space, page, &source.words) {
                return false;
            }
            self.rechecked += 1;
            source.checked = barrier;
        }
        self.checked[Self::checked_slot(page)] = (page, barrier);
        true
    }

    /// The page at `page` has no blocks left: forget its bytes.
    #[inline]
    fn forget(&mut self, page: u32) {
        let (w, bit) = Self::filter_bit(page);
        if self.filter[w] & bit != 0 {
            self.forget_slow(page);
        }
    }

    #[inline(never)]
    fn forget_slow(&mut self, page: u32) {
        self.pages.remove(&page);
        let slot = Self::checked_slot(page);
        if self.checked[slot].0 == page {
            self.checked[slot] = (NO_PAGE, 0);
        }
    }

    /// [`Sources::forget`] every page of `[lo, hi)`.
    fn forget_range(&mut self, lo: u64, hi: u64) {
        if self.pages.is_empty() || hi <= lo {
            return;
        }
        let first = (lo & !u64::from(lift::PAGE - 1)).min(u64::from(u32::MAX)) as u32;
        let last = ((hi - 1) & !u64::from(lift::PAGE - 1)).min(u64::from(u32::MAX)) as u32;
        let doomed: Vec<u32> = self.pages.range(first..=last).map(|(&p, _)| p).collect();
        for page in doomed {
            self.forget_slow(page);
        }
    }
}

/// Whether this build's host code generator, if it has one, is worth running
/// the lift on: it exists, and it compiles the divides and the pure helper
/// calls the lift emits for `UDIV`/`SDIV` and the FP and DSP arithmetic.
///
/// A backend that refuses those leaves each to the instruction interpreter
/// (`lift::Features::divide` and `helpers`), so every one ends its block and
/// costs a pass through `Exec`. Measured on x86-64 with the backend's divide
/// and helper lowering, in-place slot reads, stored exits and self-links all
/// switched off (`benches/v7m_dispatch.rs --no-step`, guest Mcycles per wall
/// second against the interpreter): the ALU, memory, call, MMIO and SysTick
/// guests still ran 1.1 to 4.9 times faster, but the divide guest ran at 0.66
/// of the interpreter, the DSP guest at 0.74 and the floating-point one at
/// 0.66. So such a backend is not used for `jit-host` at all
/// ([`Engine::effective`]).
pub(super) fn host_pays() -> bool {
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    {
        rsemu_jit::host::compiles(rsemu_ir::Opcode::DIV_U)
            && rsemu_jit::host::compiles(rsemu_ir::Opcode::DIV_S)
            && rsemu_jit::host::compiles(rsemu_ir::Opcode::CALL_HELPER)
    }
    #[cfg(not(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    )))]
    {
        false
    }
}

/// A translated core's runtime: derived state, never snapshotted, and thrown
/// away by a reset, a snapshot load or a new address space.
#[derive(Debug)]
pub(super) struct Runtime {
    disp: Dispatcher,
    /// The instruction pages blocks are lifted from and admitted against:
    /// a cache of its own rather than the interpreter's, which the running
    /// [`Exec`] holds.
    fetches: ReadCache,
    unlifted: Unlifted,
    /// Pages found not plain memory ([`Refused`]).
    refused: Refused,
    /// What each page blocks were lifted from held then ([`Sources`]).
    /// Shared between the lift, which records and checks it, and the host,
    /// whose stores drop pages from it — both alive for a whole run.
    sources: RefCell<Sources>,
    /// Where the space's RAM has more than one address, as of the
    /// generation blocks are being lifted under: a store to one name of a
    /// page is a store to every other (module docs, "Self-modifying code").
    aliasing: Aliasing,
    features: Features,
    local: Stats,
    /// The table a host backend serves plain loads and stores from
    /// ([`FastMem`]); `None` without one. Derived state like the rest:
    /// filled from the interpreter's own successful accesses, emptied by a
    /// new topology, and never saved.
    tlb: Option<Fast>,
}

/// The software TLB generated code serves plain memory from, and whether it
/// holds anything.
#[derive(Debug)]
struct Fast {
    tlb: Tlb,
    /// Whether it has resolved a page to RAM since it was last emptied —
    /// the only entries generated code can serve an access from, and so the
    /// only ones [`Host::guard`] has to empty near the cursor's deadline.
    /// A table of nothing but device pages is left as it is.
    filled: bool,
    /// Whether any page it has resolved was RAM generated code can serve.
    /// Until one is, no plan is published at all: a core whose every access
    /// is a device — one behind a filter that publishes nothing clear —
    /// would otherwise pay a probe that always misses.
    ram: bool,
    /// The MPU configuration everything in the table was filled under.
    mpu: MpuKey,
    /// The last few pages found uncacheable, per access kind (load, store),
    /// kept beside the table rather than in it ([`Tlb::fill_cacheable`]): a
    /// device page sharing a RAM page's slot would otherwise evict it every
    /// time it is refused. [`NO_PAGE`] for none. Emptied with the table.
    refused: [[u32; REFUSED]; 2],
    /// Where the next refusal of each kind is kept.
    next_refused: [usize; 2],
}

/// How many uncacheable pages per access kind [`Fast::refused`] keeps.
const REFUSED: usize = 4;

impl Fast {
    /// Empty the table, in place, if it holds anything.
    #[inline]
    fn empty(&mut self) {
        self.forget_refused();
        if ::core::mem::take(&mut self.filled) {
            self.tlb.flush();
        }
    }

    /// Forget the pages found uncacheable.
    #[inline]
    fn forget_refused(&mut self) {
        self.refused = [[NO_PAGE; REFUSED]; 2];
    }

    /// Whether `page` was found uncacheable for `kind`.
    #[inline]
    fn is_refused(&self, kind: AccessKind, page: u32) -> bool {
        self.refused[usize::from(kind == AccessKind::Store)].contains(&page)
    }

    /// Remember that `page` is uncacheable for `kind`.
    fn note_refused(&mut self, kind: AccessKind, page: u32) {
        let k = usize::from(kind == AccessKind::Store);
        let at = self.next_refused[k];
        self.refused[k][at] = page;
        self.next_refused[k] = (at + 1) % REFUSED;
    }

    /// Empty the table if the MPU configuration is no longer `key`, and
    /// remember `key`. Answers whether it was emptied.
    #[inline]
    fn sync_mpu(&mut self, key: &MpuKey) -> bool {
        if self.mpu == *key {
            return false;
        }
        self.mpu = *key;
        self.empty();
        true
    }

    /// Resolve the page holding `addr` for `kind`, noting — and answering —
    /// whether it was RAM. A page that is not is remembered as refused, and
    /// the slot it would have taken keeps what it held.
    fn fill(&mut self, kind: AccessKind, addr: u64, ctx: Context) -> bool {
        let ram = self.tlb.fill_cacheable(kind, addr, addr, ctx);
        if ram {
            self.filled = true;
            self.ram = true;
        } else {
            self.note_refused(kind, (addr as u32) & !0xfff);
        }
        ram
    }

    /// Remember that the page holding `addr` takes the call for `kind`: a
    /// page this core has its own say about, which the space would resolve.
    /// Its slot is overwritten — it may hold this very page, filled under a
    /// rule that has just stopped allowing it — and the page remembered.
    fn refuse(&mut self, kind: AccessKind, addr: u64, ctx: Context) {
        self.tlb.refuse(kind, addr, ctx);
        self.note_refused(kind, (addr as u32) & !0xfff);
    }
}

impl Runtime {
    /// A fresh runtime for a core of architecture `arch`, with whichever
    /// backend `engine` asks for — or the portable one where the build or
    /// the host has none, which is not a failure and not a different guest
    /// (`ROADMAP.md` §9, "Backends").
    pub(super) fn new(
        engine: Engine,
        arch: Arch,
        ext: Extensions,
        space: &Arc<AddressSpace>,
    ) -> Runtime {
        let disp = Dispatcher::with_cache(BlockCache::with_capacity(BLOCKS));
        #[allow(unused_mut)]
        let mut divide = true;
        #[allow(unused_mut)]
        let mut helpers = true;
        #[allow(unused_mut)]
        let mut tlb = None;
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        let disp = match (engine == Engine::JitHost)
            .then(|| rsemu_jit::host::Engine::with_capacity(CODE_BUFFER))
            .flatten()
        {
            Some(host) => {
                // A block the backend refuses runs whole on the IR
                // interpreter, so a divide it does not lower is left to the
                // instruction interpreter instead (`lift::Features::divide`).
                divide = rsemu_jit::host::compiles(rsemu_ir::Opcode::DIV_U);
                // And the same for the floating-point and DSP arithmetic,
                // which is pure helper calls (`super::helpers`).
                helpers = rsemu_jit::host::compiles(rsemu_ir::Opcode::CALL_HELPER);
                tlb = Some(Fast {
                    tlb: Tlb::with_entries(Arc::clone(space), TLB_ENTRIES),
                    filled: false,
                    ram: false,
                    mpu: MpuKey::OFF,
                    refused: [[NO_PAGE; REFUSED]; 2],
                    next_refused: [0; 2],
                });
                disp.with_backend(host)
            }
            None => disp,
        };
        let _ = (engine, space);
        Runtime {
            disp,
            fetches: ReadCache::new(),
            unlifted: Unlifted::new(),
            refused: Refused::new(),
            sources: RefCell::new(Sources::new()),
            aliasing: Aliasing::default(),
            features: Features::new(arch, ext.dsp)
                .with_divide(divide)
                .with_fp(
                    cfg!(feature = "cpu-arm-v7m-fp") && ext.fp.present(),
                    ext.fp.has_v5(),
                )
                .with_helpers(helpers),
            local: Stats::default(),
            tlb,
        }
    }

    /// What this runtime has done.
    pub(super) fn stats(&self) -> Stats {
        let d = self.disp.stats();
        Stats {
            lifted: d.translated,
            blocks: d.blocks,
            chained: d.chained,
            compiled: d.compiled,
            self_linked: d.self_linked,
            invalidated: d.smc + self.local.invalidated,
            rechecked: self.sources.borrow().rechecked,
            ..self.local
        }
    }

    /// Forget every translation.
    fn flush(&mut self) {
        self.disp.cache_mut().flush();
        self.unlifted.clear();
        self.sources.get_mut().clear();
    }

    /// Drop the blocks lifted from `page` if the page no longer holds what
    /// they were lifted from and an `ISB` has been executed since that was
    /// last asked ([`Sources`]).
    #[inline]
    fn recheck(&mut self, space: &AddressSpace, page: u32) {
        let sources = self.sources.get_mut();
        if !sources.current(&mut self.fetches, space, page) {
            sources.forget(page);
            let hit = self.disp.cache_mut().note_write(u64::from(page), 1);
            self.local.invalidated += hit as u64;
            self.unlifted.clear();
        }
    }

    /// Hand what the interpreter's stores touched to the block cache — at
    /// every address the bytes have ([`Aliasing`]).
    fn drain(&mut self, exec: &mut Exec<'_>) {
        if exec.take_barrier() {
            self.sources.get_mut().barrier();
        }
        if let Some((lo, hi)) = exec.take_written() {
            let cache = self.disp.cache_mut();
            let mut hit = cache.note_write(lo, hi - lo);
            if !self.aliasing.is_empty() {
                self.aliasing
                    .each_other(lo, hi, |a, b| hit += cache.note_write(a, b - a));
            }
            if hit > 0 {
                self.local.invalidated += hit as u64;
                self.unlifted.clear();
                // The pages hit have no blocks now, so nothing to describe.
                let sources = self.sources.get_mut();
                sources.forget_range(lo, hi);
                if !self.aliasing.is_empty() {
                    self.aliasing
                        .each_other(lo, hi, |a, b| sources.forget_range(a, b));
                }
            }
        }
    }

    /// Bring [`Runtime::aliasing`] up to the space's generation. Answers
    /// whether it is: `false` only while a retopology holds the space, when
    /// nothing may be lifted anyway.
    #[inline]
    fn aliasing_current(&mut self, space: &AddressSpace) -> bool {
        self.aliasing.generation() == space.generation() || self.refresh_aliasing(space)
    }

    #[inline(never)]
    fn refresh_aliasing(&mut self, space: &AddressSpace) -> bool {
        match space.aliasing() {
            Some(now) => {
                self.aliasing = now;
                self.aliasing.generation() == space.generation()
            }
            None => false,
        }
    }
}

/// Whether a block may run at `pc` (module docs, "Where a block may run at
/// all"). `pc` rather than `r[15]`, because at a chained boundary the PC is
/// what the block's exit published and nothing else. A page refused because
/// no span covers it is remembered in `refused` under the generation it was
/// asked in.
fn admissible(
    exec: &mut Exec<'_>,
    fetches: &mut ReadCache,
    refused: &mut Refused,
    pc: u32,
) -> bool {
    let state = exec.state();
    if state.xpsr & xpsr::T == 0 || state.dcache.is_some() || state.locked_up {
        return false;
    }
    if !exec.fetch_allowed_page(pc) {
        return false;
    }
    let page = u64::from(pc & !(lift::PAGE - 1));
    let space = exec.space();
    // Read before the span is: a span found under a later generation than
    // this is remembered under an earlier one, which no lookup asks for.
    let generation = space.generation();
    let plain = fetches
        .span_at(space, page, Perms::EXEC)
        .is_some_and(|span| span.len() >= u64::from(lift::PAGE));
    if !plain {
        refused.note(pc, generation);
    }
    plain
}

/// One call's worth of execution: a chain of blocks, or one interpreted step.
///
/// Returns the cycles charged and, when what ran was a chain of blocks,
/// whether the core now sits where an idle skip can start — `None` means one
/// step ran the interpreter's way, and the caller tells the idle tracker
/// about it as it does for every interpreted step.
///
/// `seen` is the interrupt inputs' version the caller last sampled them at
/// (`Lines::version`); a block leaves as soon as an access has moved it.
///
/// # Panics
///
/// If a block reaches an op the backend cannot execute. That is this crate's
/// frontend emitting something its own backend does not run, and the state
/// at that point is not reconstructible — reported loudly, as every engine
/// in `cpu/` reports it.
pub(super) fn advance(
    rt: &mut Runtime,
    exec: &mut Exec<'_>,
    lines: &Lines,
    seen: u32,
    nmi: bool,
) -> (u64, Option<bool>) {
    let start = exec.state().cycles;
    exec.watch_stores();
    let resetting = exec.state().reset_pending;
    if !resetting
        && rt
            .refused
            .holds(exec.state().r[15], exec.space().generation())
    {
        // A page no block can run on: the interpreter's step, whole, and
        // nothing of a block's around it ([`Refused`]). Whatever the
        // prologue then does — an exception entry, a cycle asleep — it is
        // the step `Exec::step` makes, so this is the interpreter exactly.
        exec.step(nmi);
        rt.local.interpreted += 1;
        rt.drain(exec);
        return (exec.state().cycles.wrapping_sub(start), None);
    }
    let Some(pends) = exec.step_prologue(nmi) else {
        // A reset, a lockup cycle, an exception entry, a cycle asleep. A
        // reset is a new program as far as the cache knows.
        if resetting {
            rt.flush();
        }
        rt.drain(exec);
        return (exec.state().cycles.wrapping_sub(start), None);
    };
    let pc = exec.state().r[15];
    let fp_ready = exec.fp_ready();
    let key = lift::key(exec.state().itstate(), fp_ready);
    let unlifted = rt.unlifted.holds(pc, key);
    // Nothing is lifted under a generation whose aliasing is not known, so
    // that every block in the cache can be invalidated by a store through
    // any name for its bytes.
    if unlifted
        || !rt.aliasing_current(exec.space())
        || !admissible(exec, &mut rt.fetches, &mut rt.refused, pc)
    {
        exec.interpret_insn();
        exec.step_epilogue(pends.as_ref());
        rt.local.interpreted += 1;
        rt.drain(exec);
        return (exec.state().cycles.wrapping_sub(start), None);
    }
    // The first entry to this page since an `ISB`?
    rt.recheck(exec.space(), pc & !(lift::PAGE - 1));

    let Runtime {
        disp,
        fetches,
        unlifted,
        refused,
        sources,
        aliasing,
        features,
        local,
        tlb,
    } = rt;
    let space = exec.space();
    let mut front = Lifter {
        features: *features,
        fetches,
        space,
        unlifted,
        refused,
        sources,
        aliased: aliasing.generation(),
        key,
        first: true,
    };
    let mut host = Host::new(
        exec,
        lines,
        seen,
        pends,
        pc,
        tlb.as_mut(),
        fp_ready,
        aliasing,
        sources,
    );
    let run = match disp.run(&mut front, &mut host, u64::from(pc), CHAIN) {
        Ok(run) => run,
        Err(e) => panic!("the v7-M frontend failed a run it cannot fail: {e}"),
    };
    // Whatever the run still owes its steps, before anything reads them.
    host.settle();
    // The slots were the registers while the run lasted.
    host.sync_out();
    let target = host.slots[usize::from(lift::TARGET.0)] as u32;
    let Host {
        pends,
        trap,
        loaded,
        nloaded,
        fast_loaded,
        deferred_fast,
        deferred,
        declined,
        pending_idle,
        idle_hit,
        steps,
        batched,
        inlined,
        mut dirty,
        ..
    } = host;
    let Lifter { fetches, .. } = front;
    local.retired += steps;
    local.batched += batched;
    local.inlined += inlined;
    // A run that stopped inside a compiled chain has not drained its last
    // block's stores.
    let mut hit = 0usize;
    {
        let mut sources = sources.borrow_mut();
        dirty.drain_dirty(&mut |page| {
            hit += disp.cache_mut().note_write(page, 1);
            if let Ok(page) = u32::try_from(page) {
                sources.forget(page);
            }
        });
    }
    local.invalidated += hit as u64;

    let idle_on = exec.idle_enabled();
    let idle = if run.blocks == 0 {
        // The first block lifted nothing: this instruction is the
        // interpreter's, under the prologue already made.
        exec.interpret_insn();
        exec.step_epilogue(pends.as_ref());
        local.interpreted += 1;
        None
    } else {
        Some(match run.stop {
            Stop::Fault(fault) => {
                let at = fault.pc as u32;
                let trap = trap.expect("a block faults only where an access did");
                local.faults += 1;
                // `exec::block_transfer` binds each register as it loads it.
                let (words, fast) = match deferred_fast {
                    Some(mask) => interleave(&loaded[..nloaded], mask),
                    None => {
                        let mut words = [0u32; 32];
                        words[..nloaded].copy_from_slice(&loaded[..nloaded]);
                        (words, (nloaded, fast_loaded))
                    }
                };
                correct_block_load(exec, fetches, features.arch, at, &words[..fast.0], fast.1);
                exec.deliver(at, trap);
                exec.step_epilogue(pends.as_ref());
                idle_on && exec.idle_step(at, exec.used())
            }
            Stop::Unsupported { op, at } => panic!(
                "the v7-M frontend emitted {op} at index {at}, which the backend cannot execute"
            ),
            _ => {
                if let Some((at, width)) = deferred {
                    local.deferred += 1;
                    let it = exec.state().itstate();
                    exec.finish_interworking(at, width, target, it);
                    exec.step_epilogue(pends.as_ref());
                    idle_on && exec.idle_step(at, exec.used())
                } else if declined {
                    let at = run.pc as u32;
                    exec.state_mut().r[15] = at;
                    exec.interpret_insn();
                    exec.step_epilogue(pends.as_ref());
                    local.interpreted += 1;
                    idle_on && exec.idle_step(at, exec.used())
                } else {
                    exec.state_mut().r[15] = run.pc as u32;
                    match pending_idle {
                        Some((before, n)) => exec.idle_step(before, n),
                        None => idle_hit,
                    }
                }
            }
        })
    };
    rt.drain(exec);
    if rt.sources.get_mut().pages.len() > SOURCE_PAGES {
        rt.flush();
    }
    (exec.state().cycles.wrapping_sub(start), idle)
}

/// Instruction halfwords out of a [`ReadCache`] span, as a fetch reads them.
struct SpanReader<'a> {
    fetches: &'a mut ReadCache,
    space: &'a AddressSpace,
}

impl lift::InsnSource for SpanReader<'_> {
    fn half(&mut self, addr: u32) -> Option<u16> {
        let span = self
            .fetches
            .span_at(self.space, u64::from(addr), Perms::EXEC)?;
        Some(span.read_value(u64::from(addr & (lift::PAGE - 1)), Width::U16)? as u16)
    }
}

/// What `exec::block_transfer` leaves in the registers when an `LDM` faults
/// part-way: every register loaded before the fault holds what it loaded,
/// and the base holds what it held (DDI 0403E.b B1.5.10, "the base register
/// is restored to the original value"). The block published the boundary,
/// so the base is already right; the rest are bound here from `loaded`,
/// which is every value the instruction's loads returned, in order.
///
/// A value generated code loaded itself (bit `k` of `fast`) never reached
/// the host, so it is read again from where the transfer's `k`-th word is:
/// plain RAM, which the loads after it in the same instruction did not
/// write, read without side effects.
fn correct_block_load(
    exec: &mut Exec<'_>,
    fetches: &mut ReadCache,
    arch: Arch,
    pc: u32,
    loaded: &[u32],
    fast: u32,
) {
    if loaded.is_empty() {
        return;
    }
    let mut reader = SpanReader {
        fetches,
        space: exec.space(),
    };
    let Some(first) = lift::InsnSource::half(&mut reader, pc) else {
        return;
    };
    let second = if is_32bit(first) {
        lift::InsnSource::half(&mut reader, pc.wrapping_add(2)).unwrap_or(0)
    } else {
        0
    };
    let insn = decode_for(arch, first, second);
    #[cfg(feature = "cpu-arm-v7m-fp")]
    if let Insn::Fp(super::fpisa::FpInsn::Multi {
        load: true,
        d,
        rn,
        count,
        add,
        ..
    }) = insn
    {
        // `exec`'s `VLDM`: each register bound as its word is loaded, the
        // base written back only once all of them were.
        let base = exec.state().r[usize::from(rn & 0xf)];
        let start = if add {
            base
        } else {
            base.wrapping_sub(4 * u32::from(count))
        };
        let values = reread(exec, start, loaded, fast);
        let state = exec.state_mut();
        for (k, &value) in values[..loaded.len()].iter().enumerate() {
            state.fp.set_s(d.wrapping_add(k as u8), value);
        }
        return;
    }
    let Insn::LoadStoreMultiple {
        load: true,
        rn,
        list,
        before,
        ..
    } = insn
    else {
        return;
    };
    // `exec::block_transfer`'s addresses: the lowest register at the lowest
    // word, from the base up, or from `4 × count` below it.
    let base = exec.state().r[usize::from(rn & 0xf)];
    let start = if before {
        base.wrapping_sub(4 * list.count_ones())
    } else {
        base
    };
    let indices = (0u8..16).filter(|i| list & (1 << i) != 0);
    let values = reread(exec, start, loaded, fast);
    let state = exec.state_mut();
    for (index, &value) in indices.zip(&values[..loaded.len()]) {
        if index != 15 && index != rn & 0xf {
            state.r[usize::from(index)] = value;
        }
    }
}

/// The words of a multiple load that faulted, as [`correct_block_load`]
/// takes them, for a host whose generated code serves loads without telling
/// it ([`FastMem::defers_loads`]): `slow` is what the loads made through the
/// host returned, in order, and bit `k` of `mask` says the `k`-th load of the
/// instruction was served by generated code. Answers the words in place
/// order — a served one as a zero placeholder, which `reread` reads back —
/// their count and the served ones' bits.
fn interleave(slow: &[u32], mask: u64) -> ([u32; 32], (usize, u32)) {
    let mut words = [0u32; 32];
    let mut fast = 0u32;
    let mut next = slow.iter();
    let mut n = 0usize;
    for (k, word) in words.iter_mut().enumerate() {
        if mask & (1 << k) != 0 {
            fast |= 1 << k;
        } else if let Some(&v) = next.next() {
            *word = v;
        } else {
            break;
        }
        n = k + 1;
    }
    (words, (n, fast))
}

/// What a multiple load's words were, for [`correct_block_load`]: each from
/// `loaded`, except one generated code served itself (bit `k` of `fast`),
/// which is read again, side-effect free, from the `k`-th word at `start`.
fn reread(exec: &Exec<'_>, start: u32, loaded: &[u32], fast: u32) -> [u32; 32] {
    let space = exec.space();
    let mut values = [0u32; 32];
    for (k, &value) in loaded.iter().enumerate().take(32) {
        values[k] = if fast & (1 << k) == 0 {
            value
        } else {
            let at = start.wrapping_add(4 * k as u32);
            space
                .read(u64::from(at), Width::U32, MemAttrs::DEBUG)
                .map_or(0, |v| v as u32)
        };
    }
    values
}

// ---------------------------------------------------------------------------
// The frontend
// ---------------------------------------------------------------------------

/// The v7-M half of the dispatcher's contract.
struct Lifter<'a> {
    features: Features,
    fetches: &'a mut ReadCache,
    space: &'a AddressSpace,
    unlifted: &'a mut Unlifted,
    refused: &'a mut Refused,
    sources: &'a RefCell<Sources>,
    /// The generation the runtime's [`Aliasing`] describes: no block is
    /// entered — so none is lifted — under any other.
    aliased: u64,
    /// [`lift::key`] at the boundary being entered.
    key: u64,
    /// Whether [`advance`] already admitted the first block, so the
    /// dispatcher's first `enter` does not admit it twice.
    first: bool,
}

impl<'h, 'e> Frontend<Host<'h, 'e>> for Lifter<'_> {
    fn epoch(&mut self) -> Epoch {
        Epoch {
            // Read live, at every boundary: a chained successor must not be
            // served out of a cache lifted through a topology that changed.
            topology: self.space.generation(),
            // An M-profile MPU checks and never translates (DDI 0403E.b
            // B3.5), so there is no translation to be stale against.
            translation: 0,
        }
    }

    #[inline]
    fn enter(&mut self, pc: u64, host: &mut Host<'h, 'e>) -> Result<Entry> {
        let pc = pc as u32;
        if ::core::mem::take(&mut self.first) {
            host.enter_block(pc);
            return Ok(Entry::Ready);
        }
        // The block before this one closed its last step at its exit; the
        // idle tracker's half of that waited for the state the exit has now
        // published — in the slots, so written back first: the tracker reads
        // the registers. Nothing else here does (admission asks `EPSR.T`,
        // the MPU and the privilege, none of which is a slot), so a chained
        // entry with no step to tell costs no write-back.
        if let Some((before, n)) = host.pending_idle.take() {
            host.sync_out();
            // The tracker may have begun recording: ask again.
            host.plans = None;
            if host.exec.idle_step(before, n) {
                host.idle_hit = true;
                return Ok(Entry::Leave);
            }
        }
        self.key = lift::key(host.slots[usize::from(lift::IT.0)] as u8, host.fp_ready);
        // Admission is asked once per page a run enters: nothing it depends
        // on — `EPSR.T`, the MPU and the privilege it is asked at, the
        // topology the span was found in — can change inside a run without
        // the run stopping first (a deferred exit, a store to the System
        // Control Space, an exception, a generation that moved).
        //
        // So is the check an `ISB` asks for, which no run contains: a page
        // whose bytes moved leaves, and `advance` drops its blocks.
        let page = pc & !(lift::PAGE - 1);
        if self.unlifted.holds(pc, self.key)
            || self.space.generation() != self.aliased
            || (page != host.admitted
                && (!admissible(host.exec, self.fetches, self.refused, pc)
                    || !self
                        .sources
                        .borrow_mut()
                        .current(self.fetches, self.space, page)))
        {
            return Ok(Entry::Leave);
        }
        host.admitted = page;
        host.enter_block(pc);
        Ok(Entry::Ready)
    }

    fn key(&mut self) -> u64 {
        self.key
    }

    fn pc_slot(&self) -> RegSlot {
        lift::PC
    }

    fn translate(&mut self, pc: u64) -> Result<Translation> {
        let pc = pc as u32;
        let itstate = (self.key & 0xff) as u8;
        self.sources
            .borrow_mut()
            .before_lift(self.fetches, self.space, pc);
        // The page was admitted, so the span covers all of it.
        let mut reader = SpanReader {
            fetches: self.fetches,
            space: self.space,
        };
        let fp_ready = lift::key_fp_ready(self.key);
        let lifted = lift::lift(
            self.features,
            pc,
            itstate,
            fp_ready,
            &mut reader,
            lift::MAX_INSNS,
        );
        #[cfg(debug_assertions)]
        if let Err(e) = verify(&lifted.block) {
            panic!("the v7-M frontend produced a block at {pc:#010x} the verifier rejects: {e}");
        }
        if lifted.insns == 0 {
            self.unlifted.note(pc, self.key);
        }
        Ok(Translation {
            page: u64::from(pc & !(lift::PAGE - 1)),
            insns: lifted.insns,
            block: lifted.block,
        })
    }
}

// ---------------------------------------------------------------------------
// The host
// ---------------------------------------------------------------------------

/// The [`IrHost`] a lifted block runs against: the interpreter itself, with
/// a step opened and closed at every boundary (module docs).
struct Host<'h, 'e> {
    exec: &'h mut Exec<'e>,
    lines: &'h Lines,
    /// The interrupt inputs' version the caller sampled them at.
    seen: u32,
    /// The topology generation the run started under.
    generation: u64,
    /// The privilege every access carries. Constant for the run: only an
    /// exception entry or return, or a write to `CONTROL`, changes it, and
    /// none of those happens inside a block.
    privileged: bool,
    /// The world the software TLB is tagged with for this run ([`world`]).
    /// Constant with it: the privilege is, and whether the MPU is on
    /// changes only at a store to the private peripheral bus, after which
    /// the block leaves and no further access is served from the table.
    ctx: Context,
    /// The instruction whose step is open.
    open: Option<u32>,
    /// That step's `SCR.SEVONPEND` snapshot ([`Exec::step_prologue`]).
    pends: Option<Pends>,
    /// The first step's prologue was `advance`'s, and so is its snapshot.
    primed: bool,
    /// The trap the faulting access raised.
    trap: Option<Trap>,
    /// What the instruction under way has loaded, in order — for an `LDM`
    /// or a `VLDM` that faults part-way ([`correct_block_load`]). Thirty-two,
    /// a `VLDM` of every single-precision register.
    loaded: [u32; 32],
    nloaded: usize,
    /// Which of `loaded` generated code served itself (`FastMem`), one bit
    /// per entry: the value never reached this host, and is read back from
    /// the memory it came from if the instruction faults later.
    fast_loaded: u32,
    /// The same, as the run reports it at a fault when generated code
    /// served loads without telling this host ([`FastMem::fast_loads`]).
    deferred_fast: Option<u64>,
    /// The core's [`Exec::fp_ready`] when the run started, which nothing
    /// inside a run moves: part of every block's key.
    fp_ready: bool,
    /// A deferred exit's instruction and width (`lift::deferred`).
    deferred: Option<(u32, u32)>,
    /// The block left in front of an instruction the interpreter executes.
    declined: bool,
    /// Something only the interpreter's step loop can see to has happened:
    /// leave at the next boundary.
    leave: bool,
    /// A closed step the idle tracker has not been told about, because it
    /// needs the state published: where it began and what it charged.
    pending_idle: Option<(u32, u64)>,
    idle_on: bool,
    /// An idle step told at a block boundary found the core at a confirmed
    /// head.
    idle_hit: bool,
    /// The page the running block was lifted from.
    code_page: u32,
    /// The page this run last admitted a block on ([`admissible`]).
    admitted: u32,
    dirty: DirtyPages,
    /// Where the space's RAM has more than one address ([`Runtime::aliasing`]).
    aliasing: &'h Aliasing,
    /// The pages blocks were lifted from ([`Sources`]), which a page this
    /// run's stores drop the blocks of leaves.
    sources: &'h RefCell<Sources>,
    /// Steps closed: guest instructions retired inside blocks.
    steps: u64,
    /// Of `steps`, those closed by a batched run ([`Host::close_run`]).
    batched: u64,
    /// Steps a run of boundaries closed whose epilogue is still to be run
    /// ([`Host::owe`]), and the cycles they charged, which that epilogue
    /// counts. Zero when nothing is owed.
    owed: u64,
    owed_used: u64,
    /// The open step was opened by [`Host::owe`], which has not made
    /// [`Exec::begin_insn`] for it yet.
    reopen: bool,
    /// The runtime's software TLB, under a host backend.
    tlb: Option<&'h mut Fast>,
    /// The guest state slots ([`lift`]'s numbering), which are the truth for
    /// as long as a run lasts: filled from the core's state when the run
    /// starts and written back to it ([`Host::sync_out`]) wherever anything
    /// but a block reads that state. A plain array, so a host backend reads
    /// and writes the registers in place ([`FastMem::slot_plan`]).
    slots: [u64; lift::SLOT_COUNT as usize],
    /// Accesses generated code served through it.
    inlined: u64,
    /// The plans [`FastMem::mem_plans`] last answered, kept for the rest of
    /// the run: nothing they depend on moves inside one but the idle
    /// tracker, whose step at a chained entry forgets them.
    plans: Option<(Option<MemPlan>, Option<MemPlan>)>,
    /// Whether the core publishes its position to a live cursor, so that an
    /// access can catch a device up — and so has anything to look at after
    /// one that only reached RAM.
    live: bool,
    /// The page a load, and a store, last found the table holding
    /// ([`Host::fill`]); [`NO_PAGE`] for none.
    resolved: [u32; 2],
}

impl<'h, 'e> Host<'h, 'e> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        exec: &'h mut Exec<'e>,
        lines: &'h Lines,
        seen: u32,
        pends: Option<Pends>,
        pc: u32,
        mut tlb: Option<&'h mut Fast>,
        fp_ready: bool,
        aliasing: &'h Aliasing,
        sources: &'h RefCell<Sources>,
    ) -> Self {
        let privileged = exec.state().privileged();
        let generation = exec.space().generation();
        let idle_on = exec.idle_enabled();
        let live = exec.is_live();
        let mpu = exec.state().sys.mpu_enabled();
        if let Some(fast) = tlb.as_deref_mut() {
            // Before anything is filled under the topology this run sees.
            if fast.tlb.sync(Epoch {
                topology: generation,
                translation: 0,
            }) {
                fast.filled = false;
                fast.forget_refused();
            }
            // And under the MPU configuration it sees.
            fast.sync_mpu(&exec.mpu_key());
        }
        let slots = slots_of(exec.state());
        Host {
            exec,
            lines,
            seen,
            generation,
            privileged,
            ctx: world(mpu, privileged),
            open: None,
            pends,
            primed: true,
            trap: None,
            loaded: [0; 32],
            nloaded: 0,
            fast_loaded: 0,
            deferred_fast: None,
            fp_ready,
            deferred: None,
            declined: false,
            leave: false,
            pending_idle: None,
            idle_on,
            idle_hit: false,
            code_page: pc & !(lift::PAGE - 1),
            admitted: pc & !(lift::PAGE - 1),
            dirty: DirtyPages::new(),
            aliasing,
            sources,
            steps: 0,
            batched: 0,
            owed: 0,
            owed_used: 0,
            reopen: false,
            tlb,
            slots,
            inlined: 0,
            plans: None,
            live,
            resolved: [NO_PAGE; 2],
        }
    }

    /// Write the slots back to the core's state: everything a block can
    /// have changed, which is the registers, `APSR.NZCVQ` and `GE`,
    /// `ITSTATE`, and the floating-point registers and `FPSCR`. Asked before
    /// anything outside a block reads that state — a chained successor's
    /// entry, and the end of the run — and cheap enough not to track whether
    /// anything changed.
    #[inline]
    fn sync_out(&mut self) {
        let state = self.exec.state_mut();
        for (r, &v) in state.r.iter_mut().zip(&self.slots[..16]) {
            *r = v as u32;
        }
        let mut xpsr = state.xpsr & !(0xf << 28 | xpsr::Q | xpsr::GE);
        for (k, &v) in self.slots[16..20].iter().enumerate() {
            xpsr |= ((v & 1) as u32) << (31 - k);
        }
        if self.slots[usize::from(lift::Q.0)] & 1 != 0 {
            xpsr |= xpsr::Q;
        }
        xpsr |= ((self.slots[usize::from(lift::GE.0)] & 0xf) as u32) << 16;
        state.xpsr = xpsr;
        state.set_itstate(self.slots[lift::IT.0 as usize] as u8);
        #[cfg(feature = "cpu-arm-v7m-fp")]
        {
            let s0 = usize::from(lift::S0);
            for (s, &v) in state.fp.s.iter_mut().zip(&self.slots[s0..s0 + 32]) {
                *s = v as u32;
            }
            state.fp.fpscr = self.slots[usize::from(lift::FPSCR.0)] as u32;
        }
    }

    /// A block at `pc` is about to run.
    #[inline]
    fn enter_block(&mut self, pc: u32) {
        self.code_page = pc & !(lift::PAGE - 1);
    }

    /// Open the step of the instruction at `pc`.
    #[inline]
    fn open(&mut self, pc: u32) {
        self.exec.begin_insn(pc);
        self.open = Some(pc);
        self.nloaded = 0;
        self.fast_loaded = 0;
        if !::core::mem::take(&mut self.primed) {
            // Spelled out so that the snapshot is copied only when there is
            // one to take: as `bool::then` the compiler moved the whole
            // `Option<Pends>` through the stack at every boundary.
            let sys = &self.exec.state().sys;
            if sevonpend_armed(sys) {
                self.pends = Some(pend_bits(sys));
            } else if self.pends.is_some() {
                self.pends = None;
            }
        }
    }

    /// Close the step under way, which ended at `after` — `None` at an exit,
    /// where the PC is the block's to publish.
    #[inline]
    fn close(&mut self, after: Option<u32>) {
        let Some(before) = self.open.take() else {
            return;
        };
        // `Exec::step`'s epilogue. A SysTick that wraps into a pend is an
        // exception the next prologue may take, so the block leaves for it.
        let was = self.exec.state().sys.is_pending(Exception::SYSTICK);
        self.exec.step_epilogue(self.pends.as_ref());
        if !was && self.exec.state().sys.is_pending(Exception::SYSTICK) {
            self.leave = true;
        }
        self.steps += 1;
        if self.idle_on {
            let n = self.exec.used();
            match after {
                Some(a) if !self.exec.idle_needs_state(before, a) => {
                    self.exec.idle_step_between(before, a, n);
                }
                Some(_) => {
                    self.pending_idle = Some((before, n));
                    self.leave = true;
                }
                None => self.pending_idle = Some((before, n)),
            }
        }
    }

    /// Close `closes` steps at once: the open one, with everything charged
    /// since it opened, and `closes - 1` more whose charges have been made
    /// since — a run of boundaries with no access between them, which
    /// [`IrHost::headroom`] said none of could stop the block at
    /// (`Host::stretch` has the argument).
    ///
    /// One epilogue for them all, because counting is additive:
    /// `DWT_CYCCNT` wraps silently and SysTick, short of a wrap that pends
    /// its exception, ends where per-step counting would. `SEVONPEND`'s
    /// question has one answer across the run, since nothing between its
    /// steps can pend anything — so it is asked against the first step's
    /// snapshot, as the first step's epilogue asks it, and every later
    /// step's would find nothing new. And the idle tracker was quiet for
    /// every one of them.
    fn close_run(&mut self, closes: u64) {
        let was = self.exec.state().sys.is_pending(Exception::SYSTICK);
        self.exec.step_epilogue(self.pends.as_ref());
        if !was && self.exec.state().sys.is_pending(Exception::SYSTICK) {
            self.leave = true;
        }
        self.steps += closes;
        self.batched += closes;
        if self.idle_on {
            // `headroom` bounded the run by the tracker's quiet steps.
            self.exec
                .idle_pass(u32::try_from(closes).unwrap_or(u32::MAX));
        }
        self.open = None;
    }

    /// Take a run of boundaries the way [`Host::stretch`] does, but owe
    /// the steps it closes their epilogue rather than running it: count
    /// the cycles, close and open the steps by number, and leave
    /// everything that reads the counters to [`Host::settle`], which runs
    /// that epilogue once, for every step owed, before anything can
    /// observe the difference.
    ///
    /// The steps' epilogues are what a run of boundaries costs, and nothing
    /// a block does between two of them looks at what they produce — not
    /// the arithmetic, not a load or store served by generated code
    /// (`Exec::note_fast_access` charges a cycle and publishes the position,
    /// both from the cycle count, which is always current), not
    /// [`IrHost::spent`] or [`IrHost::headroom`], which count what is owed.
    /// What does — a load or store through the interpreter's own path,
    /// which can read `SYST_CVR` or `DWT_CYCCNT`, fault, or pend; a
    /// boundary announced one at a time; a deferred or declined exit; the
    /// end of the run — settles first. So the epilogue runs once for many
    /// blocks rather than once per run of boundaries, and its result is
    /// the per-step one for [`Host::close_run`]'s reasons: counting is
    /// additive, `headroom` keeps every owed cycle short of a SysTick pend
    /// (it counts `owed_used` as charged and not yet counted), and nothing
    /// between the steps can pend anything, so `SEVONPEND` has the one
    /// answer, asked against the snapshot the last opened step took.
    ///
    /// With the idle tracker on, only as many steps as it would count down
    /// through without looking (`core::idle::Tracker::quiet`), which
    /// [`Host::pay`] then hands it in one `pass` — what [`Host::close_run`]
    /// does for a run, extended to the exit's step, which the tracker takes
    /// the same way while it is quiet. Beyond that, a step may be the one
    /// it starts recording at, and [`Host::stretch`] keeps the eager way.
    ///
    /// Not every run `stretch` is handed was bounded by the headroom: one
    /// with no boundary it could leave at — an exit alone, or a block's
    /// first boundary — is taken whatever the headroom (`need` is zero),
    /// and its epilogue may be the one at whose end SysTick pends. So the
    /// cycles owed are held below the timer's runway here, which is the
    /// whole of what makes one late epilogue the per-step ones: a pend
    /// still happens in the epilogue it happens in. Answers whether the
    /// run was taken; `false` leaves it to the eager way.
    ///
    /// `ordinary_last` and `ordinaries` are `stretch`'s; the caller has
    /// checked that the run ends at an ordinary boundary or at an exit,
    /// and that it closes or opens a step.
    ///
    /// `always`, because `#[inline]` left it a call from `flush_thunk` on
    /// every run, which was 3% of the ALU guest's host instructions and 6%
    /// of the RAM and call guests'.
    #[inline(always)]
    fn owe(&mut self, stretch: &Stretch<'_>, ordinary_last: bool, ordinaries: u64) -> bool {
        let opened = self.open.is_some();
        // What the open step had charged; a block's first boundary opens
        // its step from zero, as `Host::open` does.
        let prior = if opened { self.exec.used() } else { 0 };
        // Every ordinary boundary closes the step before it — the first one
        // the step already open, if there is one — and an exit closes the
        // last.
        let closes = ordinaries - u64::from(!opened) + u64::from(!ordinary_last);
        let charged = stretch.before + stretch.after;
        if self.idle_on && self.owed + closes > u64::from(self.exec.idle_quiet()) {
            return false;
        }
        if closes == 0 {
            // A block's first boundary, alone: it opens a step, which has
            // charged everything in the run.
            self.exec.charge_as(charged, charged);
        } else {
            let owed_used = self.owed_used + prior + stretch.before;
            let sys = &self.exec.state().sys;
            if !sys.counters_off() && owed_used >= sys.systick_runway() {
                return false;
            }
            self.owed += closes;
            self.owed_used = owed_used;
            self.exec.charge_as(charged, stretch.after);
            self.steps += closes;
            // As `stretch` counts them: an exit's close is not batched.
            self.batched += closes - u64::from(!ordinary_last);
        }
        if ordinary_last {
            self.open = Some(stretch.last.pc as u32);
            self.reopen = true;
            // What `Host::open` resets for the instruction it opens, and
            // which a load in it appends to before any settling.
            self.nloaded = 0;
            self.fast_loaded = 0;
        } else {
            self.open = None;
            self.reopen = false;
        }
        true
    }

    /// Run what [`Host::owe`] left owed: the closed steps' one epilogue,
    /// then the open step's [`Exec::begin_insn`] and `SEVONPEND` snapshot
    /// — the order `Host::close_run` and `Host::open` have — with the open
    /// step's own charges kept for its own epilogue.
    #[inline]
    fn settle(&mut self) {
        if self.owed != 0 {
            self.pay();
        }
        self.begin();
    }

    /// [`Host::settle`] for a load or store through the interpreter's path
    /// to `addr`: the open step is begun, which the access reads (its
    /// address, for the spin detector and `DWT_PCSR`), and the epilogue
    /// still owed is run only for the private peripheral bus, which is
    /// where the counters it advances — `SYST_CVR`, `DWT_CYCCNT` — are read
    /// and where a store can pend. Anywhere else the access reaches
    /// nothing that epilogue changes: memory and devices see the cycle
    /// count, which is current, and a fault the access raises is delivered
    /// once the run is over, settled.
    #[inline]
    fn settle_for(&mut self, addr: u32) {
        if addr >> 20 == 0xe00 {
            self.settle();
            // A read of SYST_CSR advances the timer through the load.
            // It can pend SysTick before close() samples the old pending
            // set, so leave for arbitration at the next boundary. Only
            // ARMv7-M lifts blocks here. The v8-M alias is interpreted.
            if addr & !3 == SYST_CSR {
                self.leave = true;
            }
        } else {
            self.begin();
        }
    }

    /// The owed epilogue, with the open step's own charges kept.
    #[inline(never)]
    fn pay(&mut self) {
        let used = self.exec.used();
        self.exec.set_used(self.owed_used);
        let was = self.exec.state().sys.is_pending(Exception::SYSTICK);
        self.exec.step_epilogue(self.pends.as_ref());
        if !was && self.exec.state().sys.is_pending(Exception::SYSTICK) {
            self.leave = true;
        }
        if self.idle_on {
            // `Host::owe` kept these within the tracker's quiet steps.
            self.exec
                .idle_pass(u32::try_from(self.owed).unwrap_or(u32::MAX));
        }
        self.owed = 0;
        self.owed_used = 0;
        self.exec.set_used(used);
    }

    /// Begin the step [`Host::owe`] opened, if it has not been: what
    /// [`Host::open`] does at a boundary, but for the cycles the step has
    /// charged since, which are kept. Its `SEVONPEND` snapshot is the one a
    /// still-owed epilogue then asks against, and the same one it already
    /// held: nothing between the two can pend anything.
    #[inline]
    fn begin(&mut self) {
        if !self.reopen {
            return;
        }
        self.reopen = false;
        let Some(pc) = self.open else {
            return;
        };
        let used = self.exec.used();
        self.exec.begin_insn(pc);
        self.exec.set_used(used);
        if !::core::mem::take(&mut self.primed) {
            let sys = &self.exec.state().sys;
            if sevonpend_armed(sys) {
                self.pends = Some(pend_bits(sys));
            } else if self.pends.is_some() {
                self.pends = None;
            }
        }
    }

    /// Hand what this core's stores touched to the dirty log, and leave at
    /// the next boundary if that was the running block's own page — under
    /// any of the addresses its bytes have ([`Aliasing`]).
    #[inline]
    fn note_written(&mut self) {
        if let Some((lo, hi)) = self.exec.take_written() {
            self.dirty.note(lo, hi - lo);
            let page = u64::from(self.code_page);
            if lo < page + u64::from(lift::PAGE) && hi > page {
                self.leave = true;
            }
            if !self.aliasing.is_empty() {
                self.note_aliases(lo, hi);
            }
        }
    }

    /// [`Host::note_written`] for the other names of `[lo, hi)`.
    #[inline(never)]
    fn note_aliases(&mut self, lo: u64, hi: u64) {
        let page = u64::from(self.code_page);
        let (dirty, leave) = (&mut self.dirty, &mut self.leave);
        self.aliasing.each_other(lo, hi, |a, b| {
            dirty.note(a, b - a);
            if a < page + u64::from(lift::PAGE) && b > page {
                *leave = true;
            }
        });
    }

    /// After every access: an input that moved, or a topology that did, is
    /// the interpreter's step loop's to see.
    #[inline]
    fn after_access(&mut self) {
        if self.lines.version() != self.seen || self.exec.space().generation() != self.generation {
            self.leave = true;
        }
    }

    /// Keep what generated code may serve itself to what it may serve
    /// exactly, after anything that could have changed it: a position near
    /// the cursor's deadline (`Exec::fast_room`) or a topology that moved
    /// under the run empties the table, in place, so every access for the
    /// rest of the block takes the call. The block leaves at its next
    /// boundary for the second anyway; the first is rare and costs a refill.
    #[inline]
    fn guard(&mut self) {
        if let Some(fast) = self.tlb.as_deref_mut()
            && fast.filled
            && (!self.exec.fast_room(FAST_MARGIN)
                || self.exec.space().generation() != self.generation)
        {
            fast.empty();
            self.resolved = [NO_PAGE; 2];
        }
    }

    /// After a store to the private peripheral bus: if it changed the MPU,
    /// nothing the table holds may be served again. The block leaves at its
    /// next boundary; until then — the rest of a multiple store, which stays
    /// on the private peripheral bus — every access takes the call.
    #[inline(never)]
    fn mpu_moved(&mut self) {
        let key = self.exec.mpu_key();
        if let Some(fast) = self.tlb.as_deref_mut()
            && fast.sync_mpu(&key)
        {
            self.resolved = [NO_PAGE; 2];
            self.plans = None;
        }
    }

    /// Remember how the page an access the interpreter just made
    /// successfully resolves, so generated code can serve the next one —
    /// where it is plain memory the core has nothing of its own to say
    /// about, and only while generated code may serve it at all.
    #[inline]
    fn fill(&mut self, kind: AccessKind, addr: u32) {
        // The page this kind of access last resolved — the device register
        // a poll reads, every time — is one comparison.
        let page = addr & !0xfff;
        let k = usize::from(kind == AccessKind::Store);
        if self.resolved[k] == page {
            return;
        }
        let addr64 = u64::from(addr);
        let known =
            |fast: &Fast, ctx| fast.tlb.caches(kind, addr64, ctx) || fast.is_refused(kind, page);
        if self
            .tlb
            .as_deref()
            .is_none_or(|fast| !known(fast, self.ctx))
        {
            self.fill_page(kind, addr);
        }
        // Only a page the table now holds, or now knows it refuses, is
        // remembered: one refused here for the deadline or the topology is
        // asked about again.
        if self
            .tlb
            .as_deref()
            .is_some_and(|fast| known(fast, self.ctx))
        {
            self.resolved[k] = page;
        }
    }

    /// [`Host::fill`] for a page not yet resolved.
    #[inline(never)]
    fn fill_page(&mut self, kind: AccessKind, addr: u32) {
        let addr64 = u64::from(addr);
        let (loads, stores) = self.exec.fast_mem();
        let allowed = if kind == AccessKind::Store {
            stores
        } else {
            loads
        };
        if !allowed
            || self.exec.space().generation() != self.generation
            || !self.exec.fast_room(FAST_MARGIN)
        {
            return;
        }
        let access = if kind == AccessKind::Store {
            super::sys::Access::Write
        } else {
            super::sys::Access::Read
        };
        let plain = self.exec.plain_page(addr);
        let ctx = self.ctx;
        let Some(fast) = self.tlb.as_deref_mut() else {
            return;
        };
        // The MPU is asked only of a page the space resolved to RAM: a
        // device page — a status register a poll reads — is refused by the
        // space already, and walking the MPU's spans for it every time the
        // table is emptied near the cursor's deadline was a few percent of
        // a polling loop.
        if !plain {
            fast.note_refused(kind, addr & !0xfff);
        } else if fast.fill(kind, addr64, ctx)
            && !self.exec.mpu_allows_page(addr, access, self.privileged)
        {
            // Filled, and not the MPU's to allow: the entry just written goes.
            fast.refuse(kind, addr64, ctx);
        }
    }
}

impl IrHost for Host<'_, '_> {
    /// The slot array, and nothing else: the promise [`FastMem::slot_plan`]
    /// makes.
    #[inline]
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        u128::from(self.slots.get(usize::from(slot.0)).copied().unwrap_or(0))
    }

    /// The slot array, and nothing else: the promise
    /// [`FastMem::slot_store_plan`] makes. Every value a block writes is a
    /// canonical temporary of the slot's type, so [`Host::sync_out`]'s
    /// narrowing loses nothing.
    #[inline]
    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        if let Some(cell) = self.slots.get_mut(usize::from(slot.0)) {
            *cell = value as u64;
        }
    }

    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        self.settle_for(addr as u32);
        let check = lift::alignment_check(mem);
        let bytes = mem.size.bytes() as u32;
        let read = self
            .exec
            .lifted_load(addr as u32, bytes, check, self.privileged);
        self.after_access();
        self.guard();
        match read {
            Ok(v) => {
                if let Some(slot) = self.loaded.get_mut(self.nloaded) {
                    *slot = v;
                    self.nloaded += 1;
                }
                self.fill(AccessKind::Load, addr as u32);
                Ok(u64::from(v))
            }
            Err(trap) => {
                self.trap = Some(trap);
                Err(BusError::BadAccess)
            }
        }
    }

    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        self.settle_for(addr as u32);
        let check = lift::alignment_check(mem);
        let bytes = mem.size.bytes() as u32;
        let addr = addr as u32;
        let wrote = self
            .exec
            .lifted_store(addr, bytes, value as u32, check, self.privileged);
        self.note_written();
        // The private peripheral bus: anything in the System Control Space
        // may have changed what the next step's prologue decides — a pend,
        // an enable, a priority, the MPU, `CCR`, `SCR`, a reset request.
        if addr >> 20 == 0xe00 {
            self.leave = true;
            self.mpu_moved();
        }
        self.after_access();
        self.guard();
        if wrote.is_ok() {
            self.fill(AccessKind::Store, addr);
        }
        wrote.map_err(|trap| {
            self.trap = Some(trap);
            BusError::BadAccess
        })
    }

    #[inline]
    fn charge(&mut self, ticks: u64) {
        self.exec.charge(ticks);
    }

    /// The floating-point and DSP arithmetic (`super::helpers`): the
    /// interpreter's own functions, pure, so nothing here reads or writes
    /// the core.
    fn call_helper(&mut self, id: u32, args: &[u128]) -> Result<(u128, u128)> {
        super::helpers::eval(id, args)
            .map(|(a, b)| (u128::from(a), u128::from(b)))
            .ok_or(rsemu_core::error::Error::Unimplemented(
                "a v7-M helper id no lifter emits",
            ))
    }

    fn insn_start(&mut self, mark: &InsnStart) {
        self.settle();
        if lift::is_exit(mark) {
            self.close(None);
            return;
        }
        if let Some(width) = lift::deferred_width(mark.next_pc) {
            // The instruction's step stays open: the engine finishes it.
            self.deferred = Some((mark.pc as u32, width));
            return;
        }
        if mark.next_pc == lift::DECLINED {
            self.declined = true;
            return;
        }
        let pc = mark.pc as u32;
        self.close(Some(pc));
        self.open(pc);
    }

    #[inline]
    fn spent(&self) -> bool {
        // Monotone, as the seam asks: every flag only latches, and the
        // allowance only shrinks against a count that only grows.
        self.leave
            || self.declined
            || self.deferred.is_some()
            || self.exec.stretch_used() >= self.exec.room()
    }

    /// How far a run of boundaries with nothing but charges between them can
    /// go before any of them could stop the block — the smallest of three
    /// distances, each a lower bound:
    ///
    /// * **the allowance**: what is left of [`Exec::room`], which is
    ///   [`IrHost::spent`]'s own comparison as a distance, and zero exactly
    ///   when one of `spent`'s latches is set;
    /// * **SysTick**: the clocks before a timer wraps into a pend
    ///   (`Sys::systick_runway`), less what the open step has charged and
    ///   not yet counted, and less [`EXIT_TICKS`]. A run shorter than that
    ///   has no step at whose end the exception becomes pending, which is the
    ///   one way counting is not additive — and so the one way the
    ///   interpreter's per-step epilogue could have stopped the block inside
    ///   it. `EXIT_TICKS` covers the charges a run that ends in an exit makes
    ///   after its last ordinary boundary, which `need` does not count and
    ///   [`Host::stretch`] counts in the same epilogue: so no batched
    ///   epilogue pends SysTick at all, and a pend is never moved across the
    ///   exception return or the fault a deferred or declined instruction
    ///   then makes;
    /// * **the idle tracker**: the steps it would only count down through
    ///   (`core::idle::Tracker::quiet`). Every instruction this frontend
    ///   lifts charges its cycle right after its boundary, so a run whose
    ///   `need` fits here closes no more steps than that.
    ///
    /// Of the promises [`IrHost::headroom`] asks for, the first holds as a
    /// bound rather than an equality — the second and third terms can be
    /// zero where `spent` is not, which only ever sends a run to the event
    /// loop — and the other two are [`Host::stretch`]'s to keep.
    #[inline]
    fn headroom(&self) -> Option<u64> {
        if self.leave || self.declined || self.deferred.is_some() {
            return Some(0);
        }
        let mut room = self.exec.room().saturating_sub(self.exec.stretch_used());
        let sys = &self.exec.state().sys;
        if room != 0 && !sys.counters_off() {
            let counted = self
                .exec
                .used()
                .saturating_add(self.owed_used)
                .saturating_add(EXIT_TICKS);
            room = room.min(sys.systick_runway().saturating_sub(counted));
        }
        if room != 0 && self.idle_on {
            // Less the steps already owed it, which it has not been told.
            room = room.min(u64::from(self.exec.idle_quiet()).saturating_sub(self.owed));
        }
        Some(room)
    }

    /// A run of boundaries taken whole, with what [`Host::insn_start`] would
    /// have done at each of them done once.
    ///
    /// Each ordinary boundary closes a step and opens the next. Only the
    /// last opened one stays open, so the run's closes are one batched
    /// epilogue ([`Host::close_run`]) over everything charged ahead of the
    /// last ordinary boundary, and an [`Host::open`] at it. An exit,
    /// deferred or declined boundary can only be a run's last — a terminator
    /// follows it — and is then announced as the event loop would announce
    /// it, after the boundary ahead of it.
    ///
    /// In that case the batched epilogue has also counted the charges the
    /// step it leaves open made, and that step is opened from zero. Counting
    /// is additive, so what the step's own epilogue — the exit's, or the
    /// engine's for a deferred or declined instruction — later counts makes
    /// the same total, and `headroom`'s [`EXIT_TICKS`] keeps a SysTick pend
    /// out of the batched epilogue, so none moves to the other side of what
    /// that instruction then does. The one difference left, the step's
    /// `used` handed to the idle tracker, is read only by a tracker
    /// recording a candidate, and `headroom` admitted the run because it is
    /// not.
    // `always`: a second caller (the backend's hand-over of a self-link's
    // rounds) made `#[inline]` alone a call from `flush_thunk` on every run.
    #[inline(always)]
    fn stretch(&mut self, stretch: &Stretch<'_>) {
        let last = stretch.last;
        let ordinary_last = ordinary(last);
        // The ordinary boundaries, of which the last is the step left open.
        let ordinaries = stretch.count - u64::from(!ordinary_last);
        if (ordinary_last || lift::is_exit(last))
            && (ordinaries != 0 || self.open.is_some())
            && self.owe(stretch, ordinary_last, ordinaries)
        {
            return;
        }
        self.stretch_eagerly(stretch, ordinary_last, ordinaries);
    }
}

impl Host<'_, '_> {
    /// [`IrHost::stretch`] for a run [`Host::owe`] does not take: what is
    /// owed is paid, then the run's steps are closed and opened one
    /// epilogue at a time. Out of line, so that the owing path the backend
    /// calls on every run is the small one.
    #[inline(never)]
    fn stretch_eagerly(&mut self, stretch: &Stretch<'_>, ordinary_last: bool, ordinaries: u64) {
        let last = stretch.last;
        self.settle();
        let target = if ordinary_last {
            Some(last)
        } else {
            stretch.prev
        };
        debug_assert!(stretch.prev.is_none_or(ordinary));
        if ordinaries == 0 {
            // Nothing opens or closes: the open step's charges, and the exit.
            self.exec.charge(stretch.before);
            self.insn_start(last);
            self.exec.charge(stretch.after);
            return;
        }
        let target = target.expect("a run of two or more names the boundary ahead of its last");
        // A block's first boundary opens a step and closes none.
        let closes = if self.open.is_none() {
            self.open(target.pc as u32);
            ordinaries - 1
        } else {
            ordinaries
        };
        self.exec.charge(stretch.before);
        if closes > 0 {
            self.close_run(closes);
            self.open(target.pc as u32);
        }
        if !ordinary_last {
            self.insn_start(last);
        }
        self.exec.charge(stretch.after);
    }
}

/// The slot array for `state`, in [`lift`]'s numbering.
fn slots_of(state: &super::State) -> [u64; lift::SLOT_COUNT as usize] {
    let mut slots = [0u64; lift::SLOT_COUNT as usize];
    for (cell, &r) in slots.iter_mut().zip(&state.r) {
        *cell = u64::from(r);
    }
    for k in 0..4 {
        slots[16 + k] = u64::from((state.xpsr >> (31 - k)) & 1);
    }
    slots[lift::IT.0 as usize] = u64::from(state.itstate());
    slots[usize::from(lift::Q.0)] = u64::from(state.xpsr & xpsr::Q != 0);
    slots[usize::from(lift::GE.0)] = u64::from((state.xpsr & xpsr::GE) >> 16);
    #[cfg(feature = "cpu-arm-v7m-fp")]
    {
        let s0 = usize::from(lift::S0);
        for (cell, &v) in slots[s0..s0 + 32].iter_mut().zip(&state.fp.s) {
            *cell = u64::from(v);
        }
        slots[usize::from(lift::FPSCR.0)] = u64::from(state.fp.fpscr);
    }
    slots
}

/// Whether a boundary is an ordinary one, which closes the step before it
/// and opens its own — not an exit, a deferred exit or a declined one
/// (`Host::insn_start`'s first three arms).
#[inline]
fn ordinary(mark: &InsnStart) -> bool {
    !lift::is_exit(mark)
        && lift::deferred_width(mark.next_pc).is_none()
        && mark.next_pc != lift::DECLINED
}

impl StoreLog for Host<'_, '_> {
    #[inline]
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
        if self.dirty.is_empty() {
            return;
        }
        // Every page handed over loses its blocks (the dispatcher's sink is
        // `BlockCache::note_write`), so it loses what they were lifted from.
        let mut sources = self.sources.borrow_mut();
        self.dirty.drain_dirty(&mut |page| {
            if let Ok(p) = u32::try_from(page) {
                sources.forget(p);
            }
            sink(page);
        });
    }
}

/// Plain memory served from generated code, through the runtime's software
/// TLB, and everything else through the interpreter's own path.
///
/// An access to plain RAM is not only its bytes: it charges its cycle,
/// publishes the core's position — which can catch a lazily advanced device
/// up and raise an interrupt — asks the scheduler whether its stop moved, and
/// feeds the spin detector and the idle tracker's hooks. The fast path keeps
/// each of those or is not offered:
///
/// * **the cycle, the position and the scheduler** are
///   `Exec::note_fast_access`, the same three steps `Exec::load_mem` makes,
///   called once the bytes have moved. The one reordering — the bytes before
///   the publish — is the same access exactly when publishing only stores a
///   number, which is when the position is short of the cursor's deadline;
///   the table is kept empty whenever the core is within [`FAST_MARGIN`] of
///   it (`Host::guard`, asked after every access and at every block's entry);
/// * **the hooks** have nothing to do unless the detector is armed or the
///   tracker recording or watching stores, and then no plan is published
///   (`Exec::fast_mem`);
/// * **everything the core says about an address** — the private
///   peripheral bus, bit-banding, a Cortex-M7's data cache, BE-8 — keeps the
///   access on the interpreter's path: no plan with the cache present or a
///   big-endian core, and a page that is not plain to the core is refused
///   rather than filled (`Exec::plain_page`);
/// * **an enabled MPU** is asked where a page is filled: only a page it
///   allows whole, for that kind of access at the run's privilege, is
///   filled (`Exec::mpu_allows_page`), and everything else is refused and
///   faults, or not, on the interpreter's path. Entries are tagged with the
///   privilege ([`world`]), so a page filled for privileged code is never
///   served to unprivileged code, and the table is emptied whenever the
///   MPU's configuration differs from the one it was filled under
///   ([`MpuKey`]) — checked when a run starts and after every store a block
///   makes to the private peripheral bus, which ends the block;
/// * **what the space says** is `jit::Tlb::fill`'s: one direct RAM leaf
///   over the whole page, with the permission and no constraint — or, on
///   the STM32L496 and L4S5, whose core sits behind the firewall's filter,
///   the same of the memory behind it where the filter publishes the whole
///   page clear for the access (`core::space`'s `passage` contract). A
///   device, a ROM, a hole, and a page the filter still has to judge take
///   the call: the call gate, a segment while closed, a fetch that may
///   close it, every master's access. What the filter publishes moves the
///   space's generation before it takes effect, and a moved generation
///   empties the table (`Host::guard`), so nothing it served outlives the
///   verdict it was filled under;
/// * **a store** also notes its range for the self-modifying-code filter and
///   the running block's own page, marks the RAM's dirty bitmap, and tells
///   the exclusive monitor, as `Exec::store_mem` and the access cache do.
///
/// A fault cannot happen on the fast path, and an `LDM` that faults after
/// fast loads reads what they loaded back from memory ([`correct_block_load`]).
///
/// `jumps`/`jump_key` and `tick_plan` are left at their defaults, measured:
/// an interworking return is a deferred exit that leaves generated code, so
/// no entry into it meets a block twice and a jump table would never be
/// read; and [`Host::stretch`] closes and opens steps, which is more than
/// the one addition a tick plan may stand for. `docs/cpu/arm.md` has the
/// numbers.
impl FastMem for Host<'_, '_> {
    /// Asked at every block's entry. The position has moved since the last
    /// access by the blocks between, so the deadline is asked again; the
    /// plans themselves are the run's (`Host::plans`).
    #[inline]
    fn mem_plans(&mut self) -> (Option<MemPlan>, Option<MemPlan>) {
        if self.live {
            self.guard();
        }
        if let Some(plans) = self.plans {
            return plans;
        }
        let (loads, stores) = self.exec.fast_mem();
        let plans = match self.tlb.as_deref_mut() {
            Some(fast) if fast.ram && (loads || stores) => {
                let (l, s) = fast.tlb.plans(self.ctx);
                (loads.then_some(l), stores.then_some(s))
            }
            _ => (None, None),
        };
        self.plans = Some(plans);
        plans
    }

    fn load_plan(&mut self) -> Option<MemPlan> {
        self.mem_plans().0
    }

    /// The slot array: `read_slot` is an index into it and nothing else.
    fn slot_plan(&mut self) -> Option<SlotPlan> {
        Some(SlotPlan {
            base: self.slots.as_ptr(),
        })
    }

    /// The same array for writing: `write_slot` stores the cell and does
    /// nothing else, for every slot this frontend names.
    fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
        Some(SlotStorePlan {
            base: self.slots.as_mut_ptr(),
            len: self.slots.len(),
        })
    }

    fn store_plan(&mut self) -> Option<MemPlan> {
        self.mem_plans().1
    }

    /// The lift's `goto_tb` goes back to the block's own entry only under
    /// the key the block was lifted under (`lift`'s `exit_to`), and what
    /// [`Lifter`]'s `enter` does at a chained entry — tell the idle tracker
    /// about a step, compute the key, admit the page — is nothing there
    /// once [`Host::link_room`] has said yes: no step is pending, the key
    /// is the block's, the page is the block's. And a run handed to
    /// [`Host::stretch`] later is the same run: [`Host::owe`] reads nothing
    /// a block in between could have moved.
    #[inline]
    fn links(&self) -> bool {
        true
    }

    /// A load generated code serves is a cycle and nothing else here: the
    /// table is empty whenever the core stands within [`FAST_MARGIN`] —
    /// more than a block can charge — of the cursor's deadline, checked at
    /// every block's entry, so no position a hit would have published
    /// catches a device up; `Exec::note_fast_access`'s stall and stop
    /// questions have nothing to answer after plain memory; and
    /// [`correct_block_load`] is handed which loads were served
    /// ([`FastMem::fast_loads`]).
    #[inline]
    fn defers_loads(&self) -> bool {
        true
    }

    fn fast_loads(&mut self, mask: u64) {
        self.deferred_fast = Some(mask);
    }

    /// [`IrHost::headroom`], which already holds a run below the
    /// allowance, a SysTick pend and the idle tracker's quiet steps, and
    /// counts what is owed; nothing while the idle tracker waits to be told
    /// about a step, which only a chained entry does.
    #[inline]
    fn link_room(&mut self) -> u64 {
        if self.pending_idle.is_some() {
            return 0;
        }
        self.headroom().unwrap_or(0)
    }

    /// With no live cursor a RAM access can reach nothing — no device is
    /// caught up, no input or topology moves — so the cycle is all of it.
    #[inline]
    fn note_fast_load(&mut self) {
        self.exec.note_fast_access();
        if self.live {
            self.after_access();
            self.guard();
        }
        if self.nloaded < self.loaded.len() {
            self.fast_loaded |= 1 << self.nloaded;
            self.nloaded += 1;
        }
        self.inlined += 1;
    }

    #[inline]
    fn note_fast_store(&mut self, addr: u64, bytes: u64) {
        if let Some(fast) = self.tlb.as_deref_mut() {
            let landed = fast.tlb.note_fast_store(addr, bytes);
            debug_assert!(
                landed.is_some(),
                "an inlined store used an entry with no RAM"
            );
        }
        self.exec.space().monitor().note_store(addr, bytes);
        self.exec.note_fast_store(addr as u32, bytes as u32);
        self.note_written();
        if self.live {
            self.after_access();
            self.guard();
        }
        self.inlined += 1;
    }
}
