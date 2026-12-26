//! The translated execution engine: this core's blocks, through [`jit`].
//!
//! [`lift`](super::lift) is the frontend, [`jit`] is the runtime, and this
//! module is what joins them to a *machine*: `engine = "jit"` on a
//! `cpu.arm.a64` object reaches [`advance`], and `machines/arm64-virt.machine`
//! boots on it.
//!
//! [`jit`]: rsemu_jit
//!
//! # The claim, and what it costs to keep
//!
//! *A cache hit, a cache miss, an interpreted run and a compiled run are
//! indistinguishable to the guest, **including cycle counts**.*
//! (`ROADMAP.md` §0.) That is the shape of this file rather than a hope — each
//! rule below exists because the alternative diverges:
//!
//! * **The memory path is the interpreter's, literally.** [`IrHost::load`] and
//!   [`IrHost::store`] here call `Exec::load` and `Exec::store` — the same
//!   functions `Exec::step` calls, over the same `mmu::Tlb`, charging the same
//!   ticks through the same `Exec::charge`. Not *a* memory path that agrees,
//!   *the* memory path. A second implementation would have to reproduce the
//!   alignment check, the per-byte split, the walk's tick cost and the broken
//!   reservation, and `differential`'s own host is the evidence that
//!   reproducing them is a job rather than a line.
//! * **The entry fetch translation happens on every block execution**, not
//!   once at lift time. A translated block skips the fetch, but the
//!   interpreter's first fetch *translates*, and a translation that misses the
//!   core's TLB walks and charges for the walk. A cached block that skipped it
//!   would run the same instructions for fewer ticks the second time round.
//!   [`admit`] is where it happens, [`Frontend::enter`] is the hook that lets
//!   a *chained* successor pay it too, and a call runs up to [`CHAIN`] blocks.
//!
//!   The other half of that rule is the one the RISC-V engine records as
//!   having cost it four ticks of drift on a cached corpus, and it is honoured
//!   here: a **failed** entry translation must not be charged twice. When
//!   [`admit`] answers [`Admit::Trap`] the block does not run and the trap is
//!   delivered from the walk that just happened — the interpreter is not asked
//!   to re-walk, because it would charge the walk again.
//! * **A block leaves at the instruction boundary the quantum runs out on.**
//!   The guest's *stopping point* inside a scheduler quantum must not depend
//!   on the engine: the overrun is carried as `State::debt`, and both it and
//!   the cycle count are in the snapshot a machine's state hash is taken over.
//!   [`IrHost::spent`] is the seam — [`Host::allowance`] against `Exec::used`,
//!   asked at every guest instruction boundary but a block's first — and it
//!   makes the stopping point *equal* to an interpreted core's rather than
//!   merely bounded, because `Cpu::run_budget` runs an instruction on exactly
//!   the same condition.
//!
//!   It replaced a guard that refused any block whose worst case did not fit,
//!   and that guard is the largest number this file has ever recorded. A cold
//!   PC's worst case is 5 188 ticks — sixty-four instructions of a split,
//!   walked pair access — against an `arm64-virt` quantum of 10 000, so the
//!   last half of every quantum could admit nothing; and the PC after each
//!   interpreted instruction is in the middle of a block, so the tail never
//!   recovered. `Probe`, which lifted a cold PC to price it rather than
//!   guessing, closed half of that. The seam closes the rest and deletes both.
//! * **A pending interrupt is looked for at every block boundary**, chained
//!   ones included, which is what keeps a sixteen-block chain
//!   indistinguishable from sixteen one-block calls. A store into the GIC ends
//!   its block by construction ([`lift`](super::lift), "A store ends the
//!   block"), so the interrupt it raises is seen before the next block starts.
//!
//! # What it buys, measured
//!
//! On the guest this exists for — `machines/arm64-virt.machine` booting
//! Linux 6.12.94 `arm64` with a busybox initramfs, 1 GiB of DRAM, `engine =
//! "jit-host"` — over the **boot**, from reset to `/init`'s own banner. The
//! window is a guest-side milestone rather than a wall-clock one, so both
//! columns do exactly the same guest work: the same 137 984 quanta and the
//! same 1 071 503 716 guest instructions, give or take the three that an
//! exception entry is counted as when it is taken from the interpreter rather
//! than out of a block. The median of three interleaved reps is reported,
//! because the host is shared and a control measured in a different sitting is
//! not one.
//!
//! | | before [`IrHost::spent`] | with it |
//! | --- | --- | --- |
//! | wall clock | 23.30 s | **19.54 s** (1.19×) |
//! | guest instructions retired **inside** a block | 1 045 147 550 (97.54%) | 1 065 491 373 (**99.44%**) |
//! | guest instructions the interpreter took | 26 356 169 | **6 012 343** (−77.2%) |
//!
//! Every run of both columns charged the same cycles and ended on the same
//! state hash, which is the claim at the top of this file: the guard went, and
//! the guest did not notice.
//!
//! An older sweep, over twenty seconds of virtual time and against the
//! interpreter, is the ratio worth keeping beside that: `interp` 18.94 s,
//! `jit` 10.42 s (1.82×), `jit-host` 3.37 s (**5.61×**). What the mechanisms
//! did over that run:
//!
//! | | |
//! | --- | --- |
//! | blocks executed | 23 810 578 |
//! | of those, compiled to host code | 23 809 916 (**99.997%**) |
//! | of those, reached by a patched exit | 20 571 853 (86.4%) |
//! | distinct blocks lifted | 17 638 |
//! | compiled loads served by an inlined probe | 18 712 518 |
//! | compiled stores served the same way | 13 350 310 |
//! | translations a guest store invalidated | 10 037 |
//!
//! The blocks the code generator refused are the ones holding a `UDIV` or an
//! `SDIV`, which are the only two ops this frontend emits that `jit::x86` does
//! not lower. That is 0.003%, and it is why [`lift`](super::lift) goes out of
//! its way not to emit [`Opcode::ADDC`](rsemu_ir::Opcode::ADDC): the
//! architecture's own `AddWithCarry` is refused too, and `CMP` is `SUBS`, so a
//! lifter that used it would have had *every* block refused rather than six
//! hundred.
//!
//! The inlined probes are worth a step of that ratio on their own: before
//! `mmu::Tlb` had a shadow to publish, the same sweep put `jit-host` at
//! 6.92 s and **2.54×**.
//!
//! ## Where the interpreter is still reached, and where it used to be
//!
//! The instructions the interpreter ran over the boot above, by the reason
//! [`admit`] gave:
//!
//! | why the interpreter ran it | instructions | of all interpreted |
//! | --- | --- | --- |
//! | outside the lifted subset, already known | 6 010 437 | **99.97%** |
//! | a lift that produced nothing (the first sighting of such a PC) | 1 614 | 0.03% |
//! | a pending interrupt or a stalled `WFI` | 292 | 0.00% |
//! | the budget guard declined a block | **0** | — |
//!
//! That last row is the whole of this round. The same boot before the seam
//! interpreted 26 356 169 instructions, and since the guest work is identical
//! the difference — **20 343 826**, 77.2% of them, 1.90% of every guest
//! instruction in the boot — was the guard and nothing else.
//!
//! What is left is the frontend's documented exclusions, and they were
//! profiled by decoded table row over a boot of this kind: `MRS` 1 024 738 (of
//! which `SP_EL0` alone is 645 329 — Linux's `current`), the exclusives and
//! the acquire/release accesses 339 581, `MSR` 224 806, `SYS` — the
//! `DC`/`IC`/`TLBI` maintenance operations — 204 552, and `RBIT` 1 584. **Not
//! one SIMD or floating-point instruction executed**, and no `LDTR`/`STTR`
//! either: an `arm64` kernel booting to a busybox shell uses neither, so the
//! largest documented absence in the frontend is worth nothing at all on the
//! guest this core exists to run. That is written down so the next person
//! picks by measurement rather than by list order.
//!
//! **The first row of that list has since been picked.** `lift` now lifts an
//! `MRS` of the ten registers that cannot change inside a run and can be
//! read without a condition — `SP_EL0`, `DAIF`, `TCR_EL1`, `CTR_EL0` and
//! `ID_AA64ISAR0_EL1` among them — as a read of a slot [`Host::new`] fills
//! (`lift::publish_sysregs`) or as a constant, with the exception level and
//! `PSTATE.SP` in the block key as the guard (`lift`'s "Reading a system
//! register"). Over the first 200 ms of the same boot, with the same state
//! hash at the end:
//!
//! | | `MRS` interpreted | `MRS` lifted |
//! | --- | --- | --- |
//! | guest instructions the interpreter took | 1 799 938 | **794 452** |
//! | blocks executed | 14 267 494 | 13 702 340 |
//! | calls of [`advance`] | 2 323 837 | 1 493 341 |
//! | host instructions, whole run | 22 282 571 772 | **20 988 159 211** (−5.8%) |
//!
//! `SYS` was 204 552 of what was left, and half of that has gone the same
//! way: at EL1 a cache-maintenance operation is a no-op on this core, so
//! `lift` retires it inside the block (its "Cache maintenance"), and the
//! interpreter's count for the same span is **692 149**. What it still takes
//! there is the exclusives and the acquire/release accesses, about 340 000;
//! the three ways of writing `DAIF`, about 225 000 between them; and 102 249
//! `TLBI`s, which have to end a run because they move the translation
//! generation.
//!
//! # What is checked at a block boundary rather than at an instruction
//!
//! **Pending interrupts and the `WFI` stall**, and within a block nothing this
//! core does can raise either: `MSR`, `ERET`, `WFI`, `SVC` and every system
//! operation are outside the lifted subset and end the block — the `MRS`s
//! that are inside it read and change nothing — a **store** ends the block by
//! construction, and a line asserted from outside changes between quanta,
//! where both engines meet it at the same boundary.
//!
//! **The generic timer is not in that list, and used to be.** Its comparator
//! is reached by ticks the block itself charges, so nothing outside the run
//! decides when — an interpreted core samples `CNTPCT_EL0` once per
//! instruction and acts at the next boundary, and a chain that ran on to its
//! natural end took the same interrupt up to [`lift::MAX_INSNS`] instructions
//! later. That was written down here as "a real, bounded imprecision", and
//! bounded is not the property that matters: `ROADMAP.md` §0 asks for one
//! state hash across the engines, and an interrupt taken tens of ticks late is
//! a different `ELR_EL1` and, on a real guest, a different scheduling decision
//! after it. It cost an arm64 Linux boot its agreement at **23.46 seconds** of
//! guest time — the first timer to fire while the guest was inside lifted code
//! rather than parked in `WFI` — and nothing before that saw it.
//!
//! `Exec::timer_edge` closes it: the cycle the comparator is crossed on is
//! computed once per [`advance`] (the registers that decide it are written by
//! `MSR` and a block ends at one), and [`IrHost::spent`] compares the tick
//! counter against it at every guest instruction boundary, so the block leaves
//! on the boundary the interpreter would have taken the interrupt after.
//! `Exec::publish_timer_levels` is then called once per [`advance`] for the
//! same reason it is called once per `Exec::step`.
//!
//! [`Admitted::leave`] is the other half, and it took a third divergence to
//! find: that edge is computed **after** [`admit`] has looked for a pending
//! interrupt and then charged the entry translation, so a walk between the two
//! can cross the comparator with nobody left to notice. `Exec::timer_edge`
//! answers [`u64::MAX`] for an already-crossed comparator, which is the right
//! answer to its own question and the wrong edge for a run: the run has to
//! leave at its first boundary, not never. It needs a cold instruction fetch —
//! a `TLBI` — on the same instruction a timer fires on, which the synthetic
//! workload in `tests/engine_longrun.rs` reaches in 0.417 s of guest time and
//! a forty-second arm64 Linux boot does not reach at all.
//!
//! That started life as a four-line `leave_at` beside [`Host::new`], which
//! could only see the *first* block of a run and could only see the *timer*.
//! It is now the same question [`admit`] asks for the other two cores, at
//! every block boundary and about every interrupt: a walk's reads are as
//! capable of raising one as a walk's ticks, and a translation table over a
//! device is where that happens. See [`admit`].
//!
//! # Self-modifying code, and the one case that is not covered
//!
//! A store from a **translated block** is reported through [`StoreLog`] and
//! drained by the dispatcher at the next boundary. A store from an
//! **interpreted instruction** — an exclusive, an atomic, anything outside the
//! subset — is reported through the same `Exec::wrote` field the interpreter
//! fills, and [`advance`] drains it the same way.
//!
//! Bytes written by something that is **not** this core — a DMA engine, a
//! second core — are outside `jit::dispatch`'s contract and are not caught
//! here. The obvious hook is A64's own cache maintenance (`IC IVAU`, or the
//! `DSB`/`ISB` pair around it), and the RISC-V engine's measurement of the
//! equivalent — `FENCE.I`, 39 442 of them in thirty seconds of Linux guest
//! time, each throwing the whole cache away before it could warm — is why it is
//! not the hook here either. Closing it needs a write notification from the
//! address space for masters that are not the CPU, which `core::space` does
//! not have.
//!
//! # The inlined memory path, and the three AArch64 questions it raised
//!
//! `jit::fast` lets a host publish the software-TLB set its own accesses
//! resolve through, so generated code can inline a load instead of calling
//! back. The condition is not *"no walk is owed"* but *"a hit in the published
//! table implies a hit in the table that owes the walk"*, and a host makes
//! that true by writing the two in lockstep — which is `mmu::Tlb`'s shadow,
//! filled by `Exec::translate` at the same index for the same page.
//!
//! Three things about this architecture looked as though they might forbid it,
//! and none does:
//!
//! * **`TCR_EL1.TBI`.** Address tagging puts two virtual addresses that
//!   differ in their top byte on one page. The tag is stripped in exactly one
//!   place, `Exec::translate` (`mmu::untag`), so this core's TLB is keyed on
//!   the address the walk translates. The shadow is filled under the
//!   *tagged* address, because that is what compiled code looks it up by;
//!   the slot index is bits 19:12 in both tables, which a tag never reaches,
//!   so the two are still written at the same index in lockstep, and a
//!   shadow hit for a tagged address implies a hit for its untagged one in
//!   the table that owes the walk. A `TCR_EL1` write that moves `TBIn` bumps
//!   the generation both are stamped with.
//! * **The two `TTBR`s.** Which base a walk starts from is a pure function of
//!   the virtual address, so it cannot change under a cached entry the way an
//!   x86 segment base can. That is what makes AArch64 structurally closer to
//!   RISC-V here than to the core that cannot publish a plan at all.
//! * **Granule selection.** `TCR_EL1.TG0`/`TG1` could in principle name a
//!   16 KiB or 64 KiB page, which `jit::Tlb`'s fixed 4 KiB index would then
//!   sub-divide. This core implements only the 4 KiB granule and *faults* on a
//!   `TCR` naming another (`mmu`'s `regime`), so the two agree by
//!   construction — and if a larger granule ever lands, a finer shadow index
//!   is conservative rather than wrong.
//!
//! The **ASID** is the one that needed checking rather than dismissing, and it
//! turned out to be already solved: `jit::Tlb` stamps `Epoch::translation`
//! into its tag, and an AArch64 ASID lives in `TTBR0_EL1[63:48]`, so changing
//! it is a `TTBR0_EL1` write and a `TTBR0_EL1` write bumps
//! `SysRegs::translation_gen` — the same counter this core's own TLB is tagged
//! with. The two go stale together, which is exactly the lockstep `jit::fast`
//! asks for.
//!
//! What AArch64 does *not* need is the half that cost the RISC-V engine the
//! most care: a protection check the page tables know nothing about. There is
//! no PMP here, so a page the walk permits is a page the compiled path may
//! reach, and `refresh_shadow` has nothing to refuse a page over.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;

use rsemu_core::error::{BusError, Result};
use rsemu_core::exec::{Exit, ExitMask};
use rsemu_core::space::{AddressSpace, MemAttrs, MemResult, MonitorSlot};
use rsemu_core::value::Width;
use rsemu_ir::{InsnStart, IrHost, MemOp, RegSlot, Stretch, verify};
use rsemu_jit::{
    BlockCache, DirtyPages, Dispatcher, Entry, Epoch, FastMem, Frontend, MemPlan, PAGE_MASK, Stop,
    StoreLog, Translation,
};

use super::exec::{Exec, Position, State, Trap};
use super::isa::Nzcv;
use super::lift::{self, Mode, Origin, PC, SP, Shape, Smc, World};
use super::mmu::{Access, Tlb};
use super::sysreg::sctlr;
use super::{Config, Lines};

/// How much of a block the frontend is allowed to swallow.
///
/// [`Shape::Trace`] is the dispatcher's shape: direct branches are merged, so
/// a loop unrolls into one translation and a guest register stays in a
/// temporary across the whole of it.
const SHAPE: Shape = Shape::Trace;

/// What a store does to the block it is in.
///
/// [`Smc::HostGuard`], because this core can afford the better of the two
/// answers: [`Host::note_writes`] already sees the **guest-physical** page of
/// every store a block makes, compiled or interpreted, on its way into
/// [`DirtyPages`], and comparing it against [`Admitted::base`] is one
/// comparison against a field that is already in cache.
///
/// [`Smc::EndBlock`] is what this core shipped first, and what it cost is the
/// number `benches/a64_linux_boot.rs` was written to find: a block ended at
/// every store, so a real arm64 Linux boot ran **6.44 guest instructions per
/// block** against a frontend limit of 64, and 56% of the profile was per-block
/// cost divided by that number.
///
/// `cpu::x86::lift` reached the same question first and answered it in the IR,
/// with a guard that compares *linear* pages — and then had to refuse its own
/// answer under paging, because two linear pages may alias one physical page.
/// This is the same idea with the comparison moved to the one place that sees
/// physical addresses, which is why it holds under translation and x86's does
/// not. `cpu::arm::a64::lift`'s module docs have the argument in full.
const SMC: Smc = Smc::HostGuard;

/// How many blocks one [`advance`] may chain before it hands control back.
///
/// `ROADMAP.md` §9's second mechanism is a block cache *with block chaining*,
/// and [`Frontend::enter`] is what makes it reachable: a chained successor
/// still owes the entry translation every block owes, so without that hook a
/// dispatcher can only be driven one block at a time. What chaining buys is
/// not the hash lookup it skips — that was never the expensive part — it is
/// everything *around* a short block: an `Exec`, a `Host` and its register-file
/// copy in and out, a `Lifter`, a cache resynchronisation and a trip through
/// `Cpu::run_budget`.
///
/// **What it costs is the safe point, and the new bound is stated rather than
/// implied.** `Cpu::run_budget` tests `ROADMAP.md` §4.7's exit flag between
/// calls to [`advance`], so a raised flag used to be honoured within one
/// instruction and is now honoured within at most `CHAIN` blocks — 1 024 guest
/// instructions — and still within what is left of the quantum's tick budget,
/// because every block of the chain is admitted against that budget before it
/// runs.
///
/// Sixteen rather than sixty-four because the curve is flat past it: the
/// per-block cost being amortized is a fixed overhead, so the second block of
/// a chain removes half of it and the sixteenth removes a fifteenth, and a
/// safe point is worth more than the last percent.
const CHAIN: usize = 16;

/// How many blocks this core's cache holds before it evicts.
///
/// `jit::BlockCache`'s own default is 8 192, which a Linux guest thrashes: the
/// RISC-V engine measured 1 096 143 insertions against 1 079 470 evictions
/// over four minutes of guest time at that size, where every eviction is a
/// re-lift and, with a code generator attached, a re-compile. The number is a
/// bound rather than an allocation — a board whose guest has a small working
/// set never fills it.
const BLOCKS: usize = 65536;

/// How many `(pc, key) -> inside the subset` answers are remembered.
///
/// Direct-mapped and keyed by the guest PC, exactly as the block cache is, and
/// sized with it so a resident block usually has a resident answer. A miss
/// costs a dispatcher round trip, never a wrong result.
const SUBSET_SLOTS: usize = 65536;

/// How big a host code buffer this core asks for: 256 MiB.
///
/// The mapping is anonymous, so what is not written is not resident, and it is
/// only asked for at all by `engine = "jit-host"`. `jit::x86::buf` flips a
/// page-sized window rather than the whole mapping, so a bigger buffer costs
/// address space and nothing per compile — which is what lets the number stand
/// where the RISC-V engine measured a 32 MiB buffer resetting 111 times in
/// four minutes of guest time.
#[cfg(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
const CODE_BUFFER: u64 = 256 << 20;

// ---------------------------------------------------------------------------
// What a core keeps between blocks
// ---------------------------------------------------------------------------

/// This core's translation state: the dispatcher, and the costs beside it.
///
/// **Derived state in the strict sense** (`ROADMAP.md` §4.5): never
/// serialized, and thrown away by a reset and by a snapshot restore. That is
/// also what makes a snapshot interchangeable between any two engines — there
/// is nothing engine-specific in one to interchange.
#[derive(Debug)]
pub(super) struct Jit {
    disp: Dispatcher,
    subset: Subset,
    retired: u64,
    interpreted: u64,
    /// Translations an *interpreted* store invalidated.
    ///
    /// Counted here rather than read off `DispatchStats::smc`, which only
    /// sees what a **block** wrote: the dispatcher drains `StoreLog` itself
    /// and never learns about [`drain`], so a statistic that read only its
    /// counter would report zero however well the other half worked. A
    /// mutation pass is how that was found, by way of an assertion that could
    /// not hold.
    smc: u64,
}

/// What this core's translated engine has done.
///
/// A statistic and never a behaviour — the engines are indistinguishable to
/// the guest — but every "did the mechanism actually run" number here is
/// separate from every "did they agree" assertion, because a backend whose
/// coverage is unmeasured is a backend whose coverage rots. A mutation pass
/// over this file is the reason [`Stats::smc`] exists: switching off the
/// self-modifying-code drain left every test in the tree passing, since the
/// only guests that exercised it never executed the bytes they rewrote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Blocks executed.
    pub blocks: u64,
    /// Blocks executed as host code rather than interpreted IR.
    pub compiled: u64,
    /// Blocks reached by following a patched exit rather than a lookup.
    pub chained: u64,
    /// Distinct blocks lifted.
    pub translated: u64,
    /// Translations a store from a **block** invalidated, through
    /// [`StoreLog`].
    pub smc: u64,
    /// Translations a store from an **interpreted instruction** invalidated,
    /// through `drain`.
    ///
    /// Separate from [`Stats::smc`] because they are separate mechanisms on
    /// separate paths, and a single total lets either of them stop working
    /// while the other keeps the number above zero — which a mutation pass
    /// demonstrated by switching one off and watching the assertion hold.
    pub smc_interpreted: u64,
    /// Guest instructions that retired **inside** a block.
    pub retired: u64,
    /// Guest instructions the interpreter executed, one per call.
    pub interpreted: u64,
    /// Compiled loads served from an **inlined** software-TLB probe, with no
    /// call back into this core's memory path.
    pub fast_loads: u64,
    /// Compiled stores served the same way.
    pub fast_stores: u64,
}

impl Jit {
    /// A fresh engine.
    ///
    /// `host_code` asks for the host code generator; a build or a host without
    /// one gets the portable backend instead, which is not a failure and not a
    /// different guest (`ROADMAP.md` §9, "Backends").
    pub(super) fn new(host_code: bool) -> Jit {
        let disp = Dispatcher::with_cache(BlockCache::with_capacity(BLOCKS));
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        let disp = match host_code
            .then(|| rsemu_jit::host::Engine::with_capacity(CODE_BUFFER))
            .flatten()
        {
            Some(engine) => disp.with_backend(engine),
            None => disp,
        };
        let _ = host_code;
        Jit {
            disp,
            subset: Subset::new(),
            retired: 0,
            interpreted: 0,
            smc: 0,
        }
    }

    /// Throw every translation away.
    pub(super) fn flush(&mut self) {
        self.disp.cache_mut().flush();
        self.subset.clear();
    }

    /// What this engine has done.
    pub(super) fn stats(&self) -> Stats {
        let s = self.disp.stats();
        Stats {
            blocks: s.blocks,
            compiled: s.compiled,
            chained: s.chained,
            translated: s.translated,
            smc: s.smc,
            smc_interpreted: self.smc,
            retired: self.retired,
            interpreted: self.interpreted,
            fast_loads: self.fast().0,
            fast_stores: self.fast().1,
        }
    }

    /// What the host code generator's inlined probes served, if there is one.
    fn fast(&self) -> (u64, u64) {
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        {
            self.disp
                .backend()
                .map(rsemu_jit::host::Engine::stats)
                .map_or((0, 0), |s| (s.fast_loads, s.fast_stores))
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
            (0, 0)
        }
    }

    /// Whether this engine can use an `mmu::Tlb` shadow.
    ///
    /// Only the host code generator inlines an access ([`FastMem`]); the
    /// portable backend calls [`IrHost::load`] for every one, so a shadow
    /// attached for it would be filled and never read. The shadow is not free
    /// — a fill probes the address space's flat view — so it is asked for by
    /// the one engine that reads it, and a `jit-host` that fell back to the
    /// portable backend — no `jit::host` backend for this target — does not
    /// ask.
    pub(super) fn wants_shadow(&self) -> bool {
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        {
            self.disp.backend().is_some()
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

    /// Hand the pages an *interpreted* instruction wrote to the block cache.
    ///
    /// The other half of the self-modifying-code contract: a block's own
    /// stores go through [`StoreLog`] and the dispatcher drains those itself,
    /// and this is for every instruction outside the lifted subset — an
    /// exclusive, an atomic, a byte written by a trap handler.
    pub(super) fn note_writes(&mut self, exec: &mut Exec<'_>) {
        let mut hit = 0usize;
        for &addr in &exec.wrote[..exec.wrote_n as usize] {
            hit += self.disp.cache_mut().note_write(addr, 1);
        }
        exec.wrote_n = 0;
        self.smc = self.smc.wrapping_add(hit as u64);
        if hit > 0 {
            // A page a translation came from has changed, so every *negative*
            // answer in the table may have changed with it: an instruction
            // that was outside the subset can have been overwritten by one
            // that is not.
            self.subset.clear();
        }
    }
}

/// A direct-mapped table of `(pc, key) -> is there a block here`.
///
/// One job, and it is not the budget: reaching the interpreter for an
/// instruction outside the lifted subset without paying a dispatcher round
/// trip and a [`lift::lift`] that fails at its first instruction. Without it
/// every `MSR`, every `SVC` and every floating-point instruction costs both,
/// and an AArch64 kernel is full of all three.
///
/// **It used to hold a worst-case tick bound too, and that is gone.** The
/// bound existed for a guard that refused any block whose worst case did not
/// fit what was left of the quantum, because a block that overran would stop
/// the guest somewhere an interpreted core would not. [`IrHost::spent`] makes
/// that guard unnecessary: a block now *leaves* at the instruction boundary
/// where the allowance runs out, which is the same instruction the interpreter
/// stops on, so there is nothing left to price. A collision here loses an
/// answer and costs one dispatcher round trip.
#[derive(Debug)]
struct Subset {
    slots: Box<[Slot]>,
    /// Which era of the table an entry has to carry to be believed.
    ///
    /// **Bumped rather than swept**, because a sweep is not free at this size
    /// and it happens on every self-modifying-code hit: a guest store into a
    /// page a translation came from clears the whole table, and a Linux boot
    /// does that thousands of times. Sixty-five thousand slots of thirty-two
    /// bytes is two megabytes of `memset` per clear, on the emulation thread,
    /// for a table that is a pure cache — so the invalidation is a counter and
    /// a stale slot is simply never believed again.
    era: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    pc: u64,
    key: u64,
    /// Whether the instruction at that PC is inside the lifted subset.
    inside: bool,
    /// The [`Subset::era`] this answer was recorded under; zero is *never*,
    /// which is what makes a freshly allocated table empty.
    era: u64,
}

impl Subset {
    fn new() -> Subset {
        Subset {
            slots: vec![Slot::default(); SUBSET_SLOTS].into_boxed_slice(),
            era: 1,
        }
    }

    /// Every A64 instruction is four bytes, so the low two bits of a guest PC
    /// carry nothing.
    #[inline]
    fn index(pc: u64) -> usize {
        ((pc >> 2) as usize) & (SUBSET_SLOTS - 1)
    }

    #[inline]
    fn get(&self, pc: u64, key: u64) -> Option<bool> {
        let slot = &self.slots[Subset::index(pc)];
        (slot.era == self.era && slot.pc == pc && slot.key == key).then_some(slot.inside)
    }

    #[inline]
    fn put(&mut self, pc: u64, key: u64, inside: bool) {
        let era = self.era;
        self.slots[Subset::index(pc)] = Slot {
            pc,
            key,
            inside,
            era,
        };
    }

    fn clear(&mut self) {
        self.era += 1;
    }
}

/// What names a block besides its guest PC: the world it was lifted in.
///
/// The **physical page the entry fetch resolved to**, never
/// `SysRegs::translation_gen`. The generation is bumped by every `TLBI` and by
/// every write to `TTBR0_EL1`, `TTBR1_EL1`, `TCR_EL1` and `SCTLR_EL1`, so a
/// Linux guest bumps it on every `switch_mm` and every unmap; a cache keyed on
/// it would miss every time and be slower than the interpreter it replaced,
/// which is exactly what the RISC-V engine measured before it was keyed
/// differently. The physical page is strictly *more* precise rather than less:
/// it distinguishes exactly what decides the block's meaning and nothing else.
const fn key_origin(translating: bool, phys: u64) -> Origin {
    if translating {
        Origin::Paged {
            generation: phys >> 12,
        }
    } else {
        // Bare: the guest PC *is* the physical address, so the PC half of the
        // cache key already carries everything the page would.
        Origin::Bare
    }
}

// ---------------------------------------------------------------------------
// Admitting a block
// ---------------------------------------------------------------------------

/// What entering a block resolved to, once it is going to run.
#[derive(Debug, Clone, Copy)]
struct Admitted {
    world: World,
    key: u64,
    /// The virtual page the entry PC is on, and the physical page it resolved
    /// to. A block never leaves that page, so one translation covers every
    /// byte the lifter may read.
    page: u64,
    base: u64,
    /// Whether the **entry translation itself** raised an interrupt, so this
    /// block must leave at its first guest instruction boundary.
    ///
    /// [`admit`]'s two halves are asked in this order and cannot be swapped:
    /// the interrupt question decides whether a block runs at all, and the
    /// translation is what names it. So there is a window between them, and a
    /// translation-table walk lives in it — see [`admit`]'s own docs.
    leave: bool,
    /// The `SysRegs::translation_gen` the entry translation was made under:
    /// with [`Admitted::page`] and the exception level — which
    /// [`World::mode`] carries — everything that tags the fetch entry it hit
    /// or filled. What [`again`] compares.
    generation: u64,
}

/// Whether a block may run at `pc`, and what it costs to find out.
#[derive(Debug)]
enum Admit {
    /// It may.
    Ready(Admitted),
    /// It may not, and the reason is one the interpreter answers: a pending
    /// interrupt, a stalled `WFI`, a misaligned PC, or an instruction outside
    /// the lifted subset.
    Interpret,
    /// The entry fetch itself faulted.
    Trap(Trap),
}

/// Everything a block owes before it runs — for the first block of a run and
/// for every chained successor alike, which is the whole point of it being one
/// function.
///
/// Two things happen here and the order is load-bearing.
///
/// **The interrupt check first.** A pending interrupt and a stalled `WFI` are
/// both the interpreter's, and `Exec::step` is how each is taken. Asking first
/// is not an optimization: `step` takes the trap, and a block run instead
/// would take it up to sixty-four instructions late. Asking it *per block*
/// rather than per run is what keeps a chained run indistinguishable from a
/// sequence of one-block ones.
///
/// **Then the entry fetch translation**, charged exactly as the interpreter's
/// own fetch charges it, and performed on every execution rather than at lift
/// time, because a cached block must cost what an uncached one cost. It is
/// also what *names* the block, which is why the subset lookup is after it.
///
/// # There is no budget guard here any more
///
/// There used to be a third thing: a block was refused unless its worst case
/// fitted what was left of the quantum, because a block that overran would
/// stop the guest on a different instruction from the one an interpreted core
/// stops on — and `State::debt`, the carried overrun, is in the snapshot a
/// machine's state hash is taken over. Everything that computed that worst
/// case is gone with it: `WALK_ACCESSES`, `per_access`, `worst_bound`,
/// `block_bound`, the tick column of [`Subset`], and `Probe` — the guard's own
/// lifter, which existed only because a guard that *guesses* a cold PC's worst
/// case declines the whole tail of every quantum and never learns better.
///
/// [`IrHost::spent`] replaced all of it with a comparison of two fields.
/// [`Host::allowance`] is what [`advance`] was given and `Exec::used` is what
/// this call has charged, so a block leaves at the first instruction boundary
/// where the second reaches the first — which is the boundary the interpreter
/// would have stopped on, because `Cpu::run_budget` runs an instruction
/// exactly while `used < allowance`. The stopping point is now equal by
/// construction rather than by a bound being conservative enough.
///
/// # The window between the two, and [`Admitted::leave`]
///
/// The order above means the interrupt inputs are looked at and *then* the
/// entry translation runs, so anything the translation does to those inputs
/// happens after the last look. A translation that hits the TLB does nothing
/// at all — but a **miss walks the translation tables**, and that walk can
/// move the answer in two separate ways.
///
/// * **Its ticks.** They are charged to this core's own cycle counter, which
///   is what the generic timer is counted off, so three or four of them can
///   cross a comparator the check a moment earlier found un-crossed. That is
///   the defect this file found first, and
///   `the_generic_timer_is_taken_at_the_same_instruction_across_a_tlbi` is it:
///   only a cold *instruction-fetch* translation charges them, and `mmu::Tlb`
///   keeps fetch, load and store entries in three separate sets, so a `TLBI`
///   or a guest executing from more pages than the fetch set holds are the
///   only ways in (`docs/testing/long-run.md`).
/// * **Its reads.** A descriptor read is an ordinary physical access that the
///   address space answers however the board decided, so a translation table
///   over a lazily-advanced device is a device read — the same thing
///   `cpu::riscv::engine`'s and `cpu::x86::engine`'s `IrHost::load` had to
///   start asking about. Neither `arm.gic` nor anything else on `arm64-virt`
///   accepts the `Width::U64` a descriptor read carries, so this half is
///   unreachable *on those boards*; nothing about the core or the address
///   space enforces it, `TTBR0_EL1` is a guest-written register with no range
///   check, and the other two cores' boards are not so lucky.
///
/// Both are one question — *"is an interrupt pending that was not pending a
/// moment ago"* — and the cost of asking it is one comparison of `Exec::used`
/// against itself, because **only a walk charges**: on a hit, with the MMU
/// off, and on every warm block the count is unchanged and
/// `Exec::pending_interrupt` is never asked a second time. That gate is also
/// what keeps a `true` answer from being a throughput cliff, and it is
/// stricter than the one `leave_at` used: a comparator stays crossed until the
/// guest re-arms it, so *"an interrupt is pending"* on its own describes long
/// stretches of ordinary code, while *"a walk just happened and now one is"*
/// describes the boundary the interpreter would have stopped at.
///
/// [`Host::hand_back`] is what a `true` answer does, and it leaves the run at
/// the boundary **after one retired instruction** — because `ir::Interp` never
/// asks [`IrHost::spent`] at a block's first boundary and `jit::dispatch` never
/// asks at a run's first block. That is exactly `Exec::step_once`: charge the
/// fetch, run the instruction, take the interrupt on the next call.
///
/// # The one exit that is still not covered
///
/// [`Admitted::leave`] answers for a block that runs. It cannot answer for the
/// third way out of this function: a **known-unliftable PC on a cold page**,
/// where the walk happens, raises, and then `subset.get` sends the instruction
/// to `Exec::step_once` — whose own first act is to take the pending
/// interrupt, so the instruction never runs and `ELR_EL1` names it rather than
/// its successor. An interpreted core would have run it: its step looked at
/// the wire *before* its fetch charged the walk. Reachable by the timer here,
/// not only by a device.
///
/// It is the same window, and closing it needs something this file does not
/// have: a way to ask `Exec` for one step with the interrupt check already
/// discharged.
fn admit(cfg: &Config, subset: &mut Subset, exec: &mut Exec<'_>, pc: u64) -> Admit {
    if exec.pending_interrupt().is_some() || exec.st.wfi {
        return Admit::Interpret;
    }
    let translating = exec.st.sys.mmu_enabled();
    let strict_align = exec.st.sys.sctlr & sctlr::A != 0;
    let generation = exec.st.sys.translation_gen;
    let mode = Mode::of(&exec.st.sys);
    let charged = exec.used;
    let phys = match exec.translate_fetch(pc) {
        Ok(phys) => phys,
        Err(trap) => return Admit::Trap(trap),
    };
    // A walk, and only a walk, can have moved the answer above.
    let leave = exec.used != charged && exec.pending_interrupt().is_some();
    let world = World {
        features: cfg.features,
        origin: key_origin(translating, phys),
        strict_align,
        mode,
        sp_align: lift::sp_align(&exec.st.sys),
    };
    let key = lift::key(&world, SHAPE, SMC);

    // Known unliftable: the interpreter takes this instruction, and reaching
    // it without a dispatcher round trip and a lift that fails at its first
    // instruction is the whole point of remembering.
    if subset.get(pc, key) == Some(false) {
        return Admit::Interpret;
    }

    Admit::Ready(Admitted {
        world,
        key,
        page: pc & !PAGE_MASK,
        base: phys & !PAGE_MASK,
        leave,
        generation,
    })
}

/// What [`again`] says about a chained boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Again {
    /// [`admit`] would answer [`Admit::Ready`] with the [`Admitted`] this
    /// run already holds, and would charge nothing to say so.
    Same,
    /// [`admit`] would answer [`Admit::Interpret`], and would charge nothing
    /// to say so.
    Interpret,
    /// Not decided here: ask [`admit`].
    Ask,
}

/// [`admit`], for a boundary that changed nothing it reads — answered without
/// the translation, the key and the record.
///
/// The successor of a direct branch is usually on the page its predecessor was
/// fetched from, and then everything [`admit`] computes is what it computed
/// one block ago. This is that observation with every input it depends on
/// compared rather than assumed, so that it is an **equality with [`admit`]**
/// and not an approximation of it — a test below holds the two against each
/// other, and one more per condition shows that condition alone defeats it.
///
/// `at` must be what [`admit`] answered **earlier in this same run**, with
/// nothing but blocks executed since. What each comparison is for:
///
/// * **The page, and the PC's low two bits.** `pc & !0xffc == at.page` is
///   both at once. A different page is a different translation; a misaligned
///   PC is a trap `Exec::translate_fetch` raises before it translates.
/// * **The mode and the translation generation.** [`World::mode`] is the
///   exception level and `PSTATE.SP`. With the page, the level and the
///   generation are the whole tag of the fetch entry `at`'s translation hit
///   or filled — `mmu::Tlb::lookup` compares the page, the level, the
///   generation and the ASID, and the ASID is a field of
///   `TTBR0_EL1`/`TTBR1_EL1` selected by `TCR_EL1`, a write to any of which
///   moves the generation. The same counter covers `SCTLR_EL1`, so
///   `World::strict_align` and whether the MMU is on at all are unchanged
///   too. `PSTATE.SP` tags no translation, but it is in the block key: it
///   decides what a lifted `MRS SP_EL0` reads. Nothing a block does moves
///   any of them — every `MSR`, `ERET`, `SVC` and `TLBI` is outside the
///   lifted subset — so on today's frontend these compares always pass; they
///   are here so that the shortcut's correctness does not rest on that list
///   staying as it is.
/// * **A pending interrupt and a stalled `WFI`**, asked exactly as [`admit`]
///   asks them and before anything else it would do.
/// * **The subset table**, under the key `at` carries, because the PC is new
///   even though the page is not.
///
/// # Why the translation it skips would have hit
///
/// A hit charges nothing and changes nothing but `mmu::Tlb`'s hit counter,
/// which is a statistic; so skipping one is unobservable, and skipping a
/// *miss* would not be — the walk is ticks. The entry is there because
/// `at`'s translation put it there or found it there, and between that
/// moment and this one **no other fetch translation has run**: within a run
/// the only caller of `Exec::translate_fetch` is [`admit`], every `admit` that
/// answers [`Admit::Ready`] replaces `at`, and one that answers anything else
/// ends the run. A block's own accesses are loads and stores, which
/// `mmu::Tlb` keeps in two other sets, and nothing flushes a TLB from inside
/// a run. With the MMU off there is no entry and no walk either: the fetch
/// translation is the identity.
///
/// So [`Admitted::leave`] is `false` for this boundary whatever it was for
/// the last one — only a walk can set it — and the caller has nothing to
/// hand back.
///
/// # What it is worth
///
/// Measured over the first 200 ms of an arm64 Linux boot, where `admit` is
/// about 190 host instructions a call with a walk's share included: this
/// answers 8 163 865 of 13 743 018 chained boundaries — the ones that stay on
/// their page — for the interrupt question and four compares each, and the
/// run is 3.3% shorter in host instructions for it.
#[inline]
fn again(at: &Admitted, subset: &Subset, exec: &Exec<'_>, pc: u64) -> Again {
    if pc & !(PAGE_MASK & !3) != at.page
        || Mode::of(&exec.st.sys) != at.world.mode
        || exec.st.sys.translation_gen != at.generation
    {
        return Again::Ask;
    }
    if exec.pending_interrupt().is_some() || exec.st.wfi {
        return Again::Interpret;
    }
    if subset.get(pc, at.key) == Some(false) {
        return Again::Interpret;
    }
    Again::Same
}

// ---------------------------------------------------------------------------
// One step of the run loop
// ---------------------------------------------------------------------------

/// Execute a chain of blocks, or — where a block would be wrong — nothing, and
/// leave the instruction to the interpreter.
///
/// Reports the bus accesses charged and the [`Exit`] the step produced, in the
/// same currency and with the same meaning as `Cpu::step_to_exit`, so a run
/// loop cannot tell which engine it is driving.
///
/// `remaining` is what is left of the caller's budget, and it becomes
/// [`Host::allowance`]: a block runs until an instruction boundary at which
/// this call has charged that many ticks and then **leaves**, through
/// [`IrHost::spent`], with the guest standing on the instruction an
/// interpreted core would have stopped on. That holds for every block of a
/// chain rather than only the first — `jit::dispatch` asks at each block
/// boundary too.
///
/// `pos` is the scheduled budget's wiring (`Exec::with_position`), and the
/// third number returned is the allowance as this call left it: `remaining`
/// unless an access reached a lazily-advanced device that now has an event
/// inside the budget. The interpreter asks after the same accesses and lowers
/// the same allowance, and [`IrHost::spent`] reads the lowered one
/// ([`Host::settled`]), so a block leaves at the boundary an interpreted core
/// would have stopped at.
///
/// # Panics
///
/// If a lifted block reaches an op the IR backend does not implement. That is
/// not a guest condition and not a host condition — it is this crate's own
/// frontend emitting something its own backend cannot execute — and the
/// architectural state at that point is not reconstructible, so it is reported
/// loudly rather than papered over.
#[allow(clippy::too_many_arguments)]
pub(super) fn advance(
    jit: &mut Jit,
    state: &mut State,
    tlb: &mut Tlb,
    space: &Arc<AddressSpace>,
    cfg: &Config,
    lines: &Lines,
    exits: ExitMask,
    monitor: Option<&MonitorSlot>,
    pos: Option<Position<'_>>,
    remaining: u64,
) -> (u64, Option<Exit>, u64) {
    let Jit {
        disp,
        subset,
        retired,
        interpreted,
        smc,
    } = jit;
    let mut exec =
        Exec::new(state, tlb, space, cfg, lines, exits, monitor).with_position(pos, remaining);
    let pc = exec.st.pc;

    // The entry work for the *first* block, done here rather than through
    // `Frontend::enter`, because the overwhelmingly common answer on a real
    // guest is "not a block at all" — an `MSR`, an `SVC`, a floating-point
    // instruction — and reaching the interpreter for one should not cost a
    // frontend, a host and a dispatcher round trip.
    let at = match admit(cfg, subset, &mut exec, pc) {
        Admit::Ready(at) => at,
        Admit::Interpret => return interpret(interpreted, smc, disp, subset, exec),
        // The instruction at `pc` has not started, so its own PC is both where
        // the trap is taken and where it resumes — the same pair
        // `Exec::step_once` would produce for a fetch abort. The walk this
        // translation just charged is *not* re-charged: the interpreter is not
        // asked to fetch again, because it would walk again.
        Admit::Trap(trap) => return deliver(smc, disp, subset, exec, trap, pc, pc, 0),
    };

    let mut front = Lifter {
        cfg,
        at,
        space,
        attrs: MemAttrs::DEBUG.with_requester(cfg.requester),
        subset,
        admitted: true,
        entry_trap: None,
        refused: false,
        rejected: None,
    };

    let mut host = Host::new(&mut exec, pc, remaining, front.at.base);
    if front.at.leave {
        // The entry translation walked, and the walk raised the interrupt.
        // One instruction retires and the run hands the boundary back, which
        // is what `Exec::step_once` does: it charges the fetch, runs the
        // instruction, and takes the interrupt on its next call.
        host.hand_back();
    }
    let run = match disp.run(&mut front, &mut host, pc, CHAIN) {
        Ok(run) => run,
        // This frontend refuses no world, so this is unreachable; degrade
        // rather than fail the machine if it ever is not (`ROADMAP.md` §9).
        Err(_) => {
            drop(host);
            let Lifter { subset, .. } = front;
            return interpret(interpreted, smc, disp, subset, exec);
        }
    };
    let Host {
        slots, trap, mark, ..
    } = host;
    let Lifter {
        subset,
        entry_trap,
        rejected,
        ..
    } = front;
    debug_assert!(
        rejected.is_none(),
        "the AArch64 frontend emitted a block the verifier rejects: {rejected:?}"
    );

    if run.blocks == 0 {
        // Nothing executed: the instruction at `pc` is outside the lifted
        // subset, and `Frontend::translate` has just recorded that so the next
        // pass skips straight to here. The interpreter takes it, and its own
        // fetch translation now hits the TLB the translation above filled — so
        // what it charges is what a purely interpreted core would.
        return interpret(interpreted, smc, disp, subset, exec);
    }

    *retired = retired.wrapping_add(run.insns as u64);

    // Every retired instruction, back into the architectural state.
    exec.st.x.copy_from_slice(&slots[..31]);
    exec.st.sys.set_sp(slots[SP.0 as usize]);
    exec.st.sys.nzcv = Nzcv::new(
        slots[lift::N.0 as usize] & 1 != 0,
        slots[lift::Z.0 as usize] & 1 != 0,
        slots[lift::C.0 as usize] & 1 != 0,
        slots[lift::V.0 as usize] & 1 != 0,
    );

    match run.stop {
        Stop::Fault(fault) => {
            // The block stopped *at* the faulting instruction with the
            // architectural state that instruction should see, which is what
            // `differential`'s fault path asserts and why nothing is
            // reconstructed here. The trap is the one the memory path raised,
            // carrying the syndrome and the faulting address the interpreter
            // would carry.
            let trap = trap.unwrap_or_else(|| Trap::data_abort_at(fault.pc));
            let next = mark.map_or(fault.pc, |m| m.1);
            deliver(smc, disp, subset, exec, trap, fault.pc, next, 0)
        }
        Stop::Unsupported { op, at } => panic!(
            "the AArch64 frontend emitted {op} at index {at}, which the IR backend cannot execute"
        ),
        // A chained boundary whose entry fetch faulted. The instruction at
        // `run.pc` has not started, so its own PC is both where the trap is
        // taken and where it resumes.
        Stop::Declined if entry_trap.is_some() => {
            let (trap, before) = entry_trap.expect("just tested");
            deliver(smc, disp, subset, exec, trap, run.pc, run.pc, before)
        }
        // A chained boundary the frontend declined, and a block whose lift
        // produced nothing: both mean the instruction at `run.pc` is one the
        // **interpreter** has to take, and it is taken here rather than after
        // a return to the run loop.
        //
        // # Why it cannot wait for the next call
        //
        // `Frontend::enter` has already charged that instruction's entry
        // translation — the walk, on a TLB miss, which is three or four
        // accesses on a real guest — through [`admit`]. Returning here leaves
        // those ticks charged with *nothing of that instruction executed*, and
        // `Cpu::run_budget` then tests `used < allowance` in exactly that
        // window. The interpreter has no such window: it charges the walk and
        // the fetch inside one `Exec::step`, so its budget test stands in
        // front of both. A quantum whose last few ticks land there therefore
        // stops the two engines on **different instructions** — the
        // interpreter runs the instruction, the translated core stops in front
        // of it — and `State::debt`, which the machine's state hash covers,
        // parts with them. It self-corrects at the next quantum, so a small
        // run never sees it; over an arm64 Linux boot it is the whole
        // divergence, because the quantum this lands on eventually is one that
        // ends with an interrupt pending and the two cores take it at
        // different PCs.
        //
        // Interpreting here puts the walk and the instruction it was for on
        // the same side of that test, which is where the interpreter has them.
        // It costs nothing else: this is the same `interpret` the prologue
        // reaches for an entry PC outside the subset, one dispatcher round
        // trip earlier than before.
        Stop::Declined | Stop::Untranslatable { .. } => {
            exec.st.pc = run.pc;
            interpret(interpreted, smc, disp, subset, exec)
        }
        // A chain that retired nothing and is still where it started: the
        // block's first instruction left through a side exit *to itself*,
        // which is how a lifted access tells the interpreter it owes a fault
        // the block cannot raise (`lift`'s `CheckSPAlignment()` test). The
        // side exit charges nothing, so re-entering the block would spin
        // until the chain ran out and then do it again; the interpreter takes
        // the instruction instead, for the reason the arm above gives.
        Stop::Budget if run.insns == 0 && run.pc == pc => {
            exec.st.pc = run.pc;
            interpret(interpreted, smc, disp, subset, exec)
        }
        // `Budget` ends a full chain and `Spent` one that left part-way
        // through a block because the caller's tick allowance ran out — both
        // leave the guest at `run.pc` for the run loop to pick up. **`Spent`
        // needs no arm of its own, and that is the point**: a block that
        // leaves at a boundary has published the architectural state of that
        // boundary through its live mapping, so there is nothing to
        // reconstruct. `Exit` cannot happen: no safe-point flag is given to
        // the dispatcher, because the run loop above checks it between calls.
        _ => {
            exec.st.pc = run.pc;
            // Once per call, whatever the call did — the same rule
            // `Exec::step` follows. A chain that ran only blocks charges the
            // ticks the generic timer's comparator is reached by, and the wire
            // out has to follow within the same call or an idle kernel waits
            // for an interrupt its own timer already raised.
            //
            // **This line used to be untested and is not any more**, and
            // the reason is the seam. A mutation pass removed it and
            // everything still passed, because every quantum's tail was
            // interpreted — the old guard declined once the remaining budget
            // fell below a block's bound — and `Exec::step` published on the
            // way past. With the guard gone a quantum can end *inside* a
            // block, so a run whose whole quantum is blocks reaches this line
            // or reaches nothing;
            // `the_timer_levels_are_published_when_a_quantum_ends_in_a_block`
            // is the assertion.
            exec.publish_timer_levels();
            let used = exec.used;
            drain(smc, disp, subset, &mut exec);
            (used.max(1), None, exec.room())
        }
    }
}

/// Interpret one instruction, and tell the block cache what it wrote.
fn interpret(
    interpreted: &mut u64,
    smc: &mut u64,
    disp: &mut Dispatcher,
    subset: &mut Subset,
    mut exec: Exec<'_>,
) -> (u64, Option<Exit>, u64) {
    *interpreted = interpreted.wrapping_add(1);
    let used = exec.step();
    let exit = exec.take_exit();
    drain(smc, disp, subset, &mut exec);
    (used, exit, exec.room())
}

/// Take a trap the block or an entry fetch raised, exactly as `Exec::step`
/// takes one: out of the core when the mask says so, into the guest's vector
/// table otherwise.
///
/// # `before`, and the tick a trap that charged nothing still costs
///
/// `Exec::step` never reports zero: a step that charged no access — and a
/// fetch that faults on a misaligned PC, or on an address in neither half of
/// the address space, charges none — is still reported to the run loop as
/// one tick of budget. On an interpreted core that fetch is a step of its
/// own, so the run loop counts it.
///
/// `before` is what this call had charged when the instruction that trapped
/// began, so that the same holds here: the trap is reported as at least one
/// tick **beyond** that. For the first instruction of a call it is zero and
/// this is `used.max(1)`. For an entry fetch at a *chained* boundary it is
/// everything the blocks before it charged — and without it those ticks hid
/// the trap's own, the call reported one tick fewer than an interpreted core
/// consumed, and the two engines stood one access apart for the rest of the
/// run. A fault inside a block passes zero: its instruction has charged its
/// own fetch.
#[allow(clippy::too_many_arguments)]
fn deliver(
    smc: &mut u64,
    disp: &mut Dispatcher,
    subset: &mut Subset,
    mut exec: Exec<'_>,
    trap: Trap,
    at: u64,
    next: u64,
    before: u64,
) -> (u64, Option<Exit>, u64) {
    let out = exec.take_trap(trap, at, next);
    // The generic timer's comparator can be reached by the accesses the block
    // charged, and the wire out has to follow within the same call or an idle
    // kernel waits for an interrupt its own timer already raised.
    exec.publish_timer_levels();
    let used = exec.used;
    drain(smc, disp, subset, &mut exec);
    (used.max(before + 1), out, exec.room())
}

/// Hand what an interpreted instruction wrote to the block cache.
fn drain(smc: &mut u64, disp: &mut Dispatcher, subset: &mut Subset, exec: &mut Exec<'_>) {
    let mut hit = 0usize;
    for &addr in &exec.wrote[..exec.wrote_n as usize] {
        hit += disp.cache_mut().note_write(addr, 1);
    }
    exec.wrote_n = 0;
    *smc = smc.wrapping_add(hit as u64);
    if hit > 0 {
        subset.clear();
    }
}

// ---------------------------------------------------------------------------
// The frontend
// ---------------------------------------------------------------------------

/// The AArch64 half of the dispatcher's contract, over a real core.
struct Lifter<'a> {
    cfg: &'a Config,
    /// What the current block's entry resolved to — replaced at every boundary
    /// by [`Lifter::enter`], because a chained successor is on its own page,
    /// under its own key.
    at: Admitted,
    space: &'a AddressSpace,
    /// Lifting reads *ahead* of the guest: up to sixty-four instructions it
    /// has not asked for. A fetch is an ordinary access and a read-ahead is
    /// not, so this is the one place in the core that reads guest memory the
    /// way a debugger does — CLAUDE.md's "a debugger read must not pop a FIFO"
    /// is exactly the hazard. Nothing about the *translation* is relaxed: that
    /// happens in [`admit`], through the fetch path, with its walk and its
    /// permission check.
    ///
    /// What a debug read does relax is the **mapping's** `Perms::EXEC`, and
    /// deliberately — `MemAttrs::read_perm` will not ask for it when
    /// `MemAttrs::debug` is set, because a monitor disassembling a page is a
    /// debugger doing its job. So [`Lifter::lift`] asks for it separately
    /// rather than through these attributes.
    attrs: MemAttrs,
    subset: &'a mut Subset,
    /// Whether [`advance`]'s prologue has already admitted the entry PC, so
    /// the dispatcher's first `enter` neither translates nor charges twice.
    admitted: bool,
    /// A trap raised by a *chained* boundary's entry fetch, and what the run
    /// had charged when that fetch began. The prologue's own trap never lands
    /// here — it is delivered before a dispatcher exists.
    ///
    /// The count is what lets [`deliver`] report the trap as the step of its
    /// own that it is on an interpreted core — see there.
    entry_trap: Option<(Trap, u64)>,
    /// Whether the last lift stopped because the **bus** refused a fetch of
    /// those bytes rather than because the instruction is outside the subset.
    ///
    /// The two are the same outcome — the interpreter takes it — and a
    /// different fact, which is why [`Subset`] is not told about this one.
    /// That table's only cleaner is a store into a lifted page, so an entry
    /// written here would outlive the retopology that granted `Perms::EXEC`
    /// and pin the PC to the interpreter for the rest of the run. Never a
    /// wrong answer, since the interpreter is the oracle; just a permanent one.
    refused: bool,
    /// The first block the verifier rejected, if any. A frontend bug rather
    /// than a guest one, so it is asserted on in a debug build and ignored in
    /// a release one — the block still runs, and the differential harness is
    /// where a malformed block is supposed to be caught.
    rejected: Option<String>,
}

impl<'h, 'e> Frontend<Host<'h, 'e>> for Lifter<'_> {
    fn epoch(&mut self) -> Epoch {
        Epoch {
            // Read live, at every boundary: a chained successor must not be
            // served out of a cache lifted through a topology a store in the
            // block before it replaced. One relaxed atomic load.
            topology: self.space.generation(),
            // Zero, and deliberately: `Epoch::translation` is what a cache
            // keyed on the guest MMU's generation is stale against, and these
            // blocks are not keyed on it — `key_origin` puts the physical page
            // in the key instead, which is both narrower and exact. A
            // generation here would ask for a full flush on every `TLBI`.
            translation: 0,
        }
    }

    // Inlined into the dispatcher's boundary, where the shortcut below is
    // a handful of compares beside the ones already there; [`admit`] is the
    // part that stays a call.
    #[inline]
    fn enter(&mut self, pc: u64, host: &mut Host<'h, 'e>) -> Result<Entry> {
        // The first block of a run was admitted by `advance` before this
        // frontend existed, and admitting it twice would translate twice and
        // charge the walk twice.
        if ::core::mem::take(&mut self.admitted) {
            return Ok(Entry::Ready);
        }
        host.topology = host.exec.topology();
        // The boundary that changed nothing, which is most of them: the same
        // page under the same translation, so the same block key, the same
        // code page for the store guard, and no walk to have raised anything.
        match again(&self.at, self.subset, host.exec, pc) {
            Again::Same => return Ok(Entry::Ready),
            // The run ends here, so the code page the store guard compares
            // against is not read again and is left as it stands.
            Again::Interpret => return Ok(Entry::Leave),
            Again::Ask => {}
        }
        // Whatever this boundary resolves to, the block that runs after it is
        // a different block on a different page, so the code page the store
        // guard compares against is replaced rather than kept. Set before
        // `admit` can decline, because a declined boundary interprets and an
        // interpreted store is drained by `drain` rather than by this host.
        host.code_page = u64::MAX;
        // Registers live in the host's slots between the blocks of a chain and
        // are written back only when the run ends. Nothing `admit` reads is one
        // of them — it reads the system registers, the core's TLB and the tick
        // counter — so a chained boundary sees the same world a fresh
        // `advance` would have seen.
        let charged = host.exec.used;
        let entry = match admit(self.cfg, self.subset, host.exec, pc) {
            Admit::Ready(at) => {
                host.code_page = at.base;
                if at.leave {
                    // The same window as the prologue's, at a chained
                    // boundary: `Dispatcher::run` asked [`IrHost::spent`]
                    // before this call and the walk below it raised the
                    // interrupt, so the answer has changed since. `timer_edge`
                    // does not need the same treatment — it is an absolute
                    // cycle count, so a walk that pushes the counter past it
                    // is caught by the very next boundary's comparison.
                    host.hand_back();
                }
                self.at = at;
                Entry::Ready
            }
            Admit::Interpret => Entry::Leave,
            Admit::Trap(trap) => {
                self.entry_trap = Some((trap, charged));
                Entry::Leave
            }
        };
        Ok(entry)
    }

    fn key(&mut self) -> u64 {
        self.at.key
    }

    fn pc_slot(&self) -> RegSlot {
        PC
    }

    fn translate(&mut self, pc: u64) -> Result<Translation> {
        let lifted = self.lift(pc)?;
        if self.rejected.is_none()
            && let Err(e) = verify(&lifted.block)
        {
            self.rejected = Some(alloc::format!("{e}"));
        }
        // False when nothing could be lifted, which is what sends the next
        // pass straight to the interpreter instead of back through here. A
        // lift the bus refused outright is *not* recorded — see
        // [`Lifter::refused`].
        if !(self.refused && lifted.insns == 0) {
            self.subset.put(pc, self.at.key, lifted.insns > 0);
        }
        Ok(Translation {
            page: self.at.base,
            insns: lifted.insns,
            block: lifted.block,
        })
    }
}

impl Lifter<'_> {
    /// Lift at `pc`, reading only what the entry translation covers **and what
    /// the bus would let this core fetch**.
    ///
    /// The second half is the one that is not obvious. `admit` has already run
    /// the *MMU* fetch path, so the guest's own page tables have had their say;
    /// what it has not consulted is the mapping's [`Perms::EXEC`], because that
    /// is enforced against a read carrying `AccessPurpose::FETCH` and the reads
    /// below deliberately carry [`MemAttrs::DEBUG`] instead — a lift must not
    /// pop a FIFO. So the permission is asked for separately, by
    /// [`jit::executable_run`](rsemu_jit::executable_run), and the bytes still
    /// come out with no side effects.
    ///
    /// Per *word* rather than per page, because a flat entry is not a page: a
    /// 4 KiB page can hold an executable mapping and a non-executable one, and
    /// the interpreter would fetch its way to the boundary and abort there. A
    /// lift that stops at the same word leaves the interpreter standing on the
    /// same instruction, which is what makes the two engines report the same
    /// abort at the same PC. The probe is memoised over the run the entry
    /// covers, so the ordinary whole-page-one-mapping case pays for one.
    ///
    /// **Nothing here is on the block-entry path.** This runs once per
    /// translation; a cached block re-enters through `admit` and touches none
    /// of it. That is sound because a permission change is a retopology, and
    /// `Frontend::epoch` already drops every block lifted before it.
    fn lift(&mut self, pc: u64) -> Result<lift::Lifted> {
        let space = self.space;
        let attrs = self.attrs;
        let base = self.at.base;
        let page = self.at.page;
        // Empty: `run.0 > run.1`, so nothing is inside it and the first
        // word probes.
        let mut run = (1u64, 0u64);
        let mut refused = false;
        let mut src = |addr: u64| {
            // Outside the entry page there is no translation to read through,
            // so the lifter is told the bytes are unreadable and ends the
            // block. It would have ended it at the page bound anyway; this is
            // the belt.
            if addr & !PAGE_MASK != page {
                return None;
            }
            let phys = base | (addr & PAGE_MASK);
            let end = phys.wrapping_add(4);
            if phys < run.0 || end > run.1 {
                match rsemu_jit::executable_run(space, phys) {
                    // The whole word has to be inside one permitting run. A
                    // word straddling two of them is refused rather than
                    // stitched: the interpreter would ask the bus twice and
                    // this would have to model both answers, and handing the
                    // instruction to the interpreter is always right.
                    Some(r) if phys >= r.0 && end <= r.1 => run = r,
                    _ => {
                        refused = true;
                        return None;
                    }
                }
            }
            space.read(phys, Width::U32, attrs).ok().map(|v| v as u32)
        };
        let out = lift::lift(&self.at.world, pc, &mut src, lift::MAX_INSNS, SHAPE, SMC);
        self.refused = refused;
        out
    }
}

// ---------------------------------------------------------------------------
// The host
// ---------------------------------------------------------------------------

/// The guest state a block reads and writes, over the interpreter's own memory
/// path.
struct Host<'a, 'e> {
    exec: &'a mut Exec<'e>,
    /// The ticks [`advance`] was given, against which `Exec::used` is compared
    /// at every guest instruction boundary — see [`IrHost::spent`].
    ///
    /// The whole of the budget mechanism, and it is two fields because that is
    /// what the seam costs: it is read once per boundary on the hot path, so
    /// anything computed here would be felt.
    allowance: u64,
    /// The cycle count at which this core's own generic timer reaches its
    /// comparator — `Exec::timer_edge`, asked once per run because a block
    /// cannot write the registers it is computed from.
    ///
    /// The second half of [`IrHost::spent`], and it is here for the same
    /// reason `allowance` is: a field read at every guest instruction
    /// boundary, so the work that produced it happens once.
    ///
    /// It answers *"when do the timer's outputs next change"*, which is not
    /// *"when must this run leave"* — the two part for a comparator that is
    /// **already** crossed, where the first is [`u64::MAX`] and the second is
    /// "at the first boundary". That case belongs to [`admit`] rather than to
    /// this field: nothing but the entry translation can have crossed the
    /// comparator since `admit` last looked, and [`Admitted::leave`] is what
    /// `admit` says so with.
    timer_edge: u64,
    slots: [u64; lift::SLOT_COUNT as usize],
    /// The trap the memory path raised, kept because [`IrHost::load`] can only
    /// report a [`BusError`] and an A64 trap is a syndrome, a faulting address
    /// and a return policy.
    trap: Option<Trap>,
    /// The last guest instruction boundary the block announced, as
    /// `(pc, next_pc)`.
    mark: Option<(u64, u64)>,
    dirty: DirtyPages,
    /// The guest-**physical** page the running block's instructions came from,
    /// replaced at every block boundary by [`Frontend::enter`].
    ///
    /// The whole of [`Smc::HostGuard`] on this side: [`Host::note_writes`]
    /// compares every store's physical page against it, and a match retires
    /// the allowance so the block leaves at the boundary the store's own
    /// instruction ends at — which is exactly where `Smc::EndBlock` used to
    /// put a block boundary, reached only when a store really did land in the
    /// code.
    code_page: u64,
    /// The address space's topology generation as of this block's entry.
    ///
    /// A backend takes the inlined memory path's host pointers out of the
    /// shadow TLB **once per block** and they are valid until the TLB is
    /// flushed, which used to be impossible inside a block because a store
    /// ended one. A store to a device that remaps is the way in, so
    /// [`IrHost::store`] compares this against the live generation and leaves
    /// the block when it moved. Nothing else can move it: a `TLBI` and every
    /// write to `TTBR0_EL1`, `TTBR1_EL1`, `TCR_EL1` and `SCTLR_EL1` are
    /// outside the lifted subset, and an inlined store reaches plain RAM only.
    topology: u64,
}

impl<'a, 'e> Host<'a, 'e> {
    /// Retire what is left of this run's `allowance`, so the block leaves at
    /// its next guest instruction boundary.
    ///
    /// How an interrupt raised by the **entry translation** reaches
    /// [`IrHost::spent`], and it costs that function nothing: a boundary
    /// already compares `Exec::used` against `allowance`, and zero is the
    /// value that comparison is always true for. The RISC-V and x86 engines
    /// carry the identical two lines for the identical window; this core is
    /// the one that found it, from the other side.
    ///
    /// The ticks are not lost. [`advance`] reports `Exec::used` and
    /// `Cpu::run_budget` loops until *its* allowance is spent, so what this
    /// gives up is the rest of the **run**, not the rest of the quantum —
    /// which is right, because the rest of the quantum belongs to the
    /// interpreter and to the interrupt it is about to take.
    ///
    /// [`Cpu::run_budget`]: super::Cpu::run_budget
    #[inline]
    fn hand_back(&mut self) {
        self.allowance = 0;
    }

    /// Lower this run's `allowance` to where an access moved the end of the
    /// budget in, if one did (`Exec::settle`).
    ///
    /// The interpreter's own question, asked inside `Exec::load` and
    /// `Exec::store` — which is where a device access goes, since an inlined
    /// one reaches plain RAM and touches no device — and carried to
    /// [`IrHost::spent`] the way [`Host::hand_back`] carries an interrupt: by
    /// the one number that function already compares. `Exec::room` and
    /// `allowance` count the same ticks from the same start, because both
    /// were given `remaining` when [`advance`] began and both are compared
    /// against `Exec::used`.
    #[inline]
    fn settled(&mut self) {
        self.allowance = self.allowance.min(self.exec.room());
    }

    fn new(exec: &'a mut Exec<'e>, pc: u64, allowance: u64, code_page: u64) -> Host<'a, 'e> {
        let mut slots = [0u64; lift::SLOT_COUNT as usize];
        slots[..31].copy_from_slice(&exec.st.x);
        slots[SP.0 as usize] = exec.st.sys.sp();
        let flags = exec.st.sys.nzcv;
        slots[lift::N.0 as usize] = u64::from(flags.n());
        slots[lift::Z.0 as usize] = u64::from(flags.z());
        slots[lift::C.0 as usize] = u64::from(flags.c());
        slots[lift::V.0 as usize] = u64::from(flags.v());
        slots[PC.0 as usize] = pc;
        // The registers a lifted `MRS` reads. Filled here and never read
        // back: nothing in the lifted subset writes one, so they are as
        // constant over a run as the run's own exception level, and every
        // instruction that does write one is interpreted between two runs —
        // which is two calls of this function.
        lift::publish_sysregs(&exec.st.sys, &mut slots);
        Host {
            timer_edge: exec.timer_edge(),
            topology: exec.topology(),
            exec,
            allowance,
            slots,
            trap: None,
            mark: None,
            dirty: DirtyPages::new(),
            code_page,
        }
    }

    /// Report a trap as the bus error the IR speaks, keeping the syndrome.
    fn fault(&mut self, trap: Trap) -> BusError {
        self.trap = Some(trap);
        BusError::BadAccess
    }

    /// Move whatever the last access wrote into the dirty log, and leave the
    /// block if any of it landed in the block's own code.
    ///
    /// Whatever landed, landed: a split store that faulted on its second page
    /// still wrote the first, and a translation of those bytes is stale either
    /// way.
    ///
    /// The one place [`Smc::HostGuard`] is implemented, and the reason it is
    /// one place: an inlined store reaches it through
    /// [`FastMem::note_fast_store`] and every other store through
    /// [`IrHost::store`], so the compiled path and the interpreted one cannot
    /// disagree about what a store into the code page does. Measured over
    /// twenty guest seconds of an arm64 Linux boot, the comparison cost
    /// **55 971 311 host instructions** — 414 078 569 to 470 049 880 for this
    /// function — against 7.15 **G** the policy saved.
    fn note_writes(&mut self) {
        for i in 0..self.exec.wrote_n as usize {
            let phys = self.exec.wrote[i];
            self.dirty.note(phys, 1);
            // [`Smc::HostGuard`], and the whole of it. A store into the page
            // this block's own instructions came from means every instruction
            // after it is a translation of bytes that no longer exist, so the
            // block leaves at its next guest instruction boundary — where
            // `Dispatcher::run` drains the log above into the block cache and
            // the next pass lifts the bytes the store left.
            //
            // Physical at both ends: `Exec::wrote` records the address the bus
            // transaction reached and `Admitted::base` is what the entry
            // translation resolved to, so a store through a second mapping of
            // the code page is caught. That is the case `cpu::x86::lift`'s
            // linear guard cannot see, and it is why this core does not need
            // to fall back to `Smc::EndBlock` under translation.
            if phys & !PAGE_MASK == self.code_page {
                self.hand_back();
            }
        }
        self.exec.wrote_n = 0;
    }
}

impl IrHost for Host<'_, '_> {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        u128::from(self.slots[slot.0 as usize])
    }

    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots[slot.0 as usize] = value as u64;
    }

    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        let done = self.exec.load(addr, mem.size.bytes());
        // A read that pulsed the reset pin, for the reason
        // [`IrHost::store`] gives for a write that did.
        if self.exec.reset_requested() {
            self.hand_back();
        }
        self.settled();
        match done {
            Ok(v) => Ok(v),
            Err(trap) => Err(self.fault(trap)),
        }
    }

    /// Perform a store, and answer the two questions a store used to answer
    /// by ending the block.
    ///
    /// Both are asked here rather than at every guest instruction boundary
    /// because this is where the answer can change, and [`Host::hand_back`]
    /// carries it to the boundary for free. Neither can arrive through
    /// [`FastMem::note_fast_store`]: a plan covers plain little-endian RAM
    /// over a whole page, so an inlined store reaches no device and remaps
    /// nothing.
    ///
    /// * **An interrupt this store raised.** A write to the GIC, or to a
    ///   device that answers by pulling a wire, brings a line up between two
    ///   instructions of a lifted block — where `Exec::step` would take it at
    ///   the next one. [`admit`] cannot see it, because it runs at a block
    ///   boundary and under [`Smc::HostGuard`] there no longer is one after a
    ///   store. `cpu::x86::engine` pays this on exactly the same argument, and
    ///   said so first.
    /// * **A store that remapped the address space**, which retires the host
    ///   pointers the backend took out of the shadow TLB at block entry. See
    ///   [`Host::topology`].
    /// * **A reset this store asked for.** The reset pin latches outside the
    ///   session lock, and the latch becomes state where `Cpu::unit` folds it
    ///   in: before every instruction under the interpreter, once per chain
    ///   here. A board's power controller pulses the pin from inside the
    ///   write that carries its reset command, so without this the rest of
    ///   the chain ran on a core the interpreter had already reset.
    ///
    /// The cost is only on the path a plan does not cover — a device access, a
    /// misaligned store, a page whose shadow entry has been evicted — and it
    /// is not visible against what [`admit`] asks the first of these anyway:
    /// across this change `Exec::pending_interrupt` went **down**, from
    /// 1 188 799 920 host instructions to 806 436 078 over twenty guest
    /// seconds of the boot, because there are 40% fewer blocks to admit.
    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        let done = self.exec.store(addr, mem.size.bytes(), value);
        self.note_writes();
        if self.exec.pending_interrupt().is_some()
            || self.exec.topology() != self.topology
            || self.exec.reset_requested()
        {
            self.hand_back();
        }
        self.settled();
        match done {
            Ok(()) => Ok(()),
            Err(trap) => Err(self.fault(trap)),
        }
    }

    fn charge(&mut self, ticks: u64) {
        // One call rather than a loop over `Exec::charge`: every addition in
        // it is unconditional, so `ticks` of them is one of them scaled.
        // `cpu::x86::engine` already does this and says why.
        self.exec.charge_n(ticks);
    }

    fn insn_start(&mut self, mark: &InsnStart) {
        self.mark = Some((mark.pc, mark.next_pc));
    }

    /// Whether this call's tick allowance is gone, **or this core's own timer
    /// has reached its comparator**.
    ///
    /// The second condition is not a budget and is not an optimisation: it is
    /// what keeps the two engines on one instruction. The interpreter samples
    /// its generic timer once per instruction — `Exec::step` publishes the
    /// outward level and `Exec::pending_interrupt` reads the internal one — so
    /// a comparator reached by an instruction's own accesses is acted on at
    /// the next instruction boundary. A chain that ran on to its natural end
    /// would take the same interrupt tens of ticks later, at a different
    /// `ELR_EL1`; over an arm64 Linux boot that is the divergence, and it
    /// arrives the first time a timer fires while the guest is inside lifted
    /// code rather than parked in `WFI`. Leaving here hands the boundary back
    /// to [`advance`], which publishes, and to `admit`, which takes the
    /// interrupt through the interpreter exactly as an interpreted core does.
    ///
    /// `Exec::timer_edge` states why one comparison against a number computed
    /// at the start of the run is the whole test.
    ///
    /// Monotone because `Exec::used` only grows within one [`advance`], which
    /// is what [`IrHost::spent`] requires and cannot check. Equal to
    /// `Cpu::run_budget`'s own condition by construction: that loop calls
    /// [`advance`] with `allowance - used` and steps while `used < allowance`,
    /// so `Exec::used >= allowance` here is exactly the point at which an
    /// interpreted core would have stopped.
    ///
    /// **This core owes the frontend obligation nothing**, which is the other
    /// half of the seam's contract and the half `cpu::x86::lift` had to pay
    /// for. Every boundary's live mapping must be architecturally *complete*,
    /// not merely monotone; `lift::Lifter::live_regs` names every general
    /// register, `SP` and every flag that a temporary currently shadows, and
    /// nothing in this frontend elides a slot on the grounds that the
    /// instruction about to run overwrites it. So a boundary here is always
    /// resumable and no lifter change was needed.
    #[inline]
    fn spent(&self) -> bool {
        self.exec.used >= self.allowance || self.exec.st.cycles >= self.timer_edge
    }

    /// [`Host::spent`] as a distance: the smaller of what is left of the
    /// allowance and what is left before the timer's comparator.
    ///
    /// The three promises [`IrHost::headroom`] asks for, each by construction.
    /// Zero exactly when `spent` is `true`, because each term is the
    /// saturating form of one of its two comparisons; lowered by a charge by
    /// exactly the charge, because `Exec::charge_n` adds the same count to
    /// `used` and to `cycles` and to nothing else. Charging is additive for
    /// the same reason. And [`IrHost::insn_start`] keeps one pair of PCs.
    #[inline]
    fn headroom(&self) -> Option<u64> {
        let ticks = self.allowance.saturating_sub(self.exec.used);
        let timer = self.timer_edge.saturating_sub(self.exec.st.cycles);
        Some(ticks.min(timer))
    }

    /// The default with what it would overwrite left out: one charge for the
    /// two, since `Exec::charge_n` only adds, and the last boundary's pair of
    /// PCs, since [`IrHost::insn_start`] keeps no other.
    #[inline]
    fn stretch(&mut self, stretch: &Stretch<'_>) {
        self.exec
            .charge_n(stretch.before.wrapping_add(stretch.after));
        self.mark = Some((stretch.last.pc, stretch.last.next_pc));
    }
}

impl StoreLog for Host<'_, '_> {
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
        self.dirty.drain_dirty(sink);
    }
}

/// The inlined fast path, and exactly what a plan may cover.
///
/// A backend that inlines a load skips [`IrHost::load`] entirely — and with it
/// this core's translation-table walk and the ticks it spends. That looks like
/// the argument for publishing nothing: a walk cannot be skipped per access,
/// so a plan whose validity is decided per access is not a plan.
///
/// **The plan is not per access. It is per page, and it is decided by the
/// table the walk already filled.** `mmu::Tlb` has a shadow
/// (`mmu::Tlb::attach_shadow`) that `Exec::translate` writes in the same
/// breath as its own entry, at the same index, for the same virtual page. So a
/// shadow entry exists only where this core's TLB *also* holds the
/// translation, and an inlined access that hits one is an access whose walk
/// had already been performed and charged for — which is why the whole cost it
/// still owes is the one tick [`FastMem::note_fast_load`] charges.
///
/// Two things the compiled path cannot do are therefore done once, at fill
/// time, rather than never:
///
/// * the **walk**, by this core, on the miss that filled the entry — and the
///   entry dies with the core's own, because both are written by the same
///   eviction and both carry `SysRegs::translation_gen`, which every `TLBI`
///   and every write to `TTBR0_EL1`, `TTBR1_EL1`, `TCR_EL1` and `SCTLR_EL1`
///   bumps, the ASID among them because it lives in `TTBR0_EL1[63:48]`;
/// * the **fault**, which cannot arise: an entry exists only over plain
///   little-endian RAM covering its whole page, with the permissions the slow
///   path checks and no constraint left to apply (`jit::Tlb::fill`). AArch64
///   has no PMP, so unlike RISC-V there is no second permission scheme left
///   over for a page to be refused on.
///
/// Everything a plan does not cover still calls [`IrHost::load`] and gets this
/// core's answer — a fetch, a misaligned access, an access to a device, an
/// unprivileged `LDTR`, a page whose translation has been evicted, and every
/// access at all on a build without a shadow.
// `jumps`/`jump_key` and `tick_plan` are left at their defaults, measured:
// a jump table is learned again every `CHAIN` blocks and was worth 0.6% of
// the row that calls and returns, and `stretch` here is more than the one
// addition a tick plan may stand for. `docs/cpu/arm.md` has the numbers.
impl FastMem for Host<'_, '_> {
    fn load_plan(&mut self) -> Option<MemPlan> {
        self.exec.mem_plan(Access::Load)
    }

    fn note_fast_load(&mut self) {
        // `Exec::read_once`, with the translation known cached and the access
        // itself already done: one bus access is one cycle, and the walk was
        // charged when the entry was filled.
        self.exec.note_fast_load();
    }

    fn store_plan(&mut self) -> Option<MemPlan> {
        self.exec.mem_plan(Access::Store)
    }

    /// Both, from one synchronisation of the shadow: the level, the
    /// generation and the epoch are read once rather than once per plan.
    #[inline]
    fn mem_plans(&mut self) -> (Option<MemPlan>, Option<MemPlan>) {
        match self.exec.mem_plans() {
            Some((loads, stores)) => (Some(loads), Some(stores)),
            None => (None, None),
        }
    }

    /// The slot array, which is all [`IrHost::read_slot`] reads: a pure index
    /// into it, whatever has been charged or announced.
    fn slot_plan(&mut self) -> Option<rsemu_jit::SlotPlan> {
        Some(rsemu_jit::SlotPlan {
            base: self.slots.as_ptr(),
        })
    }

    /// The same array, for writing: [`IrHost::write_slot`] on this host is
    /// the cell changing and nothing else — no flag raised, no slot refused
    /// or narrowed, no count taken — for every slot the frontend names, so a
    /// block's exit may store its own live registers instead of calling once
    /// per register.
    ///
    /// The promise is about that method's body, and it is three lines above:
    /// a host that ever makes a slot write do more has to withdraw this or
    /// stop [`SlotStorePlan::len`](rsemu_jit::SlotStorePlan::len) short of
    /// the slot.
    fn slot_store_plan(&mut self) -> Option<rsemu_jit::SlotStorePlan> {
        Some(rsemu_jit::SlotStorePlan {
            base: self.slots.as_mut_ptr(),
            len: self.slots.len(),
        })
    }

    fn note_fast_store(&mut self, addr: u64, bytes: u64) {
        // `Exec::write_once` minus the bytes, and then the same move of
        // `Exec::wrote` into this host's dirty log that `IrHost::store` makes
        // — so a page written by a compiled store and one written by an
        // interpreted store reach `StoreLog` by the same route.
        self.exec.note_fast_store(addr, bytes);
        self.note_writes();
    }
}

#[cfg(test)]
mod tests;
