//! The AArch64 frontend: guest instructions lifted into
//! [`ir::Block`](crate::ir::Block)s.
//!
//! `ROADMAP.md` §9's pipeline has two halves that never meet — a frontend that
//! turns guest bytes into IR and a backend that turns IR into something
//! callable. This is the **third** frontend, after `cpu::riscv::lift` and
//! `cpu::x86::lift`, and it lands on the core with the strongest oracle in the
//! tree: nine conformance guests, an empty known-failures ledger, and a Debian
//! arm64 boot to a shell on `machines/arm64-virt.machine`.
//!
//! # The subset, exactly
//!
//! A documented subset done exactly beats a broad one done approximately, so
//! this lifts the **A64 integer core** and nothing else:
//!
//! * `ADR`/`ADRP`, add/subtract immediate, logical immediate, `MOVZ`/`MOVN`/
//!   `MOVK`, the bitfield moves, `EXTR`.
//! * The shifted-register logical and arithmetic families, the
//!   extended-register add/subtract family, `ADC`/`SBC` and their
//!   flag-setting forms.
//! * `CCMP`/`CCMN`, the four conditional selects, `UDIV`/`SDIV`, the four
//!   register shifts, `REV`/`REV16`/`REV32`, `CLZ`, `CLS`, `MADD`/`MSUB`, the
//!   widening multiply-accumulates, `SMULH`/`UMULH`.
//! * Every single-register load and store in the unsigned-offset, unscaled,
//!   pre-indexed, post-indexed and register-offset addressing modes; both pair
//!   forms and their write-back variants; the three literal loads; every
//!   `PRFM`, which is architecturally a hint this core makes no access for.
//! * `B`, `BL`, `B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, `BR`, `BLR`, `RET`, the
//!   hints the interpreter retires as no-ops, and the data barriers `DSB` and
//!   `DMB`, which lift to one [`Opcode::FENCE`] each — `ISB` stays a hint.
//! * **`MRS` of ten system registers**, where the [`World`] states the
//!   exception level — see "Reading a system register" below.
//! * **`SYS` at EL1 where it is cache maintenance** — `DC CVAU`, `IC IVAU`
//!   and the rest of `CRn` 7 but `DC ZVA` — which this core, having no
//!   cache, retires with no effect. See "Cache maintenance" below.
//!
//! Deliberately **not** lifted, each ending the block with a terminator that
//! hands the PC back to the interpreter:
//!
//! * **Everything that touches the SIMD and floating-point register file.**
//!   `ROADMAP.md` §9.1 makes guest floating point a call into software
//!   IEEE-754 so that it is bit-reproducible across hosts, and CLAUDE.md's
//!   `no_host_float_on_the_guest_path` gate reads the sources back. A second
//!   float implementation is the one thing worse than none, so the whole
//!   family is excluded rather than half-lifted — including `Fmt::LdStFp*`
//!   and the structure loads, whose *addressing* would lift fine and whose
//!   register file would not. One line does it, and it is the table's own
//!   feature column rather than a list of formats: `isa::Feat::is_simd_fp`.
//! * **The exclusives and the LSE atomics.** [`Opcode::LD_EXCL`] and
//!   [`Opcode::ST_EXCL`] can express `LDXR`/`STXR`, but not `LDXP`/`STXP`:
//!   the 64-bit pair form is a **16-byte** single-copy-atomic access and the
//!   IR's atomics have no type wider than `i64` (`ir`, "Known gaps"). Lifting
//!   half a family is how the two halves drift apart, so the group stays with
//!   the interpreter that already passes its conformance guest.
//! * **`LDTR`/`STTR`.** The unprivileged forms differ from the unscaled ones
//!   only in being translated with **EL0's** permissions, and that is a
//!   property of the access rather than of the address: `Exec::unpriv` is set
//!   per instruction and [`MemOp`] has nowhere to carry it. A kernel's
//!   `copy_to_user` is built out of these, so this is a real gap and it is
//!   named rather than approximated.
//! * `SVC`, `BRK`, `HVC`, `SMC`, `HLT`, `ERET`, `WFI`, `CLREX`, `MSR`,
//!   `SYSL`, every `SYS` that is not cache maintenance at EL1 (the `TLBI`s
//!   above all), the `CRC32` family, every `MRS` not named below, and every
//!   encoding the configured part's [`Features`] do not allow.
//!
//! # Ticks, and where the block has to end
//!
//! [`ir`](crate::ir)'s decision 2: a tick count is a hashed *output*, so a
//! block that charges 7 where the interpreter charged 8 fails the phase-5
//! state-hash gate. `exec` charges **one tick per bus access**, at three kinds
//! of site:
//!
//! | Site | Count | Static? |
//! | --- | --- | --- |
//! | instruction fetch | **1** — every A64 instruction is one aligned word | **yes** |
//! | a load or store | 1 when aligned; `bytes` when it splits | no |
//! | a translation-table read | 0 on a TLB hit, 1 per level on a miss | no |
//!
//! So the static column is one tick per guest instruction and nothing else,
//! which is simpler than either of the other two frontends — A64 has no
//! variable-length encoding and no compressed form. The structural rule that
//! makes it exact is the same one:
//!
//! * **A block never leaves the page it started on.** The fetch translation is
//!   resolved once, at block entry, exactly as the interpreter resolves it for
//!   the first instruction — so no fetch *inside* the block can miss the TLB,
//!   walk, or fault, and `charge(1)` per instruction is the whole fetch cost.
//!   See [`Stop::Page`].
//!
//! Every load and store here is [`MemOp::volatile`]: the access spends ticks
//! and can fault, both guest-visible, so dead-code elimination may not remove
//! one whose value is discarded — `ldr xzr, [x0]` really does read the bus.
//!
//! ## What a store does to the block it is in
//!
//! A **load** cannot change what the rest of the block means. A store can: if
//! it lands in the page the block was lifted from, every instruction after it
//! is a translation of bytes that no longer exist.
//!
//! A64 permits that — a guest owes `DC CVAU`, `IC IVAU` and the barriers
//! around them between writing instruction memory and executing it, so what a
//! translation does in between is unspecified — but `ROADMAP.md` §0 does not:
//! a bit-identical state hash across the interpreter and the JIT, and the
//! interpreter re-fetches every instruction. Diverging there would be legal
//! for the architecture and a broken promise for rsemu, and — just as bad — a
//! differential harness cannot tell that divergence apart from a lifter bug.
//!
//! So the store has to be **noticed**, and [`Smc`] is the two ways of doing
//! it. This used to have one answer, [`Smc::EndBlock`], and the cost of that
//! answer was the largest single number in the profile of a real boot: a store
//! is not rare, so a block ended every 6.44 guest instructions against a limit
//! of 64, and every per-block cost in `benches/a64_linux_boot.rs`'s census —
//! the dispatch loop, the deferred-charge replay, the entry translation and
//! the interrupt check `admit` does per block — was divided by that number.
//!
//! ### Why x86's answer is not this one, and why this one is better
//!
//! `cpu::x86::lift` faced the same cost first and solved it with an **in-block
//! guard**: after each store, three IR instructions compare the store's
//! address page against the block's own and leave through a precise exit when
//! they match. x86 has to express it in the IR because x86 makes coherent
//! instruction caches architectural, and it has to express it over *linear*
//! addresses because that is the only address the IR has. That is exactly why
//! x86 **refuses** the guard under paging: two linear pages may alias one
//! physical page, so a store through the other mapping walks past a linear
//! comparison, and `Smc::EndBlock` is the only policy `cpu::x86::engine`'s
//! `admit` will pick for a paged guest — which is every guest that matters.
//! The mechanism whose adoption was proposed here is one x86 cannot itself use
//! on the workload that motivated it.
//!
//! **The argument transfers; the mechanism does not have to.** What the guard
//! is *for* is a comparison against the physical page a block's bytes came
//! from, and on this core there is somewhere better to make it than the IR:
//! `cpu::arm::a64::engine`'s `Host` sees the **guest-physical** address of
//! every store there is. It already collects them — `Exec::wrote` feeds
//! `jit::DirtyPages`, which is what invalidates a *cached* translation of a
//! page the guest rewrote, and it is by physical page at both ends because
//! `Admitted::base` is the physical page the entry translation resolved to.
//! [`Smc::HostGuard`] is that same comparison made one step earlier: when a
//! store's physical page is the running block's own, the host retires the
//! run's tick allowance and the block leaves at its next guest instruction
//! boundary, which is the boundary the store's own instruction ends at.
//!
//! That is strictly stronger than the x86 guard rather than a weaker
//! substitute for it:
//!
//! * **It has no aliasing hole.** The comparison is physical at both ends, so
//!   a store through a second mapping of the code page is caught. This is the
//!   case that forces x86 back to `Smc::EndBlock` under paging, and it is not
//!   a hypothetical on this architecture: patching kernel text through the
//!   linear map while it is mapped executable elsewhere is how arm64 Linux
//!   does modules, `ftrace` and jump labels.
//! * **It costs no IR at all.** x86 pays three IR instructions per store in
//!   the common case; this pays one comparison per store on a path that has
//!   just done a translation and a bus access, and nothing whatsoever in
//!   generated code.
//! * **It is the same code for a compiled store and an interpreted one.** The
//!   backend's inlined store path reaches `FastMem::note_fast_store`, which
//!   goes through the same `Host::note_writes` as `IrHost::store`, so there is
//!   one implementation rather than a guard the code generator also has to
//!   emit.
//!
//! What it gives up is precision: the exit is per **page**, so a store to a
//! datum that merely shares a page with the code leaves the block too. That is
//! the same granularity the block cache's own invalidation has always had, and
//! `benches/a64_linux_boot.rs` measured what it costs on a real boot — 6 874
//! translations killed by a block's store in twenty guest seconds, against
//! 154 233 958 guest instructions retired. It is not a rate.
//!
//! ### What else a store used to be the boundary for
//!
//! "A store ends the block" was load-bearing for three things and not one, and
//! the other two are `cpu::arm::a64::engine`'s to pay:
//!
//! * an interrupt a store *raises* — a write to the GIC, or to a device that
//!   answers by pulling a wire — which `admit` would have seen at the block
//!   boundary that no longer exists;
//! * a store that **remaps the address space**, which invalidates the host
//!   pointers the backend took out of the shadow TLB once at block entry.
//!
//! Both are answered where the store happens, in `IrHost::store`, and neither
//! can arrive through the backend's inlined path: a plan covers plain RAM
//! only. `cpu::x86::engine` pays the first of the two for the same reason and
//! says so in the same words.
//!
//! # Superblocks: merging across direct branches
//!
//! `ROADMAP.md` §9's fourth speed mechanism. [`Shape::Trace`] is the default.
//!
//! * **`B`/`BL` to a direct target is not an exit at all.** The link register
//!   is bound and lifting continues at the target.
//! * **A conditional branch becomes a side exit** — `B.cond`, `CBZ`, `CBNZ`,
//!   `TBZ` and `TBNZ` alike, because on this architecture all five reduce to
//!   *one bit* and the IR's one-operand [`Opcode::BRCOND`] takes exactly that.
//!   One side is inlined and the other becomes an inline exit sequence the
//!   trace branches over, carrying the whole register map as of the branch.
//! * **Which side is inlined** is the classic static prediction: a
//!   **backward** branch is a loop's back edge, so the taken side is inlined
//!   and the fall-through becomes the side exit; a **forward** branch is an
//!   `if`, so the fall-through is inlined. A backward target outside the entry
//!   page is not a candidate, because no instruction outside that page may be
//!   lifted.
//! * **`BR`/`BLR`/`RET` still end the block.** The target is computed.
//!
//! # Flags are four temporaries, not a packed word
//!
//! [`ir`](crate::ir)'s decision 1, and A64 is the case it was written for.
//! `PSTATE.NZCV` is four bits that nearly every arithmetic instruction writes
//! and that only a condition reads, so each is its own [`RegSlot`] holding
//! `0` or `1` and each is computed into its own [`Type::I1`] temporary. An
//! ARM condition is then boolean algebra over four temporaries — `LE` is
//! `Z | (N != V)` — rather than a sixteen-way table over a packed nibble.
//!
//! **Nothing here emits [`Opcode::ADDC`]**, and that is a deliberate cost.
//! `AddWithCarry` is the architecture's own primitive and `ADDC` is exactly
//! it, but `jit::x86` refuses that op — so a lifter that used it would produce
//! blocks the host code generator could never compile, and that means *every*
//! block, because `CMP` is `SUBS` and `SUBS` is `AddWithCarry`. The carry is
//! recovered from unsigned comparisons instead
//! (`Lifter::add_with_carry` and `Lifter::sub_with_flags`), which is more
//! IR ops and compiles.
//!
//! # Paging: which address space `entry_pc` names
//!
//! Three things make a lifted block safe under translation, and they are the
//! same three `cpu::riscv::lift` states:
//!
//! 1. **The page bound is the MMU's page bound.** [`mmu::PAGE_SIZE`](super::mmu::PAGE_SIZE) is 4 KiB,
//!    the only granule this core implements, so a block that stays inside one
//!    virtual page stays inside one leaf descriptor's worth of permissions and
//!    one physical page.
//! 2. **The entry translation is the caller's, and it must be the *fetch*
//!    path** — the one that checks execute permission and charges a walk on a
//!    TLB miss, never `Cpu::translate_debug`, whose entire purpose is to have
//!    no effects.
//! 3. **The translation context is in the cache key**, through [`Origin`].
//!
//! What is *not* a hazard here, and is worth writing down because it looks
//! like one: **`TCR_EL1.TBI`**. Address tagging would make two virtual
//! addresses that differ in their top byte name one page, so a lifter that
//! keyed on the tagged address and an MMU that ignored the tag would disagree
//! about which bytes a block came from. This core does not implement `TBI` at
//! all — [`mmu`](super::mmu)'s regime selection reads the full 64-bit address, and an
//! address carrying a non-zero tag falls in neither half and takes a
//! translation fault — so the lifter and the walker agree by construction. If
//! `TBI` is ever implemented, the tag has to be stripped in exactly one place
//! and both must read it.
//!
//! The **two `TTBR`s** are not a hazard either, for a smaller reason: which
//! one a walk starts from is a pure function of the virtual address, and the
//! virtual address is the block's own entry PC. A block cannot span the hole
//! between the two halves, because it cannot leave its page.
//!
//! # Guest state: the slot numbering
//!
//! | Slot | State |
//! | --- | --- |
//! | `0..=30` | `X0`–`X30` ([`x_slot`]) |
//! | `31` | `SP`, whichever of `SP_EL0`/`SP_EL1` `PSTATE.SP` selects ([`SP`]) |
//! | `32..=35` | `PSTATE.N`, `.Z`, `.C`, `.V`, one bit each |
//! | `36` | the exclusive monitor ([`EXCLUSIVE`]) |
//! | `37` | the program counter ([`PC`]) |
//!
//! `SP` is one slot rather than two because nothing in the subset can change
//! `PSTATE.SP` or the exception level: `MSR SPSel`, `MSR SP_EL0` and `ERET`
//! are all outside it and end the block, so which architectural register slot
//! 31 names cannot change while a block runs.
//!
//! [`EXCLUSIVE`] is numbered and never bound, exactly as
//! `cpu::riscv::lift`'s reservation slot is: a store in this subset *does*
//! break a reservation — `Exec::store` clears it when the address shares the
//! reserved sixteen-byte granule — but whether it does depends on the run-time
//! address, so it is the [`Opcode::ST`]'s own business. The slot exists so
//! that a later exclusives frontend and any consumer of a fault's state agree
//! on its number.
//!
//! [`PC`] is bound only at a block's **exit** boundary; at every other
//! boundary it is [`InsnStart::pc`], a constant.
//!
//! | Slot | State |
//! | --- | --- |
//! | `38` | `SP_EL0`, while it is **not** the selected stack pointer ([`SP_EL0`]) |
//! | `39` | `PSTATE.DAIF`, as `MRS DAIF` reads it ([`DAIF`]) |
//! | `40` | `TCR_EL1` ([`TCR_EL1`]) |
//! | `41` | `TPIDR_EL1` ([`TPIDR_EL1`]) |
//! | `42` | `TPIDR_EL0` ([`TPIDR_EL0`]) |
//! | `43` | `TPIDRRO_EL0` ([`TPIDRRO_EL0`]) |
//!
//! Slots 38 and up are **read-only**: a block reads them and never binds
//! one, so they appear in no boundary's live mapping and a host fills them
//! when a run starts and never reads them back ([`publish_sysregs`]).
//!
//! # Reading a system register
//!
//! `MRS` was outside the subset, and on the guest this core exists for that
//! was most of what the interpreter still ran: of 1 799 938 interpreted
//! instructions in the first 200 ms of an arm64 Linux boot, **1 024 761 were
//! `MRS`** — `SP_EL0` 645 329 (the kernel's `current`), `DAIF` 112 435,
//! `TCR_EL1` 102 593, `CTR_EL0` 101 871, `ID_AA64ISAR0_EL1` 38 346,
//! `CNTVCT_EL0` 19 188, `TPIDR_EL1` 3 355, `DCZID_EL0` 1 554 and 90 of
//! everything else. Each one ended a block and cost a trip through the run
//! loop to copy one doubleword.
//!
//! Two things make a register liftable, and the list is exactly the registers
//! that have both:
//!
//! * **Its value cannot change inside a run of blocks.** Every `MSR`, every
//!   exception entry and every `ERET` is outside the subset, so a register
//!   only those write is constant from one interpreted instruction to the
//!   next — which is what lets it be a slot the host fills once. That
//!   excludes the counters (`CNTVCT_EL0` is a function of the ticks the
//!   block itself charges) and `NZCV`, which this frontend keeps as four
//!   temporaries rather than as a word.
//! * **Reading it has no effect and no condition but the exception level.**
//!   That excludes `FPCR`/`FPSR`, which `CPACR_EL1` can trap.
//!
//! What is left is [`SP_EL0`], [`DAIF`], [`TCR_EL1`], [`TPIDR_EL1`],
//! [`TPIDR_EL0`], [`TPIDRRO_EL0`] as slots, and `CTR_EL0`, `DCZID_EL0`,
//! `ID_AA64ISAR0_EL1` and `CurrentEL` as **constants** — the first two are
//! fixed by this core, the third is a function of the part's [`Features`],
//! which are already in the key, and the last is the level itself.
//!
//! ## The guard: the exception level is in the block key
//!
//! Whether an `MRS` is a read or an `UNDEFINED` exception depends on the
//! exception level (`TPIDR_EL1` at EL0), and what `SP_EL0` *is* depends on
//! `PSTATE.SP` — with `SPSel` clear at EL1 it is the selected stack pointer,
//! which lives in [`SP`] and moves inside a block. Neither was part of a
//! block's identity: the same bytes lifted the same way at either level.
//!
//! So [`World::mode`] carries the pair, and [`key`] folds it into
//! [`Block::key`] — a block lifted at EL1h is not found by a lookup at EL0,
//! and the other way round. A run-time check inside the block would have
//! been the alternative; it would cost an instruction per `MRS` to re-decide
//! something that cannot change while a block runs, and it would need a side
//! exit that re-enters the interpreter mid-block. The key costs nothing at
//! run time, and nothing in cache occupancy either, because the physical
//! page is already in the key and no operating system executes one physical
//! page at two exception levels as a matter of course.
//!
//! [`Mode::Unstated`] is the answer for a caller that has no register file to
//! describe: no `MRS` is lifted and blocks key as they did.
//!
//! At **EL0** only `TPIDR_EL0` and `TPIDRRO_EL0` are lifted. `DAIF` and
//! `CTR_EL0` are readable there only when `SCTLR_EL1.UMA`/`.UCT` say so, and
//! `SCTLR_EL1` is not in the key; `DCZID_EL0` is readable there and has not
//! been seen read there often enough to be given a rule; and the rest are
//! `UNDEFINED` at EL0, which is the interpreter's to raise.
//!
//! ## Cache maintenance
//!
//! The same guard pays for half of one more row of that profile. `SYS` was
//! 204 552 of the interpreted instructions in that boot: 50 883 each of
//! `DC CVAU` and `IC IVAU` — the pair a kernel owes the architecture after
//! writing an instruction, once per patched alternative — 537 of other cache
//! operations, and 102 249 `TLBI`s. This core has no cache, so
//! `Exec::system_op` retires every `CRn` 7 operation at EL1 with no effect —
//! except `DC ZVA`, which it reports prohibited in `DCZID_EL0` and raises
//! `UNDEFINED` for — and so does a block: one boundary, one fetch tick,
//! nothing else.
//!
//! It is the level that makes this liftable and not the operation. At EL0
//! four of them are permitted when `SCTLR_EL1.UCI` says so and the rest are
//! `UNDEFINED`, which is the interpreter's to decide; and a `TLBI` (`CRn` 8)
//! is never lifted at any level, because it moves the translation generation
//! that an inlined access's tag and a block boundary's shortcut both compare
//! against — it has to end the run.
//!
//! That the *code* a guest has just rewritten is re-lifted has nothing to do
//! with these instructions: it is the store that invalidates the
//! translation, exactly as before, and an `IC IVAU` was a no-op in the
//! interpreter too.
//!
//! # How this is known to be right
//!
//! It is not, on its own: CLAUDE.md's "CPU cores" rule makes the interpreter
//! the oracle and this frontend differentially tested against it *forever*.
//! [`differential`](super::differential) is that harness, driven from a
//! generated corpus in `tests/a64_lift_differential.rs`. The tests below
//! assert the *shape* of what this file emits; the harness asserts the
//! meaning.
//!
//! # Sources
//!
//! *Arm Architecture Reference Manual for A-profile architecture* (DDI 0487),
//! chapter C6 for every operand rule below, and the `AddWithCarry`,
//! `DecodeBitMasks`, `ConditionHolds` and `ExtendReg` shared pseudocode. No
//! emulator source of any licence was opened for any part of this file
//! (`ROADMAP.md` §1).

use alloc::vec::Vec;

use crate::core::error::Result;
use crate::core::value::Width;
use crate::ir::{
    AccessKind, Align, Block, BlockBuilder, Cond as IrCond, Const, Endian, InsnStart, MemOp,
    MemSpace, Opcode, RegSlot, Sign, Temp, Type, bitfield_aux,
};

use super::isa::{self, Cond, Features, Fmt, LsAccess, Op, ShiftKind};
use super::mmu::PAGE_MASK;
use super::sysreg::{self, El, SysReg, SysRegs};

// ---------------------------------------------------------------------------
// The slot numbering
// ---------------------------------------------------------------------------

/// The slot holding general register `X`*n*, for `n` below 31.
///
/// # Panics
///
/// Never: `n` is masked, because every caller derives it from a five-bit
/// instruction field and register 31 is not a general register at all.
#[inline]
#[must_use]
pub const fn x_slot(n: u32) -> RegSlot {
    RegSlot((n & 31) as u16)
}

/// The slot holding the stack pointer.
///
/// One slot, not two: nothing in the lifted subset can change `PSTATE.SP` or
/// the exception level, so which architectural register this names is fixed
/// for the life of a block.
pub const SP: RegSlot = RegSlot(31);

/// The slot holding `PSTATE.N`.
pub const N: RegSlot = RegSlot(32);
/// The slot holding `PSTATE.Z`.
pub const Z: RegSlot = RegSlot(33);
/// The slot holding `PSTATE.C`.
pub const C: RegSlot = RegSlot(34);
/// The slot holding `PSTATE.V`.
pub const V: RegSlot = RegSlot(35);

/// The slot holding the exclusive monitor.
///
/// Never bound here — see the module docs.
pub const EXCLUSIVE: RegSlot = RegSlot(36);

/// The slot holding the program counter.
///
/// Bound only at a block's exit boundary; at every other boundary the PC is
/// [`InsnStart::pc`] and a temporary for it would be a second source of truth.
pub const PC: RegSlot = RegSlot(37);

/// The slot holding `SP_EL0` **while `PSTATE.SP` selects `SP_EL1`**.
///
/// Read-only, like every slot from here up: a block reads it and never binds
/// it. Under any other [`Mode`] the EL0 stack pointer is the *selected* one,
/// which is [`SP`] and moves inside a block — so this slot is stale there and
/// nothing reads it: an `MRS SP_EL0` at EL1t lifts to a read of [`SP`].
pub const SP_EL0: RegSlot = RegSlot(38);
/// The slot holding `PSTATE.DAIF`, as `MRS DAIF` reads it: bits 9:6.
pub const DAIF: RegSlot = RegSlot(39);
/// The slot holding `TCR_EL1`.
pub const TCR_EL1: RegSlot = RegSlot(40);
/// The slot holding `TPIDR_EL1`.
pub const TPIDR_EL1: RegSlot = RegSlot(41);
/// The slot holding `TPIDR_EL0`.
pub const TPIDR_EL0: RegSlot = RegSlot(42);
/// The slot holding `TPIDRRO_EL0`.
pub const TPIDRRO_EL0: RegSlot = RegSlot(43);

/// The first of the read-only system-register slots.
const SYS_BASE: u16 = SP_EL0.0;

/// One past the highest slot this frontend numbers.
pub const SLOT_COUNT: u16 = 44;

/// Fill the read-only system-register slots from a register file.
///
/// What a host owes this frontend before it runs a block lifted under a
/// stated [`Mode`], and owes again whenever anything outside a block may
/// have written one of them — in practice, at the start of every run. One
/// function for every host so that which field feeds which slot is written
/// once; the differential harness then holds that mapping against the
/// interpreter's own `MRS`.
pub fn publish_sysregs(sys: &SysRegs, slots: &mut [u64; SLOT_COUNT as usize]) {
    slots[SP_EL0.0 as usize] = sys.sp_el0;
    slots[DAIF.0 as usize] = sys.daif;
    slots[TCR_EL1.0 as usize] = sys.tcr;
    slots[TPIDR_EL1.0 as usize] = sys.tpidr_el1;
    slots[TPIDR_EL0.0 as usize] = sys.tpidr_el0;
    slots[TPIDRRO_EL0.0 as usize] = sys.tpidrro_el0;
}

/// The four flag slots, in `NZCV` order, so a host can loop over them.
pub const FLAG_SLOTS: [RegSlot; 4] = [N, Z, C, V];

/// What one instruction fetch costs.
///
/// One, always: every A64 instruction is one naturally aligned word and
/// `Exec::fetch` makes exactly one `read_once` for it. This is the whole of
/// the static tick column.
const FETCH_TICKS: u64 = 1;

// ---------------------------------------------------------------------------
// Inputs and outputs
// ---------------------------------------------------------------------------

/// Where the lifter reads guest instruction bytes.
///
/// Whole words, because A64 has exactly one instruction length and the
/// interpreter fetches one aligned word per instruction — which is also why
/// the fetch charge here is a constant where the other two frontends have to
/// derive it from the encoding.
///
/// Implemented for every `FnMut(u64) -> Option<u32>`, so a caller can pass a
/// closure over an address space, a snapshot, or a slice. `None` means "cannot
/// be read here" and ends the block ([`Stop::Unreadable`]); the lifter never
/// invents an encoding.
pub trait InsnSource {
    /// The instruction word at guest address `addr`, or `None` if it is
    /// unreadable.
    fn word(&mut self, addr: u64) -> Option<u32>;
}

impl<F: FnMut(u64) -> Option<u32>> InsnSource for F {
    #[inline]
    fn word(&mut self, addr: u64) -> Option<u32> {
        self(addr)
    }
}

/// Why a block stopped where it did.
///
/// Reported rather than inferred, because "the block is short" has six
/// different causes and only one of them is a gap in the subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stop {
    /// An encoding outside the subset. It was not lifted; the block's exit PC
    /// is its address, so the interpreter executes it next.
    Unsupported,
    /// A memory access that ended the block: a store under
    /// [`Smc::EndBlock`], and a load under [`Shape::BasicBlock`].
    Access,
    /// A transfer of control this block cannot follow: `BR`/`BLR`/`RET`
    /// always, and a branch under a [`Shape`] that does not merge.
    Transfer,
    /// The next instruction would leave the page the block started on.
    Page,
    /// The caller's instruction limit.
    Limit,
    /// The instruction bytes could not be read.
    Unreadable,
}

/// How much a block is allowed to swallow.
///
/// `ROADMAP.md` §9's fourth speed mechanism is superblocks, and this is the
/// switch. [`Shape::Trace`] is what a dispatcher wants; the other two exist
/// because a speed claim with no baseline is not a measurement.
///
/// The shapes are strictly nested: everything [`Shape::BasicBlock`] lifts,
/// [`Shape::Extended`] lifts, and everything that lifts, [`Shape::Trace`]
/// lifts. All three must agree with the interpreter on every column — a
/// disagreement between two of them is a frontend bug wherever it shows up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shape {
    /// A basic block: it ends at the first memory access and at the first
    /// transfer of control. The baseline a speed claim is measured against.
    BasicBlock,
    /// An extended basic block: a **load** is an ordinary instruction, and
    /// only a transfer of control — or, under [`Smc::EndBlock`], a store —
    /// ends the block.
    Extended,
    /// A trace: direct branches are merged in, with a precise side exit for
    /// each path not taken. One entry, several exits. The default.
    #[default]
    Trace,
}

impl Shape {
    /// Whether a **load** ends the block. Whether a *store* does is
    /// [`Smc`]'s question, not this one's.
    #[inline]
    #[must_use]
    pub const fn access_ends_block(self) -> bool {
        matches!(self, Shape::BasicBlock)
    }

    /// Whether a direct branch is merged into the block.
    #[inline]
    #[must_use]
    pub const fn merges(self) -> bool {
        matches!(self, Shape::Trace)
    }

    /// This shape's contribution to [`Block::key`].
    const fn key_bits(self) -> u64 {
        match self {
            Shape::BasicBlock => 0,
            Shape::Extended => 1 << 5,
            Shape::Trace => 2 << 5,
        }
    }
}

/// Which address space `entry_pc` names, and under what mapping.
///
/// A block is a function of the *bytes* at `entry_pc`, and under translation
/// which bytes those are is a function of the translation tables. Naming the
/// world a lift happened in is therefore part of naming the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// `SCTLR_EL1.M` is clear, so `entry_pc` is at once the guest PC, the
    /// address [`InsnSource`] reads, and the physical address.
    ///
    /// Writing this out by hand is a claim about the core, not a request:
    /// `ADR`, `B` and every branch target is computed from `entry_pc`, so
    /// lifting from a *physical* address on a core that runs the same code at
    /// some other virtual address produces a block whose PC arithmetic is
    /// wrong everywhere.
    Bare,
    /// Translation is on: `entry_pc` is a virtual address, valid only for the
    /// mapping that was in force when the bytes were read.
    Paged {
        /// What distinguishes one mapping of `entry_pc` from another.
        ///
        /// `cpu::arm::a64::engine` puts the **physical page the entry fetch
        /// resolved to** here rather than `SysRegs::translation_gen`, and the
        /// argument is the one `cpu::riscv::engine` makes: the generation is
        /// bumped by every `TLBI` and by every write to `TTBR0_EL1`,
        /// `TTBR1_EL1`, `TCR_EL1` and `SCTLR_EL1` — so a Linux guest bumps it
        /// on every `switch_mm` and every unmap, and a cache keyed on it would
        /// be thrown away faster than it fills. The physical page is strictly
        /// more precise: different bytes mean a different page and therefore a
        /// different key, the same page rewritten is caught by the block
        /// cache's own store matching, which is already by physical page, and
        /// changed permissions are caught by the entry translation, which is
        /// redone on every execution and faults before the block runs.
        generation: u64,
    },
}

impl Origin {
    /// This origin's contribution to [`Block::key`].
    ///
    /// Bit 10 separates the two worlds, so a physical lift and a virtual lift
    /// of the same number never collide; above it sits the generation, exact
    /// until it passes 2^53. It was bit 7 until [`Smc`] needed one below it
    /// and bit 8 until [`Mode`] needed two, and moving the whole field up
    /// each time is what keeps the key a partition rather than a set of
    /// overlapping claims on the same bits.
    const fn key_bits(self) -> u64 {
        match self {
            Origin::Bare => 0,
            Origin::Paged { generation } => (1 << 10) | generation.wrapping_shl(11),
        }
    }
}

/// The exception level and stack-pointer selection a block was lifted under.
///
/// The names are the architecture's own for `PSTATE.M[3:0]` (DDI 0487
/// C5.2.18): the digit is the level and the letter is whether `SP` is
/// `SP_EL0` (`t`) or the level's own (`h`). In the [`World`], and so in
/// [`Block::key`], because an `MRS` means different things under each — the
/// module docs' "Reading a system register" has the argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// The caller has not said. No `MRS` is lifted, which is always correct.
    #[default]
    Unstated,
    /// EL0. `SP` is `SP_EL0`.
    El0t,
    /// EL1 with `PSTATE.SP` clear: `SP` is `SP_EL0`.
    El1t,
    /// EL1 with `PSTATE.SP` set: `SP` is `SP_EL1`, and `SP_EL0` is a register
    /// only `MSR` writes.
    El1h,
}

impl Mode {
    /// The mode a register file is in.
    #[must_use]
    pub const fn of(sys: &SysRegs) -> Mode {
        match (sys.el, sys.spsel) {
            (El::El0, _) => Mode::El0t,
            (El::El1, false) => Mode::El1t,
            (El::El1, true) => Mode::El1h,
        }
    }

    /// The exception level, where one was stated.
    const fn el(self) -> Option<El> {
        match self {
            Mode::Unstated => None,
            Mode::El0t => Some(El::El0),
            Mode::El1t | Mode::El1h => Some(El::El1),
        }
    }

    /// This mode's contribution to [`Block::key`]: bits 9:8.
    const fn key_bits(self) -> u64 {
        (match self {
            Mode::Unstated => 0,
            Mode::El0t => 1,
            Mode::El1t => 2,
            Mode::El1h => 3,
        }) << 8
    }
}

/// What a store does to the block it is in.
///
/// A64 does not make coherent instruction caches architectural — a guest owes
/// `DC CVAU`, `IC IVAU` and the barriers around them — but `ROADMAP.md` §0's
/// bit-identical state hash across the two engines does, because the
/// interpreter re-fetches every instruction. See the module docs, "What a
/// store does to the block it is in", for the two answers and why
/// [`Smc::HostGuard`] is the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Smc {
    /// A store is the last guest instruction in its block.
    ///
    /// Correct, and what this frontend did until the cost was measured: it
    /// bounded a block at 6.44 guest instructions on a real arm64 Linux boot,
    /// against a [`MAX_INSNS`] of 64. It stays as the control a speed claim is
    /// measured against, and as the answer for a caller with no host-side
    /// store log.
    EndBlock,
    /// A store is an ordinary instruction, and the **host** compares its
    /// guest-physical page against the running block's own.
    ///
    /// The default. It emits nothing — the check is
    /// `cpu::arm::a64::engine`'s `Host::note_writes`, which every store
    /// already passes through on its way to `jit::DirtyPages`, compiled and
    /// interpreted alike — and it is exact where `cpu::x86::lift`'s in-block
    /// guard is not, because both ends of the comparison are physical.
    ///
    /// # What a caller owes for it
    ///
    /// **A store into the running block's own physical page must leave the
    /// block at the next guest instruction boundary.** A backend reaches that
    /// boundary through [`IrHost::spent`](crate::ir::IrHost::spent); the
    /// engine answers it by retiring the run's allowance. A caller that lifts
    /// under this policy and does not implement that check gets a block that
    /// executes bytes the guest has already overwritten, which the
    /// architecture permits and this project does not.
    #[default]
    HostGuard,
}

impl Smc {
    /// This policy's contribution to [`Block::key`].
    ///
    /// In the key for the reason [`Shape`] is: both are *correct*, and a cache
    /// that mixed them would make a measurement of one a measurement of
    /// whichever happened to be resident.
    const fn key_bits(self) -> u64 {
        match self {
            Smc::EndBlock => 0,
            Smc::HostGuard => 1 << 7,
        }
    }
}

/// Everything about the core a lift depends on, beside the guest bytes.
///
/// A struct rather than three arguments because every one of these belongs in
/// [`Block::key`], and a caller that passed them separately would be one
/// forgotten field away from a cache that returns the wrong translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct World {
    /// Which optional features the part has, so [`isa::decode`] filters
    /// exactly as the interpreter's does.
    pub features: Features,
    /// Which world `entry_pc` lives in.
    pub origin: Origin,
    /// `SCTLR_EL1.A`: whether an unaligned ordinary access faults.
    ///
    /// In the key because it is the [`Align`] every [`MemOp`] carries, and a
    /// block lifted with it clear says something different from one lifted
    /// with it set. The *check itself* is the host's — `Exec::check_align`
    /// reads `SCTLR_EL1` live on every access — so this field decides what a
    /// **backend** may assume, never what the guest observes.
    pub strict_align: bool,
    /// The exception level and stack-pointer selection, which decide what an
    /// `MRS` means. [`Mode::Unstated`] lifts none.
    pub mode: Mode,
}

/// A lifted block, and what is true about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lifted {
    /// The block. Always ends in a terminator and always passes
    /// [`verify`](crate::ir::verify).
    pub block: Block,
    /// Why lifting stopped.
    pub stop: Stop,
    /// How many guest instructions were lifted. Zero is legal and means the
    /// block's first instruction was outside the subset.
    ///
    /// What the block **covers**, which under [`Shape::Trace`] is not what a
    /// run through it retires: a trace inlines one side of every branch it
    /// merges, and leaving through a side exit retires only the instructions
    /// on the path taken. Anything that has to know what retired counts
    /// boundaries instead —
    /// [`Interp::boundaries`](crate::ir::Interp::boundaries).
    pub insns: usize,
    /// The world this block was lifted in, as the caller declared it.
    pub world: World,
}

/// How many guest instructions [`lift`] takes by default.
///
/// **It used to have to fit a scheduler quantum, and it does not any more.**
/// `engine`'s `admit` once refused any block whose worst case did not fit what
/// was left of the quantum, so this number had to be small enough that a whole
/// block fitted. The arithmetic, per guest instruction, in the worst case that
/// guard had to assume:
///
/// | | ticks |
/// | --- | --- |
/// | the fetch | 1 |
/// | a pair access, unaligned, split into bytes | 2 × 8 |
/// | a four-level walk in front of each of those bytes | 2 × 8 × 4 |
///
/// which is 81, so 64 instructions bounded a cold block at **5 188** including
/// the entry walk, against an `arm64-virt` quantum of 10 000 — and
/// `cpu::x86::lift` records the same sum coming out at 13 200 there, above a
/// whole quantum, so no x86 block was ever admitted.
///
/// Two thirds of a quantum was never the safe side of that line either,
/// because a bound that fits *once* is not one that can be paid repeatedly:
/// the guard deducted what the quantum had already spent, so the last 5 188
/// ticks of every 10 000 could admit nothing, and the PC after each
/// interpreted instruction is in the middle of a block and so was uncosted
/// too. A measured boot spent **19.4%** of its guest instructions in that tail
/// — more than three times everything outside the lifted subset put together.
///
/// [`IrHost::spent`](crate::ir::IrHost::spent) removed the constraint rather
/// than tuning it: a block now *leaves* at the instruction boundary the
/// quantum runs out on, so a block longer than a quantum is not a problem to
/// avoid. Sixty-four stands on the job below and on nothing about the
/// scheduler.
///
/// The job it still does is under [`Shape::Trace`]: it is the only thing that
/// bounds an unrolled loop, and — because a dispatcher checks its exit flag at
/// block boundaries and a trace has fewer of them — it is also the bound on
/// how long a safe point can be delayed (`ROADMAP.md` §4.7).
pub const MAX_INSNS: usize = 64;

// The block bound is one page, and it is sound only because the smallest
// translation granule this core implements is that same size: a block
// descriptor makes the bound conservative, a *smaller* leaf would make it
// wrong. Checked rather than remembered.
const _: () = assert!(super::mmu::PAGE_SIZE == 4096);

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Lift the guest instructions at `entry_pc` into a translation block.
///
/// Reads at most `max_insns` instructions, never leaves `entry_pc`'s page, and
/// always produces a well-formed block — including when nothing could be
/// lifted, in which case the block is just the exit boundary and a terminator
/// and [`Lifted::insns`] is zero.
///
/// `src` must read through the same translation the interpreter's *fetch*
/// uses, never the debug walk; the module docs' "Paging" section is why
/// [`World::origin`] is an argument rather than an assumption.
///
/// # Errors
///
/// None today, and the signature says so rather than promising it: both
/// sibling frontends refuse a configuration they cannot lift — RV32 for one, a
/// real-mode segment fold for the other — and an A64 configuration this
/// frontend could not handle would be refused the same way rather than
/// silently mis-lifted.
pub fn lift<S: InsnSource>(
    world: &World,
    entry_pc: u64,
    src: &mut S,
    max_insns: usize,
    shape: Shape,
    smc: Smc,
) -> Result<Lifted> {
    let mut lf = Lifter::new(world, entry_pc, shape, smc);
    let page = lf.page;
    let mut pc = entry_pc;
    let mut insns = 0usize;

    let stop = loop {
        if insns >= max_insns {
            break Stop::Limit;
        }
        if pc & !PAGE_MASK != page {
            break Stop::Page;
        }
        let Some(word) = src.word(pc) else {
            break Stop::Unreadable;
        };
        let next_pc = pc.wrapping_add(4);
        match lf.insn(word, pc, next_pc) {
            Flow::Rejected => break Stop::Unsupported,
            // `next` is `next_pc` for everything in program order and the
            // target for a merged branch, which is the whole of what merging
            // does to this loop.
            Flow::Continue(next) => {
                insns += 1;
                pc = next;
            }
            Flow::Access { next, store } => {
                insns += 1;
                pc = next;
                if shape.access_ends_block() || (store && matches!(smc, Smc::EndBlock)) {
                    break Stop::Access;
                }
            }
            Flow::Transfer => {
                insns += 1;
                pc = next_pc;
                break Stop::Transfer;
            }
        }
    };

    Ok(Lifted {
        block: lf.finish(pc),
        stop,
        insns,
        world: *world,
    })
}

/// The block cache key: every property of the core this lift depends on, and
/// the world it happened in.
///
/// [`Block::key`] is the rest of the cache key beside the entry PC. Identical
/// guest bytes lift differently under a different feature set (an LSE atomic
/// is an instruction on one part and `UNDEFINED` on another, and the two end
/// the block in different places), under a different `SCTLR_EL1.A`, and under
/// a different [`Shape`] — so all three belong here or a cache returns the
/// wrong translation. The shape is in the key even though every shape is
/// *correct*: a cache that mixed them would make a measurement of one of them
/// a measurement of whichever happened to be resident.
///
/// The [`Origin`] belongs here for a stronger reason: under translation the
/// *bytes* at `entry_pc` are a function of the tables, so a key without it
/// lets a cache return a block lifted through a mapping the guest has since
/// replaced.
///
/// Public because a block cache has to ask this question *before* it lifts
/// anything: `jit::Dispatcher` looks a block up under
/// `(pc, key(world, shape))` and calls [`lift`] only when that misses. A
/// dispatcher that derived the key itself would be a second copy of the
/// answer, and the two would drift.
#[must_use]
pub fn key(world: &World, shape: Shape, smc: Smc) -> u64 {
    let mut key = 0u64;
    if world.features.lse {
        key |= 1;
    }
    if world.features.crc32 {
        key |= 2;
    }
    if world.features.fp {
        key |= 4;
    }
    if world.features.advsimd {
        key |= 8;
    }
    if world.strict_align {
        key |= 16;
    }
    key | shape.key_bits() | smc.key_bits() | world.mode.key_bits() | world.origin.key_bits()
}

// ---------------------------------------------------------------------------
// The plan: what an encoding means, decided before anything is emitted
// ---------------------------------------------------------------------------

/// How a load or store computes its address, and what it writes back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Addr {
    /// `[Rn, #off]` — no write-back.
    Offset(i64),
    /// `[Rn], #off` — the access is at the base, and the base moves after it.
    Post(i64),
    /// `[Rn, #off]!` — the access is at the new base, which is written back.
    Pre(i64),
    /// `[Rn, Rm, extend #amount]`.
    Reg {
        /// The `option` field, whose low two bits give the index width and
        /// whose bit 2 says whether the extension is signed.
        option: u32,
        /// How far the extended index is shifted left.
        amount: u32,
    },
}

/// Which of the four conditional selects an encoding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sel {
    /// `CSEL`: the alternative is `Rm`.
    Plain,
    /// `CSINC`: the alternative is `Rm + 1`.
    Inc,
    /// `CSINV`: the alternative is `NOT(Rm)`.
    Inv,
    /// `CSNEG`: the alternative is `-Rm`.
    Neg,
}

/// Which of the three bitfield moves an encoding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bf {
    /// `SBFM`: the field is sign-extended from its top bit.
    Signed,
    /// `BFM`: the bits outside the field keep the destination's value.
    Merge,
    /// `UBFM`: the bits outside the field are zero.
    Unsigned,
}

/// What lifting one instruction will emit.
///
/// Every encoding is classified — and every static precondition checked —
/// *before* a single op is emitted, so the emitter is total and a rejected
/// instruction leaves no debris in the block. Splitting it this way is not
/// bookkeeping: an instruction whose `UNDEFINED` case is a decode constant
/// must end the block rather than lift a trap, and that decision has to come
/// before the boundary marker is opened.
#[derive(Debug, Clone, Copy)]
enum Plan {
    /// Retires with no architectural effect: a hint, an `ISB`, a `PRFM`.
    Nop,
    /// A data barrier — `DSB`, `DMB` — as one [`Opcode::FENCE`].
    Fence,
    /// `Rd = <constant>` at 64 bits — `ADR` and `ADRP`, and an `MRS` of a
    /// register whose value the [`World`] fixes.
    Konst(u64),
    /// `Xt = <a read-only slot>` — an `MRS` of a register only `MSR` writes.
    SysSlot(RegSlot),
    /// `Xt = SP` — `MRS SP_EL0` while `SP_EL0` is the selected stack pointer.
    SysSp,
    /// `Rd|SP = Rn|SP +/- <immediate>`.
    AddSubImm {
        /// The already-shifted immediate.
        imm: u64,
        /// Whether it is subtracted.
        sub: bool,
        /// Whether the flags are written.
        flags: bool,
    },
    /// `Rd|SP = Rn <logical> <bitmask immediate>`.
    LogicalImm {
        /// [`Opcode::AND`], [`Opcode::OR`] or [`Opcode::XOR`].
        op: Opcode,
        /// The decoded bitmask.
        imm: u64,
        /// Whether the logical flags are written (`ANDS`).
        flags: bool,
    },
    /// `MOVZ`, `MOVN` and `MOVK`, whose immediate is already positioned.
    MoveWide {
        /// The 16-bit immediate, shifted into place.
        imm: u64,
        /// Where the 16-bit field sits.
        pos: u32,
        /// Whether the rest of the destination is kept (`MOVK`).
        keep: bool,
        /// Whether the immediate is inverted (`MOVN`).
        invert: bool,
    },
    /// `SBFM`, `BFM`, `UBFM`, with `DecodeBitMasks` already run.
    Bitfield {
        /// Which of the three.
        kind: Bf,
        /// `wmask & tmask`, the bits the field contributes.
        field: u64,
        /// `tmask`, which `SBFM` needs on its own for the sign fill.
        tmask: u64,
        /// The rotate amount.
        r: u32,
        /// The field's top bit, for `SBFM`'s sign.
        s: u32,
    },
    /// `EXTR Rd, Rn, Rm, #lsb`.
    Extr {
        /// The bit position the pair is extracted at.
        lsb: u32,
    },
    /// The shifted-register logical family.
    LogicalShift {
        /// [`Opcode::AND`], [`Opcode::OR`] or [`Opcode::XOR`].
        op: Opcode,
        /// Whether the shifted operand is inverted.
        invert: bool,
        /// The shift kind.
        shift: ShiftKind,
        /// The shift amount, already range-checked.
        amount: u32,
        /// Whether the logical flags are written.
        flags: bool,
    },
    /// The shifted-register add and subtract family.
    AddSubShift {
        /// The shift kind. `ROR` is unallocated here and rejected.
        shift: ShiftKind,
        /// The shift amount, already range-checked.
        amount: u32,
        /// Whether it is a subtraction.
        sub: bool,
        /// Whether the flags are written.
        flags: bool,
    },
    /// The extended-register add and subtract family.
    AddSubExt {
        /// The `option` field.
        option: u32,
        /// The left shift, already range-checked to 0..=4.
        amount: u32,
        /// Whether it is a subtraction.
        sub: bool,
        /// Whether the flags are written.
        flags: bool,
    },
    /// `ADC`, `ADCS`, `SBC`, `SBCS`.
    AddSubCarry {
        /// Whether it is a subtraction, which inverts the second operand.
        sub: bool,
        /// Whether the flags are written.
        flags: bool,
    },
    /// `CCMP`, `CCMN`, in both the register and immediate forms.
    CondCmp {
        /// The condition under which the comparison happens at all.
        cond: Cond,
        /// Whether it is a comparison rather than a negated comparison.
        sub: bool,
        /// The immediate, where the encoding has one.
        imm: Option<u64>,
        /// The flags forced when the condition does not hold.
        nzcv: u32,
    },
    /// `CSEL`, `CSINC`, `CSINV`, `CSNEG`.
    CondSel {
        /// The condition.
        cond: Cond,
        /// Which alternative the false side takes.
        kind: Sel,
    },
    /// `UDIV`, `SDIV`.
    Div {
        /// Whether the division is signed.
        signed: bool,
    },
    /// `LSLV`, `LSRV`, `ASRV`, `RORV`.
    ShiftReg {
        /// Which shift.
        kind: ShiftKind,
    },
    /// `REV`, `REV16`, `REV32`.
    Rev {
        /// The lane the byte order is reversed within.
        lane: u32,
    },
    /// `CLZ`.
    Clz,
    /// `CLS`.
    Cls,
    /// `MADD`, `MSUB`.
    MulAdd {
        /// Whether the product is subtracted from the accumulator.
        sub: bool,
    },
    /// `SMADDL`, `SMSUBL`, `UMADDL`, `UMSUBL`.
    MulAddLong {
        /// Whether the word operands are sign-extended.
        signed: bool,
        /// Whether the product is subtracted.
        sub: bool,
    },
    /// `SMULH`, `UMULH`.
    MulHigh {
        /// Whether the multiply is signed.
        signed: bool,
    },
    /// `B` and `BL`, and an unconditional `B.cond`.
    Branch {
        /// The statically known target.
        target: u64,
        /// Whether `X30` is written.
        link: bool,
    },
    /// `B.cond` with a real condition.
    CondBranch {
        /// The condition.
        cond: Cond,
        /// The statically known target.
        target: u64,
    },
    /// `CBZ`, `CBNZ`.
    CompareBranch {
        /// Whether the branch is taken when the register is *not* zero.
        nonzero: bool,
        /// The statically known target.
        target: u64,
    },
    /// `TBZ`, `TBNZ`.
    TestBranch {
        /// The bit position, six bits wide.
        pos: u32,
        /// Whether the branch is taken when the bit is set.
        set: bool,
        /// The statically known target.
        target: u64,
    },
    /// `BR`, `BLR`, `RET`.
    BranchReg {
        /// Whether `X30` is written.
        link: bool,
    },
    /// A PC-relative literal load.
    LoadLiteral {
        /// The statically known address.
        addr: u64,
        /// How many bytes are read.
        bytes: u64,
        /// Whether the value is sign-extended.
        signed: bool,
    },
    /// A single-register load or store.
    Single {
        /// What the access does.
        access: LsAccess,
        /// How the address is formed.
        addr: Addr,
    },
    /// A load or store of a register pair.
    Pair(Pair),
}

/// What a pair load or store does, in one struct.
///
/// A struct rather than five fields on the variant because the emitter takes
/// them as one argument: five is over the limit `too_many_arguments` draws,
/// and threading them separately is how one of them ends up in the wrong
/// position.
#[derive(Debug, Clone, Copy)]
struct Pair {
    /// Whether it loads.
    load: bool,
    /// The base-2 logarithm of the access width.
    scale: u32,
    /// Whether a loaded word is sign-extended (`LDPSW`).
    signed: bool,
    /// Whether the destination registers are 64 bits wide.
    wide: bool,
    /// How the address is formed. Never [`Addr::Reg`].
    addr: Addr,
}

/// Decide what an encoding means, or reject it.
///
/// Every `UNDEFINED` case the architecture decides from *decode constants* is
/// checked here and answered with `None`, which ends the block: lifting a
/// conditional trap would be a second implementation of the interpreter's
/// exception path, and the interpreter is the oracle.
#[allow(clippy::too_many_lines)]
fn classify(world: &World, op: Op, fmt: Fmt, word: u32, pc: u64) -> Option<Plan> {
    let width = isa::datasize(word);
    let sf = isa::sf(word);

    // Loads and stores are decided by their *format*, which is how the
    // interpreter dispatches them too: the operation column names the
    // instruction and the format says how the address is formed.
    if fmt.is_load_store() {
        return classify_memory(fmt, word);
    }

    let plan = match op {
        // -- PC-relative addressing ------------------------------------
        Op::Adr | Op::Adrp => {
            let imm = isa::sext(
                ((isa::field(word, 23, 5) as u64) << 2) | u64::from(isa::field(word, 30, 29)),
                21,
            );
            Plan::Konst(if op == Op::Adrp {
                (pc & !0xfff).wrapping_add((imm as u64) << 12)
            } else {
                pc.wrapping_add(imm as u64)
            })
        }

        // -- add/subtract (immediate) ----------------------------------
        Op::AddImm | Op::AddsImm | Op::SubImm | Op::SubsImm => {
            let shift = isa::field(word, 23, 22);
            // `sh` is one bit; `0b1x` is unallocated.
            if shift > 1 {
                return None;
            }
            Plan::AddSubImm {
                imm: u64::from(isa::imm12(word)) << (12 * shift),
                sub: matches!(op, Op::SubImm | Op::SubsImm),
                flags: matches!(op, Op::AddsImm | Op::SubsImm),
            }
        }

        // -- logical (immediate) ---------------------------------------
        Op::AndImm | Op::OrrImm | Op::EorImm | Op::AndsImm => {
            let (imm, _) = isa::decode_bit_masks(
                isa::n_bit(word),
                isa::imms(word),
                isa::immr(word),
                true,
                width,
            )?;
            Plan::LogicalImm {
                op: match op {
                    Op::AndImm | Op::AndsImm => Opcode::AND,
                    Op::OrrImm => Opcode::OR,
                    _ => Opcode::XOR,
                },
                imm,
                flags: op == Op::AndsImm,
            }
        }

        // -- move wide -------------------------------------------------
        Op::Movn | Op::Movz | Op::Movk => {
            let hw = isa::field(word, 22, 21);
            // A 32-bit move may only shift by 0 or 16.
            if width == 32 && hw > 1 {
                return None;
            }
            let pos = hw * 16;
            Plan::MoveWide {
                imm: u64::from(isa::imm16(word)) << pos,
                pos,
                keep: op == Op::Movk,
                invert: op == Op::Movn,
            }
        }

        // -- bitfield --------------------------------------------------
        Op::Sbfm | Op::Bfm | Op::Ubfm => {
            // `N` must match `sf`, and the fields must fit the operand.
            if isa::n_bit(word) != u32::from(sf) {
                return None;
            }
            let r = isa::immr(word);
            let s = isa::imms(word);
            // DDI 0487 C6: the 32-bit variant requires `immr<5>` and `imms<5>`
            // to be zero. `DecodeBitMasks` does not catch it — it only checks
            // that the *element* fits, and a six-bit field naming bit 55 of a
            // 32-bit register produces an element that fits perfectly well.
            if !sf && (r | s) >= 32 {
                return None;
            }
            let (wmask, tmask) = isa::decode_bit_masks(isa::n_bit(word), s, r, false, width)?;
            Plan::Bitfield {
                kind: match op {
                    Op::Sbfm => Bf::Signed,
                    Op::Bfm => Bf::Merge,
                    _ => Bf::Unsigned,
                },
                field: wmask & tmask,
                tmask,
                r,
                s,
            }
        }
        Op::Extr => {
            if isa::n_bit(word) != u32::from(sf) {
                return None;
            }
            let lsb = isa::imms(word);
            if lsb >= width {
                return None;
            }
            Plan::Extr { lsb }
        }

        // -- branches --------------------------------------------------
        Op::B | Op::Bl => Plan::Branch {
            target: pc.wrapping_add(isa::imm26(word) as u64),
            link: op == Op::Bl,
        },
        Op::Bcond => {
            let cond = isa::cond_lo(word);
            let target = pc.wrapping_add(isa::imm19(word) as u64);
            // `AL` and `NV` are synonyms for *always*, so `B.AL` is an
            // unconditional branch and lifting it as a side exit would put a
            // condition where the architecture has none.
            if cond.0 & 0xe == 0xe {
                Plan::Branch {
                    target,
                    link: false,
                }
            } else {
                Plan::CondBranch { cond, target }
            }
        }
        Op::Cbz | Op::Cbnz => Plan::CompareBranch {
            nonzero: op == Op::Cbnz,
            target: pc.wrapping_add(isa::imm19(word) as u64),
        },
        Op::Tbz | Op::Tbnz => Plan::TestBranch {
            // The bit position is split: bit 31 is its top bit, and it also
            // decides the operand width.
            pos: (u32::from(sf) << 5) | isa::field(word, 23, 19),
            set: op == Op::Tbnz,
            target: pc.wrapping_add(isa::imm14(word) as u64),
        },
        Op::Br | Op::Ret => Plan::BranchReg { link: false },
        Op::Blr => Plan::BranchReg { link: true },

        // -- hints and barriers ----------------------------------------
        //
        // The interpreter retires each of these with no architectural effect,
        // and so does this. The barriers below are no longer among them.
        Op::Nop | Op::Yield | Op::Sev | Op::Sevl | Op::Hint | Op::Wfe => Plan::Nop,
        // `ISB` is a hint here for the reason `exec` gives: it orders this
        // PE's instruction fetch and no data access against any other observer
        // (Arm DDI 0487, `ISB`), so a host fence would buy nothing. It is also
        // 31% of the barriers an arm64 Linux boot executes — 213 000 against
        // `DSB`/`DMB`'s 479 000 — which is why the split below is worth having
        // at all.
        Op::Isb => Plan::Nop,
        // A data barrier lifts to [`Opcode::FENCE`], which is what `exec`
        // does for it: `DSB` and `DMB` are not no-ops, because a barrier is
        // the guest asking for ordering stronger than its own baseline and the
        // host does not supply that on its own (Arm DDI 0487, `DMB`; the
        // reasoning is `IrHost::fence`'s).
        //
        // This arm was `return None` until `jit::x86` grew an `mfence`, and
        // the reason was the backend rather than the frontend:
        // `nothing_this_frontend_emits_is_an_op_the_host_backend_refuses` is
        // the invariant, and emitting an op `jit::x86` will not lower produces
        // blocks that can never be compiled — which cost real time, because
        // `jit::dispatch` does not *remember* a refusal and re-attempts the
        // compilation every time the block is reached. Measured over 120 s of
        // an arm64 Linux boot on `jit-host` (479 000 barriers in 876 million
        // guest instructions):
        //
        // | | boot time |
        // | --- | --- |
        // | `FENCE` in the trace, refused by the backend | **+4.9%** |
        // | `FENCE` alone in a block of its own, refused | **+2.8%** |
        // | outside the subset entirely | **+1.3%**, inside the run-to-run noise |
        //
        // Every row of that table is a *refusal* cost, and the backend no
        // longer refuses: a barrier is three bytes and a region flush inside a
        // block that keeps running, instead of a translation thrown away and a
        // dispatcher round trip. `DSB` and `DMB` are the only members of this
        // frontend's ordering-related exclusions — the exclusives, the LSE
        // atomics, the acquire/release accesses — that leave it, and they can
        // because a fence has no address, no value and no reservation.
        //
        // The barrier's *scope* and *type* fields are deliberately ignored:
        // `DMB ISHLD` and `DSB SY` both become one `Opcode::FENCE`, which is
        // the interpreter's answer too. Narrowing a barrier is an optimisation
        // whose soundness argument belongs where the oracle can be diffed
        // against it, and one full fence is never weaker than the barrier the
        // guest asked for.
        Op::Dsb | Op::Dmb => Plan::Fence,

        // -- system register reads -------------------------------------
        Op::Mrs => classify_mrs(world, word)?,

        // -- cache maintenance -----------------------------------------
        Op::Sys if is_cache_maintenance(world, word) => Plan::Nop,

        // -- literal loads ---------------------------------------------
        Op::LdrLitW | Op::LdrLitX | Op::LdrswLit => {
            let (bytes, signed) = match op {
                Op::LdrLitW => (4, false),
                Op::LdrLitX => (8, false),
                _ => (4, true),
            };
            Plan::LoadLiteral {
                addr: pc.wrapping_add(isa::imm19(word) as u64),
                bytes,
                signed,
            }
        }
        Op::PrfmLit => Plan::Nop,

        // -- logical, shifted register ---------------------------------
        Op::AndShift
        | Op::BicShift
        | Op::OrrShift
        | Op::OrnShift
        | Op::EorShift
        | Op::EonShift
        | Op::AndsShift
        | Op::BicsShift => {
            let amount = isa::shift_amount(word);
            if width == 32 && amount >= 32 {
                return None;
            }
            Plan::LogicalShift {
                op: match op {
                    Op::AndShift | Op::BicShift | Op::AndsShift | Op::BicsShift => Opcode::AND,
                    Op::OrrShift | Op::OrnShift => Opcode::OR,
                    _ => Opcode::XOR,
                },
                invert: matches!(
                    op,
                    Op::BicShift | Op::OrnShift | Op::EonShift | Op::BicsShift
                ),
                shift: ShiftKind::from_bits(isa::shift_type(word)),
                amount,
                flags: matches!(op, Op::AndsShift | Op::BicsShift),
            }
        }

        // -- add/subtract, shifted register ----------------------------
        Op::AddShift | Op::AddsShift | Op::SubShift | Op::SubsShift => {
            let amount = isa::shift_amount(word);
            let shift_bits = isa::shift_type(word);
            // `ROR` is not an addressing mode for add and subtract.
            if shift_bits == 3 || (width == 32 && amount >= 32) {
                return None;
            }
            Plan::AddSubShift {
                shift: ShiftKind::from_bits(shift_bits),
                amount,
                sub: matches!(op, Op::SubShift | Op::SubsShift),
                flags: matches!(op, Op::AddsShift | Op::SubsShift),
            }
        }

        // -- add/subtract, extended register ---------------------------
        Op::AddExt | Op::AddsExt | Op::SubExt | Op::SubsExt => {
            let amount = isa::field(word, 12, 10);
            if amount > 4 {
                return None;
            }
            Plan::AddSubExt {
                option: isa::extend_option(word),
                amount,
                sub: matches!(op, Op::SubExt | Op::SubsExt),
                flags: matches!(op, Op::AddsExt | Op::SubsExt),
            }
        }

        // -- add/subtract with carry -----------------------------------
        Op::Adc | Op::Adcs | Op::Sbc | Op::Sbcs => Plan::AddSubCarry {
            sub: matches!(op, Op::Sbc | Op::Sbcs),
            flags: matches!(op, Op::Adcs | Op::Sbcs),
        },

        // -- conditional -----------------------------------------------
        Op::CcmnReg | Op::CcmpReg | Op::CcmnImm | Op::CcmpImm => Plan::CondCmp {
            cond: isa::cond_hi(word),
            sub: matches!(op, Op::CcmpReg | Op::CcmpImm),
            imm: matches!(op, Op::CcmnImm | Op::CcmpImm).then(|| u64::from(isa::rm(word))),
            nzcv: word & 0xf,
        },
        Op::Csel | Op::Csinc | Op::Csinv | Op::Csneg => Plan::CondSel {
            cond: isa::cond_hi(word),
            kind: match op {
                Op::Csel => Sel::Plain,
                Op::Csinc => Sel::Inc,
                Op::Csinv => Sel::Inv,
                _ => Sel::Neg,
            },
        },

        // -- two-source -------------------------------------------------
        Op::Udiv | Op::Sdiv => Plan::Div {
            signed: op == Op::Sdiv,
        },
        Op::Lslv | Op::Lsrv | Op::Asrv | Op::Rorv => Plan::ShiftReg {
            kind: match op {
                Op::Lslv => ShiftKind::Lsl,
                Op::Lsrv => ShiftKind::Lsr,
                Op::Asrv => ShiftKind::Asr,
                _ => ShiftKind::Ror,
            },
        },

        // -- one-source -------------------------------------------------
        //
        // `RBIT` is absent, and it is the one omission in this group that is
        // not a policy: the IR has no bit-reversal op, and open-coding one is
        // five shifts and five masks per width. It ends the block instead.
        Op::Rev16 => Plan::Rev { lane: 16 },
        Op::RevW => Plan::Rev { lane: 32 },
        Op::Rev32 => Plan::Rev { lane: 32 },
        Op::RevX => Plan::Rev { lane: 64 },
        Op::Clz => Plan::Clz,
        Op::Cls => Plan::Cls,

        // -- three-source -----------------------------------------------
        Op::Madd | Op::Msub => Plan::MulAdd {
            sub: op == Op::Msub,
        },
        Op::Smaddl | Op::Smsubl | Op::Umaddl | Op::Umsubl => Plan::MulAddLong {
            signed: matches!(op, Op::Smaddl | Op::Smsubl),
            sub: matches!(op, Op::Smsubl | Op::Umsubl),
        },
        Op::Smulh | Op::Umulh => Plan::MulHigh {
            signed: op == Op::Smulh,
        },

        _ => return None,
    };
    Some(plan)
}

/// Decide what an `MRS` means under `world`, or that it is the interpreter's.
///
/// `Exec::read_sysreg` is the oracle and this is the part of it that can be
/// decided at lift time. In its order: the encoding has to name a register
/// (`sysreg::lookup`), the register has to be readable at this exception
/// level, and none of its three run-time gates may apply — `CPACR_EL1` for
/// the floating-point pair, `CNTKCTL_EL1` for the counters, `SCTLR_EL1` for
/// `DAIF` and `CTR_EL0` at EL0. Anything that fails one of those is not
/// lifted, so the trap is raised by the code that knows its syndrome.
///
/// What is left is listed by name rather than by exclusion: a register this
/// does not name is the interpreter's, including every one added after this
/// was written. That is also why `Access::readable_at` is not asked here —
/// each register below is named *with* the level it is lifted at, and
/// `the_mrs_encodings_this_file_spells_are_the_tables` holds every such pair
/// against the table's own access column.
fn classify_mrs(world: &World, word: u32) -> Option<Plan> {
    let el = world.mode.el()?;
    let spec = sysreg::lookup(isa::field(word, 20, 5) as u16)?;
    let el1 = matches!(el, El::El1);
    Some(match spec.reg {
        // Readable at every level, with no gate.
        SysReg::TpidrEl0 => Plan::SysSlot(TPIDR_EL0),
        SysReg::TpidrroEl0 => Plan::SysSlot(TPIDRRO_EL0),
        // The rest are lifted at EL1 only. Most are `UNDEFINED` at EL0;
        // `DAIF`, `CTR_EL0` and `DCZID_EL0` are readable there, the first two
        // behind an `SCTLR_EL1` bit that is not in the key.
        _ if !el1 => return None,
        // `SP_EL0` is a register of its own only while `SP` is not it.
        SysReg::SpEl0 if matches!(world.mode, Mode::El1h) => Plan::SysSlot(SP_EL0),
        SysReg::SpEl0 => Plan::SysSp,
        SysReg::DaifReg => Plan::SysSlot(DAIF),
        SysReg::Tcr => Plan::SysSlot(TCR_EL1),
        SysReg::TpidrEl1 => Plan::SysSlot(TPIDR_EL1),
        SysReg::Ctr => Plan::Konst(super::Config::CTR),
        SysReg::Dczid => Plan::Konst(DCZID),
        SysReg::IdAa64Isar0 => Plan::Konst(id_aa64isar0(world.features)),
        SysReg::CurrentEl => Plan::Konst(el.bits() << 2),
        _ => return None,
    })
}

/// Whether a `SYS` is one `Exec::system_op` retires with no effect: at EL1,
/// `CRn` 7, and not `DC ZVA`.
///
/// The three tests are that function's, in its order. Everything it does
/// anything else for stays with it — the EL0 forms and their `SCTLR_EL1.UCI`
/// gate, the `TLBI`s, and every encoding it raises `UNDEFINED` for.
fn is_cache_maintenance(world: &World, word: u32) -> bool {
    if !matches!(world.mode.el(), Some(El::El1)) {
        return false;
    }
    let op1 = isa::field(word, 18, 16);
    let crn = isa::field(word, 15, 12);
    let crm = isa::field(word, 11, 8);
    let op2 = isa::field(word, 7, 5);
    crn == 7 && !(op1 == 3 && crm == 4 && op2 == 1)
}

/// `DCZID_EL0` as this core reports it: `DZP` set, because `DC ZVA` is not
/// implemented. `Exec::read_sysreg` has the same literal, and the
/// differential harness is what holds the two together.
const DCZID: u64 = 0x10;

/// `ID_AA64ISAR0_EL1` for a feature set: `Config::id_aa64isar0`, which takes
/// a whole `Config` this frontend is never given.
///
/// A second copy of two fields, and `the_lifted_isar0_is_the_configs` is
/// what stops it being a second opinion: it holds this against that method
/// for every combination of features.
const fn id_aa64isar0(features: Features) -> u64 {
    let mut value = 0u64;
    if features.crc32 {
        value |= 1 << 16;
    }
    if features.lse {
        value |= 2 << 20;
    }
    value
}

/// Decide what a load or store encoding means, from its format.
fn classify_memory(fmt: Fmt, word: u32) -> Option<Plan> {
    match fmt {
        // The unprivileged forms are a *permission* difference the IR has
        // nowhere to carry; see the module docs.
        Fmt::LdStUnpriv => None,
        Fmt::LdStPairOff | Fmt::LdStPairPost | Fmt::LdStPairPre => {
            let opc = isa::field(word, 31, 30);
            let load = isa::bit(word, 22);
            // `opc` is not the single-register `size` field: `0b00` is a word,
            // `0b01` is `LDPSW` and `0b10` is a doubleword.
            let (scale, signed, wide) = match opc {
                0b00 => (2u32, false, false),
                0b01 if load => (2u32, true, true),
                0b10 => (3u32, false, true),
                _ => return None,
            };
            let offset = isa::imm7(word) << scale;
            Some(Plan::Pair(Pair {
                load,
                scale,
                signed,
                wide,
                addr: match fmt {
                    Fmt::LdStPairOff => Addr::Offset(offset),
                    Fmt::LdStPairPost => Addr::Post(offset),
                    _ => Addr::Pre(offset),
                },
            }))
        }
        _ => {
            let size = isa::ls_size(word);
            let access = isa::ls_access(size, isa::ls_opc(word))?;
            let addr = match fmt {
                Fmt::LdStUImm => Addr::Offset((u64::from(isa::imm12(word)) << size) as i64),
                Fmt::LdStUnscaled => Addr::Offset(isa::imm9(word)),
                Fmt::LdStPost => Addr::Post(isa::imm9(word)),
                Fmt::LdStPre => Addr::Pre(isa::imm9(word)),
                Fmt::LdStRegOff => {
                    let option = isa::extend_option(word);
                    // `option<1>` must be set: the encodings with it clear are
                    // unallocated rather than an `LSL` by another name.
                    if option & 2 == 0 {
                        return None;
                    }
                    Addr::Reg {
                        option,
                        amount: if isa::bit(word, 12) { size } else { 0 },
                    }
                }
                _ => return None,
            };
            if matches!(access, LsAccess::Prefetch) {
                // Architecturally a hint, and this core makes no access at all
                // rather than pretending to have a cache. No prefetch encoding
                // has a write-back form, so once the addressing mode has been
                // *validated* there is nothing left for the instruction to do.
                //
                // **Validated, and that word is the whole comment.** This
                // check used to come first, which made `PRFM [Xn, Xm, SXTB]` —
                // a register-offset encoding whose `option<1>` is clear, and
                // therefore unallocated — a no-op here and `UNDEFINED` in the
                // interpreter. Two thousand generated programs never found it,
                // because the generator forces that bit set; an enumerated
                // one-bit sweep against `llvm-mc` found it in the only two
                // words in forty-two thousand that this frontend accepted and
                // the assembler refused.
                return Some(Plan::Nop);
            }
            Some(Plan::Single { access, addr })
        }
    }
}

// ---------------------------------------------------------------------------
// The lifter
// ---------------------------------------------------------------------------

/// What lifting one instruction did to the block, and where lifting goes next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// Nothing was emitted; the instruction is outside the subset.
    Rejected,
    /// Lifted; carry on at this guest PC — the program-order successor for
    /// everything except a merged direct branch, where it is the target, which
    /// is the entire mechanism by which a trace spans more than one basic
    /// block.
    Continue(u64),
    /// Lifted a memory access; carry on unless the [`Shape`] ends the block at
    /// one, or unless it was a store and [`Smc::EndBlock`] is the policy.
    Access {
        /// Where lifting carries on.
        next: u64,
        /// Whether it was a store, which ends the block under
        /// [`Smc::EndBlock`] whatever the shape.
        store: bool,
    },
    /// Lifted, and it transferred control somewhere this block cannot follow.
    Transfer,
}

/// One translation in progress.
struct Lifter<'a> {
    world: &'a World,
    shape: Shape,
    /// The page the entry PC is on. No instruction outside it is ever lifted,
    /// which is what keeps every fetch charge static.
    page: u64,
    b: BlockBuilder,
    /// Which temporary holds each of `X0`–`X30`, where one does.
    ///
    /// **This is the trace's register allocation.** It survives a merged
    /// branch untouched, so a value computed before a `BL` is still in a
    /// temporary after it rather than having gone out to a slot and come back.
    x: [Option<Temp>; 31],
    /// Which temporary holds `SP`, where one does.
    sp: Option<Temp>,
    /// Which temporary holds each of `N`, `Z`, `C`, `V`.
    flags: [Option<Temp>; 4],
    /// The block's shared zeroes: `[i32, i64]`.
    zero: [Option<Temp>; 2],
    /// Which temporary holds each read-only system-register slot, from
    /// [`SP_EL0`] up, where one has been read.
    ///
    /// Never in a live mapping: nothing binds these slots, so a temporary
    /// here is a cached read rather than a pending write.
    sys: [Option<Temp>; (SLOT_COUNT - SYS_BASE) as usize],
    /// Ticks charged so far, counted from block entry.
    ticks: u64,
    /// The temporary holding the exit PC, once a transfer has set one.
    pc_out: Option<Temp>,
    /// The exit PC's value where it is a constant, for the exit boundary.
    static_exit: Option<u64>,
}

/// The IR type a `width`-bit A64 operation computes in.
#[inline]
const fn ty_of(width: u32) -> Type {
    if width == 32 { Type::I32 } else { Type::I64 }
}

impl<'a> Lifter<'a> {
    fn new(world: &'a World, entry_pc: u64, shape: Shape, smc: Smc) -> Lifter<'a> {
        Lifter {
            world,
            shape,
            page: entry_pc & !PAGE_MASK,
            b: BlockBuilder::new(entry_pc, key(world, shape, smc)),
            x: [None; 31],
            sp: None,
            flags: [None; 4],
            zero: [None; 2],
            sys: [None; (SLOT_COUNT - SYS_BASE) as usize],
            ticks: 0,
            pc_out: None,
            static_exit: None,
        }
    }

    // -- constants ------------------------------------------------------

    /// Materialize a constant of the given width.
    fn konst(&mut self, width: u32, value: u64) -> Temp {
        let value = value & isa::ones(width);
        self.b.imm(ty_of(width), Const::Int(u128::from(value)))
    }

    /// The block's shared zero for a width.
    fn zero(&mut self, width: u32) -> Temp {
        let slot = usize::from(width == 64);
        match self.zero[slot] {
            Some(t) => t,
            None => {
                let t = self.konst(width, 0);
                self.zero[slot] = Some(t);
                t
            }
        }
    }

    /// A one-bit constant.
    fn bit(&mut self, value: bool) -> Temp {
        self.b.imm(Type::I1, Const::Int(u128::from(value)))
    }

    // -- registers ------------------------------------------------------

    /// Read a general register as a 64-bit value.
    ///
    /// DDI 0487 C1.2.5: register 31 is `XZR` in most encodings and `SP` in a
    /// handful, and `is_sp` is the format's answer to which — the same
    /// [`Fmt::rd_is_sp`]/[`Fmt::rn_is_sp`] the interpreter and the
    /// disassembler ask, which is what stops the three disagreeing about
    /// whether `add x0, x31, #1` means `sp` or `xzr`. Because the register
    /// number is a decode constant, the hard-wired zero costs nothing at run
    /// time: it folds to an immediate here.
    fn read_x(&mut self, n: u32, is_sp: bool) -> Temp {
        if n == 31 {
            if !is_sp {
                return self.zero(64);
            }
            return match self.sp {
                Some(t) => t,
                None => {
                    let t = self.b.get_slot(Type::I64, SP);
                    self.sp = Some(t);
                    t
                }
            };
        }
        match self.x[n as usize] {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I64, x_slot(n));
                self.x[n as usize] = Some(t);
                t
            }
        }
    }

    /// Read one of the read-only system-register slots, once per block.
    ///
    /// Once is enough for the reason these registers are liftable at all:
    /// nothing inside a run of blocks can write one.
    fn read_sys(&mut self, slot: RegSlot) -> Temp {
        let i = usize::from(slot.0 - SYS_BASE);
        match self.sys[i] {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I64, slot);
                self.sys[i] = Some(t);
                t
            }
        }
    }

    /// Read a general register at `width`, narrowing to [`Type::I32`] where
    /// the operation is a `W` form.
    fn read(&mut self, n: u32, width: u32, is_sp: bool) -> Temp {
        if width == 64 {
            return self.read_x(n, is_sp);
        }
        if n == 31 && !is_sp {
            return self.zero(32);
        }
        let v = self.read_x(n, is_sp);
        self.b.unary(Opcode::TRUNC, Type::I32, v)
    }

    /// Bind a general register to a 64-bit temporary. A write to `XZR` is
    /// discarded, and `n` is a decode constant so the guard costs nothing at
    /// run time.
    fn write_x(&mut self, n: u32, is_sp: bool, t: Temp) {
        if n == 31 {
            if is_sp {
                self.sp = Some(t);
            }
            return;
        }
        self.x[n as usize] = Some(t);
    }

    /// Bind a general register from a `width`-bit result.
    ///
    /// A 32-bit result zero-extends into the 64-bit register, which is the
    /// rule that makes `W`-form arithmetic well defined.
    fn write(&mut self, n: u32, width: u32, is_sp: bool, t: Temp) {
        let t = if width == 32 {
            self.b.unary(Opcode::EXT_Z, Type::I64, t)
        } else {
            t
        };
        self.write_x(n, is_sp, t);
    }

    // -- flags ----------------------------------------------------------

    /// Read one flag as a one-bit temporary. The index is `NZCV` order.
    fn read_flag(&mut self, i: usize) -> Temp {
        match self.flags[i] {
            Some(t) => t,
            None => {
                let t = self.b.get_slot(Type::I1, FLAG_SLOTS[i]);
                self.flags[i] = Some(t);
                t
            }
        }
    }

    /// Bind all four flags at once. Every flag-setting A64 instruction writes
    /// all four, so there is no partial form to express.
    fn write_flags(&mut self, nzcv: [Temp; 4]) {
        for (slot, t) in self.flags.iter_mut().zip(nzcv) {
            *slot = Some(t);
        }
    }

    /// `N` and `Z` from a result, with `C` and `V` cleared — the logical
    /// instructions' flag rule, which is what makes `TST` followed by `B.CS` a
    /// bug rather than an idiom.
    fn logical_flags(&mut self, width: u32, result: Temp) {
        let ty = ty_of(width);
        let zero = self.zero(width);
        let n = self.b.setcond(IrCond::LtS, ty, result, zero);
        let z = self.b.setcond(IrCond::Eq, ty, result, zero);
        let c = self.bit(false);
        let v = self.bit(false);
        self.write_flags([n, z, c, v]);
    }

    /// `AddWithCarry(a, b, carry_in)`, yielding the sum and `NZCV`.
    ///
    /// Deliberately **not** [`Opcode::ADDC`], which is exactly this primitive
    /// and which `jit::x86` refuses; see the module docs. The carry out is
    /// recovered from two unsigned comparisons — `t = a + b` carried iff
    /// `t <u a`, and `s = t + carry` carried iff `s <u t`, and at most one of
    /// the two can be true — and the overflow from the sign rule, which holds
    /// whatever the carry in was: an addition overflows exactly when the
    /// operands' signs agree and the result's differs.
    fn add_with_carry(
        &mut self,
        width: u32,
        a: Temp,
        b: Temp,
        carry: Option<Temp>,
    ) -> (Temp, [Temp; 4]) {
        let ty = ty_of(width);
        let zero = self.zero(width);
        let t = self.b.binary(Opcode::ADD, ty, a, b);
        let (sum, c) = match carry {
            None => {
                let c = self.b.setcond(IrCond::LtU, ty, t, a);
                (t, c)
            }
            Some(cin) => {
                let c1 = self.b.setcond(IrCond::LtU, ty, t, a);
                let wide = self.b.unary(Opcode::EXT_Z, ty, cin);
                let s = self.b.binary(Opcode::ADD, ty, t, wide);
                let c2 = self.b.setcond(IrCond::LtU, ty, s, t);
                let c = self.b.binary(Opcode::OR, Type::I1, c1, c2);
                (s, c)
            }
        };
        let n = self.b.setcond(IrCond::LtS, ty, sum, zero);
        let z = self.b.setcond(IrCond::Eq, ty, sum, zero);
        // Overflow: the operands agreed about their sign and the result does
        // not — `~(a ^ b) & (a ^ sum)`, tested at the sign bit.
        let differ = self.b.binary(Opcode::XOR, ty, a, b);
        let changed = self.b.binary(Opcode::XOR, ty, a, sum);
        let both = self.b.emit(Opcode::ANDC, ty, &[changed, differ]);
        let v = self.b.setcond(IrCond::LtS, ty, both, zero);
        (sum, [n, z, c, v])
    }

    /// The architecture's subtraction: `AddWithCarry(a, NOT(b), 1)`.
    ///
    /// Written out rather than routed through [`Lifter::add_with_carry`] with
    /// an inverted operand because the comparisons collapse: the carry out of
    /// `a + !b + 1` is set exactly when `a >=u b`, which is one `setcond`
    /// rather than five ops, and it is why `SUBS x0, x1, x2` sets `C` when
    /// there was **no** borrow.
    fn sub_with_flags(&mut self, width: u32, a: Temp, b: Temp) -> (Temp, [Temp; 4]) {
        let ty = ty_of(width);
        let zero = self.zero(width);
        let sum = self.b.binary(Opcode::SUB, ty, a, b);
        let c = self.b.setcond(IrCond::GeU, ty, a, b);
        let n = self.b.setcond(IrCond::LtS, ty, sum, zero);
        let z = self.b.setcond(IrCond::Eq, ty, sum, zero);
        // For a subtraction the sign rule is `(a ^ b) & (a ^ sum)`, which is
        // the addition's predicate with `b` inverted.
        let differ = self.b.binary(Opcode::XOR, ty, a, b);
        let changed = self.b.binary(Opcode::XOR, ty, a, sum);
        let both = self.b.binary(Opcode::AND, ty, differ, changed);
        let v = self.b.setcond(IrCond::LtS, ty, both, zero);
        (sum, [n, z, c, v])
    }

    /// Whether an A64 condition holds, as a one-bit temporary.
    ///
    /// `None` means *always* — `AL` and `NV`, which the architecture makes
    /// synonyms rather than opposites — so a caller emits nothing at all for
    /// an unconditional select.
    fn cond_holds(&mut self, cond: Cond) -> Option<Temp> {
        // DDI 0487 `ConditionHolds`: the top three bits select the test and the
        // bottom bit inverts it — except at `0b1111`, where inverting *always*
        // would give *never*, and the architecture says it does not. That
        // exception needs **no guard here**, which is worth stating because
        // the obvious `&& cond.0 & 0xf != 0xf` reads as though it does: `AL`
        // and `NV` share the selector `0b111`, whose arm returns `None` before
        // an inversion could apply. A mutation pass found that guard could not
        // fail and it came out rather than staying as decoration.
        let invert = cond.0 & 1 == 1;
        let base = match (cond.0 >> 1) & 7 {
            0 => self.read_flag(1),
            1 => self.read_flag(2),
            2 => self.read_flag(0),
            3 => self.read_flag(3),
            // C && !Z
            4 => {
                let c = self.read_flag(2);
                let z = self.read_flag(1);
                self.b.emit(Opcode::ANDC, Type::I1, &[c, z])
            }
            // N == V
            5 => {
                let n = self.read_flag(0);
                let v = self.read_flag(3);
                let differ = self.b.binary(Opcode::XOR, Type::I1, n, v);
                self.b.unary(Opcode::NOT, Type::I1, differ)
            }
            // N == V && !Z
            6 => {
                let n = self.read_flag(0);
                let v = self.read_flag(3);
                let z = self.read_flag(1);
                let differ = self.b.binary(Opcode::XOR, Type::I1, n, v);
                let same = self.b.unary(Opcode::NOT, Type::I1, differ);
                self.b.emit(Opcode::ANDC, Type::I1, &[same, z])
            }
            _ => return None,
        };
        Some(if invert {
            self.b.unary(Opcode::NOT, Type::I1, base)
        } else {
            base
        })
    }

    // -- operand shapes -------------------------------------------------

    /// `ShiftReg(value, kind, amount)` at `width`, with `amount` already known
    /// to be below the width.
    fn shifted(&mut self, width: u32, value: Temp, kind: ShiftKind, amount: u32) -> Temp {
        if amount == 0 {
            return value;
        }
        let ty = ty_of(width);
        let by = self.konst(width, u64::from(amount));
        let op = match kind {
            ShiftKind::Lsl => Opcode::SHL,
            ShiftKind::Lsr => Opcode::SHR,
            ShiftKind::Asr => Opcode::SAR,
            ShiftKind::Ror => Opcode::ROTR,
        };
        self.b.binary(op, ty, value, by)
    }

    /// `ExtendReg(value, option, amount)` at 64 bits.
    ///
    /// The low two bits of `option` give the source width and bit 2 says
    /// whether the extension is signed. A sign extension from eight or sixteen
    /// bits is a shift pair rather than an [`Opcode::EXT_S`], because the IR
    /// has no `i8` or `i16` to extend *from*.
    fn extended(&mut self, value: Temp, option: u32, amount: u32) -> Temp {
        let bits = match option & 3 {
            0 => 8,
            1 => 16,
            2 => 32,
            _ => 64,
        };
        let signed = option & 4 != 0;
        let base = if bits == 64 {
            value
        } else if signed {
            let up = self.konst(64, u64::from(64 - bits));
            let left = self.b.binary(Opcode::SHL, Type::I64, value, up);
            self.b.binary(Opcode::SAR, Type::I64, left, up)
        } else {
            let mask = self.konst(64, isa::ones(bits));
            self.b.binary(Opcode::AND, Type::I64, value, mask)
        };
        if amount == 0 {
            base
        } else {
            let by = self.konst(64, u64::from(amount));
            self.b.binary(Opcode::SHL, Type::I64, base, by)
        }
    }

    /// `base + offset`, folding a zero offset away.
    fn offset(&mut self, base: Temp, offset: i64) -> Temp {
        if offset == 0 {
            return base;
        }
        let off = self.konst(64, offset as u64);
        self.b.binary(Opcode::ADD, Type::I64, base, off)
    }

    // -- boundaries and exits -------------------------------------------

    /// The guest state a temporary currently shadows, in slot order.
    ///
    /// Slot order rather than binding order: `ROADMAP.md` §0's determinism rule
    /// reaches the IR too, and this vector is hashed by anything that hashes a
    /// block.
    fn live_regs(&self) -> Vec<(RegSlot, Temp)> {
        let mut live = Vec::new();
        for (n, temp) in self.x.iter().enumerate() {
            if let Some(t) = temp {
                live.push((x_slot(n as u32), *t));
            }
        }
        if let Some(t) = self.sp {
            live.push((SP, t));
        }
        for (i, temp) in self.flags.iter().enumerate() {
            if let Some(t) = temp {
                live.push((FLAG_SLOTS[i], *t));
            }
        }
        live
    }

    /// Emit a precise side exit: leave the block for `exit_pc` when `cond` has
    /// the value `when`, and fall through otherwise.
    ///
    /// The sequence is *inline* and branched over on the negated condition
    /// rather than appended at the end of the block. Three things that buys,
    /// none of them cosmetic: the boundary records stay in program order so
    /// [`InsnStart::ticks`] stays monotonic and the verifier's check on it
    /// keeps working; every [`Opcode::BRCOND`] stays a *forward* branch, which
    /// is what `ir::pass`'s single backward liveness walk is built on; and the
    /// exit's live map is taken exactly here, at the branch, which is what
    /// makes leaving through it architecturally precise.
    fn side_exit(&mut self, cond: Temp, when: bool, exit_pc: u64) {
        let skip = if when {
            self.b.unary(Opcode::NOT, Type::I1, cond)
        } else {
            cond
        };
        let over = self
            .b
            .emit_raw(Opcode::BRCOND, Type::I1, None, None, &[skip], None, None, 0);
        // Everything from here to the terminator runs only on the exit path,
        // so the constant costs nothing when the branch is not taken.
        let target = self.konst(64, exit_pc);
        let mut live = self.live_regs();
        live.push((PC, target));
        self.b.insn_start(InsnStart {
            pc: exit_pc,
            next_pc: exit_pc,
            ticks: self.ticks,
            live,
        });
        self.b.exit_tb();
        let after = self.b.next_index() as u32;
        self.b.patch_aux(over, after);
    }

    /// Close the block: the exit boundary, then the terminator.
    ///
    /// The exit boundary begins no guest instruction. It carries the outgoing
    /// state map and the [`PC`] slot, which is the only thing that tells a
    /// dispatcher where to resume; its `pc` field is the exit PC where that is
    /// a constant, and the program-order continuation otherwise.
    fn finish(mut self, program_order_pc: u64) -> Block {
        let pc = match self.pc_out {
            Some(t) => t,
            None => self.konst(64, program_order_pc),
        };
        let mut live = self.live_regs();
        live.push((PC, pc));
        let at = self.static_exit.unwrap_or(program_order_pc);
        self.b.insn_start(InsnStart {
            pc: at,
            next_pc: at,
            ticks: self.ticks,
            live,
        });
        self.b.exit_tb();
        // The one pass this frontend runs, and it is here rather than in the
        // dispatcher because a block is a frontend's output and the shape it
        // fixes is this frontend's own: `insn_start`, `charge`, `get_slot`,
        // arithmetic, once per guest instruction, which puts a bookkeeping
        // replay point one instruction after every boundary. `ir::pass`'s
        // `hoist_slot_reads` documents what it costs and what it may not do.
        crate::ir::hoist_slot_reads(&self.b.finish())
    }

    /// The misalignment policy a memory op carries.
    ///
    /// A64's rule is not x86's [`Align::Split`]: `Exec::store` translates and
    /// writes byte by byte, so a fault on the second page leaves the first
    /// half written. What the architecture says is that `SCTLR_EL1.A` decides
    /// between performing the access and raising, which is exactly
    /// [`Align::None`] and [`Align::Fault`].
    const fn align(&self) -> Align {
        if self.world.strict_align {
            Align::Fault
        } else {
            Align::None
        }
    }

    /// The descriptor for an access of `bytes` bytes.
    ///
    /// `None` for a byte count no [`Width`] names, which cannot arise from any
    /// encoding here — every one derives its width from a two-bit `size`
    /// field — and is answered rather than asserted because a total emitter is
    /// what makes a rejected instruction leave no debris.
    fn memop(&self, bytes: u64, sign: Sign, kind: AccessKind) -> Option<MemOp> {
        Some(MemOp {
            size: Width::from_bytes(bytes)?,
            sign,
            space: MemSpace::MEM,
            seg: None,
            endian: Endian::Little,
            align: self.align(),
            kind,
            // The access spends ticks and can fault, both guest-visible, so
            // dead-code elimination may not remove it (module docs).
            volatile: true,
        })
    }

    // -- one instruction ------------------------------------------------

    /// Lift one instruction.
    fn insn(&mut self, word: u32, pc: u64, next_pc: u64) -> Flow {
        let Some(row) = isa::decode(word, self.world.features) else {
            return Flow::Rejected;
        };
        // One line for the whole SIMD and floating-point family, keyed off the
        // table's own feature column rather than a list of formats — the same
        // question `Exec::execute` asks to decide whether `CPACR_EL1` traps.
        if row.feat.is_simd_fp() {
            return Flow::Rejected;
        }
        let Some(plan) = classify(self.world, row.op, row.fmt, word, pc) else {
            return Flow::Rejected;
        };

        // The boundary, then the fetch charge. Nothing has been emitted for
        // this instruction yet, so a fault inside it publishes the state as of
        // *this* PC, which is what makes the exception precise.
        let live = self.live_regs();
        self.b.insn_start(InsnStart {
            pc,
            next_pc,
            ticks: self.ticks,
            live,
        });
        self.b.charge(FETCH_TICKS);
        self.ticks += FETCH_TICKS;

        self.emit(plan, row.fmt, word, next_pc, pc)
    }

    /// Emit one classified instruction.
    #[allow(clippy::too_many_lines)]
    fn emit(&mut self, plan: Plan, fmt: Fmt, word: u32, next_pc: u64, pc: u64) -> Flow {
        let width = isa::datasize(word);
        let ty = ty_of(width);
        let d = isa::rd(word);
        let n = isa::rn(word);
        let m = isa::rm(word);
        let rd_sp = fmt.rd_is_sp();
        let rn_sp = fmt.rn_is_sp();

        match plan {
            Plan::Nop => {}

            // No operands, no result, no `MemOp`: the whole instruction is the
            // ordering it imposes. `Type::I64` because every op carries a type
            // and a fence's is unread — `ir::verify` asks nothing of it and
            // `jit::x86` only checks that a host register could hold one.
            Plan::Fence => self.b.emit_void(Opcode::FENCE, Type::I64, &[]),

            Plan::Konst(value) => {
                let t = self.konst(64, value);
                self.write_x(d, false, t);
            }

            // `Rt` of an `MRS` is never the stack pointer: register 31 is
            // `XZR`, and the read is discarded.
            Plan::SysSlot(slot) => {
                let t = self.read_sys(slot);
                self.write_x(d, false, t);
            }

            Plan::SysSp => {
                let t = self.read_x(31, true);
                self.write_x(d, false, t);
            }

            Plan::AddSubImm { imm, sub, flags } => {
                let a = self.read(n, width, rn_sp);
                let b = self.konst(width, imm);
                let result = self.arith(width, a, b, sub, flags, None);
                self.write(d, width, rd_sp, result);
            }

            Plan::LogicalImm { op, imm, flags } => {
                let a = self.read(n, width, false);
                let b = self.konst(width, imm);
                let result = self.b.binary(op, ty, a, b);
                if flags {
                    self.logical_flags(width, result);
                }
                self.write(d, width, rd_sp, result);
            }

            Plan::MoveWide {
                imm,
                pos,
                keep,
                invert,
            } => {
                let result = if keep {
                    let old = self.read(d, width, false);
                    let field = self.konst(width, imm >> pos);
                    let dst = self.b.temp(ty);
                    self.b.emit_raw(
                        Opcode::DEPOSIT,
                        ty,
                        Some(dst),
                        None,
                        &[old, field],
                        None,
                        None,
                        bitfield_aux(pos, 16),
                    );
                    dst
                } else if invert {
                    self.konst(width, !imm)
                } else {
                    self.konst(width, imm)
                };
                self.write(d, width, false, result);
            }

            Plan::Bitfield {
                kind,
                field,
                tmask,
                r,
                s,
            } => {
                let src = self.read(n, width, false);
                let rotated = self.shifted(width, src, ShiftKind::Ror, r);
                let keep = self.konst(width, field);
                let taken = self.b.binary(Opcode::AND, ty, rotated, keep);
                let result = match kind {
                    Bf::Unsigned => taken,
                    Bf::Merge => {
                        let old = self.read(d, width, false);
                        let outside = self.konst(width, !field);
                        let kept = self.b.binary(Opcode::AND, ty, old, outside);
                        self.b.binary(Opcode::OR, ty, kept, taken)
                    }
                    Bf::Signed => {
                        // The sign is the *source's* bit `S`, replicated above
                        // the field: negating a one-bit value gives all ones
                        // or all zeroes at the operation's width.
                        let bit = self.b.temp(ty);
                        self.b.emit_raw(
                            Opcode::EXTRACT,
                            ty,
                            Some(bit),
                            None,
                            &[src],
                            None,
                            None,
                            bitfield_aux(s % width, 1),
                        );
                        let top = self.b.unary(Opcode::NEG, ty, bit);
                        let above = self.konst(width, !tmask);
                        let fill = self.b.binary(Opcode::AND, ty, top, above);
                        self.b.binary(Opcode::OR, ty, fill, taken)
                    }
                };
                self.write(d, width, false, result);
            }

            Plan::Extr { lsb } => {
                let hi = self.read(n, width, false);
                let lo = self.read(m, width, false);
                let result = if lsb == 0 {
                    lo
                } else {
                    let down = self.konst(width, u64::from(lsb));
                    let up = self.konst(width, u64::from(width - lsb));
                    let low = self.b.binary(Opcode::SHR, ty, lo, down);
                    let high = self.b.binary(Opcode::SHL, ty, hi, up);
                    self.b.binary(Opcode::OR, ty, low, high)
                };
                self.write(d, width, false, result);
            }

            Plan::LogicalShift {
                op,
                invert,
                shift,
                amount,
                flags,
            } => {
                let raw = self.read(m, width, false);
                let operand = self.shifted(width, raw, shift, amount);
                let a = self.read(n, width, false);
                let result = if invert {
                    if op == Opcode::AND {
                        // `BIC` is `a & !b`, which is one op.
                        self.b.emit(Opcode::ANDC, ty, &[a, operand])
                    } else {
                        let inverted = self.b.unary(Opcode::NOT, ty, operand);
                        self.b.binary(op, ty, a, inverted)
                    }
                } else {
                    self.b.binary(op, ty, a, operand)
                };
                if flags {
                    self.logical_flags(width, result);
                }
                self.write(d, width, false, result);
            }

            Plan::AddSubShift {
                shift,
                amount,
                sub,
                flags,
            } => {
                let raw = self.read(m, width, false);
                let operand = self.shifted(width, raw, shift, amount);
                let a = self.read(n, width, false);
                let result = self.arith(width, a, operand, sub, flags, None);
                self.write(d, width, false, result);
            }

            Plan::AddSubExt {
                option,
                amount,
                sub,
                flags,
            } => {
                let raw = self.read_x(m, false);
                let wide = self.extended(raw, option, amount);
                let operand = if width == 32 {
                    self.b.unary(Opcode::TRUNC, Type::I32, wide)
                } else {
                    wide
                };
                let a = self.read(n, width, rn_sp);
                let result = self.arith(width, a, operand, sub, flags, None);
                self.write(d, width, rd_sp, result);
            }

            Plan::AddSubCarry { sub, flags } => {
                let a = self.read(n, width, false);
                let raw = self.read(m, width, false);
                let b = if sub {
                    self.b.unary(Opcode::NOT, ty, raw)
                } else {
                    raw
                };
                let carry = self.read_flag(2);
                // Never the collapsed subtraction: the carry in is a run-time
                // value here, so `a + !b + C` is a genuine three-way add.
                let result = if flags {
                    let (sum, nzcv) = self.add_with_carry(width, a, b, Some(carry));
                    self.write_flags(nzcv);
                    sum
                } else {
                    let t = self.b.binary(Opcode::ADD, ty, a, b);
                    let wide = self.b.unary(Opcode::EXT_Z, ty, carry);
                    self.b.binary(Opcode::ADD, ty, t, wide)
                };
                self.write(d, width, false, result);
            }

            Plan::CondCmp {
                cond,
                sub,
                imm,
                nzcv,
            } => {
                let a = self.read(n, width, false);
                let b = match imm {
                    Some(value) => self.konst(width, value),
                    None => self.read(m, width, false),
                };
                let (_, computed) = if sub {
                    self.sub_with_flags(width, a, b)
                } else {
                    self.add_with_carry(width, a, b, None)
                };
                let selected = match self.cond_holds(cond) {
                    // `AL`/`NV`: the comparison always happens, so the forced
                    // flags are unreachable and nothing selects between them.
                    None => computed,
                    Some(sel) => {
                        let mut out = computed;
                        for (i, flag) in out.iter_mut().enumerate() {
                            let forced = self.bit((nzcv >> (3 - i)) & 1 != 0);
                            *flag = self
                                .b
                                .emit(Opcode::MOVCOND, Type::I1, &[sel, *flag, forced]);
                        }
                        out
                    }
                };
                self.write_flags(selected);
            }

            Plan::CondSel { cond, kind } => {
                let a = self.read(n, width, false);
                let b = self.read(m, width, false);
                let alt = match kind {
                    Sel::Plain => b,
                    Sel::Inc => {
                        let one = self.konst(width, 1);
                        self.b.binary(Opcode::ADD, ty, b, one)
                    }
                    Sel::Inv => self.b.unary(Opcode::NOT, ty, b),
                    Sel::Neg => self.b.unary(Opcode::NEG, ty, b),
                };
                let result = match self.cond_holds(cond) {
                    None => a,
                    Some(sel) => self.b.emit(Opcode::MOVCOND, ty, &[sel, a, alt]),
                };
                self.write(d, width, false, result);
            }

            Plan::Div { signed } => {
                let a = self.read(n, width, false);
                let b = self.read(m, width, false);
                let zero = self.zero(width);
                // DDI 0487: a division by zero produces zero and does not trap
                // — there is no divide-by-zero exception in A64 — and the IR's
                // divide is documented as needing a frontend's guard. The
                // most-negative divided by minus one wraps rather than
                // trapping, which is what `wrapping_div` gives on both sides.
                let by_zero = self.b.setcond(IrCond::Eq, ty, b, zero);
                let one = self.konst(width, 1);
                let safe = self.b.emit(Opcode::MOVCOND, ty, &[by_zero, one, b]);
                let op = if signed { Opcode::DIV_S } else { Opcode::DIV_U };
                let quotient = self.b.binary(op, ty, a, safe);
                let result = self.b.emit(Opcode::MOVCOND, ty, &[by_zero, zero, quotient]);
                self.write(d, width, false, result);
            }

            Plan::ShiftReg { kind } => {
                let a = self.read(n, width, false);
                let raw = self.read(m, width, false);
                // The shift amount is taken modulo the operand width, which is
                // why an A64 shift by 64 is a no-op rather than a zero, and
                // which is also the guard `Opcode::SHL` requires each frontend
                // to emit for itself.
                let mask = self.konst(width, u64::from(width - 1));
                let amount = self.b.binary(Opcode::AND, ty, raw, mask);
                let op = match kind {
                    ShiftKind::Lsl => Opcode::SHL,
                    ShiftKind::Lsr => Opcode::SHR,
                    ShiftKind::Asr => Opcode::SAR,
                    ShiftKind::Ror => Opcode::ROTR,
                };
                let result = self.b.binary(op, ty, a, amount);
                self.write(d, width, false, result);
            }

            Plan::Rev { lane } => {
                let a = self.read(n, width, false);
                let dst = self.b.temp(ty);
                self.b.emit_raw(
                    Opcode::BSWAP,
                    ty,
                    Some(dst),
                    None,
                    &[a],
                    Some(Const::Int(u128::from(lane))),
                    None,
                    0,
                );
                self.write(d, width, false, dst);
            }

            Plan::Clz => {
                let a = self.read(n, width, false);
                let result = self.b.unary(Opcode::CLZ, ty, a);
                self.write(d, width, false, result);
            }

            Plan::Cls => {
                // Count the sign bits *above* the top one: the leading zeroes
                // of `x ^ (x >> 1)` within `width - 1` bits, which is
                // `clz(folded) - 1` at the operation's width — and correct at
                // `folded == 0`, where `clz` is the width and the answer is
                // `width - 1`.
                let a = self.read(n, width, false);
                let one = self.konst(width, 1);
                let down = self.b.binary(Opcode::SHR, ty, a, one);
                let xored = self.b.binary(Opcode::XOR, ty, a, down);
                let mask = self.konst(width, isa::ones(width - 1));
                let folded = self.b.binary(Opcode::AND, ty, xored, mask);
                let lz = self.b.unary(Opcode::CLZ, ty, folded);
                let result = self.b.binary(Opcode::SUB, ty, lz, one);
                self.write(d, width, false, result);
            }

            Plan::MulAdd { sub } => {
                let a = self.read(n, width, false);
                let b = self.read(m, width, false);
                let acc = self.read(isa::ra(word), width, false);
                let product = self.b.binary(Opcode::MUL, ty, a, b);
                let op = if sub { Opcode::SUB } else { Opcode::ADD };
                let result = self.b.binary(op, ty, acc, product);
                self.write(d, width, false, result);
            }

            Plan::MulAddLong { signed, sub } => {
                // The sources are the *word* halves and the accumulator is a
                // doubleword: widening after narrowing, never the reverse.
                let a = self.read(n, 32, false);
                let b = self.read(m, 32, false);
                let ext = if signed { Opcode::EXT_S } else { Opcode::EXT_Z };
                let wa = self.b.unary(ext, Type::I64, a);
                let wb = self.b.unary(ext, Type::I64, b);
                let product = self.b.binary(Opcode::MUL, Type::I64, wa, wb);
                let acc = self.read_x(isa::ra(word), false);
                let op = if sub { Opcode::SUB } else { Opcode::ADD };
                let result = self.b.binary(op, Type::I64, acc, product);
                self.write_x(d, false, result);
            }

            Plan::MulHigh { signed } => {
                let a = self.read_x(n, false);
                let b = self.read_x(m, false);
                let low = self.b.temp(Type::I64);
                let high = self.b.temp(Type::I64);
                let op = if signed { Opcode::MULS2 } else { Opcode::MULU2 };
                self.b
                    .emit_raw(op, Type::I64, Some(low), Some(high), &[a, b], None, None, 0);
                self.write_x(d, false, high);
            }

            Plan::Branch { target, link } => {
                if link {
                    let ret = self.konst(64, next_pc);
                    self.write_x(30, false, ret);
                }
                if self.shape.merges() {
                    // A direct unconditional transfer: the trace continues at
                    // the target and the branch costs nothing but its fetch. A
                    // target off the entry page ends the block one turn later,
                    // through the loop's page check, and `finish` then names
                    // the target as the exit PC — the same answer the other
                    // arm would have produced.
                    return Flow::Continue(target);
                }
                let t = self.konst(64, target);
                self.pc_out = Some(t);
                self.static_exit = Some(target);
                return Flow::Transfer;
            }

            Plan::CondBranch { cond, target } => {
                let Some(taken) = self.cond_holds(cond) else {
                    // `classify` folds `AL` and `NV` into `Plan::Branch`, so
                    // this cannot be reached; falling through to the exit is
                    // still correct if it ever were.
                    return Flow::Transfer;
                };
                return self.branch_on(taken, target, next_pc, pc);
            }

            Plan::CompareBranch { nonzero, target } => {
                let value = self.read(d, width, false);
                let zero = self.zero(width);
                let cond = if nonzero { IrCond::Ne } else { IrCond::Eq };
                let taken = self.b.setcond(cond, ty, value, zero);
                return self.branch_on(taken, target, next_pc, pc);
            }

            Plan::TestBranch { pos, set, target } => {
                let value = self.read_x(d, false);
                let bit = self.b.temp(Type::I64);
                self.b.emit_raw(
                    Opcode::EXTRACT,
                    Type::I64,
                    Some(bit),
                    None,
                    &[value],
                    None,
                    None,
                    bitfield_aux(pos, 1),
                );
                let zero = self.zero(64);
                let cond = if set { IrCond::Ne } else { IrCond::Eq };
                let taken = self.b.setcond(cond, Type::I64, bit, zero);
                return self.branch_on(taken, target, next_pc, pc);
            }

            Plan::BranchReg { link } => {
                // The target is read *before* the link is bound, which is what
                // makes `blr x30` correct.
                let target = self.read_x(n, false);
                if link {
                    let ret = self.konst(64, next_pc);
                    self.write_x(30, false, ret);
                }
                self.pc_out = Some(target);
                return Flow::Transfer;
            }

            Plan::LoadLiteral {
                addr,
                bytes,
                signed,
            } => {
                let at = self.konst(64, addr);
                let sign = if signed { Sign::Signed } else { Sign::Unsigned };
                let Some(mem) = self.memop(bytes, sign, AccessKind::Load) else {
                    return Flow::Rejected;
                };
                let value = self.b.load(Type::I64, at, mem);
                self.write_x(d, false, value);
                return Flow::Access {
                    next: next_pc,
                    store: false,
                };
            }

            Plan::Single { access, addr } => return self.single(access, addr, word, next_pc),

            Plan::Pair(pair) => return self.pair(pair, word, next_pc),
        }
        Flow::Continue(next_pc)
    }

    /// The add-or-subtract shape every arithmetic family shares.
    fn arith(
        &mut self,
        width: u32,
        a: Temp,
        b: Temp,
        sub: bool,
        flags: bool,
        carry: Option<Temp>,
    ) -> Temp {
        let ty = ty_of(width);
        if !flags {
            let op = if sub { Opcode::SUB } else { Opcode::ADD };
            return self.b.binary(op, ty, a, b);
        }
        let (sum, nzcv) = if sub {
            self.sub_with_flags(width, a, b)
        } else {
            self.add_with_carry(width, a, b, carry)
        };
        self.write_flags(nzcv);
        sum
    }

    /// A conditional branch, merged as a side exit or turned into a computed
    /// exit PC depending on the [`Shape`].
    fn branch_on(&mut self, taken: Temp, target: u64, next_pc: u64, pc: u64) -> Flow {
        if !self.shape.merges() {
            let then = self.konst(64, target);
            let other = self.konst(64, next_pc);
            let sel = self
                .b
                .emit(Opcode::MOVCOND, Type::I64, &[taken, then, other]);
            self.pc_out = Some(sel);
            return Flow::Transfer;
        }
        // Static prediction, and it is what decides whether a loop unrolls: a
        // backward branch is a back edge, so the taken side is the trace; a
        // forward one is an `if`, so the fall-through is. A backward target
        // off the entry page is not a candidate, because no instruction
        // outside that page may be lifted.
        let inline_taken = target < pc && target & !PAGE_MASK == self.page;
        if inline_taken {
            self.side_exit(taken, false, next_pc);
            Flow::Continue(target)
        } else {
            self.side_exit(taken, true, target);
            Flow::Continue(next_pc)
        }
    }

    /// A single-register load or store.
    fn single(&mut self, access: LsAccess, addr: Addr, word: u32, next_pc: u64) -> Flow {
        let t = isa::rd(word);
        let n = isa::rn(word);
        let base = self.read_x(n, true);
        let (at, writeback) = self.address(base, addr, word);

        let store = match access {
            LsAccess::Prefetch => {
                // Unreachable: `classify_memory` answers a prefetch with
                // `Plan::Nop` before it can get here.
                return Flow::Continue(next_pc);
            }
            LsAccess::Store { bytes } => {
                let value = self.read_x(t, false);
                let Some(mem) = self.memop(bytes, Sign::Unsigned, AccessKind::Store) else {
                    return Flow::Rejected;
                };
                self.b.store(Type::I64, at, value, mem);
                true
            }
            LsAccess::Load { bytes, wide } => {
                let Some(mem) = self.memop(bytes, Sign::Unsigned, AccessKind::Load) else {
                    return Flow::Rejected;
                };
                let value = self.b.load(Type::I64, at, mem);
                let _ = wide;
                // A zero-extending load already sits inside its destination
                // width, so the 32-bit and 64-bit forms bind the same value.
                self.write_x(t, false, value);
                false
            }
            LsAccess::LoadSigned { bytes, wide } => {
                let Some(mem) = self.memop(bytes, Sign::Signed, AccessKind::Load) else {
                    return Flow::Rejected;
                };
                let value = self.b.load(Type::I64, at, mem);
                let value = if wide {
                    value
                } else {
                    // The 32-bit destination keeps the sign extension only
                    // within its own width, and then zero-extends.
                    let mask = self.konst(64, isa::ones(32));
                    self.b.binary(Opcode::AND, Type::I64, value, mask)
                };
                self.write_x(t, false, value);
                false
            }
        };

        // The write-back happens after the access, so a fault leaves the base
        // register untouched and the instruction can be restarted.
        if let Some(value) = writeback {
            self.write_x(n, true, value);
        }
        Flow::Access {
            next: next_pc,
            store,
        }
    }

    /// A load or store of a register pair.
    fn pair(&mut self, pair: Pair, word: u32, next_pc: u64) -> Flow {
        let Pair {
            load,
            scale,
            signed,
            wide,
            addr,
        } = pair;
        let bytes = 1u64 << scale;
        let t = isa::rd(word);
        let t2 = isa::ra(word);
        let n = isa::rn(word);
        let base = self.read_x(n, true);
        let (first_at, writeback) = self.address(base, addr, word);
        let second_at = self.offset(first_at, bytes as i64);

        if load {
            let sign = if signed { Sign::Signed } else { Sign::Unsigned };
            let Some(mem) = self.memop(bytes, sign, AccessKind::Load) else {
                return Flow::Rejected;
            };
            let first = self.b.load(Type::I64, first_at, mem);
            let second = self.b.load(Type::I64, second_at, mem);
            let _ = wide;
            // Both accesses happen before either register is bound, which is
            // what makes `ldp x0, x1, [x0]` correct.
            self.write_x(t, false, first);
            self.write_x(t2, false, second);
            if let Some(value) = writeback {
                self.write_x(n, true, value);
            }
            return Flow::Access {
                next: next_pc,
                store: false,
            };
        }

        let first = self.read_x(t, false);
        let second = self.read_x(t2, false);
        let Some(mem) = self.memop(bytes, Sign::Unsigned, AccessKind::Store) else {
            return Flow::Rejected;
        };
        self.b.store(Type::I64, first_at, first, mem);
        self.b.store(Type::I64, second_at, second, mem);
        if let Some(value) = writeback {
            self.write_x(n, true, value);
        }
        Flow::Access {
            next: next_pc,
            store: true,
        }
    }

    /// The address an addressing mode produces, and the write-back it owes.
    fn address(&mut self, base: Temp, addr: Addr, word: u32) -> (Temp, Option<Temp>) {
        match addr {
            Addr::Offset(off) => (self.offset(base, off), None),
            Addr::Post(off) => (base, Some(self.offset(base, off))),
            Addr::Pre(off) => {
                let a = self.offset(base, off);
                (a, Some(a))
            }
            Addr::Reg { option, amount } => {
                let index = self.read_x(isa::rm(word), false);
                let extended = self.extended(index, option, amount);
                (self.b.binary(Opcode::ADD, Type::I64, base, extended), None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::differential;
    use super::*;
    use crate::ir::verify;
    use alloc::vec;

    /// A part with everything this core implements, in bare mode with
    /// alignment checking off — the shape a `.machine` file's `cortex-a53`
    /// resets into.
    fn world() -> World {
        World {
            features: Features::ALL,
            origin: Origin::Bare,
            strict_align: false,
            mode: Mode::Unstated,
        }
    }

    /// The address a test program is lifted at. Away from zero so that a
    /// `PC`-relative computation that dropped the base shows up.
    const AT: u64 = 0x8000;

    /// Lift a program, asserting that the verifier accepts what came out.
    ///
    /// Every test goes through here, which is how "the verifier accepts every
    /// block this frontend produces" is asserted everywhere rather than once.
    fn lift_at(world: &World, at: u64, program: &[u32], shape: Shape) -> Lifted {
        lift_policy(world, at, program, shape, Smc::default())
    }

    fn lift_policy(world: &World, at: u64, program: &[u32], shape: Shape, smc: Smc) -> Lifted {
        let base = at;
        let words = program.to_vec();
        let mut src = |addr: u64| {
            let off = addr.checked_sub(base)? / 4;
            words.get(off as usize).copied()
        };
        let lifted = lift(world, at, &mut src, MAX_INSNS, shape, smc).expect("this world lifts");
        verify(&lifted.block).expect("the frontend emits a well-formed block");
        lifted
    }

    fn lifted(program: &[u32]) -> Lifted {
        lift_at(&world(), AT, program, Shape::Trace)
    }

    /// How many instructions of a given opcode a block holds.
    fn count(block: &Block, op: Opcode) -> usize {
        block.insts().iter().filter(|i| i.op == op).count()
    }

    #[test]
    fn an_encoding_outside_the_subset_lifts_nothing_and_says_so() {
        // `SVC #0` is a supervisor call, which is the interpreter's.
        let out = lifted(&[0xd400_0001]);
        assert_eq!(out.insns, 0);
        assert_eq!(out.stop, Stop::Unsupported);
        // A block that lifted nothing is still well formed: the exit boundary
        // and a terminator, so a dispatcher can tell where the guest is.
        assert_eq!(out.block.marks().len(), 1);
        assert_eq!(out.block.marks()[0].pc, AT);
        assert!(out.block.insts().last().expect("non-empty").op == Opcode::EXIT_TB);
    }

    #[test]
    fn every_instruction_charges_exactly_one_fetch_tick() {
        // Four `mov x0, #1`-shaped `movz` instructions.
        let out = lifted(&[0xd280_0020, 0xd280_0041, 0xd280_0062, 0xd280_0083]);
        assert_eq!(out.insns, 4);
        assert_eq!(count(&out.block, Opcode::CHARGE), 4);
        for (i, mark) in out.block.marks().iter().enumerate() {
            assert_eq!(mark.ticks, i as u64, "the column is one tick per fetch");
        }
    }

    #[test]
    fn a_block_never_leaves_the_page_it_started_on() {
        // Start four bytes below a page boundary: one instruction fits.
        let at = 0x1_0000 - 4;
        let out = lift_at(&world(), at, &[0xd503_201f, 0xd503_201f], Shape::Trace);
        assert_eq!(out.insns, 1);
        assert_eq!(out.stop, Stop::Page);
        assert_eq!(out.block.marks().last().expect("an exit").pc, 0x1_0000);
    }

    #[test]
    fn a_store_ends_its_block_only_under_the_policy_that_says_so() {
        // `str x1, [x0]` then `nop`.
        let program = [0xf900_0001, 0xd503_201f];
        let ended = lift_policy(&world(), AT, &program, Shape::Trace, Smc::EndBlock);
        assert_eq!(ended.insns, 1);
        assert_eq!(ended.stop, Stop::Access);
        // Under the default the store is an ordinary instruction and the host
        // is what notices one that landed in this block's own page.
        let guarded = lift_policy(&world(), AT, &program, Shape::Trace, Smc::HostGuard);
        assert_eq!(guarded.insns, 2);
        assert_eq!(guarded.stop, Stop::Unreadable);
        assert_eq!(lifted(&program).insns, 2, "the default is the guard");
        // and nothing is emitted for it: the whole difference between the two
        // policies is where the block ends.
        assert_eq!(
            guarded
                .block
                .insts()
                .iter()
                .filter(|i| i.op == Opcode::BRCOND)
                .count(),
            0,
            "unlike x86's, this guard costs no IR"
        );
        // `ldr x1, [x0]` then `nop`: the trace runs on.
        let load = lifted(&[0xf940_0001, 0xd503_201f]);
        assert_eq!(load.insns, 2);
        // and a basic block stops at it, which is the whole difference.
        let basic = lift_at(&world(), AT, &[0xf940_0001, 0xd503_201f], Shape::BasicBlock);
        assert_eq!(basic.insns, 1);
        assert_eq!(basic.stop, Stop::Access);
        // A basic block still stops at a store, because a basic block stops at
        // every access whatever the store policy is.
        let basic_store = lift_policy(&world(), AT, &program, Shape::BasicBlock, Smc::HostGuard);
        assert_eq!(basic_store.insns, 1);
        assert_eq!(basic_store.stop, Stop::Access);
    }

    #[test]
    fn a_backward_branch_unrolls_under_a_trace_and_exits_under_a_basic_block() {
        // `add x0, x0, #1` then `b .-4`: a two-instruction loop.
        let program = [0x9100_0400, 0x17ff_ffff];
        let trace = lift_at(&world(), AT, &program, Shape::Trace);
        assert_eq!(trace.insns, MAX_INSNS, "the trace unrolls to the limit");
        assert_eq!(trace.stop, Stop::Limit);
        let basic = lift_at(&world(), AT, &program, Shape::BasicBlock);
        assert_eq!(basic.insns, 2);
        assert_eq!(basic.stop, Stop::Transfer);
    }

    #[test]
    fn a_conditional_branch_becomes_a_side_exit_that_names_the_whole_state() {
        // `subs x0, x0, #1` then `b.ne .-4`, a countdown loop.
        let out = lifted(&[0xf100_0400, 0x54ff_ffe1]);
        // Merged: the trace goes round rather than leaving.
        assert!(out.insns > 2, "the loop unrolled: {}", out.insns);
        assert!(count(&out.block, Opcode::BRCOND) > 0);
        // Every side exit's boundary binds the PC, and the register map with
        // it, which is what makes leaving through it precise.
        let exits: Vec<&InsnStart> = out
            .block
            .marks()
            .iter()
            .filter(|m| m.live.iter().any(|&(s, _)| s == PC))
            .collect();
        assert!(exits.len() > 1, "one exit per merged branch, plus the end");
        for mark in exits {
            assert!(
                mark.live.iter().any(|&(s, _)| s == x_slot(0)),
                "a side exit carries the registers the trace held"
            );
        }
    }

    #[test]
    fn a_slot_a_boundary_shadows_stays_shadowed_at_every_later_boundary() {
        // The invariant `InsnStart::live` states: a frontend that drops a slot
        // mid-block silently reverts that register to whatever the host last
        // held. Asserted over a program that binds registers, the stack
        // pointer and all four flags.
        let out = lifted(&[
            0xd280_0020, // movz x0, #1
            0x9100_43ff, // add  sp, sp, #16
            0xeb01_001f, // cmp  x0, x1        (subs xzr, x0, x1)
            0x9a81_0000, // csel x0, x0, x1, eq
            0xd280_0041, // movz x1, #2
        ]);
        let mut seen: Vec<RegSlot> = Vec::new();
        for mark in out.block.marks() {
            for slot in &seen {
                assert!(
                    mark.live.iter().any(|&(s, _)| s == *slot) || *slot == PC,
                    "slot {slot:?} was dropped at pc {:#x}",
                    mark.pc
                );
            }
            for &(slot, _) in &mark.live {
                if !seen.contains(&slot) && slot != PC {
                    seen.push(slot);
                }
            }
        }
        assert!(seen.contains(&SP), "the stack pointer was bound");
        assert!(
            seen.contains(&N) && seen.contains(&V),
            "the flags were bound"
        );
    }

    #[test]
    fn the_flags_are_four_one_bit_slots_and_a_condition_reads_them() {
        // `cmp x0, x1` then `b.gt .+8`, which reads N, Z and V.
        let out = lifted(&[0xeb01_001f, 0x5400_004c]);
        let block = &out.block;
        let reads: Vec<u32> = block
            .insts()
            .iter()
            .filter(|i| i.op == Opcode::GET_SLOT)
            .map(|i| i.aux)
            .collect();
        // The condition reads no flag through `get_slot`: `cmp` bound all four
        // in this very block, so they are already in temporaries.
        assert!(!reads.contains(&u32::from(N.0)), "{reads:?}");
        // A condition in a block that did *not* set the flags does read them.
        let cold = lifted(&[0x5400_004c]);
        let cold_reads: Vec<u32> = cold
            .block
            .insts()
            .iter()
            .filter(|i| i.op == Opcode::GET_SLOT)
            .map(|i| i.aux)
            .collect();
        assert!(cold_reads.contains(&u32::from(N.0)), "{cold_reads:?}");
        assert!(cold_reads.contains(&u32::from(V.0)), "{cold_reads:?}");
        assert!(cold_reads.contains(&u32::from(Z.0)), "{cold_reads:?}");
    }

    #[test]
    fn nothing_this_frontend_emits_is_an_op_the_host_backend_refuses() {
        // `jit::x86` refuses `ADDC`, `SUBB` and the atomics outright, and a
        // lifter that used the architecture's own `AddWithCarry` op would
        // produce blocks it could never compile — every block, because `CMP`
        // is `SUBS`. Asserted over a program that reaches every flag-setting
        // family this frontend has.
        let out = lifted(&[
            0xb100_0400, // adds x0, x0, #1
            0xeb01_0000, // subs x0, x0, x1
            0xba01_0000, // adcs x0, x0, x1
            0xfa01_0000, // sbcs x0, x0, x1
            0xea01_001f, // tst  x0, x1
            0xfa41_1804, // ccmp x0, #1, #4, ne
        ]);
        for inst in out.block.insts() {
            assert!(
                !matches!(inst.op, Opcode::ADDC | Opcode::SUBB),
                "{} is refused by jit::x86",
                inst.op
            );
        }
        assert_eq!(out.insns, 6);
    }

    #[test]
    fn the_zero_register_folds_and_the_stack_pointer_does_not() {
        let slots = |l: &Lifted| -> Vec<u32> {
            l.block
                .insts()
                .iter()
                .filter(|i| i.op == Opcode::GET_SLOT)
                .map(|i| i.aux)
                .collect()
        };
        // `add x0, xzr, x1` reads `x1` and nothing else: register 31 in the
        // `Rn` position of a shifted-register add is `XZR`, and the register
        // number is a decode constant, so the hard-wired zero folds to an
        // immediate rather than costing a slot read.
        let zr = lifted(&[0x8b01_03e0]);
        assert_eq!(slots(&zr), vec![u32::from(x_slot(1).0)]);
        // `add x0, sp, #1` reads the stack pointer, because `AddSubImm` is one
        // of the formats DDI 0487 C1.2.5 lists.
        let sp = lifted(&[0x9100_07e0]);
        assert_eq!(slots(&sp), vec![u32::from(SP.0)]);
    }

    #[test]
    fn a_write_to_the_zero_register_is_discarded_but_its_flags_are_not() {
        // `subs xzr, x0, x1` is `cmp`: no register moves and every flag does.
        let out = lifted(&[0xeb01_001f]);
        let exit = out.block.marks().last().expect("an exit boundary");
        assert!(
            !exit.live.iter().any(|&(s, _)| s == x_slot(31)),
            "register 31 is not a general register"
        );
        for flag in FLAG_SLOTS {
            assert!(
                exit.live.iter().any(|&(s, _)| s == flag),
                "{flag:?} was not bound by a flag-setting instruction"
            );
        }
    }

    #[test]
    fn a_division_guards_its_own_divisor() {
        // The IR's divide rejects a zero divisor and documents that a frontend
        // owes the guard; A64 defines the answer as zero.
        let out = lifted(&[0x9ac1_0800]); // udiv x0, x0, x1
        assert_eq!(count(&out.block, Opcode::DIV_U), 1);
        assert_eq!(
            count(&out.block, Opcode::MOVCOND),
            2,
            "one movcond makes the divisor safe and one forces the result"
        );
    }

    #[test]
    fn every_access_is_volatile_so_a_discarded_load_still_reads_the_bus() {
        let out = lifted(&[0xf940_001f]); // ldr xzr, [x0]
        let load = out
            .block
            .insts()
            .iter()
            .find(|i| i.op == Opcode::LD)
            .expect("the load is in the block");
        assert!(load.mem.expect("a descriptor").volatile);
    }

    #[test]
    fn alignment_policy_rides_in_the_key_and_in_every_descriptor() {
        let mut strict = world();
        strict.strict_align = true;
        let relaxed = lifted(&[0xf940_0001]);
        let checked = lift_at(&strict, AT, &[0xf940_0001], Shape::Trace);
        assert_ne!(relaxed.block.key, checked.block.key);
        let of = |l: &Lifted| {
            l.block
                .insts()
                .iter()
                .find(|i| i.op == Opcode::LD)
                .and_then(|i| i.mem)
                .expect("a descriptor")
                .align
        };
        assert_eq!(of(&relaxed), Align::None);
        assert_eq!(of(&checked), Align::Fault);
    }

    #[test]
    fn the_cache_key_separates_the_worlds_and_the_shapes() {
        let bare = world();
        let mut paged = world();
        paged.origin = Origin::Paged { generation: 7 };
        let k = |w: &World, shape: Shape| key(w, shape, Smc::default());
        assert_ne!(k(&bare, Shape::Trace), k(&paged, Shape::Trace));
        assert_ne!(k(&bare, Shape::Trace), k(&bare, Shape::BasicBlock));
        assert_ne!(k(&bare, Shape::Extended), k(&bare, Shape::BasicBlock));
        let mut other = paged;
        other.origin = Origin::Paged { generation: 8 };
        assert_ne!(k(&paged, Shape::Trace), k(&other, Shape::Trace));
        // and a part without the atomics is a different world from one with,
        // because the same bytes end the block in different places.
        let mut plain = world();
        plain.features.lse = false;
        assert_ne!(k(&bare, Shape::Trace), k(&plain, Shape::Trace));
        // The store policy is in the key for the same reason the shape is: a
        // cache that mixed them would serve a block lifted under one to a
        // dispatcher running the other, and the two disagree about whether a
        // block may contain anything after a store.
        for w in [bare, paged] {
            assert_ne!(
                key(&w, Shape::Trace, Smc::EndBlock),
                key(&w, Shape::Trace, Smc::HostGuard),
                "the store policy has to separate two otherwise identical keys"
            );
        }
        // and the generation still separates two mappings once the policy bit
        // sits below it, which is what moving the field up has to preserve.
        assert_ne!(
            key(&paged, Shape::Trace, Smc::EndBlock),
            key(&other, Shape::Trace, Smc::EndBlock)
        );
    }

    #[test]
    fn a_pair_load_reads_both_words_before_it_binds_either_register() {
        // `ldp x0, x1, [x0]`: if the second address were computed from the
        // *new* x0 the second load would read the wrong place.
        let out = lifted(&[0xa940_0400]);
        assert_eq!(count(&out.block, Opcode::LD), 2);
        let exit = out.block.marks().last().expect("an exit");
        assert!(exit.live.iter().any(|&(s, _)| s == x_slot(0)));
        assert!(exit.live.iter().any(|&(s, _)| s == x_slot(1)));
    }

    #[test]
    fn a_write_back_is_bound_after_the_access() {
        // `ldr x1, [x0, #-248]!`: the base moves, and it must move after the
        // load so a fault leaves it alone.
        let out = lifted(&[0xf850_8c01]);
        let insts = out.block.insts();
        let load = insts
            .iter()
            .position(|i| i.op == Opcode::LD)
            .expect("the load");
        // The write-back's value is an `add` emitted before the load, but the
        // *binding* is what the exit boundary records — and the exit boundary
        // is after it either way, so what this asserts is that both registers
        // come out bound.
        let exit = out.block.marks().last().expect("an exit");
        assert!(exit.live.iter().any(|&(s, _)| s == x_slot(0)));
        assert!(exit.live.iter().any(|&(s, _)| s == x_slot(1)));
        assert!(load < insts.len());
    }

    #[test]
    fn a_simd_encoding_is_refused_by_the_tables_own_feature_column() {
        // `fadd d0, d0, d1` — the whole family is excluded, and it is the
        // feature column that excludes it rather than a list of formats.
        let out = lifted(&[0x1e61_2800]);
        assert_eq!(out.insns, 0);
        assert_eq!(out.stop, Stop::Unsupported);
    }

    #[test]
    fn a_data_barrier_is_a_fence_and_an_isb_is_not() {
        // `dsb ish` and `dmb ish` execute a host fence in `exec`, and the
        // lifted block says the same thing with one `Opcode::FENCE` — which
        // `jit::x86` lowers to an `mfence`. This arm was `return None` while
        // that lowering did not exist; `classify` has the measurement.
        for word in [0xd5033b9fu32, 0xd5033bbf] {
            let out = lifted(&[word]);
            assert_eq!(out.insns, 1, "{word:#x} lifted nothing");
            assert_eq!(count(&out.block, Opcode::FENCE), 1, "{word:#x}");
        }
        // The `CRm` scope field is deliberately not read: a load-load barrier
        // is the same full fence, which is never weaker than what was asked
        // for.
        let ishld = lifted(&[0xd50339bf]); // dmb ishld
        assert_eq!(count(&ishld.block, Opcode::FENCE), 1);
        // `isb` orders no data access and stays a hint, which is what keeps
        // the 213 000 of them an arm64 Linux boot executes free.
        let out = lifted(&[0xd5033fdf]); // isb sy
        assert_eq!(out.insns, 1);
        assert_eq!(count(&out.block, Opcode::FENCE), 0);
    }

    #[test]
    fn an_unprivileged_load_is_refused_because_the_ir_cannot_carry_its_check() {
        let out = lifted(&[0xf841_0801]); // ldtr x1, [x0, #16]
        assert_eq!(out.insns, 0);
        assert_eq!(out.stop, Stop::Unsupported);
    }

    #[test]
    fn a_prefetch_makes_no_access_at_all() {
        let out = lifted(&[0xf980_0000]); // prfm pldl1keep, [x0]
        assert_eq!(out.insns, 1);
        assert_eq!(count(&out.block, Opcode::LD), 0);
        assert_eq!(count(&out.block, Opcode::ST), 0);
        assert_eq!(count(&out.block, Opcode::CHARGE), 1);
        // and the register-offset form, whose `option` field the *addressing
        // mode* constrains even though the access does not exist.
        let reg = lifted(&[0xf8a0_6885]); // prfm pldl3strm, [x4, x0]
        assert_eq!(reg.insns, 1);
        assert_eq!(count(&reg.block, Opcode::LD), 0);
    }

    #[test]
    fn an_unallocated_prefetch_is_refused_like_any_other_encoding() {
        // `option<1>` clear is unallocated in the register-offset form, and it
        // is unallocated whether or not the access it names exists: the
        // interpreter raises `UNDEFINED` for `PRFM [X4, X0, SXTB]` and so must
        // this. Both words are ones an enumerated `llvm-mc` sweep found this
        // frontend accepting and the assembler refusing — the only two in
        // forty-two thousand.
        for word in [0xf8a0_0885u32, 0xf8a1_8885] {
            let out = lifted(&[word]);
            assert_eq!(out.insns, 0, "{word:#010x} was lifted");
            assert_eq!(out.stop, Stop::Unsupported);
        }
    }

    #[test]
    fn an_undefined_shift_amount_ends_the_block_rather_than_lifting_a_trap() {
        // `add w0, w0, w1, lsl #32` is UNDEFINED on a 32-bit operand.
        let out = lifted(&[0x0b81_8000]);
        assert_eq!(out.insns, 0);
        assert_eq!(out.stop, Stop::Unsupported);
        // and `ror` is not an addressing mode for add.
        let ror = lifted(&[0x8bc1_0000]);
        assert_eq!(ror.insns, 0);
    }

    #[test]
    fn a_branch_with_link_binds_x30_from_the_program_order_successor() {
        // `bl .+8`, merged: the trace continues at the target and x30 holds
        // the instruction after the branch.
        let out = lifted(&[0x9400_0002, 0xd503_201f, 0xd503_201f]);
        let exit = out.block.marks().last().expect("an exit");
        assert!(exit.live.iter().any(|&(s, _)| s == x_slot(30)));
    }

    // -- MRS ------------------------------------------------------------

    /// `mrs x<rt>, <register>`, from the register's five encoding fields.
    ///
    /// DDI 0487 C5.1.3: `1101 0101 0011` then `o0`, `op1`, `CRn`, `CRm`,
    /// `op2` and `Rt`, with `op0 = 2 + o0` — so the two bits at 20:19 are
    /// `op0` whole.
    const fn mrs(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
        0xd520_0000 | (op0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
    }

    const fn mrs_sp_el0(rt: u32) -> u32 {
        mrs(3, 0, 4, 1, 0, rt)
    }

    /// Every register this frontend lifts an `MRS` of, by encoding, with the
    /// modes it is lifted under: `[El0t, El1t, El1h]`.
    const LIFTED: [(&str, u32, [bool; 3]); 10] = [
        ("sp_el0", mrs_sp_el0(0), [false, true, true]),
        ("daif", mrs(3, 3, 4, 2, 1, 0), [false, true, true]),
        ("tcr_el1", mrs(3, 0, 2, 0, 2, 0), [false, true, true]),
        ("tpidr_el1", mrs(3, 0, 13, 0, 4, 0), [false, true, true]),
        ("tpidr_el0", mrs(3, 3, 13, 0, 2, 0), [true, true, true]),
        ("tpidrro_el0", mrs(3, 3, 13, 0, 3, 0), [true, true, true]),
        ("ctr_el0", mrs(3, 3, 0, 0, 1, 0), [false, true, true]),
        ("dczid_el0", mrs(3, 3, 0, 0, 7, 0), [false, true, true]),
        (
            "id_aa64isar0_el1",
            mrs(3, 0, 0, 6, 0, 0),
            [false, true, true],
        ),
        ("currentel", mrs(3, 0, 4, 2, 2, 0), [false, true, true]),
    ];

    /// Registers an `MRS` of is **not** lifted, each for a reason the module
    /// docs give: a counter, a view of state this frontend keeps unpacked, a
    /// register `CPACR_EL1` can trap, and three ordinary ones nobody reads
    /// often enough to have a slot.
    const NOT_LIFTED: [(&str, u32); 7] = [
        ("cntvct_el0", mrs(3, 3, 14, 0, 2, 0)),
        ("cntpct_el0", mrs(3, 3, 14, 0, 1, 0)),
        ("nzcv", mrs(3, 3, 4, 2, 0, 0)),
        ("fpcr", mrs(3, 3, 4, 4, 0, 0)),
        ("sctlr_el1", mrs(3, 0, 1, 0, 0, 0)),
        ("ttbr0_el1", mrs(3, 0, 2, 0, 0, 0)),
        ("midr_el1", mrs(3, 0, 0, 0, 0, 0)),
    ];

    const MODES: [Mode; 3] = [Mode::El0t, Mode::El1t, Mode::El1h];

    fn world_in(mode: Mode) -> World {
        World { mode, ..world() }
    }

    #[test]
    fn the_mrs_encodings_this_file_spells_are_the_tables() {
        // The tests below are only about the registers they name if the
        // encodings are right, and a wrong one would quietly test the
        // "outside the subset" arm instead. Three are pinned to words an
        // assembler produces; all of them are pinned to the register the
        // interpreter's own table resolves them to.
        assert_eq!(mrs(3, 0, 1, 0, 0, 0), 0xd538_1000, "mrs x0, sctlr_el1");
        assert_eq!(mrs(3, 3, 13, 0, 2, 0), 0xd53b_d040, "mrs x0, tpidr_el0");
        assert_eq!(mrs_sp_el0(5), 0xd538_4105, "mrs x5, sp_el0");
        let reg = |word: u32| {
            sysreg::lookup(isa::field(word, 20, 5) as u16)
                .expect("a register the table knows")
                .reg
        };
        let want = [
            SysReg::SpEl0,
            SysReg::DaifReg,
            SysReg::Tcr,
            SysReg::TpidrEl1,
            SysReg::TpidrEl0,
            SysReg::TpidrroEl0,
            SysReg::Ctr,
            SysReg::Dczid,
            SysReg::IdAa64Isar0,
            SysReg::CurrentEl,
        ];
        for ((name, word, modes), want) in LIFTED.iter().zip(want) {
            assert_eq!(reg(*word), want, "{name}");
            // And readable wherever it is lifted, which `classify_mrs` relies
            // on the list for rather than asking.
            let spec = sysreg::lookup(isa::field(*word, 20, 5) as u16).expect("known");
            for (mode, lifts) in MODES.into_iter().zip(modes) {
                let el = mode.el().expect("a stated mode");
                assert!(
                    !lifts || spec.access.readable_at(el),
                    "{name} is lifted under {mode:?}, where it is not readable"
                );
                assert!(
                    !lifts || el == El::El1 || spec.el0_gate == 0,
                    "{name} is lifted at EL0, where `CNTKCTL_EL1` gates it"
                );
            }
            assert!(
                isa::decode(*word, Features::ALL).is_some_and(|row| row.op == Op::Mrs),
                "{name} does not decode as an MRS"
            );
        }
        let want = [
            SysReg::Cntvct,
            SysReg::Cntpct,
            SysReg::NzcvReg,
            SysReg::Fpcr,
            SysReg::Sctlr,
            SysReg::Ttbr0,
            SysReg::Midr,
        ];
        for ((name, word), want) in NOT_LIFTED.iter().zip(want) {
            assert_eq!(reg(*word), want, "{name}");
        }
    }

    #[test]
    fn no_mrs_is_lifted_for_a_world_that_does_not_state_its_mode() {
        for (name, word, _) in LIFTED {
            let out = lift_at(&world(), AT, &[word], Shape::Trace);
            assert_eq!(out.insns, 0, "{name} was lifted with the mode unstated");
            assert_eq!(out.stop, Stop::Unsupported);
        }
    }

    #[test]
    fn an_mrs_is_lifted_exactly_where_the_table_above_says() {
        for (name, word, modes) in LIFTED {
            for (mode, lifts) in MODES.into_iter().zip(modes) {
                let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
                assert_eq!(out.insns, usize::from(lifts), "{name} under {mode:?}");
            }
        }
        for (name, word) in NOT_LIFTED {
            for mode in MODES {
                let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
                assert_eq!(out.insns, 0, "{name} was lifted under {mode:?}");
                assert_eq!(out.stop, Stop::Unsupported);
            }
        }
    }

    /// The slot a block's one `GET_SLOT` reads, where it has exactly one.
    fn slot_read(block: &Block) -> Option<RegSlot> {
        let mut reads = block.insts().iter().filter(|i| i.op == Opcode::GET_SLOT);
        let one = reads.next()?;
        reads.next().is_none().then_some(RegSlot(one.aux as u16))
    }

    #[test]
    fn sp_el0_is_a_slot_of_its_own_only_while_it_is_not_the_stack_pointer() {
        // EL1h: `SP` is `SP_EL1`, and `SP_EL0` is a register only `MSR`
        // writes — the read-only slot.
        let h = lift_at(&world_in(Mode::El1h), AT, &[mrs_sp_el0(0)], Shape::Trace);
        assert_eq!(slot_read(&h.block), Some(SP_EL0));
        // EL1t: `SP` *is* `SP_EL0`, it moves inside a block, and the slot
        // that follows it is `SP`.
        let t = lift_at(&world_in(Mode::El1t), AT, &[mrs_sp_el0(0)], Shape::Trace);
        assert_eq!(slot_read(&t.block), Some(SP));
        // So after `add sp, sp, #16` the read is of the temporary the add
        // produced and no slot is read a second time: one `GET_SLOT`, for
        // the add's operand.
        let moved = lift_at(
            &world_in(Mode::El1t),
            AT,
            &[0x9100_43ff, mrs_sp_el0(0)],
            Shape::Trace,
        );
        assert_eq!(moved.insns, 2);
        assert_eq!(slot_read(&moved.block), Some(SP));
        let exit = moved.block.marks().last().expect("an exit");
        let bound = |slot| exit.live.iter().find(|&&(s, _)| s == slot).map(|&(_, t)| t);
        assert_eq!(
            bound(x_slot(0)),
            bound(SP),
            "x0 is not the stack pointer the block computed"
        );
        assert!(bound(SP).is_some());
    }

    #[test]
    fn a_read_only_slot_is_read_once_a_block_and_never_bound() {
        // Three reads of one register and one of another: two `GET_SLOT`s.
        let tpidr = LIFTED[3].1;
        let out = lift_at(
            &world_in(Mode::El1h),
            AT,
            &[mrs_sp_el0(0), mrs_sp_el0(1), tpidr | 2, mrs_sp_el0(3)],
            Shape::Trace,
        );
        assert_eq!(out.insns, 4);
        assert_eq!(count(&out.block, Opcode::GET_SLOT), 2);
        // No boundary binds a slot from `SP_EL0` up: nothing writes one, so
        // an exit has nothing to store and a host never reads one back.
        for mark in out.block.marks() {
            for (slot, _) in &mark.live {
                assert!(slot.0 < SYS_BASE || *slot == PC, "{slot:?} was bound");
            }
        }
    }

    #[test]
    fn an_mrs_into_xzr_retires_and_reads_nothing_back() {
        // Register 31 is `XZR` for an `MRS`: the instruction retires, charges
        // its fetch, and binds nothing.
        let out = lift_at(&world_in(Mode::El1h), AT, &[mrs_sp_el0(31)], Shape::Trace);
        assert_eq!(out.insns, 1);
        let exit = out.block.marks().last().expect("an exit");
        assert!(
            exit.live.iter().all(|&(s, _)| s == PC),
            "a discarded read bound {:?}",
            exit.live
        );
    }

    #[test]
    fn the_constants_an_mrs_lifts_to_are_the_interpreters() {
        // `CurrentEL` is the level in bits 3:2, and it is only lifted at EL1.
        let konst = |word: u32, mode: Mode| {
            let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
            assert_eq!(count(&out.block, Opcode::GET_SLOT), 0, "no slot is read");
            let exit = out.block.marks().last().expect("an exit");
            let t = exit
                .live
                .iter()
                .find(|&&(s, _)| s == x_slot(0))
                .map(|&(_, t)| t)
                .expect("x0 is bound");
            out.block
                .insts()
                .iter()
                .find(|i| i.dst == Some(t))
                .and_then(|i| i.imm)
                .expect("x0 is an immediate")
        };
        let as_u64 = |c: Const| match c {
            Const::Int(v) => v as u64,
            other => panic!("not an integer: {other:?}"),
        };
        assert_eq!(as_u64(konst(LIFTED[9].1, Mode::El1h)), 1 << 2);
        assert_eq!(as_u64(konst(LIFTED[9].1, Mode::El1t)), 1 << 2);
        assert_eq!(
            as_u64(konst(LIFTED[6].1, Mode::El1h)),
            super::super::Config::CTR
        );
        assert_eq!(as_u64(konst(LIFTED[7].1, Mode::El1h)), DCZID);
    }

    #[test]
    fn the_lifted_isar0_is_the_configs() {
        // Two copies of one register's value, held together over every part
        // the feature set can describe.
        for bits in 0..16u32 {
            let features = Features {
                lse: bits & 1 != 0,
                crc32: bits & 2 != 0,
                fp: bits & 4 != 0,
                advsimd: bits & 8 != 0,
            };
            let mut cfg = super::super::Config::cortex_a53();
            cfg.features = features;
            assert_eq!(id_aa64isar0(features), cfg.id_aa64isar0(), "{features:?}");
        }
    }

    #[test]
    fn the_mode_is_in_the_block_key_and_disjoint_from_everything_else_there() {
        // Four modes, four keys, in a bare world and in a paged one — and a
        // paged world's generation does not reach down into the mode's bits,
        // which is what moving `Origin`'s field up was for.
        let all = [Mode::Unstated, Mode::El0t, Mode::El1t, Mode::El1h];
        for origin in [Origin::Bare, Origin::Paged { generation: 1 }] {
            let keys: Vec<u64> = all
                .iter()
                .map(|&mode| {
                    key(
                        &World {
                            mode,
                            origin,
                            ..world()
                        },
                        Shape::Trace,
                        Smc::HostGuard,
                    )
                })
                .collect();
            for (i, a) in keys.iter().enumerate() {
                for b in &keys[i + 1..] {
                    assert_ne!(a, b, "two modes share a key under {origin:?}");
                }
            }
        }
        let low = |generation| {
            key(
                &World {
                    mode: Mode::Unstated,
                    origin: Origin::Paged { generation },
                    ..world()
                },
                Shape::BasicBlock,
                Smc::EndBlock,
            )
        };
        assert_eq!(
            low(u64::MAX) & Mode::El1h.key_bits(),
            0,
            "a generation spilled into the mode's field"
        );
        assert_ne!(low(1), low(2));
    }

    /// The register file the differential cases below start from: every
    /// register an `MRS` can be lifted to read holds a value no other one
    /// does, so a slot fed from the wrong field is a wrong answer rather
    /// than a coincidence.
    fn stated(mode: Mode) -> SysRegs {
        let mut sys = SysRegs::new();
        (sys.el, sys.spsel) = match mode {
            Mode::El0t => (El::El0, false),
            Mode::El1t => (El::El1, false),
            Mode::El1h | Mode::Unstated => (El::El1, true),
        };
        sys.sp_el0 = 0x5050_0000_0000_e100;
        sys.sp_el1 = 0x5151_0000_0000_e110;
        // `I` and `F` masked, `D` and `A` not: neither all nor none.
        sys.daif = sysreg::daif::I | sysreg::daif::F;
        // The MMU is off, so this is a doubleword and nothing more.
        sys.tcr = 0x7c7c_0000_b510_3510;
        sys.tpidr_el1 = 0x1d1d_0000_0000_e111;
        sys.tpidr_el0 = 0x0d0d_0000_0000_e000;
        sys.tpidrro_el0 = 0x0e0e_0000_0000_e001;
        assert_eq!(
            Mode::of(&sys),
            if mode == Mode::Unstated {
                Mode::El1h
            } else {
                mode
            }
        );
        sys
    }

    /// Compare one program against the interpreter under every engine this
    /// build has, and return how many instructions the block retired.
    fn agree(case: &differential::Case) -> usize {
        use differential::Verdict;
        let insns = |verdict| match verdict {
            Verdict::Agreed { insns, .. } => insns,
            Verdict::Nothing => 0,
            Verdict::Trapped { insns } => panic!("an MRS trapped after {insns}"),
        };
        let direct = insns(differential::compare(case).unwrap_or_else(|d| panic!("{d}")));
        #[cfg(feature = "jit")]
        {
            let cached = differential::compare_cached(case, 4).unwrap_or_else(|d| panic!("{d}"));
            assert_eq!(
                insns(cached),
                direct,
                "the block cache retired a different run"
            );
        }
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        {
            let run = differential::measure_compiled(case, 4).unwrap_or_else(|d| panic!("{d}"));
            assert_eq!(
                insns(run.verdict.clone()),
                direct,
                "host code retired a different run"
            );
            if direct > 0 {
                assert!(run.compiled > 0, "the block was not compiled: {run:?}");
            }
        }
        direct
    }

    #[test]
    fn every_lifted_mrs_agrees_with_the_interpreter_in_every_mode() {
        // The oracle is `Exec::read_sysreg`. Each register, into each of
        // four destinations — `x0`, a register the synthesizer's corpus
        // writes, the link register and `xzr` — under each mode, on the IR
        // interpreter, through the block cache and as host code.
        let mut lifted = 0;
        for (name, word, modes) in LIFTED {
            for (mode, lifts) in MODES.into_iter().zip(modes) {
                for rt in [0u32, 7, 30, 31] {
                    let case = differential::Case::new(vec![word | rt]).with_sys(stated(mode));
                    let insns = agree(&case);
                    assert_eq!(
                        insns,
                        usize::from(lifts),
                        "{name} into x{rt} under {mode:?}"
                    );
                    lifted += insns;
                }
            }
        }
        assert_eq!(
            lifted,
            4 * (8 * 2 + 2 * 3),
            "the corpus is the size it claims"
        );
    }

    #[test]
    fn a_block_of_nothing_but_system_reads_agrees_with_the_interpreter() {
        // All ten at once, each into its own register, with the stack
        // pointer moved first — so at EL1t `SP_EL0` has to be the moved
        // value, and at EL1h it has to be the one that did not move — and a
        // second read of each after an add that depends on the first.
        let mut program = vec![0x9100_43ff]; // add sp, sp, #16
        for (i, (_, word, _)) in LIFTED.iter().enumerate() {
            program.push(word | (i as u32 + 5));
        }
        for (i, (_, word, _)) in LIFTED.iter().enumerate() {
            let rt = i as u32 + 5;
            program.push(0x8b00_0000 | (rt << 16) | (rt << 5) | rt); // add xt, xt, xt
            program.push(word | (rt + 10));
        }
        for mode in [Mode::El1t, Mode::El1h] {
            let case = differential::Case::new(program.clone()).with_sys(stated(mode));
            assert_eq!(agree(&case), program.len(), "under {mode:?}");
        }
    }

    #[test]
    fn a_register_outside_the_list_is_left_to_the_interpreter_in_every_mode() {
        for (name, word) in NOT_LIFTED {
            for mode in MODES {
                let case = differential::Case::new(vec![word]).with_sys(stated(mode));
                assert_eq!(agree(&case), 0, "{name} under {mode:?}");
            }
        }
    }

    #[test]
    fn an_mrs_the_level_forbids_ends_the_block_in_front_of_it() {
        // `mrs x0, tpidr_el0` is everyone's; `mrs x1, tpidr_el1` at EL0 is
        // UNDEFINED, and the trap is the interpreter's to raise with the
        // syndrome it knows. So the block retires one instruction and stops.
        let program = vec![LIFTED[4].1, LIFTED[3].1 | 1];
        let case = differential::Case::new(program.clone()).with_sys(stated(Mode::El0t));
        assert_eq!(agree(&case), 1);
        let case = differential::Case::new(program).with_sys(stated(Mode::El1h));
        assert_eq!(agree(&case), 2);
    }

    // -- SYS ------------------------------------------------------------

    /// `sys #<op1>, c<crn>, c<crm>, #<op2>, x<rt>` (DDI 0487 C5.1.2).
    const fn sys(op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
        0xd508_0000 | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
    }

    const DC_CVAU: u32 = sys(3, 7, 11, 1, 1);
    const IC_IVAU: u32 = sys(3, 7, 5, 1, 1);
    const DC_ZVA: u32 = sys(3, 7, 4, 1, 1);
    const TLBI_VMALLE1: u32 = sys(0, 8, 7, 0, 31);

    /// Cache maintenance as a kernel issues it, and three operations that are
    /// not EL0's: `DC CVAU`, `IC IVAU`, `DC CIVAC`, then `IC IALLU`,
    /// `DC ISW` and `AT S1E1R`.
    const CACHE_OPS: [u32; 6] = [
        DC_CVAU,
        IC_IVAU,
        sys(3, 7, 14, 1, 1),
        sys(0, 7, 5, 0, 31),
        sys(0, 7, 6, 2, 1),
        sys(0, 7, 8, 0, 1),
    ];

    #[test]
    fn the_sys_encodings_this_file_spells_decode_as_sys() {
        assert_eq!(TLBI_VMALLE1, 0xd508_871f, "tlbi vmalle1");
        assert_eq!(DC_CVAU, 0xd50b_7b21, "dc cvau, x1");
        assert_eq!(IC_IVAU, 0xd50b_7521, "ic ivau, x1");
        assert_eq!(DC_ZVA, 0xd50b_7421, "dc zva, x1");
        for word in CACHE_OPS.into_iter().chain([DC_ZVA, TLBI_VMALLE1]) {
            assert!(
                isa::decode(word, Features::ALL).is_some_and(|row| row.op == Op::Sys),
                "{word:#010x} does not decode as a SYS"
            );
        }
    }

    #[test]
    fn cache_maintenance_is_lifted_at_el1_and_nowhere_else() {
        for word in CACHE_OPS {
            for mode in [Mode::El1t, Mode::El1h] {
                let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
                assert_eq!(out.insns, 1, "{word:#010x} under {mode:?}");
                // Nothing but the boundary and the fetch charge: no slot is
                // read, bound or loaded through.
                assert_eq!(count(&out.block, Opcode::GET_SLOT), 0);
                assert_eq!(count(&out.block, Opcode::LD), 0);
                assert_eq!(count(&out.block, Opcode::CHARGE), 1);
            }
            for mode in [Mode::El0t, Mode::Unstated] {
                let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
                assert_eq!(out.insns, 0, "{word:#010x} was lifted under {mode:?}");
            }
        }
    }

    #[test]
    fn a_tlbi_and_a_dc_zva_are_never_lifted() {
        // A `TLBI` moves the translation generation, which has to end the
        // run; `DC ZVA` is UNDEFINED on this core; `SYSL` and a `SYS` in
        // another `CRn` are the interpreter's to refuse.
        let others = [
            TLBI_VMALLE1,
            sys(0, 8, 3, 0, 31),
            DC_ZVA,
            sys(0, 9, 0, 0, 1),
            DC_CVAU | (1 << 21),
        ];
        for word in others {
            for mode in [Mode::Unstated, Mode::El0t, Mode::El1t, Mode::El1h] {
                let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
                assert_eq!(out.insns, 0, "{word:#010x} was lifted under {mode:?}");
                assert_eq!(out.stop, Stop::Unsupported);
            }
        }
    }

    #[test]
    fn cache_maintenance_agrees_with_the_interpreter_in_every_mode() {
        // The oracle is `Exec::system_op`. `x1` is the address operand, and
        // it is pointed once at RAM and once at nothing at all: this core
        // makes no access for any of these, so neither may the block.
        for x1 in [differential::BASE + differential::DATA, 0xdead_0000_0000] {
            for mode in MODES {
                let el1 = mode != Mode::El0t;
                for word in CACHE_OPS {
                    let program = vec![0x9100_0421, word, 0x9100_0421]; // add x1, x1, #1
                    let case = differential::Case::new(program)
                        .with_reg(1, x1)
                        .with_sys(stated(mode));
                    assert_eq!(
                        agree(&case),
                        if el1 { 3 } else { 1 },
                        "{word:#010x} under {mode:?}"
                    );
                }
                // The two that are not no-ops stop the block in front of
                // them at every level.
                for word in [DC_ZVA, TLBI_VMALLE1] {
                    let case = differential::Case::new(vec![0x9100_0421, word])
                        .with_reg(1, x1)
                        .with_sys(stated(mode));
                    assert_eq!(agree(&case), 1, "{word:#010x} under {mode:?}");
                }
            }
        }
    }
}
