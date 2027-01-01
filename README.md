# rsemu-cpu-arm

[![CI](https://github.com/rsemu/rsemu-cpu-arm/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-cpu-arm/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-cpu-arm.svg)](https://crates.io/crates/rsemu-cpu-arm)
[![docs.rs](https://img.shields.io/docsrs/rsemu-cpu-arm)](https://docs.rs/rsemu-cpu-arm)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

ARM (A64, A-profile AArch32, v6-M/v7-M/v8-M) CPU core for the rsemu emulator.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

Add these dependencies to `Cargo.toml`.

```toml
[dependencies]
rsemu-core = "0.2"
rsemu-cpu-arm = { version = "0.4", features = ["cpu-arm-a64"] }
```

Put this in `src/main.rs` and run `cargo run` to check the registered classes.

```rust
use rsemu_core::machine::Catalog;

fn main() -> rsemu_core::Result<()> {
    let mut catalog = Catalog::new();
    rsemu_cpu_arm::register(&mut catalog)?;
    assert!(catalog.registry().get("cpu.arm.a64").is_some());
    Ok(())
}
```

Component features include `cpu-arm-a64`, `cpu-arm-a64-lift`,
`cpu-arm-aprofile`, `cpu-arm-aprofile-lift`, `cpu-arm-aprofile-vfp`, `cpu-arm-v6m`, `cpu-arm-v7m`,
`cpu-arm-v7m-fp`, `cpu-arm-v7m-lift`, `cpu-arm-v8m`.
The only default feature is `std`. See [Cargo.toml](Cargo.toml) for the full
feature list. For a `no_std` build with `alloc`, set `default-features = false`
on both dependencies and keep the component features you need.

The rsemu dependencies declared by this crate are `rsemu-float`, `rsemu-core`,
`rsemu-ir`, `rsemu-jit`.

## A-profile execution

The default `cpu.arm` engine is `interp`. Enable `cpu-arm-aprofile-lift`
and set `engine = "jit-host"` to translate hot ARM, Thumb-1 and Thumb-2
integer code, including ARMv6 media operations, and with
`cpu-arm-aprofile-vfp` the VFP instructions compiled code is made of. Add
`jit-x86` on x86-64 Linux or `jit-arm64` on AArch64 Linux or macOS for
native code. Without a native backend the same IR runs portably, which is
slower than the interpreter and is there to be compared with, not to be
run on. `engine = "jit"` selects portable IR explicitly.

The AArch32 host engine samples the system call exit mask when it first
tries to translate. A process with system call exits enabled gets a longer
warm-up so short-lived programs spend less time compiling their loader.
Loops can still chain into a successor after a few visits. A process
retries a short block quickly when a data page may have warmed up.
Whole machines back off longer between retries of short fragments such
as interrupt handlers that touch MMIO. These hints do not affect guest
cycles or snapshots.

In Thumb-2 a block holds 16-bit and 32-bit instructions and whole `IT`
blocks: data processing with every operand form, `MOVW`/`MOVT`, `ADR`, the
bit-field instructions, extends, `CLZ`, the byte reversals, packed
arithmetic, `SSAT`/`USAT`, `B`, `B<cond>`, `BL` and `CBZ`/`CBNZ`. `ITSTATE`
is exact at every instruction boundary, so a budget or an interrupt that
lands inside an `IT` block leaves what the interpreter leaves.

The translator keeps `NOP`, `YIELD`, `DBG` and the memory hints `PLD`,
`PLDW` and `PLI` inside ARM and Thumb blocks. Each instruction retains
its fetch cost and instruction boundary, including its slot in an `IT`
block. A preload issues no data access in this model. ARM and Thumb
blocks also handle `DSB`, `DMB` and `ISB`. Both data barriers issue a
full host fence in the interpreter and translated code, including the
older CP15 data barrier operations in the interpreter. `ISB` orders
instruction fetch and needs no data fence. `WFI`, `WFE` and
`SEV` return to the interpreter to handle waiting and event delivery.

Loads and stores are translated in both instruction sets, conditional
ones and those in an `IT` block included: `LDR`/`STR` of words, halfwords
and bytes with every addressing mode and writeback, the signed loads,
`LDRD`/`STRD`, PC-relative literals, and `LDM`/`STM`/`PUSH`/`POP`. A block
can serve an access within a single resident 1 KiB translation (or with
the MMU off) and a single plain memory span. Stores require writable RAM.
A store into the running block ends the run at the next instruction.

An ordinary unaligned word or halfword load or store can also stay in the
block under ARMv7 or ARMv6 with `SCTLR.U` when alignment checking is off.
The engine counts a cycle per byte. Use `--only t2-unaligned --stats` to
measure this path. The interpreter still handles page crossings, strict
alignment, legacy rotation, devices and unaligned transfers on a shared
address space. On a solo core, an external exclusive monitor still gets
each byte of an unaligned store in order. Ordinary loads can stay in the
block with that monitor attached. A fault on the second page can leave
the first bytes of a store written.

What writes the PC ends a block and is part of it: `BX`, `BLX`, `LDR pc`,
`POP {…, pc}` and `LDM` with the PC, `TBB`/`TBH`, and `MOV pc, Rm` (in ARM
state the ALU forms from ARMv7 on). An interworking one leaves in the
state bit 0 of its target selects, and the next block is looked up for
that state. `MUL`, `MLA`, `MLS` and the long multiplies charge the cycles
their multiplier costs the interpreter, one to four; `SDIV`/`UDIV` have
the architecture's results for a zero divisor and for the overflowing
quotient. A conditional instruction whose shift amount is in a register is
translated too.

With `cpu-arm-aprofile-vfp`, VFP is translated in both instruction sets and
both precisions: `VLDR`/`VSTR`, `VLDM`/`VSTM`/`VPUSH`/`VPOP`, `VMOV`
between registers, of an immediate and to and from core registers
(including either word of a double or a pair of consecutive singles),
`VABS`/`VNEG`, `VADD`/`VSUB`/`VMUL`/`VNMUL`/`VDIV`, the multiply
accumulates, `VSQRT`, `VCMP`/`VCMPE`, the conversions between the
precisions and to and from integers, and `VMRS` of `FPSCR` (to the flags
too). The arithmetic is the interpreter's own functions, called with
`FPSCR`, so results, the rounding mode, default-NaN, flush-to-zero and the
cumulative exception bits are the interpreter's bit for bit. A block
holds them only in a run that began with the unit enabled, both
coprocessors granted at the run's privilege and `FPSCR.Len`/`Stride`
zero; in any other run the same instructions are the interpreter's, which
is where they trap.

With `cpu-arm-aprofile-neon`, A32 and Thumb-2 blocks also handle
`VLD1` and `VST1` of one through four whole D registers, with byte,
halfword, word or doubleword elements and all three writeback forms.
Two word accesses per register suffice on aligned little-endian RAM.
The cycle count still reflects each element access. The interpreter
handles unaligned addresses, alignment faults, device memory and
big-endian mappings. The shared register file stays in the interpreter
when `CPACR` disables Advanced SIMD on a part that has it.

Blocks can also duplicate a core register or vector lane with `VDUP`,
move bytes and halfwords between a core register and a lane, and apply
`VMOV`, `VMVN`, `VORR` and `VBIC` immediates. The logical register forms
are `VAND`, `VBIC`, `VORR` (including the `VMOV` alias), `VORN`, `VEOR`,
`VBSL`, `VBIT` and `VBIF`. Both D and Q widths use the same register
slots as scalar VFP.

Integer blocks also support wrapping `VADD` and `VSUB`, register
`VCEQ` and `VTST`, signed and unsigned `VCGE`, `VCGT`, `VMIN` and `VMAX`,
byte extraction across two vectors with `VEXT`,
and immediate shifts `VSHL`, `VSHR`, `VSRA`, `VSLI` and `VSRI`.
Arithmetic and shifts handle lanes from 8 to 64 bits. The comparisons
handle 8, 16 and 32 bits. Rounding and saturating forms still use
the interpreter.

Still interpreted: page walks, exceptions and returns from them (the `S`
forms that write the PC, `LDM … ^`), the ALU writing the PC in ARM state
before ARMv7 and with a register-specified shift, `ADD pc, Rm` in Thumb
state, `BLX pc`, `STM` of the PC, a block transfer that writes back a base
it also transfers or has an empty list, the unprivileged and exclusive
forms, multiplies and divides that name the PC, the halfword and dual
multiplies, system instructions (`MRS`/`MSR`, `CPS`, `SVC`), coprocessor
and other Advanced SIMD instructions (including single-lane and
interleaved transfers), and of VFP
`VMSR`, the other system registers, the fixed-point and half-precision
conversions, the moves of one word of a double and the Armv8 additions.
No block runs while an
access watch is attached or with `CPSR.E` set. Single stepping always uses
the interpreter. Snapshots can be restored on another engine.

Measured with `benches/arm32_dispatch` on x86-64 (`jit-x86`), as host
instructions inside `run_budget` per guest instruction under callgrind
over a million guest instructions, which does not depend on the host's
load:

| workload | `interp` | `jit-host` |
| --- | --- | --- |
| `t2-int` (Thumb-2 integer code, `IT`, calls) | 531 | 64 |
| `t2-sha` (SHA-256 round) | 563 | 36 |
| `t2-mem` (loads and stores in a frame) | 692 | 109 |
| `t2-lz` (byte-wise copy loops) | 601 | 104 |
| `t2-call` (calls through pointers, `PUSH`/`POP {…, pc}`) | 590 | 115 |
| `t2-switch` (`TBB`/`TBH` dispatch) | 582 | 107 |
| `t2-cond` (conditional loads and stores in `IT` blocks) | 554 | 63 |
| `t2-mul` (`MUL`, `MLA`, `UMULL`, `UDIV`) | 546 | 92 |
| `t2-copy` (word copy and fill, `LDM`/`STM`) | 851 | 220 |
| `t2-vfp` (`VLDR`/`VSTR`, double arithmetic, `VCMP`) | 866 | 231 |
| `t2-fcall` (calls saving `D8`/`D9`, `VPUSH`/`VPOP`) | 918 | 187 |
| `t2-neon` (copy through `VLD1`/`VST1`) | 3496 | 367 |
| `t2-lanes` (Q register arithmetic, shifts, masks, `VEXT`) | 1347 | 33 |
| `call` (ARM, `BL`/`BX lr`, `POP {…, pc}`) | 446 | 86 |
| `mem` (ARM loads and stores) | 673 | 128 |
| `a9-alu` (ARM data processing) | 469 | 52 |

In wall time on a heavily loaded host (medians of five runs of twenty
million instructions, load average about 41, where rows of unchanged code
moved by a fifth between two runs), and before the stores' dirty-log note
and VFP were what they are in the table above, that was 31 to 41 MIPS for `interp` on
the Thumb-2 rows, and for `jit-host` 756 (`t2-sha`), 459 (`t2-int`), 348
(`t2-mul`), 327 (`t2-cond`), 244 (`t2-mem`), 229 (`t2-lz`), 206
(`t2-switch`) and 204 (`t2-call`).

The AArch32 dispatcher keeps 8,192 source records in 2,048 sets of four.
Frequently visited functions that map to the same set can keep their
translation keys across calls. The most recently admitted source stays
at the front of its set. A later visit still checks the mapping, execution
mode and source words before reusing a translation. To exercise both
collisions and a code rewrite, run
`cargo test --release --all-features colliding_sources`.

A block is entered after its source bytes are compared with the bytes it
was made from, once for each run rather than once for each entry: an entry
the run has already checked is taken again without the comparison until
the run stores into a page that holds checked code. A block the run has
already entered is entered again from generated code itself, with no call
into the dispatcher, for as long as nothing stands in the way that the
dispatcher would have looked at (the tick allowance, an interrupt line, a
store into checked code, an open `IT` block, a regime another core moved);
and the ticks a stretch of a block charges are added to the count by the
block's own code.

Native A-profile code can read or write an aligned operand directly
when the entire 1 KiB region is plain RAM with suitable permissions.
With the MMU on, each subpage must already be resident in the core TLB
at the current privilege for that access direction. A walk admits only
the translation it checked. Adjacent subpages may map to another frame,
require different permissions or reach a device. Their first accesses
still take the same walks and charge the same cycles as the interpreter.

A user-mode embedder that already resolves data addresses in its own
page map can implement `Mmu::translate_direct` alongside `regime_stamp`.
This lets a translated block continue through a data TLB miss. Return
`Some(pa)` only for an exact, permission-checked translation that costs
no guest bus reads and has no guest-visible side effects. Return `None`
for faults, descriptor walks or any other case that needs the normal
interpreter path. Keep the same 1 KiB mapping granularity and advance
the regime generation and stamp when the mapping changes. The built-in
CP15 models still charge descriptor reads in the interpreter.

Schedule CPU attachment and detachment between runs. While a second
CPU is registered, A-profile and A64 native code use memory callbacks.
Once the last peer leaves, the remaining CPU can resume direct accesses
on its next run, even for translations cached during shared execution.
Ordinary writes retain their monitor guards. Direct stores still mark
the dirty log, notify exclusive monitors and check for writes
to translated code. The core can reuse a dirty mark within a run only
inside the same logging unit and subpage.

What bounds each row now:

- `t2-copy`, `t2-mem`, `t2-lz`, `mem`, `t2-fcall`: the call every inline
  store still makes to the core, which `rsemu-jit` makes for each one —
  about 65 host instructions a store for the exclusive monitors and the
  check against translated code — and, for the rows that call and return,
  the next item.
- `t2-call`, `t2-switch`, `call`, `t2-int`: the step between two blocks
  when the target is a value (a return, a call through a register, a
  table branch), about 115 host instructions inside `rsemu-jit`'s jump
  cache.
- `t2-vfp`, `t2-fcall`: the arithmetic itself, which is software floating
  point (`rsemu-float`) at several hundred host instructions an
  operation, and the call that reaches it.
- `t2-neon`: each four-register transfer uses eight word accesses.
  Each store still needs the same checks as in `t2-copy`.
- `t2-lanes`, `t2-sha`, `t2-alu`, `t2-cond`, `t2-mul`, `a9-alu`: the generated code,
  and for short blocks the bookkeeping around each conditional branch
  inside a block.
- `mmu-v5` and `mmu-v7` touch only the first kibibyte of each of 64
  pages. Once those translations are resident the native engine can
  serve the loop directly. The initial walks are included in the timing.

Compare the engines on the same instruction stream and final state with

```sh
cargo bench --bench arm32_dispatch --features cpu-arm-aprofile-lift,cpu-arm-aprofile-neon,jit-x86 -- --engine interp
cargo bench --bench arm32_dispatch --features cpu-arm-aprofile-lift,cpu-arm-aprofile-neon,jit-x86 -- --engine jit-host
```

Add `--quantum 28` to exercise short scheduling intervals. The default
is 10,000 ticks. The `irq` workload keeps its fixed 250-tick interrupt
period. Both the reference run and the selected engine use the same
interval, so compare fingerprints at matching settings.

Short runs spend more time verifying that a translated block still
matches guest memory. The engine now compares full groups of four Thumb
halfwords or two ARM words and checks any remaining Thumb pair together.
On x86-64 with `--engine jit-host --insns 1200000 --reps 1`, Callgrind
counted 3.2–6.1% fewer host instructions inside `run_budget` at 28 ticks
across `t2-int`, `t2-cond`, `t2-lz`, `t2-mem`, `mmu-v5` and `mmu-v7`.
At 10,000 ticks the reduction was 0.08–0.69%. These are instruction
counts for the six loops, with interpreter calibration excluded.

The software TLB defaults to 256 entries each for instruction fetches,
reads and writes. For a larger working set, try `tlb-entries = 4096` on
`cpu.arm`, `Arm::with_tlb_entries(4096)?` in Rust or `--tlb-entries 4096`
in this benchmark. The `mmu-wide` workload visits 256 pages over a
megabyte. Use `--only mmu-wide --stats` to see the effect on page walks.
Powers of two from 256 through 4096 are accepted.
Each slot still covers exactly one KiB. More slots consume memory and
can reduce the guest cycles spent walking page tables. Keep this setting
the same when comparing engines or replaying a recording.

Use `--only t2-order --stats` to exercise signed and unsigned lane
comparisons and min/max selection with both D halves of a Q register.
Use `--only t2-hints --stats` to measure a running sum over a word
array with a prefetch and an alignment NOP in each iteration.
Add `--only mmu-v7 --stats` to show TLB hits and misses, block counts,
interpreter steps, jump table entries and direct loads and stores for
the first repetition. Counters are printed to stderr after timing.
Embedders can read the same counters with `Arm::tlb_stats()` and, with
`cpu-arm-aprofile-lift`, `Arm::jit_stats()`, `Arm::jit_jumped()` and
`Arm::jit_inlined()`. These diagnostics are excluded from checkpoints.

### Returning to guest user mode

A host that handles a system call or switches tasks outside the guest
can issue the equivalent of `CLREX` through `aprofile::Arm::clear_exclusive()`
or `a64::Cpu::clear_exclusive()`. Call it on the stopped CPU when the
kernel would discard that task's reservation. The next store-exclusive
needs a fresh load-exclusive to succeed. The call leaves the PC, guest
clock and other cores alone. Hosts that only need this operation can
use the address space's built-in monitor without installing a separate
global monitor for every store.

On AArch32 a snapshot preserves the local monitor tag. The address
space reservation and the bytes against which a store must compare
are transient. After restore, an interrupted exclusive pair retries.

### Device diagnostics

`Machine::diagnostics()` includes `cycles`, `cycle_debt`, `tlb_hits` and
`tlb_misses` on AArch32 and AArch64. AArch32 also reports the configured
`tlb_entries` per access kind. When a translated engine is active, compare
`jit_retired` and `jit_interpreted` for the split of guest instructions.
`jit_blocks` counts entries and `jit_compiled` counts entries executed as
host code. The direct access counters `jit_fast_loads` and
`jit_fast_stores` omit accesses handed back to the core. Take deltas
over one continuous run. TLB and JIT statistics are host observations
and do not rewind with a guest checkpoint.

### Cortex-A53 in AArch32

With `cpu-arm-aprofile-vfp`, select `cpu = "cortex-a53-a32"` on
`cpu.arm`. The supported subset includes A32 and T32 through ARMv7-A,
integer divide, short-descriptor translation and VFPv3-D32. Both A53
presets also support the Armv8-A acquire/release instructions in A32
and T32. LDA and STL transfer bytes, halfwords or words. LDAEX and
STLEX use the exclusive monitor and also support doublewords.
Both presets also implement scalar VFMA, VFMS, VFNMA and VFNMS and the
Armv8 scalar additions for single and double precision: VSEL, VMAXNM,
VMINNM, VRINTA, VRINTN, VRINTP, VRINTM, VRINTZ, VRINTR, VRINTX, VCVTA,
VCVTN, VCVTP, VCVTM and VCVTB and VCVTT between half and double precision.
FPSID, MVFR1 and MVFR2 read as the Cortex-A53's, with the Advanced SIMD
fields clear on the preset without it.
The part reports its own MIDR and the implemented feature subset.
AArch64 transitions, EL2, EL3 and LPAE are outside it. Advanced SIMD is
the opt-in preset below.
CP14 answers the AArch32 debug registers an operating system probes:
identification, the OS lock, `DBGDSCR`, vector catch and the six breakpoint
and four watchpoint pairs read back what is written. They are storage and
no debug event is generated, so a hardware breakpoint never fires.
`ID_DFR0.CopDbg` reads 6.

The physical and virtual Generic Timer counters share an epoch and
have zero offset. Set `cntfrq` in Hz (default 1 GHz) and `cntdiv` in
core cycles per counter tick (default 1). The active-high outputs
`cntp` and `cntv` drive the CPU IRQ directly unless routed to an
interrupt controller. Set a distinct `cpu-id` on each sibling.
Cores in the same machine and `cluster-id` exchange SEV events and
inner-shareable TLB invalidations.

### A counter several cores share

Each core derives the count from its own cycles, which is reproducible
and right for one core. An embedder whose guest expects one system
counter across cores (the threads of a user-mode process, each on a core
of its own) attaches the same `counter::CounterSource` to every one, with
`a64::Cpu::attach_counter` or `aprofile::Arm::attach_counter`:

```rust,ignore
use rsemu_cpu_arm::counter::ClockCounter;

// `clock` is the embedder's `rsemu_core::sched::HostClock`: the host's
// monotonic clock, or one it steps itself for a run that must repeat.
let counter = Arc::new(ClockCounter::new(clock, 24_000_000));
for cpu in &cores {
    cpu.attach_counter(counter.clone());
}
```

`CNTPCT`/`CNTVCT` then read the source, `CNTFRQ` reads its rate when it
has one (`ClockCounter` does; a plain `AtomicU64` the embedder advances
does not, and the configured `cntfrq` stands), and `cntdiv` is unused.
The timers compare against the source's count: the core looks when a run
begins, when a timer register is written and every `counter::POLL` (1024)
cycles while a timer is enabled and unmasked, the same places under every
engine. The crate reads no host clock of its own, and the source is
wiring: snapshots are byte-identical with and without one.

### Optional AArch32 Advanced SIMD

Enable `cpu-arm-aprofile-neon` and select `cpu = "cortex-a53-a32-simd"`
(or `"cortex-a53-a32-crypto"`, below) on `cpu.arm` or use
`Config::CORTEX_A53_A32_SIMD`. This preset requires
its own CP15. The normal A53, A9 and ARM1176 presets keep their existing
behavior. SIMD shares the VFP register file and snapshot layout. Access
requires CPACR permissions for CP10 and CP11, both disable bits clear
and FPEXC.EN set. Both translated engines use interpreter fallback.

A userspace built for a Cortex-A53 uses Advanced SIMD without probing for
it, in its dynamic loader and C library, so a Linux distribution for the
part needs this preset.

The implementation follows Arm DDI 0406C A7.4, A7.7, A7.8, A8.8 and B1.11.1
and the Armv8 additions of DDI 0487 F6.1, for A32 and T32.

- Three-register logical operations, including bit selection and insertion.
- Integer VADD, VSUB, VMUL, VMLA, VMLS, VCEQ, VCGE, VCGT, VTST, VMAX, VMIN,
  VABD, VABA, VHADD, VRHADD, VHSUB and polynomial VMUL.
- Saturating VQADD, VQSUB, VQDMULH, VQRDMULH, VQABS and VQNEG, and the
  register shifts VSHL, VRSHL, VQSHL and VQRSHL. Saturation sets FPSCR.QC.
- Shifts by immediate: VSHR, VSRA, VRSHR, VRSRA, VSRI, VSLI, VSHL, VQSHL
  and VQSHLU, and the narrowing VSHRN, VRSHRN, VQSHRN, VQRSHRN, VQSHRUN and
  VQRSHRUN.
- Widening and narrowing: VMOVL, VSHLL, VMOVN, VQMOVN, VQMOVUN, VADDL,
  VSUBL, VADDW, VSUBW, VADDHN, VRADDHN, VSUBHN, VRSUBHN, VABAL, VABDL,
  VMLAL, VMLSL, VMULL (integer and polynomial), VQDMULL, VQDMLAL and
  VQDMLSL.
- Multiplication by a scalar lane: VMUL, VMLA, VMLS, VMULL, VMLAL, VMLSL,
  VQDMULH, VQRDMULH, VQDMULL, VQDMLAL and VQDMLSL.
- Two-register operations: VPADDL, VPADAL, VCLS, VCLZ, VCNT, VMVN, VABS,
  VNEG and the comparisons with zero.
- Single-precision VADD, VSUB, VMUL, VMLA, VMLS, VFMA, VFMS, VABD, VABS,
  VNEG, VMAX, VMIN, VMAXNM, VMINNM, VPADD, VPMAX, VPMIN, the comparisons
  including VACGE and VACGT, VRECPE, VRSQRTE, VRECPS, VRSQRTS, VRINT with
  each rounding, and VCVT to and from integers and fixed point, with each
  directed rounding, and to and from half precision. These use the
  standard FPSCR value and accumulate exception flags in FPSCR.
- VMOV, VMVN, VORR and VBIC with modified immediates.
- VDUP from a core register or vector lane, and VMOV between a core register and a lane.
- Byte table lookups (VTBL and VTBX) and extraction (VEXT) across vectors.
- VREV16, VREV32 and VREV64 within each D or Q register.
- VSWP, VTRN, VZIP and VUZP on D and Q registers.
- Integer VPADD, VPMIN and VPMAX on pairs of 8, 16 or 32-bit lanes.
- VLD1–VLD4 and VST1–VST4 of whole registers, single lanes and, for loads,
  all lanes, with optional post-indexing, alignment and memory faults.

Half-precision arithmetic is absent and raises Undefined: `MVFR1` reports
the half-precision conversions only, which is what a Cortex-A53 has.

### AArch32 CRC32 and the Cryptographic Extension

Every Cortex-A53 AArch32 preset executes `CRC32B`/`H`/`W` and
`CRC32CB`/`CH`/`CW` in A32 and T32 and reports them in `ID_ISAR5`; they are
core-register instructions and need no vector unit.

The Cryptographic Extension -- `AESE`, `AESD`, `AESMC`, `AESIMC`, `SHA1C`,
`SHA1P`, `SHA1M`, `SHA1H`, `SHA1SU0`, `SHA1SU1`, `SHA256H`, `SHA256H2`,
`SHA256SU0`, `SHA256SU1` and `VMULL.P64` -- is a construction choice on
the SIMD part, because it is one on the hardware (the BCM2837 of a
Raspberry Pi 3 or Zero 2 W has the CRCs and no cryptography). Select
`cpu = "cortex-a53-a32-crypto"`, or call `Arm::with_crypto(true)` on a
core built from `Config::CORTEX_A53_A32_SIMD`. `cortex-a53-a32-simd`
stays without it: the instructions are Undefined there and `ID_ISAR5`
says so. `Arm::features()` reports what a built core executes, named as
Linux names the `HWCAP`/`HWCAP2` bits, and `Features::id_isar5()` is the
register a guest reads.

| part | Advanced SIMD | CRC32 | AES, PMULL, SHA1, SHA2 | `ID_ISAR5` |
|---|---|---|---|---|
| `cortex-a53-a32` | no | yes | no | `0x00010000` |
| `cortex-a53-a32-simd` | yes | yes | no | `0x00010000` |
| `cortex-a53-a32-crypto` | yes | yes | yes | `0x00011120` |

## Restoring input wires

When loading devices individually, call `Device::after_load` once the saved
wire levels have reached all inputs. `Machine::load` does this automatically.
A-profile cores keep any reset saved at the checkpoint, discarding reset
requests from the later run and transient hold releases during restore.
Cortex-M cores using `ArmV7m` keep the saved reset and event state even
when an already high `reset` or `rxev` input is announced again. These
checks leave the snapshot layout unchanged.

## Developing

Clone [rsemu-dev](https://github.com/rsemu/rsemu-dev) and run these commands
from its root.

```sh
./clone-all.sh
cd crates/rsemu-cpu-arm
cargo test --all-features
```

The script checks out the crates side by side and writes
`crates/.cargo/config.toml`. Run Cargo inside the crate directory to use
the local dependencies. Each checkout has its own Git history.

See [the project guidelines](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md)
for design rules, source provenance and commit conventions.

## License

MIT. See [LICENSE](LICENSE).
