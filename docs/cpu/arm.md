# ARM

Consumed by: `cpu/arm/aprofile` (ARMv5TE, and ARMv7-A's A32 and T32 (Thumb-2)
instruction sets with VFPv3, and AArch32 Advanced SIMD on the Cortex-A53),
`cpu/arm/v7m` (ARMv6-M, ARMv7E-M and Armv8-M Mainline, Cortex-M0/M0+/SC000/M3/SC300/M4/M7/M33/M35P), `cpu/arm/a64` (ARMv8-A AArch64).

## Primary

| Source | Covers | Access |
| --- | --- | --- |
| Arm Architecture Reference Manual for A-profile (DDI 0487) | AArch64 and AArch32: instruction set, exception model, MMU/translation regimes, the memory model | `developer.arm.com/documentation/ddi0487/latest/` **[browser]** |
| Arm ARM for ARMv7-A/R (DDI 0406) | The ARMv7 architecture, for the 32-bit cores; part B3 (VMSA) and B4 (the CP15 registers) for `cp15v7.rs` |
| Cortex-A9 TRM (DDI 0388), Cortex-A9 MPCore TRM (DDI 0407) | The A9's identification values, `SCTLR` reset value, cache geometry, `ACTLR`, the power control register, and `CBAR`/`PERIPHBASE` | `developer.arm.com/documentation/ddi0406/latest/` **[browser]** |
| Arm ARM, ARMv5 and ARMv5TE (DDI 0100) | The **v5 architecture**: A32 and Thumb encodings, the seven modes, the exception model, and part B's CP15 register map, VMSAv5 translation table walk, domain model, access permissions and fault-status encodings | developer.arm.com **[browser]** |
| ARM926EJ-S TRM (DDI 0198) | The implementation-defined half of the above: the main ID and cache type register values, the c7 `test and clean` behaviour, the TCM status register, and the instruction cycle timings | developer.arm.com **[browser]** |
| GIC Architecture Specification (IHI 0069) | Generic Interrupt Controller v3/v4 — required by any modern ARM board | `developer.arm.com/documentation/ihi0069/latest/` **[browser]** |
| Arm ARM for ARMv7-M (DDI 0403) | The **M profile**: T32 only, Handler/Thread modes, the exception model and `EXC_RETURN`, the NVIC/SCB/SysTick/MPU register map at `0xE000E000`, PMSAv7, and the **FPv4-SP/FPv5 extension**, FPv5-DP's `.F64` forms included — A2.5 for `FPSCR` and the data types, A6.4/A7.5 for the encodings, A7.7 for the per-instruction pseudocode, B1.5.7 for `FPCCR`/`FPCAR`/`FPDSCR` and lazy state preservation | `developer.arm.com/documentation/ddi0403/latest/` **[browser]** |
| Armv8-M ARM (DDI 0553) | The **Cortex-M33's architecture**: the stack-limit checks (`MSPLIM`/`PSPLIM`, `UFSR.STKOF`), the v8-M `EXC_RETURN`, the load-acquire/store-release family, `TT`, PMSAv8 (base/limit regions, `MAIR`), and the Security Extension this repository does not model | `developer.arm.com/documentation/ddi0553/latest/` **[browser]** |
| ARMv6-M ARM (DDI 0419E) | The **Cortex-M0 family's architecture**: the v6-M Thumb subset (A5's encoding tables), the one-fault exception model (B1.5), the v6-M SCB/NVIC subset, SysTick and PMSAv6 (B3), `MRS`/`MSR`/`CPS` (B4) | `developer.arm.com/documentation/ddi0419/latest/` (a free PDF) |
| Cortex-M0 TRM (DDI 0432C), Cortex-M0+ TRM (DDI 0484C) | `CPUID`, the implementation options (VTOR, MPU, unprivileged support, SysTick, multiplier), the instruction cycle counts | developer.arm.com |
| SecurCore SC000 TRM (DDI 0456) | **Not public** (SecurCore NDA). What `Config::SC000` rests on instead is stated in its documentation and in `tests/conformance/ledgers/cpu-arm-v6m.txt` | — |
| SecurCore SC300 TRM | **Not public** (SecurCore NDA). `Config::SC300` is the Cortex-M3's options plus CMSIS `core_sc300.h`'s `VTOR` width; the gaps are in `tests/conformance/ledgers/cpu-arm-v7m.txt` | — |
| CMSIS-Core `core_sc000.h`, `core_sc300.h`, `core_cm3.h` (Apache-2.0) | The SecurCore register layouts the TRMs would otherwise give: which SCB/SCnSCB registers exist, the `VTOR` field widths (`TBLBASE` at bit 29 and `TBLOFF` `[28:7]` on the SC300 and pre-r2p1 Cortex-M3), the IMPLEMENTATION DEFINED `SFCR` at `0xE000EF90` | `github.com/ARM-software/CMSIS_5`, `CMSIS/Core/Include/` |
| Cortex-M4 TRM (DDI 0439), Cortex-M7 TRM (DDI 0489), Cortex-M33 TRM (100230) | The implementation-defined values a guest can see: `CPUID`, `MVFR0`/`MVFR1`/`MVFR2`, how many priority bits, how many MPU regions, instruction timings | developer.arm.com **[browser]** |
| Cortex-M35P TRM (100883) | **Available from Arm on request only.** `Config::CORTEX_M35P` rests on the public Security Target below; the gaps are in `tests/conformance/ledgers/cpu-arm-v8m.txt` | — |
| *Arm Cortex-M35P r1p1 Lite Security Target* (PJDOC-466751330-13922) | The M35P's revision (r1p1) and configuration options: the MPU, Security, FPU and DSP extensions, the optional 2-way 2-16 KiB instruction cache, 1-480 interrupts, 8-256 priority levels (§1.4) | `commoncriteriaportal.org` (a free PDF) |
| PrimeCell UART (PL011), TRM DDI 0183 | The UART every ARM virtual board exposes | developer.arm.com **[browser]** |

Arm's site blocks automated fetches but the documents are free to download after
a no-cost account. They are the only authoritative source; there is no good
secondary reference for the exception model.

## Implementation notes

- **The memory model is the reason ARM is hard for us**, not the instruction
  set. AArch64 is weakly ordered; emulating a TSO guest (x86) on it, or emulating
  it on a TSO host, both require deliberate barrier placement. DDI 0487's memory
  model chapter plus the Cambridge material in
  [`../techniques/memory-models.md`](https://github.com/rsemu/rsemu-ir/blob/master/docs/techniques/memory-models.md) are the
  sources.
- Exception levels, the translation regimes (EL0/1/2/3, stage 1 and stage 2),
  and `TTBR0`/`TTBR1` splitting all need modelling before Linux boots.
- **VMSAv5 is a much smaller machine than VMSAv6, and the difference is worth
  keeping in view.** v5 has one `TTBR`, no ASIDs, no supersections, no TEX
  remap and no execute-never bit, so a context switch is a full TLB flush and
  every permission decision is two `AP` bits against c1's `S` and `R`. v6
  changes the descriptor format itself, which is why `cp15.rs` is written for
  v5 rather than "for ARM" — an `Arch` construction property selects the walk,
  and a second walk goes beside the first rather than inside it.
- **That second walk is `cp15v7.rs`**, the Cortex-A9's CP15 (DDI 0406C B3.5
  for the walk, B3.12/B3.13 for the check order and the five-bit fault
  status, B4.1 for the registers; DDI 0388 chapter 4 for the part's values).
  Four decisions in it are worth knowing before touching it. *No ASID tags:*
  the core's TLB is flushed on every `CONTEXTIDR`, `TTBR`, `TTBCR`, `DACR`
  and `SCTLR` write, which makes `nG` correct by construction at the cost of
  a refill per context switch. *Inner-shareable TLB operations broadcast only
  to cores joined with `Arm::join_cluster`:* `ID_MMFR3` advertises hardware
  broadcast, so an OS will not send the IPI that would cover a missing join,
  and every MPCore machine must join its cores pairwise. *The ID registers
  tell the truth about this core, not the silicon,* where the two differ:
  `ID_PFR0` reports no ThumbEE and `ID_DFR0` no CP14 debug, because
  advertising either sends a kernel into CP14 accesses that trap. *User-mode
  CP15 access is decided by the coprocessor* — `CpOp::privileged` carries the
  mode — because only the coprocessor knows that `TPIDRURO` is readable and
  `SCTLR` is not; the ARMv5 CP15 ignores the field, as it always allowed User
  mode through.
- **Thumb-2 on the A profile is a second encoding of instructions the core
  already executes.** `aprofile/thumb2.rs` decodes a 32-bit T32 instruction
  into the same `isa::Insn` an A32 word produces — `ADD.W r0, r1, r2, LSL #3`
  and A32's `ADD r0, r1, r2, LSL #3` are one value, run by one arm of the
  interpreter — and adds variants only where T32 genuinely differs: the
  modified immediate (`Operand::Const`, because an odd rotation or a
  replicated byte has no A32 spelling), `ORN`, `LDRT` with an offset and no
  writeback (`Index::Unprivileged`), `LDRD`/`LDREXD` with independent
  registers, and `TBB`/`TBH`. The coprocessor space is decoded by the A32
  decoder itself, since T32's bits 27..0 are the A32 encoding there (DDI 0406C
  A6.3.18), so CP15 and VFP need nothing Thumb-specific. What *is* Thumb's
  own: `ITSTATE` lives in `CPSR[26:25,15:10]` where the architecture puts it,
  so exception entry and return carry it for free; a 16-bit data-processing
  instruction inside an `IT` block sets no flags; an Undefined Instruction
  in Thumb state links to the instruction plus **two** even when it is 32
  bits wide (B1.9's offset table — Linux's `__und_usr` relies on it); `SVC`
  inside a block saves the *advanced* `ITSTATE` while every other exception
  saves the unadvanced one; and every PC-relative address is taken from
  `Align(PC, 4)`. The profile-independent rules — which halfwords start a
  32-bit instruction, `ThumbExpandImm_C`, the `ITSTATE` walk — are in
  `cpu/arm/t32.rs`, shared with `v7m`.
- **The M profile is a different architecture, not a subset.** There is no ARM
  state, so no A32 decoder; the exception model is hardware register stacking
  with `EXC_RETURN` rather than banked modes; the interrupt controller is *inside
  the core* rather than a GIC beside it; and protection is PMSAv7 regions rather
  than a translation table. `cpu/arm/v7m` shares the `arm` family module with the
  A-profile core and nothing else. Its board is
  [`../platforms/stm32f407.md`](https://github.com/rsemu/rsemu-dev-stm32/blob/master/docs/platforms/stm32f407.md), which also records
  how a peripheral raises an interrupt when the NVIC has no wire of its own.
- **Bit-banding is the core's, not the board's.** Cortex-M3 and Cortex-M4
  alias the low megabyte of SRAM bit-by-bit at `0x22000000` and the low
  megabyte of the peripheral map at `0x42000000`; Cortex-M7 does not. The
  remap happens in the *processor's* bus matrix, so it is a `Config` flag on
  `cpu.arm.v7m` and a step in `exec.rs`'s data path — never a region a
  `.machine` file maps. Three consequences follow from putting it there and
  each is wrong anywhere else: the alias reaches whatever is mapped at the
  target, MMIO with read side effects included; it exists on a board that
  puts its SRAM somewhere other than `0x20000000`, because the alias is an
  address-map fact rather than a memory fact; and it disappears with the part
  rather than with the board. The bus matrix is *downstream of the MPU*, so
  an MPU region covering `0x20000000` does not cover `0x22000000` — real
  firmware has to describe both windows, and so does ours. A bit-band write
  is a read-modify-write of the target word under the space's `BusLock`, so a
  device sees exactly one read and one write and no other master gets in
  between. Because only the core knows whether the windows are there,
  it says so: a core that decodes them publishes a `v7m::BitBanding` under
  `Device::export(v7m::BIT_BAND)` and one that does not publishes nothing.
  The same core publishes the same two windows as an
  `rsemu_core::bitband::BitBands` under the core-owned
  `ExportId::BIT_BAND`, which is the id a consumer that depends on no CPU
  family asks (`BitBands::of(device)`); the crate's own id stays answered.
  That is the door for a consumer holding a `dyn Device` — a debugger stub
  arming a watchpoint on the alias words of a watched byte — which until
  then could only infer the answer from what the board had mapped there.
- **The M profile's FPU is a different shape too.** FPv4-SP/FPv5 is
  single-precision-only on most parts that matter — the Cortex-M7 with the
  double-precision unit (FPv5-DP-D16, `part = "cortex-m7fd"`, an STM32H7's)
  is the exception and is modelled too, its `.F64` forms on the same
  precision-generic rules — `FPSCR` carries the condition
  flags a `VCMP` writes (A-profile puts them in `PSTATE`), and — the part with
  no A-profile analogue at all — exception entry can *reserve* the sixteen
  register slots of the extended frame and write them later, on the first
  floating-point instruction the handler executes. `FPCCR.LSPEN`/`LSPACT` and
  `FPCAR` are that mechanism, and firmware's interrupt latency depends on it, so
  it is modelled rather than collapsed into an eager push. The arithmetic itself
  is `rsemu_float`, shared with every other core, because
  [`ROADMAP.md`](https://github.com/rsemu/rsemu/blob/master/ROADMAP.md) §9.1 makes guest floating point
  bit-reproducible across hosts. `tests/conformance/ledgers/cpu-arm-v7m-fp.txt`
  is the list of what is deliberately absent.
- **Armv8-M Mainline is the same core, not a fourth one.** A Cortex-M33 runs
  the same T32 and the same exception model as a Cortex-M4 with a list of
  changes small enough to key off one `Config::arch` flag: the stack limits,
  the `0xFF`-prefixed `EXC_RETURN` (`0xFFFFFFBC` for Thread/PSP), the
  acquire/release loads and stores, `TT`, and PMSAv8 in place of PMSAv7 —
  base/limit regions with no priority among them, so an overlap is a fault.
  It is behind `cpu-arm-v8m` (`part = "cortex-m33"`/`"cortex-m33f"`) and is
  modelled **without the Security Extension**, which is what an STM32U5 with
  `TZEN = 0` gives its firmware: no Secure state, no SAU, RAZ/WI `_NS`
  aliases, `TTA`/`BXNS`/`BLXNS` UNDEFINED. Every new encoding is UNDEFINED on a
  v7-M part, and the v7-M suite runs unchanged with the feature on.
  `src/cpu/arm/v7m/v8m.rs`'s documentation is the precise statement, and
  `tests/conformance/ledgers/cpu-arm-v8m.txt` the list of what is absent.
- **A Secure-only part can have the attribution machinery without the
  Non-secure world.** `security = "secure-only"` is a part that implements
  the extension and never leaves Secure state. A TrustZone boot ROM programs
  the SAU and asks `TT` whether it took long before it branches anywhere, so
  such a part can be given `sau-regions = 8` (the SAU's registers become
  storage, with their RES0 bits) and `idau = "rp2350"` or `"stm32u5"` (the
  SoC's hard-wired attribution table), and `TT` then computes the security half of `TT_RESP`
  as DDI 0553 `SecurityCheck` does. Nothing is enforced and there is still
  no Non-secure state: `NSACR` is storage, the Non-secure SCS alias at
  `0xE002E000` is RAZ/WI. `mpu-regions` sets the MPU's region count. All of
  it is off by default, so an STM32U5 is as it was.
- **`CP0`–`CP7` belong to the SoC, through one seam.**
  `src/cpu/arm/v7m/coproc.rs` is the Cortex-M coprocessor interface: a device
  implements `Coprocessor`, the core's `cp<n>` property names it, and `MCR`,
  `MRC` (to a register or to `APSR_nzcv`), `MCRR`, `MRRC`, `CDP` and their
  `2` forms reach it once `CPACR.CPn` allows — `NOCP` otherwise, and `CPACR`'s
  field exists only for a coprocessor that is attached. A coprocessor may
  *stall*, which holds the instruction without stopping time. The RP2350's
  redundancy coprocessor (`rp.rcp`, `src/dev/rp2/rcp.rs`) is the first user:
  one device for both cores' instances, because core 0 writes core 1's salt.
- **`SEV` crosses cores on a wire.** The core's `txev` output pulses on
  `SEV` and its `rxev` input sets the Event Register and ends a `WFE` sleep;
  a two-core machine cross-wires them, which is what the processors' `TXEV`
  and `RXEV` pins are for.
- **The Cortex-M35P is a Cortex-M33 preset, not an architecture.**
  `Config::CORTEX_M35P` / `CORTEX_M35PF` (`part = "cortex-m35p"` /
  `"cortex-m35pf"`, under `cpu-arm-v8m`) are the M33's options with a
  `CPUID` of `0x411F0001`: r1p1, the revision Arm certified, with a part
  number of zero because the TRM that gives it is not public. What the M35P
  adds — physical anti-tampering and an optional instruction cache — is
  either invisible to software or modelled absent (the part built without
  the cache); `tests/conformance/ledgers/cpu-arm-v8m.txt` says so.
- **ARMv6-M is the same core cut down, not a fifth one.** A Cortex-M0 keeps
  every structural feature of the M profile and loses instructions and
  registers, so it is `Config::arch = Arch::V6m` behind `cpu-arm-v6m`
  (`part = "cortex-m0"`, `"cortex-m0plus"`/`"cortex-m0+"`, `"sc000"`). Decode
  is gated per encoding in front of the shared table — the 16-bit set bar
  `CBZ`/`CBNZ`/`IT`, plus 32-bit `BL`/`MSR`/`MRS`/`DMB`/`DSB`/`ISB` — so
  everything else is UNDEFINED, and the disassembler uses the same gate. Every
  fault is a HardFault (the configurable faults' enables do not exist, so the
  interpreter's escalation path does it), `CCR` is read-only with
  `UNALIGN_TRP` set, priorities are two bits, and the SCB/NVIC/MPU maps are
  the v6-M subsets. A board can select 1–32 external interrupts with
  `irq-lines` (default 32) and the small multiplier with `mul-cycles = 32`
  (default 1). The ST31H320's SC000 uses nine lines and the small multiplier.
  The SC000's TRM is not public, so its preset is partly
  unverified and says so. `src/cpu/arm/v7m/v6m.rs`'s documentation is the
  precise statement, `tests/conformance/ledgers/cpu-arm-v6m.txt` the list of
  what is absent.
- **The SecurCore SC300 is a Cortex-M3 preset, not an architecture.**
  `Config::SC300` (`part = "sc300"`, no feature beyond `cpu-arm-v7m`) is
  ARMv7-M with no DSP and no FPU, the optional PMSAv7 MPU modelled present
  (`mpu = false` for silicon without it), and two differences from the
  Cortex-M3 preset: a `CPUID` carrying only the implementer and architecture
  fields, because the SC300's part number is not published, and `VTOR`
  implementing bits `[29:7]`, the layout CMSIS `core_sc300.h` gives it. Its
  anti-tampering features and `SFCR` are not modelled;
  `tests/conformance/ledgers/cpu-arm-v7m.txt` says so.
- **The ARMv7-M IR frontend lifts Thumb-2, the DSP extension and FPv4-SP/
  FPv5-SP** (`src/cpu/arm/v7m/lift.rs` has the exact list). Double-precision
  arithmetic is the interpreter's: the block ends in front of it. System
  instructions, the exclusives and `LDRT`/`STRT` end a block in front of them
  and run on the interpreter; so does every floating-point instruction while
  `ExecuteFPCheck` would do something — the unit disabled (`NOCP`), a lazy
  state preservation owed, `CONTROL.FPCA` still to set — which is part of the
  block cache's key, and so do divides and the FP/DSP arithmetic where the host
  backend lowers neither a divide nor a helper call, so they do not push a
  whole block onto the IR interpreter. The floating-point and DSP arithmetic is
  a pure helper call into the interpreter's own function for the form
  (`src/cpu/arm/v7m/helpers.rs`), with `FPSCR`, `Q` and `GE` passed through as
  values, so results and cumulative flags are the interpreter's on every host.
  The engine admits blocks only on ARMv7-M parts, in Thumb state, with no
  Cortex-M7 data-cache lines, from a page every fetch of which the MPU (or the
  default map) allows and a fetch-cache span covers. A second bus master
  rewriting translated code is seen at the next `ISB`, reset or snapshot load,
  which is what the architecture requires of the guest (DDI 0403E.b A3.7.3).
- **The boot vector table is the SoC's.** `cpu.arm.v7m`'s `vtor` property is
  `VTOR`'s reset value and where every reset, warm or cold, reads `SP` and
  `PC`. It is zero on a part that boots from zero; an STM32U5 boots from
  `0x08000000` and maps nothing at all at zero.
- The A64 encoding is regular enough that a generated decoder from the manual's
  encoding tables is straightforward — unlike x86. `cpu/arm/a64/isa.rs` is that
  decoder: one `(mask, bits)` row per instruction, bucketed at compile time on
  the top-level `op0` field (bits 28:25) that DDI 0487 C4.1 classifies on.
- **AArch64 is a third core beside `aprofile` and `v7m`, not a variant of
  either**, which is the boundary `ROADMAP.md` §6.1.1 anticipated and declined
  to draw until it was needed. It shares neither the register file (31 plus two
  *encodings* rather than 16 with the PC among them), the status word (`PSTATE`
  is fields with no register; `CPSR` is a register), the system-register space
  (a flat `op0:op1:CRn:CRm:op2` rather than CP15), the exception model
  (`ELR_EL1`/`SPSR_EL1`/`ESR_EL1` and sixteen vector slots rather than banked
  modes and eight vector *instructions*), nor the MMU. The lattice still applies
  *within* it: `FEAT_LSE`, `FEAT_CRC32` and `FEAT_PAuth` are per-instance flags
  a named part selects, and an absent one does not decode.
- **`FEAT_LSE` is one feature and all of it is here**: `CAS` and `SWP` and
  the eight `LD<op>` read-modify-writes in all four widths, and `CASP` in
  both (rsemu issue #329). `CASP` compares and writes its two elements as one
  access -- under the space's bus lock, through the paired commit `STXP`
  uses, so a sibling's plain store between its read and its write sends it
  round again rather than being overwritten -- and it gives up the core's
  exclusive reservation, as any store may. An odd `Rs` or `Rt` does not
  decode. Its alignment is to both elements.
- **Pointer authentication** (`FEAT_PAuth`, with `FEAT_PAuth2`, `FEAT_FPAC`
  and `FEAT_FPACCOMBINE`, QARMA5) is implemented in `cpu/arm/a64/pac.rs` and
  reported as `ID_AA64ISAR1_EL1.APA == 0b0101`, `GPA == 0b0001` on the `max`
  part. The sources are DDI 0487's shared pseudocode (`aarch64/functions/pac`:
  `InsertPAC`, `Authenticate`, `Strip`, `ComputePACQARMA` and its cell and
  tweak permutations, `CalculateBottomPACBit`; `EffectiveTBI`), the
  `ID_AA64ISAR1_EL1`, `SCTLR_EL1`, `TCR_EL1`, `AP*Key*_EL1` and `ESR_EL1`
  register descriptions, and the QARMA paper's test vector (Avanzi, ToSC
  2017(1), appendix A.1), which pins `ComputePAC` bit for bit. Two traps:
  `ComputePAC`'s `key0` is the key's **high** half, and the PAC Fail exception
  is `EC 0x1C` — `0x09` is the *trap* of a PAuth instruction to EL2/EL3, a
  different thing.
- **The `SP`/`XZR` distinction is a property of the encoding, not of the
  register number**, and it is the single easiest thing to get wrong: register
  31 is the stack pointer in the base register of every load and store and in
  `ADD`/`SUB` immediate and extended-register forms, and the zero register
  everywhere else — including in `ADDS`, whose destination differs from `ADD`'s
  for exactly this reason (DDI 0487 C1.2.5). In `cpu/arm/a64` it lives on the
  operand *format*, so the interpreter and the disassembler cannot disagree
  about it.
- **`TG0` and `TG1` spell the 4 KiB granule differently** — `0b00` and `0b10`
  respectively — and so do `TGran4` and `TGran16` in `ID_AA64MMFR0_EL1`, where
  `0b0000` means *supported* in one field and *not supported* in the other. A
  walker that works on the low half of the address space and not the high one
  has usually tripped on the first of those.
- **The A-profile translating engine lifts Thumb-2 and plain-RAM loads and
  stores, and nothing that can go wrong** (`aprofile/lift.rs`,
  `aprofile/engine.rs`; rsemu/rsemu#333). A 32-bit Thumb instruction
  decodes to the A32 operation it is, so the lifter is one for both
  instruction sets; `ITSTATE` is a slot of its own, known at every
  instruction when a block is lifted because a block is entered only outside
  an `IT` block, and live at every boundary so a budget or an interrupt
  inside one leaves `CPSR` as the interpreter does. A block's access is made
  by the block only in the interpreter's plainest case: aligned, a TLB hit
  (or translation off), plain RAM. The host refuses every other access
  before making it, the block stops in front of the instruction with that
  instruction's charges taken back, and the interpreter executes it — walk,
  abort, byte-split unaligned access or device, with the cycle count where
  it belongs. That keeps the fault and device paths in one place. An
  instruction that makes an access or spends cycles of its own is branched
  over, forward, when its condition fails, and anything else is computed and
  selected; a multiply charges the one to four cycles its multiplier costs
  the interpreter with the same forward branches, so the count is exact.
  What writes the PC from a value (`BX`, `BLX`, a load or `LDM` of the PC,
  `TBB`/`TBH`, `MOV pc`) ends the block with the PC slot as its exit, and an
  interworking one sets a slot for `CPSR.T` that the dispatcher admits the
  next block under. A store that lands in the bytes of the running block
  ends the run at the next boundary. A block's source bytes are compared
  before it is entered once a run, not once an entry: a source carries the
  stamp of the run that last checked it, the host keeps the set of pages
  checked code lies in, and a lifted store into one of them moves the stamp
  so every later entry compares again. Nothing else can change guest memory
  while the core's own run holds its session. On the native backend the
  host also opts into `rsemu-jit` 0.2.6's two shortcuts (`FastMem`). A
  **jump**: a boundary to a block the same entry into generated code has
  already stepped to is crossed without the dispatcher's step. The key the
  host gives for it is the instruction set (`CPSR.T`) and a count of the
  validations of the run's sources, which moves with the stamp, and it gives
  none -- the step is made -- after a store into checked code, inside an
  `IT` block, when the run is over (the allowance, a store into the running
  block, an interrupt line, a hold, a reset), when another core may have
  moved the translation regime, or when the address map is not the one the
  run began under. Privilege, mode, `CPSR.E`, the ASID and the tables are
  not in the key because no block changes them and the table of jumps does
  not outlive the run; the bytes a block was made from are handed back at a
  jump, so a store into the running block still ends the run. A source
  whose slot another entry took is never jumped to stale: taking a slot
  lifts under a new key, a new key has no block, and the translation that
  follows leaves generated code, which is the end of the table. The **tick
  plan**: the count of cycles used and the count it may not reach are two
  cells of the host that a block's own code compares and adds to, the
  second zeroed by a store into the running block. And **inline loads and
  stores** (`mem_plans`): the core's TLB carries a shadow, two
  `rsemu_jit::Tlb`s (`cp::Shadow`), that generated code probes in place of
  a call. With translation off a page is entered the first time a block's
  access to it comes to the core, if `rsemu-jit` finds the whole four
  kibibytes plain little-endian RAM, and the table is emptied when the
  address map's generation moves. With translation on a hit must also be a
  hit in the core's TLB, since a miss there is a walk that is charged and
  may abort; that TLB keeps kibibytes and `rsemu-jit`'s keeps four, so a
  page is entered only when a walk leaves all four of its kibibytes
  resident for that kind of access at that privilege as one frame in
  order, and whatever replaces any one of them takes the page out again
  (both tables are direct-mapped on the page number, so the page's slot is
  found without a search). Every other invalidation is the core TLB's
  epoch -- a TTBR, domain, ASID or control write, TLB maintenance, another
  core's broadcast, the address map -- which rides in the shadow's tags.
  The tables are published once a run (privilege, the MMU's state and the
  epoch cannot change inside one), not at all while the space's exclusive
  monitor is shared, and only to a block that has an access to make, so a
  block of arithmetic pays nothing at its entry. An inline load leaves the
  core the TLB hit to count; an inline store leaves it everything its own
  store does after the bytes: the RAM's dirty log, the space's and the
  machine's exclusive monitors, and the check against the running block
  and the pages of checked code. The dirty log is the one of those kept
  from being done again and again: the shadow remembers the last eight
  units of the log generated code's stores marked (`cp::Shadow::marked`,
  direct-mapped on the page; `Tlb::mark`, `Tlb::marked`), each as the
  virtual range that lies in one unit — the unit is the RAM's own
  (`RamStore::page_size`), found from the mapping the address map had
  when it was marked, and clamped to the four-kibibyte page — and a store
  inside one is not marked again. What is remembered is emptied where the
  shadow is synchronised, which is once at the start of every run, so
  nothing that reads and clears the log between two runs is missed, and
  it is only ever filled under the address map the run began under.
  Splitting the monitors' part from it into a call of its own measured
  slower than the one inlined body. A store page is entered only where the
  core's own block store would be made (RAM mapped in this space, with no
  other write target). `defers_loads` is not answered: it would charge a
  tick a load here does not cost. Not opted in: the v7-M and A64 hosts
  (measured, below). **VFP in blocks**
  (`lift_vfp.rs`, with `cpu-arm-aprofile-vfp`): `D0`-`D31` and `FPSCR`
  are slots 24-56, copied in at the start of a run and back at its end,
  and only in a run `Exec::lifts_float` allows — the unit present, both
  coprocessors granted at the run's privilege, `FPEXC.EN` set and
  `FPSCR.Len`/`Stride` zero, which are the checks every one of these
  instructions makes first and which nothing a block does can change. A
  source lifted with VFP in it is entered only by a run of the kind it
  was lifted for (`Source::float`), and in any other run the lift stops
  in front of the first VFP instruction, so a disabled unit traps in the
  interpreter. The transfers are the interpreter's word accesses in its
  order with its cycles; the arithmetic, the comparisons and the
  conversions are pure helpers that call the interpreter's own functions
  (`vfp.rs`) with `FPSCR` as an argument and answer the `FPSCR` that
  follows, so there is one implementation of rounding and of the
  exception bits. The part's own refusals (VFPv3 instructions on VFPv2,
  `D16` and up on a D16 unit, the UNPREDICTABLE register choices) are
  made by `lift_vfp::decode`, and what it refuses is the interpreter's.
  Advanced SIMD is not lifted: `VLD1`/`VST1` are an access an element in
  the interpreter (`Exec::neon_memory`), in element order, with the
  alignment a hint asks for checked first, and a block would have to make
  the same accesses one by one to leave the same counts — the lifter has
  no Advanced SIMD decoder yet, and the row that measures it (`t2-neon`)
  is the interpreter's. Not done either: one TLB entry for a
  whole four-kibibyte small page. The core's TLB keeps kibibytes and
  charges a walk for each it has not seen; an entry for the page would
  serve three kibibytes without the walk the interpreter is charged
  today, so cycle counts would move on every engine. Held to the interpreter's saved state by `aprofile/tests_engine.rs`
  and `tests_engine_t2.rs`: every small budget, interrupts at every phase of
  an `IT` block, random streams of lifted, unlifted and UNPREDICTABLE
  Thumb-2 with loads and stores, indirect branches, table branches,
  multiplies and divides, a device's access log, self-modifying code
  (including a block rewriting one the same run has been through, one it
  has jumped to, and itself after being jumped to),
  interworking to every kind of target, one address entered in both
  instruction sets, entries that share a source slot, a call target
  remapped between runs, the MMU on, and each refusal of a jump key asked
  of the host directly; and for the inline accesses, with a count of them
  to say which path was taken: the dirty log and a global monitor's record
  store for store, a reservation broken by an inline store, a page that is
  part device, a shared monitor, a data page remapped between runs to
  other RAM and to a device, `SETEND`, pages whole in the TLB, the tables,
  the domains and the ASID changed under the program, privileged pages
  met again from User mode, a small page with one forbidden subpage, tiny
  pages in and out of order, and random streams of every access form over
  RAM, a device beside RAM, a hole and paged memory. `tests_engine_guards.rs`
  goes through what changes the meaning of an address with a page in
  generated code's hands: a walk taken back by a watch that refused the
  access, memory behind a filter region (loads inline, stores never), the
  address map moved in the middle of a run from a store the run makes, the
  access flag under `SCTLR.AFE` with each TLB invalidation after it is
  cleared again, `SCTLR.M` and `SCTLR.AFE` toggled, a table entry
  rewritten with and without each invalidation, `TTBCR.N` moving a region
  to `TTBR1`, the FCSE process identifier with the MMU on and off, a
  snapshot loaded, a reset, and an MMU that keeps no regime stamp (which
  is given no page at all). `PRRR`, `NMRR` and `SCTLR.TRE` change memory
  attributes only, which this core does not model, and `SCTLR.WXN`/`UWXN`
  are not implemented by the parts here; the RAM's dirty log has no
  switch, so an inline store always marks it or lands in a unit this run
  has marked, and the same file holds that to the log itself: a RAM whose
  log has units of any size, beginning anywhere against the pages, the
  log read and cleared between any two runs, the MMU on over frames out
  of order, and the
  address map moved in the middle of a run to RAM with a log of another
  unit. `tests_engine_vfp.rs` is the same differential for VFP: random
  streams of the whole VFP space in both instruction sets on a VFPv2 D16,
  a VFPv3 D32 and an Armv8 part, under conditions and in `IT` blocks,
  with NaNs, subnormals and every rounding mode, transfers that fault and
  that name the PC, interrupts and every small budget, and a program of
  doubles that must run in blocks until the unit is disabled, a vector
  length is set, the privilege drops to one without the unit, or one of
  the two coprocessors is denied — after which every instruction of it
  must be the interpreter's. The README has what is and is not translated and the
  measurements (`benches/arm32_dispatch`, rows `t2-*`).
- **The v7-M and A64 lift hosts take neither the jump table nor the tick
  plan**, and each for a measured reason (callgrind, host instructions
  inside the run, a million guest instructions or ticks of the row that
  calls and returns, `jit-x86`).
  *v7-M, `v7m_dispatch --guest call --no-step`*: 649 host instructions a
  guest instruction, of which 636 944 stepped block boundaries are about
  290 each (`chain_thunk` 204, `Lifter::enter` 54, `mem_plans` 29) and
  1 054 667 flushes of deferred bookkeeping are 138 each, 22% of the row.
  A jump table lives for one entry into generated code and serves a
  boundary to a block that entry has already stepped to. Here there were
  100 532 entries for 100 000 turns of the loop, because an interworking
  return (`BX lr`, `POP {.., pc}`) is a deferred exit the engine finishes
  itself — it may be an exception return — so no entry meets a block
  twice and no boundary of the row could have been a jump; asking for a
  key at each would only have cost. The tick plan is what would pay, and
  it is refused by what it promises: `stretch` must add to one count and
  do nothing else, and this host's closes and opens the steps a run
  covers (`Host::owe`, `close_run`) — the instruction count the idle
  tracker is owed, SysTick's runway, the step left open for a fault. A
  host that is not told of boundaries cannot keep those.
  *A64, `a64_dispatch --only call-ret --tables core`*: 353 104 stepped
  boundaries in 22 200 entries, sixteen blocks an entry (`CHAIN`, which
  is that engine's bound on how long an exit flag waits). A prototype
  answered a jump key wherever `again` would have answered `Same` with
  nothing in the store log — the same page under the same translation,
  no interrupt pending — and 161 422 boundaries were crossed by a jump:
  the row went from 793.9 to 788.9 million host instructions, 0.6%,
  because a table is learned again every sixteen blocks, a boundary that
  is refused pays for the question as well as the step, and a jump still
  asks what the step asked (`Exec::pending_interrupt`). `svc` was 3.2%
  slower, `timer-irq` 0.6%, `memcpy` 0.3%; `chain` and `alu-loop` moved
  by 0.1%. With a chain of 256 blocks the same prototype was worth 3.0%
  on `call-ret` and under 1% elsewhere, which is not a reason to move
  the safe point. The tick plan's ceiling there is the flush, 823 692
  calls of 68, 7% of the row; that host's `stretch` adds to two counts
  (`Exec::used` and the cycle count the timer is compared with) and
  keeps the last boundary's addresses for a trap, so it too is more than
  the addition the plan may replace. Neither prototype was kept.
- **The system count can come from outside the core** (`counter.rs`:
  `CounterSource`, `ClockCounter`; `a64::Cpu::attach_counter`,
  `aprofile::Arm::attach_counter`). A count derived from one core's cycles
  cannot be the one counter several cores share, so an embedder attaches a
  source to each. It is wiring, held with the rest of it (A64's `Lines`,
  the AArch32 session beside the address space) and never in `State`, so
  reset keeps it and the saved bytes do not change. A core with none pays
  for the possibility with a flag tested where a run begins and nothing an
  instruction: the source is asked for out of line, from the places that
  already were (a counter or timer register access, the held outputs
  running out). The held timer outputs (next bullet) keep their shape: with a
  source the cycle they are held until is not an edge, which the core
  cannot compute for a count it does not produce, but `counter::POLL`
  cycles on when a timer is enabled and unmasked, and never otherwise; and
  they are dropped when a run begins. The engines cut their chains at the
  same cycle and look at the same places, so a source that moves only
  between runs (or only when looked at) leaves them bit-identical. One
  thing differs from a core counting for itself: a routed output found
  changed by a look has changed already, so the instruction after it is
  the interpreter's on every engine and the wire is driven behind it.
  Detaching puts the count back on the core's cycles, a step in what the
  guest reads, because an offset that joined the two would be saved
  state. `a64/tests/counter.rs` and `aprofile/tests_a53.rs`
  (`attached_counter`) hold both cores to this on every engine.
- **The generic timer's outputs are kept with the cycle they next change
  on**, on both the AArch32 Cortex-A53 (`aprofile/timer.rs`) and A64
  (`a64/exec.rs`, `TimerHeld`). A core asks whether a comparator is asserting
  before every instruction, and the answer is a division of the cycle count
  by `cntdiv` and two signed comparisons; between two register writes it
  changes only where the count crosses a comparator (`generic_timer::edge`),
  so it is worked out again only past that cycle or after a write. The held
  levels are derived state, never saved, and compare equal in any two cores.
  The interrupt is taken on the same instruction boundary as before under
  every engine and budget: the sweeps in `aprofile/tests_a53.rs` and
  `a64/tests.rs` cut a run at every cycle around an expiry and hold each to
  the stepped core. Measured with `benches/arm32_dispatch` under callgrind
  (host instructions inside `run_budget`, two million guest instructions, an
  ARM loop with the virtual timer armed): 594 to 504 a guest instruction on
  the interpreter, with three hardware divisions an instruction gone as well,
  which an instruction count prices at one each. A64's `timer-irq` row of
  `benches/a64_dispatch` drops by 1.6% and one division an instruction.

## Driving a core with no guest kernel

Both `a64::Cpu` and the A-profile `Arm` are `ExitingCore`s: a consumer that
is the kernel (`rsemu-usermode`) arms `ExitMask::USER` and is handed what
would otherwise be an exception. The rule is the same on both.

- **A mask that names `FAULT` says nothing is there to vector into**, so
  with it armed every synchronous exception leaves the core. It leaves as
  the more specific reason when the mask names that too, and as a `FAULT`
  otherwise; the program counter stays at the instruction.
- `SVC` is the one class that is not a fault: it leaves as a `SYSCALL`, past
  the instruction, and is vectored when the mask does not name one.
- `BRK` (A64) and `BKPT` (A32/T32) are a `BREAKPOINT` when the mask names
  one. Otherwise they are a `FAULT`: on A64 with `EC` 0x3C and the immediate
  in the detail, on AArch32 as the Prefetch Abort the instruction is, with
  `fault_detail::IFSR_DEBUG` as its status.
- On A64 the detail of a `FAULT` is `ESR_ELx`'s `EC << 26 | ISS`. The classes
  are: 0x00 an undefined or unallocated instruction, 0x01 a `WFI` that
  `SCTLR_EL1.nTWI` traps, 0x07 SIMD&FP with `CPACR_EL1.FPEN` closed, 0x18 a
  system register or instruction EL0 was not given (`DC ZVA` without `DZE`,
  cache maintenance without `UCI`, `CTR_EL0` without `UCT`, the counter
  without `CNTKCTL_EL1`), 0x1C a failed pointer authentication, 0x20/0x24
  the aborts, 0x22 and 0x26 a misaligned PC and SP, and 0x3C `BRK`.
- `WFE` never waits on the A64 core, so `nTWE` traps nothing; a `WFI` with
  `nTWI` set does wait, for an interrupt a consumer with no devices never
  raises, so such a consumer leaves `nTWI` clear.
- **The counter at EL0 is a register the consumer sets.** `CNTKCTL_EL1`
  resets to zero and every counter read from EL0 is then a 0x18 trap. Set
  `SysRegs::cntkctl` through `Cpu::set_sysregs`: `EL0VCTEN` (bit 1) opens
  `CNTVCT_EL0`, `EL0PCTEN` (bit 0) opens `CNTPCT_EL0`, and either opens
  `CNTFRQ_EL0`. The frequency and the rate are `Config::with_counter(hz,
  div)`: the count is the core's tick counter divided by `div`, so it is
  virtual time, not the host's.
- **On AArch32 the hwcaps come from the built core.** `Arm::features()`
  says which of Advanced SIMD, `CRC32`, `AES`, `PMULL`, `SHA1` and `SHA2`
  the core executes, under Linux's `HWCAP`/`HWCAP2` names. The CRCs are on
  every Cortex-A53 preset; the Cryptographic Extension is on only when the
  core was built with `Arm::with_crypto(true)` or as
  `cpu = "cortex-a53-a32-crypto"`, and is Undefined otherwise -- as on a
  BCM2837, whose machines name `cortex-a53-a32-simd`. `MVFR1` reports
  half-precision conversion and no half-precision arithmetic, on every A53
  preset.

## Observing memory accesses on A64

`a64::Cpu` implements `core::exec::observe` (rsemu issue #326): a consumer
attaches an `AccessWatch` — an observer and the set of virtual addresses it is
called for — with `ExitingCore::set_access_watch`, and is shown each load and
store the guest makes, after it has happened. The contract is in
`rsemu_core::exec::observe`; this is what a record is on A64.

A core inside a `Machine` is reached the same way through `Device`:
`access_watch_kinds` and `attach_access_watch` forward to the two
`ExitingCore` methods, and when an observer answers `Stop` the loop behind
`Device::run` keeps the `WATCH` exit for `take_access_stop`, ends the core's
turn on that instruction boundary (`TickCursor::end_turn`) and executes
nothing more in that call. The ticks up to and including the instruction are
reported, never more than the budget, an overrun carried as debt as at any
budget's end, so the stop falls on the same tick however the run is cut into
budgets. Nothing is tested on the path of a core with no watch attached.

```rust
use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch, WatchSet};
use rsemu_core::exec::ExitingCore;
use std::sync::Arc;

fn log_stores(cpu: &rsemu_cpu_arm::a64::Cpu, buffer: core::ops::Range<u64>) -> Arc<AccessLog> {
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, buffer); // virtual addresses
    assert!(cpu.set_access_watch(Some(AccessWatch::new(set, log.clone()))));
    log // run the core, then `log.take()`
}
```

`observable_accesses()` answers `AccessKinds::ALL` on every part, at EL0 and
EL1, with the MMU on or off, and under every engine: `engine = "jit"` and
`"jit-host"` interpret for as long as a non-empty watch is attached, and
attaching or detaching throws their translations away. The other two cores
in this crate observe too; what differs for them is in "Observing memory
accesses on the 32-bit cores" below.

**What a record says.**

- `address` is the virtual address the instruction computed, top byte
  included: with `TCR_EL1.TBI0`/`TBI1` set a tagged pointer is reported
  tagged, as `FAR_EL1` reports it. The `WatchSet` is matched against the same
  value, so a consumer whose guest tags pointers arms the tagged range too.
- `physical` is where translation put the first byte: the address with an
  ignored top byte cleared when the MMU is off, the output address of the
  stage-1 walk when it is on. It is found without touching anything a guest
  can see — the TLB entry of the access just made, read without counting a
  hit, or a debugger's walk of the tables — so it is absent only where the
  tables no longer map the address.
- `pc` is the address of the instruction, the one `Exit::pc` reports.
- The width is the register's. `LDR`/`STR` and their byte, halfword, word and
  sign-extending forms are one record of one, two, four or eight bytes — the
  bytes as memory has them, before any extension — and a `Q` register is one
  record of sixteen. An unaligned access is one record however many pages it
  touches. `LDP`/`STP`, `LDXP`/`STXP` and the SIMD&FP pairs are a record a
  register, lower address first. `CASP` is the same: a load a register, then
  a store a register when the pair matched, and the two loads alone when it
  did not.
- `LD1`–`LD4` and `ST1`–`ST4` on whole registers are a record for each
  register's width of memory, in ascending order: eight or sixteen bytes each,
  as many records as the instruction names registers. For `LD1`/`ST1` that is
  one a register. For the interleaving forms a record is that many bytes of
  memory as memory holds them, which is elements of several registers in
  turn. The single-lane and replicating forms are a record an element.
- `DC ZVA` is the one access wider than a record: its 64-byte block is two
  records of 32 bytes, the lower first. One that faults part-way reports the
  bytes it wrote.

**What is not reported**: instruction fetches; translation-table descriptor
reads; prefetches (`PRFM`), which access nothing; and anything the host does
through the address space.

**Stores that do not happen.** A store that faults is not reported. A failed
`STXR` or `STXP` — status one — reports nothing. A `CAS` that does not match
reports its load and no store. An `LD<op>`, `ST<op>`, `SWP` or matching `CAS`
reports its load and then its store, once, for the attempt that stood: one
that lost its store to a sibling core's and went round again is not shown
twice. An atomic whose store faults reports neither half.

**A store that faults part-way.** An access is issued to the bus in pieces of
at most eight bytes, and an unaligned one a byte at a time, each translated on
its own. A store that faults after some pieces were written — eight bytes
that run off the end of a mapping, a `Q` register across the same edge — has
changed memory, and reports the bytes it wrote: one record, narrower than
the instruction's, at the address the instruction named. A pair or a
structure store that faults has reported the registers stored before the
fault. A load that faults part-way reports nothing.

**Stopping.** An observer that answers `Verdict::Stop` gets `ExitReason::WATCH`
when the instruction is complete, whatever the exit mask says: `Exit::pc`
names the instruction and `Exit::len` is four, `Exit::address` and
`Exit::access` are the first access that asked, `Exit::detail` its width, and
the core's `PC` is past the instruction. The request is dropped if the
instruction takes an exception or leaves the core some other way. The exit
reaches a consumer that runs the core through `run_to_exit` or
`step_to_exit`; a machine's scheduler, which runs it through `Device::run`,
has nowhere to deliver an exit and the core carries on.

**Cost.** With nothing attached: one test of an `Option` in `Exec::load` and
`Exec::store`, one an instruction where the stop is raised, and one in each
of the helpers that issue an access some other way. A translated block is
never built with the report in it.

## Observing memory accesses on the 32-bit cores

`v7m::ArmV7m` (every M-profile part, ARMv6-M to ARMv8-M with or without the
Security Extension) and `aprofile::Arm` (ARMv5TE to ARMv8-A AArch32, ARM and
Thumb state) implement the same seam with the same guarantees: attach with
`ExitingCore::set_access_watch` or `Device::attach_access_watch`,
`observable_accesses()` answers `AccessKinds::ALL` on every part and under
every engine, and a translating engine interprets for as long as a non-empty
watch is attached. The machine route — `take_access_stop`, the turn ended on
the instruction boundary, ticks never over the budget and the stop on the
same tick however the run is cut into budgets — is A64's, described above.

**What a record says, on both.**

- `address` is the 32-bit address the instruction computed and `pc` the
  address of the instruction. A watch range is matched against the same
  value; an access that wraps past the top of the address space is matched
  as its two pieces and reported as one record.
- The width is the instruction's: one, two or four bytes for the scalar
  forms, before any extension, and an unaligned access is one record.
  `LDM`/`STM`, `PUSH`/`POP`, `LDRD`/`STRD` and the exclusive pairs are a
  record a register, lowest address first. `SWP` is its load and then its
  store.
- An extension register is one record of its own width: four bytes for a
  single-precision register, eight for a double, in `VLDR`/`VSTR`,
  `VPUSH`/`VPOP` and `VLDM`/`VSTM` alike.
- The bytes are memory's: little-endian unless the part, `CPSR.E` or
  `AIRCR.ENDIANNESS` makes data big-endian, and then as memory holds them.
- A store that faults is not reported; one that faults after some of its
  bytes were written reports those. A failed `STREX` reports nothing.
- Not reported: instruction fetches, translation-table reads, preloads, and
  what the host does through the address space.

**On the M profile.**

- `physical` is the address: there is no translation. A bit-band alias access
  is reported as the guest made it — at the alias address, a word wide — and
  not as the read-modify-write of the byte behind it.
- An access to the Private Peripheral Bus is reported like any other, always
  little-endian.
- **Exception entry and return are accesses.** The eight words of a basic
  frame, the callee-saved words and integrity signature a Secure exception
  adds, the two words `BLXNS` pushes, and the words an `EXC_RETURN` or
  `FNC_RETURN` pops are each a word-wide record. A frame pushed while an
  instruction executes (`SVC`, a fault) belongs to that instruction; one
  pushed between instructions for an interrupt is attributed to the
  instruction that was interrupted — the return address in the frame.
- The floating-point frame is reported where it is written: with the
  integer frame when lazy preservation is off, and by the first
  floating-point instruction of the handler when it is on — seventeen stores
  (`S0`–`S15` and `FPSCR`) with that instruction's `pc`.
- A record does not say which security state made the access: `MemAccess`
  has no field for it. An observer that needs it reads the core's state from
  a stop.
- **Stopping.** `Exit::len` is two or four. Because a frame is the
  instruction's own access, a stop asked for a frame word is honoured: the
  core stops with the exception taken and `PC` at the handler. The idle-loop
  skip stands down while a watch is attached, since each skipped iteration
  would have been reported.
- **Cost.** With nothing attached, nothing: a data access already chooses
  between a direct path and a checked one by one window compare, and a watch
  widens that window so every access takes the checked path, where the
  report is. What remains is a constant few host instructions per call of
  `run`/`step`.

**On the A profile.**

- `address` is virtual and `physical` is what translation gave the first
  byte, equal to the address with the MMU off.
- An ARMv5 part issues an unaligned word or halfword access at the address
  rounded down, and that is what is reported; the rotation of a load happens
  in the register. From ARMv6 with unaligned support the record is at the
  address the instruction named.
- `VLD1`–`VLD4` and `VST1`–`VST4` on whole registers are a record for each
  eight bytes of memory, ascending; the single-lane and replicating forms
  are a record an element.
- `SRS` and `RFE` are a record a word.
- **Stopping.** `Exit::len` is two or four. The request is dropped if the
  instruction takes an abort, as on A64.
- **Cost.** With nothing attached: one test of an `Option` in `Exec::load`
  and `Exec::store`, and one in each helper that groups several bus accesses
  into a record.

## Stopping before an access

All three cores implement the other half of `core::exec::observe`: a watch
with a **before-set** (`AccessWatch::with_before_set`) has each access the set
covers offered to `AccessObserver::before` at the moment it would be made,
and an observer that answers `Stop` gets the instruction abandoned and an
`ExitReason::WATCH_BEFORE` exit with the core still on it. The contract is in
`rsemu_core::exec::observe` ("Stopping before an access"); this is how each
core keeps it.

`refusable_accesses()` — and `Device::access_refuse_kinds`, which forwards to
it — answers `AccessKinds::ALL` on every part of every profile and under every
engine. A translating engine interprets for as long as a watch is attached or
a pass is armed, so what is offered, and the tick a refusal falls on, do not
depend on the engine.

**What is common.**

- An access is offered after the checks the core itself makes of it and
  before a byte moves or a tick is charged for it: the alignment check and
  the stage-1 translation and permission check on A64 and the A profile; the
  alignment check, the Private Peripheral Bus's privilege rule, the security
  attribution and the MPU on the M profile. **An access one of those faults
  is never offered**: it is made as it always was and takes its fault. That
  is the architecture's order: a watchpoint ranks below the MMU and
  alignment faults of the access it watches (DDI 0487, chapter D1,
  "Synchronous exception prioritization", and chapter D2, "Watchpoint
  exceptions"; DDI 0406C B3.12, "Prioritization of aborts", and chapter C3,
  "Watchpoint debug events"), and on the M profile a DWT match is a
  DebugMonitor event taken after the instruction, where a MemManage,
  SecureFault or UsageFault of the access is taken on it (DDI 0403E C1.8 and
  B1.5). It is checked without leaving a trace: a translation asked only to
  find that out is charged no tick and leaves no TLB entry.
- What only the bus can refuse — an external abort, a BusFault from an
  unmapped address or a device — cannot be known before it is asked. Such an
  access is offered, and aborts when it is let through. The A-profile
  manuals leave the order of a watchpoint and a synchronous external abort
  to the implementation.
- A `PendingAccess` is the record the access would be reported as: the same
  `pc`, address, physical address and width, and for a store the bytes memory
  would hold. A load carries none.
- A refused instruction is unwound as an undelivered data abort is: no
  write-back, no destination register, no flags, the program counter on the
  instruction. The ticks it had charged are taken back, so the stop falls on
  the instruction boundary before it; on a core with a TLB the entries its
  table walks made are taken back with them, so the instruction walks again,
  and is charged for it, when it is let through. The exit names the
  instruction and its length, `Exit::address` and `Exit::access` are the
  refused access and `Exit::detail` its width.
- **What stands** is what reached the bus before the refusal: the words an
  earlier item of the same instruction stored, and whatever a device made of
  an earlier load. Every form can be run again from there.
- **The pass** (`ExitingCore::set_access_pass`, `Device::arm_access_pass`)
  suspends the offers for one instruction. It is spent when an instruction
  retires and when an exception or interrupt is delivered; it is kept across
  a `FAULT` or `BREAKPOINT` exit, which leaves the core on the instruction,
  across the end of a budget, and while the core sleeps. It needs no watch.
  A reset and a restore disarm it, and it is never saved.
- **Inside `Device::run`** a `WATCH_BEFORE` exit is kept for
  `take_access_stop` like a `WATCH` one, and the turn ends before the
  instruction (`TickCursor::end_turn_before`): the ticks reported are those
  of the instructions before it. The stops and the tick each falls on are
  the same however the run is cut into budgets, and a pass with a budget of
  one tick runs exactly the one instruction, once any debt is paid.

**On A64.**

- Scalar loads and stores are one offer, an unaligned one included, and a `Q`
  register is one of sixteen bytes; every page the access touches is
  translated before the offer.
- `LDP`/`STP`, with or without write-back, and the SIMD&FP pairs are offered a
  register at a time, as each is about to be made: refused at the second, the
  first stands and the base is not written.
- `LD1`–`LD4` and `ST1`–`ST4` are offered a record at a time, as they are
  reported.
- `DC ZVA` is offered as its two 32-byte pieces, lower first, both before a
  byte is zeroed.
- `STXR` is offered only when it is going to store; a failing one is not.
  **`STXP` and `CASP` are checked whole before they commit**: both stores
  are offered before either is written, because the pair is one atomic
  update. `LDXP` refused at its second register leaves no reservation.
  `CAS`, `SWP` and the `LD<op>`/`ST<op>` atomics offer their load and then,
  if they are going to store, their store, before anything is exchanged.
- Nothing is unrefusable: an exception entry pushes no frame.

**On the M profile.**

- `LDM`/`STM`, `PUSH`/`POP`, `LDRD`/`STRD` and `VLDM`/`VSTM`/`VPUSH`/`VPOP`
  are offered an item at a time, and what was moved before a refusal stands.
  The base register is written back after the last access, or put back: a
  `POP` or `LDM` that loads the `PC` is refused with `SP` as it was.
- A double-precision register is one offer of eight bytes.
- `STREX` and its byte and halfword forms are offered only when they are
  going to store, with the monitor untouched until they have.
- **An exception return is the returning instruction's access and can be
  refused.** `BX LR`, `POP {…, PC}` and `LDR PC, …` with an `EXC_RETURN`
  value, and a `FNC_RETURN`, pop their frame as part of the instruction. A
  return deactivates the exception and changes stacks before it pops, so
  with a refusal possible the core keeps the state across it and puts it
  back: a refused return leaves the handler about to return, exception still
  active. `BLXNS` pushes its two words before it moves the stack pointer.
  `VLSTM` and `VLLDM` are ordinary instructions here.
- **What cannot be refused**: the frame an exception entry pushes — for an
  interrupt, a fault or an `SVC`, the Secure callee words and integrity
  signature included — and the floating-point context a later instruction
  pushes for it lazily. These are offered with `PendingAccess::can_refuse`
  false whatever the pass says, and a `Stop` answer gives `WATCH`, not
  `WATCH_BEFORE`, once the delivery is complete: the core stops with the
  exception taken.
- A read of a Private Peripheral Bus register that the instruction made
  before it was refused stands like any other access: where it showed SysTick
  the count, those ticks stay counted.

**On the A profile.**

- A refused instruction puts the *whole* of the core's state back as the
  step found it — every mode's registers, the `CPSR` and `IT` state, the
  extension registers, the exclusive monitor — so no form needs a rule of
  its own: `LDM` with the base in the list or the user bank, `RFE`, `SRS`,
  `SWP` (its load stands, its register does not change) and the write-back
  forms all run again from the start.
- `LDM`/`STM`, `PUSH`/`POP`, `LDRD`/`STRD`, `LDREXD`, `SRS`/`RFE` and `SWP`
  are offered a word at a time, as each is about to be made.
- **An operand moved in pieces is checked whole before the first byte
  moves.** An unaligned word or halfword, an extension register, every
  register of `VLDM`/`VSTM`/`VPUSH`/`VPOP`, and every record of
  `VLD1`–`VLD4`/`VST1`–`VST4` are offered as the records they are reported
  as, all of them before any of the instruction's transfers is made. A
  refusal at any of them finds nothing of the instruction done.
- `STREX` and its forms are offered when this core's own monitors say the
  store will happen, before either is spent; both words of `STREXD` are
  offered before either is written. A machine's shared monitor cannot be
  asked without spending the reservation, so a store-exclusive another core
  has just beaten is offered and then fails.
- Nothing is unrefusable: an exception entry pushes no frame.

**Cost.** With nothing attached, on A64 and the M profile nothing was added
to an instruction's path: the offer sits behind the test the report already
made, and the M profile's pass is a stretch cut to one step by its
allowance rather than a question asked of each step. On the A profile one
test of the same `Option` was added per instruction, where the step is
chosen. `benches/` measures all three; counted in host instructions with
nothing attached, the interpreters moved by nothing on A64, by a tenth of a
percent either way on the M profile, and by about two instructions in a
thousand on the A profile.
