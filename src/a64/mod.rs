//! AArch64 — an A64 integer interpreter with EL0/EL1 and the VMSAv8-64 MMU.
//!
//! # Why this is a third module and not a variant of `aprofile`
//!
//! `ROADMAP.md` §6.1.1 draws the boundary between cores at the place an
//! extension flag cannot reach, and answers its own question directly: A/R and
//! M "is one boundary, and one is the number we should be prepared to defend;
//! a third appears only if AArch64 lands, which shares even less." It shares
//! less, and here is the count. `aprofile` holds ten things AArch64 does not
//! have at all:
//!
//! | | `aprofile` (A32/T32) | `a64` |
//! | --- | --- | --- |
//! | registers | 16, PC among them | 31, plus `SP` and `XZR` as *encodings* |
//! | conditional execution | a field in every A32 instruction | four instructions |
//! | modes | seven, with banked registers and `SPSR` per mode | exception levels, one `SPSR_EL1` |
//! | status | `CPSR` — a register | `PSTATE` — fields with no register |
//! | system registers | CP15, a coprocessor with `MCR`/`MRC` | a flat `op0:op1:CRn:CRm:op2` space |
//! | exception entry | a mode switch and a banked `LR` | `ELR_EL1`/`SPSR_EL1`/`ESR_EL1` |
//! | vectors | eight words at a fixed base | sixteen slots at `VBAR_EL1`, 128 bytes apart |
//! | MMU | VMSAv5: one base, domains, sections | two bases, four levels, an access flag, no domains |
//! | the PC | a general-purpose register, readable and writable | not a register at all |
//! | instruction length | 4 or 2, with interworking | 4, always |
//!
//! Nothing in that table is a construction property. A `Variant` spanning it
//! would be `#[cfg]` wearing a different hat, and an ARM926EJ-S build would
//! link a four-level 64-bit page-table walker it can never run — exactly the
//! crate-shape violation §6.1.1 forbids. So: a third core, sharing the family
//! module and, for now, nothing else. There is genuinely nothing to share:
//! the barrel shifter §6.1.1 names as common has different semantics here (no
//! carry output, no register-controlled form), and the DSP and Thumb-1
//! subsets do not exist in A64 at all.
//!
//! # The lattice, within this core
//!
//! [`isa::Features`] is the same shape as the x86 core's `Features` and the
//! RISC-V core's `Extensions`: independently selectable flags, deliberately
//! **not** `Ord`, because `features >= X` is the bug the lattice exists to
//! prevent. Every row of the instruction table names the feature it needs, and
//! [`isa::decode`] filters against the instance's set — so `CAS` on a part
//! without `FEAT_LSE` raises `UNDEFINED`, which is how a guest probes for it.
//! Named parts are the public surface: `Config::CORTEX_A53`, not a
//! hand-assembled flag set.
//!
//! # What is here
//!
//! | Piece | Module |
//! | --- | --- |
//! | the one declarative instruction table and decode | [`isa`] |
//! | the disassembler generated from that table | [`disasm`] |
//! | the interpreter | `exec` |
//! | `PSTATE`, exception levels, the system-register table | [`sysreg`] |
//! | the stage-1 translation walk and the software TLB | [`mmu`] |
//! | the SIMD&FP register file, `FPCR`/`FPSR`, and Arm's IEEE rules | [`fp`] |
//! | Advanced SIMD: arrangements, lanes, and the lanewise rules | [`simd`] |
//! | pointer authentication: QARMA5, the keys, sign/authenticate/strip | [`pac`] |
//!
//! # The generic timer counts this core's own ticks
//!
//! `CNTPCT_EL0` is the core's domain tick counter — one tick per bus access —
//! divided by [`Config::cntdiv`], an integer the board supplies. That is
//! `ROADMAP.md` §4.2's exact intra-tree ratio: no residual, no absolute time,
//! and no host clock anywhere near it.
//!
//! It also **registers no scheduler event**, which is worth stating because
//! §4.2's rule ("a device never sleeps, never reads the wall clock, and never
//! spawns a thread to tick itself — it registers an event") reads like it
//! should. The rule exists so a device that must *act* at a future instant
//! gets dispatched then, and so nothing samples the host clock. The generic
//! timer is not a device beside the core; it is inside it, its only output is
//! a line only this core samples, and this core already looks at it once per
//! instruction and once per stalled `WFI`. An event would be a message the
//! core posted to itself and then read back one instruction late.
//!
//! The counter being the core's own tick count rather than a scheduler-published
//! one is also what keeps it deterministic: `CNTPCT_EL0` is a pure function of
//! instructions executed, so two runs of one machine with different quantum
//! sizes read the same counter and hash the same. A tick published by the
//! scheduler would not have that property.
//!
//! # Floating point is software, and that is the point
//!
//! `ROADMAP.md` §9.1: guest floating point executed on *host* floating point
//! cannot give bit-identical results across hosts, because no two
//! architectures agree on NaN payloads or on flush-to-zero and wasm
//! canonicalises NaNs. So every `F*` instruction here goes through
//! [`rsemu_float`], the shared software IEEE-754 subsystem, with `FPCR`
//! mapped onto its `Env`. There is no host-float fast path, not even behind a
//! flag.
//!
//! `CPACR_EL1.FPEN` resets to zero, so a guest takes an exception on its first
//! floating-point instruction unless it enabled access first. That is the
//! architecture rather than an inconvenience: it is how a kernel discovers
//! that a process has started using the FPU.
//!
//! # Advanced SIMD is the same register file
//!
//! The vector instructions live in [`simd`] and share everything with the
//! scalar ones: the register file, `FPCR`/`FPSR`, the `CPACR_EL1` trap, and
//! the arithmetic itself — a lanewise `FADD` is [`fp::add`] in a loop. What
//! `simd` adds is the *arrangement*, which is a vector operand's shape and the
//! source of most of the ways this family goes wrong.
//!
//! The slice implemented is the one that makes compiled floating-point code
//! runnable rather than a shallow pass over the whole encoding space, and
//! `simd`'s own documentation lists what is absent. The headline is that
//! `MOVI Dd, #0` — how LLVM materialises a floating-point zero — is an
//! Advanced SIMD encoding, so *scalar* floating-point code was not fully
//! runnable without it.
//!
//! # `FPSR.QC` means something
//!
//! The saturating and rounding Advanced SIMD arithmetic is here — `SQADD` and
//! its family, the halving and rounding-halving adds, the saturating shifts by
//! a register and by an immediate, the narrowing shifts, the extract-narrows,
//! the doubling multiplies, both vector and scalar — and it landed as one
//! piece because of the flag rather than in spite of it. `FPSR.QC` was
//! writable, readable and set by nothing at all, which is the same kind of
//! untruth as an `ID_AA64PFR0_EL1` reporting floating point without SIMD; it
//! is now set by every clamp and by nothing else, and the halving adds
//! deliberately leave it alone.
//!
//! # What is deliberately absent
//!
//! `FEAT_FP16` arithmetic on a part without it (half precision is
//! then only a conversion format, which is Armv8.0-A), EL2 and EL3 (so
//! `HVC` and `SMC` are `UNDEFINED`, and so `CNTVOFF_EL2` does not exist and
//! the virtual count equals the physical one), AArch32 at any level, MTE,
//! SVE, and
//! big-endian data. Of the generic timer, the event stream (`CNTKCTL_EL1.EVNT*`) is storage
//! and `WFE` does not stall, so nothing drives it.
//!
//! # The integer multiplies by element are here
//!
//! All of Armv8.0's: `MUL`/`MLA`/`MLS`, the long `SMLAL`/`UMLAL`,
//! `SMLSL`/`UMLSL`, `SMULL`/`UMULL` and their `2` forms, the saturating
//! `SQDMLAL`/`SQDMLSL`/`SQDMULL` (vector and scalar) and `SQDMULH`/`SQRDMULH`
//! (vector and scalar), every `size`, `Q` and `H:L:M` index. Compilers emit
//! them unconditionally for bignum, codec and vectorised loop code, and a
//! user-mode embedder's Alpine `apk add` stopped on `UMLAL V6.2D, V28.2S,
//! V0.S[0]` before they were. They were swept against `llvm-mc` when they
//! landed: every `Q`, `size`, `L`, `M` and `H` of all sixteen rows over six
//! register choices, plus every one- and two-bit flip of each row's
//! canonical word — 11 746 words, nothing this core accepts that `llvm-mc`
//! rejects, and all 5 202 words the new rows decode disassembling to
//! `llvm-mc`'s own text. Like the rest of the SIMD&FP file they are
//! interpreted, never lifted.
//!
//! # Stack alignment checking and top-byte ignore
//!
//! `SCTLR_EL1.SA0` (EL0) and `SCTLR_EL1.SA` (EL1) make a load or store whose
//! base register is `SP` raise an SP alignment fault (`ESR_ELx.EC == 0x26`)
//! when `SP` is not 16-byte aligned — DDI 0487 `CheckSPAlignment()`, which a
//! level-3 core armed with [`ExitMask::USER`] leaves with as a fault.
//! `TCR_EL1.TBI0`/`TBI1` make translation ignore the top byte of a data
//! address, and of an instruction address unless `TBID0`/`TBID1` say
//! otherwise on a part with `FEAT_PAuth` (`AddrTop()`, `EffectiveTBI()`);
//! [`mmu`] has the details. A branch strips the tag from its target as it
//! writes the PC (`BranchTo()`, `AArch64.BranchAddr()`: sign-extended from
//! bit 55 where an instruction address's top byte is ignored), so a `BL`,
//! `ADR` or `ADRP` after a tagged `BR` sees the untagged address; `ERET` and
//! the exception vector do the same. Compiled code leaves a tagged register
//! target to the interpreter through a precise side exit.
//!
//! # Pointer authentication is here
//!
//! `FEAT_PAuth` with `FEAT_PAuth2`, `FEAT_FPAC` and `FEAT_FPACCOMBINE`, using
//! the architected QARMA5 algorithm, on [`Config::max`]: every `PAC*`, `AUT*`
//! and `XPAC*` form, `PACGA`, the authenticating branches (`BRAA`, `BLRAA`,
//! `RETAA`, `ERETAA` and their key-B and zero-modifier forms) and
//! `LDRAA`/`LDRAB`, the five keys as EL1 system registers and as snapshot
//! state, and the `SCTLR_EL1` enables. A failed authentication raises the PAC
//! Fail exception (`ESR_ELx.EC == 0x1C`) at the instruction, combined forms
//! included, and a level-3 core armed with [`ExitMask::USER`] leaves with it as
//! a fault. [`pac`] has the details and the manual sections; a user-mode
//! embedder sets the keys with [`Cpu::set_pauth_keys`] and enables them with
//! [`Cpu::set_pauth_enables`]. A part without the feature still runs code
//! built for it: the `HINT`-space forms (`PACIASP`, `AUTIASP`, ...) are `NOP`s
//! there, as they are on any part with the keys disabled. Not here:
//! `FEAT_EPAC` (superseded by `FEAT_PAuth2`), `FEAT_PAuth_LR`,
//! `FEAT_CONSTPACFIELD`, and the implicit `BTI` a `PACIASP` carries, because
//! `FEAT_BTI` is not implemented.
//!
//! # The Armv8.x optional extensions
//!
//! Each is a flag in [`isa::Features`], a field in the ID register a guest
//! probes, and rows of the one table, executed by the interpreter's `ext`
//! module and never lifted (see `lift`'s module documentation for the
//! cost). [`Config::max`] has all of them; the named parts have what their
//! Technical Reference Manuals say they have.
//!
//! | Feature | Instructions | ID field |
//! | --- | --- | --- |
//! | `FEAT_AES` | `AESE`, `AESD`, `AESMC`, `AESIMC` | `ID_AA64ISAR0_EL1.AES` ≥ 1 |
//! | `FEAT_PMULL` | `PMULL`/`PMULL2` on doublewords | `ID_AA64ISAR0_EL1.AES` = 2 |
//! | `FEAT_SHA1` | `SHA1C`, `SHA1P`, `SHA1M`, `SHA1H`, `SHA1SU0`, `SHA1SU1` | `ID_AA64ISAR0_EL1.SHA1` = 1 |
//! | `FEAT_SHA256` | `SHA256H`, `SHA256H2`, `SHA256SU0`, `SHA256SU1` | `ID_AA64ISAR0_EL1.SHA2` ≥ 1 |
//! | `FEAT_SHA512` | `SHA512H`, `SHA512H2`, `SHA512SU0`, `SHA512SU1` | `ID_AA64ISAR0_EL1.SHA2` = 2 |
//! | `FEAT_SHA3` | `EOR3`, `RAX1`, `XAR`, `BCAX` | `ID_AA64ISAR0_EL1.SHA3` = 1 |
//! | `FEAT_RDM` | `SQRDMLAH`, `SQRDMLSH`: vector, scalar, by element | `ID_AA64ISAR0_EL1.RDM` = 1 |
//! | `FEAT_DotProd` | `SDOT`, `UDOT`: vector, by element | `ID_AA64ISAR0_EL1.DP` = 1 |
//! | `FEAT_LRCPC` | `LDAPR`, `LDAPRB`, `LDAPRH` | `ID_AA64ISAR1_EL1.LRCPC` ≥ 1 |
//! | `FEAT_LRCPC2` | `LDAPUR*`, `STLUR*` | `ID_AA64ISAR1_EL1.LRCPC` = 2 |
//! | `FEAT_FlagM` | `CFINV`, `RMIF`, `SETF8`, `SETF16` | `ID_AA64ISAR0_EL1.TS` ≥ 1 |
//! | `FEAT_FlagM2` | `AXFLAG`, `XAFLAG` | `ID_AA64ISAR0_EL1.TS` = 2 |
//! | `FEAT_SB` | `SB` | `ID_AA64ISAR1_EL1.SB` = 1 |
//! | `FEAT_DPB` | `DC CVAP` | `ID_AA64ISAR1_EL1.DPB` = 1 |
//! | `FEAT_JSCVT` | `FJCVTZS` | `ID_AA64ISAR1_EL1.JSCVT` = 1 |
//! | `FEAT_FRINTTS` | `FRINT32Z`, `FRINT32X`, `FRINT64Z`, `FRINT64X` | `ID_AA64ISAR1_EL1.FRINTTS` = 1 |
//! | `FEAT_FCMA` | `FCMLA` (vector, by element), `FCADD` | `ID_AA64ISAR1_EL1.FCMA` = 1 |
//! | `FEAT_I8MM` | `SMMLA`, `UMMLA`, `USMMLA`, `USDOT`, `SUDOT` | `ID_AA64ISAR1_EL1.I8MM` = 1 |
//! | `FEAT_FP16` | half-precision arithmetic: every scalar `F*` at `ftype` 0b11, the Advanced SIMD FP16 groups, by element, `FCMLA`/`FCADD` on halves | `ID_AA64PFR0_EL1.FP` = `.AdvSIMD` = 1 |
//! | `FEAT_FHM` | `FMLAL`, `FMLAL2`, `FMLSL`, `FMLSL2`: vector, by element | `ID_AA64ISAR0_EL1.FHM` = 1 |
//! | `FEAT_BF16` | `BFDOT`, `BFMMLA`, `BFMLALB`, `BFMLALT`, `BFCVT`, `BFCVTN`, `BFCVTN2` | `ID_AA64ISAR1_EL1.BF16` = 1 |
//!
//! The private `crypto` module has the arithmetic and the standards it is checked
//! against.
//!
//! `FPCR.AHP`, the alternative half-precision format, applies to every
//! conversion into or out of half precision on any part with floating
//! point; `FPCR.FZ16` exists with `FEAT_FP16`. [`fp`] has the rules, and
//! the private `exec::fp16` module the half-precision functions that are
//! not one IEEE operation (`FPMulX`, the reciprocal steps and estimates,
//! `FPMulAddH`) and the BFloat16 dot product's round-to-odd. `FEAT_EBF16`
//! is not implemented, so `FPCR.EBF` does not exist here and `BFDOT` is
//! always the round-to-odd, flags-free form.
//!
//! The reciprocal estimates, steps and exponent (`FRECPE`, `FRSQRTE`,
//! `FRECPS`, `FRSQRTS`, `FRECPX`, `URECPE`, `URSQRTE`) and `FCVTXN` are in
//! [`fp`] at every precision, one implementation behind the half-, single-
//! and double-precision rows. SM3/SM4 instructions and `FEAT_LRCPC3` remain
//! unimplemented.
//!
//! Where an ID field's encodings nest —
//! `AES` and `PMULL`, `SHA2` and SHA-512, `LRCPC` and `LRCPC2`, `TS` and
//! FlagM2 — a [`isa::Features`] set naming the inner feature without the
//! outer one decodes its rows but cannot report them, and no named part is
//! built that way.
//!
//! # An observer for the guest's memory accesses
//!
//! [`Cpu`] implements `core::exec::observe`
//! ([`ExitingCore::set_access_watch`]): every load and store an instruction
//! makes — the exclusives, the `FEAT_LSE` atomics and the SIMD&FP forms
//! included — reported with its virtual and physical address, the
//! register's width, the bytes and the instruction's address, to an observer
//! that can also ask for [`ExitReason::WATCH`](rsemu_core::exec::ExitReason::WATCH).
//! At both exception levels and under every engine — a translating one
//! interprets while a watch is attached — with nothing on the load and store
//! path but one test when none is. `docs/cpu/arm.md` ("Observing memory
//! accesses on A64") says what a record is.
//!
//! # Accuracy
//!
//! `conformance` runs a suite this repository **builds** rather than fetches,
//! because no usable AArch64 corpus exists; its module documentation says what
//! that does and does not prove. The instruction table has also been diffed
//! against `llvm-mc` over a sample of the encoding space, which is what found
//! the missing `LDNP`/`STNP` rows, and — over the Advanced SIMD space — a
//! `FMUL` by element that decoded a bit it should have fixed, an `INS` that
//! decoded with `Q` clear, and an `LD1R` that decoded with `S` set. The
//! load/store-exclusive group and the whole `MRS`/`MSR` encoding space have
//! since been swept the same way — 396 608 words, nothing this core accepts
//! that `llvm-mc` rejects, and identical text on every exclusive pair and every
//! named system register. That sweep is what caught `CTR_EL0` and `DCZID_EL0`
//! becoming writable when `Access::El0Ro` was corrected to let EL1 write
//! `TPIDRRO_EL0`: `llvm-mc` has a writable name for one and not for the others.
//!
//! The **whole table** has since been swept in one piece, at the layer that
//! decides UNDEFINED rather than at the layer that matches fixed bits: every
//! row's fixed encoding, every one- and two-bit flip of the bits each row
//! leaves free, and every value of those bits where there are twelve or fewer
//! of them — **369 600 words**, each executed on a core and judged by whether
//! it raised `ESR_EL1.EC = 0`. Nothing this core accepts is rejected by
//! `llvm-mc`, and of the 276 698 words both accept, every mnemonic agrees
//! modulo aliasing (`llvm-mc` prints `mov` for `ORR Xd, XZR, Xm`, `cmp` for
//! `SUBS XZR`, `b.eq` where the suffix is this core's, and the `2` suffix on
//! an upper-half SIMD operation where this core puts the half in the operands).
//!
//! The 4 978 words `llvm-mc` decodes and this core does not are four groups,
//! all deliberate: `FCMP`/`FCMPE` against zero with a **non-zero `Rm`**, which
//! `exec` refuses as unallocated and `llvm-mc` ignores; IMPLEMENTATION DEFINED
//! system registers and `SYS`/`SYSL` operations this core does not implement;
//! `HVC`, because EL2 is not implemented; and `HLT`, because halting debug is
//! not.
//!
//! Two things about *how* that sweep is run are worth writing down, because
//! both produced large phantom results before they were found — 82 004
//! over-acceptances that were all the harness's. A core that has executed one
//! `MSR SCTLR_EL1` has its MMU on with no tables behind it, so every word
//! after it takes an instruction abort — `EC = 0x21`, not zero — and reads as
//! *accepted*; and a core that has executed one `WFI` retires nothing
//! afterwards and leaves `ESR_EL1` alone, which reads as accepted too. A
//! sweep of this kind wants a **fresh core per word**, and the answer it gets
//! should be spot-checked by re-asking about the words it flagged, one at a
//! time.
//!
//! The saturating group was swept the same way and **enumerated** rather than
//! sampled: every `Q`, `U`, `size`, `opcode` and `immh`:`immb` of the
//! three-same, two-misc, three-different and shift-by-immediate encodings,
//! vector and scalar, over four register triples — 141 312 words. Nothing this
//! core accepts is rejected, and every word both accept disassembles to
//! `llvm-mc`'s own text, with no exception outside two conventions that
//! predate the group (this core prints a modified immediate in hex, and spells
//! `MVN` as the `NOT` the encoding names). The sweep is also what named the
//! four scalar shifts `SSHL`/`USHL`/`SRSHL`/`URSHL`, which were missing.
//!
//! The **three-different** group was swept the same way when the halving
//! narrows landed: every `Q`, `U`, `size` and `opcode` of it over four
//! register triples, plus every one- and two-bit flip of the four new rows'
//! canonical words — 2 800 words, **nothing this core accepts that `llvm-mc`
//! rejects**, and all 756 words in the halving-narrow family disassembling to
//! `llvm-mc`'s own text. The 185 words `llvm-mc` alone decoded at
//! that point included `SABAL`, `SABDL`, `UABAL`, `UABDL`, `PMULL`,
//! `SADALP`/`UADALP` and the by-element `SMLSL`/`UMLSL`.
//!
//! The **two-register-misc** encodings, vector and scalar, were swept the
//! same way when `SHLL` and the scalar integer conversions landed: every `Q`,
//! `U`, `size` and `opcode` of both over four register pairs, plus every one-
//! and two-bit flip of five canonical words — 5 388 words, nothing this core
//! accepts that `llvm-mc` rejects, and all 719 words `llvm-mc` calls `SHLL`
//! or one of the twelve conversions disassembling to its own text. The 248
//! only `llvm-mc` decoded at that point included the reciprocal estimates,
//! the pairwise long adds, `FMULX`, `FCVTXN` and the `SQDMULL` family's
//! by-element forms.
//!
//! That sweep is also where this round's harness trap was, and it is a third
//! one worth writing beside the other two: `ESR_EL1.EC` is **zero for an
//! UNDEFINED instruction and zero for a core that never took an exception at
//! all**, so a sweep that reads `EC` alone calls every refusal an acceptance.
//! It reported 1 066 phantom over-acceptances before the discriminator became
//! "`ESR_EL1` is nonzero *and* its `EC` is zero".
//!
//! The **`FEAT_LSE` group** and the **scalar shift-by-immediate encoding**
//! were swept the same way when the byte and halfword atomics and the
//! non-saturating scalar shifts landed, and both enumerated rather than
//! sampled: every `size`, `L` and `o0` of the compare-and-swap encoding and
//! every `size`, `A`, `R`, `o3` and `opc` of the read-modify-writes over four
//! register triples (1 088 words); every `U`, `immh`:`immb` and `opcode` of
//! the scalar shift-by-immediate encoding over two register pairs (16 384),
//! with the vector encoding beside it as a control (16 384); and every one-
//! and two-bit flip of all thirty-one new rows' canonical words (12 830
//! distinct). **Nothing this core accepts is rejected**, and every word both
//! accept that one of the new rows decodes disassembles to `llvm-mc`'s own
//! text.
//!
//! At that point only `llvm-mc` decoded 768 scalar **fixed-point** conversions
//! (`SCVTF S0, S1, #32` and its three relatives), 32 `CASP`, 46 `FEAT_LOR`
//! accesses (`LDLARB`/`STLLRB` and relatives), and 32 by-element and
//! `SQDMLAL`-family words reached by flipping two bits in neighboring
//! encodings. Scalar fixed-point conversions,
//! pairwise long adds, long absolute differences and `CASP` have since landed.
//!
//! That sweep is also where a defect in the round's *own* work was found,
//! which is the argument for enumerating rather than spot-checking. The
//! ordering suffix sits at bits 22 and 15 on a compare-and-swap and at bits 23
//! and 22 on every other LSE atomic, and the disassembler picks between the
//! two by matching `CasW | CasX`; adding `CasB` and `CasH` without adding them
//! to that match printed `casab` where `casb` was meant, for all twenty-four
//! affected words. No unit test would have been written for the case that was
//! wrong, because nothing about it looked like a case.
//!
//! And a control, because a sweep that reports no over-acceptances cannot tell
//! success from a harness that answers "accepted" to everything: the whole
//! atomic sweep was run again on a **Cortex-A53**, where all 640 words a
//! Neoverse N1 accepts must be refused and the shift sweep must be unchanged.
//! Both held.
//!
//! # Timing
//!
//! Arm does not architecturally define instruction timing, so there is no
//! cycle table in this core. A cycle is charged *because a bus access
//! happened* — the fetch, each translation-table descriptor read, each load
//! and store.
//!
//! # Sources
//!
//! *Arm Architecture Reference Manual for A-profile architecture* (DDI 0487),
//! which Arm publishes openly: chapter C for the A64 instruction set,
//! chapter D for the system registers, the exception model and the AArch64
//! virtual memory system architecture. Nothing else was consulted; in
//! particular no emulator source of any licence was opened for any part of
//! this core (`ROADMAP.md` §1).

pub mod disasm;
mod exec;
pub mod fp;
pub mod isa;
pub mod mmu;
pub mod pac;
pub mod psci;
pub mod simd;
pub mod sysreg;

// The IR frontend needs both this core and `src/ir`, so it has its own feature
// rather than riding on either (`ROADMAP.md` §9).
#[cfg(feature = "cpu-arm-a64-lift")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64-lift")))]
pub mod differential;
#[cfg(feature = "cpu-arm-a64-lift")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64-lift")))]
pub mod lift;

// The translated execution engine needs the frontend *and* the translation
// runtime, so it is gated on both rather than on either.
#[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
mod engine;

#[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64-lift")))]
pub use engine::Stats as JitStats;

#[cfg(test)]
mod tests;

// The conformance corpus is built by a script into a directory named by an
// environment variable, and the runner reads it off the filesystem — so it is
// a `std` test even though the core it exercises is not.
#[cfg(all(test, feature = "std"))]
mod conformance;

#[cfg(all(test, feature = "std"))]
mod elf;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::{
    DebugTranslation, Device, DeviceClass, Initiator, PropertySpec, RealizeCtx, ResetKind, SinkPin,
};
use rsemu_core::error::{Error, Result};
use rsemu_core::exec::observe::{AccessKinds, AccessWatch};
use rsemu_core::exec::{Exit, ExitMask, ExitReason, ExitingCore, Run};
use rsemu_core::props::{Props, ValueKind};
use rsemu_core::registry::Registry;
use rsemu_core::sched::{Budget, Consumed, ExitFlag, Stops, TickCursor};
use rsemu_core::space::{AddressSpace, MemAttrs, MonitorSlot, RequesterId};
use rsemu_core::state::{ChunkReader, ChunkWriter, Sink, Source};
use rsemu_core::sync::{self, AtomicBool, AtomicU32, AtomicU64, LockRank, Ordering};
use rsemu_core::value::Width;
use rsemu_core::wire::{FanIn, Level, Resolve, WireId, WireSink, WireSource};

use crate::counter::CounterSource;
use exec::{Exec, State};
use isa::Features;
use mmu::Tlb;
use sysreg::{El, SysRegs};

/// The exclusive reservation granule, as a shift: sixteen bytes.
///
/// DDI 0487 leaves the size `IMPLEMENTATION DEFINED` between 8 and 2048 bytes
/// and reports it in `CTR_EL0.ERG`. Sixteen is the smallest value that works
/// here, because the 64-bit exclusive **pair** (`LDXP`/`STXP`) is a single
/// 16-byte access aligned to its total size, and a reservation has to cover
/// the whole of it. Larger would be legal and would cost forward progress:
/// unrelated traffic in the same granule fails a `STXR` that had no reason to
/// fail.
const RESERVATION_SHIFT: u32 = 4;

/// The names a disassembler, gdb and the monitor print for the 31 general
/// registers.
///
/// `X30` is the link register and `X29` the frame pointer *by software
/// convention*, not architecturally — the AAPCS64 says so and the hardware
/// does not — so they are printed as `x29` and `x30` here and named in the
/// documentation instead. `X31` is absent on purpose: it is not a register.
pub const X_NAMES: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];

/// Look a general register up by name: `x0`-`x30`, `w0`-`w30`, `lr` or `fp`.
///
/// `sp` and `xzr` are deliberately not here: neither is a general register,
/// and returning 31 for either would hand a caller a number that means
/// different things in different encodings.
#[must_use]
pub fn x_by_name(name: &str) -> Option<u32> {
    match name {
        "lr" => return Some(30),
        "fp" => return Some(29),
        _ => {}
    }
    let rest = name.strip_prefix('x').or_else(|| name.strip_prefix('w'))?;
    let n = rest.parse::<u32>().ok()?;
    (n < 31).then_some(n)
}

/// A named part: what a `.machine` file writes, and the configuration it
/// stands for.
///
/// A pair rather than a `Config` with a name field, because the name belongs
/// to the *catalogue* of parts and not to an instance — two boards may name
/// the same part, and a `Config` a caller built by hand has no name at all.
pub type Part = (&'static str, fn() -> Config);

/// How this core is configured.
///
/// Construction properties, never `#[cfg]`: `ROADMAP.md` §2 promises machines
/// with two different CPUs in one binary, and the difference between an
/// Armv8.0 part and an Armv8.2 one is these fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Which optional instruction-set features this part has.
    pub features: Features,
    /// Where the program counter starts after a reset.
    ///
    /// `RVBAR_EL1` on real silicon, and implementation defined — which is why
    /// it is a property of the board rather than a constant here.
    pub reset_vector: u64,
    /// What `MIDR_EL1` reports.
    pub midr: u64,
    /// What `MPIDR_EL1` reports.
    pub mpidr: u64,
    /// What `CNTFRQ_EL0` reports out of reset, in Hz.
    ///
    /// Architecturally UNKNOWN at reset and programmed by firmware, so this is
    /// the board declaring what its firmware would have written. Zero is the
    /// honest default for a core nobody told: a guest reading zero knows it
    /// was not told, which is better than a plausible number it would divide
    /// by.
    pub cntfrq: u64,
    /// How many of this core's ticks make one system-counter tick.
    ///
    /// # Why a divisor and not a frequency
    ///
    /// The counter has to advance in *virtual* time, and the only virtual
    /// time this core owns is its own domain's tick counter — one tick per
    /// bus access (`ROADMAP.md` §4.2: per-domain tick counters are the
    /// authoritative time state). Deriving the count from that is an exact
    /// integer division inside one oscillator tree, with no residual and no
    /// absolute time anywhere: it is the same relationship the NES PPU has to
    /// its CPU, and it is exact for the same reason.
    ///
    /// So the board owes two consistent numbers — `cntfrq × cntdiv` is the
    /// frequency of the domain the core is on — and `machines/a64-mini.machine`
    /// derives the second from the first rather than writing both, which is
    /// the only way to keep them from drifting apart.
    ///
    /// Never zero; [`Cpu::from_props`] refuses it and
    /// [`Config::with_counter`] saturates it.
    pub cntdiv: u64,
    /// This core's identity in `MemAttrs::requester`.
    pub requester: RequesterId,
    /// Which instruction, if either, this board answers PSCI calls on.
    ///
    /// A property of the *board* rather than of the part: `SMC` is
    /// architecturally UNDEFINED with no EL3 and `HVC` with no EL2, and this
    /// core implements neither level. Saying `smc` here is the board asserting
    /// that it has firmware behind that instruction; [`psci`] argues the case
    /// and says what the honest alternative would have cost.
    pub psci: psci::Conduit,
    /// How many processors the machine has, for `CPU_ON` and `AFFINITY_INFO`
    /// on a board whose processors are **not** on a [`psci::Cluster`].
    ///
    /// A core on no roster cannot see its siblings, so this is the board
    /// telling it how many there are — which is the same fact `arm.boot` puts
    /// in the device tree, and the only thing that makes `CPU_ON` for
    /// processor 1 an honest answer rather than a guess. A board that gives
    /// its cores a `cluster` gets the real answer and this is unused.
    pub cpus: u64,
    /// Whether this processor comes out of reset **running**.
    ///
    /// True for a boot processor, and false for every secondary on a board
    /// that brings them up with PSCI `CPU_ON`: that is what "off" means, and
    /// a core that is not running consumes its scheduler budget and retires
    /// nothing. A board that boots its secondaries off a spin table leaves
    /// this true, because on such a board they really are running — in a
    /// parking loop in the boot ROM.
    pub start: bool,
}

impl Config {
    /// `CTR_EL0`: 64-byte cache lines, PIPT instruction cache, and the RES1
    /// bit 31. There is no cache in this core; software still reads this to
    /// decide how much to flush, and a zero would tell it to flush in
    /// zero-byte steps.
    pub const CTR: u64 = 0x8444_c004;

    /// `ID_AA64MMFR0_EL1`: a 48-bit physical address range, 16-bit ASIDs, the
    /// 4 KiB granule supported and the 16 KiB and 64 KiB granules not.
    ///
    /// ```text
    ///   [31:28] TGran4  = 0b0000  4 KiB supported, without FEAT_LPA2
    ///   [27:24] TGran64 = 0b1111  64 KiB not supported
    ///   [23:20] TGran16 = 0b0000  16 KiB not supported
    ///   [ 7: 4] ASIDBits = 0b0010 16-bit ASIDs
    ///   [ 3: 0] PARange  = 0b0101 48-bit physical addresses
    /// ```
    ///
    /// **The three granule fields use three different conventions**, which is
    /// a genuine trap in the architecture and the reason this constant is
    /// written out field by field rather than as a bare number: `TGran4 ==
    /// 0b0000` means *supported* and `0b1111` not, `TGran16 == 0b0000` means
    /// *not supported* and `0b0001` supported, and `TGran64` is like `TGran4`.
    /// So "4 KiB only" is `0`, `0b1111`, `0` — and the value that looks
    /// symmetrical is wrong in two fields at once.
    ///
    /// It was wrong here, in both of them, and the way it showed up is worth
    /// recording: `TGran4 == 0b0001` is not "4 KiB supported", it is *4 KiB
    /// supported **with FEAT_LPA2*** — 52-bit addressing and a different
    /// descriptor format that this core does not implement — and `TGran64 ==
    /// 0b0000` claimed a 64 KiB granule that [`mmu`] faults on.
    /// A guest reading the old value was told it could use two things that do
    /// not work.
    pub const ID_AA64MMFR0: u64 = 0x0000_0000_0f00_0025;

    /// A bare Armv8.0-A part with no optional feature at all — **including no
    /// floating point**.
    ///
    /// Useful as a lower bound and as what a test builds: a guest that runs
    /// here runs everywhere. `FEAT_FP` really is optional in Armv8.0-A even
    /// though every part anybody ships has it, so this is also the
    /// configuration that proves the `ID_AA64PFR0_EL1.FP` gate and the
    /// `UNDEFINED` an absent feature must raise.
    #[must_use]
    pub const fn armv8_0() -> Config {
        Config {
            features: Features::NONE,
            reset_vector: 0,
            // Implementer 0x00 rather than Arm's 0x41: this is not a part
            // anybody makes, and claiming a real `MIDR` would be a lie a guest
            // can read.
            midr: 0x0000_0f00,
            mpidr: 0x8000_0000,
            cntfrq: 0,
            cntdiv: 1,
            requester: RequesterId::ANONYMOUS,
            psci: psci::Conduit::None,
            cpus: 1,
            start: true,
        }
    }

    /// Cortex-A53: Armv8.0-A with `FEAT_CRC32` and floating point, no
    /// `FEAT_LSE`.
    ///
    /// `MIDR_EL1` 0x410FD034 — implementer `0x41` (Arm), architecture `0xF`,
    /// part `0xD03`, revision r0p4.
    #[must_use]
    pub const fn cortex_a53() -> Config {
        Config {
            features: Features {
                lse: false,
                crc32: true,
                fp: true,
                advsimd: true,
                ..Features::NONE
            },
            midr: 0x410f_d034,
            ..Config::armv8_0()
        }
    }

    /// Cortex-A72: Armv8.0-A with `FEAT_CRC32`, part `0xD08`.
    #[must_use]
    pub const fn cortex_a72() -> Config {
        Config {
            midr: 0x410f_d080,
            ..Config::cortex_a53()
        }
    }

    /// Neoverse N1: Armv8.2-A, so `FEAT_LSE` is mandatory rather than
    /// optional. Part `0xD0C`.
    ///
    /// The pair with [`Config::cortex_a53`] is the lattice in one line: two
    /// parts of the same profile where one decodes `CAS` and the other must
    /// not.
    ///
    /// Beside the Armv8.2-A baseline the part implements `FEAT_RDM`
    /// (mandatory from v8.1 with Advanced SIMD), `FEAT_DPB` (mandatory in
    /// v8.2), and the optional `FEAT_DotProd` and `FEAT_LRCPC` its Technical
    /// Reference Manual lists (`ID_AA64ISAR0_EL1.RDM` and `.DP`,
    /// `ID_AA64ISAR1_EL1.LRCPC` and `.DPB` all `0b0001`). Its cryptographic
    /// unit is a build option of the part, so this configuration leaves the
    /// AES and SHA instructions out, as the A53's does. It also has
    /// `FEAT_FP16`, the Armv8.2 half-precision extension its Technical
    /// Reference Manual lists, so `ID_AA64PFR0_EL1.FP` and `.AdvSIMD` are
    /// `0b0001` here; and neither `FEAT_FHM` (`ID_AA64ISAR0_EL1.FHM` is zero in
    /// the TRM value `neoverse_n1_reports_its_trm_isar_values` checks) nor
    /// `FEAT_BF16`, which is Armv8.6.
    #[must_use]
    pub const fn neoverse_n1() -> Config {
        Config {
            // Spelled out rather than `Features::ALL`: N1 is Armv8.2-A and
            // has no pointer authentication, and `ALL` grows with the core.
            features: Features {
                lse: true,
                crc32: true,
                fp: true,
                advsimd: true,
                rdm: true,
                dotprod: true,
                lrcpc: true,
                dpb: true,
                fp16: true,
                ..Features::NONE
            },
            midr: 0x410f_d0c0,
            ..Config::armv8_0()
        }
    }

    /// Every optional feature this core implements — today that adds
    /// pointer authentication (`FEAT_PAuth` with `FEAT_PAuth2`, `FEAT_FPAC`
    /// and `FEAT_FPACCOMBINE`, QARMA5) and the Armv8.x extensions the module
    /// documentation lists to what [`Config::neoverse_n1`] has.
    ///
    /// Not a real part, so it reports implementer `0x00` like
    /// [`Config::armv8_0`]: claiming a real `MIDR_EL1` would be a lie a guest
    /// can read. It is the part arm64e code runs on, and the one a level-3
    /// embedder picks when it wants everything.
    #[must_use]
    pub const fn max() -> Config {
        Config {
            features: Features::ALL,
            // Implementer 0x00, architecture 0xF, part 0x001: distinct from
            // `armv8_0`'s part 0x000, because a guest that keys an erratum
            // or a feature probe off `MIDR_EL1` must be able to tell them
            // apart.
            midr: 0x0000_0f10,
            ..Config::armv8_0()
        }
    }

    /// The named parts a `.machine` file may ask for.
    pub const PARTS: &'static [Part] = &[
        ("armv8.0", Config::armv8_0),
        ("cortex-a53", Config::cortex_a53),
        ("cortex-a72", Config::cortex_a72),
        ("neoverse-n1", Config::neoverse_n1),
        ("max", Config::max),
    ];

    /// Look a named part up.
    #[must_use]
    pub fn by_name(name: &str) -> Option<Config> {
        Config::PARTS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, build)| build())
    }

    /// The same configuration with a different reset vector.
    #[must_use]
    pub const fn with_reset_vector(mut self, pc: u64) -> Self {
        self.reset_vector = pc;
        self
    }

    /// The same configuration with a different requester id.
    #[must_use]
    pub const fn with_requester(mut self, id: RequesterId) -> Self {
        self.requester = id;
        self
    }

    /// The same configuration with a generic-timer rate.
    ///
    /// `div` is clamped to at least one: a counter that advanced zero core
    /// ticks per count is a division by zero on the first `MRS`, and there is
    /// no value of it a caller could have meant.
    #[must_use]
    pub const fn with_counter(mut self, hz: u64, div: u64) -> Self {
        self.cntfrq = hz;
        self.cntdiv = if div == 0 { 1 } else { div };
        self
    }

    /// The system count at `cycles` core ticks.
    ///
    /// Floor division, so the count never runs ahead of the core and never
    /// goes backwards. Both matter: a guest that reads the counter twice and
    /// subtracts must not get a negative interval.
    #[inline]
    #[must_use]
    pub const fn counter_at(&self, cycles: u64) -> u64 {
        cycles / self.cntdiv
    }

    /// `ID_AA64ISAR0_EL1`, built from [`Config::features`].
    ///
    /// This is the register a guest reads to decide whether to use `CAS` and
    /// `CRC32`, so it must agree with what [`isa::decode`] will accept. Both
    /// come from the same `Features`, which is the only way to keep them from
    /// disagreeing.
    #[must_use]
    pub const fn id_aa64isar0(&self) -> u64 {
        self.features.id_aa64isar0()
    }

    /// `ID_AA64ISAR1_EL1`, built from [`Config::features`]: zero, or the
    /// pointer-authentication fields when the part has [`Features::pauth`].
    ///
    /// ```text
    ///   [31:28] GPI = 0b0000  no IMPLEMENTATION DEFINED generic algorithm
    ///   [27:24] GPA = 0b0001  generic authentication with QARMA5 (PACGA)
    ///   [11: 8] API = 0b0000  no IMPLEMENTATION DEFINED address algorithm
    ///   [ 7: 4] APA = 0b0101  QARMA5, FEAT_PAuth2, FEAT_FPAC, FEAT_FPACCOMBINE
    /// ```
    ///
    /// DDI 0487's `ID_AA64ISAR1_EL1` description: `APA == 0b0101` is "Address
    /// Authentication using the QARMA5 algorithm is implemented, FEAT_EPAC is
    /// not implemented, FEAT_PAuth2, FEAT_FPAC, and FEAT_FPACCOMBINE are
    /// implemented", and `API`/`GPI` must be zero when `APA`/`GPA` are not.
    /// [`pac`] says why the four features travel together.
    #[must_use]
    pub const fn id_aa64isar1(&self) -> u64 {
        self.features.id_aa64isar1()
    }

    /// `ID_AA64PFR0_EL1`: EL0 and EL1 implemented in AArch64 only, no EL2, no
    /// EL3, and floating point and Advanced SIMD as [`Features`] says.
    ///
    /// # This register used to describe a part nobody makes
    ///
    /// DDI 0487 requires the `FP` and `AdvSIMD` fields to hold the same
    /// value: a part has both or neither. Until the vector instructions
    /// landed this core had scalar floating point without them, and it
    /// reported `FP == 0b0000` with `AdvSIMD == 0b1111` — an impossible
    /// combination, chosen deliberately over claiming a capability that would
    /// `UNDEF` on first use, because software checking `AdvSIMD` before a
    /// vector `memcpy` got the right answer that way.
    ///
    /// It no longer has to. The two fields are read from two flags that the
    /// named parts always set together, and
    /// `every_part_agrees_about_fp_and_advsimd` is what keeps them together —
    /// so a guest that assumes the architecture's own rule is now right.
    #[must_use]
    pub const fn id_aa64pfr0(&self) -> u64 {
        // EL0 = 0b0001, EL1 = 0b0001, both AArch64 only.
        let mut value = 0x0000_0000_0000_0011;
        // 0b1111 is "not implemented" in both fields, 0b0000 the Armv8.0
        // baseline, and 0b0001 the baseline with half-precision arithmetic
        // (`FEAT_FP16`), which the architecture grants to both fields
        // together.
        if !self.features.fp {
            value |= 0xf << 16;
        } else if self.features.fp16 {
            value |= 1 << 16;
        }
        if !self.features.advsimd {
            value |= 0xf << 20;
        } else if self.features.fp16 {
            value |= 1 << 20;
        }
        value
    }
}

impl Default for Config {
    fn default() -> Self {
        Config::cortex_a53()
    }
}

/// The interrupt inputs, the reset request, and the power state, outside the
/// execution lock.
///
/// Atomics rather than fields of the session, for the same reason the RISC-V
/// core keeps its lines outside: a device raising `IRQ` from inside a write
/// the core itself issued must not re-enter the core's own critical section.
///
/// **A sibling processor is the second sender.** PSCI `CPU_ON` is a core
/// changing *another* core's state while holding its own `BUS`-ranked
/// execution lock, which is exactly the requirement this type already existed
/// for — so the four cells it needs are here, and nothing takes the target's
/// lock at all. See [`psci::Cluster`].
#[derive(Debug)]
pub struct Lines {
    pending: AtomicU64,
    reset: AtomicBool,
    /// A `PSCI_SYSTEM_OFF` or `SYSTEM_RESET` the guest asked for and the board
    /// has not been told about yet. See [`PowerRequest`].
    power: AtomicU32,
    /// Which of the generic timer's two outputs the board has taken *out* of
    /// the core, as [`Lines::TIMER_PHYS`] and [`Lines::TIMER_VIRT`].
    ///
    /// A board with no interrupt controller leaves both clear and the timer is
    /// wire-ORed onto the core's own `IRQ`, which is what
    /// `machines/a64-mini.machine` relies on. A board with a GIC wires the two
    /// out as private peripheral interrupts, and then the *only* route back in
    /// is through the GIC — a timer that also raised `IRQ` internally would
    /// give a kernel an interrupt its controller never saw, which it answers
    /// by reading `GICC_IAR`, being told 1023, and taking it again forever.
    timer_routed: AtomicU64,
    /// The level each of those two outputs is currently at, sampled at the end
    /// of every step so the wire can be driven with no lock held.
    timer_level: AtomicU64,
    /// Whether this processor is running at all.
    ///
    /// True out of reset for a boot processor and false for one a machine
    /// file declared `start = false`; `CPU_ON` sets it and `CPU_OFF` clears
    /// it. A core that is not powered consumes its scheduler budget and
    /// retires nothing.
    powered: AtomicBool,
    /// Where a pending `CPU_ON` says to start, and what to put in `X0`.
    start_entry: AtomicU64,
    /// The context id a pending `CPU_ON` passes in `X0` (DEN 0022 §5.1.3).
    start_context: AtomicU64,
    /// Whether [`start_entry`](Lines::start_entry) is waiting to be applied.
    ///
    /// Separate from `powered` because the two are set by the sender in one
    /// order and read by the target in another: `powered` is what a sibling's
    /// `AFFINITY_INFO` sees immediately, and this is what the target itself
    /// consumes once, at an instruction boundary.
    start_pending: AtomicBool,
    /// The cluster this core's siblings are on, if the board gave it one.
    ///
    /// Held here rather than on [`Cpu`] because this is the object the
    /// interpreter already has a reference to when it services an `SMC`, and
    /// threading a second one through `Exec` would have cost every caller of
    /// `Exec::new` an argument for the sake of one instruction. The roster
    /// holds `Weak<Lines>` back, so there is no cycle.
    cluster: Option<Arc<psci::Cluster>>,
    /// The system counter the embedder attached
    /// ([`Cpu::attach_counter`]). Wiring, here with the rest of it: a reset
    /// leaves it attached and a snapshot does not carry it. Changed only
    /// under the core's session lock, and locked by the core only where it
    /// asks the source, never once an instruction.
    counter: sync::Mutex<Option<Arc<dyn CounterSource>>>,
    /// Whether `counter` holds one: what the core tests before it would
    /// lock.
    counter_attached: AtomicBool,
    /// Exceptions taken, for the `exc` trace channel ([`Lines::count_exception`]).
    ///
    /// Here for the reason `cluster` is: this is the one piece of wiring
    /// every `Exec` already borrows — the interpreter's, the translated
    /// engine's `deliver` and every test harness — so counting at
    /// `Exec::enter_exception` needs no new argument threaded through any of
    /// them. Not guest state, like everything else here that is not an
    /// input pin: it survives a reset (warm or cold) and a snapshot restore,
    /// and is in no chunk and not in the state hash.
    exceptions: rsemu_core::trace::Exceptions,
}

/// The row name the `exc` channel gives exception class `ec`.
///
/// DDI 0487's `ESR_EL1` register description, the EC field, is the table; the names are
/// short forms of its descriptions, with `-a64`/`-a32` where the table itself
/// distinguishes the execution state and `-lower`/`-same` where it
/// distinguishes the level the exception came from. A class the table has and
/// this list does not reads `ec-0xNN`, so nothing is hidden behind a guess.
fn exception_class_name(ec: u64) -> String {
    let name = match ec {
        0x00 => "unknown",
        0x01 => "wfi-wfe",
        0x03 => "mcr-mrc-cp15",
        0x04 => "mcrr-mrrc-cp15",
        0x05 => "mcr-mrc-cp14",
        0x06 => "ldc-stc-cp14",
        0x07 => "fp-access",
        0x09 => "pauth",
        0x1c => "pac-fail",
        0x0c => "mrrc-cp14",
        0x0d => "branch-target",
        0x0e => "illegal-state",
        0x11 => "svc-a32",
        0x12 => "hvc-a32",
        0x13 => "smc-a32",
        0x15 => "svc-a64",
        0x16 => "hvc-a64",
        0x17 => "smc-a64",
        0x18 => "sysreg-trap",
        0x19 => "sve-access",
        0x20 => "instruction-abort-lower",
        0x21 => "instruction-abort-same",
        0x22 => "pc-alignment",
        0x24 => "data-abort-lower",
        0x25 => "data-abort-same",
        0x26 => "sp-alignment",
        0x28 => "fp-exception-a32",
        0x2c => "fp-exception-a64",
        0x2f => "serror-syndrome",
        0x30 => "breakpoint-lower",
        0x31 => "breakpoint-same",
        0x32 => "software-step-lower",
        0x33 => "software-step-same",
        0x34 => "watchpoint-lower",
        0x35 => "watchpoint-same",
        0x38 => "bkpt-a32",
        0x3a => "vector-catch-a32",
        0x3c => "brk",
        _ => return alloc::format!("ec-{ec:#04x}"),
    };
    String::from(name)
}

impl Default for Lines {
    /// A processor that is **running**, which is what every board that does
    /// not say otherwise means.
    ///
    /// Written out rather than derived because `AtomicBool::default()` is
    /// false, and a derived `Default` would have silently switched every
    /// existing board off.
    fn default() -> Lines {
        Lines {
            pending: AtomicU64::new(0),
            reset: AtomicBool::new(false),
            power: AtomicU32::new(0),
            timer_routed: AtomicU64::new(0),
            timer_level: AtomicU64::new(0),
            powered: AtomicBool::new(true),
            start_entry: AtomicU64::new(0),
            start_context: AtomicU64::new(0),
            start_pending: AtomicBool::new(false),
            cluster: None,
            counter: sync::Mutex::new(None),
            counter_attached: AtomicBool::new(false),
            exceptions: rsemu_core::trace::Exceptions::new(Lines::EXCEPTION_CODES),
        }
    }
}

impl Lines {
    /// The `IRQ` input.
    pub const IRQ: u64 = 1 << 0;
    /// The `FIQ` input.
    pub const FIQ: u64 = 1 << 1;

    /// The EL1 physical timer's output, as
    /// [`route_timer`](Lines::route_timer) and
    /// [`timer_level`](Lines::timer_level) name it.
    pub const TIMER_PHYS: u64 = 1 << 0;
    /// The EL1 virtual timer's output.
    pub const TIMER_VIRT: u64 = 1 << 1;

    /// The `exc` code space: a synchronous exception as its `ESR_ELx.EC`
    /// (six bits, `0..64`), then the three asynchronous kinds above it —
    /// see [`Lines::EXC_IRQ`].
    ///
    /// No target exception level in the code, because there is only one:
    /// this core implements EL0 and EL1 (`ID_AA64PFR0_EL1`), and every
    /// exception it takes is taken to EL1. A core that grows EL2 would widen
    /// this to one block per target level — `el2.hvc-a64` and `el1.svc-a64`
    /// are different findings about a hypervisor — and until then a prefix
    /// would be a constant on every row.
    const EXCEPTION_CODES: u32 = 67;
    /// `exc` code for an IRQ.
    const EXC_IRQ: u32 = 64;
    /// `exc` code for an FIQ.
    const EXC_FIQ: u32 = 65;
    /// `exc` code for an SError.
    const EXC_SERROR: u32 = 66;

    /// An exception of `kind` was delivered into the guest; `class` is its
    /// `ESR_ELx.EC` when it is synchronous.
    #[inline]
    fn count_exception(&self, kind: sysreg::VectorKind, class: Option<u64>) {
        use sysreg::VectorKind;
        let code = match (kind, class) {
            // EC is six bits; the mask keeps a malformed one on a real row
            // rather than on an interrupt's.
            (VectorKind::Synchronous, Some(ec)) => (ec & 0x3f) as u32,
            // A synchronous exception with no syndrome is not one this core
            // raises; `other` is the honest row for it.
            (VectorKind::Synchronous, None) => u32::MAX,
            (VectorKind::Irq, _) => Lines::EXC_IRQ,
            (VectorKind::Fiq, _) => Lines::EXC_FIQ,
            (VectorKind::SError, _) => Lines::EXC_SERROR,
        };
        self.exceptions.count(code);
    }

    /// Every exception taken so far, named from DDI 0487's exception class
    /// table ([`exception_class_name`]).
    fn exception_report(&self) -> Vec<rsemu_core::trace::ExceptionCount> {
        self.exceptions.report(|code| match code {
            Lines::EXC_IRQ => (String::from("irq"), true),
            Lines::EXC_FIQ => (String::from("fiq"), true),
            Lines::EXC_SERROR => (String::from("serror"), true),
            ec => (exception_class_name(u64::from(ec)), false),
        })
    }

    /// Drive one input.
    pub fn set(&self, mask: u64, asserted: bool) {
        if asserted {
            self.pending.fetch_or(mask, Ordering::Relaxed);
        } else {
            self.pending.fetch_and(!mask, Ordering::Relaxed);
        }
    }

    /// Overwrite every input at once, which is what a snapshot restore does.
    pub fn set_all(&self, value: u64) {
        self.pending.store(value, Ordering::Relaxed);
    }

    /// Which inputs are asserted.
    #[must_use]
    pub fn pending(&self) -> u64 {
        self.pending.load(Ordering::Relaxed)
    }

    /// Latch a reset request.
    pub fn request_reset(&self) {
        self.reset.store(true, Ordering::Relaxed);
    }

    /// Take a latched reset request, clearing it.
    ///
    /// A relaxed load first, for the reason [`Lines::take_start`] gives: this
    /// is asked once per interpreted instruction, the answer is nearly always
    /// "no", and a `swap` is a locked operation even when nothing contends.
    pub fn take_reset_request(&self) -> bool {
        self.reset.load(Ordering::Relaxed) && self.reset.swap(false, Ordering::Relaxed)
    }

    /// Whether a reset is latched, without taking it.
    #[must_use]
    pub fn reset_requested(&self) -> bool {
        self.reset.load(Ordering::Relaxed)
    }

    /// Record what a PSCI call asked the board to do.
    ///
    /// The **first** request wins, exactly as it does at the other end of the
    /// wire: a shutdown path that asks to power off and then resets must not
    /// come back up.
    pub fn request_power(&self, what: PowerRequest) {
        let _ = self
            .power
            .compare_exchange(0, what as u32, Ordering::Relaxed, Ordering::Relaxed);
    }

    /// Whether a power request is waiting for
    /// [`Lines::take_power_request`], without taking it.
    #[must_use]
    pub fn power_requested(&self) -> bool {
        self.power.load(Ordering::Relaxed) != 0
    }

    /// Take a pending power request, clearing it.
    ///
    /// Load-then-swap, like [`Lines::take_reset_request`] and for the same
    /// reason.
    pub fn take_power_request(&self) -> Option<PowerRequest> {
        if self.power.load(Ordering::Relaxed) == 0 {
            return None;
        }
        match self.power.swap(0, Ordering::Relaxed) {
            1 => Some(PowerRequest::Poweroff),
            2 => Some(PowerRequest::Reboot),
            _ => None,
        }
    }

    /// Take one of the generic timer's outputs out of the core and onto a
    /// wire. Called from `Device::connect`, once, before the core runs.
    pub fn route_timer(&self, which: u64) {
        self.timer_routed.fetch_or(which, Ordering::Relaxed);
    }

    /// Whether a system counter is attached.
    #[inline]
    fn has_counter(&self) -> bool {
        self.counter_attached.load(Ordering::Relaxed)
    }

    /// The attached counter's count now, or `None` on a core that counts
    /// for itself.
    ///
    /// The test is inline and the asking is not: a core that counts for
    /// itself keeps the code it had around every place this is called from.
    #[inline]
    fn counter_ticks(&self) -> Option<u64> {
        if !self.has_counter() {
            return None;
        }
        self.ask_counter()
    }

    #[cold]
    #[inline(never)]
    fn ask_counter(&self) -> Option<u64> {
        self.counter.lock().as_deref().map(CounterSource::ticks)
    }

    /// The attached counter's rate, if there is one and it knows.
    #[cold]
    #[inline(never)]
    fn counter_hz(&self) -> Option<u32> {
        self.counter.lock().as_deref().and_then(CounterSource::hz)
    }

    /// Replace the attached counter, returning the one it replaces.
    fn set_counter(
        &self,
        source: Option<Arc<dyn CounterSource>>,
    ) -> Option<Arc<dyn CounterSource>> {
        let mut slot = self.counter.lock();
        self.counter_attached
            .store(source.is_some(), Ordering::Relaxed);
        ::core::mem::replace(&mut *slot, source)
    }

    /// Which timer outputs the board took out of the core.
    #[must_use]
    pub fn routed_timers(&self) -> u64 {
        self.timer_routed.load(Ordering::Relaxed)
    }

    /// Record what the timer outputs are doing now.
    pub fn set_timer_level(&self, levels: u64) {
        self.timer_level.store(levels, Ordering::Relaxed);
    }

    /// What the timer outputs were doing at the end of the last step.
    #[must_use]
    pub fn timer_level(&self) -> u64 {
        self.timer_level.load(Ordering::Relaxed)
    }

    /// Whether this processor is running.
    #[must_use]
    pub fn powered(&self) -> bool {
        self.powered.load(Ordering::Acquire)
    }

    /// Switch this processor on or off directly, which is what a reset and a
    /// snapshot restore do.
    pub fn set_powered(&self, on: bool) {
        self.powered.store(on, Ordering::Release);
    }

    /// `CPU_OFF`: stop this processor. It notices at its next instruction
    /// boundary and retires nothing after that.
    pub fn power_off(&self) {
        self.powered.store(false, Ordering::Release);
    }

    /// `CPU_ON`: start this processor at `entry` with `context` in `X0`.
    ///
    /// The order matters and is `Release`-ordered for it: the entry point and
    /// the context are stored **before** `start_pending`, which is stored
    /// before `powered`. A target that saw `powered` first and `start_pending`
    /// later would run one instruction from wherever it happened to be
    /// pointing — which, out of reset, is the boot processor's own reset
    /// vector.
    pub fn request_start(&self, entry: u64, context: u64) {
        self.start_entry.store(entry, Ordering::Relaxed);
        self.start_context.store(context, Ordering::Relaxed);
        self.start_pending.store(true, Ordering::Release);
        self.powered.store(true, Ordering::Release);
    }

    /// Take a pending start, clearing it: the entry point and the context id.
    ///
    /// A relaxed **load** before the read-modify-write, because this is asked
    /// once per interpreted instruction and an uncontended `swap` is still a
    /// locked operation on the hosts that have one. The load can only be
    /// stale in the direction that costs nothing: a start that arrived a
    /// nanosecond ago is applied one instruction later.
    pub fn take_start(&self) -> Option<(u64, u64)> {
        if !self.start_pending.load(Ordering::Relaxed) {
            return None;
        }
        if !self.start_pending.swap(false, Ordering::Acquire) {
            return None;
        }
        Some((
            self.start_entry.load(Ordering::Relaxed),
            self.start_context.load(Ordering::Relaxed),
        ))
    }

    /// The whole power state, for a snapshot: powered, pending, entry,
    /// context.
    #[must_use]
    pub fn power_state(&self) -> (bool, bool, u64, u64) {
        (
            self.powered.load(Ordering::Relaxed),
            self.start_pending.load(Ordering::Relaxed),
            self.start_entry.load(Ordering::Relaxed),
            self.start_context.load(Ordering::Relaxed),
        )
    }

    /// Put it back, which is what a restore does.
    pub fn set_power_state(&self, state: (bool, bool, u64, u64)) {
        let (powered, pending, entry, context) = state;
        self.start_entry.store(entry, Ordering::Relaxed);
        self.start_context.store(context, Ordering::Relaxed);
        self.start_pending.store(pending, Ordering::Release);
        self.powered.store(powered, Ordering::Release);
    }

    /// The roster this core's siblings are on, if the board gave it one.
    #[must_use]
    pub fn cluster(&self) -> Option<&Arc<psci::Cluster>> {
        self.cluster.as_ref()
    }
}

/// What a PSCI call asked the board to do, as it crosses the execution lock.
///
/// A plain `u32` in the atomic, because `core::sync` has no atomic enum and a
/// power request is exactly two values plus "nothing".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PowerRequest {
    /// `PSCI_SYSTEM_OFF`.
    Poweroff = 1,
    /// `PSCI_SYSTEM_RESET`.
    Reboot = 2,
}

/// The values a machine file's `engine` property takes.
///
/// Named in every build, whatever the features, so that a description
/// validates identically everywhere and a build that cannot run one refuses it
/// by name rather than by "expected one of `interp`".
const ENGINES: &[&str] = &["interp", "jit", "jit-host"];

/// Which execution engine a core runs on.
///
/// Not in [`Config`] and not in the snapshot: a snapshot taken under one
/// engine must restore under the other, and there is nothing engine-specific
/// in one to interchange (`ROADMAP.md` §4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Engine {
    /// The interpreter: one instruction at a time, and the oracle everything
    /// else is measured against (CLAUDE.md, "CPU cores").
    #[default]
    Interp,
    /// The translation runtime, executing lifted blocks on the portable IR
    /// interpreter: `ROADMAP.md` §9's software TLB, block cache, block
    /// chaining and self-modifying-code detection, with no host code
    /// generation.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64-lift")))]
    Jit,
    /// The same, with the host code generator attached where the build and the
    /// host have one. A block the generator refuses runs on the portable
    /// backend, so this is a speed knob and never a semantic one.
    ///
    /// Attach CPUs to the same address space before starting parallel
    /// workers. Once two CPUs have registered with its exclusive monitor,
    /// native blocks use the CPU's memory helpers for loads and stores,
    /// even after a CPU detaches. This protects shared RAM only among
    /// participants in that monitor. A core without a monitor slot or
    /// on a different space can share the backing RAM undetected.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64-lift")))]
    JitHost,
}

#[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
impl Engine {
    /// Whether this engine runs blocks through the translation runtime.
    const fn translates(self) -> bool {
        matches!(self, Engine::Jit | Engine::JitHost)
    }
}

/// Everything the interpreter mutates, behind one lock.
#[derive(Debug)]
struct Session {
    state: State,
    /// Derived state: never serialized, invalidated by the translation
    /// generation counter (`ROADMAP.md` §4.5).
    tlb: Tlb,
    space: Option<Arc<AddressSpace>>,
    /// This core's registration in `space`'s global exclusive monitor — DDI
    /// 0487 B2.9's *global* monitor, the one `State::exclusive` is not.
    ///
    /// Derived state, like the TLB beside it: the architectural reservation is
    /// `State::exclusive`, and this is the shared broadcast of it that lets
    /// another observer's store clear it. Held here rather than in `state`
    /// because it belongs to the *space*, and because a reset replaces `state`
    /// while leaving the core plugged into the same memory. `None` if the
    /// space had no free slot, which leaves the reservation core-local.
    monitor: Option<MonitorSlot>,
    /// The translation state, built on first use because §4.4 says `new`
    /// performs no outward action — and a 256 MiB code buffer is an outward
    /// action.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    jit: Option<Box<engine::Jit>>,
    /// The access watch a consumer attached
    /// ([`ExitingCore::set_access_watch`]), and the interpreter's scratch
    /// beside it. Configuration, like the exit mask: a reset replaces
    /// `state` and leaves this, and a snapshot does not carry it.
    observe: Option<Box<exec::Observing>>,
}

impl Session {
    /// Arm the access pass or take it back (`ExitingCore::set_access_pass`).
    ///
    /// The pass lives beside the watch, and with no watch attached what
    /// holds it is kept for it alone until it is spent — so the one field
    /// the access path tests says whether there is anything to do.
    fn set_pass(&mut self, armed: bool) {
        match self.observe.as_deref_mut() {
            Some(observe) => observe.set_pass(armed),
            None => self.observe = exec::Observing::new(None, armed),
        }
        Session::settle_observe(&mut self.observe);
    }

    /// Drop what was kept for a pass alone once the pass is spent, so that
    /// a core nobody is watching goes back to testing a `None` — and to its
    /// translating engine.
    #[inline]
    fn settle_observe(observe: &mut Option<Box<exec::Observing>>) {
        if observe.as_deref().is_some_and(exec::Observing::idle) {
            *observe = None;
        }
    }
}

/// One AArch64 core.
///
/// # Locking
///
/// Execution state sits behind one [`sync::Mutex`] at [`LockRank::BUS`]: a CPU
/// is a bus master and holds this lock while calling into device models, which
/// take their own `DEVICE`-ranked locks. The interrupt lines are *not* under
/// it — they are atomics in [`Lines`].
#[derive(Debug)]
pub struct Cpu {
    cfg: Config,
    /// Which execution engine this core runs on. Construction property, not
    /// architectural state.
    engine: Engine,
    lines: Arc<Lines>,
    session: sync::Mutex<Session>,
    /// Which architectural traps leave the core instead of vectoring into the
    /// guest ([`ExitMask`]).
    ///
    /// An atomic rather than a field of [`Config`] because a consumer changes
    /// it while the core runs, and because it must survive a reset. It is
    /// deliberately not in the snapshot.
    exits: AtomicU32,
    /// This core's identity in `MemAttrs::requester`, assigned at bind time.
    requester: AtomicU32,
    /// The wire sinks handed out by [`Device::sink`], kept alive here — a net
    /// holds only a weak reference to a sink.
    pins: sync::Mutex<Pins>,
    /// *Unwind at your next instruction boundary* (`ROADMAP.md` §4.7).
    exit: sync::Mutex<Option<ExitFlag>>,
    /// The cursor the machine layer hands every runnable device: where this
    /// core publishes its position before each data access, so a
    /// lazily-advanced device it reaches mid-budget reads the tick of the
    /// access rather than the tick the budget began on, and what it asks
    /// whether an access moved the end of the budget in
    /// ([`Cpu::run_budget`]). Wiring, not guest state.
    cursor: sync::Mutex<Option<TickCursor>>,
    /// The `WATCH` exit the last [`Device::run`] call ended on, until
    /// [`Device::take_access_stop`] takes it. Wiring, not guest state: never
    /// saved, and written only on the path an observer's stop takes.
    access_stop: sync::Mutex<Option<Exit>>,
}

/// One scheduled budget's wiring, taken at the top of [`Cpu::run_budget`]
/// and lent to every `Exec` of the call as an `exec::Position`.
#[derive(Debug)]
struct Live {
    /// Where the core publishes its position.
    cursor: TickCursor,
    /// The position, in the cursor's ticks, at which the call's allowance
    /// begins: the anchor the scheduler set plus the debt this budget pays.
    base: u64,
    /// What an access asks whether it moved the end of the budget in.
    stops: Option<Stops>,
}

/// The sinks this core has published, one per input pin, and the nets its
/// four output pins drive.
///
/// A core with *outputs* is new here and is worth a sentence. Two of them are
/// the generic timer's, which on a board with an interrupt controller is a
/// private peripheral interrupt rather than something internal (see
/// [`Lines::route_timer`]); the other two carry a PSCI request out to whatever
/// the board does about it. All four are driven from
/// [`Cpu::step_to_exit`] **after** the execution lock is released, which is
/// the re-entrancy contract and is what stops a `SYSTEM_OFF` re-entering the
/// core through the device it just poked.
#[derive(Debug, Default)]
struct Pins {
    interrupts: Vec<(u64, Arc<InterruptPin>)>,
    reset: Option<Arc<ResetPin>>,
    /// The EL1 physical timer's interrupt output, `cntp`.
    cntp: Option<WireSource>,
    /// The EL1 virtual timer's interrupt output, `cntv`.
    cntv: Option<WireSource>,
    /// Pulsed when a guest calls `PSCI_SYSTEM_OFF`.
    poweroff: Option<WireSource>,
    /// Pulsed when a guest calls `PSCI_SYSTEM_RESET`.
    reboot: Option<WireSource>,
}

impl Cpu {
    /// A core in its power-on state, with no address space yet.
    ///
    /// Two-phase construction (`ROADMAP.md` §4.4): nothing observable happens
    /// until [`attach_space`](Cpu::attach_space) and [`Device::realize`].
    #[must_use]
    pub fn new(cfg: Config) -> Cpu {
        Cpu::new_in_cluster(cfg, None)
    }

    /// The same, on a board whose processors can see each other.
    ///
    /// The roster is handed in at construction rather than attached later
    /// because it lives on [`Lines`], which is behind an `Arc` from the first
    /// line of this function — and because a core that joined its cluster
    /// after the machine started running would be a processor `CPU_ON` could
    /// miss.
    ///
    /// It registers **nothing**: joining the roster is the caller's, because
    /// only the caller knows whether the affinity it would register under is
    /// already taken. See [`Cpu::from_props`].
    #[must_use]
    pub fn new_in_cluster(cfg: Config, cluster: Option<Arc<psci::Cluster>>) -> Cpu {
        Cpu {
            engine: Engine::Interp,
            lines: Arc::new(Lines {
                powered: AtomicBool::new(cfg.start),
                cluster,
                ..Lines::default()
            }),
            session: sync::Mutex::with_rank(
                LockRank::BUS,
                Session {
                    state: State::new(&cfg),
                    tlb: Tlb::new(),
                    space: None,
                    monitor: None,
                    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
                    jit: None,
                    observe: None,
                },
            ),
            exits: AtomicU32::new(ExitMask::NONE.bits()),
            requester: AtomicU32::new(cfg.requester.0),
            pins: sync::Mutex::new(Pins::default()),
            exit: sync::Mutex::new(None),
            cursor: sync::Mutex::new(None),
            access_stop: sync::Mutex::new(None),
            cfg,
        }
    }

    /// Build one from machine-description properties.
    ///
    /// # Errors
    ///
    /// If a property has the wrong type or an out-of-range value, if `cpu`
    /// names a part this core does not implement, or if a property nothing
    /// here accepts was given.
    pub fn from_props(props: &Props) -> Result<Cpu> {
        let mut r = props.reader();
        let names: Vec<&str> = Config::PARTS.iter().map(|(n, _)| *n).collect();
        let part = r.or_enum("cpu", "cortex-a53", &names)?;
        let reset_vector = r.or("reset", 0u64)?;
        let mpidr = r.or("mpidr", 0x8000_0000u64)?;
        let cntfrq = r.or("cntfrq", 0u64)?;
        let cntdiv = r.or("cntdiv", 1u64)?;
        // Which instruction, if either, this board answers PSCI calls on. The
        // default is `none`, which is the architectural answer for a core with
        // neither EL2 nor EL3: a board that wants a firmware interface asks
        // for it, and `a64-mini` never has.
        let conduit = r.or_enum("psci", "none", psci::Conduit::NAMES)?;
        let cpus = r.or_range("cpus", 1u64, 1..=256)?;
        // The roster `CPU_ON` reaches its siblings through, and whether this
        // core comes out of reset running. Both default to what a
        // single-processor board means, so an ordinary machine file writes
        // neither.
        let cluster = r.or_str("cluster", psci::DEFAULT_CLUSTER)?;
        let start = r.or("start", true)?;
        // Every value is named in every build, so a machine file validates the
        // same everywhere and a build that cannot run one says *why* rather
        // than "expected one of `interp`".
        let want = r.or_enum("engine", "interp", ENGINES)?;
        let want_jit = want != "interp";
        r.finish()?;

        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        let engine = match want {
            "jit-host" => Engine::JitHost,
            "jit" => Engine::Jit,
            _ => Engine::Interp,
        };
        #[cfg(not(all(feature = "cpu-arm-a64-lift", feature = "jit")))]
        let engine = Engine::Interp;
        #[cfg(not(all(feature = "cpu-arm-a64-lift", feature = "jit")))]
        if want_jit {
            return Err(Error::Property(alloc::string::String::from(
                "`engine = \"jit\"` needs a build with the `cpu-arm-a64-lift` and `jit` \
                 features; this one has only the interpreter. Refused rather than \
                 interpreted silently, because an engine that is not the one you asked \
                 for is a measurement that quietly means nothing",
            )));
        }
        let _ = want_jit;

        // `CNTFRQ_EL0` is a 32-bit field, so a board naming a wider frequency
        // is naming one the guest could never write back — and it would read
        // one value and write another, which is the sort of asymmetry a driver
        // uses to decide the register is broken.
        if cntfrq > u64::from(u32::MAX) {
            return Err(Error::Property(alloc::format!(
                "`cntfrq` is CNTFRQ_EL0, a 32-bit field, and {cntfrq} does not fit in one"
            )));
        }
        // Refused rather than clamped: a board that wrote `cntdiv = 0` meant
        // something, and silently reading it as 1 would give the guest a
        // counter running a hundred times too fast with nothing to say so.
        if cntdiv == 0 {
            return Err(Error::Property(alloc::string::String::from(
                "`cntdiv` is how many core ticks make one system-counter tick                  and cannot be zero",
            )));
        }
        let cfg = Config::by_name(part).ok_or_else(|| {
            Error::Property(alloc::format!("`cpu` names an unknown part `{part}`"))
        })?;
        let psci = psci::Conduit::by_name(conduit)
            .ok_or_else(|| Error::Property(alloc::format!("`psci` names `{conduit}`")))?;
        let cfg = Config {
            reset_vector,
            mpidr,
            cntfrq,
            cntdiv,
            psci,
            cpus,
            start,
            ..cfg
        };
        // A `Props` that belongs to no build gets a private cluster, so a core
        // a test builds by hand still works and simply meets nobody.
        let roster = psci::Cluster::attach(props, cluster)?;
        let cpu = Cpu::new_in_cluster(cfg, Some(Arc::clone(&roster))).with_engine(engine);
        // Registered *after* construction, because the roster holds a `Weak`
        // to the very `Lines` construction allocates. A refusal here is two
        // processors with one `MPIDR_EL1`, which is a board that cannot mean
        // anything: `CPU_ON` would start whichever the roster happened to
        // find and `AFFINITY_INFO` would report on the other one.
        if !roster.join(psci::affinity_of(mpidr), Arc::downgrade(&cpu.lines)) {
            return Err(Error::Property(alloc::format!(
                "`mpidr` {mpidr:#x} names affinity {:#x}, which another processor in cluster                  `{cluster}` already has: PSCI addresses a processor by its affinity, so two                  with the same one cannot both be started",
                psci::affinity_of(mpidr)
            )));
        }
        Ok(cpu)
    }

    /// The same core, running on `engine`.
    ///
    /// A consuming builder because an engine is chosen when a core is built,
    /// like every other construction property; a machine file says
    /// `engine = "jit"` and reaches the same place through
    /// [`from_props`](Cpu::from_props).
    #[must_use]
    pub fn with_engine(mut self, engine: Engine) -> Cpu {
        self.engine = engine;
        self
    }

    /// Which execution engine this core runs on.
    #[must_use]
    pub fn engine(&self) -> Engine {
        self.engine
    }

    /// What this core's translated engine has done, or `None` on a core
    /// running the interpreter.
    ///
    /// A statistic and never a behaviour — the engines are indistinguishable
    /// to the guest — but a backend whose coverage is unmeasured is a backend
    /// whose coverage rots, which is why it is counted rather than assumed.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "cpu-arm-a64-lift")))]
    #[must_use]
    pub fn jit_stats(&self) -> Option<JitStats> {
        self.session.lock().jit.as_ref().map(|jit| jit.stats())
    }

    /// This core's configuration.
    #[must_use]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// Give the core the address space it executes from.
    pub fn attach_space(&self, space: Arc<AddressSpace>) {
        let mut session = self.session.lock();
        // Release first. Reattaching this CPU to the same space with
        // two overlapping slots would put a single-CPU machine into
        // shared mode permanently.
        session.state.clear_local_reservation();
        drop(session.monitor.take());
        session.monitor = MonitorSlot::new(Arc::clone(&space), RESERVATION_SHIFT);
        session.space = Some(space);
        // Everything derived from the old space is now about the wrong one:
        // the translations, the pages the interpreter resolved to its stores,
        // the shadow that carries host addresses out of it, and every block
        // lifted through it. Two spaces' topology generations are not
        // comparable, so none of them would notice on its own.
        session.tlb = Tlb::new();
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
    }

    /// The address space this core executes from, if one is attached.
    #[must_use]
    pub fn space(&self) -> Option<Arc<AddressSpace>> {
        self.session.lock().space.clone()
    }

    /// Set the id accesses this core initiates carry.
    pub fn set_requester(&self, id: RequesterId) {
        self.requester.store(id.0, Ordering::Relaxed);
    }

    /// The configuration as it stands, with the bind-time requester folded in.
    fn effective_config(&self) -> Config {
        Config {
            requester: RequesterId(self.requester.load(Ordering::Relaxed)),
            ..self.cfg
        }
    }

    /// Read one of `X0`-`X30`. Any other index reads zero, because there is no
    /// `X31`.
    #[must_use]
    pub fn x(&self, index: u32) -> u64 {
        if index >= 31 {
            return 0;
        }
        self.session.lock().state.x[index as usize]
    }

    /// Write one of `X0`-`X30`. Any other index is discarded.
    pub fn set_x(&self, index: u32, value: u64) {
        if index < 31 {
            self.session.lock().state.x[index as usize] = value;
        }
    }

    /// The program counter.
    #[must_use]
    pub fn pc(&self) -> u64 {
        self.session.lock().state.pc
    }

    /// Set the program counter.
    pub fn set_pc(&self, pc: u64) {
        self.session.lock().state.pc = pc;
    }

    /// The stack pointer the current `PSTATE` selects.
    #[must_use]
    pub fn sp(&self) -> u64 {
        self.session.lock().state.sys.sp()
    }

    /// Write the stack pointer the current `PSTATE` selects.
    pub fn set_sp(&self, value: u64) {
        self.session.lock().state.sys.set_sp(value);
    }

    /// Read a SIMD&FP register whole.
    ///
    /// The 128-bit value, because that is what the register is: a caller
    /// wanting the `S` or `D` view narrows it, and handing out a `u64` here
    /// would quietly discard the top half of a `Q` register a debugger asked
    /// for.
    #[must_use]
    pub fn v(&self, index: u32) -> u128 {
        if index >= fp::V_COUNT as u32 {
            return 0;
        }
        self.session.lock().state.v.q(index)
    }

    /// Write a SIMD&FP register whole. An index past the file is discarded.
    pub fn set_v(&self, index: u32, value: u128) {
        if index < fp::V_COUNT as u32 {
            self.session.lock().state.v.set_q(index, value);
        }
    }

    /// Install the five pointer-authentication keys, as `MSR`s to the ten
    /// `AP*Key{Hi,Lo}_EL1` registers would.
    ///
    /// The level-3 half of pointer authentication: a user-mode process never
    /// writes its own keys — its kernel does, per process, and keeps them
    /// across `fork` — so an embedder standing in for that kernel owns them
    /// and installs them here, then turns the keys on with
    /// [`Cpu::set_pauth_enables`]. Nothing checks the part has
    /// [`isa::Features::pauth`]: on one without it the keys are stored and
    /// never used, because no instruction that would read them decodes.
    pub fn set_pauth_keys(&self, keys: &pac::PauthKeys) {
        self.session.lock().state.sys.keys = *keys;
    }

    /// The five pointer-authentication keys.
    #[must_use]
    pub fn pauth_keys(&self) -> pac::PauthKeys {
        self.session.lock().state.sys.keys
    }

    /// Set which of the four address keys are enabled —
    /// `SCTLR_EL1.{EnIA, EnIB, EnDA, EnDB}` — leaving every other `SCTLR_EL1`
    /// bit as it was.
    ///
    /// The one `SCTLR_EL1` serves EL0 and EL1 alike (there is no EL2 to route
    /// EL0 elsewhere), so this is what a user-mode process runs under. A key
    /// left disabled makes its `PAC*` and `AUT*` instructions return their
    /// operand unchanged and its `HINT`-space forms `NOP`s — which is how
    /// arm64e code runs on a kernel that has not turned the feature on.
    /// `PACGA` has no enable and always computes.
    pub fn set_pauth_enables(&self, enables: pac::PauthEnables) {
        let mut session = self.session.lock();
        let sctlr = &mut session.state.sys.sctlr;
        *sctlr = (*sctlr & !sysreg::sctlr::EN_ALL) | (enables.0 & sysreg::sctlr::EN_ALL);
    }

    /// Which of the four address keys `SCTLR_EL1` has enabled.
    #[must_use]
    pub fn pauth_enables(&self) -> pac::PauthEnables {
        pac::PauthEnables(self.session.lock().state.sys.sctlr & sysreg::sctlr::EN_ALL)
    }

    /// The current exception level.
    #[must_use]
    pub fn el(&self) -> El {
        self.session.lock().state.sys.el
    }

    /// A copy of `PSTATE` and the system registers, for a debugger or a test.
    #[must_use]
    pub fn sysregs(&self) -> SysRegs {
        self.session.lock().state.sys.clone()
    }

    /// Overwrite `PSTATE` and the system registers.
    ///
    /// The TLB is dropped as well, because the new `TTBR0_EL1` and `TCR_EL1`
    /// are almost certainly not the old ones.
    pub fn set_sysregs(&self, regs: SysRegs) {
        let mut session = self.session.lock();
        session.state.sys = regs;
        // The timer outputs are remembered from the registers this replaces.
        session.state.timer_held.set(exec::TimerHeld::NONE);
        session.tlb.flush();
    }

    /// Bus accesses charged since reset.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.session.lock().state.cycles
    }

    /// Whether a `WFI` is currently stalling the core.
    #[must_use]
    pub fn is_waiting(&self) -> bool {
        self.session.lock().state.wfi
    }

    /// The generic timer's system count now — what `CNTPCT_EL0` would read.
    ///
    /// The attached source's count if there is one
    /// ([`attach_counter`](Cpu::attach_counter)), and otherwise this core's
    /// cycles over the board's `cntdiv`.
    #[must_use]
    pub fn counter(&self) -> u64 {
        let cfg = self.effective_config();
        let session = self.session.lock();
        match self.lines.counter_ticks() {
            Some(ticks) => ticks,
            None => cfg.counter_at(session.state.cycles),
        }
    }

    /// Whether a routed timer output may differ from what its wire was last
    /// driven to, with a counter attached.
    ///
    /// A core counting for itself cuts a chain of blocks at the cycle an
    /// output changes on, so the wire is driven when the chain ends. A
    /// change found by looking at an attached counter has already happened:
    /// the interpreter executes one instruction and then drives the wire,
    /// and so must every engine, so that instruction is the interpreter's.
    /// It is also the interpreter's whenever the held outputs have run out,
    /// which is where it looks.
    ///
    /// Out of line, and asked only of a core with a counter attached, so the
    /// run loop of one that counts for itself is the code it was.
    #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
    #[cold]
    #[inline(never)]
    fn timer_wire_is_behind(&self, session: &Session) -> bool {
        if self.lines.routed_timers() == 0 {
            return false;
        }
        let state = &session.state;
        if state.sys.timers_armed() == 0 {
            return self.lines.timer_level() != 0;
        }
        state.timer_held.get().at(state.cycles) != Some(self.lines.timer_level())
    }

    /// Read the system count from `source` instead of deriving it from this
    /// core's own cycles.
    ///
    /// For an embedder running several cores that the guest believes share
    /// one counter: the threads of a user-mode process, or a board that
    /// wants its counter to follow a clock. Give every core the same source
    /// and each reads the same count at the same instant, in `CNTPCT_EL0`
    /// and `CNTVCT_EL0` alike (this model has no `CNTVOFF_EL2`). See
    /// [`counter`](crate::counter) for why one core's cycles cannot be that
    /// count.
    ///
    /// # What changes while a source is attached
    ///
    /// - **The count** is [`CounterSource::ticks`], asked at every read.
    ///   [`Config::cntdiv`] is unused: it relates the count to this core's
    ///   cycles, and the count no longer comes from them.
    /// - **`CNTFRQ_EL0`** reads [`CounterSource::hz`] when the source gives
    ///   one. When it does not (a plain [`AtomicU64`]) the register stays
    ///   what [`Config::with_counter`] or the guest made it, and it is the
    ///   embedder's to configure the rate its source counts at. A guest
    ///   write is kept and shows again once the source is detached.
    /// - **The timers** compare `CNTP_CVAL_EL0` and `CNTV_CVAL_EL0` against
    ///   the source's count, and `TVAL` and `ISTATUS` are computed from it at
    ///   the access. The core cannot know when a count it does not produce
    ///   reaches a comparator, so it looks: when a run begins, when a timer
    ///   register is written, and every [`POLL`](crate::counter::POLL) cycles
    ///   while a timer is enabled and unmasked. An interrupt is therefore
    ///   taken at the first of those looks after the count gets there, not
    ///   on the instruction it gets there. Every engine looks at the same
    ///   places, so with a source that moves only between runs they stay
    ///   identical. With no timer enabled the source is not asked at all.
    /// - **Nothing saved.** The source is wiring: a snapshot holds the same
    ///   bytes with or without one, a reset leaves it attached, and an
    ///   embedder restoring a machine puts the count back itself
    ///   ([`ClockCounter::set_at`](crate::counter::ClockCounter::set_at)).
    ///
    /// The core reads no clock of its own. A source that follows the host
    /// makes the run as reproducible as the host is; one the embedder steps
    /// keeps it exact.
    ///
    /// ```
    /// # #[cfg(target_has_atomic = "64")] {
    /// use rsemu_core::sync::{AtomicU64, Ordering};
    /// use rsemu_cpu_arm::a64::{Config, Cpu};
    /// use std::sync::Arc;
    ///
    /// let count = Arc::new(AtomicU64::new(0));
    /// let (a, b) = (Cpu::new(Config::cortex_a53()), Cpu::new(Config::cortex_a53()));
    /// a.attach_counter(count.clone());
    /// b.attach_counter(count.clone());
    /// count.store(1234, Ordering::Relaxed);
    /// assert_eq!((a.counter(), b.counter()), (1234, 1234));
    /// # }
    /// ```
    pub fn attach_counter(&self, source: Arc<dyn CounterSource>) {
        // Under the session lock: no run is under way, so every run sees
        // one answer from start to end.
        let session = self.session.lock();
        self.lines.set_counter(Some(source));
        session.state.timer_held.set(exec::TimerHeld::NONE);
    }

    /// Take the counter source away again, and hand it back.
    ///
    /// The count is this core's cycles over `cntdiv` from here on, as if no
    /// source had been attached. That is a step in what the guest reads —
    /// the two counts are unrelated, and the core keeps no offset that could
    /// join them without becoming saved state — so detach a core that is
    /// about to be reset or thrown away, not one whose guest is watching the
    /// time.
    pub fn detach_counter(&self) -> Option<Arc<dyn CounterSource>> {
        let session = self.session.lock();
        session.state.timer_held.set(exec::TimerHeld::NONE);
        self.lines.set_counter(None)
    }

    /// How many accesses the address space refused.
    ///
    /// A diagnostic rather than the only evidence: an AArch64 core *can*
    /// report a bus fault to the guest, as an external-abort data abort.
    #[must_use]
    pub fn bus_faults(&self) -> u64 {
        self.session.lock().state.faults
    }

    /// How many TLB lookups hit and how many missed.
    #[must_use]
    pub fn tlb_stats(&self) -> (u64, u64) {
        self.session.lock().tlb.stats()
    }

    /// Forget every translation the core holds, as a `TLBI VMALLE1` would.
    ///
    /// For a host that edits the guest's translation tables itself — a
    /// user-mode embedder playing the kernel — and so has no guest instruction
    /// to do it with. The core notices a write to `TTBR0_EL1`, `TCR_EL1` or
    /// `SCTLR_EL1` on its own; what it cannot see is a descriptor rewritten in
    /// RAM, which on hardware is exactly what TLB maintenance is for (DDI 0487
    /// chapter D8, the TLB maintenance requirements).
    ///
    /// It does what a guest `TLBI` does — bumps `SysRegs::translation_gen`,
    /// which every TLB entry, the compiled path's shadow TLB and a translated
    /// engine's chained-entry check are stamped with — and drops the TLB and
    /// its shadow outright as well, so nothing derived from the old tables
    /// outlives the call.
    pub fn flush_tlb(&self) {
        let mut session = self.session.lock();
        let sys = &mut session.state.sys;
        sys.translation_gen = sys.translation_gen.wrapping_add(1);
        session.tlb.flush();
    }

    /// Abandon this core's exclusive reservation, as `CLREX` would.
    ///
    /// A user-mode host can call this on a context switch or return from
    /// a host-handled system call. It clears the local mark, the expected
    /// bytes and the address space's reservation for this core. No guest
    /// instruction executes, and the clock and other cores are unaffected.
    pub fn clear_exclusive(&self) {
        let mut session = self.session.lock();
        if session.state.exclusive.is_some()
            && let Some(slot) = &session.monitor
        {
            slot.clear();
        }
        session.state.clear_local_reservation();
    }

    /// Drive one of the interrupt inputs directly.
    ///
    /// `mask` is [`Lines::IRQ`] or [`Lines::FIQ`]. This is the method a test
    /// or a hand-wired machine uses; a realized machine drives the same bits
    /// through [`InterruptPin`].
    pub fn set_interrupt(&self, mask: u64, asserted: bool) {
        self.lines.set(mask, asserted);
    }

    /// Which interrupt inputs are asserted.
    #[must_use]
    pub fn interrupts(&self) -> u64 {
        self.lines.pending()
    }

    /// Request a reset. It happens on the next [`step`](Cpu::step), because a
    /// reset is a signal rather than a method call.
    pub fn request_reset(&self) {
        self.lines.request_reset();
    }

    /// Execute one instruction, one exception entry, or one stalled `WFI`.
    ///
    /// Returns the bus accesses charged, which is at least one.
    pub fn step(&self) -> u64 {
        self.step_to_exit().0
    }

    /// Execute one instruction, reporting an [`Exit`] if it produced one.
    pub fn step_to_exit(&self) -> (u64, Option<Exit>) {
        let cfg = self.effective_config();
        let exits = self.exit_mask();
        self.apply_pending_start();
        if !self.lines.powered() {
            // A processor waiting for `CPU_ON`, or one `CPU_OFF` stopped. It
            // is not stalled and it is not faulted; there is simply nothing
            // running on it, so a single step does nothing and charges
            // nothing.
            return (0, None);
        }
        let mut session = self.session.lock();
        if self.lines.take_reset_request() {
            session.state = State::new(&cfg);
            session.tlb.flush();
        }
        let (used, exit) = {
            let Session {
                state,
                tlb,
                space,
                monitor,
                #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
                    jit: _jit,
                observe,
            } = &mut *session;
            if self.lines.has_counter() {
                // A step is a run of its own: see `advance`.
                state.timer_held.set(exec::TimerHeld::NONE);
            }
            // Borrowed, not cloned: the session lock is held for the whole
            // of this block, so the `Arc` cannot go away under it, and a
            // clone is two locked operations per interpreted instruction.
            let Some(space) = space.as_deref() else {
                return (0, None);
            };
            let mut exec = Exec::new(
                state,
                tlb,
                space,
                &cfg,
                &self.lines,
                exits,
                monitor.as_ref(),
            )
            .with_watch(observe.as_deref_mut());
            let used = exec.step();
            // What one interpreted instruction wrote, handed to the block
            // cache. A core whose blocks were invalidated only by `advance`
            // would serve a stale one to anything that mixes this entry point
            // with the run loop — a monitor stepping, a test driving the core
            // by hand.
            #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
            if let Some(jit) = _jit.as_mut() {
                jit.note_writes(&mut exec);
            }
            (used, exec.take_exit())
        };
        // Everything outward happens **here**, with the execution lock
        // released. A wire callback reaches another device, that device may
        // reach back through the bus, and a core that drove a line while
        // holding its own `BUS`-ranked lock would be the deadlock the ranked
        // order exists to prevent (`CLAUDE.md`, the re-entrancy contract).
        drop(session);
        self.drive_outputs();
        (used, exit)
    }

    /// Drive the four output pins from what the last step left behind.
    ///
    /// Never called with the session lock held. The timer levels were sampled
    /// inside the step and stashed in [`Lines`]; the power request was put
    /// there by a PSCI call.
    ///
    /// Returns the timer levels it drove, which is what lets
    /// [`Cpu::advance`] tell a call that would change a wire from one that
    /// would only repeat it.
    fn drive_outputs(&self) -> u64 {
        let routed = self.lines.routed_timers();
        let power = self.lines.take_power_request();
        let levels = self.lines.timer_level();
        if routed == 0 && power.is_none() {
            // The common case, and the whole of what an `a64-mini`-shaped
            // board with no interrupt controller ever does here.
            return levels;
        }
        // Only the pins this call will drive are taken out from under the
        // lock. This runs after every instruction on a board that routes a
        // timer, and it used to clone all four handles and drop them again —
        // the two power pins for a request that arrives once in a boot.
        let pins = self.pins.lock();
        let cntp = (routed & Lines::TIMER_PHYS != 0)
            .then(|| pins.cntp.clone())
            .flatten();
        let cntv = (routed & Lines::TIMER_VIRT != 0)
            .then(|| pins.cntv.clone())
            .flatten();
        let pulse = match power {
            Some(PowerRequest::Poweroff) => pins.poweroff.clone(),
            Some(PowerRequest::Reboot) => pins.reboot.clone(),
            None => None,
        };
        drop(pins);
        if let Some(out) = cntp {
            out.set(Level::from_bool(levels & Lines::TIMER_PHYS != 0));
        }
        if let Some(out) = cntv {
            out.set(Level::from_bool(levels & Lines::TIMER_VIRT != 0));
        }
        // A pulse rather than a level: a request is an event, and the board's
        // end latches it.
        if let Some(out) = pulse {
            out.set(Level::High);
            out.set(Level::Low);
        }
        levels
    }

    /// Apply a `CPU_ON` a sibling asked for, at this core's own instruction
    /// boundary.
    ///
    /// The **architectural reset state**, and then the two things DEN 0022
    /// §5.1.3 says a started processor enters with: `PC` at the entry point
    /// and `X0` holding the context id. Everything else — `SCTLR_EL1`,
    /// `PSTATE`, the translation registers — is what a processor coming out
    /// of reset has, because that is what a warm boot is: the kernel's
    /// secondary entry point does its own MMU setup and would be entitled to
    /// assume nothing else.
    ///
    /// The same route `pc.lapic`'s INIT and Start-Up take into `cpu.x86`, and
    /// for the same reason: the state change belongs to the target, so the
    /// target makes it.
    fn apply_pending_start(&self) {
        let Some((entry, context)) = self.lines.take_start() else {
            return;
        };
        let cfg = self.effective_config();
        Cpu::start(&mut self.session.lock(), &cfg, entry, context);
    }

    /// The state change of [`Cpu::apply_pending_start`], on a session the
    /// caller already holds.
    fn start(session: &mut Session, cfg: &Config, entry: u64, context: u64) {
        // **Except the counter.** DDI 0487 D11.1.2 puts the system counter in
        // the always-on power domain: it does not stop when a processor is
        // switched off and it does not restart when one is switched on. A
        // `CPU_ON` that zeroed `cycles` would hand the started processor a
        // `CNTPCT_EL0` behind every one of its siblings', and a kernel that
        // subtracts two processors' timestamps gets a negative interval out
        // of an unsigned register. `debt` travels with it, because it is the
        // unspent remainder of the same count.
        let (cycles, debt) = (session.state.cycles, session.state.debt);
        session.state = State::new(cfg);
        session.state.cycles = cycles;
        session.state.debt = debt;
        session.state.pc = entry;
        session.state.x[0] = context;
        session.tlb.flush();
        // Derived state, invalidated for the same reason a reset invalidates
        // it: the blocks in the cache were lifted from whatever this core was
        // running before, and a warm-booted processor is running something
        // else (`ROADMAP.md` §4.5).
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
    }

    /// The run loop, on whichever engine this core runs: steps — or chains of
    /// blocks — until `remaining` ticks are charged or something makes the
    /// core stop early.
    ///
    /// `remaining` is what is left of the caller's budget, and it is binding
    /// rather than advisory: the core stops on the same instruction whichever
    /// engine drives it and carries the same `State::debt` into the next
    /// quantum. Both numbers are in the snapshot a machine's state hash is
    /// taken over.
    ///
    /// # One lock for many steps
    ///
    /// This used to be *one* step: take the execution lock, run an instruction
    /// or a chain, release it, drive the outputs, return, and let the caller's
    /// loop come back for the next. Measured under callgrind on an arithmetic
    /// loop, the interpreter spent about 230 of its 680 host instructions per
    /// guest instruction on that round trip — the lock and unlock, a `Config`
    /// built and dropped, three calls that each found nothing to do — and a
    /// translating engine paid it again for every instruction outside the
    /// lifted subset, which is how a floating-point loop came to run *slower*
    /// translated than interpreted.
    ///
    /// So the loop is in here now, under one acquisition, and everything the
    /// old round trip did between two steps is still done between two steps,
    /// in the same order, because each of them is observable:
    ///
    /// * a pending `CPU_ON` is applied and the power state is read **before**
    ///   each step, so a core that switches itself off stops there;
    /// * a reset request is taken before each step;
    /// * the exit mask and the requester are re-read for each step;
    /// * the caller's exit flag is polled after each step
    ///   (`ROADMAP.md` §4.7);
    /// * and the outputs are driven after each step **that could change
    ///   one** — with the lock released, which is the re-entrancy contract
    ///   (`CLAUDE.md`) and the reason this is two nested loops rather than
    ///   one.
    ///
    /// That last one is the only thing skipped, and only where it is provably
    /// nothing: [`Wire::set`](rsemu_core::wire::Wire::set) documents a repeat
    /// of the level a source already drives as delivering nothing, so a step
    /// that left both timer levels where this call last drove them and raised
    /// no power request has nothing to say. The first step of a call always
    /// drives, because what the wires carry from before the call is not this
    /// function's to assume.
    ///
    /// # And where a device moved the end in
    ///
    /// `live` is the scheduled budget's wiring and the position this call
    /// starts at, `None` outside [`Cpu::run_budget`]. The third number
    /// returned is what is left of `remaining` once the call's accesses have
    /// had their say: `remaining` itself unless one reached a lazily-advanced
    /// device that now has an event inside the budget, in which case it is
    /// where that event falls, counted from the start of this call
    /// (`Exec::settle`). This loop stops there, and the caller lowers its
    /// allowance to it.
    fn advance(
        &self,
        mut remaining: u64,
        flag: Option<&ExitFlag>,
        live: Option<(&Live, u64)>,
    ) -> (u64, Option<Exit>, u64) {
        let mut cfg = self.effective_config();
        let mut used = 0u64;
        // The timer levels the wires carry, once this call has driven them.
        let mut driven: Option<u64> = None;
        loop {
            let mut session = self.session.lock();
            if self.lines.has_counter() {
                // The count is not this core's, so nothing says the timer
                // outputs held from the last run still hold: every run
                // begins with a look at the source. The same look under
                // every engine, which is what keeps them identical as long
                // as the source stands still while the core runs.
                session.state.timer_held.set(exec::TimerHeld::NONE);
            }
            let (exit, done) = loop {
                cfg.requester = RequesterId(self.requester.load(Ordering::Relaxed));
                if let Some((entry, context)) = self.lines.take_start() {
                    Cpu::start(&mut session, &cfg, entry, context);
                }
                if !self.lines.powered() {
                    // The whole of what is left, consumed and unused.
                    // Returning zero instead would look like a core that
                    // cannot make progress, and the run loops above break on
                    // that — which would spin the scheduler on a processor
                    // that is merely switched off, and would stop the
                    // *machine's* clock from advancing past it.
                    let idle = remaining.saturating_sub(used).max(1);
                    // And the counter runs anyway, for the reason
                    // `Cpu::start` gives: the system counter is in the
                    // always-on domain and a switched-off processor is not a
                    // stopped clock. This is the only place it can be
                    // charged, because the interpreter — which is what
                    // charges it otherwise — is not running.
                    session.state.cycles = session.state.cycles.wrapping_add(idle);
                    used += idle;
                    break (None, true);
                }
                let exits = self.exit_mask();
                let pos = live.map(|(live, start)| exec::Position {
                    cursor: &live.cursor,
                    start: start.wrapping_add(used),
                    stops: live.stops.as_ref(),
                });
                let (n, exit, room) = self.unit(&mut session, &cfg, exits, pos, remaining - used);
                // A write that armed a timer: the device's new event is where
                // this budget now ends, and from here on it is an end like
                // any other — the first instruction boundary at or past it
                // stops the loop, under every engine.
                remaining = remaining.min(used.saturating_add(room));
                used += n;
                if exit.is_some()
                    || n == 0
                    || used >= remaining
                    || flag.is_some_and(ExitFlag::raised)
                {
                    break (exit, true);
                }
                let routed = self.lines.routed_timers();
                if self.lines.power_requested()
                    || (routed != 0 && driven != Some(self.lines.timer_level()))
                {
                    break (None, false);
                }
            };
            // Everything outward happens **here**, with the execution lock
            // released. A wire callback reaches another device, that device
            // may reach back through the bus, and a core that drove a line
            // while holding its own `BUS`-ranked lock would be the deadlock
            // the ranked order exists to prevent (`CLAUDE.md`, the
            // re-entrancy contract).
            //
            // First, what was kept for a pass alone goes once the pass is
            // spent: here, a stretch at a time, and not an instruction at a
            // time, so a core nobody watches pays nothing for it. Until then
            // the stretch interprets, which costs it time and no ticks.
            Session::settle_observe(&mut session.observe);
            drop(session);
            driven = Some(self.drive_outputs());
            if done {
                return (used, exit, remaining);
            }
        }
    }

    /// One step of [`Cpu::advance`]'s loop with the session held: an
    /// interpreted instruction, or a chain of translated blocks.
    ///
    /// Zero accesses means the core has no address space and cannot run.
    #[inline]
    #[allow(unused_variables)]
    fn unit(
        &self,
        session: &mut Session,
        cfg: &Config,
        exits: ExitMask,
        pos: Option<exec::Position<'_>>,
        remaining: u64,
    ) -> (u64, Option<Exit>, u64) {
        if self.lines.take_reset_request() {
            session.state = State::new(cfg);
            session.tlb.flush();
            #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
            if let Some(jit) = session.jit.as_mut() {
                jit.flush();
            }
        }
        // A block is built without the report in it, so none runs while a
        // watch is attached: the interpreter takes every instruction, which
        // is what makes the records the interpreter's under every engine
        // (`core::exec::observe`, "What an engine has to do").
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if self.engine.translates()
            && session.observe.is_none()
            && !(self.lines.has_counter() && self.timer_wire_is_behind(session))
        {
            if session.jit.is_none() {
                session.jit = Some(Box::new(engine::Jit::new(self.engine == Engine::JitHost)));
            }
            // The compiled fast path's shadow, attached to this core's *own*
            // TLB so the two evict together (`mmu::Tlb::attach_shadow`). It is
            // asked for here rather than at construction because it needs the
            // address space, which arrives with `attach_space`, and only the
            // engine that reads it asks for it at all.
            if !session.tlb.has_shadow()
                && session.jit.as_ref().is_some_and(|jit| jit.wants_shadow())
                && let Some(space) = session.space.clone()
            {
                session.tlb.attach_shadow(space);
            }
            let Session {
                state,
                tlb,
                space,
                monitor,
                jit,
                observe: _,
            } = session;
            // Borrowed, not cloned: the session lock is held for the whole of
            // this call, so the `Arc` cannot go away under it, and a clone is
            // two locked operations per chain.
            let Some(space) = space.as_ref() else {
                return (0, None, remaining);
            };
            let jit = jit.as_mut().expect("just installed");
            return engine::advance(
                jit,
                state,
                tlb,
                space,
                cfg,
                &self.lines,
                exits,
                monitor.as_ref(),
                pos,
                remaining,
            );
        }
        let Session {
            state,
            tlb,
            space,
            monitor,
            #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
                jit: _jit,
            observe,
        } = session;
        // Borrowed, not cloned, for the same reason.
        let Some(space) = space.as_deref() else {
            return (0, None, remaining);
        };
        let mut exec = Exec::new(state, tlb, space, cfg, &self.lines, exits, monitor.as_ref())
            .with_position(pos, remaining)
            .with_watch(observe.as_deref_mut());
        let used = exec.step();
        // What one interpreted instruction wrote, handed to the block cache —
        // see `Cpu::step_to_exit`, which this is the body of.
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = _jit.as_mut() {
            jit.note_writes(&mut exec);
        }
        (used, exec.take_exit(), exec.room())
    }

    /// Execute until at least `budget` accesses have been charged.
    pub fn run(&self, budget: u64) -> u64 {
        let mut used = 0;
        while used < budget {
            let n = self.advance(budget - used, None, None).0;
            if n == 0 {
                break;
            }
            used += n;
        }
        used
    }

    /// Run a scheduler budget, reporting exactly what was consumed — never
    /// more.
    ///
    /// An instruction cannot be stopped half way, so the last one of a budget
    /// usually runs past its end. The overshoot is *carried* — deducted from
    /// the next budget — which keeps the core's access count and the domain's
    /// tick count in step over any number of quanta while never letting a
    /// single one overrun.
    ///
    /// # It can end short of `ticks`, at an event a device took on
    ///
    /// A round's end is fixed before the core runs, from the events the
    /// board's lazily-advanced devices have then. A write that arms a timer
    /// gives a device an event the round was not bounded by, and a device is
    /// delivered its own events where it is caught up: at an access to it, or
    /// at the round's close. So a core that armed one and then ran out of RAM
    /// took the interrupt wherever the round happened to end. Every data
    /// access now publishes the core's position and then asks the scheduler
    /// whether it moved the end of the budget in (`Exec::settle`,
    /// `core::sched::TickCursor::settle`); the answer lowers this loop's
    /// allowance, the core stops at the first instruction boundary at or past
    /// the event under every engine, reports the lowered allowance as
    /// consumed and carries the overrun as debt, and the scheduler ends the
    /// round there. `tests/arm_midround_timer.rs` is the reproduction.
    pub fn run_budget(&self, ticks: u64) -> u64 {
        let owed = self.session.lock().state.debt;
        if owed >= ticks {
            self.session.lock().state.debt = owed - ticks;
            return ticks;
        }
        let exit = self.exit.lock().clone();
        // Where this core stands in its own domain: where the forest says the
        // call began, plus the ticks already run that this budget still owes.
        // And what every access of this call asks whether it moved the end of
        // the budget in: taken once per call, because it answers for this
        // round alone (`TickCursor::stops`).
        // Cloned out in a statement of its own: the guard of a temporary
        // lives to the end of its statement, and `TickCursor::stops` takes a
        // leaf lock of the cursor's own.
        let cursor = self.cursor.lock().clone();
        let live = cursor.map(|cursor| Live {
            base: cursor.anchor().wrapping_add(owed),
            stops: cursor.stops(),
            cursor,
        });
        let mut allowance = ticks - owed;
        let mut used = 0u64;
        while used < allowance {
            let at = live
                .as_ref()
                .map(|live| (live, live.base.wrapping_add(used)));
            let (n, stop, room) = self.advance(allowance - used, exit.as_ref(), at);
            if n == 0 && stop.is_none() {
                break;
            }
            allowance = allowance.min(used.saturating_add(room));
            used += n;
            // An observer asked the core to stop after this instruction
            // (`core::exec::observe`, "Stopping a core the machine runs").
            // `run_to_exit` would return the exit here; this call keeps it
            // for `take_access_stop`, ends the turn on this boundary and
            // executes no more, whatever the scheduler answers. The ticks
            // are accounted below as for any budget that ends inside an
            // instruction. Cold: no exit reaches here unless a watch is
            // attached or a mask is armed.
            //
            // One that refused an access stops the same way, on the
            // boundary before the instruction: it charged nothing, so
            // `used` does not include it, and the turn is ended there with
            // the call that can end one that consumed nothing.
            if let Some(stop) = stop.filter(|stop| stop.reason.is_access_stop()) {
                self.keep_access_stop(stop);
                if let Some(live) = &live {
                    let here = live.base.wrapping_add(used);
                    let _ = if stop.reason == ExitReason::WATCH_BEFORE {
                        live.cursor.end_turn_before(here)
                    } else {
                        live.cursor.end_turn(here)
                    };
                }
                break;
            }
            if n == 0 {
                break;
            }
            // `ROADMAP.md` §4.7's block-boundary check.
            if exit.as_ref().is_some_and(ExitFlag::raised) {
                break;
            }
        }
        if used >= allowance {
            self.session.lock().state.debt = used - allowance;
            // `ticks`, unless an access moved the end of the budget in: then
            // the lowered allowance, which the scheduler ends the round on.
            owed + allowance
        } else {
            self.session.lock().state.debt = 0;
            owed + used
        }
    }

    /// Keep `stop` for [`Device::take_access_stop`], replacing one not taken.
    /// A statement of its own, so the guard is gone before the cursor's leaf
    /// locks are taken.
    #[cold]
    fn keep_access_stop(&self, stop: Exit) {
        *self.access_stop.lock() = Some(stop);
    }

    /// Take the safe point's exit flag out of the cursor the machine layer
    /// hands every runnable device, and keep the cursor to publish this
    /// core's position into.
    pub fn attach_cursor(&self, cursor: &TickCursor) {
        // Every budget ends at an event a device takes on while this core
        // runs, so the scheduler builds it the means to ask
        // ([`Cpu::run_budget`]).
        cursor.stop_at_new_events();
        *self.exit.lock() = Some(cursor.exit_flag());
        *self.cursor.lock() = Some(cursor.clone());
    }

    /// Accesses owed to the next budget — see [`run_budget`](Cpu::run_budget).
    #[must_use]
    pub fn cycle_debt(&self) -> u64 {
        self.session.lock().state.debt
    }

    /// Run until the budget is exhausted or an armed trap leaves the core.
    pub fn run_to_exit_ticks(&self, ticks: u64) -> Run {
        let owed = self.session.lock().state.debt;
        if owed >= ticks {
            self.session.lock().state.debt = owed - ticks;
            return Run::completed(Consumed::new(ticks));
        }
        let allowance = ticks - owed;
        let mut used = 0u64;
        while used < allowance {
            let (n, exit, _) = self.advance(allowance - used, None, None);
            used += n;
            // The exit is collected *before* a zero-tick step is read as "no
            // address space": a step that exits must be reported whatever it
            // charged. Every step is floored at one tick today, so the other
            // order could not lose one yet — but it would the day a step that
            // faults before its first access stops being charged, which is
            // how the A-profile core lost its prefetch aborts.
            if let Some(exit) = exit {
                let total = owed + used;
                self.session.lock().state.debt = total.saturating_sub(ticks);
                return Run::exited(Consumed::new(total.min(ticks)), exit);
            }
            if n == 0 {
                break;
            }
        }
        if used >= allowance {
            self.session.lock().state.debt = used - allowance;
            Run::completed(Consumed::new(ticks))
        } else {
            self.session.lock().state.debt = 0;
            Run::completed(Consumed::new(owed + used))
        }
    }

    /// Where a virtual address is mapped, as a debugger asks it.
    ///
    /// `None` is "the tables map nothing there". With `SCTLR_EL1.M` clear this
    /// is the identity and cannot fail.
    ///
    /// Side-effect free by construction rather than by care: the walk is handed
    /// an [`mmu::ReadDescriptor`], which has no write half at all, it does not
    /// consult or fill the core's TLB, it charges no cycles, and its descriptor
    /// reads carry [`MemAttrs::DEBUG`]. It is also permission-free — it answers
    /// where the page is, not whether an access would be allowed — so a page
    /// with its access flag clear still resolves.
    #[must_use]
    pub fn translate_debug(&self, va: u64) -> Option<u64> {
        let cfg = self.effective_config();
        let session = self.session.lock();
        let space = session.space.as_ref()?;
        exec::debug_translate(&session.state, space, &cfg, va)
    }

    /// Disassemble `count` instructions starting at the **virtual** address
    /// `pc`, reading guest memory with debug attributes.
    ///
    /// This is the one to hand [`pc`](Cpu::pc). Debug attributes are the
    /// point: a monitor listing the code around the program counter must not
    /// pop a FIFO or clear a status bit on the way, and neither must the walk
    /// that finds it.
    #[must_use]
    pub fn disassemble_virtual(&self, pc: u64, count: usize) -> Vec<disasm::Disassembled> {
        let Some(space) = self.space() else {
            return Vec::new();
        };
        let cfg = self.effective_config();
        let attrs = MemAttrs::DEBUG.with_requester(cfg.requester);
        disasm::disassemble_run(pc, count, cfg.features, |addr| {
            let phys = self
                .translate_debug(addr)
                .ok_or(disasm::Missing::Untranslated)?;
            space
                .read(phys, Width::U32, attrs)
                .map(|v| v as u32)
                .map_err(|_| disasm::Missing::Unmapped)
        })
    }

    /// Disassemble `count` instructions starting at the **physical** address
    /// `addr`.
    ///
    /// The untranslated form, and not a legacy shim: a monitor inspecting a
    /// firmware image and every board bring-up test genuinely want a bus
    /// address. The caller says which it means — that is why neither of these
    /// is called `disassemble`.
    #[must_use]
    pub fn disassemble_physical(&self, addr: u64, count: usize) -> Vec<disasm::Disassembled> {
        let Some(space) = self.space() else {
            return Vec::new();
        };
        let cfg = self.effective_config();
        let attrs = MemAttrs::DEBUG.with_requester(cfg.requester);
        disasm::disassemble_run(addr, count, cfg.features, |at| {
            space
                .read(at, Width::U32, attrs)
                .map(|v| v as u32)
                .map_err(|_| disasm::Missing::Unmapped)
        })
    }
}

/// The `cpu.arm.a64` device class.
///
/// Version 2: the snapshot chunk grew by the six generic-timer registers.
/// Bumped rather than migrated, because a version-1 snapshot has no timer
/// state to migrate *from* and restoring one into a core whose comparators
/// then read as zero would be a machine that fires an interrupt it never armed.
pub static CLASS: DeviceClass = DeviceClass {
    name: "cpu.arm.a64",
    version: 2,
    summary: "AArch64 A64 integer core with EL0/EL1, the VMSAv8-64 MMU, \
              the generic timer and a disassembler",
    properties: &[
        PropertySpec {
            name: "cpu",
            kind: ValueKind::Str,
            required: false,
            summary: "which part: `armv8.0`, `cortex-a53`, `cortex-a72` or `neoverse-n1`",
        },
        PropertySpec {
            name: "reset",
            kind: ValueKind::Uint,
            required: false,
            summary: "the address the program counter starts at (RVBAR_EL1; default 0)",
        },
        PropertySpec {
            name: "mpidr",
            kind: ValueKind::Uint,
            required: false,
            summary: "the value MPIDR_EL1 reports, which is how an SMP guest tells cores apart",
        },
        PropertySpec {
            name: "cntfrq",
            kind: ValueKind::Uint,
            required: false,
            summary: "what CNTFRQ_EL0 reports out of reset, in Hz (default 0: nobody said)",
        },
        PropertySpec {
            name: "cntdiv",
            kind: ValueKind::Uint,
            required: false,
            summary: "how many core ticks make one system-counter tick; \
                      `cntfrq * cntdiv` is the core's clock rate (default 1)",
        },
        PropertySpec {
            name: "engine",
            kind: ValueKind::Str,
            required: false,
            summary: "which execution engine: `interp`, `jit` (the translation runtime), \
                      or `jit-host` (the same, with the host code generator). Both JIT \
                      values need `cpu-arm-a64-lift` and `jit`",
        },
        PropertySpec {
            name: "psci",
            kind: ValueKind::Str,
            required: false,
            summary: "which instruction the board answers PSCI calls on: \
                      `smc`, `hvc`, or `none` (default none)",
        },
        PropertySpec {
            name: "cpus",
            kind: ValueKind::Uint,
            required: false,
            summary: "how many processors the machine has, for PSCI CPU_ON on a board                       whose cores are not on one cluster (default 1)",
        },
        PropertySpec {
            name: "cluster",
            kind: ValueKind::Str,
            required: false,
            summary: "which processor cluster this core joins, so that PSCI CPU_ON can                       reach its siblings (default `cluster`)",
        },
        PropertySpec {
            name: "start",
            kind: ValueKind::Bool,
            required: false,
            summary: "whether this processor comes out of reset running; `false` is a                       secondary waiting for PSCI CPU_ON (default true)",
        },
    ],
    construct: |props| Ok(Box::new(Cpu::from_props(props)?)),
};

/// Add this core's class to a registry.
///
/// Registration is explicit per feature rather than link-time magic
/// (`ROADMAP.md` §4.4).
///
/// # Errors
///
/// If something already claimed the name.
pub fn register(reg: &mut Registry) -> Result<()> {
    reg.add(&CLASS)
}

/// Which interrupt input a named pin drives.
fn pin_mask(port: &str) -> Option<u64> {
    match port {
        "irq" => Some(Lines::IRQ),
        "fiq" => Some(Lines::FIQ),
        _ => None,
    }
}

impl Device for Cpu {
    fn diagnostics(&self) -> Vec<rsemu_core::Diagnostic> {
        use rsemu_core::Diagnostic;
        let session = self.session.lock();
        let (hits, misses) = session.tlb.stats();
        let fields = alloc::vec![
            Diagnostic::new("cycles", session.state.cycles),
            Diagnostic::new("cycle_debt", session.state.debt),
            Diagnostic::new("wfi", session.state.wfi),
            Diagnostic::new("tlb_hits", hits),
            Diagnostic::new("tlb_misses", misses),
        ];
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_ref() {
            let mut fields = fields;
            let stats = jit.stats();
            fields.extend([
                Diagnostic::new("jit_blocks", stats.blocks),
                Diagnostic::new("jit_compiled", stats.compiled),
                Diagnostic::new("jit_translated", stats.translated),
                Diagnostic::new("jit_retired", stats.retired),
                Diagnostic::new("jit_interpreted", stats.interpreted),
            ]);
            fields.extend([
                Diagnostic::new("jit_chained", stats.chained),
                Diagnostic::new("jit_smc", stats.smc),
                Diagnostic::new("jit_smc_interpreted", stats.smc_interpreted),
                Diagnostic::new("jit_fast_loads", stats.fast_loads),
                Diagnostic::new("jit_fast_stores", stats.fast_stores),
            ]);
            return fields;
        }
        fields
    }

    fn class(&self) -> &'static DeviceClass {
        &CLASS
    }

    /// The debug surface's route to the MMU: this is how a gdb `m` packet
    /// naming a virtual address reaches the right physical one.
    fn debug_translate(&self, va: u64) -> DebugTranslation {
        let session = self.session.lock();
        if !session.state.sys.mmu_enabled() {
            return DebugTranslation::Identity;
        }
        drop(session);
        match self.translate_debug(va) {
            Some(pa) => DebugTranslation::Mapped(pa),
            None => DebugTranslation::Unmapped,
        }
    }

    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        // Nothing outward. A core with no address space cannot fetch, but
        // realize runs *before* the machine binds one — that check belongs to
        // `Instance::bind`, which is where the space arrives.
        Ok(())
    }

    fn sink(&self, port: &str, sources: &[WireId]) -> Option<SinkPin> {
        let mut pins = self.pins.lock();
        if port == "reset" {
            let pin = Arc::new(ResetPin::new(Arc::clone(&self.lines), sources));
            pins.reset = Some(Arc::clone(&pin));
            return Some(SinkPin { sink: pin, line: 0 });
        }
        let mask = pin_mask(port)?;
        let pin = Arc::new(InterruptPin::new(Arc::clone(&self.lines), mask, sources));
        pins.interrupts.push((mask, Arc::clone(&pin)));
        Some(SinkPin {
            sink: pin,
            line: mask.trailing_zeros(),
        })
    }

    fn connect(&self, port: &str, source: WireSource) -> Result<()> {
        let mut pins = self.pins.lock();
        match port {
            // Taking a timer's output onto a wire also takes it *out* of the
            // core: the board has an interrupt controller now, and the only
            // route back in is through it.
            "cntp" => {
                pins.cntp = Some(source);
                self.lines.route_timer(Lines::TIMER_PHYS);
            }
            "cntv" => {
                pins.cntv = Some(source);
                self.lines.route_timer(Lines::TIMER_VIRT);
            }
            "poweroff" => pins.poweroff = Some(source),
            "reboot" => pins.reboot = Some(source),
            _ => {
                return Err(Error::Config {
                    at: port.to_string(),
                    message: alloc::format!(
                        "an AArch64 core drives `cntp` and `cntv` (the generic timer's two \
                         private peripheral interrupts) and `poweroff` and `reboot` (what a \
                         PSCI call asks the board for); `{port}` is none of them"
                    ),
                });
            }
        }
        Ok(())
    }

    fn announce(&self, port: &str) {
        // A freshly connected timer line has to start at the level the timer
        // is actually at, or a comparator that was already expired would never
        // be noticed.
        if matches!(port, "cntp" | "cntv") {
            let cfg = self.effective_config();
            let levels = {
                let session = self.session.lock();
                let count = match self.lines.counter_ticks() {
                    Some(ticks) => ticks,
                    None => cfg.counter_at(session.state.cycles),
                };
                session.state.sys.timer_levels(count)
            };
            self.lines.set_timer_level(levels);
            self.drive_outputs();
        }
    }

    fn is_runnable(&self) -> bool {
        true
    }

    fn exceptions(&self) -> Option<Vec<rsemu_core::trace::ExceptionCount>> {
        Some(self.lines.exception_report())
    }

    fn run(&self, budget: Budget) -> Consumed {
        Consumed::new(self.run_budget(budget.ticks))
    }

    fn attach_cursor(&self, cursor: TickCursor) {
        Cpu::attach_cursor(self, &cursor);
    }

    fn access_watch_kinds(&self) -> AccessKinds {
        ExitingCore::observable_accesses(self)
    }

    fn attach_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        ExitingCore::set_access_watch(self, watch)
    }

    fn take_access_stop(&self) -> Option<Exit> {
        self.access_stop.lock().take()
    }

    fn access_refuse_kinds(&self) -> AccessKinds {
        ExitingCore::refusable_accesses(self)
    }

    fn arm_access_pass(&self, armed: bool) -> bool {
        ExitingCore::set_access_pass(self, armed)
    }

    fn reset(&self, kind: ResetKind) {
        let cfg = self.effective_config();
        let mut session = self.session.lock();
        session.state = State::new(&cfg);
        // The instruction a pass was armed for is gone. The watch stays.
        session.set_pass(false);
        // `State::new` drops the architectural reservation; the global half
        // lives in the space and has to be dropped with it.
        if let Some(monitor) = session.monitor.as_ref() {
            monitor.clear();
        }
        session.tlb.flush();
        // Both caches, and for the same reason: a reset can be accompanied by
        // a reload of the memory a translation was lifted from, and a block
        // cache is derived state in exactly `ROADMAP.md` §4.5's sense.
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
        drop(session);
        if kind.is_power_on() {
            // A cold start has nothing driving the interrupt pins yet. A warm
            // one does, and clearing them would make the reset lie about the
            // machine.
            self.lines.set_all(0);
            // And a cold start is a machine coming up, so a secondary is off
            // again and whatever `CPU_ON` had asked for is void. A *warm*
            // reset deliberately leaves both alone: `pwr.reset` reaching a
            // running secondary should restart it, not switch it off.
            self.lines.set_power_state((self.cfg.start, false, 0, 0));
        }
    }

    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        let session = self.session.lock();
        let s = &session.state;
        for r in s.x {
            w.write_u64(r)?;
        }
        // The SIMD&FP file, low half then high, one register at a time. Two
        // words rather than a 128-bit primitive because the chunk format has
        // no wider one, and the order is fixed here so `load` reads it back
        // the same way.
        for index in 0..fp::V_COUNT as u32 {
            let value = s.v.q(index);
            w.write_u64(value as u64)?;
            w.write_u64((value >> 64) as u64)?;
        }
        w.write_u64(s.pc)?;
        w.write_u64(s.cycles)?;
        w.write_u64(s.debt)?;
        w.write_u64(s.faults)?;
        w.write_bool(s.wfi)?;
        match s.exclusive {
            None => w.write_bool(false)?,
            Some(addr) => {
                w.write_bool(true)?;
                w.write_u64(addr)?;
            }
        }
        let sys = &s.sys;
        w.write_u32(sys.nzcv.0)?;
        w.write_u64(sys.daif)?;
        w.write_u8(u8::try_from(sys.el.bits()).unwrap_or(0))?;
        w.write_bool(sys.spsel)?;
        for value in Cpu::sysreg_words(sys) {
            w.write_u64(value)?;
        }
        // The interrupt lines are architectural: a restored machine whose
        // timer was already firing must still see it.
        w.write_u64(self.lines.pending())?;
        // And so is the power state: a snapshot of a two-processor machine
        // taken before the kernel called `CPU_ON` must restore as a machine
        // with one processor running, not two.
        //
        // **Appended, and read back only if present** — see `load`.
        let (powered, pending, entry, context) = self.lines.power_state();
        w.write_bool(powered)?;
        w.write_bool(pending)?;
        w.write_u64(entry)?;
        w.write_u64(context)?;
        // The pointer-authentication keys, appended after the power state on
        // the same terms — see `load`.
        for value in sys.keys.words() {
            w.write_u64(value)?;
        }
        Ok(())
    }

    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        let cfg = self.effective_config();
        let mut s = State::new(&cfg);
        for slot in &mut s.x {
            *slot = r.read_u64()?;
        }
        for index in 0..fp::V_COUNT as u32 {
            let lo = r.read_u64()?;
            let hi = r.read_u64()?;
            s.v.set_q(index, u128::from(lo) | (u128::from(hi) << 64));
        }
        s.pc = r.read_u64()?;
        s.cycles = r.read_u64()?;
        s.debt = r.read_u64()?;
        s.faults = r.read_u64()?;
        s.wfi = r.read_bool()?;
        s.exclusive = if r.read_bool()? {
            Some(r.read_u64()?)
        } else {
            None
        };
        s.sys.nzcv = isa::Nzcv(r.read_u32()?);
        s.sys.daif = r.read_u64()?;
        let el = r.read_u8()?;
        s.sys.el = match el {
            0 => El::El0,
            1 => El::El1,
            other => {
                return Err(Error::State(alloc::format!(
                    "snapshot names exception level {other}, which this core does not have"
                )));
            }
        };
        s.sys.spsel = r.read_bool()?;
        let mut words = [0u64; Cpu::SYSREG_WORDS];
        for slot in &mut words {
            *slot = r.read_u64()?;
        }
        Cpu::restore_sysreg_words(&mut s.sys, &words);
        let pending = r.read_u64()?;
        // The power state, if this snapshot has one.
        //
        // # Why this is not a chunk-version bump
        //
        // Because the state a version-2 chunk is missing has exactly one
        // correct value, and it is the one version 2 *meant*: on a machine
        // whose cores had no roster, every processor was running and none had
        // a start pending. So the fallback is a migration rather than a
        // guess, which is the test `CLASS`'s own comment applies to the timer
        // registers and gets the opposite answer for — a version-1 chunk had
        // no comparator value that could be recovered, and restoring zero
        // would have armed an interrupt the guest never asked for.
        //
        // It also keeps `src/host/gdb/arch.rs`'s AArch64 register map where
        // it is: every offset that map reads is *before* these four fields,
        // and its `verified_version` test asserts the chunk version it was
        // checked against.
        let power = if r.remaining() >= 18 {
            let powered = r.read_bool()?;
            let start_pending = r.read_bool()?;
            let entry = r.read_u64()?;
            let context = r.read_u64()?;
            (powered, start_pending, entry, context)
        } else {
            (true, false, 0, 0)
        };
        // The pointer-authentication keys, if this snapshot has them — and for
        // the same reason as the power state, not a version bump: a snapshot
        // written before the keys existed was of a core with no keys to
        // carry, and all-zero is the reset value `State::new` already gave.
        if r.remaining() >= 8 * pac::PauthKeys::WORDS {
            let mut words = [0u64; pac::PauthKeys::WORDS];
            for slot in &mut words {
                *slot = r.read_u64()?;
            }
            s.sys.keys = pac::PauthKeys::from_words(&words);
        }
        let mut session = self.session.lock();
        session.state = s;
        // A pass is not in the chunk, and the instruction it was armed for
        // is not in the restored machine.
        session.set_pass(false);
        // `State::exclusive` is in the chunk; the slot this core holds in the
        // space's monitor is derived and is not, so it still carries whatever
        // granule this core last broadcast. Left standing, an `STXR` to the
        // *restored* address passes the global check against a stale claim
        // that a foreign store no longer breaks — the guest would be told its
        // atomic held when it did not. DDI 0487 B2.9 permits a monitor to be
        // cleared spuriously, which is what this is, once per restore.
        if let Some(monitor) = session.monitor.as_ref() {
            monitor.clear();
        }
        // The TLB is derived state and is never restored: it comes back empty,
        // which is always correct (`ROADMAP.md` §4.5).
        session.tlb.flush();
        // **And so is the block cache**, which is the harder half to remember
        // because a snapshot's own chunk says nothing about it. A restore
        // replaces the RAM a block was lifted from, so every translation in
        // the cache describes bytes that are no longer there — and nothing
        // else would notice, because `jit::dispatch`'s invalidation watches
        // *guest stores* and a restore is not one. Measured: a debugger that
        // patched one instruction into a hot loop, then round-tripped the
        // machine through `save`/`load` to publish it, still ran the stale
        // block 107 times out of 66 667 iterations. `cpu::riscv` and
        // `cpu::x86` have always flushed here; this core did not.
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
        drop(session);
        self.lines.set_all(pending);
        self.lines.set_power_state(power);
        Ok(())
    }
}

impl Cpu {
    /// How many 64-bit system-register words a snapshot carries.
    const SYSREG_WORDS: usize = 30;

    /// The system registers a snapshot carries, in a fixed order.
    ///
    /// Written out as an array rather than field by field so that
    /// [`Cpu::restore_sysreg_words`] cannot drift from it: the two are one
    /// list read in opposite directions, and a register added to one without
    /// the other is a compile error rather than a corrupted snapshot.
    ///
    /// The identification registers are absent on purpose: they are derived
    /// from the configuration, and a snapshot that carried `MIDR_EL1` could
    /// restore a core claiming to be a part it is not.
    fn sysreg_words(s: &SysRegs) -> [u64; Cpu::SYSREG_WORDS] {
        [
            s.sp_el0,
            s.sp_el1,
            s.sctlr,
            s.actlr,
            s.cpacr,
            s.ttbr0,
            s.ttbr1,
            s.tcr,
            s.mair,
            s.amair,
            s.contextidr,
            s.spsr_el1,
            s.elr_el1,
            s.esr_el1,
            s.far_el1,
            s.vbar_el1,
            s.afsr0,
            s.afsr1,
            s.tpidr_el1,
            s.tpidr_el0,
            s.tpidrro_el0,
            s.mdscr,
            s.fpcr,
            s.fpsr,
            // The generic timer. `CNTFRQ_EL0` is here rather than derived from
            // the configuration because a guest may have written it, and a
            // restore that quietly put the board's value back would undo a
            // write the guest can read.
            s.cntfrq,
            s.cntkctl,
            s.cntp_ctl,
            s.cntp_cval,
            s.cntv_ctl,
            s.cntv_cval,
        ]
    }

    /// The inverse of [`Cpu::sysreg_words`].
    fn restore_sysreg_words(s: &mut SysRegs, w: &[u64; Cpu::SYSREG_WORDS]) {
        let fields: [&mut u64; Cpu::SYSREG_WORDS] = [
            &mut s.sp_el0,
            &mut s.sp_el1,
            &mut s.sctlr,
            &mut s.actlr,
            &mut s.cpacr,
            &mut s.ttbr0,
            &mut s.ttbr1,
            &mut s.tcr,
            &mut s.mair,
            &mut s.amair,
            &mut s.contextidr,
            &mut s.spsr_el1,
            &mut s.elr_el1,
            &mut s.esr_el1,
            &mut s.far_el1,
            &mut s.vbar_el1,
            &mut s.afsr0,
            &mut s.afsr1,
            &mut s.tpidr_el1,
            &mut s.tpidr_el0,
            &mut s.tpidrro_el0,
            &mut s.mdscr,
            &mut s.fpcr,
            &mut s.fpsr,
            &mut s.cntfrq,
            &mut s.cntkctl,
            &mut s.cntp_ctl,
            &mut s.cntp_cval,
            &mut s.cntv_ctl,
            &mut s.cntv_cval,
        ];
        for (slot, value) in fields.into_iter().zip(w) {
            *slot = *value;
        }
    }
}

/// The level-3 seam (`ROADMAP.md` §2.1): a core that can stop *at* an `SVC`
/// and hand control out rather than vectoring to a guest handler.
///
/// Arming [`ExitMask::USER`] is what turns this from a machine's CPU into a
/// user-mode one. Nothing else about the core changes: the same interpreter,
/// the same address space, the same snapshot.
///
/// A mask that names [`ExitReason::FAULT`] says there is no EL1 to take an
/// exception, so with it armed **every** synchronous exception leaves the
/// core rather than vectoring: as [`ExitReason::BREAKPOINT`] for a `BRK` when
/// the mask names that too, and as a `FAULT` otherwise, with `ESR_ELx`'s
/// `EC << 26 | ISS` in [`Exit::detail`] -- a `WFI` that `SCTLR_EL1.nTWI`
/// traps is class 0x01, a `BRK` 0x3C. `SVC` alone is not a fault: it leaves
/// as a [`ExitReason::SYSCALL`] or is vectored.
impl ExitingCore for Cpu {
    fn exit_mask(&self) -> ExitMask {
        ExitMask::from_bits(self.exits.load(Ordering::Relaxed))
    }

    fn set_exit_mask(&self, mask: ExitMask) {
        self.exits.store(mask.bits(), Ordering::Relaxed);
    }

    fn run_to_exit(&self, budget: Budget) -> Run {
        self.run_to_exit_ticks(budget.ticks)
    }

    fn pc(&self) -> u64 {
        Cpu::pc(self)
    }

    fn set_pc(&self, pc: u64) {
        Cpu::set_pc(self, pc);
    }

    fn sp(&self) -> u64 {
        Cpu::sp(self)
    }

    fn set_sp(&self, sp: u64) {
        Cpu::set_sp(self, sp);
    }

    /// Loads and stores, on every part, at both exception levels and under
    /// every engine: the interpreter reports both, and a translating engine
    /// interprets for as long as a watch is attached. `docs/cpu/arm.md`
    /// ("Observing memory accesses on A64") says exactly what a record is
    /// here.
    fn observable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    /// Attach `watch`, or detach. Always in force afterwards.
    ///
    /// A translating engine's cache is thrown away either way: blocks are
    /// built without the report in them, so none runs while a watch is
    /// attached (`Cpu::unit` interprets), and none built under one answer is
    /// kept for the other.
    fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        if let Some(watch) = &watch
            && !(self.observable_accesses().contains(watch.set().kinds())
                && self
                    .refusable_accesses()
                    .contains(watch.before_set().kinds()))
        {
            return false;
        }
        let mut session = self.session.lock();
        // An armed pass is the consumer's and outlives the watch it was
        // armed under.
        let pass = session
            .observe
            .as_deref()
            .is_some_and(exec::Observing::pass);
        session.observe = exec::Observing::new(watch, pass);
        #[cfg(all(feature = "cpu-arm-a64-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
        true
    }

    fn access_watch(&self) -> Option<AccessWatch> {
        self.session
            .lock()
            .observe
            .as_deref()
            .and_then(exec::Observing::watch)
            .cloned()
    }

    /// Loads and stores, as for [`observable_accesses`](Self::observable_accesses)
    /// and for its reason: the interpreter offers every access before it
    /// makes it and can abandon the instruction, and a translating engine
    /// interprets for as long as a watch is attached. `docs/cpu/arm.md`
    /// ("Stopping before an access") has what is offered and when.
    fn refusable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    fn set_access_pass(&self, armed: bool) -> bool {
        self.session.lock().set_pass(armed);
        true
    }

    fn access_pass(&self) -> bool {
        self.session
            .lock()
            .observe
            .as_deref()
            .is_some_and(exec::Observing::pass)
    }
}

impl Initiator for Cpu {
    fn requester(&self) -> RequesterId {
        RequesterId(self.requester.load(Ordering::Relaxed))
    }
}

/// The machine layer's half: a core needs an address space, and this is where
/// the machine gives it one.
impl rsemu_core::machine::Instance for Cpu {
    fn bind(&self, ctx: &rsemu_core::machine::BindCtx<'_>) -> Result<()> {
        let space = ctx.space().ok_or_else(|| Error::Config {
            at: ctx.path().to_string(),
            message: "an AArch64 core needs an address space to fetch from (`space = mem`)"
                .to_string(),
        })?;
        self.attach_space(Arc::clone(space));
        self.set_requester(ctx.requester());
        Ok(())
    }
}

/// Bind [`CLASS`] into the machine graph.
///
/// # Errors
///
/// If the class name is already bound.
pub fn bind(bindings: &mut rsemu_core::machine::Bindings) -> Result<()> {
    bindings.bind(CLASS.name, |props| Ok(Arc::new(Cpu::from_props(props)?)))
}

/// What the validator should know about `cpu.arm.a64`.
#[must_use]
pub fn schema() -> rsemu_core::machine::validate::ClassSchema {
    use rsemu_core::machine::validate::{ClassSchema, PortDir, PropSchema};
    let names: Vec<&'static str> = Config::PARTS.iter().map(|(n, _)| *n).collect();
    ClassSchema::new(CLASS.name)
        .prop(PropSchema::new("cpu", ValueKind::Str).values(&names))
        .prop(PropSchema::new("reset", ValueKind::Uint))
        .prop(PropSchema::new("mpidr", ValueKind::Uint))
        .prop(PropSchema::new("cntfrq", ValueKind::Uint))
        .prop(PropSchema::new("cntdiv", ValueKind::Uint))
        .prop(PropSchema::new("engine", ValueKind::Str).values(ENGINES))
        .prop(PropSchema::new("psci", ValueKind::Str).values(psci::Conduit::NAMES))
        .prop(PropSchema::new("cpus", ValueKind::Uint).range(1, 256))
        .prop(PropSchema::new("cluster", ValueKind::Str))
        .prop(PropSchema::new("start", ValueKind::Bool))
        .port("irq", PortDir::In)
        .port("fiq", PortDir::In)
        .port("reset", PortDir::In)
        // The generic timer's two private peripheral interrupts, for a board
        // with something to route them to, and what a PSCI call asks the board
        // for. See `Pins`.
        .port("cntp", PortDir::Out)
        .port("cntv", PortDir::Out)
        .port("poweroff", PortDir::Out)
        .port("reboot", PortDir::Out)
}

/// One of the core's interrupt inputs, as something a wire can drive.
///
/// A wire hands each sink the level of the *driver that changed*, not the
/// resolved level of the net, so this keeps a [`FanIn`] and wire-ORs the
/// sources — which is what a shared interrupt line does in hardware.
#[derive(Debug)]
pub struct InterruptPin {
    lines: Arc<Lines>,
    mask: u64,
    inputs: FanIn,
    resolve: Resolve,
}

impl InterruptPin {
    /// Connect the pin selected by `mask` to a net driven by `sources`.
    #[must_use]
    pub fn new(lines: Arc<Lines>, mask: u64, sources: &[WireId]) -> InterruptPin {
        InterruptPin {
            lines,
            mask,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The same pin with an explicit resolution rule.
    #[must_use]
    pub fn with_resolve(mut self, resolve: Resolve) -> Self {
        self.resolve = resolve;
        self
    }

    /// Which input this pin drives.
    #[must_use]
    pub fn mask(&self) -> u64 {
        self.mask
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for InterruptPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        let asserted = self.inputs.resolve(self.resolve).is_high();
        self.lines.set(self.mask, asserted);
    }
}

/// The core's reset input, as something a wire can drive.
///
/// Separate from [`InterruptPin`] because a reset is not an interrupt: it has
/// no mask and no handler. Asserting the line latches a request; the reset
/// itself happens on the next [`Cpu::step`].
#[derive(Debug)]
pub struct ResetPin {
    lines: Arc<Lines>,
    inputs: FanIn,
    resolve: Resolve,
}

impl ResetPin {
    /// Connect the reset pin to a net driven by `sources`.
    #[must_use]
    pub fn new(lines: Arc<Lines>, sources: &[WireId]) -> ResetPin {
        ResetPin {
            lines,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for ResetPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        // Latch on assertion rather than on release: a machine whose reset
        // button is still held should still come up.
        if self.inputs.resolve(self.resolve).is_high() {
            self.lines.request_reset();
        }
    }
}

/// A description of this core for `rsemu describe cpu.arm.a64`.
///
/// Built from [`isa::TABLE`] and [`sysreg::SYSREGS`], so it cannot drift from
/// what the interpreter implements.
#[must_use]
pub fn describe_isa() -> String {
    use ::core::fmt::Write as _;
    let mut out = String::new();
    for insn in isa::TABLE {
        let _ = writeln!(
            out,
            "{:08x}/{:08x} {:<9} {:<6} {}",
            insn.bits,
            insn.mask,
            insn.op.mnemonic(),
            insn.feat.name(),
            insn.op.summary()
        );
    }
    for spec in sysreg::SYSREGS {
        let _ = writeln!(
            out,
            "    sysreg {:04x} {:<18} {}",
            spec.enc,
            spec.reg.name(),
            spec.reg.summary()
        );
    }
    out
}
