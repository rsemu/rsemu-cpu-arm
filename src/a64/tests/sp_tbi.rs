//! Stack-pointer alignment checking (`SCTLR_EL1.SA`/`SA0`) and top-byte
//! ignore in translation (`TCR_EL1.TBI0`/`TBI1`, `TBID0`/`TBID1`).
//!
//! Sources: DDI 0487's `CheckSPAlignment()`, `AArch64.SPAlignmentFault()`,
//! `AddrTop()`, `EffectiveTBI()` and `AArch64.VAIsOutOfRange()`. Every word
//! is `llvm-mc -triple=aarch64`'s encoding of the assembly beside it.

use super::*;
use crate::core::exec::{ExitMask, ExitReason, ExitingCore};
use alloc::format;

/// `ldr x0, [sp]`.
const LDR_X0_SP: u32 = 0xf940_03e0;
/// `ldr x0, [sp, #8]`.
const LDR_X0_SP_8: u32 = 0xf940_07e0;
/// `str x0, [sp, #-16]!`.
const STR_X0_SP_PRE: u32 = 0xf81f_0fe0;
/// `prfm pldl1keep, [sp]`.
const PRFM_SP: u32 = 0xf980_03e0;
/// `ldr q0, [sp]`.
const LDR_Q0_SP: u32 = 0x3dc0_03e0;
/// `ldr x0, [x1]`.
const LDR_X0_X1: u32 = 0xf940_0020;
/// `ldtr x0, [sp]`.
const LDTR_X0_SP: u32 = 0xf840_0be0;
/// `ldxr x0, [sp]`.
const LDXR_X0_SP: u32 = 0xc85f_7fe0;

/// `ESR_EL1.EC` of an SP alignment fault.
const SP_ALIGN: u64 = 0x26;

/// A core at `el` with `sctlr` bits set, `SP` (of that level) at `sp`, and a
/// vector table at 0x4000, about to run `program` from zero.
fn at(el: El, sctlr_bits: u64, sp: u64, program: &[u32]) -> Harness {
    let h = Harness::new(Config::max(), program);
    let mut regs = h.cpu.sysregs();
    regs.el = el;
    regs.spsel = el == El::El1;
    regs.sctlr |= sctlr_bits;
    regs.vbar_el1 = 0x4000;
    regs.far_el1 = 0xfa4;
    regs.cpacr = 3 << 20;
    h.cpu.set_sysregs(regs);
    h.cpu.set_sp(sp);
    h
}

fn ec_of(h: &Harness) -> u64 {
    h.cpu.sysregs().esr_el1 >> 26
}

#[test]
fn a_misaligned_sp_base_faults_when_sa_is_set() {
    let h = at(El::El1, sctlr::SA, 0x8008, &[LDR_X0_SP]);
    h.cpu.set_x(0, 0x1234);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(h.cpu.pc(), 0x4200, "current EL with SP_ELx");
    assert_eq!(
        regs.esr_el1,
        (SP_ALIGN << 26) | (1 << 25),
        "EC 0x26, IL, ISS 0"
    );
    assert_eq!(regs.elr_el1, 0, "returns to the instruction");
    assert_eq!(regs.far_el1, 0xfa4, "an SP alignment fault sets no FAR");
    assert_eq!(h.cpu.x(0), 0x1234, "nothing was loaded");
}

#[test]
fn the_base_is_checked_and_not_the_address() {
    // An aligned SP with an offset that is not: no fault.
    let h = at(El::El1, sctlr::SA, 0x8000, &[LDR_X0_SP_8, STR_X0_SP_PRE]);
    h.write64(0x8008, 77);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 8, "no exception");
    assert_eq!(h.cpu.x(0), 77);
    assert_eq!(h.cpu.sp(), 0x7ff0);
    assert_eq!(h.read64(0x7ff0), 77);

    // A misaligned SP whose pre-indexed address would be aligned: a fault,
    // and no write-back.
    let h = at(El::El1, sctlr::SA, 0x8008, &[STR_X0_SP_PRE]);
    h.steps(1);
    assert_eq!(ec_of(&h), SP_ALIGN);
    assert_eq!(h.cpu.sp(), 0x8008, "SP is untouched");
}

#[test]
fn checking_is_off_without_the_bit_and_for_other_base_registers() {
    let h = at(El::El1, 0, 0x8008, &[LDR_X0_SP]);
    h.write64(0x8008, 5);
    h.steps(1);
    assert_eq!((h.cpu.pc(), h.cpu.x(0)), (4, 5));

    let h = at(El::El1, sctlr::SA | sctlr::SA0, 0x8008, &[LDR_X0_X1]);
    h.cpu.set_x(1, 0x8008);
    h.steps(1);
    assert_eq!((h.cpu.pc(), h.cpu.x(0)), (4, 0), "only SP is checked");
}

#[test]
fn el0_is_checked_against_sa0_and_el1_against_sa() {
    // SA0 alone: EL0 faults, to the lower-EL vector.
    let h = at(El::El0, sctlr::SA0, 0x8008, &[LDR_X0_SP]);
    h.steps(1);
    assert_eq!(ec_of(&h), SP_ALIGN);
    assert_eq!(h.cpu.pc(), 0x4400);

    // SA alone does not reach EL0.
    let h = at(El::El0, sctlr::SA, 0x8008, &[LDR_X0_SP]);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4);

    // And SA0 alone does not reach EL1 — not even for an unprivileged load,
    // which `CheckSPAlignment()` judges by `PSTATE.EL`.
    let h = at(El::El1, sctlr::SA0, 0x8008, &[LDR_X0_SP, LDTR_X0_SP]);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 8);
    let h = at(El::El1, sctlr::SA, 0x8008, &[LDTR_X0_SP]);
    h.steps(1);
    assert_eq!(ec_of(&h), SP_ALIGN);
}

#[test]
fn a_prefetch_is_exempt_and_an_exclusive_is_not() {
    let h = at(El::El1, sctlr::SA, 0x8008, &[PRFM_SP]);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 4, "MemOp_PREFETCH skips the check");

    // The exclusive's own alignment rule would raise a data abort for an
    // unaligned *address*; this SP is doubleword aligned, so only the SP
    // check can fault it.
    let h = at(El::El1, sctlr::SA, 0x8008, &[LDXR_X0_SP]);
    h.steps(1);
    assert_eq!(ec_of(&h), SP_ALIGN);
}

#[test]
fn the_fp_access_trap_comes_before_the_sp_check() {
    let h = at(El::El1, sctlr::SA, 0x8008, &[LDR_Q0_SP]);
    let mut regs = h.cpu.sysregs();
    regs.cpacr = 0;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(ec_of(&h), ec::FP_ACCESS);

    let h = at(El::El1, sctlr::SA, 0x8008, &[LDR_Q0_SP]);
    h.steps(1);
    assert_eq!(ec_of(&h), SP_ALIGN);
}

#[test]
fn under_the_user_exit_mask_it_leaves_as_a_fault() {
    let h = at(El::El0, sctlr::SA0, 0x8008, &[NOP, LDR_X0_SP]);
    h.cpu.set_exit_mask(ExitMask::USER);
    let exit = loop {
        if let (_, Some(exit)) = h.cpu.step_to_exit() {
            break exit;
        }
    };
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.pc, 4);
    assert_eq!(exit.detail, SP_ALIGN << 26, "the syndrome, ISS zero");
    assert_eq!(h.cpu.el(), El::El0, "nothing was vectored");
}

/// The lifter tests `SP[3:0]` in front of every SP-based access when the
/// check is on, and leaves through a side exit to the instruction itself so
/// the interpreter raises the fault. This runs a loop through that path —
/// a fault in the middle of a block, one at a block's first instruction,
/// and aligned pushes and pops that stay compiled — on every engine, with
/// a handler that counts the faults and steps past them.
#[test]
fn every_engine_agrees_with_the_interpreter_on_sp_alignment_faults() {
    let program: &[u32] = &[
        0x9100_04a5, // 00: add x5, x5, #1
        0xd100_23ff, // 04: sub sp, sp, #8
        0xf940_03e6, // 08: ldr x6, [sp]         faults mid-block
        0x9100_23ff, // 0c: add sp, sp, #8
        0xd100_23ff, // 10: sub sp, sp, #8
        0x1400_0001, // 14: b 0x18
        0xf900_03e5, // 18: str x5, [sp]         faults first in its block
        0x9100_23ff, // 1c: add sp, sp, #8
        0xa9bf_1be5, // 20: stp x5, x6, [sp, #-16]!
        0xa8c1_23e7, // 24: ldp x7, x8, [sp], #16
        0x17ff_fff6, // 28: b 0x00
    ];
    let handler: &[u32] = &[
        0xd538_5209, // mrs x9, esr_el1
        0xd538_402a, // mrs x10, elr_el1
        0x9100_114a, // add x10, x10, #4
        0xd518_402a, // msr elr_el1, x10
        0x9100_056b, // add x11, x11, #1
        0xd69f_03e0, // eret
    ];
    const TICKS: u64 = 4000;
    let build = |engine: &str| {
        let props = Props::new().with("cpu", "max").with("engine", engine);
        let cpu = Cpu::from_props(&props).expect("a part");
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        cpu.attach_space(Arc::new(space));
        let put = |at: u64, words: &[u32]| {
            for (i, word) in words.iter().enumerate() {
                for (b, byte) in word.to_le_bytes().iter().enumerate() {
                    ram.write_u8(at + 4 * i as u64 + b as u64, *byte)
                        .expect("in range");
                }
            }
        };
        put(0, program);
        put(0x4200, handler);
        let mut regs = cpu.sysregs();
        regs.sctlr |= sctlr::SA;
        regs.vbar_el1 = 0x4000;
        cpu.set_sysregs(regs);
        cpu.set_sp(0x8000);
        cpu
    };
    let stepped = build("interp");
    drive_by_step(&stepped, TICKS);
    assert!(stepped.x(11) > 10, "faults were taken: {}", stepped.x(11));
    assert_eq!(stepped.x(9) >> 26, SP_ALIGN);
    let want = (observed(&stepped), stepped.sp());
    for engine in engines() {
        for chunk in [TICKS, 97, 5] {
            let run = build(engine);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(
                (observed(&run), run.sp()),
                want,
                "{engine}, {chunk} ticks at a time"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Top-byte ignore
// ---------------------------------------------------------------------------

/// `TCR_EL1.TBI0`, bit 37.
const TBI0: u64 = 1 << 37;
/// `TCR_EL1.TBI1`, bit 38.
const TBI1: u64 = 1 << 38;
/// `TCR_EL1.TBID0`, bit 51.
const TBID0: u64 = 1 << 51;

/// A tag in the top byte, with bit 55 clear.
const TAG: u64 = 0x5a00_0000_0000_0000;

/// `map_tables`' layout — VA 0x20_0000 to PA 0x8000 — on a part of `cfg`,
/// with `tcr_bits` added to its `TCR_EL1`.
fn mapped(cfg: Config, program: &[u32], tcr_bits: u64) -> Harness {
    let h = Harness::new(cfg, program);
    map_tables(&h, 0x8000, desc::AF);
    let mut regs = h.cpu.sysregs();
    regs.tcr |= tcr_bits;
    h.cpu.set_sysregs(regs);
    h.write64(0x8000, 0x0bad_c0de);
    h
}

#[test]
fn a_tagged_pointer_faults_without_tbi0_and_translates_with_it() {
    let h = mapped(Config::cortex_a53(), &[LDR_X0_X1], 0);
    h.cpu.set_x(1, TAG | 0x20_0000);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(regs.esr_el1 & 0x3f, 0b000100, "translation fault, level 0");
    assert_eq!(regs.far_el1, TAG | 0x20_0000);

    let h = mapped(Config::cortex_a53(), &[LDR_X0_X1], TBI0);
    h.cpu.set_x(1, TAG | 0x20_0000);
    h.steps(1);
    assert_eq!(h.cpu.x(0), 0x0bad_c0de, "the top byte was ignored");
    // A store through another tag reaches the same page, through the same
    // TLB entry.
    let (_, misses) = h.cpu.tlb_stats();
    h.cpu.set_x(1, 0x7700_0000_0000_0000 | 0x20_0000);
    h.write_program(4, &[0xf900_0020]); // str x0, [x1]
    h.cpu.set_x(0, 0xfeed);
    h.steps(1);
    assert_eq!(h.read64(0x8000), 0xfeed);
    assert_eq!(h.cpu.tlb_stats().1, misses + 1, "only the store set missed");
}

#[test]
fn a_tag_still_faults_where_it_reaches_below_bit_56() {
    // TBI ignores bits 63:56 only: bit 50 set is outside a 39-bit half.
    let h = mapped(Config::cortex_a53(), &[LDR_X0_X1], TBI0);
    h.cpu.set_x(1, TAG | (1 << 50) | 0x20_0000);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 & 0x3f, 0b000100);
}

#[test]
fn tbi1_governs_the_high_half_and_tbi0_does_not() {
    // Bit 55 set, bits 54:39 ones as a 39-bit high half needs, tag 0x5a.
    let tagged = 0x5aff_ff80_0020_0000_u64;
    for (bits, works) in [(TBI0, false), (TBI1, true)] {
        let h = mapped(Config::cortex_a53(), &[LDR_X0_X1], bits);
        let mut regs = h.cpu.sysregs();
        regs.ttbr1 = regs.ttbr0;
        h.cpu.set_sysregs(regs);
        h.cpu.set_x(1, tagged);
        h.steps(1);
        if works {
            assert_eq!(h.cpu.x(0), 0x0bad_c0de, "{tagged:#x}");
        } else {
            assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::DABT_SAME);
        }
    }
}

#[test]
fn an_instruction_fetch_ignores_the_tag_unless_tbid0_says_otherwise() {
    // With FEAT_PAuth, TBID0 takes fetches out of TBI0's reach.
    for (cfg, bits, runs) in [
        (Config::max(), TBI0, true),
        (Config::max(), TBI0 | TBID0, false),
        // Without FEAT_PAuth the bit is RES0 and changes nothing.
        (Config::cortex_a53(), TBI0 | TBID0, true),
        (Config::max(), 0, false),
    ] {
        let h = mapped(cfg, &[NOP], bits);
        h.cpu.set_pc(TAG);
        h.steps(1);
        if runs {
            assert_eq!(h.cpu.pc(), TAG + 4, "{bits:#x}");
        } else {
            assert_eq!(h.cpu.pc(), 0x4200, "{bits:#x}");
            assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::IABT_SAME);
        }
    }
}

#[test]
fn with_the_mmu_off_the_tag_is_cleared() {
    let h = Harness::a53(&[LDR_X0_X1]);
    let mut regs = h.cpu.sysregs();
    regs.tcr = TBI0;
    h.cpu.set_sysregs(regs);
    h.write64(0x8000, 99);
    h.cpu.set_x(1, TAG | 0x8000);
    h.steps(1);
    assert_eq!(h.cpu.x(0), 99);
}

#[test]
fn a_debugger_translates_a_tagged_data_address() {
    let h = mapped(Config::cortex_a53(), &[NOP], TBI0);
    assert_eq!(h.cpu.translate_debug(TAG | 0x20_0008), Some(0x8008));
    let h = mapped(Config::cortex_a53(), &[NOP], 0);
    assert_eq!(h.cpu.translate_debug(TAG | 0x20_0008), None);
}

/// Compiled code looks its shadow TLB up by the address the guest names,
/// tag and all, and `Exec::translate` fills it under that address while
/// keying its own TLB on the untagged one. This alternates two tags on one
/// page under paging, through every engine and every chunk size.
#[test]
fn every_engine_agrees_with_the_interpreter_on_tagged_pointers() {
    let program: &[u32] = &[
        0xf940_0001, // 00: ldr x1, [x0]
        0x9100_0421, // 04: add x1, x1, #1
        0xf900_0001, // 08: str x1, [x0]
        0xca03_0000, // 0c: eor x0, x0, x3
        0x9100_04a5, // 10: add x5, x5, #1
        0x17ff_fffb, // 14: b 0x00
    ];
    const TICKS: u64 = 3000;
    let build = |engine: &str| {
        let props = Props::new()
            .with("cpu", "cortex-a53")
            .with("engine", engine);
        let cpu = Cpu::from_props(&props).expect("a part");
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        cpu.attach_space(Arc::new(space));
        let put = |at: u64, value: u64, bytes: usize| {
            for (b, byte) in value.to_le_bytes().iter().take(bytes).enumerate() {
                ram.write_u8(at + b as u64, *byte).expect("in range");
            }
        };
        for (i, word) in program.iter().enumerate() {
            put(4 * i as u64, u64::from(*word), 4);
        }
        // `map_tables`' layout, written through the RAM directly.
        put(0x1_0000, 0x1_1000 | desc::VALID | desc::TABLE, 8);
        put(0x1_1000, desc::VALID | desc::AF, 8);
        put(0x1_1008, 0x1_2000 | desc::VALID | desc::TABLE, 8);
        put(0x1_2000, 0x8000 | desc::VALID | desc::TABLE | desc::AF, 8);
        let mut regs = cpu.sysregs();
        regs.ttbr0 = 0x1_0000;
        regs.tcr = 25 | (25 << 16) | (0b10 << 30) | TBI0;
        regs.vbar_el1 = 0x4000;
        regs.sctlr |= sctlr::M;
        cpu.set_sysregs(regs);
        cpu.set_x(0, TAG | 0x20_0000);
        cpu.set_x(3, 0x0300_0000_0000_0000);
        cpu
    };
    let stepped = build("interp");
    drive_by_step(&stepped, TICKS);
    assert!(stepped.x(5) > 20, "the loop went round: {}", stepped.x(5));
    assert_eq!(stepped.pc() & !0x1f, 0, "and never faulted");
    let want = observed(&stepped);
    for engine in engines() {
        for chunk in [TICKS, 97, 5] {
            let run = build(engine);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(observed(&run), want, "{engine}, {chunk} ticks at a time");
        }
    }
}

// ---------------------------------------------------------------------------
// A branch strips the tag: `AArch64.BranchAddr()`
// ---------------------------------------------------------------------------

/// A loop that branches through a tagged register and then reads its own PC
/// three ways: `BL`'s link, `ADR`, and `RET` back through that link.
const TAGGED_BRANCH: &[u32] = &[
    0xd61f_0000, // 00: br x0            (x0 = tag | 0x10)
    0xd420_0000, // 04: brk #0           (never reached)
    0xd420_0000, // 08: brk #0
    0xd420_0000, // 0c: brk #0
    0x9400_0002, // 10: bl 0x18
    0x17ff_fffb, // 14: b 0x00
    0x1000_0001, // 18: adr x1, .
    0x9100_04a5, // 1c: add x5, x5, #1
    0xd65f_03c0, // 20: ret
];

/// A core running [`TAGGED_BRANCH`] under `engine`, on part `cpu`, with
/// `tcr_bits` in `TCR_EL1` and the MMU on or off. Under the MMU the program
/// is identity-mapped by `map_tables`' 2 MiB block, and the vector table at
/// 0x4000 parks a fault at its current-EL synchronous entry.
fn tagged_branch_core(engine: &str, cpu: &str, tcr_bits: u64, mmu: bool) -> Cpu {
    let props = Props::new().with("cpu", cpu).with("engine", engine);
    let core = Cpu::from_props(&props).expect("a part");
    let ram = Arc::new(RamStore::new(RAM));
    let space = AddressSpace::new("mem", 64);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .expect("the map fits");
    core.attach_space(Arc::new(space));
    let put = |at: u64, value: u64, bytes: usize| {
        for (b, byte) in value.to_le_bytes().iter().take(bytes).enumerate() {
            ram.write_u8(at + b as u64, *byte).expect("in range");
        }
    };
    for (i, word) in TAGGED_BRANCH.iter().enumerate() {
        put(4 * i as u64, u64::from(*word), 4);
    }
    put(0x4200, 0x1400_0000, 4); // b .
    put(0x1_0000, 0x1_1000 | desc::VALID | desc::TABLE, 8);
    put(0x1_1000, desc::VALID | desc::AF, 8);
    let mut regs = core.sysregs();
    regs.ttbr0 = 0x1_0000;
    regs.tcr = 25 | (25 << 16) | (0b10 << 30) | tcr_bits;
    regs.vbar_el1 = 0x4000;
    if mmu {
        regs.sctlr |= sctlr::M;
    }
    core.set_sysregs(regs);
    core.set_x(0, TAG | 0x10);
    core
}

#[test]
fn a_branch_to_a_tagged_target_leaves_no_tag_in_the_pc() {
    const TICKS: u64 = 2000;
    for (cpu, tcr_bits, mmu) in [
        ("cortex-a53", TBI0, true),
        ("max", TBI0, true),
        // `AArch64.BranchAddr()` reads `TCR_EL1`, not `SCTLR_EL1.M`.
        ("cortex-a53", TBI0, false),
        // Without FEAT_PAuth, `TBID0` is RES0 and the tag still goes.
        ("cortex-a53", TBI0 | TBID0, true),
    ] {
        let stepped = tagged_branch_core("interp", cpu, tcr_bits, mmu);
        drive_by_step(&stepped, TICKS);
        let at = format!("{cpu}, {tcr_bits:#x}, mmu {mmu}");
        assert!(stepped.x(5) > 20, "the loop went round: {at}");
        assert_eq!(stepped.x(30), 0x14, "BL linked an untagged PC: {at}");
        assert_eq!(stepped.x(1), 0x18, "ADR read an untagged PC: {at}");
        assert_eq!(stepped.pc() >> 56, 0, "{at}");
        let want = observed(&stepped);
        for engine in engines() {
            for chunk in [TICKS, 97, 5] {
                let run = tagged_branch_core(engine, cpu, tcr_bits, mmu);
                drive_by_run(&run, TICKS, chunk);
                assert_eq!(observed(&run), want, "{engine}, {chunk} at a time: {at}");
            }
        }
    }
}

#[test]
fn a_branch_keeps_the_tag_where_the_fetch_would_not_ignore_it() {
    // `AddrTop()` is 63 for an instruction address without `TBI0`, and with
    // `TBID0` on a FEAT_PAuth part: the PC keeps the tag, and the fetch
    // through it faults with the tagged address in `ELR_EL1` and `FAR_EL1`.
    const TICKS: u64 = 400;
    for (cpu, tcr_bits) in [("max", TBI0 | TBID0), ("cortex-a53", 0)] {
        let stepped = tagged_branch_core("interp", cpu, tcr_bits, true);
        drive_by_step(&stepped, TICKS);
        let regs = stepped.sysregs();
        assert_eq!(stepped.pc(), 0x4200, "{cpu}");
        assert_eq!(regs.esr_el1 >> 26, ec::IABT_SAME, "{cpu}");
        assert_eq!(regs.elr_el1, TAG | 0x10, "{cpu}");
        assert_eq!(regs.far_el1, TAG | 0x10, "{cpu}");
        let want = (observed(&stepped), stepped.sysregs().elr_el1);
        for engine in engines() {
            for chunk in [TICKS, 7] {
                let run = tagged_branch_core(engine, cpu, tcr_bits, true);
                drive_by_run(&run, TICKS, chunk);
                assert_eq!(
                    (observed(&run), run.sysregs().elr_el1),
                    want,
                    "{engine}, {chunk} at a time: {cpu}"
                );
            }
        }
    }
}

#[test]
fn eret_and_the_exception_vector_strip_the_tag_too() {
    // `ERET` writes the PC through `BranchTo()`, and so does taking an
    // exception to a tagged `VBAR_EL1`.
    let h = mapped(Config::cortex_a53(), &[0xd69f_03e0], TBI0); // eret
    let mut regs = h.cpu.sysregs();
    regs.elr_el1 = TAG | 0x40;
    regs.spsr_el1 = 0b0101; // EL1h
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x40);

    let h = mapped(Config::cortex_a53(), &[0xd420_0000], TBI0); // brk #0
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = TAG | 0x4000;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.pc(), 0x4200);
}

// ---------------------------------------------------------------------------
// Decode-time UNDEFINED comes before CheckSPAlignment()
// ---------------------------------------------------------------------------

/// What one instruction at zero raised, as `ESR_EL1.EC`, with `SP` at `sp`
/// and `SCTLR_EL1.SA` set; `None` if it took no exception.
fn ec_raised(h: &Harness, word: u32, sp: u64) -> Option<u64> {
    h.write_program(0, &[word]);
    let mut regs = h.cpu.sysregs();
    regs.el = El::El1;
    regs.spsel = true;
    regs.sctlr |= sctlr::SA;
    regs.vbar_el1 = 0x4000;
    regs.cpacr = 3 << 20;
    regs.esr_el1 = 0;
    h.cpu.set_sysregs(regs);
    h.cpu.set_pc(0);
    h.cpu.set_sp(sp);
    h.steps(1);
    (h.cpu.pc() == 0x4200).then(|| ec_of(h))
}

#[test]
fn every_unallocated_load_store_is_undefined_before_its_sp_check() {
    // DDI 0487: each load/store's decode pseudocode runs before its
    // operation, and `CheckSPAlignment()` is operation. So an encoding
    // the decode rejects is `UNDEFINED` whatever `SP` holds.
    //
    // Every row whose format owes the check, with its free bits filled at
    // random and `Rn` forced to `SP`: misaligned, the reserved ones raise
    // `UNDEFINED` and the rest the SP alignment fault (or nothing, for a
    // prefetch); aligned, `UNDEFINED` comes out exactly where
    // `isa::ldst_unallocated` says — so the handlers' own checks and the
    // early one cannot drift apart.
    use crate::cpu::arm::a64::isa::{Op, TABLE, decode, ldst_unallocated};
    let h = Harness::new(Config::max(), &[NOP]);
    h.write32(0x4200, 0x1400_0000); // b .
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let (mut reserved_seen, mut checked) = (0, 0);
    for row in TABLE {
        if !row.fmt.checks_sp_alignment() {
            continue;
        }
        for _ in 0..48 {
            // xorshift64: deterministic, and enough to reach every free field.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let word = (row.bits | (seed as u32 & !row.mask)) | (31 << 5);
            let Some(insn) = decode(word, Config::max().features) else {
                continue;
            };
            if !insn.fmt.checks_sp_alignment() {
                continue;
            }
            let reserved = ldst_unallocated(word, insn.fmt);
            let prefetch = matches!(insn.op, Op::PrfmImm | Op::Prfum | Op::PrfmReg);
            let misaligned = ec_raised(&h, word, 0x8008);
            let want = if reserved {
                Some(ec::UNKNOWN)
            } else if prefetch {
                None
            } else {
                Some(SP_ALIGN)
            };
            assert_eq!(misaligned, want, "{word:#010x} ({:?})", insn.op);
            let aligned = ec_raised(&h, word, 0x8000);
            assert_eq!(
                aligned == Some(ec::UNKNOWN),
                reserved,
                "{word:#010x} ({:?}) raised {aligned:?} with SP aligned",
                insn.op
            );
            reserved_seen += usize::from(reserved);
            checked += 1;
        }
    }
    assert!(checked > 2000, "only {checked} encodings were tried");
    assert!(
        reserved_seen > 50,
        "only {reserved_seen} reserved encodings"
    );
}

#[test]
fn the_named_reserved_encodings_are_undefined_with_a_misaligned_sp() {
    // One of each kind, spelled out, so a failure names the case.
    let h = Harness::new(Config::max(), &[NOP]);
    h.write32(0x4200, 0x1400_0000); // b .
    for (word, what) in [
        // `ldr x0, [sp, x1, lsl #3]` with `option` 0b011 changed to 0b001.
        (
            0xf861_7be0_u32 & !(1 << 14),
            "LDR (register), option<1> clear",
        ),
        // `ldr q0, [sp]`'s `size` set: `size:opc == 0b0111`, reserved.
        (0x7dc0_03e0, "LDR (immediate, SIMD&FP), size 01 with opc<1>"),
        // `ldp q0, q1, [sp]` with `opc == 0b11`.
        (0xed40_07e0, "LDP (SIMD&FP), opc 11"),
        // `ld2 {v0.1d, v1.1d}, [sp]`: `size:Q == 0b110` with two elements.
        (0x0c40_8fe0, "LD2 (multiple structures), 1D"),
        // `ld3 {v0.s, ..}[0], [sp]` with `size == 0b10`: reserved.
        (0x0d40_abe0, "LD3 (single structure), size 10"),
    ] {
        assert_eq!(ec_raised(&h, word, 0x8008), Some(ec::UNKNOWN), "{what}");
    }
}

#[test]
fn an_rcpc_access_based_on_a_misaligned_sp_faults() {
    let h = Harness::new(Config::max(), &[NOP]);
    h.write32(0x4200, 0x1400_0000); // b .
    // `ldapr x0, [sp]` and `ldapur x0, [sp]`: FEAT_LRCPC and FEAT_LRCPC2 go
    // through the extension dispatch, which skipped the check.
    for word in [0xf8bf_c3e0_u32, 0xd940_03e0] {
        assert_eq!(ec_raised(&h, word, 0x8008), Some(SP_ALIGN), "{word:#x}");
        assert_eq!(ec_raised(&h, word, 0x8000), None, "{word:#x}");
    }
}
