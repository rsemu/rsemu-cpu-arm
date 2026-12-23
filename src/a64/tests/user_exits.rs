//! What leaves the core when a consumer with no guest kernel drives it:
//! [`ExitMask::USER`] at EL0, as `rsemu-usermode` does.
//!
//! The rule (`Exec::exit_for`): a mask naming `FAULT` says nothing is at EL1,
//! so every synchronous exception is an exit, never a vector. Each class
//! this core raises is taken here from EL0 and held to that.

use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};

use super::*;

const WFI: u32 = 0xd503_207f;
const WFE: u32 = 0xd503_205f;
/// Where an exception from EL0 would vector: nothing is ever fetched there.
const VBAR: u64 = 0x4000;

/// A Cortex-A53 at EL0 running `program`, with `mask` armed.
fn el0(program: &[u32], mask: ExitMask, sctlr_value: u64) -> Harness {
    let h = Harness::a53(program);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = VBAR;
    regs.el = El::El0;
    regs.spsel = false;
    regs.sctlr = sctlr_value;
    regs.esr_el1 = 0x1234;
    h.cpu.set_sysregs(regs);
    h.cpu.set_sp(0x8000);
    h.cpu.set_exit_mask(mask);
    h
}

/// The exit the first instruction leaves with, having checked that nothing
/// was vectored: still EL0, `ESR_EL1` and `ELR_EL1` untouched.
fn exit_of(h: &Harness) -> Option<rsemu_core::exec::Exit> {
    let (_, exit) = h.cpu.step_to_exit();
    if exit.is_some() {
        let regs = h.cpu.sysregs();
        assert_eq!(regs.el, El::El0, "an exit takes no exception");
        assert_eq!(regs.esr_el1, 0x1234);
        assert_eq!(regs.elr_el1, 0);
    }
    exit
}

/// A trapped `WFI` is the consumer's to decide, as the `SYS` traps are: a
/// `FAULT` at the instruction, with EC 0x01 and the WFx syndrome.
#[test]
fn a_trapped_wfi_leaves_the_core() {
    let h = el0(&[WFI, NOP], ExitMask::USER, 0);
    let exit = exit_of(&h).expect("the trap left the core");
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!((exit.pc, exit.len), (0, 4));
    assert_eq!(exit.detail >> 26, ec::WF);
    assert_eq!(exit.detail & 0x01ff_ffff, (1 << 24) | (0b1110 << 20));
    assert_eq!(h.cpu.pc(), 0, "at the WFI, for a consumer to step past");
    assert!(!h.cpu.is_waiting());

    // With `nTWI` set the instruction is EL0's to execute, and it waits.
    let h = el0(&[WFI, NOP], ExitMask::USER, sctlr::NTWI);
    assert!(exit_of(&h).is_none());
    assert_eq!(h.cpu.pc(), 4);
    assert!(h.cpu.is_waiting());

    // With nothing armed it vectors, as on a machine.
    let h = el0(&[WFI, NOP], ExitMask::NONE, 0);
    assert!(exit_of(&h).is_none());
    assert_eq!(h.cpu.pc(), VBAR + 0x400);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::WF);
}

/// `WFE` never waits on this core, so `nTWE` has nothing to trap: it
/// retires at EL0 whatever the bit says, which the architecture allows.
#[test]
fn wfe_retires_at_el0_whatever_ntwe_says() {
    for sctlr_value in [0, 1 << 18] {
        let h = el0(&[WFE, NOP], ExitMask::USER, sctlr_value);
        assert!(exit_of(&h).is_none());
        assert_eq!(h.cpu.pc(), 4);
        assert!(!h.cpu.is_waiting());
    }
}

/// `BRK` is a debugger's `BREAKPOINT` when the mask names one, and a
/// process's fault when it does not -- never a vector into a kernel that is
/// not there.
#[test]
fn brk_leaves_as_a_breakpoint_or_as_a_fault() {
    let h = el0(&[brk(0x3e8), NOP], ExitMask::USER, 0);
    let exit = exit_of(&h).expect("BRK left the core");
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.detail, (ec::BRK64 << 26) | 0x3e8);
    assert_eq!((exit.pc, h.cpu.pc()), (0, 0), "at the instruction");

    let mask = ExitMask::USER.with(ExitReason::BREAKPOINT);
    let h = el0(&[brk(0x3e8), NOP], mask, 0);
    let exit = exit_of(&h).expect("BRK left the core");
    assert_eq!(exit.reason, ExitReason::BREAKPOINT);
    assert_eq!(exit.detail, (ec::BRK64 << 26) | 0x3e8);
    assert_eq!(h.cpu.pc(), 0);

    // A debugger alone, on a machine with a kernel: the breakpoint.
    let h = el0(
        &[brk(1), NOP],
        ExitMask::NONE.with(ExitReason::BREAKPOINT),
        0,
    );
    assert_eq!(exit_of(&h).map(|e| e.reason), Some(ExitReason::BREAKPOINT));

    let h = el0(&[brk(1), NOP], ExitMask::NONE, 0);
    assert!(exit_of(&h).is_none());
    assert_eq!(h.cpu.pc(), VBAR + 0x400);
}

/// An `SVC` is not a fault: without `SYSCALL` in the mask it is vectored.
#[test]
fn svc_leaves_only_as_a_syscall() {
    let h = el0(&[svc(7), NOP], ExitMask::NONE.with(ExitReason::FAULT), 0);
    assert!(exit_of(&h).is_none());
    assert_eq!(h.cpu.pc(), VBAR + 0x400);

    let h = el0(&[svc(7), NOP], ExitMask::USER, 0);
    let exit = exit_of(&h).expect("the SVC left the core");
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(h.cpu.pc(), 4);
}

/// Every synchronous exception class the core raises from EL0, one
/// instruction each: under [`ExitMask::USER`] each is an exit carrying its
/// class, and the vector is never reached.
#[test]
fn no_exception_class_is_vectored_under_the_user_mask() {
    // `mrs x0, cntvct_el0` with `CNTKCTL_EL1.EL0VCTEN` clear.
    const MRS_CNTVCT: u32 = 0xd53b_e040;
    // `fadd d0, d0, d0` with `CPACR_EL1.FPEN` clear.
    const FADD: u32 = 0x1e60_2800;
    // `ldr x1, [sp]` on a misaligned stack with `SCTLR_EL1.SA0` set.
    const LDR_SP: u32 = 0xf940_03e1;
    // `ldr x1, [x2]` with `X2` unmapped, and `str` likewise.
    const LDR_X2: u32 = 0xf940_0041;
    const STR_X2: u32 = 0xf900_0041;
    // `msr vbar_el1, x0` is an EL1 register: UNDEFINED at EL0.
    const MSR_VBAR: u32 = 0xd518_c000;
    // `br x2` to a misaligned address, and to an unmapped one.
    const BR_X2: u32 = 0xd61f_0040;
    let sa0 = 1 << 4;
    // name, program, sctlr, x2, expected class, expected pc
    type Case<'a> = (&'a str, &'a [u32], u64, u64, u64, u64);
    let cases: &[Case<'_>] = &[
        ("wfi", &[WFI], 0, 0, ec::WF, 0),
        ("brk", &[brk(0)], 0, 0, ec::BRK64, 0),
        ("sysreg", &[MRS_CNTVCT], 0, 0, ec::SYSREG, 0),
        ("fp", &[FADD], 0, 0, ec::FP_ACCESS, 0),
        ("undefined", &[MSR_VBAR], 0, 0, ec::UNKNOWN, 0),
        ("unallocated", &[0x0000_0000], 0, 0, ec::UNKNOWN, 0),
        ("sp", &[LDR_SP], sa0, 0, ec::SP_ALIGN, 0),
        ("load", &[LDR_X2], 0, RAM + 0x1000, ec::DABT_LOWER, 0),
        ("store", &[STR_X2], 0, RAM + 0x1000, ec::DABT_LOWER, 0),
        ("pc", &[BR_X2, NOP], 0, 0x102, ec::PC_ALIGN, 0x102),
        (
            "fetch",
            &[BR_X2, NOP],
            0,
            RAM + 0x1000,
            ec::IABT_LOWER,
            RAM + 0x1000,
        ),
    ];
    for &(name, program, sctlr_value, x2, class, at) in cases {
        let h = el0(program, ExitMask::USER, sctlr_value);
        h.cpu.set_x(2, x2);
        if name == "sp" {
            h.cpu.set_sp(0x8004);
        }
        let run = h.cpu.run_to_exit_ticks(16);
        let exit = run.exit.unwrap_or_else(|| panic!("{name}: no exit"));
        assert_eq!(exit.reason, ExitReason::FAULT, "{name}");
        assert_eq!(exit.detail >> 26, class, "{name}");
        assert_eq!(exit.pc, at, "{name}");
        assert_eq!(h.cpu.pc(), at, "{name}: resumes at the instruction");
        let regs = h.cpu.sysregs();
        assert_eq!(regs.el, El::El0, "{name}");
        assert_eq!(regs.esr_el1, 0x1234, "{name}: nothing was vectored");
    }
}

/// What a consumer sets to let its process read the counter, and what each
/// bit opens: `CNTKCTL_EL1.EL0VCTEN` for `CNTVCT_EL0`, `EL0PCTEN` for
/// `CNTPCT_EL0`, and either of them for `CNTFRQ_EL0` (DDI 0487 D13.8: the
/// frequency traps only when both are clear). Linux opens the virtual
/// counter alone, and its vDSO reads the frequency.
#[test]
fn the_counter_registers_follow_cntkctl_at_el0() {
    use crate::a64::sysreg::cntkctl::{EL0PCTEN, EL0VCTEN};
    let read = |reg: SysReg, cntkctl: u64| {
        let cfg = Config::cortex_a53().with_counter(62_500_000, 16);
        let h = Harness::new(cfg, &[mrs(key(reg), 7)]);
        let mut regs = h.cpu.sysregs();
        regs.el = El::El0;
        regs.spsel = false;
        regs.cntkctl = cntkctl;
        h.cpu.set_sysregs(regs);
        h.cpu.set_exit_mask(ExitMask::USER);
        match h.cpu.step_to_exit().1 {
            None => Ok(h.cpu.x(7)),
            Some(exit) => Err((exit.reason, exit.detail >> 26)),
        }
    };
    let trapped = Err((ExitReason::FAULT, ec::SYSREG));
    for reg in [SysReg::Cntfrq, SysReg::Cntvct, SysReg::Cntpct] {
        assert_eq!(read(reg, 0), trapped, "{reg:?}: closed out of reset");
    }
    assert_eq!(read(SysReg::Cntfrq, EL0VCTEN), Ok(62_500_000));
    assert_eq!(read(SysReg::Cntfrq, EL0PCTEN), Ok(62_500_000));
    assert!(read(SysReg::Cntvct, EL0VCTEN).is_ok());
    assert_eq!(read(SysReg::Cntvct, EL0PCTEN), trapped);
    assert!(read(SysReg::Cntpct, EL0PCTEN).is_ok());
    assert_eq!(read(SysReg::Cntpct, EL0VCTEN), trapped);
}
