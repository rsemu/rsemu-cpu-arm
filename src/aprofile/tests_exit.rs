//! The level-3 seam on the A-profile core: `SVC`, `BKPT`, the aborts and
//! the Undefined Instruction exception leaving the core when the exit mask
//! asks, and vectoring into the guest exactly as before when it does not.
//!
//! Every encoding is assembled by hand from DDI 0406C's encoding diagrams,
//! cited beside it. No toolchain and no binary fixture.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::Device;
use rsemu_core::exec::{Access, ExitMask, ExitReason, ExitingCore};
use rsemu_core::space::{AddressSpace, RamStore, Region};
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::*;

// ---------------------------------------------------------------------------
// Encodings (DDI 0406C chapter A8), condition `AL` throughout
// ---------------------------------------------------------------------------

/// `SVC #imm24`, A1 (A8.8.228): `cond 1111 imm24`.
const fn svc(imm24: u32) -> u32 {
    0xef00_0000 | (imm24 & 0x00ff_ffff)
}

/// `BKPT #imm16`, A1 (A8.8.24): `cond 0001 0010 imm12 0111 imm4`.
const fn bkpt(imm16: u32) -> u32 {
    0xe120_0070 | ((imm16 >> 4) << 8) | (imm16 & 0xf)
}

/// `MOV Rd, #imm8`, A1 (A8.8.102) with a zero rotation.
const fn mov(rd: u32, imm8: u32) -> u32 {
    0xe3a0_0000 | (rd << 12) | (imm8 & 0xff)
}

/// `LDR Rt, [Rn]`, A1 (A8.8.63): `cond 010 P=1 U=1 0 W=0 1 Rn Rt imm12=0`.
const fn ldr(rt: u32, rn: u32) -> u32 {
    0xe590_0000 | (rn << 16) | (rt << 12)
}

/// `STR Rt, [Rn]`, A1 (A8.8.204): as `LDR` with `L` (bit 20) clear.
const fn str(rt: u32, rn: u32) -> u32 {
    0xe580_0000 | (rn << 16) | (rt << 12)
}

/// `UDF #0`, A1 (A8.8.247): the permanently undefined encoding,
/// `1110 0111 1111 imm12 1111 imm4`.
const UDF: u32 = 0xe7f0_00f0;

/// `B .`, A1 (A8.8.18): `cond 1010 imm24`, offset −8 (−2 words).
const B_SELF: u32 = 0xeaff_fffe;

/// `SVC #imm8`, Thumb T1 (A8.8.228): `1101 1111 imm8`.
const fn t_svc(imm8: u16) -> u16 {
    0xdf00 | (imm8 & 0xff)
}

/// `BKPT #imm8`, Thumb T1 (A8.8.24): `1011 1110 imm8`.
const fn t_bkpt(imm8: u16) -> u16 {
    0xbe00 | (imm8 & 0xff)
}

/// `MOVS Rd, #imm8`, Thumb T1 (A8.8.102): `001 00 Rd imm8`.
const fn t_movs(rd: u16, imm8: u16) -> u16 {
    0x2000 | (rd << 8) | (imm8 & 0xff)
}

/// `IT EQ`, T1 (A8.8.55): `1011 1111 firstcond=0000 mask=1000`.
const T_IT_EQ: u16 = 0xbf08;

/// `VADD.F32 S0, S0, S0`, A2 (A8.8.283):
/// `cond 1110 0D11 Vn Vd 101 sz=0 N 0 M 0 Vm`, every register field zero.
#[cfg(feature = "cpu-arm-aprofile-vfp")]
const VADD_S0: u32 = 0xee30_0a00;

/// `MRC p15, 0, R0, c13, c0, 3` — read `TPIDRURO` (A8.8.108, B4.1.151):
/// `cond 1110 opc1=000 1 CRn=1101 Rt=0000 1111 opc2=011 1 CRm=0000`.
const MRC_TPIDRURO_R0: u32 = 0xee1d_0f70;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const RAM: u64 = 0x2_0000;
const CODE: u32 = 0x1000;
/// Nothing is mapped here: an access is an external abort.
const HOLE: u32 = 0x7000_0000;

/// A Cortex-A9 on 128 KiB of RAM at zero, put in user mode the way a kernel
/// would leave it, with `program` at [`CODE`].
fn user(program: &[u32]) -> (Arc<Arm>, Arc<RamStore>) {
    let ram = Arc::new(RamStore::new(RAM));
    let space = AddressSpace::new("cpu", 32);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .expect("ram maps");
    let cpu = Arc::new(Arm::new(Config::CORTEX_A9));
    cpu.attach_space(Arc::new(space));
    for (i, word) in program.iter().enumerate() {
        poke(&ram, CODE + 4 * i as u32, *word);
    }
    cpu.enter_user_mode();
    cpu.set_pc(CODE);
    cpu.set_reg(13, 0x1_f000);
    (cpu, ram)
}

/// The same, in Thumb state, with `halves` at [`CODE`].
fn user_thumb(halves: &[u16]) -> (Arc<Arm>, Arc<RamStore>) {
    let (cpu, ram) = user(&[]);
    for (i, half) in halves.iter().enumerate() {
        for (j, b) in half.to_le_bytes().iter().enumerate() {
            ram.write_u8(u64::from(CODE) + 2 * i as u64 + j as u64, *b)
                .unwrap();
        }
    }
    cpu.set_cpsr(cpu.cpsr() | psr::T);
    (cpu, ram)
}

fn poke(ram: &RamStore, addr: u32, word: u32) {
    for (i, b) in word.to_le_bytes().iter().enumerate() {
        ram.write_u8(u64::from(addr) + i as u64, *b).unwrap();
    }
}

fn peek(ram: &RamStore, addr: u32) -> u32 {
    let mut bytes = [0u8; 4];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = ram.read_u8(u64::from(addr) + i as u64).unwrap();
    }
    u32::from_le_bytes(bytes)
}

fn run(cpu: &Arm) -> rsemu_core::exec::Exit {
    cpu.run_to_exit_ticks(1_000)
        .exit
        .expect("the program reaches an exit")
}

// ---------------------------------------------------------------------------
// The user state
// ---------------------------------------------------------------------------

#[test]
fn entering_user_mode_discards_the_reset_and_drops_privilege() {
    let (cpu, _ram) = user(&[]);
    assert!(!cpu.reset_pending());
    assert_eq!(cpu.mode(), Mode::USER);
    assert_eq!(cpu.cpsr() & (psr::I | psr::F | psr::A | psr::IT), 0);
    assert!(!cpu.is_thumb());
    assert_eq!(cpu.reg(13), 0x1_f000, "the user bank's SP");
}

#[test]
fn the_tls_register_is_set_by_the_host_and_read_by_the_guest() {
    let (cpu, _ram) = user(&[MRC_TPIDRURO_R0, svc(0)]);
    cpu.set_tpidruro(0xdead_beef).unwrap();
    assert_eq!(cpu.tpidruro(), Some(0xdead_beef));
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(cpu.reg(0), 0xdead_beef, "PL0 may read TPIDRURO");
}

#[test]
fn a_part_without_the_register_refuses_the_tls_setter() {
    let cpu = Arm::new(Config::ARM926EJS);
    assert_eq!(cpu.tpidruro(), None);
    assert!(cpu.set_tpidruro(1).is_err());
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn user_mode_has_the_floating_point_unit_on() {
    let (cpu, _ram) = user(&[VADD_S0, svc(0)]);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(
        exit.reason,
        ExitReason::SYSCALL,
        "the VADD ran rather than trapping"
    );
    assert!(cpu.vfp().unwrap().enabled());
    assert_eq!(cpu.cp15v7().unwrap().cpacr() & 0x00f0_0000, 0x00f0_0000);
}

#[cfg(feature = "cpu-arm-aprofile-vfp")]
#[test]
fn a_floating_point_instruction_with_the_unit_off_is_an_fp_access_fault() {
    let (cpu, _ram) = user(&[VADD_S0]);
    let mut regs = cpu.vfp().unwrap();
    regs.fpexc = 0;
    cpu.set_vfp(regs);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::None);
    assert_eq!(
        exit.detail,
        fault_detail::UNDEFINED | fault_detail::FP_ACCESS
    );
    assert_eq!(cpu.pc(), CODE, "a fault resumes at the instruction");
}

// ---------------------------------------------------------------------------
// SVC
// ---------------------------------------------------------------------------

#[test]
fn an_a32_svc_exits_past_itself_with_its_immediate() {
    let (cpu, _ram) = user(&[mov(7, 4), svc(0x12_3456)]);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(exit.pc, u64::from(CODE + 4));
    assert_eq!(exit.len, 4);
    assert_eq!(exit.detail, 0x12_3456);
    assert_eq!(cpu.pc(), CODE + 8, "resumes past the SVC");
    assert_eq!(exit.resume_pc(), u64::from(cpu.pc()));
    assert_eq!(cpu.reg(7), 4);
    assert_eq!(cpu.mode(), Mode::USER, "nothing was banked");
}

#[test]
fn a_thumb_svc_exits_past_itself_with_its_immediate() {
    let (cpu, _ram) = user_thumb(&[t_movs(0, 1), t_svc(0x5a)]);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(exit.pc, u64::from(CODE + 2));
    assert_eq!(exit.len, 2);
    assert_eq!(exit.detail, 0x5a);
    assert_eq!(cpu.pc(), CODE + 4);
    assert!(cpu.is_thumb());
    assert_eq!(cpu.reg(0), 1);
}

#[test]
fn a_thumb_svc_in_an_it_block_advances_the_block_once() {
    // The SVC is the block's only instruction, so after it the IT state is
    // empty — advanced once, not twice and not left pending.
    let (cpu, _ram) = user_thumb(&[T_IT_EQ, t_svc(0)]);
    cpu.set_cpsr(cpu.cpsr() | psr::Z);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(exit.pc, u64::from(CODE + 2));
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.cpsr() & psr::IT, 0);
}

#[test]
fn without_the_mask_an_svc_vectors_into_the_guest_as_it_always_did() {
    let (cpu, _ram) = user(&[svc(0)]);
    assert_eq!(cpu.exit_mask(), ExitMask::NONE);
    let run = cpu.run_to_exit_ticks(1);
    assert!(run.exit.is_none());
    assert_eq!(cpu.mode(), Mode::SUPERVISOR);
    assert_eq!(cpu.pc(), 0x08, "the SVC vector");
    assert_eq!(cpu.reg(14), CODE + 4);
    assert_eq!(cpu.last_swi(), 0);
}

#[test]
fn a_mask_without_syscall_leaves_svc_to_the_guest() {
    let (cpu, _ram) = user(&[svc(0)]);
    cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    let run = cpu.run_to_exit_ticks(1);
    assert!(run.exit.is_none());
    assert_eq!(cpu.pc(), 0x08);
}

// ---------------------------------------------------------------------------
// BKPT, aborts, Undefined
// ---------------------------------------------------------------------------

#[test]
fn bkpt_exits_at_itself_when_breakpoints_are_asked_for() {
    let (cpu, _ram) = user(&[bkpt(0x1234)]);
    cpu.set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::BREAKPOINT);
    assert_eq!(exit.pc, u64::from(CODE));
    assert_eq!(exit.len, 4);
    assert_eq!(exit.detail, 0x1234);
    assert_eq!(cpu.pc(), CODE, "a breakpoint resumes at the instruction");
    assert_eq!(cpu.mode(), Mode::USER);
}

#[test]
fn a_thumb_bkpt_exits_at_itself() {
    let (cpu, _ram) = user_thumb(&[t_bkpt(7)]);
    cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::BREAKPOINT));
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::BREAKPOINT);
    assert_eq!(exit.len, 2);
    assert_eq!(exit.detail, 7);
    assert_eq!(cpu.pc(), CODE);
}

/// With nobody listening for breakpoints a `BKPT` is the Prefetch Abort the
/// architecture makes it -- vectored on a machine, and handed to a consumer
/// that takes the faults, which has no handler at `0x0c` to vector into.
#[test]
fn bkpt_without_the_breakpoint_bit_is_still_a_prefetch_abort() {
    let (cpu, _ram) = user(&[bkpt(1)]);
    cpu.set_exit_mask(ExitMask::NONE);
    assert!(cpu.run_to_exit_ticks(1).exit.is_none());
    assert_eq!(cpu.mode(), Mode::ABORT);
    assert_eq!(cpu.pc(), 0x0c);

    let (cpu, _ram) = user(&[bkpt(1)]);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::Execute);
    assert_eq!(exit.address, u64::from(CODE));
    assert_eq!((exit.pc, exit.len), (u64::from(CODE), 4));
    assert_eq!(
        exit.detail & fault_detail::VECTOR,
        fault_detail::PREFETCH_ABORT
    );
    assert_eq!(
        u64::from(fault_detail::fsr(exit.detail)),
        fault_detail::IFSR_DEBUG
    );
    assert_eq!(cpu.pc(), CODE, "at the instruction");
    assert_eq!(cpu.mode(), Mode::USER, "and nothing was vectored");

    let (cpu, _ram) = user_thumb(&[t_bkpt(1)]);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.len, 2);
    assert_eq!(cpu.mode(), Mode::USER);
}

#[test]
fn a_load_from_nothing_is_a_read_fault_at_the_instruction() {
    let (cpu, _ram) = user(&[ldr(1, 2)]);
    cpu.set_reg(2, HOLE + 4);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::Read);
    assert_eq!(exit.address, u64::from(HOLE + 4));
    assert_eq!(exit.pc, u64::from(CODE));
    assert_eq!(exit.len, 4);
    assert_eq!(exit.detail & fault_detail::VECTOR, fault_detail::DATA_ABORT);
    // An external abort, `0b1000`, with `WnR` clear.
    assert_eq!(fault_detail::fsr(exit.detail), 0b1000);
    assert_eq!(cpu.pc(), CODE);
    assert_eq!(cpu.reg(2), HOLE + 4, "the registers are as they were");
}

#[test]
fn a_store_to_nothing_is_a_write_fault() {
    let (cpu, _ram) = user(&[str(1, 2)]);
    cpu.set_reg(2, HOLE);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::Write);
    assert_eq!(exit.address, u64::from(HOLE));
    assert_eq!(fault_detail::fsr(exit.detail), 0b1000 | (1 << 11), "WnR");
    assert_eq!(cpu.pc(), CODE);
}

#[test]
fn a_fetch_from_nothing_is_an_execute_fault() {
    let (cpu, _ram) = user(&[]);
    cpu.set_pc(HOLE);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::Execute);
    assert_eq!(exit.address, u64::from(HOLE));
    assert_eq!(exit.pc, u64::from(HOLE));
    assert_eq!(
        exit.detail & fault_detail::VECTOR,
        fault_detail::PREFETCH_ABORT
    );
    assert_eq!(cpu.pc(), HOLE);
    assert_eq!(cpu.mode(), Mode::USER);
}

/// An MMU that maps everything flat except one page, whose *fetches* fault
/// in translation — the demand-paging case: the code page is not there yet.
#[derive(Debug)]
struct UnmappedCodePage;

/// The page [`UnmappedCodePage`] refuses to fetch from.
const UNMAPPED_CODE: u32 = 0x9000;

impl super::cp::Mmu for UnmappedCodePage {
    fn regime(&self) -> super::cp::Regime {
        super::cp::Regime {
            translating: true,
            ..super::cp::Regime::FLAT
        }
    }

    fn translate(
        &self,
        _mem: &dyn super::cp::PhysMem,
        va: super::cp::Va,
        kind: super::cp::AccessKind,
        _privileged: bool,
    ) -> ::core::result::Result<super::cp::Pa, super::cp::Fault> {
        if va.0 & !0xfff == UNMAPPED_CODE && kind.is_fetch() {
            return Err(super::cp::Fault::TRANSLATION_PAGE);
        }
        Ok(super::cp::Pa(va.0))
    }
}

#[test]
fn a_translation_fault_on_the_first_fetch_of_a_budget_still_exits() {
    // A translation fault issues no bus access, so the step that raises it
    // charges nothing; the run loop used to read that zero as "no address
    // space" and drop the exit, and since resuming re-executes the same
    // fetch, every run came back empty.
    let (cpu, ram) = user(&[]);
    cpu.attach_mmu(Arc::new(UnmappedCodePage));
    cpu.set_pc(UNMAPPED_CODE);
    cpu.set_exit_mask(ExitMask::USER);
    let outcome = cpu.run_to_exit_ticks(1_000);
    let exit = outcome.exit.expect("the prefetch abort is reported");
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::Execute);
    assert_eq!(exit.address, u64::from(UNMAPPED_CODE));
    assert_eq!(
        exit.detail & fault_detail::VECTOR,
        fault_detail::PREFETCH_ABORT
    );
    assert_eq!(
        fault_detail::fsr(exit.detail),
        0b00111,
        "translation fault, page"
    );
    assert_eq!(outcome.consumed.ticks, 0, "nothing reached the bus");
    assert_eq!(cpu.pc(), UNMAPPED_CODE);

    // The consumer "maps the page" — here, moves the program off it — and
    // the run goes on from where the fault left the core.
    poke(&ram, CODE, svc(3));
    cpu.set_pc(CODE);
    assert_eq!(run(&cpu).reason, ExitReason::SYSCALL);
}

#[test]
fn mapping_the_page_and_resuming_completes_the_access() {
    // The demand-paging shape: the fault leaves the core at the load, the
    // consumer fixes the address up, and resuming re-executes it.
    let (cpu, ram) = user(&[ldr(1, 2), svc(0)]);
    cpu.set_reg(2, HOLE);
    cpu.set_exit_mask(ExitMask::USER);
    assert_eq!(run(&cpu).reason, ExitReason::FAULT);
    poke(&ram, 0x8000, 0x55aa_55aa);
    cpu.set_reg(2, 0x8000);
    assert_eq!(run(&cpu).reason, ExitReason::SYSCALL);
    assert_eq!(cpu.reg(1), 0x55aa_55aa);
}

#[test]
fn an_undefined_instruction_is_a_fault_with_no_address() {
    let (cpu, _ram) = user(&[UDF]);
    cpu.set_exit_mask(ExitMask::USER);
    let exit = run(&cpu);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.access, Access::None);
    assert_eq!(exit.address, 0);
    assert_eq!(exit.detail, fault_detail::UNDEFINED);
    assert_eq!(exit.len, 4);
    assert_eq!(cpu.pc(), CODE);
    assert_eq!(cpu.mode(), Mode::USER);
}

#[test]
fn without_the_mask_an_undefined_instruction_vectors() {
    let (cpu, _ram) = user(&[UDF]);
    assert!(cpu.run_to_exit_ticks(1).exit.is_none());
    assert_eq!(cpu.mode(), Mode::UNDEFINED);
    assert_eq!(cpu.pc(), 0x04);
}

// ---------------------------------------------------------------------------
// Budgets and resumption
// ---------------------------------------------------------------------------

#[test]
fn a_run_with_no_exit_uses_exactly_its_budget() {
    let (cpu, _ram) = user(&[B_SELF]);
    cpu.set_exit_mask(ExitMask::USER);
    let mut total = 0;
    for budget in [1, 2, 5, 100, 7] {
        let run = cpu.run_to_exit_ticks(budget);
        assert!(run.exit.is_none());
        assert_eq!(run.consumed.ticks, budget, "a budget is never exceeded");
        total += budget;
    }
    // A branch is three cycles, so some of those budgets ended mid-branch
    // and the overshoot is carried, not lost.
    assert_eq!(cpu.cycles(), total + cpu.cycle_debt());
}

#[test]
fn an_exit_reports_what_ran_up_to_it() {
    let (cpu, _ram) = user(&[mov(0, 1), mov(1, 2), svc(0)]);
    cpu.set_exit_mask(ExitMask::USER);
    let run = cpu.run_to_exit_ticks(1_000);
    assert!(run.exit.is_some());
    assert!(run.consumed.ticks >= 3, "three fetches at least");
    assert!(run.consumed.ticks < 1_000);
}

#[test]
fn a_resumed_run_continues_the_program() {
    let (cpu, ram) = user(&[mov(7, 4), svc(0), str(0, 1), mov(7, 1), svc(0), B_SELF]);
    cpu.set_reg(1, 0x8000);
    cpu.set_exit_mask(ExitMask::USER);
    let first = run(&cpu);
    assert_eq!(cpu.reg(7), 4);
    cpu.set_reg(0, 0x77); // the "return value"
    let second = run(&cpu);
    assert_eq!(second.pc, first.pc + 12);
    assert_eq!(cpu.reg(7), 1);
    assert_eq!(peek(&ram, 0x8000), 0x77, "the guest saw the result");
}

/// An MMU whose one data page the host moves, as an embedder rewriting a
/// descriptor in the guest's tables would — without moving the regime's
/// generation, which is what a descriptor write does not do either.
#[derive(Debug)]
struct MovablePage(rsemu_core::sync::AtomicU32);

/// The virtual page [`MovablePage`] maps wherever it was last told to.
const MOVABLE: u32 = 0x9000;

impl super::cp::Mmu for MovablePage {
    fn regime(&self) -> super::cp::Regime {
        super::cp::Regime {
            translating: true,
            ..super::cp::Regime::FLAT
        }
    }

    fn translate(
        &self,
        _mem: &dyn super::cp::PhysMem,
        va: super::cp::Va,
        _kind: super::cp::AccessKind,
        _privileged: bool,
    ) -> ::core::result::Result<super::cp::Pa, super::cp::Fault> {
        if va.0 & !0xfff == MOVABLE {
            let page = self.0.load(rsemu_core::sync::Ordering::Relaxed);
            return Ok(super::cp::Pa(page | (va.0 & 0xfff)));
        }
        Ok(super::cp::Pa(va.0))
    }
}

#[test]
fn flush_tlb_drops_a_translation_the_host_changed() {
    let (cpu, ram) = user(&[ldr(1, 2), svc(0)]);
    let mmu = Arc::new(MovablePage(rsemu_core::sync::AtomicU32::new(0x5000)));
    cpu.attach_mmu(mmu.clone());
    cpu.set_exit_mask(ExitMask::USER);
    poke(&ram, 0x5000, 0x1111);
    poke(&ram, 0x6000, 0x2222);
    cpu.set_reg(2, MOVABLE);
    run(&cpu);
    assert_eq!(cpu.reg(1), 0x1111);

    mmu.0.store(0x6000, rsemu_core::sync::Ordering::Relaxed);
    cpu.set_pc(CODE);
    run(&cpu);
    assert_eq!(
        cpu.reg(1),
        0x1111,
        "the TLB still holds the old page: nothing told it otherwise"
    );

    cpu.flush_tlb();
    cpu.set_pc(CODE);
    run(&cpu);
    assert_eq!(cpu.reg(1), 0x2222, "after the flush the new page is read");
}

/// The one `unsafe` in this crate's tests: calling `RamStore::from_host`,
/// the RAM host-pointer fast path's constructor (`CLAUDE.md`'s first
/// sanctioned subsystem), which is the only way to give a core memory the
/// caller owns.
#[cfg(feature = "ram-host")]
#[allow(unsafe_code)]
#[test]
fn a_core_stores_into_memory_the_host_owns() {
    // The embedder's pool: a vector the test keeps, mapped as RAM. The
    // program is copied in through the space; the store the guest makes is
    // read back out of the vector itself.
    let mut pool = alloc::vec![0u8; RAM as usize];
    // SAFETY: `pool` outlives `store`, `space` and `cpu`, all dropped at the
    // end of the block below before `pool` is read, and nothing forms a
    // reference to its bytes while they are alive: the only accesses are
    // the store's own.
    let store = Arc::new(unsafe { RamStore::from_host(pool.as_mut_ptr(), RAM) });
    {
        let space = AddressSpace::new("cpu", 32);
        space
            .topology()
            .map(Region::ram("pool", Arc::clone(&store)), 0)
            .expect("the pool maps");
        let space = Arc::new(space);
        for (i, word) in [mov(0, 0x5a), str(0, 1), svc(0)].iter().enumerate() {
            space
                .write(
                    u64::from(CODE) + 4 * i as u64,
                    rsemu_core::value::Width::U32,
                    u64::from(*word),
                    rsemu_core::space::MemAttrs::DEFAULT,
                )
                .expect("the program lands");
        }
        let cpu = Arc::new(Arm::new(Config::CORTEX_A9));
        cpu.attach_space(Arc::clone(&space));
        cpu.enter_user_mode();
        cpu.set_pc(CODE);
        cpu.set_reg(1, 0x8000);
        cpu.set_exit_mask(ExitMask::USER);
        assert_eq!(run(&cpu).reason, ExitReason::SYSCALL);
        assert_eq!(store.dirty_page_count(), 0, "no dirty tracking");
        drop(store);
    }
    assert_eq!(
        pool[0x8000..0x8004],
        [0x5a, 0, 0, 0],
        "the guest's store is in the host's memory"
    );
    assert_eq!(
        pool[CODE as usize..CODE as usize + 4],
        mov(0, 0x5a).to_le_bytes(),
        "and so is the program"
    );
}

#[test]
fn rewinding_to_the_exit_pc_re_executes_the_call() {
    let (cpu, _ram) = user(&[mov(7, 3), svc(0)]);
    cpu.set_exit_mask(ExitMask::USER);
    let first = run(&cpu);
    ExitingCore::set_pc(&*cpu, first.pc);
    let second = run(&cpu);
    assert_eq!(first, second);
}

#[test]
fn the_trait_reads_and_writes_pc_and_sp() {
    let (cpu, _ram) = user(&[]);
    let core: &dyn ExitingCore = &*cpu;
    core.set_pc(0x2000);
    core.set_sp(0x1_8000);
    assert_eq!(core.pc(), 0x2000);
    assert_eq!(core.sp(), 0x1_8000);
    assert_eq!(cpu.reg(13), 0x1_8000);
}

// ---------------------------------------------------------------------------
// Snapshots
// ---------------------------------------------------------------------------

fn snapshot(cpu: &Arm) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        cpu.save(&mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

#[test]
fn a_snapshot_at_an_exit_restores_and_continues() {
    let program = [mov(7, 4), svc(0), mov(7, 1), svc(0)];
    let (cpu, _ram) = user(&program);
    cpu.set_tpidruro(0x1234_5678).unwrap();
    cpu.set_exit_mask(ExitMask::USER);
    let first = run(&cpu);
    let bytes = snapshot(&cpu);

    // A fresh core built the way a consumer would, then loaded.
    let (other, _ram2) = user(&program);
    other.set_reg(7, 0);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    other.load(&mut chunk.reader()).unwrap();
    assert_eq!(snapshot(&other), bytes, "an identical state");
    assert_eq!(other.pc(), first.pc as u32 + 4);
    assert_eq!(other.tpidruro(), Some(0x1234_5678));
    assert_eq!(other.mode(), Mode::USER);

    // The mask is configuration: the snapshot did not carry it, and the
    // consumer still holding the core arms it.
    assert_eq!(other.exit_mask(), ExitMask::NONE);
    other.set_exit_mask(ExitMask::USER);
    let second = run(&other);
    assert_eq!(second.reason, ExitReason::SYSCALL);
    assert_eq!(other.reg(7), 1);
}

/// The access observer (`rsemu_core::exec::observe`) through the trait a
/// level-3 consumer holds the core by: it says it reports loads and stores,
/// accepts a watch, and reports to it (`tests_watch` has what a record is).
#[test]
fn the_core_observes_loads_and_stores_and_reports_what_a_watch_arms() {
    use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch, WatchSet};

    let (cpu, ram) = user(&[mov(1, 0x55), str(1, 13), ldr(2, 13), svc(0)]);
    cpu.set_exit_mask(ExitMask::USER);
    let core: &dyn ExitingCore = &*cpu;
    assert_eq!(core.observable_accesses(), AccessKinds::ALL);

    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x1_f000..0x1_f004);
    assert!(core.set_access_watch(Some(AccessWatch::new(set, log.clone()))));
    assert!(core.access_watch().is_some());

    // The guest runs as it would have, and the store the set arms is shown.
    assert_eq!(run(&cpu).reason, ExitReason::SYSCALL);
    assert_eq!((peek(&ram, 0x1_f000), cpu.reg(2)), (0x55, 0x55));
    let seen = log.take();
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert!(seen[0].is_store());
    assert_eq!((seen[0].address(), seen[0].value()), (0x1_f000, Some(0x55)));

    // Watching nothing and detaching are always in force, and detach.
    assert!(core.set_access_watch(Some(AccessWatch::new(WatchSet::new(), log))));
    assert!(core.access_watch().is_none());
    assert!(core.set_access_watch(None));
}
