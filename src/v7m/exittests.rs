//! The level-3 seam on the M profile: `SVC`, `BKPT` and faults leaving the
//! core through [`ExitingCore`] instead of vectoring into the guest, and
//! [`ArmV7m::enter_user`] putting the core where a user process starts.
//!
//! Every program here is hand-assembled Thumb, and each encoding is named
//! beside it with the ARMv7-M Architecture Reference Manual (DDI 0403E.b)
//! entry it comes from: A7.7.175 `SVC` (T1, `1101 1111 imm8`), A7.7.17
//! `BKPT` (T1, `1011 1110 imm8`), A7.7.194 `UDF` (T1 `1101 1110 imm8`, T2
//! `1111 0111 1111 imm4 1010 imm12`), A7.7.12 `B` (T1 `1101 cond imm8`,
//! T2 `11100 imm11`), and from the same chapter `MOVS` (immediate, T1
//! `00100 Rd imm8`), `ADDS` (register, T1 `0001100 Rm Rn Rd`), `SUBS`
//! (immediate, T2 `00111 Rdn imm8`), `LDR`/`STR` (immediate, T1
//! `01101 imm5 Rn Rt` / `01100 imm5 Rn Rt`), `BX` (T1 `010001110 Rm 000`),
//! `PUSH`/`POP` (T1 `1011 010 M list` / `1011 110 P list`), `IT`
//! (T1 `1011 1111 firstcond mask`) and the
//! floating-point `VMOV` (core register to single, T1 `1110 1110 000 0 Vn
//! / Rt 1010 N 001 0000`).

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::Device;
use rsemu_core::exec::{Access, ExitMask, ExitReason, ExitingCore};
use rsemu_core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::sys::{Exception, control, fsr};
use super::*;

/// Where the program is loaded.
const CODE: u32 = 0x1000;
/// The process stack's initial top.
const STACK: u32 = 0x8000;
/// How much RAM sits at zero.
const RAM: u64 = 0x1_0000;
/// A second RAM, which the MPU tests leave outside every region.
const SRAM: u32 = 0x2000_0000;
/// An address nothing answers: a bus fault.
const HOLE: u32 = 0x6000_0000;
/// `CPUID`, in the System Control Space unprivileged code may not read.
const CPUID: u32 = 0xe000_ed00;

/// `B .`
const PARK: u16 = 0xe7fe;

/// `MOVS Rd, #imm8`.
const fn movs(rd: u16, imm: u16) -> u16 {
    0x2000 | (rd << 8) | imm
}

/// `SVC #imm8`.
const fn svc(imm: u16) -> u16 {
    0xdf00 | imm
}

/// `BKPT #imm8`.
const fn bkpt(imm: u16) -> u16 {
    0xbe00 | imm
}

/// `LDR Rt, [Rn]`.
const fn load(rt: u16, rn: u16) -> u16 {
    0x6800 | (rn << 3) | rt
}

/// `STR Rt, [Rn]`.
const fn store(rt: u16, rn: u16) -> u16 {
    0x6000 | (rn << 3) | rt
}

/// A core whose RAM holds `code` at [`CODE`], with a vector table whose
/// every entry is a `B .` at `0x100`, put in the user state with `mask`
/// armed.
struct User {
    cpu: ArmV7m,
    ram: Arc<RamStore>,
}

impl User {
    fn new(cfg: Config, code: &[u16], mask: ExitMask) -> User {
        User::on(Engine::Interp, cfg, code, mask)
    }

    /// [`User::new`] on `engine`.
    fn on(engine: Engine, cfg: Config, code: &[u16], mask: ExitMask) -> User {
        let ram = Arc::new(RamStore::new(RAM));
        ram.write_at(0, &0x4000u32.to_le_bytes()).unwrap();
        for n in 1..48u64 {
            ram.write_at(n * 4, &0x101u32.to_le_bytes()).unwrap();
        }
        ram.write_at(0x100, &PARK.to_le_bytes()).unwrap();
        for (i, half) in code.iter().enumerate() {
            ram.write_at(u64::from(CODE) + 2 * i as u64, &half.to_le_bytes())
                .unwrap();
        }
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .unwrap();
        space
            .topology()
            .map(
                Region::ram("sram", Arc::new(RamStore::new(0x1000))),
                u64::from(SRAM),
            )
            .unwrap();
        let cpu = ArmV7m::new(cfg).with_engine(engine);
        cpu.attach_space(Arc::new(space));
        cpu.enter_user(CODE | 1, STACK);
        cpu.set_exit_mask(mask);
        User { cpu, ram }
    }

    fn m4(code: &[u16], mask: ExitMask) -> User {
        User::new(Config::CORTEX_M4, code, mask)
    }

    fn word(&self, addr: u32) -> u32 {
        let mut bytes = [0u8; 4];
        self.ram.read_at(u64::from(addr), &mut bytes).unwrap();
        u32::from_le_bytes(bytes)
    }

    /// Run until something leaves the core, which the test says must
    /// happen within a thousand cycles.
    fn exit(&self) -> Exit {
        let run = self.cpu.run_to_exit_ticks(1000);
        let exit = run.exit.expect("the program left the core");
        assert!(run.consumed.ticks < 1000);
        exit
    }
}

#[test]
fn enter_user_is_thread_mode_unprivileged_on_the_process_stack() {
    let u = User::m4(&[PARK], ExitMask::USER);
    let regs = u.cpu.regs();
    assert_eq!(u.cpu.current_exception(), Exception::THREAD);
    assert_eq!(regs.control, control::NPRIV | control::SPSEL);
    assert_eq!(regs.psp, STACK);
    assert_eq!(regs.r[13], STACK, "r13 is PSP");
    assert_eq!(ExitingCore::sp(&u.cpu), u64::from(STACK));
    assert_eq!(regs.r[15], CODE);
    assert_eq!(regs.xpsr, xpsr::T);
    assert!(!u.cpu.reset_pending());
    // The first step is the program's, not a reset sequence reading the
    // vector table this RAM happens to have.
    u.cpu.step();
    assert_eq!(u.cpu.pc(), CODE);
    assert_eq!(u.cpu.regs().psp, STACK);
}

#[test]
fn an_svc_exits_as_a_syscall_with_the_pc_past_it() {
    let u = User::m4(&[movs(7, 4), svc(0x2a), movs(0, 5), PARK], ExitMask::USER);
    let exit = u.exit();
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(exit.pc, u64::from(CODE + 2));
    assert_eq!(exit.len, 2);
    assert_eq!(exit.detail, 0x2a);
    assert_eq!(exit.access, Access::None);
    assert_eq!(exit.resume_pc(), u64::from(CODE + 4));
    assert_eq!(ExitingCore::pc(&u.cpu), u64::from(CODE + 4));
    assert_eq!(u.cpu.reg(7), 4, "the number is in r7");
    // Nothing was taken in the guest: no frame, no handler.
    assert_eq!(u.cpu.current_exception(), Exception::THREAD);
    assert_eq!(u.cpu.regs().psp, STACK);
    assert_eq!(u.cpu.last_svc(), 0x2a);

    // Resuming continues after it.
    let run = u.cpu.run_to_exit_ticks(5);
    assert!(run.exit.is_none());
    assert_eq!(u.cpu.reg(0), 5);
    assert_eq!(u.cpu.pc(), CODE + 6);
}

#[test]
fn with_the_mask_clear_an_svc_is_taken_as_before() {
    let u = User::m4(&[svc(1), PARK], ExitMask::NONE);
    let (_, exit) = u.cpu.step_to_exit();
    assert!(exit.is_none());
    assert_eq!(u.cpu.current_exception(), Exception::SVCALL);
    // The basic frame went onto the process stack (DDI 0403E.b B1.5.6).
    assert_eq!(u.cpu.regs().psp, STACK - 32);
    assert_eq!(u.word(STACK - 32 + 24), CODE + 2, "stacked return address");
    // And a mask without `SYSCALL` is a clear mask for an `SVC`.
    let u = User::m4(&[svc(1), PARK], ExitMask::NONE.with(ExitReason::BREAKPOINT));
    assert!(u.cpu.run_to_exit_ticks(4).exit.is_none());
    assert_eq!(u.cpu.current_exception(), Exception::SVCALL);
}

#[test]
fn an_svc_inside_an_it_block_advances_itstate_as_it_exits() {
    // MOVS r0,#0 ; ITT EQ (T1 `1011 1111 firstcond mask`) ; SVCEQ #3 ;
    // MOVEQ r1,#9 — the slot after the `SVC` must still be in the block.
    let u = User::m4(
        &[movs(0, 0), 0xbf04, svc(3), movs(1, 9), PARK],
        ExitMask::USER,
    );
    let exit = u.exit();
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(exit.pc, u64::from(CODE + 4));
    assert_ne!(u.cpu.xpsr() & xpsr::IT_MASK, 0, "one slot left");
    u.cpu.step();
    assert_eq!(u.cpu.reg(1), 9);
    assert_eq!(u.cpu.xpsr() & xpsr::IT_MASK, 0);
}

#[test]
fn a_bkpt_exits_as_a_breakpoint_on_the_instruction() {
    let mask = ExitMask::USER.with(ExitReason::BREAKPOINT);
    let u = User::m4(&[movs(0, 1), bkpt(0xab), PARK], mask);
    let exit = u.exit();
    assert_eq!(exit.reason, ExitReason::BREAKPOINT);
    assert_eq!(exit.pc, u64::from(CODE + 2));
    assert_eq!(exit.len, 2);
    assert_eq!(exit.detail, 0xab);
    assert_eq!(u.cpu.pc(), CODE + 2, "left on the BKPT");
    assert_eq!(u.cpu.current_exception(), Exception::THREAD);
    assert_eq!(u.cpu.with_sys(|s| s.hfsr), 0, "no DEBUGEVT");
    assert_eq!(u.cpu.last_bkpt(), 0xab);
}

#[test]
fn without_breakpoint_in_the_mask_a_bkpt_is_the_hardfault_it_was() {
    let u = User::m4(&[bkpt(0xab), PARK], ExitMask::USER);
    assert!(u.cpu.run_to_exit_ticks(4).exit.is_none());
    assert_eq!(u.cpu.current_exception(), Exception::HARD_FAULT);
    assert_ne!(u.cpu.with_sys(|s| s.hfsr) & fsr::HF_DEBUGEVT, 0);
    // Stacked at the `BKPT` itself, which a semihosting handler reads.
    assert_eq!(u.word(STACK - 32 + 24), CODE);
}

/// Turn the MPU on with one region, `0`–`64 KiB` read/write for everyone,
/// and the default map for privileged code only (DDI 0403E.b B3.5,
/// `MPU_CTRL` and `MPU_RASR`: `SIZE` is `log2(bytes) - 1`, `AP = 0b011`
/// full access).
fn mpu_on(cpu: &ArmV7m) {
    cpu.with_sys(|s| {
        assert!(s.write_word(0xe000_ed98, 0)); // MPU_RNR
        assert!(s.write_word(0xe000_ed9c, 0)); // MPU_RBAR
        assert!(s.write_word(0xe000_eda0, (3 << 24) | (15 << 1) | 1)); // MPU_RASR
        assert!(s.write_word(0xe000_ed94, 0b101)); // ENABLE | PRIVDEFENA
    });
}

#[test]
fn a_memmanage_read_and_write_exit_with_the_address() {
    for (insn, access) in [(load(0, 1), Access::Read), (store(0, 1), Access::Write)] {
        let u = User::m4(&[movs(0, 0), insn, PARK], ExitMask::USER);
        mpu_on(&u.cpu);
        u.cpu.set_reg(1, SRAM + 0x10);
        let exit = u.exit();
        assert_eq!(exit.reason, ExitReason::FAULT);
        assert_eq!(exit.pc, u64::from(CODE + 2));
        assert_eq!(exit.len, 2);
        assert_eq!(exit.address, u64::from(SRAM + 0x10));
        assert_eq!(exit.access, access);
        assert_eq!(
            exit.detail,
            (u64::from(Exception::MEM_MANAGE.0) << 32)
                | u64::from(fsr::MM_DACCVIOL | fsr::MM_MMARVALID)
        );
        // Left on the instruction, with nothing written to the guest's
        // fault registers and no handler entered.
        assert_eq!(u.cpu.pc(), CODE + 2);
        assert_eq!(u.cpu.current_exception(), Exception::THREAD);
        assert_eq!(u.cpu.with_sys(|s| (s.cfsr, s.mmfar, s.hfsr)), (0, 0, 0));
    }
}

#[test]
fn a_bus_fault_read_and_write_exit_with_the_address() {
    for (insn, access) in [(load(0, 1), Access::Read), (store(0, 1), Access::Write)] {
        let u = User::m4(&[insn, PARK], ExitMask::USER);
        u.cpu.set_reg(1, HOLE + 8);
        let exit = u.exit();
        assert_eq!(exit.reason, ExitReason::FAULT);
        assert_eq!(exit.pc, u64::from(CODE));
        assert_eq!(exit.address, u64::from(HOLE + 8));
        assert_eq!(exit.access, access);
        assert_eq!(
            exit.detail,
            (u64::from(Exception::BUS_FAULT.0) << 32)
                | u64::from(fsr::BF_PRECISERR | fsr::BF_BFARVALID)
        );
        assert_eq!(u.cpu.pc(), CODE);
        assert_eq!(u.cpu.with_sys(|s| (s.cfsr, s.bfar)), (0, 0));
    }
}

#[test]
fn a_fault_resumes_where_the_consumer_left_it() {
    // A consumer that maps what was missing — here, points `r1` somewhere
    // that exists — and resumes re-executes the access.
    let u = User::m4(&[load(0, 1), movs(2, 1), PARK], ExitMask::USER);
    u.cpu.set_reg(1, HOLE);
    assert_eq!(u.exit().reason, ExitReason::FAULT);
    u.ram.write_at(0x2000, &0xfeed_u32.to_le_bytes()).unwrap();
    u.cpu.set_reg(1, 0x2000);
    let run = u.cpu.run_to_exit_ticks(6);
    assert!(run.exit.is_none());
    assert_eq!(u.cpu.reg(0), 0xfeed);
    assert_eq!(u.cpu.reg(2), 1);
}

#[test]
fn an_unprivileged_read_of_the_system_control_space_is_a_fault_exit() {
    // `enter_user` really is unprivileged: the SCS refuses the access
    // (DDI 0403E.b B3.2: unprivileged access is a BusFault).
    let u = User::m4(&[load(0, 1), PARK], ExitMask::USER);
    u.cpu.set_reg(1, CPUID);
    let exit = u.exit();
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.detail >> 32, u64::from(Exception::BUS_FAULT.0));
    assert_eq!(exit.address, u64::from(CPUID));
}

#[test]
fn an_undefined_instruction_exits_with_no_address() {
    // UDF #7, then UDF.W #0 to see the length come out as four.
    for (code, len) in [
        (&[0xde07u16, PARK][..], 2),
        (&[0xf7f0, 0xa000, PARK][..], 4),
    ] {
        let u = User::m4(code, ExitMask::USER);
        let exit = u.exit();
        assert_eq!(exit.reason, ExitReason::FAULT);
        assert_eq!(exit.pc, u64::from(CODE));
        assert_eq!(exit.len, len);
        assert_eq!(
            exit.detail,
            (u64::from(Exception::USAGE_FAULT.0) << 32) | u64::from(fsr::UF_UNDEFINSTR)
        );
        assert_eq!(exit.access, Access::None);
        assert_eq!(exit.address, 0);
    }
}

#[test]
fn a_branch_to_arm_state_exits_as_invstate() {
    // MOVS r1,#0x40 ; BX r1 — an even target clears EPSR.T, and the fetch
    // there is the INVSTATE UsageFault (DDI 0403E.b B1.4.2, `EPSR.T`).
    let u = User::m4(&[movs(1, 0x40), 0x4708, PARK], ExitMask::USER);
    let exit = u.exit();
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.pc, 0x40);
    assert_eq!(
        exit.detail,
        (u64::from(Exception::USAGE_FAULT.0) << 32) | u64::from(fsr::UF_INVSTATE)
    );
}

/// `VMOV s0, r0`.
const VMOV_S0_R0: [u16; 2] = [0xee00, 0x0a10];

#[test]
fn a_floating_point_instruction_without_an_fpu_exits_as_nocp() {
    let u = User::m4(&[VMOV_S0_R0[0], VMOV_S0_R0[1], PARK], ExitMask::USER);
    let exit = u.exit();
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.pc, u64::from(CODE));
    assert_eq!(exit.len, 4);
    assert_eq!(
        exit.detail,
        (u64::from(Exception::USAGE_FAULT.0) << 32) | u64::from(fsr::UF_NOCP)
    );
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn enter_user_opens_the_fpu_and_a_closed_one_exits_as_nocp() {
    let code = [movs(0, 0x3f), VMOV_S0_R0[0], VMOV_S0_R0[1], PARK];
    let u = User::new(Config::CORTEX_M4F, &code, ExitMask::USER);
    assert_eq!(u.cpu.with_sys(|s| s.cpacr), 0x00f0_0000);
    assert!(u.cpu.run_to_exit_ticks(20).exit.is_none());
    assert_eq!(u.cpu.s(0), 0x3f);

    // The same with CPACR closed again, as a kernel that had not enabled
    // the unit would leave it.
    let u = User::new(Config::CORTEX_M4F, &code, ExitMask::USER);
    u.cpu.with_sys(|s| s.cpacr = 0);
    let exit = u.exit();
    assert_eq!(exit.pc, u64::from(CODE + 2));
    assert_eq!(
        exit.detail,
        (u64::from(Exception::USAGE_FAULT.0) << 32) | u64::from(fsr::UF_NOCP)
    );
}

#[test]
fn the_budget_is_respected_and_resuming_continues() {
    // ADDS r0, r0, r1 (with r1 = 1) ; B back to it, forever.
    let u = User::m4(&[movs(1, 1), 0x1840, 0xe7fd], ExitMask::USER);
    let mut total = 0;
    for _ in 0..10 {
        let run = u.cpu.run_to_exit_ticks(100);
        assert!(run.exit.is_none());
        assert_eq!(run.consumed.ticks, 100, "never more than asked");
        total += run.consumed.ticks;
    }
    // The cycles reported are the cycles run, give or take the one
    // instruction still owed as debt.
    assert_eq!(u.cpu.cycles(), total + u.cpu.cycle_debt());
    assert!(u.cpu.reg(0) > 100, "the loop ran: {}", u.cpu.reg(0));
}

#[test]
fn the_trait_drives_the_core_and_sets_pc_and_sp() {
    let u = User::m4(&[svc(0), PARK, svc(9), PARK], ExitMask::USER);
    let core: &dyn ExitingCore = &u.cpu;
    assert_eq!(core.exit_mask(), ExitMask::USER);
    let run = core.run_to_exit(rsemu_core::sched::Budget::of(100));
    assert_eq!(run.exit.map(|e| e.detail), Some(0));
    // A signal-handler-shaped redirect: new pc (Thumb bit and all), new sp.
    core.set_pc(u64::from(CODE + 4) | 1);
    core.set_sp(u64::from(STACK - 0x100));
    assert_eq!(core.pc(), u64::from(CODE + 4));
    assert_eq!(u.cpu.regs().psp, STACK - 0x100);
    let run = core.run_to_exit(rsemu_core::sched::Budget::of(100));
    assert_eq!(run.exit.map(|e| e.detail), Some(9));
}

/// Two syscalls a test services: `getpid` (20) answers 7 and `exit` (1)
/// records its argument — the Linux ARM EABI numbers, in `r7`.
#[test]
fn an_unprivileged_program_on_the_process_stack_makes_syscalls() {
    // 0x00  PUSH {r4}          ; onto PSP
    // 0x02  MOVS r4, #3
    // 0x04  MOVS r5, #0
    // 0x06  MOVS r7, #20       ; loop: getpid
    // 0x08  SVC #0
    // 0x0a  ADDS r5, r5, r0
    // 0x0c  SUBS r4, #1
    // 0x0e  BNE 0x06           ; T1, offset (0x06 - (0x0e + 4)) / 2 = -6
    // 0x10  POP {r4}
    // 0x12  MOVS r0, r5
    // 0x14  MOVS r7, #1        ; exit
    // 0x16  SVC #0
    // 0x18  B .
    let code = [
        0xb410,
        movs(4, 3),
        movs(5, 0),
        movs(7, 20),
        svc(0),
        0x182d, // ADDS r5, r5, r0
        0x3c01, // SUBS r4, #1
        0xd1fa, // BNE, cond 0b0001
        0xbc10,
        0x1c28, // ADDS r0, r5, #0 — the MOVS r0, r5 alias (T1 `0001110 imm3 Rn Rd`)
        movs(7, 1),
        svc(0),
        PARK,
    ];
    let u = User::m4(&code, ExitMask::USER);
    u.cpu.set_reg(4, 0x4444);
    let msp = u.cpu.msp();
    let mut calls = Vec::new();
    let status = loop {
        let exit = u.exit();
        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:?}");
        // Unprivileged, on the process stack, in Thread mode, every time.
        assert_eq!(u.cpu.current_exception(), Exception::THREAD);
        assert_eq!(u.cpu.regs().control & 3, 3);
        assert_eq!(u.cpu.msp(), msp, "the main stack is never touched");
        let number = u.cpu.reg(7);
        calls.push(number);
        match number {
            20 => {
                assert_eq!(u.cpu.regs().psp, STACK - 4, "r4 is pushed");
                u.cpu.set_reg(0, 7);
            }
            1 => break u.cpu.reg(0),
            other => panic!("unexpected syscall {other}"),
        }
    };
    assert_eq!(calls, [20, 20, 20, 1]);
    assert_eq!(status, 21);
    assert_eq!(u.word(STACK - 4), 0x4444, "the push went to PSP's memory");
    assert_eq!(u.cpu.regs().psp, STACK);
    assert_eq!(u.cpu.reg(4), 0x4444, "and came back");
}

#[test]
fn an_exit_is_a_safe_point_a_snapshot_resumes_from() {
    let code = [movs(7, 20), svc(0), movs(1, 2), svc(0), PARK];
    let u = User::m4(&code, ExitMask::USER);
    assert_eq!(u.exit().pc, u64::from(CODE + 2));
    u.cpu.set_reg(0, 7);

    let save = |cpu: &ArmV7m| {
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name).unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
            Device::save(cpu, &mut chunk).unwrap();
        }
        writer.to_vec().unwrap()
    };
    let bytes = save(&u.cpu);
    // A fresh core in the same machine, the mask set by its own consumer
    // — the mask is configuration and is in no snapshot.
    let restored = User::m4(&code, ExitMask::USER);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    Device::load(&restored.cpu, &mut chunk.reader()).unwrap();
    assert_eq!(save(&restored.cpu), bytes, "an identical state");
    assert_eq!(restored.cpu.exit_mask(), ExitMask::USER);

    for cpu in [&u.cpu, &restored.cpu] {
        let run = cpu.run_to_exit_ticks(100);
        let exit = run.exit.expect("the second syscall");
        assert_eq!(exit.pc, u64::from(CODE + 6));
        assert_eq!((cpu.reg(0), cpu.reg(1)), (7, 2));
    }
    assert_eq!(u.cpu.regs(), restored.cpu.regs());
}

/// The translated engines take the same exits: an `SVC` the block leaves
/// to the interpreter, and a fault a lifted load raises in the middle of a
/// block and delivers (`engine`'s "Faults are delivered, not restarted").
#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[test]
fn the_translated_engines_exit_where_the_interpreter_does() {
    // 0x00  MOVS r0, #0
    // 0x02  MOVS r1, #1
    // 0x04  ADDS r0, r0, r1    ; loop, ten times round
    // 0x06  CMP r0, #10        ; T1 `00101 Rn imm8`
    // 0x08  BNE 0x04           ; (0x04 - (0x08 + 4)) / 2 = -4
    // 0x0a  MOVS r7, #20
    // 0x0c  SVC #5
    // 0x0e  LDR r3, [r2]       ; r2 = HOLE, set by the consumer
    // 0x10  B .
    let code = [
        movs(0, 0),
        movs(1, 1),
        0x1840,
        0x280a,
        0xd1fc,
        movs(7, 20),
        svc(5),
        load(3, 2),
        PARK,
    ];
    let mut seen = Vec::new();
    for engine in [Engine::Interp, Engine::Jit, Engine::JitHost] {
        let u = User::on(engine, Config::CORTEX_M4, &code, ExitMask::USER);
        u.cpu.set_reg(2, HOLE);
        let syscall = u.exit();
        assert_eq!(syscall.reason, ExitReason::SYSCALL, "{engine:?}");
        assert_eq!(syscall.pc, u64::from(CODE + 0x0c));
        assert_eq!(u.cpu.pc(), CODE + 0x0e);
        let fault = u.exit();
        assert_eq!(fault.reason, ExitReason::FAULT, "{engine:?}");
        assert_eq!(fault.pc, u64::from(CODE + 0x0e));
        assert_eq!(
            (fault.address, fault.access),
            (u64::from(HOLE), Access::Read)
        );
        assert_eq!(u.cpu.pc(), CODE + 0x0e);
        seen.push((syscall, fault, u.cpu.regs(), u.cpu.cycles()));
    }
    assert!(seen.windows(2).all(|w| w[0] == w[1]), "{seen:#?}");
}

/// The access observer (`rsemu_core::exec::observe`) through the trait a
/// level-3 consumer holds the core by: it says it reports loads and stores,
/// accepts a watch, and reports to it. (`v7m::tests::watch` has what a record
/// is; `cpu-arm-v7m-observe` is a different seam, a board's integrity
/// monitor.)
#[test]
fn the_core_observes_loads_and_stores_and_reports_what_a_watch_arms() {
    use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch, WatchSet};

    // movs r1, #0x55 ; str r1, [r0] ; ldr r2, [r0] ; svc 0
    let u = User::m4(
        &[movs(1, 0x55), 0x6001, 0x6802, svc(0), PARK],
        ExitMask::USER,
    );
    u.cpu.set_reg(0, STACK - 0x100);
    let core: &dyn ExitingCore = &u.cpu;
    assert_eq!(core.observable_accesses(), AccessKinds::ALL);

    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(
        AccessKinds::LOAD,
        u64::from(STACK - 0x100)..u64::from(STACK),
    );
    assert!(core.set_access_watch(Some(AccessWatch::new(set, log.clone()))));
    assert!(core.access_watch().is_some());

    // The guest runs as it would have, and the load the set arms is shown.
    assert_eq!(u.exit().reason, ExitReason::SYSCALL);
    assert_eq!((u.word(STACK - 0x100), u.cpu.reg(2)), (0x55, 0x55));
    let seen = log.take();
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert!(!seen[0].is_store());
    assert_eq!(seen[0].address(), u64::from(STACK - 0x100));
    assert_eq!(seen[0].value(), Some(0x55));

    // Watching nothing and detaching are always in force, and detach.
    assert!(core.set_access_watch(Some(AccessWatch::new(WatchSet::new(), log))));
    assert!(core.access_watch().is_none());
    assert!(core.set_access_watch(None));
}
