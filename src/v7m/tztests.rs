//! Unit tests for the Security Extension with both security states
//! (`super::tz`, `super::exec::tz`).
//!
//! The guest code is `tztests.s`, assembled by `scripts/gen-tztests.sh` into
//! `tztests_image.rs`; the assembler is a black box. Every expected
//! behaviour is DDI 0553A.d's, by the pseudocode function or register named
//! beside it.

// Every label of the image is a constant, whether or not a test names it.
#[path = "tztests_image.rs"]
#[rustfmt::skip]
#[allow(dead_code)]
mod image;

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::Device;
use rsemu_core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::sys::{Exception, control, fsr, shcsr};
use super::tz::{aircr, sfsr};
use super::v8m::tt_resp;
use super::{ArmV7m, Config, Regs, Security, xpsr};
use image::*;

/// `FNC_RETURN`.
const FNC_RETURN: u32 = 0xfeff_ffff;
/// The Secure main stack's reset value, and the Non-secure one's.
const MSP_S: u32 = 0x7000;
const MSP_NS: u32 = 0x5800;

struct Harness {
    cpu: Arc<ArmV7m>,
    ram: Arc<RamStore>,
}

impl Harness {
    fn new(cfg: Config) -> Harness {
        let ram = Arc::new(RamStore::new(0x8000));
        for (addr, bytes) in IMAGE {
            ram.write_at(u64::from(*addr), bytes).unwrap();
        }
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .unwrap();
        let cpu = Arc::new(ArmV7m::new(
            cfg.with_security(Security::TrustZone).with_sau_regions(8),
        ));
        cpu.attach_space(Arc::new(space));
        cpu.step();
        let h = Harness { cpu, ram };
        // The layout `tztests.s` describes: one Non-secure region and one
        // callable one, everything else Secure.
        h.ppb_write(0xe000_edd8, 0);
        h.ppb_write(0xe000_eddc, 0x4000);
        h.ppb_write(0xe000_ede0, 0x5fe0 | 1);
        h.ppb_write(0xe000_edd8, 1);
        h.ppb_write(0xe000_eddc, 0x3000);
        h.ppb_write(0xe000_ede0, 0x30e0 | 3);
        h.ppb_write(0xe000_edd0, 1);
        h.cpu.with_state(|s| {
            s.sys.bank.vtor = NS_VECTORS;
            s.other.msp = MSP_NS;
        });
        h
    }

    fn m33() -> Harness {
        Harness::new(Config::CORTEX_M33)
    }

    fn ppb_write(&self, addr: u32, value: u32) {
        assert!(self.cpu.with_sys(|s| s.write_word(addr, value)));
    }

    fn ppb_read(&self, addr: u32) -> u32 {
        self.cpu.with_sys(|s| s.read_word(addr, true).unwrap())
    }

    fn word(&self, addr: u32) -> u32 {
        let mut v = 0u32;
        for k in 0..4 {
            v |= u32::from(self.ram.read_u8(u64::from(addr) + k).unwrap()) << (8 * k);
        }
        v
    }

    fn set_word(&self, addr: u32, value: u32) {
        self.ram
            .write_at(u64::from(addr), &value.to_le_bytes())
            .unwrap();
    }

    /// Start Secure Thread-mode execution at `pc`.
    fn go(&self, pc: u32) {
        let mut regs = self.cpu.regs();
        regs.r[15] = pc;
        self.cpu.set_regs(regs);
    }

    /// Put the PE in Non-secure Thread mode at `pc`, on the Non-secure main
    /// stack.
    fn go_ns(&self, pc: u32) {
        self.cpu.with_state(|s| {
            if !s.ns {
                s.switch_security();
            }
            s.r[15] = pc;
        });
    }

    /// Step until the PC stops moving (a `B .`), or `limit` steps.
    fn run(&self, limit: usize) -> Regs {
        let mut last = self.cpu.pc();
        for _ in 0..limit {
            self.cpu.step();
            let pc = self.cpu.pc();
            if pc == last {
                break;
            }
            last = pc;
        }
        self.cpu.regs()
    }

    fn ipsr(&self) -> u32 {
        self.cpu.regs().xpsr & xpsr::EXCEPTION
    }

    fn sfsr(&self) -> u32 {
        self.cpu.with_sys(|s| s.sfsr)
    }

    fn enable_secure_fault(&self) {
        self.cpu.with_sys(|s| s.shcsr |= shcsr::SECUREFAULTENA);
    }
}

// ---------------------------------------------------------------------------
// Calls between the states
// ---------------------------------------------------------------------------

#[test]
fn blxns_calls_non_secure_code_and_fnc_return_comes_back() {
    let h = Harness::m33();
    h.go(S_CALL_NS);
    h.cpu.step(); // ldr
    h.cpu.step(); // blxns
    assert!(h.cpu.non_secure());
    let regs = h.cpu.regs();
    assert_eq!(regs.r[15], NS_FUNC);
    assert_eq!(regs.r[14], FNC_RETURN);
    assert_eq!(regs.r[13], MSP_NS, "the Non-secure stack is current");
    // The return address and the partial PSR, on the Secure stack.
    assert_eq!(h.word(MSP_S - 8), (S_CALL_NS + 4) | 1);
    assert_eq!(h.word(MSP_S - 4), 0);
    let regs = h.run(8);
    assert!(!h.cpu.non_secure());
    assert_eq!(regs.r[1], 0x11, "the Non-secure function ran");
    assert_eq!(regs.r[7], 0x55, "and the Secure caller carried on");
    assert_eq!(regs.r[13], MSP_S, "with its frame popped");
}

#[test]
fn a_gateway_admits_non_secure_code_and_bxns_returns_it() {
    let h = Harness::m33();
    h.go_ns(NS_CALL_GATEWAY);
    h.cpu.step(); // ldr
    h.cpu.step(); // blx
    assert!(h.cpu.non_secure(), "still Non-secure at the gateway");
    h.cpu.step(); // sg
    assert!(!h.cpu.non_secure(), "SG entered Secure state");
    assert_eq!(h.cpu.regs().r[14] & 1, 0, "and cleared LR[0]");
    let regs = h.run(8);
    assert!(h.cpu.non_secure(), "BXNS LR went back");
    assert_eq!(regs.r[3], 0x22);
    assert_eq!(regs.r[15], NS_CALL_GATEWAY + 4);
    assert_eq!(h.sfsr(), 0);
}

#[test]
fn a_branch_into_secure_memory_is_invep() {
    for entry in [NS_CALL_SECURE, NS_CALL_NOT_SG] {
        let h = Harness::m33();
        h.enable_secure_fault();
        h.go_ns(entry);
        h.run(8);
        assert_eq!(h.sfsr(), sfsr::INVEP, "from {entry:#x}");
        assert_eq!(h.ipsr(), 7, "SecureFault");
        assert!(!h.cpu.non_secure(), "taken to Secure state");
        assert_eq!(h.cpu.pc(), S_HANDLER);
    }
}

#[test]
fn a_fetch_from_the_top_page_faults_rather_than_overflowing() {
    // An erased vector (0xFFFFFFFF) sends the PC to 0xFFFFFFFE: the fetch
    // run around it ends at 2^32, which the run's arithmetic once wrapped.
    let h = Harness::m33();
    h.go(0xffff_fffe);
    h.cpu.step();
    assert_ne!(h.ipsr(), 0, "the fetch is refused and an exception taken");
}

#[test]
fn a_disabled_securefault_escalates_to_the_secure_hardfault() {
    let h = Harness::m33();
    h.go_ns(NS_CALL_SECURE);
    h.run(8);
    assert_eq!(h.sfsr(), sfsr::INVEP);
    assert_eq!(h.ipsr(), 3);
    assert!(!h.cpu.non_secure());
    assert_ne!(h.cpu.with_sys(|s| s.hfsr) & fsr::HF_FORCED, 0);
}

#[test]
fn a_non_secure_load_from_secure_memory_is_auviol() {
    let h = Harness::m33();
    h.enable_secure_fault();
    h.go_ns(NS_READ_SECURE);
    h.run(8);
    assert_eq!(h.sfsr(), sfsr::AUVIOL | sfsr::SFARVALID);
    assert_eq!(h.cpu.with_sys(|s| s.sfar), 0x6000);
    assert_eq!(h.ipsr(), 7);
    // The frame is on the Non-secure stack and returns to the load, which
    // follows a four-byte `MOVW`.
    assert_eq!(h.word(MSP_NS - 0x20 + 0x18), NS_READ_SECURE + 4);
    // `S` clear, `ES` set: from Non-secure, taken to Secure.
    assert_eq!(h.cpu.regs().r[14], 0xffff_ffb9);
}

#[test]
fn a_secure_branch_to_non_secure_memory_is_invtran() {
    let h = Harness::m33();
    h.enable_secure_fault();
    h.go(S_JUMP_NS);
    h.run(8);
    assert_eq!(h.sfsr(), sfsr::INVTRAN);
    assert_eq!(h.ipsr(), 7);
    assert!(!h.cpu.non_secure());
}

#[test]
fn non_secure_state_has_no_bxns_tta_or_ns_registers() {
    for entry in [NS_BXNS, NS_TTA] {
        let h = Harness::m33();
        h.cpu.with_sys(|s| s.bank.shcsr |= shcsr::USGFAULTENA);
        h.go_ns(entry);
        h.run(4);
        assert_eq!(h.ipsr(), 6, "UsageFault from {entry:#x}");
        assert!(h.cpu.non_secure(), "the Non-secure UsageFault");
        assert_ne!(h.cpu.with_sys(|s| s.cfsr) & fsr::UF_UNDEFINSTR, 0);
        assert_eq!(h.cpu.pc(), NS_HANDLER);
    }
    let h = Harness::m33();
    h.cpu.with_state(|s| s.control |= 1 << 3);
    h.go_ns(NS_SPECIALS);
    let regs = h.run(8);
    assert_eq!(regs.r[1], 0, "MSP_NS reads as zero from Non-secure state");
    assert_eq!(regs.r[2] & (1 << 3), 0, "and SFPA is hidden");
    assert!(h.cpu.non_secure(), "SG in Non-secure memory is a NOP");
}

#[test]
fn secure_state_reads_and_writes_the_ns_registers() {
    let h = Harness::m33();
    h.cpu.with_state(|s| s.other.control = control::NPRIV);
    h.go(S_SPECIALS);
    let regs = h.run(12);
    assert_eq!(regs.r[1], 0x5800);
    assert_eq!(regs.r[2], 1);
    assert_eq!(regs.r[3], control::NPRIV);
    assert!(!regs.primask, "PRIMASK_S is untouched");
    assert!(h.cpu.with_state(|s| s.other.primask));
    // PRIMASK_NS masks Secure interrupts too, at priority 0 (DDI 0553
    // `ExecutionPriority`), unless `AIRCR.PRIS` moves it down to 0x80.
    assert_eq!(h.cpu.with_state(|s| s.execution_priority()), 0);
    h.cpu.with_sys(|s| s.aircr_s = aircr::PRIS);
    assert_eq!(h.cpu.with_state(|s| s.execution_priority()), 0x80);
}

#[test]
fn tt_and_tta_report_attribution_and_the_other_mpu() {
    let h = Harness::m33();
    h.go(S_TT);
    let regs = h.run(16);
    // 0x4000: SAU region 0, Non-secure, readable and writable.
    assert_eq!(
        regs.r[1],
        tt_resp::SRVALID | tt_resp::R | tt_resp::RW | tt_resp::NSR | tt_resp::NSRW
    );
    // The same through the Non-secure MPU, which is off.
    assert_eq!(regs.r[2], regs.r[1]);
    // 0x6000: no region, Secure.
    assert_eq!(regs.r[3], tt_resp::S | tt_resp::R | tt_resp::RW);
    // 0x3000: region 1, callable, so Secure.
    assert_eq!(
        regs.r[4],
        (1 << 8) | tt_resp::SRVALID | tt_resp::S | tt_resp::R | tt_resp::RW
    );
}

// ---------------------------------------------------------------------------
// Exceptions across the states
// ---------------------------------------------------------------------------

#[test]
fn a_non_secure_interrupt_hides_the_secure_context() {
    let h = Harness::m33();
    h.go(S_SPIN);
    h.run(8);
    // Interrupt 3 targets Non-secure state.
    h.ppb_write(0xe000_e380, 1 << 3);
    h.ppb_write(0xe000_e100, 1 << 3);
    h.cpu.pend_irq(3);
    h.cpu.step();
    assert!(h.cpu.non_secure());
    let regs = h.cpu.regs();
    assert_eq!(regs.r[15], NS_IRQ);
    assert_eq!(regs.xpsr & xpsr::EXCEPTION, 19);
    // `S`, `DCRS`, no FP, Thread, `ES` clear.
    assert_eq!(regs.r[14], 0xffff_fff8);
    assert_eq!(&regs.r[0..13], &[0; 13], "nothing Secure in a register");
    assert_eq!(regs.r[13], MSP_NS);
    // On the Secure stack: the frame, and under it the integrity signature
    // and R4-R11.
    let callee = MSP_S - 0x20 - 0x28;
    assert_eq!(h.word(callee), 0xfefa_125b);
    assert_eq!(h.word(callee + 8), 0x4444_4444);
    assert_eq!(h.word(callee + 12), 0x5555_5555);
    assert_eq!(h.word(callee + 0x24), 0x4444_4444);
    assert_eq!(h.cpu.with_state(|s| s.other.msp), callee);
    // And back.
    let regs = h.run(6);
    assert!(!h.cpu.non_secure());
    assert_eq!(regs.r[4], 0x4444_4444);
    assert_eq!(regs.r[5], 0x5555_5555);
    assert_eq!(regs.r[11], 0x4444_4444);
    assert_eq!(regs.r[13], MSP_S);
    assert_eq!(regs.xpsr & xpsr::EXCEPTION, 0);
}

#[test]
fn a_secure_interrupt_preempts_non_secure_code() {
    let h = Harness::m33();
    h.ppb_write(0xe000_e100, 1 << 4);
    h.go_ns(NS_PARK);
    h.cpu.pend_irq(4);
    h.cpu.step();
    assert!(!h.cpu.non_secure());
    let regs = h.cpu.regs();
    assert_eq!(regs.r[15], S_IRQ);
    // `S` clear, `DCRS`, Thread, `ES`.
    assert_eq!(regs.r[14], 0xffff_ffb9);
    assert_eq!(regs.r[13], MSP_S);
    assert_eq!(h.cpu.with_state(|s| s.other.msp), MSP_NS - 0x20);
    let regs = h.run(6);
    assert!(h.cpu.non_secure());
    assert_eq!(regs.r[6], 0x66);
    assert_eq!(regs.r[13], MSP_NS);
}

#[test]
fn a_forged_exc_return_from_non_secure_state_is_inver() {
    let h = Harness::m33();
    h.enable_secure_fault();
    h.set_word(NS_VECTORS + 4 * 19, NS_IRQ_FORGED | 1);
    h.go(S_SPIN);
    h.run(8);
    h.ppb_write(0xe000_e380, 1 << 3);
    h.ppb_write(0xe000_e100, 1 << 3);
    h.cpu.pend_irq(3);
    h.run(8);
    assert_eq!(h.sfsr(), sfsr::INVER);
    assert_eq!(h.ipsr(), 7);
    assert!(!h.cpu.non_secure());
    // Tail-chained on the frame that is still there, with `ES` forced off.
    assert_eq!(
        h.cpu.regs().r[14] & 0x41,
        0x41,
        "S from the frame, ES for SecureFault"
    );
}

#[test]
fn a_damaged_integrity_signature_is_invis() {
    let h = Harness::m33();
    h.enable_secure_fault();
    h.set_word(NS_VECTORS + 4 * 19, NS_IRQ_PLAIN | 1);
    h.go(S_SPIN);
    h.run(8);
    h.ppb_write(0xe000_e380, 1 << 3);
    h.ppb_write(0xe000_e100, 1 << 3);
    h.cpu.pend_irq(3);
    h.cpu.step();
    assert!(h.cpu.non_secure());
    h.set_word(MSP_S - 0x48, 0xfefa_125a);
    h.run(4);
    assert_eq!(h.sfsr(), sfsr::INVIS);
    assert_eq!(h.ipsr(), 7);
    assert!(!h.cpu.non_secure());
}

#[test]
fn svc_is_banked_and_taken_in_the_state_that_made_it() {
    let h = Harness::m33();
    h.go_ns(NS_SVC_CALL);
    h.cpu.step();
    assert!(h.cpu.non_secure());
    assert_eq!(h.cpu.pc(), NS_SVC);
    assert_eq!(h.cpu.with_sys(|s| (s.ns_active, s.active[0])), (1 << 11, 0));
    let regs = h.run(6);
    assert_eq!(regs.r[6], 0x88);
    assert_eq!(h.cpu.with_sys(|s| s.ns_active), 0);
}

#[test]
fn itns_hides_secure_interrupts_from_the_non_secure_nvic() {
    let h = Harness::m33();
    h.ppb_write(0xe000_e380, 0b0101);
    h.ppb_write(0xe000_e100, 0b1111);
    h.ppb_write(0xe000_e400, 0x4030_2010);
    // Through the alias, as Secure software sees the Non-secure view.
    let ns = |addr: u32| {
        h.cpu.with_sys(|s| {
            s.swap_bank();
            let v = s.read_word(addr, true).unwrap();
            s.swap_bank();
            v
        })
    };
    assert_eq!(ns(0xe000_e100), 0b0101);
    assert_eq!(ns(0xe000_e400), 0x0030_0010 & 0xe0e0_e0e0);
    assert_eq!(ns(0xe000_e380), 0, "ITNS itself is RAZ");
    // A Non-secure write cannot enable or pend a Secure interrupt.
    h.ppb_write(0xe000_e180, 0b1111);
    h.cpu.with_sys(|s| {
        s.swap_bank();
        assert!(s.write_word(0xe000_e100, 0b1111));
        assert!(s.write_word(0xe000_e200, 0b1111));
        s.swap_bank();
    });
    assert_eq!(h.ppb_read(0xe000_e100), 0b0101);
    assert_eq!(h.ppb_read(0xe000_e200), 0b0101);
}

#[test]
fn the_banked_registers_have_two_copies_and_the_secure_ones_are_hidden() {
    let h = Harness::m33();
    h.ppb_write(0xe000_ed08, 0x1000);
    h.ppb_write(
        0xe000_ed0c,
        0x05fa_0000 | aircr::PRIS | aircr::SYSRESETREQS | (3 << 8),
    );
    h.ppb_write(0xe000_ed24, shcsr::SECUREFAULTENA | shcsr::USGFAULTENA);
    h.ppb_write(0xe000_ed20, 0x4000_0000); // SysTick priority, Secure
    h.cpu.with_sys(|s| {
        s.sfsr = sfsr::INVEP;
        s.swap_bank();
        // The Non-secure view.
        assert_eq!(s.read_word(0xe000_ed08, true), Some(NS_VECTORS));
        assert_eq!(s.read_word(0xe000_ed0c, true), Some(0xfa05_0000));
        assert_eq!(s.read_word(0xe000_ed24, true), Some(0));
        assert_eq!(s.read_word(0xe000_ed20, true), Some(0));
        assert_eq!(s.read_word(0xe000_ede4, true), Some(0), "SFSR");
        assert_eq!(s.read_word(0xe000_edd0, true), Some(0), "SAU_CTRL");
        assert!(s.write_word(0xe000_edd0, 0));
        assert!(
            s.write_word(0xe000_ed0c, 0x05fa_0004),
            "SYSRESETREQ, refused"
        );
        assert!(!s.reset_requested);
        assert!(s.write_word(0xe000_ed24, shcsr::SECUREFAULTENA | shcsr::MEMFAULTENA));
        assert!(s.write_word(0xe000_ed20, 0x8000_0000));
        s.swap_bank();
        assert_eq!(s.sau_ctrl, 1);
        assert_eq!(s.shcsr, shcsr::SECUREFAULTENA | shcsr::USGFAULTENA);
        assert_eq!(s.bank.shcsr, shcsr::MEMFAULTENA);
        assert_eq!(s.priority[15], 0x40);
        assert_eq!(s.ns_priority[15], 0x80);
        // PRIS: the Non-secure priority 0x80 is 0xC0 against Secure ones.
        assert_eq!(s.priority_for(Exception::SYSTICK, false, true), 0xc0);
        assert_eq!(s.priority_for(Exception::SYSTICK, true, true), 0x40);
    });
}

#[test]
fn bfhfnmins_moves_busfault_and_opens_its_status() {
    let h = Harness::m33();
    h.cpu.with_sys(|s| {
        s.cfsr = fsr::BF_PRECISERR | fsr::UF_UNDEFINSTR;
        s.hfsr = fsr::HF_FORCED;
        assert!(s.targets_secure(Exception::BUS_FAULT, false));
        assert!(s.targets_secure(Exception::HARD_FAULT, false));
        s.swap_bank();
        assert_eq!(s.read_word(0xe000_ed28, true), Some(0), "BFSR hidden");
        assert_eq!(s.read_word(0xe000_ed2c, true), Some(0), "HFSR hidden");
        s.swap_bank();
        s.aircr_s = aircr::BFHFNMINS;
        assert!(!s.targets_secure(Exception::BUS_FAULT, true));
        assert!(!s.targets_secure(Exception::HARD_FAULT, false));
        assert!(s.targets_secure(Exception::HARD_FAULT, true));
        assert_eq!(s.priority_for(Exception::HARD_FAULT, true, true), -3);
        s.swap_bank();
        assert_eq!(s.read_word(0xe000_ed28, true), Some(fsr::BF_PRECISERR));
        assert_eq!(s.read_word(0xe000_ed2c, true), Some(fsr::HF_FORCED));
        s.swap_bank();
    });
}

#[test]
fn a_systick_alias_load_samples_both_clocks_and_clears_only_the_selected_flag() {
    let h = Harness::m33();
    h.set_word(S_PARK, 0xe7fe_680a); // LDR r2,[r1]; B .
    h.go(S_PARK);
    h.cpu.set_reg(1, 0xe002_e010); // Non-secure SYST_CSR
    h.cpu.with_sys(|sys| {
        sys.syst_rvr = 99;
        sys.syst_cvr = 2;
        sys.syst_csr = 5;
        sys.bank.syst_rvr = 99;
        sys.bank.syst_cvr = 2;
        sys.bank.syst_csr = 5;
    });
    assert_eq!(h.cpu.step(), 2);
    assert_eq!(h.cpu.reg(2), 5 | (1 << 16));
    h.cpu.with_sys(|sys| {
        assert_eq!(sys.syst_cvr, 0);
        assert_eq!(sys.bank.syst_cvr, 0);
        assert_eq!(sys.syst_csr, 5 | (1 << 16));
        assert_eq!(sys.bank.syst_csr, 5);
    });
}

#[test]
fn each_state_has_its_own_systick() {
    let h = Harness::m33();
    h.cpu.with_sys(|s| {
        s.bank.syst_rvr = 5;
        s.bank.syst_csr = 0b011;
    });
    h.go(S_PARK);
    for _ in 0..8 {
        h.cpu.step();
        if h.cpu.non_secure() {
            break;
        }
    }
    assert!(
        h.cpu.non_secure(),
        "the Non-secure SysTick preempted Secure code"
    );
    assert_eq!(h.ipsr(), 15);
    assert_eq!(h.cpu.pc(), NS_HANDLER);
}

// ---------------------------------------------------------------------------
// Snapshots
// ---------------------------------------------------------------------------

#[test]
fn sevonpend_checks_the_other_systick_even_with_no_new_inputs() {
    use super::sys::scr::SEVONPEND;

    for armed_ns in [false, true] {
        let h = Harness::m33();
        h.go(S_PARK);
        h.cpu.with_state(|s| {
            s.event = false;
            if armed_ns {
                s.sys.bank.scr |= SEVONPEND;
            } else {
                s.sys.scr |= SEVONPEND;
            }
            // S_PARK is a three-cycle branch. The Non-secure SysTick
            // wraps on the second one, before it can preempt the third.
            s.sys.bank.syst_rvr = 99;
            s.sys.bank.syst_cvr = 6;
            s.sys.bank.syst_csr = 0b111;
        });
        assert_eq!(h.cpu.run(6), 6);
        h.cpu.with_state(|s| {
            assert_ne!(s.sys.ns_pending & (1 << Exception::SYSTICK.0), 0);
            assert_eq!(s.event, armed_ns);
        });
    }
}

#[test]
fn sevonpend_is_decided_by_the_scr_of_the_state_an_interrupt_targets() {
    // `SCR.SEVONPEND` is banked, and each copy covers the interrupts
    // assigned to its own security state (DDI 0553A.k D1.2 `SCR`). IRQ0 and
    // IRQ3 target Non-secure state, IRQ1 and IRQ2 Secure. The core is in
    // Secure state, so `sys.scr` is the Secure copy and `sys.bank.scr` the
    // Non-secure one.
    const SEVONPEND: u32 = 1 << 4;
    let h = Harness::m33();
    h.ppb_write(0xe000_e380, 0b1001); // NVIC_ITNS0
    let event = |h: &Harness| h.cpu.with_state(|s| s.event);
    let clear = |h: &Harness| h.cpu.with_state(|s| s.event = false);

    // Only the Non-secure SCR has it.
    h.cpu.with_state(|s| s.sys.bank.scr |= SEVONPEND);
    clear(&h);
    h.cpu.pend_irq(1);
    assert!(!event(&h), "a Secure interrupt: SCR_S.SEVONPEND is clear");
    h.cpu.pend_irq(0);
    assert!(event(&h), "a Non-secure interrupt: SCR_NS.SEVONPEND is set");

    // Only the Secure SCR has it.
    h.cpu.with_state(|s| {
        s.sys.bank.scr &= !SEVONPEND;
        s.sys.scr |= SEVONPEND;
    });
    clear(&h);
    h.cpu.pend_irq(3);
    assert!(
        !event(&h),
        "a Non-secure interrupt: SCR_NS.SEVONPEND is clear"
    );
    h.cpu.pend_irq(2);
    assert!(event(&h), "a Secure interrupt: SCR_S.SEVONPEND is set");

    // And through an input the step pends, waking a `WFE` sleeper whose own
    // state's SCR does not have the bit: the Non-secure copy covers a
    // Non-secure interrupt whatever state the core sleeps in.
    let h = Harness::m33();
    h.ppb_write(0xe000_e380, 0b1001);
    h.cpu.with_state(|s| {
        s.sys.bank.scr |= SEVONPEND;
        s.event = false;
        s.asleep = true;
        s.wfe = true;
    });
    h.cpu.set_irq(1, true); // Secure: no event
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    h.cpu.set_irq(3, true); // Non-secure: an event, and the WFE ends
    h.cpu.step();
    h.cpu.step();
    assert!(!h.cpu.is_asleep());
}

#[test]
fn shcsr_active_bits_are_writable_per_security_state() {
    // DDI 0553A.k D1.2 `SHCSR`: the active bits "allow modification", the
    // banked ones for the selected security state's instance.
    const SHCSR: u32 = 0xe000_ed24;
    let h = Harness::m33();
    h.ppb_write(SHCSR, (1 << 10) | (1 << 7));
    assert!(
        h.cpu
            .with_sys(|s| s.is_active_for(Exception::PEND_SV, true))
    );
    assert!(h.cpu.with_sys(|s| s.is_active_for(Exception::SVCALL, true)));
    assert!(
        !h.cpu
            .with_sys(|s| s.is_active_for(Exception::PEND_SV, false)),
        "the Non-secure instance is untouched"
    );
    assert_eq!(
        h.ppb_read(SHCSR) & ((1 << 10) | (1 << 7)),
        (1 << 10) | (1 << 7)
    );
    h.ppb_write(SHCSR, 1 << 7);
    assert!(
        !h.cpu
            .with_sys(|s| s.is_active_for(Exception::PEND_SV, true))
    );
    assert!(h.cpu.with_sys(|s| s.is_active_for(Exception::SVCALL, true)));
    // `HARDFAULTACT` and `NMIACT` ignore a write of one.
    h.ppb_write(SHCSR, (1 << 2) | (1 << 5));
    assert!(!h.cpu.with_sys(|s| s.is_active(Exception::NMI)));
    assert!(
        !h.cpu
            .with_sys(|s| s.is_active_for(Exception::HARD_FAULT, true))
    );
}

fn snapshot(cpu: &ArmV7m) -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("cpu", super::CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer
            .chunk("cpu", super::CLASS.name, super::CLASS.version)
            .unwrap();
        Device::save(cpu, &mut chunk).unwrap();
    }
    writer.to_vec().unwrap()
}

fn restore(cpu: &ArmV7m, bytes: &[u8]) {
    let reader = StateReader::new(bytes).unwrap();
    let migrations = Migrations::new();
    let chunk = reader
        .load("cpu", super::CLASS.name, super::CLASS.version, &migrations)
        .unwrap();
    Device::load(cpu, &mut chunk.reader()).unwrap();
}

#[test]
fn both_states_round_trip_through_a_snapshot() {
    let h = Harness::m33();
    h.ppb_write(0xe000_e380, 0xf0);
    h.ppb_write(0xe000_ed0c, 0x05fa_0000 | aircr::BFHFNMINS);
    h.cpu.with_sys(|s| {
        s.sfsr = sfsr::AUVIOL;
        s.sfar = 0x1234;
        s.bank.mpu_rbar[3] = 0x4000;
        s.bank.syst_rvr = 99;
        s.ns_priority[14] = 0xe0;
        s.ns_pending = 1 << 14;
        s.nsacr = 0;
    });
    h.cpu.with_state(|s| {
        s.other.psplim = 0x5000;
        s.other.basepri = 0x20;
    });
    // Mid-call: Non-secure, with the Secure registers in the bank.
    h.go(S_CALL_NS);
    h.cpu.step();
    h.cpu.step();
    assert!(h.cpu.non_secure());
    let bytes = snapshot(&h.cpu);
    let other = Harness::m33();
    restore(&other.cpu, &bytes);
    assert_eq!(snapshot(&other.cpu), bytes, "identical after a round trip");
    assert!(other.cpu.non_secure());
    assert_eq!(other.cpu.regs(), h.cpu.regs());
    let pick = |c: &ArmV7m| {
        c.with_state(|s| {
            (
                s.other,
                s.sys.bank.clone(),
                s.sys.itns,
                s.sys.sfsr,
                s.sys.sfar,
            )
        })
    };
    assert_eq!(pick(&other.cpu), pick(&h.cpu));
    // And it runs on: the function returns to the Secure caller.
    for (addr, bytes) in [
        (MSP_S - 8, h.word(MSP_S - 8)),
        (MSP_S - 4, h.word(MSP_S - 4)),
    ] {
        other.set_word(addr, bytes);
    }
    let regs = other.run(8);
    assert!(!other.cpu.non_secure());
    assert_eq!(regs.r[7], 0x55);
}

// ---------------------------------------------------------------------------
// Floating point
// ---------------------------------------------------------------------------

#[cfg(feature = "cpu-arm-v7m-fp")]
mod fp {
    use super::*;
    use crate::v7m::sys::fpccr;
    use crate::v7m::tz::fpccr_s;

    fn m33f() -> Harness {
        let h = Harness::new(Config::CORTEX_M33F);
        h.cpu.with_sys(|s| {
            s.cpacr = 0xf << 20;
            s.bank.cpacr = 0xf << 20;
        });
        h
    }

    #[test]
    fn nsacr_keeps_non_secure_code_off_the_fpu() {
        let h = m33f();
        h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
        h.go_ns(NS_FP);
        h.run(4);
        assert_eq!(h.ipsr(), 6);
        assert!(
            !h.cpu.non_secure(),
            "NOCP for NSACR is the Secure UsageFault"
        );
        assert_ne!(h.cpu.with_sys(|s| s.cfsr) & fsr::UF_NOCP, 0);
        assert_eq!(h.cpu.with_sys(|s| s.bank.cfsr), 0);

        let h = m33f();
        h.ppb_write(0xe000_ed8c, 0xc00);
        h.go_ns(NS_FP);
        let mut regs = h.cpu.regs();
        regs.r[1] = 0x4040_0000;
        regs.r[14] = NS_PARK | 1;
        h.cpu.set_regs(regs);
        h.run(4);
        assert_eq!(h.ipsr(), 0);
        assert_eq!(h.cpu.with_state(|s| s.fp.s(1)), 0x4040_0000);
        assert_eq!(
            h.cpu.regs().control & 0b1100,
            control::FPCA,
            "FPCA, not SFPA"
        );
        assert_eq!(h.cpu.with_sys(|s| s.fpccr) & fpccr_s::S, 0);
    }

    #[test]
    fn cppwr_takes_a_coprocessor_away() {
        let h = m33f();
        h.ppb_write(0xe000_ed8c, 0xc00);
        h.ppb_write(0xe000_e00c, 0b11 << 20);
        h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
        h.go_ns(NS_FP);
        h.run(4);
        assert_eq!(h.ipsr(), 6);
        assert!(!h.cpu.non_secure(), "SUS sends the fault to Secure state");
        // And Non-secure state cannot clear what SUS covers.
        h.cpu.with_sys(|s| {
            s.swap_bank();
            assert_eq!(s.read_word(0xe000_e00c, true), Some(0));
            assert!(s.write_word(0xe000_e00c, 0));
            s.swap_bank();
            assert_eq!(s.cppwr, 0b11 << 20);
        });
    }

    #[test]
    fn secure_fp_state_is_marked_and_survives_a_call_out() {
        let h = m33f();
        h.ppb_write(0xe000_ed8c, 0xc00);
        h.go(S_FP_CALL);
        let mut regs = h.cpu.regs();
        regs.r[1] = 0x3f80_0000;
        h.cpu.set_regs(regs);
        h.cpu.step();
        assert_eq!(
            h.cpu.regs().control & 0b1100,
            0b1100,
            "FPCA and SFPA after a Secure FP instruction"
        );
        assert_ne!(h.cpu.with_sys(|s| s.fpccr) & fpccr_s::S, 0);
        h.cpu.step(); // vmov s16
        h.cpu.step(); // ldr
        h.cpu.step(); // blxns
        assert!(h.cpu.non_secure());
        assert_eq!(
            h.cpu.regs().control & (1 << 3),
            0,
            "SFPA cleared on the way out"
        );
        assert_ne!(
            h.word(MSP_S - 4) & (1 << 20),
            0,
            "and kept in the saved PSR"
        );
        h.run(6);
        assert!(!h.cpu.non_secure());
        assert_eq!(h.cpu.regs().control & 0b1100, 0b1100, "SFPA restored");
    }

    #[test]
    fn vlstm_reserves_and_vlldm_releases() {
        let h = m33f();
        h.go(S_VLSTM);
        let mut regs = h.cpu.regs();
        regs.r[1] = 0x4000_0000;
        regs.r[2] = 0x6100;
        h.cpu.set_regs(regs);
        h.cpu.step(); // vmov
        h.cpu.step(); // vlstm
        let (word, fpcar) = h.cpu.with_sys(|s| (s.fpccr, s.fpcar));
        assert_ne!(word & fpccr::LSPACT, 0, "lazily: reserved, not written");
        assert_ne!(word & fpccr_s::S, 0);
        assert_eq!(fpcar, 0x6100);
        assert_eq!(h.cpu.regs().control & control::FPCA, 0);
        assert_eq!(h.word(0x6100), 0);
        h.cpu.step(); // vlldm
        assert_eq!(h.cpu.with_sys(|s| s.fpccr) & fpccr::LSPACT, 0);
        assert_ne!(h.cpu.regs().control & control::FPCA, 0);
        assert_eq!(h.cpu.with_state(|s| s.fp.s(0)), 0x4000_0000);

        // With lazy preservation off the registers are written at once.
        let h = m33f();
        h.cpu.with_sys(|s| s.fpccr &= !fpccr::LSPEN);
        h.go(S_VLSTM);
        let mut regs = h.cpu.regs();
        regs.r[1] = 0x4000_0000;
        regs.r[2] = 0x6100;
        h.cpu.set_regs(regs);
        h.cpu.step();
        h.cpu.step();
        assert_eq!(h.word(0x6100), 0x4000_0000);
    }

    #[test]
    fn vlstm_with_a_push_still_owed_is_lserr() {
        let h = m33f();
        h.enable_secure_fault();
        h.go(S_VLSTM);
        let mut regs = h.cpu.regs();
        regs.r[2] = 0x6100;
        h.cpu.set_regs(regs);
        h.cpu.step(); // vmov: FPCA and SFPA
        h.cpu.with_sys(|s| s.fpccr |= fpccr::LSPACT);
        h.cpu.step(); // vlstm
        assert_eq!(h.sfsr(), sfsr::LSERR);
        assert_eq!(h.ipsr(), 7);
    }

    #[test]
    fn a_lazy_push_into_secure_memory_for_non_secure_state_is_lsperr() {
        let h = m33f();
        h.enable_secure_fault();
        h.ppb_write(0xe000_ed8c, 0xc00);
        // A Non-secure frame reserved at a Secure address.
        h.cpu.with_sys(|s| {
            s.bank.fpccr |= fpccr::LSPACT;
            s.bank.fpcar = 0x6200;
            s.fpccr &= !fpccr_s::S;
        });
        h.go(S_VLSTM);
        h.cpu.step(); // vmov, in Secure state, owes the Non-secure push
        assert_eq!(h.sfsr(), sfsr::LSPERR | sfsr::SFARVALID);
        assert_eq!(h.cpu.with_sys(|s| s.sfar), 0x6200);
        assert_eq!(h.ipsr(), 7);
        assert_eq!(h.word(0x6200), 0, "nothing was written");
    }

    #[test]
    fn a_secure_fp_context_is_stacked_whole_with_ts() {
        let h = m33f();
        h.cpu.with_sys(|s| {
            s.fpccr |= fpccr_s::TS;
            s.fpccr &= !fpccr::LSPEN;
        });
        h.go(S_FP_CALL);
        let mut regs = h.cpu.regs();
        regs.r[1] = 0x3f80_0000;
        h.cpu.set_regs(regs);
        h.cpu.step();
        h.cpu.step();
        h.ppb_write(0xe000_e100, 1 << 4);
        h.cpu.pend_irq(4);
        h.cpu.step();
        // 0xA8 bytes: the basic frame, S0-S15 and FPSCR, then S16-S31.
        let frame = MSP_S - 0xa8;
        assert_eq!(h.cpu.regs().r[13], frame);
        assert_eq!(h.word(frame + 0x20), 0x3f80_0000, "S0");
        assert_eq!(h.word(frame + 0x68), 0x3f80_0000, "S16");
        assert_eq!(
            h.cpu.with_state(|s| s.fp.s(16)),
            0,
            "and the registers are cleared"
        );
        assert_ne!(h.word(frame + 0x1c) & (1 << 20), 0, "RETPSR.SFPA");
        h.cpu.step();
        h.cpu.step();
        assert_eq!(h.cpu.regs().r[13], MSP_S);
        assert_eq!(h.cpu.with_state(|s| s.fp.s(16)), 0x3f80_0000);
    }
}

/// The access observer (`core::exec::observe`): the frames the Security
/// Extension adds are data accesses like any other, in either state.
mod watch {
    use rsemu_core::exec::ExitingCore;
    use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch};

    use super::*;

    fn watch_all(h: &Harness) -> Arc<AccessLog> {
        let log = Arc::new(AccessLog::new());
        assert!(
            h.cpu
                .set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone())))
        );
        log
    }

    #[test]
    fn the_secure_frame_and_its_callee_registers_are_reported() {
        let h = Harness::m33();
        h.go(S_SPIN);
        h.run(8);
        // Interrupt 3 targets Non-secure state.
        h.ppb_write(0xe000_e380, 1 << 3);
        h.ppb_write(0xe000_e100, 1 << 3);
        let log = watch_all(&h);
        h.cpu.pend_irq(3);
        let interrupted = h.cpu.pc();
        h.cpu.step();
        assert!(h.cpu.non_secure());
        // On the Secure stack: the frame, and under it the integrity
        // signature and R4-R11. The reserved word between them is not
        // written, so it is not reported.
        let callee = MSP_S - 0x20 - 0x28;
        let mut seen = log.take();
        seen.sort_by_key(|a| a.address());
        assert_eq!(seen.len(), 17, "{seen:?}");
        let slots = (0..18u64).filter(|k| *k != 1);
        for (k, access) in slots.zip(&seen) {
            assert!(access.is_store() && access.width() == 4);
            assert_eq!(access.address(), u64::from(callee) + 4 * k);
            assert_eq!(access.pc(), u64::from(interrupted));
        }
        assert_eq!(seen[0].value(), Some(0xfefa_125b));
        assert_eq!(seen[1].value(), Some(0x4444_4444), "R4");
        // The Non-secure handler's own accesses and the return's unstacking
        // are reported from Non-secure state too.
        h.run(6);
        assert!(!h.cpu.non_secure());
        let seen = log.take();
        let popped = seen
            .iter()
            .filter(|a| !a.is_store() && a.address() >= u64::from(callee))
            .count();
        assert!(popped >= 17, "{seen:?}");
    }

    #[test]
    fn a_non_secure_call_reports_the_return_state_it_pushes() {
        let h = Harness::m33();
        h.go(S_CALL_NS);
        h.cpu.step(); // ldr
        let log = watch_all(&h);
        let blxns = h.cpu.pc();
        h.cpu.step(); // blxns
        assert!(h.cpu.non_secure());
        let seen = log.take();
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert!(
            seen.iter()
                .all(|a| a.is_store() && a.pc() == u64::from(blxns))
        );
        assert_eq!(seen[0].address(), u64::from(MSP_S - 8));
        assert_eq!(seen[0].value(), Some(u64::from((S_CALL_NS + 4) | 1)));
        assert_eq!(seen[1].address(), u64::from(MSP_S - 4));
    }
}

/// Stopping before an access on a part with both security states
/// (`core::exec::observe`, "Stopping before an access"): every scenario
/// above that moves between the states, run with each refusable access of
/// each instruction refused in turn — the first, then with that one let
/// through the second, and so on until the instruction completes — ends
/// exactly where it ends on a core nobody watches: the registers, the
/// cycles and memory. That is what makes a `BLXNS`, a function return, an
/// exception return, a `VLSTM` or a `VLLDM` refused at any of its accesses
/// something that can be run again.
mod before {
    use rsemu_core::exec::observe::{
        AccessKinds, AccessObserver, AccessWatch, MemAccess, PendingAccess, Verdict, WatchSet,
    };
    use rsemu_core::exec::{ExitReason, ExitingCore};

    use ::core::sync::atomic::AtomicU32;
    use ::core::sync::atomic::Ordering::Relaxed;

    use super::*;

    /// Lets the first `allow` refusable accesses it is offered through and
    /// refuses the next, and counts what it refused and what it was
    /// offered as unrefusable.
    #[derive(Debug, Default)]
    struct Never {
        allow: AtomicU32,
        offered: AtomicU32,
        refused: AtomicU32,
        unrefusable: AtomicU32,
    }

    impl AccessObserver for Never {
        fn access(&self, _: &MemAccess) -> Verdict {
            Verdict::Continue
        }
        fn before(&self, access: &PendingAccess) -> Verdict {
            if !access.can_refuse() {
                self.unrefusable.fetch_add(1, Relaxed);
                return Verdict::Continue;
            }
            if self.offered.fetch_add(1, Relaxed) < self.allow.load(Relaxed) {
                return Verdict::Continue;
            }
            self.refused.fetch_add(1, Relaxed);
            Verdict::Stop
        }
    }

    /// Everything a guest could tell the two runs apart by.
    fn outcome(h: &Harness) -> (Regs, u64, bool, Vec<u8>, [u32; 4]) {
        let ram = (0..0x8000).map(|at| h.ram.read_u8(at).unwrap()).collect();
        let sys = h.cpu.with_sys(|s| [s.cfsr, s.sfsr, s.fpccr, s.bank.fpccr]);
        (h.cpu.regs(), h.cpu.cycles(), h.cpu.non_secure(), ram, sys)
    }

    /// Run `steps` steps of the scenario `build` builds, plainly and with
    /// every access of every step refused in turn, and check the two agree. `during` is
    /// called on both before step `at`. Returns what was refused and what
    /// was offered as unrefusable.
    fn agree(
        name: &str,
        build: &dyn Fn() -> Harness,
        steps: u32,
        at: u32,
        during: &dyn Fn(&Harness),
    ) -> (u32, u32) {
        let plain = build();
        let gated = build();
        let never = Arc::new(Never::default());
        let watch = AccessWatch::new(WatchSet::new(), never.clone())
            .with_before_set(WatchSet::everything(AccessKinds::ALL));
        assert!(gated.cpu.set_access_watch(Some(watch)));
        for step in 0..steps {
            if step == at {
                during(&plain);
                during(&gated);
            }
            let used = plain.cpu.step();
            let before = (gated.cpu.pc(), gated.cpu.cycles());
            let mut allow = 0;
            let got = loop {
                never.allow.store(allow, Relaxed);
                never.offered.store(0, Relaxed);
                let (got, exit) = gated.cpu.step_to_exit();
                let Some(refusal) = exit else {
                    break got;
                };
                assert_eq!(refusal.reason, ExitReason::WATCH_BEFORE, "{name}");
                assert_eq!(got, 0, "{name}: a refusal costs nothing");
                assert_eq!(
                    (gated.cpu.pc(), gated.cpu.cycles()),
                    before,
                    "{name}: step {step}, refused at {:#x}",
                    refusal.address
                );
                allow += 1;
                assert!(allow < 64, "{name}: step {step} never completes");
            };
            assert_eq!(got, used, "{name}: step {step}");
            assert_eq!(outcome(&gated), outcome(&plain), "{name}: step {step}");
        }
        // And the pass lets a whole instruction through, whatever it does.
        never.allow.store(0, Relaxed);
        assert!(gated.cpu.set_access_pass(true));
        let (used, exit) = gated.cpu.step_to_exit();
        assert_eq!((used, exit), (plain.cpu.step(), None), "{name}");
        assert_eq!(outcome(&gated), outcome(&plain), "{name}: passed");
        (never.refused.load(Relaxed), never.unrefusable.load(Relaxed))
    }

    #[test]
    fn a_refused_access_between_the_states_leaves_nothing_behind() {
        let nothing = |_: &Harness| {};
        let irq3 = |h: &Harness| {
            // Interrupt 3 targets Non-secure state.
            h.ppb_write(0xe000_e380, 1 << 3);
            h.ppb_write(0xe000_e100, 1 << 3);
            h.cpu.pend_irq(3);
        };
        // `BLXNS` pushing the return state and `FNC_RETURN` popping it.
        let (refused, _) = agree(
            "blxns",
            &|| {
                let h = Harness::m33();
                h.go(S_CALL_NS);
                h
            },
            10,
            u32::MAX,
            &nothing,
        );
        assert!(refused >= 5, "a load, two pushes and two pops: {refused}");
        // A gateway call from Non-secure state and `BXNS` back.
        agree(
            "gateway",
            &|| {
                let h = Harness::m33();
                h.go_ns(NS_CALL_GATEWAY);
                h
            },
            10,
            u32::MAX,
            &nothing,
        );
        // An `SVC` in Non-secure state and its return.
        let (refused, frames) = agree(
            "svc",
            &|| {
                let h = Harness::m33();
                h.go_ns(NS_SVC_CALL);
                h
            },
            8,
            u32::MAX,
            &nothing,
        );
        assert!(refused >= 8, "the frame its return pops: {refused}");
        assert!(frames >= 8, "the frame its entry pushes: {frames}");
        // A Non-secure interrupt over Secure code: the Secure frame with
        // its integrity signature and callee registers, pushed unrefusably
        // and popped — refusably — by the return.
        let (refused, frames) = agree(
            "interrupt",
            &|| {
                let h = Harness::m33();
                h.set_word(NS_VECTORS + 4 * 19, NS_IRQ_PLAIN | 1);
                h.go(S_SPIN);
                h
            },
            16,
            6,
            &irq3,
        );
        assert!(
            refused >= 17,
            "signature, callee registers, frame: {refused}"
        );
        assert!(frames >= 17, "{frames}");
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn a_refused_floating_point_access_between_the_states_leaves_nothing_behind() {
        let m33f = || {
            let h = Harness::new(Config::CORTEX_M33F);
            h.cpu.with_sys(|s| {
                s.cpacr = 0xf << 20;
                s.bank.cpacr = 0xf << 20;
            });
            h.ppb_write(0xe000_ed8c, 0xc00);
            h
        };
        let nothing = |_: &Harness| {};
        // A Secure floating-point context across a call out and back.
        agree(
            "fp call",
            &|| {
                let h = m33f();
                h.go(S_FP_CALL);
                let mut regs = h.cpu.regs();
                regs.r[1] = 0x3f80_0000;
                h.cpu.set_regs(regs);
                h
            },
            14,
            u32::MAX,
            &nothing,
        );
        // `VLSTM` and `VLLDM`, lazily and with the registers written at
        // once.
        for lazy in [true, false] {
            let (refused, _) = agree(
                "vlstm",
                &|| {
                    let h = m33f();
                    if !lazy {
                        h.cpu
                            .with_sys(|s| s.fpccr &= !crate::v7m::sys::fpccr::LSPEN);
                    }
                    h.go(S_VLSTM);
                    let mut regs = h.cpu.regs();
                    regs.r[1] = 0x4000_0000;
                    regs.r[2] = 0x6100;
                    h.cpu.set_regs(regs);
                    h
                },
                6,
                u32::MAX,
                &nothing,
            );
            assert_eq!(refused >= 34, !lazy, "lazy {lazy}: {refused}");
        }
        // The whole Secure context, `S16`-`S31` included, pushed by an
        // interrupt and popped by its return.
        agree(
            "ts frame",
            &|| {
                let h = m33f();
                h.cpu.with_sys(|s| {
                    s.fpccr |= crate::v7m::tz::fpccr_s::TS;
                    s.fpccr &= !crate::v7m::sys::fpccr::LSPEN;
                });
                h.go(S_FP_CALL);
                let mut regs = h.cpu.regs();
                regs.r[1] = 0x3f80_0000;
                h.cpu.set_regs(regs);
                h
            },
            8,
            2,
            &|h: &Harness| {
                h.ppb_write(0xe000_e100, 1 << 4);
                h.cpu.pend_irq(4);
            },
        );
        // A lazily reserved Secure context a Non-secure handler's first
        // floating-point instruction has to push.
        agree(
            "lazy",
            &|| {
                let h = m33f();
                h.go(S_FP_CALL);
                let mut regs = h.cpu.regs();
                regs.r[1] = 0x3f80_0000;
                h.cpu.set_regs(regs);
                h
            },
            12,
            2,
            &|h: &Harness| {
                h.ppb_write(0xe000_e100, 1 << 4);
                h.cpu.pend_irq(4);
            },
        );
    }
}
