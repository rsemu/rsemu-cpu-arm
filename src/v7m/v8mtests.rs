//! Unit tests for the Armv8-M Mainline half of the core (`super::v8m`).
//!
//! Every encoding below was checked against a real assembler
//! (`arm-none-eabi-as -mcpu=cortex-m33 -mcmse`, run as a black box) before it
//! was written down; every expected behaviour comes from DDI 0553 as
//! `super::v8m` states it.

use alloc::format;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::device::{Device, ResetKind};
use crate::core::props::{Props, Value};
use crate::core::space::{AddressSpace, RamStore, Region, UnassignedPolicy};
use crate::core::state::{MachineShape, Migrations, StateReader, StateWriter};

use super::isa::{decode, is_32bit};
use super::sys::{Access, Exception, ccr, control, exc_return, fsr, shcsr};
use super::v8m::{CPUID_CORTEX_M33, CPUID_CORTEX_M35P, decode_exc_return};
use super::{ArmV7m, Config, Security};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const ENTRY: u32 = 0x200;
const HANDLER: u32 = 0x300;
const STACK: u32 = 0x1000;
const RAM: u64 = 0x4000;

/// `B .`
const PARK: u16 = 0xe7fe;
/// `SVC #0`
const SVC: u16 = 0xdf00;
/// `BX lr`
const BX_LR: u16 = 0x4770;

struct Harness {
    cpu: Arc<ArmV7m>,
    ram: Arc<RamStore>,
}

impl Harness {
    fn new(cfg: Config, code: &[u16]) -> Harness {
        let ram = Arc::new(RamStore::new(RAM));
        ram.write_at(0, &STACK.to_le_bytes()).unwrap();
        ram.write_at(4, &(ENTRY | 1).to_le_bytes()).unwrap();
        ram.write_at(u64::from(HANDLER), &PARK.to_le_bytes())
            .unwrap();
        for n in 2..48u64 {
            ram.write_at(n * 4, &(HANDLER | 1).to_le_bytes()).unwrap();
        }
        for (i, half) in code.iter().enumerate() {
            ram.write_at(u64::from(ENTRY) + (i as u64) * 2, &half.to_le_bytes())
                .unwrap();
        }
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .unwrap();
        let cpu = Arc::new(ArmV7m::new(cfg));
        cpu.attach_space(Arc::new(space));
        cpu.step();
        Harness { cpu, ram }
    }

    fn m33(code: &[u16]) -> Harness {
        Harness::new(Config::CORTEX_M33, code)
    }

    fn handler(&self, code: &[u16]) {
        for (i, half) in code.iter().enumerate() {
            self.ram
                .write_at(u64::from(HANDLER) + (i as u64) * 2, &half.to_le_bytes())
                .unwrap();
        }
    }

    fn enable_faults(&self) {
        self.cpu.with_sys(|s| {
            s.shcsr |= shcsr::USGFAULTENA | shcsr::MEMFAULTENA | shcsr::BUSFAULTENA;
        });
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

    /// Write a system-block register the way a debugger would.
    fn ppb_write(&self, addr: u32, value: u32) {
        assert!(self.cpu.with_sys(|s| s.write_word(addr, value)));
    }

    fn ppb_read(&self, addr: u32) -> u32 {
        self.cpu.with_sys(|s| s.read_word(addr, true).unwrap())
    }

    fn cfsr(&self) -> u32 {
        self.cpu.with_sys(|s| s.cfsr)
    }

    fn steps(&self, n: usize) {
        for _ in 0..n {
            self.cpu.step();
        }
    }
}

/// Split a thirty-two-bit encoding into the two halfwords a fetch sees.
const fn wide(encoding: u32) -> [u16; 2] {
    [(encoding >> 16) as u16, encoding as u16]
}

fn code(encodings: &[u32]) -> Vec<u16> {
    let mut out = Vec::new();
    for &e in encodings {
        if e > 0xffff {
            out.extend_from_slice(&wide(e));
        } else {
            out.push(e as u16);
        }
    }
    out
}

fn show(encoding: u32) -> alloc::string::String {
    let [a, b] = wide(encoding);
    if encoding <= 0xffff {
        assert!(!is_32bit(encoding as u16));
        format!("{}", decode(encoding as u16, 0))
    } else {
        format!("{}", decode(a, b))
    }
}

// ---------------------------------------------------------------------------
// Decode and disassembly
// ---------------------------------------------------------------------------

/// Every new encoding, as `arm-none-eabi-objdump` lists it.
const LISTING: &[(u32, &str)] = &[
    (0xe8d1_0faf, "LDA r0, [r1]"),
    (0xe8d1_0f8f, "LDAB r0, [r1]"),
    (0xe8d1_0f9f, "LDAH r0, [r1]"),
    (0xe8c1_0faf, "STL r0, [r1]"),
    (0xe8c1_0f8f, "STLB r0, [r1]"),
    (0xe8c1_0f9f, "STLH r0, [r1]"),
    (0xe8d1_0fef, "LDAEX r0, [r1]"),
    (0xe8d1_0fcf, "LDAEXB r0, [r1]"),
    (0xe8d1_0fdf, "LDAEXH r0, [r1]"),
    (0xe8c1_0fe2, "STLEX r2, r0, [r1]"),
    (0xe8c1_0fc2, "STLEXB r2, r0, [r1]"),
    (0xe8c1_0fd2, "STLEXH r2, r0, [r1]"),
    (0xe841_f000, "TT r0, r1"),
    (0xe841_f040, "TTT r0, r1"),
    (0xe841_f080, "TTA r0, r1"),
    (0xe841_f0c0, "TTAT r0, r1"),
    (0xe97f_e97f, "SG"),
    (0x470c, "BXNS r1"),
    (0x478c, "BLXNS r1"),
    (0xf3af_8014, "CSDB"),
    (0xf3bf_8f40, "SSBB"),
    (0xf3bf_8f44, "PSSBB"),
    (0xf380_880a, "MSR MSPLIM, r0"),
    (0xf3ef_800b, "MRS r0, PSPLIM"),
];

#[test]
fn every_new_encoding_disassembles_as_the_assembler_lists_it() {
    for &(encoding, text) in LISTING {
        assert_eq!(show(encoding), text, "{encoding:#010x}");
    }
}

#[test]
fn the_v7m_neighbours_of_the_new_encodings_are_unchanged() {
    // `STREX` and `STREXB` share the first halfword with `TT` and `STLB`;
    // `BX` and `BLX` share theirs with `BXNS` and `BLXNS`.
    assert_eq!(show(0xe841_3200), "STREX r2, r3, [r1, #0]");
    assert_eq!(show(0xe8c1_0f42), "STREXB r2, r0, [r1, #0]");
    assert_eq!(show(0x4708), "BX r1");
    assert_eq!(show(0x4788), "BLX r1");
    assert_eq!(show(0xf3bf_8f4f), "DSB #15");
}

/// The new encodings that are UNDEFINED on ARMv7-M.
const V8M_ONLY: &[u32] = &[
    0xe8d1_0faf,
    0xe8d1_0f8f,
    0xe8d1_0f9f,
    0xe8c1_0faf,
    0xe8c1_0f8f,
    0xe8c1_0f9f,
    0xe8d1_0fef,
    0xe8d1_0fcf,
    0xe8d1_0fdf,
    0xe8c1_0fe2,
    0xe8c1_0fc2,
    0xe8c1_0fd2,
    0xe841_f000,
    0xe841_f040,
    0xe841_f080,
    0xe841_f0c0,
    0xe97f_e97f,
];

#[test]
fn each_new_encoding_is_undefined_on_a_cortex_m4() {
    for &encoding in V8M_ONLY {
        let h = Harness::new(Config::CORTEX_M4, &code(&[encoding]));
        h.enable_faults();
        h.cpu.set_reg(1, 0x800);
        h.cpu.step();
        assert_eq!(
            h.cpu.current_exception(),
            Exception::USAGE_FAULT,
            "{encoding:#010x}"
        );
        assert_eq!(h.cfsr(), fsr::UF_UNDEFINSTR, "{encoding:#010x}");
        assert_eq!(h.word(STACK - 0x20 + 24), ENTRY, "stacked at the encoding");
    }
}

#[test]
fn bxns_is_still_a_bx_on_a_cortex_m4_and_undefined_on_an_m33() {
    let h = Harness::new(Config::CORTEX_M4, &[0x470c]);
    h.cpu.set_reg(1, 0x401);
    h.cpu.step();
    assert_eq!(h.cpu.pc(), 0x400);

    for raw in [0x470c, 0x478c] {
        let h = Harness::m33(&[raw]);
        h.enable_faults();
        h.cpu.set_reg(1, 0x401);
        h.cpu.step();
        assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
        assert_eq!(h.cfsr(), fsr::UF_UNDEFINSTR);
    }
}

#[test]
fn sg_csdb_ssbb_and_pssbb_are_nops_on_an_m33() {
    let h = Harness::m33(&code(&[0xe97f_e97f, 0xf3af_8014, 0xf3bf_8f40, 0xf3bf_8f44]));
    let before = h.cpu.regs();
    h.steps(4);
    assert_eq!(h.cpu.pc(), ENTRY + 16);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.regs().r[..15], before.r[..15]);
}

// ---------------------------------------------------------------------------
// Load-acquire / store-release
// ---------------------------------------------------------------------------

#[test]
fn load_acquire_and_store_release_move_data_at_every_size() {
    // STL r0,[r1] ; LDA r2,[r1] ; STLB r0,[r3] ; LDAB r4,[r3] ; STLH r0,[r5] ; LDAH r6,[r5]
    let h = Harness::m33(&code(&[
        0xe8c1_0faf,
        0xe8d1_2faf,
        0xe8c3_0f8f,
        0xe8d3_4f8f,
        0xe8c5_0f9f,
        0xe8d5_6f9f,
    ]));
    h.cpu.set_reg(0, 0x8765_4321);
    h.cpu.set_reg(1, 0x800);
    h.cpu.set_reg(3, 0x810);
    h.cpu.set_reg(5, 0x820);
    h.set_word(0x810, 0xffff_ffff);
    h.set_word(0x820, 0xffff_ffff);
    h.steps(6);
    assert_eq!(h.word(0x800), 0x8765_4321);
    assert_eq!(h.cpu.reg(2), 0x8765_4321);
    assert_eq!(h.word(0x810), 0xffff_ff21);
    assert_eq!(h.cpu.reg(4), 0x21, "LDAB zero-extends");
    assert_eq!(h.word(0x820), 0xffff_4321);
    assert_eq!(h.cpu.reg(6), 0x4321);
}

#[test]
fn the_exclusive_forms_share_the_local_monitor() {
    // LDAEX r0,[r1] ; STLEX r2,r3,[r1] ; STLEX r4,r3,[r1]
    let h = Harness::m33(&code(&[0xe8d1_0fef, 0xe8c1_3fe2, 0xe8c1_3fe4]));
    h.set_word(0x800, 7);
    h.cpu.set_reg(1, 0x800);
    h.cpu.set_reg(3, 9);
    h.steps(3);
    assert_eq!(h.cpu.reg(0), 7);
    assert_eq!(h.cpu.reg(2), 0, "the first store succeeds");
    assert_eq!(h.cpu.reg(4), 1, "the monitor is clear for the second");
    assert_eq!(h.word(0x800), 9);
}

#[test]
fn an_unaligned_load_acquire_faults_even_without_unalign_trp() {
    let h = Harness::m33(&code(&[0xe8d1_0faf]));
    h.enable_faults();
    h.cpu.set_reg(1, 0x802);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert_eq!(h.cfsr(), fsr::UF_UNALIGNED);
}

// ---------------------------------------------------------------------------
// Stack limits
// ---------------------------------------------------------------------------

#[test]
fn the_stack_limit_registers_round_trip_through_mrs_and_msr() {
    // MSR MSPLIM,r0 ; MSR PSPLIM,r1 ; MRS r2,MSPLIM ; MRS r3,PSPLIM
    let h = Harness::m33(&code(&[0xf380_880a, 0xf381_880b, 0xf3ef_820a, 0xf3ef_830b]));
    h.cpu.set_reg(0, 0x0000_0807);
    h.cpu.set_reg(1, 0x0000_0c0f);
    h.steps(4);
    assert_eq!(h.cpu.reg(2), 0x800, "bits [2:0] are RES0");
    assert_eq!(h.cpu.reg(3), 0xc08);
    assert_eq!(h.cpu.stack_limits(), (0x800, 0xc08));
}

#[test]
fn unprivileged_code_cannot_touch_the_limits_and_ns_aliases_read_zero() {
    // MSR MSPLIM,r0 ; MRS r2,MSPLIM ; MRS r3,MSP_NS ; MSR MSP_NS,r0
    let h = Harness::m33(&code(&[0xf380_880a, 0xf3ef_820a, 0xf3ef_8388, 0xf380_8888]));
    h.cpu.set_stack_limits(0x400, 0);
    let mut regs = h.cpu.regs();
    regs.control = control::NPRIV;
    regs.r[0] = 0x800;
    regs.r[3] = 0xdead;
    h.cpu.set_regs(regs);
    h.steps(4);
    assert_eq!(h.cpu.stack_limits(), (0x400, 0));
    assert_eq!(h.cpu.reg(2), 0);
    assert_eq!(h.cpu.reg(3), 0, "no Security Extension: MSP_NS is RAZ");
    assert_eq!(h.cpu.msp(), STACK, "and WI");
}

#[test]
fn an_sp_write_below_the_limit_faults_and_leaves_sp_alone() {
    // SUB sp, #0x80
    let h = Harness::m33(&[0xb0a0]);
    h.enable_faults();
    h.cpu.set_stack_limits(STACK - 0x40, 0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert_eq!(h.cfsr(), fsr::UF_STKOF);
    assert_eq!(h.cfsr(), 1 << 20, "CFSR bit 20");
    // The frame went where the *old* SP said, and records the faulting
    // instruction.
    assert_eq!(h.cpu.msp(), STACK - 0x20);
    assert_eq!(h.word(STACK - 0x20 + 24), ENTRY);
}

#[test]
fn the_same_write_is_fine_on_a_cortex_m4_or_above_the_limit() {
    let h = Harness::new(Config::CORTEX_M4, &[0xb0a0]);
    h.cpu.step();
    assert_eq!(h.cpu.msp(), STACK - 0x80);

    let h = Harness::m33(&[0xb0a0]);
    h.cpu.set_stack_limits(STACK - 0x80, 0);
    h.cpu.step();
    assert_eq!(h.cpu.msp(), STACK - 0x80, "the limit itself is allowed");
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn a_push_that_would_overflow_writes_nothing() {
    // PUSH {r0-r7, lr}: 36 bytes, with only 32 above the limit — exactly
    // room for the fault's own frame.
    let h = Harness::m33(&[0xb5ff]);
    h.enable_faults();
    h.cpu.set_stack_limits(STACK - 0x20, 0);
    for k in 0..9u32 {
        h.set_word(STACK - 4 - k * 4, 0x5e5e_0000 + k);
    }
    for r in 0..8u8 {
        h.cpu.set_reg(r, 0xa0 + u32::from(r));
    }
    h.cpu.step();
    assert_eq!(h.cfsr(), fsr::UF_STKOF);
    assert_eq!(h.cpu.msp(), STACK - 0x20, "the fault frame, nothing else");
    // The word below the limit the PUSH would have written is untouched.
    assert_eq!(h.word(STACK - 36), 0x5e5e_0008);
    assert_eq!(h.word(STACK - 0x20 + 24), ENTRY);
}

#[test]
fn msr_msp_is_not_checked_against_the_limit() {
    // MSR MSP, r0
    let h = Harness::m33(&wide(0xf380_8808));
    h.cpu.set_stack_limits(0x800, 0);
    h.cpu.set_reg(0, 0x400);
    h.cpu.step();
    assert_eq!(h.cpu.msp(), 0x400);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn exception_entry_across_the_limit_stops_sp_at_it_and_pends_stkof() {
    let h = Harness::m33(&[SVC]);
    h.enable_faults();
    h.cpu.set_stack_limits(STACK - 0x10, 0);
    for k in 0..8u32 {
        h.set_word(STACK - 0x20 + k * 4, 0x5e5e_0000 + k);
    }
    h.cpu.set_reg(12, 0xc12);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert_eq!(h.cpu.msp(), STACK - 0x10, "SP is left at the limit");
    assert_eq!(h.cfsr(), fsr::UF_STKOF);
    assert!(h.cpu.with_sys(|s| s.is_pending(Exception::USAGE_FAULT)));
    // Below the limit: untouched. At and above it: the top half of the
    // frame, `R12`, `LR`, the return address and `xPSR`.
    for k in 0..4u32 {
        assert_eq!(h.word(STACK - 0x20 + k * 4), 0x5e5e_0000 + k);
    }
    assert_eq!(h.word(STACK - 0x10), 0xc12);
    assert_eq!(h.word(STACK - 0x08), ENTRY + 2);
}

#[test]
fn stkofhfnmign_ignores_the_limit_at_negative_priority() {
    let h = Harness::m33(&[0xb0a0, 0xb0a0]);
    h.cpu.set_stack_limits(STACK - 0x40, 0);
    h.ppb_write(0xe000_ed14, ccr::STKOFHFNMIGN);
    let mut regs = h.cpu.regs();
    regs.faultmask = true;
    h.cpu.set_regs(regs);
    h.cpu.step();
    assert_eq!(h.cpu.msp(), STACK - 0x80);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn a_locked_up_v8m_core_reads_its_pc_as_the_xn_lockup_address() {
    // `UDF #0` with its HardFault handler pointed back at it: the second
    // fault cannot preempt HardFault and the core locks up. "The PC reads as
    // 0xEFFFFFFE. This is an XN address" (DDI 0553A.d B3.30, RMBTM) — not
    // ARMv7-M's 0xFFFFFFFE, which `tests.rs` holds a Cortex-M4 to.
    let h = Harness::m33(&[0xde00]);
    h.set_word(3 * 4, ENTRY | 1);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    h.cpu.step();
    assert!(h.cpu.is_locked_up());
    assert_eq!(h.cpu.pc(), 0xefff_fffe);
}

// ---------------------------------------------------------------------------
// EXC_RETURN
// ---------------------------------------------------------------------------

#[test]
fn exception_entry_puts_the_v8m_exc_return_in_lr() {
    // From Thread mode on the main stack.
    let h = Harness::m33(&[SVC]);
    h.cpu.step();
    assert_eq!(h.cpu.reg(14), 0xffff_ffb8);

    // From Thread mode on the process stack — FreeRTOS `ARM_CM33_NTZ`'s
    // initial value.
    let h = Harness::m33(&[SVC]);
    let mut regs = h.cpu.regs();
    regs.control = control::SPSEL;
    regs.psp = 0xc00;
    h.cpu.set_regs(regs);
    h.cpu.step();
    assert_eq!(h.cpu.reg(14), 0xffff_ffbc);
    assert_eq!(h.cpu.reg(14), exc_return::V8_THREAD_PSP);

    // From Handler mode: an `SVC` inside the SVCall handler escalates to
    // HardFault, taken from Handler mode.
    let h = Harness::m33(&[SVC]);
    h.handler(&[SVC]);
    h.steps(2);
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_eq!(h.cpu.reg(14), 0xffff_ffb0);
}

#[test]
fn a_v8m_exc_return_brings_the_process_stack_back() {
    let h = Harness::m33(&[SVC, 0x2009]);
    h.handler(&[BX_LR]);
    let mut regs = h.cpu.regs();
    regs.control = control::SPSEL;
    regs.psp = 0xc00;
    h.cpu.set_regs(regs);
    h.steps(3);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.psp(), 0xc00);
    assert_eq!(h.cpu.msp(), STACK);
    assert_eq!(h.cpu.reg(0), 9);
}

#[test]
fn a_v7m_exc_return_is_invpc_on_an_m33() {
    // `BX r0` with r0 = 0xFFFFFFFD: `S` and `ES` set, which a core with one
    // security state never produces.
    let h = Harness::m33(&[SVC]);
    h.handler(&[0x4700]);
    h.enable_faults();
    h.cpu.set_reg(0, 0xffff_fffd);
    h.steps(2);
    assert_ne!(h.cfsr() & fsr::UF_INVPC, 0);
}

#[test]
fn the_exc_return_decoder_takes_exactly_the_legal_values() {
    for (value, handler, psp, fp) in [
        (0xffff_ffb0, true, false, false),
        (0xffff_ffb8, false, false, false),
        (0xffff_ffbc, false, true, false),
        (0xffff_ffa0, true, false, true),
        (0xffff_ffa8, false, false, true),
        (0xffff_ffac, false, true, true),
    ] {
        let r = decode_exc_return(value, false).unwrap();
        assert_eq!((r.to_handler, r.use_psp, r.fp_frame), (handler, psp, fp));
    }
    for bad in [
        0xffff_fffd, // S and ES
        0xffff_ff9c, // DCRS clear
        0xffff_ffbd, // ES
        0xffff_ffbe, // bit 1
        0xffff_ffb4, // Handler mode on the process stack
        0xfeff_ffbc, // not the 0xFF prefix
        0xffff_7fbc, // a RES1 bit clear
    ] {
        assert!(decode_exc_return(bad, false).is_none(), "{bad:#x}");
    }
}

// A part with the Security Extension that stays in Secure state (what the
// ST33K1M5 secure element's Cortex-M35P runs its OS in): every exception is
// taken from and to Secure state, so S and ES are set in EXC_RETURN.

fn secure_m35p(code: &[u16]) -> Harness {
    Harness::new(
        Config::CORTEX_M35P.with_security(Security::SecureOnly),
        code,
    )
}

#[test]
fn a_secure_exception_entry_sets_s_and_es() {
    // Thread mode, main stack.
    let h = secure_m35p(&[SVC]);
    h.cpu.step();
    assert_eq!(h.cpu.reg(14), 0xffff_fff9);

    // Thread mode, process stack: the value Secure-state firmware returns
    // through, and seeds task frames with.
    let h = secure_m35p(&[SVC]);
    let mut regs = h.cpu.regs();
    regs.control = control::SPSEL;
    regs.psp = 0xc00;
    h.cpu.set_regs(regs);
    h.cpu.step();
    assert_eq!(h.cpu.reg(14), 0xffff_fffd);

    // Handler mode (SVC in the SVCall handler escalates to HardFault).
    let h = secure_m35p(&[SVC]);
    h.handler(&[SVC]);
    h.steps(2);
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_eq!(h.cpu.reg(14), 0xffff_fff1);
}

#[test]
fn a_secure_exc_return_brings_the_process_stack_back() {
    // `BX r0` with r0 = 0xFFFFFFFD from the handler: legal here.
    let h = secure_m35p(&[SVC, 0x2009]);
    h.handler(&[0x4700]);
    h.enable_faults();
    let mut regs = h.cpu.regs();
    regs.control = control::SPSEL;
    regs.psp = 0xc00;
    regs.r[0] = 0xffff_fffd;
    h.cpu.set_regs(regs);
    h.steps(3);
    assert_eq!(h.cfsr() & fsr::UF_INVPC, 0);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.psp(), 0xc00);
    assert_eq!(h.cpu.reg(0), 9);
}

#[test]
fn a_return_to_non_secure_state_is_invpc_on_a_secure_only_part() {
    // 0xFFFFFFBC (S and ES clear) would return to Non-secure state, which
    // is not modelled.
    let h = secure_m35p(&[SVC]);
    h.handler(&[0x4700]);
    h.enable_faults();
    h.cpu.set_reg(0, 0xffff_ffbc);
    h.steps(2);
    assert_ne!(h.cfsr() & fsr::UF_INVPC, 0);
}

#[test]
fn the_secure_exc_return_decoder_takes_exactly_the_secure_values() {
    for (value, handler, psp, fp) in [
        (0xffff_fff1, true, false, false),
        (0xffff_fff9, false, false, false),
        (0xffff_fffd, false, true, false),
        (0xffff_ffe1, true, false, true),
        (0xffff_ffe9, false, false, true),
        (0xffff_ffed, false, true, true),
    ] {
        let r = decode_exc_return(value, true).unwrap();
        assert_eq!((r.to_handler, r.use_psp, r.fp_frame), (handler, psp, fp));
    }
    for bad in [
        0xffff_ffbc, // S and ES clear: back to Non-secure state
        0xffff_fffc, // ES clear: a Non-secure exception
        0xffff_ffbd, // S clear
        0xffff_ffdd, // DCRS clear: a frame with the callee-saved registers
        0xffff_ffff, // bit 1
        0xffff_fff5, // Handler mode on the process stack
    ] {
        assert!(decode_exc_return(bad, true).is_none(), "{bad:#x}");
    }
}

#[test]
fn only_an_armv8m_part_has_the_security_extension() {
    let cpu = ArmV7m::new(Config::CORTEX_M4.with_security(Security::SecureOnly));
    assert_eq!(cpu.config().ext.security, Security::Absent);
    let cpu = ArmV7m::new(Config::CORTEX_M35P.with_security(Security::SecureOnly));
    assert_eq!(cpu.config().ext.security, Security::SecureOnly);
    assert_eq!(
        Config::CORTEX_M35P.ext.security,
        Security::Absent,
        "the preset's default"
    );
}

#[test]
fn from_props_takes_the_security_extension() {
    let props = Props::new()
        .with("part", Value::from("cortex-m35p"))
        .with("security", Value::from("secure-only"));
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config(),
        Config::CORTEX_M35P.with_security(Security::SecureOnly)
    );
    let props = Props::new()
        .with("part", Value::from("cortex-m35p"))
        .with("security", Value::from("absent"));
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config(),
        Config::CORTEX_M35P
    );
    let props = Props::new()
        .with("part", Value::from("cortex-m35p"))
        .with("security", Value::from("non-secure"));
    assert!(ArmV7m::from_props(&props).is_err());
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn a_floating_point_context_clears_ftype() {
    // VMOV s0, r0 ; SVC #0
    let h = Harness::new(Config::CORTEX_M33F, &code(&[0xee00_0a10, SVC as u32]));
    h.cpu.with_sys(|s| s.cpacr = 0xf << 20);
    h.steps(2);
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert_eq!(h.cpu.reg(14), 0xffff_ffa8);
}

// ---------------------------------------------------------------------------
// The system block
// ---------------------------------------------------------------------------

#[test]
fn the_identity_and_reset_values_are_a_cortex_m33s() {
    let h = Harness::m33(&[PARK]);
    assert_eq!(h.ppb_read(0xe000_ed00), CPUID_CORTEX_M33);
    const { assert!(CPUID_CORTEX_M33 == 0x410f_d214) };
    assert_eq!(h.ppb_read(0xe000_ed14), 0x0000_0201, "CCR");
    assert_eq!(h.ppb_read(0xe000_ed90), 8 << 8, "MPU_TYPE.DREGION");
    // CCR: NONBASETHRDENA and STKALIGN are RES1, STKOFHFNMIGN is writable,
    // the cache enables are RAZ on a part with no caches.
    h.ppb_write(0xe000_ed14, 0);
    assert_eq!(h.ppb_read(0xe000_ed14), 0x201);
    h.ppb_write(0xe000_ed14, 0x0007_0410);
    assert_eq!(h.ppb_read(0xe000_ed14), 0x611);
    // The SAU and NVIC_ITNS: no Security Extension, so zero.
    for addr in [0xe000_edd0, 0xe000_edd4, 0xe000_e380] {
        h.ppb_write(addr, 0xffff_ffff);
        assert_eq!(h.ppb_read(addr), 0, "{addr:#x}");
    }
    const { assert!(!Config::CORTEX_M33.bit_band) };
}

#[test]
fn the_pmsav8_registers_and_their_aliases() {
    let h = Harness::m33(&[PARK]);
    h.ppb_write(0xe000_ed98, 4); // RNR
    h.ppb_write(0xe000_ed9c, 0x1000_0003); // RBAR -> region 4
    h.ppb_write(0xe000_eda0, 0x1000_0ff1); // RLAR, PXN bit RES0
    h.ppb_write(0xe000_eda4, 0x2000_0000); // RBAR_A1 -> region 5
    h.ppb_write(0xe000_edb0, 0x3000_0fe1); // RLAR_A2 -> region 6
    h.ppb_write(0xe000_edb4, 0x4000_0000); // RBAR_A3 -> region 7
    h.ppb_write(0xe000_edc0, 0x0044_ff04); // MAIR0
    h.ppb_write(0xe000_edc4, 0x1122_3344); // MAIR1
    h.cpu.with_sys(|s| {
        assert_eq!(s.mpu_rbar[4], 0x1000_0003);
        assert_eq!(s.mpu_rasr[4], 0x1000_0fe1);
        assert_eq!(s.mpu_rbar[5], 0x2000_0000);
        assert_eq!(s.mpu_rasr[6], 0x3000_0fe1);
        assert_eq!(s.mpu_rbar[7], 0x4000_0000);
        assert_eq!(s.mpu_mair, [0x0044_ff04, 0x1122_3344]);
    });
    assert_eq!(h.ppb_read(0xe000_eda4), 0x2000_0000);
    h.ppb_write(0xe000_ed98, 6);
    assert_eq!(
        h.ppb_read(0xe000_eda0),
        0x3000_0fe1,
        "RLAR reads region RNR"
    );
    assert_eq!(h.ppb_read(0xe000_edac), 0x0000_0000, "RBAR_A2 -> region 6");
    assert_eq!(h.ppb_read(0xe000_edc4), 0x1122_3344);
}

#[test]
fn a_sixteen_region_mpu_keeps_regions_8_to_15_apart() {
    // A Cortex-M35P built with sixteen regions (an ST33K1M5's OS programs
    // regions 8-11 next to 0-7): DREGION says so, RNR reaches every region
    // and none of 8..15 aliases 0..7.
    let h = Harness::new(Config::CORTEX_M35P.with_mpu_regions(16), &[PARK]);
    assert_eq!(h.ppb_read(0xe000_ed90), 16 << 8, "MPU_TYPE.DREGION");
    h.ppb_write(0xe000_ed98, 3);
    h.ppb_write(0xe000_ed9c, 0x2000_0412); // RBAR 3: SRAM, AP 01
    h.ppb_write(0xe000_eda0, 0x2000_ffe1);
    h.ppb_write(0xe000_ed98, 11);
    h.ppb_write(0xe000_ed9c, 0x0000_0012); // RBAR 11
    h.ppb_write(0xe000_eda0, 0x0000_c7e1);
    h.ppb_write(0xe000_ed98, 12); // RBAR_A1..A3 reach 13..15
    h.ppb_write(0xe000_edac, 0x3000_0000);
    h.cpu.with_sys(|s| {
        assert_eq!((s.mpu_rbar[3], s.mpu_rasr[3]), (0x2000_0412, 0x2000_ffe1));
        assert_eq!((s.mpu_rbar[11], s.mpu_rasr[11]), (0x0000_0012, 0x0000_c7e1));
        assert_eq!(s.mpu_rbar[14], 0x3000_0000);
        s.mpu_ctrl = 0b101;
        assert!(
            s.mpu_permits(0x2000_ffe0, Access::Read, false, 0),
            "region 3"
        );
        assert!(
            s.mpu_permits(0x0000_1000, Access::Read, false, 0),
            "region 11"
        );
    });
    // An eight-region part decodes three bits of RNR, as it always has.
    let h = Harness::m33(&[PARK]);
    assert_eq!(h.ppb_read(0xe000_ed90), 8 << 8);
    h.ppb_write(0xe000_ed98, 11);
    h.ppb_write(0xe000_ed9c, 0x0000_0012);
    h.cpu.with_sys(|s| assert_eq!(s.mpu_rbar[3], 0x0000_0012));
}

#[test]
fn the_pmsav8_permission_matrix() {
    let h = Harness::m33(&[PARK]);
    h.cpu.with_sys(|s| {
        s.mpu_rbar[0] = 0x1000; // AP 00: privileged read/write
        s.mpu_rasr[0] = 0x1fe0 | 1;
        s.mpu_ctrl = 0b001;
        assert!(s.mpu_permits(0x1000, Access::Write, true, 0));
        assert!(s.mpu_permits(0x1fff, Access::Read, true, 0));
        assert!(!s.mpu_permits(0x1000, Access::Read, false, 0));
        // Outside every region, without PRIVDEFENA: nobody.
        assert!(!s.mpu_permits(0x2000, Access::Read, true, 0));
        s.mpu_ctrl = 0b101;
        assert!(s.mpu_permits(0x2000, Access::Read, true, 0));
        assert!(!s.mpu_permits(0x2000, Access::Read, false, 0));
        // AP 01: anyone, read/write.
        s.mpu_rbar[0] = 0x1000 | (0b01 << 1);
        assert!(s.mpu_permits(0x1000, Access::Write, false, 0));
        // AP 10: privileged read-only.
        s.mpu_rbar[0] = 0x1000 | (0b10 << 1);
        assert!(s.mpu_permits(0x1000, Access::Read, true, 0));
        assert!(!s.mpu_permits(0x1000, Access::Write, true, 0));
        assert!(!s.mpu_permits(0x1000, Access::Read, false, 0));
        // AP 11: anyone, read-only; XN refuses a fetch.
        s.mpu_rbar[0] = 0x1000 | (0b11 << 1) | 1;
        assert!(s.mpu_permits(0x1000, Access::Read, false, 0));
        assert!(!s.mpu_permits(0x1000, Access::Write, true, 0));
        assert!(!s.mpu_permits(0x1000, Access::Fetch, true, 0));
        // A second region overlapping the first: a fault whatever either
        // says, even for privileged code — no priority among regions.
        s.mpu_rbar[3] = 0x1800 | (0b01 << 1);
        s.mpu_rasr[3] = 0x27e0 | 1;
        assert!(!s.mpu_permits(0x1800, Access::Read, true, 0));
        assert!(
            s.mpu_permits(0x2000, Access::Read, false, 0),
            "region 3 alone"
        );
        // HFNMIENA clear: off at negative priority.
        assert!(s.mpu_permits(0x1800, Access::Read, true, -1));
    });
}

#[test]
fn an_overlap_is_a_memmanage_fault_with_mmfar() {
    // LDR r0, [r1]
    let h = Harness::m33(&[0x6808]);
    h.enable_faults();
    h.cpu.with_sys(|s| {
        s.mpu_rbar[0] = 0x800 | (0b01 << 1);
        s.mpu_rasr[0] = 0x8e0 | 1;
        s.mpu_rbar[1] = 0x880 | (0b01 << 1);
        s.mpu_rasr[1] = 0x9e0 | 1;
        s.mpu_ctrl = 0b101;
    });
    h.cpu.set_reg(1, 0x8a0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::MEM_MANAGE);
    assert_eq!(h.cfsr(), fsr::MM_DACCVIOL | fsr::MM_MMARVALID);
    assert_eq!(h.cpu.with_sys(|s| s.mmfar), 0x8a0);
}

#[test]
fn tt_reports_the_mpu_region_and_the_permissions() {
    // TT r0, r1 ; TTT r2, r1 ; TT r3, r4
    let h = Harness::m33(&code(&[0xe841_f000, 0xe841_f240, 0xe844_f300]));
    h.cpu.with_sys(|s| {
        s.mpu_rbar[2] = 0x800 | (0b10 << 1); // privileged read-only
        s.mpu_rasr[2] = 0x8e0 | 1;
        s.mpu_ctrl = 0b101;
    });
    h.cpu.set_reg(1, 0x840);
    h.cpu.set_reg(4, 0x2000);
    h.steps(3);
    let mrvalid = 1 << 16;
    let r = 1 << 18;
    let rw = 1 << 19;
    assert_eq!(h.cpu.reg(0), 2 | mrvalid | r);
    assert_eq!(h.cpu.reg(2), 2 | mrvalid, "TTT asks as unprivileged code");
    assert_eq!(h.cpu.reg(3), r | rw, "background region: no MREGION");

    // With the MPU off nothing is a region, and everything is accessible.
    let h = Harness::m33(&code(&[0xe841_f000]));
    h.cpu.set_reg(1, 0x840);
    h.cpu.step();
    assert_eq!(h.cpu.reg(0), r | rw);
}

#[test]
fn tta_is_undefined_without_the_security_extension() {
    let h = Harness::m33(&code(&[0xe841_f080]));
    h.enable_faults();
    h.cpu.step();
    assert_eq!(h.cfsr(), fsr::UF_UNDEFINSTR);
}

// ---------------------------------------------------------------------------
// Construction and snapshots
// ---------------------------------------------------------------------------

#[test]
fn from_props_names_the_m33_parts() {
    let props = Props::new().with("part", Value::from("cortex-m33"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config(), Config::CORTEX_M33);
    assert!(cpu.config().is_v8m());
    assert!(!Config::CORTEX_M4.is_v8m());

    let props = Props::new().with("part", Value::from("cortex-m33f"));
    #[cfg(feature = "cpu-arm-v7m-fp")]
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config(),
        Config::CORTEX_M33F
    );
    #[cfg(not(feature = "cpu-arm-v7m-fp"))]
    assert!(ArmV7m::from_props(&props).is_err());
}

#[test]
fn the_m35p_is_an_m33_with_its_own_cpuid_and_no_instruction_cache() {
    // Arm Cortex-M35P r1p1: implementer 0x41, r1 in Variant, architecture
    // 0xF, p1 in Revision; the unpublished part number reads zero.
    const { assert!(CPUID_CORTEX_M35P == 0x411f_0001) };
    assert_eq!(
        Config {
            cpuid: CPUID_CORTEX_M33,
            ..Config::CORTEX_M35P
        },
        Config::CORTEX_M33,
        "everything bar CPUID is the Cortex-M33's"
    );
    assert_eq!(Config::CORTEX_M35PF.ext.fp, Config::CORTEX_M33F.ext.fp);
    assert_eq!(Config::CORTEX_M35PF.cpuid, CPUID_CORTEX_M35P);

    let h = Harness::new(Config::CORTEX_M35P, &[PARK]);
    assert_eq!(h.ppb_read(0xe000_ed00), CPUID_CORTEX_M35P);
    // Built without the optional instruction cache: CLIDR and CTR describe
    // no cache, and CCR.IC (bit 17) does not stick.
    assert_eq!(h.ppb_read(0xe000_ed78), 0, "CLIDR");
    assert_eq!(h.ppb_read(0xe000_ed7c), 0, "CTR");
    h.ppb_write(0xe000_ed14, 1 << 17);
    assert_eq!(h.ppb_read(0xe000_ed14) & (1 << 17), 0, "CCR.IC");
    assert_eq!(h.ppb_read(0xe000_ed14), 0x0000_0201, "the M33's CCR");
}

#[test]
fn from_props_names_the_m35p_parts() {
    let props = Props::new().with("part", Value::from("cortex-m35p"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config(), Config::CORTEX_M35P);
    assert!(cpu.config().is_v8m());

    let props = Props::new().with("part", Value::from("cortex-m35pf"));
    #[cfg(feature = "cpu-arm-v7m-fp")]
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config(),
        Config::CORTEX_M35PF
    );
    #[cfg(not(feature = "cpu-arm-v7m-fp"))]
    assert!(ArmV7m::from_props(&props).is_err());

    // A board that knows its silicon's CPUID says so.
    let props = Props::new()
        .with("part", Value::from("cortex-m35p"))
        .with("cpuid", Value::from(0x411f_1231u64));
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config().cpuid,
        0x411f_1231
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
fn the_v8m_state_round_trips_through_a_snapshot() {
    let h = Harness::m33(&[PARK]);
    h.cpu.set_stack_limits(0x400, 0x808);
    h.ppb_write(0xe000_edc0, 0xdead_beef);
    h.ppb_write(0xe000_edc4, 0x0bad_f00d);
    h.ppb_write(0xe000_ed14, ccr::STKOFHFNMIGN);
    let bytes = snapshot(&h.cpu);

    let fresh = Harness::m33(&[PARK]);
    restore(&fresh.cpu, &bytes);
    assert_eq!(fresh.cpu.stack_limits(), (0x400, 0x808));
    assert_eq!(
        fresh.cpu.with_sys(|s| s.mpu_mair),
        [0xdead_beef, 0x0bad_f00d]
    );
    assert_eq!(snapshot(&fresh.cpu), bytes, "an identical state hash");
}

#[test]
fn a_v7m_snapshot_is_the_shape_it_always_was() {
    let m4 = ArmV7m::new(Config::CORTEX_M4);
    let m33 = ArmV7m::new(Config {
        bit_band: true,
        ..Config::CORTEX_M33
    });
    // The limits and MAIR0/1: four words, and nothing else.
    assert_eq!(snapshot(&m33).len() - snapshot(&m4).len(), 4 * 4);
}

#[test]
fn a_warm_reset_clears_the_limits() {
    let h = Harness::m33(&[PARK]);
    h.cpu.set_stack_limits(0x400, 0x800);
    Device::reset(h.cpu.as_ref(), ResetKind::Warm);
    h.cpu.step();
    assert_eq!(h.cpu.stack_limits(), (0, 0));
    assert_eq!(h.cpu.msp(), STACK);
}

// ---------------------------------------------------------------------------
// Security attribution on a Secure-only part: the SAU, an IDAU, and TT
// ---------------------------------------------------------------------------

/// The RP2350's processor: a Secure-only Cortex-M33 with eight SAU regions,
/// eight MPU regions and the SoC's IDAU.
const RP2350_M33: Config = Config::CORTEX_M33
    .with_security(Security::SecureOnly)
    .with_sau_regions(8)
    .with_idau(super::Idau::RP2350);

const SAU_CTRL: u32 = 0xe000_edd0;
const SAU_TYPE: u32 = 0xe000_edd4;
const SAU_RNR: u32 = 0xe000_edd8;
const SAU_RBAR: u32 = 0xe000_eddc;
const SAU_RLAR: u32 = 0xe000_ede0;
const MPU_CTRL: u32 = 0xe000_ed94;
const MPU_RNR: u32 = 0xe000_ed98;
const MPU_RBAR: u32 = 0xe000_ed9c;
const MPU_RLAR: u32 = 0xe000_eda0;

/// The five words the RP2350 boot ROM stores at `SAU_CTRL` out of reset
/// (pico-bootrom-rp2350 `arm8_bootrom_rt0.S`): region 7 is
/// `0x4780`-`0x7FFF`, Non-secure.
fn rom_sau(h: &Harness) {
    for (i, word) in [1, 0, 7, 0x4787, 0x7fe1].into_iter().enumerate() {
        h.ppb_write(SAU_CTRL + 4 * i as u32, word);
    }
}

/// The ten words it then stores at `MPU_CTRL`: four read-only, execute-never
/// regions through `RBAR`/`RLAR` and their three aliases.
fn rom_mpu(h: &Harness) {
    let words = [
        0x5,
        0x02ce_0700,
        0x400e_0225,
        0x400e_0311,
        0x2000_0005,
        0x2008_1ff1,
        0x1000_0005,
        0x1fff_fff1,
        0x0000_4785,
        0x0000_7fd1,
    ];
    for (i, word) in words.into_iter().enumerate() {
        h.ppb_write(MPU_CTRL + 4 * i as u32, word);
    }
}

fn tt(h: &Harness, addr: u32) -> u32 {
    h.cpu.with_sys(|s| s.tt_response(addr, true, false, 0x100))
}

#[test]
fn the_sau_registers_are_storage_with_their_res0_bits() {
    let h = Harness::new(RP2350_M33, &[PARK]);
    assert_eq!(h.ppb_read(SAU_TYPE), 8);
    rom_sau(&h);
    assert_eq!(h.ppb_read(SAU_CTRL), 1);
    assert_eq!(h.ppb_read(SAU_TYPE), 8, "read-only");
    assert_eq!(h.ppb_read(SAU_RNR), 7);
    assert_eq!(h.ppb_read(SAU_RBAR), 0x4780, "bits [4:0] are RES0");
    assert_eq!(h.ppb_read(SAU_RLAR), 0x7fe1);
    // `RLAR` keeps `NSC` and `ENABLE` and drops bits [4:2]; `CTRL` keeps
    // `ALLNS` and `ENABLE`; `RNR` keeps the three bits eight regions need.
    h.ppb_write(SAU_RNR, 0xf2);
    assert_eq!(h.ppb_read(SAU_RNR), 2);
    h.ppb_write(SAU_RLAR, 0xffff_ffff);
    assert_eq!(h.ppb_read(SAU_RLAR), 0xffff_ffe3);
    h.ppb_write(SAU_RBAR, 0xffff_ffff);
    assert_eq!(h.ppb_read(SAU_RBAR), 0xffff_ffe0);
    h.ppb_write(SAU_CTRL, 0xffff_ffff);
    assert_eq!(h.ppb_read(SAU_CTRL), 3);
    // Each region is its own.
    h.ppb_write(SAU_RNR, 7);
    assert_eq!(h.ppb_read(SAU_RBAR), 0x4780);
    // The fault registers are not modelled: nothing is enforced.
    assert_eq!(h.ppb_read(0xe000_ede4), 0, "SFSR");
}

#[test]
fn without_sau_regions_the_sau_reads_as_zero_as_it_always_did() {
    for cfg in [
        Config::CORTEX_M33,
        Config::CORTEX_M33.with_security(Security::SecureOnly),
        // Regions with no Security Extension to own them are not there.
        Config::CORTEX_M33.with_sau_regions(8),
    ] {
        let h = Harness::new(cfg, &[PARK]);
        rom_sau(&h);
        for addr in [SAU_CTRL, SAU_TYPE, SAU_RNR, SAU_RBAR, SAU_RLAR] {
            assert_eq!(h.ppb_read(addr), 0, "{addr:#x}");
        }
        // And TT says nothing about security.
        assert_eq!(tt(&h, 0), (1 << 18) | (1 << 19));
    }
}

#[test]
fn tt_gives_the_rp2350_boot_roms_fixed_points() {
    let h = Harness::new(RP2350_M33, &[PARK]);
    rom_sau(&h);
    // Before the MPU is on: IREGION 2 and valid, Secure, read/write, SAU
    // region 7, no MPU region.
    assert_eq!(tt(&h, 0x7fe1), 0x02ce_0700);
    rom_mpu(&h);
    // After: MPU region 3, which is read-only.
    assert_eq!(tt(&h, 0x7fc1), 0x02c7_0703);
    assert_eq!(tt(&h, 0x7e00), 0x02c7_0703);
    // Core 1 moves region 3's base down to `0x260` before it asks.
    h.ppb_write(MPU_RNR, 3);
    h.ppb_write(MPU_RBAR, 0x265);
    assert_eq!(tt(&h, 0x7e00), 0x02c7_0703);
    // An exempt address has the PE's security and no region of either
    // unit: `S`, and `R`/`RW` from the privileged background map.
    assert_eq!(tt(&h, 0), 0x004c_0000);
    assert_eq!(tt(&h, 0x4000_0000), 0x004c_0000, "APB");
    assert_eq!(tt(&h, 0xd000_0000), 0x004c_0000, "SIO");
    assert_eq!(tt(&h, 0xe000_ed00), 0x004c_0000, "the SCS, by architecture");
    // The ROM below the gateways is exempt even inside SAU region 7.
    assert_eq!(tt(&h, 0x4800) & 0xff00_ff00, 0, "no IREGION, no SREGION");
    assert_ne!(tt(&h, 0x4800) & (1 << 22), 0);
    // The ROM's map repeats every 32 KiB below `0x10000000`.
    assert_eq!(tt(&h, 0x0fff_fe00) & 0xffc0_0000, 0x02c0_0000);
}

#[test]
fn tt_executed_returns_the_same_word() {
    // TT r2, r5 ; TT r4, r4 ; TT r0, r1
    let h = Harness::new(RP2350_M33, &code(&[0xe845_f200, 0xe844_f400, 0xe841_f000]));
    rom_sau(&h);
    h.cpu.set_reg(5, 0x7fe1);
    h.cpu.set_reg(4, 0x7fc1);
    h.cpu.set_reg(1, 0);
    h.cpu.step();
    assert_eq!(h.cpu.reg(2), 0x02ce_0700);
    rom_mpu(&h);
    // The ROM leaves region 3 covering only `0x4780` up, so this code at
    // `0x200` runs from the privileged background map.
    h.steps(2);
    assert_eq!(h.cpu.reg(4), 0x02c7_0703);
    assert_eq!(h.cpu.reg(0), 0x004c_0000);
    assert_eq!(h.cfsr(), 0);
}

#[test]
fn the_sau_and_idau_combine_as_security_check_says() {
    let h = Harness::new(RP2350_M33, &[PARK]);
    let s = 1 << 22;
    let ns_rw = (1 << 20) | (1 << 21);
    // SAU off, ALLNS clear: everything not exempt is Secure, and the IDAU's
    // region number is still reported.
    assert_eq!(tt(&h, 0x2000_0000), 0x004c_0000);
    assert_eq!(tt(&h, 0x7e00), 0x02cc_0000);
    // SAU off, ALLNS set: Non-secure, except where the IDAU says otherwise.
    h.ppb_write(SAU_CTRL, 2);
    assert_eq!(tt(&h, 0x2000_0000), 0x000c_0000 | ns_rw);
    assert_eq!(tt(&h, 0x7e00) & s, s, "the IDAU's NSC region stays Secure");
    // SAU on: SRAM in a Non-secure region is Non-secure, outside one Secure.
    h.ppb_write(SAU_RNR, 0);
    h.ppb_write(SAU_RBAR, 0x2000_0000);
    h.ppb_write(SAU_RLAR, 0x2000_ffe1);
    h.ppb_write(SAU_CTRL, 1);
    assert_eq!(tt(&h, 0x2000_1234), 0x000e_0000 | ns_rw, "SREGION 0, valid");
    assert_eq!(tt(&h, 0x2001_0000), 0x004c_0000);
    // An NSC region is Secure (and callable).
    h.ppb_write(SAU_RLAR, 0x2000_ffe3);
    assert_eq!(tt(&h, 0x2000_1234), 0x004e_0000);
    // Two regions over one address: Secure, and neither is named.
    h.ppb_write(SAU_RLAR, 0x2000_ffe1);
    h.ppb_write(SAU_RNR, 1);
    h.ppb_write(SAU_RBAR, 0x2000_1000);
    h.ppb_write(SAU_RLAR, 0x2000_1fe1);
    assert_eq!(tt(&h, 0x2000_1234), 0x004c_0000);
    assert_eq!(tt(&h, 0x2000_0234), 0x000e_0000 | ns_rw);
    // A disabled region is not a region.
    h.ppb_write(SAU_RLAR, 0x2000_1fe0);
    assert_eq!(tt(&h, 0x2000_1234), 0x000e_0000 | ns_rw);
}

#[test]
fn the_stm32u5_idau_holds_back_bit_28_below_the_external_memories() {
    // RM0456 Table 3: the Secure aliases are NSC, everything else Non-secure,
    // and no row has a region number.
    let h = Harness::new(
        Config::CORTEX_M33
            .with_security(Security::SecureOnly)
            .with_sau_regions(8)
            .with_idau(super::Idau::STM32U5),
        &[PARK],
    );
    let s = 1 << 22;
    let irvalid = 1 << 23;
    // SAU off, ALLNS clear: all Secure (§2.2.1, "SAU is fully secure after
    // reset").
    for addr in [0x0800_0000, 0x2000_0000, 0x4000_0000, 0x6000_0000] {
        assert_eq!(tt(&h, addr) & s, s, "{addr:#x}");
    }
    // ALLNS: the IDAU alone decides.
    h.ppb_write(SAU_CTRL, 2);
    for addr in [
        0x0c00_0000,
        0x0fff_ffe0,
        0x3000_0000,
        0x3803_0000,
        0x5000_0000,
    ] {
        assert_eq!(tt(&h, addr) & (s | irvalid), s, "{addr:#x} is held back");
    }
    for addr in [
        0x0000_0000,
        0x0800_0000,
        0x0bfa_0000,
        0x1c00_0000,
        0x2000_0000,
        0x4001_3800,
        0x6000_0000,
        0x7000_0000,
    ] {
        assert_eq!(tt(&h, addr) & (s | irvalid), 0, "{addr:#x}");
    }
    let props = Props::new()
        .with("part", Value::from("cortex-m33"))
        .with("security", Value::from("secure-only"))
        .with("idau", Value::from("stm32u5"));
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config().idau,
        super::Idau::STM32U5
    );
}

#[test]
fn an_idau_alone_is_enough_and_none_is_all_the_saus() {
    // No SAU regions: the IDAU still attributes.
    let h = Harness::new(
        Config::CORTEX_M33
            .with_security(Security::SecureOnly)
            .with_idau(super::Idau::RP2350),
        &[PARK],
    );
    assert_eq!(tt(&h, 0x7e00), 0x02cc_0000);
    // No IDAU: nothing is exempt but the architecture's own ranges.
    let h = Harness::new(
        Config::CORTEX_M33
            .with_security(Security::SecureOnly)
            .with_sau_regions(4),
        &[PARK],
    );
    assert_eq!(h.ppb_read(SAU_TYPE), 4);
    h.ppb_write(SAU_RNR, 7);
    assert_eq!(h.ppb_read(SAU_RNR), 3, "two bits index four regions");
    h.ppb_write(SAU_CTRL, 2);
    assert_eq!(tt(&h, 0) & (1 << 22), 0, "ALLNS reaches address zero");
    assert_ne!(tt(&h, 0xe000_e000) & (1 << 22), 0);
}

#[test]
fn the_rp2350s_mpu_registers_read_back_as_the_boot_rom_checks_them() {
    let h = Harness::new(RP2350_M33, &[PARK]);
    assert_eq!(h.ppb_read(0xe000_ed90), 0x800, "MPU_TYPE: eight regions");
    rom_mpu(&h);
    assert_eq!(h.ppb_read(MPU_CTRL), 5);
    // The ROM's `RNR` word is `0x02CE0700`: region 0.
    assert_eq!(h.ppb_read(MPU_RNR), 0);
    let expect = [
        (0x400e_0225, 0x400e_0301),
        (0x2000_0005, 0x2008_1fe1),
        (0x1000_0005, 0x1fff_ffe1),
        (0x0000_4785, 0x0000_7fc1),
    ];
    // It walks them writing `RNR` from `0xF0` and trusting what reads back.
    let mut rnr = 0xf0;
    for (rbar, rlar) in expect {
        h.ppb_write(MPU_RNR, rnr);
        let back = h.ppb_read(MPU_RNR);
        assert_eq!(back, rnr & 7);
        assert_eq!(h.ppb_read(MPU_RBAR), rbar);
        assert_eq!(h.ppb_read(MPU_RLAR), rlar, "bit 4 is RES0 on v8.0-M");
        rnr = back + 1;
    }
    // The aliases reach `(RNR & !3) + n`.
    h.ppb_write(MPU_RNR, 5);
    h.ppb_write(0xe000_edac, 0x3000_0000); // RBAR_A2 -> region 6
    h.ppb_write(MPU_RNR, 6);
    assert_eq!(h.ppb_read(MPU_RBAR), 0x3000_0000);
    h.ppb_write(MPU_RNR, 2);
    assert_eq!(h.ppb_read(0xe000_edb4), 0x0000_4785, "RBAR_A3 -> region 3");
}

#[test]
fn the_region_counts_are_properties() {
    let props = Props::new()
        .with("part", Value::from("cortex-m33"))
        .with("security", Value::from("secure-only"))
        .with("mpu-regions", Value::from(4u64))
        .with("sau-regions", Value::from(8u64))
        .with("idau", Value::from("rp2350"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(
        cpu.config(),
        RP2350_M33.with_mpu_regions(4),
        "the same part, built from a machine file"
    );
    assert_eq!(
        cpu.with_sys(|s| s.read_word(0xe000_ed90, true)),
        Some(0x400)
    );
    assert_eq!(cpu.with_sys(|s| s.read_word(SAU_TYPE, true)), Some(8));

    // Defaults: eight MPU regions, no SAU, no IDAU.
    let props = Props::new().with("part", Value::from("cortex-m33"));
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config(),
        Config::CORTEX_M33
    );

    // An SAU or an IDAU with no Security Extension is refused, not dropped.
    for (name, value) in [
        ("sau-regions", Value::from(8u64)),
        ("idau", Value::from("rp2350")),
    ] {
        let props = Props::new()
            .with("part", Value::from("cortex-m33"))
            .with(name, value);
        assert!(ArmV7m::from_props(&props).is_err(), "{name}");
    }
    let props = Props::new()
        .with("part", Value::from("cortex-m33"))
        .with("security", Value::from("secure-only"))
        .with("idau", Value::from("stm32"));
    assert!(ArmV7m::from_props(&props).is_err());
    let props = Props::new()
        .with("part", Value::from("cortex-m33"))
        .with("sau-regions", Value::from(9u64));
    assert!(ArmV7m::from_props(&props).is_err());
}

#[test]
fn the_sau_round_trips_through_a_snapshot_and_other_parts_keep_their_shape() {
    let h = Harness::new(RP2350_M33, &[PARK]);
    rom_sau(&h);
    rom_mpu(&h);
    let bytes = snapshot(&h.cpu);
    let fresh = Harness::new(RP2350_M33, &[PARK]);
    restore(&fresh.cpu, &bytes);
    assert_eq!(tt(&fresh, 0x7fc1), 0x02c7_0703);
    assert_eq!(fresh.ppb_read(SAU_RBAR), 0x4780);
    assert_eq!(snapshot(&fresh.cpu), bytes, "an identical state hash");

    // `SAU_CTRL`, `SAU_RNR` and eight `RBAR`/`RLAR` pairs, and nothing for
    // a part without them — Secure-only or not.
    let plain = ArmV7m::new(Config::CORTEX_M33);
    let secure = ArmV7m::new(Config::CORTEX_M33.with_security(Security::SecureOnly));
    assert_eq!(snapshot(&secure).len(), snapshot(&plain).len());
    assert_eq!(snapshot(&h.cpu).len() - snapshot(&plain).len(), 4 * 18);
}

#[test]
fn a_warm_reset_clears_the_sau() {
    let h = Harness::new(RP2350_M33, &[PARK]);
    rom_sau(&h);
    Device::reset(h.cpu.as_ref(), ResetKind::Warm);
    h.cpu.step();
    assert_eq!(h.ppb_read(SAU_CTRL), 0);
    assert_eq!(h.ppb_read(SAU_TYPE), 8, "the part still has them");
    h.ppb_write(SAU_RNR, 7);
    assert_eq!(h.ppb_read(SAU_RLAR), 0);
    assert_eq!(tt(&h, 0x7e00), 0x02cc_0000, "and its IDAU");
}

// ---------------------------------------------------------------------------
// The PPB accesses a TrustZone boot ROM makes
// ---------------------------------------------------------------------------

/// `LDR r0, [pc, #8]` ; `LDR r1, [pc, #12]` ; `STR r1, [r0]` ;
/// `LDR r2, [r0]` ; `B .` ; `NOP` ; then the two literals.
fn store_and_load(addr: u32, value: u32) -> Vec<u16> {
    let mut out = alloc::vec![0x4802, 0x4903, 0x6001, 0x6802, PARK, 0xbf00];
    out.extend_from_slice(&[addr as u16, (addr >> 16) as u16]);
    out.extend_from_slice(&[value as u16, (value >> 16) as u16]);
    out
}

#[test]
fn nsacr_is_storage_on_a_secure_only_part_for_the_coprocessors_it_has() {
    // The RP2350 boot ROM: CP7 to Non-secure.
    let h = Harness::new(
        RP2350_M33.with_coprocessors(1 << 7),
        &store_and_load(0xe000_ed8c, 0xffff_ffff),
    );
    h.enable_faults();
    h.steps(4);
    assert_eq!(h.cfsr(), 0);
    assert_eq!(h.cpu.reg(2), 0x80, "only the coprocessor that is there");

    // Without the Security Extension there is no NSACR: RAZ/WI, as before.
    let h = Harness::new(
        Config::CORTEX_M33.with_coprocessors(1 << 7),
        &store_and_load(0xe000_ed8c, 0x80),
    );
    h.enable_faults();
    h.steps(4);
    assert_eq!((h.cfsr(), h.cpu.reg(2)), (0, 0));
}

#[test]
fn the_non_secure_scs_alias_ignores_writes_and_reads_zero() {
    // `CPACR_NS`, which the boot ROM writes on its way through.
    for cfg in [RP2350_M33, Config::CORTEX_M33] {
        let h = Harness::new(cfg, &store_and_load(0xe002_ed88, 0x0000_c000));
        h.enable_faults();
        h.steps(4);
        assert_eq!(h.cfsr(), 0, "no fault");
        assert_eq!(h.cpu.reg(2), 0);
        assert_eq!(h.cpu.pc(), ENTRY + 8);
    }
}

#[test]
fn unprivileged_secure_code_cannot_reach_the_non_secure_scs_alias() {
    // `LDR r0, [r1]` from Secure Thread mode, unprivileged, at `ICSR_NS`.
    // The alias is PPB like the SCS it mirrors, so the access is a precise
    // BusFault naming the alias address (DDI 0553: unprivileged access to
    // the PPB is a BusFault unless the register says otherwise).
    const ICSR_NS: u32 = 0xe002_ed04;
    const TZ_M33: Config = Config::CORTEX_M33.with_security(Security::TrustZone);
    let h = Harness::new(TZ_M33, &[0x6808, PARK]);
    h.enable_faults();
    let mut regs = h.cpu.regs();
    regs.control |= control::NPRIV;
    regs.r[1] = ICSR_NS;
    h.cpu.set_regs(regs);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    assert_ne!(h.cfsr() & fsr::BF_PRECISERR, 0);
    assert_eq!(h.cpu.with_sys(|s| s.bfar), ICSR_NS);

    // Privileged, it is the Non-secure view, as before.
    let h = Harness::new(TZ_M33, &[0x6808, PARK]);
    h.enable_faults();
    h.cpu.set_reg(1, ICSR_NS);
    h.cpu.step();
    assert_eq!(h.cfsr(), 0);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);

    // `STIR_NS` follows `STIR`: open to an unprivileged write when the
    // accessing state's `CCR.USERSETMPEND` is set.
    const STIR_NS: u32 = 0xe002_ef00;
    let h = Harness::new(TZ_M33, &[0x6008, PARK]);
    h.enable_faults();
    h.cpu.with_sys(|s| s.ccr |= ccr::USERSETMPEND);
    let mut regs = h.cpu.regs();
    regs.control |= control::NPRIV;
    regs.r[0] = 3;
    regs.r[1] = STIR_NS;
    h.cpu.set_regs(regs);
    h.cpu.step();
    assert_eq!(h.cfsr(), 0);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

// ---------------------------------------------------------------------------
// Unallocated hints
// ---------------------------------------------------------------------------

#[test]
fn the_unallocated_sixteen_bit_hints_are_nops() {
    // `0xBFx0` for x = 5..15: what the RP2350 boot ROM marks functions with.
    let hints: Vec<u16> = (5..=15u16).map(|x| 0xbf00 | (x << 4)).collect();
    for &hint in &hints {
        assert!(
            matches!(
                decode(hint, 0),
                super::isa::Insn::Hint {
                    op: super::isa::HintOp::Nop
                }
            ),
            "{hint:#06x}"
        );
    }
    let h = Harness::m33(&hints);
    h.enable_faults();
    let before = h.cpu.regs();
    h.steps(hints.len());
    assert_eq!(h.cfsr(), 0);
    assert_eq!(h.cpu.pc(), ENTRY + 2 * hints.len() as u32);
    assert!(!h.cpu.is_asleep());
    let mut after = h.cpu.regs();
    after.r[15] = before.r[15];
    assert_eq!(after, before, "nothing but the PC moved");
}

// ---------------------------------------------------------------------------
// SEV and WFE across two cores
// ---------------------------------------------------------------------------

const WFE: u16 = 0xbf20;
const WFI: u16 = 0xbf30;
const SEV: u16 = 0xbf40;
const NOP: u16 = 0xbf00;

/// `from.txev -> to.rxev`.
fn wire_event(from: &Harness, to: &Harness) -> Arc<crate::core::wire::Wire> {
    use crate::core::wire::{Wire, WireIdAllocator, WireSource};
    let id = WireIdAllocator::new().alloc();
    let pin = Device::sink(to.cpu.as_ref(), "rxev", &[id]).expect("an rxev pin");
    let wire = Wire::builder()
        .source(id)
        .sink(pin.sink, pin.line)
        .build_shared();
    Device::connect(
        from.cpu.as_ref(),
        "txev",
        WireSource::new(Arc::clone(&wire), id),
    )
    .unwrap();
    wire
}

#[test]
fn sev_on_one_core_ends_wfe_on_the_other() {
    // Core 1 as the boot ROM parks it: `WFE` in a loop around a poll.
    let core1 = Harness::m33(&[WFE, NOP, 0xe7fc]);
    let core0 = Harness::m33(&[NOP, SEV, PARK]);
    let _wire = wire_event(&core0, &core1);
    core1.steps(4);
    assert!(core1.cpu.is_asleep());
    assert_eq!(core1.cpu.pc(), ENTRY + 2);
    core0.cpu.step();
    core1.steps(4);
    assert!(core1.cpu.is_asleep(), "a NOP on core 0 is not an event");
    core0.cpu.step(); // SEV
    core1.cpu.step(); // awake: the NOP after the WFE
    assert!(!core1.cpu.is_asleep());
    assert_eq!(core1.cpu.pc(), ENTRY + 4);
    // The event is in the register: the next WFE takes it and does not
    // sleep, and the one after that does.
    core1.steps(2); // B back, WFE
    assert!(!core1.cpu.is_asleep());
    core1.steps(3); // NOP, B, WFE
    assert!(core1.cpu.is_asleep());
    // Core 0's own SEV set its own register too, as it always did.
    assert!(!core0.cpu.is_asleep());
}

#[test]
fn an_event_that_arrives_first_is_not_lost() {
    let core1 = Harness::m33(&[NOP, WFE, PARK]);
    let core0 = Harness::m33(&[SEV, PARK]);
    let _wire = wire_event(&core0, &core1);
    core0.cpu.step();
    core1.steps(3);
    assert!(!core1.cpu.is_asleep(), "the WFE found the register set");
    assert_eq!(core1.cpu.pc(), ENTRY + 4);
}

#[test]
fn an_event_leaves_a_wfi_with_the_register_set_asleep() {
    // SEV sets this core's own register; the WFI after it sleeps anyway,
    // and an event from outside is then not what it is waiting for.
    let h = Harness::m33(&[SEV, WFI, PARK]);
    h.steps(2);
    assert!(h.cpu.is_asleep());
    h.cpu.signal_event();
    h.steps(3);
    assert!(h.cpu.is_asleep());
    // An interrupt still is.
    h.cpu.with_sys(|s| s.set_enable(Exception(16), true));
    h.cpu.set_irq(0, true);
    h.cpu.step();
    assert!(!h.cpu.is_asleep());
}

#[test]
fn an_unwired_core_is_as_it_was() {
    let h = Harness::m33(&[WFE, PARK]);
    h.steps(5);
    assert!(h.cpu.is_asleep());
    let h = Harness::m33(&[SEV, WFE, WFE, PARK]);
    h.steps(2);
    assert!(!h.cpu.is_asleep());
    h.cpu.step();
    assert!(h.cpu.is_asleep());
}

// ---------------------------------------------------------------------------
// The coprocessor interface
// ---------------------------------------------------------------------------

use super::coproc::{Coprocessor, CpAccess, CpInsn, CpKind, CpResult};
use crate::core::sync::{LockRank, Mutex};

/// A coprocessor that records what it is asked and answers from a script.
#[derive(Debug)]
struct Recorder {
    seen: Mutex<Vec<CpAccess>>,
    answer: Mutex<CpResult>,
}

impl Recorder {
    fn new(answer: CpResult) -> Arc<Recorder> {
        Arc::new(Recorder {
            seen: Mutex::with_rank(LockRank::DEVICE, Vec::new()),
            answer: Mutex::with_rank(LockRank::DEVICE, answer),
        })
    }

    fn seen(&self) -> Vec<CpAccess> {
        self.seen.lock().clone()
    }
}

impl Coprocessor for Recorder {
    fn execute(&self, access: &CpAccess) -> CpResult {
        self.seen.lock().push(*access);
        *self.answer.lock()
    }
}

const CPACR: u32 = 0xe000_ed88;
/// `MCR p3, #1, r2, c4, c5, #6`
const MCR_P3: u32 = 0xee24_23d5;
/// `MRC p3, #1, r2, c4, c5, #6`
const MRC_P3: u32 = 0xee34_23d5;
/// `MRC p3, #1, APSR_nzcv, c4, c5, #6`
const MRC_P3_FLAGS: u32 = 0xee34_f3d5;
/// `MCRR p3, #7, r1, r2, c9`
const MCRR_P3: u32 = 0xec42_1379;
/// `MRRC p3, #7, r1, r2, c9`
const MRRC_P3: u32 = 0xec52_1379;
/// `CDP p3, #10, c1, c2, c3, #4`
const CDP_P3: u32 = 0xeea2_1383;
/// `LDC p3, c0, [r0]`
const LDC_P3: u32 = 0xed90_0300;

/// An M33 with `recorder` on coprocessor 3, enabled for both privileges.
fn with_cp3(recorder: &Arc<Recorder>, encodings: &[u32]) -> Harness {
    let h = Harness::new(
        Config::CORTEX_M33.with_coprocessors(1 << 3),
        &code(encodings),
    );
    assert!(
        h.cpu
            .attach_coprocessor(3, Arc::clone(recorder) as Arc<dyn Coprocessor>)
    );
    h.enable_faults();
    h.ppb_write(CPACR, 0b11 << 6);
    h
}

#[test]
fn the_coprocessor_encodings_decode_to_their_fields() {
    let mcr = CpInsn::decode(MCR_P3).unwrap();
    assert_eq!(
        (
            mcr.kind, mcr.two, mcr.cp, mcr.opc1, mcr.rt, mcr.crn, mcr.crm, mcr.opc2
        ),
        (CpKind::Mcr, false, 3, 1, 2, 4, 5, 6)
    );
    assert_eq!(mcr.tag(), 0x45);
    assert_eq!(CpInsn::decode(MRC_P3).unwrap().kind, CpKind::Mrc);
    let mcrr = CpInsn::decode(MCRR_P3).unwrap();
    assert_eq!(
        (mcrr.kind, mcrr.cp, mcrr.opc1, mcrr.rt, mcrr.rt2, mcrr.crm),
        (CpKind::Mcrr, 3, 7, 1, 2, 9)
    );
    assert_eq!(CpInsn::decode(MRRC_P3).unwrap().kind, CpKind::Mrrc);
    let cdp = CpInsn::decode(CDP_P3).unwrap();
    assert_eq!(
        (cdp.kind, cdp.opc1, cdp.crd, cdp.crn, cdp.crm, cdp.opc2),
        (CpKind::Cdp, 10, 1, 2, 3, 4)
    );
    // The `2` forms differ in bit 28 and nothing else.
    let two = CpInsn::decode(MCR_P3 | (1 << 28)).unwrap();
    assert_eq!(two, CpInsn { two: true, ..mcr });
    assert_eq!(CpInsn::decode(LDC_P3), None, "LDC is not a transfer");
    assert_eq!(CpInsn::decode(0xe841_f000), None, "nor is TT");

    // The RP2350 boot ROM's own, from its disassembly.
    let sample = |raw: u32| {
        let i = CpInsn::decode(raw).unwrap();
        assert_eq!(i.cp, 7);
        (i.kind, i.two, i.opc1, i.tag(), i.opc2, i.rt, i.rt2)
    };
    assert_eq!(sample(0xfe84_0718), (CpKind::Mcr, true, 4, 0x48, 0, 0, 0));
    assert_eq!(sample(0xfea4_0738), (CpKind::Mcr, true, 5, 0x48, 1, 0, 0));
    assert_eq!(sample(0xfe16_373c), (CpKind::Mrc, true, 0, 0x6c, 1, 3, 0));
    assert_eq!(sample(0xfe30_f710), (CpKind::Mrc, true, 1, 0, 0, 15, 0));
    assert_eq!(sample(0xfc43_2781), (CpKind::Mcrr, true, 8, 1, 0, 2, 3));
    assert_eq!(sample(0xee00_0720), (CpKind::Cdp, false, 0, 0, 1, 0, 0));

    assert_eq!(show(MCR_P3), "MCR p3, #1, r2, c4, c5, #6");
    assert_eq!(show(0xfe30_f710), "MRC2 p7, #1, APSR_nzcv, c0, c0, #0");
    assert_eq!(show(0xfc43_2781), "MCRR2 p7, #8, r2, r3, c1");
    assert_eq!(show(0xee00_0720), "CDP p7, #0, c0, c0, c0, #1");
    // Not a transfer, or not one of the SoC's numbers: as it was.
    assert_eq!(show(LDC_P3), "<coproc p3>");
    assert_eq!(show(0xee00_0e10), "<coproc p14>");
}

#[test]
fn register_transfers_carry_their_data_both_ways() {
    let rec = Recorder::new(CpResult::Done(0x1122_3344_5566_7788));
    let h = with_cp3(
        &rec,
        &[MCR_P3, MCRR_P3, MRC_P3, MRRC_P3, CDP_P3 | (1 << 28)],
    );
    h.cpu.set_reg(1, 0xaaaa_0001);
    h.cpu.set_reg(2, 0xbbbb_0002);
    h.steps(2);
    let seen = rec.seen();
    assert_eq!(seen[0].data, 0xbbbb_0002, "MCR: Rt");
    assert_eq!(seen[1].data, 0xbbbb_0002_aaaa_0001, "MCRR: Rt2:Rt");
    assert_eq!((h.cpu.reg(1), h.cpu.reg(2)), (0xaaaa_0001, 0xbbbb_0002));
    h.cpu.step();
    assert_eq!(h.cpu.reg(2), 0x5566_7788, "MRC: the low word");
    h.cpu.step();
    assert_eq!((h.cpu.reg(1), h.cpu.reg(2)), (0x5566_7788, 0x1122_3344));
    h.cpu.step();
    let seen = rec.seen();
    assert_eq!(seen.len(), 5);
    assert_eq!(seen[2].data, 0);
    assert_eq!(seen[4].insn.kind, CpKind::Cdp);
    assert!(seen[4].insn.two);
    // What the core says about itself: where, who, and in what state.
    assert_eq!(seen[0].pc, ENTRY);
    assert_eq!(seen[1].pc, ENTRY + 4);
    assert!(seen[0].privileged);
    assert!(!seen[0].secure, "no Security Extension on this part");
    assert_eq!(h.cfsr(), 0);
    assert_eq!(h.cpu.pc(), ENTRY + 20);
}

#[test]
fn mrc_to_apsr_nzcv_writes_the_flags_and_no_register() {
    // 0xA500A500: N and C. 0x00C300C3: none.
    for (value, n, z, c, v) in [
        (0xa500_a500u64, true, false, true, false),
        (0x00c3_00c3, false, false, false, false),
        (0x5fff_ffff, false, true, false, true),
    ] {
        let rec = Recorder::new(CpResult::Done(value));
        let h = with_cp3(&rec, &[MRC_P3_FLAGS]);
        // The flags start as the opposite of what is coming.
        let flip = |on: bool, mask: u32| if on { 0 } else { mask };
        let q = super::xpsr::Q;
        h.cpu.set_xpsr(
            h.cpu.xpsr()
                | q
                | flip(n, super::xpsr::N)
                | flip(z, super::xpsr::Z)
                | flip(c, super::xpsr::C)
                | flip(v, super::xpsr::V),
        );
        let before = h.cpu.regs();
        h.cpu.step();
        let x = h.cpu.xpsr();
        assert_eq!(x & super::xpsr::N != 0, n);
        assert_eq!(x & super::xpsr::Z != 0, z);
        assert_eq!(x & super::xpsr::C != 0, c);
        assert_eq!(x & super::xpsr::V != 0, v);
        assert_ne!(x & q, 0, "Q is not one of the four");
        assert_eq!(h.cpu.regs().r[..15], before.r[..15]);
    }
}

#[test]
fn cpacr_gates_a_coprocessor_before_it_sees_anything() {
    let rec = Recorder::new(CpResult::Done(0));
    // Disabled out of reset: NOCP.
    let h = with_cp3(&rec, &[MCR_P3]);
    h.ppb_write(CPACR, 0);
    h.cpu.step();
    assert_eq!(h.cfsr(), fsr::UF_NOCP);
    assert!(rec.seen().is_empty());

    // 0b01: privileged only.
    let h = with_cp3(&rec, &[MCR_P3]);
    h.ppb_write(CPACR, 0b01 << 6);
    h.cpu.step();
    assert_eq!(h.cfsr(), 0);
    assert_eq!(rec.seen().len(), 1);
    let h = with_cp3(&rec, &[MCR_P3]);
    h.ppb_write(CPACR, 0b01 << 6);
    h.cpu.with_sys(|_| ());
    {
        let mut regs = h.cpu.regs();
        regs.control |= control::NPRIV;
        h.cpu.set_regs(regs);
    }
    h.cpu.step();
    assert_eq!(h.cfsr(), fsr::UF_NOCP);
    assert_eq!(rec.seen().len(), 1);

    // 0b11: unprivileged too, and the coprocessor is told which it was.
    let h = with_cp3(&rec, &[MCR_P3]);
    {
        let mut regs = h.cpu.regs();
        regs.control |= control::NPRIV;
        h.cpu.set_regs(regs);
    }
    h.cpu.step();
    assert_eq!(h.cfsr(), 0);
    assert!(!rec.seen()[1].privileged);

    // The field exists only for a coprocessor that is there.
    h.ppb_write(CPACR, 0xffff_ffff);
    assert_eq!(h.ppb_read(CPACR), 0b11 << 6);
    let plain = Harness::m33(&code(&[MCR_P3]));
    plain.enable_faults();
    plain.ppb_write(CPACR, 0xffff_ffff);
    assert_eq!(plain.ppb_read(CPACR), 0);
    plain.cpu.step();
    assert_eq!(plain.cfsr(), fsr::UF_NOCP, "an absent coprocessor");
    // Declared and never attached is no coprocessor either.
    let declared = Harness::new(
        Config::CORTEX_M33.with_coprocessors(1 << 3),
        &code(&[MCR_P3]),
    );
    declared.enable_faults();
    declared.ppb_write(CPACR, 0b11 << 6);
    declared.cpu.step();
    assert_eq!(declared.cfsr(), fsr::UF_NOCP);
    // And one cannot be attached where none was declared.
    assert!(
        !plain
            .cpu
            .attach_coprocessor(3, Arc::clone(&rec) as Arc<dyn Coprocessor>)
    );
}

#[test]
fn what_a_coprocessor_refuses_is_undefined_and_so_is_ldc() {
    let rec = Recorder::new(CpResult::Undefined);
    let h = with_cp3(&rec, &[MCR_P3]);
    h.cpu.step();
    assert_eq!(h.cfsr(), fsr::UF_UNDEFINSTR);
    assert_eq!(rec.seen().len(), 1);

    let rec = Recorder::new(CpResult::Done(0));
    let h = with_cp3(&rec, &[LDC_P3]);
    h.cpu.step();
    assert_eq!(h.cfsr(), fsr::UF_UNDEFINSTR);
    assert!(rec.seen().is_empty(), "never offered to the coprocessor");
}

#[test]
fn a_stalled_instruction_is_issued_again_and_an_interrupt_can_abandon_it() {
    let rec = Recorder::new(CpResult::Stall);
    let h = with_cp3(&rec, &[MRC_P3, PARK as u32]);
    h.cpu.set_reg(2, 0x1234);
    let cycles = h.cpu.cycles();
    h.steps(3);
    assert_eq!(h.cpu.pc(), ENTRY, "still on it");
    assert_eq!(rec.seen().len(), 3);
    assert_eq!(h.cpu.reg(2), 0x1234, "and nothing was written");
    assert_eq!(h.cpu.cycles() - cycles, 3, "time passes");
    // An interrupt is taken between two attempts, returning to it.
    h.handler(&[BX_LR]);
    h.cpu.with_sys(|s| s.set_enable(Exception(16), true));
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception(16));
    assert_eq!(
        h.word(h.cpu.msp() + 24),
        ENTRY,
        "the stacked return address"
    );
    h.cpu.step(); // BX LR
    assert_eq!(h.cpu.pc(), ENTRY);
    // Released, it completes.
    *rec.answer.lock() = CpResult::Done(7);
    h.cpu.step();
    assert_eq!((h.cpu.pc(), h.cpu.reg(2)), (ENTRY + 4, 7));
}

#[test]
fn a_stall_inside_an_it_block_keeps_the_block_where_it_was() {
    // ITT EQ ; MRCEQ p3 ; MOVEQ r0, #1
    let rec = Recorder::new(CpResult::Stall);
    let h = with_cp3(&rec, &[0xbf04, MRC_P3, 0x2001, PARK as u32]);
    h.cpu.set_xpsr(h.cpu.xpsr() | super::xpsr::Z);
    h.steps(3);
    assert_eq!(h.cpu.pc(), ENTRY + 2);
    *rec.answer.lock() = CpResult::Done(9);
    h.steps(2);
    assert_eq!((h.cpu.reg(2), h.cpu.reg(0)), (9, 1));
    assert_eq!(h.cpu.xpsr() & super::xpsr::IT_MASK, 0);
}

#[test]
fn a_coprocessor_works_on_a_v7m_part_too() {
    let rec = Recorder::new(CpResult::Done(0x55));
    let h = Harness::new(
        Config::CORTEX_M4.with_coprocessors(1 << 3),
        &code(&[MRC_P3]),
    );
    h.cpu
        .attach_coprocessor(3, Arc::clone(&rec) as Arc<dyn Coprocessor>);
    h.enable_faults();
    h.ppb_write(CPACR, 0b11 << 6);
    h.cpu.step();
    assert_eq!((h.cfsr(), h.cpu.reg(2)), (0, 0x55));
}

// ---------------------------------------------------------------------------
// The RP2350's coprocessors on two cores
// ---------------------------------------------------------------------------

#[cfg(feature = "dev-rp2350")]
mod rp2350 {
    use super::*;
    use crate::core::device::Export;
    use crate::core::space::RequesterId;
    use crate::cpu::arm::v7m::coproc::{COPROCESSOR, CoprocessorPort};
    use crate::dev::rp2::dcp::Dcp;
    use crate::dev::rp2::rcp::{self, Rcp};

    /// `rcp_canary_status` to the flags (`mrc2 p7, #1, APSR_nzcv, c0, c0, #0`).
    const STATUS_FLAGS: u32 = 0xfe30_f710;
    /// `rcp_salt_core0 r0, r1`
    const SALT_CORE0: u32 = 0xfc41_0780;
    /// `rcp_salt_core1 r2, r3`
    const SALT_CORE1: u32 = 0xfc43_2781;
    /// `rcp_count_set 0x48`
    const COUNT_SET: u32 = 0xfe84_0718;
    /// `rcp_count_check 0x48`
    const COUNT_CHECK: u32 = 0xfea4_0738;
    /// `rcp_canary_get r3, 0x6c`
    const CANARY_GET: u32 = 0xfe16_373c;
    /// `rcp_canary_check r2, 0x6c`
    const CANARY_CHECK: u32 = 0xfe06_273c;
    /// `rcp_iequal r2, r3`
    const IEQUAL: u32 = 0xfc43_2770;
    /// `rcp_random_byte r3`
    const RANDOM_BYTE: u32 = 0xfe50_3710;
    /// `rcp_panic`
    const PANIC: u32 = 0xee00_0720;

    fn port(dev: &dyn Device) -> Arc<dyn Coprocessor> {
        let Some(Export::Opaque(handle)) = dev.export(COPROCESSOR) else {
            panic!("a coprocessor port");
        };
        Arc::clone(&handle.downcast::<CoprocessorPort>().unwrap().0)
    }

    /// One RP2350 core: `requester` is how the RCP tells the two apart.
    fn core(rcp: &Rcp, n: usize, encodings: &[u32]) -> Harness {
        let requester = RequesterId(10 + n as u32);
        let cfg = RP2350_M33
            .with_coprocessors((1 << 7) | (1 << 4))
            .with_requester(requester);
        let h = Harness::new(cfg, &code(encodings));
        assert!(rcp.attach_processor(n, requester));
        assert!(h.cpu.attach_coprocessor(7, port(rcp)));
        let dcp = Dcp::new(&Props::new()).unwrap();
        assert!(h.cpu.attach_coprocessor(4, port(&dcp)));
        h.enable_faults();
        // What the boot ROM writes: CP7, full access.
        h.ppb_write(CPACR, 0x0000_c000);
        h
    }

    fn rcp() -> Rcp {
        Rcp::new(&Props::new()).unwrap()
    }

    fn nzcv(h: &Harness) -> u32 {
        h.cpu.xpsr() >> 28
    }

    #[test]
    fn core_0_salts_both_and_core_1_sees_its_own_arrive() {
        let dev = rcp();
        let core0 = core(
            &dev,
            0,
            &[STATUS_FLAGS, SALT_CORE0, SALT_CORE1, STATUS_FLAGS],
        );
        // Core 1 polls: status to the flags, `BPL` back while N is clear.
        let core1 = core(&dev, 1, &[STATUS_FLAGS, 0xd5fc, PARK as u32]);
        core0.cpu.set_xpsr(core0.cpu.xpsr() | 0xf000_0000);
        core0.cpu.step();
        assert_eq!(nzcv(&core0), 0, "invalid: every flag clear, V included");
        core1.steps(4);
        assert_eq!(core1.cpu.pc(), ENTRY, "still polling");
        for (r, v) in [
            (0, 0x89ab_cdef),
            (1, 0x0123_4567),
            (2, 0x1111_2222),
            (3, 0x3333_4444),
        ] {
            core0.cpu.set_reg(r, v);
        }
        core0.cpu.step();
        assert!(dev.salted(0) && !dev.salted(1));
        core1.steps(2);
        assert_eq!(core1.cpu.pc(), ENTRY, "core 0's salt is not core 1's");
        core0.steps(2);
        assert_eq!(nzcv(&core0), 0b1010, "valid: N and C");
        assert!(dev.salted(1));
        core1.steps(2);
        assert_eq!(nzcv(&core1), 0b1010);
        assert_eq!(core1.cpu.pc(), ENTRY + 6, "through the branch");
        assert!(dev.fault().is_none());
        assert_eq!((core0.cfsr(), core1.cfsr()), (0, 0));
    }

    #[test]
    fn a_function_prologue_and_epilogue_run_on_the_rcp() {
        let dev = rcp();
        // count_set ; canary_get r3 ; mov r2, r3 ; canary_check r2 ;
        // iequal r2, r3 ; count_check ; random_byte r3
        let h = core(
            &dev,
            0,
            &[
                COUNT_SET,
                CANARY_GET,
                0x461a,
                CANARY_CHECK,
                IEQUAL,
                COUNT_CHECK,
                RANDOM_BYTE,
            ],
        );
        dev.execute(0, rcp_salt(0), false, 0x0123_4567_89ab_cdef, true, 0);
        h.steps(2);
        assert_eq!(h.cpu.reg(3), rcp::canary(0x0123_4567_89ab_cdef, 0x6c));
        h.steps(5);
        assert!(h.cpu.reg(3) <= 0xff);
        assert_eq!(h.cfsr(), 0);
        assert!(dev.fault().is_none());
        assert_eq!(h.cpu.pc(), ENTRY + 26);
    }

    const fn rcp_salt(core: u8) -> rcp::Encoding {
        rcp::Encoding {
            form: rcp::Form::Mcrr,
            opc1: 8,
            opc2: 0,
            crn: 0,
            crm: core,
            crd: 0,
        }
    }

    /// `rcp.nmi<n> -> cpu.nmi`.
    fn wire_nmi(dev: &Rcp, n: usize, to: &Harness) -> Arc<crate::core::wire::Wire> {
        use crate::core::wire::{Wire, WireIdAllocator, WireSource};
        let id = WireIdAllocator::new().alloc();
        let pin = Device::sink(to.cpu.as_ref(), "nmi", &[id]).expect("an nmi pin");
        let wire = Wire::builder()
            .source(id)
            .sink(pin.sink, pin.line)
            .build_shared();
        let port = if n == 0 { "nmi0" } else { "nmi1" };
        Device::connect(dev, port, WireSource::new(Arc::clone(&wire), id)).unwrap();
        wire
    }

    #[test]
    fn a_failed_check_takes_both_cores_to_nmi_and_names_the_instruction() {
        let dev = rcp();
        // mov r2, #1 ; mov r3, #2 ; iequal r2, r3 ; nop
        let core0 = core(&dev, 0, &[0x2201, 0x2302, IEQUAL, 0xbf00, PARK as u32]);
        let core1 = core(&dev, 1, &[0xbf00, 0xbf00, STATUS_FLAGS, PARK as u32]);
        let _w0 = wire_nmi(&dev, 0, &core0);
        let _w1 = wire_nmi(&dev, 1, &core1);
        dev.execute(0, rcp_salt(0), false, 1, true, 0);
        dev.execute(0, rcp_salt(1), false, 2, true, 0);
        core0.steps(3);
        let fault = dev.fault().expect("a fault");
        assert_eq!((fault.core, fault.pc), (0, ENTRY + 4));
        assert_eq!(
            alloc::format!("{fault}"),
            "RCP fault on core 0 at pc 0x00000204: rcp_iequal failed, \
             Rt=0x00000001 Rt2=0x00000002"
        );
        // The instruction completed; the NMI is taken before the next one.
        assert_eq!(core0.cpu.pc(), ENTRY + 8);
        core0.cpu.step();
        assert_eq!(core0.cpu.current_exception(), Exception::NMI);
        // Core 1 did nothing wrong and is in NMI as well.
        assert!(core1.cpu.nmi_asserted());
        core1.cpu.step();
        assert_eq!(core1.cpu.current_exception(), Exception::NMI);
        // A reset of the coprocessor lets both lines go.
        Device::reset(&dev, ResetKind::Warm);
        assert!(!core0.cpu.nmi_asserted() && !core1.cpu.nmi_asserted());
    }

    #[test]
    fn rcp_panic_never_completes_and_the_core_ends_in_the_boot_roms_dead_loop() {
        let dev = rcp();
        let h = core(&dev, 0, &[PANIC, 0xbf00]);
        let _w = wire_nmi(&dev, 0, &h);
        // The boot ROM's NMI and HardFault vectors: `BKPT ; rcp_panic`.
        h.handler(&code(&[0xbe00, PANIC, PANIC]));
        dev.execute(0, rcp_salt(0), false, 1, true, 0);
        h.cpu.step();
        assert_eq!(h.cpu.pc(), ENTRY, "the panic does not complete");
        assert_eq!(dev.fault().unwrap().cause, rcp::Cause::Panic);
        assert_eq!(dev.fault().unwrap().pc, ENTRY);
        h.cpu.step();
        assert_eq!(h.cpu.current_exception(), Exception::NMI);
        assert_eq!(h.cpu.pc(), HANDLER);
        // From there it never comes back: the `BKPT` in the handler would
        // escalate to a HardFault that cannot preempt the NMI, so the core
        // locks up (DDI 0553A.d B3.30.1), and the instruction after the
        // panic is never reached.
        h.cpu.step();
        assert!(
            h.cpu.is_locked_up(),
            "at the BKPT, not after the stack ran out"
        );
        h.steps(400);
        assert!(h.cpu.is_locked_up());
        assert_ne!(h.cpu.current_exception(), Exception::THREAD);
        assert_eq!(dev.fault().unwrap().pc, ENTRY, "the first fault is kept");
    }

    #[test]
    fn an_unwired_fault_spins_on_the_next_rcp_instruction() {
        let dev = rcp();
        let h = core(&dev, 0, &[COUNT_CHECK, 0xbf00, COUNT_SET, PARK as u32]);
        dev.execute(0, rcp_salt(0), false, 1, true, 0);
        h.steps(8);
        assert!(dev.fault().is_some(), "the counter was never 0x48");
        assert_eq!(h.cpu.pc(), ENTRY + 6, "held at count_set");
        assert_eq!(h.cfsr(), 0);
    }

    #[test]
    fn the_rcp_is_nocp_until_cpacr_enables_it() {
        let dev = rcp();
        let h = core(&dev, 0, &[STATUS_FLAGS]);
        h.ppb_write(CPACR, 0);
        h.cpu.step();
        assert_eq!(h.cfsr(), fsr::UF_NOCP);
    }

    #[test]
    fn the_dcp_answers_the_sdks_start_up_instruction() {
        let dev = rcp();
        // mrc p4, #0, r0, c0, c0, #1 ; its `2` twin ; cdp p4, #0, c0, c0, c2, #0
        let h = core(&dev, 0, &[0xee10_0430, 0xfe10_0430, 0xee00_0402]);
        // pico-sdk's `runtime_init_per_core_enable_coprocessors` ORs in
        // CP10, CP4 and CP0; this part has CP4 and CP7 (and no FPU here).
        h.ppb_write(CPACR, h.ppb_read(CPACR) | 0x0030_0303);
        assert_eq!(h.ppb_read(CPACR), 0x0000_c300);
        // `RCMP` on a coprocessor nothing has used: not engaged, and the
        // comparison of nothing with nothing.
        h.cpu.set_reg(0, 0xdead_beef);
        h.cpu.step();
        assert_eq!((h.cfsr(), h.cpu.reg(0)), (0, 0));
        h.cpu.set_reg(0, 0xdead_beef);
        h.cpu.step();
        assert_eq!((h.cfsr(), h.cpu.reg(0)), (0, 0));
        h.cpu.step();
        assert_eq!(h.cfsr(), fsr::UF_UNDEFINSTR, "not a DCP instruction");
    }

    #[test]
    fn a_double_addition_and_a_comparison_run_on_the_dcp() {
        let dev = rcp();
        // The datasheet's table 117, then `dcp_dcmp_m apsr_nzcv, ...`:
        //   mcrr p4, #1, r0, r1, c0     WXUP r0, r1
        //   mcrr p4, #1, r2, r3, c1     WYUP r2, r3
        //   cdp  p4, #0, c0, c0, c1, #0 ADD0
        //   cdp  p4, #1, c0, c0, c1, #0 ADD1
        //   cdp  p4, #8, c0, c0, c0, #1 NRDD
        //   mrrc p4, #1, r0, r1, c0     RDDA r0, r1
        //   mcrr p4, #1, r0, r1, c0     WXUP r0, r1
        //   cdp  p4, #0, c0, c0, c1, #0 ADD0
        //   mrc2 p4, #0, r4, c0, c0, #1 PCMP r4
        //   mrc  p4, #0, APSR_nzcv, c0, c0, #1
        let h = core(
            &dev,
            0,
            &[
                0xec41_0410,
                0xec43_2411,
                0xee00_0401,
                0xee10_0401,
                0xee80_0420,
                0xec51_0410,
                0xec41_0410,
                0xee00_0401,
                0xfe10_4430,
                0xee10_f430,
            ],
        );
        h.ppb_write(CPACR, h.ppb_read(CPACR) | 0x0000_0300);
        let (x, y) = (0.1f64.to_bits(), 0.2f64.to_bits());
        h.cpu.set_reg(0, x as u32);
        h.cpu.set_reg(1, (x >> 32) as u32);
        h.cpu.set_reg(2, y as u32);
        h.cpu.set_reg(3, (y >> 32) as u32);
        for _ in 0..6 {
            h.cpu.step();
        }
        assert_eq!(h.cfsr(), 0);
        let sum = u64::from(h.cpu.reg(0)) | u64::from(h.cpu.reg(1)) << 32;
        assert_eq!(sum, 0x3fd3_3333_3333_3334, "0.1 + 0.2, correctly rounded");
        // 0.30000000000000004 against 0.2: engaged, and greater.
        for _ in 0..3 {
            h.cpu.step();
        }
        assert_eq!(h.cpu.reg(4), 0xa000_0000, "N: engaged; C: X >= Y");
        h.cpu.step();
        assert_eq!(nzcv(&h), 0b1010);
        assert_eq!(h.cfsr(), 0);
    }
}

#[test]
fn an_event_not_yet_taken_survives_a_snapshot() {
    let h = Harness::m33(&[WFE, PARK]);
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    h.cpu.signal_event();
    let bytes = snapshot(&h.cpu);
    let fresh = Harness::m33(&[WFE, PARK]);
    restore(&fresh.cpu, &bytes);
    assert!(!fresh.cpu.is_asleep());
    // And the original, stepped, is where the restored one is.
    h.cpu.step();
    fresh.cpu.step();
    assert_eq!(h.cpu.regs(), fresh.cpu.regs());
    assert_eq!(snapshot(&h.cpu), snapshot(&fresh.cpu));
}
