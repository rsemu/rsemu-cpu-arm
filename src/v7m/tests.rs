//! Unit tests for the ARMv7E-M core.
//!
//! These are the tests that say something about *one* mechanism: a decode
//! rule, a flag, an exception sequence. The two suites that say something
//! about the core as a whole are elsewhere — the differential against
//! `cpu::arm::aprofile` in `differential.rs` and the built corpus in
//! `conformance.rs` — and neither replaces the other.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use ::core::sync::atomic::{AtomicU32, Ordering};

use rsemu_core::device::Device;
use rsemu_core::props::{Props, Value};
use rsemu_core::space::{
    AccessConstraints, AddressSpace, MemAttrs, MemOps, MemResult, RamStore, Region,
    UnassignedPolicy,
};
use rsemu_core::spin;
use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};
use rsemu_core::value::{Endian, Width};

use super::isa::{
    Cond, DpOp, Insn, MemOffset, Operand, ShiftType, Size, decode, decode_imm_shift, is_32bit,
    thumb_expand_imm,
};
use super::sys::{
    Access, DEMCR, DEMCR_TRCENA, DWT_CTRL, DWT_CTRL_CYCCNTENA, DWT_CTRL_FIXED, DWT_CYCCNT,
    DWT_PCSR, Exception, Sys, bit_band_target, ccr, control, exc_return, fsr, in_ppb, shcsr,
};
use super::*;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// Where the test harness puts the vector table and the code.
const VECTORS: u32 = 0;
/// Where the harness starts executing.
const ENTRY: u32 = 0x200;
/// The initial stack pointer.
const STACK: u32 = 0x1000;
/// How much RAM a harness gets.
const RAM: u64 = 0x4000;
/// Where the harness maps its second RAM: the base of the bit-band region on
/// a Cortex-M3 or M4, so that the alias at `0x22000000` has something to
/// alias. A real part puts its SRAM here for exactly that reason.
const SRAM: u32 = 0x2000_0000;
/// How much RAM lives at [`SRAM`].
const SRAM_LEN: u64 = 0x1000;
/// Where the harness maps its counting register, inside the peripheral
/// bit-band region.
const COUNTER: u32 = 0x4002_0000;
/// One `LDR r0,[r1]` followed by a `B .`, for [`Harness::read_via_cpu`].
const LOAD_GADGET: u32 = 0x180;
/// One `STR r0,[r1]` followed by a `B .`, for [`Harness::write_via_cpu`].
const STORE_GADGET: u32 = 0x184;

/// An MMIO register that counts the accesses it serves.
///
/// A bit-band write is a read-modify-write, and the thing worth asserting
/// about it is that the device underneath sees *one* read and *one* write —
/// not two reads because the model asked twice, and not a read the debug path
/// also took.
#[derive(Debug, Default)]
struct CountingRegister {
    value: AtomicU32,
    reads: AtomicU32,
    writes: AtomicU32,
}

impl MemOps for CountingRegister {
    fn read(&self, _offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        if !attrs.debug {
            self.reads.fetch_add(1, Ordering::Relaxed);
        }
        dst.copy_from_slice(&self.value.load(Ordering::Relaxed).to_le_bytes());
        Ok(())
    }

    fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(src);
        self.value
            .store(u32::from_le_bytes(bytes), Ordering::Relaxed);
        self.writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// A genuine thirty-two-bit register: one width, naturally aligned.
    ///
    /// Said deliberately. A bit-band read-modify-write that tried to do its
    /// work a byte at a time — which the mapping's own arithmetic invites,
    /// since it is stated in bytes and bits-within-a-byte — would be refused
    /// here, and most peripheral registers are this shape.
    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::word(Width::U32, Endian::Little)
    }
}

/// A core with RAM, a vector table, and the given halfwords at [`ENTRY`].
struct Harness {
    cpu: Arc<ArmV7m>,
    ram: Arc<RamStore>,
    /// The RAM at [`SRAM`].
    sram: Arc<RamStore>,
    /// The register at [`COUNTER`], on a harness built with one.
    counter: Option<Arc<CountingRegister>>,
    /// The spin detector, on a harness built with one
    /// ([`Harness::m4_with_spin_detector`]).
    spin: Option<Arc<spin::Detector>>,
}

impl Harness {
    fn new(cfg: Config, code: &[u16]) -> Harness {
        Harness::build(cfg, code, false)
    }

    /// The same harness with a [`CountingRegister`] mapped at [`COUNTER`].
    fn with_counter(cfg: Config, code: &[u16]) -> Harness {
        Harness::build(cfg, code, true)
    }

    fn build(cfg: Config, code: &[u16], counter: bool) -> Harness {
        let ram = Arc::new(RamStore::new(RAM));
        ram.write_at(u64::from(VECTORS), &STACK.to_le_bytes())
            .unwrap();
        ram.write_at(u64::from(VECTORS) + 4, &(ENTRY | 1).to_le_bytes())
            .unwrap();
        // Every other vector points at a `B .` at 0x100, so an unexpected
        // exception parks rather than running off into whatever was there.
        ram.write_at(0x100, &0xe7feu16.to_le_bytes()).unwrap();
        for n in 2..48u64 {
            ram.write_at(n * 4, &0x101u32.to_le_bytes()).unwrap();
        }
        for (i, half) in code.iter().enumerate() {
            ram.write_at(u64::from(ENTRY) + (i as u64) * 2, &half.to_le_bytes())
                .unwrap();
        }
        // The two one-instruction gadgets `read_via_cpu` and `write_via_cpu`
        // branch to, each parked behind a `B .` so a step that does not fault
        // lands somewhere harmless.
        for (at, insn) in [(LOAD_GADGET, 0x6808u16), (STORE_GADGET, 0x6008)] {
            ram.write_at(u64::from(at), &insn.to_le_bytes()).unwrap();
            ram.write_at(u64::from(at) + 2, &0xe7feu16.to_le_bytes())
                .unwrap();
        }
        let sram = Arc::new(RamStore::new(SRAM_LEN));
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .unwrap();
        space
            .topology()
            .map(Region::ram("sram", Arc::clone(&sram)), u64::from(SRAM))
            .unwrap();
        let counter = counter.then(|| {
            let ops = Arc::new(CountingRegister::default());
            space
                .topology()
                .map(
                    Region::io("counter", 4, Arc::clone(&ops) as Arc<dyn MemOps>),
                    u64::from(COUNTER),
                )
                .unwrap();
            ops
        });
        let cpu = Arc::new(ArmV7m::new(cfg));
        cpu.attach_space(Arc::new(space));
        // Consume the reset sequence.
        cpu.step();
        Harness {
            cpu,
            ram,
            sram,
            counter,
            spin: None,
        }
    }

    /// A Cortex-M4 running `code`.
    fn m4(code: &[u16]) -> Harness {
        Harness::new(Config::CORTEX_M4, code)
    }

    /// The same harness with a spin detector armed at `threshold` consecutive
    /// loads (`core::spin`).
    ///
    /// The detector is attached the way a machine attaches one — through
    /// [`Device::set_spin_detector`] — so this exercises the same route a board
    /// takes, not a back door into the core.
    fn m4_with_spin_detector(code: &[u16], threshold: u64) -> Harness {
        let mut h = Harness::m4(code);
        let detector = spin::Detector::new(threshold);
        h.cpu.set_spin_detector(0, Some(Arc::clone(&detector)));
        h.spin = Some(detector);
        h
    }

    /// What the detector has found.
    fn spin_events(&self) -> Vec<rsemu_core::trace::Event> {
        self.spin.as_ref().map_or_else(Vec::new, |d| d.events())
    }

    /// A word of guest state, read out of band rather than through the core.
    ///
    /// The private peripheral bus is answered by the core's own system block
    /// — there is nothing in the address space to read — so it is routed to
    /// [`Sys`] with the debug flag set, which is what keeps a test's own
    /// `word` call from clearing `SYST_CSR.COUNTFLAG` under the test.
    fn word(&self, addr: u32) -> u32 {
        if in_ppb(addr) {
            return self.cpu.with_sys(|s| s.read_word(addr, true).unwrap_or(0));
        }
        let (store, at) = self.store_for(addr);
        let mut v = 0u32;
        for k in 0..4 {
            v |= u32::from(store.read_u8(at + k).unwrap()) << (8 * k);
        }
        v
    }

    fn set_word(&self, addr: u32, value: u32) {
        if in_ppb(addr) {
            self.cpu.with_sys(|s| s.write_word(addr, value));
            return;
        }
        let (store, at) = self.store_for(addr);
        store.write_at(at, &value.to_le_bytes()).unwrap();
    }

    /// Which backing store holds `addr`, and at what offset.
    fn store_for(&self, addr: u32) -> (&Arc<RamStore>, u64) {
        if addr >= SRAM {
            (&self.sram, u64::from(addr - SRAM))
        } else {
            (&self.ram, u64::from(addr))
        }
    }

    /// Load a word from `addr` **through the core**, so the MPU, the private
    /// peripheral bus and the bit-band alias all apply.
    ///
    /// One real `LDR`, not a back door: the whole point of the bit-band tests
    /// is what the core's own data path does with an address, and a harness
    /// that reached around it would test nothing.
    fn read_via_cpu(&self, addr: u32) -> u32 {
        self.via_cpu(LOAD_GADGET, addr, 0).0
    }

    /// Store `value` to `addr` through the core. See [`Harness::read_via_cpu`].
    fn write_via_cpu(&self, addr: u32, value: u32) {
        let (_, faulted) = self.via_cpu(STORE_GADGET, addr, value);
        assert!(!faulted, "the store to {addr:#x} faulted");
    }

    /// Whether a load from `addr` through the core faults.
    fn read_via_cpu_faults(&self, addr: u32) -> bool {
        self.via_cpu(LOAD_GADGET, addr, 0).1
    }

    /// Run one gadget with `r1 = addr` and `r0 = value`, restoring the
    /// registers and any fault bookkeeping afterwards so the caller can do it
    /// again.
    fn via_cpu(&self, gadget: u32, addr: u32, value: u32) -> (u32, bool) {
        let saved = self.cpu.regs();
        self.cpu.set_reg(0, value);
        self.cpu.set_reg(1, addr);
        self.cpu.set_pc(gadget);
        self.cpu.step();
        let out = self.cpu.reg(0);
        // "Did it fault" is asked of the exception the step entered rather
        // than of the bus-fault counter: an MPU refusal is a MemManage and
        // never reaches the bus, so the counter would say no.
        let faulted = self.cpu.current_exception() != Exception::THREAD;
        self.cpu.set_regs(saved);
        if faulted {
            // A handler is active and `CFSR` holds why. Neither is what the
            // caller asked about, so neither is left behind for the next call
            // to trip over.
            self.cpu.with_sys(|s| {
                s.cfsr = 0;
                s.hfsr = 0;
                s.active = [0; Exception::COUNT / 32];
            });
        }
        (out, faulted)
    }
}

/// Split a thirty-two-bit encoding into the two halfwords a fetch sees.
const fn wide(encoding: u32) -> [u16; 2] {
    [(encoding >> 16) as u16, encoding as u16]
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

#[test]
fn the_three_escape_prefixes_start_a_wide_instruction() {
    // `0b11100` is the sixteen-bit unconditional branch, which is exactly why
    // the test is not "the top three bits are ones".
    assert!(!is_32bit(0xe000));
    assert!(!is_32bit(0xe7ff));
    assert!(is_32bit(0xe800));
    assert!(is_32bit(0xf000));
    assert!(is_32bit(0xffff));
}

#[test]
fn thumb_expand_imm_covers_both_halves_of_its_encoding() {
    // The four replication patterns leave the carry alone.
    assert_eq!(thumb_expand_imm(0x0ab), (0x0000_00ab, None));
    assert_eq!(thumb_expand_imm(0x1ab), (0x00ab_00ab, None));
    assert_eq!(thumb_expand_imm(0x2ab), (0xab00_ab00, None));
    assert_eq!(thumb_expand_imm(0x3ab), (0xabab_abab, None));
    // The rotated half forces bit 7 set and reports bit 31 of the result.
    let (value, carry) = thumb_expand_imm(0x87f);
    assert_eq!(value, 0x00ff_0000);
    assert_eq!(carry, Some(false));
    let (value, carry) = thumb_expand_imm(0x400);
    assert_eq!(value, 0x8000_0000);
    assert_eq!(carry, Some(true));
}

#[test]
fn decode_imm_shift_rewrites_the_three_zero_amounts() {
    assert_eq!(decode_imm_shift(0, 0).ty, ShiftType::Lsl);
    assert_eq!(decode_imm_shift(0, 0).amount, 0);
    assert_eq!(decode_imm_shift(1, 0).amount, 32, "LSR #0 means LSR #32");
    assert_eq!(decode_imm_shift(2, 0).amount, 32, "ASR #0 means ASR #32");
    assert_eq!(decode_imm_shift(3, 0).ty, ShiftType::Rrx, "ROR #0 is RRX");
    assert_eq!(decode_imm_shift(3, 5).ty, ShiftType::Ror);
}

#[test]
fn the_sixteen_bit_encodings_decode_to_what_they_say() {
    assert_eq!(
        decode(0x2042, 0),
        Insn::DataProc {
            op: DpOp::Mov,
            s: true,
            rd: 0,
            rn: 0,
            operand: Operand::Imm {
                value: 0x42,
                carry: None
            },
        }
    );
    assert_eq!(decode(0x4770, 0), Insn::Bx { rm: 14 });
    assert_eq!(
        decode(0xb10a, 0),
        Insn::Cbz {
            nonzero: false,
            rn: 2,
            offset: 2
        }
    );
    assert_eq!(
        decode(0xbf18, 0),
        Insn::It {
            cond: Cond(1),
            mask: 8
        }
    );
    assert_eq!(
        decode(0xbf00, 0),
        Insn::Hint {
            op: isa::HintOp::Nop
        }
    );
    assert_eq!(decode(0xdf07, 0), Insn::Svc { imm: 7 });
    assert_eq!(decode(0xde00, 0), Insn::Udf { imm: 0 });
}

#[test]
fn the_wide_encodings_decode_to_what_they_say() {
    // `MOV.W r1, #0xab`
    let [a, b] = wide(0xf04f_01ab);
    assert_eq!(
        decode(a, b),
        Insn::DataProc {
            op: DpOp::Mov,
            s: false,
            rd: 1,
            rn: 0,
            operand: Operand::Imm {
                value: 0xab,
                carry: None
            },
        }
    );
    // `CMP.W r12, #0` aliases `SUB` with `Rd == PC`.
    let [a, b] = wide(0xf1bc_0f00);
    assert!(matches!(
        decode(a, b),
        Insn::DataProc {
            op: DpOp::Cmp,
            rn: 12,
            ..
        }
    ));
    // `CLZ r3, r1`
    let [a, b] = wide(0xfab1_f381);
    assert_eq!(
        decode(a, b),
        Insn::Misc {
            op: isa::MiscOp::Clz,
            rd: 3,
            rm: 1
        }
    );
    // `PKHTB r3, r1, r2, ASR #16` — `tb` is hw2 bit 5, not bit 4.
    let [a, b] = wide(0xeac1_4322);
    assert!(matches!(
        decode(a, b),
        Insn::Pkh {
            tb: true,
            rd: 3,
            rn: 1,
            rm: 2,
            ..
        }
    ));
    // `SADD16 r3, r1, r2`
    let [a, b] = wide(0xfa91_f302);
    assert_eq!(
        decode(a, b),
        Insn::Simd {
            mode: isa::SimdMode::Signed,
            shape: isa::SimdShape::Add16,
            rd: 3,
            rn: 1,
            rm: 2
        }
    );
    // `LDR.W r1, [r0, #4]`
    let [a, b] = wide(0xf8d0_1004);
    assert_eq!(
        decode(a, b),
        Insn::LoadStore {
            load: true,
            size: Size::Word,
            signed: false,
            rt: 1,
            rn: 0,
            offset: MemOffset::Imm(4),
            index: true,
            add: true,
            wback: false,
            unpriv: false,
        }
    );
    // `TBB [pc, r2]`
    let [a, b] = wide(0xe8df_f002);
    assert_eq!(
        decode(a, b),
        Insn::TableBranch {
            rn: 15,
            rm: 2,
            half: false
        }
    );
    // `BPL.W +0x134`: imm6 is hw1[5:0], and the condition in hw1[9:6] must
    // not leak into the offset. Decoding it as +0x5134 sent STM32 HAL
    // clock-config code into a literal pool.
    let [a, b] = wide(0xf140_809a);
    assert_eq!(
        decode(a, b),
        Insn::Branch {
            cond: Some(Cond(0b0101)),
            offset: 0x134
        }
    );
    // `BNE.W -0x3c` with a non-zero imm6: hw1 = S=1, cond=0001, imm6=0x3f.
    let [a, b] = wide(0xf47f_afe2);
    assert_eq!(
        decode(a, b),
        Insn::Branch {
            cond: Some(Cond(0b0001)),
            offset: -0x3c
        }
    );
    // A coprocessor encoding is distinct from an undefined one: the fault
    // differs, and firmware reads exactly that bit to find out there is no
    // coprocessor. Fourteen is the debug one, which nothing here implements
    // whatever features are on; coprocessor ten is the FPU, and where that is
    // compiled in it decodes to a real instruction instead.
    let [a, b] = wide(0xee00_0e10);
    assert!(matches!(decode(a, b), Insn::Coproc { cp: 14, .. }));
    let [a, b] = wide(0xeeb0_0a40);
    #[cfg(not(feature = "cpu-arm-v7m-fp"))]
    assert!(matches!(decode(a, b), Insn::Coproc { cp: 10, .. }));
    #[cfg(feature = "cpu-arm-v7m-fp")]
    assert!(matches!(decode(a, b), Insn::Fp(_)));
}

#[test]
fn the_disassembler_and_the_decoder_are_the_same_description() {
    let show = |encoding: u32| {
        let [a, b] = wide(encoding);
        format!("{}", decode(a, b))
    };
    let show16 = |half: u16| format!("{}", decode(half, 0));
    assert_eq!(show16(0x2042), "MOVS r0, #66");
    assert_eq!(show16(0x4770), "BX lr");
    assert_eq!(show16(0xb510), "PUSH {r4, lr}");
    assert_eq!(show16(0xbd10), "POP {r4, pc}");
    assert_eq!(show16(0xbf18), "IT NE");
    assert_eq!(show(0xfab1_f381), "CLZ r3, r1");
    assert_eq!(show(0xfa91_f302), "SADD16 r3, r1, r2");
    assert_eq!(show(0xf8d0_1004), "LDR r1, [r0, #4]");
    assert_eq!(show(0xfb02_f303), "MUL r3, r2, r3");
    assert_eq!(show(0xf364_0207), "BFI r2, r4, #0, #8");
    // `QADD Rd, Rm, Rn` — the doubled operand of the QD forms is last.
    assert_eq!(show(0xfa81_f382), "QADD r3, r2, r1");
}

#[test]
fn an_it_block_disassembles_with_its_then_and_else_letters() {
    // `ITTEE EQ` is condition 0000 with mask 0111.
    assert_eq!(format!("{}", decode(0xbf07, 0)), "ITTEE EQ");
    // `ITE NE` is condition 0001 with mask 0100: the terminating one is bit
    // 2, and the bit above it differs from the condition's low bit, so the
    // second slot is an `E`.
    assert_eq!(format!("{}", decode(0xbf14, 0)), "ITE NE");
    assert_eq!(format!("{}", decode(0xbf1c, 0)), "ITT NE");
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

#[test]
fn reset_takes_sp_and_pc_from_the_vector_table() {
    let h = Harness::m4(&[0xbf00]);
    assert_eq!(h.cpu.pc(), ENTRY);
    assert_eq!(h.cpu.msp(), STACK);
    assert!(!h.cpu.regs().in_handler());
}

#[test]
fn a_reset_vector_with_bit_zero_clear_is_an_invalid_state_fault() {
    let ram = Arc::new(RamStore::new(RAM));
    ram.write_at(0, &STACK.to_le_bytes()).unwrap();
    // No Thumb bit: the architecture loads `EPSR.T` from it, and executing
    // with `T` clear is a UsageFault (DDI 0403 B1.5.5).
    ram.write_at(4, &ENTRY.to_le_bytes()).unwrap();
    ram.write_at(0x100, &0xe7feu16.to_le_bytes()).unwrap();
    for n in 2..48u64 {
        ram.write_at(n * 4, &0x101u32.to_le_bytes()).unwrap();
    }
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .unwrap();
    let cpu = ArmV7m::new(Config::CORTEX_M4);
    cpu.attach_space(Arc::new(space));
    cpu.step();
    assert_eq!(cpu.xpsr() & xpsr::T, 0);
    cpu.step();
    assert!(cpu.with_sys(|s| s.cfsr & fsr::UF_INVSTATE != 0));
}

#[test]
fn the_pc_reads_as_the_instruction_plus_four_in_both_widths() {
    // `ADD r0, pc, #0` then the wide `ADD.W r1, pc, #0` — both must see the
    // same rule, which is what makes a literal pool work.
    let h = Harness::m4(&[0xa000, 0xf20f_0100u32 as u16, 0]);
    h.step_and(|_| {});
    assert_eq!(h.cpu.reg(0), (ENTRY + 4) & !3);
}

impl Harness {
    fn step_and(&self, f: impl FnOnce(&ArmV7m)) {
        self.cpu.step();
        f(&self.cpu);
    }
}

#[test]
fn an_it_block_suppresses_the_flags_of_its_sixteen_bit_slots() {
    // `MOVS r1, #0` ; `CMP r1, #0` ; `ITT EQ` ; `MOVEQ r2, #2` ;
    // `MOVEQ r3, #3`
    //
    // Both slots must run. If the first one set the flags — as the same
    // encoding does outside an IT block — `Z` would clear and the second
    // slot would be skipped, which is the bug this asserts against.
    let h = Harness::m4(&[0x2100, 0x2900, 0xbf04, 0x2202, 0x2303]);
    for _ in 0..5 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.reg(2), 2);
    assert_eq!(h.cpu.reg(3), 3);
}

#[test]
fn an_it_block_runs_its_else_slots_when_the_condition_fails() {
    // `MOVS r1, #1` ; `CMP r1, #0` ; `ITE EQ` ; `MOVEQ r2, #2` ;
    // `MOVNE r3, #3`
    let h = Harness::m4(&[0x2101, 0x2900, 0xbf0c, 0x2202, 0x2303]);
    for _ in 0..5 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.reg(2), 0);
    assert_eq!(h.cpu.reg(3), 3);
}

#[test]
fn unaligned_access_works_unless_ccr_says_otherwise() {
    // `LDR.W r1, [r0]`
    let h = Harness::m4(&wide(0xf8d0_1000));
    h.set_word(0x800, 0x1122_3344);
    h.set_word(0x804, 0x5566_7788);
    h.cpu.set_reg(0, 0x801);
    h.cpu.step();
    assert_eq!(h.cpu.reg(1), 0x8811_2233);

    // The same access with `CCR.UNALIGN_TRP` set is a UsageFault.
    let h = Harness::m4(&wide(0xf8d0_1000));
    h.set_word(0x800, 0x1122_3344);
    h.cpu.set_reg(0, 0x801);
    h.cpu.with_sys(|s| s.ccr |= ccr::UNALIGN_TRP);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNALIGNED != 0));
}

#[test]
fn a_block_transfer_is_always_word_aligned() {
    // `LDMIA r0, {r1, r2}` with an unaligned base faults whatever
    // `UNALIGN_TRP` says: the architecture never splits these.
    let h = Harness::m4(&wide(0xe890_0006));
    h.cpu.set_reg(0, 0x802);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNALIGNED != 0));
}

#[test]
fn a_branch_to_an_even_address_is_an_invalid_state_fault() {
    // `BX r0` with bit 0 clear asks for ARM state, which this architecture
    // does not have.
    // `BXWritePC` clears `EPSR.T` and branches; it is the *next*
    // instruction that faults (DDI 0403 A2.3.1), so the frame holds the
    // target and a clear `T`, and a handler can see where the branch went.
    let h = Harness::m4(&[0x4700]);
    h.cpu.set_reg(0, 0x380);
    h.set_word(6 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.pc(), 0x380);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_INVSTATE != 0));
    let sp = h.cpu.msp();
    assert_eq!(h.word(sp + 24), 0x380);
    assert_eq!(h.word(sp + 28) & xpsr::T, 0);
}

#[test]
fn the_exclusive_monitor_lets_exactly_one_store_through() {
    // `LDREX r1, [r0]` ; `STREX r2, r3, [r0]` ; `STREX r4, r3, [r0]`
    let mut code = Vec::new();
    code.extend_from_slice(&wide(0xe850_1f00));
    code.extend_from_slice(&wide(0xe840_3200));
    code.extend_from_slice(&wide(0xe840_3400));
    let h = Harness::m4(&code);
    h.cpu.set_reg(0, 0x900);
    h.cpu.set_reg(3, 0xabcd);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.reg(2), 0, "the tagged store succeeds");
    assert_eq!(h.word(0x900), 0xabcd);
    h.cpu.step();
    assert_eq!(h.cpu.reg(4), 1, "the tag is consumed");
}

#[test]
fn wfi_sleeps_and_an_interrupt_wakes_it() {
    let h = Harness::m4(&[0xbf30, 0xbf00]);
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    let before = h.cpu.cycles();
    h.cpu.step();
    assert!(h.cpu.is_asleep(), "still asleep with nothing pending");
    assert!(h.cpu.cycles() > before, "a sleeping core still spends time");
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert!(!h.cpu.is_asleep());
}

/// The event register (`SEV` sets it, `WFE` consumes it).
fn event(h: &Harness) -> bool {
    h.cpu.session.lock().state.event
}

/// `SCR`, and its two bits the sleep tests set.
const SCR: u32 = 0xe000_ed10;
const SLEEPONEXIT: u32 = 1 << 1;
const SEVONPEND: u32 = 1 << 4;
/// `NVIC_IPR0`: IRQ0's priority is its low byte.
const NVIC_IPR0: u32 = 0xe000_e400;

#[test]
fn wfi_stays_asleep_for_a_disabled_or_basepri_masked_interrupt() {
    let h = Harness::m4(&[0xbf30, 0xe7fe]); // WFI ; B .
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    // Pending, but not enabled: nothing that could preempt (B1.5.19).
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert!(h.cpu.is_asleep(), "a disabled interrupt does not wake WFI");
    // Enabled, but below BASEPRI. Only PRIMASK is set aside by the WFI
    // wake-up test, so BASEPRI still holds it off.
    h.set_word(NVIC_IPR0, 0x80);
    let mut regs = h.cpu.regs();
    regs.basepri = 0x40;
    h.cpu.set_regs(regs);
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.step();
    assert!(h.cpu.is_asleep(), "BASEPRI holds off WFI");
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    // Lift BASEPRI and it is taken.
    let mut regs = h.cpu.regs();
    regs.basepri = 0;
    h.cpu.set_regs(regs);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    assert!(!h.cpu.is_asleep());
}

#[test]
fn wfi_inside_cpsid_wakes_and_continues_without_taking_the_interrupt() {
    // CPSID i ; WFI ; MOVS r0,#1 ; CPSIE i ; B . — the tickless-idle shape.
    let h = Harness::m4(&[0xb672, 0xbf30, 0x2001, 0xb662, 0xe7fe]);
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.step();
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    h.cpu.pend_irq(0);
    h.cpu.step(); // wakes, and runs the MOVS
    assert!(!h.cpu.is_asleep());
    assert_eq!(h.cpu.reg(0), 1);
    assert_eq!(
        h.cpu.current_exception(),
        Exception::THREAD,
        "masked: not taken yet"
    );
    h.cpu.step(); // CPSIE i
    h.cpu.step(); // and now it is
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
}

#[test]
fn wfe_consumes_a_pending_event_and_sev_sets_one() {
    // SEV ; WFE ; WFE ; B .
    let h = Harness::m4(&[0xbf40, 0xbf20, 0xbf20, 0xe7fe]);
    h.cpu.session.lock().state.event = false;
    h.cpu.step();
    assert!(event(&h));
    h.cpu.step(); // returns at once
    assert!(!event(&h));
    assert!(!h.cpu.is_asleep());
    h.cpu.step();
    assert!(h.cpu.is_asleep(), "the second WFE sleeps");
}

#[test]
fn without_sevonpend_a_masked_pend_leaves_wfe_asleep() {
    // CPSID i ; WFE ; MOVS r0,#1 ; B .
    let h = Harness::m4(&[0xb672, 0xbf20, 0x2001, 0xe7fe]);
    h.cpu.session.lock().state.event = false;
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.step();
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    // Enabled, but PRIMASK stops it preempting, and that is all WFE wakes
    // on besides the event register (B1.5.18).
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    assert_ne!(h.cpu.reg(0), 1);
}

#[test]
fn sevonpend_makes_even_a_masked_pend_wake_wfe() {
    // CPSID i ; WFE ; MOVS r0,#1 ; B .
    let code = [0xb672, 0xbf20, 0x2001, 0xe7fe];
    let h = Harness::m4(&code);
    h.cpu.session.lock().state.event = false;
    h.set_word(SCR, SEVONPEND);
    h.cpu.step();
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    h.cpu.pend_irq(0); // not even enabled
    h.cpu.step();
    assert!(!h.cpu.is_asleep());
    assert_eq!(h.cpu.reg(0), 1);

    // The same through an interrupt input, which the step itself pends.
    let h = Harness::m4(&code);
    h.cpu.session.lock().state.event = false;
    h.set_word(SCR, SEVONPEND);
    h.cpu.step();
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    h.cpu.set_irq(3, true);
    h.cpu.step();
    assert_eq!(h.cpu.reg(0), 1);
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);

    // And WFI is not WFE: the event it sets does not end that sleep.
    let h = Harness::m4(&[0xb672, 0xbf30, 0x2001, 0xe7fe]);
    h.set_word(SCR, SEVONPEND);
    h.cpu.step();
    h.cpu.step();
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert!(event(&h));
    assert!(h.cpu.is_asleep());
}

#[test]
fn sevonpend_counts_a_held_input_once_across_wfe() {
    // The input arrives either at WFE itself or before a steady ADD.
    // The first WFE consumes its event. The second must sleep even with
    // the disabled IRQ still high and pending.
    for skip in [0, 1] {
        let h = Harness::m4(&[0x3201, 0xbf20, 0xbf20, 0x2001][skip..]);
        h.set_word(SCR, SEVONPEND);
        h.cpu.session.lock().state.event = false;
        h.cpu.set_irq(3, true);
        h.cpu.run(8);
        assert!(h.cpu.is_asleep());
        assert_eq!(h.cpu.reg(15), ENTRY + 6 - 2 * skip as u32);
        assert!(!event(&h));
    }
}

#[test]
fn sevonpend_catches_a_store_or_timer_wrap_mid_budget() {
    // MOVS r0,#1 ; ADDS r2,#1 ; STR r0,[r1] ; WFE ; ADDS r2,#1 ; WFE
    for addr in [0xe000_e200, SRAM] {
        let h = Harness::m4(&[0x2001, 0x3201, 0x6008, 0xbf20, 0x3201, 0xbf20]);
        h.set_word(SCR, SEVONPEND);
        h.cpu.set_reg(1, addr);
        h.cpu.session.lock().state.event = false;
        if addr == SRAM {
            // Wrap at the end of the ordinary store, with SysTick masked.
            h.cpu.session.lock().state.primask = true;
            h.cpu.with_sys(|s| {
                s.syst_rvr = 100;
                s.syst_cvr = 4;
                s.syst_csr = 0b111;
            });
        }
        // Otherwise the store pends disabled IRQ0 through NVIC_ISPR0.
        h.cpu.run(10);
        assert_eq!(h.cpu.reg(2), 2);
        assert_eq!(h.cpu.reg(15), ENTRY + 12);
        assert!(h.cpu.is_asleep());
        assert!(!event(&h));
    }
}

#[test]
fn an_exception_return_sets_the_event_register() {
    let h = Harness::m4(&[0xbf00, 0xe7fe]);
    h.set_word(14 * 4, 0x301); // PendSV
    h.set_word(0x300, 0x4770); // BX lr
    h.set_word(0xe000_ed04, 1 << 28); // ICSR.PENDSVSET
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::PEND_SV);
    // Entry set it too; clear it, so the return is what is measured.
    h.cpu.session.lock().state.event = false;
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert!(event(&h));
}

#[test]
fn sleeponexit_goes_back_to_sleep_after_the_last_handler() {
    let h = Harness::m4(&[0x2001, 0xe7fe]); // MOVS r0,#1 — must never run
    h.set_word(SCR, SLEEPONEXIT);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0x4770); // BX lr
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.pend_irq(0);
    h.cpu.step(); // entry
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.step(); // BX lr: back to Thread, and to sleep
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert!(h.cpu.is_asleep());
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    assert_ne!(h.cpu.reg(0), 1);
    // The next interrupt is still delivered.
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
}

#[test]
fn a_wfe_sleep_survives_a_snapshot_as_a_wfe_sleep() {
    // CPSID i ; WFE — then an enabled interrupt PRIMASK masks, which ends a
    // WFI but not a WFE. The restored core has to know which it is in.
    let h = Harness::m4(&[0xb672, 0xbf20, 0x2001, 0xe7fe]);
    h.cpu.session.lock().state.event = false;
    h.cpu.step();
    h.cpu.step();
    assert!(h.cpu.is_asleep());

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        Device::save(h.cpu.as_ref(), &mut chunk).unwrap();
    }
    let bytes = writer.to_vec().unwrap();
    let restored = Harness::m4(&[0xb672, 0xbf20, 0x2001, 0xe7fe]);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
        .unwrap();
    Device::load(restored.cpu.as_ref(), &mut chunk.reader()).unwrap();

    assert!(restored.cpu.is_asleep());
    restored
        .cpu
        .with_sys(|s| s.set_enable(Exception::IRQ0, true));
    restored.cpu.pend_irq(0);
    restored.cpu.step();
    assert!(restored.cpu.is_asleep(), "still in WFE");
    assert_ne!(restored.cpu.reg(0), 1);
}

#[test]
fn a_bkpt_in_the_hardfault_handler_locks_the_core_up() {
    // pico-sdk's `isr_hardfault` is a lone `BKPT`: a program that returns
    // from `main` reaches it through `exit` and stops there, rather than
    // stacking frames until it runs off the bottom of RAM.
    let h = Harness::m4(&[0xbe00]);
    h.set_word(3 * 4, ENTRY | 1);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    let sp = h.cpu.reg(13);
    h.cpu.step();
    assert!(h.cpu.is_locked_up());
    assert_eq!(h.cpu.reg(13), sp, "nothing more was stacked");
}

#[test]
fn svc_that_cannot_preempt_escalates_to_hardfault() {
    // `CPSID i` ; `SVC #0` ; `B .`. With PRIMASK set the execution priority
    // is 0, SVCall's is 0 too, and a synchronous exception that cannot be
    // taken escalates (DDI 0403E B1.5.4) — it is not left pending.
    let h = Harness::m4(&[0xb672, 0xdf00, 0xe7fe]);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert!(!h.cpu.with_sys(|s| s.is_pending(Exception::SVCALL)));
    assert!(h.cpu.with_sys(|s| s.hfsr & fsr::HF_FORCED != 0));
}

#[test]
fn svc_from_a_handler_of_equal_priority_escalates() {
    // IRQ0 and SVCall both at 0x80; the handler's `SVC #0` cannot preempt
    // its own priority level.
    let h = Harness::m4(&[0xe7fe]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0xe7fe_df00); // `SVC #0` ; `B .`
    h.set_word(0xe000_ed1c, 0x80 << 24); // SHPR2: SVCall
    h.set_word(0xe000_e400, 0x80); // NVIC_IPR0: IRQ0
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.pend_irq(0);
    for _ in 0..3 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert!(h.cpu.with_sys(|s| s.hfsr & fsr::HF_FORCED != 0));
}

#[test]
fn svc_inside_hardfault_is_lockup_not_a_hang() {
    // An SVC in the HardFault handler has nowhere to escalate to: lockup
    // (DDI 0403E B1.5.15), not a pending SVCall that is never taken.
    let h = Harness::m4(&[0xe7fe]);
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0xe7fe_df00); // `SVC #0` ; `B .`
    h.cpu
        .with_sys(|s| s.set_pending(Exception::HARD_FAULT, true));
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    h.cpu.step();
    assert!(h.cpu.is_locked_up());
}

#[test]
fn a_hardfault_inside_a_hardfault_locks_the_core_up() {
    // `UDF #0`, with every configurable fault disabled so it escalates.
    let h = Harness::m4(&[0xde00]);
    // Point the HardFault vector back at the UDF so the handler faults too.
    h.set_word(3 * 4, ENTRY | 1);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    h.cpu.step();
    assert!(h.cpu.is_locked_up());
    assert_eq!(h.cpu.pc(), 0xffff_fffe);
    // A locked-up core still consumes budget, so a scheduler is not starved.
    let before = h.cpu.cycles();
    h.cpu.step();
    assert!(h.cpu.cycles() > before);
}

#[test]
fn a_cortex_m3_has_no_dsp_extension() {
    // `SADD16 r3, r1, r2` runs on an M4 and traps on an M3, which is how a
    // guest discovers which it is on.
    let code = wide(0xfa91_f302);
    let m4 = Harness::new(Config::CORTEX_M4, &code);
    m4.cpu.set_reg(1, 0x0001_0002);
    m4.cpu.set_reg(2, 0x0003_0004);
    m4.cpu.step();
    assert_eq!(m4.cpu.reg(3), 0x0004_0006);

    let m3 = Harness::new(Config::CORTEX_M3, &code);
    m3.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    m3.cpu.step();
    assert_eq!(m3.cpu.current_exception(), Exception::USAGE_FAULT);
    assert!(m3.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR != 0));
}

#[test]
fn the_sc300_is_a_cortex_m3_with_its_own_cpuid_and_vtor() {
    let sc = Config::SC300;
    assert_eq!(sc.cpuid, CPUID_SC300);
    // r0p1, part number 0xC33: read from SC300 silicon.
    assert_eq!(sc.cpuid, 0x410f_c331);
    assert_eq!(sc.arch, Arch::V7m);
    assert!(!sc.is_v6m() && !sc.is_v8m());
    assert_eq!(sc.ext, Extensions::CORTEX_M3);
    assert_eq!(sc.priority_bits, Config::CORTEX_M3.priority_bits);
    assert!(sc.bit_band);
    // CMSIS core_sc300.h: TBLBASE at bit 29, TBLOFF at [28:7].
    assert_eq!(sc.vtor_mask, 0x3fff_ff80);

    // `LDR.W r1, [r0]` against CPUID: the guest sees the same value.
    let h = Harness::new(sc, &wide(0xf8d0_1000));
    h.cpu.set_reg(0, 0xe000_ed00);
    h.cpu.step();
    assert_eq!(h.cpu.reg(1), CPUID_SC300);
    h.cpu.with_sys(|s| {
        // VTOR: write ones, read back the implemented bits.
        assert!(s.write_word(0xe000_ed08, 0xffff_ffff));
        assert_eq!(s.read_word(0xe000_ed08, true), Some(0x3fff_ff80));
        // MPU_TYPE.DREGION: the eight-region PMSAv7 MPU.
        assert_eq!(s.read_word(0xe000_ed90, true), Some(8 << 8));
        // The IMPLEMENTATION DEFINED SFCR CMSIS names reads as zero.
        assert_eq!(s.read_word(0xe000_ef90, true), Some(0));
    });

    // No DSP extension, as on the Cortex-M3: `SADD16` is UNDEFINED.
    let h = Harness::new(sc, &wide(0xfa91_f302));
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR != 0));
}

#[test]
fn from_props_names_the_sc300_and_its_mpu_is_optional() {
    let props = Props::new().with("part", Value::from("sc300"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config(), Config::SC300);
    assert_eq!(
        cpu.with_sys(|s| s.read_word(0xe000_ed90, true)),
        Some(8 << 8)
    );

    // Silicon built without the MPU: MPU_TYPE says so.
    let props = Props::new()
        .with("part", Value::from("sc300"))
        .with("mpu", Value::from(false));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert!(!cpu.config().ext.mpu);
    assert_eq!(cpu.with_sys(|s| s.read_word(0xe000_ed90, true)), Some(0));

    // A board that knows its SC300's real CPUID says so.
    let props = Props::new()
        .with("part", Value::from("sc300"))
        .with("cpuid", Value::from(0x410f_1234u64));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().cpuid, 0x410f_1234);

    // VTOR holds bits [29:7]: a table in the top gigabyte cannot be named,
    // and is refused rather than silently moved.
    let props = Props::new()
        .with("part", Value::from("sc300"))
        .with("vtor", Value::from(0x4000_0000u64));
    assert!(ArmV7m::from_props(&props).is_err());
    let props = Props::new()
        .with("part", Value::from("sc300"))
        .with("vtor", Value::from(0x2000_0000u64));
    assert_eq!(
        ArmV7m::from_props(&props).unwrap().config().reset_vtor,
        0x2000_0000
    );
}

#[test]
fn a_coprocessor_access_is_nocp_rather_than_undefined() {
    // `VMOV.F32 s0, s0` on a part with no FPU — firmware distinguishes
    // "absent" from "not an instruction" by exactly this bit. `Harness::m4`
    // is a plain Cortex-M4, so this stays true whatever features are on.
    let h = Harness::m4(&wide(0xeeb0_0a40));
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_NOCP != 0));
}

#[test]
fn big_endian_is_byte_invariant() {
    // BE-8: each byte keeps its address and a word load returns them
    // reversed (DDI 0403 A3.3). Instructions stay little-endian whatever the
    // data endianness, so only the vector table and the data are laid out
    // big-endian here.
    let ram = Arc::new(RamStore::new(RAM));
    ram.write_at(0, &STACK.to_be_bytes()).unwrap();
    ram.write_at(4, &(ENTRY | 1).to_be_bytes()).unwrap();
    for (i, half) in wide(0xf8d0_1000).iter().enumerate() {
        ram.write_at(u64::from(ENTRY) + (i as u64) * 2, &half.to_le_bytes())
            .unwrap();
    }
    ram.write_at(0x900, &[0x11, 0x22, 0x33, 0x44]).unwrap();
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), 0)
        .unwrap();
    let cpu = ArmV7m::new(Config::CORTEX_M4.with_endian(rsemu_core::value::Endian::Big));
    cpu.attach_space(Arc::new(space));
    cpu.step();
    assert_eq!(cpu.pc(), ENTRY);
    cpu.set_reg(0, 0x900);
    cpu.step();
    assert_eq!(cpu.reg(1), 0x1122_3344);
}

// ---------------------------------------------------------------------------
// The exception model
// ---------------------------------------------------------------------------

#[test]
fn an_svc_stacks_a_frame_and_returns_through_exc_return() {
    // `SVC #7` ; `MOVS r0, #9`, with the SVCall vector pointing at a
    // `BX lr` we plant ourselves.
    let h = Harness::m4(&[0xdf07, 0x2009]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770); // `BX lr`
    h.cpu.set_reg(0, 0xa0);
    h.cpu.set_reg(1, 0xa1);
    h.cpu.set_reg(2, 0xa2);
    h.cpu.set_reg(3, 0xa3);
    h.cpu.set_reg(12, 0xac);

    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_MSP);
    assert_eq!(h.cpu.last_svc(), 7);
    let sp = h.cpu.msp();
    assert_eq!(h.word(sp), 0xa0);
    assert_eq!(h.word(sp + 4), 0xa1);
    assert_eq!(h.word(sp + 8), 0xa2);
    assert_eq!(h.word(sp + 12), 0xa3);
    assert_eq!(h.word(sp + 16), 0xac);
    assert_eq!(
        h.word(sp + 24),
        ENTRY + 2,
        "SVC stacks the *next* instruction"
    );
    assert_eq!(h.word(sp + 28) & xpsr::T, xpsr::T);

    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert_eq!(h.cpu.msp(), STACK);
    assert_eq!(h.cpu.pc(), ENTRY + 2);
    h.cpu.step();
    assert_eq!(h.cpu.reg(0), 9);
}

#[test]
fn a_synchronous_fault_stacks_the_faulting_instruction() {
    // `UDF #0` — a fault's handler must see the address that faulted, not
    // the one after it, or it cannot examine the instruction.
    let h = Harness::m4(&[0xde00]);
    h.set_word(6 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    let sp = h.cpu.msp();
    assert_eq!(h.word(sp + 24), ENTRY);
}

#[test]
fn a_bkpt_hardfault_stacks_the_bkpt_itself() {
    // With no debugger, `BKPT` is a synchronous HardFault, and a HardFault
    // returns to the instruction that caused it (DDI 0403 B1.5.6) — which is
    // how a semihosting handler finds `BKPT 0xAB` at the stacked PC. The core
    // once stacked the instruction after it, as an `SVC` does; the ARMv6-M
    // built corpus (`v6m-faults`) caught it.
    let h = Harness::m4(&[0xbeab]);
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    let sp = h.cpu.msp();
    assert_eq!(h.word(sp + 24), ENTRY);
    assert_eq!(h.cpu.last_bkpt(), 0xab);
}

/// `ITSTATE` as an exception frame's `xPSR` word holds it.
fn stacked_itstate(xpsr_word: u32) -> u32 {
    (((xpsr_word >> 10) & 0x3f) << 2) | ((xpsr_word >> 25) & 3)
}

#[test]
fn a_fault_inside_an_it_block_stacks_the_itstate_of_the_faulting_instruction() {
    // `ITT EQ` ; `LDREQ r0, [r1]` ; `MOVEQ r2, #1`, with `r1` unmapped. The
    // frame returns to the load, so it must carry the load's own `ITSTATE`
    // (DDI 0403E.b B1.5.6, `ReturnAddress()`: "xPSR.IT bits saved to the
    // stack are consistent with ReturnAddress()") — a handler that repairs
    // the access and returns re-executes the load as the *first* slot of the
    // block, not as the second.
    let h = Harness::m4(&[0xbf04, 0x6808, 0x2201]);
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.set_reg(1, 0x6000_0000);
    h.cpu.set_xpsr(xpsr::Z | xpsr::T);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    let sp = h.cpu.msp();
    assert_eq!(h.word(sp + 24), ENTRY + 2);
    // `firstcond:mask` of `ITT EQ` is `0000:0100`, untouched.
    assert_eq!(stacked_itstate(h.word(sp + 28)), 0x04);
}

#[test]
fn an_svc_inside_an_it_block_stacks_the_itstate_of_the_next_instruction() {
    // `ITE EQ` ; `SVCEQ #0` ; `MOVNE r2, #1`, with `Z` set. `SVC` returns to
    // the instruction after it (`ReturnAddress()`: `SVCall` is
    // `NextInstrAddr()`), and the stacked `ITSTATE` has to be that
    // instruction's — the `NE` slot. Stacking the `SVC`'s own made the `MOVNE`
    // run under `EQ` on return.
    for handler in [&[0x4770u16][..], &[0xbf08, 0x4770][..]] {
        let h = Harness::m4(&[0xbf0c, 0xdf00, 0x2201, 0xe7fe]);
        h.set_word(11 * 4, 0x301);
        for (i, half) in handler.iter().enumerate() {
            h.ram
                .write_at(0x300 + 2 * i as u64, &half.to_le_bytes())
                .unwrap();
        }
        h.cpu.set_xpsr(xpsr::Z | xpsr::T);
        h.cpu.step();
        h.cpu.step();
        assert_eq!(h.cpu.current_exception(), Exception::SVCALL);
        let sp = h.cpu.msp();
        assert_eq!(h.word(sp + 24), ENTRY + 4);
        // `0000:1100` advanced once: condition `NE`, last in the block.
        assert_eq!(stacked_itstate(h.word(sp + 28)), 0x18);
        assert_eq!(h.cpu.xpsr() & xpsr::IT_MASK, 0, "a handler starts clear");
        // The second handler is `IT EQ` ; `BXEQ lr`: a conditional return is
        // an instruction of the *handler's* block, and finishing it must not
        // advance the `ITSTATE` the return just restored.
        for _ in 0..handler.len() {
            h.cpu.step();
        }
        assert_eq!(h.cpu.current_exception(), Exception::THREAD);
        assert_eq!(h.cpu.pc(), ENTRY + 4);
        assert_eq!(stacked_itstate(h.cpu.xpsr()), 0x18);
        h.cpu.step();
        assert_eq!(h.cpu.reg(2), 0, "MOVNE ran with Z set");
        assert_eq!(h.cpu.xpsr() & xpsr::IT_MASK, 0);
    }
}

#[test]
fn a_bkpt_inside_an_it_block_executes_whatever_the_condition() {
    // `IT EQ` ; `BKPT 0xab` with `Z` clear. DDI 0403E.b A7.7.17: "BKPT is an
    // unconditional instruction and executes as such both inside and outside
    // an IT instruction block."
    let h = Harness::m4(&[0xbf08, 0xbeab]);
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.set_xpsr(xpsr::T);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_eq!(h.cpu.last_bkpt(), 0xab);
    let sp = h.cpu.msp();
    assert_eq!(h.word(sp + 24), ENTRY + 2);
    assert_eq!(stacked_itstate(h.word(sp + 28)), 0x08);
}

#[test]
fn a_return_to_thread_mode_with_a_stacked_ipsr_is_an_invpc_usage_fault() {
    // `SVC #0`, whose handler is a bare `BX lr` — and whose frame is edited
    // underneath it so the stacked `xPSR` claims exception 11. DDI 0403E.b
    // B1.5.8, `ExceptionReturn()`: "if CurrentMode==Mode_Thread && IPSR<8:0>
    // != '000000000' then UFSR.INVPC = '1'; PushStack(UsageFault); LR =
    // '1111':EXC_RETURN; ExceptionTaken(UsageFault)". The core used to take
    // the field as given, which left Thread-mode code running as a handler.
    let h = Harness::m4(&[0xdf00, 0xe7fe]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.set_word(6 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    let frame = h.cpu.msp();
    h.set_word(frame + 28, h.word(frame + 28) | 11);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert_ne!(h.cpu.with_sys(|s| s.cfsr) & fsr::UF_INVPC, 0);
    assert_eq!(h.cpu.pc(), 0x400);
    // The frame is where it was, and the UsageFault handler holds the
    // `EXC_RETURN` that names it.
    assert_eq!(h.cpu.msp(), frame);
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_MSP);
    assert!(h.cpu.with_sys(|s| !s.is_active(Exception::SVCALL)));
    assert!(h.cpu.with_sys(|s| s.is_active(Exception::USAGE_FAULT)));

    // With UsageFault disabled the same return escalates to HardFault.
    let h = Harness::m4(&[0xdf00, 0xe7fe]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.step();
    let frame = h.cpu.msp();
    h.set_word(frame + 28, h.word(frame + 28) | 11);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_ne!(h.cpu.with_sys(|s| s.hfsr) & fsr::HF_FORCED, 0);
}

/// An exception return that fails an integrity check enters the UsageFault
/// handler on the frame that is already there, with the returning exception
/// deactivated and the offending `EXC_RETURN` in `LR`.
///
/// DDI 0403E.b B1.5.8, "Integrity checks on exception return": "Any failed
/// check causes an INVPC UsageFault, with the EXC_RETURN value in the LR."
/// `ExceptionReturn()`, for each of the three checks made before the frame
/// is popped — the handler not active, a mismatched return to Thread mode, a
/// reserved `EXC_RETURN<3:0>`:
///
/// ```text
/// DeActivate(ReturningExceptionNumber);
/// UFSR.INVPC = '1';
/// LR = '1111':EXC_RETURN;
/// ExceptionTaken(UsageFault);
/// return;
/// ```
///
/// There is no `PushStack()` in that. The core raised it as an ordinary
/// fault instead: a second frame went on the stack under a handler that was
/// still marked active, and `LR` held an `EXC_RETURN` of the core's own
/// making rather than the one that had failed.
#[test]
fn a_failed_exception_return_takes_the_usage_fault_on_the_frame_it_has() {
    // A reserved value: `EXC_RETURN<3:0>` of 0b0101.
    const RESERVED: u32 = 0xffff_fff5;
    // `SVC #0`, whose handler loads the bad value and branches to it:
    // `LDR r0, [pc, #4]` ; `BX r0` ; (pad) ; the literal.
    let h = Harness::m4(&[0xdf00, 0xe7fe]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4700_4801);
    h.set_word(0x304, 0x0000_0000);
    h.set_word(0x308, RESERVED);
    h.set_word(6 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step(); // svc
    let frame = h.cpu.msp();
    h.cpu.step(); // ldr
    h.cpu.step(); // bx
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert_eq!(h.cpu.pc(), 0x400);
    assert_ne!(h.cpu.with_sys(|s| s.cfsr) & fsr::UF_INVPC, 0);
    assert_eq!(h.cpu.msp(), frame, "nothing was pushed");
    assert_eq!(h.cpu.reg(14), RESERVED, "LR is the EXC_RETURN that failed");
    assert!(
        h.cpu.with_sys(|s| !s.is_active(Exception::SVCALL)),
        "the returning handler was deactivated"
    );
    assert!(h.cpu.with_sys(|s| s.is_active(Exception::USAGE_FAULT)));

    // A return to Handler mode with no other handler active. The frame was
    // pushed from Thread mode, so the `IPSR` it would restore is zero —
    // "On a return to Handler mode, the value restored to the IPSR Exception
    // number field must not be 0" — and the outcome is the same.
    let h = Harness::m4(&[0xdf00, 0xe7fe]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4700_4801);
    h.set_word(0x304, 0x0000_0000);
    h.set_word(0x308, exc_return::HANDLER_MSP);
    h.set_word(6 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::USGFAULTENA);
    h.cpu.step();
    let frame = h.cpu.msp();
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::USAGE_FAULT);
    assert_eq!(h.cpu.msp(), frame);
    assert_eq!(h.cpu.reg(14), exc_return::HANDLER_MSP);
    assert!(h.cpu.with_sys(|s| !s.is_active(Exception::SVCALL)));

    // With UsageFault disabled the failed return escalates to HardFault, on
    // the same frame.
    let h = Harness::m4(&[0xdf00, 0xe7fe]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4700_4801);
    h.set_word(0x304, 0x0000_0000);
    h.set_word(0x308, RESERVED);
    h.set_word(3 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.step();
    let frame = h.cpu.msp();
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_ne!(h.cpu.with_sys(|s| s.hfsr) & fsr::HF_FORCED, 0);
    assert_eq!(h.cpu.msp(), frame);
    assert_eq!(h.cpu.reg(14), RESERVED);
}

#[test]
fn a_block_transfer_that_faults_leaves_its_base_register_alone() {
    // DDI 0403E.b B1.5.10, the fault condition: "The base register is
    // restored to the original value." Both ways a load multiple changes its
    // base are here, each faulting on its second word, which is one past the
    // end of RAM.
    let top = (RAM as u32) - 4;

    // `POP {r0, r1}`: writeback. The fault's own frame goes below the
    // *original* stack pointer — four bytes of alignment padding and the
    // eight words — rather than over the word the `POP` had not reached.
    let h = Harness::m4(&[0xbc03]);
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.set_reg(13, top);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    let sp = h.cpu.msp();
    assert_eq!(sp, top - 4 - 0x20);
    assert_eq!(h.word(sp + 24), ENTRY);
    // The handler returns and the `POP` starts again from where it started.
    h.cpu.step();
    assert_eq!(h.cpu.msp(), top);
    assert_eq!(h.cpu.pc(), ENTRY);

    // `LDM r1, {r1, r2}`: the base is in the list and was loaded over before
    // the second word faulted.
    let h = Harness::m4(&wide(0xe891_0006));
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.set_word(top, 0x1234_5678);
    h.cpu.set_reg(1, top);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_eq!(h.cpu.reg(1), top);
}

#[test]
fn thread_mode_can_run_on_the_process_stack() {
    // `MSR psp, r0` ; `MSR control, r1` ; `ISB` ; `MOV r2, sp`
    let mut code = Vec::new();
    code.extend_from_slice(&wide(0xf380_8809)); // MSR psp, r0
    code.extend_from_slice(&wide(0xf381_8814)); // MSR control, r1
    code.extend_from_slice(&wide(0xf3bf_8f6f)); // ISB
    code.push(0x466a); // MOV r2, sp
    let h = Harness::m4(&code);
    h.cpu.set_reg(0, 0x0c00);
    h.cpu.set_reg(1, 2);
    for _ in 0..4 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.reg(2), 0x0c00);
    assert_eq!(h.cpu.psp(), 0x0c00);
    assert_eq!(h.cpu.msp(), STACK, "the main stack is untouched");
}

#[test]
fn unprivileged_mrs_reads_neither_stack_pointer() {
    // `MSR control, r1` (nPRIV) ; `MRS r3, msp` ; `MRS r4, psp`. Unprivileged
    // code reads zero for both (DDI 0403D B5.2.2: the SP accesses are under
    // `if CurrentModeIsPrivileged()`).
    let mut code = Vec::new();
    code.extend_from_slice(&wide(0xf381_8814)); // MSR control, r1
    code.extend_from_slice(&wide(0xf3ef_8308)); // MRS r3, msp
    code.extend_from_slice(&wide(0xf3ef_8409)); // MRS r4, psp
    let h = Harness::m4(&code);
    h.cpu.set_reg(1, 1);
    h.cpu.set_reg(3, 0x5555);
    h.cpu.set_reg(4, 0x5555);
    for _ in 0..3 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.reg(3), 0);
    assert_eq!(h.cpu.reg(4), 0);

    // Privileged, `MRS r3, msp` reads it.
    let h = Harness::m4(&wide(0xf3ef_8308));
    h.cpu.step();
    assert_eq!(h.cpu.reg(3), STACK);
}

#[test]
fn an_exception_from_the_process_stack_returns_with_fffffffd() {
    let mut code = Vec::new();
    code.extend_from_slice(&wide(0xf380_8809)); // MSR psp, r0
    code.extend_from_slice(&wide(0xf381_8814)); // MSR control, r1
    code.extend_from_slice(&wide(0xf3bf_8f6f)); // ISB
    code.push(0xdf00); // SVC #0
    let h = Harness::m4(&code);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.set_reg(0, 0x0c00);
    h.cpu.set_reg(1, 2);
    for _ in 0..4 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_PSP);
    // The frame went on the process stack; the main stack never moved.
    assert_eq!(h.cpu.msp(), STACK);
    assert!(h.cpu.psp() < 0x0c00);
}

#[test]
fn exception_entry_clears_spsel_and_the_return_restores_it() {
    // Thread on the process stack takes an SVC whose handler reads CONTROL
    // (`MRS r3, control`) and returns. `ExceptionTaken` clears SPSEL
    // (DDI 0403D B1.5.6); `EXC_RETURN` 0xFFFFFFFD sets it again.
    let mut code = Vec::new();
    code.extend_from_slice(&wide(0xf380_8809)); // MSR psp, r0
    code.extend_from_slice(&wide(0xf381_8814)); // MSR control, r1
    code.push(0xdf00); // SVC #0
    code.push(0xe7fe); // B .
    let h = Harness::m4(&code);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x8314_f3ef); // MRS r3, control
    h.set_word(0x304, 0x4770); // BX lr
    h.cpu.set_reg(0, 0x0c00);
    h.cpu.set_reg(1, 2);
    h.cpu.set_reg(3, 0x5555);
    for _ in 0..4 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.reg(3), 0, "SPSEL reads zero in the handler");
    h.cpu.step();
    assert_eq!(
        h.cpu.regs().control & super::sys::control::SPSEL,
        super::sys::control::SPSEL
    );
    assert_eq!(h.cpu.psp(), 0x0c00);
}

#[test]
fn stack_alignment_pads_an_odd_frame_and_records_it() {
    // With `CCR.STKALIGN` set — and it is RAO on this part — an entry from a
    // stack pointer that is only word-aligned pads by four and sets bit 9 of
    // the stacked xPSR, so the return can undo it.
    let h = Harness::m4(&[0xdf00]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.set_reg(13, STACK - 4);
    h.cpu.set_regs(Regs {
        msp: STACK - 4,
        ..h.cpu.regs()
    });
    h.cpu.step();
    let sp = h.cpu.msp();
    assert_eq!(sp % 8, 0, "the frame is eight-byte aligned");
    assert_ne!(h.word(sp + 28) & (1 << 9), 0, "and it says it padded");
    h.cpu.step();
    assert_eq!(h.cpu.msp(), STACK - 4, "the padding is undone on return");
}

#[test]
fn a_higher_priority_interrupt_preempts_a_lower_one() {
    // IRQ0's handler is a `B .`; IRQ1 is more urgent and must interrupt it.
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00, 0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0xe7fe); // `B .`
    h.set_word(17 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| {
        s.set_enable(Exception::IRQ0, true);
        s.set_enable(Exception(17), true);
        s.priority[16] = 0x80;
        s.priority[17] = 0x00;
    });
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.pend_irq(1);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception(17));
    assert_eq!(h.cpu.reg(14), exc_return::HANDLER_MSP);
    assert!(h.cpu.with_sys(|s| s.is_active(Exception::IRQ0)));
}

/// `MOVS r0,#0; CMP r0,#1; ITT EQ; MOV r1,#1; MOV r2,#2; B .` with IRQ0
/// (a `BX lr` handler) pended after `skip` instructions: the block's
/// condition fails, so neither slot may run, interrupt or not.
fn it_block_survives_an_interrupt(cfg: Config, skip: usize) -> Harness {
    let h = Harness::new(cfg, &[0x2000, 0x2801, 0xbf04, 0x2101, 0x2202, 0xe7fe]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0x4770); // `BX lr`
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    for _ in 0..skip {
        h.cpu.step();
    }
    h.cpu.pend_irq(0);
    h.cpu.step(); // exception entry
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.step(); // `BX lr`: exception return
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    for _ in skip..5 {
        h.cpu.step();
    }
    h
}

#[test]
fn an_interrupt_inside_an_it_block_resumes_it_still_conditional() {
    // Before the first slot, and between the two: ITSTATE goes out in the
    // stacked xPSR and comes back on return. Dropping it ran both moves
    // unconditionally, which broke newlib's word-at-a-time `strlen` on
    // STM32 firmware whenever a UART interrupt landed in it.
    for skip in [3, 4] {
        let h = it_block_survives_an_interrupt(Config::CORTEX_M4, skip);
        assert_eq!(
            h.cpu.reg(1),
            0,
            "first slot ran after an interrupt at {skip}"
        );
        assert_eq!(
            h.cpu.reg(2),
            0,
            "second slot ran after an interrupt at {skip}"
        );
        assert_eq!(h.cpu.pc(), ENTRY + 10, "parked on the `B .`");
    }
}

#[cfg(feature = "cpu-arm-v8m")]
#[test]
fn an_interrupt_inside_an_it_block_resumes_it_still_conditional_on_a_cortex_m33() {
    for skip in [3, 4] {
        let h = it_block_survives_an_interrupt(Config::CORTEX_M33F, skip);
        assert_eq!(
            h.cpu.reg(1),
            0,
            "first slot ran after an interrupt at {skip}"
        );
        assert_eq!(
            h.cpu.reg(2),
            0,
            "second slot ran after an interrupt at {skip}"
        );
        assert_eq!(h.cpu.pc(), ENTRY + 10, "parked on the `B .`");
    }
}

#[test]
fn an_equal_priority_interrupt_waits_for_the_handler_to_finish() {
    let h = Harness::m4(&[0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0xe7fe);
    h.set_word(17 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| {
        s.set_enable(Exception::IRQ0, true);
        s.set_enable(Exception(17), true);
    });
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.pend_irq(1);
    h.cpu.step();
    assert_eq!(
        h.cpu.current_exception(),
        Exception::IRQ0,
        "same priority does not preempt"
    );
    assert!(h.cpu.with_sys(|s| s.is_pending(Exception(17))));
}

#[test]
fn an_exception_return_tail_chains_rather_than_unstacking_twice() {
    // IRQ0's handler is `BX lr`; IRQ1 pends while it runs. The return must
    // go straight into IRQ1's handler with the stack where it is.
    let h = Harness::m4(&[0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0x4770); // `BX lr`
    h.set_word(17 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| {
        s.set_enable(Exception::IRQ0, true);
        s.set_enable(Exception(17), true);
    });
    h.cpu.pend_irq(0);
    h.cpu.step();
    let stacked_sp = h.cpu.msp();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.pend_irq(1);
    h.cpu.step(); // `BX lr` -> exception return -> tail-chain
    assert_eq!(h.cpu.current_exception(), Exception(17));
    assert_eq!(
        h.cpu.msp(),
        stacked_sp,
        "the frame stayed where it was: no pop, no second push"
    );
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_MSP);
    assert!(!h.cpu.with_sys(|s| s.is_active(Exception::IRQ0)));
}

#[test]
fn a_tail_chained_handler_gets_exc_return_in_lr_even_after_the_last_one_clobbered_it() {
    // IRQ0's handler saves `LR`, overwrites it, and returns with `POP {PC}` —
    // which is what any handler that calls a function looks like. The
    // tail-chained IRQ1 must still start with `EXC_RETURN` in `LR`: before
    // this was fixed it inherited the clobbered value, and its own
    // `POP {PC}` jumped there. ST's HAL EXTI handler hit exactly that.
    let h = Harness::m4(&[0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0x4686_b500); // PUSH {lr} ; MOV lr, r0
    h.set_word(0x304, 0x0000_bd00); // POP {pc}
    h.set_word(17 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| {
        s.set_enable(Exception::IRQ0, true);
        s.set_enable(Exception(17), true);
    });
    h.cpu.set_reg(0, 0x1234_5678);
    h.cpu.pend_irq(0);
    h.cpu.step(); // entry
    h.cpu.step(); // PUSH {lr}
    h.cpu.step(); // MOV lr, r0
    assert_eq!(h.cpu.reg(14), 0x1234_5678);
    h.cpu.pend_irq(1);
    h.cpu.step(); // POP {pc}: exception return, tail-chained into IRQ1
    assert_eq!(h.cpu.current_exception(), Exception(17));
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_MSP);
}

/// The `exc` trace channel counts each exception the guest entered once,
/// under its own number: an `SVC`, an IRQ, the IRQ tail-chained after it, and
/// a disabled UsageFault as the HardFault it escalated to — and not the reset
/// before them nor the lockup after.
#[test]
fn every_exception_taken_is_counted_once_for_the_exc_channel() {
    let _exc = rsemu_core::trace::counting_exceptions();
    // `SVC #0` ; `NOP` ; `UDF #0`. SVCall and both IRQs return through a
    // `BX lr` at 0x300; HardFault's handler is another `UDF`, which faults at
    // HardFault priority and so locks up.
    let h = Harness::m4(&[0xdf00, 0xbf00, 0xde00]);
    h.set_word(0x300, 0x4770); // `BX lr`
    h.set_word(0x500, 0xde00); // `UDF #0`
    for n in [11, 16, 17] {
        h.set_word(n * 4, 0x301);
    }
    h.set_word(3 * 4, 0x501);
    h.cpu.with_sys(|s| {
        s.set_enable(Exception::IRQ0, true);
        s.set_enable(Exception(17), true);
    });

    h.cpu.step(); // SVC: SVCall entry
    h.cpu.step(); // `BX lr`: back to Thread
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    h.cpu.pend_irq(0);
    h.cpu.pend_irq(1);
    h.cpu.step(); // IRQ0 entry: equal priority, lower number wins
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.step(); // `BX lr`: tail-chained into IRQ1
    assert_eq!(h.cpu.current_exception(), Exception(17));
    h.cpu.step(); // `BX lr`: back to Thread
    assert_eq!(h.cpu.pc(), ENTRY + 2);
    h.cpu.step(); // NOP
    h.cpu.step(); // UDF: a disabled UsageFault, so a HardFault
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    h.cpu.step(); // UDF inside HardFault: lockup, no entry
    assert!(h.cpu.is_locked_up());
    h.cpu.step(); // and a locked-up core enters nothing

    let rows: Vec<_> = h
        .cpu
        .exceptions()
        .expect("an M-profile core counts")
        .into_iter()
        .map(|r| (r.name, r.asynchronous, r.count))
        .collect();
    if cfg!(feature = "trace") {
        assert_eq!(
            rows,
            [
                ("hardfault".into(), false, 1),
                ("svcall".into(), false, 1),
                ("irq.0".into(), true, 1),
                ("irq.1".into(), true, 1),
            ]
        );
    } else {
        assert!(rows.is_empty(), "no counters compiled in");
    }
}

/// The counters are wiring, not guest state: a snapshot restore and a reset
/// leave them alone, and the saved bytes do not depend on them.
#[test]
fn the_exc_counters_survive_restore_and_reset_and_stay_out_of_the_snapshot() {
    let _exc = rsemu_core::trace::counting_exceptions();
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
    let load = |cpu: &ArmV7m, bytes: &[u8]| {
        let reader = StateReader::new(bytes).unwrap();
        let migrations = Migrations::new();
        let chunk = reader
            .load("cpu", CLASS.name, CLASS.version, &migrations)
            .unwrap();
        Device::load(cpu, &mut chunk.reader()).unwrap();
    };
    let taken = |cpu: &ArmV7m| {
        cpu.exceptions()
            .expect("an M-profile core counts")
            .iter()
            .map(|r| r.count)
            .sum::<u64>()
    };

    let h = Harness::m4(&[0xdf00, 0xbf00]);
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770); // `BX lr`
    let before = save(&h.cpu);
    h.cpu.step(); // SVCall entry
    load(&h.cpu, &before);
    assert_eq!(
        save(&h.cpu),
        before,
        "a core that has counted an entry saves the bytes it saved before"
    );
    Device::reset(h.cpu.as_ref(), rsemu_core::device::ResetKind::Cold);
    h.cpu.step(); // the reset sequence, which is not an entry
    let expected = if cfg!(feature = "trace") { 1 } else { 0 };
    assert_eq!(taken(&h.cpu), expected, "restore and reset kept the count");
}

#[test]
fn a_level_input_does_not_pend_while_its_handler_is_active() {
    // The line is high on entry and the handler releases it before
    // returning, the way a driver clears its peripheral's flag. The NVIC
    // latches a level only while the interrupt is not active (DDI 0403E
    // B3.4.1), so the return goes back to Thread mode: no second, spurious
    // run of the handler.
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00, 0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0xbf00_bf00); // NOP ; NOP
    h.set_word(0x304, 0x0000_4770); // BX lr
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.set_irq(0, true);
    h.cpu.step(); // entry
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.step(); // NOP, the line still high
    assert!(
        !h.cpu.with_sys(|s| s.is_pending(Exception::IRQ0)),
        "an active interrupt does not latch its own level"
    );
    h.cpu.set_irq(0, false); // the handler cleared its source
    h.cpu.step(); // NOP
    h.cpu.step(); // BX lr
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn a_scheduled_budget_publishes_the_cores_position_on_each_data_access() {
    use rsemu_core::sched::TickCursor;
    // `LDR r1, [r0]` in a loop: every iteration is a data access, and each
    // one tells the cursor where the core has got to. Without it, a lazily
    // advanced peripheral answers a whole quantum's polls as of its first
    // cycle, and a flag it raises a few ticks after a write never appears.
    let h = Harness::m4(&[0x6801, 0xe7fd]); // LDR r1, [r0] ; B .-2
    h.cpu.set_reg(0, SRAM);
    let cursor = TickCursor::new();
    h.cpu.attach_cursor(&cursor);
    assert_eq!(cursor.get(), 0);
    h.cpu.run_budget(100);
    let published = cursor.get();
    assert!(
        published > 0 && published <= 100,
        "published inside the budget: {published}"
    );
    // Outside a scheduled budget there is no position to publish: a bare
    // `step` (a debugger, a test) leaves the cursor where it was.
    for _ in 0..4 {
        h.cpu.step();
    }
    assert_eq!(cursor.get(), published);
}

#[test]
fn self_branch_services_share_one_budget_and_cursor() {
    // B . ; MOVS r0,#7 ; B . ; LDR r2,[r1] ; B .
    let h = Harness::m4(&[0xe7fe, 0x2007, 0xe7fe, 0x680a, 0xe7fe]);
    h.cpu.set_reg(1, SRAM);
    let cursor = TickCursor::new();
    h.cpu.attach_cursor(&cursor);
    let before = h.cpu.cycles();
    let mut visits = Vec::new();
    let used = h.cpu.run_budget_with_self_branch(
        12,
        |pc| pc < ENTRY + 8,
        |pc| {
            // The lock is released and the preceding branch fully charged.
            assert_eq!(h.cpu.pc(), pc);
            visits.push((pc, h.cpu.cycles() - before, cursor.get(), h.cpu.reg(0)));
            h.cpu.set_pc(pc + 2);
        },
    );
    assert_eq!(visits, [(ENTRY, 3, 3, 0), (ENTRY + 4, 7, 7, 7)]);
    assert_eq!(cursor.get(), 9, "the LDR kept the original time base");
    assert_eq!(h.cpu.pc(), ENTRY + 8, "the final B . was left alone");
    assert_eq!(used, 12);
    assert_eq!(h.cpu.cycles() - before, used);
    assert_eq!(h.cpu.cycle_debt(), 0);
}

#[test]
fn a_conditional_branch_to_itself_is_not_a_service_point() {
    let h = Harness::m4(&[0x2000, 0xd0fe]); // MOVS r0,#0 ; BEQ .
    let used = h.cpu.run_budget_with_self_branch(
        10,
        |_| true,
        |_| panic!("only the unconditional 16-bit B . is a service point"),
    );
    assert_eq!(used, 10);
    assert_eq!(h.cpu.pc(), ENTRY + 2);
}

#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[test]
fn a_translated_core_can_resume_after_a_self_branch_service_rewrites_code() {
    let h = Harness::m4(&[0x2001, 0xe7fe]); // MOVS r0,#1 ; B .
    let cpu = ArmV7m::new(Config::CORTEX_M4).with_engine(Engine::Jit);
    cpu.attach_space(h.cpu.space().unwrap());
    assert_eq!(cpu.run_budget(300), 300);
    assert_eq!(cpu.reg(0), 1);
    assert_eq!(cpu.pc(), ENTRY + 2);
    let used = cpu.run_budget_with_self_branch(
        3,
        |pc| pc == ENTRY + 2,
        |_| {
            h.set_word(ENTRY, 0xe7fe_2002); // MOVS r0,#2 ; B .
            cpu.set_pc(ENTRY);
        },
    );
    assert_eq!(used, 3);
    assert_eq!(cpu.pc(), ENTRY);
    assert_eq!(cpu.run_budget(300), 300);
    assert_eq!(cpu.reg(0), 2);
}

#[test]
fn self_branch_services_charge_the_last_branch_once_across_budgets() {
    let h = Harness::m4(&[0xe7fe, 0xe7fe, 0xe7fe]);
    let before = h.cpu.cycles();
    let mut calls = 0;
    for tick in 1u64..=6 {
        let used = h.cpu.run_budget_with_self_branch(
            1,
            |_| true,
            |pc| {
                calls += 1;
                h.cpu.set_pc(pc + 2);
            },
        );
        assert_eq!(used, 1);
        assert_eq!(calls, tick.div_ceil(3));
        assert_eq!(h.cpu.cycles() - before, tick + h.cpu.cycle_debt());
    }
    assert_eq!(h.cpu.pc(), ENTRY + 4);
    assert_eq!(h.cpu.run_budget(3), 3);
    assert_eq!(h.cpu.pc(), ENTRY + 4, "a plain budget has no hook");
}

#[test]
fn a_waiting_self_branch_can_take_and_return_from_an_interrupt() {
    for idle in [false, true] {
        let h = Harness::m4(&[0xe7fe, 0xe7fe]);
        h.cpu.set_idle_skip(idle);
        h.set_word(16 * 4, 0x301);
        h.set_word(0x300, 0x4770_3401); // ADDS r4,#1 ; BX lr
        h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
        let mut calls = 0;
        let used = h.cpu.run_budget_with_self_branch(
            200,
            |_| true,
            |_| {
                calls += 1;
                h.cpu.pend_irq(0);
                // PC unchanged: wait until the next budget.
            },
        );
        assert_eq!(used, 200);
        assert_eq!(calls, 1);
        assert_eq!(h.cpu.reg(4), 1);
        assert_eq!(h.cpu.current_exception(), Exception::THREAD);
        assert_eq!(h.cpu.pc(), ENTRY);
        let used =
            h.cpu
                .run_budget_with_self_branch(6, |pc| pc == ENTRY, |pc| h.cpu.set_pc(pc + 2));
        assert_eq!(used, 6);
        assert_eq!(h.cpu.pc(), ENTRY + 2);
    }
}

#[test]
fn a_self_branch_service_can_end_the_scheduled_round() {
    use alloc::boxed::Box;
    use rsemu_core::clock::{ClockForest, Rational};
    use rsemu_core::sched::{Runnable, Scheduler, TurnEnder};

    struct Board(Arc<ArmV7m>, TurnEnder);
    impl Runnable for Board {
        fn run(&mut self, budget: Budget) -> Consumed {
            Consumed::new(self.0.run_budget_with_self_branch(
                budget.ticks,
                |pc| pc == ENTRY,
                |pc| {
                    self.0.set_pc(pc + 2);
                    assert!(self.1.end_executing());
                },
            ))
        }
    }

    let h = Harness::m4(&[0xe7fe, 0x2007, 0xe7fe]);
    let mut clocks = ClockForest::new();
    let domain = clocks
        .add_oscillator("cpu", Rational::new(27_500_000, 1).unwrap())
        .unwrap();
    let mut scheduler = Scheduler::new(clocks, Default::default());
    let board = Board(Arc::clone(&h.cpu), scheduler.turn_ender());
    let id = scheduler.add_runnable(domain, Box::new(board));
    h.cpu.attach_cursor(&scheduler.runnable_cursor(id).unwrap());
    assert_eq!(scheduler.run_quantum().unwrap().consumed, [(id, 3)]);
    assert_eq!(h.cpu.pc(), ENTRY + 2);
    assert_eq!(h.cpu.reg(0), 0);
    scheduler.run_quantum().unwrap();
    assert_eq!(h.cpu.reg(0), 7);
}

#[test]
fn a_device_can_hold_each_vector_read_and_instruction_halfword_for_one_tick() {
    // A target holds the bus until one tick past the position published
    // for *this* access. A stale position makes so short a wait disappear.
    #[derive(Debug)]
    struct Flash(TickCursor);

    impl MemOps for Flash {
        fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
            const IMAGE: [u8; 24] = [
                0, 0x10, 0, 0, 9, 0, 0, 0, // reset vectors
                1, 0x20, 2, 0x21, // MOVS r0, #1; MOVS r1, #2
                0xbf, 0xf3, 0x5f, 0x8f, // DMB SY
                0, 0x48, 0xfe, 0xe7, // LDR r0, [pc, #0]; B .
                0x78, 0x56, 0x34, 0x12,
            ];
            let start = offset as usize;
            dst.copy_from_slice(&IMAGE[start..start + dst.len()]);
            if !attrs.debug {
                self.0.stall_until(self.0.get() + 1);
            }
            Ok(())
        }

        fn write(&self, _: u64, _: &[u8], _: MemAttrs) -> MemResult {
            unreachable!()
        }
    }

    let cursor = TickCursor::new();
    let space = AddressSpace::new("mem", 32);
    let flash = Region::io("flash", 24, Arc::new(Flash(cursor.clone())));
    space.topology().map(flash, 0).unwrap();
    let cpu = ArmV7m::new(Config::CORTEX_M4);
    cpu.attach_space(Arc::new(space));
    cpu.attach_cursor(&cursor);
    // Reset (2), four instructions and one load (5), plus two vector
    // reads, five fetched halfwords and one data read (8 waits).
    assert_eq!(cpu.run_budget(15), 15);
    assert_eq!(cpu.pc(), 18);
    assert_eq!(cpu.reg(0), 0x1234_5678);
    assert_eq!(cpu.cycle_debt(), 0);
    assert_eq!(cursor.get(), 14);
    assert_eq!(cursor.take_stall(), 0);
}

#[test]
fn primask_and_basepri_hold_an_interrupt_off() {
    let h = Harness::m4(&[0xb672, 0xbf00, 0xb662, 0xbf00]); // CPSID i ; NOP ; CPSIE i ; NOP
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0xe7fe);
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.step(); // CPSID i
    h.cpu.pend_irq(0);
    h.cpu.step(); // NOP, still masked
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    h.cpu.step(); // CPSIE i
    h.cpu.step(); // now it lands
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
}

#[test]
fn faultmask_masks_everything_but_nmi() {
    let h = Harness::m4(&[0xb673, 0xbf00, 0xbf00]); // CPSID f ; NOP ; NOP
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0xe7fe);
    h.set_word(2 * 4, 0x401);
    h.set_word(0x400, 0xe7fe);
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.step();
    assert_eq!(h.cpu.execution_priority(), -1);
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    h.cpu.with_sys(|s| s.set_pending(Exception::NMI, true));
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::NMI);
}

// ---------------------------------------------------------------------------
// Derived faults on exception entry and return (DDI 0403E B1.5.6, B1.5.8,
// B1.5.13)
// ---------------------------------------------------------------------------

/// An address the harness maps nothing at, for a process stack pointer that
/// points at nothing. The frame below it is unmapped too.
const NOWHERE: u32 = 0x3000_0000;

/// Write Thumb halfwords at `at`, in RAM below [`RAM`].
fn put_thumb(h: &Harness, at: u32, code: &[u16]) {
    for (i, half) in code.iter().enumerate() {
        h.ram
            .write_at(u64::from(at) + (i as u64) * 2, &half.to_le_bytes())
            .unwrap();
    }
}

/// Thread mode on the process stack, with `PSP` = [`NOWHERE`]:
/// `MSR PSP, r0 ; MSR CONTROL, r1 (SPSEL) ; NOP ; B .`, two steps in.
fn thread_on_a_bad_psp() -> Harness {
    let h = Harness::m4(&[0xf380, 0x8809, 0xf381, 0x8814, 0xbf00, 0xe7fe]);
    h.cpu.set_reg(0, NOWHERE);
    h.cpu.set_reg(1, control::SPSEL);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.psp(), NOWHERE);
    h
}

#[test]
fn a_stacking_fault_on_a_bad_psp_enters_the_fault_handler_on_msp() {
    // The push faults (`STKERR`), and the processor still enters a fault
    // handler — on the main stack, which is fine. BusFault is disabled, so
    // the derived fault is a forced HardFault, and it outranks the PendSV
    // whose entry raised it: PendSV is left pending.
    let h = thread_on_a_bad_psp();
    h.cpu.with_sys(|s| s.set_pending(Exception::PEND_SV, true));
    h.cpu.step();
    let (cfsr, hfsr) = h.cpu.with_sys(|s| (s.cfsr, s.hfsr));
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert!(!h.cpu.is_locked_up());
    assert_ne!(cfsr & fsr::BF_STKERR, 0, "STKERR; cfsr={cfsr:#x}");
    assert_ne!(hfsr & fsr::HF_FORCED, 0);
    assert_eq!(
        h.cpu.msp(),
        STACK,
        "the handler runs on MSP, which holds nothing"
    );
    assert_eq!(
        h.cpu.psp(),
        NOWHERE - 32,
        "PSP moved, as the architecture says"
    );
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_PSP);
    assert!(
        h.cpu.with_sys(|s| s.is_pending(Exception::PEND_SV)),
        "PendSV still waiting"
    );
    assert!(!h.cpu.with_sys(|s| s.is_active(Exception::PEND_SV)));
}

#[test]
fn a_stacking_fault_with_busfault_enabled_is_taken_as_busfault() {
    let h = thread_on_a_bad_psp();
    h.cpu.with_sys(|s| {
        s.shcsr |= shcsr::BUSFAULTENA;
        s.priority[usize::from(Exception::PEND_SV.0)] = 0xf0;
        s.set_pending(Exception::PEND_SV, true);
    });
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    assert_eq!(
        h.cpu.reg(14),
        exc_return::THREAD_PSP,
        "the context's EXC_RETURN"
    );
    let (cfsr, hfsr) = h.cpu.with_sys(|s| (s.cfsr, s.hfsr));
    assert_ne!(cfsr & fsr::BF_STKERR, 0, "STKERR; cfsr={cfsr:#x}");
    assert_eq!(hfsr & fsr::HF_FORCED, 0, "not escalated");
    assert!(h.cpu.with_sys(|s| s.is_pending(Exception::PEND_SV)));
}

#[test]
fn an_unstacking_fault_on_a_bad_psp_is_tail_chained_on_msp() {
    // A context switch that loads a PSP pointing at nothing, then returns to
    // it. PendSV: `MSR PSP, r4 ; MVN r0, #2 (0xFFFFFFFD) ; BX r0`.
    let h = Harness::m4(&[0xbf00, 0xe7fe]);
    put_thumb(&h, 0x300, &[0xf384, 0x8809, 0xf06f, 0x0002, 0x4700]);
    h.set_word(u32::from(Exception::PEND_SV.0) * 4, 0x301);
    h.cpu.set_reg(4, NOWHERE);
    h.cpu.with_sys(|s| {
        s.shcsr |= shcsr::BUSFAULTENA;
        s.set_pending(Exception::PEND_SV, true);
    });
    for _ in 0..4 {
        h.cpu.step();
    }
    let cfsr = h.cpu.with_sys(|s| s.cfsr);
    assert_ne!(cfsr & fsr::BF_UNSTKERR, 0, "UNSTKERR; cfsr={cfsr:#x}");
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_PSP);
    assert_eq!(
        h.cpu.msp(),
        STACK - 32,
        "on MSP, which still holds only PendSV's own frame: nothing new stacked"
    );
    assert_eq!(h.cpu.psp(), NOWHERE, "nothing popped");
    assert!(!h.cpu.with_sys(|s| s.is_active(Exception::PEND_SV)));
}

/// An MPU with the harness's code and vectors (`0x0000`-`0x1FFF`) read-only
/// and executable for everyone, and `0x2000`-`0x3FFF` — the stack —
/// read-write for privileged code only. `PRIVDEFENA` set.
fn mpu_with_a_privileged_stack(h: &Harness) {
    h.cpu.with_sys(|s| {
        s.mpu_rbar[0] = 0;
        s.mpu_rasr[0] = (0b110 << 24) | (12 << 1) | 1;
        s.mpu_rbar[1] = 0x2000;
        s.mpu_rasr[1] = (1 << 28) | (0b001 << 24) | (12 << 1) | 1;
        s.mpu_ctrl = 0b101; // ENABLE | PRIVDEFENA
        s.shcsr |= shcsr::MEMFAULTENA | shcsr::BUSFAULTENA;
    });
}

#[test]
fn an_nmi_whose_stacking_faults_at_priority_minus_one_locks_up_once() {
    // FAULTMASK holds Thread mode at -1 and the process stack points at
    // nothing: only NMI can preempt, and its frame cannot be written. That
    // is a lockup at 0xFFFFFFFE (DDI 0403E B1.5.15, "BusFault on memory
    // operation when stacking state on exception entry"), and it must stay
    // one rather than retry the entry every step a frame lower.
    let h = thread_on_a_bad_psp();
    let mut regs = h.cpu.regs();
    regs.faultmask = true;
    h.cpu.set_regs(regs);
    h.cpu.with_sys(|s| s.set_pending(Exception::NMI, true));
    h.cpu.step();
    assert!(h.cpu.is_locked_up());
    assert_eq!(h.cpu.pc(), 0xffff_fffe);
    let psp = h.cpu.psp();
    for _ in 0..8 {
        h.cpu.step();
    }
    assert!(h.cpu.is_locked_up());
    assert_eq!(h.cpu.psp(), psp, "the entry is not retried");
    // Arbitration took the NMI off pending before its entry faulted, so
    // nothing is left to end the lockup and retry the entry.
    assert!(!h.cpu.with_sys(|s| s.is_pending(Exception::NMI)));
    let cfsr = h.cpu.with_sys(|s| s.cfsr);
    assert_ne!(cfsr & fsr::BF_STKERR, 0, "STKERR; cfsr={cfsr:#x}");
}

#[test]
fn stacking_onto_a_task_stack_the_task_cannot_write_is_mstkerr() {
    // An unprivileged thread on the main stack, inside the privileged-only
    // region: `MSR CONTROL, r1 (nPRIV) ; NOP ; B .`.
    let h = Harness::m4(&[0xf381, 0x8814, 0xbf00, 0xe7fe]);
    mpu_with_a_privileged_stack(&h);
    h.cpu.set_reg(13, 0x3000);
    h.cpu.set_reg(1, control::NPRIV);
    h.cpu.step();
    h.cpu.with_sys(|s| s.set_pending(Exception::PEND_SV, true));
    h.cpu.step();
    let cfsr = h.cpu.with_sys(|s| s.cfsr);
    assert_ne!(cfsr & fsr::MM_MSTKERR, 0, "MSTKERR; cfsr={cfsr:#x}");
    assert_eq!(cfsr & fsr::BF_STKERR, 0, "an MPU refusal, not a bus error");
    assert_eq!(h.cpu.current_exception(), Exception::MEM_MANAGE);
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_MSP);
    assert!(h.cpu.with_sys(|s| s.is_pending(Exception::PEND_SV)));
}

#[test]
fn unstacking_from_a_stack_the_task_cannot_read_is_munstkerr() {
    // A privileged thread stacks fine; its PendSV handler drops Thread
    // mode's privilege (`MSR CONTROL, r1 ; BX lr`), so the return reads the
    // frame back as unprivileged code.
    let h = Harness::m4(&[0xbf00, 0xe7fe]);
    put_thumb(&h, 0x300, &[0xf381, 0x8814, 0x4770]);
    h.set_word(u32::from(Exception::PEND_SV.0) * 4, 0x301);
    mpu_with_a_privileged_stack(&h);
    h.cpu.set_reg(13, 0x3000);
    h.cpu.set_reg(1, control::NPRIV);
    h.cpu.with_sys(|s| s.set_pending(Exception::PEND_SV, true));
    h.cpu.step(); // entry: privileged, stacks fine
    assert_eq!(h.cpu.current_exception(), Exception::PEND_SV);
    let frame = h.cpu.msp();
    h.cpu.step(); // MSR CONTROL
    h.cpu.step(); // BX lr: the unstack faults
    let cfsr = h.cpu.with_sys(|s| s.cfsr);
    assert_ne!(cfsr & fsr::MM_MUNSTKERR, 0, "MUNSTKERR; cfsr={cfsr:#x}");
    assert_eq!(h.cpu.current_exception(), Exception::MEM_MANAGE);
    assert_eq!(h.cpu.reg(14), exc_return::THREAD_MSP);
    assert_eq!(
        h.cpu.msp(),
        frame,
        "tail-chained on the frame, nothing popped"
    );
}

// ---------------------------------------------------------------------------
// The system block
// ---------------------------------------------------------------------------

#[test]
fn only_the_implemented_priority_bits_stick() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 3, 8);
    sys.write_word(0xe000_e400, 0xffff_ffff);
    assert_eq!(sys.priority[16], 0xe0);
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.write_word(0xe000_e400, 0xffff_ffff);
    assert_eq!(sys.priority[16], 0xff);
}

#[test]
fn prigroup_masks_the_sub_priority_out_of_a_comparison() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.priority[16] = 0x11;
    sys.priority[17] = 0x10;
    assert_eq!(
        sys.priority_of(Exception(16)),
        0x10,
        "prigroup 0 drops bit 0"
    );
    assert_eq!(sys.priority_of(Exception(17)), 0x10);
    sys.prigroup = 0;
    // Equal group priorities, so neither preempts the other — but which of
    // two *pending* ones is taken first is the sub-priority's to say (DDI
    // 0403E.b B1.5.4: "If multiple pending exceptions have the same group
    // priority, the exception processing logic uses the subpriority field to
    // resolve priority within the group"). IRQ 1 has sub-priority 0 against
    // IRQ 0's 1, and wins despite the higher exception number.
    sys.set_enable(Exception(16), true);
    sys.set_enable(Exception(17), true);
    sys.set_pending(Exception(16), true);
    sys.set_pending(Exception(17), true);
    assert_eq!(sys.highest_pending(), Some((Exception(17), 0x10)));
    // Only a full tie falls back to the exception number.
    sys.priority[16] = 0x10;
    assert_eq!(sys.highest_pending(), Some((Exception(16), 0x10)));
}

#[test]
fn a_pending_exception_that_is_not_enabled_is_never_the_highest() {
    // `highest_pending` answers without walking the pending bits when none
    // of them can be enabled. It has to be the walk's answer every time:
    // every single exception, pending alone and beside a disabled
    // neighbour, with its enable off and on.
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.shcsr = 0;
    for n in 2..Exception::COUNT as u16 {
        if n == 200 {
            continue;
        }
        let e = Exception(n);
        let was = sys.is_enabled(e);
        sys.set_pending(e, true);
        sys.set_pending(Exception(200), true);
        let fault = (4..=6).contains(&n);
        for on in [false, true] {
            if fault {
                // The three whose enables are `SHCSR` bits.
                sys.shcsr = if on { 1 << (12 + n) } else { 0 };
            } else {
                sys.set_enable(e, on);
            }
            assert_eq!(sys.is_enabled(e), on, "exception {n}");
            let highest = sys.highest_pending().map(|(e, _)| e);
            assert_eq!(highest, on.then_some(e), "exception {n}, enabled {on}");
        }
        sys.shcsr = 0;
        sys.set_enable(e, was);
        sys.set_pending(e, false);
    }
    // Interrupt 184 has been pending and disabled throughout.
    assert!(sys.is_pending(Exception(200)));
    assert_eq!(sys.highest_pending(), None);
    sys.set_enable(Exception(200), true);
    assert_eq!(sys.highest_pending().map(|(e, _)| e), Some(Exception(200)));
}

#[test]
fn smmla_and_smmls_wrap_at_sixty_four_bits_instead_of_panicking() {
    // `SMMLS r0, r1, r2, r3` ; `SMMLA r4, r5, r2, r3`, with the accumulator
    // at `0x80000000`: `SInt(R[a]) << 32` is already the most negative
    // sixty-four-bit value, and both products push it further. DDI 0403E.b
    // A7.7.143: "result = (SInt(R[a]) << 32) - SInt(R[n]) * SInt(R[m]); [...]
    // R[d] = result<63:32>" — unbounded integers, so the low sixty-four bits
    // are all that is kept. A debug build used to panic on the subtraction.
    let mut code = Vec::new();
    code.extend(wide(0xfb61_3002));
    code.extend(wide(0xfb55_3402));
    let h = Harness::m4(&code);
    h.cpu.set_reg(1, 1);
    h.cpu.set_reg(2, 1);
    h.cpu.set_reg(3, 0x8000_0000);
    h.cpu.set_reg(5, 0xffff_ffff);
    h.cpu.step();
    // -2^63 - 1 wraps to 2^63 - 1.
    assert_eq!(h.cpu.reg(0), 0x7fff_ffff);
    h.cpu.step();
    // -2^63 + (-1 * 1) likewise.
    assert_eq!(h.cpu.reg(4), 0x7fff_ffff);
}

#[test]
fn basepri_implements_only_the_priority_bits_the_part_has() {
    // A Cortex-M4 here has three priority bits, so `BASEPRI[4:0]` is not
    // there (DDI 0403E.b B1.4.3: "The number of implemented bits in BASEPRI
    // is the same as the number of implemented bits in each field of the
    // priority registers"). `MSR basepri, r0` ; `MRS r1, basepri` ;
    // `MSR basepri_max, r2` ; `MRS r3, basepri`.
    let mut code = Vec::new();
    code.extend(wide(0xf380_8811));
    code.extend(wide(0xf3ef_8111));
    code.extend(wide(0xf382_8812));
    code.extend(wide(0xf3ef_8311));
    let h = Harness::m4(&code);
    h.cpu.set_reg(0, 0x1f);
    h.cpu.set_reg(2, 0x5f);
    h.cpu.step();
    h.cpu.step();
    // Nothing implemented was written, and zero is "masking disabled" — not
    // a mask of everything at priority 0x1f and below.
    assert_eq!(h.cpu.reg(1), 0);
    assert_eq!(h.cpu.regs().basepri, 0);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.reg(3), 0x40);
}

#[test]
fn the_architectural_priorities_are_negative_and_fixed() {
    let sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    assert_eq!(sys.priority_of(Exception::RESET), -3);
    assert_eq!(sys.priority_of(Exception::NMI), -2);
    assert_eq!(sys.priority_of(Exception::HARD_FAULT), -1);
}

#[test]
fn a_systick_wrap_during_a_csr_load_is_seen_before_the_handler() {
    let engines = [
        Engine::Interp,
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        Engine::Jit,
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        Engine::JitHost,
    ];
    for engine in engines {
        for until_wrap in 1..=3 {
            // Thread polls COUNTFLAG: LDR r2,[r1]; LSRS r2,#16; BEQ back;
            // MOVS r5,#1; B .  Its load takes two clocks.
            let h = Harness::m4(&[0x680a, 0x0c12, 0xd0fc, 0x2501, 0xe7fe]);
            h.set_word(15 * 4, 0x301);
            h.set_word(0x300, 0x3601_680c); // LDR r4,[r1]; ADDS r6,#1
            h.set_word(0x304, 0xbf00_4770); // BX lr
            let cpu = ArmV7m::new(Config::CORTEX_M4).with_engine(engine);
            cpu.attach_space(h.cpu.space().unwrap());
            cpu.step(); // reset
            cpu.set_reg(1, 0xe000_e010);
            cpu.with_sys(|sys| {
                sys.syst_rvr = 99;
                sys.syst_cvr = until_wrap;
                sys.syst_csr = 7; // processor clock, TICKINT, enabled
            });
            // Exactly one wrap. On the following clock the flag belongs
            // to the handler. Either way the interrupt must be delivered.
            assert_eq!(cpu.run_budget(60), 60);
            let thread = u32::from(until_wrap <= 2);
            assert_eq!(cpu.reg(6), 1, "handler count, {engine:?}");
            assert_eq!(
                cpu.reg(5),
                thread,
                "thread, wrap at {until_wrap}, {engine:?}"
            );
            assert_eq!(cpu.reg(4), 7 | ((1 - thread) << 16), "handler, {engine:?}");
            assert_eq!(cpu.current_exception(), Exception::THREAD);
        }
    }
}

#[test]
fn a_systick_csr_load_charges_each_clock_once() {
    let h = Harness::m4(&[0x680a]); // LDR r2,[r1]
    h.cpu.set_reg(1, 0xe000_e010);
    h.cpu.with_sys(|sys| {
        sys.syst_rvr = 99;
        sys.syst_cvr = 1;
        sys.syst_csr = 3; // reference clock, TICKINT, enabled
        sys.systick_ref_div = 8;
        sys.systick_ref_phase = 6;
        sys.demcr = DEMCR_TRCENA;
        sys.dwt_ctrl = DWT_CTRL_CYCCNTENA;
    });
    assert_eq!(h.cpu.step(), 2);
    assert_eq!(h.cpu.reg(2), 3 | (1 << 16));
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    h.cpu.with_sys(|sys| {
        assert_eq!(sys.dwt_cyccnt, 2);
        assert_eq!(sys.systick_ref_phase, 0);
        assert_eq!(sys.syst_cvr, 0);
        assert_eq!(sys.syst_csr, 3);
        assert!(sys.is_pending(Exception::SYSTICK));
    });
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::SYSTICK);
}

#[test]
fn a_systick_csr_load_samples_its_own_transfer_within_an_ldm() {
    for until_wrap in 1..=3 {
        let h = Harness::m4(&[0xc90c]); // LDMIA r1!,{r2,r3}
        h.cpu.set_reg(1, 0xe000_e010);
        h.cpu.with_sys(|sys| {
            sys.syst_rvr = 99;
            sys.syst_cvr = until_wrap;
            sys.syst_csr = 5; // processor clock, no interrupt
        });
        assert_eq!(h.cpu.step(), 3);
        // The second transfer is after the CSR read. A wrap on its
        // clock must leave COUNTFLAG set for the next reader.
        let early = u32::from(until_wrap <= 2);
        assert_eq!(h.cpu.reg(2), 5 | (early << 16));
        assert_eq!(h.cpu.reg(3), 99);
        assert_eq!(h.word(0xe000_e018), (100 + until_wrap - 3) % 100);
        assert_eq!(h.word(0xe000_e010), 5 | ((1 - early) << 16));
    }
}

#[test]
fn systick_counts_down_and_reloads() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.syst_rvr = 4;
    sys.syst_cvr = 4;
    sys.syst_csr = 1;
    assert!(!sys.tick_systick(3));
    assert_eq!(sys.syst_cvr, 1);
    assert!(sys.tick_systick(1), "reaching zero is the wrap");
    assert_ne!(sys.syst_csr & (1 << 16), 0, "COUNTFLAG");
    // Reading CSR clears COUNTFLAG; a debug read must not.
    assert_ne!(sys.read_word(0xe000_e010, true).unwrap() & (1 << 16), 0);
    assert_ne!(sys.syst_csr & (1 << 16), 0, "a debug read is not a read");
    assert_ne!(sys.read_word(0xe000_e010, false).unwrap() & (1 << 16), 0);
    assert_eq!(sys.syst_csr & (1 << 16), 0);
}

/// Issue #163: with `CLKSOURCE` clear, SysTick counts the part's external
/// reference — HCLK / 8 on an STM32 (RM0432 §6.2) — and with it set, the
/// processor clock. Split spans see the edges one span of the same length
/// does.
#[test]
fn systick_counts_the_reference_with_clksource_clear() {
    let tick = |sys: &mut Sys, n: u64| {
        let wrapped = sys.tick_systick(n);
        sys.advance_systick_reference(n);
        wrapped
    };
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.systick_ref_div = 8;
    sys.syst_rvr = 100;
    sys.syst_cvr = 100;
    sys.syst_csr = 1; // ENABLE, CLKSOURCE = 0: the reference
    tick(&mut sys, 7);
    assert_eq!(sys.syst_cvr, 100, "seven clocks: no edge yet");
    tick(&mut sys, 1);
    assert_eq!(sys.syst_cvr, 99, "the eighth is the first edge");
    for _ in 0..80 {
        tick(&mut sys, 1);
    }
    assert_eq!(
        sys.syst_cvr, 89,
        "eighty clocks a clock at a time: ten edges"
    );
    tick(&mut sys, 80);
    assert_eq!(sys.syst_cvr, 79, "and in one span");
    tick(&mut sys, 3);
    tick(&mut sys, 5);
    assert_eq!(sys.syst_cvr, 78);
    assert_eq!(sys.systick_clocks(sys.syst_csr, 2), 16);
    sys.syst_csr = 0b101; // CLKSOURCE = 1: the processor clock
    tick(&mut sys, 8);
    assert_eq!(sys.syst_cvr, 70);
    assert_eq!(sys.systick_clocks(sys.syst_csr, 2), 2);
}

#[test]
fn aircr_ignores_a_write_without_its_key() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.write_word(0xe000_ed0c, 0x0000_0700);
    assert_eq!(sys.prigroup, 0);
    sys.write_word(0xe000_ed0c, 0x05fa_0500);
    assert_eq!(sys.prigroup, 5);
    sys.write_word(0xe000_ed0c, 0x05fa_0004);
    assert!(sys.reset_requested);
}

#[test]
fn the_nvic_set_and_clear_registers_address_one_bitmap() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.write_word(0xe000_e100, 0b0101);
    assert_eq!(sys.read_word(0xe000_e100, false).unwrap(), 0b0101);
    sys.write_word(0xe000_e180, 0b0001);
    assert_eq!(sys.read_word(0xe000_e100, false).unwrap(), 0b0100);
    assert!(sys.is_enabled(Exception(18)));
    assert!(!sys.is_enabled(Exception(16)));
}

#[test]
fn the_configurable_faults_are_enabled_by_shcsr_and_nothing_else() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    assert!(!sys.is_enabled(Exception::USAGE_FAULT));
    sys.write_word(0xe000_ed24, shcsr::USGFAULTENA);
    assert!(sys.is_enabled(Exception::USAGE_FAULT));
    assert!(!sys.is_enabled(Exception::BUS_FAULT));
    // NMI and HardFault have no enable bit at all.
    assert!(sys.is_enabled(Exception::NMI));
    assert!(sys.is_enabled(Exception::HARD_FAULT));
}

#[test]
fn a_handler_that_clears_its_own_active_bit_fails_its_return_with_invpc() {
    // The trap DDI 0403E B3.2.13 warns of: PendSV writes `SHCSR` with
    // `PENDSVACT` clear, then returns. `ExceptionReturn()` finds the
    // returning exception inactive, which is `INVPC` (B1.5.8), taken on the
    // frame; UsageFault is disabled, so as a forced HardFault.
    const SHCSR: u32 = 0xe000_ed24;
    let h = Harness::m4(&[0xbf00, 0xe7fe]);
    h.set_word(14 * 4, 0x301);
    h.set_word(0x300, 0x4770_6008); // STR r0, [r1] ; BX lr
    h.set_word(0xe000_ed04, 1 << 28); // ICSR.PENDSVSET
    h.cpu.set_reg(0, 0);
    h.cpu.set_reg(1, SHCSR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::PEND_SV);
    let frame = h.cpu.msp();
    h.cpu.step(); // the store
    h.cpu.step(); // the return
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    let (cfsr, hfsr) = h.cpu.with_sys(|s| (s.cfsr, s.hfsr));
    assert_ne!(cfsr & fsr::UF_INVPC, 0, "INVPC; cfsr={cfsr:#x}");
    assert_ne!(hfsr & fsr::HF_FORCED, 0);
    assert_eq!(h.cpu.msp(), frame, "taken on the frame, nothing popped");
    assert!(!h.cpu.is_locked_up());
}

#[test]
fn shcsr_active_and_pended_bits_are_live_both_ways() {
    // PendSV pended, with a handler that stores `r0` to `[r1]`: the first
    // step enters it, the second makes the store from inside it.
    const SHCSR: u32 = 0xe000_ed24;
    let h = Harness::m4(&[0xbf00, 0xe7fe]);
    h.set_word(14 * 4, 0x301);
    h.set_word(0x300, 0xe7fe_6008); // STR r0, [r1] ; B .
    h.set_word(0xe000_ed04, 1 << 28); // ICSR.PENDSVSET
    h.cpu.set_reg(0, (1 << 15) | shcsr::USGFAULTENA);
    h.cpu.set_reg(1, SHCSR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::PEND_SV);
    let v = h.word(SHCSR);
    assert_ne!(v & (1 << 10), 0, "PENDSVACT; shcsr={v:#x}");

    // PENDSVACT written clear, SVCALLPENDED and USGFAULTENA set: every one
    // of them is read/write (DDI 0403E B3.2.13).
    h.cpu.step();
    assert!(
        !h.cpu.with_sys(|s| s.is_active(Exception::PEND_SV)),
        "writing 0 clears PENDSVACT"
    );
    assert!(
        h.cpu.with_sys(|s| s.is_pending(Exception::SVCALL)),
        "SVCALLPENDED"
    );
    assert!(
        h.cpu.with_sys(|s| s.is_enabled(Exception::USAGE_FAULT)),
        "and the enables still work"
    );

    // And a write of one makes an exception active.
    h.set_word(SHCSR, 1 << 11);
    assert!(
        h.cpu.with_sys(|s| s.is_active(Exception::SYSTICK)),
        "SYSTICKACT"
    );
    assert_eq!(h.word(SHCSR) & (1 << 11), 1 << 11);
}

#[test]
fn an_unimplemented_ppb_register_reads_as_zero_rather_than_faulting() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    // The ITM's trace enable: firmware probes for it, and a fault would be a
    // worse answer than "not present".
    assert_eq!(sys.read_word(0xe000_0e00, false), Some(0));
    // The DWT's profile counters, which `DWT_CTRL.NOPRFCNT` says are not
    // there — so software can tell "absent" from "implemented and idle".
    assert_eq!(sys.read_word(0xe000_1008, false), Some(0));
    assert_ne!(sys.read_word(DWT_CTRL, false).unwrap() & (1 << 24), 0);
    // Outside the PPB there is nothing to answer with.
    assert_eq!(sys.read_word(0x2000_0000, false), None);
}

#[test]
fn the_mpu_permission_matrix_matches_the_manual() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    // Region 0: 256 bytes at 0x1000, privileged read/write, no user access.
    sys.mpu_rbar[0] = 0x1000;
    sys.mpu_rasr[0] = (0b001 << 24) | (7 << 1) | 1;
    sys.mpu_ctrl = 0b101; // ENABLE | PRIVDEFENA
    assert!(sys.mpu_permits(0x1000, Access::Write, true, 0));
    assert!(!sys.mpu_permits(0x1000, Access::Write, false, 0));
    assert!(!sys.mpu_permits(0x1000, Access::Read, false, 0));
    // Outside every region, privileged code falls back on the default map.
    assert!(sys.mpu_permits(0x2000, Access::Write, true, 0));
    assert!(!sys.mpu_permits(0x2000, Access::Write, false, 0));

    // AP 0b110 is read-only for everybody.
    sys.mpu_rasr[0] = (0b110 << 24) | (7 << 1) | 1;
    assert!(sys.mpu_permits(0x1000, Access::Read, false, 0));
    assert!(!sys.mpu_permits(0x1000, Access::Write, true, 0));

    // XN forbids a fetch and nothing else.
    sys.mpu_rasr[0] = (0b011 << 24) | (1 << 28) | (7 << 1) | 1;
    assert!(sys.mpu_permits(0x1000, Access::Read, false, 0));
    assert!(!sys.mpu_permits(0x1000, Access::Fetch, false, 0));

    // With HFNMIENA clear the MPU is off while the priority is negative,
    // which is what keeps a fault handler runnable when the MPU is what
    // broke.
    sys.mpu_rasr[0] = (7 << 1) | 1; // AP 000: no access to anybody
    assert!(!sys.mpu_permits(0x1000, Access::Read, true, 0));
    assert!(sys.mpu_permits(0x1000, Access::Read, true, -1));
}

#[test]
fn a_disabled_mpu_sub_region_falls_through_to_the_next_match() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    // 2 KiB at 0x1000 with the second eighth switched out.
    sys.mpu_rbar[0] = 0x1000;
    sys.mpu_rasr[0] = (1 << 9) | (10 << 1) | 1; // AP 000, sub-region 1 off
    sys.mpu_ctrl = 0b101;
    assert!(!sys.mpu_permits(0x1000, Access::Read, true, 0));
    assert!(
        sys.mpu_permits(0x1100, Access::Read, true, 0),
        "the disabled eighth is background, and privileged code has the \
         default map"
    );
}

#[test]
fn the_private_peripheral_bus_is_reachable_from_guest_memory() {
    // `LDR.W r1, [r0]` against CPUID: the block is part of the processor, so
    // it answers whether or not the machine mapped anything there.
    let h = Harness::m4(&wide(0xf8d0_1000));
    h.cpu.set_reg(0, 0xe000_ed00);
    h.cpu.step();
    assert_eq!(h.cpu.reg(1), CPUID_CORTEX_M4);
}

/// Drop Thread mode to unprivileged, as `MSR CONTROL` with `nPRIV` would.
fn unprivileged(h: &Harness) {
    let mut regs = h.cpu.regs();
    regs.control |= control::NPRIV;
    h.cpu.set_regs(regs);
}

#[test]
fn unprivileged_scs_access_is_a_precise_busfault() {
    // `LDR r0, [r1]` with `r1 = ICSR`. Every SCS register but `STIR` is
    // privileged-only on ARMv7-M, and the refusal is a precise BusFault
    // naming the address (DDI 0403E B3.1.1, B3.2).
    const ICSR: u32 = 0xe000_ed04;
    let h = Harness::m4(&[0x6808, 0xe7fe]);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    unprivileged(&h);
    h.cpu.set_reg(1, ICSR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    let cfsr = h.cpu.with_sys(|s| s.cfsr);
    assert_ne!(cfsr & fsr::BF_PRECISERR, 0, "PRECISERR; cfsr={cfsr:#x}");
    assert_eq!(h.cpu.with_sys(|s| s.bfar), ICSR);

    // A write is refused the same way, and never reaches the NVIC.
    // `STR r0, [r1]` with `r1 = NVIC_ISER0`.
    let h = Harness::m4(&[0x6008, 0xe7fe]);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    unprivileged(&h);
    h.cpu.set_reg(0, 1);
    h.cpu.set_reg(1, 0xe000_e100);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    assert!(!h.cpu.with_sys(|s| s.is_enabled(Exception::IRQ0)));

    // Privileged, the same load is an ordinary read.
    let h = Harness::m4(&[0x6808, 0xe7fe]);
    h.cpu.set_reg(1, ICSR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn stir_is_open_to_unprivileged_code_only_with_usersetmpend() {
    // `STR r0, [r1]` with `r1 = STIR`, `r0 = 5`.
    const STIR: u32 = 0xe000_ef00;
    let h = Harness::m4(&[0x6008, 0xe7fe]);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    unprivileged(&h);
    h.cpu.set_reg(0, 5);
    h.cpu.set_reg(1, STIR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    assert!(!h.cpu.with_sys(|s| s.is_pending(Exception(16 + 5))));

    // With `CCR.USERSETMPEND` the write goes through (DDI 0403E B3.4.3).
    let h = Harness::m4(&[0x6008, 0xe7fe]);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    h.set_word(0xe000_ed14, ccr::STKALIGN | ccr::USERSETMPEND);
    unprivileged(&h);
    h.cpu.set_reg(0, 5);
    h.cpu.set_reg(1, STIR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
    assert!(h.cpu.with_sys(|s| s.is_pending(Exception(16 + 5))));

    // It opens a write to `STIR` and nothing else: a read of it is still
    // refused. `LDR r0, [r1]`.
    let h = Harness::m4(&[0x6808, 0xe7fe]);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    h.set_word(0xe000_ed14, ccr::STKALIGN | ccr::USERSETMPEND);
    unprivileged(&h);
    h.cpu.set_reg(1, STIR);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
}

#[test]
fn the_cortex_m7_cache_and_tcm_registers_are_privileged_too() {
    // They sit in the SCS (DDI 0403E B2.2.7 puts the cache maintenance
    // operations at 0xE000EF50-0xE000EF78; the Cortex-M7's `ITCMCR` is at
    // 0xE000EF90), so the SCS rule covers them and an unprivileged
    // `ICIALLU` or `ITCMCR` read is a BusFault, not a cache operation.
    const ICIALLU: u32 = 0xe000_ef50;
    const ITCMCR: u32 = 0xe000_ef90;
    for (insn, addr) in [(0x6008u16, ICIALLU), (0x6808, ITCMCR)] {
        let h = Harness::new(Config::CORTEX_M7, &[insn, 0xe7fe]);
        h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
        unprivileged(&h);
        h.cpu.set_reg(1, addr);
        h.cpu.step();
        assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT, "{addr:#x}");
        assert_eq!(h.cpu.with_sys(|s| s.bfar), addr);

        // Privileged, the same access is made.
        let h = Harness::new(Config::CORTEX_M7, &[insn, 0xe7fe]);
        h.cpu.set_reg(1, addr);
        h.cpu.step();
        assert_eq!(h.cpu.current_exception(), Exception::THREAD, "{addr:#x}");
    }
}

#[test]
fn the_rest_of_the_ppb_is_left_to_its_own_rules_on_armv7m() {
    // `DWT_CYCCNT` is outside the SCS: unprivileged code reaching it is
    // not this check's business (DDI 0403E B3.1.1 leaves the debug
    // components' rules to part C), so the load is made.
    let h = Harness::m4(&[0x6808, 0xe7fe]);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    unprivileged(&h);
    h.cpu.set_reg(1, DWT_CYCCNT);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

// ---------------------------------------------------------------------------
// The device surface
// ---------------------------------------------------------------------------

#[test]
fn the_state_round_trips_through_a_snapshot() {
    let h = Harness::m4(&[0x2042]);
    h.cpu.step();
    h.cpu.set_irq(3, true);
    h.cpu.pend_irq(5);
    h.cpu.with_sys(|s| {
        s.vtor = 0x2000_0000;
        s.priority[20] = 0x40;
        s.cfsr = fsr::UF_UNDEFINSTR;
        s.mpu_rbar[2] = 0x1234_5600;
    });
    h.cpu.set_reg(9, 0x9999);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        Device::save(h.cpu.as_ref(), &mut chunk).unwrap();
    }
    let bytes = writer.to_vec().unwrap();

    let restored = ArmV7m::new(Config::CORTEX_M4);
    let reader = StateReader::new(&bytes).unwrap();
    let migrations = Migrations::new();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &migrations)
        .unwrap();
    Device::load(&restored, &mut chunk.reader()).unwrap();

    assert_eq!(restored.regs(), h.cpu.regs());
    assert_eq!(restored.cycles(), h.cpu.cycles());
    assert!(restored.irq_asserted(3));
    assert!(restored.with_sys(|s| s.is_pending(Exception(21))));
    assert_eq!(restored.vtor(), 0x2000_0000);
    assert_eq!(restored.with_sys(|s| s.priority[20]), 0x40);
    assert_eq!(restored.with_sys(|s| s.cfsr), fsr::UF_UNDEFINSTR);
    assert_eq!(restored.with_sys(|s| s.mpu_rbar[2]), 0x1234_5600);
}

#[test]
fn a_reset_latched_on_the_pin_and_not_yet_taken_survives_a_snapshot() {
    let snapshot = |cpu: &ArmV7m| {
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name).unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
            Device::save(cpu, &mut chunk).unwrap();
        }
        writer.to_vec().unwrap()
    };
    let restore = |cpu: &ArmV7m, bytes: &[u8]| {
        let reader = StateReader::new(bytes).unwrap();
        let migrations = Migrations::new();
        let chunk = reader
            .load("cpu", CLASS.name, CLASS.version, &migrations)
            .unwrap();
        Device::load(cpu, &mut chunk.reader()).unwrap();
        // A wire held high can be announced a second time at restore.
        cpu.lines.set_reset(true);
        cpu.after_load();
    };
    let h = Harness::m4(&[0x2042, 0x2043]);
    h.cpu.step();
    h.cpu.step();
    let quiet = snapshot(&h.cpu);
    h.cpu.lines.set_reset(true);
    let latched = snapshot(&h.cpu);
    assert_eq!(latched.len(), quiet.len() + 1, "one byte, and only then");

    let other = Harness::m4(&[0x2042, 0x2043]);
    restore(&other.cpu, &latched);
    assert!(!other.cpu.reset_pending(), "still only latched");
    other.cpu.step();
    assert_eq!(
        other.cpu.pc(),
        ENTRY,
        "the next step ran the reset sequence"
    );
    other.cpu.lines.set_reset(true);
    restore(&other.cpu, &quiet);
    other.cpu.step();
    assert_ne!(other.cpu.pc(), ENTRY, "the latch was not saved");
}

#[test]
fn the_device_surface_is_wired_up() {
    let h = Harness::m4(&[0x2042, 0x2043]);
    assert!(Device::is_runnable(h.cpu.as_ref()));
    assert_eq!(h.cpu.class().name, "cpu.arm.v7m");
    let used = Device::run(
        h.cpu.as_ref(),
        rsemu_core::sched::Budget {
            until: rsemu_core::clock::GlobalTime::ZERO,
            ticks: 1,
        },
    );
    assert!(used.ticks > 0);
    Device::reset(h.cpu.as_ref(), rsemu_core::device::ResetKind::Cold);
    assert!(h.cpu.reset_pending());
    h.cpu.step();
    assert_eq!(h.cpu.pc(), ENTRY);
}

#[test]
fn realize_does_nothing_outward_and_bind_is_what_needs_a_space() {
    use rsemu_core::device::{Deferred, RealizeCtx};
    use rsemu_core::space::RequesterId;

    // Realize runs *before* the machine hands anything out, so a
    // `space.is_none()` check there would refuse every machine. The check
    // belongs where the space arrives, which is `Instance::bind`
    // (`ROADMAP.md` §4.4).
    let cpu = ArmV7m::new(Config::CORTEX_M4);
    let mut deferred = Deferred::new();
    let hosts = rsemu_core::HostObjects::new();
    let mut ctx = RealizeCtx::new("cpu", RequesterId::ANONYMOUS, &mut deferred, &hosts);
    assert!(Device::realize(&cpu, &mut ctx).is_ok());
    assert!(cpu.space().is_none(), "realize attaches nothing");
}

#[test]
fn the_interrupt_pins_are_named_by_number() {
    use rsemu_core::wire::{Level, WireId};

    let h = Harness::m4(&[0xbf00]);
    let src = WireId::new(1);
    // The NVIC is inside the core, so a peripheral drives an interrupt
    // *number* on the core itself rather than a controller between them.
    let pin = Device::sink(h.cpu.as_ref(), "irq38", &[src]).expect("irq38");
    assert_eq!(pin.line, 38);
    pin.sink.set_level(src, 0, Level::High);
    assert!(h.cpu.irq_asserted(38));

    assert!(Device::sink(h.cpu.as_ref(), "irq0", &[src]).is_some());
    assert!(Device::sink(h.cpu.as_ref(), "irq239", &[src]).is_some());
    // 240 external interrupts is all there is room for in 256 exception
    // numbers, and a pin the core has no vector for is an error rather than a
    // line that silently goes nowhere.
    assert!(Device::sink(h.cpu.as_ref(), "irq240", &[src]).is_none());
    // One spelling per pin: two would be two nets in the wire graph.
    assert!(Device::sink(h.cpu.as_ref(), "irq07", &[src]).is_none());
    assert!(Device::sink(h.cpu.as_ref(), "irq", &[src]).is_none());
    assert!(Device::sink(h.cpu.as_ref(), "irqx", &[src]).is_none());
}

#[test]
fn a_sink_survives_the_handover_to_the_wire() {
    use rsemu_core::wire::{Level, WireId};

    // A net holds its sinks *weakly*, so the device has to keep the strong
    // reference or the wire delivers to a pin that died on handover.
    let h = Harness::m4(&[0xbf00]);
    let src = WireId::new(1);
    let pin = Device::sink(h.cpu.as_ref(), "irq5", &[src]).expect("irq5");
    let weak = Arc::downgrade(&pin.sink);
    drop(pin);
    let alive = weak.upgrade().expect("the core still owns the pin");
    alive.set_level(src, 0, Level::High);
    assert!(h.cpu.irq_asserted(5));
}

#[test]
fn the_nmi_pin_is_not_one_of_the_numbered_ones() {
    use rsemu_core::wire::{Level, WireId};

    let h = Harness::m4(&[0xbf00, 0xbf00]);
    let src = WireId::new(1);
    h.set_word(2 * 4, 0x301); // the NMI vector
    h.set_word(0x300, 0xe7fe); // `B .`
    let nmi = Device::sink(h.cpu.as_ref(), "nmi", &[src]).expect("nmi");
    assert_eq!(nmi.line, u32::from(Exception::NMI.0));
    nmi.sink.set_level(src, 0, Level::High);
    assert!(h.cpu.nmi_asserted());
    h.cpu.step();
    assert_eq!(
        h.cpu.current_exception(),
        Exception::NMI,
        "NMI has no enable bit to be disabled by"
    );
}

#[test]
fn the_reset_pin_is_a_signal_and_not_a_method_call() {
    use rsemu_core::wire::{Level, WireId};

    let h = Harness::m4(&[0x2042]);
    let src = WireId::new(1);
    h.cpu.step();
    assert_eq!(h.cpu.reg(0), 0x42);
    let reset = Device::sink(h.cpu.as_ref(), "reset", &[src]).expect("reset");
    reset.sink.set_level(src, 0, Level::High);
    h.cpu.step(); // the sequence runs
    assert_eq!(h.cpu.pc(), ENTRY, "the reset sequence re-read the vectors");
}

#[test]
fn a_warm_reset_does_not_invent_a_level_for_an_input_pin() {
    let h = Harness::m4(&[0xbf00]);
    h.cpu.set_irq(7, true);
    h.cpu.set_nmi(true);
    Device::reset(h.cpu.as_ref(), rsemu_core::device::ResetKind::Warm);
    assert!(
        h.cpu.irq_asserted(7) && h.cpu.nmi_asserted(),
        "a warm reset has drivers; clearing what they assert would lie"
    );
    Device::reset(h.cpu.as_ref(), rsemu_core::device::ResetKind::Cold);
    assert!(!h.cpu.irq_asserted(7) && !h.cpu.nmi_asserted());
}

#[test]
fn a_scheduler_budget_is_never_overrun() {
    use rsemu_core::clock::GlobalTime;
    use rsemu_core::sched::Budget;

    // Nothing here costs one cycle, so a one-tick budget must overshoot — and
    // the overshoot has to be *carried*, not reported, because the scheduler
    // treats an overrun as fatal: it has already executed past an event that
    // should have stopped it.
    let h = Harness::m4(&[0xfb00, 0xf000, 0xfb00, 0xf000, 0xfb00, 0xf000]);
    let before = h.cpu.cycles();
    let mut consumed = 0u64;
    for _ in 0..6 {
        let used = Device::run(
            h.cpu.as_ref(),
            Budget {
                until: GlobalTime::ZERO,
                ticks: 1,
            },
        );
        assert!(
            used.ticks <= 1,
            "consumed {} of a 1-tick budget",
            used.ticks
        );
        consumed += used.ticks;
    }
    assert_eq!(consumed, 6, "a paid-down debt still spends the budget");
    // The two accountings agree to within what is still owed. That is the
    // invariant the debt exists to keep.
    assert_eq!(h.cpu.cycles() - before, consumed + h.cpu.cycle_debt());
}

#[test]
fn the_schema_and_the_sinks_agree_about_every_pin() {
    use rsemu_core::machine::validate::PortDir;
    use rsemu_core::wire::WireId;

    let h = Harness::m4(&[0xbf00]);
    let schema = super::schema();
    let src = WireId::new(1);
    for name in ["irq0", "irq38", "irq239", "nmi", "reset", "hold", "rxev"] {
        let port = schema
            .port_named(name)
            .unwrap_or_else(|| panic!("the schema should know `{name}`"));
        assert_eq!(port.dir, PortDir::In, "{name}");
        assert!(
            Device::sink(h.cpu.as_ref(), name, &[src]).is_some(),
            "the device should build `{name}`"
        );
    }
    for name in ["irq240", "irq07", "irq", "wfi"] {
        assert!(schema.port_named(name).is_none(), "{name}");
        assert!(
            Device::sink(h.cpu.as_ref(), name, &[src]).is_none(),
            "{name}"
        );
    }
    // What it drives is for the SoC around it: the reset request, the
    // deep-sleep indication and the `SEV` pulse, and nothing else.
    let outs: Vec<&str> = schema
        .ports
        .iter()
        .filter(|p| p.dir == PortDir::Out)
        .map(|p| p.name.as_ref())
        .collect();
    assert_eq!(outs, ["sysresetreq", "sleepdeep", "txev"]);
    for name in outs {
        assert!(
            Device::sink(h.cpu.as_ref(), name, &[src]).is_none(),
            "{name} is not an input"
        );
    }
}

/// A core whose vector table is at `0x2000` and *nothing* at zero, booting
/// through the `vtor` property — the STM32U5 shape.
fn booting_from_vtor() -> (Arc<ArmV7m>, Arc<RamStore>) {
    let ram = Arc::new(RamStore::new(0x1000));
    ram.write_at(0, &0x2000_0800u32.to_le_bytes()).unwrap(); // SP
    ram.write_at(4, &0x0000_2101u32.to_le_bytes()).unwrap(); // PC
    ram.write_at(0x100, &0xe7feu16.to_le_bytes()).unwrap(); // B .
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("boot", Arc::clone(&ram)), 0x2000)
        .unwrap();
    let props = Props::new()
        .with("part", Value::from("cortex-m4"))
        .with("vtor", Value::from(0x2000u64));
    let cpu = Arc::new(ArmV7m::from_props(&props).unwrap());
    cpu.attach_space(Arc::new(space));
    (cpu, ram)
}

#[test]
fn the_vtor_property_is_where_the_reset_sequence_reads_sp_and_pc() {
    let (cpu, _ram) = booting_from_vtor();
    assert_eq!(cpu.config().reset_vtor, 0x2000);
    assert_eq!(cpu.vtor(), 0x2000, "visible before the first step");
    cpu.step();
    assert_eq!(cpu.msp(), 0x2000_0800);
    assert_eq!(cpu.pc(), 0x2100);
    assert!(!cpu.is_locked_up());

    // Bits [6:0] of VTOR are zero; a misaligned one is refused, not rounded.
    let props = Props::new().with("vtor", Value::from(0x2010u64));
    assert!(ArmV7m::from_props(&props).is_err());
    assert_eq!(
        ArmV7m::from_props(&Props::new())
            .unwrap()
            .config()
            .reset_vtor,
        0
    );
}

#[test]
fn a_warm_reset_returns_the_scs_to_its_reset_values_but_not_the_debug_logic() {
    // TakeReset's ResetSCSRegs() (DDI 0403 B1.5.5). The case that matters: a
    // firmware enables an interrupt, moves VTOR to a table that serves it, and
    // resets; the source is still asserted. After the reset the interrupt
    // must be disabled, or it is taken against the boot table.
    let (cpu, _ram) = booting_from_vtor();
    cpu.step();
    cpu.with_sys(|s| {
        assert!(s.write_word(0xe000_e100, 1 << 20)); // NVIC_ISER0: IRQ 20
        assert!(s.write_word(0xe000_e010, 0x7)); // SysTick on
        assert!(s.write_word(0xe000_ed24, 0x7_0000)); // SHCSR: faults enabled
        assert!(s.write_word(0xe000_edfc, 1 << 24)); // DEMCR.TRCENA
    });
    cpu.set_irq(20, true);
    Device::reset(cpu.as_ref(), rsemu_core::device::ResetKind::Warm);
    cpu.step();
    cpu.with_sys(|s| {
        assert_eq!(
            s.read_word(0xe000_e100, true),
            Some(0),
            "NVIC enables cleared"
        );
        assert_eq!(
            s.read_word(0xe000_e010, true).unwrap() & 1,
            0,
            "SysTick off"
        );
        assert_eq!(s.read_word(0xe000_ed24, true), Some(0), "SHCSR reset");
        assert_eq!(
            s.read_word(0xe000_edfc, true).unwrap() & (1 << 24),
            1 << 24,
            "DEMCR kept"
        );
    });
    // The still-asserted line is not taken: the core runs its reset code.
    assert_eq!(cpu.pc(), 0x2100);
    cpu.step();
    assert_eq!(cpu.current_exception(), Exception::THREAD);
}

#[test]
fn every_reset_puts_vtor_back_to_its_reset_value() {
    let (cpu, _ram) = booting_from_vtor();
    cpu.step();
    // The guest moves the table, then asks for a reset, which the machine
    // carries out as a warm reset of the core.
    cpu.with_sys(|s| {
        assert!(s.write_word(0xe000_ed08, 0x0000_0400));
        assert!(s.write_word(0xe000_ed0c, 0x05fa_0004));
    });
    assert_eq!(cpu.vtor(), 0x400);
    assert!(cpu.reset_requested());
    cpu.clear_reset_request();
    Device::reset(cpu.as_ref(), rsemu_core::device::ResetKind::Warm);
    cpu.step();
    assert_eq!(cpu.vtor(), 0x2000);
    assert_eq!(cpu.pc(), 0x2100);

    // The reset pin, the same way.
    cpu.with_sys(|s| s.vtor = 0x400);
    cpu.lines().set_reset(true);
    cpu.step();
    assert_eq!(cpu.vtor(), 0x2000);
    assert_eq!(cpu.pc(), 0x2100);

    // And a cold one.
    cpu.with_sys(|s| s.vtor = 0x400);
    Device::reset(cpu.as_ref(), rsemu_core::device::ResetKind::Cold);
    cpu.step();
    assert_eq!(cpu.vtor(), 0x2000);
    assert_eq!(cpu.pc(), 0x2100);
}

#[test]
fn set_vtor_moves_the_reset_value_too() {
    let (cpu, _ram) = booting_from_vtor();
    cpu.set_vtor(0x2000);
    cpu.with_sys(|s| s.vtor = 0);
    cpu.request_reset();
    cpu.step();
    assert_eq!(cpu.vtor(), 0x2000);
    assert_eq!(cpu.pc(), 0x2100);
}

#[test]
fn from_props_names_a_part_and_rejects_a_typo() {
    let props = Props::new().with("part", Value::from("cortex-m7"));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert_eq!(cpu.config().cpuid, CPUID_CORTEX_M7);
    assert_eq!(cpu.config().priority_bits, 4);

    // An ARMv6-M part is a name only where `cpu-arm-v6m` is compiled in;
    // without it the board is refused rather than handed a Thumb-2 core.
    let props = Props::new().with("part", Value::from("cortex-m0"));
    assert_eq!(
        ArmV7m::from_props(&props).is_ok(),
        cfg!(feature = "cpu-arm-v6m")
    );
    // And a part nobody models is refused whatever is compiled in.
    let props = Props::new().with("part", Value::from("cortex-m23"));
    assert!(ArmV7m::from_props(&props).is_err());

    // A property nobody accepts is nearly always a typo, and silently
    // ignoring it is how an afternoon disappears.
    let props = Props::new().with("prioritybits", Value::from(4u64));
    assert!(ArmV7m::from_props(&props).is_err());

    let props = Props::new()
        .with("part", Value::from("cortex-m4"))
        .with("dsp", Value::from(false));
    let cpu = ArmV7m::from_props(&props).unwrap();
    assert!(!cpu.config().ext.dsp);
}

#[test]
fn the_disassembler_walks_both_widths() {
    let mut code = Vec::new();
    code.push(0x2042);
    code.extend_from_slice(&wide(0xf8d0_1004));
    code.push(0x4770);
    let h = Harness::m4(&code);
    let listed = h.cpu.disassemble(ENTRY, 3);
    assert_eq!(listed.len(), 3);
    assert_eq!(listed[0].width, 2);
    assert_eq!(listed[1].width, 4);
    assert_eq!(listed[2].addr, ENTRY + 6);
    let text: Vec<String> = listed.iter().map(|l| format!("{}", l.insn)).collect();
    assert_eq!(text[0], "MOVS r0, #66");
    assert_eq!(text[1], "LDR r1, [r0, #4]");
    assert_eq!(text[2], "BX lr");
}

#[test]
fn a_debug_read_does_not_disturb_the_system_block() {
    let h = Harness::m4(&[0xbf00]);
    h.cpu.with_sys(|s| {
        s.syst_csr = 1 | (1 << 16);
    });
    // The disassembler reads with debug attributes; so does anything else
    // that must not have side effects (`ROADMAP.md` §15, invariant 5).
    let _ = h.cpu.disassemble(ENTRY, 1);
    assert_ne!(h.cpu.with_sys(|s| s.syst_csr) & (1 << 16), 0);
}

#[test]
fn an_interrupt_pin_drives_the_nvic() {
    use rsemu_core::wire::{Level, WireId, WireSink};
    let h = Harness::m4(&[0xbf00]);
    let src = WireId::new(1);
    let pin = InterruptPin::new(h.cpu.lines(), 3, &[src]);
    assert_eq!(pin.irq(), 3);
    pin.set_level(src, 0, Level::High);
    assert!(h.cpu.irq_asserted(3));
    pin.set_level(src, 0, Level::Low);
    assert!(!h.cpu.irq_asserted(3));
}

#[test]
fn a_level_input_re_pends_until_it_is_released() {
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00, 0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0x4770); // the handler returns immediately
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.set_irq(0, true);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.step(); // `BX lr`: return, and the level re-pends
    h.cpu.step();
    assert_eq!(
        h.cpu.current_exception(),
        Exception::IRQ0,
        "a level that nobody cleared comes straight back"
    );
    h.cpu.set_irq(0, false);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn a_pended_interrupt_does_not_re_pend_on_its_own() {
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00]);
    h.set_word(16 * 4, 0x301);
    h.set_word(0x300, 0x4770);
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::IRQ0);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::THREAD);
}

#[test]
fn a_bus_fault_names_the_address_it_could_not_reach() {
    // Nothing is mapped above RAM, and an unmapped access is an external
    // abort rather than a silent zero (`ROADMAP.md` §4.1).
    let h = Harness::m4(&wide(0xf8d0_1000));
    h.cpu.set_reg(0, 0x4000_0000);
    h.cpu.with_sys(|s| s.shcsr |= shcsr::BUSFAULTENA);
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::BUS_FAULT);
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::BF_PRECISERR != 0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::BF_BFARVALID != 0));
    assert_eq!(h.cpu.with_sys(|s| s.bfar), 0x4000_0000);
    let (count, last) = h.cpu.bus_faults();
    assert_eq!(count, 1);
    assert_eq!(last, 0x4000_0000);
}

#[test]
fn a_fault_with_its_handler_disabled_escalates() {
    let h = Harness::m4(&[0xde00]);
    h.set_word(3 * 4, 0x301);
    h.set_word(0x300, 0xe7fe);
    // `USGFAULTENA` is clear out of reset, so this must land in HardFault.
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert!(h.cpu.with_sys(|s| s.hfsr & fsr::HF_FORCED != 0));
    assert!(h.cpu.with_sys(|s| s.cfsr & fsr::UF_UNDEFINSTR != 0));
}

#[test]
fn access_width_reads_the_right_slice_of_a_ppb_word() {
    // `SHPR2` byte 3 is SVCall's priority: byte access to the priority
    // registers is the one sub-word access the architecture guarantees.
    let h = Harness::m4(&[0xbf00]);
    h.cpu.with_sys(|s| s.priority[11] = 0xc0);
    let space = h.cpu.space().unwrap();
    let _ = space;
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.priority[11] = 0xc0;
    assert_eq!(sys.read_word(0xe000_ed1c, false).unwrap() >> 24, 0xc0);
}

#[test]
fn a_part_without_an_mpu_says_so_and_permits_everything() {
    let cfg = Config {
        ext: Extensions {
            mpu: false,
            ..Config::CORTEX_M4.ext
        },
        ..Config::CORTEX_M4
    };
    let h = Harness::new(cfg, &wide(0xf8d0_1000));
    // `MPU_TYPE.DREGION` is how firmware discovers there is no MPU.
    h.cpu.set_reg(0, 0xe000_ed90);
    h.cpu.step();
    assert_eq!(h.cpu.reg(1) & 0xff00, 0);
    // Enabling it is write-ignored, and no access can be refused.
    h.cpu.with_sys(|s| {
        s.write_word(0xe000_ed94, 0b001);
        assert_eq!(s.mpu_ctrl, 0);
        assert!(s.mpu_permits(0x1000, Access::Write, false, 0));
    });
}

#[test]
fn the_configuration_never_claims_a_floating_point_unit_it_does_not_have() {
    // A named part without the option must not grow one, and `config()` must
    // not say it did: firmware that trusted it would take a `NOCP` UsageFault
    // on its first `VMOV`. Where `cpu-arm-v7m-fp` is not compiled in, even a
    // configuration that asks for a unit gets none.
    assert_eq!(Config::CORTEX_M4.ext.fp, FpUnit::None);
    assert_eq!(Config::CORTEX_M3.ext.fp, FpUnit::None);
    let cfg = Config {
        ext: Extensions {
            fp: FpUnit::V4Sp,
            ..Config::CORTEX_M4.ext
        },
        ..Config::CORTEX_M4
    };
    let claimed = ArmV7m::new(cfg).config().ext.fp;
    if cfg!(feature = "cpu-arm-v7m-fp") {
        assert_eq!(claimed, FpUnit::V4Sp);
    } else {
        assert_eq!(claimed, FpUnit::None);
    }
}

#[test]
fn regs_display_names_the_mode_it_is_in() {
    let regs = Regs {
        xpsr: xpsr::T | xpsr::Z | 11,
        ..Regs::new()
    };
    let text = format!("{regs}");
    assert!(text.contains("nZcvq"), "{text}");
    assert!(text.contains("svcall"), "{text}");
}

#[test]
fn width_matches_the_fetch_the_decoder_would_ask_for() {
    assert_eq!(Insn::width_of(0x2042), 2);
    assert_eq!(Insn::width_of(0xf8d0), 4);
    assert_eq!(Width::U16.bytes(), 2);
}

// ---------------------------------------------------------------------------
// The DWT cycle counter (DDI 0403 C1.6.5 and C1.8.7)
// ---------------------------------------------------------------------------

/// `n` `NOP`s.
fn nops(n: usize) -> Vec<u16> {
    alloc::vec![0xbf00u16; n]
}

/// The two writes every vendor HAL makes before it reads `DWT_CYCCNT`, in the
/// order it makes them: the trace block first, then the counter.
fn enable_cyccnt(h: &Harness) {
    h.set_word(DEMCR, DEMCR_TRCENA);
    h.set_word(DWT_CTRL, DWT_CTRL_CYCCNTENA);
}

/// Where [`cyccnt_delay_loop`] parks once its wait is over.
const PARK_PC: u32 = ENTRY + 12;

/// The idiom this whole register exists for, as Thumb:
///
/// ```text
///     ldr  r1, =DWT_CYCCNT
///     ldr  r0, [r1]
/// loop:
///     ldr  r2, [r1]
///     subs r2, r2, r0
///     cmp  r2, #n
///     blo  loop
/// park:
///     b    park
/// ```
///
/// With the counter pinned at zero `r2` is always zero and `blo` is always
/// taken, which is the silent hang the register's absence caused.
fn cyccnt_delay_loop(n: u16) -> Vec<u16> {
    assert!(n <= 0xff, "`CMP Rn,#imm8` carries eight bits");
    alloc::vec![
        0x4903,     // ldr  r1, [pc, #12]
        0x6808,     // ldr  r0, [r1]
        0x680a,     // ldr  r2, [r1]
        0x1a12,     // subs r2, r2, r0
        0x2a00 | n, // cmp  r2, #n
        0xd3fb,     // blo  -10
        0xe7fe,     // b    .
        0xbf00,     // nop, to align the literal
        (DWT_CYCCNT & 0xffff) as u16,
        (DWT_CYCCNT >> 16) as u16,
    ]
}

#[test]
fn cyccnt_is_frozen_until_trcena_and_cyccntena_are_both_set() {
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00]);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.word(DWT_CYCCNT), 0);
    // `TRCENA` alone is not enough, and — the half that bites — neither is
    // `CYCCNTENA` alone, because a write to `DWT_CTRL` with the trace block
    // off does not stick.
    h.set_word(DWT_CTRL, DWT_CTRL_CYCCNTENA);
    assert_eq!(h.word(DWT_CTRL) & DWT_CTRL_CYCCNTENA, 0);
    h.cpu.step();
    assert_eq!(h.word(DWT_CYCCNT), 0);

    h.set_word(DEMCR, DEMCR_TRCENA);
    assert_eq!(h.word(DEMCR), DEMCR_TRCENA);
    h.set_word(DWT_CTRL, DWT_CTRL_CYCCNTENA);
    assert_eq!(h.word(DWT_CTRL), DWT_CTRL_FIXED | DWT_CTRL_CYCCNTENA);
    h.cpu.step();
    assert!(h.word(DWT_CYCCNT) > 0);
}

#[test]
fn cyccnt_advances_by_the_instruction_cycle_count() {
    // The counter is the core's own tick and not a second clock: whatever
    // `run` says it charged through the bus is exactly what `DWT_CYCCNT`
    // moved by.
    let h = Harness::m4(&nops(100));
    enable_cyccnt(&h);
    let before = h.word(DWT_CYCCNT);
    let cycles = h.cpu.run(100);
    assert!(cycles > 0);
    assert_eq!(u64::from(h.word(DWT_CYCCNT).wrapping_sub(before)), cycles);
}

#[test]
fn a_cyccnt_busy_wait_terminates() {
    let h = Harness::m4(&cyccnt_delay_loop(64));
    enable_cyccnt(&h);
    // Stepping rather than `run(10_000)`: the loop parks on a `B .`, which
    // `run` would happily spin on for the rest of the budget, so "did it
    // finish" has to be asked of the program counter.
    let mut consumed = 0u64;
    while consumed < 10_000 && h.cpu.pc() != PARK_PC {
        consumed += h.cpu.step();
    }
    assert!(consumed < 10_000, "the wait loop must exit");
    assert_eq!(h.cpu.pc(), PARK_PC);
    // It waited for what it asked for, and not by accident of a counter that
    // jumped.
    assert!(h.cpu.reg(2) >= 64, "r2 = {}", h.cpu.reg(2));
}

#[test]
fn a_cyccnt_busy_wait_hangs_without_the_counter() {
    // The negative half, and the bug this register closes: the same program
    // with the trace block left off never reaches its park.
    let h = Harness::m4(&cyccnt_delay_loop(64));
    let mut consumed = 0u64;
    while consumed < 2_000 && h.cpu.pc() != PARK_PC {
        consumed += h.cpu.step();
    }
    assert_ne!(h.cpu.pc(), PARK_PC);
}

#[test]
fn writing_cyccnt_restarts_it_from_the_written_value() {
    let h = Harness::m4(&nops(64));
    enable_cyccnt(&h);
    h.set_word(DWT_CYCCNT, 0xffff_fff0);
    assert_eq!(h.word(DWT_CYCCNT), 0xffff_fff0);
    let used = h.cpu.run(32);
    assert!(used > 0x10, "the run has to be long enough to wrap");
    // Wrapping at 2^32 is the whole basis of `now - start < n`, so it is
    // asserted rather than assumed.
    let now = h.word(DWT_CYCCNT);
    assert_eq!(now, 0xffff_fff0u32.wrapping_add(used as u32));
    assert!(now < 0xffff_fff0, "the counter must have wrapped past zero");
}

#[test]
fn cyccnt_is_write_ignored_while_the_trace_block_is_off() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    sys.write_word(DWT_CYCCNT, 0x1234_5678);
    assert_eq!(sys.read_word(DWT_CYCCNT, false), Some(0));
    sys.write_word(DEMCR, DEMCR_TRCENA);
    sys.write_word(DWT_CYCCNT, 0x1234_5678);
    assert_eq!(sys.read_word(DWT_CYCCNT, false), Some(0x1234_5678));
}

#[test]
fn demcr_keeps_trcena_and_drops_what_is_not_implemented() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    // Vector catch and the debug monitor are not modelled, so a read must not
    // claim them back.
    sys.write_word(DEMCR, DEMCR_TRCENA | (1 << 16) | 1);
    assert_eq!(sys.read_word(DEMCR, false), Some(DEMCR_TRCENA));
}

#[test]
fn dwt_ctrl_advertises_exactly_what_is_there() {
    let mut sys = Sys::new(CPUID_CORTEX_M4, 8, 8);
    let ctrl = sys.read_word(DWT_CTRL, false).unwrap();
    assert_eq!(ctrl >> 28, 0, "NUMCOMP: no comparators");
    assert_eq!(ctrl & (1 << 25), 0, "NOCYCCNT clear: the counter is real");
    assert_ne!(
        ctrl & (1 << 24),
        0,
        "NOPRFCNT set: the profile counters are not"
    );
}

#[test]
fn dwt_pcsr_samples_the_program_counter() {
    // A host-side sampling profiler reads this and nothing else. It is the
    // one register in the block whose value is not in `Sys`.
    let h = Harness::m4(&[0xbf00]);
    assert_eq!(h.read_via_cpu(DWT_PCSR), LOAD_GADGET);
}

#[test]
fn cyccnt_survives_save_and_load() {
    let h = Harness::m4(&nops(16));
    enable_cyccnt(&h);
    h.cpu.run(20);
    let counted = h.word(DWT_CYCCNT);
    assert!(counted > 0);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name).unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
        Device::save(h.cpu.as_ref(), &mut chunk).unwrap();
    }
    let bytes = writer.to_vec().unwrap();

    let restored = ArmV7m::new(Config::CORTEX_M4);
    let reader = StateReader::new(&bytes).unwrap();
    let migrations = Migrations::new();
    let chunk = reader
        .load("cpu", CLASS.name, CLASS.version, &migrations)
        .unwrap();
    Device::load(&restored, &mut chunk.reader()).unwrap();

    assert_eq!(restored.with_sys(|s| s.dwt_cyccnt), counted);
    assert_eq!(restored.with_sys(|s| s.demcr), DEMCR_TRCENA);
    assert_eq!(
        restored.with_sys(|s| s.dwt_ctrl),
        DWT_CTRL_FIXED | DWT_CTRL_CYCCNTENA
    );
    // And it keeps counting on the far side, from where it left off.
    assert!(restored.with_sys(|s| s.cyccnt_enabled()));
}

// ---------------------------------------------------------------------------
// Bit-banding (Cortex-M3/M4 TRM "Bit-banding")
// ---------------------------------------------------------------------------

/// The alias address of bit `bit` of the byte at `addr`, spelled the way the
/// manual spells it rather than the way [`bit_band_target`] reads it back.
fn alias_of(addr: u32, bit: u32) -> u32 {
    let (region, alias) = if addr >= 0x4000_0000 {
        (0x4000_0000u32, 0x4200_0000u32)
    } else {
        (0x2000_0000u32, 0x2200_0000u32)
    };
    alias + (addr - region) * 32 + bit * 4
}

#[test]
fn the_bit_band_mapping_is_its_own_inverse() {
    // `bit_word_addr = base + (byte_offset * 32) + (bit_number * 4)`, read
    // backwards. Both windows, both ends, and the bits below a word that make
    // a byte access to the alias name the same bit.
    for (region, alias) in [(0x2000_0000u32, 0x2200_0000u32), (0x4000_0000, 0x4200_0000)] {
        for byte in [0u32, 1, 3, 0x10, 0x2_0000, 0x000f_ffff] {
            for bit in 0..8u32 {
                let at = alias_of(region + byte, bit);
                let target = bit_band_target(at).unwrap();
                assert_eq!(target.byte, region + byte);
                assert_eq!(target.bit, bit);
                // Bits [1:0] of the alias offset are not part of the mapping.
                assert_eq!(bit_band_target(at + 3).unwrap(), target);
            }
        }
        // One past the end of the window is not an alias any more.
        assert!(bit_band_target(alias + 0x0200_0000).is_none());
        assert!(bit_band_target(alias - 1).is_none());
    }
    assert!(
        bit_band_target(0x2000_0000).is_none(),
        "the region is not the alias"
    );
}

/// A core says whether it bit-bands through [`Device::export`], which is the
/// only door a debugger holding a `dyn Device` has: a part with the windows
/// publishes the map, a part without them and a board that switched them off
/// publish nothing, and nothing else is published under any other id.
#[test]
fn a_core_publishes_its_bit_band_windows_and_only_if_it_has_them() {
    use rsemu_core::device::ExportId;

    fn asked(cfg: Config) -> Option<BitBanding> {
        let cpu = ArmV7m::new(cfg);
        let device: &dyn Device = &cpu;
        let handle = device.export(BIT_BAND)?.opaque()?.clone();
        let map = *handle.downcast::<BitBanding>().expect("a BitBanding");
        assert_eq!(cpu.bit_banding(), Some(map));
        Some(map)
    }
    for cfg in [Config::CORTEX_M4, Config::CORTEX_M4F] {
        assert!(asked(cfg).is_some());
        assert!(asked(cfg.with_bit_band(false)).is_none());
    }
    assert!(asked(Config::CORTEX_M7).is_none());
    assert!(asked(Config::CORTEX_M7.with_bit_band(true)).is_some());
    let m4 = ArmV7m::new(Config::CORTEX_M4);
    for other in [ExportId::TIMEBASE, ExportId::RESET_ADDRESS, ExportId(0)] {
        assert!(Device::export(&m4, other).is_none());
    }

    // The arithmetic, against the manual's spelling and the core's own
    // decoder.
    let map = asked(Config::CORTEX_M4).unwrap();
    assert_eq!(
        BitBanding::WINDOWS,
        [(0x2000_0000, 0x2200_0000), (0x4000_0000, 0x4200_0000)]
    );
    for (region, _) in BitBanding::WINDOWS {
        for byte in [0u32, 1, 3, 0x10, 0x2_0000, 0x000f_ffff] {
            for bit in 0..8 {
                let at = map.alias(region + byte, bit).unwrap();
                assert_eq!(at, alias_of(region + byte, bit));
                assert_eq!(map.target(at), bit_band_target(at));
                assert_eq!(map.target(at).unwrap().byte, region + byte);
            }
            assert_eq!(map.alias(region + byte, 8), None);
        }
        assert_eq!(map.alias(region + 0x0010_0000, 0), None);
        assert_eq!(map.alias(region - 1, 0), None);
    }
    assert_eq!(map.target(0x2000_0000), None);

    // The alias words of a watched range: clipped to each region.
    assert_eq!(
        map.alias_spans(0x2000_0010, 0x2000_0013),
        [Some((0x2200_0200, 0x2200_027f)), None]
    );
    assert_eq!(
        map.alias_spans(0x1fff_fff0, 0x4000_0000),
        [
            Some((0x2200_0000, 0x23ff_ffff)),
            Some((0x4200_0000, 0x4200_001f)),
        ]
    );
    assert_eq!(map.alias_spans(0x2010_0000, 0x3fff_ffff), [None, None]);
    assert_eq!(map.alias_spans(0, 0x1000), [None, None]);
}

/// The same answer under `rsemu-core`'s own id, which is what a debugger
/// that depends on no CPU family asks: the windows are there exactly when
/// the crate's own handle is, and the two agree on the arithmetic.
#[test]
fn a_core_publishes_its_bit_band_windows_under_the_core_owned_id() {
    use rsemu_core::bitband::BitBands;
    use rsemu_core::device::ExportId;

    fn asked(cfg: Config) -> Option<BitBands> {
        let cpu = ArmV7m::new(cfg);
        let bands = BitBands::of(&cpu);
        assert_eq!(bands.is_some(), cpu.bit_banding().is_some());
        assert_eq!(
            bands.is_some(),
            Device::export(&cpu, BIT_BAND).is_some(),
            "the crate's own id answers on the same cores"
        );
        bands
    }
    let bands = asked(Config::CORTEX_M4).expect("a Cortex-M4 bit-bands");
    assert_eq!(bands, BIT_BANDS);
    assert_eq!(asked(Config::CORTEX_M4F), Some(BIT_BANDS));
    assert_eq!(asked(Config::CORTEX_M4.with_bit_band(false)), None);
    assert_eq!(asked(Config::CORTEX_M7), None);
    assert_eq!(
        asked(Config::CORTEX_M7.with_bit_band(true)),
        Some(BIT_BANDS)
    );
    #[cfg(feature = "cpu-arm-v6m")]
    for cfg in [Config::CORTEX_M0, Config::CORTEX_M0PLUS] {
        assert_eq!(asked(cfg), None, "ARMv6-M has no bit-band");
    }
    #[cfg(feature = "cpu-arm-v8m")]
    assert_eq!(asked(Config::CORTEX_M33), None, "Armv8-M has no bit-band");
    assert_eq!(ExportId::BIT_BAND, ExportId(29));
    assert_ne!(ExportId::BIT_BAND, BIT_BAND);

    // The windows, and the crate's own handle in the core's spelling.
    let map = ArmV7m::new(Config::CORTEX_M4).bit_banding().unwrap();
    assert_eq!(map.to_core(), bands);
    assert_eq!(bands.count(), BitBanding::WINDOWS.len());
    for (window, (region, alias)) in bands.windows().zip(BitBanding::WINDOWS) {
        assert_eq!(window.region(), u64::from(region));
        assert_eq!(window.alias(), u64::from(alias));
        assert_eq!(window.region_len(), 0x10_0000);
        assert_eq!(window.alias_len(), 0x200_0000);
    }

    // The arithmetic agrees with `BitBanding` and with the decoder the core
    // itself runs, on samples in, at the edges of and outside each window.
    let mut samples = alloc::vec![
        0u32,
        0x1fff_ffff,
        0x2000_0000,
        0x21ff_ffff,
        0xe000_e000,
        u32::MAX
    ];
    for (region, alias) in BitBanding::WINDOWS {
        for offset in [
            0u32, 1, 3, 4, 0x1f, 0x20, 0x24, 0x12_3456, 0x1ff_fffc, 0x1ff_ffff,
        ] {
            samples.push(alias + offset);
        }
        samples.extend([alias - 1, alias + 0x200_0000]);
        samples.extend([
            region,
            region + 1,
            region + 0xf_ffff,
            region + 0x10_0000,
            region - 1,
        ]);
    }
    for &at in &samples {
        let theirs = bands.target(u64::from(at));
        let ours = map.target(at).map(|t| (u64::from(t.byte), t.bit));
        assert_eq!(theirs, ours, "target of {at:#x}");
        assert_eq!(
            ours,
            bit_band_target(at).map(|t| (u64::from(t.byte), t.bit))
        );
        for bit in [0, 1, 7, 8] {
            assert_eq!(
                bands.alias(u64::from(at), bit),
                map.alias(at, bit).map(u64::from),
                "alias of {at:#x} bit {bit}"
            );
        }
    }
    for (first, last) in [
        (0x2000_0010u32, 0x2000_0013u32),
        (0x2000_0001, 0x2000_0001),
        (0x1fff_fff0, 0x4000_0000),
        (0x200f_ffff, 0x2fff_ffff),
        (0x4000_0010, 0x400f_ffff),
        (0x2010_0000, 0x3fff_ffff),
        (0, 0x1000),
        (0, u32::MAX),
        (0x2000_0004, 0x2000_0003),
    ] {
        let theirs = bands.alias_spans(u64::from(first), u64::from(last));
        let ours = map.alias_spans(first, last);
        for (i, span) in ours.iter().enumerate() {
            assert_eq!(
                theirs[i],
                span.map(|(lo, hi)| (u64::from(lo), u64::from(hi))),
                "spans of {first:#x}..={last:#x}"
            );
        }
        assert!(theirs[ours.len()..].iter().all(Option::is_none));
    }
}

#[test]
fn reading_a_bit_band_alias_returns_the_bit() {
    let h = Harness::m4(&[0xbf00]);
    h.set_word(0x2000_0010, 0b1010);
    // Alias of byte 0x10, bit 1 = 0x2200_0000 + 0x10*32 + 1*4.
    assert_eq!(alias_of(0x2000_0010, 1), 0x2200_0204);
    assert_eq!(h.read_via_cpu(0x2200_0204), 1);
    assert_eq!(h.read_via_cpu(0x2200_0200), 0);
    // The bit lives in the byte the arithmetic names, not in the word: bit 1
    // of byte 0x11 is bit 9 of the word at 0x2000_0010.
    h.set_word(0x2000_0010, 1 << 9);
    assert_eq!(h.read_via_cpu(alias_of(0x2000_0011, 1)), 1);
    assert_eq!(h.read_via_cpu(alias_of(0x2000_0010, 1)), 0);
}

#[test]
fn writing_a_bit_band_alias_sets_or_clears_exactly_one_bit() {
    let h = Harness::m4(&[0xbf00]);
    h.set_word(0x2000_0010, 0xffff_ffff);
    h.write_via_cpu(0x2200_0204, 0); // clear bit 1
    assert_eq!(h.word(0x2000_0010), 0xffff_fffd);
    h.write_via_cpu(0x2200_0204, 0x8000_0001); // only bit 0 of the value matters
    assert_eq!(h.word(0x2000_0010), 0xffff_ffff);
    // And `0x0E` is a zero, for the same reason.
    h.write_via_cpu(0x2200_0204, 0x0000_000e);
    assert_eq!(h.word(0x2000_0010), 0xffff_fffd);
    // Nothing around it moved.
    assert_eq!(h.word(0x2000_000c), 0);
    assert_eq!(h.word(0x2000_0014), 0);
}

#[test]
fn a_byte_access_to_the_alias_behaves_like_the_word_access_containing_it() {
    // `LDRB r0,[r1]` and `STRB r0,[r1]`, run at the alias word's own address
    // plus one, which is not a word boundary and does not have to be.
    let h = Harness::m4(&[0xbf00]);
    h.set_word(0x2000_0010, 0b1010);
    h.ram
        .write_at(u64::from(LOAD_GADGET), &0x7808u16.to_le_bytes())
        .unwrap();
    assert_eq!(h.read_via_cpu(0x2200_0205), 1);
    assert_eq!(h.read_via_cpu(0x2200_0201), 0);
}

#[test]
fn the_peripheral_alias_reaches_mmio_with_one_read_and_one_write() {
    let h = Harness::with_counter(Config::CORTEX_M4, &[0xbf00]);
    let counter = h.counter.clone().unwrap();
    counter.value.store(0x0000_00f0, Ordering::Relaxed);
    counter.reads.store(0, Ordering::Relaxed);
    counter.writes.store(0, Ordering::Relaxed);
    let space = h.cpu.space().unwrap();
    let locked = space.bus_lock().taken();

    let alias = alias_of(COUNTER, 3);
    assert_eq!(alias, 0x4240_000c);
    h.write_via_cpu(alias, 1);

    // Exactly the two accesses an `LDR`/`STR` pair would make: a device with
    // a read side effect must not see the read twice, and must not see a
    // narrower access than the register it published.
    assert_eq!(counter.reads.load(Ordering::Relaxed), 1);
    assert_eq!(counter.writes.load(Ordering::Relaxed), 1);
    assert_eq!(counter.value.load(Ordering::Relaxed), 0x0000_00f8);
    // And the pair was indivisible, which is what the alias promises.
    assert_eq!(space.bus_lock().taken(), locked + 1);
    assert!(!space.bus_lock().held(), "the bus was given back");

    // Reading it back is one more read and no write at all.
    assert_eq!(h.read_via_cpu(alias), 1);
    assert_eq!(h.read_via_cpu(alias_of(COUNTER, 0)), 0);
    assert_eq!(counter.reads.load(Ordering::Relaxed), 3);
    assert_eq!(counter.writes.load(Ordering::Relaxed), 1);
}

#[test]
fn a_cortex_m7_has_no_bit_band_region() {
    let h = Harness::new(Config::CORTEX_M7, &[0xbf00]);
    assert!(!h.cpu.config().bit_band);
    assert!(h.read_via_cpu_faults(0x2200_0000));
    // The region itself is still there; it is the alias that is not.
    h.set_word(0x2000_0010, 0xabcd_1234);
    assert!(!h.read_via_cpu_faults(0x2000_0010));
    assert_eq!(h.read_via_cpu(0x2000_0010), 0xabcd_1234);
}

#[test]
fn a_cortex_m3_has_the_bit_band_region_and_a_cortex_m4f_keeps_it() {
    // Written as a table rather than six `assert!`s on constants, which the
    // compiler folds and clippy then objects to.
    let parts = [
        (Config::CORTEX_M3, true),
        (Config::CORTEX_M4, true),
        (Config::CORTEX_M4F, true),
        (Config::CORTEX_M7, false),
        (Config::CORTEX_M7F, false),
    ];
    for (cfg, expected) in parts {
        assert_eq!(cfg.bit_band, expected, "{:#x}", cfg.cpuid);
        assert_eq!(cfg.with_bit_band(!expected).bit_band, !expected);
    }
    let h = Harness::new(Config::CORTEX_M3, &[0xbf00]);
    h.set_word(0x2000_0010, 0b1010);
    assert_eq!(h.read_via_cpu(0x2200_0204), 1);
    // And it follows the part a `.machine` file names.
    let props = Props::new().with("part", Value::from("cortex-m7"));
    assert!(!ArmV7m::from_props(&props).unwrap().config().bit_band);
    let props = Props::new().with("part", Value::from("cortex-m3"));
    assert!(ArmV7m::from_props(&props).unwrap().config().bit_band);
}

#[test]
fn the_mpu_sees_the_alias_address_and_not_the_target() {
    // Bit-banding happens in the bus matrix, downstream of the MPU, so a
    // region that covers `0x20000000` does not cover `0x22000000`. That is
    // the hardware's behaviour and the reason CMSIS setups describe both.
    let h = Harness::m4(&[0xbf00]);
    h.set_word(0x2000_0010, 0b1010);
    h.cpu.with_sys(|s| {
        // Region 0: the whole address space, read/write.
        s.mpu_rbar[0] = 0;
        s.mpu_rasr[0] = (0b011 << 24) | (31 << 1) | 1;
        // Region 1: 1 KiB at the bit-band region, with `AP` left at zero,
        // which is "no access to anybody".
        s.mpu_rbar[1] = SRAM;
        s.mpu_rasr[1] = (9 << 1) | 1;
        s.mpu_ctrl = 0b101; // ENABLE | PRIVDEFENA
    });
    // The target is refused through its own address...
    assert!(h.read_via_cpu_faults(0x2000_0010));
    // ...and reached through the alias, which region 1 does not describe.
    assert_eq!(h.read_via_cpu(0x2200_0204), 1);
}

// ---------------------------------------------------------------------------
// The spin detector (`core::spin`)
// ---------------------------------------------------------------------------

/// Where the poll loops below read from: a word of SRAM that nothing writes.
///
/// The address the issue proposing this feature named was `0x2000_1000`, which
/// is one word **past** the end of this harness's SRAM ([`SRAM_LEN`] is
/// `0x1000`), so a load there would have faulted rather than spun.
const POLLED: u32 = SRAM + 0x100;

/// `loop: ldr r0,[r1]; b loop` — the shape a compiler emits for
/// `while (!*p) ;`, and the overwhelmingly common way firmware hangs.
///
/// No compare: the detector keys on the *load*, and what the loop does with
/// the value afterwards is not its business. A `cmp`/`beq` pair would make the
/// encoding longer and test nothing more.
fn poll_loop() -> [u16; 2] {
    [0x6808, 0xe7fd]
}

/// `loop: ldr r0,[r1]; adds r0,#1; str r0,[r1]; b loop` — a loop that reads a
/// word, increments it and writes it back. It never terminates either, and it
/// is making progress every iteration.
fn counting_loop() -> [u16; 4] {
    [0x6808, 0x3001, 0x6008, 0xe7fb]
}

/// Point `r1` at `addr`, start at [`ENTRY`] and run for `cycles`.
fn spin_for(h: &Harness, addr: u32, cycles: u64) {
    h.cpu.set_reg(1, addr);
    h.cpu.set_pc(ENTRY);
    h.cpu.run(cycles);
}

#[test]
fn a_poll_loop_on_a_ram_word_is_reported_with_its_pc_and_address() {
    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    spin_for(&h, POLLED, 10_000);

    let events = h.spin_events();
    assert_eq!(events.len(), 1, "one report, not one per iteration");
    let ev = &events[0];
    assert_eq!(ev.kind, rsemu_core::trace::EventKind::SPIN);
    assert_eq!(ev.cpu, 0);
    // The address of the `LDR` itself, not `r[15]`, which reads as the
    // instruction plus four while the instruction is executing.
    assert_eq!(ev.pc, u64::from(ENTRY));
    assert_eq!(ev.addr, u64::from(POLLED));
    assert_eq!(ev.value, 0);
    assert_eq!(ev.count, 1000, "the streak is the threshold, exactly");
    assert_eq!(
        ev.region.as_deref(),
        Some("sram"),
        "the report names what answered"
    );
    // And it renders as a sentence somebody can act on.
    let line = format!("{ev}");
    assert!(line.contains("cpu0"), "{line}");
    assert!(line.contains("0x20000100"), "{line}");
    assert!(line.contains("(sram)"), "{line}");
}

#[test]
fn a_loop_that_makes_progress_is_not_reported() {
    // The same address, read from the same instruction, forever — and every
    // iteration writes it back one higher. The store ends the streak, and the
    // changing value would end it too.
    let h = Harness::m4_with_spin_detector(&counting_loop(), 1000);
    spin_for(&h, POLLED, 100_000);
    assert!(h.spin_events().is_empty());
    assert!(h.word(POLLED) > 1000, "the loop really did run");
}

#[test]
fn a_flag_that_a_timer_sets_before_the_threshold_is_not_reported() {
    // SysTick is a timer inside the core, so this needs no board: `COUNTFLAG`
    // sets when the counter wraps and clears when the register is read, which
    // is exactly the shape of a status bit a peripheral sets under a polling
    // loop. With a reload of 100 the flag changes the value the loop sees far
    // more often than once per thousand loads.
    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    h.set_word(0xe000_e014, 100); // SYST_RVR
    h.set_word(0xe000_e010, 0b101); // SYST_CSR: ENABLE | CLKSOURCE
    spin_for(&h, 0xe000_e010, 100_000);
    assert!(
        h.spin_events().is_empty(),
        "a flag that keeps changing is not a stuck loop"
    );

    // The control, so the emptiness above is the timer and not a detector that
    // was never armed: with the counter stopped the same loop reads the same
    // word forever and is reported.
    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    h.set_word(0xe000_e010, 0);
    spin_for(&h, 0xe000_e010, 100_000);
    assert_eq!(h.spin_events().len(), 1);
}

#[test]
fn the_event_is_emitted_once_and_again_only_after_the_value_changes() {
    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    spin_for(&h, POLLED, 100_000);
    assert_eq!(
        h.spin_events().len(),
        1,
        "a hundred thousand cycles of the same loop is still one line"
    );

    // Something outside the core finally writes the word. The streak restarts
    // on the new value and, when that one gets stuck too, says so again.
    h.set_word(POLLED, 0x5a);
    h.cpu.run(100_000);
    let events = h.spin_events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].value, 0);
    assert_eq!(events[1].value, 0x5a);
    assert_eq!(events[1].addr, u64::from(POLLED));
}

#[test]
fn an_interrupt_resets_the_streak() {
    // A loop polling a word that never changes, with an interrupt arriving
    // more often than the threshold. Nothing about the loop has changed — it
    // is as stuck as it ever was — but a handler running in between is the
    // documented reason not to report it (`core::spin`).
    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    // IRQ0's handler is a bare `BX LR`, so it returns immediately and the loop
    // resumes where it left off.
    h.set_word(16 * 4, 0x341);
    h.set_word(0x340, 0x4770_4770);
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.set_reg(1, POLLED);
    h.cpu.set_pc(ENTRY);
    for _ in 0..200 {
        h.cpu.pend_irq(0);
        h.cpu.run(500);
    }
    assert!(
        h.spin_events().is_empty(),
        "an interrupt every few hundred cycles keeps the streak short"
    );

    // The same run with nothing interrupting it, so the absence above is the
    // interrupt and not the arithmetic.
    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    h.cpu.set_reg(1, POLLED);
    h.cpu.set_pc(ENTRY);
    for _ in 0..200 {
        h.cpu.run(500);
    }
    assert_eq!(h.spin_events().len(), 1);
}

#[test]
fn a_disarmed_core_watches_nothing_and_an_armed_one_can_be_disarmed() {
    // The default: nothing attached, so the hook is the field test and the
    // not-taken branch it was written to be.
    let h = Harness::m4(&poll_loop());
    spin_for(&h, POLLED, 100_000);
    assert!(h.spin_events().is_empty());

    let h = Harness::m4_with_spin_detector(&poll_loop(), 1000);
    let detector = Arc::clone(h.spin.as_ref().expect("armed"));
    detector.disarm();
    // Picked up at the start of the next run rather than at the next load —
    // the per-load path holds a copy and touches no atomic.
    spin_for(&h, POLLED, 100_000);
    assert!(h.spin_events().is_empty());

    detector.set_threshold(1000);
    spin_for(&h, POLLED, 100_000);
    assert_eq!(h.spin_events().len(), 1);
}

// ---------------------------------------------------------------------------
// Idle skipping (`core::idle`)
// ---------------------------------------------------------------------------

/// Everything a skip must leave as spinning would: the registers, the cycle
/// counter, SysTick and `DWT_CYCCNT`, and the word the loop reads.
fn idle_state(h: &Harness) -> (Regs, u64, u32, u32, u32) {
    (
        h.cpu.regs(),
        h.cpu.cycles(),
        h.word(0xe000_e018),
        h.word(0xe000_e010),
        h.word(POLLED),
    )
}

/// Run `code` from [`ENTRY`] with `r1` at `addr` for `budget` cycles, with
/// idle skipping on or off, after `setup`.
fn run_idle(
    code: &[u16],
    addr: u32,
    budget: u64,
    on: bool,
    setup: impl Fn(&Harness),
) -> (Harness, u64) {
    let h = Harness::m4(code);
    h.cpu.set_idle_skip(on);
    setup(&h);
    h.cpu.set_reg(1, addr);
    h.cpu.set_pc(ENTRY);
    let used = h.cpu.run(budget);
    (h, used)
}

#[test]
fn an_idle_skip_leaves_the_core_where_spinning_would() {
    // A poll on a RAM word nobody writes: confirmed and skipped.
    let (a, ua) = run_idle(&poll_loop(), POLLED, 1_000_003, true, |_| {});
    let (b, ub) = run_idle(&poll_loop(), POLLED, 1_000_003, false, |_| {});
    assert_eq!(ua, ub);
    assert_eq!(idle_state(&a), idle_state(&b));
    let (skips, skipped, _) = a.cpu.idle_stats();
    assert!(
        skips >= 1 && skipped > 900_000,
        "{skips} skips, {skipped} cycles"
    );
    assert_eq!(b.cpu.idle_stats().1, 0);
}

#[test]
fn an_idle_skip_stops_short_of_a_systick_wrap_and_the_interrupt_is_taken_on_time() {
    // SysTick every 1000 cycles with its interrupt on: the handler (the
    // harness's `B .` at 0x100) is entered at the same cycle either way.
    let setup = |h: &Harness| {
        h.set_word(0xe000_e014, 999); // SYST_RVR
        h.set_word(0xe000_e018, 0); // SYST_CVR
        h.set_word(0xe000_e010, 0b111); // ENABLE | TICKINT | CLKSOURCE
    };
    for budget in [500, 999, 1_000, 1_001, 2_500, 10_000] {
        let (a, _) = run_idle(&poll_loop(), POLLED, budget, true, setup);
        let (b, _) = run_idle(&poll_loop(), POLLED, budget, false, setup);
        assert_eq!(idle_state(&a), idle_state(&b), "budget {budget}");
        assert_eq!(
            a.cpu.current_exception(),
            b.cpu.current_exception(),
            "budget {budget}"
        );
    }
}

/// `loop: ldr r0,[r1]; push {r0,lr}; pop {r0,r2}; svc #0; b loop` — a poll
/// that scribbles on its stack and makes a system call (to a handler that
/// only returns, [`with_svc_handler`]) every iteration: memory and the
/// exception state are as they were at the head each time round.
fn calling_loop() -> [u16; 5] {
    [0x6808, 0xb501, 0xbc05, 0xdf00, 0xe7fa]
}

/// Point SVCall's vector at a `bx lr` at 0x180.
fn with_svc_handler(h: &Harness) {
    h.set_word(0x180, 0x4770);
    h.set_word(11 * 4, 0x181);
}

#[test]
fn a_loop_that_puts_back_what_it_writes_and_calls_the_kernel_is_skipped_exactly() {
    for budget in [999, 10_000, 1_000_003] {
        let (a, ua) = run_idle(&calling_loop(), POLLED, budget, true, with_svc_handler);
        let (b, ub) = run_idle(&calling_loop(), POLLED, budget, false, with_svc_handler);
        assert_eq!(ua, ub, "budget {budget}");
        assert_eq!(idle_state(&a), idle_state(&b), "budget {budget}");
        // The stack below the frame, where the pushes and the exception
        // frame went, too.
        for at in (STACK - 64..STACK).step_by(4) {
            assert_eq!(a.word(at), b.word(at), "budget {budget}, {at:#x}");
        }
        assert_eq!(a.cpu.current_exception(), b.cpu.current_exception());
    }
    let (a, _) = run_idle(&calling_loop(), POLLED, 1_000_003, true, with_svc_handler);
    let kinds = a.cpu.idle_kinds();
    assert!(kinds.ram > 0 && kinds.call > 0, "{kinds:?}");
    assert!(a.cpu.idle_stats().1 > 900_000, "{:?}", a.cpu.idle_stats());
}

#[test]
fn a_confirmation_is_resumed_across_budgets_and_dropped_when_its_input_moves() {
    // A thousand short budgets: each restarts the tracker, and the loop is
    // confirmed again at its head without being recorded.
    let spin = |on: bool, poke: bool| {
        let h = Harness::m4(&poll_loop());
        h.cpu.set_idle_skip(on);
        h.cpu.set_reg(1, POLLED);
        h.cpu.set_pc(ENTRY);
        for k in 0..1000u32 {
            h.cpu.run(997);
            if poke && k % 100 == 99 {
                // What the loop reads moves between budgets.
                h.set_word(POLLED, k);
            }
        }
        h
    };
    for poke in [false, true] {
        let (a, b) = (spin(true, poke), spin(false, poke));
        assert_eq!(idle_state(&a), idle_state(&b), "poke {poke}");
        let kinds = a.cpu.idle_kinds();
        assert!(kinds.resumed > 900, "poke {poke}: {kinds:?}");
    }
}

#[test]
fn a_loop_that_makes_progress_is_never_skipped() {
    let (a, _) = run_idle(&counting_loop(), POLLED, 100_000, true, |_| {});
    let (b, _) = run_idle(&counting_loop(), POLLED, 100_000, false, |_| {});
    assert_eq!(idle_state(&a), idle_state(&b));
    assert_eq!(
        a.cpu.idle_stats().0,
        0,
        "a store that changes memory is work"
    );
}

#[test]
fn a_poll_on_an_unvouched_register_is_never_skipped() {
    // The counting register says nothing about steadiness (the default), so
    // a loop reading it is interpreted iteration by iteration.
    let a = Harness::with_counter(Config::CORTEX_M4, &poll_loop());
    a.cpu.set_idle_skip(true);
    a.cpu.set_reg(1, COUNTER);
    a.cpu.set_pc(ENTRY);
    a.cpu.run(10_000);
    assert_eq!(a.cpu.idle_stats().0, 0);
    let reads = a.counter.as_ref().unwrap().reads.load(Ordering::Relaxed);
    assert!(reads > 1_000, "every iteration read the register: {reads}");
}

#[test]
fn a_skipped_loop_sees_a_word_changed_from_outside_on_the_next_run() {
    // Between runs (the scheduler's rounds) the world may change: the next
    // run re-proves the loop instead of trusting the last one.
    let (a, _) = run_idle(&poll_loop(), POLLED, 50_000, true, |_| {});
    a.set_word(POLLED, 0x5a);
    a.cpu.run(10);
    assert_eq!(a.cpu.reg(0), 0x5a);
}

// ---------------------------------------------------------------------------
// The SoC-facing pins: `sysresetreq`, `sleepdeep`, `hold`
// ---------------------------------------------------------------------------

/// Counts rising edges and remembers the level.
#[derive(Debug, Default)]
struct PinProbe {
    high: rsemu_core::sync::AtomicBool,
    rises: rsemu_core::sync::AtomicU32,
}

impl rsemu_core::wire::WireSink for PinProbe {
    fn set_level(&self, _src: rsemu_core::wire::WireId, _line: u32, level: Level) {
        use rsemu_core::sync::Ordering;
        if level.is_high() && !self.high.swap(true, Ordering::Relaxed) {
            self.rises.fetch_add(1, Ordering::Relaxed);
        } else if !level.is_high() {
            self.high.store(false, Ordering::Relaxed);
        }
    }
}

impl PinProbe {
    fn on(cpu: &ArmV7m, port: &str) -> Arc<PinProbe> {
        use rsemu_core::wire::{Wire, WireIdAllocator, WireSource};
        let id = WireIdAllocator::new().alloc();
        let probe = Arc::new(PinProbe::default());
        let wire = Wire::builder()
            .source(id)
            .sink(Arc::clone(&probe) as Arc<dyn rsemu_core::wire::WireSink>, 0)
            .build_shared();
        Device::connect(cpu, port, WireSource::new(wire, id)).expect("an output of the core");
        Device::announce(cpu, port);
        probe
    }

    fn high(&self) -> bool {
        self.high.load(rsemu_core::sync::Ordering::Relaxed)
    }

    fn rises(&self) -> u32 {
        self.rises.load(rsemu_core::sync::Ordering::Relaxed)
    }
}

#[test]
fn sysresetreq_pulses_its_wire_and_hands_the_request_over() {
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00]);
    let probe = PinProbe::on(&h.cpu, "sysresetreq");
    h.cpu.step();
    assert_eq!(probe.rises(), 0);
    h.cpu
        .with_sys(|s| assert!(s.write_word(0xe000_ed0c, 0x05fa_0004)));
    h.cpu.step();
    assert_eq!(probe.rises(), 1, "one pulse");
    assert!(!probe.high(), "and it is a pulse");
    assert!(
        !h.cpu.reset_requested(),
        "the wire took the request: nothing is left to poll"
    );
    h.cpu.step();
    assert_eq!(probe.rises(), 1);
}

#[test]
fn sleepdeep_follows_a_deep_sleep_and_not_a_plain_one() {
    let h = Harness::m4(&[0xbf30, 0xbf00]);
    let probe = PinProbe::on(&h.cpu, "sleepdeep");
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    assert!(!probe.high(), "CSleep is not CStop");

    let h = Harness::m4(&[0xbf30, 0xbf00]);
    let probe = PinProbe::on(&h.cpu, "sleepdeep");
    h.cpu
        .with_sys(|s| assert!(s.write_word(0xe000_ed10, 1 << 2)));
    h.cpu.step();
    assert!(h.cpu.is_asleep());
    assert!(probe.high(), "asleep with SCR.SLEEPDEEP set");
    h.cpu.step();
    assert_eq!(probe.rises(), 1, "a level, driven once");
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.pend_irq(0);
    h.cpu.step();
    assert!(!h.cpu.is_asleep());
    assert!(!probe.high(), "awake");

    // A reset wakes it too, and says so.
    let h = Harness::m4(&[0xbf30]);
    let probe = PinProbe::on(&h.cpu, "sleepdeep");
    h.cpu
        .with_sys(|s| assert!(s.write_word(0xe000_ed10, 1 << 2)));
    h.cpu.step();
    assert!(probe.high());
    Device::reset(h.cpu.as_ref(), rsemu_core::device::ResetKind::Warm);
    assert!(!probe.high());
}

#[test]
fn a_held_core_runs_nothing_and_nothing_wakes_it() {
    use rsemu_core::wire::WireIdAllocator;
    let h = Harness::m4(&[0xbf00, 0xbf00, 0xbf00, 0xbf00]);
    h.cpu.step();
    let id = WireIdAllocator::new().alloc();
    let pin = Device::sink(h.cpu.as_ref(), "hold", &[id]).expect("the hold input");
    pin.sink.set_level(id, pin.line, Level::High);

    let (pc, cycles) = (h.cpu.pc(), h.cpu.cycles());
    h.cpu.with_sys(|s| s.set_enable(Exception::IRQ0, true));
    h.cpu.pend_irq(0);
    assert_eq!(h.cpu.step(), 1);
    assert_eq!(h.cpu.pc(), pc, "no fetch");
    assert_eq!(h.cpu.current_exception(), Exception::THREAD, "no entry");
    assert_eq!(h.cpu.cycles(), cycles + 1, "time still passes");
    let used = Device::run(
        h.cpu.as_ref(),
        rsemu_core::sched::Budget {
            until: rsemu_core::clock::GlobalTime::MAX,
            ticks: 1000,
        },
    );
    assert_eq!(used.ticks, 1000);
    assert_eq!(h.cpu.pc(), pc);
    assert_eq!(h.cpu.cycles(), cycles + 1001);

    pin.sink.set_level(id, pin.line, Level::Low);
    h.cpu.step();
    assert_ne!(h.cpu.pc(), pc, "released, it runs");
}

/// A word the SysTick handler of [`with_tick_handler`] counts in — not one
/// the idle loops read.
const TICKS: u32 = SRAM + 0x200;

/// A `BL` at `from` to `to` (encoding T1, a short forward or backward hop).
fn bl(from: u32, to: u32) -> [u16; 2] {
    let off = to.wrapping_sub(from + 4);
    let s = (off >> 24) & 1;
    [
        0xf000 | ((s as u16) << 10) | ((off >> 12) & 0x3ff) as u16,
        // J1 = J2 = 1 is I1 = I2 = S, which every hop inside 4 MB has.
        0xf800 | ((off >> 1) & 0x7ff) as u16,
    ]
}

/// The shape of a firmware main loop with nothing to do — a sequencer, an
/// RTOS idle task: `calls` calls in a row to a function that saves five
/// registers, reads four words at `r1`, calls a second that reads two more
/// inside a `PRIMASK` critical section, and returns their OR; then `b loop`.
/// Every word is zero and stays zero, so each iteration is the last one
/// again, across two stack frames. With `one_word`, all six loads read the
/// word at `r1` itself — for pointing the loop at a four-byte register.
fn sequencer_loop(calls: u32, one_word: bool) -> Vec<u16> {
    assert!((1..=30).contains(&calls));
    const F1: u32 = ENTRY + 0x80;
    const F2: u32 = ENTRY + 0xa0;
    let mut code = Vec::new();
    for k in 0..calls {
        code.extend(bl(ENTRY + 4 * k, F1));
    }
    // b loop
    let back = (ENTRY as i32 - (ENTRY + 4 * calls + 4) as i32) >> 1;
    code.push(0xe000 | (back as u16 & 0x7ff));
    code.resize(((F1 - ENTRY) / 2) as usize, 0xbf00);
    // `ldr rt,[r1,#4*word]`, or `[r1]` whatever the word.
    let ldr = |rt: u16, word: u16| 0x6808 | rt | if one_word { 0 } else { word << 6 };
    code.extend([
        0xb5f0, // push {r4-r7,lr}
        ldr(4, 0),
        ldr(5, 1),
        ldr(6, 2),
        ldr(7, 3),
    ]);
    code.extend(bl(F1 + 10, F2));
    code.extend([
        0x432c, // orrs r4,r5
        0x4334, // orrs r4,r6
        0x433c, // orrs r4,r7
        0x4320, // orrs r0,r4
        0xbdf0, // pop {r4-r7,pc}
    ]);
    code.resize(((F2 - ENTRY) / 2) as usize, 0xbf00);
    code.extend([
        0xb530, // push {r4,r5,lr}
        0xf3ef,
        0x8410, // mrs r4,primask
        0xb672, // cpsid i
        ldr(0, 4),
        ldr(5, 5),
        0x4328, // orrs r0,r5
        0xf384,
        0x8810, // msr primask,r4
        0xbd30, // pop {r4,r5,pc}
    ]);
    code
}

/// SysTick every `period` cycles, its handler at 0x300 counting in
/// [`TICKS`]: `ldr r3,=TICKS; ldr r2,[r3]; adds r2,#1; str r2,[r3]; bx lr`.
fn with_tick_handler(h: &Harness, period: u32) {
    h.set_word(0x300, 0x681a_4b02);
    h.set_word(0x304, 0x601a_3201);
    h.set_word(0x308, 0x0000_4770);
    h.set_word(0x30c, TICKS);
    h.set_word(15 * 4, 0x301);
    h.set_word(0xe000_e014, period - 1); // SYST_RVR
    h.set_word(0xe000_e018, 0); // SYST_CVR
    h.set_word(0xe000_e010, 0b111); // ENABLE | TICKINT | CLKSOURCE
}

/// Everything a run of one of the loops above can have touched: what
/// [`idle_state`] names, the tick count, the exception in service, and the
/// whole stack.
fn idle_image(h: &Harness) -> (Regs, u64, u32, u32, u32, Vec<u32>) {
    (
        h.cpu.regs(),
        h.cpu.cycles(),
        h.word(0xe000_e018),
        h.word(TICKS),
        u32::from(h.cpu.current_exception().0),
        (STACK - 0x200..STACK)
            .step_by(4)
            .map(|a| h.word(a))
            .collect(),
    )
}

/// A SysTick period for [`run_rounds`] under which no skip ever fits.
const REFUSED: u32 = 3;

/// `rounds` scheduler budgets of `budget` cycles over `code`, SysTick
/// ticking every `tick` cycles (0: off; [`REFUSED`]: wrapping without an
/// interrupt, too often for any skip to fit).
fn run_rounds(code: &[u16], addr: u32, on: bool, budget: u64, rounds: u64, tick: u32) -> Harness {
    run_rounds_with(code, addr, on, budget, rounds, tick, |_, _| {})
}

/// [`run_rounds`], calling `between(harness, round)` before each budget —
/// the world outside the core moving between scheduler rounds.
fn run_rounds_with(
    code: &[u16],
    addr: u32,
    on: bool,
    budget: u64,
    rounds: u64,
    tick: u32,
    between: impl Fn(&Harness, u64),
) -> Harness {
    let h = Harness::with_counter(Config::CORTEX_M4, code);
    h.cpu.set_idle_skip(on);
    if tick != 0 {
        with_tick_handler(&h, tick);
    }
    if tick == REFUSED {
        // No interrupt, and a wrap always nearer than two iterations: the
        // core never has room to skip.
        h.set_word(0xe000_e010, 0b101);
    }
    h.cpu.set_reg(1, addr);
    h.cpu.set_pc(ENTRY);
    for round in 0..rounds {
        between(&h, round);
        assert_eq!(h.cpu.run_budget(budget), budget);
    }
    h
}

#[test]
fn a_confirmed_loop_is_recorded_once_however_many_budgets_it_spans() {
    // A main loop across two stack frames, a dozen iterations to a budget:
    // it is recorded and confirmed in the first, and every later budget
    // finds it at its head again — skipping costs no recorded iteration per
    // budget, so the work of confirming does not grow with their number.
    let work = |rounds: u64, tick: u32| {
        let code = sequencer_loop(8, false);
        let a = run_rounds(&code, POLLED, true, 6_400, rounds, tick);
        let b = run_rounds(&code, POLLED, false, 6_400, rounds, tick);
        assert_eq!(
            idle_image(&a),
            idle_image(&b),
            "{rounds} rounds, tick {tick}"
        );
        let skipped = a.cpu.idle_stats().1;
        assert!(skipped > rounds * 6_400 / 2, "{rounds}: {skipped} skipped");
        a.cpu.idle_work()
    };
    let (few, many) = (work(40, 0), work(400, 0));
    assert_eq!(few.confirmed, 1, "{few:?}");
    assert_eq!(
        (many.begun, many.recorded, many.confirmed, many.failed),
        (few.begun, few.recorded, few.confirmed, few.failed),
        "{few:?} / {many:?}"
    );
    assert!(many.resumed >= 400, "{many:?}");
    assert_eq!((many.missed, many.dropped), (0, 0), "{many:?}");

    // With a SysTick interrupt every ten budgets, it is recorded again after
    // each one — the handler ran, and left its frame below the stack — and
    // not otherwise: the recordings follow the interrupts, not the budgets.
    let ticked = work(400, 64_000);
    let ticks = 400 * 6_400 / 64_000;
    assert!(ticked.confirmed <= ticks + 1, "{ticked:?}");
    assert!(ticked.resumed >= 400, "{ticked:?}");
    assert!(
        ticked.recorded < many.recorded * (ticks + 1) * 4,
        "{ticked:?}"
    );
}

#[test]
fn a_loop_no_budget_holds_is_not_recorded_at_every_budget() {
    // The same loop under budgets shorter than one iteration: nothing can
    // be skipped, and the tracker must not record its way through the run.
    let code = sequencer_loop(8, false);
    let rounds = 5_000;
    let a = run_rounds(&code, POLLED, true, 320, rounds, 0);
    let b = run_rounds(&code, POLLED, false, 320, rounds, 0);
    assert_eq!(idle_image(&a), idle_image(&b));
    let w = a.cpu.idle_work();
    assert_eq!(a.cpu.idle_stats().0, 0);
    // Some hundred and fifty instructions fit a budget; under a tenth of
    // them were recorded (all but all of them were, once).
    assert!(w.recorded < rounds * 15, "{w:?}");
    assert!(
        a.cpu
            .idle_failures()
            .iter()
            .any(|f| f.1 == idle::Failure::Cut),
        "{:?}",
        a.cpu.idle_failures()
    );
}

#[test]
fn a_confirmed_loop_nobody_can_skip_is_shelved() {
    // SysTick wrapping every three cycles, its interrupt off: the poll is a
    // fixed point, and there is never room to skip two iterations of it.
    // Checking it at its head every iteration would cost more than the
    // iteration.
    let rounds = 200;
    let a = run_rounds(&poll_loop(), POLLED, true, 3_200, rounds, REFUSED);
    let b = run_rounds(&poll_loop(), POLLED, false, 3_200, rounds, REFUSED);
    assert_eq!(idle_image(&a), idle_image(&b));
    let w = a.cpu.idle_work();
    assert_eq!(a.cpu.idle_stats().0, 0);
    assert!(w.shelved > 0, "{w:?}");
    // Some hundred thousand iterations ran.
    assert!(w.resumed + w.confirmed < 2_000, "{w:?}");
    assert!(
        a.cpu
            .idle_failures()
            .iter()
            .any(|f| f.1 == idle::Failure::Unused),
        "{:?}",
        a.cpu.idle_failures()
    );
}

#[test]
fn skipping_changes_nothing_at_any_budget_whatever_moves_between_them() {
    // The oracle is the same core with skipping off. Three loops, budgets
    // from a fraction of an iteration to a thousand, SysTick off, interrupting
    // (often, and seldom) and wrapping silently; the world still, or a word
    // the loop reads set and cleared between budgets; and the loop's words
    // placed so that the tick handler's own counter is one of them.
    let guests = [
        poll_loop().to_vec(),
        sequencer_loop(1, false),
        sequencer_loop(8, false),
    ];
    for (g, code) in guests.iter().enumerate() {
        for budget in [97u64, 800, 3_200] {
            for tick in [0u32, 1_000, 64_000, REFUSED] {
                for (poke, addr) in [(false, POLLED), (true, POLLED), (false, TICKS - 8)] {
                    let rounds = 48_000 / budget;
                    let run = |on: bool| {
                        run_rounds_with(code, addr, on, budget, rounds, tick, |h, round| {
                            if poke && round % 7 == 3 {
                                h.set_word(addr, u32::from(round % 14 == 3));
                            }
                        })
                    };
                    let (a, b) = (run(true), run(false));
                    assert_eq!(
                        idle_image(&a),
                        idle_image(&b),
                        "guest {g}, budget {budget}, tick {tick}, poke {poke}, at {addr:#x}"
                    );
                    assert_eq!(a.word(POLLED), b.word(POLLED));
                }
            }
        }
    }
}

/// The wall-clock cost of idle skipping, on and off, over the loops above at
/// several scheduler quanta — the measurement behind the tracker's
/// across-a-restart path. Slow, and it asserts nothing about time (a loaded
/// host would fail it): run it by hand,
///
/// ```text
/// cargo test --release --lib cpu::arm::v7m::tests::idle_skip_wall_time \
///     -- --ignored --nocapture
/// ```
///
/// `RSEMU_IDLE_BENCH_CYCLES` sets the virtual time per run (default 32 M
/// cycles, half a second of a 64 MHz part), `RSEMU_IDLE_BENCH_RUNS` the
/// runs per cell (default 5), and `RSEMU_IDLE_BENCH_GUEST` picks the guests
/// whose name contains it. Every cell also checks that the run with skipping
/// ends where the run without it does.
#[cfg(feature = "std")]
#[test]
#[ignore = "a benchmark: minutes of wall time, and prints rather than asserts"]
fn idle_skip_wall_time() {
    use std::time::Instant;
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let cycles = env("RSEMU_IDLE_BENCH_CYCLES", 32_000_000);
    let runs = env("RSEMU_IDLE_BENCH_RUNS", 5);
    let guests: [(&str, Vec<u16>, u32); 7] = [
        ("poll", poll_loop().to_vec(), POLLED),
        ("seq1", sequencer_loop(1, false), POLLED),
        ("seq8", sequencer_loop(8, false), POLLED),
        ("seq16", sequencer_loop(16, false), POLLED),
        // Never skipped, so the tracker is pure cost: a loop with more loads
        // than one records, a counter in RAM, and a main loop polling a
        // register nobody vouches for.
        ("seq30", sequencer_loop(30, false), POLLED),
        ("count", counting_loop().to_vec(), POLLED),
        ("seq8-unsteady", sequencer_loop(8, true), COUNTER),
    ];
    std::println!(
        "{:<14} {:>6} {:>5} | {:>24} | {:>24} | ratio | work (on)",
        "guest",
        "budget",
        "tick",
        "off ms med [min..max]",
        "on ms med [min..max]"
    );
    let only = std::env::var("RSEMU_IDLE_BENCH_GUEST").unwrap_or_default();
    for (name, code, addr) in guests.iter().filter(|g| g.0.contains(&only)) {
        for budget in [320u64, 800, 3_200, 64_000] {
            for tick in [0u32, 64_000, REFUSED] {
                let rounds = cycles / budget;
                let time = |on: bool| {
                    let mut ms = Vec::new();
                    let mut last = None;
                    for _ in 0..runs {
                        let t = Instant::now();
                        let h = run_rounds(code, *addr, on, budget, rounds, tick);
                        ms.push(t.elapsed().as_secs_f64() * 1e3);
                        last = Some(h);
                    }
                    ms.sort_by(f64::total_cmp);
                    (ms, last.expect("at least one run"))
                };
                let (off, b) = time(false);
                let (on, a) = time(true);
                assert_eq!(idle_image(&a), idle_image(&b), "{name} {budget} {tick}");
                let med = |v: &[f64]| v[v.len() / 2];
                let (skips, skipped, _) = a.cpu.idle_stats();
                std::println!(
                    "{name:<14} {budget:>6} {tick:>5} | {:>8.1} [{:>6.1}..{:>6.1}] | {:>8.1} [{:>6.1}..{:>6.1}] | {:>5.2} | skips {skips} ({:.1}% of cycles) {:?}",
                    med(&off),
                    off[0],
                    off[off.len() - 1],
                    med(&on),
                    on[0],
                    on[on.len() - 1],
                    med(&on) / med(&off),
                    100.0 * skipped as f64 / a.cpu.cycles() as f64,
                    a.cpu.idle_work(),
                );
            }
        }
    }
}

/// A device that drives the core's own inputs from inside the accesses the
/// core makes to it: a write to its first word asserts external interrupt 3,
/// a write to its second releases it, and the `reset_at`th write to the
/// first also raises the reset input.
#[derive(Debug)]
struct InputDriver {
    lines: Arc<Lines>,
    writes: AtomicU32,
    reset_at: u32,
}

impl MemOps for InputDriver {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        if offset == 0 {
            self.lines.set(3, true);
            if self.writes.fetch_add(1, Ordering::Relaxed) + 1 == self.reset_at {
                self.lines.set_reset(true);
            }
        } else {
            self.lines.set(3, false);
        }
        Ok(())
    }
}

/// A loop whose every iteration has a device raise an interrupt line from
/// inside the store that reaches it, with a handler that has the device
/// lower it again — and, `reset_at` iterations in, raise the reset input.
fn driven_harness(reset_at: u32) -> Harness {
    let h = Harness::m4(&[
        0x3201, // adds r2, #1
        0x600a, // str r2, [r1]       ; the device asserts irq3
        0x3301, // adds r3, #1
        0xe7fb, // b .-6
    ]);
    // The handler, at 0x300: lower the line, count, return.
    h.set_word(0x300, 0x6048_2000); // movs r0, #0 ; str r0, [r1, #4]
    h.set_word(0x304, 0x4770_3401); // adds r4, #1 ; bx lr
    h.set_word((16 + 3) * 4, 0x301);
    let driver = Arc::new(InputDriver {
        lines: h.cpu.lines(),
        writes: AtomicU32::new(0),
        reset_at,
    });
    h.cpu
        .space()
        .unwrap()
        .topology()
        .map(
            Region::io("driver", 8, driver as Arc<dyn MemOps>),
            u64::from(COUNTER),
        )
        .unwrap();
    h.cpu.with_sys(|s| s.set_enable(Exception(16 + 3), true));
    h.cpu.set_reg(1, COUNTER);
    h.cpu.set_pc(ENTRY);
    h
}

/// Changes inside the core do not write an input line. The next step of
/// the same budget still has to arbitrate again, exactly as a single step
/// at that boundary would.
#[test]
fn a_mid_budget_pend_preempts_before_the_following_instruction() {
    // MOVS r0, #1; ADDS r2, #1; STR r0, [r1]; ADDS r2, #1; B .
    let code = [0x2001, 0x3201, 0x6008, 0x3201, 0xe7fe];
    for (addr, exc) in [(0xe000_e200, Exception::IRQ0), (SRAM, Exception::SYSTICK)] {
        let setup = || {
            let h = Harness::m4(&code);
            h.cpu.set_reg(1, addr);
            h.cpu.with_sys(|s| {
                if exc == Exception::IRQ0 {
                    s.set_enable(exc, true); // the store sets NVIC_ISPR0
                } else {
                    // Two one-cycle instructions, then the two-cycle store.
                    s.syst_rvr = 100;
                    s.syst_cvr = 4;
                    s.syst_csr = 0b111;
                }
            });
            h
        };
        let stepped = setup();
        let ran = setup();
        let ticks = (0..4).map(|_| stepped.cpu.step()).sum::<u64>();
        assert_eq!(stepped.cpu.current_exception(), exc);
        assert_eq!(stepped.cpu.reg(2), 1);
        assert_eq!(ran.cpu.run(ticks), ticks);
        assert_eq!(ran.cpu.regs(), stepped.cpu.regs());
        assert_eq!(ran.word(ran.cpu.reg(13) + 24), ENTRY + 6);
    }
}

#[test]
fn an_input_a_device_moves_mid_budget_is_seen_by_the_next_instruction_through_every_door() {
    // `step` samples every input before every instruction. `run` and
    // `run_budget` hold the lock across a budget and sample again only when
    // an input has been written (`Lines::version`), so this is the claim
    // that makes that sound: a line a device raises from inside a store, a
    // line it lowers from inside the handler's store, and a reset it
    // requests, all land on the same instruction whichever door the core
    // was run through.
    for reset_at in [0, 37] {
        const CYCLES: u64 = 20_000;
        let stepped = driven_harness(reset_at);
        let start = stepped.cpu.cycles();
        while stepped.cpu.cycles() - start < CYCLES {
            assert_ne!(stepped.cpu.step(), 0);
        }
        let want = (stepped.cpu.regs(), stepped.cpu.cycles());
        // Both mechanisms were really exercised. Without a reset the handler
        // runs once an iteration; with one it stops when the reset clears
        // the NVIC's enables (`ResetSCSRegs`), and the loop — whose
        // registers a reset does not touch — goes on without it.
        let (iterations, handled) = (want.0.r[2], want.0.r[4]);
        if reset_at == 0 {
            assert!(handled > 300 && handled + 1 >= iterations, "{:?}", want.0);
        } else {
            assert!(
                (reset_at - 1..=reset_at).contains(&handled) && iterations > 1_000,
                "{:?}",
                want.0
            );
        }

        let ran = driven_harness(reset_at);
        assert!(ran.cpu.run(CYCLES) >= CYCLES);
        assert_eq!((ran.cpu.regs(), ran.cpu.cycles()), want, "run, {reset_at}");

        // In quanta that divide nothing evenly, so a budget ends in the
        // middle of everything at one time or another.
        for quantum in [1, 7, 97, 1_000] {
            let budgeted = driven_harness(reset_at);
            let mut left = CYCLES;
            while left > 0 {
                let ticks = quantum.min(left);
                assert_eq!(budgeted.cpu.run_budget(ticks), ticks);
                left -= ticks;
            }
            // A budget ends on its tick and carries the overshoot as debt;
            // the instruction that overshot has run, as it has for `step`.
            assert_eq!(
                (budgeted.cpu.regs(), budgeted.cpu.cycles()),
                want,
                "run_budget({quantum}), {reset_at}"
            );
        }
    }
}

/// The narrow positive-offset word forms run a shorter path than
/// LDR.W and STR.W. Try every low register pair (including Rn == Rt)
/// and every offset, with both aligned and unaligned data.
#[test]
fn immediate_word_accesses_match_the_wide_forms() {
    let narrow = Harness::m4(&[]);
    let wide = Harness::m4(&[]);
    for op in 0x6000u16..=0x6fff {
        let rt = (op & 7) as u8;
        let rn = ((op >> 3) & 7) as u8;
        let offset = ((op >> 6) & 31) * 4;
        let load = op & 0x0800 != 0;
        let first = if load { 0xf8d0 } else { 0xf8c0 };
        put_thumb(&narrow, ENTRY, &[op, 0xe7fe]);
        put_thumb(
            &wide,
            ENTRY,
            &[first | u16::from(rn), (u16::from(rt) << 12) | offset],
        );
        for base in [SRAM, SRAM + 1] {
            let addr = base + u32::from(offset);
            for h in [&narrow, &wide] {
                h.cpu.set_pc(ENTRY);
                h.cpu.set_reg(rt, 0xface_0000 | u32::from(op));
                h.cpu.set_reg(rn, base);
                h.set_word(addr, 0xa55a_8001);
            }
            assert_eq!(narrow.cpu.step(), wide.cpu.step(), "{op:#06x}");
            assert_eq!(narrow.cpu.pc(), ENTRY + 2);
            assert_eq!(wide.cpu.pc(), ENTRY + 4);
            assert_eq!(narrow.cpu.reg(rt), wide.cpu.reg(rt), "{op:#06x}");
            assert_eq!(narrow.word(addr), wide.word(addr), "{op:#06x}");
        }
    }
}

#[test]
fn a_wide_instruction_is_fetched_across_a_page_and_refused_off_the_end_of_memory() {
    // Both halfwords of a thirty-two-bit encoding normally come out of one
    // lookup of the page they are in (`Exec::fetch_insn`). These are the
    // two instructions that cannot: one whose halves are in different
    // pages, and one whose second half is not in memory at all.
    //
    // `movw r0, #0x1234` is `f241 2034`.
    let h = Harness::m4(&[]);
    h.set_word(0xffc, 0xf241_bf00); // …, 0xffe: the first half
    h.set_word(0x1000, 0xe7fe_2034); // 0x1000: the second half, then `b .`
    h.cpu.set_pc(0xffe);
    assert_eq!(h.cpu.step(), 1);
    assert_eq!((h.cpu.reg(0), h.cpu.pc()), (0x1234, 0x1002));

    // The same first half in the last two bytes of RAM: the second fetch is
    // a bus fault on the fetch, charged to the address that was refused,
    // with the instruction's own address stacked.
    let h = Harness::m4(&[]);
    let top = RAM as u32;
    h.set_word(top - 4, 0xf241_bf00);
    h.cpu.set_pc(top - 2);
    let (faults, _) = h.cpu.bus_faults();
    h.cpu.step();
    assert_eq!(h.cpu.bus_faults(), (faults + 1, top));
    assert_ne!(h.word(0xe000_ed28) & fsr::BF_IBUSERR, 0);
    assert_eq!(h.cpu.current_exception(), Exception::HARD_FAULT);
    assert_eq!(
        h.word(h.cpu.msp() + 24),
        top - 2,
        "the stacked return address"
    );
    assert_eq!(h.cpu.reg(0), 0, "and the instruction did not run");
}

// ---------------------------------------------------------------------------
// Loads and stores through the access cache
// ---------------------------------------------------------------------------
//
// A load from plain memory does not call `AddressSpace::read` and a store to
// plain RAM does not call `AddressSpace::write`: both reach the store through
// the core's own `AccessCache` (`exec::Caches::data`). That the cache makes
// the access the space would is its own claim and is tested with it; what is
// tested here is that the core's remembered way to a store is given up by
// everything that makes it wrong.

/// A core over a code store at zero and a separate data mapping at [`SRAM`]
/// that a test can replace, with one `STR r0, [r1]` to run.
struct Stores {
    cpu: Arc<ArmV7m>,
    space: Arc<AddressSpace>,
}

impl Stores {
    /// A space holding the vectors and the store gadget, with nothing at
    /// [`SRAM`] yet.
    fn space() -> Arc<AddressSpace> {
        let ram = Arc::new(RamStore::new(RAM));
        ram.write_at(u64::from(VECTORS), &STACK.to_le_bytes())
            .unwrap();
        ram.write_at(u64::from(VECTORS) + 4, &(ENTRY | 1).to_le_bytes())
            .unwrap();
        ram.write_at(0x100, &0xe7feu16.to_le_bytes()).unwrap();
        for n in 2..48u64 {
            ram.write_at(n * 4, &0x101u32.to_le_bytes()).unwrap();
        }
        // `str r0, [r1]`, then `b .`.
        ram.write_at(u64::from(STORE_GADGET), &0x6008u16.to_le_bytes())
            .unwrap();
        ram.write_at(u64::from(STORE_GADGET) + 2, &0xe7feu16.to_le_bytes())
            .unwrap();
        // `ldr r0, [r1]`, then `b .`.
        ram.write_at(u64::from(LOAD_GADGET), &0x6808u16.to_le_bytes())
            .unwrap();
        ram.write_at(u64::from(LOAD_GADGET) + 2, &0xe7feu16.to_le_bytes())
            .unwrap();
        let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT);
        space.topology().map(Region::ram("ram", ram), 0).unwrap();
        Arc::new(space)
    }

    fn new() -> Stores {
        let space = Stores::space();
        let cpu = Arc::new(ArmV7m::new(Config::CORTEX_M4));
        cpu.attach_space(Arc::clone(&space));
        // Consume the reset sequence.
        cpu.step();
        Stores { cpu, space }
    }

    /// Store `value` at `addr` with the core's own `STR`, and say whether it
    /// faulted.
    fn store(&self, addr: u32, value: u32) -> bool {
        let saved = self.cpu.regs();
        self.cpu.set_reg(0, value);
        self.cpu.set_reg(1, addr);
        self.cpu.set_pc(STORE_GADGET);
        self.cpu.step();
        let faulted = self.cpu.current_exception() != Exception::THREAD;
        self.cpu.set_regs(saved);
        if faulted {
            self.cpu.with_sys(|s| {
                s.cfsr = 0;
                s.hfsr = 0;
                s.active = [0; Exception::COUNT / 32];
            });
        }
        faulted
    }

    /// Load the word at `addr` with the core's own `LDR`, or `None` if the
    /// load faulted.
    fn load(&self, addr: u32) -> Option<u32> {
        let saved = self.cpu.regs();
        self.cpu.set_reg(0, 0);
        self.cpu.set_reg(1, addr);
        self.cpu.set_pc(LOAD_GADGET);
        self.cpu.step();
        let faulted = self.cpu.current_exception() != Exception::THREAD;
        let value = self.cpu.reg(0);
        self.cpu.set_regs(saved);
        if faulted {
            self.cpu.with_sys(|s| {
                s.cfsr = 0;
                s.hfsr = 0;
                s.active = [0; Exception::COUNT / 32];
            });
            return None;
        }
        Some(value)
    }
}

/// A store of [`SRAM_LEN`] bytes holding `word` in every word.
fn filled(word: u32) -> Arc<RamStore> {
    let store = Arc::new(RamStore::new(SRAM_LEN));
    for at in (0..SRAM_LEN).step_by(4) {
        store.write_at(at, &word.to_le_bytes()).unwrap();
    }
    store
}

/// The word at offset `at` of `store`.
fn word_in(store: &RamStore, at: u64) -> u32 {
    let mut b = [0u8; 4];
    store.read_at(at, &mut b).unwrap();
    u32::from_le_bytes(b)
}

/// The dirty pages of `store`.
fn dirty(store: &RamStore) -> Vec<u64> {
    let mut pages = Vec::new();
    store.for_each_dirty_page(|p| pages.push(p));
    pages
}

#[test]
fn a_store_follows_the_mapping_through_every_change_of_what_is_mapped() {
    let s = Stores::new();
    let first = Arc::new(RamStore::new(SRAM_LEN));
    let mapping = s
        .space
        .topology()
        .map(Region::ram("first", Arc::clone(&first)), u64::from(SRAM))
        .unwrap();

    // Plain RAM: the store lands, and the page it lands in is dirty.
    assert!(!s.store(SRAM + 0x10, 0x1111_1111));
    assert_eq!(word_in(&first, 0x10), 0x1111_1111);
    assert_eq!(dirty(&first), [0]);
    // And again, by the remembered way.
    assert!(!s.store(SRAM + 0x14, 0x2222_2222));
    assert_eq!(word_in(&first, 0x14), 0x2222_2222);

    // Another store mapped in its place: the next store goes to that one.
    let second = Arc::new(RamStore::new(SRAM_LEN));
    s.space.topology().unmap(mapping).unwrap();
    let mapping = s
        .space
        .topology()
        .map(Region::ram("second", Arc::clone(&second)), u64::from(SRAM))
        .unwrap();
    assert!(!s.store(SRAM + 0x10, 0x3333_3333));
    assert_eq!(word_in(&second, 0x10), 0x3333_3333);
    assert_eq!(word_in(&first, 0x10), 0x1111_1111, "the old store is left");

    // The same store moved: the old address is a hole and faults, and the
    // new one reaches it.
    s.space
        .topology()
        .remap(mapping, u64::from(SRAM) + 0x1_0000)
        .unwrap();
    let (faults, _) = s.cpu.bus_faults();
    assert!(s.store(SRAM + 0x10, 0x4444_4444));
    assert_eq!(s.cpu.bus_faults(), (faults + 1, SRAM + 0x10));
    assert_eq!(word_in(&second, 0x10), 0x3333_3333, "nothing was stored");
    assert!(!s.store(SRAM + 0x1_0010, 0x5555_5555));
    assert_eq!(word_in(&second, 0x10), 0x5555_5555);

    // A device where the RAM was: the store is the device's to take.
    let register = Arc::new(CountingRegister::default());
    s.space
        .topology()
        .map(
            Region::io("register", 4, Arc::clone(&register) as Arc<dyn MemOps>),
            u64::from(SRAM) + 0x10,
        )
        .unwrap();
    assert!(!s.store(SRAM + 0x10, 0x6666_6666));
    assert_eq!(register.writes.load(Ordering::Relaxed), 1);
    assert_eq!(register.value.load(Ordering::Relaxed), 0x6666_6666);
}

#[test]
fn a_core_moved_to_another_space_stores_into_that_space() {
    let s = Stores::new();
    let old = Arc::new(RamStore::new(SRAM_LEN));
    s.space
        .topology()
        .map(Region::ram("old", Arc::clone(&old)), u64::from(SRAM))
        .unwrap();
    assert!(!s.store(SRAM + 0x20, 0xaaaa_aaaa));
    assert_eq!(word_in(&old, 0x20), 0xaaaa_aaaa);

    // A second space, built the same way and so at the same topology
    // generation: only the space's identity tells the two apart.
    let other = Stores::space();
    let new = Arc::new(RamStore::new(SRAM_LEN));
    other
        .topology()
        .map(Region::ram("new", Arc::clone(&new)), u64::from(SRAM))
        .unwrap();
    assert_eq!(other.generation(), s.space.generation());
    s.cpu.attach_space(Arc::clone(&other));
    assert!(!s.store(SRAM + 0x20, 0xbbbb_bbbb));
    assert_eq!(word_in(&new, 0x20), 0xbbbb_bbbb);
    assert_eq!(
        word_in(&old, 0x20),
        0xaaaa_aaaa,
        "the space it left is left"
    );
}

#[test]
fn a_load_follows_the_mapping_through_every_change_of_what_is_mapped() {
    let s = Stores::new();
    let first = filled(0x1111_1111);
    let mapping = s
        .space
        .topology()
        .map(Region::ram("first", Arc::clone(&first)), u64::from(SRAM))
        .unwrap();

    // Plain RAM, and again by the remembered way — which holds no copy of
    // the bytes, so what another master stored since is what is loaded.
    assert_eq!(s.load(SRAM + 0x10), Some(0x1111_1111));
    first.write_at(0x10, &0x1212_1212u32.to_le_bytes()).unwrap();
    assert_eq!(s.load(SRAM + 0x10), Some(0x1212_1212));

    // Another store mapped in its place: the next load is from that one.
    let second = filled(0x2222_2222);
    s.space.topology().unmap(mapping).unwrap();
    let mapping = s
        .space
        .topology()
        .map(Region::ram("second", Arc::clone(&second)), u64::from(SRAM))
        .unwrap();
    assert_eq!(s.load(SRAM + 0x10), Some(0x2222_2222));

    // The same store moved: the old address is a hole and faults, with the
    // fault charged to it, and the new one reaches the store.
    s.space
        .topology()
        .remap(mapping, u64::from(SRAM) + 0x1_0000)
        .unwrap();
    let (faults, _) = s.cpu.bus_faults();
    assert_eq!(s.load(SRAM + 0x10), None);
    assert_eq!(s.cpu.bus_faults(), (faults + 1, SRAM + 0x10));
    assert_eq!(s.load(SRAM + 0x1_0010), Some(0x2222_2222));

    // Read permission withdrawn: the remembered way was found under a
    // permission the mapping no longer grants.
    s.space
        .topology()
        .reprotect(mapping, rsemu_core::space::Perms::WRITE)
        .unwrap();
    let (faults, _) = s.cpu.bus_faults();
    assert_eq!(s.load(SRAM + 0x1_0010), None);
    assert_eq!(s.cpu.bus_faults(), (faults + 1, SRAM + 0x1_0010));
    s.space
        .topology()
        .reprotect(mapping, rsemu_core::space::Perms::RW)
        .unwrap();
    assert_eq!(s.load(SRAM + 0x1_0010), Some(0x2222_2222));

    // A device where the RAM was: every load is a read of the device, the
    // first one after the map and each one after it.
    let register = Arc::new(CountingRegister::default());
    register.value.store(0x3333_3333, Ordering::Relaxed);
    s.space
        .topology()
        .map_with_priority(
            Region::io("register", 4, Arc::clone(&register) as Arc<dyn MemOps>),
            u64::from(SRAM) + 0x1_0010,
            1,
        )
        .unwrap();
    for n in 1..=3 {
        assert_eq!(s.load(SRAM + 0x1_0010), Some(0x3333_3333));
        assert_eq!(register.reads.load(Ordering::Relaxed), n);
    }
    // And the RAM beside it is still RAM.
    assert_eq!(s.load(SRAM + 0x1_0014), Some(0x2222_2222));
}

#[test]
fn a_core_moved_to_another_space_loads_from_that_space() {
    let s = Stores::new();
    s.space
        .topology()
        .map(Region::ram("old", filled(0xaaaa_aaaa)), u64::from(SRAM))
        .unwrap();
    assert_eq!(s.load(SRAM + 0x20), Some(0xaaaa_aaaa));

    // A second space, built the same way and so at the same topology
    // generation: only the space's identity tells the two apart.
    let other = Stores::space();
    other
        .topology()
        .map(Region::ram("new", filled(0xbbbb_bbbb)), u64::from(SRAM))
        .unwrap();
    assert_eq!(other.generation(), s.space.generation());
    s.cpu.attach_space(Arc::clone(&other));
    assert_eq!(s.load(SRAM + 0x20), Some(0xbbbb_bbbb));
}

#[test]
fn a_load_sees_what_the_core_has_just_stored_and_a_fetch_sees_stored_code() {
    let s = Stores::new();
    let ram = filled(0);
    s.space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), u64::from(SRAM))
        .unwrap();
    // A load, a store and a load of one address: both go the remembered
    // way, and neither keeps a copy of the other's bytes.
    assert_eq!(s.load(SRAM + 0x40), Some(0));
    assert!(!s.store(SRAM + 0x40, 0x5a5a_5a5a));
    assert_eq!(s.load(SRAM + 0x40), Some(0x5a5a_5a5a));

    // Code in RAM, run, rewritten by the core's own store and run again:
    // `movs r0, #1`, then `movs r0, #2` in its place, each before a `b .`.
    assert!(!s.store(SRAM + 0x80, 0xe7fe_2001));
    s.cpu.set_pc(SRAM + 0x80);
    s.cpu.step();
    assert_eq!(s.cpu.reg(0), 1);
    assert!(!s.store(SRAM + 0x80, 0xe7fe_2002));
    s.cpu.set_pc(SRAM + 0x80);
    s.cpu.step();
    assert_eq!(s.cpu.reg(0), 2, "the fetch read the code as it was");
}

#[test]
fn the_short_load_and_store_are_the_full_ones() {
    // `Exec::load_mem` and `Exec::store_mem` make the common access
    // themselves and hand the rest to `read_mem_checked` and
    // `write_mem_checked`. An enabled MPU is one of the things that sends an
    // access to the full form, and a region granting everything to everyone
    // refuses nothing — so a core with one and a core without make the same
    // accesses by the two routes, and must leave the same machine behind:
    // the value, the cycles, the fault and where it is charged, what the
    // device saw and what is in memory.
    //
    // Each gadget is one access and a `b .`.
    let code = [
        0x6808, 0xe7fe, // ldr  r0, [r1]
        0x8808, 0xe7fe, // ldrh r0, [r1]
        0x7808, 0xe7fe, // ldrb r0, [r1]
        0x6008, 0xe7fe, // str  r0, [r1]
        0x8008, 0xe7fe, // strh r0, [r1]
        0x7008, 0xe7fe, // strb r0, [r1]
    ];
    let short = Harness::with_counter(Config::CORTEX_M4, &code);
    let full = Harness::with_counter(Config::CORTEX_M4, &code);
    full.cpu.with_sys(|s| {
        // Region 0: the whole address space, read/write for both levels.
        s.mpu_rbar[0] = 0;
        s.mpu_rasr[0] = (0b011 << 24) | (31 << 1) | 1;
        s.mpu_ctrl = 0b101; // ENABLE | PRIVDEFENA
    });
    let top = SRAM + SRAM_LEN as u32;
    let addresses = [
        SRAM + 0x10, // RAM, aligned
        SRAM + 0x11, // RAM, unaligned for a word and a halfword
        SRAM + 0x12, // RAM, unaligned for a word
        top - 2,     // a word that runs off the end
        top,         // a hole
        COUNTER,     // a device
        COUNTER + 1, // the same, at an offset it refuses
        0x2200_0204, // a bit-band alias
        0xe000_ed08, // the PPB: VTOR
        0x0000_0100, // the RAM the code is in
    ];
    let probe = |h: &Harness, gadget: u32, addr: u32, value: u32| {
        let saved = h.cpu.regs();
        let before = h.cpu.cycles();
        h.cpu.set_reg(0, value);
        h.cpu.set_reg(1, addr);
        h.cpu.set_pc(ENTRY + gadget * 4);
        let charged = h.cpu.step();
        let seen = (
            h.cpu.reg(0),
            h.cpu.pc(),
            charged,
            h.cpu.cycles() - before,
            h.cpu.current_exception(),
            h.cpu.bus_faults(),
            h.cpu
                .with_sys(|s| (s.cfsr, s.hfsr, s.bfar, s.mmfar, s.vtor)),
            h.counter.as_ref().map(|c| {
                (
                    c.value.load(Ordering::Relaxed),
                    c.reads.load(Ordering::Relaxed),
                    c.writes.load(Ordering::Relaxed),
                )
            }),
            h.word(SRAM + 0x10),
            h.word(top - 4),
            h.word(0x100),
        );
        h.cpu.set_regs(saved);
        h.cpu.with_sys(|s| {
            s.cfsr = 0;
            s.hfsr = 0;
            s.active = [0; Exception::COUNT / 32];
            s.vtor = 0;
        });
        seen
    };
    let mut accesses = 0;
    for round in 0..2u32 {
        for (n, &addr) in addresses.iter().enumerate() {
            for gadget in 0..6u32 {
                let value = 0x8182_8384u32
                    .wrapping_mul(round + 1)
                    .wrapping_add(n as u32 * 0x0101_0101 + gadget);
                assert_eq!(
                    probe(&short, gadget, addr, value),
                    probe(&full, gadget, addr, value),
                    "gadget {gadget} at {addr:#x}, round {round}"
                );
                accesses += 1;
            }
        }
    }
    assert_eq!(accesses, 120);
    // And the accesses were made: the device was reached, RAM was written.
    let counter = short.counter.as_ref().unwrap();
    assert!(counter.reads.load(Ordering::Relaxed) > 0);
    assert!(counter.writes.load(Ordering::Relaxed) > 0);
    assert_ne!(short.word(SRAM + 0x10), 0);
}

// ---------------------------------------------------------------------------
// Fetching under an enabled MPU (`Exec::mpu_fetch_run`)
// ---------------------------------------------------------------------------

/// An enabled MPU is asked about a run of code once, not once an
/// instruction — and the three things that can change its answer between
/// two instructions of one `run` are each still seen at the next fetch: the
/// end of the region, a write to the MPU, and a drop of privilege.
#[test]
fn a_fetch_run_under_the_mpu_ends_where_the_mpus_answer_changes() {
    // `nop` to the end of the granule the code starts in, and on into the
    // next: the code region covers the first and stops there.
    let nops = [0xbf00u16; 40];
    let regions = |s: &mut Sys, code_ap: u32| {
        // Region 0: the vectors, the handlers and the stack — everything
        // below the entry point — read/write/execute for everybody.
        s.mpu_rbar[0] = 0;
        s.mpu_rasr[0] = (0b011 << 24) | (8 << 1) | 1; // 512 bytes
        // Region 1: 32 bytes of code at the entry point.
        s.mpu_rbar[1] = ENTRY;
        s.mpu_rasr[1] = (code_ap << 24) | (4 << 1) | 1;
        // Region 2: the stack's page, no execute.
        s.mpu_rbar[2] = 0x800;
        s.mpu_rasr[2] = (1 << 28) | (0b011 << 24) | (10 << 1) | 1;
        s.mpu_ctrl = 0b001; // ENABLE, no background region
    };
    let faulted_at = |h: &Harness| {
        let sys = h.cpu.with_sys(|s| (s.cfsr, s.hfsr));
        assert_ne!(sys, (0, 0), "a fault was taken");
        // The stacked return address is the instruction that could not be
        // fetched.
        h.word(h.cpu.reg(13) + 24)
    };

    // 1. Sixteen instructions fit the region; the seventeenth is outside it.
    let h = Harness::m4(&nops);
    h.cpu.with_sys(|s| regions(s, 0b011));
    h.cpu.run(200);
    assert_eq!(
        faulted_at(&h),
        ENTRY + 32,
        "the first granule past the region"
    );

    // 2. The code turns its own region off, three instructions in:
    //    `str r2, [r1]` to MPU_RASR with region 1 selected.
    let mut code = nops;
    code[2] = 0x600a;
    let h = Harness::m4(&code);
    h.cpu.with_sys(|s| {
        regions(s, 0b011);
        s.mpu_rnr = 1;
    });
    h.cpu.set_reg(1, 0xe000_eda0);
    h.cpu.set_reg(2, 0);
    h.cpu.run(200);
    assert_eq!(faulted_at(&h), ENTRY + 6, "the instruction after the store");

    // 3. The region is privileged-only and the code drops privilege:
    //    `msr control, r0` with nPRIV set, a 32-bit instruction at ENTRY+4.
    let mut code = nops;
    code[2] = 0xf380;
    code[3] = 0x8814;
    let h = Harness::m4(&code);
    h.cpu.with_sys(|s| regions(s, 0b001));
    h.cpu.set_reg(0, 1); // CONTROL.nPRIV
    h.cpu.run(200);
    assert_eq!(faulted_at(&h), ENTRY + 8, "the first unprivileged fetch");

    // And with nothing to change the answer, a loop inside the region runs
    // its whole budget: `b .-6` at the end of four instructions.
    let mut code = nops;
    code[3] = 0xe7fc;
    let h = Harness::m4(&code);
    h.cpu.with_sys(|s| regions(s, 0b011));
    h.cpu.run(2000);
    assert_eq!(h.cpu.with_sys(|s| (s.cfsr, s.hfsr)), (0, 0));
    assert!((ENTRY..ENTRY + 8).contains(&h.cpu.pc()));
}

// ---------------------------------------------------------------------------
// The default memory map's execute-never (DDI 0403E B3.1, B3.5.1)
// ---------------------------------------------------------------------------

/// A harness with plain RAM, holding a `NOP ; B .`, mapped at each of
/// `bases` — so that whatever stops a fetch from one of them is the core,
/// not a bus with nothing behind the address.
fn with_ram_at(code: &[u16], bases: &[u32]) -> Harness {
    let h = Harness::m4(code);
    let space = h.cpu.space().unwrap();
    for (i, &base) in bases.iter().enumerate() {
        let ram = Arc::new(RamStore::new(0x1000));
        ram.write_at(0, &0xe7fe_bf00u32.to_le_bytes()).unwrap();
        space
            .topology()
            .map(Region::ram(format!("ram{i}"), ram), u64::from(base))
            .unwrap();
    }
    h
}

#[test]
fn the_default_map_is_execute_never_for_peripherals_even_with_the_mpu_off() {
    // `BX r0` into the Peripheral region, into a Device region, and — for
    // contrast — into the external RAM region, which is executable.
    for (target, xn) in [
        (0x4000_0000, true),
        (0xa000_0000, true),
        (0x6000_0000, false),
    ] {
        let h = with_ram_at(&[0x4700, 0xe7fe], &[target]);
        h.cpu.with_sys(|s| s.shcsr |= shcsr::MEMFAULTENA);
        h.cpu.set_reg(0, target | 1);
        h.cpu.step(); // BX
        h.cpu.step(); // the fetch at the target
        if !xn {
            assert_eq!(h.cpu.current_exception(), Exception::THREAD);
            assert_eq!(h.cpu.pc(), target + 2, "the NOP ran");
            continue;
        }
        assert_eq!(
            h.cpu.current_exception(),
            Exception::MEM_MANAGE,
            "{target:#x}"
        );
        let cfsr = h.cpu.with_sys(|s| s.cfsr);
        assert_eq!(
            cfsr,
            fsr::MM_IACCVIOL,
            "IACCVIOL and nothing else; cfsr={cfsr:#x}"
        );
        assert_eq!(
            h.word(h.cpu.msp() + 24),
            target,
            "the stacked PC is the target"
        );
    }
}

#[test]
fn no_mpu_region_makes_system_space_executable() {
    // A full-access, executable region over the vendor system region: the
    // fetch is still refused (DDI 0403E.d B3.1, "An enabled MPU cannot
    // change the XN property of the System memory region"; B3.5.3
    // `ValidateAddress`).
    let target = 0xe010_0000;
    let h = with_ram_at(&[0x4700, 0xe7fe], &[target]);
    h.cpu.with_sys(|s| {
        s.mpu_rbar[0] = 0;
        s.mpu_rasr[0] = (0b011 << 24) | (13 << 1) | 1; // the code, 16 KiB
        s.mpu_rbar[1] = target;
        s.mpu_rasr[1] = (0b011 << 24) | (11 << 1) | 1; // 4 KiB, full access, XN clear
        s.mpu_ctrl = 0b001;
        s.shcsr |= shcsr::MEMFAULTENA;
    });
    h.cpu.set_reg(0, target | 1);
    h.cpu.step();
    h.cpu.step();
    assert_eq!(h.cpu.current_exception(), Exception::MEM_MANAGE);
    assert_eq!(h.cpu.with_sys(|s| s.cfsr), fsr::MM_IACCVIOL);
    assert_eq!(h.word(h.cpu.msp() + 24), target);
}

#[test]
#[cfg(feature = "cpu-arm-v8m")]
fn an_armv8m_core_has_the_same_default_map_execute_never() {
    // DDI 0553A.k `DefaultPermissions`: the Peripheral, Device and System
    // regions are XN on Armv8-M too, with the MPU off and as the
    // `PRIVDEFENA` background region.
    for mpu in [false, true] {
        let h = Harness::new(Config::CORTEX_M33, &[0x4700, 0xe7fe]);
        let periph = Arc::new(RamStore::new(0x1000));
        periph.write_at(0, &0xe7fe_bf00u32.to_le_bytes()).unwrap();
        h.cpu
            .space()
            .unwrap()
            .topology()
            .map(Region::ram("periph", periph), 0x4000_0000)
            .unwrap();
        let cpu = &h.cpu;
        cpu.with_sys(|s| {
            s.shcsr |= shcsr::MEMFAULTENA;
            if mpu {
                // One region over the code (RLAR in `mpu_rasr`), and
                // `PRIVDEFENA` for the rest.
                s.mpu_rbar[0] = 0;
                s.mpu_rasr[0] = 0x3fe0 | 1;
                s.mpu_ctrl = 0b101;
            }
        });
        cpu.set_reg(0, 0x4000_0001);
        cpu.step(); // BX
        cpu.step(); // the fetch
        assert_eq!(cpu.current_exception(), Exception::MEM_MANAGE, "mpu={mpu}");
        assert_eq!(cpu.with_sys(|s| s.cfsr), fsr::MM_IACCVIOL, "mpu={mpu}");
    }
}

#[test]
fn privdefena_backs_privileged_code_but_not_with_execute_permission_for_peripherals() {
    // Region 0 covers the harness's code; everything else is the background
    // region, which privileged code may use with PRIVDEFENA — and which is
    // the default memory map, XN included.
    let setup = |target: u32| {
        let h = with_ram_at(&[0x4700, 0xe7fe], &[target]);
        h.cpu.with_sys(|s| {
            s.mpu_rbar[0] = 0;
            s.mpu_rasr[0] = (0b011 << 24) | (13 << 1) | 1; // 16 KiB, full access
            s.mpu_ctrl = 0b101; // ENABLE | PRIVDEFENA
            s.shcsr |= shcsr::MEMFAULTENA;
        });
        h.cpu.set_reg(0, target | 1);
        h.cpu.step();
        h.cpu.step();
        h
    };
    let h = setup(0x6000_0000);
    assert_eq!(
        h.cpu.current_exception(),
        Exception::THREAD,
        "background map"
    );
    assert_eq!(h.cpu.pc(), 0x6000_0002);

    let h = setup(0x4000_0000);
    assert_eq!(h.cpu.current_exception(), Exception::MEM_MANAGE);
    assert_eq!(h.cpu.with_sys(|s| s.cfsr), fsr::MM_IACCVIOL);
    assert_eq!(h.word(h.cpu.msp() + 24), 0x4000_0000);
}

#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[test]
fn the_engine_property_never_picks_an_engine_slower_than_the_interpreter() {
    let engine = |name: &str| {
        let props = Props::new()
            .with("part", Value::from("cortex-m4"))
            .with("engine", Value::from(name));
        ArmV7m::from_props(&props).unwrap().engine()
    };
    assert_eq!(engine("interp"), Engine::Interp);
    // The portable backend is below the interpreter on every guest.
    assert_eq!(engine("jit"), Engine::Interp);
    // A host backend only where it keeps divides and helpers native.
    let host = super::engine::host_pays();
    assert_eq!(
        engine("jit-host"),
        if host {
            Engine::JitHost
        } else {
            Engine::Interp
        }
    );
    assert_eq!(
        host,
        cfg!(any(
            all(
                feature = "jit-x86",
                target_os = "linux",
                target_arch = "x86_64"
            ),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        )),
        "both host backends compile what the lift needs"
    );
    // And the Rust API takes what it is given, which the differential
    // harnesses and the benchmarks rely on.
    let cpu = ArmV7m::from_props(&Props::new().with("part", Value::from("cortex-m4")))
        .unwrap()
        .with_engine(Engine::Jit);
    assert_eq!(cpu.engine(), Engine::Jit);
    assert_eq!(Engine::Jit.effective(), Engine::Interp);
    assert_eq!(Engine::Interp.effective(), Engine::Interp);
}

#[cfg(feature = "cpu-arm-v7m-observe")]
mod observe;

mod before;
mod watch;

#[test]
fn checkpoint_wire_replay_does_not_manufacture_an_event() {
    use rsemu_core::wire::{Level, WireId};
    for pending in [false, true] {
        let h = Harness::m4(&[0xbf20, 0x2043]); // WFE; MOVS r0, #0x43
        assert_eq!(h.cpu.pc(), ENTRY);
        if pending {
            h.cpu.signal_event();
        }
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name).unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer.chunk("cpu", CLASS.name, CLASS.version).unwrap();
            h.cpu.save(&mut chunk).unwrap();
        }
        let bytes = writer.to_vec().unwrap();
        let reader = StateReader::new(&bytes).unwrap();
        let chunk = reader
            .load("cpu", CLASS.name, CLASS.version, &Migrations::new())
            .unwrap();
        let other = Harness::m4(&[0xbf20, 0x2043]);
        let id = WireId(1);
        let rxev = other.cpu.sink("rxev", &[id]).unwrap();
        other.cpu.load(&mut chunk.reader()).unwrap();
        rxev.sink.set_level(id, rxev.line, Level::High);
        other.cpu.after_load();
        other.cpu.step();
        assert_eq!(other.cpu.is_asleep(), !pending);
        rxev.sink.set_level(id, rxev.line, Level::Low);
        rxev.sink.set_level(id, rxev.line, Level::High);
        other.cpu.after_load();
        other.cpu.step();
        assert!(!other.cpu.is_asleep());
    }
}
