//! Tests for the core's derived state: everything it remembers between
//! instructions that is not architectural, and so everything that could go
//! stale.
//!
//! The rest of this core's tests run against a *device* that happens to hold
//! bytes ([`super::tests`]'s `LogRam`), because they assert the bus log — and
//! a device page is exactly the page no cache may serve. So the fast paths
//! are invisible to them by construction, and are tested here instead, two
//! ways:
//!
//! * **differentially** — the same program on a machine whose memory is a
//!   device and on one whose memory is a [`RamStore`], compared after every
//!   single step. The device machine takes the slow path for every access
//!   and is the oracle.
//! * **by invalidation** — one test per event that can make a remembered
//!   answer wrong, each of which fails if the answer is kept.
//!
//! Encodings are raw words with the assembler syntax beside them, as in
//! [`super::tests`], and were assembled with `llvm-mc`.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::space::{
    AddressSpace, MemAttrs, MemOps, MemResult, Perms, RamStore, Region, UnassignedPolicy,
};
use rsemu_core::sync::{self, LockRank};
use rsemu_core::value::{Endian, Width};

use super::*;

const RAM_SIZE: u64 = 0x20_0000;
/// Programs load just above the vectors.
const START: u32 = 0x20;

/// Memory as a device: every access is a call, so nothing can be cached.
#[derive(Debug)]
struct DeviceRam(sync::Mutex<Vec<u8>>);

impl MemOps for DeviceRam {
    fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        let m = self.0.lock();
        let at = offset as usize;
        dst.copy_from_slice(&m[at..at + dst.len()]);
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        let mut m = self.0.lock();
        let at = offset as usize;
        m[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }
}

/// A core over one flat region at zero.
struct Machine {
    cpu: Arm,
    space: Arc<AddressSpace>,
}

impl Machine {
    /// Memory holding `image`, as plain RAM or as a device.
    fn new(cfg: Config, image: &[u8], plain: bool) -> Machine {
        let region = if plain {
            Region::ram("ram", ram_holding(image))
        } else {
            Region::io(
                "ram",
                RAM_SIZE,
                Arc::new(DeviceRam(sync::Mutex::with_rank(
                    LockRank::DEVICE,
                    image.to_vec(),
                ))),
            )
        };
        let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
        space.topology().map(region, 0).expect("maps");
        let cpu = Arm::new(cfg);
        cpu.attach_space(Arc::clone(&space));
        Machine { cpu, space }
    }

    fn word(&self, at: u32) -> u32 {
        self.space
            .read(u64::from(at), Width::U32, MemAttrs::DEBUG)
            .expect("mapped") as u32
    }
}

fn ram_holding(image: &[u8]) -> Arc<RamStore> {
    let ram = Arc::new(RamStore::new(RAM_SIZE));
    ram.write_at(0, image).expect("fits");
    ram
}

/// A memory image: the vectors, `program` at [`START`], and a pattern where
/// the programs below read their data.
fn image(program: &[u8]) -> Vec<u8> {
    let mut m = alloc::vec![0u8; RAM_SIZE as usize];
    // b 0x20 ; b . (x5) ; b 0x80 ; b .
    let vectors = [
        0xea00_0006u32,
        0xeaff_fffe,
        0xeaff_fffe,
        0xeaff_fffe,
        0xeaff_fffe,
        0xeaff_fffe,
        0xea00_0018,
        0xeaff_fffe,
    ];
    put(&mut m, 0, &arm(&vectors));
    put(&mut m, START, program);
    for at in (0x1_0000..0x2_0000).chain(0x10_0000..0x20_0000) {
        m[at] = (at.wrapping_mul(31) >> 3) as u8;
    }
    m
}

fn put(m: &mut [u8], at: u32, bytes: &[u8]) {
    m[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
}

fn put_word(m: &mut [u8], at: u32, word: u32) {
    put(m, at, &word.to_le_bytes());
}

fn arm(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Thumb halfwords behind an ARM veneer that enters them.
fn thumb(halves: &[u16]) -> Vec<u8> {
    let mut out = arm(&[
        0xe28f_0001, // add r0, pc, #1
        0xe12f_ff10, // bx  r0
    ]);
    out.extend(halves.iter().flat_map(|h| h.to_le_bytes()));
    out
}

/// Loads and stores of every width, a register offset, `PUSH`/`POP`, a call
/// and a conditional — and a literal load from the code's own page, so the
/// fetch and data caches meet on one page.
fn mixed_program() -> Vec<u8> {
    arm(&[
        0xe3a0_d802, //    mov   sp, #0x20000
        0xe3a0_a801, //    mov   r10, #0x10000
        0xe3a0_1000, //    mov   r1, #0
        0xe201_2d3f, // 1: and   r2, r1, #0xfc0
        0xe08a_3002, //    add   r3, r10, r2
        0xe593_4000, //    ldr   r4, [r3]
        0xe593_5004, //    ldr   r5, [r3, #4]
        0xe084_4005, //    add   r4, r4, r5
        0xe583_4008, //    str   r4, [r3, #8]
        0xe5d3_600d, //    ldrb  r6, [r3, #13]
        0xe5c3_600e, //    strb  r6, [r3, #14]
        0xe1d3_71b0, //    ldrh  r7, [r3, #16]
        0xe1c3_71b2, //    strh  r7, [r3, #18]
        0xe79a_8002, //    ldr   r8, [r10, r2]
        0xe92d_41f0, //    push  {r4-r8, lr}
        0xe8bd_41f0, //    pop   {r4-r8, lr}
        0xe59f_9014, //    ldr   r9, [pc, #20]           @ the literal below
        0xe311_0040, //    tst   r1, #0x40
        0x1b00_0001, //    blne  2f
        0xe281_1040, //    add   r1, r1, #0x40
        0xeaff_ffed, //    b     1b
        0xe084_4009, // 2: add   r4, r4, r9
        0xe12f_ff1e, //    bx    lr
        0x1234_5678, //    .word 0x12345678
    ])
}

/// The MMU on, striding a load/store loop over 64 small pages.
fn mmu_program() -> Vec<u8> {
    arm(&[
        0xe3a0_0901, //    mov   r0, #0x4000
        0xee02_0f10, //    mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
        0xe3a0_0001, //    mov   r0, #1
        0xee03_0f10, //    mcr   p15, 0, r0, c3, c0, 0   @ domain 0: client
        0xee11_0f10, //    mrc   p15, 0, r0, c1, c0, 0
        0xe380_0001, //    orr   r0, r0, #1
        0xee01_0f10, //    mcr   p15, 0, r0, c1, c0, 0   @ M
        0xe1a0_0000, //    nop
        0xe1a0_0000, //    nop
        0xe3a0_a601, //    mov   r10, #0x100000
        0xe3a0_1000, //    mov   r1, #0
        0xe08a_3601, // 1: add   r3, r10, r1, lsl #12
        0xe593_4010, //    ldr   r4, [r3, #0x10]
        0xe084_4001, //    add   r4, r4, r1
        0xe583_4020, //    str   r4, [r3, #0x20]
        0xe5d3_5031, //    ldrb  r5, [r3, #0x31]
        0xe086_6005, //    add   r6, r6, r5
        0xe281_1001, //    add   r1, r1, #1
        0xe201_103f, //    and   r1, r1, #63
        0xeaff_fff6, //    b     1b
    ])
}

/// Megabyte 0 as an identity section and megabyte 1 through a second-level
/// table at `0x8000`, page `n` to frame `37 n mod 256`.
fn tables(m: &mut [u8], small_page: u32) {
    put_word(m, 0x4000, (0b11 << 10) | 0b10);
    put_word(m, 0x4004, 0x8000 | 0b01);
    for n in 0..256u32 {
        let frame = 0x10_0000 + ((n * 37) & 0xff) * 0x1000;
        put_word(m, 0x8000 + n * 4, frame | small_page);
    }
}

/// Run `image` on a device-backed machine and a RAM-backed one, comparing
/// everything the core exposes after every step, and all of memory at the
/// end. `irq_every` raises the IRQ line for one step at that interval.
fn differential(cfg: Config, image: &[u8], steps: u32, irq_every: Option<u32>) -> Regs {
    differential_machines(cfg, image, steps, irq_every)
        .1
        .cpu
        .regs()
}

/// [`differential`], handing back both machines — the device-backed oracle
/// first — for a test that goes on to compare something only one of them
/// can be asked directly.
fn differential_machines(
    cfg: Config,
    image: &[u8],
    steps: u32,
    irq_every: Option<u32>,
) -> (Machine, Machine) {
    let oracle = Machine::new(cfg, image, false);
    let fast = Machine::new(cfg, image, true);
    for n in 0..steps {
        let irq = irq_every.is_some_and(|every| n % every == every - 1);
        oracle.cpu.set_irq(irq);
        fast.cpu.set_irq(irq);
        let (a, b) = (oracle.cpu.step(), fast.cpu.step());
        assert_eq!(a, b, "step {n}: cycles charged");
        assert_eq!(oracle.cpu.regs(), fast.cpu.regs(), "step {n}: registers");
        assert_eq!(oracle.cpu.cycles(), fast.cpu.cycles(), "step {n}: cycles");
        assert_eq!(
            oracle.cpu.bus_faults(),
            fast.cpu.bus_faults(),
            "step {n}: bus faults"
        );
    }
    for at in (0..RAM_SIZE as u32).step_by(4) {
        assert_eq!(oracle.word(at), fast.word(at), "memory at {at:#x}");
    }
    assert!(
        fast.cpu.regs().pc() >= START,
        "the program faulted into a vector"
    );
    (oracle, fast)
}

#[test]
fn plain_ram_executes_exactly_as_a_device_holding_the_same_bytes() {
    let regs = differential(
        Config::ARM926EJS_MMU,
        &image(&mixed_program()),
        20_000,
        None,
    );
    assert_eq!(regs.r[9], 0x1234_5678, "the literal was loaded");
    assert_ne!(regs.r[1], 0, "the loop ran");
}

#[test]
fn plain_ram_executes_exactly_as_a_device_on_a_cortex_a9() {
    differential(Config::CORTEX_A9, &image(&mixed_program()), 20_000, None);
}

#[test]
fn plain_ram_executes_exactly_as_a_device_in_thumb() {
    let program = thumb(&[
        0x2000, //    movs r0, #0
        0x2101, //    movs r1, #1
        0x1840, // 1: adds r0, r0, r1
        0x00c2, //    lsls r2, r0, #3
        0x404a, //    eors r2, r1
        0x0883, //    lsrs r3, r0, #2
        0x1ad3, //    subs r3, r2, r3
        0x4303, //    orrs r3, r0
        0x415c, //    adcs r4, r3
        0x46a0, //    mov  r8, r4
        0x3101, //    adds r1, #1
        0x2900, //    cmp  r1, #0
        0xd1f4, //    bne  1b
        0xe7f3, //    b    1b
    ]);
    let regs = differential(Config::ARM926EJS_MMU, &image(&program), 20_000, None);
    assert!(regs.is_thumb());
}

#[test]
fn plain_ram_executes_exactly_as_a_device_in_thumb2() {
    let program = thumb(&[
        0xf04f, 0x0000, //    mov.w  r0, #0
        0xf04f, 0x0101, //    mov.w  r1, #1
        0xeb00, 0x0001, // 1: add.w  r0, r0, r1
        0xea80, 0x02c1, //    eor.w  r2, r0, r1, lsl #3
        0xeba2, 0x0390, //    sub.w  r3, r2, r0, lsr #2
        0xf443, 0x447f, //    orr    r4, r3, #0xff00
        0xeb14, 0x15f2, //    adds.w r5, r4, r2, ror #7
        0xeb45, 0x0600, //    adc.w  r6, r5, r0
        0xf3c6, 0x1707, //    ubfx   r7, r6, #4, #8
        0xf241, 0x2934, //    movw   r9, #0x1234
        0x3101, //            adds   r1, #1
        0xf011, 0x0f01, //    tst.w  r1, #1
        0xbf18, //            it     ne
        0xeb08, 0x0801, //    addne.w r8, r8, r1
        0x2900, //            cmp    r1, #0
        0xf47f, 0xafe7, //    bne.w  1b
        0xe7e5, //            b      1b
    ]);
    let regs = differential(Config::CORTEX_A9, &image(&program), 20_000, None);
    assert!(regs.is_thumb());
    assert_eq!(regs.r[9], 0x1234);
}

#[test]
fn plain_ram_executes_exactly_as_a_device_with_the_mmu_on() {
    // VMSAv5: a small page whose four subpages are all `AP = 0b11`.
    let mut m = image(&mmu_program());
    tables(&mut m, 0xff0 | 0b10);
    let regs = differential(Config::ARM926EJS_MMU, &m, 20_000, None);
    assert_ne!(regs.r[6], 0, "the paged megabyte was read");

    // VMSAv7 short descriptors: `AP[1:0] = 0b11`, executable.
    let mut m = image(&mmu_program());
    tables(&mut m, (0b11 << 4) | 0b10);
    let regs = differential(Config::CORTEX_A9, &m, 20_000, None);
    assert_ne!(regs.r[6], 0, "the paged megabyte was read");
}

#[test]
fn plain_ram_executes_exactly_as_a_device_under_interrupts() {
    let mut program = arm(&[
        0xe3a0_d802, //    mov   sp, #0x20000
        0xe321_f0d2, //    msr   cpsr_c, #0xd2           @ IRQ mode, masked
        0xe3a0_d803, //    mov   sp, #0x30000
        0xe321_f013, //    msr   cpsr_c, #0x13           @ SVC, IRQ unmasked
        0xe280_0001, // 1: add   r0, r0, #1
        0xe021_1000, //    eor   r1, r1, r0
        0xeaff_fffc, //    b     1b
    ]);
    program.resize(0x60, 0);
    program.extend(arm(&[
        0xe24e_e004, //    sub   lr, lr, #4
        0xe92d_400f, //    push  {r0-r3, lr}
        0xe289_9001, //    add   r9, r9, #1
        0xe8fd_800f, //    ldm   sp!, {r0-r3, pc}^
    ]));
    let regs = differential(Config::ARM926EJS_MMU, &image(&program), 20_000, Some(97));
    assert!(regs.r[9] > 100, "interrupts were taken: {}", regs.r[9]);
}

// ---------------------------------------------------------------------------
// Invalidation
// ---------------------------------------------------------------------------

/// `mov r0, #n`.
const fn mov_r0(n: u32) -> u32 {
    0xe3a0_0000 | n
}

/// `b .` — the instruction at `at` branches to itself.
const SPIN: u32 = 0xeaff_fffe;

/// Step until the PC stops moving, and say what `r0` holds.
fn settle(cpu: &Arm) -> u32 {
    if cpu.reset_pending() {
        // The reset sequence leaves a fresh core's PC where it was: at zero.
        cpu.step();
    }
    for _ in 0..64 {
        let before = cpu.pc();
        cpu.step();
        if cpu.pc() == before {
            return cpu.reg(0);
        }
    }
    panic!("the program never reached its `b .`");
}

#[test]
fn a_store_into_code_already_executed_is_what_runs_next() {
    // The loop body is executed, then overwritten by the program itself,
    // then executed again: the second pass must run the new instruction. On
    // an ARM926EJ-S with no cache modelled there is no window in which the
    // old one may still run.
    let program = arm(&[
        0xe59f_1018, //    ldr   r1, [pc, #24]           @ the replacement
        0xe3a0_2000, //    mov   r2, #0
        0xe3a0_0001, // 1: mov   r0, #1                  @ patched to #2
        0xe352_0000, //    cmp   r2, #0
        0x1a00_0003, //    bne   2f
        0xe3a0_2001, //    mov   r2, #1
        0xe50f_1018, //    str   r1, [pc, #-24]          @ over 1:
        0xeaff_fff9, //    b     1b
        mov_r0(2),   //    .word (mov r0, #2)
        SPIN,        // 2: b     .
    ]);
    for plain in [false, true] {
        let m = Machine::new(Config::ARM926EJS_MMU, &image(&program), plain);
        assert_eq!(settle(&m.cpu), 2, "plain = {plain}");
    }
}

#[test]
fn a_store_from_outside_the_core_into_code_it_ran_is_what_runs_next() {
    // The same, but the store is not the core's own: a debugger, a DMA
    // device or another core wrote it, so nothing in this core saw it happen.
    let program = arm(&[
        mov_r0(1),   // 1: mov   r0, #1
        0xe352_0000, //    cmp   r2, #0
        0xe3a0_2001, //    mov   r2, #1
        0x0aff_fffb, //    beq   1b
        SPIN,        //    b     .
    ]);
    let m = Machine::new(Config::ARM926EJS_MMU, &image(&program), true);
    m.cpu.step(); // reset
    m.cpu.step(); // the vector's branch
    m.cpu.step(); // mov r0, #1
    assert_eq!(m.cpu.reg(0), 1);
    m.space
        .write(
            u64::from(START),
            Width::U32,
            u64::from(mov_r0(7)),
            MemAttrs::DEFAULT,
        )
        .expect("ram");
    assert_eq!(settle(&m.cpu), 7);
}

#[test]
fn remapping_the_memory_under_the_pc_changes_what_is_fetched_and_loaded() {
    // Two stores, each with a program that loads a literal of its own. The
    // core runs the first, then the first is unmapped and the second mapped
    // in its place: the topology generation moves, and both the next fetch
    // and the next load must come from the second store.
    let program = |n: u32, literal: u32| {
        arm(&[
            mov_r0(n),   //    mov   r0, #n
            0xe59f_1004, //    ldr   r1, [pc, #4]
            0xe1a0_0000, //    nop
            SPIN,        //    b     .
            literal,     //    .word literal
        ])
    };
    let first = ram_holding(&image(&program(1, 0x1111_1111)));
    let second = ram_holding(&image(&program(2, 0x2222_2222)));
    let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
    let id = space
        .topology()
        .map(Region::ram("first", first), 0)
        .expect("maps");
    let cpu = Arm::new(Config::ARM926EJS_MMU);
    cpu.attach_space(Arc::clone(&space));
    assert_eq!(settle(&cpu), 1);
    assert_eq!(cpu.reg(1), 0x1111_1111);

    {
        let mut topo = space.topology();
        topo.unmap(id).expect("was mapped");
        topo.map(Region::ram("second", second), 0).expect("maps");
    }
    cpu.set_pc(START);
    assert_eq!(settle(&cpu), 2, "the fetch came from the new store");
    assert_eq!(cpu.reg(1), 0x2222_2222, "and so did the load");
}

#[test]
fn attaching_another_space_forgets_what_was_resolved_against_the_first() {
    // Two spaces built the same way stand at the same topology generation,
    // so a generation comparison alone cannot tell them apart: the answers
    // resolved against the first must be dropped when the second is attached.
    let build = |n: u32, literal: u32| {
        let program = arm(&[
            mov_r0(n),   //    mov   r0, #n
            0xe59f_1004, //    ldr   r1, [pc, #4]
            0xe1a0_0000, //    nop
            SPIN,        //    b     .
            literal,     //    .word literal
        ]);
        let space = AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", ram_holding(&image(&program))), 0)
            .expect("maps");
        Arc::new(space)
    };
    let (first, second) = (build(1, 0x1111_1111), build(2, 0x2222_2222));
    assert_eq!(
        first.generation(),
        second.generation(),
        "the premise: the generations agree"
    );
    let cpu = Arm::new(Config::ARM926EJS_MMU);
    cpu.attach_space(first);
    assert_eq!(settle(&cpu), 1);
    assert_eq!(cpu.reg(1), 0x1111_1111);

    cpu.attach_space(second);
    cpu.set_pc(START);
    assert_eq!(settle(&cpu), 2, "the fetch came from the new space");
    assert_eq!(cpu.reg(1), 0x2222_2222, "and so did the load");
}

/// Two address spaces can have equal generations and different page
/// tables. Switching spaces does not change the core's CP15 registers.
#[test]
fn reattaching_discards_translations_from_the_previous_space() {
    let build = |frame: u32| {
        let mut bytes = image(&arm(&[
            0xe3a0_0901, // mov r0, #0x4000
            0xee02_0f10, // mcr p15, 0, r0, c2, c0, 0   @ TTBR0
            0xe3a0_0001, // mov r0, #1
            0xee03_0f10, // mcr p15, 0, r0, c3, c0, 0   @ domain 0 client
            0xee11_0f10, // mrc p15, 0, r0, c1, c0, 0
            0xe380_0001, // orr r0, r0, #1
            0xee01_0f10, // mcr p15, 0, r0, c1, c0, 0   @ enable MMU
            0xe3a0_a601, // mov r10, #0x100000
            0xe59a_0000, // ldr r0, [r10]
            SPIN,
        ]));
        tables(&mut bytes, 0x32);
        put_word(&mut bytes, 0x8000, frame | 0x32);
        put_word(&mut bytes, 0x100000, 11);
        put_word(&mut bytes, 0x101000, 22);
        let space = Arc::new(AddressSpace::new("cpu", 32));
        space
            .topology()
            .map(Region::ram("ram", ram_holding(&bytes)), 0)
            .unwrap();
        space
    };
    let first = build(0x100000);
    let second = build(0x101000);
    assert_eq!(first.generation(), second.generation());
    let cpu = Arm::new(Config::CORTEX_A9);
    cpu.attach_space(first);
    assert_eq!(settle(&cpu), 11);
    cpu.attach_space(second);
    cpu.set_pc(START + 8 * 4);
    assert_eq!(settle(&cpu), 22);
}

#[test]
fn reattaching_one_cpu_clears_its_exclusive_pair_without_registering_a_peer() {
    let bytes = image(&arm(&[
        0xe3a0_1801, // mov r1, #0x10000
        0xe191_0f9f, // ldrex r0, [r1]
        SPIN,
    ]));
    let m = Machine::new(Config::CORTEX_A9, &bytes, true);
    settle(&m.cpu);
    assert_eq!(m.cpu.exclusive_tag(), Some(0x10000));
    assert_eq!(m.space.monitor().outstanding(), 1);
    m.cpu.attach_space(Arc::clone(&m.space));
    assert!(!m.space.monitor().is_shared());
    assert_eq!(m.cpu.exclusive_tag(), None);
    assert_eq!(m.space.monitor().outstanding(), 0);
    assert!(m.space.monitor().has_registrations());
}

#[test]
fn memory_mapped_without_execute_refuses_a_fetch_and_still_answers_a_load() {
    // The fetch cache asks for execute permission and the data cache for
    // read, so one page can be in the second and never in the first.
    let mut m = image(&arm(&[
        0xe3a0_1801, //    mov   r1, #0x10000
        0xe591_0000, //    ldr   r0, [r1]
        0xe1a0_f001, //    mov   pc, r1
    ]));
    put_word(&mut m, 0x1_0000, mov_r0(9));
    // The prefetch-abort vector: `mov r2, #0xab ; b .` will not fit in one
    // word, so branch to a stub.
    put_word(&mut m, 0x0c, 0xea00_0013); // b 0x60
    put_word(&mut m, 0x60, 0xe3a0_20ab); // mov r2, #0xab
    put_word(&mut m, 0x64, SPIN);

    let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
    {
        let low = Arc::new(RamStore::new(0x1_0000));
        low.write_at(0, &m[..0x1_0000]).expect("fits");
        let data = Arc::new(RamStore::new(0x1_0000));
        data.write_at(0, &m[0x1_0000..0x2_0000]).expect("fits");
        let mut topo = space.topology();
        topo.map(Region::ram("code", low), 0).expect("maps");
        topo.map_with_perms(Region::ram("data", data), 0x1_0000, Perms::RW)
            .expect("maps");
    }
    let cpu = Arm::new(Config::ARM926EJS_MMU);
    cpu.attach_space(space);
    settle(&cpu);
    assert_eq!(cpu.reg(0), mov_r0(9), "the load read the page");
    assert_eq!(cpu.reg(2), 0xab, "and the fetch from it aborted");
    assert_eq!(cpu.mode(), Mode::ABORT);
}

#[test]
fn a_reset_and_a_snapshot_restore_leave_nothing_stale() {
    use rsemu_core::device::{Device, ResetKind};
    use rsemu_core::state::{MachineShape, Migrations, StateReader, StateWriter};
    let class = Device::class(&Arm::new(Config::ARM926EJS_MMU));

    // Run with the MMU on so the TLB and both read caches are warm, snapshot,
    // run on, then go back: the restored core must retrace exactly what a
    // device-backed one — which never had anything cached — does from the
    // same snapshot. Then the same for a reset.
    let mut m = image(&mmu_program());
    tables(&mut m, 0xff0 | 0b10);
    let run = |plain: bool| {
        let machine = Machine::new(Config::ARM926EJS_MMU, &m, plain);
        for _ in 0..500 {
            machine.cpu.step();
        }
        let mut shape = MachineShape::new();
        shape.add_device("cpu", class.name).expect("a device");
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer
                .chunk("cpu", class.name, class.version)
                .expect("a chunk");
            machine.cpu.save(&mut chunk).expect("it saves");
        }
        let snapshot = writer.to_vec().expect("a snapshot");
        for _ in 0..300 {
            machine.cpu.step();
        }
        let reader = StateReader::new(&snapshot).expect("it opens");
        let chunk = reader
            .load("cpu", class.name, class.version, &Migrations::new())
            .expect("a chunk");
        machine.cpu.load(&mut chunk.reader()).expect("it loads");
        let mut trace = Vec::new();
        for _ in 0..300 {
            machine.cpu.step();
            trace.push((machine.cpu.regs(), machine.cpu.cycles()));
        }
        machine.cpu.reset(ResetKind::Cold);
        for _ in 0..300 {
            machine.cpu.step();
            trace.push((machine.cpu.regs(), machine.cpu.cycles()));
        }
        trace
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn a_big_endian_core_reads_the_same_values_from_plain_ram_as_from_a_device() {
    // A big-endian core over little-endian RAM swaps what it reads; the
    // cached path must hand back the value in the same order the space does.
    let cfg = Config::ARM926EJS_MMU.with_endian(Endian::Big);
    let program: Vec<u8> = [
        0xe59f_0004u32, //    ldr   r0, [pc, #4]
        0xe1a0_0000,    //    nop
        SPIN,           //    b     .
        0x1234_5678,    //    .word 0x12345678
    ]
    .iter()
    .flat_map(|w| w.to_be_bytes())
    .collect();
    let mut m = alloc::vec![0u8; RAM_SIZE as usize];
    put(&mut m, 0, &0xea00_0006u32.to_be_bytes()); // b 0x20
    put(&mut m, START, &program);
    let results: Vec<u32> = [false, true]
        .into_iter()
        .map(|plain| settle(&Machine::new(cfg, &m, plain).cpu))
        .collect();
    assert_eq!(results, [0x1234_5678, 0x1234_5678]);
}

// ---------------------------------------------------------------------------
// The decode memo
// ---------------------------------------------------------------------------

/// A xorshift stream: enough encodings to fill the memo several times over.
fn encodings(mut seed: u32, count: usize) -> Vec<u32> {
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect()
}

#[test]
fn a_memoized_decode_is_the_decoders_own_answer_through_any_number_of_evictions() {
    use super::exec::Memo;

    // Far more distinct encodings than slots, each asked for twice in a
    // row and then again on a second pass: every lookup is a first sight, an
    // immediate repeat, or a return to a slot something else has since taken.
    let words = encodings(0x2545_f491, 60_000);
    for arch in [Arch::V5TE, Arch::CORTEX_A9] {
        let mut memo = Memo::default();
        for _pass in 0..2 {
            for &w in &words {
                let want = isa::decode_for(&arch, w);
                assert_eq!(memo.get(w, || isa::decode_for(&arch, w)), want, "{w:#010x}");
                assert_eq!(memo.get(w, || isa::decode_for(&arch, w)), want, "{w:#010x}");
            }
        }
        let mut memo = Memo::default();
        for _pass in 0..2 {
            for &w in &words {
                let (hw1, hw2) = ((w >> 16) as u16, w as u16);
                let want = thumb2::decode_for(&arch, hw1, hw2);
                let got = memo.get(w, || thumb2::decode_for(&arch, hw1, hw2));
                assert_eq!(got, want, "{w:#010x}");
            }
        }
    }
}

#[test]
fn the_memo_decodes_once_per_stay_in_a_slot_and_never_confuses_two_keys() {
    use super::exec::Memo;
    use ::core::cell::Cell;

    let calls = Cell::new(0u32);
    let mut memo = Memo::default();
    let mut ask = |key: u32| {
        memo.get(key, || {
            calls.set(calls.get() + 1);
            // The answer names its key, so a slot answering for the wrong
            // one cannot go unnoticed.
            !key
        })
    };
    assert_eq!(ask(7), !7);
    assert_eq!(ask(7), !7);
    assert_eq!(calls.get(), 1, "the second lookup was a hit");
    // Zero is a key like any other, and is not what an empty slot holds.
    assert_eq!(ask(0), !0);
    assert_eq!(ask(u32::MAX), 0);
    // More keys than slots: by the pigeonhole principle some of these evict
    // each other, and every answer must still be its own key's.
    for key in 0..20_000u32 {
        assert_eq!(ask(key), !key);
    }
    for key in 0..20_000u32 {
        assert_eq!(ask(key), !key);
    }
    assert!(
        calls.get() > 20_000,
        "20 000 keys cannot all have stayed in 4096 slots"
    );
}

// ---------------------------------------------------------------------------
// The run loop
// ---------------------------------------------------------------------------

/// `Arm::run_budget`, restated over `Arm::step`: an overshoot is owed to the
/// next budget, and a budget smaller than what is owed executes nothing.
fn budget_by_steps(cpu: &Arm, ticks: u64, debt: &mut u64) {
    if *debt >= ticks {
        *debt -= ticks;
        return;
    }
    let allowance = ticks - *debt;
    let mut used = 0;
    while used < allowance {
        used += cpu.step();
    }
    *debt = used - allowance;
}

#[test]
fn a_budget_runs_exactly_the_instructions_that_stepping_through_it_would() {
    // `run_budget` builds its interpreter once and steps it; `step` builds
    // one per call. The program switches its MMU on part-way through and is
    // interrupted throughout, so the things sampled per instruction — the
    // regime, both generation counters, the interrupt line — all change
    // inside a budget, at every quantum from "one instruction" up.
    let mut m = image(&mmu_program());
    tables(&mut m, 0xff0 | 0b10);
    // An IRQ handler that returns at once: `subs pc, lr, #4`.
    put_word(&mut m, 0x80, 0xe25e_f004);
    for quantum in [1, 3, 7, 250, 10_000] {
        let stepped = Machine::new(Config::ARM926EJS_MMU, &m, true);
        let run = Machine::new(Config::ARM926EJS_MMU, &m, true);
        let mut debt = 0;
        let mut total = 0;
        while total < 30_000 {
            let irq = (total / quantum) % 3 == 1;
            stepped.cpu.set_irq(irq);
            run.cpu.set_irq(irq);
            budget_by_steps(&stepped.cpu, quantum, &mut debt);
            assert_eq!(run.cpu.run_budget(quantum), quantum);
            total += quantum;
            assert_eq!(stepped.cpu.regs(), run.cpu.regs(), "quantum {quantum}");
            assert_eq!(stepped.cpu.cycles(), run.cpu.cycles(), "quantum {quantum}");
            assert_eq!(debt, run.cpu.cycle_debt(), "quantum {quantum}");
        }
        assert_eq!(stepped.cpu.tlb_stats(), run.cpu.tlb_stats());
        assert!(run.cpu.tlb_stats().0 > 0, "the MMU came on");
        for at in (0..RAM_SIZE as u32).step_by(4) {
            assert_eq!(stepped.word(at), run.word(at), "memory at {at:#x}");
        }
    }
}

#[test]
fn a_core_with_no_address_space_still_consumes_its_inputs_and_runs_nothing() {
    let cpu = Arm::new(Config::ARM926EJS_MMU);
    cpu.send_event();
    assert_eq!(cpu.step(), 0, "nothing to execute from");
    assert!(cpu.reset_pending(), "the reset sequence did not run");
    assert_eq!(cpu.cycles(), 0);
    assert_eq!(cpu.run_budget(100), 0);
    assert_eq!(cpu.run(100), 0);
    // The event latch was folded into the state by the step that could not
    // execute, exactly as it is by one that can.
    assert!(cpu.event_pending());

    // Held, it counts cycles whether or not there is anything to run.
    let held = Arm::new(Config::ARM926EJS_MMU).held();
    assert_eq!(held.step(), 1);
    assert_eq!(held.run_budget(100), 100);
    assert_eq!(held.cycles(), 101);
}

#[test]
fn translating_is_the_regimes_own_answer_for_every_mmu_in_the_tree() {
    use super::cp::{Coprocessor, CpOp, FlatMmu, Mmu};

    fn agree(mmu: &dyn Mmu, want: bool) {
        assert_eq!(mmu.regime().translating, want);
        assert_eq!(mmu.translating(), want);
    }
    let op = |crn, crm, opc2| CpOp {
        cp: 15,
        opc1: 0,
        crd: 0,
        crn,
        crm,
        opc2,
        privileged: true,
    };

    // VMSAv5: the `M` bit, and the FCSE process ID, which relocates
    // addresses with the MMU off and so counts as translating by itself.
    let cpu = Arm::new(Config::ARM926EJS_MMU);
    let cp = cpu.cp15().expect("a CP15");
    agree(&**cp, false);
    cp.mcr(op(1, 0, 0), cp.control() | cp15::control::M)
        .expect("c1");
    agree(&**cp, true);
    cp.mcr(op(1, 0, 0), cp.control() & !cp15::control::M)
        .expect("c1");
    agree(&**cp, false);
    cp.mcr(op(13, 0, 0), 1 << 25).expect("c13");
    agree(&**cp, true);
    cp.reset();
    agree(&**cp, false);

    // VMSAv7: `SCTLR.M`.
    let cpu = Arm::new(Config::CORTEX_A9);
    let cp = cpu.cp15v7().expect("a CP15");
    agree(&**cp, false);
    cp.mcr(op(1, 0, 0), cp.sctlr() | 1).expect("SCTLR");
    agree(&**cp, true);
    cp.reset();
    agree(&**cp, false);

    // No CP15 at all.
    agree(
        &FlatMmu {
            high_vectors: true,
            alignment_faults: true,
        },
        false,
    );
}

// ---------------------------------------------------------------------------
// Stores through the access cache
// ---------------------------------------------------------------------------
//
// A store to plain RAM does not call `AddressSpace::write`: it reaches the
// store through the core's own `AccessCache`. Everything that call does still
// has to happen, and each test below is one of those things. The differential
// tests above already run stores of every width on both machines and compare
// all of memory; these add what a register-and-memory comparison cannot see,
// and the events that make a remembered store path wrong.

/// Where [`Split`] maps its data store.
const DATA: u32 = 0x1_0000;

/// A core over a code store (64 KiB at zero) and a separate data store at
/// [`DATA`], so the data mapping can be replaced without moving the code.
struct Split {
    cpu: Arm,
    space: Arc<AddressSpace>,
    data: Arc<RamStore>,
    mapping: rsemu_core::space::MappingId,
}

impl Split {
    fn new(cfg: Config, program: &[u8]) -> Split {
        let m = image(program);
        let code = Arc::new(RamStore::new(u64::from(DATA)));
        code.write_at(0, &m[..DATA as usize]).expect("fits");
        let data = Arc::new(RamStore::new(u64::from(DATA)));
        let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
        let mapping = {
            let mut topo = space.topology();
            topo.map(Region::ram("code", code), 0).expect("maps");
            topo.map(Region::ram("data", Arc::clone(&data)), u64::from(DATA))
                .expect("maps")
        };
        let cpu = Arm::new(cfg);
        cpu.attach_space(Arc::clone(&space));
        Split {
            cpu,
            space,
            data,
            mapping,
        }
    }

    /// Run the program again from its start, in Supervisor mode.
    fn rerun(&self) -> u32 {
        self.cpu.set_cpsr(0xd3);
        self.cpu.set_pc(START);
        settle(&self.cpu)
    }
}

fn store_word(store: &RamStore, at: u64) -> u32 {
    let mut b = [0u8; 4];
    store.read_at(at, &mut b).expect("in range");
    u32::from_le_bytes(b)
}

fn dirty_pages(store: &RamStore) -> Vec<u64> {
    let mut pages = Vec::new();
    store.for_each_dirty_page(|p| pages.push(p));
    pages
}

/// A word, a byte and a halfword store, each to a page of its own.
fn three_stores() -> Vec<u8> {
    arm(&[
        0xe3a0_1801, //    mov   r1, #0x10000
        0xe3a0_00ab, //    mov   r0, #0xab
        0xe581_0100, //    str   r0, [r1, #0x100]
        0xe281_2a02, //    add   r2, r1, #0x2000
        0xe5c2_0001, //    strb  r0, [r2, #1]
        0xe281_3a05, //    add   r3, r1, #0x5000
        0xe1c3_00b2, //    strh  r0, [r3, #2]
        SPIN,        //    b     .
    ])
}

#[test]
fn a_cached_store_marks_dirty_exactly_the_pages_the_space_would() {
    // The oracle is `AddressSpace::write` itself, making the same three
    // stores into an identical store.
    let ran = Split::new(Config::ARM926EJS_MMU, &three_stores());
    let wrote = Split::new(Config::ARM926EJS_MMU, &three_stores());
    ran.data.clear_dirty();
    wrote.data.clear_dirty();
    settle(&ran.cpu);
    for (at, width) in [
        (0x1_0100u64, Width::U32),
        (0x1_2001, Width::U8),
        (0x1_5002, Width::U16),
    ] {
        wrote
            .space
            .write(at, width, 0xab, MemAttrs::DEFAULT)
            .expect("ram");
    }
    assert_eq!(dirty_pages(&ran.data), dirty_pages(&wrote.data));
    assert_eq!(dirty_pages(&ran.data).len(), 3, "one page per store");
    let bytes = |s: &Split| {
        let mut b = alloc::vec![0u8; DATA as usize];
        s.data.read_at(0, &mut b).expect("in range");
        b
    };
    assert!(bytes(&ran) == bytes(&wrote), "and the same bytes");
    assert_eq!(store_word(&ran.data, 0x100), 0xab);
}

#[test]
fn a_cached_store_breaks_a_reservation_in_the_spaces_exclusive_monitor() {
    use rsemu_core::space::MonitorSlot;

    // Another master of the same space holds a reservation in the space's
    // own monitor. `AddressSpace::write` breaks it on a store to the granule;
    // the cached store must too, and must leave alone one on a granule it
    // did not touch.
    let m = Split::new(Config::ARM926EJS_MMU, &three_stores());
    let hit = MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot");
    let byte = MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot");
    let miss = MonitorSlot::new(Arc::clone(&m.space), 4).expect("a free slot");
    settle(&m.cpu);
    // Twice more, so these passes are certainly served by a warm cache.
    for pass in 0..2 {
        hit.reserve(0x1_0100);
        byte.reserve(0x1_2000);
        miss.reserve(0x1_8000);
        m.rerun();
        assert!(!hit.holds(), "pass {pass}: the word store broke it");
        assert!(!byte.holds(), "pass {pass}: the byte store broke it");
        assert!(miss.holds(), "pass {pass}: nothing wrote there");
    }
}

#[test]
fn a_cached_store_is_still_reported_to_the_global_monitor() {
    use super::monitor::SharedMonitor;
    use rsemu_core::space::RequesterId;

    // Two Cortex-A9s on one RAM. The second marks a word with `LDREX`; the
    // first stores to it with a plain `STR`, on the cached path; the second's
    // `STREX` must then fail and store nothing. Without the first core's
    // store it succeeds, which is the control.
    let program = arm(&[
        0xe581_0000, //    str   r0, [r1]
        SPIN,        //    b     .
        0xe191_0f9f, //    ldrex r0, [r1]                @ at START + 8
        0xe181_2f90, //    strex r2, r0, [r1]
        SPIN,        //    b     .
    ]);
    for interfere in [false, true] {
        let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
        let ram = ram_holding(&image(&program));
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("maps");
        let shared = Arc::new(SharedMonitor::new(2));
        let core = |n: u32| {
            let cpu = Arm::new(Config::CORTEX_A9.with_requester(RequesterId(n)));
            cpu.attach_space(Arc::clone(&space));
            cpu.attach_global_monitor(shared.clone());
            cpu.step(); // reset
            cpu.set_reg(1, DATA);
            cpu
        };
        let (first, second) = (core(1), core(2));
        first.set_pc(START);
        first.set_reg(0, 0x1111);
        second.set_pc(START + 8);
        second.step(); // ldrex
        if interfere {
            first.step(); // str
        }
        second.set_reg(0, 0x2222);
        second.step(); // strex
        if interfere {
            assert_eq!(second.reg(2), 1, "the mark was lost to the other core");
            assert_eq!(store_word(&ram, u64::from(DATA)), 0x1111);
        } else {
            assert_eq!(second.reg(2), 0, "nothing interfered");
            assert_eq!(store_word(&ram, u64::from(DATA)), 0x2222);
        }
    }
}

#[test]
fn a_store_after_a_remap_lands_where_the_space_now_says() {
    // One event per block, each of which makes the store path the core
    // remembered wrong: the store must follow the space every time.
    let program = arm(&[
        0xe3a0_1801, //    mov   r1, #0x10000
        0xe3a0_00ab, //    mov   r0, #0xab
        0xe581_0100, //    str   r0, [r1, #0x100]
        0xe3a0_0001, //    mov   r0, #1                  @ skipped by an abort
        SPIN,        //    b     .
    ]);
    let mut m = Split::new(Config::ARM926EJS_MMU, &program);
    // The data-abort vector: `mov r0, #0xdd ; b .`, by way of a stub.
    for (at, word) in [(0x10, 0xea00_0012), (0x60, mov_r0(0xdd)), (0x64, SPIN)] {
        m.space
            .write(at, Width::U32, u64::from(word), MemAttrs::DEBUG)
            .expect("ram");
    }
    let remap = |m: &mut Split, region: Option<(Region, Perms)>| {
        let mut topo = m.space.topology();
        topo.unmap(m.mapping).expect("was mapped");
        if let Some((region, perms)) = region {
            m.mapping = topo
                .map_with_perms(region, u64::from(DATA), perms)
                .expect("maps");
        }
    };

    assert_eq!(settle(&m.cpu), 1);
    assert_eq!(store_word(&m.data, 0x100), 0xab, "the cache is warm");
    m.data.write_at(0x100, &[0; 4]).expect("in range");

    // Another store in its place.
    let second = Arc::new(RamStore::new(u64::from(DATA)));
    remap(
        &mut m,
        Some((Region::ram("second", Arc::clone(&second)), Perms::RWX)),
    );
    assert_eq!(m.rerun(), 1);
    assert_eq!(store_word(&second, 0x100), 0xab, "the new store took it");
    assert_eq!(store_word(&m.data, 0x100), 0, "and the old one did not");
    second.write_at(0x100, &[0; 4]).expect("in range");

    // The same store, mapped without write permission: an external abort,
    // and not one byte changed.
    remap(
        &mut m,
        Some((Region::ram("second", Arc::clone(&second)), Perms::RX)),
    );
    let faults = m.cpu.bus_faults().0;
    assert_eq!(m.rerun(), 0xdd, "the store aborted");
    assert_eq!(m.cpu.mode(), Mode::ABORT);
    assert_eq!(m.cpu.bus_faults(), (faults + 1, 0x1_0100));
    assert_eq!(store_word(&second, 0x100), 0);

    // A device: the store is a call to it, with the bytes the core stored.
    let device = Arc::new(DeviceRam(sync::Mutex::with_rank(
        LockRank::DEVICE,
        alloc::vec![0u8; DATA as usize],
    )));
    remap(
        &mut m,
        Some((
            Region::io("device", u64::from(DATA), device.clone()),
            Perms::RWX,
        )),
    );
    assert_eq!(m.rerun(), 1);
    assert_eq!(device.0.lock()[0x100..0x104], [0xab, 0, 0, 0]);
    assert_eq!(
        store_word(&second, 0x100),
        0,
        "the store it replaced is left"
    );

    // Nothing at all.
    remap(&mut m, None);
    let faults = m.cpu.bus_faults().0;
    assert_eq!(m.rerun(), 0xdd, "a store into a hole aborts");
    assert_eq!(m.cpu.bus_faults().0, faults + 1);
}

#[test]
fn a_store_after_attaching_another_space_lands_in_that_space() {
    // The stores' twin of the fetch-and-load test above: two spaces at the
    // same generation, and the store path resolved against the first must
    // not survive the move to the second.
    let first = Split::new(Config::ARM926EJS_MMU, &three_stores());
    let second = Split::new(Config::ARM926EJS_MMU, &three_stores());
    assert_eq!(first.space.generation(), second.space.generation());
    settle(&first.cpu);
    assert_eq!(store_word(&first.data, 0x100), 0xab);
    first.data.write_at(0x100, &[0; 4]).expect("in range");

    first.cpu.attach_space(Arc::clone(&second.space));
    first.rerun();
    assert_eq!(store_word(&second.data, 0x100), 0xab, "the new space's RAM");
    assert_eq!(store_word(&first.data, 0x100), 0, "not the old one's");
}

#[test]
fn a_store_the_mmu_refuses_aborts_with_the_same_syndrome_on_plain_ram() {
    // Megabyte 1 through small pages, page 5 of it read-only; megabyte 2 a
    // section in a domain the DACR gives no access to. A store to each must
    // abort before it reaches memory — the translation is in front of the
    // cache, not behind it — and leave the same fault status and address a
    // device-backed machine does. A load of the read-only page succeeds, so
    // what is refused is the write and nothing else.
    let program = arm(&[
        0xe3a0_0901, //    mov   r0, #0x4000
        0xee02_0f10, //    mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
        0xe3a0_0001, //    mov   r0, #1
        0xee03_0f10, //    mcr   p15, 0, r0, c3, c0, 0   @ domain 0: client
        0xee11_0f10, //    mrc   p15, 0, r0, c1, c0, 0
        0xe380_0001, //    orr   r0, r0, #1
        0xee01_0f10, //    mcr   p15, 0, r0, c1, c0, 0   @ M
        0xe1a0_0000, //    nop
        0xe1a0_0000, //    nop
        0xe3a0_a601, //    mov   r10, #0x100000
        0xe3a0_0055, //    mov   r0, #0x55
        0xe58a_0020, //    str   r0, [r10, #0x20]        @ writable: lands
        0xe28a_3a05, //    add   r3, r10, #0x5000
        0xe593_4010, //    ldr   r4, [r3, #0x10]         @ read-only: reads
        0xe583_0020, //    str   r0, [r3, #0x20]         @ permission fault
        0xe5c3_0021, //    strb  r0, [r3, #0x21]         @ permission fault
        0xe3a0_5602, //    mov   r5, #0x200000
        0xe585_0040, //    str   r0, [r5, #0x40]         @ domain fault
        0xe287_7001, //    add   r7, r7, #1
        SPIN,        //    b     .
    ]);
    // VMSAv7 short descriptors: `AP[2:0] = 0b011` is read/write and `0b101`
    // privileged read-only (DDI 0406C B3.7.1).
    let mut m = image(&program);
    tables(&mut m, (0b11 << 4) | 0b10);
    let frame = 0x10_0000 + ((5 * 37) & 0xff) * 0x1000;
    put_word(
        &mut m,
        0x8000 + 5 * 4,
        frame | (1 << 9) | (0b01 << 4) | 0b10,
    );
    put_word(&mut m, 0x4008, 0x10_0000 | (0b11 << 10) | (1 << 5) | 0b10);
    // The data-abort handler skips the instruction: `subs pc, lr, #4`.
    put_word(&mut m, 0x10, 0xe25e_f004);
    let at = (frame + 0x20) as usize;
    let before = u32::from_le_bytes([m[at], m[at + 1], m[at + 2], m[at + 3]]);

    let (oracle, fast) = differential_machines(Config::CORTEX_A9, &m, 40, None);
    assert_eq!(fast.cpu.reg(7), 1, "the program ran to its end");
    assert_eq!(fast.cpu.mode(), Mode::SUPERVISOR);
    let cp = |m: &Machine| {
        let cp = m.cpu.cp15v7().expect("a CP15");
        (cp.data_fault(), cp.instruction_fault())
    };
    assert_eq!(cp(&oracle), cp(&fast), "DFSR, DFAR, IFSR and IFAR");
    let ((dfsr, dfar), _) = cp(&fast);
    assert_eq!(dfar, 0x20_0040, "the last abort was the domain fault");
    assert_ne!(dfsr & (1 << 11), 0, "and it was a write");
    assert_eq!(fast.word(0x10_0020), 0x55, "the permitted store landed");
    assert_eq!(fast.word(frame + 0x20), before, "the refused ones did not");
}

#[test]
fn stores_in_either_data_byte_order_land_the_same_on_plain_ram() {
    // `SETEND BE` flips the order of data accesses and nothing else (BE-8);
    // the cached store must write the bytes the space would.
    let program = arm(&[
        0xe3a0_1801, //    mov   r1, #0x10000
        0xe59f_0020, //    ldr   r0, [pc, #32]           @ the literal below
        0xe581_0000, //    str   r0, [r1]
        0xf101_0200, //    setend be
        0xe581_0004, //    str   r0, [r1, #4]
        0xe1c1_00b8, //    strh  r0, [r1, #8]
        0xe591_2000, //    ldr   r2, [r1]
        0xf101_0000, //    setend le
        0xe591_3004, //    ldr   r3, [r1, #4]
        0xe1c1_00ba, //    strh  r0, [r1, #10]
        SPIN,        //    b     .
        0x1234_5678, //    .word 0x12345678
    ]);
    let (_, fast) = differential_machines(Config::CORTEX_A9, &image(&program), 16, None);
    assert_eq!(fast.word(0x1_0000), 0x1234_5678);
    assert_eq!(fast.word(0x1_0004), 0x7856_3412, "stored big-endian");
    assert_eq!(fast.word(0x1_0008), 0x5678_7856, "both halfword orders");
    assert_eq!(fast.cpu.reg(2), 0x7856_3412);
    assert_eq!(fast.cpu.reg(3), 0x7856_3412);
}

#[test]
fn a_big_endian_core_stores_the_same_bytes_to_plain_ram_as_to_a_device() {
    // The core's own byte order, against a little-endian region: the swap is
    // the core's and happens in front of the cache.
    let cfg = Config::ARM926EJS_MMU.with_endian(Endian::Big);
    let program: Vec<u8> = [
        0xe3a0_1801u32, //    mov   r1, #0x10000
        0xe59f_0008,    //    ldr   r0, [pc, #8]
        0xe581_0000,    //    str   r0, [r1]
        0xe1c1_00b4,    //    strh  r0, [r1, #4]
        SPIN,           //    b     .
        0x1234_5678,    //    .word 0x12345678
    ]
    .iter()
    .flat_map(|w| w.to_be_bytes())
    .collect();
    let mut m = alloc::vec![0u8; RAM_SIZE as usize];
    put(&mut m, 0, &0xea00_0006u32.to_be_bytes()); // b 0x20
    put(&mut m, START, &program);
    let bytes = |plain: bool| {
        let machine = Machine::new(cfg, &m, plain);
        settle(&machine.cpu);
        (0x1_0000..0x1_0008u64)
            .map(|at| {
                machine
                    .space
                    .read(at, Width::U8, MemAttrs::DEBUG)
                    .expect("mapped") as u8
            })
            .collect::<Vec<u8>>()
    };
    assert_eq!(bytes(true), bytes(false));
    assert_eq!(bytes(true), [0x12, 0x34, 0x56, 0x78, 0x56, 0x78, 0, 0]);
}

// ---------------------------------------------------------------------------
// The regime stamp
// ---------------------------------------------------------------------------
//
// The interpreter asks the MMU for its `Regime` only when the MMU's stamp has
// moved (`Mmu::regime_stamp`). Under test `Exec::sample_regime` makes every
// call it would have skipped and compares, so every test in this core that
// runs an instruction is also a test of the stamp. These two are the ones
// about it: the promise itself, over the whole CP15 encoding space, and the
// case the promise is hardest to keep — a change made from outside the core,
// in the middle of a budget.

#[test]
fn every_write_that_changes_a_regime_moves_its_stamp() {
    use super::cp::{Coprocessor, CpOp, Mmu};
    use rsemu_core::sync::Ordering;

    /// Every `MCR p15` there is, with values that reach every field of the
    /// regime, and a reset between them: whenever what `regime` returns
    /// changed, the stamp must have changed too. Returns how many did.
    fn sweep(cp: &(impl Mmu + Coprocessor), reset: &dyn Fn()) -> u32 {
        let stamp = cp.regime_stamp().expect("this MMU keeps a stamp");
        let look = || (cp.regime(), stamp.load(Ordering::Acquire));
        let mut changed = 0;
        let mut check = |what: &dyn Fn(), name: &dyn Fn() -> alloc::string::String| {
            let before = look();
            what();
            let after = look();
            if after.0 != before.0 {
                changed += 1;
                assert_ne!(
                    after.1,
                    before.1,
                    "{}: {:?} -> {:?}",
                    name(),
                    before.0,
                    after.0
                );
            }
        };
        for value in [
            u32::MAX,
            0,
            1,
            0x2000,
            0x00f0_0000,
            0x4000_0000,
            0xfe00_0000,
            0x8000,
        ] {
            for opc1 in 0..8u8 {
                for crn in 0..16u8 {
                    for crm in 0..16u8 {
                        for opc2 in 0..8u8 {
                            let op = CpOp {
                                cp: 15,
                                opc1,
                                crd: 0,
                                crn,
                                crm,
                                opc2,
                                privileged: true,
                            };
                            check(
                                &|| {
                                    let _ = cp.mcr(op, value);
                                },
                                &|| alloc::format!("{op:?} <- {value:#x}"),
                            );
                        }
                    }
                }
            }
            check(reset, &|| alloc::string::String::from("reset"));
        }
        changed
    }

    let cpu = Arm::new(Config::ARM926EJS_MMU);
    let cp = cpu.cp15().expect("a CP15");
    // The control register in several states, each FCSE PID, every
    // invalidation: far more than the eight resets.
    assert!(sweep(&**cp, &|| cp.reset()) > 100);

    let cpu = Arm::new(Config::CORTEX_A9);
    let cp = cpu.cp15v7().expect("a CP15");
    assert!(sweep(&**cp, &|| cp.reset()) > 100);

    // And from a peer: an inner-shareable TLB operation on one core changes
    // the other's generation, so it has to move the other's stamp.
    let (a, b) = (Arm::new(Config::CORTEX_A9), Arm::new(Config::CORTEX_A9));
    a.join_cluster(&b);
    let (a, b) = (a.cp15v7().expect("a CP15"), b.cp15v7().expect("a CP15"));
    let stamp = b.regime_stamp().expect("a stamp");
    let before = (b.regime(), stamp.load(Ordering::Acquire));
    let tlbiallis = CpOp {
        cp: 15,
        opc1: 0,
        crd: 0,
        crn: 8,
        crm: 3,
        opc2: 0,
        privileged: true,
    };
    a.mcr(tlbiallis, 0).expect("TLBIALLIS");
    assert_ne!(b.regime().generation, before.0.generation);
    assert_ne!(stamp.load(Ordering::Acquire), before.1);
}

/// A device whose write repoints one page of the guest's tables and, if it
/// has a peer's CP15, has that peer broadcast a TLB invalidation — another
/// core doing both, compressed into one bus access so it lands at a known
/// instruction in the middle of a budget.
#[derive(Debug)]
struct Repoint {
    ram: Arc<RamStore>,
    descriptor: u32,
    peer: Option<Arc<cp15v7::Cp15v7>>,
}

impl MemOps for Repoint {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        use super::cp::{Coprocessor, CpOp};
        self.ram
            .write_at(0x8000, &self.descriptor.to_le_bytes())
            .expect("in range");
        if let Some(peer) = &self.peer {
            let tlbiallis = CpOp {
                cp: 15,
                opc1: 0,
                crd: 0,
                crn: 8,
                crm: 3,
                opc2: 0,
                privileged: true,
            };
            peer.mcr(tlbiallis, 0).expect("TLBIALLIS");
        }
        Ok(())
    }
}

#[test]
fn a_peers_tlb_invalidation_inside_a_budget_is_seen_by_the_next_instruction() {
    // The core loads through a page, a peer repoints that page and
    // broadcasts `TLBIALLIS`, and the core loads through it again — all
    // inside one `run_budget`, so the interpreter that made the first load
    // is the one that makes the second and nothing rebuilt it in between.
    // The second load must walk again and read the new frame. Without the
    // broadcast it must *not*: the TLB entry is still good, which is the
    // control that shows the first half is the invalidation's doing.
    const DEVICE: u32 = 0x30_0000;
    let program = arm(&[
        0xe3a0_0901, //    mov   r0, #0x4000
        0xee02_0f10, //    mcr   p15, 0, r0, c2, c0, 0   @ TTBR0
        0xe3a0_0001, //    mov   r0, #1
        0xee03_0f10, //    mcr   p15, 0, r0, c3, c0, 0   @ domain 0: client
        0xee11_0f10, //    mrc   p15, 0, r0, c1, c0, 0
        0xe380_0001, //    orr   r0, r0, #1
        0xee01_0f10, //    mcr   p15, 0, r0, c1, c0, 0   @ M
        0xe1a0_0000, //    nop
        0xe1a0_0000, //    nop
        0xe3a0_a601, //    mov   r10, #0x100000
        0xe3a0_9603, //    mov   r9, #0x300000
        0xe59a_4010, //    ldr   r4, [r10, #0x10]
        0xe589_0000, //    str   r0, [r9]                @ the peer acts
        0xe59a_5010, //    ldr   r5, [r10, #0x10]
        SPIN,        //    b     .
    ]);
    let small_page = (0b11 << 4) | 0b10;
    let mut m = image(&program);
    tables(&mut m, small_page);
    put_word(&mut m, 0x400c, DEVICE | (0b11 << 10) | 0b10);
    // Page 0 of the paged megabyte starts on frame 0 and is moved to the
    // frame page 1 has.
    let (old, new) = (0x10_0000u32, 0x10_0000 + 37 * 0x1000);
    put_word(&mut m, old + 0x10, 0x0101_0101);
    put_word(&mut m, new + 0x10, 0x0202_0202);
    let word = |at: u32| u32::from_le_bytes(m[at as usize..at as usize + 4].try_into().unwrap());

    let run = |broadcast: bool, budget: bool| {
        let ram = ram_holding(&m);
        let space = Arc::new(AddressSpace::new("cpu", 32).with_unassigned(UnassignedPolicy::FAULT));
        let (cpu, peer) = (Arm::new(Config::CORTEX_A9), Arm::new(Config::CORTEX_A9));
        cpu.join_cluster(&peer);
        let device = Repoint {
            ram: Arc::clone(&ram),
            descriptor: new | small_page,
            peer: broadcast.then(|| Arc::clone(peer.cp15v7().expect("a CP15"))),
        };
        {
            let mut topo = space.topology();
            topo.map(Region::ram("ram", ram), 0).expect("maps");
            topo.map(
                Region::io("peer", 0x1000, Arc::new(device)),
                u64::from(DEVICE),
            )
            .expect("maps");
        }
        cpu.attach_space(space);
        if budget {
            assert_eq!(cpu.run_budget(200), 200);
        } else {
            let mut used = 0;
            while used < 200 {
                used += cpu.step();
            }
        }
        assert_eq!(cpu.mode(), Mode::SUPERVISOR, "nothing aborted");
        (cpu.reg(4), cpu.reg(5), cpu.tlb_stats())
    };
    for budget in [true, false] {
        let (first, second, _) = run(true, budget);
        assert_eq!(first, word(old + 0x10), "budget = {budget}");
        assert_eq!(second, word(new + 0x10), "budget = {budget}: walked again");
        let (first, second, _) = run(false, budget);
        assert_eq!(first, word(old + 0x10), "budget = {budget}");
        assert_eq!(second, first, "budget = {budget}: the entry was still good");
    }
    // And a budget charges and counts exactly what stepping through it does.
    assert_eq!(run(true, true), run(true, false));
}

// ---------------------------------------------------------------------------
// The abort snapshot
// ---------------------------------------------------------------------------

#[test]
fn an_instruction_that_aborts_part_way_leaves_every_register_as_it_found_it() {
    // The register file is copied in front of an instruction only if it is
    // one that can abort, so each instruction set gets the instruction that
    // needs the copy most: a load-multiple with writeback whose first word
    // is the last in RAM. It loads one register, would have written the
    // base, and aborts on the second word — and every register must come
    // back, with the data-processing instructions round it (which take no
    // copy) having run normally.
    const LAST: u32 = RAM_SIZE as u32 - 4;
    let arm_program = arm(&[
        0xe281_1001, //    add   r1, r1, #1
        0xe8b8_000f, //    ldmia r8!, {r0-r3}
        SPIN,
    ]);
    let thumb_program = thumb(&[
        0x3101, //    adds  r1, #1
        0xcf0f, //    ldmia r7!, {r0-r3}
        0xe7fe, //    b     .
    ]);
    let thumb2_program = thumb(&[
        0xf101, 0x0101, //    add.w   r1, r1, #1
        0xe8b8, 0x000f, //    ldmia.w r8!, {r0-r3}
        0xe7fe, //            b       .
    ]);
    for (name, cfg, program, veneer) in [
        ("arm", Config::ARM926EJS_MMU, &arm_program, 0),
        ("arm on an a9", Config::CORTEX_A9, &arm_program, 0),
        ("thumb", Config::ARM926EJS_MMU, &thumb_program, 2),
        ("thumb-2", Config::CORTEX_A9, &thumb2_program, 2),
    ] {
        for plain in [false, true] {
            let m = Machine::new(cfg, &image(program), plain);
            // Reset, the vector's branch, and the veneer into Thumb.
            for _ in 0..2 + veneer {
                m.cpu.step();
            }
            let mut regs = m.cpu.regs();
            for (n, r) in regs.r.iter_mut().enumerate().take(13) {
                *r = 0x1000 + n as u32;
            }
            regs.r[7] = LAST;
            regs.r[8] = LAST;
            m.cpu.set_regs(regs);
            let at = regs.r[15];

            m.cpu.step();
            let after_add = m.cpu.regs();
            assert_eq!(after_add.r[1], 0x1002, "{name}, plain = {plain}");

            m.cpu.step();
            let after = m.cpu.regs();
            assert_eq!(m.cpu.mode(), Mode::ABORT, "{name}, plain = {plain}");
            assert_eq!(
                after.r[..13],
                after_add.r[..13],
                "{name}, plain = {plain}: r0-r12 are as the instruction found them"
            );
            assert_eq!(after.r[15], Exception::DataAbort.vector());
            // `R14_abt` is the aborting instruction plus eight, wherever the
            // partly executed instruction had left `R15`.
            let aborting = at + if veneer == 0 { 4 } else { program_len(name) };
            assert_eq!(after.r[14], aborting + 8, "{name}, plain = {plain}");
        }
    }
}

/// How long the first instruction of each Thumb program above is.
fn program_len(name: &str) -> u32 {
    if name == "thumb-2" { 4 } else { 2 }
}

#[test]
fn a_load_after_a_remap_comes_from_where_the_space_now_says() {
    // The loads' twin of the store test above: a load from plain memory
    // goes the way the core remembered (`Derived::mem`), and each block
    // makes that way wrong.
    let program = arm(&[
        0xe3a0_1801, //    mov   r1, #0x10000
        0xe591_0100, //    ldr   r0, [r1, #0x100]
        SPIN,        //    b     .
    ]);
    let mut m = Split::new(Config::ARM926EJS_MMU, &program);
    // The data-abort vector: `mov r0, #0xdd ; b .`, by way of a stub.
    for (at, word) in [(0x10, 0xea00_0012), (0x60, mov_r0(0xdd)), (0x64, SPIN)] {
        m.space
            .write(at, Width::U32, u64::from(word), MemAttrs::DEBUG)
            .expect("ram");
    }
    let remap = |m: &mut Split, region: Option<(Region, Perms)>| {
        let mut topo = m.space.topology();
        topo.unmap(m.mapping).expect("was mapped");
        if let Some((region, perms)) = region {
            m.mapping = topo
                .map_with_perms(region, u64::from(DATA), perms)
                .expect("maps");
        }
    };
    let holding = |word: u32| {
        let store = Arc::new(RamStore::new(u64::from(DATA)));
        store
            .write_at(0x100, &word.to_le_bytes())
            .expect("in range");
        store
    };

    m.data
        .write_at(0x100, &0x1111_1111u32.to_le_bytes())
        .expect("in range");
    assert_eq!(settle(&m.cpu), 0x1111_1111);
    // The remembered way holds no copy of the bytes: what another master
    // has stored since is what the next load reads.
    m.data
        .write_at(0x100, &0x1212_1212u32.to_le_bytes())
        .expect("in range");
    assert_eq!(m.rerun(), 0x1212_1212, "the cache is warm, and not a copy");

    // Another store in its place.
    let second = holding(0x2222_2222);
    remap(
        &mut m,
        Some((Region::ram("second", Arc::clone(&second)), Perms::RWX)),
    );
    assert_eq!(m.rerun(), 0x2222_2222, "the load came from the new store");

    // The same store, mapped without read permission: an external abort
    // charged to the address.
    remap(
        &mut m,
        Some((Region::ram("second", Arc::clone(&second)), Perms::WRITE)),
    );
    let faults = m.cpu.bus_faults().0;
    assert_eq!(m.rerun(), 0xdd, "the load aborted");
    assert_eq!(m.cpu.mode(), Mode::ABORT);
    assert_eq!(m.cpu.bus_faults(), (faults + 1, 0x1_0100));

    // A device: every load is a read of it, the first after the map and
    // the ones after.
    let bytes = {
        let mut bytes = alloc::vec![0u8; DATA as usize];
        bytes[0x100..0x104].copy_from_slice(&0x3333_3333u32.to_le_bytes());
        bytes
    };
    let device = Arc::new(DeviceRam(sync::Mutex::with_rank(LockRank::DEVICE, bytes)));
    remap(
        &mut m,
        Some((
            Region::io("device", u64::from(DATA), device.clone()),
            Perms::RWX,
        )),
    );
    assert_eq!(m.rerun(), 0x3333_3333);
    device.0.lock()[0x100] = 0x34;
    assert_eq!(
        m.rerun(),
        0x3333_3334,
        "and again, from the device as it is"
    );

    // Nothing at all.
    remap(&mut m, None);
    let faults = m.cpu.bus_faults().0;
    assert_eq!(m.rerun(), 0xdd, "a load from a hole aborts");
    assert_eq!(m.cpu.bus_faults().0, faults + 1);
}

#[test]
fn a_fetch_after_a_remap_comes_from_where_the_space_now_says() {
    // The fetches' twin of the two tests above: code run from a mapping of
    // its own, which each block then replaces.
    let program = arm(&[
        0xe3a0_1801, //    mov   r1, #0x10000
        0xe1a0_f001, //    mov   pc, r1
    ]);
    let mut m = Split::new(Config::ARM926EJS_MMU, &program);
    // The prefetch-abort vector: `mov r0, #0xdd ; b .`, by way of a stub.
    for (at, word) in [(0x0c, 0xea00_0013), (0x60, mov_r0(0xdd)), (0x64, SPIN)] {
        m.space
            .write(at, Width::U32, u64::from(word), MemAttrs::DEBUG)
            .expect("ram");
    }
    let remap = |m: &mut Split, region: Option<(Region, Perms)>| {
        let mut topo = m.space.topology();
        topo.unmap(m.mapping).expect("was mapped");
        if let Some((region, perms)) = region {
            m.mapping = topo
                .map_with_perms(region, u64::from(DATA), perms)
                .expect("maps");
        }
    };
    // `mov r0, #n ; b .`
    let code = |n: u32| {
        let mut bytes = alloc::vec![0u8; DATA as usize];
        bytes[0..4].copy_from_slice(&mov_r0(n).to_le_bytes());
        bytes[4..8].copy_from_slice(&SPIN.to_le_bytes());
        bytes
    };
    let holding = |n: u32| {
        let store = Arc::new(RamStore::new(u64::from(DATA)));
        store.write_at(0, &code(n)).expect("fits");
        store
    };

    m.data.write_at(0, &code(1)).expect("fits");
    assert_eq!(settle(&m.cpu), 1);
    // The remembered way holds no copy of the code: what another master
    // stores over it is what runs next.
    m.data
        .write_at(0, &mov_r0(5).to_le_bytes())
        .expect("in range");
    assert_eq!(m.rerun(), 5, "the cache is warm, and not a copy");

    // Another store in its place.
    let second = holding(2);
    remap(
        &mut m,
        Some((Region::ram("second", Arc::clone(&second)), Perms::RWX)),
    );
    assert_eq!(m.rerun(), 2, "the fetch came from the new store");

    // The same store, mapped without execute permission: a prefetch abort.
    remap(
        &mut m,
        Some((Region::ram("second", Arc::clone(&second)), Perms::RW)),
    );
    let faults = m.cpu.bus_faults().0;
    assert_eq!(m.rerun(), 0xdd, "the fetch aborted");
    assert_eq!(m.cpu.mode(), Mode::ABORT);
    assert_eq!(m.cpu.bus_faults(), (faults + 1, 0x1_0000));

    // A device: every fetch is a read of it.
    let device = Arc::new(DeviceRam(sync::Mutex::with_rank(LockRank::DEVICE, code(3))));
    remap(
        &mut m,
        Some((
            Region::io("device", u64::from(DATA), device.clone()),
            Perms::RWX,
        )),
    );
    assert_eq!(m.rerun(), 3);
    device.0.lock()[0] = 4;
    assert_eq!(m.rerun(), 4, "and again, from the device as it is");

    // Nothing at all.
    remap(&mut m, None);
    let faults = m.cpu.bus_faults().0;
    assert_eq!(m.rerun(), 0xdd, "a fetch from a hole aborts");
    assert_eq!(m.cpu.bus_faults().0, faults + 1);
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
#[path = "tests_engine.rs"]
mod translated;

#[path = "tests_a53.rs"]
mod a53;

#[path = "tests_crypto.rs"]
mod crypto32;

#[cfg(feature = "cpu-arm-aprofile-neon")]
#[path = "tests_neon.rs"]
mod neon;

#[cfg(feature = "cpu-arm-aprofile-neon")]
#[path = "tests_simd.rs"]
mod simd;
