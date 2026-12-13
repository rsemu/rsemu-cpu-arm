//! Whether an A-profile `LDREX`/`STREX` pair is indivisible against sibling
//! cores on other host threads — measured as updates that go missing.
//!
//! # The claim
//!
//! DDI 0406C A3.4: a store-exclusive succeeds only if no other observer has
//! written the marked granule since the load-exclusive, and a store by
//! another observer clears the global monitor's mark (A3.4.2). Two cores
//! that increment one word through the pair therefore never lose an update,
//! and a plain store that lands between a sibling's load-exclusive and its
//! store-exclusive fails that store-exclusive rather than being overwritten.
//!
//! # What used to break it
//!
//! The store-exclusive consulted the monitors and then stored, outside any
//! lock, so two cores that had both marked the word both read "pass" and
//! both stored. And the load-exclusive read before it marked. Measured,
//! release build, on a 64-thread x86-64 host:
//!
//! | | pair, lost of 800 000 | halfword, lost of 65 000 | runs that lost any |
//! | --- | --- | --- | --- |
//! | before the bus lock and the compare-exchange | 417 000 to 438 000 | 21 000 to 27 000 | 5 of 5 |
//! | bus lock, plain store | 0 | 258 to 2 233 | 10 of 10 |
//! | bus lock and `ram-wide` | 0 | 0 | 0 of 50, and 0 of 120 run six at a time |
//!
//! The middle row is why the store is a compare-exchange: the bus lock
//! serializes store-exclusives against each other, and a plain store takes
//! no lock. The compare-exchange on an aligned word requires `ram-wide`.
//! In byte-backed RAM the bus lock still protects the ticket takers from
//! one another, but the low half can be overwritten by a stale word.
//!
//! # Two shapes
//!
//! * `n_cores_counting_through_the_pair_lose_nothing`: N cores increment
//!   one word through the pair, beside a plain counter in the same granule.
//!   The pair's word is asserted exactly. The plain counter is printed: it
//!   is the witness that the cores overlapped (a run where it reaches its
//!   full count is one where the host never let them collide), and its
//!   plain stores break the pair's marks, so the retry path is exercised.
//! * `a_plain_halfword_store_beside_the_pair`: the
//!   shape of Linux's ARM ticket lock. Cores take tickets with
//!   `LDREX`/`ADD #0x10000`/`STREX` on the whole word while another core,
//!   the only writer of the low half, bumps it with a plain `LDRH`/`STRH`.
//!   A store-exclusive that commits across that `STRH` writes the old low
//!   half back, and the count comes up short.
//!
//! **Read either as a failure rate, not a verdict.** A green run proves
//! nothing on its own; the number to report is how many runs of how many.
//!
//! # `std::thread`
//!
//! A test that exists to make cores collide has to be able to say what a
//! thread is, as `a64_lse_atomicity.rs` says.
//!
//! Every encoding is assembled by hand from DDI 0406C's encoding diagrams.

#![cfg(all(feature = "cpu-arm-aprofile", feature = "std"))]

use std::sync::Arc;

use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};
use rsemu_core::space::{AddressSpace, MemAttrs, RamStore, Region, RequesterId};
use rsemu_core::value::Width;
use rsemu_cpu_arm::aprofile::monitor::SharedMonitor;
use rsemu_cpu_arm::aprofile::{Arm, Config};

/// Where every core's program sits; they all run the same one.
const CODE: u32 = 0x1000;
/// The word the pair increments.
const WORD: u32 = 0x8000;
/// The plain counter, in the same 32-byte granule as [`WORD`].
const PLAIN: u32 = 0x8008;

/// `LDREX R1, [R0]` (A8.8.75 A1): `cond 0001 1001 Rn Rt 1111 1001 1111`.
const LDREX_R1_R0: u32 = 0xe190_1f9f;
/// `STREX R2, R1, [R0]` (A8.8.212 A1): `cond 0001 1000 Rn Rd 1111 1001 Rt`.
const STREX_R2_R1_R0: u32 = 0xe180_2f91;
/// `ADD R1, R1, #1` (A8.8.5 A1).
const ADD_R1_1: u32 = 0xe281_1001;
/// `ADD R1, R1, #0x10000`: `imm12` is rotation 8 (right by 16) of 1.
const ADD_R1_TICKET: u32 = 0xe281_1801;
/// `CMP R2, #0` (A8.8.37 A1).
const CMP_R2_0: u32 = 0xe352_0000;
/// `LDR R4, [R5]` (A8.8.63 A1).
const LDR_R4_R5: u32 = 0xe595_4000;
/// `STR R4, [R5]` (A8.8.204 A1).
const STR_R4_R5: u32 = 0xe585_4000;
/// `LDRH R4, [R0]` (A8.8.80 A1): `cond 000 1 1 1 0 1 Rn Rt 0000 1011 0000`.
const LDRH_R4_R0: u32 = 0xe1d0_40b0;
/// `STRH R4, [R0]` (A8.8.218 A1): as `LDRH` with `L` clear.
const STRH_R4_R0: u32 = 0xe1c0_40b0;
/// `ADD R4, R4, #1`.
const ADD_R4_1: u32 = 0xe284_4001;
/// `SUBS R3, R3, #1` (A8.8.222 A1).
const SUBS_R3_1: u32 = 0xe253_3001;
/// `SVC #0` (A8.8.228 A1): how a finished core leaves.
const SVC_0: u32 = 0xef00_0000;

/// `BNE` from the instruction at word `from` back to word `to` (A8.8.18 A1):
/// the offset counts from the instruction plus eight.
const fn bne(from: i32, to: i32) -> u32 {
    let offset = to - (from + 2);
    0x1a00_0000 | (offset as u32 & 0x00ff_ffff)
}

/// The counting loop:
///
/// ```text
/// 0 retry: ldrex r1, [r0]
/// 1        add   r1, r1, #1      (or #0x10000 for a ticket)
/// 2        strex r2, r1, [r0]
/// 3        cmp   r2, #0
/// 4        bne   retry
/// 5        ldr   r4, [r5]        (the plain witness)
/// 6        add   r4, r4, #1
/// 7        str   r4, [r5]
/// 8        subs  r3, r3, #1
/// 9        bne   retry
/// 10       svc   #0
/// ```
fn pair_program(add: u32) -> Vec<u32> {
    vec![
        LDREX_R1_R0,
        add,
        STREX_R2_R1_R0,
        CMP_R2_0,
        bne(4, 0),
        LDR_R4_R5,
        ADD_R4_1,
        STR_R4_R5,
        SUBS_R3_1,
        bne(9, 0),
        SVC_0,
    ]
}

/// The plain halfword bump, the ticket lock's unlock:
///
/// ```text
/// 0 top: ldrh r4, [r0]
/// 1      add  r4, r4, #1
/// 2      strh r4, [r0]
/// 3      subs r3, r3, #1
/// 4      bne  top
/// 5      svc  #0
/// ```
fn halfword_program() -> Vec<u32> {
    vec![
        LDRH_R4_R0,
        ADD_R4_1,
        STRH_R4_R0,
        SUBS_R3_1,
        bne(4, 0),
        SVC_0,
    ]
}

/// One space with 64 KiB of RAM at zero, holding each program at its own
/// page from [`CODE`].
fn space(programs: &[Vec<u32>]) -> Arc<AddressSpace> {
    let space = Arc::new(AddressSpace::new("mem", 32));
    space
        .topology()
        .map(Region::ram("ram", Arc::new(RamStore::new(0x1_0000))), 0)
        .expect("64 KiB at zero");
    for (i, words) in programs.iter().enumerate() {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        space
            .write_bytes(u64::from(page(i)), &bytes, MemAttrs::DEFAULT)
            .expect("the program lands");
    }
    space
}

/// Where program `i` sits.
fn page(i: usize) -> u32 {
    CODE + 0x1000 * i as u32
}

/// A Cortex-A9 in user mode on `space`, sharing `monitor`, about to run the
/// program at `entry` `iterations` times.
fn core(
    space: &Arc<AddressSpace>,
    monitor: &Arc<SharedMonitor>,
    id: u16,
    entry: u32,
    iterations: u32,
) -> Arc<Arm> {
    let cpu = Arc::new(Arm::new(Config::CORTEX_A9));
    cpu.set_requester(RequesterId(u32::from(id)));
    cpu.attach_space(Arc::clone(space));
    cpu.attach_global_monitor(Arc::clone(monitor) as _);
    cpu.enter_user_mode();
    cpu.set_exit_mask(ExitMask::USER);
    cpu.set_pc(entry);
    cpu.set_reg(0, WORD);
    cpu.set_reg(5, PLAIN);
    cpu.set_reg(3, iterations);
    cpu
}

/// Run every core on its own host thread to its `SVC`.
fn race(cores: Vec<Arc<Arm>>) {
    let threads: Vec<_> = cores
        .into_iter()
        .map(|cpu| {
            std::thread::spawn(move || {
                for _ in 0..100_000 {
                    if let Some(exit) = cpu.run_to_exit_ticks(100_000).exit {
                        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:?}");
                        return;
                    }
                }
                panic!("a core never finished its loop");
            })
        })
        .collect();
    for thread in threads {
        thread.join().expect("a core's thread");
    }
}

fn read_u32(space: &AddressSpace, at: u32) -> u32 {
    space
        .read(u64::from(at), Width::U32, MemAttrs::DEFAULT)
        .expect("the word reads back") as u32
}

/// How many host threads, and how many increments each.
const CORES: u16 = 4;
const PER_CORE: u32 = 200_000;

#[test]
fn n_cores_counting_through_the_pair_lose_nothing() {
    let space = space(&[pair_program(ADD_R1_1)]);
    let monitor = Arc::new(SharedMonitor::new(usize::from(CORES)));
    let cores = (0..CORES)
        .map(|i| core(&space, &monitor, i + 1, page(0), PER_CORE))
        .collect();
    race(cores);
    let expected = u32::from(CORES) * PER_CORE;
    let plain = read_u32(&space, PLAIN);
    println!(
        "pair {} of {expected}; plain witness {plain} of {expected}",
        read_u32(&space, WORD)
    );
    assert_eq!(read_u32(&space, WORD), expected, "an update was lost");
}

#[test]
fn a_plain_halfword_store_beside_the_pair() {
    // Ticket takers on program 0, each adding 0x10000 to the whole word;
    // one core on program 1 owning the low half. Both halves stay below
    // 65 536, so neither carries into the other.
    const TAKERS: u16 = 3;
    const TICKETS: u32 = 20_000;
    const BUMPS: u32 = 65_000;
    let space = space(&[pair_program(ADD_R1_TICKET), halfword_program()]);
    let monitor = Arc::new(SharedMonitor::new(usize::from(TAKERS) + 1));
    let mut cores: Vec<_> = (0..TAKERS)
        .map(|i| core(&space, &monitor, i + 1, page(0), TICKETS))
        .collect();
    cores.push(core(&space, &monitor, TAKERS + 1, page(1), BUMPS));
    race(cores);
    let word = read_u32(&space, WORD);
    let (next, owner) = (word >> 16, word & 0xffff);
    println!(
        "tickets {next} of {}; plain halfword {owner} of {BUMPS}",
        u32::from(TAKERS) * TICKETS
    );
    assert_eq!(next, u32::from(TAKERS) * TICKETS, "a ticket was lost");
    // Only the aligned host compare-exchange protects the plain
    // halfword store. Report the byte fallback's result on every run.
    if cfg!(feature = "ram-wide") {
        assert_eq!(
            owner, BUMPS,
            "a store-exclusive wrote back a halfword a plain store had moved"
        );
    }
}
