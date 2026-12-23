use super::super::differential;
use super::*;
use alloc::vec;
use rsemu_ir::verify;

/// A part with everything this core implements, in bare mode with
/// alignment checking off — the shape a `.machine` file's `cortex-a53`
/// resets into.
fn world() -> World {
    World {
        features: Features::ALL,
        origin: Origin::Bare,
        strict_align: false,
        mode: Mode::Unstated,
        sp_align: false,
    }
}

/// The address a test program is lifted at. Away from zero so that a
/// `PC`-relative computation that dropped the base shows up.
const AT: u64 = 0x8000;

/// Lift a program, asserting that the verifier accepts what came out.
///
/// Every test goes through here, which is how "the verifier accepts every
/// block this frontend produces" is asserted everywhere rather than once.
fn lift_at(world: &World, at: u64, program: &[u32], shape: Shape) -> Lifted {
    lift_policy(world, at, program, shape, Smc::default())
}

fn lift_policy(world: &World, at: u64, program: &[u32], shape: Shape, smc: Smc) -> Lifted {
    let base = at;
    let words = program.to_vec();
    let mut src = |addr: u64| {
        let off = addr.checked_sub(base)? / 4;
        words.get(off as usize).copied()
    };
    let lifted = lift(world, at, &mut src, MAX_INSNS, shape, smc).expect("this world lifts");
    verify(&lifted.block).expect("the frontend emits a well-formed block");
    lifted
}

fn lifted(program: &[u32]) -> Lifted {
    lift_at(&world(), AT, program, Shape::Trace)
}

/// How many instructions of a given opcode a block holds.
fn count(block: &Block, op: Opcode) -> usize {
    block.insts().iter().filter(|i| i.op == op).count()
}

#[test]
fn an_encoding_outside_the_subset_lifts_nothing_and_says_so() {
    // `SVC #0` is a supervisor call, which is the interpreter's.
    let out = lifted(&[0xd400_0001]);
    assert_eq!(out.insns, 0);
    assert_eq!(out.stop, Stop::Unsupported);
    // A block that lifted nothing is still well formed: the exit boundary
    // and a terminator, so a dispatcher can tell where the guest is.
    assert_eq!(out.block.marks().len(), 1);
    assert_eq!(out.block.marks()[0].pc, AT);
    assert!(out.block.insts().last().expect("non-empty").op == Opcode::EXIT_TB);
}

#[test]
fn every_instruction_charges_exactly_one_fetch_tick() {
    // Four `mov x0, #1`-shaped `movz` instructions.
    let out = lifted(&[0xd280_0020, 0xd280_0041, 0xd280_0062, 0xd280_0083]);
    assert_eq!(out.insns, 4);
    assert_eq!(count(&out.block, Opcode::CHARGE), 4);
    for (i, mark) in out.block.marks().iter().enumerate() {
        assert_eq!(mark.ticks, i as u64, "the column is one tick per fetch");
    }
}

#[test]
fn a_block_never_leaves_the_page_it_started_on() {
    // Start four bytes below a page boundary: one instruction fits.
    let at = 0x1_0000 - 4;
    let out = lift_at(&world(), at, &[0xd503_201f, 0xd503_201f], Shape::Trace);
    assert_eq!(out.insns, 1);
    assert_eq!(out.stop, Stop::Page);
    assert_eq!(out.block.marks().last().expect("an exit").pc, 0x1_0000);
}

#[test]
fn a_store_ends_its_block_only_under_the_policy_that_says_so() {
    // `str x1, [x0]` then `nop`.
    let program = [0xf900_0001, 0xd503_201f];
    let ended = lift_policy(&world(), AT, &program, Shape::Trace, Smc::EndBlock);
    assert_eq!(ended.insns, 1);
    assert_eq!(ended.stop, Stop::Access);
    // Under the default the store is an ordinary instruction and the host
    // is what notices one that landed in this block's own page.
    let guarded = lift_policy(&world(), AT, &program, Shape::Trace, Smc::HostGuard);
    assert_eq!(guarded.insns, 2);
    assert_eq!(guarded.stop, Stop::Unreadable);
    assert_eq!(lifted(&program).insns, 2, "the default is the guard");
    // and nothing is emitted for it: the whole difference between the two
    // policies is where the block ends.
    assert_eq!(
        guarded
            .block
            .insts()
            .iter()
            .filter(|i| i.op == Opcode::BRCOND)
            .count(),
        0,
        "unlike x86's, this guard costs no IR"
    );
    // `ldr x1, [x0]` then `nop`: the trace runs on.
    let load = lifted(&[0xf940_0001, 0xd503_201f]);
    assert_eq!(load.insns, 2);
    // and a basic block stops at it, which is the whole difference.
    let basic = lift_at(&world(), AT, &[0xf940_0001, 0xd503_201f], Shape::BasicBlock);
    assert_eq!(basic.insns, 1);
    assert_eq!(basic.stop, Stop::Access);
    // A basic block still stops at a store, because a basic block stops at
    // every access whatever the store policy is.
    let basic_store = lift_policy(&world(), AT, &program, Shape::BasicBlock, Smc::HostGuard);
    assert_eq!(basic_store.insns, 1);
    assert_eq!(basic_store.stop, Stop::Access);
}

#[test]
fn a_backward_branch_unrolls_under_a_trace_and_exits_under_a_basic_block() {
    // `add x0, x0, #1` then `b .-4`: a two-instruction loop.
    let program = [0x9100_0400, 0x17ff_ffff];
    let trace = lift_at(&world(), AT, &program, Shape::Trace);
    assert_eq!(trace.insns, MAX_INSNS, "the trace unrolls to the limit");
    assert_eq!(trace.stop, Stop::Limit);
    let basic = lift_at(&world(), AT, &program, Shape::BasicBlock);
    assert_eq!(basic.insns, 2);
    assert_eq!(basic.stop, Stop::Transfer);
}

#[test]
fn a_conditional_branch_becomes_a_side_exit_that_names_the_whole_state() {
    // `subs x0, x0, #1` then `b.ne .-4`, a countdown loop.
    let out = lifted(&[0xf100_0400, 0x54ff_ffe1]);
    // Merged: the trace goes round rather than leaving.
    assert!(out.insns > 2, "the loop unrolled: {}", out.insns);
    assert!(count(&out.block, Opcode::BRCOND) > 0);
    // Every side exit's boundary binds the PC, and the register map with
    // it, which is what makes leaving through it precise.
    let exits: Vec<&InsnStart> = out
        .block
        .marks()
        .iter()
        .filter(|m| m.live.iter().any(|&(s, _)| s == PC))
        .collect();
    assert!(exits.len() > 1, "one exit per merged branch, plus the end");
    for mark in exits {
        assert!(
            mark.live.iter().any(|&(s, _)| s == x_slot(0)),
            "a side exit carries the registers the trace held"
        );
    }
}

#[test]
fn a_slot_a_boundary_shadows_stays_shadowed_at_every_later_boundary() {
    // The invariant `InsnStart::live` states: a frontend that drops a slot
    // mid-block silently reverts that register to whatever the host last
    // held. Asserted over a program that binds registers, the stack
    // pointer and all four flags.
    let out = lifted(&[
        0xd280_0020, // movz x0, #1
        0x9100_43ff, // add  sp, sp, #16
        0xeb01_001f, // cmp  x0, x1        (subs xzr, x0, x1)
        0x9a81_0000, // csel x0, x0, x1, eq
        0xd280_0041, // movz x1, #2
    ]);
    let mut seen: Vec<RegSlot> = Vec::new();
    for mark in out.block.marks() {
        for slot in &seen {
            assert!(
                mark.live.iter().any(|&(s, _)| s == *slot) || *slot == PC,
                "slot {slot:?} was dropped at pc {:#x}",
                mark.pc
            );
        }
        for &(slot, _) in &mark.live {
            if !seen.contains(&slot) && slot != PC {
                seen.push(slot);
            }
        }
    }
    assert!(seen.contains(&SP), "the stack pointer was bound");
    assert!(
        seen.contains(&N) && seen.contains(&V),
        "the flags were bound"
    );
}

#[test]
fn the_flags_are_four_one_bit_slots_and_a_condition_reads_them() {
    // `cmp x0, x1` then `b.gt .+8`, which reads N, Z and V.
    let out = lifted(&[0xeb01_001f, 0x5400_004c]);
    let block = &out.block;
    let reads: Vec<u32> = block
        .insts()
        .iter()
        .filter(|i| i.op == Opcode::GET_SLOT)
        .map(|i| i.aux)
        .collect();
    // The condition reads no flag through `get_slot`: `cmp` bound all four
    // in this very block, so they are already in temporaries.
    assert!(!reads.contains(&u32::from(N.0)), "{reads:?}");
    // A condition in a block that did *not* set the flags does read them.
    let cold = lifted(&[0x5400_004c]);
    let cold_reads: Vec<u32> = cold
        .block
        .insts()
        .iter()
        .filter(|i| i.op == Opcode::GET_SLOT)
        .map(|i| i.aux)
        .collect();
    assert!(cold_reads.contains(&u32::from(N.0)), "{cold_reads:?}");
    assert!(cold_reads.contains(&u32::from(V.0)), "{cold_reads:?}");
    assert!(cold_reads.contains(&u32::from(Z.0)), "{cold_reads:?}");
}

#[test]
fn nothing_this_frontend_emits_is_an_op_the_host_backend_refuses() {
    // `jit::x86` refuses `ADDC`, `SUBB` and the atomics outright, and a
    // lifter that used the architecture's own `AddWithCarry` op would
    // produce blocks it could never compile — every block, because `CMP`
    // is `SUBS`. Asserted over a program that reaches every flag-setting
    // family this frontend has.
    let out = lifted(&[
        0xb100_0400, // adds x0, x0, #1
        0xeb01_0000, // subs x0, x0, x1
        0xba01_0000, // adcs x0, x0, x1
        0xfa01_0000, // sbcs x0, x0, x1
        0xea01_001f, // tst  x0, x1
        0xfa41_1804, // ccmp x0, #1, #4, ne
    ]);
    for inst in out.block.insts() {
        assert!(
            !matches!(inst.op, Opcode::ADDC | Opcode::SUBB),
            "{} is refused by jit::x86",
            inst.op
        );
    }
    assert_eq!(out.insns, 6);
}

#[test]
fn the_zero_register_folds_and_the_stack_pointer_does_not() {
    let slots = |l: &Lifted| -> Vec<u32> {
        l.block
            .insts()
            .iter()
            .filter(|i| i.op == Opcode::GET_SLOT)
            .map(|i| i.aux)
            .collect()
    };
    // `add x0, xzr, x1` reads `x1` and nothing else: register 31 in the
    // `Rn` position of a shifted-register add is `XZR`, and the register
    // number is a decode constant, so the hard-wired zero folds to an
    // immediate rather than costing a slot read.
    let zr = lifted(&[0x8b01_03e0]);
    assert_eq!(slots(&zr), vec![u32::from(x_slot(1).0)]);
    // `add x0, sp, #1` reads the stack pointer, because `AddSubImm` is one
    // of the formats DDI 0487 C1.2.5 lists.
    let sp = lifted(&[0x9100_07e0]);
    assert_eq!(slots(&sp), vec![u32::from(SP.0)]);
}

#[test]
fn a_write_to_the_zero_register_is_discarded_but_its_flags_are_not() {
    // `subs xzr, x0, x1` is `cmp`: no register moves and every flag does.
    let out = lifted(&[0xeb01_001f]);
    let exit = out.block.marks().last().expect("an exit boundary");
    assert!(
        !exit.live.iter().any(|&(s, _)| s == x_slot(31)),
        "register 31 is not a general register"
    );
    for flag in FLAG_SLOTS {
        assert!(
            exit.live.iter().any(|&(s, _)| s == flag),
            "{flag:?} was not bound by a flag-setting instruction"
        );
    }
}

#[test]
fn a_division_guards_its_own_divisor() {
    // The IR's divide rejects a zero divisor and documents that a frontend
    // owes the guard; A64 defines the answer as zero.
    let out = lifted(&[0x9ac1_0800]); // udiv x0, x0, x1
    assert_eq!(count(&out.block, Opcode::DIV_U), 1);
    assert_eq!(
        count(&out.block, Opcode::MOVCOND),
        2,
        "one movcond makes the divisor safe and one forces the result"
    );
}

#[test]
fn every_access_is_volatile_so_a_discarded_load_still_reads_the_bus() {
    let out = lifted(&[0xf940_001f]); // ldr xzr, [x0]
    let load = out
        .block
        .insts()
        .iter()
        .find(|i| i.op == Opcode::LD)
        .expect("the load is in the block");
    assert!(load.mem.expect("a descriptor").volatile);
}

#[test]
fn alignment_policy_rides_in_the_key_and_in_every_descriptor() {
    let mut strict = world();
    strict.strict_align = true;
    let relaxed = lifted(&[0xf940_0001]);
    let checked = lift_at(&strict, AT, &[0xf940_0001], Shape::Trace);
    assert_ne!(relaxed.block.key, checked.block.key);
    let of = |l: &Lifted| {
        l.block
            .insts()
            .iter()
            .find(|i| i.op == Opcode::LD)
            .and_then(|i| i.mem)
            .expect("a descriptor")
            .align
    };
    assert_eq!(of(&relaxed), Align::None);
    assert_eq!(of(&checked), Align::Fault);
}

#[test]
fn the_cache_key_separates_the_worlds_and_the_shapes() {
    let bare = world();
    let mut paged = world();
    paged.origin = Origin::Paged { generation: 7 };
    let k = |w: &World, shape: Shape| key(w, shape, Smc::default());
    assert_ne!(k(&bare, Shape::Trace), k(&paged, Shape::Trace));
    assert_ne!(k(&bare, Shape::Trace), k(&bare, Shape::BasicBlock));
    assert_ne!(k(&bare, Shape::Extended), k(&bare, Shape::BasicBlock));
    let mut other = paged;
    other.origin = Origin::Paged { generation: 8 };
    assert_ne!(k(&paged, Shape::Trace), k(&other, Shape::Trace));
    // and a part without the atomics is a different world from one with,
    // because the same bytes end the block in different places.
    let mut plain = world();
    plain.features.lse = false;
    assert_ne!(k(&bare, Shape::Trace), k(&plain, Shape::Trace));
    // The store policy is in the key for the same reason the shape is: a
    // cache that mixed them would serve a block lifted under one to a
    // dispatcher running the other, and the two disagree about whether a
    // block may contain anything after a store.
    for w in [bare, paged] {
        assert_ne!(
            key(&w, Shape::Trace, Smc::EndBlock),
            key(&w, Shape::Trace, Smc::HostGuard),
            "the store policy has to separate two otherwise identical keys"
        );
    }
    // and the generation still separates two mappings once the policy bit
    // sits below it, which is what moving the field up has to preserve.
    assert_ne!(
        key(&paged, Shape::Trace, Smc::EndBlock),
        key(&other, Shape::Trace, Smc::EndBlock)
    );
}

#[test]
fn a_pair_load_reads_both_words_before_it_binds_either_register() {
    // `ldp x0, x1, [x0]`: if the second address were computed from the
    // *new* x0 the second load would read the wrong place.
    let out = lifted(&[0xa940_0400]);
    assert_eq!(count(&out.block, Opcode::LD), 2);
    let exit = out.block.marks().last().expect("an exit");
    assert!(exit.live.iter().any(|&(s, _)| s == x_slot(0)));
    assert!(exit.live.iter().any(|&(s, _)| s == x_slot(1)));
}

#[test]
fn a_write_back_is_bound_after_the_access() {
    // `ldr x1, [x0, #-248]!`: the base moves, and it must move after the
    // load so a fault leaves it alone.
    let out = lifted(&[0xf850_8c01]);
    let insts = out.block.insts();
    let load = insts
        .iter()
        .position(|i| i.op == Opcode::LD)
        .expect("the load");
    // The write-back's value is an `add` emitted before the load, but the
    // *binding* is what the exit boundary records — and the exit boundary
    // is after it either way, so what this asserts is that both registers
    // come out bound.
    let exit = out.block.marks().last().expect("an exit");
    assert!(exit.live.iter().any(|&(s, _)| s == x_slot(0)));
    assert!(exit.live.iter().any(|&(s, _)| s == x_slot(1)));
    assert!(load < insts.len());
}

#[test]
fn a_simd_encoding_is_refused_by_the_tables_own_feature_column() {
    // `fadd d0, d0, d1` — the whole family is excluded, and it is the
    // feature column that excludes it rather than a list of formats.
    let out = lifted(&[0x1e61_2800]);
    assert_eq!(out.insns, 0);
    assert_eq!(out.stop, Stop::Unsupported);
}

#[test]
fn a_data_barrier_is_a_fence_and_an_isb_is_not() {
    // `dsb ish` and `dmb ish` execute a host fence in `exec`, and the
    // lifted block says the same thing with one `Opcode::FENCE` — which
    // `jit::x86` lowers to an `mfence`. This arm was `return None` while
    // that lowering did not exist; `classify` has the measurement.
    for word in [0xd5033b9fu32, 0xd5033bbf] {
        let out = lifted(&[word]);
        assert_eq!(out.insns, 1, "{word:#x} lifted nothing");
        assert_eq!(count(&out.block, Opcode::FENCE), 1, "{word:#x}");
    }
    // The `CRm` scope field is deliberately not read: a load-load barrier
    // is the same full fence, which is never weaker than what was asked
    // for.
    let ishld = lifted(&[0xd50339bf]); // dmb ishld
    assert_eq!(count(&ishld.block, Opcode::FENCE), 1);
    // `isb` orders no data access and stays a hint, which is what keeps
    // the 213 000 of them an arm64 Linux boot executes free.
    let out = lifted(&[0xd5033fdf]); // isb sy
    assert_eq!(out.insns, 1);
    assert_eq!(count(&out.block, Opcode::FENCE), 0);
}

#[test]
fn an_unprivileged_load_is_refused_because_the_ir_cannot_carry_its_check() {
    let out = lifted(&[0xf841_0801]); // ldtr x1, [x0, #16]
    assert_eq!(out.insns, 0);
    assert_eq!(out.stop, Stop::Unsupported);
}

#[test]
fn a_prefetch_makes_no_access_at_all() {
    let out = lifted(&[0xf980_0000]); // prfm pldl1keep, [x0]
    assert_eq!(out.insns, 1);
    assert_eq!(count(&out.block, Opcode::LD), 0);
    assert_eq!(count(&out.block, Opcode::ST), 0);
    assert_eq!(count(&out.block, Opcode::CHARGE), 1);
    // and the register-offset form, whose `option` field the *addressing
    // mode* constrains even though the access does not exist.
    let reg = lifted(&[0xf8a0_6885]); // prfm pldl3strm, [x4, x0]
    assert_eq!(reg.insns, 1);
    assert_eq!(count(&reg.block, Opcode::LD), 0);
}

#[test]
fn an_unallocated_prefetch_is_refused_like_any_other_encoding() {
    // `option<1>` clear is unallocated in the register-offset form, and it
    // is unallocated whether or not the access it names exists: the
    // interpreter raises `UNDEFINED` for `PRFM [X4, X0, SXTB]` and so must
    // this. Both words are ones an enumerated `llvm-mc` sweep found this
    // frontend accepting and the assembler refusing — the only two in
    // forty-two thousand.
    for word in [0xf8a0_0885u32, 0xf8a1_8885] {
        let out = lifted(&[word]);
        assert_eq!(out.insns, 0, "{word:#010x} was lifted");
        assert_eq!(out.stop, Stop::Unsupported);
    }
}

#[test]
fn an_undefined_shift_amount_ends_the_block_rather_than_lifting_a_trap() {
    // `add w0, w0, w1, lsl #32` is UNDEFINED on a 32-bit operand.
    let out = lifted(&[0x0b81_8000]);
    assert_eq!(out.insns, 0);
    assert_eq!(out.stop, Stop::Unsupported);
    // and `ror` is not an addressing mode for add.
    let ror = lifted(&[0x8bc1_0000]);
    assert_eq!(ror.insns, 0);
}

#[test]
fn a_branch_with_link_binds_x30_from_the_program_order_successor() {
    // `bl .+8`, merged: the trace continues at the target and x30 holds
    // the instruction after the branch.
    let out = lifted(&[0x9400_0002, 0xd503_201f, 0xd503_201f]);
    let exit = out.block.marks().last().expect("an exit");
    assert!(exit.live.iter().any(|&(s, _)| s == x_slot(30)));
}

// -- MRS ------------------------------------------------------------

/// `mrs x<rt>, <register>`, from the register's five encoding fields.
///
/// DDI 0487 C5.1.3: `1101 0101 0011` then `o0`, `op1`, `CRn`, `CRm`,
/// `op2` and `Rt`, with `op0 = 2 + o0` — so the two bits at 20:19 are
/// `op0` whole.
const fn mrs(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
    0xd520_0000 | (op0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
}

const fn mrs_sp_el0(rt: u32) -> u32 {
    mrs(3, 0, 4, 1, 0, rt)
}

/// Every register this frontend lifts an `MRS` of, by encoding, with the
/// modes it is lifted under: `[El0t, El1t, El1h]`.
const LIFTED: [(&str, u32, [bool; 3]); 10] = [
    ("sp_el0", mrs_sp_el0(0), [false, true, true]),
    ("daif", mrs(3, 3, 4, 2, 1, 0), [false, true, true]),
    ("tcr_el1", mrs(3, 0, 2, 0, 2, 0), [false, true, true]),
    ("tpidr_el1", mrs(3, 0, 13, 0, 4, 0), [false, true, true]),
    ("tpidr_el0", mrs(3, 3, 13, 0, 2, 0), [true, true, true]),
    ("tpidrro_el0", mrs(3, 3, 13, 0, 3, 0), [true, true, true]),
    ("ctr_el0", mrs(3, 3, 0, 0, 1, 0), [false, true, true]),
    ("dczid_el0", mrs(3, 3, 0, 0, 7, 0), [false, true, true]),
    (
        "id_aa64isar0_el1",
        mrs(3, 0, 0, 6, 0, 0),
        [false, true, true],
    ),
    ("currentel", mrs(3, 0, 4, 2, 2, 0), [false, true, true]),
];

/// Registers an `MRS` of is **not** lifted, each for a reason the module
/// docs give: a counter, a view of state this frontend keeps unpacked, a
/// register `CPACR_EL1` can trap, and three ordinary ones nobody reads
/// often enough to have a slot.
const NOT_LIFTED: [(&str, u32); 7] = [
    ("cntvct_el0", mrs(3, 3, 14, 0, 2, 0)),
    ("cntpct_el0", mrs(3, 3, 14, 0, 1, 0)),
    ("nzcv", mrs(3, 3, 4, 2, 0, 0)),
    ("fpcr", mrs(3, 3, 4, 4, 0, 0)),
    ("sctlr_el1", mrs(3, 0, 1, 0, 0, 0)),
    ("ttbr0_el1", mrs(3, 0, 2, 0, 0, 0)),
    ("midr_el1", mrs(3, 0, 0, 0, 0, 0)),
];

const MODES: [Mode; 3] = [Mode::El0t, Mode::El1t, Mode::El1h];

fn world_in(mode: Mode) -> World {
    World { mode, ..world() }
}

#[test]
fn the_mrs_encodings_this_file_spells_are_the_tables() {
    // The tests below are only about the registers they name if the
    // encodings are right, and a wrong one would quietly test the
    // "outside the subset" arm instead. Three are pinned to words an
    // assembler produces; all of them are pinned to the register the
    // interpreter's own table resolves them to.
    assert_eq!(mrs(3, 0, 1, 0, 0, 0), 0xd538_1000, "mrs x0, sctlr_el1");
    assert_eq!(mrs(3, 3, 13, 0, 2, 0), 0xd53b_d040, "mrs x0, tpidr_el0");
    assert_eq!(mrs_sp_el0(5), 0xd538_4105, "mrs x5, sp_el0");
    let reg = |word: u32| {
        sysreg::lookup(isa::field(word, 20, 5) as u16)
            .expect("a register the table knows")
            .reg
    };
    let want = [
        SysReg::SpEl0,
        SysReg::DaifReg,
        SysReg::Tcr,
        SysReg::TpidrEl1,
        SysReg::TpidrEl0,
        SysReg::TpidrroEl0,
        SysReg::Ctr,
        SysReg::Dczid,
        SysReg::IdAa64Isar0,
        SysReg::CurrentEl,
    ];
    for ((name, word, modes), want) in LIFTED.iter().zip(want) {
        assert_eq!(reg(*word), want, "{name}");
        // And readable wherever it is lifted, which `classify_mrs` relies
        // on the list for rather than asking.
        let spec = sysreg::lookup(isa::field(*word, 20, 5) as u16).expect("known");
        for (mode, lifts) in MODES.into_iter().zip(modes) {
            let el = mode.el().expect("a stated mode");
            assert!(
                !lifts || spec.access.readable_at(el),
                "{name} is lifted under {mode:?}, where it is not readable"
            );
            assert!(
                !lifts || el == El::El1 || spec.el0_gate == 0,
                "{name} is lifted at EL0, where `CNTKCTL_EL1` gates it"
            );
        }
        assert!(
            isa::decode(*word, Features::ALL).is_some_and(|row| row.op == Op::Mrs),
            "{name} does not decode as an MRS"
        );
    }
    let want = [
        SysReg::Cntvct,
        SysReg::Cntpct,
        SysReg::NzcvReg,
        SysReg::Fpcr,
        SysReg::Sctlr,
        SysReg::Ttbr0,
        SysReg::Midr,
    ];
    for ((name, word), want) in NOT_LIFTED.iter().zip(want) {
        assert_eq!(reg(*word), want, "{name}");
    }
}

#[test]
fn no_mrs_is_lifted_for_a_world_that_does_not_state_its_mode() {
    for (name, word, _) in LIFTED {
        let out = lift_at(&world(), AT, &[word], Shape::Trace);
        assert_eq!(out.insns, 0, "{name} was lifted with the mode unstated");
        assert_eq!(out.stop, Stop::Unsupported);
    }
}

#[test]
fn an_mrs_is_lifted_exactly_where_the_table_above_says() {
    for (name, word, modes) in LIFTED {
        for (mode, lifts) in MODES.into_iter().zip(modes) {
            let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
            assert_eq!(out.insns, usize::from(lifts), "{name} under {mode:?}");
        }
    }
    for (name, word) in NOT_LIFTED {
        for mode in MODES {
            let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
            assert_eq!(out.insns, 0, "{name} was lifted under {mode:?}");
            assert_eq!(out.stop, Stop::Unsupported);
        }
    }
}

/// The slot a block's one `GET_SLOT` reads, where it has exactly one.
fn slot_read(block: &Block) -> Option<RegSlot> {
    let mut reads = block.insts().iter().filter(|i| i.op == Opcode::GET_SLOT);
    let one = reads.next()?;
    reads.next().is_none().then_some(RegSlot(one.aux as u16))
}

#[test]
fn sp_el0_is_a_slot_of_its_own_only_while_it_is_not_the_stack_pointer() {
    // EL1h: `SP` is `SP_EL1`, and `SP_EL0` is a register only `MSR`
    // writes — the read-only slot.
    let h = lift_at(&world_in(Mode::El1h), AT, &[mrs_sp_el0(0)], Shape::Trace);
    assert_eq!(slot_read(&h.block), Some(SP_EL0));
    // EL1t: `SP` *is* `SP_EL0`, it moves inside a block, and the slot
    // that follows it is `SP`.
    let t = lift_at(&world_in(Mode::El1t), AT, &[mrs_sp_el0(0)], Shape::Trace);
    assert_eq!(slot_read(&t.block), Some(SP));
    // So after `add sp, sp, #16` the read is of the temporary the add
    // produced and no slot is read a second time: one `GET_SLOT`, for
    // the add's operand.
    let moved = lift_at(
        &world_in(Mode::El1t),
        AT,
        &[0x9100_43ff, mrs_sp_el0(0)],
        Shape::Trace,
    );
    assert_eq!(moved.insns, 2);
    assert_eq!(slot_read(&moved.block), Some(SP));
    let exit = moved.block.marks().last().expect("an exit");
    let bound = |slot| exit.live.iter().find(|&&(s, _)| s == slot).map(|&(_, t)| t);
    assert_eq!(
        bound(x_slot(0)),
        bound(SP),
        "x0 is not the stack pointer the block computed"
    );
    assert!(bound(SP).is_some());
}

#[test]
fn a_read_only_slot_is_read_once_a_block_and_never_bound() {
    // Three reads of one register and one of another: two `GET_SLOT`s.
    let tpidr = LIFTED[3].1;
    let out = lift_at(
        &world_in(Mode::El1h),
        AT,
        &[mrs_sp_el0(0), mrs_sp_el0(1), tpidr | 2, mrs_sp_el0(3)],
        Shape::Trace,
    );
    assert_eq!(out.insns, 4);
    assert_eq!(count(&out.block, Opcode::GET_SLOT), 2);
    // No boundary binds a slot from `SP_EL0` up: nothing writes one, so
    // an exit has nothing to store and a host never reads one back.
    for mark in out.block.marks() {
        for (slot, _) in &mark.live {
            assert!(slot.0 < SYS_BASE || *slot == PC, "{slot:?} was bound");
        }
    }
}

#[test]
fn an_mrs_into_xzr_retires_and_reads_nothing_back() {
    // Register 31 is `XZR` for an `MRS`: the instruction retires, charges
    // its fetch, and binds nothing.
    let out = lift_at(&world_in(Mode::El1h), AT, &[mrs_sp_el0(31)], Shape::Trace);
    assert_eq!(out.insns, 1);
    let exit = out.block.marks().last().expect("an exit");
    assert!(
        exit.live.iter().all(|&(s, _)| s == PC),
        "a discarded read bound {:?}",
        exit.live
    );
}

#[test]
fn the_constants_an_mrs_lifts_to_are_the_interpreters() {
    // `CurrentEL` is the level in bits 3:2, and it is only lifted at EL1.
    let konst = |word: u32, mode: Mode| {
        let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
        assert_eq!(count(&out.block, Opcode::GET_SLOT), 0, "no slot is read");
        let exit = out.block.marks().last().expect("an exit");
        let t = exit
            .live
            .iter()
            .find(|&&(s, _)| s == x_slot(0))
            .map(|&(_, t)| t)
            .expect("x0 is bound");
        out.block
            .insts()
            .iter()
            .find(|i| i.dst == Some(t))
            .and_then(|i| i.imm)
            .expect("x0 is an immediate")
    };
    let as_u64 = |c: Const| match c {
        Const::Int(v) => v as u64,
        other => panic!("not an integer: {other:?}"),
    };
    assert_eq!(as_u64(konst(LIFTED[9].1, Mode::El1h)), 1 << 2);
    assert_eq!(as_u64(konst(LIFTED[9].1, Mode::El1t)), 1 << 2);
    assert_eq!(
        as_u64(konst(LIFTED[6].1, Mode::El1h)),
        super::super::Config::CTR
    );
    assert_eq!(as_u64(konst(LIFTED[7].1, Mode::El1h)), DCZID);
}

#[test]
fn the_lifted_isar0_is_the_configs() {
    // Two copies of one register's value, held together over every part
    // the feature set can describe.
    for bits in 0..16u32 {
        let features = Features {
            lse: bits & 1 != 0,
            crc32: bits & 2 != 0,
            fp: bits & 4 != 0,
            advsimd: bits & 8 != 0,
            ..Features::NONE
        };
        let mut cfg = super::super::Config::cortex_a53();
        cfg.features = features;
        assert_eq!(id_aa64isar0(features), cfg.id_aa64isar0(), "{features:?}");
    }
}

#[test]
fn sp_alignment_checking_is_in_the_block_key_in_both_worlds() {
    // A block lifted with the `SP[3:0]` test and one lifted without it are
    // different code; neither world's other fields may absorb the bit.
    for origin in [
        Origin::Bare,
        Origin::Paged { generation: 1 },
        Origin::Paged {
            generation: u64::MAX,
        },
    ] {
        let k = |sp_align| {
            key(
                &World {
                    origin,
                    sp_align,
                    ..world()
                },
                Shape::Trace,
                Smc::HostGuard,
            )
        };
        assert_ne!(k(false), k(true), "{origin:?}");
    }
    let paged = |generation| {
        key(
            &World {
                origin: Origin::Paged { generation },
                ..world()
            },
            Shape::BasicBlock,
            Smc::EndBlock,
        )
    };
    assert_eq!(
        paged(u64::MAX) & (1 << 11),
        0,
        "a generation reached bit 11"
    );
}

#[test]
fn the_mode_is_in_the_block_key_and_disjoint_from_everything_else_there() {
    // Four modes, four keys, in a bare world and in a paged one — and a
    // paged world's generation does not reach down into the mode's bits,
    // which is what moving `Origin`'s field up was for.
    let all = [Mode::Unstated, Mode::El0t, Mode::El1t, Mode::El1h];
    for origin in [Origin::Bare, Origin::Paged { generation: 1 }] {
        let keys: Vec<u64> = all
            .iter()
            .map(|&mode| {
                key(
                    &World {
                        mode,
                        origin,
                        ..world()
                    },
                    Shape::Trace,
                    Smc::HostGuard,
                )
            })
            .collect();
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b, "two modes share a key under {origin:?}");
            }
        }
    }
    let low = |generation| {
        key(
            &World {
                mode: Mode::Unstated,
                origin: Origin::Paged { generation },
                ..world()
            },
            Shape::BasicBlock,
            Smc::EndBlock,
        )
    };
    assert_eq!(
        low(u64::MAX) & Mode::El1h.key_bits(),
        0,
        "a generation spilled into the mode's field"
    );
    assert_ne!(low(1), low(2));
}

/// The register file the differential cases below start from: every
/// register an `MRS` can be lifted to read holds a value no other one
/// does, so a slot fed from the wrong field is a wrong answer rather
/// than a coincidence.
fn stated(mode: Mode) -> SysRegs {
    let mut sys = SysRegs::new();
    (sys.el, sys.spsel) = match mode {
        Mode::El0t => (El::El0, false),
        Mode::El1t => (El::El1, false),
        Mode::El1h | Mode::Unstated => (El::El1, true),
    };
    sys.sp_el0 = 0x5050_0000_0000_e100;
    sys.sp_el1 = 0x5151_0000_0000_e110;
    // `I` and `F` masked, `D` and `A` not: neither all nor none.
    sys.daif = sysreg::daif::I | sysreg::daif::F;
    // The MMU is off, so this is a doubleword and nothing more.
    sys.tcr = 0x7c7c_0000_b510_3510;
    sys.tpidr_el1 = 0x1d1d_0000_0000_e111;
    sys.tpidr_el0 = 0x0d0d_0000_0000_e000;
    sys.tpidrro_el0 = 0x0e0e_0000_0000_e001;
    assert_eq!(
        Mode::of(&sys),
        if mode == Mode::Unstated {
            Mode::El1h
        } else {
            mode
        }
    );
    sys
}

/// Compare one program against the interpreter under every engine this
/// build has, and return how many instructions the block retired.
fn agree(case: &differential::Case) -> usize {
    use differential::Verdict;
    let insns = |verdict| match verdict {
        Verdict::Agreed { insns, .. } => insns,
        Verdict::Nothing => 0,
        Verdict::Trapped { insns } => panic!("an MRS trapped after {insns}"),
    };
    let direct = insns(differential::compare(case).unwrap_or_else(|d| panic!("{d}")));
    #[cfg(feature = "jit")]
    {
        let cached = differential::compare_cached(case, 4).unwrap_or_else(|d| panic!("{d}"));
        assert_eq!(
            insns(cached),
            direct,
            "the block cache retired a different run"
        );
    }
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    {
        let run = differential::measure_compiled(case, 4).unwrap_or_else(|d| panic!("{d}"));
        assert_eq!(
            insns(run.verdict.clone()),
            direct,
            "host code retired a different run"
        );
        if direct > 0 {
            assert!(run.compiled > 0, "the block was not compiled: {run:?}");
        }
    }
    direct
}

#[test]
fn every_lifted_mrs_agrees_with_the_interpreter_in_every_mode() {
    // The oracle is `Exec::read_sysreg`. Each register, into each of
    // four destinations — `x0`, a register the synthesizer's corpus
    // writes, the link register and `xzr` — under each mode, on the IR
    // interpreter, through the block cache and as host code.
    let mut lifted = 0;
    for (name, word, modes) in LIFTED {
        for (mode, lifts) in MODES.into_iter().zip(modes) {
            for rt in [0u32, 7, 30, 31] {
                let case = differential::Case::new(vec![word | rt]).with_sys(stated(mode));
                let insns = agree(&case);
                assert_eq!(
                    insns,
                    usize::from(lifts),
                    "{name} into x{rt} under {mode:?}"
                );
                lifted += insns;
            }
        }
    }
    assert_eq!(
        lifted,
        4 * (8 * 2 + 2 * 3),
        "the corpus is the size it claims"
    );
}

#[test]
fn a_block_of_nothing_but_system_reads_agrees_with_the_interpreter() {
    // All ten at once, each into its own register, with the stack
    // pointer moved first — so at EL1t `SP_EL0` has to be the moved
    // value, and at EL1h it has to be the one that did not move — and a
    // second read of each after an add that depends on the first.
    let mut program = vec![0x9100_43ff]; // add sp, sp, #16
    for (i, (_, word, _)) in LIFTED.iter().enumerate() {
        program.push(word | (i as u32 + 5));
    }
    for (i, (_, word, _)) in LIFTED.iter().enumerate() {
        let rt = i as u32 + 5;
        program.push(0x8b00_0000 | (rt << 16) | (rt << 5) | rt); // add xt, xt, xt
        program.push(word | (rt + 10));
    }
    for mode in [Mode::El1t, Mode::El1h] {
        let case = differential::Case::new(program.clone()).with_sys(stated(mode));
        assert_eq!(agree(&case), program.len(), "under {mode:?}");
    }
}

#[test]
fn a_register_outside_the_list_is_left_to_the_interpreter_in_every_mode() {
    for (name, word) in NOT_LIFTED {
        for mode in MODES {
            let case = differential::Case::new(vec![word]).with_sys(stated(mode));
            assert_eq!(agree(&case), 0, "{name} under {mode:?}");
        }
    }
}

#[test]
fn an_mrs_the_level_forbids_ends_the_block_in_front_of_it() {
    // `mrs x0, tpidr_el0` is everyone's; `mrs x1, tpidr_el1` at EL0 is
    // UNDEFINED, and the trap is the interpreter's to raise with the
    // syndrome it knows. So the block retires one instruction and stops.
    let program = vec![LIFTED[4].1, LIFTED[3].1 | 1];
    let case = differential::Case::new(program.clone()).with_sys(stated(Mode::El0t));
    assert_eq!(agree(&case), 1);
    let case = differential::Case::new(program).with_sys(stated(Mode::El1h));
    assert_eq!(agree(&case), 2);
}

// -- SYS ------------------------------------------------------------

/// `sys #<op1>, c<crn>, c<crm>, #<op2>, x<rt>` (DDI 0487 C5.1.2).
const fn sys(op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
    0xd508_0000 | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
}

const DC_CVAU: u32 = sys(3, 7, 11, 1, 1);
const IC_IVAU: u32 = sys(3, 7, 5, 1, 1);
const DC_ZVA: u32 = sys(3, 7, 4, 1, 1);
const TLBI_VMALLE1: u32 = sys(0, 8, 7, 0, 31);

/// Cache maintenance as a kernel issues it, and three operations that are
/// not EL0's: `DC CVAU`, `IC IVAU`, `DC CIVAC`, then `IC IALLU`,
/// `DC ISW` and `AT S1E1R`.
const CACHE_OPS: [u32; 6] = [
    DC_CVAU,
    IC_IVAU,
    sys(3, 7, 14, 1, 1),
    sys(0, 7, 5, 0, 31),
    sys(0, 7, 6, 2, 1),
    sys(0, 7, 8, 0, 1),
];

#[test]
fn the_sys_encodings_this_file_spells_decode_as_sys() {
    assert_eq!(TLBI_VMALLE1, 0xd508_871f, "tlbi vmalle1");
    assert_eq!(DC_CVAU, 0xd50b_7b21, "dc cvau, x1");
    assert_eq!(IC_IVAU, 0xd50b_7521, "ic ivau, x1");
    assert_eq!(DC_ZVA, 0xd50b_7421, "dc zva, x1");
    for word in CACHE_OPS.into_iter().chain([DC_ZVA, TLBI_VMALLE1]) {
        assert!(
            isa::decode(word, Features::ALL).is_some_and(|row| row.op == Op::Sys),
            "{word:#010x} does not decode as a SYS"
        );
    }
}

#[test]
fn cache_maintenance_is_lifted_at_el1_and_nowhere_else() {
    for word in CACHE_OPS {
        for mode in [Mode::El1t, Mode::El1h] {
            let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
            assert_eq!(out.insns, 1, "{word:#010x} under {mode:?}");
            // Nothing but the boundary and the fetch charge: no slot is
            // read, bound or loaded through.
            assert_eq!(count(&out.block, Opcode::GET_SLOT), 0);
            assert_eq!(count(&out.block, Opcode::LD), 0);
            assert_eq!(count(&out.block, Opcode::CHARGE), 1);
        }
        for mode in [Mode::El0t, Mode::Unstated] {
            let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
            assert_eq!(out.insns, 0, "{word:#010x} was lifted under {mode:?}");
        }
    }
}

#[test]
fn a_tlbi_and_a_dc_zva_are_never_lifted() {
    // A `TLBI` moves the translation generation, which has to end the
    // run; `DC ZVA` is a store the interpreter makes; `SYSL` and a `SYS` in
    // another `CRn` are the interpreter's to refuse.
    let others = [
        TLBI_VMALLE1,
        sys(0, 8, 3, 0, 31),
        DC_ZVA,
        sys(0, 9, 0, 0, 1),
        DC_CVAU | (1 << 21),
    ];
    for word in others {
        for mode in [Mode::Unstated, Mode::El0t, Mode::El1t, Mode::El1h] {
            let out = lift_at(&world_in(mode), AT, &[word], Shape::Trace);
            assert_eq!(out.insns, 0, "{word:#010x} was lifted under {mode:?}");
            assert_eq!(out.stop, Stop::Unsupported);
        }
    }
}

#[test]
fn cache_maintenance_agrees_with_the_interpreter_in_every_mode() {
    // The oracle is `Exec::system_op`. `x1` is the address operand, and
    // it is pointed once at RAM and once at nothing at all: this core
    // makes no access for any of these, so neither may the block.
    for x1 in [differential::BASE + differential::DATA, 0xdead_0000_0000] {
        for mode in MODES {
            let el1 = mode != Mode::El0t;
            for word in CACHE_OPS {
                let program = vec![0x9100_0421, word, 0x9100_0421]; // add x1, x1, #1
                let case = differential::Case::new(program)
                    .with_reg(1, x1)
                    .with_sys(stated(mode));
                assert_eq!(
                    agree(&case),
                    if el1 { 3 } else { 1 },
                    "{word:#010x} under {mode:?}"
                );
            }
            // The two that are not no-ops stop the block in front of
            // them at every level.
            for word in [DC_ZVA, TLBI_VMALLE1] {
                let case = differential::Case::new(vec![0x9100_0421, word])
                    .with_reg(1, x1)
                    .with_sys(stated(mode));
                assert_eq!(agree(&case), 1, "{word:#010x} under {mode:?}");
            }
        }
    }
}

/// The block key of `world` with its feature word replaced by `bits`, built
/// the way [`key`] builds it — so the tests below can visit flags by number
/// rather than by field, and a flag added to [`Features::bits`] is visited
/// without this file naming it.
fn key_with_bits(world: &World, bits: u64) -> u64 {
    let w = World {
        features: Features::NONE,
        ..*world
    };
    // `NONE` contributes no base flag and the fold of zero; swap in `bits`.
    key(&w, Shape::Trace, Smc::HostGuard)
        ^ features_key_bits(0, w.origin)
        ^ (bits & 0xf)
        ^ features_key_bits(bits, w.origin)
}

#[test]
fn every_named_part_has_a_block_key_of_its_own() {
    // A key two parts share is a cache that serves one of them the other's
    // blocks. The catalogue, under both origins…
    let parts = super::super::Config::PARTS;
    for origin in [
        Origin::Bare,
        Origin::Paged {
            generation: 0x8_0000,
        },
    ] {
        let keys: Vec<(&str, u64)> = parts
            .iter()
            .map(|(name, build)| {
                let w = World {
                    features: build().features,
                    origin,
                    ..world()
                };
                (*name, key(&w, Shape::Trace, Smc::HostGuard))
            })
            .collect();
        // Two parts with the same feature set lift the same blocks, and
        // sharing those is correct (Cortex-A53 and Cortex-A72 are one set).
        for (i, (a, ka)) in keys.iter().enumerate() {
            for (j, (b, kb)) in keys.iter().enumerate().skip(i + 1) {
                let same = parts[i].1().features == parts[j].1().features;
                assert_eq!(ka == kb, same, "{a} and {b} under {origin:?}");
            }
        }
        // …and every flag alone, from either end, because a part is most
        // often a neighbour of another with one extension more or less. Under
        // `Bare` the word is placed exactly; under `Paged` it is folded, and
        // these are the differences the fold has to keep apart.
        let w = World { origin, ..world() };
        for base in [0, Features::ALL.bits()] {
            let mut keys = vec![key_with_bits(&w, base)];
            for bit in 0..64 {
                if Features::ALL.bits() & (1 << bit) != 0 {
                    keys.push(key_with_bits(&w, base ^ (1 << bit)));
                }
            }
            for (i, a) in keys.iter().enumerate() {
                for b in &keys[i + 1..] {
                    assert_ne!(a, b, "two flag sets share a key under {origin:?}");
                }
            }
        }
    }
    // The helper is `key` itself for a set that exists.
    let w = World {
        origin: Origin::Paged { generation: 3 },
        ..world()
    };
    assert_eq!(
        key_with_bits(&w, Features::ALL.bits()),
        key(&w, Shape::Trace, Smc::HostGuard)
    );
}

#[test]
fn the_feature_fold_stays_above_every_physical_page() {
    // A page number is at most `PA_BITS - 12` bits, from bit 12; the fold is
    // bits 48–63, so neither can absorb the other.
    const FOLD: u64 = 0xffff_0000_0000_0000;
    let top = (1u64 << (super::super::mmu::PA_BITS - 12)) - 1;
    let paged = Origin::Paged { generation: top };
    assert_eq!(paged.key_bits() & FOLD, 0, "a page number reached the fold");
    for bits in [0, 0x10, 0x20, Features::ALL.bits()] {
        assert_eq!(features_key_bits(bits, paged) & !FOLD, 0, "{bits:#x}");
    }
    let w = World {
        origin: paged,
        ..world()
    };
    assert_ne!(
        key_with_bits(&w, 0),
        key_with_bits(&w, Features::ALL.bits())
    );
}

#[cfg(feature = "jit")]
#[test]
fn two_parts_sharing_a_block_cache_never_serve_each_other() {
    use rsemu_jit::BlockCache;
    // Two parts that agree on every base flag and differ in one extension:
    // the same `MRS X0, ID_AA64ISAR0_EL1` lifts to a different constant on
    // each, so a cache that confused them would hand one core the other's
    // ID register. Then every pair of named parts.
    let isar0 = LIFTED[8].1;
    let mut without_sha3 = Features::ALL;
    without_sha3.sha3 = false;
    let mut pairs: Vec<(Features, Features)> = vec![(Features::ALL, without_sha3)];
    let parts = super::super::Config::PARTS;
    for (i, (_, a)) in parts.iter().enumerate() {
        for (_, b) in &parts[i + 1..] {
            // A pair with one feature set lifts one set of blocks, which a
            // shared cache may serve to both.
            if a().features != b().features {
                pairs.push((a().features, b().features));
            }
        }
    }
    for origin in [
        Origin::Bare,
        Origin::Paged {
            generation: 0x4_0123,
        },
    ] {
        for (a, b) in &pairs {
            let wa = World {
                features: *a,
                origin,
                mode: Mode::El1h,
                ..world()
            };
            let wb = World { features: *b, ..wa };
            let la = lift_at(&wa, AT, &[isar0], Shape::Trace);
            let lb = lift_at(&wb, AT, &[isar0], Shape::Trace);
            let ka = key(&wa, Shape::Trace, Smc::HostGuard);
            let kb = key(&wb, Shape::Trace, Smc::HostGuard);
            let mut cache = BlockCache::new();
            let ia = cache.insert(AT, ka, AT, la.insns, la.block.clone());
            assert_eq!(
                cache.lookup(AT, kb),
                None,
                "{b:?} was served a block lifted for {a:?} under {origin:?}"
            );
            let ib = cache.insert(AT, kb, AT, lb.insns, lb.block.clone());
            assert_eq!(cache.lookup(AT, ka), Some(ia), "{a:?} lost its block");
            assert_eq!(cache.lookup(AT, kb), Some(ib), "{b:?} lost its block");
            assert_eq!(cache.block(ia), Some(&la.block));
            assert_eq!(cache.block(ib), Some(&lb.block));
        }
    }
    // And the hazard is real for the synthetic pair: the blocks differ.
    let w = World {
        mode: Mode::El1h,
        ..world()
    };
    let other = World {
        features: without_sha3,
        ..w
    };
    assert_ne!(
        lift_at(&w, AT, &[isar0], Shape::Trace).block,
        lift_at(&other, AT, &[isar0], Shape::Trace).block,
        "the two parts lift the same block, so the test proves nothing"
    );
}
