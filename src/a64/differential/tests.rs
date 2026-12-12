use super::*;
use alloc::vec;

/// `movz x5, #1` — inside the subset, and it retires.
const MOVZ: u32 = 0xd280_0025;
/// `svc #0` — outside it.
const SVC: u32 = 0xd400_0001;

/// Every column [`state`] compares, and a proof that it compares it.
///
/// **A harness's own comparison is the one thing nothing else tests.** A
/// mutation pass over this file found that switching off the flag, stack
/// pointer, tick and memory checks one at a time left every test in the
/// tree passing: the lifter is correct, so no case in a two-thousand-case
/// corpus ever produces a difference in those columns, and a check that is
/// never reached is a check that can be deleted without anyone noticing.
///
/// So the difference is manufactured here. A correct run's state is taken
/// and one column is corrupted, and [`state`] must name that column. It is
/// the cheapest possible test and it is the only thing standing between
/// this harness and quietly comparing nothing.
#[test]
fn every_column_this_harness_compares_is_one_it_would_report() {
    // A program that binds a register, the stack pointer and all four
    // flags, and writes memory, so every column has something in it.
    let case = Case::seeded(vec![
        MOVZ,        // movz x5, #1
        0x9100_43ff, // add  sp, sp, #16
        0xeb06_00bf, // cmp  x5, x6
        0xf900_0045, // str  x5, [x2]
        SVC,
    ]);
    let world = case.world();
    let (space, ram) = machine(&case);
    let program = case.program.clone();
    let mut src = |addr: u64| {
        let off = addr.checked_sub(BASE)? / 4;
        program.get(off as usize).copied()
    };
    let lifted = lift::lift(
        &world,
        BASE,
        &mut src,
        lift::MAX_INSNS,
        case.shape,
        case.smc,
    )
    .expect("this world lifts");
    let mut host = Host::new(&case, space);
    let mut interp = Interp::new();
    interp
        .run(&lifted.block, &mut host)
        .expect("the block runs");
    let retired = interp.boundaries().saturating_sub(1) as usize;

    let (oracle_space, oracle_ram) = machine(&case);
    let cpu = oracle(&case, oracle_space);
    assert!(!step_oracle(&cpu, retired), "the program does not fault");
    let pc = host.slots[PC.0 as usize];
    // The uncorrupted comparison passes, which is what makes each failure
    // below attributable to the one column it corrupts.
    state(&case, &cpu, &host.slots, pc, host.ticks, "control")
        .expect("the harness agrees with itself");
    memory(&case, &oracle_ram, &ram).expect("memory agrees");

    let cases: [(&str, &str); 8] = [
        ("x5", "x5"),
        ("sp", "sp"),
        ("N", "PSTATE.NZCV"),
        ("Z", "PSTATE.NZCV"),
        ("C", "PSTATE.NZCV"),
        ("V", "PSTATE.NZCV"),
        ("pc", "the pc"),
        ("ticks", "the cycle counter"),
    ];
    for (which, expect) in cases {
        let mut slots = host.slots;
        let mut pc = pc;
        let mut ticks = host.ticks;
        match which {
            "x5" => slots[x_slot(5).0 as usize] ^= 1,
            "sp" => slots[SP.0 as usize] ^= 1,
            "N" => slots[lift::N.0 as usize] ^= 1,
            "Z" => slots[lift::Z.0 as usize] ^= 1,
            "C" => slots[lift::C.0 as usize] ^= 1,
            "V" => slots[lift::V.0 as usize] ^= 1,
            "pc" => pc ^= 4,
            _ => ticks ^= 1,
        }
        let err = state(&case, &cpu, &slots, pc, ticks, "under test")
            .expect_err("a corrupted column must be reported");
        assert!(
            err.what.contains(expect),
            "corrupting {which} was reported as `{}`, which does not name {expect}",
            err.what
        );
    }

    // And the same for guest memory, which `state` does not cover.
    let byte = ram.read_u8(DATA).expect("in range");
    ram.write_u8(DATA, byte ^ 0xff).expect("in range");
    let err = memory(&case, &oracle_ram, &ram).expect_err("a byte that differs must be reported");
    assert!(err.what.contains("guest memory"), "{}", err.what);
}

#[test]
fn a_program_of_arithmetic_agrees_with_the_interpreter() {
    let case = Case::new(vec![MOVZ, 0x9100_04a5, 0xd280_0046, SVC]);
    assert_eq!(
        compare(&case).expect("agreement"),
        Verdict::Agreed { insns: 3, ticks: 3 },
        "three instructions, one fetch tick each"
    );
}

#[test]
fn an_instruction_outside_the_subset_is_nothing_to_compare() {
    let case = Case::new(vec![SVC]);
    assert_eq!(compare(&case).expect("no divergence"), Verdict::Nothing);
}

#[test]
fn an_aligned_access_costs_one_tick_and_a_split_one_costs_eight() {
    // `str x5, [x2]` — x2 is aligned, so one bus cycle on top of the fetch.
    let aligned = Case::seeded(vec![0xf900_0045, SVC]);
    assert_eq!(
        compare(&aligned).expect("agreement"),
        Verdict::Agreed { insns: 1, ticks: 2 }
    );
    // `str x5, [x1]` — x1 is deliberately not eight-byte aligned, so the
    // access splits into eight.
    let split = Case::seeded(vec![0xf900_0025, SVC]);
    assert_eq!(
        compare(&split).expect("agreement"),
        Verdict::Agreed { insns: 1, ticks: 9 }
    );
}

#[test]
fn a_core_that_checks_alignment_traps_where_one_that_does_not_splits() {
    let case = Case::seeded(vec![0xf900_0025, SVC]).strict();
    assert_eq!(
        compare(&case).expect("agreement"),
        Verdict::Trapped { insns: 0 }
    );
}

#[test]
fn a_fault_in_the_middle_of_a_block_reports_the_interpreters_exact_state() {
    // Two retiring instructions, then a store through a register holding
    // an address outside the mapping.
    let case = Case::seeded(vec![MOVZ, 0x9100_04a5, 0xf900_00a5, SVC]).with_reg(5, 0);
    assert_eq!(
        compare(&case).expect("agreement"),
        Verdict::Trapped { insns: 2 }
    );
}

#[test]
fn every_flag_a_subtract_writes_is_compared() {
    // `subs x5, x6, x7` over operands that set each flag in turn.
    for (a, b) in [
        (0u64, 0u64),
        (1, 1),
        (0, 1),
        (u64::MAX, 1),
        (1u64 << 63, 1),
        (0x7fff_ffff_ffff_ffff, u64::MAX),
    ] {
        let case = Case::new(vec![0xeb07_00c5, SVC])
            .with_reg(6, a)
            .with_reg(7, b);
        assert!(
            matches!(compare(&case), Ok(Verdict::Agreed { .. })),
            "subs {a:#x}, {b:#x}: {:?}",
            compare(&case)
        );
    }
}

#[test]
fn blr_reads_its_target_before_it_binds_the_link() {
    // `blr x30` is the one encoding that can tell the two orders apart,
    // and a generated corpus reaches it about once in four thousand
    // instructions — which is why it is written out here as well.
    let case = Case::seeded(vec![0xd63f_03c0, SVC]).with_reg(30, BASE + 0x40);
    assert!(
        matches!(compare(&case), Ok(Verdict::Agreed { .. })),
        "{:?}",
        compare(&case)
    );
}

#[test]
fn a_signed_narrow_load_stops_at_thirty_two_bits() {
    // `LDRSB Wt` sign-extends within `Wt` and then zero-extends into `Xt`,
    // where `LDRSB Xt` sign-extends the whole way. The difference is
    // invisible unless the byte has its top bit set, which is why the data
    // window this harness builds is a pattern rather than zeroes.
    for word in [0x39c0_0845u32, 0x3980_0845] {
        let case = Case::seeded(vec![word, SVC]);
        assert!(
            matches!(compare(&case), Ok(Verdict::Agreed { .. })),
            "{word:#010x}: {:?}",
            compare(&case)
        );
    }
}

#[test]
fn a_signed_divide_is_not_an_unsigned_one() {
    // `sdiv x5, x6, x7` over a negative dividend, which is the only shape
    // that separates the two.
    let case = Case::new(vec![0x9ac7_0cc5, SVC])
        .with_reg(6, (-9i64) as u64)
        .with_reg(7, 2);
    assert!(
        matches!(compare(&case), Ok(Verdict::Agreed { .. })),
        "{:?}",
        compare(&case)
    );
}

#[test]
fn a_trace_merges_a_backward_branch_and_still_agrees() {
    // `add x5, x5, #1` then `b .-4`: the trace unrolls to the limit.
    let case = Case::new(vec![0x9100_04a5, 0x17ff_ffff]);
    let verdict = compare(&case).expect("agreement");
    assert_eq!(
        verdict,
        Verdict::Agreed {
            insns: lift::MAX_INSNS,
            ticks: lift::MAX_INSNS as u64,
        }
    );
}

#[test]
fn every_shape_agrees_on_the_same_program() {
    let program = vec![MOVZ, 0x9100_04a5, 0xf940_0046, 0x9100_04c6, SVC];
    for shape in [Shape::BasicBlock, Shape::Extended, Shape::Trace] {
        let case = Case::seeded(program.clone()).with_shape(shape);
        assert!(
            matches!(compare(&case), Ok(Verdict::Agreed { .. })),
            "{shape:?}: {:?}",
            compare(&case)
        );
    }
}

#[test]
fn the_generator_only_ever_produces_words_in_the_subset_or_rejected_ones() {
    // Not a claim about validity — some forms are deliberately
    // `UNDEFINED`. The claim is that nothing it produces makes the harness
    // itself fail, which is what a fuzz target depends on.
    let mut agreed = 0usize;
    let mut trapped = 0usize;
    let mut nothing = 0usize;
    for i in 0..2000u32 {
        let word = synthesize(i, i.wrapping_mul(2_654_435_761));
        let case = Case::seeded(vec![word, SVC]);
        match compare(&case).expect("no divergence") {
            Verdict::Agreed { .. } => agreed += 1,
            Verdict::Trapped { .. } => trapped += 1,
            Verdict::Nothing => nothing += 1,
        }
    }
    assert!(
        agreed > 500,
        "agreed {agreed} trapped {trapped} nothing {nothing}"
    );
}

/// Pointer authentication is not in the lifted subset: every row of it ends
/// the block in front of itself, so as a first instruction there is nothing
/// to compare — and none of them makes the harness itself fail.
#[test]
fn every_pointer_authentication_row_is_left_to_the_interpreter() {
    use super::super::isa::{Feat, TABLE};
    let rows: Vec<_> = TABLE.iter().filter(|r| r.feat == Feat::PAuth).collect();
    assert_eq!(rows.len(), 46, "every PAuth row is asked about");
    for row in rows {
        let case = Case::seeded(vec![row.bits, SVC]).with_config(Config::max());
        assert_eq!(
            compare(&case).expect("no divergence"),
            Verdict::Nothing,
            "{:?}",
            row.op
        );
    }
}

/// The long and saturating multiplies by element touch the SIMD&FP register
/// file, which the lifter leaves to the interpreter whole (`isa::Feat::
/// is_simd_fp`). Every row ends the block in front of itself — as a first
/// instruction there is nothing to compare, and in the middle of a block the
/// prefix is compared and the row is not swallowed.
#[test]
fn every_by_element_multiply_row_is_left_to_the_interpreter() {
    use super::super::isa::{Fmt, Op, TABLE};
    let rows: Vec<_> = TABLE
        .iter()
        .filter(|r| {
            matches!(
                r.fmt,
                Fmt::VecByElem
                    | Fmt::VecByElemLong
                    | Fmt::SimdScalarByElem
                    | Fmt::SimdScalarByElemLong
            ) && !matches!(r.op, Op::FmulElem | Op::FmlaElem | Op::FmlsElem | Op::FmulxElem)
                // FEAT_RDM's by-element rows share these formats and are
                // asked about by `every_extension_row_is_left_to_the_interpreter`.
                && !r.is_extension()
        })
        .collect();
    assert_eq!(
        rows.len(),
        19,
        "every integer by-element row is asked about"
    );
    for row in rows {
        // `size == 0b01`, so every row is an allocated encoding.
        let word = row.bits | (1 << 22);
        let alone = Case::seeded(vec![word, SVC]);
        assert_eq!(
            compare(&alone).expect("no divergence"),
            Verdict::Nothing,
            "{:?}",
            row.op
        );
        let prefixed = Case::new(vec![MOVZ, 0x9100_04a5, word, 0x9100_04a5, SVC]);
        assert_eq!(
            compare(&prefixed).expect("agreement"),
            Verdict::Agreed { insns: 2, ticks: 2 },
            "{:?}",
            row.op
        );
    }
}

/// `SCTLR_EL1.SA` makes every lifted SP-based access test `SP[3:0]` and
/// leave in front of itself when it is misaligned, so the interpreter raises
/// the fault: the prefix agrees, and nothing of the access happened. With
/// `SP` aligned the access stays in the block.
#[test]
fn a_misaligned_sp_leaves_the_block_in_front_of_the_access() {
    use super::super::sysreg::{SysRegs, sctlr};
    // `ldr x6, [sp]`, `str x5, [sp, #-16]!`.
    let program = vec![MOVZ, 0xf940_03e6, 0xf81f_0fe5, SVC];
    let mut sys = SysRegs::new();
    sys.spsel = true;
    sys.sctlr |= sctlr::SA;
    let case = |sp: u64| {
        let mut c = Case::seeded(program.clone()).with_sys(sys.clone());
        c.sp = sp;
        c
    };
    assert_eq!(
        compare(&case(BASE + STACK + 8)).expect("agreement"),
        Verdict::Agreed { insns: 1, ticks: 1 },
        "only the MOVZ retired"
    );
    assert_eq!(
        compare(&case(BASE + STACK)).expect("agreement"),
        Verdict::Agreed { insns: 3, ticks: 5 },
        "three fetches, a load and a store"
    );
    // And with the check off, the misaligned SP is just an address.
    let mut off = case(BASE + STACK + 8);
    off.sys = Some(SysRegs {
        sctlr: 0,
        ..sys.clone()
    });
    assert_eq!(
        compare(&off).expect("agreement"),
        Verdict::Agreed { insns: 3, ticks: 5 }
    );
}

/// In the middle of a block, the prefix before it is lifted and compared —
/// and on a part *without* the feature the `HINT`-space forms are the `NOP`s
/// the interpreter retires them as, and lift as such.
#[test]
fn a_pointer_authentication_hint_ends_the_block_only_where_it_is_one() {
    const PACIASP: u32 = 0xd503_233f;
    let program = vec![MOVZ, 0x9100_04a5, PACIASP, 0x9100_04a5, SVC];
    let with = Case::new(program.clone()).with_config(Config::max());
    assert_eq!(
        compare(&with).expect("agreement"),
        Verdict::Agreed { insns: 2, ticks: 2 }
    );
    let without = Case::new(program).with_config(Config::cortex_a53());
    assert_eq!(
        compare(&without).expect("agreement"),
        Verdict::Agreed { insns: 4, ticks: 4 }
    );
}

/// The Armv8.x extensions are not in the lifted subset either: every row
/// ends the block in front of itself, on a part with the feature (where the
/// interpreter executes it) and on one without (where it is `UNDEFINED`).
#[test]
fn every_extension_row_is_left_to_the_interpreter() {
    use super::super::isa::TABLE;
    let rows: Vec<_> = TABLE.iter().filter(|r| r.is_extension()).collect();
    assert!(!rows.is_empty());
    for row in rows {
        for cfg in [Config::max(), Config::cortex_a53()] {
            let case = Case::seeded(vec![row.bits, SVC]).with_config(cfg);
            assert_eq!(
                compare(&case).expect("no divergence"),
                Verdict::Nothing,
                "{:?}",
                row.op
            );
        }
        // And in the middle of a block, the prefix before it is lifted and
        // agrees.
        let case = Case::new(vec![MOVZ, 0x9100_04a5, row.bits, 0x9100_04a5, SVC])
            .with_config(Config::max());
        assert_eq!(
            compare(&case).expect("agreement"),
            Verdict::Agreed { insns: 2, ticks: 2 },
            "{:?}",
            row.op
        );
    }
}

#[cfg(feature = "jit")]
mod cached {
    use super::*;

    #[test]
    fn the_same_program_agrees_through_the_block_cache() {
        let case = Case::seeded(vec![MOVZ, 0x9100_04a5, 0xf940_0046, SVC]);
        assert!(matches!(
            compare_cached(&case, 8).expect("agreement"),
            Verdict::Agreed { .. }
        ));
    }

    #[test]
    fn a_loop_chains_rather_than_looking_every_block_up() {
        // `add x5, x5, #1`, `str x5, [x4]`, `b .-8`: a three-instruction
        // loop whose scratch word is in the data window, so the store
        // never lands in the code page.
        let case = Case::seeded(vec![0x9100_04a5, 0xf900_0085, 0x17ff_fffe]);
        let run = measure_cached(&case, 32).expect("agreement");
        assert!(run.blocks > 8, "{run:?}");
        assert!(run.chained > 0, "the exit was never patched: {run:?}");
        // Three translations, and the three are the whole loop entered at
        // each of its instructions: the store no longer cuts the block, so
        // a trace unrolls the three-instruction body to the sixty-four
        // instruction limit and 64 is not a multiple of 3, so where one
        // block ends is where the next one starts. All three are then
        // served from the cache for the rest of the run, which is what
        // `chained` says.
        assert_eq!(run.translated, 3, "three entries, served over and over");
        // The control, so what the policy bought is a difference rather
        // than a number: the same loop, the same block budget, under the
        // policy this replaced. Two translations there and a block per
        // store — which is the 6.44 guest instructions per block a real
        // boot measured, in miniature.
        let ended = measure_cached(&case.clone().with_smc(Smc::EndBlock), 32).expect("agreement");
        assert_eq!(ended.translated, 2, "the policy this replaced cut the loop");
        assert!(
            run.insns_retired > 8 * ended.insns_retired,
            "the same block budget has to retire far more guest work under \
                 the guard: {run:?} against {ended:?}"
        );
    }

    #[test]
    fn a_store_into_the_code_page_leaves_the_block_where_the_interpreter_is() {
        // `str x5, [x2]` over the two instructions that follow it, then
        // those instructions. The eight bytes the store lands on are words
        // 2 and 3 of this very program, so a block that ran on would
        // execute the `add`s it lifted while the interpreter fetched the
        // `2` the store left and took an `UNDEFINED` exception. Under
        // `Smc::EndBlock` the block ended at the store and the question
        // never arose; under the default it is `Host::spent` that has to
        // stop the block, and `compare` steps the oracle exactly as far as
        // the block got. A block that ran on would execute the *old*
        // words and this would report a divergence.
        let case = Case::seeded(vec![
            0xd280_0045, // movz x5, #2
            0xf900_0045, // str  x5, [x2]   ; x2 points into the code page
            0x9100_04a5, // add  x5, x5, #1
            0x9100_04a5, // add  x5, x5, #1
            SVC,
        ])
        .with_reg(2, BASE + 8);
        let verdict = compare(&case).expect("the guard keeps the two together");
        let Verdict::Agreed { insns, .. } = verdict else {
            panic!("expected agreement, got {verdict:?}");
        };
        assert_eq!(
            insns, 2,
            "the block has to stop at the boundary after the store, not run on"
        );
        // The control: the policy this replaced ends the block at the
        // store on its own, and reaches the same place.
        let ended = compare(&case.clone().with_smc(Smc::EndBlock))
            .expect("the policy this replaced also agrees");
        assert!(
            matches!(ended, Verdict::Agreed { insns: 2, .. }),
            "{ended:?}"
        );
    }

    #[test]
    fn a_store_into_a_running_blocks_own_page_invalidates_it() {
        // `str x5, [x2]` where x2 points at the code page: the block the
        // store is in is thrown away, so the next pass re-lifts.
        let case = Case::seeded(vec![0xf900_0045, 0xd503_201f, SVC]).with_reg(2, BASE + 0x40);
        let run = measure_cached(&case, 8).expect("agreement");
        assert!(
            run.smc > 0,
            "the store did not invalidate anything: {run:?}"
        );
    }
}
