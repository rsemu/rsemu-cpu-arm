use super::*;

#[track_caller]
fn agreed(case: &Case) -> Verdict {
    match compare(case) {
        Ok(v) => v,
        Err(d) => panic!("{d}"),
    }
}

/// A program of `body`, after the scaffold, ending in `B .`.
fn directed(name: &str, body: &[u16], slices: &[u64]) -> Case {
    let mut a = scaffold();
    a.mov32(PTR_A, DATA_BASE + 0x4000)
        .mov32(PTR_B, DATA_BASE + 0x8000);
    for &h in body {
        a.h(h);
    }
    a.spin();
    Case {
        name: name.into(),
        code: a.bytes(),
        data: (0..DATA_SIZE).map(|i| (i * 7 + 3) as u8).collect(),
        part: Config::CORTEX_M4,
        idle_skip: false,
        slices: slices.to_vec(),
        total: 5_000,
        fence: None,
    }
}

#[test]
fn the_scaffold_assembles_what_it_says() {
    let a = scaffold();
    let at = |addr: u32| a.halves[(addr / 2) as usize];
    assert!(matches!(
        decode(at(FAULT_HANDLER), 0),
        Insn::LoadStore { load: true, .. }
    ));
    assert!(matches!(
        decode(at(FAULT_HANDLER + 18), 0),
        Insn::Bx { rm: 14 }
    ));
    assert!(matches!(
        decode(at(TICK_HANDLER), at(TICK_HANDLER + 2)),
        Insn::MovImm16 { rd: 0, .. }
    ));
}

#[test]
fn straight_line_arithmetic_agrees_at_every_budget() {
    // movs r0,#5; adds r0,#3; lsls r1,r0,#4; subs r2,r1,r0; muls r2,r1;
    // eors r0,r2; rsbs r3,r0,#0; adcs r3,r1; sbcs r3,r2; rors r3,r0
    let body = [
        0x2005, 0x3003, 0x0101, 0x1a0a, 0x434a, 0x4050, 0x4243, 0x414b, 0x4193, 0x41c3,
    ];
    for slices in [&[1u64][..], &[2, 3], &[7], &[100]] {
        agreed(&directed("arithmetic", &body, slices));
    }
}

#[test]
fn loads_stores_and_multiple_transfers_agree() {
    let body = [
        0x6830, // ldr r0, [r6]
        0x6871, // ldr r1, [r6, #4]
        0x8932, // ldrh r2, [r6, #8]
        0x56b3, // ldrsb r3, [r6, r2]... (register offset)
        0x6038, // str r0, [r7]
        0xc70f, // stmia r7!, {r0-r3}
        0xb40f, // push {r0-r3}
        0xbc0f, // pop {r0-r3}
        0xe8b6, 0x000f, // ldmia.w r6!, {r0-r3}
        0xe9d6, 0x0102, // ldrd r0, r1, [r6, #8]
        0xf856, 0x0f04, // ldr.w r0, [r6, #4]!
    ];
    for slices in [&[1u64][..], &[5], &[1000]] {
        agreed(&directed("memory", &body, slices));
    }
}

#[test]
fn it_blocks_select_and_skip_exactly() {
    let body = [
        0x2800, // cmp r0, #0
        0xbf0c, // ite eq
        0x2101, // moveq r1, #1
        0x2102, // movne r1, #2
        0x2901, // cmp r1, #1
        0xbf1e, // ittt ne
        0x6832, // ldrne r2, [r6]
        0x3201, // addne r2, #1
        0x6032, // strne r2, [r6]
        0x4288, // cmp r0, r1
        0xbfb8, // it lt
        0x4608, // movlt r0, r1
    ];
    for slices in [&[1u64][..], &[2], &[3], &[1000]] {
        agreed(&directed("it", &body, slices));
    }
}

#[test]
fn a_fault_in_a_block_is_taken_where_the_interpreter_takes_it() {
    // Through a pointer to nothing: a precise BusFault, escalated, which
    // the handler steps over. Then an LDM that faults on its third word:
    // the first two registers keep what they loaded and the base is put
    // back (DDI 0403E.b B1.5.10).
    let mut body = Vec::new();
    let mut a = Asm::default();
    a.mov32(5, 0x4000_0000);
    body.extend_from_slice(&a.halves);
    body.extend_from_slice(&[
        0x6828, // ldr r0, [r5]
        0x3001, // adds r0, #1
    ]);
    let mut a = Asm::default();
    a.mov32(5, DATA_BASE + DATA_SIZE as u32 - 8);
    body.extend_from_slice(&a.halves);
    body.extend_from_slice(&[
        0xcd07, // ldmia r5!, {r0-r2}
        0x3001, // adds r0, #1
    ]);
    for slices in [&[1u64][..], &[3], &[50], &[1000]] {
        agreed(&directed("faults", &body, slices));
    }
}

/// `body` as halfwords, from an assembler.
fn halves(build: impl FnOnce(&mut Asm)) -> Vec<u16> {
    let mut a = Asm::default();
    build(&mut a);
    a.halves
}

#[test]
fn the_mpu_on_admits_its_pages_and_faults_where_it_says() {
    // PMSAv7 (DDI 0403E.b B3.5): code and data full access, and four
    // kilobytes at PTR_B no access at all; PRIVDEFENA, then the barriers
    // the architecture asks for. The load through PTR_B is a MemManage,
    // escalated, stepped over; everything around it runs in blocks the
    // engine admitted against the MPU.
    let body = halves(|a| {
        a.mov32(0, 0xe000_ed94);
        for (n, base, rasr) in [
            (0, 0x0000_0000, 0x0300_001f),
            (1, DATA_BASE, 0x0300_001f),
            (2, DATA_BASE + 0x8000, 0x0000_0017),
        ] {
            a.mov32(1, n)
                .str_imm(1, 0, 4)
                .mov32(1, base)
                .str_imm(1, 0, 8)
                .mov32(1, rasr)
                .str_imm(1, 0, 12);
        }
        a.mov32(1, 5).str_imm(1, 0, 0);
        a.w(0xf3bf, 0x8f4f).w(0xf3bf, 0x8f6f); // dsb; isb
        a.h(0x6832) // ldr r2, [r6]
            .h(0x683b) // ldr r3, [r7]: no access
            .h(0x3201) // adds r2, #1
            .h(0x6032); // str r2, [r6]
    });
    for slices in [&[1u64][..], &[9], &[1000]] {
        agreed(&directed("mpu", &body, slices));
    }
}

#[test]
fn plain_memory_under_a_changing_mpu_and_privilege_agrees() {
    // Generated code serves plain RAM with the MPU on, from a table
    // filled only with pages the MPU allows whole and tagged by
    // privilege. A loop that loads and stores through a page whose
    // region it rewrites every round — privileged-only, unprivileged
    // read-only, read-only for all, the region off, and sub-regions that
    // split the page — with no barrier, so the access right after the
    // change is in the same block; and an `SVC` every round whose
    // handler flips `CONTROL.nPRIV`, so the loop runs privileged and
    // not by turns (an unprivileged store to the MPU is a BusFault the
    // scaffold steps over, so the region is rewritten every other round
    // and the table pairs up with each privilege). SysTick interrupts
    // the loop at every point of it for some reloads.
    const SVC_HANDLER: u32 = 0x700;
    const TABLE: u32 = DATA_BASE + 0x100;
    let table = [
        0x0100_0017u32,
        0x0200_0017,
        0x0600_0017,
        0x0000_0016,
        0x0000_0219,
    ];
    let mut inlined = 0;
    for reload in [0u32, 7, 23, 61, 400] {
        let mut a = scaffold();
        if reload != 0 {
            a.mov32(0, 0xe000_e010)
                .mov32(1, reload)
                .str_imm(1, 0, 4)
                .mov32(1, 0)
                .str_imm(1, 0, 8)
                .mov32(1, 7)
                .str_imm(1, 0, 0);
        }
        a.mov32(3, TABLE);
        for (k, &rasr) in table.iter().enumerate() {
            a.mov32(1, rasr).str_imm(1, 3, 4 * k as u32);
        }
        a.mov32(0, 0xe000_ed94);
        for (n, base, rasr) in [
            (0, 0x0000_0000, 0x0300_001f),
            (1, DATA_BASE, 0x0300_001f),
            (2, DATA_BASE + 0x4000, 0x0300_0017),
        ] {
            a.mov32(1, n)
                .str_imm(1, 0, 4)
                .mov32(1, base)
                .str_imm(1, 0, 8)
                .mov32(1, rasr)
                .str_imm(1, 0, 12);
        }
        a.mov32(1, 5).str_imm(1, 0, 0);
        a.mov32(4, 0)
            .mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        let head = a.here(CODE_BASE);
        a.h(0x6832) // ldr r2, [r6]
            .h(0x3201) // adds r2, #1
            .h(0x6032) // str r2, [r6]
            .w(0xf8d6, 0x2400) // ldr.w r2, [r6, #0x400]
            .h(0x603a) // str r2, [r7]
            .h(0x3404) // adds r4, #4
            .h(0x2c14) // cmp r4, #20
            .h(0xbf28) // it hs
            .h(0x2400) // movhs r4, #0
            .h(0x5919) // ldr r1, [r3, r4]
            .h(0x60c1) // str r1, [r0, #12]: MPU_RASR
            .h(0x6832) // ldr r2, [r6]
            .h(0x6072) // str r2, [r6, #4]
            .h(0xdf00); // svc #0
        let from = a.here(CODE_BASE) + 4;
        a.h(0xe000 | ((head.wrapping_sub(from) >> 1) & 0x7ff) as u16);
        while a.here(CODE_BASE) < SVC_HANDLER {
            a.spin();
        }
        a.w(0xf3ef, 0x8014) // mrs r0, control
            .h(0x2101) // movs r1, #1
            .h(0x4048) // eors r0, r1
            .w(0xf380, 0x8814) // msr control, r0
            .h(0x4770); // bx lr
        // The SVCall vector.
        a.halves[22] = (SVC_HANDLER | 1) as u16;
        a.halves[23] = 0;
        let case = Case {
            name: format!("mpu churn systick {reload}"),
            code: a.bytes(),
            data: (0..DATA_SIZE).map(|i| (i * 7 + 3) as u8).collect(),
            part: Config::CORTEX_M4,
            idle_skip: false,
            slices: vec![1000, 37, 1, 4000],
            total: 30_000,
            fence: None,
        };
        inlined += agreed(&case).inlined;
        if reload == 23 {
            every_budget(&case, 40);
        }
    }
    #[cfg(all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"))]
    assert!(inlined > 0, "generated code served nothing with the MPU on");
    let _ = inlined;
}

#[test]
fn a_bit_band_store_and_load_agree() {
    // The alias of bit 2 of the word at PTR_A (DDI 0403E.b B3.1).
    let body = halves(|a| {
        a.mov32(5, 0x2200_0000 + 0x4000 * 32);
        a.h(0x2101) // movs r1, #1
            .h(0x60a9) // str r1, [r5, #8]
            .h(0x68aa) // ldr r2, [r5, #8]
            .h(0x6833); // ldr r3, [r6]
    });
    for slices in [&[1u64][..], &[4], &[1000]] {
        agreed(&directed("bit-band", &body, slices));
    }
}

#[test]
fn a_store_that_pends_an_exception_ends_its_block_there() {
    // `ICSR.PENDSVSET` (DDI 0403E.b B3.2.4): PendSV is taken at the next
    // boundary, mid-block, and the scaffold's handler steps over one
    // instruction — so where it is taken shows in r2.
    let body = halves(|a| {
        a.mov32(0, 0xe000_ed04).mov32(1, 1 << 28);
        a.h(0x6001) // str r1, [r0]
            .h(0x3201)
            .h(0x3201)
            .h(0x3201)
            .h(0x3201); // adds r2, #1 four times
    });
    for slices in [&[1u64][..], &[5], &[1000]] {
        agreed(&directed("pendsv", &body, slices));
    }
}

#[test]
fn every_pc_writing_load_agrees() {
    // BLX to a function that pushes LR and returns with `POP {pc}`; BLX
    // to one that dispatches through TBB and returns with `BX LR`; and
    // an `LDR pc` through memory.
    let mut a = scaffold();
    a.mov32(PTR_A, DATA_BASE + 0x4000);
    a.mov32(4, 0x801)
        .h(0x47a0) // blx r4
        .h(0x3001) // adds r0, #1
        .h(0x2101) // movs r1, #1
        .mov32(4, 0x841)
        .h(0x47a0) // blx r4
        .h(0x3002) // adds r0, #2
        .mov32(1, 0x861)
        .h(0x6031) // str r1, [r6]
        .w(0xf8d6, 0xf000); // ldr.w pc, [r6]
    while a.here(CODE_BASE) < 0x800 {
        a.spin();
    }
    a.h(0xb510).h(0x3005).h(0xbd10); // push {r4, lr}; adds r0, #5; pop {r4, pc}
    while a.here(CODE_BASE) < 0x840 {
        a.spin();
    }
    a.w(0xe8df, 0xf001) // tbb [pc, r1]
        .h(0x0202) // the table: both entries two halfwords on
        .h(0xbf00)
        .h(0x3007) // adds r0, #7
        .h(0x4770); // bx lr
    while a.here(CODE_BASE) < 0x860 {
        a.spin();
    }
    a.h(0x3009).spin(); // adds r0, #9; b .
    let case = Case {
        name: "pc-writes".into(),
        code: a.bytes(),
        data: vec![0; DATA_SIZE as usize],
        part: Config::CORTEX_M4,
        idle_skip: false,
        slices: vec![1],
        total: 400,
        fence: None,
    };
    for slices in [&[1u64][..], &[2], &[7], &[1000]] {
        agreed(&Case {
            slices: slices.to_vec(),
            ..case.clone()
        });
    }
    let r = rig(&case, Engine::Jit);
    r.cpu.run(400);
    assert_eq!(
        r.cpu.reg(0),
        5 + 1 + 7 + 2 + 9,
        "the program took every path"
    );
}

/// How a [`looped`] program sets the core up before its loop.
#[derive(Clone, Copy, Default)]
struct Setup {
    /// `SYST_RVR`, with SysTick enabled and interrupting; none for zero.
    reload: u32,
    /// Whether SysTick interrupts when it wraps (`TICKINT`).
    tickint: bool,
    /// `DEMCR.TRCENA` and `DWT_CTRL.CYCCNTENA`.
    cyccnt: bool,
    /// `CCR`.
    ccr: u32,
    /// `r5`, which the loops read the System Control Space through.
    r5: u32,
}

/// A program that sets the core up as `setup` says, then runs `body`
/// closed by a backward `B` forever. `extra` is placed after the loop
/// for `body` to call into (it is assembled at `CALLEES`).
fn looped(name: &str, setup: Setup, body: &[u16], extra: &[u16]) -> Case {
    let mut a = scaffold();
    a.mov32(0, 0xe000_ed14).mov32(1, setup.ccr).str_imm(1, 0, 0);
    if setup.cyccnt {
        a.mov32(0, 0xe000_edfc)
            .mov32(1, 1 << 24)
            .str_imm(1, 0, 0)
            .mov32(0, 0xe000_1000)
            .mov32(1, 1)
            .str_imm(1, 0, 0);
    }
    if setup.reload != 0 {
        a.mov32(0, 0xe000_e010)
            .mov32(1, setup.reload)
            .str_imm(1, 0, 4)
            .mov32(1, 0)
            .str_imm(1, 0, 8)
            .mov32(1, if setup.tickint { 7 } else { 5 })
            .str_imm(1, 0, 0);
    }
    a.mov32(0, 0x1234_5678)
        .mov32(1, 3)
        .mov32(2, 0x8000_0001)
        .mov32(3, 77)
        .mov32(4, 0x00ff_00ff)
        .mov32(5, setup.r5)
        .mov32(PTR_A, DATA_BASE + 0x4000)
        .mov32(PTR_B, DATA_BASE + 0x8000);
    let head = a.here(CODE_BASE);
    for &h in body {
        a.h(h);
    }
    let from = a.here(CODE_BASE) + 4;
    a.h(0xe000 | ((head.wrapping_sub(from) >> 1) & 0x7ff) as u16);
    assert!(
        a.here(CODE_BASE) <= CALLEES,
        "the loop overruns its callees"
    );
    while a.here(CODE_BASE) < CALLEES {
        a.spin();
    }
    for &h in extra {
        a.h(h);
    }
    Case {
        name: name.into(),
        code: a.bytes(),
        data: (0..DATA_SIZE).map(|i| (i * 7 + 3) as u8).collect(),
        part: Config::CORTEX_M4,
        idle_skip: false,
        slices: vec![1000],
        total: 3_000,
        fence: None,
    }
}

/// Where [`looped`] puts what its loop calls.
const CALLEES: u32 = 0x600;

/// `BL` from the instruction at `from` to `to`, as two halfwords
/// (DDI 0403E.b A7.7.18, encoding T1).
fn bl(from: u32, to: u32) -> [u16; 2] {
    let off = to.wrapping_sub(from + 4);
    let s = (off >> 24) & 1;
    let i1 = (off >> 23) & 1;
    let i2 = (off >> 22) & 1;
    let j1 = (!(i1 ^ s)) & 1;
    let j2 = (!(i2 ^ s)) & 1;
    [
        (0xf000 | (s << 10) | ((off >> 12) & 0x3ff)) as u16,
        (0xd000 | (j1 << 13) | (j2 << 11) | ((off >> 1) & 0x7ff)) as u16,
    ]
}

/// Thirty data-processing instructions with no access among them, so
/// that one block runs all of them between two host boundaries.
fn alu_run() -> Vec<u16> {
    let ops = [
        0x3001, // adds r0, #1
        0x1809, // adds r1, r1, r0
        0x404a, // eors r2, r1
        0x00c3, // lsls r3, r0, #3
        0x1a8c, // subs r4, r1, r2
        0x431c, // orrs r4, r3
    ];
    (0..30).map(|i| ops[i % ops.len()]).collect()
}

/// Every budget from one cycle to `n`, so that some budget ends at
/// every boundary of a block.
fn every_budget(case: &Case, n: u64) {
    for slice in 1..=n {
        agreed(&Case {
            slices: vec![slice, 3 * slice + 1],
            total: 400,
            ..case.clone()
        });
    }
}

#[test]
fn a_long_block_takes_its_interrupt_at_the_interpreter_s_instruction() {
    // SysTick wrapping every `reload` cycles against a 33-cycle loop:
    // over the reloads drawn, the exception becomes pending at the end of
    // every instruction in the block, some of them at the first cycle of
    // a run the host would have taken whole. Idle tracking off and on,
    // and with TICKINT clear the wrap only counts.
    let mut batched = 0;
    for reload in (1..=70).chain([97, 250, 1000]) {
        for (idle_skip, tickint) in [(false, true), (true, true), (false, false)] {
            let case = Case {
                idle_skip,
                slices: vec![1000, 37, 1],
                ..looped(
                    &format!("systick {reload} idle {idle_skip} tickint {tickint}"),
                    Setup {
                        reload,
                        tickint,
                        ..Setup::default()
                    },
                    &alu_run(),
                    &[],
                )
            };
            batched += agreed(&case).batched;
        }
    }
    // Only a host backend hands a run over whole: the portable engine's
    // `ir::Interp` replays every boundary, so without one there is
    // nothing to count and the agreement above is the whole test.
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    assert!(batched > 0, "no run was taken whole");
    let _ = batched;
}

/// Wherever this build has a host backend — aarch64 macOS as much as the
/// two Linux hosts — a machine file's `engine = "jit-host"` resolves to
/// it, and the subject the lockstep compares really runs native blocks
/// rather than quietly falling back to the portable engine (a code
/// buffer the host refused to map, say `MAP_JIT` without the
/// entitlement, would do exactly that and still agree). Everywhere else
/// the request resolves to the interpreter and nothing runs as host code.
#[test]
fn the_host_backend_is_the_engine_in_use() {
    let host = cfg!(any(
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
    ));
    let want = if host {
        Engine::JitHost
    } else {
        Engine::Interp
    };
    assert_eq!(Engine::JitHost.effective(), want);
    let v = agreed(&looped("host engine", Setup::default(), &alu_run(), &[]));
    assert_eq!(v.compiled > 0, host, "host code run by jit-host: {v:?}");
}

#[test]
fn a_long_block_stops_at_every_budget() {
    let case = looped(
        "budgets",
        Setup {
            reload: 41,
            tickint: true,
            cyccnt: true,
            ..Setup::default()
        },
        &alu_run(),
        &[],
    );
    every_budget(&case, 80);
    every_budget(
        &Case {
            idle_skip: true,
            ..case
        },
        40,
    );
}

#[test]
fn the_cycle_counter_and_systick_read_mid_block_agree() {
    // `DWT_CYCCNT` and `SYST_CVR` read and stored in the middle of a run
    // of arithmetic: the counters a batched epilogue advances, observed
    // at the one point a block can observe them.
    let mut body = alu_run();
    body.truncate(12);
    body.extend_from_slice(&[
        0x682b, // ldr r3, [r5]
        0x6033, // str r3, [r6]
    ]);
    body.extend(alu_run().into_iter().take(10));
    body.extend_from_slice(&[
        0x682b, // ldr r3, [r5]
        0x607b, // str r3, [r7, #4]
    ]);
    let mut batched = 0;
    for (r5, reload) in [(0xe000_1004, 0), (0xe000_1004, 53), (0xe000_e018, 53)] {
        for idle_skip in [false, true] {
            let case = Case {
                idle_skip,
                slices: vec![1000, 29, 3],
                ..looped(
                    "counters",
                    Setup {
                        reload,
                        tickint: true,
                        cyccnt: true,
                        r5,
                        ..Setup::default()
                    },
                    &body,
                    &[],
                )
            };
            batched += agreed(&case).batched;
            every_budget(&case, 30);
        }
    }
    // Only a host backend hands a run over whole: the portable engine's
    // `ir::Interp` replays every boundary, so without one there is
    // nothing to count and the agreement above is the whole test.
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    assert!(batched > 0, "no run was taken whole");
    let _ = batched;
}

#[test]
fn a_loop_that_goes_back_to_itself_agrees_round_by_round() {
    // A loop of nothing but arithmetic and its backward `B`, which a host
    // backend may go round without a call (`FastMem::links`): owing each
    // round's run and its chain step, and paying them when the link is
    // not taken. Rounds of every short length; SysTick reloads that put
    // its pend at the end of every instruction of a round, interrupting
    // and not, with DWT_CYCCNT counting; idle tracking off and on; and
    // every budget to 60, so that a budget, a pend or the chain's block
    // count ends a run of rounds at every point of one.
    let mut linked = 0;
    for len in [1usize, 2, 5, 11] {
        let body: Vec<u16> = alu_run().into_iter().take(len).collect();
        for reload in [0u32, 3, 7, 13, 29, 64, 1000] {
            for (idle_skip, tickint) in [(false, true), (true, true), (false, false)] {
                let case = Case {
                    idle_skip,
                    slices: vec![1000, 37, 1, 4000],
                    total: 12_000,
                    ..looped(
                        &format!("self {len} systick {reload} idle {idle_skip} {tickint}"),
                        Setup {
                            reload,
                            tickint,
                            cyccnt: true,
                            ..Setup::default()
                        },
                        &body,
                        &[],
                    )
                };
                linked += agreed(&case).self_linked;
                if reload == 13 || reload == 0 {
                    every_budget(&case, 60);
                }
            }
        }
    }
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    assert!(linked > 0, "no block went back to itself without a call");
    let _ = linked;
}

#[test]
fn a_loop_with_a_conditional_back_edge_agrees_round_by_round() {
    // `movs r5, #n; inner: <alu>; subs r5, #1; bne inner`, closed by
    // the backward `B` to the `movs`: the inner block's back edge is a
    // `brcond` whose taken side is the `goto_tb` to its own entry, which
    // a host backend goes round without a call, with the branch's flush
    // moved onto both of its edges. Inner trip counts that leave the
    // loop on its first round and after many; SysTick reloads that pend
    // at every instruction of a round, so interrupts arrive at the back
    // edge and in the fall-through, interrupting and not, with
    // DWT_CYCCNT counting; idle tracking off and on; every budget to 60
    // for some of them.
    let mut linked = 0;
    for len in [1usize, 3, 7] {
        for trips in [1u16, 2, 9, 200] {
            let mut body: Vec<u16> = alloc::vec![0x2500 | trips.min(255)];
            body.extend(alu_run().into_iter().take(len));
            body.push(0x3d01); // subs r5, #1
            // bne inner: `inner` is the second halfword of the body.
            let back = -((body.len() as i32) + 1);
            body.push(0xd100 | (back as u16 & 0xff));
            for reload in [0u32, 5, 13, 64, 1000] {
                for (idle_skip, tickint) in [(false, true), (true, true), (false, false)] {
                    let case = Case {
                        idle_skip,
                        slices: vec![1000, 37, 1, 4000],
                        total: 12_000,
                        ..looped(
                            &format!(
                                "cond {len} trips {trips} systick {reload} idle {idle_skip} {tickint}"
                            ),
                            Setup {
                                reload,
                                tickint,
                                cyccnt: true,
                                ..Setup::default()
                            },
                            &body,
                            &[],
                        )
                    };
                    linked += agreed(&case).self_linked;
                    if reload == 13 && !idle_skip && trips != 200 {
                        every_budget(&case, 60);
                    }
                }
            }
        }
    }
    #[cfg(all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"))]
    assert!(
        linked > 0,
        "no conditional loop went back to itself without a call"
    );
    let _ = linked;
}

#[test]
fn loads_that_do_not_leave_generated_code_agree_at_every_budget() {
    // Under a host backend a load the TLB serves makes no call: its tick
    // is replayed with its region's, and a miss replays the region up to
    // it first. Loads from SRAM at 0x2000_0000 and literal loads from the
    // code at 0x0 share a TLB slot, so the two take turns missing in the
    // middle of every region; SysTick reloads that pend at every point
    // of the loop, idle tracking off and on, every budget to 60.
    let body = [
        0x682a, // ldr r2, [r5]
        0x3201, // adds r2, #1
        0x686b, // ldr r3, [r5, #4]
        0x6831, // ldr r1, [r6]
        0x1889, // adds r1, r1, r2
        0x4801, // ldr r0, [pc, #4]
        0x4048, // eors r0, r1
        0x682b, // ldr r3, [r5]
        0x18c9, // adds r1, r1, r3
        0x60b1, // str r1, [r6, #8]
    ];
    let mut inlined = 0;
    for reload in [0u32, 7, 19, 64] {
        for idle_skip in [false, true] {
            let case = Case {
                idle_skip,
                slices: vec![1000, 37, 1, 4000],
                total: 12_000,
                ..looped(
                    &format!("deferred loads systick {reload} idle {idle_skip}"),
                    Setup {
                        reload,
                        tickint: true,
                        cyccnt: true,
                        r5: DATA_BASE + 0x100,
                        ..Setup::default()
                    },
                    &body,
                    &[],
                )
            };
            inlined += agreed(&case).inlined;
            if !idle_skip {
                every_budget(&case, 60);
            }
        }
    }
    let _ = inlined;
}

#[test]
fn owed_epilogues_are_run_before_anything_reads_them() {
    // A host backend's runs of arithmetic close their steps without
    // running the steps' epilogues, and run them once, later — before
    // anything can read what they count. So between those runs: a read
    // of `SYST_CVR`, `DWT_CYCCNT` or `DWT_PCSR` (the open step's
    // address) through the private peripheral bus; loads the
    // interpreter's path makes that are not on it, a bit-band alias and
    // an unaligned word, which take the open step but not the owed
    // epilogue; and RAM stores generated code makes itself. Under
    // SysTick reloads that put the wrap, and its pend, at every point
    // of the loop, with the idle tracker off and on, at every budget.
    let body = halves(|a| {
        for h in alu_run().into_iter().take(8) {
            a.h(h);
        }
        a.h(0x682b) // ldr r3, [r5]
            .h(0x6033); // str r3, [r6]
        for h in alu_run().into_iter().take(6) {
            a.h(h);
        }
        // The alias of bit 0 of the word at PTR_A (DDI 0403E.b B3.1).
        a.mov32(3, 0x2200_0000 + 0x4000 * 32);
        a.h(0x681b) // ldr r3, [r3]
            .h(0x607b); // str r3, [r7, #4]
        for h in alu_run().into_iter().take(5) {
            a.h(h);
        }
        a.h(0xf8d6)
            .h(0x3001) // ldr.w r3, [r6, #1]
            .h(0x60bb); // str r3, [r7, #8]
    });
    let mut batched = 0;
    for r5 in [0xe000_e018, 0xe000_1004, 0xe000_101c] {
        for reload in [0, 23, 53, 97] {
            for idle_skip in [false, true] {
                let case = Case {
                    idle_skip,
                    slices: vec![1000, 41, 7],
                    ..looped(
                        "owed",
                        Setup {
                            reload,
                            tickint: true,
                            cyccnt: true,
                            r5,
                            ..Setup::default()
                        },
                        &body,
                        &[],
                    )
                };
                batched += agreed(&case).batched;
                every_budget(&case, 24);
            }
        }
    }
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    assert!(batched > 0, "no run was taken whole");
    let _ = batched;
}

#[test]
fn calls_and_returns_agree() {
    // A loop calling a function that pushes LR, calls a leaf, and
    // returns with `POP {pc}`; the leaf returns with `BX LR`. Under
    // SysTick, so exception entry and return land among them too.
    let mut a = Asm::default();
    let f = CALLEES;
    let g = CALLEES + 0x40;
    a.h(0xb510) // push {r4, lr}
        .h(0x3001)
        .h(0x1809)
        .h(0x404a)
        .h(0x00c3);
    let call = bl(f + 10, g);
    a.h(call[0]).h(call[1]).h(0xbd10); // bl g; pop {r4, pc}
    while a.here(f) < g {
        a.spin();
    }
    a.h(0x1a8c).h(0x431c).h(0x4770); // subs; orrs; bx lr
    let callees = a.halves;
    for reload in [0, 61, 97] {
        for idle_skip in [false, true] {
            let s = Setup {
                reload,
                tickint: true,
                cyccnt: reload != 0,
                ..Setup::default()
            };
            // `BL` is relative and the loop's head is wherever `looped`
            // puts it, so the call goes where its placeholder — the only
            // pair of `NOP`s in the program — was assembled.
            let body = [0x3001, 0x1809, 0xbf00, 0xbf00, 0x404a, 0x00c3];
            let mut case = looped("calls", s, &body, &callees);
            let words: Vec<u16> = case
                .code
                .chunks(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let at = words
                .windows(2)
                .position(|w| w == [0xbf00, 0xbf00])
                .expect("the placeholder");
            let call = bl(2 * at as u32, f);
            case.code[2 * at..2 * at + 2].copy_from_slice(&call[0].to_le_bytes());
            case.code[2 * at + 2..2 * at + 4].copy_from_slice(&call[1].to_le_bytes());
            case.idle_skip = idle_skip;
            case.slices = vec![1000, 17, 2];
            agreed(&case);
            every_budget(&case, 25);
            let r = rig(&case, Engine::Jit);
            r.cpu.run(2000);
            // SysTick leaves the loop at least a third of the core.
            assert!(
                r.cpu.reg(0) > 0x1234_5678 + 5,
                "the loop ran: r0 {:#x}, pc {:#x}",
                r.cpu.reg(0),
                r.cpu.pc()
            );
        }
    }
}

#[test]
fn divides_agree_by_zero_with_and_without_the_trap() {
    // r1 = r0 & 3 is zero every fourth iteration: with `CCR.DIV_0_TRP`
    // a UsageFault, escalated and stepped over; without it a zero.
    let body = [
        0x3001, // adds r0, #1
        0x2103, // movs r1, #3
        0x4001, // ands r1, r0
        0xfbb4, 0xf2f1, // udiv r2, r4, r1
        0xfb94, 0xf3f1, // sdiv r3, r4, r1
        0x18a4, // adds r4, r4, r2
        0x1ae4, // subs r4, r4, r3
        0x404a, // eors r2, r1
    ];
    for ccr in [0, 1 << 4] {
        for reload in [0, 29] {
            let case = looped(
                "divides",
                Setup {
                    reload,
                    tickint: true,
                    ccr,
                    ..Setup::default()
                },
                &body,
                &[],
            );
            agreed(&Case {
                slices: vec![1000, 13, 1],
                ..case.clone()
            });
            every_budget(&case, 30);
        }
    }
}

#[test]
fn plain_memory_served_by_generated_code_agrees() {
    // Loads and stores of every width over RAM, round and round, so that
    // after the first pass the host backend serves them from its TLB;
    // under SysTick, with DWT_CYCCNT counting, at every budget to 40.
    let body = [
        0x6830, // ldr r0, [r6]
        0x3001, // adds r0, #1
        0x6030, // str r0, [r6]
        0x7933, // ldrb r3, [r6, #4]
        0x817b, // strh r3, [r7, #10]
        0x893a, // ldrh r2, [r7, #8]
        0xc70f, // stmia r7!, {r0-r3}
        0x3f10, // subs r7, #16
        0xcf0f, // ldmia r7!, {r0-r3}
        0x3f10, // subs r7, #16
        0xb40f, // push {r0-r3}
        0xbc0f, // pop {r0-r3}
        0xe9d6, 0x0102, // ldrd r0, r1, [r6, #8]
        0xe9c7, 0x0104, // strd r0, r1, [r7, #16]
    ];
    let mut inlined = 0;
    for reload in [0, 53] {
        for idle_skip in [false, true] {
            let case = Case {
                idle_skip,
                slices: vec![1000, 31, 2],
                ..looped(
                    "plain memory",
                    Setup {
                        reload,
                        tickint: true,
                        cyccnt: true,
                        ..Setup::default()
                    },
                    &body,
                    &[],
                )
            };
            inlined += agreed(&case).inlined;
            every_budget(&case, 40);
        }
    }
    #[cfg(any(
        all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    assert!(inlined > 0, "no access was served by generated code");
    let _ = inlined;
}

#[test]
fn an_ldm_that_faults_after_inlined_loads_binds_what_they_loaded() {
    // The transfer's first two words are RAM, which the host backend
    // serves itself once the loop has been round; the third is past the
    // end of it and faults. The handler steps over the `LDM`, so the
    // registers it bound are what the program then stores (DDI 0403E.b
    // B1.5.10).
    let body = halves(|a| {
        a.mov32(5, DATA_BASE + DATA_SIZE as u32 - 8);
        a.h(0x6830) // ldr r0, [r6]
            .h(0x3001) // adds r0, #1
            .h(0x6030) // str r0, [r6]
            .h(0x6068) // str r0, [r5, #4]
            .h(0xcd07) // ldmia r5!, {r0-r2}
            .h(0x6071) // str r1, [r6, #4]
            .h(0x60b0); // str r0, [r6, #8]
    });
    for reload in [0, 61] {
        let case = Case {
            slices: vec![1000, 7],
            ..looped(
                "ldm after inlined loads",
                Setup {
                    reload,
                    tickint: true,
                    ..Setup::default()
                },
                &body,
                &[],
            )
        };
        agreed(&case);
        every_budget(&case, 30);
    }
}

#[test]
fn a_store_generated_code_makes_into_its_own_code_is_seen() {
    // The loop rewrites the immediate of its own first instruction —
    // `adds r1, #n` with n the low three bits of a counter — with a
    // halfword store the host backend serves itself once it is warm.
    // The interpreter fetches every instruction afresh; a translated
    // core must leave its block and drop the translation.
    let body = halves(|a| {
        a.h(0x3101) // head: adds r1, #1, rewritten
            .h(0x3001) // adds r0, #1
            .h(0x2207) // movs r2, #7
            .h(0x4002) // ands r2, r0
            .mov32(3, 0x3100)
            .h(0x431a) // orrs r2, r3
            .h(0x802a); // strh r2, [r5]
    });
    // Where the loop's head lands does not depend on `r5`'s value
    // below 0x10000, so one probe finds it.
    let probe = looped("probe", Setup::default(), &body, &[]);
    let head = {
        let words: Vec<u16> = probe
            .code
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let at = words
            .windows(2)
            .position(|w| w == [0x3101, 0x3001])
            .expect("the loop's head");
        2 * at as u32
    };
    for reload in [0, 47] {
        let case = Case {
            slices: vec![1000, 13, 1],
            ..looped(
                "self-modifying",
                Setup {
                    reload,
                    tickint: true,
                    r5: head,
                    ..Setup::default()
                },
                &body,
                &[],
            )
        };
        agreed(&case);
        every_budget(&case, 20);
    }
}

// -----------------------------------------------------------------
// Behind a firewall
// -----------------------------------------------------------------

/// The flash segments' starts, as offsets from [`CODE_BASE`], and the
/// volatile one's from [`DATA_BASE`]. The code segment is one whole
/// translation page, so blocks are admitted in it while it is open.
#[cfg(feature = "dev-stm32-firewall")]
const FW_CSSA: u32 = 0x2000;
#[cfg(feature = "dev-stm32-firewall")]
const FW_NVDSSA: u32 = 0x3000;
#[cfg(feature = "dev-stm32-firewall")]
const FW_VDSSA: u32 = 0x2000;

/// `FW_CR`'s bits (RM0351 §4.4.7).
#[cfg(feature = "dev-stm32-firewall")]
const FPA: u32 = 1;
#[cfg(feature = "dev-stm32-firewall")]
const VDS: u32 = 2;
#[cfg(feature = "dev-stm32-firewall")]
const VDE: u32 = 4;

/// The segments every firewall case arms: a 4 KiB code segment, a
/// 256-byte non-volatile one in the next page and a 256-byte volatile
/// one in SRAM.
#[cfg(feature = "dev-stm32-firewall")]
fn fence(enabled: bool) -> Fence {
    Fence {
        segments: [FW_CSSA, 0x1000, FW_NVDSSA, 0x100, FW_VDSSA, 0x100],
        enabled,
    }
}

/// What a firewall case's program does.
#[cfg(feature = "dev-stm32-firewall")]
#[derive(Clone, Copy, Default)]
struct Walk {
    /// Call the protected routine through its gate every pass.
    gate: bool,
    /// What the routine writes to `FW_CR` on its way out: `FPA`, or not.
    cr: u32,
    /// `FW_CR` written before the loop, for `VDS` and `VDE`.
    setup_cr: u32,
    /// Load the non-volatile segment from outside every pass.
    nvds_outside: bool,
    /// Load and store the volatile segment from outside every pass.
    vds_outside: bool,
    /// SysTick's reload, zero for none.
    reload: u32,
}

/// A program behind the firewall: a loop over plain RAM outside every
/// segment, with whatever `walk` adds, and a protected routine at the
/// code segment's call gate that reads both data segments, writes the
/// volatile one, writes `FW_CR` and returns.
#[cfg(feature = "dev-stm32-firewall")]
fn fenced(name: &str, enabled: bool, walk: Walk) -> Case {
    let gate = CODE_BASE + FW_CSSA;
    let mut a = scaffold();
    if walk.reload != 0 {
        a.mov32(0, 0xe000_e010)
            .mov32(1, walk.reload)
            .str_imm(1, 0, 4)
            .mov32(1, 0)
            .str_imm(1, 0, 8)
            .mov32(1, 7)
            .str_imm(1, 0, 0);
    }
    a.mov32(2, fence::REGS + 0x20)
        .mov32(3, walk.setup_cr)
        .str_imm(3, 2, 0)
        .mov32(3, walk.cr | walk.setup_cr)
        .mov32(4, DATA_BASE + FW_VDSSA)
        .mov32(5, CODE_BASE + FW_NVDSSA)
        .mov32(PTR_A, DATA_BASE + 0x4000)
        .mov32(PTR_B, DATA_BASE + 0x8000);
    let head = a.here(CODE_BASE);
    a.h(0x6830) // ldr r0, [r6]
        .h(0x3001) // adds r0, #1
        .h(0x6030) // str r0, [r6]
        .h(0x7931) // ldrb r1, [r6, #4]
        .h(0x8179) // strh r1, [r7, #10]
        .h(0xc703) // stmia r7!, {r0, r1}
        .h(0x3f08); // subs r7, #8
    if walk.nvds_outside {
        a.h(0x6829); // ldr r1, [r5]
    }
    if walk.vds_outside {
        a.h(0x6861) // ldr r1, [r4, #4]
            .h(0x6021); // str r1, [r4]
    }
    if walk.gate {
        let from = a.here(CODE_BASE);
        let [x, y] = bl(from, gate + 4);
        a.h(x).h(y);
    }
    let from = a.here(CODE_BASE) + 4;
    a.h(0xe000 | ((head.wrapping_sub(from) >> 1) & 0x7ff) as u16);
    while a.here(CODE_BASE) < gate {
        a.spin();
    }
    // The dummy word, then the gate's two words, then the routine.
    a.spin()
        .spin()
        .h(0xbf00) // nop
        .h(0xbf00)
        .h(0xbf00)
        .h(0xbf00)
        .h(0x6830) // ldr r0, [r6]
        .h(0x3001) // adds r0, #1
        .h(0x6030) // str r0, [r6]
        .h(0x6829) // ldr r1, [r5]
        .h(0x1809) // adds r1, r1, r0
        .h(0x6021) // str r1, [r4]
        .h(0x6861) // ldr r1, [r4, #4]
        .h(0x6013) // str r3, [r2]
        .h(0x4770); // bx lr
    Case {
        name: name.into(),
        code: a.bytes(),
        data: (0..DATA_SIZE).map(|i| (i * 5 + 1) as u8).collect(),
        part: Config::CORTEX_M4,
        idle_skip: false,
        slices: vec![1000, 37, 3, 250],
        total: 6_000,
        fence: Some(fence(enabled)),
    }
}

/// `case` agreed at its own budgets and at every budget to `n`.
#[cfg(feature = "dev-stm32-firewall")]
fn fenced_agree(case: &Case, n: u64) -> Verdict {
    let v = agreed(case);
    every_budget(case, n);
    v
}

/// Whether this build has a host backend whose generated code serves
/// plain memory itself.
#[cfg(feature = "dev-stm32-firewall")]
const INLINES: bool = cfg!(all(
    feature = "jit-x86",
    target_os = "linux",
    target_arch = "x86_64"
));

#[cfg(feature = "dev-stm32-firewall")]
#[test]
fn plain_memory_behind_a_disabled_or_closed_firewall_is_served_inline() {
    // Disabled, the filter publishes everything clear; closed, every
    // page outside the segments. Either way generated code serves the
    // loop's RAM from the memory behind the filter, and nothing is
    // judged that the filter would have judged differently.
    for enabled in [false, true] {
        for reload in [0, 97] {
            let walk = Walk {
                reload,
                ..Walk::default()
            };
            let v = fenced_agree(&fenced("fenced plain memory", enabled, walk), 30);
            assert_eq!(v.resets, 0);
            assert!(!INLINES || v.inlined > 0, "nothing inlined: {v:?}");
        }
    }
}

#[cfg(feature = "dev-stm32-firewall")]
#[test]
fn the_call_gate_opens_the_firewall_and_fpa_closes_it_again() {
    // Every pass enters the protected routine through its gate — two
    // fetches the filter sees, whatever the engine — reads both data
    // segments and writes the volatile one while open, sets `FPA` and
    // returns, which closes it. In all four `VDS`/`VDE` settings.
    for setup_cr in [0, VDS, VDE, VDS | VDE] {
        let walk = Walk {
            gate: true,
            cr: FPA,
            setup_cr,
            ..Walk::default()
        };
        let case = fenced("fenced gate", true, walk);
        let v = fenced_agree(&case, 40);
        assert_eq!(v.resets, 0, "a legal walk reset the part");
        assert!(!INLINES || v.inlined > 0, "nothing inlined: {v:?}");
        // And the routine ran: it bumps the counter the loop bumps too,
        // so the word went up by two a pass rather than one.
        let r = rig(&case, Engine::JitHost);
        r.cpu.run(case.total);
        let mut word = [0u8; 4];
        r.data.read_at(0x4000, &mut word).expect("reads");
        let first = (0..4u64)
            .map(|i| (0x4000 + i) * 5 + 1)
            .fold(0u32, |w, b| (w >> 8) | (u32::from(b as u8) << 24));
        assert!(
            u32::from_le_bytes(word).wrapping_sub(first) > 40,
            "the routine did not go round"
        );
    }
}

#[cfg(feature = "dev-stm32-firewall")]
#[test]
fn a_protected_segment_read_from_outside_resets_after_the_gate_was_open() {
    // While open, every load and store is clear, so the non-volatile
    // segment's page is served from the memory behind the filter; once
    // `FPA` closes the firewall the same load from outside is a
    // violation, which only the filter can see. A translated core whose
    // table outlived the close would read it.
    for (nvds_outside, vds_outside, setup_cr) in [
        (true, false, 0),
        (false, true, 0),
        (false, true, VDS),
        (false, true, VDE),
    ] {
        let walk = Walk {
            gate: true,
            cr: FPA,
            setup_cr,
            nvds_outside,
            vds_outside,
            ..Walk::default()
        };
        let v = fenced_agree(&fenced("fenced violation", true, walk), 40);
        if setup_cr & VDS == 0 {
            assert!(v.resets > 0, "no violation: {v:?}");
        } else {
            assert_eq!(v.resets, 0, "a shared segment reset the part");
        }
    }
    // And from outside with the gate never walked.
    let walk = Walk {
        nvds_outside: true,
        ..Walk::default()
    };
    let v = fenced_agree(&fenced("fenced closed violation", true, walk), 30);
    assert!(v.resets > 0, "no violation: {v:?}");
}

#[cfg(feature = "dev-stm32-firewall")]
#[test]
fn leaving_without_fpa_or_on_an_interrupt_resets_where_the_filter_says() {
    // No `FPA` on the way out: the return's fetch is the violation.
    let walk = Walk {
        gate: true,
        cr: 0,
        ..Walk::default()
    };
    let v = fenced_agree(&fenced("fenced exit without fpa", true, walk), 40);
    assert!(v.resets > 0, "no violation: {v:?}");
    // SysTick taking the core out of the open routine, with and without
    // `FPA` set ahead of it, at reloads that land in the routine and in
    // the gate itself.
    for cr in [0, FPA] {
        for reload in [23, 41, 60] {
            let walk = Walk {
                gate: true,
                cr,
                reload,
                ..Walk::default()
            };
            agreed(&fenced("fenced interrupt", true, walk));
        }
    }
}

#[cfg(feature = "dev-stm32-firewall")]
#[test]
fn random_programs_agree_behind_a_closed_firewall() {
    // The random corpus, behind an enabled firewall whose volatile
    // segment sits in the middle of what the programs' first data
    // pointer reaches, so their accesses are clear, refused and
    // straddling at random.
    let mut resets = 0;
    for seed in 0..40 {
        let case = Case {
            fence: Some(Fence {
                segments: [0xc000, 0x100, 0xd000, 0x100, 0x4040, 0x40],
                enabled: true,
            }),
            ..random_program(seed, Config::CORTEX_M4)
        };
        resets += agreed(&case).resets;
    }
    assert!(resets > 0, "no program touched the segment");
}

#[test]
fn random_programs_agree() {
    let mut lifted = 0;
    let mut interpreted = 0;
    let seeds: u64 = std::env::var("RSEMU_V7M_LIFT_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(150);
    for seed in 0..seeds {
        let part = if seed % 3 == 0 {
            Config::CORTEX_M3
        } else if seed % 3 == 1 {
            Config::CORTEX_M4
        } else {
            Config::CORTEX_M4F
        };
        let case = random_program(seed, part);
        let v = agreed(&case);
        lifted += v.lifted;
        interpreted += v.interpreted;
        if std::env::var("RSEMU_V7M_LIFT_TRACE").is_ok() {
            let r = rig(&case, Engine::Interp);
            r.cpu.run(case.total);
            let end = (case.code.len() as u32).wrapping_sub(2);
            let mut ticks = [0u8; 4];
            r.data
                .read_at(u64::from(TICKS - DATA_BASE), &mut ticks)
                .expect("reads");
            std::println!(
                "seed {seed}: pc {:#06x} (end {end:#06x}) cfsr {:#010x} ticks {} locked {}",
                r.cpu.pc(),
                r.cpu.with_sys(|s| s.cfsr),
                u32::from_le_bytes(ticks),
                r.cpu.is_locked_up()
            );
        }
    }
    std::println!("random programs: {lifted} instructions lifted, {interpreted} interpreted");
    assert!(
        lifted > interpreted,
        "the corpus barely exercises the lifter"
    );
}

// -- floating point and the DSP extension ------------------------------

/// Every floating-point form the lift covers, encoded by `llvm-mc
/// -triple=thumbv7em -mattr=+vfp4d16sp`, over `S0`–`S31` loaded from an
/// edge table: every arithmetic and conversion form, both compares and
/// both of their zero forms, the half-precision pairs, the transfers and
/// the core-register moves.
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_FORMS: &[u32] = &[
    0xee73_1a8f, // vadd.f32 s3, s7, s30
    0xee73_1acf, // vsub.f32 s3, s7, s30
    0xee63_1a8f, // vmul.f32 s3, s7, s30
    0xee63_1acf, // vnmul.f32 s3, s7, s30
    0xeec3_1a8f, // vdiv.f32 s3, s7, s30
    0xee43_1a8f, // vmla.f32 s3, s7, s30
    0xee43_1acf, // vmls.f32 s3, s7, s30
    0xee53_1acf, // vnmla.f32 s3, s7, s30
    0xee53_1a8f, // vnmls.f32 s3, s7, s30
    0xeee3_1a8f, // vfma.f32 s3, s7, s30
    0xeee3_1acf, // vfms.f32 s3, s7, s30
    0xeed3_1acf, // vfnma.f32 s3, s7, s30
    0xeed3_1a8f, // vfnms.f32 s3, s7, s30
    0xeeb1_2ae4, // vsqrt.f32 s4, s9
    0xeeb0_2ae4, // vabs.f32 s4, s9
    0xeeb1_2a64, // vneg.f32 s4, s9
    0xeeb0_2a64, // vmov.f32 s4, s9
    0xeef4_2a64, // vcmp.f32 s5, s9
    0xeef1_fa10, // vmrs APSR_nzcv, fpscr
    0xeef4_2ae4, // vcmpe.f32 s5, s9
    0xeef5_2a40, // vcmp.f32 s5, #0
    0xeef5_2ac0, // vcmpe.f32 s5, #0
    0xeebd_3ae5, // vcvt.s32.f32 s6, s11
    0xeebd_3a65, // vcvtr.s32.f32 s6, s11
    0xeebc_4ae1, // vcvt.u32.f32 s8, s3
    0xeebc_4a61, // vcvtr.u32.f32 s8, s3
    0xeeb8_5ae6, // vcvt.f32.s32 s10, s13
    0xeeb8_5a66, // vcvt.f32.u32 s10, s13
    0xeebe_6a66, // vcvt.s16.f32 s12, s12, #3
    0xeebf_6ac6, // vcvt.u32.f32 s12, s12, #20
    0xeeba_6ae0, // vcvt.f32.s32 s12, s12, #31
    0xeebb_6a40, // vcvt.f32.u16 s12, s12, #16
    0xeef3_6a47, // vcvtb.f16.f32 s13, s14
    0xeef3_6ac7, // vcvtt.f16.f32 s13, s14
    0xeef2_7a48, // vcvtb.f32.f16 s15, s16
    0xeef2_7ac8, // vcvtt.f32.f16 s15, s16
    0xeebf_2a08, // vmov.f32 s4, #-1.5
    0xec51_0a19, // vmov r0, r1, s18, s19
    0xec43_2a19, // vmov s18, s19, r2, r3
    0xee1a_2a10, // vmov r2, s20
    0xedd6_8a02, // vldr s17, [r6, #8]
    0xed47_8a03, // vstr s17, [r7, #-12]
    0xed96_9b04, // vldr d9, [r6, #16]
    0xed87_9b06, // vstr d9, [r7, #24]
    0xed2d_8a08, // vpush {s16-s23}
    0xecbd_8a08, // vpop {s16-s23}
];

/// The edge table, repeated over the data region from `PTR_A` on.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn edge_data() -> Vec<u8> {
    let table: Vec<u32> = FP_EDGES.iter().chain(&HALF_EDGES).copied().collect();
    let mut data = vec![0u8; DATA_SIZE as usize];
    for (k, word) in data.chunks_mut(4).enumerate() {
        word.copy_from_slice(&table[k % table.len()].to_le_bytes());
    }
    data
}

/// A program on a Cortex-M4F (or `part`) that enables the FPU, sets
/// `FPSCR` to `fpscr`, and runs `body` after the pointers are set.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn fp_case(name: &str, part: Config, fpscr: u32, body: &[u16], slices: &[u64]) -> Case {
    let mut a = fp_scaffold(false);
    a.cpacr(true).mov32(0, fpscr).vmsr(0);
    a.mov32(PTR_A, DATA_BASE + 0x4000)
        .mov32(PTR_B, DATA_BASE + 0x8000);
    for &h in body {
        a.h(h);
    }
    a.spin();
    Case {
        name: name.into(),
        code: a.bytes(),
        data: edge_data(),
        part,
        idle_skip: false,
        slices: slices.to_vec(),
        total: 14_000,
        fence: None,
    }
}

/// Forty passes of [`FP_FORMS`], each over the next three words of the
/// edge table, storing every register and `FPSCR` after each.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn fp_forms_loop() -> Vec<u16> {
    let mut a = Asm::default();
    a.mov32(5, 40);
    let head = a.halves.len();
    a.wide(0xec96_0a20) // vldmia r6, {s0-s31}
        .h(0x360c); // adds r6, #12
    for &f in FP_FORMS {
        a.wide(f);
    }
    a.wide(0xeef1_fa10) // vmrs APSR_nzcv, fpscr
        .wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
        .wide(0xeef1_0a10) // vmrs r0, fpscr
        .h(0x6038) // str r0, [r7]
        .h(0x3704) // adds r7, #4
        .h(0x3d01); // subs r5, #1
    let back = (a.halves.len() + 2 - head) as i32;
    a.h(0xd100 | ((-back) as u16 & 0xff)); // bne head
    a.halves
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn every_floating_point_form_agrees_in_every_fpscr_mode() {
    // All four rounding modes, flush-to-zero off and on, default NaN off
    // and on, each with a few sticky bits already set.
    let body = fp_forms_loop();
    let mut lifted = 0;
    for mode in 0..16u32 {
        let fpscr = ((mode & 3) << 22)
            | (((mode >> 2) & 1) << 24)
            | (((mode >> 3) & 1) << 25)
            | if mode % 5 == 0 { 0x11 } else { 0 };
        let case = fp_case(
            &format!("fp forms, fpscr {fpscr:#010x}"),
            Config::CORTEX_M4F,
            fpscr,
            &body,
            &[1000, 7, 333],
        );
        lifted += agreed(&case).lifted;
    }
    assert!(lifted > 10_000, "only {lifted} instructions were lifted");
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn floating_point_blocks_stop_at_every_budget() {
    let case = fp_case(
        "fp forms, every budget",
        Config::CORTEX_M4F,
        1 << 22,
        &fp_forms_loop(),
        &[1],
    );
    every_budget(&case, 60);
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn the_fpv5_forms_agree_on_an_fpv5_part_and_fault_on_an_fpv4_one() {
    // `VSEL`, `VMAXNM`/`VMINNM`, `VRINT*` and `VCVTA/N/P/M`, drawn from
    // the random streams' encoder, over edge values; on a Cortex-M4F
    // every one is UNDEFINED and stepped over.
    let mut rng = Rng::new(5);
    let mut a = Asm::default();
    a.mov32(5, 30);
    let head = a.halves.len();
    a.wide(0xec96_0a20).h(0x360c); // vldmia r6, {s0-s31}; adds r6, #12
    let mut n = 0;
    while n < 40 {
        let first = 0xfe00 | (rng.next() as u16 & 0xff);
        let second = (rng.next() as u16 & 0xf0ff) | 0x0a00;
        if let Insn::Fp(f) = decode(first, second)
            && f.needs_v5()
        {
            a.w(first, second);
            n += 1;
        }
    }
    a.wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
        .h(0x3d01); // subs r5, #1
    let back = (a.halves.len() + 2 - head) as i32;
    a.h(0xd100 | ((-back) as u16 & 0xff));
    for part in [Config::CORTEX_M7F, Config::CORTEX_M4F] {
        for mode in 0..4u32 {
            agreed(&fp_case("fpv5", part, mode << 22, &a.halves, &[500, 3]));
        }
    }
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn double_precision_runs_interpreted_inside_lifted_code_and_faults_without_the_unit() {
    // Double-precision arithmetic is never lifted: the lifter refuses it and
    // the block ends in front of it, so on an FPv5-DP part each one runs on
    // the interpreter between lifted blocks, and on a single-precision part
    // it is UNDEFINED and stepped over. Interleaved with single-precision
    // forms that *are* lifted, so the hand-off is exercised both ways, over
    // edge values in every rounding mode with flush-to-zero and default NaN
    // on and off.
    let mut rng = Rng::new(64);
    let mut a = Asm::default();
    a.mov32(5, 30);
    let head = a.halves.len();
    a.wide(0xec96_0a20).h(0x360c); // vldmia r6, {s0-s31}; adds r6, #12
    let mut n = 0;
    while n < 48 {
        let first = match rng.below(4) {
            0 => 0xfe00,
            _ => 0xee00,
        } | (rng.next() as u16 & 0xff);
        let second = (rng.next() as u16 & 0xf0ff) | 0x0b00;
        if let Insn::Fp(f) = decode(first, second)
            && f.needs_dp()
        {
            a.w(first, second);
            n += 1;
            if n % 4 == 0 {
                a.wide(0xee73_1a8f); // vadd.f32 s3, s7, s30
            }
        }
    }
    a.wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
        .h(0x3d01); // subs r5, #1
    let back = (a.halves.len() + 2 - head) as i32;
    a.h(0xd100 | ((-back) as u16 & 0xff));
    for part in [Config::CORTEX_M7FD, Config::CORTEX_M7F] {
        for mode in 0..8u32 {
            let fpscr = ((mode & 3) << 22) | (((mode >> 2) & 1) * (3 << 24));
            agreed(&fp_case("fpv5-dp", part, fpscr, &a.halves, &[500, 3]));
        }
    }
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn nocp_and_lazy_state_preservation_are_the_interpreter_s() {
    // The FPU switched off and on through `CPACR` between floating-point
    // instructions, so some are `NOCP` (escalated, stepped over) and
    // some run; and SysTick every few dozen cycles into a handler whose
    // first instruction is floating point, so lazy state preservation is
    // made at every point of the loop — with `LSPEN` on (lazy) and off
    // (the frame written at entry), and `ASPEN` off on one pass, where
    // `CONTROL.FPCA` is never set and no frame carries the registers.
    let mut a = Asm::default();
    a.mov32(5, 25);
    let head = a.halves.len();
    a.wide(0xec96_0a20) // vldmia r6, {s0-s31}
        .h(0x360c) // adds r6, #12
        .wide(0xee73_1a8f) // vadd.f32 s3, s7, s30
        .wide(0xeec3_1a8f); // vdiv.f32 s3, s7, s30
    a.cpacr(false);
    a.wide(0xee63_1a8f) // vmul.f32 s3, s7, s30: NOCP
        .wide(0xee1a_2a10); // vmov r2, s20: NOCP
    a.cpacr(true);
    a.wide(0xeee3_1a8f) // vfma.f32 s3, s7, s30
        .wide(0xeca7_0a20) // vstmia r7!, {s0-s31}
        .h(0x3d01); // subs r5, #1
    let back = (a.halves.len() + 2 - head) as i32;
    a.h(0xd100 | ((-back) as u16 & 0xff));
    let body = a.halves;
    for (reload, fpccr) in [
        (37, 0xc000_0000u32),
        (53, 0x8000_0000),
        (41, 0x4000_0000),
        (29, 0),
    ] {
        let mut a = fp_scaffold(true);
        a.cpacr(true)
            .mov32(0, 0xe000_ef34)
            .mov32(1, fpccr)
            .str_imm(1, 0, 0)
            .mov32(0, 0xe000_e010)
            .mov32(1, reload)
            .str_imm(1, 0, 4)
            .mov32(1, 0)
            .str_imm(1, 0, 8)
            .mov32(1, 7)
            .str_imm(1, 0, 0)
            .mov32(PTR_A, DATA_BASE + 0x4000)
            .mov32(PTR_B, DATA_BASE + 0x8000);
        for &h in &body {
            a.h(h);
        }
        a.spin();
        let case = Case {
            name: format!("nocp and lazy stacking, reload {reload}, fpccr {fpccr:#x}"),
            code: a.bytes(),
            data: edge_data(),
            part: Config::CORTEX_M4F,
            idle_skip: false,
            slices: vec![1000, 13, 1],
            total: 12_000,
            fence: None,
        };
        agreed(&case);
    }
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn a_vldm_that_faults_part_way_binds_what_it_loaded() {
    // Four words from eight bytes below the end of RAM: the third faults,
    // and `exec` has already bound `S0` and `S1` (and leaves the base).
    // Twice round a loop, so that under a host backend the first two
    // loads are served by generated code the second time.
    let mut a = Asm::default();
    a.mov32(5, 2);
    let head = a.halves.len();
    a.mov32(4, DATA_BASE + DATA_SIZE as u32 - 8)
        .wide(0xecb4_0a04) // vldmia r4!, {s0-s3}
        .wide(0xee30_0a20) // vadd.f32 s0, s0, s1
        .h(0x3d01); // subs r5, #1
    let back = (a.halves.len() + 2 - head) as i32;
    a.h(0xd100 | ((-back) as u16 & 0xff));
    for slices in [&[1u64][..], &[3], &[50], &[1000]] {
        agreed(&fp_case(
            "vldm fault",
            Config::CORTEX_M4F,
            0,
            &a.halves,
            slices,
        ));
    }
}

/// Integer edge values for the DSP extension's operands.
const DSP_EDGES: [u32; 16] = [
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0,
    1,
    0x7fff_7fff,
    0x8000_8000,
    0x00ff_00ff,
    0xff00_ff00,
    0x8080_7f7f,
    0x7f80_017f,
    0x4000_0000,
    0xc000_0000,
    0x0000_8000,
    0x0001_0000,
    0x1234_5678,
];

#[test]
fn the_dsp_extension_agrees_on_q_and_ge_at_their_edges() {
    // Every DSP family over edge operands, with `Q` and `GE` set to
    // something different before each pass (`MSR APSR_nzcvqg`), then
    // read back with `MRS` — which the interpreter executes, after the
    // block wrote its slots back. Some inside `IT` blocks, selected or
    // skipped. Encodings from `llvm-mc -triple=thumbv7em -mattr=+dsp`.
    let ops: &[u32] = &[
        0xfa82_f081, // qadd r0, r1, r2
        0xfa82_f0a1, // qsub r0, r1, r2
        0xfa82_f091, // qdadd r0, r1, r2
        0xfa82_f0b1, // qdsub r0, r1, r2
        0xf304_0307, // ssat r3, #8, r4
        0xf304_130f, // ssat r3, #16, r4, lsl #4
        0xf324_03c0, // ssat r3, #1, r4, asr #3
        0xf384_0308, // usat r3, #8, r4
        0xf3a4_035f, // usat r3, #31, r4, asr #1
        0xf324_0307, // ssat16 r3, #8, r4
        0xf3a4_0304, // usat16 r3, #4, r4
        0xfa91_f002, // sadd16 r0, r1, r2
        0xfaa1_f382, // sel r3, r1, r2
        0xfac1_f002, // ssub8 r0, r1, r2
        0xfaa1_f382, // sel r3, r1, r2
        0xfa81_f042, // uadd8 r0, r1, r2
        0xfad1_f042, // usub16 r0, r1, r2
        0xfaa1_f002, // sasx r0, r1, r2
        0xfae1_f042, // usax r0, r1, r2
        0xfa81_f012, // qadd8 r0, r1, r2
        0xfad1_f052, // uqsub16 r0, r1, r2
        0xfa81_f022, // shadd8 r0, r1, r2
        0xfad1_f062, // uhsub16 r0, r1, r2
        0xfaa1_f382, // sel r3, r1, r2
        0xfb11_4302, // smlabb r3, r1, r2, r4
        0xfb11_4332, // smlatt r3, r1, r2, r4
        0xfb11_f312, // smulbt r3, r1, r2
        0xfb31_4302, // smlawb r3, r1, r2, r4
        0xfb31_f312, // smulwt r3, r1, r2
        0xfb21_4302, // smlad r3, r1, r2, r4
        0xfb21_4312, // smladx r3, r1, r2, r4
        0xfb41_4302, // smlsd r3, r1, r2, r4
        0xfb21_f302, // smuad r3, r1, r2
        0xfb41_f312, // smusdx r3, r1, r2
        0xfb51_4312, // smmlar r3, r1, r2, r4
        0xfb61_4302, // smmls r3, r1, r2, r4
        0xfb51_f302, // smmul r3, r1, r2
        0xfb71_4302, // usada8 r3, r1, r2, r4
        0xfb71_f302, // usad8 r3, r1, r2
        0xeac1_0322, // pkhtb r3, r1, r2, asr #32
        0xeac1_1342, // pkhbt r3, r1, r2, lsl #5
        0xfa21_f392, // sxtab16 r3, r1, r2, ror #8
        0xfa3f_f3a2, // uxtb16 r3, r2, ror #16
        0xfa41_f3b2, // sxtab r3, r1, r2, ror #24
        0xfa11_f382, // uxtah r3, r1, r2
        0xfbc1_3482, // smlalbb r3, r4, r1, r2
        0xfbc1_34c2, // smlald r3, r4, r1, r2
        0xfbd1_34d2, // smlsldx r3, r4, r1, r2
    ];
    let mut a = Asm::default();
    a.mov32(5, 40);
    let head = a.halves.len();
    a.h(0xce16) // ldmia r6!, {r1, r2, r4}
        .w(0xf381, 0x8c00); // msr apsr_nzcvqg, r1
    for (k, &op) in ops.iter().enumerate() {
        match k % 7 {
            // Conditional: `IT` on a flag the `MSR` drew, so the
            // instruction is selected on some passes and skipped on
            // others — and the multiplies, which charge a cycle of their
            // own, branched around.
            3 => {
                a.h(0xbf48); // it mi
            }
            5 => {
                a.h(0xbf0c); // ite eq
                a.wide(op);
                a.wide(ops[(k + 11) % ops.len()]);
                continue;
            }
            _ => {}
        }
        a.wide(op);
    }
    a.w(0xf3ef, 0x8000) // mrs r0, apsr
        .h(0x6038) // str r0, [r7]
        .h(0x607b) // str r3, [r7, #4]
        .h(0x3708) // adds r7, #8
        .h(0x3d01); // subs r5, #1
    // `bne head`, too far for the sixteen-bit form: `beq` over a `b.w`.
    a.h(0xd001); // beq over
    let from = a.here(0) + 4;
    let off = (head as u32 * 2).wrapping_sub(from);
    let s = (off >> 24) & 1;
    let j1 = (!(((off >> 23) & 1) ^ s)) & 1;
    let j2 = (!(((off >> 22) & 1) ^ s)) & 1;
    a.w(
        (0xf000 | (s << 10) | ((off >> 12) & 0x3ff)) as u16,
        (0x9000 | (j1 << 13) | (j2 << 11) | ((off >> 1) & 0x7ff)) as u16,
    );
    let mut data = vec![0u8; DATA_SIZE as usize];
    let mut rng = Rng::new(17);
    for word in data.chunks_mut(4) {
        let v = if rng.chance(80) {
            DSP_EDGES[rng.below(DSP_EDGES.len() as u64) as usize]
        } else {
            rng.next() as u32
        };
        word.copy_from_slice(&v.to_le_bytes());
    }
    let mut code = scaffold();
    code.mov32(PTR_A, DATA_BASE + 0x4000)
        .mov32(PTR_B, DATA_BASE + 0x8000);
    for &h in &a.halves {
        code.h(h);
    }
    code.spin();
    let case = Case {
        name: "dsp edges".into(),
        code: code.bytes(),
        data,
        part: Config::CORTEX_M4,
        idle_skip: false,
        slices: vec![1000],
        total: 12_000,
        fence: None,
    };
    for slices in [&[1000u64][..], &[1], &[17], &[5, 300]] {
        let v = agreed(&Case {
            slices: slices.to_vec(),
            ..case.clone()
        });
        assert!(v.lifted > v.interpreted, "{v:?}");
    }
    // And on a Cortex-M3, where every one of them is UNDEFINED.
    agreed(&Case {
        part: Config::CORTEX_M3,
        ..case
    });
}

#[test]
fn a_skipped_multiply_charges_only_its_own_cycle() {
    // `UMULL` and `SMLABB` charge a cycle beyond their own when they
    // execute and none when an `IT` block skips them; both ways round.
    let body = [
        0x2800, // cmp r0, #0
        0xbf14, // ite ne
        0xfba1, 0x3402, // umullne r3, r4, r1, r2
        0xfb11, 0x4302, // smlabbeq r3, r1, r2, r4
        0x3001, // adds r0, #1
        0x2800, // cmp r0, #0
        0xbf0c, // ite eq
        0xfba1, 0x3402, // umulleq r3, r4, r1, r2
        0xfb11, 0x4302, // smlabbne r3, r1, r2, r4
    ];
    for slices in [&[1u64][..], &[2], &[1000]] {
        agreed(&directed("skipped multiplies", &body, slices));
    }
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn random_floating_point_programs_agree() {
    let mut lifted = 0;
    let mut interpreted = 0;
    let seeds: u64 = std::env::var("RSEMU_V7M_LIFT_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);
    for seed in 0..seeds {
        // The random streams draw double-precision encodings too: UNDEFINED
        // and stepped over on the single-precision parts, interpreted
        // between lifted blocks on the double-precision one.
        let part = match seed % 8 {
            3 => Config::CORTEX_M7F,
            7 => Config::CORTEX_M7FD,
            _ => Config::CORTEX_M4F,
        };
        let case = random_fp_program(seed, part);
        let v = agreed(&case);
        lifted += v.lifted;
        interpreted += v.interpreted;
        if std::env::var("RSEMU_V7M_LIFT_TRACE").is_ok() {
            let r = rig(&case, Engine::Interp);
            r.cpu.run(case.total);
            let end = (case.code.len() as u32).wrapping_sub(2);
            std::println!(
                "seed {seed}: pc {:#06x} (end {end:#06x}) cfsr {:#010x} locked {} {v:?}",
                r.cpu.pc(),
                r.cpu.with_sys(|s| s.cfsr),
                r.cpu.is_locked_up()
            );
        }
    }
    std::println!(
        "random floating-point programs: {lifted} instructions lifted, {interpreted} interpreted"
    );
    assert!(
        lifted > interpreted,
        "the corpus barely exercises the lifter"
    );
}
