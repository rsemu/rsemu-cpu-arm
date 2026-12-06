use super::*;

/// A board with no roster: what every one-processor machine is, and what
/// `arm64-virt-smp` was until `CPU_ON` landed.
fn alone(cpus: u64) -> Lines {
    let _ = cpus;
    Lines::default()
}

fn at_el1(x0: u64, x1: u64) -> Outcome {
    let me = alone(1);
    call(
        El::El1,
        Siblings {
            cluster: None,
            cpus: 1,
            me: &me,
        },
        [x0, x1, 0, 0],
    )
}

#[test]
fn the_version_is_the_one_a_kernel_looks_for() {
    // Major in the top half: 1.0 is 0x00010000. The transposed spelling
    // reads as version 0.65536 and is the classic way to get a kernel to
    // decide PSCI is not there.
    assert_eq!(at_el1(u64::from(fid::VERSION), 0).x0, 0x0001_0000);
    assert_eq!(VERSION >> 16, 1);
    assert_eq!(VERSION & 0xffff, 0);
}

#[test]
fn the_two_calling_conventions_reach_the_same_function() {
    // Bit 30 selects SMC64, and a kernel uses whichever it compiled for.
    let a = at_el1(u64::from(fid::AFFINITY_INFO), 0);
    let b = at_el1(u64::from(fid::AFFINITY_INFO | fid::SMC64), 0);
    assert_eq!(a, b);
    assert_eq!(a.x0, 0, "processor 0 is ON");
}

#[test]
fn system_off_asks_the_board_rather_than_deciding() {
    let out = at_el1(u64::from(fid::SYSTEM_OFF), 0);
    assert_eq!(out.effect, Effect::Poweroff);
    assert_eq!(out.x0, 0);
    assert_eq!(
        at_el1(u64::from(fid::SYSTEM_RESET), 0).effect,
        Effect::Reboot
    );
}

#[test]
fn an_error_is_sign_extended_the_way_the_specification_says() {
    // `NOT_SUPPORTED` is -1 as a 32-bit signed integer, and a kernel
    // compares `x0` against it as a 64-bit negative number.
    let out = at_el1(0x8400_00ff, 0);
    assert_eq!(out.x0, u64::MAX, "-1, sign-extended");
    let out = at_el1(u64::from(fid::CPU_ON), 7);
    assert_eq!(out.x0 as i64, i64::from(ret::INVALID_PARAMETERS));
}

#[test]
fn features_reports_exactly_what_call_answers() {
    for fid in [
        fid::VERSION,
        fid::CPU_OFF,
        fid::SYSTEM_OFF,
        fid::SYSTEM_RESET,
        fid::FEATURES,
    ] {
        assert_eq!(
            at_el1(u64::from(fid::FEATURES), u64::from(fid)).x0,
            0,
            "{fid:#x} is answered, so PSCI_FEATURES must say so"
        );
    }
    // And one that is not: a kernel must discover the gap here rather
    // than by calling it.
    assert_eq!(
        at_el1(u64::from(fid::FEATURES), u64::from(fid::CPU_SUSPEND)).x0 as i64,
        i64::from(ret::NOT_SUPPORTED)
    );
    assert!(!implemented(fid::CPU_SUSPEND));
}

#[test]
fn a_second_processor_on_a_one_processor_board_does_not_exist() {
    assert_eq!(affinity_index(0, 1), Some(0));
    assert_eq!(affinity_index(1, 1), None);
    assert_eq!(affinity_index(1, 2), Some(1));
    // A target naming another cluster is not this board's processor 0.
    assert_eq!(affinity_index(0x100, 2), None);
    assert_eq!(
        {
            let me = alone(2);
            call(
                El::El1,
                Siblings {
                    cluster: None,
                    cpus: 2,
                    me: &me,
                },
                [u64::from(fid::CPU_ON), 1, 0, 0],
            )
            .x0 as i64
        },
        i64::from(ret::ALREADY_ON)
    );
}

#[test]
fn an_unprivileged_call_is_refused() {
    // PSCI is a firmware interface; a thread has no business calling it.
    assert_eq!(
        {
            let me = alone(1);
            call(
                El::El0,
                Siblings {
                    cluster: None,
                    cpus: 1,
                    me: &me,
                },
                [u64::from(fid::SYSTEM_OFF), 0, 0, 0],
            )
        },
        Outcome::error(ret::NOT_SUPPORTED)
    );
}

#[test]
fn a_conduit_round_trips_through_its_name() {
    for name in Conduit::NAMES {
        let conduit = Conduit::by_name(name).expect("a name this core accepts");
        assert_eq!(conduit.as_str(), *name);
    }
    assert_eq!(Conduit::by_name("psci"), None);
    assert_eq!(Conduit::default(), Conduit::None);
}

/// A board whose processors can see each other, and the four calls that
/// only mean anything on one.
///
/// `CPU_ON` for a processor that is off starts it; for one that is on it
/// is `ALREADY_ON`; for an affinity nobody has it is `INVALID_PARAMETERS`.
/// What "starts it" means here is the *request* — the entry point and the
/// context id land in the target's own lines, and the target applies them
/// itself at its next instruction boundary.
#[test]
fn cpu_on_reaches_a_sibling_through_the_roster() {
    let cluster = Cluster::new();
    let boot = Arc::new(Lines::default());
    let second = Arc::new(Lines::default());
    second.set_powered(false);
    assert!(cluster.join(0, Arc::downgrade(&boot)));
    assert!(cluster.join(1, Arc::downgrade(&second)));
    assert_eq!(cluster.len(), 2);
    assert_eq!(cluster.powered(), 1, "only the boot processor is running");

    let on = |x: [u64; 4]| {
        call(
            El::El1,
            Siblings {
                cluster: Some(&cluster),
                cpus: 2,
                me: &boot,
            },
            x,
        )
    };

    // Before: affinity 1 is OFF, which is 1 and not the constant 0 this
    // call used to answer.
    assert_eq!(on([u64::from(fid::AFFINITY_INFO), 1, 0, 0]).x0, 1);
    assert_eq!(on([u64::from(fid::AFFINITY_INFO), 0, 0, 0]).x0, 0);

    // `CPU_ON(1, entry, context)`.
    let out = on([u64::from(fid::CPU_ON), 1, 0x4020_0000, 0xdead_beef]);
    assert_eq!(out.x0 as i64, i64::from(ret::SUCCESS));
    assert_eq!(out.effect, Effect::None, "nothing for the board to do");
    assert!(second.powered(), "and it is on now");
    assert_eq!(on([u64::from(fid::AFFINITY_INFO), 1, 0, 0]).x0, 0);
    assert_eq!(second.take_start(), Some((0x4020_0000, 0xdead_beef)));
    assert_eq!(second.take_start(), None, "taken once and only once");

    // A second `CPU_ON` for a processor that is on.
    assert_eq!(
        on([u64::from(fid::CPU_ON), 1, 0x4020_0000, 0]).x0 as i64,
        i64::from(ret::ALREADY_ON)
    );
    // And one for an affinity this board has not got.
    assert_eq!(
        on([u64::from(fid::CPU_ON), 2, 0x4020_0000, 0]).x0 as i64,
        i64::from(ret::INVALID_PARAMETERS)
    );
    assert_eq!(
        on([u64::from(fid::AFFINITY_INFO), 2, 0, 0]).x0 as i64,
        i64::from(ret::INVALID_PARAMETERS)
    );
}

/// `CPU_OFF` switches the *caller* off — the half a spin table cannot do
/// at all — and the last processor standing is refused.
#[test]
fn cpu_off_stops_the_caller_and_never_the_last_one() {
    let cluster = Cluster::new();
    let boot = Arc::new(Lines::default());
    let second = Arc::new(Lines::default());
    cluster.join(0, Arc::downgrade(&boot));
    cluster.join(1, Arc::downgrade(&second));
    let off = |me: &Lines| {
        call(
            El::El1,
            Siblings {
                cluster: Some(&cluster),
                cpus: 2,
                me,
            },
            [u64::from(fid::CPU_OFF), 0, 0, 0],
        )
    };
    // Two are running, so the second one may stop.
    assert_eq!(off(&second).x0 as i64, i64::from(ret::SUCCESS));
    assert!(!second.powered());
    assert_eq!(cluster.powered(), 1);
    // The last one may not: a machine with every processor off is a
    // machine nothing can start again.
    assert_eq!(off(&boot).x0 as i64, i64::from(ret::DENIED));
    assert!(boot.powered(), "and it is still running");
}

/// A board with no roster keeps every answer it had, which is the whole
/// of what a spin-table board and `a64-mini` rely on.
#[test]
fn a_board_with_no_roster_answers_the_way_it_always_did() {
    let me = Lines::default();
    let ask = |cpus: u64, x: [u64; 4]| {
        call(
            El::El1,
            Siblings {
                cluster: None,
                cpus,
                me: &me,
            },
            x,
        )
    };
    assert_eq!(ask(2, [u64::from(fid::AFFINITY_INFO), 1, 0, 0]).x0, 0);
    assert_eq!(
        ask(2, [u64::from(fid::CPU_ON), 1, 0, 0]).x0 as i64,
        i64::from(ret::ALREADY_ON)
    );
    assert_eq!(
        ask(1, [u64::from(fid::CPU_ON), 1, 0, 0]).x0 as i64,
        i64::from(ret::INVALID_PARAMETERS)
    );
    assert_eq!(
        ask(2, [u64::from(fid::CPU_OFF), 0, 0, 0]).x0 as i64,
        i64::from(ret::DENIED)
    );
    assert!(me.powered(), "and nothing switched it off");
}

/// An `MPIDR_EL1` value is not an affinity: bit 31 is RES1 and is set on
/// every real one, and a `CPU_ON` `target_cpu` that carries it is not
/// naming a processor.
#[test]
fn an_affinity_is_the_four_fields_and_nothing_else() {
    // What a machine file writes for processor 1 of `arm64-virt-smp`.
    assert_eq!(affinity_of(0x8000_0001), 1);
    assert_eq!(affinity_of(0x8000_0000), 0);
    // Aff1 and Aff2 survive; the `U` and `MT` bits do not.
    assert_eq!(affinity_of(0x8100_0203), 0x0203);
    assert_eq!(affinity_of(0x0000_00ff_00ff_ffff), 0x0000_00ff_00ff_ffff);
    // A target with a bit outside the affinity fields names nothing.
    assert_eq!(target_affinity(0x8000_0001), None);
    assert_eq!(target_affinity(1), Some(1));
    assert_eq!(target_affinity(0x0100_0000), None, "bits 31:24 are zero");
    assert_eq!(target_affinity(0x0000_0100_0000_0000), None, "and 63:40");

    // And the roster is keyed on the affinity, so a core whose `MPIDR` has
    // bit 31 set is still found by a kernel's `CPU_ON(1, …)`.
    let cluster = Cluster::new();
    let lines = Arc::new(Lines::default());
    cluster.join(affinity_of(0x8000_0001), Arc::downgrade(&lines));
    assert!(cluster.find(1).is_some());
    assert!(cluster.find(0x8000_0001).is_none());
}

/// Two processors with one `MPIDR_EL1` is a board that cannot mean
/// anything, and the roster says so rather than picking one.
#[test]
fn one_affinity_belongs_to_one_processor() {
    let cluster = Cluster::new();
    let a = Arc::new(Lines::default());
    let b = Arc::new(Lines::default());
    assert!(cluster.join(7, Arc::downgrade(&a)));
    assert!(!cluster.join(7, Arc::downgrade(&b)));
    // A processor that has been dropped is not one `CPU_ON` can find, and
    // its affinity is free again — the roster holds a `Weak` precisely so
    // that a machine torn down and rebuilt does not accumulate ghosts.
    drop(a);
    assert!(cluster.find(7).is_none());
    assert_eq!(cluster.len(), 0);
    assert!(cluster.join(7, Arc::downgrade(&b)));
}
