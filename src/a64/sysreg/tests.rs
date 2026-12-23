use super::*;

/// An output outside [`SysRegs::timers_armed`] is low at every count —
/// which is the whole of what lets a caller skip computing the count.
#[test]
fn a_timer_that_is_not_armed_never_asserts() {
    let mut noise = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        noise ^= noise << 13;
        noise ^= noise >> 7;
        noise ^= noise << 17;
        noise
    };
    let mut sys = SysRegs::new();
    let (mut asserted, mut idle) = (0u32, 0u32);
    for _ in 0..100_000 {
        let r = next();
        // Every combination of the control bits, including the read-only
        // `ISTATUS` a guest might have written back.
        sys.cntp_ctl = r & 7;
        sys.cntv_ctl = (r >> 3) & 7;
        let count = next() >> ((r >> 6) % 64);
        sys.cntp_cval = count.wrapping_add((next() % 64).wrapping_sub(32));
        sys.cntv_cval = next();
        let levels = sys.timer_levels(count);
        let armed = sys.timers_armed();
        assert_eq!(
            levels & !armed,
            0,
            "ctl {:#x}/{:#x}: an output asserts that is not armed",
            sys.cntp_ctl,
            sys.cntv_ctl
        );
        asserted += u32::from(levels != 0);
        idle += u32::from(armed != 0 && levels == 0);
    }
    // Both halves of the claim were exercised: armed timers that assert,
    // and armed timers that do not yet.
    assert!(asserted > 10_000 && idle > 10_000, "{asserted} {idle}");
}

/// [`SysRegs::timer_edge`] is the first cycle at which an output differs
/// from what it is now — checked by walking the cycle count up to it.
#[test]
fn the_timer_edge_is_the_first_cycle_an_output_changes_on() {
    for div in [1u64, 16] {
        // Rising a few counts ahead, already risen, masked, disabled,
        // rising further out — and **falling**: a comparator just short
        // of half the circle away leaves an output that is asserting now
        // and stops nine counts later.
        let falling = (1u64 << 63) + 9;
        for (ctl, ahead) in [(1u64, 5u64), (1, 0), (3, 5), (0, 5), (1, 37), (1, falling)] {
            let mut sys = SysRegs::new();
            let cycles = 1_000u64;
            sys.cntp_ctl = ctl;
            sys.cntp_cval = (cycles / div).wrapping_add(ahead);
            let now = sys.timer_levels(cycles / div);
            let edge = sys.timer_edge(cycles, div);
            let limit = cycles + 64 * div;
            let first = (cycles..limit).find(|c| sys.timer_levels(c / div) != now);
            match first {
                Some(at) => assert_eq!(edge, at, "ctl {ctl}, {ahead} ahead, div {div}"),
                None => assert!(edge >= limit, "ctl {ctl}, {ahead} ahead, div {div}"),
            }
        }
    }
}

/// Only the generic timer's counter and timer views are gated, and each by
/// the bit DDI 0487 D11.2 names. A gate on the wrong row would either open
/// something EL0 must not reach or shut something a `vDSO` needs.
#[test]
fn only_the_timer_rows_are_gated() {
    for spec in SYSREGS {
        let want = match spec.reg {
            // Either counter enable opens the frequency: its read traps
            // only with both clear.
            SysReg::Cntfrq => cntkctl::EL0PCTEN | cntkctl::EL0VCTEN,
            SysReg::Cntpct => cntkctl::EL0PCTEN,
            SysReg::Cntvct => cntkctl::EL0VCTEN,
            SysReg::CntpTval | SysReg::CntpCtl | SysReg::CntpCval => cntkctl::EL0PTEN,
            SysReg::CntvTval | SysReg::CntvCtl | SysReg::CntvCval => cntkctl::EL0VTEN,
            _ => 0,
        };
        assert_eq!(spec.el0_gate, want, "{:?} has the wrong EL0 gate", spec.reg);
        assert_eq!(
            spec.el0_gate & !cntkctl::ACTED_ON,
            0,
            "{:?} names a CNTKCTL_EL1 bit this core does not act on",
            spec.reg
        );
    }
}

/// The three read-only shapes are three, and each row has the one the
/// architecture gives it. `El0Ro` is read-only *at EL0* — `TPIDRRO_EL0` is
/// the register the name is about, and a kernel writing it at EL1 is the
/// whole point of it — while `AllRo` is read-only everywhere.
#[test]
fn the_read_only_shapes_do_not_collapse_into_each_other() {
    assert!(Access::El0Ro.writable_at(El::El1));
    assert!(!Access::El0Ro.writable_at(El::El0));
    assert!(!Access::AllRo.writable_at(El::El1));
    assert!(Access::AllRo.readable_at(El::El0));
    assert!(!Access::El1Ro.readable_at(El::El0));

    let of = |reg| SYSREGS.iter().find(|s| s.reg == reg).unwrap().access;
    assert_eq!(of(SysReg::TpidrroEl0), Access::El0Ro);
    for reg in [SysReg::Ctr, SysReg::Dczid, SysReg::Cntpct, SysReg::Cntvct] {
        assert_eq!(of(reg), Access::AllRo, "{reg:?} must be read-only at EL1");
    }
    assert_eq!(of(SysReg::Cntfrq), Access::El0Ro, "EL1 programs it");
}

/// `ISTATUS` is `ENABLE && (count - cval >= 0)` and the output is that with
/// `IMASK` clear — all three, and the table is small enough to write out.
#[test]
fn the_timer_output_needs_every_one_of_its_three_bits() {
    use cntctl::{ENABLE, IMASK};
    // Met, enabled, unmasked.
    assert_eq!(timer_ctl(ENABLE, 10, 10), ENABLE | cntctl::ISTATUS);
    assert!(timer_output(ENABLE, 10, 10));
    // Masked: the status still reads, the output does not assert.
    assert_eq!(
        timer_ctl(ENABLE | IMASK, 10, 10),
        ENABLE | IMASK | cntctl::ISTATUS
    );
    assert!(!timer_output(ENABLE | IMASK, 10, 10));
    // Disabled: no status at all, whatever the comparator says.
    assert_eq!(timer_ctl(0, 0, 1000), 0);
    assert!(!timer_output(0, 0, 1000));
    // Enabled but not yet met.
    assert_eq!(timer_ctl(ENABLE, 1000, 10), ENABLE);
    assert!(!timer_output(ENABLE, 1000, 10));
}

#[test]
fn encodings_are_unique() {
    for (i, a) in SYSREGS.iter().enumerate() {
        for b in &SYSREGS[i + 1..] {
            assert_ne!(
                a.enc, b.enc,
                "{:?} and {:?} share an encoding",
                a.reg, b.reg
            );
        }
    }
}

/// The encodings, checked against the instruction words a real assembler
/// emits. `mrs x0, sctlr_el1` is `0xd5381000`, and bits 20:5 of that word
/// are the key the table is built on.
#[test]
fn encodings_match_assembled_instructions() {
    let key = |word: u32| ((word >> 5) & 0xffff) as u16;
    assert_eq!(lookup(key(0xd538_1000)).unwrap().reg, SysReg::Sctlr);
    assert_eq!(lookup(key(0xd538_2000)).unwrap().reg, SysReg::Ttbr0);
    assert_eq!(lookup(key(0xd538_2020)).unwrap().reg, SysReg::Ttbr1);
    assert_eq!(lookup(key(0xd538_2040)).unwrap().reg, SysReg::Tcr);
    assert_eq!(lookup(key(0xd538_c000)).unwrap().reg, SysReg::Vbar);
    assert_eq!(lookup(key(0xd538_4020)).unwrap().reg, SysReg::Elr);
    // The generic timer, every row of it. These are the encodings that
    // decide whether a guest's `mrs x0, cntvct_el0` reaches the counter or
    // is UNDEFINED, and getting one `CRm` wrong would be invisible to any
    // test built out of this table.
    assert_eq!(lookup(key(0xd53b_e000)).unwrap().reg, SysReg::Cntfrq);
    assert_eq!(lookup(key(0xd53b_e020)).unwrap().reg, SysReg::Cntpct);
    assert_eq!(lookup(key(0xd53b_e040)).unwrap().reg, SysReg::Cntvct);
    assert_eq!(lookup(key(0xd538_e100)).unwrap().reg, SysReg::Cntkctl);
    assert_eq!(lookup(key(0xd53b_e200)).unwrap().reg, SysReg::CntpTval);
    assert_eq!(lookup(key(0xd53b_e220)).unwrap().reg, SysReg::CntpCtl);
    assert_eq!(lookup(key(0xd53b_e240)).unwrap().reg, SysReg::CntpCval);
    assert_eq!(lookup(key(0xd53b_e300)).unwrap().reg, SysReg::CntvTval);
    assert_eq!(lookup(key(0xd53b_e320)).unwrap().reg, SysReg::CntvCtl);
    assert_eq!(lookup(key(0xd53b_e340)).unwrap().reg, SysReg::CntvCval);
    assert_eq!(lookup(key(0xd538_5200)).unwrap().reg, SysReg::Esr);
    assert_eq!(lookup(key(0xd538_a200)).unwrap().reg, SysReg::Mair);
    assert_eq!(lookup(key(0xd53b_d040)).unwrap().reg, SysReg::TpidrEl0);
}

#[test]
fn spsr_round_trips_through_pstate() {
    let mut regs = SysRegs::new();
    regs.nzcv = Nzcv::new(true, false, true, false);
    regs.daif = daif::I;
    regs.el = El::El1;
    regs.spsel = true;
    let saved = regs.spsr();
    assert_eq!(saved & 0xf, 0b0101, "EL1h");

    let mut other = SysRegs::new();
    assert!(other.restore_pstate(saved));
    assert_eq!(other.nzcv, regs.nzcv);
    assert_eq!(other.daif, regs.daif);
    assert_eq!(other.el, El::El1);
    assert!(other.spsel);

    // A return to EL0 uses SP_EL0 whatever SPSel held.
    assert!(other.restore_pstate(0));
    assert_eq!(other.el, El::El0);
    assert!(!other.sp_is_el1());
}

#[test]
fn an_aarch32_return_is_refused() {
    let mut regs = SysRegs::new();
    // M[4] set: a return to AArch32, which this core does not implement.
    assert!(!regs.restore_pstate(1 << 4));
    // EL2h: a level this core does not have.
    assert!(!regs.restore_pstate(0b1001));
}

#[test]
fn el0_ignores_spsel() {
    let mut regs = SysRegs::new();
    regs.el = El::El0;
    regs.spsel = true;
    regs.sp_el0 = 0x1000;
    regs.sp_el1 = 0x2000;
    assert_eq!(regs.sp(), 0x1000);
    regs.set_sp(0x1008);
    assert_eq!(regs.sp_el0, 0x1008);
    assert_eq!(regs.sp_el1, 0x2000);
}
