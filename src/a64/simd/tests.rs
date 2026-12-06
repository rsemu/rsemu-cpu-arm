use super::*;

/// The four ways to name an arrangement, and the two each of them
/// reserves. `1D` is the interesting one: it is reserved for every
/// lanewise operation and legal for a load, which is why there are two
/// constructors rather than one with a flag.
#[test]
fn the_reserved_arrangements_are_rejected() {
    assert_eq!(
        Arrangement::from_size(0, true),
        Some(Arrangement {
            esize: 0,
            lanes: 16
        })
    );
    assert_eq!(
        Arrangement::from_size(3, true),
        Some(Arrangement { esize: 3, lanes: 2 })
    );
    assert_eq!(Arrangement::from_size(3, false), None, "1D is reserved");
    assert_eq!(
        Arrangement::whole(3, false),
        Some(Arrangement { esize: 3, lanes: 1 }),
        "... but a load may name it"
    );
    assert_eq!(Arrangement::from_sz(true, false), None, "1D again");
    assert_eq!(Arrangement::from_sz(false, false).unwrap().name(), "2s");
    assert_eq!(Arrangement::from_sz(true, true).unwrap().name(), "2d");
    assert_eq!(Arrangement::from_size(1, false).unwrap().name(), "4h");
    // A byte or a halfword lane is not a format this core does arithmetic
    // in: `FEAT_FP16` is absent, and a byte never was one.
    assert!(Arrangement::from_size(0, true).unwrap().prec().is_none());
    assert!(Arrangement::from_size(1, true).unwrap().prec().is_none());
    assert!(Arrangement::from_size(2, true).unwrap().prec().is_some());
}

/// Lane addressing at all four widths, including the doubleword where the
/// obvious `(1 << bits) - 1` mask overflows.
#[test]
fn lanes_are_addressed_at_four_widths() {
    let v = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
    assert_eq!(elem(v, 0, 3), 0x03);
    assert_eq!(elem(v, 1, 3), 0x0706);
    assert_eq!(elem(v, 2, 3), 0x0f0e_0d0c);
    assert_eq!(elem(v, 3, 1), 0x0f0e_0d0c_0b0a_0908);
    // Past the end reads zero rather than panicking: an interpreter must
    // not turn a guest's bad encoding into a host crash.
    assert_eq!(elem(v, 3, 2), 0);
    assert_eq!(set_elem(v, 3, 2, 1), v);

    assert_eq!(set_elem(0, 3, 1, u64::MAX) >> 64, u128::from(u64::MAX));
    assert_eq!(set_elem(u128::MAX, 0, 0, 0) & 0xff, 0);
}

/// `AdvSIMDExpandImm`, against the values DDI 0487 tabulates — including
/// the two that are not a shifted byte at all: the `MSL` forms shift ones
/// in underneath, and the `op == 1, cmode == 0b1110` form turns each bit
/// of the immediate into a byte.
#[test]
fn the_modified_immediate_follows_the_pseudocode() {
    // cmode 0bxxx0: a byte in each 32-bit lane, at four shifts.
    assert_eq!(expand_imm(false, 0b0000, 0xab), Some(0x0000_00ab_0000_00ab));
    assert_eq!(expand_imm(false, 0b0010, 0xab), Some(0x0000_ab00_0000_ab00));
    assert_eq!(expand_imm(false, 0b0100, 0xab), Some(0x00ab_0000_00ab_0000));
    assert_eq!(expand_imm(false, 0b0110, 0xab), Some(0xab00_0000_ab00_0000));
    // cmode 0b10x0: a byte in each 16-bit lane.
    assert_eq!(expand_imm(false, 0b1000, 0xab), Some(0x00ab_00ab_00ab_00ab));
    assert_eq!(expand_imm(false, 0b1010, 0xab), Some(0xab00_ab00_ab00_ab00));
    // cmode 0b110x: `MSL`, which shifts *ones* in.
    assert_eq!(expand_imm(false, 0b1100, 0xab), Some(0x0000_abff_0000_abff));
    assert_eq!(expand_imm(false, 0b1101, 0xab), Some(0x00ab_ffff_00ab_ffff));
    // cmode 0b1110 with `op` clear: the byte, replicated eight times.
    assert_eq!(expand_imm(false, 0b1110, 0xab), Some(0xabab_abab_abab_abab));
    // ... and with `op` set: a bytemask, which is what makes `MOVI D0, #0`
    // and every other lane pattern a compiler wants.
    assert_eq!(expand_imm(true, 0b1110, 0x00), Some(0));
    assert_eq!(expand_imm(true, 0b1110, 0xff), Some(u64::MAX));
    assert_eq!(
        expand_imm(true, 0b1110, 0b1010_0101),
        Some(0xff00_ff00_00ff_00ff),
        "bits 0, 2, 5 and 7 become bytes 0, 2, 5 and 7"
    );
    // cmode 0b1111: the two `FMOV` precisions.
    assert_eq!(expand_imm(false, 0b1111, 0x70), Some(0x3f80_0000_3f80_0000));
    assert_eq!(expand_imm(true, 0b1111, 0x70), Some(0x3ff0_0000_0000_0000));
}

/// `CLS` counts the bits *after* the topmost one that match it, so it is
/// one less than the obvious count and `CLS` of zero is `bits - 1`.
#[test]
fn cls_counts_one_fewer_than_clz() {
    assert_eq!(cls(2, 0), 31);
    assert_eq!(cls(2, u64::MAX), 31);
    assert_eq!(cls(2, 0x8000_0000), 0);
    assert_eq!(cls(2, 0x4000_0000), 0, "the bit after the sign differs");
    assert_eq!(cls(2, 0x2000_0000), 1);
    assert_eq!(clz(2, 0), 32);
    assert_eq!(clz(2, 0x4000_0000), 1);
    assert_eq!(clz(0, 0), 8);
}

/// One rule, three instructions: `REV64`, `REV32` and `REV16` reverse the
/// elements inside a container of their own width.
#[test]
fn the_reversals_are_one_rule_at_three_widths() {
    let v = 0x0706_0504_0302_0100u64;
    assert_eq!(rev_within(v, 0, 3), 0x0001_0203_0405_0607);
    assert_eq!(rev_within(v, 0, 2), 0x0405_0607_0001_0203);
    assert_eq!(rev_within(v, 0, 1), 0x0607_0405_0203_0001);
    assert_eq!(rev_within(v, 1, 3), 0x0100_0302_0504_0706);
}

/// `SSHL`/`USHL` take a *signed byte* as the amount, and an amount past
/// the element width does not wrap: it saturates to zero, or to the sign
/// for the arithmetic form.
#[test]
fn a_register_shift_reads_a_signed_byte() {
    assert_eq!(shl_reg(2, 1, 4, false), 16);
    assert_eq!(shl_reg(2, 16, 0xfc, false), 1, "-4 shifts right");
    assert_eq!(shl_reg(2, 0xffff_ffff, 0xe0, true), 0xffff_ffff, "-32");
    assert_eq!(shl_reg(2, 0xffff_ffff, 0xe0, false), 0, "unsigned, -32");
    assert_eq!(shl_reg(2, 1, 32, false), 0, "left by the width");
    // The amount is the low byte whatever the element width, so a value
    // whose upper bits are set is still read as that byte.
    assert_eq!(shl_reg(0, 1, 0xffff_ff02, false), 4);
}

/// The bit and byte counters, on the patterns where an off-by-one shows.
#[test]
fn the_bit_counters_work_bytewise() {
    assert_eq!(rbit_bytes(0x0102_0408_1020_4080), 0x8040_2010_0804_0201);
    assert_eq!(cnt_bytes(u64::MAX), 0x0808_0808_0808_0808);
    assert_eq!(cnt_bytes(0x0102_0408_1020_4080), 0x0101_0101_0101_0101);
}

/// A comparison writes a mask of the element's own width, which is the
/// thing that makes the result usable by `BSL` without a widening step.
#[test]
fn a_comparison_writes_an_element_wide_mask() {
    assert_eq!(mask_of(true, 0), 0xff);
    assert_eq!(mask_of(true, 2), 0xffff_ffff);
    assert_eq!(mask_of(true, 3), u64::MAX);
    assert_eq!(mask_of(false, 3), 0);
    assert_eq!(cmgt(0, 0x7f, 0x80), 0xff, "signed: 127 > -128");
    assert_eq!(cmhi(0, 0x7f, 0x80), 0, "unsigned: 127 is not above 128");
}

// -----------------------------------------------------------------
// Saturation, against an oracle that is not this file
//
// Unlike the floating-point side, this group has a real one on the host:
// `i8::saturating_add` and its relatives are the same function, written by
// somebody else, and `checked_*` says whether the ideal result fit — which
// is exactly `FPSR.QC`'s input. Where the standard library has no
// equivalent (the doubling multiplies, the rounding shifts) the oracle
// below is the manual's formula evaluated at a **wider integer type**,
// which catches a truncation or an off-by-one in the real path but is not
// an independent implementation, and is not claimed to be.
// -----------------------------------------------------------------

/// Every pair of bytes, four operations, value and flag.
///
/// Exhaustive rather than sampled because it is only 65 536 pairs and
/// because the interesting inputs of a saturating add are exactly the ones
/// a sample misses.
#[test]
fn the_saturating_adds_agree_with_the_host_at_every_byte_pair() {
    for a in 0..=255u32 {
        for b in 0..=255u32 {
            let (x, y) = (u64::from(a), u64::from(b));
            let (sa, sb) = (a as u8 as i8, b as u8 as i8);
            let (ua, ub) = (a as u8, b as u8);

            let (value, sat) = sqadd(0, x, y);
            assert_eq!(value, u64::from(sa.saturating_add(sb) as u8));
            assert_eq!(sat, sa.checked_add(sb).is_none());

            let (value, sat) = uqadd(0, x, y);
            assert_eq!(value, u64::from(ua.saturating_add(ub)));
            assert_eq!(sat, ua.checked_add(ub).is_none());

            let (value, sat) = sqsub(0, x, y);
            assert_eq!(value, u64::from(sa.saturating_sub(sb) as u8));
            assert_eq!(sat, sa.checked_sub(sb).is_none());

            let (value, sat) = uqsub(0, x, y);
            assert_eq!(value, u64::from(ua.saturating_sub(ub)));
            assert_eq!(sat, ua.checked_sub(ub).is_none());
        }
    }
}

/// The same four at the doubleword, where the host type is the whole
/// element and the implementation's `i128` intermediate is the only thing
/// between them.
#[test]
fn the_saturating_adds_agree_with_the_host_at_the_doubleword() {
    const EDGES: &[u64] = &[
        0,
        1,
        2,
        0x7fff_ffff_ffff_fffe,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        u64::MAX,
        u64::MAX - 1,
        0x1234_5678_9abc_def0,
    ];
    for &x in EDGES {
        for &y in EDGES {
            let (sa, sb) = (x as i64, y as i64);
            assert_eq!(
                sqadd(3, x, y),
                (sa.saturating_add(sb) as u64, sa.checked_add(sb).is_none())
            );
            assert_eq!(
                uqadd(3, x, y),
                (x.saturating_add(y), x.checked_add(y).is_none())
            );
            assert_eq!(
                sqsub(3, x, y),
                (sa.saturating_sub(sb) as u64, sa.checked_sub(sb).is_none())
            );
            assert_eq!(
                uqsub(3, x, y),
                (x.saturating_sub(y), x.checked_sub(y).is_none())
            );
        }
    }
}

/// `SUQADD` and `USQADD` read their two operands with *different*
/// signednesses, and swapping them is invisible on most inputs: it shows
/// only where one operand's top bit is set. Exhaustive at the byte, which
/// contains every such case.
#[test]
fn the_mixed_signedness_accumulates_read_each_operand_its_own_way() {
    for acc in 0..=255u32 {
        for src in 0..=255u32 {
            // SUQADD: a signed accumulator, an unsigned addend, a signed
            // clamp.
            let exact = i32::from(acc as u8 as i8) + i32::from(src as u8);
            let (value, sat) = suqadd(0, u64::from(acc), u64::from(src));
            assert_eq!(value, u64::from(exact.clamp(-128, 127) as u8));
            assert_eq!(sat, !(-128..=127).contains(&exact));

            // USQADD: an unsigned accumulator, a signed addend, an
            // unsigned clamp — which is the one that can go *below* zero.
            let exact = i32::from(acc as u8) + i32::from(src as u8 as i8);
            let (value, sat) = usqadd(0, u64::from(acc), u64::from(src));
            assert_eq!(value, u64::from(exact.clamp(0, 255) as u8));
            assert_eq!(sat, !(0..=255).contains(&exact));
        }
    }
}

/// `SQABS` and `SQNEG` saturate at exactly one input, and it is the one an
/// implementation that reuses [`abs`] silently gets wrong: `wrapping_abs`
/// of the most negative value is itself.
#[test]
fn the_saturating_abs_and_neg_clamp_only_at_the_most_negative() {
    for a in 0..=255u32 {
        let value = a as u8 as i8;
        let x = u64::from(a);
        assert_eq!(
            sqabs(0, x),
            (
                u64::from(value.saturating_abs() as u8),
                value.checked_abs().is_none()
            )
        );
        assert_eq!(
            sqneg(0, x),
            (
                u64::from(value.saturating_neg() as u8),
                value.checked_neg().is_none()
            )
        );
    }
    // And at the doubleword, where the sign bit is the register's own.
    assert_eq!(sqabs(3, 1 << 63), (i64::MAX as u64, true));
    assert_eq!(sqneg(3, 1 << 63), (i64::MAX as u64, true));
    assert_eq!(sqneg(3, 1), ((-1i64) as u64, false));
}

/// The eight shifts, at every byte and every amount a byte can name that
/// is not a no-op — evaluated against the same rule at sixteen bits, where
/// nothing overflows and the clamp is explicit.
#[test]
fn the_shifts_round_before_they_shift_and_clamp_after() {
    for a in 0..=255u32 {
        for amount in -9i32..=9 {
            let x = u64::from(a);
            let b = u64::from(amount as i8 as u8);
            let signed = i32::from(a as u8 as i8);
            let unsigned = i32::from(a as u8);
            // The rounding constant belongs to the *right* shift only.
            let round = if amount < 0 { 1 << (-amount - 1) } else { 0 };
            let shift = |v: i32, round: i32| -> i32 {
                if amount >= 0 {
                    if amount >= 31 { 0 } else { v << amount }
                } else {
                    (v + round) >> (-amount).min(31)
                }
            };

            let plain = shift(signed, 0);
            assert_eq!(
                shift_reg(0, x, b, true, false, SatTo::Wrap).0,
                u64::from(plain as u8),
                "SSHL {a:#x} by {amount}"
            );
            let rounded = shift(signed, round);
            assert_eq!(
                shift_reg(0, x, b, true, true, SatTo::Wrap).0,
                u64::from(rounded as u8),
                "SRSHL {a:#x} by {amount}"
            );
            assert_eq!(
                shift_reg(0, x, b, true, false, SatTo::Signed),
                (
                    u64::from(plain.clamp(-128, 127) as u8),
                    !(-128..=127).contains(&plain)
                ),
                "SQSHL {a:#x} by {amount}"
            );
            assert_eq!(
                shift_reg(0, x, b, true, true, SatTo::Signed),
                (
                    u64::from(rounded.clamp(-128, 127) as u8),
                    !(-128..=127).contains(&rounded)
                ),
                "SQRSHL {a:#x} by {amount}"
            );

            let plain = shift(unsigned, 0);
            assert_eq!(
                shift_reg(0, x, b, false, false, SatTo::Wrap).0,
                u64::from(plain as u8),
                "USHL {a:#x} by {amount}"
            );
            let rounded = shift(unsigned, round);
            assert_eq!(
                shift_reg(0, x, b, false, true, SatTo::Wrap).0,
                u64::from(rounded as u8),
                "URSHL {a:#x} by {amount}"
            );
            assert_eq!(
                shift_reg(0, x, b, false, false, SatTo::Unsigned),
                (
                    u64::from(plain.clamp(0, 255) as u8),
                    !(0..=255).contains(&plain)
                ),
                "UQSHL {a:#x} by {amount}"
            );
            assert_eq!(
                shift_reg(0, x, b, false, true, SatTo::Unsigned),
                (
                    u64::from(rounded.clamp(0, 255) as u8),
                    !(0..=255).contains(&rounded)
                ),
                "UQRSHL {a:#x} by {amount}"
            );
            // `SQSHLU` is the asymmetric one: a signed source, an unsigned
            // clamp, so every negative input saturates to zero.
            let plain = shift(signed, 0);
            assert_eq!(
                shift_reg(0, x, b, true, false, SatTo::Unsigned),
                (
                    u64::from(plain.clamp(0, 255) as u8),
                    !(0..=255).contains(&plain)
                ),
                "SQSHLU {a:#x} by {amount}"
            );
        }
    }
}

/// A shift amount is a *signed byte*, so -128 is reachable — and the
/// rounding constant it names, `1 << 127`, is one place beyond what an
/// `i128` holds. Everything past the element width gives the same answer,
/// which is what makes clamping the amount safe rather than approximate.
///
/// The three expectations below were all written wrong the first time, and
/// the manual's pseudocode is why: the rounding constant is added to the
/// *value* before the shift, so a rounding right shift of all-ones is
/// **not** all-ones or zero by symmetry — it is whatever
/// `(value + 2^(sh-1)) >> sh` comes to, which rounds -1 up to 0 and
/// `0xffff_ffff_ffff_ffff` up to 1.
#[test]
fn a_shift_amount_of_minus_one_hundred_and_twenty_eight_is_reachable() {
    for esize in 0..4u32 {
        let bits = 8i32 << esize;
        for amount in [-128i32, -127, -100, -65, -64, -bits] {
            let b = u64::from(amount as i8 as u8);
            // Unsigned and not rounding: every bit has left the element.
            assert_eq!(
                shift_reg(esize, u64::MAX, b, false, false, SatTo::Wrap).0,
                0
            );
            // Signed and not rounding: -1 stays -1 however far it goes.
            assert_eq!(
                shift_reg(esize, u64::MAX, b, true, false, SatTo::Wrap).0,
                trunc(u64::MAX, esize)
            );
            // Signed *and* rounding: -1 rounds up to zero.
            assert_eq!(shift_reg(esize, u64::MAX, b, true, true, SatTo::Wrap).0, 0);
            // Unsigned and rounding: all-ones is one below the element's
            // modulus, so it rounds up to 1 at exactly the element width
            // and to 0 at anything wider.
            let want = u64::from(amount == -bits);
            assert_eq!(
                shift_reg(esize, u64::MAX, b, false, true, SatTo::Wrap).0,
                want,
                "URSHL all-ones by {amount} at esize {esize}"
            );
        }
    }
    // A left shift by the whole width is zero when it wraps and a clamp
    // when it saturates — and zero either way if the value was zero.
    assert_eq!(shift_by(0, 1, 8, false, false, SatTo::Wrap), (0, false));
    assert_eq!(shift_by(0, 1, 8, true, false, SatTo::Signed), (127, true));
    assert_eq!(shift_by(0, 0, 100, true, false, SatTo::Signed), (0, false));
}

/// The halving adds keep the carry that an ordinary add throws away, and
/// **none of them saturates** — which is why they are the six operations
/// in this section that return a value rather than a pair.
#[test]
fn the_halving_adds_keep_the_carry_and_never_saturate() {
    for a in 0..=255u32 {
        for b in 0..=255u32 {
            let (x, y) = (u64::from(a), u64::from(b));
            let (sa, sb) = (i32::from(a as u8 as i8), i32::from(b as u8 as i8));
            let (ua, ub) = (i32::from(a as u8), i32::from(b as u8));
            assert_eq!(
                halve(0, x, y, true, false, false),
                ((sa + sb) >> 1) as u64 & 0xff
            );
            assert_eq!(
                halve(0, x, y, false, false, false),
                ((ua + ub) >> 1) as u64 & 0xff
            );
            assert_eq!(
                halve(0, x, y, true, true, false),
                ((sa + sb + 1) >> 1) as u64 & 0xff
            );
            assert_eq!(
                halve(0, x, y, false, true, false),
                ((ua + ub + 1) >> 1) as u64 & 0xff
            );
            assert_eq!(
                halve(0, x, y, true, false, true),
                ((sa - sb) >> 1) as u64 & 0xff
            );
            assert_eq!(
                halve(0, x, y, false, false, true),
                ((ua - ub) >> 1) as u64 & 0xff
            );
        }
    }
    // `UHADD` of two maxima is the case that shows the carry is kept:
    // 0xff + 0xff halved is 0xff, not 0x7f.
    assert_eq!(halve(0, 0xff, 0xff, false, false, false), 0xff);
}

/// The doubling multiplies, against the host's `saturating_mul` at twice
/// the width — which is a genuine oracle for the *long* form, because
/// `(a as i64).saturating_mul(b as i64).saturating_mul(2)` is exactly
/// `SignedSat(2 * a * b, 64)` and is somebody else's code.
#[test]
fn the_doubling_multiplies_saturate_only_at_the_two_extremes() {
    const EDGES: &[i32] = &[
        0,
        1,
        -1,
        2,
        -2,
        32767,
        -32768,
        i32::MAX,
        i32::MIN,
        0x1234_5678,
        -0x1234_5678,
    ];
    // 16 -> 32, where `i64` holds the doubled product exactly and no
    // clamp happens before the architecture's own. Saturating the oracle
    // *first* is precisely the bug this expectation started with: the
    // pre-clamped product's top half is 0x7fff, which looks like an
    // honest result rather than a saturated one.
    for &a in EDGES {
        for &b in EDGES {
            let (a, b) = (a as i16, b as i16);
            let (x, y) = (u64::from(a as u16), u64::from(b as u16));
            let exact = 2 * i64::from(a) * i64::from(b);
            let bounded = |v: i64| -> (u64, bool) {
                (
                    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as u32 as u64,
                    !(i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v),
                )
            };
            assert_eq!(sqdmull(1, x, y), bounded(exact));
            let narrow = |v: i64| -> (u64, bool) {
                (
                    v.clamp(-32768, 32767) as i16 as u16 as u64,
                    !(-32768..=32767).contains(&v),
                )
            };
            assert_eq!(sqdmulh(1, x, y, false), narrow(exact >> 16));
            assert_eq!(sqdmulh(1, x, y, true), narrow((exact + (1 << 15)) >> 16));
        }
    }
    // 32 -> 64, where only the pair of most negative values saturates.
    for &a in EDGES {
        for &b in EDGES {
            let (x, y) = (u64::from(a as u32), u64::from(b as u32));
            let exact = i64::from(a).saturating_mul(i64::from(b)).saturating_mul(2);
            assert_eq!(
                sqdmull(2, x, y),
                (exact as u64, a == i32::MIN && b == i32::MIN)
            );
        }
    }
}

/// The narrowing family, halfword to byte, at every source value and every
/// shift — the group where a signed source and an unsigned destination
/// meet, and where an implementation that reads the source at the
/// destination's width loses the top half silently.
#[test]
fn the_narrowing_shifts_read_a_wide_source_and_bound_a_narrow_result() {
    for a in 0..=0xffffu32 {
        for shift in 0..=8u32 {
            let x = u64::from(a);
            let signed = i32::from(a as u16 as i16);
            let unsigned = i32::from(a as u16);
            let round = if shift > 0 { 1 << (shift - 1) } else { 0 };

            // SHRN / RSHRN: no bound at all.
            assert_eq!(
                shift_narrow(0, x, shift, false, false, SatTo::Wrap).0,
                ((unsigned >> shift) & 0xff) as u64
            );
            assert_eq!(
                shift_narrow(0, x, shift, false, true, SatTo::Wrap).0,
                (((unsigned + round) >> shift) & 0xff) as u64
            );
            // SQSHRN / SQRSHRN: a signed source, a signed byte.
            let exact = signed >> shift;
            assert_eq!(
                shift_narrow(0, x, shift, true, false, SatTo::Signed),
                (
                    exact.clamp(-128, 127) as u8 as u64,
                    !(-128..=127).contains(&exact)
                )
            );
            let exact = (signed + round) >> shift;
            assert_eq!(
                shift_narrow(0, x, shift, true, true, SatTo::Signed),
                (
                    exact.clamp(-128, 127) as u8 as u64,
                    !(-128..=127).contains(&exact)
                )
            );
            // UQSHRN: an unsigned source, an unsigned byte.
            let exact = unsigned >> shift;
            assert_eq!(
                shift_narrow(0, x, shift, false, false, SatTo::Unsigned),
                (exact.clamp(0, 255) as u64, exact > 255)
            );
            // SQSHRUN: the asymmetric one — signed in, unsigned out, so a
            // negative source saturates to zero rather than wrapping to a
            // large byte.
            let exact = signed >> shift;
            assert_eq!(
                shift_narrow(0, x, shift, true, false, SatTo::Unsigned),
                (exact.clamp(0, 255) as u64, !(0..=255).contains(&exact))
            );
        }
    }
}

/// The extract-narrows are the narrowing shifts by nothing, and the three
/// of them differ only in how the source is read and where it is bounded.
#[test]
fn the_extract_narrows_are_a_narrowing_shift_of_zero() {
    // SQXTN: 0x1234 does not fit a signed byte.
    assert_eq!(
        shift_narrow(0, 0x1234, 0, true, false, SatTo::Signed),
        (127, true)
    );
    assert_eq!(
        shift_narrow(0, 0xffff, 0, true, false, SatTo::Signed),
        (0xff, false),
        "-1 fits"
    );
    // UQXTN reads the same bits as 65535, which does not fit.
    assert_eq!(
        shift_narrow(0, 0xffff, 0, false, false, SatTo::Unsigned),
        (0xff, true)
    );
    // SQXTUN reads -1 and clamps it to zero.
    assert_eq!(
        shift_narrow(0, 0xffff, 0, true, false, SatTo::Unsigned),
        (0, true)
    );
    // And at the widest pair, a doubleword down to a word.
    assert_eq!(
        shift_narrow(2, 0x8000_0000_0000_0000, 0, true, false, SatTo::Signed),
        (0x8000_0000, true)
    );
    assert_eq!(
        shift_narrow(2, 0xffff_ffff, 0, false, false, SatTo::Unsigned),
        (0xffff_ffff, false),
        "the widest word fits a word"
    );
}

/// The bounds themselves, at the doubleword, where the obvious
/// `(1 << bits) - 1` overflows and a `u64` cannot hold the signed range.
#[test]
fn the_bounds_are_right_at_the_widest_element() {
    assert_eq!(SatTo::Signed.apply(i128::MAX, 3), (i64::MAX as u64, true));
    assert_eq!(SatTo::Signed.apply(i128::MIN, 3), (i64::MIN as u64, true));
    assert_eq!(SatTo::Unsigned.apply(i128::MAX, 3), (u64::MAX, true));
    assert_eq!(SatTo::Unsigned.apply(-1, 3), (0, true));
    assert_eq!(
        SatTo::Unsigned.apply(i128::from(u64::MAX), 3),
        (u64::MAX, false)
    );
    assert_eq!(
        SatTo::Signed.apply(i128::from(i64::MIN), 3),
        (i64::MIN as u64, false)
    );
    // Wrapping keeps the low bits and never reports a saturation, which is
    // what makes `SHRN` and `SSHL` members of the same family.
    assert_eq!(SatTo::Wrap.apply(0x1234, 0), (0x34, false));
}

/// `FABD` is one operation rather than a subtract and an `FABS`, and the
/// difference shows on a signalling NaN — which the subtract quietens
/// while raising `Invalid`, and which an `FABS` afterwards would then
/// strip the sign of.
#[test]
fn fabd_is_one_operation() {
    let env = Env::ARM;
    let (value, flags) = fabd(
        Prec::Double,
        0x4000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        env,
    );
    assert_eq!(value, 0x3ff0_0000_0000_0000, "|2.0 - 1.0|");
    assert!(flags.is_empty());
    // The other way round gives the same magnitude, which is the point.
    let (value, _) = fabd(
        Prec::Double,
        0x3ff0_0000_0000_0000,
        0x4000_0000_0000_0000,
        env,
    );
    assert_eq!(value, 0x3ff0_0000_0000_0000);
    // Infinity minus infinity is Invalid, and the NaN it produces is what
    // comes out — not a NaN with its sign cleared afterwards.
    let inf = 0x7ff0_0000_0000_0000;
    let (_, flags) = fabd(Prec::Double, inf, inf, env);
    assert!(flags.contains(Flags::INVALID));
}

/// IEEE 754 §5.11: `=` is a quiet predicate and `>` and `>=` are
/// signalling ones, so a quiet NaN raises `Invalid` on `FCMGT` and not on
/// `FCMEQ`. Getting this backwards is invisible until a guest enables the
/// trap or reads `FPSR`.
#[test]
fn the_ordering_predicates_signal_and_equality_does_not() {
    let env = Env::ARM;
    let qnan = 0x7ff8_0000_0000_0000;
    let one = 0x3ff0_0000_0000_0000;
    let (held, flags) = fcompare(Prec::Double, qnan, one, FpCmp::Eq, env);
    assert!(!held);
    assert!(flags.is_empty(), "FCMEQ is quiet on a quiet NaN");
    let (held, flags) = fcompare(Prec::Double, qnan, one, FpCmp::Gt, env);
    assert!(!held);
    assert!(flags.contains(Flags::INVALID), "FCMGT signals");
    // The absolute forms compare magnitudes.
    let minus_two = 0xc000_0000_0000_0000;
    assert!(!fcompare(Prec::Double, minus_two, one, FpCmp::Gt, env).0);
    assert!(fcompare(Prec::Double, minus_two, one, FpCmp::AbsGt, env).0);
    // And a zero of either sign compares equal to the other.
    assert!(fcompare(Prec::Double, 0, 1 << 63, FpCmp::Eq, env).0);
    assert!(fcompare(Prec::Double, 0, 1 << 63, FpCmp::Ge, env).0);
    assert!(!fcompare(Prec::Double, 0, 1 << 63, FpCmp::Gt, env).0);
}

/// [`add_narrow`] against the arithmetic written out longhand, over every
/// pair of byte-destination inputs there is.
///
/// Exhaustive at the byte because it can be: 2^32 pairs is too many, but
/// the two edges that matter — the exact half, and the rounding constant
/// carrying out of the top — are both in the 16-bit source space, and an
/// exhaustive sweep of one operand against a set of interesting others
/// covers them without asserting a formula twice.
#[test]
fn a_halving_narrow_is_the_top_half_of_a_wrapping_sum() {
    let others = [
        0u64, 1, 0x7f, 0x80, 0xff, 0x100, 0x180, 0x7fff, 0x8000, 0xff00, 0xfffe, 0xffff,
    ];
    for a in 0..=0xffffu64 {
        for b in others {
            for subtract in [false, true] {
                let sum = if subtract {
                    a.wrapping_sub(b) & 0xffff
                } else {
                    (a + b) & 0xffff
                };
                assert_eq!(
                    add_narrow(0, a, b, false, subtract),
                    sum >> 8,
                    "{a:#x} {b:#x} subtract={subtract}"
                );
                // The rounding constant is added at the *wide* width and
                // wraps there, which is the whole of what `R` means.
                assert_eq!(
                    add_narrow(0, a, b, true, subtract),
                    ((sum + 0x80) & 0xffff) >> 8,
                    "{a:#x} {b:#x} subtract={subtract}, rounding"
                );
            }
        }
    }
    // One case at each of the other two widths, so a byte-shaped constant
    // that happened to work here cannot pass for the whole function.
    assert_eq!(add_narrow(1, 0x0001_8000, 0x0001_8000, false, false), 3);
    assert_eq!(add_narrow(1, 0xffff_ffff, 0xffff_ffff, true, false), 0);
    assert_eq!(
        add_narrow(
            2,
            0x0000_0001_8000_0000,
            0x0000_0001_8000_0000,
            false,
            false
        ),
        3
    );
    assert_eq!(
        add_narrow(2, u64::MAX, u64::MAX, true, false),
        0,
        "the wide sum wraps and so does the rounding constant"
    );
}
