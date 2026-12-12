use super::*;

/// [`decode`] is [`scan`] remembered, so the two must agree — on a hit, on
/// a miss, on a slot another word has just evicted, and across feature
/// sets sharing one slot.
///
/// Every row's own fixed bits with the free ones varied, and words nothing
/// allocates, each asked under four feature sets in an interleaved order:
/// the second pass asks every question again after the memo has been
/// through the whole corpus, so most of its slots have been evicted and
/// refilled in between and the rest are hits.
#[test]
fn the_decode_memo_agrees_with_the_table_scan() {
    let sets = [
        Features::NONE,
        Features::ALL,
        Features {
            lse: true,
            ..Features::NONE
        },
        Features {
            crc32: true,
            fp: true,
            advsimd: true,
            ..Features::NONE
        },
        Features {
            pauth: true,
            ..Features::NONE
        },
    ];
    let mut words = alloc::vec::Vec::new();
    let mut noise = 0x9e37_79b9_7f4a_7c15u64;
    for row in TABLE {
        for _ in 0..24 {
            // xorshift64: deterministic, and every free bit gets varied.
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            words.push(row.bits | (noise as u32 & !row.mask));
            words.push(noise as u32);
        }
    }
    // Two words that share a slot, so a feature set and a word both get
    // evicted by a neighbour at least once whatever the corpus did.
    let twin = (0u32..)
        .find(|w| *w != 0 && memo_index(*w) == memo_index(0))
        .expect("some word shares a slot with zero");
    words.extend([0, twin, 0, twin]);
    let mut hits = 0usize;
    for _pass in 0..2 {
        for (n, &word) in words.iter().enumerate() {
            for k in 0..sets.len() {
                let features = sets[(n + k) % sets.len()];
                let want = scan(word, features).map(|i| &TABLE[i]);
                let got = decode(word, features);
                assert_eq!(
                    got.map(::core::ptr::from_ref),
                    want.map(::core::ptr::from_ref),
                    "{word:#010x} under {features:?}"
                );
                // And again, which is a hit unless another test's thread
                // took the slot in between.
                assert_eq!(
                    decode(word, features).map(::core::ptr::from_ref),
                    want.map(::core::ptr::from_ref),
                    "{word:#010x} under {features:?}, remembered"
                );
                hits += usize::from(want.is_some());
            }
        }
    }
    assert!(hits > TABLE.len(), "the corpus decoded almost nothing");
}

/// The busiest index bucket must leave room.
///
/// [`build_index`] already panics during const evaluation if a bucket
/// overflows, so an overflow is a build break rather than a silently
/// truncated table. But a build break at the moment somebody adds a row is
/// a poor place to discover there was no margin, so this reports the
/// margin while there still is one.
#[test]
fn the_busiest_decode_bucket_has_headroom() {
    let busiest = INDEX.iter().map(|b| b.len as usize).max().unwrap_or(0);
    // `cpu-arm-a64` does not imply `std`, and the per-feature sweep builds
    // exactly that configuration -- the only one that compiles this core
    // with no `std` underneath it. The assertion below is the test; this
    // only reports how much room is left, so it is gated rather than the
    // margin being left unreported in a build that can print.
    #[cfg(feature = "std")]
    std::println!("busiest bucket: {busiest} of {BUCKET_CAP}");
    assert!(
        busiest + 16 <= BUCKET_CAP,
        "the busiest decode bucket holds {busiest} of {BUCKET_CAP} rows: \
             raise BUCKET_CAP before adding more"
    );
}

/// Every row must be reachable: the index buckets on bits 28:25, and a row
/// that no bucket accepted would be an instruction the table declares and
/// `decode` can never return.
#[test]
fn every_row_is_indexed() {
    for (i, row) in TABLE.iter().enumerate() {
        let found = INDEX
            .iter()
            .any(|b| b.rows[..b.len as usize].contains(&(i as u16)));
        assert!(found, "row {i} ({:?}) is in no bucket", row.op);
    }
}

/// A row whose `bits` set a bit its `mask` leaves free can never match.
#[test]
fn bits_are_covered_by_masks() {
    for row in TABLE {
        assert_eq!(
            row.bits & !row.mask,
            0,
            "{:?} fixes a bit outside its mask",
            row.op
        );
    }
}

/// Two rows that accept the same word would make decoding depend on table
/// order in a way the table does not show. There are exactly two places
/// where A64's own encoding forces that, and both are listed rather than
/// waved through.
///
/// * The generic `HINT` row: `NOP` and its named relatives are more
///   specific spellings of encodings it also accepts, and they precede it.
/// * The Advanced SIMD **modified immediate** encodings, which are the
///   shift-by-immediate encodings with `immh == 0b0000`. "`immh` is
///   non-zero" is not a mask, so the more specific rows — the ones that
///   *do* fix `immh` — come first and the general ones follow.
#[test]
fn no_unintended_overlap() {
    // `(earlier, later)`: the earlier format's rows are the more specific
    // spelling and must precede the later's, which the index check below
    // enforces.
    const ORDERED: &[(Fmt, Fmt)] = &[
        (Fmt::VecModImm, Fmt::VecShiftImm),
        (Fmt::VecModImm, Fmt::VecShiftLong),
        (Fmt::VecModImm, Fmt::VecShiftNarrow),
        // `DC CVAP` is a `SYS` encoding a part with FEAT_DPB names.
        (Fmt::SysDc, Fmt::SysOp),
        // `BFCVT` is `FCVT` with the destination type `FCVT` leaves
        // unallocated, and FP16's `FMOV Vd.<T>, #imm` a modified immediate.
        (Fmt::Bf16Cvt, Fmt::FpCvt),
        (Fmt::Fp16Imm, Fmt::VecShiftImm),
    ];
    for (i, a) in TABLE.iter().enumerate() {
        for b in &TABLE[i + 1..] {
            let common = a.mask & b.mask;
            if a.bits & common != b.bits & common {
                continue;
            }
            let hint = a.op == Op::Hint || b.op == Op::Hint;
            let ordered = ORDERED.contains(&(a.fmt, b.fmt));
            assert!(
                hint || ordered,
                "{:?} and {:?} accept the same encodings",
                a.op,
                b.op
            );
        }
    }
}

/// The sanctioned overlap only works in one direction, so assert the
/// direction rather than trusting the file's layout: every
/// modified-immediate row precedes every shift-by-immediate one.
#[test]
fn the_modified_immediate_rows_come_first() {
    let last_mod = TABLE.iter().rposition(|r| r.fmt == Fmt::VecModImm);
    let first_shift = TABLE.iter().position(|r| {
        matches!(
            r.fmt,
            Fmt::VecShiftImm | Fmt::VecShiftLong | Fmt::VecShiftNarrow
        )
    });
    let (Some(last_mod), Some(first_shift)) = (last_mod, first_shift) else {
        panic!("both encoding groups should be in the table");
    };
    assert!(
        last_mod < first_shift,
        "a shift-by-immediate row precedes a modified-immediate one, so \
             `MOVI` would decode as a shift of zero"
    );
}

#[test]
fn decode_bit_masks_matches_the_manual() {
    // N=1, immr=0, imms=0: a single set bit.
    assert_eq!(decode_bit_masks(1, 0, 0, true, 64).unwrap().0, 1);
    // N=1, imms=0b111110: 63 set bits.
    assert_eq!(
        decode_bit_masks(1, 0b111110, 0, true, 64).unwrap().0,
        0x7fff_ffff_ffff_ffff
    );
    // N=0, imms=0b110000, immr=0 on 32 bits: `NOT(imms)` has its highest
    // set bit at 3, so the element is 8 bits wide with one bit set, and it
    // replicates to 0x01010101.
    assert_eq!(
        decode_bit_masks(0, 0b110000, 0, true, 32).unwrap().0,
        0x0101_0101
    );
    // The element width comes from `NOT(imms)`, not from `imms`: with
    // `imms == 0` the element is the whole 32 bits and the mask is one bit.
    assert_eq!(decode_bit_masks(0, 0, 0, true, 32).unwrap().0, 1);
    // The all-ones element is UNDEFINED for a logical immediate.
    assert!(decode_bit_masks(1, 0b111111, 0, true, 64).is_none());
    // N=1 on a 32-bit operation asks for a 64-bit element.
    assert!(decode_bit_masks(1, 0, 0, true, 32).is_none());
}

#[test]
fn add_with_carry_sets_c_and_v_independently() {
    // 32-bit: 0x7fffffff + 1 overflows signed but does not carry.
    let (r, f) = add_with_carry(0x7fff_ffff, 1, false, 32);
    assert_eq!(r, 0x8000_0000);
    assert!(f.v() && !f.c() && f.n() && !f.z());
    // 0xffffffff + 1 carries but does not overflow signed.
    let (r, f) = add_with_carry(0xffff_ffff, 1, false, 32);
    assert_eq!(r, 0);
    assert!(f.c() && !f.v() && f.z());
    // 64-bit carry out, the case the widened-sum shortcut cannot take.
    let (r, f) = add_with_carry(u64::MAX, 1, false, 64);
    assert_eq!(r, 0);
    assert!(f.c() && !f.v() && f.z());
    // `SUBS x0, x5, x5`: zero, and carry set because there was no borrow.
    let (r, f) = add_with_carry(5, !5, true, 64);
    assert_eq!(r, 0);
    assert!(f.c() && f.z());
}

#[test]
fn conditions_follow_the_pseudocode() {
    let z = Nzcv::new(false, true, false, false);
    assert!(Cond::EQ.holds(z));
    assert!(!Cond::NE.holds(z));
    // `NV` is *always*, not never.
    assert!(Cond::NV.holds(z));
    assert!(Cond::AL.holds(z));
    let neg = Nzcv::new(true, false, false, false);
    assert!(Cond::LT.holds(neg));
    assert!(!Cond::GE.holds(neg));
}

#[test]
fn features_gate_decoding() {
    // `cas x0, x1, [x2]` needs FEAT_LSE.
    let word = 0xc8a0_7c41;
    assert!(decode(word, Features::NONE).is_none());
    assert_eq!(decode(word, Features::ALL).unwrap().op, Op::CasX);
    // `crc32b w0, w1, w2` needs FEAT_CRC32.
    let word = 0x1ac2_4020;
    assert!(decode(word, Features::NONE).is_none());
    assert_eq!(decode(word, Features::ALL).unwrap().op, Op::Crc32b);
}

#[test]
fn known_encodings_decode() {
    let cases: &[(u32, Op)] = &[
        (0xd503201f, Op::Nop),
        (0xd65f03c0, Op::Ret),
        (0x14000000, Op::B),
        (0x54000000, Op::Bcond),
        (0x910003fd, Op::AddImm),   // mov x29, sp
        (0xf9400000, Op::LdrXImm),  // ldr x0, [x0]
        (0xa9bf7bfd, Op::StpXPre),  // stp x29, x30, [sp, #-16]!
        (0xa8c17bfd, Op::LdpXPost), // ldp x29, x30, [sp], #16
        (0xd2800000, Op::Movz),     // movz x0, #0
        (0xd4000001, Op::Svc),      // svc #0
        (0x8b000000, Op::AddShift), // add x0, x0, x0
        (0x9ac00800, Op::Udiv),     // udiv x0, x0, x0
        (0xd5181000, Op::Msr),      // msr sctlr_el1, x0
        (0xd5381000, Op::Mrs),      // mrs x0, sctlr_el1
        (0xd508871f, Op::Sys),      // tlbi vmalle1
        (0xd69f03e0, Op::Eret),
        (0x9ac02000, Op::Lslv),
        (0x5ac00000, Op::Rbit),
        (0xdac00c00, Op::RevX),
        // The exclusive pair, `llvm-mc -triple=aarch64` again. The `Rs`
        // field of a load is all ones and is *not* in the mask, which is
        // why these words are worth having: a mask that fixed it would
        // still decode `ldxp x1, x2, [x3]` and reject everything a
        // compiler emits alongside it.
        (0x887f0861, Op::LdxpW),  // ldxp w1, w2, [x3]
        (0x887f8861, Op::LdaxpW), // ldaxp w1, w2, [x3]
        (0x88200861, Op::StxpW),  // stxp w0, w1, w2, [x3]
        (0x88208861, Op::StlxpW), // stlxp w0, w1, w2, [x3]
        (0xc87f0861, Op::LdxpX),  // ldxp x1, x2, [x3]
        (0xc87f8861, Op::LdaxpX), // ldaxp x1, x2, [x3]
        (0xc8200861, Op::StxpX),  // stxp w0, x1, x2, [x3]
        (0xc8208861, Op::StlxpX), // stlxp w0, x1, x2, [x3]
        (0xc87f0be1, Op::LdxpX),  // ldxp x1, x2, [sp]
        // The scalar floating-point rows, every word below assembled by
        // `llvm-mc -triple=aarch64` rather than derived from the masks
        // here — which is the only way this test says anything the table
        // does not already say about itself.
        (0x1e204020, Op::Fmov),     // fmov s0, s1
        (0x1e20c0a4, Op::Fabs),     // fabs s4, s5
        (0x1e6140e6, Op::Fneg),     // fneg d6, d7
        (0x1e21c128, Op::Fsqrt),    // fsqrt s8, s9
        (0x1e22c020, Op::Fcvt),     // fcvt d0, s1
        (0x1e23c020, Op::Fcvt),     // fcvt h0, s1
        (0x1e244020, Op::Frintn),   // frintn s0, s1
        (0x1e674020, Op::Frintx),   // frintx d0, d1
        (0x1e210820, Op::Fmul),     // fmul s0, s1, s2
        (0x1e622820, Op::Fadd),     // fadd d0, d1, d2
        (0x1e628820, Op::Fnmul),    // fnmul d0, d1, d2
        (0x1f020c20, Op::Fmadd),    // fmadd s0, s1, s2, s3
        (0x1f628c20, Op::Fnmsub),   // fnmsub d0, d1, d2, d3
        (0x1e212000, Op::Fcmp),     // fcmp s0, s1
        (0x1e602008, Op::FcmpZero), // fcmp d0, #0.0
        (0x1e212010, Op::Fcmpe),    // fcmpe s0, s1
        (0x1e210403, Op::Fccmp),    // fccmp s0, s1, #3, eq
        (0x1e22cc20, Op::Fcsel),    // fcsel s0, s1, s2, gt
        (0x1e2e1000, Op::FmovImm),  // fmov s0, #1.0
        (0x1e200020, Op::Fcvtns),   // fcvtns w0, s1
        (0x1e220020, Op::Scvtf),    // scvtf s0, w1
        (0x1e260020, Op::FmovToGp), // fmov w0, s1
        (0x1e270020, Op::FmovToFp), // fmov s0, w1
        // The pair that decides `rmode == 01` is a rounding direction and
        // not a register half. Keying on `rmode` alone made every `FCVTP`
        // UNDEFINED, which is what the llvm-mc cross-check found.
        (0x1e280020, Op::Fcvtps),     // fcvtps w0, s1
        (0x9eae0020, Op::FmovHiToGp), // fmov x0, v1.d[1]
        (0x9eaf0020, Op::FmovGpToHi), // fmov v0.d[1], x1
        (0x1e380020, Op::Fcvtzs),     // fcvtzs w0, s1
        (0x1e02fc20, Op::ScvtfFix),   // scvtf s0, w1, #1
        (0x1e188020, Op::FcvtzsFix),  // fcvtzs w0, s1, #32
        (0x1c000000, Op::LdrLitV),    // ldr s0, .
        (0x3d800420, Op::StrVImm),    // str q0, [x1, #16]
        (0x3dc00420, Op::LdrVImm),    // ldr q0, [x1, #16]
        (0xbc1fc020, Op::SturV),      // stur s0, [x1, #-4]
        (0xfc408420, Op::LdrVPost),   // ldr d0, [x1], #8
        (0x3c810c20, Op::StrVPre),    // str q0, [x1, #16]!
        (0xfc227820, Op::StrVReg),    // str d0, [x1, x2, lsl #3]
        (0x2c810440, Op::StpVPost),   // stp s0, s1, [x2], #8
        (0xad010440, Op::StpVOff),    // stp q0, q1, [x2, #32]
        (0xadc10440, Op::LdpVPre),    // ldp q0, q1, [x2, #32]!
    ];
    for (word, op) in cases {
        let insn =
            decode(*word, Features::ALL).unwrap_or_else(|| panic!("{word:08x} did not decode"));
        assert_eq!(insn.op, *op, "{word:08x}");
    }
}
