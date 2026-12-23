//! `CASP`, `CASPA`, `CASPL` and `CASPAL` (rsemu/rsemu#329).
//!
//! Sources: DDI 0487 C6.2 "CASP, CASPA, CASPAL, CASPL" for the encoding
//! (`0x08207c00` under `0xbfa07c00`), the two `UNDEFINED` lines for an odd
//! `Rs` or `Rt`, and the pseudocode that orders the two elements; B2.2.1 for
//! the alignment an atomic access owes.

use super::*;
use crate::a64::isa::{Op, decode};

/// Where these tests keep their data.
const BUF: u64 = 0x2000;

/// `CASP<A><L> Rs, R(s+1), Rt, R(t+1), [Xn|SP]`: `sz` is bit 30, `L` (the
/// acquire) bit 22 and `o0` (the release) bit 15.
const fn casp(sz: u32, l: u32, o0: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    (sz << 30) | 0x0820_7c00 | (l << 22) | (rs << 16) | (o0 << 15) | (rn << 5) | rt
}

/// An N1 with `program` at zero and `X0` on [`BUF`].
fn n1(program: &[u32]) -> Harness {
    let h = Harness::new(Config::neoverse_n1(), program);
    h.cpu.set_x(0, BUF);
    h
}

#[test]
fn the_reported_words_decode_and_disassemble() {
    let all = Features::ALL;
    for (word, op, text) in [
        (0x4820_7f62, Op::CaspX, "casp\tx0, x1, x2, x3, [x27]"),
        (0x4838_7ec0, Op::CaspX, "casp\tx24, x25, x0, x1, [x22]"),
        (0x4868_fc02, Op::CaspX, "caspal\tx8, x9, x2, x3, [x0]"),
        (0x0860_7c02, Op::CaspW, "caspa\tw0, w1, w2, w3, [x0]"),
        (0x0820_ffe2, Op::CaspW, "caspl\tw0, w1, w2, w3, [sp]"),
        // The second register of a pair that starts at 30 is the zero
        // register.
        (0x483e_7c1e, Op::CaspX, "casp\tx30, xzr, x30, xzr, [x0]"),
    ] {
        assert_eq!(decode(word, all).map(|i| i.op), Some(op), "{word:08x}");
        assert_eq!(
            crate::a64::disasm::disassemble(word, 0, all).text,
            text,
            "{word:08x}"
        );
        assert!(
            decode(word, Config::cortex_a53().features).is_none(),
            "{word:08x} decoded without FEAT_LSE"
        );
    }
}

/// Every word of the family: the even registers decode, in both sizes and
/// all four orderings, and an odd `Rs` or `Rt` is unallocated.
#[test]
fn an_odd_register_is_unallocated_and_every_even_one_decodes() {
    let n1 = Config::neoverse_n1().features;
    let mut decoded = 0u32;
    for word in (0..1u32 << 18).map(|i| {
        // sz, L, o0 and the low three bits of each register field.
        let (sz, l, o0) = (i & 1, (i >> 1) & 1, (i >> 2) & 1);
        let (rs, rt, rn) = ((i >> 3) & 31, (i >> 8) & 31, (i >> 13) & 31);
        casp(sz, l, o0, rs, rt, rn)
    }) {
        let odd = word & 0x0001_0001 != 0;
        let insn = decode(word, n1);
        assert_eq!(insn.is_none(), odd, "{word:08x}");
        decoded += u32::from(insn.is_some());
    }
    assert_eq!(decoded, 2 * 4 * 16 * 16 * 32);
    // Executed, an odd one is an Unknown-reason exception and touches
    // nothing.
    let h = n1_at_el1_with_vectors(&[casp(1, 0, 0, 1, 2, 0)]);
    h.write64(BUF, 7);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);
    assert_eq!(h.read64(BUF), 7);
}

/// An N1 whose exceptions land on a vector table well away from the program.
fn n1_at_el1_with_vectors(program: &[u32]) -> Harness {
    let h = n1(program);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = 0x4000;
    h.cpu.set_sysregs(regs);
    h
}

#[test]
fn a_matching_pair_is_swapped_and_a_mismatch_reads_back_memory() {
    // `casp x2, x3, x4, x5, [x0]`, twice.
    let h = n1(&[casp(1, 0, 0, 2, 4, 0), casp(1, 1, 1, 2, 4, 0)]);
    h.write64(BUF, 0x1111_1111_1111_1111);
    h.write64(BUF + 8, 0x2222_2222_2222_2222);
    h.cpu.set_x(2, 0x1111_1111_1111_1111);
    h.cpu.set_x(3, 0x2222_2222_2222_2222);
    h.cpu.set_x(4, 0xaaaa_aaaa_aaaa_aaaa);
    h.cpu.set_x(5, 0xbbbb_bbbb_bbbb_bbbb);
    h.steps(1);
    // The first register of each pair is the element at the lower address.
    assert_eq!(h.read64(BUF), 0xaaaa_aaaa_aaaa_aaaa);
    assert_eq!(h.read64(BUF + 8), 0xbbbb_bbbb_bbbb_bbbb);
    assert_eq!(h.cpu.x(2), 0x1111_1111_1111_1111, "Rs keeps what was read");
    assert_eq!(h.cpu.x(3), 0x2222_2222_2222_2222);
    // The comparand is now stale: nothing is stored, and it takes memory.
    h.cpu.set_x(4, 1);
    h.cpu.set_x(5, 2);
    h.steps(1);
    assert_eq!(h.read64(BUF), 0xaaaa_aaaa_aaaa_aaaa);
    assert_eq!(h.read64(BUF + 8), 0xbbbb_bbbb_bbbb_bbbb);
    assert_eq!(h.cpu.x(2), 0xaaaa_aaaa_aaaa_aaaa);
    assert_eq!(h.cpu.x(3), 0xbbbb_bbbb_bbbb_bbbb);
    assert_eq!(h.cpu.pc(), 8);
}

/// The pair is one comparison: either half differing refuses the whole swap,
/// and neither element is written.
#[test]
fn one_differing_half_refuses_both() {
    for (low, high) in [(1u64, 9u64), (9, 2), (9, 9)] {
        let h = n1(&[casp(1, 0, 0, 2, 4, 0)]);
        h.write64(BUF, 1);
        h.write64(BUF + 8, 2);
        h.cpu.set_x(2, low);
        h.cpu.set_x(3, high);
        h.cpu.set_x(4, 0x55);
        h.cpu.set_x(5, 0x66);
        h.steps(1);
        assert_eq!((h.read64(BUF), h.read64(BUF + 8)), (1, 2), "{low} {high}");
        assert_eq!((h.cpu.x(2), h.cpu.x(3)), (1, 2), "{low} {high}");
    }
}

/// The 32-bit form is an 8-byte access of two words: only the low halves of
/// the registers take part, and the results are zero-extended.
#[test]
fn the_word_form_compares_and_writes_two_words() {
    let h = n1(&[casp(0, 0, 0, 2, 4, 0), casp(0, 0, 0, 2, 4, 0)]);
    h.write64(BUF, 0x2222_2222_1111_1111);
    h.write64(BUF + 8, 0x7777_7777_7777_7777);
    // Rubbish above the word is ignored on the way in...
    h.cpu.set_x(2, 0xdead_beef_1111_1111);
    h.cpu.set_x(3, 0xdead_beef_2222_2222);
    h.cpu.set_x(4, 0xffff_ffff_3333_3333);
    h.cpu.set_x(5, 0xffff_ffff_4444_4444);
    h.steps(1);
    assert_eq!(h.read64(BUF), 0x4444_4444_3333_3333);
    assert_eq!(h.read64(BUF + 8), 0x7777_7777_7777_7777, "eight bytes only");
    // ...and gone on the way out, match or not.
    assert_eq!(h.cpu.x(2), 0x1111_1111);
    assert_eq!(h.cpu.x(3), 0x2222_2222);
    h.steps(1);
    assert_eq!(h.cpu.x(2), 0x3333_3333);
    assert_eq!(h.cpu.x(3), 0x4444_4444);
    assert_eq!(h.read64(BUF), 0x4444_4444_3333_3333);
}

/// `Rs == 30` and `Rt == 30` put the zero register second in the pair.
#[test]
fn register_31_is_the_zero_register_in_either_pair() {
    // `casp x30, xzr, x30, xzr, [x0]`: compare with {x30, 0}, store {x30, 0}.
    let h = n1(&[casp(1, 0, 0, 30, 30, 0), casp(1, 0, 0, 30, 2, 0)]);
    h.write64(BUF, 5);
    h.write64(BUF + 8, 0);
    h.cpu.set_x(30, 5);
    h.cpu.set_sp(0x1234_5678);
    h.steps(1);
    assert_eq!((h.read64(BUF), h.read64(BUF + 8)), (5, 0));
    assert_eq!(h.cpu.x(30), 5);
    // A non-zero second element can never match a zero register, and what
    // was read of it is discarded: the stack pointer is not written.
    h.write64(BUF + 8, 0x99);
    h.cpu.set_x(2, 0x41);
    h.cpu.set_x(3, 0x42);
    h.steps(1);
    assert_eq!((h.read64(BUF), h.read64(BUF + 8)), (5, 0x99), "no swap");
    assert_eq!(h.cpu.x(30), 5);
    assert_eq!(h.cpu.sp(), 0x1234_5678);
    // The mirror: `casp x2, x3, x30, xzr, [x0]` stores a zero second element.
    let h = n1(&[casp(1, 0, 0, 2, 30, 0)]);
    h.write64(BUF, 1);
    h.write64(BUF + 8, 2);
    h.cpu.set_x(2, 1);
    h.cpu.set_x(3, 2);
    h.cpu.set_x(30, 0x77);
    h.steps(1);
    assert_eq!((h.read64(BUF), h.read64(BUF + 8)), (0x77, 0));
}

/// `Rn == 31` is the stack pointer, and a misaligned one is an SP alignment
/// fault before any access.
#[test]
fn the_base_is_the_stack_pointer_and_its_alignment_is_checked() {
    let word = casp(1, 0, 0, 2, 4, 31);
    let h = n1_at_el1_with_vectors(&[word]);
    h.cpu.set_sp(BUF);
    h.write64(BUF, 1);
    h.write64(BUF + 8, 2);
    h.cpu.set_x(2, 1);
    h.cpu.set_x(3, 2);
    h.cpu.set_x(4, 3);
    h.cpu.set_x(5, 4);
    h.steps(1);
    assert_eq!((h.read64(BUF), h.read64(BUF + 8)), (3, 4));
    assert_eq!(h.cpu.pc(), 4);

    let h = n1_at_el1_with_vectors(&[word]);
    let mut regs = h.cpu.sysregs();
    regs.sctlr |= sctlr::SA;
    h.cpu.set_sysregs(regs);
    h.cpu.set_sp(BUF + 8);
    h.write64(BUF + 8, 1);
    h.cpu.set_x(2, 1);
    h.steps(1);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::SP_ALIGN);
    assert_eq!(h.read64(BUF + 8), 1);
}

/// Alignment is to the whole pair, whatever `SCTLR_EL1.A` says, and the
/// fault reports a write.
#[test]
fn the_access_is_aligned_to_both_elements() {
    for (sz, misaligned) in [(1, BUF + 8), (1, BUF + 4), (0, BUF + 4), (0, BUF + 2)] {
        let h = n1_at_el1_with_vectors(&[casp(sz, 0, 0, 2, 4, 0)]);
        h.cpu.set_x(0, misaligned);
        h.write64(misaligned, 0x11);
        h.cpu.set_x(2, 0x11);
        h.cpu.set_x(4, 0x22);
        h.steps(1);
        let regs = h.cpu.sysregs();
        assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME, "{sz} {misaligned:#x}");
        assert_eq!(regs.esr_el1 & 0x3f, 0b100001, "alignment fault");
        assert_ne!(regs.esr_el1 & (1 << 6), 0, "WnR: a write");
        assert_eq!(regs.far_el1, misaligned);
        assert_eq!(h.read64(misaligned), 0x11, "nothing stored");
        assert_eq!(h.cpu.x(2), 0x11, "and no register written");
    }
}

/// A pair with nothing behind it aborts with the registers untouched.
#[test]
fn a_fault_leaves_the_registers_alone() {
    let h = n1_at_el1_with_vectors(&[casp(1, 0, 0, 2, 4, 0)]);
    h.cpu.set_x(0, RAM + 0x1000);
    h.cpu.set_x(2, 0x11);
    h.cpu.set_x(3, 0x22);
    h.steps(1);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1 >> 26, ec::DABT_SAME);
    assert_eq!(regs.far_el1, RAM + 0x1000);
    assert_eq!(regs.elr_el1, 0, "the instruction is the one to return to");
    assert_eq!((h.cpu.x(2), h.cpu.x(3)), (0x11, 0x22));
}

/// A swap is a store: it ends a reservation the core held.
#[test]
fn a_swap_gives_up_an_exclusive_reservation() {
    let h = n1(&[
        0xc85f_7c06,            // ldxr x6, [x0]
        casp(1, 0, 0, 2, 4, 0), // casp x2, x3, x4, x5, [x0]
        0xc807_7c08,            // stxr w7, x8, [x0]
    ]);
    h.write64(BUF, 1);
    h.write64(BUF + 8, 2);
    h.cpu.set_x(2, 1);
    h.cpu.set_x(3, 2);
    h.cpu.set_x(4, 3);
    h.cpu.set_x(5, 4);
    h.cpu.set_x(8, 0x99);
    h.steps(3);
    assert_eq!(h.cpu.x(7), 1, "the store-exclusive failed");
    assert_eq!((h.read64(BUF), h.read64(BUF + 8)), (3, 4));
}
