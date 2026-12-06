use super::*;

fn text(word: u32, pc: u64) -> String {
    disassemble(word, pc, isa::Features::ALL).text
}

#[test]
fn common_encodings_print_as_the_manual_spells_them() {
    assert_eq!(text(0xd503201f, 0), "nop");
    assert_eq!(text(0xd65f03c0, 0), "ret\tx30");
    assert_eq!(text(0x14000004, 0x1000), "b\t0x1010");
    assert_eq!(text(0x54000040, 0x1000), "b.eq\t0x1008");
    // `mov x29, sp` really is `add x29, sp, #0`, and the disassembler
    // prints the encoding rather than the alias.
    assert_eq!(text(0x910003fd, 0), "add\tx29, sp, #0x0");
    assert_eq!(text(0xf9400000, 0), "ldr\tx0, [x0]");
    assert_eq!(text(0xa9bf7bfd, 0), "stp\tx29, x30, [sp, #-0x10]!");
    assert_eq!(text(0xa8c17bfd, 0), "ldp\tx29, x30, [sp], #0x10");
    assert_eq!(text(0xd2800540, 0), "movz\tx0, #0x2a");
    assert_eq!(text(0xd4000001, 0), "svc\t#0x0");
    assert_eq!(text(0x8b010000, 0), "add\tx0, x0, x1");
    assert_eq!(text(0x9ac10800, 0), "udiv\tx0, x0, x1");
}

/// The `SP`/`XZR` distinction, which is the one the format owns.
#[test]
fn register_31_prints_as_sp_or_zr_by_format() {
    // `add x0, sp, #0`: register 31 in `Rn` of an add-immediate is `SP`.
    assert_eq!(text(0x910003e0, 0), "add\tx0, sp, #0x0");
    // `adds x0, x1, #0` with Rd = 31 is `cmn`, whose destination is `XZR`.
    assert_eq!(text(0x3100003f, 0), "adds\twzr, w1, #0x0");
    // `orr x0, xzr, x1` — the logical shifted-register `Rn` is never `SP`.
    assert_eq!(text(0xaa0103e0, 0), "orr\tx0, xzr, x1");
}

#[test]
fn system_registers_print_by_name() {
    assert_eq!(text(0xd5381000, 0), "mrs\tx0, sctlr_el1");
    assert_eq!(text(0xd5182000, 0), "msr\tttbr0_el1, x0");
    // An encoding with no row prints its raw fields rather than lying.
    assert!(text(0xd53f0000, 0).starts_with("mrs\tx0, s"));
}

#[test]
fn atomics_carry_their_ordering_suffix() {
    // `ldaddal x1, x2, [x3]`: A at bit 23 and R at bit 22.
    assert_eq!(text(0xf8e10062, 0), "ldaddal\tx1, x2, [x3]");
    assert_eq!(text(0xf8610062, 0), "ldaddl\tx1, x2, [x3]");
    assert_eq!(text(0xf8a10062, 0), "ldadda\tx1, x2, [x3]");
    assert_eq!(text(0xf8210062, 0), "ldadd\tx1, x2, [x3]");
    assert_eq!(text(0xc8a17c62, 0), "cas\tx1, x2, [x3]");
}

#[test]
fn an_undecodable_word_prints_as_data() {
    assert_eq!(text(0x0000_0000, 0), ".word\t0x00000000");
}

/// A feature the core does not have is not an instruction on that core,
/// and the disassembler says so rather than decoding it anyway.
#[test]
fn a_missing_feature_is_not_disassembled() {
    let d = disassemble(0xc8a17c62, 0, isa::Features::NONE);
    assert!(d.text.starts_with(".word"));
}

#[test]
fn a_hole_does_not_shorten_a_listing() {
    let run = disassemble_run(0x1000, 3, isa::Features::ALL, |addr| {
        if addr == 0x1004 {
            Err(Missing::Unmapped)
        } else {
            Ok(0xd503201f)
        }
    });
    assert_eq!(run.len(), 3);
    assert_eq!(run[1].hole, Some(Missing::Unmapped));
    assert_eq!(run[2].addr, 0x1008);
}
