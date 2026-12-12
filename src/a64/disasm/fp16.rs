//! Printing the `FEAT_FP16`, `FEAT_FHM` and `FEAT_BF16` rows: every format
//! `isa::Fmt` lists under that heading.
//!
//! The spellings are `llvm-mc`'s, with one exception that predates these
//! rows: an `FMOV` immediate prints the value it expands to in hex, as the
//! base `FMOV`s do, because a decimal would need a float formatter this
//! crate has no host floating point to write.

use alloc::format;
use alloc::string::String;

use super::super::fp::{self, Prec};
use super::super::isa::{self, Fmt, Insn, Op};

/// The whole operand text of one of these rows.
pub(super) fn operands(insn: &Insn, word: u32) -> String {
    let d = isa::rd(word);
    let n = isa::rn(word);
    let m = isa::rm(word);
    let q = isa::q(word);
    // The halfword arrangement `Q` names, and the four-bit `Vm` and
    // `H:L:M` index of the by-element forms.
    let h = if q { "8h" } else { "4h" };
    let m4 = isa::field(word, 19, 16);
    let hlm = (u32::from(isa::bit(word, 11)) << 2)
        | (u32::from(isa::bit(word, 21)) << 1)
        | u32::from(isa::bit(word, 20));
    let zero = if is_compare_zero(insn.op) {
        ", #0.0"
    } else {
        ""
    };
    match insn.fmt {
        Fmt::Fp16Same => format!("v{d}.{h}, v{n}.{h}, v{m}.{h}"),
        Fmt::Fp16Misc => format!("v{d}.{h}, v{n}.{h}{zero}"),
        Fmt::Fp16ScalarSame => format!("h{d}, h{n}, h{m}"),
        Fmt::Fp16ScalarMisc => format!("h{d}, h{n}{zero}"),
        Fmt::Fp16Pair => format!("h{d}, v{n}.2h"),
        Fmt::Fp16Across => format!("h{d}, v{n}.{h}"),
        Fmt::Fp16Elem => format!("v{d}.{h}, v{n}.{h}, v{m4}.h[{hlm}]"),
        Fmt::Fp16ScalarElem => format!("h{d}, h{n}, v{m4}.h[{hlm}]"),
        Fmt::Fp16Imm => {
            let imm8 = (isa::field(word, 18, 16) << 5) | isa::field(word, 9, 5);
            format!("v{d}.{h}, #0x{:x}", fp::expand_imm(imm8, Prec::Half))
        }
        Fmt::FhmVec => {
            let (wide, narrow) = if q { ("4s", "4h") } else { ("2s", "2h") };
            format!("v{d}.{wide}, v{n}.{narrow}, v{m}.{narrow}")
        }
        Fmt::FhmElem => {
            let (wide, narrow) = if q { ("4s", "4h") } else { ("2s", "2h") };
            format!("v{d}.{wide}, v{n}.{narrow}, v{m4}.h[{hlm}]")
        }
        Fmt::Bf16Vec => {
            // `BFDOT` has both widths; `BFMMLA` and `BFMLALB`/`BFMLALT` are
            // always a whole register, `Q` being the bottom/top choice.
            let (wide, narrow) = if q || insn.op != Op::BfdotVec {
                ("4s", "8h")
            } else {
                ("2s", "4h")
            };
            format!("v{d}.{wide}, v{n}.{narrow}, v{m}.{narrow}")
        }
        Fmt::Bf16DotElem => {
            let wide = if q { "4s" } else { "2s" };
            let pair = (u32::from(isa::bit(word, 11)) << 1) | u32::from(isa::bit(word, 21));
            format!("v{d}.{wide}, v{n}.{h}, v{m}.2h[{pair}]")
        }
        Fmt::Bf16MlalElem => format!("v{d}.4s, v{n}.8h, v{m4}.h[{hlm}]"),
        Fmt::Bf16Cvt => format!("h{d}, s{n}"),
        Fmt::Bf16Cvtn => format!("v{d}.{h}, v{n}.4s"),
        _ => String::from("?"),
    }
}

/// Whether a two-register row is a comparison against zero, which `llvm-mc`
/// prints with an explicit `#0.0`.
fn is_compare_zero(op: Op) -> bool {
    matches!(
        op,
        Op::FcmgtZeroH
            | Op::FcmeqZeroH
            | Op::FcmltZeroH
            | Op::FcmgeZeroH
            | Op::FcmleZeroH
            | Op::FcmgtZeroHs
            | Op::FcmeqZeroHs
            | Op::FcmltZeroHs
            | Op::FcmgeZeroHs
            | Op::FcmleZeroHs
    )
}
