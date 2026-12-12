//! Printing the Armv8.x optional extensions: every row
//! [`isa::Insn::is_extension`] names.
//!
//! The spellings are `llvm-mc`'s, which is what the rest of the
//! disassembler is diffed against, and every row has a case in
//! `disasm::tests` that holds it to that text.

use alloc::format;
use alloc::string::String;

use super::super::isa::{self, Insn, Op};

/// The register and arrangement a fixed-shape crypto operand prints as.
fn fixed(index: u32, arr: &str) -> String {
    format!("v{index}.{arr}")
}

/// The fixed arrangement of a [`isa::Fmt::CryptoTwo`] operation.
fn crypto_arr(op: Op) -> &'static str {
    match op {
        Op::Aese | Op::Aesd | Op::Aesmc | Op::Aesimc => "16b",
        _ => "4s",
    }
}

/// The whole text of an extension instruction: mnemonic, tab, operands.
pub(super) fn text(insn: &Insn, word: u32) -> String {
    let d = isa::rd(word);
    let n = isa::rn(word);
    let m = isa::rm(word);
    let q = isa::q(word);
    let mut mnemonic = String::from(insn.op.mnemonic());
    let ops = match insn.op {
        Op::Pmull8 | Op::Pmull64 => {
            if q {
                mnemonic.push('2');
            }
            let (wide, narrow) = match (insn.op, q) {
                (Op::Pmull8, false) => ("8h", "8b"),
                (Op::Pmull8, true) => ("8h", "16b"),
                (_, false) => ("1q", "1d"),
                (_, true) => ("1q", "2d"),
            };
            format!(
                "{}, {}, {}",
                fixed(d, wide),
                fixed(n, narrow),
                fixed(m, narrow)
            )
        }
        op => {
            let arr = crypto_arr(op);
            format!("{}, {}", fixed(d, arr), fixed(n, arr))
        }
    };
    format!("{mnemonic}\t{ops}")
}
