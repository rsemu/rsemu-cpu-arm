//! Printing the Armv8.x optional extensions: every row
//! [`isa::Insn::is_extension`] names.
//!
//! The spellings are `llvm-mc`'s, which is what the rest of the
//! disassembler is diffed against, and every row has a case in the core's
//! extension tests that holds it to that text.

use alloc::format;
use alloc::string::String;

use super::super::isa::{self, Fmt, Insn, Op};
use super::super::simd;

/// The register and arrangement a fixed-shape crypto operand prints as.
fn fixed(index: u32, arr: &str) -> String {
    format!("v{index}.{arr}")
}

/// The fixed arrangement of a [`isa::Fmt::CryptoTwo`] operation.
fn crypto_arr(op: Op) -> &'static str {
    match op {
        Op::Aese | Op::Aesd | Op::Aesmc | Op::Aesimc | Op::Eor3 | Op::Bcax => "16b",
        Op::Sha512h | Op::Sha512h2 | Op::Sha512su0 | Op::Sha512su1 | Op::Rax1 | Op::Xar => "2d",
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
        op => match insn.fmt {
            Fmt::CryptoHashS => format!("q{d}, s{n}, {}", fixed(m, "4s")),
            Fmt::CryptoHashQ => format!("q{d}, q{n}, {}", fixed(m, crypto_arr(op))),
            Fmt::CryptoScalarTwo => format!("s{d}, s{n}"),
            Fmt::VecFcmla | Fmt::VecFcadd | Fmt::VecFcmlaElem => {
                let arr = simd::Arrangement::from_size(isa::simd_size(word), q)
                    .map_or("?", simd::Arrangement::name);
                let rot = match insn.fmt {
                    Fmt::VecFcadd => 90 + 180 * isa::field(word, 12, 12),
                    Fmt::VecFcmlaElem => 90 * isa::field(word, 14, 13),
                    _ => 90 * isa::field(word, 12, 11),
                };
                let third = if insn.fmt == Fmt::VecFcmlaElem {
                    let (h, l) = (u32::from(isa::bit(word, 11)), u32::from(isa::bit(word, 21)));
                    if isa::simd_size(word) == 1 {
                        format!("v{m}.h[{}]", (h << 1) | l)
                    } else {
                        format!("v{m}.s[{h}]")
                    }
                } else {
                    format!("v{m}.{arr}")
                };
                format!("v{d}.{arr}, v{n}.{arr}, {third}, #{rot}")
            }
            Fmt::ExtFjcvtzs => format!("w{d}, d{n}"),
            Fmt::SysDc => format!("cvap, x{d}"),
            Fmt::FlagRmif => format!(
                "x{n}, #{}, #{}",
                isa::field(word, 20, 15),
                isa::field(word, 3, 0)
            ),
            Fmt::FlagSetf => format!("w{n}"),
            Fmt::ExtScalarByElem => {
                // `size` 0b01 is a halfword, indexed by H:L:M with a four-bit
                // `Vm`; 0b10 a word, indexed by H:L.
                let (h, l, mbit) = (
                    u32::from(isa::bit(word, 11)),
                    u32::from(isa::bit(word, 21)),
                    u32::from(isa::bit(word, 20)),
                );
                match isa::simd_size(word) {
                    1 => format!(
                        "h{d}, h{n}, v{}.h[{}]",
                        isa::field(word, 19, 16),
                        (h << 2) | (l << 1) | mbit
                    ),
                    2 => format!("s{d}, s{n}, v{m}.s[{}]", (h << 1) | l),
                    _ => format!("v{d}.?, v{n}.?, v{m}.?"),
                }
            }
            Fmt::VecDot => {
                let (wide, narrow) = if q { ("4s", "16b") } else { ("2s", "8b") };
                format!(
                    "{}, {}, {}",
                    fixed(d, wide),
                    fixed(n, narrow),
                    fixed(m, narrow)
                )
            }
            Fmt::VecDotElem => {
                let (wide, narrow) = if q { ("4s", "16b") } else { ("2s", "8b") };
                let index = (u32::from(isa::bit(word, 11)) << 1) | u32::from(isa::bit(word, 21));
                format!("{}, {}, v{m}.4b[{index}]", fixed(d, wide), fixed(n, narrow))
            }
            Fmt::CryptoFour => format!(
                "{}, {}, {}, {}",
                fixed(d, "16b"),
                fixed(n, "16b"),
                fixed(m, "16b"),
                fixed(isa::field(word, 14, 10), "16b")
            ),
            Fmt::CryptoXar => format!(
                "{}, {}, {}, #{}",
                fixed(d, "2d"),
                fixed(n, "2d"),
                fixed(m, "2d"),
                isa::field(word, 15, 10)
            ),
            Fmt::CryptoThree => {
                let arr = crypto_arr(op);
                format!("{}, {}, {}", fixed(d, arr), fixed(n, arr), fixed(m, arr))
            }
            _ => {
                let arr = crypto_arr(op);
                format!("{}, {}", fixed(d, arr), fixed(n, arr))
            }
        },
    };
    format!("{mnemonic}\t{ops}")
}
