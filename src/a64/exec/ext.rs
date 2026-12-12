//! The Armv8.x optional extensions: every row [`isa::Insn::is_extension`]
//! names, executed here rather than among the base instructions.
//!
//! A module of its own so that the extensions stay out of the paths the base
//! instruction set runs through, and so that the lifter's rule — these are
//! the interpreter's, every one — has one place to point at. Each operation
//! cites the DDI 0487 instruction page its pseudocode comes from; the
//! arithmetic lives in `crypto` and in [`simd`] where it is shared.
//!
//! Nothing here is reached on a part without the feature: [`isa::decode`]
//! filters the row out first and the word is `UNDEFINED`, which is how a
//! guest probes for it.

use super::super::crypto;
use super::super::isa::{self, Insn, Op};
use super::super::simd;
use super::{Exec, Trap};

impl Exec<'_> {
    /// Execute one extension row.
    ///
    /// The `CPACR_EL1.FPEN` trap comes first for every row whose feature
    /// uses the SIMD&FP register file, for the reason `Exec::execute` gives:
    /// the trap is on the register file, whatever instruction reaches it.
    pub(super) fn ext_execute(&mut self, word: u32, insn: &Insn) -> Result<(), Trap> {
        if insn.feat.is_simd_fp() && self.st.sys.fp_access_trapped() {
            return Err(self.fp_trap());
        }
        let op = insn.op;
        match op {
            Op::Aese | Op::Aesd | Op::Aesmc | Op::Aesimc => {
                self.ext_aes(word, op);
                Ok(())
            }
            Op::Pmull8 | Op::Pmull64 => {
                self.ext_pmull(word, op);
                Ok(())
            }
            Op::Sha1c | Op::Sha1p | Op::Sha1m => {
                let f = match op {
                    Op::Sha1c => crypto::Sha1Fn::Choose,
                    Op::Sha1p => crypto::Sha1Fn::Parity,
                    _ => crypto::Sha1Fn::Majority,
                };
                let (d, n, m) = self.ext_operands(word);
                self.st
                    .v
                    .set_q(isa::rd(word), crypto::sha1_hash(f, d, n as u32, m));
                Ok(())
            }
            Op::Sha1h => {
                // A scalar write: everything above the `S` register is zero.
                let n = self.st.v.q(isa::rn(word)) as u32;
                self.st.v.set_q(isa::rd(word), u128::from(crypto::sha1h(n)));
                Ok(())
            }
            Op::Sha1su0
            | Op::Sha1su1
            | Op::Sha256h
            | Op::Sha256h2
            | Op::Sha256su0
            | Op::Sha256su1 => {
                let (d, n, m) = self.ext_operands(word);
                let result = match op {
                    Op::Sha1su0 => crypto::sha1su0(d, n, m),
                    Op::Sha1su1 => crypto::sha1su1(d, n),
                    // DDI 0487 C7.2 "SHA256H2": `SHA256hash(V[n], V[d], ...)`,
                    // the operands the other way round from `SHA256H`.
                    Op::Sha256h => crypto::sha256_hash(d, n, m, true),
                    Op::Sha256h2 => crypto::sha256_hash(n, d, m, false),
                    Op::Sha256su0 => crypto::sha256su0(d, n),
                    _ => crypto::sha256su1(d, n, m),
                };
                self.st.v.set_q(isa::rd(word), result);
                Ok(())
            }
            Op::Sha512h | Op::Sha512h2 | Op::Sha512su0 | Op::Sha512su1 | Op::Rax1 | Op::Xar => {
                let (d, n, m) = self.ext_operands(word);
                let result = match op {
                    Op::Sha512h => crypto::sha512h(d, n, m),
                    Op::Sha512h2 => crypto::sha512h2(d, n, m),
                    Op::Sha512su0 => crypto::sha512su0(d, n),
                    Op::Sha512su1 => crypto::sha512su1(d, n, m),
                    Op::Rax1 => crypto::rax1(n, m),
                    _ => crypto::xar(n, m, isa::field(word, 15, 10)),
                };
                self.st.v.set_q(isa::rd(word), result);
                Ok(())
            }
            Op::Eor3 | Op::Bcax => {
                // DDI 0487 C7.2 "EOR3", "BCAX": `Ra` is bits 14:10.
                let (_, n, m) = self.ext_operands(word);
                let a = self.st.v.q(isa::field(word, 14, 10));
                let result = if op == Op::Eor3 {
                    n ^ m ^ a
                } else {
                    n ^ (m & !a)
                };
                self.st.v.set_q(isa::rd(word), result);
                Ok(())
            }
            // A row added to the table without a case here is a gap, and an
            // `UNDEFINED` is what a guest can see of a gap.
            _ => Err(Trap::undefined()),
        }
    }

    /// The three vector registers an encoding names — `Vd`, `Vn`, `Vm` —
    /// read whole. `Vd` is an operand of most of the cryptographic
    /// instructions, which accumulate into it.
    fn ext_operands(&self, word: u32) -> (u128, u128, u128) {
        (
            self.st.v.q(isa::rd(word)),
            self.st.v.q(isa::rn(word)),
            self.st.v.q(isa::rm(word)),
        )
    }

    /// `AESE`, `AESD`, `AESMC`, `AESIMC` (DDI 0487 C7.2 "AESE" and its
    /// neighbours).
    ///
    /// `AESE` and `AESD` read their destination as the first operand: the
    /// state is `Vd` and the round key `Vn`, and the order of AddRoundKey
    /// before the (inverse) ShiftRows and SubBytes is the instruction's, not
    /// FIPS 197's round — which is why a round is `AESE` then `AESMC`.
    fn ext_aes(&mut self, word: u32, op: Op) {
        let d = isa::rd(word);
        let n = self.st.v.q(isa::rn(word));
        let result = match op {
            Op::Aese => crypto::aes_sub_bytes(crypto::aes_shift_rows(self.st.v.q(d) ^ n)),
            Op::Aesd => crypto::aes_inv_sub_bytes(crypto::aes_inv_shift_rows(self.st.v.q(d) ^ n)),
            Op::Aesmc => crypto::aes_mix_columns(n),
            _ => crypto::aes_inv_mix_columns(n),
        };
        self.st.v.set_q(d, result);
    }

    /// `PMULL`/`PMULL2` (DDI 0487 C7.2 "PMULL, PMULL2").
    ///
    /// `Q` picks the upper half of both sources. The 8-bit form multiplies
    /// eight byte pairs into eight halfwords; the 64-bit form one doubleword
    /// pair into the whole quadword. The table fixes `size` to one of the
    /// two, so there is no reserved width left to refuse here.
    fn ext_pmull(&mut self, word: u32, op: Op) {
        let half = u32::from(isa::q(word));
        let a = simd::elem(self.st.v.q(isa::rn(word)), 3, half);
        let b = simd::elem(self.st.v.q(isa::rm(word)), 3, half);
        let result = if op == Op::Pmull64 {
            crypto::clmul(a, b)
        } else {
            let mut out = 0u128;
            for lane in 0..8 {
                let x = simd::elem(u128::from(a), 0, lane);
                let y = simd::elem(u128::from(b), 0, lane);
                out = simd::set_elem(out, 1, lane, crypto::clmul(x, y) as u64);
            }
            out
        };
        self.st.v.set_q(isa::rd(word), result);
    }
}
