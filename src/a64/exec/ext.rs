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

use rsemu_float::{Category, Flags, Round};

use super::super::crypto;
use super::super::fp;
use super::super::isa::{self, Feat, Insn, LsAccess, Nzcv, Op};
use super::super::mmu::Access;
use super::super::simd;
use super::super::sysreg::sctlr;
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
        if matches!(insn.feat, Feat::Fp16 | Feat::Fhm | Feat::Bf16) {
            return self.fp16_execute(word, insn);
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
            Op::SqrdmlahVec
            | Op::SqrdmlshVec
            | Op::SqrdmlahScalar
            | Op::SqrdmlshScalar
            | Op::SqrdmlahElem
            | Op::SqrdmlshElem
            | Op::SqrdmlahScalarElem
            | Op::SqrdmlshScalarElem => self.ext_rdm(word, op),
            Op::SdotVec | Op::UdotVec | Op::SdotElem | Op::UdotElem => {
                self.ext_dot(word, op);
                Ok(())
            }
            Op::Ldaprb | Op::Ldaprh | Op::LdaprW | Op::LdaprX => self.ext_ldapr(word),
            Op::Stlurb
            | Op::Ldapurb
            | Op::LdapursbX
            | Op::LdapursbW
            | Op::Stlurh
            | Op::Ldapurh
            | Op::LdapurshX
            | Op::LdapurshW
            | Op::StlurW
            | Op::LdapurW
            | Op::Ldapursw
            | Op::StlurX
            | Op::LdapurX => self.ext_rcpc_unscaled(word),
            Op::Cfinv | Op::Rmif | Op::Setf8 | Op::Setf16 | Op::Xaflag | Op::Axflag => {
                self.ext_flags(word, op);
                Ok(())
            }
            // DDI 0487 C6.2 "SB": no later instruction may be executed
            // speculatively until the barrier completes. Nothing here
            // speculates, so it retires as it stands.
            Op::Sb => Ok(()),
            // DDI 0487 C5.3 "DC CVAP": clean to the point of persistence.
            // There is no cache between this core and memory, so every
            // write is already there; what is left is the EL0 permission
            // `SCTLR_EL1.UCI` grants, which it shares with `DC CVAC`.
            Op::DcCvap => self.check_el0_gate(sctlr::UCI, word, false),
            Op::Fjcvtzs => {
                self.ext_fjcvtzs(word);
                Ok(())
            }
            Op::Frint32z
            | Op::Frint32x
            | Op::Frint64z
            | Op::Frint64x
            | Op::Frint32zVec
            | Op::Frint32xVec
            | Op::Frint64zVec
            | Op::Frint64xVec => self.ext_frintts(word, op),
            Op::FcmlaVec | Op::FcaddVec | Op::FcmlaElem => self.ext_fcma(word, op),
            Op::UsdotVec | Op::UsdotElem | Op::SudotElem => {
                self.ext_dot(word, op);
                Ok(())
            }
            Op::Smmla | Op::Ummla | Op::Usmmla => {
                // DDI 0487 C7.2 "SMMLA" and the shared `MatMulAdd`: Vn is a
                // 2x8 matrix of bytes by rows, Vm an 8x2 one by columns, and
                // Vd the 2x2 word accumulator.
                let (acc, a, b) = self.ext_operands(word);
                let a_signed = op == Op::Smmla;
                let b_signed = op != Op::Ummla;
                let byte = |v: u128, i: u32, signed: bool| {
                    let x = simd::elem(v, 0, i);
                    if signed {
                        i64::from(x as u8 as i8)
                    } else {
                        x as i64
                    }
                };
                let mut out = 0u128;
                for i in 0..2 {
                    for j in 0..2 {
                        let mut sum = simd::elem(acc, 2, 2 * i + j) as u32;
                        for k in 0..8 {
                            let p = byte(a, 8 * i + k, a_signed) * byte(b, 8 * j + k, b_signed);
                            sum = sum.wrapping_add(p as u32);
                        }
                        out = simd::set_elem(out, 2, 2 * i + j, u64::from(sum));
                    }
                }
                self.st.v.set_q(isa::rd(word), out);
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

    /// `SQRDMLAH`/`SQRDMLSH` in all four forms (DDI 0487 C7.2 "SQRDMLAH
    /// (vector)", "SQRDMLAH (by element)" and their `SQRDMLSH` twins).
    ///
    /// Per element, exactly as the pseudocode: `(acc << esize) ± 2·a·b +
    /// 2^(esize-1)`, shifted down by `esize` and saturated, with `FPSR.QC`
    /// set if any lane clamped. Unlike `SQRDMULH` there is no single
    /// overflowing input pair; the accumulator is what saturates.
    fn ext_rdm(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let size = isa::simd_size(word);
        if !matches!(size, 1 | 2) {
            return Err(Trap::undefined());
        }
        let esize = 8u32 << size;
        let log = size;
        let sub = matches!(
            op,
            Op::SqrdmlshVec | Op::SqrdmlshScalar | Op::SqrdmlshElem | Op::SqrdmlshScalarElem
        );
        let scalar = matches!(
            op,
            Op::SqrdmlahScalar
                | Op::SqrdmlshScalar
                | Op::SqrdmlahScalarElem
                | Op::SqrdmlshScalarElem
        );
        let by_elem = matches!(
            op,
            Op::SqrdmlahElem | Op::SqrdmlshElem | Op::SqrdmlahScalarElem | Op::SqrdmlshScalarElem
        );
        let lanes = if scalar {
            1
        } else if isa::q(word) {
            128 / esize
        } else {
            64 / esize
        };
        let (n, d) = (self.st.v.q(isa::rn(word)), isa::rd(word));
        let acc = self.st.v.q(d);
        // By element: `size` 0b01 indexes with H:L:M and a four-bit `Vm`,
        // 0b10 with H:L and the whole five (DDI 0487's `Rmhi`).
        let fixed = if by_elem {
            let (h, l, mbit) = (
                u32::from(isa::bit(word, 11)),
                u32::from(isa::bit(word, 21)),
                u32::from(isa::bit(word, 20)),
            );
            let (m, index) = if size == 1 {
                (isa::field(word, 19, 16), (h << 2) | (l << 1) | mbit)
            } else {
                (isa::rm(word), (h << 1) | l)
            };
            Some(simd::elem(self.st.v.q(m), log, index))
        } else {
            None
        };
        let mvec = self.st.v.q(isa::rm(word));
        let mut out = 0u128;
        let mut saturated = false;
        for e in 0..lanes {
            let a = i128::from(simd::sext(simd::elem(n, log, e), log));
            let b = i128::from(simd::sext(
                fixed.unwrap_or_else(|| simd::elem(mvec, log, e)),
                log,
            ));
            let c = i128::from(simd::sext(simd::elem(acc, log, e), log));
            let product = 2 * a * b;
            let accum =
                (c << esize) + if sub { -product } else { product } + (1i128 << (esize - 1));
            let shifted = accum >> esize;
            let (lo, hi) = (-(1i128 << (esize - 1)), (1i128 << (esize - 1)) - 1);
            let clamped = shifted.clamp(lo, hi);
            saturated |= clamped != shifted;
            out = simd::set_elem(out, log, e, clamped as u64 & simd::trunc(u64::MAX, log));
        }
        self.set_qc(saturated);
        // A scalar or 64-bit vector write clears the rest of the register.
        let width = if scalar { esize } else { lanes * esize };
        let mask = if width == 128 {
            u128::MAX
        } else {
            (1u128 << width) - 1
        };
        self.st.v.set_q(d, out & mask);
        Ok(())
    }

    /// `SDOT`/`UDOT`, vector and by element (DDI 0487 C7.2 "SDOT (vector)",
    /// "SDOT (by element)"): each word lane accumulates the four products of
    /// the byte lanes beneath it. By element, every word lane uses the same
    /// group of four bytes of `Vm`, picked by `H:L`.
    fn ext_dot(&mut self, word: u32, op: Op) {
        // Which operand's bytes are signed: both for `SDOT`, neither for
        // `UDOT`, and one of each for FEAT_I8MM's `USDOT` and `SUDOT`.
        let (n_signed, m_signed) = match op {
            Op::SdotVec | Op::SdotElem => (true, true),
            Op::UsdotVec | Op::UsdotElem => (false, true),
            Op::SudotElem => (true, false),
            _ => (false, false),
        };
        let by_elem = matches!(
            op,
            Op::SdotElem | Op::UdotElem | Op::UsdotElem | Op::SudotElem
        );
        let lanes = if isa::q(word) { 4 } else { 2 };
        let (n, m) = (self.st.v.q(isa::rn(word)), self.st.v.q(isa::rm(word)));
        let d = isa::rd(word);
        let acc = self.st.v.q(d);
        let index = (u32::from(isa::bit(word, 11)) << 1) | u32::from(isa::bit(word, 21));
        let byte = |v: u128, i: u32, signed: bool| {
            let b = simd::elem(v, 0, i);
            if signed {
                i64::from(b as u8 as i8)
            } else {
                b as i64
            }
        };
        let mut out = 0u128;
        for e in 0..lanes {
            let group = if by_elem { index } else { e };
            let mut sum = simd::elem(acc, 2, e) as u32;
            for i in 0..4 {
                let product = byte(n, 4 * e + i, n_signed) * byte(m, 4 * group + i, m_signed);
                sum = sum.wrapping_add(product as u32);
            }
            out = simd::set_elem(out, 2, e, u64::from(sum));
        }
        self.st.v.set_q(d, out);
    }

    /// `LDAPR`/`LDAPRB`/`LDAPRH` (DDI 0487 C6.2 "LDAPR").
    ///
    /// RCpc acquire is weaker than `LDAR`'s RCsc: it need not be ordered
    /// after an earlier `STLR` to a different address. Implementing it as
    /// `LDAR` is — the load, then the fence that keeps every later access
    /// after it — gives strictly more ordering than asked, which the
    /// architecture allows; there is no weaker host primitive worth having
    /// for the difference. The access is an ordered one, so it must be
    /// aligned whatever `SCTLR_EL1.A` says (no `FEAT_LSE2` here).
    fn ext_ldapr(&mut self, word: u32) -> Result<(), Trap> {
        let bytes = 1u64 << isa::ls_size(word);
        let addr = self.read_reg(isa::rn(word), 64, true);
        self.check_align(addr, bytes, Access::Load, true)?;
        let value = self.load(addr, bytes)?;
        self.host_fence();
        self.write_reg(
            isa::rd(word),
            if bytes == 8 { 64 } else { 32 },
            false,
            value,
        );
        Ok(())
    }

    /// `LDAPUR*`/`STLUR*` (DDI 0487 C6.2 "LDAPUR", "STLUR"): the RCpc
    /// load-acquire and the store-release at `[Xn|SP, #simm9]`, with the
    /// `size`:`opc` meaning of `LDUR` and the ordering and alignment of
    /// `LDAPR` and `STLR`.
    fn ext_rcpc_unscaled(&mut self, word: u32) -> Result<(), Trap> {
        let size = isa::ls_size(word);
        let access = isa::ls_access(size, isa::ls_opc(word)).ok_or_else(Trap::undefined)?;
        let t = isa::rd(word);
        let addr = self
            .read_reg(isa::rn(word), 64, true)
            .wrapping_add(isa::imm9(word) as u64);
        let bytes = 1u64 << size;
        match access {
            LsAccess::Store { bytes } => {
                self.check_align(addr, bytes, Access::Store, true)?;
                let value = self.read_reg(t, 64, false);
                // Fenced on both sides, as `STLR` is: see `Exec::host_fence`.
                self.host_fence();
                self.store(addr, bytes, value)?;
                self.host_fence();
            }
            LsAccess::Load { wide, .. } | LsAccess::LoadSigned { wide, .. } => {
                self.check_align(addr, bytes, Access::Load, true)?;
                let mut value = self.load(addr, bytes)?;
                self.host_fence();
                if matches!(access, LsAccess::LoadSigned { .. }) {
                    value = isa::sext(value, (bytes * 8) as u32) as u64;
                }
                self.write_reg(t, if wide { 64 } else { 32 }, false, value);
            }
            // The table has no row with the prefetch encoding.
            LsAccess::Prefetch => return Err(Trap::undefined()),
        }
        Ok(())
    }

    /// The flag-manipulation instructions (DDI 0487 C6.2 "CFINV", "RMIF",
    /// "SETF8, SETF16", "AXFLAG", "XAFLAG"), each its pseudocode on
    /// `PSTATE.NZCV`.
    fn ext_flags(&mut self, word: u32, op: Op) {
        let f = self.st.sys.nzcv;
        let (n, z, c, v) = (f.n(), f.z(), f.c(), f.v());
        self.st.sys.nzcv = match op {
            Op::Cfinv => Nzcv::new(n, z, !c, v),
            Op::Rmif => {
                // `(Xn:Xn)<lsb+3:lsb>` is a rotate right by `lsb`, and `mask`
                // says which of the four flags take their bit.
                let bits = (self
                    .read_reg(isa::rn(word), 64, false)
                    .rotate_right(isa::field(word, 20, 15))
                    & 0xf) as u32;
                let mask = isa::field(word, 3, 0);
                Nzcv((f.0 & !(mask << 28)) | ((bits & mask) << 28))
            }
            Op::Setf8 | Op::Setf16 => {
                let msb = if op == Op::Setf16 { 15 } else { 7 };
                let x = self.read_reg(isa::rn(word), 32, false);
                let top = (x >> msb) & 1 != 0;
                let low = x & ((1u64 << (msb + 1)) - 1);
                // `C` is unchanged; `V` is the two top bits disagreeing.
                Nzcv::new(top, low == 0, c, top != ((x >> (msb + 1)) & 1 != 0))
            }
            Op::Axflag => Nzcv::new(false, z || v, c && !v, false),
            // XAFLAG
            _ => Nzcv::new(!c && !z, z && c, c || z, !c && z),
        };
    }

    /// `FJCVTZS` (DDI 0487 C7.2 "FJCVTZS", and the shared `FPToFixedJS`).
    ///
    /// The double rounded toward zero and reduced modulo 2^32 — so an
    /// out-of-range value wraps where `FCVTZS` saturates, which is
    /// ECMAScript's `ToInt32` — with `Z` set exactly when the conversion
    /// was exact, in range and not minus zero, and the other three flags
    /// cleared. Out of range (infinity included) raises Invalid Operation
    /// and not Inexact; a NaN raises Invalid Operation and gives zero.
    /// Done in integers on the encoding rather than through the soft-float
    /// conversion, because the modular result is not one any IEEE
    /// operation produces.
    fn ext_fjcvtzs(&mut self, word: u32) {
        let bits = self.st.v.read(isa::rn(word), 8);
        let sign = bits >> 63 != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut result, mut z, mut flags) = (0u32, false, Flags::NONE);
        if exp == 0x7ff {
            // Infinity or NaN: both are Invalid Operation with a zero result.
            flags = Flags::INVALID;
        } else if exp == 0 {
            if frac != 0 && self.st.sys.fpcr & fp::fpcr::FZ != 0 {
                // A subnormal flushed to zero on input: Input Denormal, and
                // `Z` clear because the operand was not a true zero.
                flags = Flags::DENORMAL;
            } else if frac != 0 {
                flags = Flags::INEXACT;
            } else {
                z = !sign;
            }
        } else {
            let mant = frac | (1u64 << 52);
            let shift = exp - 1075;
            // The magnitude truncated toward zero, the low 32 bits of it, and
            // whether anything was dropped or it did not fit.
            let (low, inexact, too_big) = if shift >= 0 {
                let low = if shift >= 64 {
                    0
                } else {
                    ((u128::from(mant) << shift) & 0xffff_ffff) as u32
                };
                (low, false, true)
            } else {
                let s = (-shift) as u32;
                let int = if s >= 64 { 0 } else { mant >> s };
                let dropped = if s >= 64 {
                    mant != 0
                } else {
                    mant & ((1u64 << s) - 1) != 0
                };
                let limit = if sign { 1u64 << 31 } else { (1u64 << 31) - 1 };
                (int as u32, dropped, int > limit)
            };
            result = if sign { low.wrapping_neg() } else { low };
            if too_big {
                flags = Flags::INVALID;
            } else if inexact {
                flags = Flags::INEXACT;
            } else {
                z = true;
            }
        }
        self.set_fp_flags(flags);
        self.write_reg(isa::rd(word), 32, false, u64::from(result));
        self.st.sys.nzcv = Nzcv::new(false, z, false, false);
    }

    /// `FRINT32Z`/`FRINT32X`/`FRINT64Z`/`FRINT64X`, scalar and vector (DDI
    /// 0487 C7.2, and the shared `FPRoundIntN`).
    ///
    /// Rounds as `FRINTZ` or `FRINTX` does — always signalling Inexact —
    /// and then, if the integral value does not fit the 32- or 64-bit
    /// signed range, or the input was a NaN or an infinity, returns that
    /// range's most negative value instead and raises Invalid Operation
    /// alone. That is what lets a compiler implement a saturating
    /// float-to-int conversion as `FRINT32Z` then `FCVTZS` with no compare.
    fn ext_frintts(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let toward_zero = matches!(
            op,
            Op::Frint32z | Op::Frint64z | Op::Frint32zVec | Op::Frint64zVec
        );
        let intsize: u64 = if matches!(
            op,
            Op::Frint32z | Op::Frint32x | Op::Frint32zVec | Op::Frint32xVec
        ) {
            32
        } else {
            64
        };
        let fpcr = self.st.sys.fpcr;
        let round = |prec: fp::Prec, a: u64| -> (u64, Flags) {
            let mut env = fp::env(fpcr, prec);
            if toward_zero {
                env = env.round(Round::TowardZero);
            }
            // The most negative value of the integer range, as a float.
            let floor = match prec {
                fp::Prec::Single => (1u64 << 31) | ((126 + intsize) << 23),
                _ => (1u64 << 63) | ((1022 + intsize) << 52),
            };
            if matches!(
                fp::classify(prec, a),
                Category::SignalingNan
                    | Category::QuietNan
                    | Category::PositiveInfinity
                    | Category::NegativeInfinity
            ) {
                return (floor, Flags::INVALID);
            }
            let (r, flags) = fp::round_int(prec, a, env, true);
            // An integral value converts exactly, so the conversion's only
            // possible complaint is that it does not fit.
            let (_, range) = fp::to_int(prec, r, intsize as u32, true, env);
            if range.contains(Flags::INVALID) {
                (floor, Flags::INVALID)
            } else {
                (r, flags)
            }
        };
        let d = isa::rd(word);
        let n = isa::rn(word);
        if matches!(
            op,
            Op::Frint32z | Op::Frint32x | Op::Frint64z | Op::Frint64x
        ) {
            // `ftype` 0b00 single, 0b01 double; the row fixes bit 23.
            let prec = if isa::bit(word, 22) {
                fp::Prec::Double
            } else {
                fp::Prec::Single
            };
            let bytes = prec.bytes();
            let (r, flags) = round(prec, self.st.v.read(n, bytes));
            self.set_fp_flags(flags);
            self.st.v.write(d, bytes, r);
            return Ok(());
        }
        let arr = self.arr_sz(word)?;
        let prec = arr.prec().ok_or_else(Trap::undefined)?;
        let src = self.st.v.q(n);
        let mut out = 0u128;
        let mut all = Flags::NONE;
        for lane in 0..arr.lanes {
            let (r, flags) = round(prec, simd::elem(src, arr.esize, lane));
            all |= flags;
            out = simd::set_elem(out, arr.esize, lane, r);
        }
        self.set_fp_flags(all);
        self.vset(d, arr, out);
        Ok(())
    }

    /// `FCMLA` (vector and by element) and `FCADD` (DDI 0487 C7.2): even
    /// lanes are real parts and odd lanes imaginary ones.
    ///
    /// `FCMLA` adds one of the two partial products of a complex multiply,
    /// rotated: a full multiply is two `FCMLA`s, rotations 0 and 90. Each
    /// product is fused into the accumulator (`FPMulAdd`), with the
    /// negations the rotation asks for applied to the `Vm` element first,
    /// exactly as the pseudocode orders them. `FCADD` adds `Vm` rotated by
    /// 90 or 270 degrees.
    fn ext_fcma(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let size = isa::simd_size(word);
        let q = isa::q(word);
        let prec = match size {
            // Half precision needs FEAT_FP16 as well, so on a part without
            // it `size` 0b01 is UNDEFINED with 0b00. (DDI 0487's 2025-12
            // XML for "FCMLA (by element)" writes that test against
            // `size == '10'`, the single-precision form; read beside the
            // vector form's `size == '01'` and the `esize = 8 << size` it
            // decodes to, that is a slip for the half-precision one.)
            1 if self.cfg.features.fp16 => fp::Prec::Half,
            2 => fp::Prec::Single,
            3 if q && op != Op::FcmlaElem => fp::Prec::Double,
            _ => return Err(Trap::undefined()),
        };
        let lanes = if q { 128 } else { 64 } / (8u32 << size);
        let (h, l) = (u32::from(isa::bit(word, 11)), u32::from(isa::bit(word, 21)));
        // By element, the pair index: H:L for halves, H for singles (where
        // L must be clear and Q set); a half with H set needs Q too.
        // `FCMLA`'s rotation: bits 12:11 in the vector form, 14:13 by
        // element (where 12:11 are the fixed bit and `H`).
        let rot = if op == Op::FcmlaElem {
            isa::field(word, 14, 13)
        } else {
            isa::field(word, 12, 11)
        };
        let index = if op == Op::FcmlaElem {
            match size {
                1 if h == 0 || q => Some((h << 1) | l),
                2 if l == 0 && q => Some(h),
                _ => return Err(Trap::undefined()),
            }
        } else {
            None
        };
        let d = isa::rd(word);
        let (acc, a, b) = (
            self.st.v.q(d),
            self.st.v.q(isa::rn(word)),
            self.st.v.q(isa::rm(word)),
        );
        let env = fp::env(self.st.sys.fpcr, prec);
        let e = size;
        let neg = |x: u64| fp::neg(prec, x);
        let mut out = 0u128;
        let mut flags = Flags::NONE;
        for pair in 0..lanes / 2 {
            let (re, im) = (2 * pair, 2 * pair + 1);
            let (lo, hi) = if op == Op::FcaddVec {
                let (x1, x3) = if isa::bit(word, 12) {
                    (simd::elem(b, e, im), neg(simd::elem(b, e, re)))
                } else {
                    (neg(simd::elem(b, e, im)), simd::elem(b, e, re))
                };
                let (r0, f0) = fp::add(prec, simd::elem(a, e, re), x1, env);
                let (r1, f1) = fp::add(prec, simd::elem(a, e, im), x3, env);
                flags |= f0 | f1;
                (r0, r1)
            } else {
                // The `Vm` pair: this lane's, or the one by-element pair.
                let (mre, mim) = match index {
                    Some(i) => (2 * i, 2 * i + 1),
                    None => (re, im),
                };
                let (bre, bim) = (simd::elem(b, e, mre), simd::elem(b, e, mim));
                let (are, aim) = (simd::elem(a, e, re), simd::elem(a, e, im));
                // (element1, element2, element3, element4) of the pseudocode.
                let (e1, e2, e3, e4) = match rot {
                    0 => (bre, are, bim, are),
                    1 => (neg(bim), aim, bre, aim),
                    2 => (neg(bre), are, neg(bim), are),
                    _ => (bim, aim, neg(bre), aim),
                };
                let (r0, f0) = fp::mul_add(prec, simd::elem(acc, e, re), e2, e1, env);
                let (r1, f1) = fp::mul_add(prec, simd::elem(acc, e, im), e4, e3, env);
                flags |= f0 | f1;
                (r0, r1)
            };
            out = simd::set_elem(out, e, re, lo);
            out = simd::set_elem(out, e, im, hi);
        }
        self.set_fp_flags(flags);
        self.st
            .v
            .set_q(d, if q { out } else { out & u128::from(u64::MAX) });
        Ok(())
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
            crypto::clmul::<64>(a, b)
        } else {
            let mut out = 0u128;
            for lane in 0..8 {
                let x = simd::elem(u128::from(a), 0, lane);
                let y = simd::elem(u128::from(b), 0, lane);
                out = simd::set_elem(out, 1, lane, crypto::clmul::<8>(x, y) as u64);
            }
            out
        };
        self.st.v.set_q(isa::rd(word), result);
    }
}
