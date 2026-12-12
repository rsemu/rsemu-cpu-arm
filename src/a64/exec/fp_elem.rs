//! The scalar floating-point multiplies by element: `FMLA`, `FMLS`, `FMUL`
//! and `FMULX` with one operand a lane of `Vm`, at single and double
//! precision.
//!
//! DDI 0487 C7.2 "FMLA (by element)", "FMLS (by element)", "FMUL (by
//! element)" and "FMULX (by element)", the scalar encodings. A file of its own
//! because these are the only floating-point rows of [`Fmt::SimdScalarByElemFp`],
//! and the vector by-element forms beside them in `Exec::simd_by_elem` share
//! their index rule but nothing else. Half precision is `FEAT_FP16`'s and has
//! no row here.
//!
//! [`Fmt::SimdScalarByElemFp`]: super::super::isa::Fmt::SimdScalarByElemFp

use crate::float::Flags;

use super::super::fp;
use super::super::isa::{self, Op};
use super::super::simd;
use super::{Exec, Trap};

impl Exec<'_> {
    /// One of the four scalar floating-point by-element forms.
    ///
    /// Decode, from each instruction's pseudocode: `sz` is the precision;
    /// a single's lane is `H:L` and a double's is `H`, so `sz:L == 0b11` is
    /// `UNDEFINED`; `Vm` is `M:Rm`, all thirty-two registers. Operation:
    /// `FMLS` negates the `Vn` element (`FPNeg`, a sign flip) before the
    /// fused `FPMulAdd` with `Vd` as the addend, `FMULX` is `FPMulX`, and the
    /// scalar result zeroes the rest of `Vd`.
    pub(super) fn simd_scalar_by_elem_fp(&mut self, word: u32, op: Op) -> Result<(), Trap> {
        let double = isa::simd_sz(word);
        let h = u32::from(isa::bit(word, 11));
        let l = u32::from(isa::bit(word, 21));
        let (prec, esize, index) = if double {
            if l != 0 {
                return Err(Trap::undefined());
            }
            (fp::Prec::Double, 3, h)
        } else {
            (fp::Prec::Single, 2, (h << 1) | l)
        };
        let bytes = 1u64 << esize;
        let d = isa::rd(word);
        let x = self.st.v.read(isa::rn(word), bytes);
        let y = simd::elem(self.st.v.q(isa::rm(word)), esize, index);
        let env = fp::env(self.st.sys.fpcr, prec);
        let (value, flags): (u64, Flags) = match op {
            Op::FmulElemScalar => fp::mul(prec, x, y, env),
            Op::FmulxElemScalar => fp::mulx(prec, x, y, env),
            Op::FmlaElemScalar => fp::mul_add(prec, self.st.v.read(d, bytes), x, y, env),
            Op::FmlsElemScalar => {
                let acc = self.st.v.read(d, bytes);
                fp::mul_add(prec, acc, fp::neg(prec, x), y, env)
            }
            _ => return Err(Trap::undefined()),
        };
        self.set_fp_flags(flags);
        self.st.v.write(d, bytes, value);
        Ok(())
    }
}
