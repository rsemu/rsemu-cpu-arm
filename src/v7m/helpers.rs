//! The pure helpers [`lift`](super::lift)'s blocks call: the floating-point
//! arithmetic and the DSP extension, by id.
//!
//! Both are arithmetic too wide for an IR opcode — a soft-float operation is
//! hundreds of instructions, a saturating dual multiply a dozen with a flag —
//! and both are already written once, as functions of register values, for
//! the interpreter: [`fp`](super::fp)'s `data`, `unary`, `cvt_*`, `compare`
//! and [`dsp`](super::dsp)'s `simd`, `saturating`, `half_multiply` and the
//! rest. So a block does not compute them; it calls the interpreter's own
//! function through an [`Opcode::CALL_HELPER`](crate::ir::Opcode::CALL_HELPER)
//! marked [`HELPER_PURE`](crate::ir::HELPER_PURE), and the result is the
//! interpreter's to the bit, flags included, on every host — the software
//! IEEE-754 underneath is the one `ROADMAP.md` §9.1 requires, and no host
//! float is involved anywhere.
//!
//! Every helper here *is* pure: its results are a function of its operands,
//! which carry everything the interpreter would have read — the registers,
//! `FPSCR` (whose `RMode`, `FZ` and `DN` choose the environment), `GE` — and
//! it changes nothing but what it returns. `FPSCR`'s cumulative flags and
//! `APSR.Q`/`GE` come back as results, and the block binds them to their
//! slots like any other value.
//!
//! # Ids
//!
//! An id is a family in the top byte and the instruction's static fields
//! below it, so one id names one function with everything decided at lift
//! time folded in, and [`eval`] has nothing to decode but the id.
//!
//! No emulator source of any licence was consulted (`ROADMAP.md` §1).

#[cfg(feature = "jit")]
use super::dsp;
use super::isa::{DualMulOp, ExtendOp, HalfMulOp, SatQOp, SimdMode, SimdShape};

#[cfg(all(feature = "cpu-arm-v7m-fp", feature = "jit"))]
use super::fp;
#[cfg(feature = "cpu-arm-v7m-fp")]
use super::fpisa::{DataOp, RoundMode, UnaryOp};

/// `(Sd, Sn, Sm, FPSCR)` to `(Sd', FPSCR')`: [`fp::data`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_DATA: u32 = 0x01 << 16;
/// `(Sm, FPSCR)` to `(Sd', FPSCR')`: [`fp::unary`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_UNARY: u32 = 0x02 << 16;
/// `(Sd, Sm, FPSCR)` to `(FPSCR',)`: [`fp::compare`] into `FPSCR.NZCV`.
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_CMP: u32 = 0x03 << 16;
/// `(Sm, FPSCR)` to `(Sd', FPSCR')`: [`fp::cvt_int`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_CVT_INT: u32 = 0x04 << 16;
/// `(Sm, FPSCR)` to `(Sd', FPSCR')`: [`fp::cvt_mode`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_CVT_MODE: u32 = 0x05 << 16;
/// `(Sm, FPSCR)` to `(Sd', FPSCR')`: [`fp::rint_mode`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_RINT_MODE: u32 = 0x06 << 16;
/// `(Sd, FPSCR)` to `(Sd', FPSCR')`: [`fp::cvt_fixed`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_CVT_FIXED: u32 = 0x07 << 16;
/// `(Sm, Sd, FPSCR)` to `(Sd', FPSCR')`: [`fp::cvt_half`].
#[cfg(feature = "cpu-arm-v7m-fp")]
const FP_CVT_HALF: u32 = 0x08 << 16;
/// `(Rn, Rm, GE)` to `(Rd', GE')`: [`dsp::simd`].
const DSP_SIMD: u32 = 0x10 << 16;
/// `(Rn, Rm)` to `(Rd', Q)`: [`dsp::saturating`].
const DSP_SATQ: u32 = 0x11 << 16;
/// `(value)` to `(Rd', Q)`: [`dsp::saturate`].
const DSP_SAT: u32 = 0x12 << 16;
/// `(Rn, Rm, Ra, RdHi)` to `(result, Q)`: [`dsp::half_multiply`].
const DSP_HALF_MUL: u32 = 0x13 << 16;
/// `(Rn, Rm, Ra, RdHi)` to `(result, Q)`: [`dsp::dual_multiply`].
const DSP_DUAL_MUL: u32 = 0x14 << 16;
/// `(GE, Rn, Rm)` to `(Rd',)`: [`dsp::select`].
const DSP_SEL: u32 = 0x15 << 16;
/// `(Rn, Rm, acc)` to `(Rd',)`: [`dsp::usad`].
const DSP_USAD: u32 = 0x16 << 16;
/// `(rotated Rm, Rn)` to `(Rd',)`: [`dsp::extend`] and, where the id says,
/// [`dsp::extend_accumulate`].
const DSP_EXTEND: u32 = 0x17 << 16;

/// The family an id is in.
#[cfg(feature = "jit")]
const FAMILY: u32 = 0xff << 16;

/// The data-processing operations, in the order their ids number them.
#[cfg(feature = "cpu-arm-v7m-fp")]
const DATA_OPS: [DataOp; 15] = [
    DataOp::Mla,
    DataOp::Mls,
    DataOp::Nmla,
    DataOp::Nmls,
    DataOp::Mul,
    DataOp::Nmul,
    DataOp::Add,
    DataOp::Sub,
    DataOp::Div,
    DataOp::Fma,
    DataOp::Fms,
    DataOp::Fnma,
    DataOp::Fnms,
    DataOp::Maxnm,
    DataOp::Minnm,
];

/// The one-operand operations, likewise.
#[cfg(feature = "cpu-arm-v7m-fp")]
const UNARY_OPS: [UnaryOp; 7] = [
    UnaryOp::Mov,
    UnaryOp::Abs,
    UnaryOp::Neg,
    UnaryOp::Sqrt,
    UnaryOp::RintR,
    UnaryOp::RintZ,
    UnaryOp::RintX,
];

/// The explicit rounding modes, likewise.
#[cfg(feature = "cpu-arm-v7m-fp")]
const ROUND_MODES: [RoundMode; 4] = [
    RoundMode::Away,
    RoundMode::Nearest,
    RoundMode::Plus,
    RoundMode::Minus,
];

const SIMD_MODES: [SimdMode; 6] = [
    SimdMode::Signed,
    SimdMode::SignedSat,
    SimdMode::SignedHalve,
    SimdMode::Unsigned,
    SimdMode::UnsignedSat,
    SimdMode::UnsignedHalve,
];

const SIMD_SHAPES: [SimdShape; 6] = [
    SimdShape::Add8,
    SimdShape::Sub8,
    SimdShape::Add16,
    SimdShape::Sub16,
    SimdShape::Asx,
    SimdShape::Sax,
];

const SATQ_OPS: [SatQOp; 4] = [SatQOp::Qadd, SatQOp::Qsub, SatQOp::Qdadd, SatQOp::Qdsub];

const HALF_MUL_OPS: [HalfMulOp; 5] = [
    HalfMulOp::Smul,
    HalfMulOp::Smla,
    HalfMulOp::Smulw,
    HalfMulOp::Smlaw,
    HalfMulOp::Smlal,
];

const DUAL_MUL_OPS: [DualMulOp; 9] = [
    DualMulOp::Smuad,
    DualMulOp::Smlad,
    DualMulOp::Smusd,
    DualMulOp::Smlsd,
    DualMulOp::Smmul,
    DualMulOp::Smmla,
    DualMulOp::Smmls,
    DualMulOp::Smlald,
    DualMulOp::Smlsld,
];

const EXTEND_OPS: [ExtendOp; 6] = [
    ExtendOp::Sxtb,
    ExtendOp::Sxth,
    ExtendOp::Uxtb,
    ExtendOp::Uxth,
    ExtendOp::Sxtb16,
    ExtendOp::Uxtb16,
];

/// Where `x` is in `all`, which holds every value of its type.
fn index<T: PartialEq>(all: &[T], x: &T) -> u32 {
    all.iter()
        .position(|v| v == x)
        .expect("the table names every value") as u32
}

const fn bit(b: bool, at: u32) -> u32 {
    (b as u32) << at
}

/// [`FP_DATA`] for `op`.
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) fn fp_data(op: DataOp) -> u32 {
    FP_DATA | index(&DATA_OPS, &op)
}

/// [`FP_UNARY`] for `op`.
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) fn fp_unary(op: UnaryOp) -> u32 {
    FP_UNARY | index(&UNARY_OPS, &op)
}

/// [`FP_CMP`], for `VCMPE` where `signal_all`.
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) const fn fp_cmp(signal_all: bool) -> u32 {
    FP_CMP | bit(signal_all, 0)
}

/// [`FP_CVT_INT`].
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) const fn fp_cvt_int(to_int: bool, signed: bool, round_zero: bool) -> u32 {
    FP_CVT_INT | bit(to_int, 0) | bit(signed, 1) | bit(round_zero, 2)
}

/// [`FP_CVT_MODE`].
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) fn fp_cvt_mode(mode: RoundMode, signed: bool) -> u32 {
    FP_CVT_MODE | index(&ROUND_MODES, &mode) | bit(signed, 2)
}

/// [`FP_RINT_MODE`].
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) fn fp_rint_mode(mode: RoundMode) -> u32 {
    FP_RINT_MODE | index(&ROUND_MODES, &mode)
}

/// [`FP_CVT_FIXED`].
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) const fn fp_cvt_fixed(to_fixed: bool, unsigned: bool, wide: bool, frac: u8) -> u32 {
    FP_CVT_FIXED | bit(to_fixed, 0) | bit(unsigned, 1) | bit(wide, 2) | ((frac as u32) << 3)
}

/// [`FP_CVT_HALF`].
#[cfg(feature = "cpu-arm-v7m-fp")]
pub(super) const fn fp_cvt_half(to_half: bool, top: bool) -> u32 {
    FP_CVT_HALF | bit(to_half, 0) | bit(top, 1)
}

/// [`DSP_SIMD`].
pub(super) fn dsp_simd(mode: SimdMode, shape: SimdShape) -> u32 {
    DSP_SIMD | (index(&SIMD_MODES, &mode) << 3) | index(&SIMD_SHAPES, &shape)
}

/// [`DSP_SATQ`].
pub(super) fn dsp_satq(op: SatQOp) -> u32 {
    DSP_SATQ | index(&SATQ_OPS, &op)
}

/// [`DSP_SAT`].
pub(super) const fn dsp_sat(unsigned: bool, halves: bool, imm: u8) -> u32 {
    DSP_SAT | bit(unsigned, 0) | bit(halves, 1) | ((imm as u32) << 2)
}

/// [`DSP_HALF_MUL`].
pub(super) fn dsp_half_mul(op: HalfMulOp, x: bool, y: bool) -> u32 {
    DSP_HALF_MUL | index(&HALF_MUL_OPS, &op) | bit(x, 4) | bit(y, 5)
}

/// [`DSP_DUAL_MUL`].
pub(super) fn dsp_dual_mul(op: DualMulOp, x: bool) -> u32 {
    DSP_DUAL_MUL | index(&DUAL_MUL_OPS, &op) | bit(x, 4)
}

/// [`DSP_SEL`].
pub(super) const fn dsp_sel() -> u32 {
    DSP_SEL
}

/// [`DSP_USAD`].
pub(super) const fn dsp_usad() -> u32 {
    DSP_USAD
}

/// [`DSP_EXTEND`], accumulating onto its second operand where `accumulate`.
pub(super) fn dsp_extend(op: ExtendOp, accumulate: bool) -> u32 {
    DSP_EXTEND | index(&EXTEND_OPS, &op) | bit(accumulate, 3)
}

/// Run the helper `id` names on `args`, or `None` for an id no lifter
/// emits (or an operand missing, which none does). The engine's, so only
/// where there is one.
#[cfg(feature = "jit")]
#[must_use]
pub(super) fn eval(id: u32, args: &[u128]) -> Option<(u64, u64)> {
    let arg = |k: usize| args.get(k).map(|&v| v as u32);
    let low = id & !FAMILY;
    let flag = |at: u32| low & (1 << at) != 0;
    match id & FAMILY {
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_DATA => {
            let op = *DATA_OPS.get(low as usize)?;
            let fpscr = arg(3)?;
            let (v, f) = fp::data(op, arg(0)?, arg(1)?, arg(2)?, fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_UNARY => {
            let op = *UNARY_OPS.get(low as usize)?;
            let fpscr = arg(1)?;
            let (v, f) = fp::unary(op, arg(0)?, fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_CMP => {
            let fpscr = arg(2)?;
            let (nzcv, f) = fp::compare(arg(0)?, arg(1)?, flag(0), fp::env(fpscr));
            let mut out = (fpscr & !fp::fpscr::FLAGS) | nzcv;
            fp::accumulate(&mut out, f);
            Some((u64::from(out), 0))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_CVT_INT => {
            let fpscr = arg(1)?;
            let (v, f) = fp::cvt_int(arg(0)?, flag(0), flag(1), flag(2), fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_CVT_MODE => {
            let mode = *ROUND_MODES.get((low & 3) as usize)?;
            let fpscr = arg(1)?;
            let (v, f) = fp::cvt_mode(mode, arg(0)?, flag(2), fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_RINT_MODE => {
            let mode = *ROUND_MODES.get((low & 3) as usize)?;
            let fpscr = arg(1)?;
            let (v, f) = fp::rint_mode(mode, arg(0)?, fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_CVT_FIXED => {
            let fpscr = arg(1)?;
            let frac = (low >> 3) as u8;
            let (v, f) = fp::cvt_fixed(arg(0)?, flag(0), flag(1), flag(2), frac, fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        #[cfg(feature = "cpu-arm-v7m-fp")]
        FP_CVT_HALF => {
            let fpscr = arg(2)?;
            let (v, f) = fp::cvt_half(arg(0)?, arg(1)?, flag(0), flag(1), fp::env(fpscr));
            Some(fp_result(v, fpscr, f))
        }
        DSP_SIMD => {
            let mode = *SIMD_MODES.get((low >> 3) as usize)?;
            let shape = *SIMD_SHAPES.get((low & 7) as usize)?;
            let (v, ge) = dsp::simd(mode, shape, arg(0)?, arg(1)?);
            let ge = ge.map_or(arg(2)?, u32::from);
            Some((u64::from(v), u64::from(ge)))
        }
        DSP_SATQ => {
            let op = *SATQ_OPS.get(low as usize)?;
            let (v, q) = dsp::saturating(op, arg(0)?, arg(1)?);
            Some((u64::from(v), u64::from(q)))
        }
        DSP_SAT => {
            let (v, q) = dsp::saturate(flag(0), flag(1), arg(0)?, (low >> 2) as u8);
            Some((u64::from(v), u64::from(q)))
        }
        DSP_HALF_MUL => {
            let op = *HALF_MUL_OPS.get((low & 0xf) as usize)?;
            let (v, q) =
                dsp::half_multiply(op, arg(0)?, arg(1)?, arg(2)?, arg(3)?, flag(4), flag(5));
            Some((v, u64::from(q)))
        }
        DSP_DUAL_MUL => {
            let op = *DUAL_MUL_OPS.get((low & 0xf) as usize)?;
            let (v, q) = dsp::dual_multiply(op, arg(0)?, arg(1)?, arg(2)?, arg(3)?, flag(4));
            Some((v, u64::from(q)))
        }
        DSP_SEL => Some((u64::from(dsp::select(arg(0)? as u8, arg(1)?, arg(2)?)), 0)),
        DSP_USAD => Some((u64::from(dsp::usad(arg(0)?, arg(1)?, arg(2)?)), 0)),
        DSP_EXTEND => {
            let op = *EXTEND_OPS.get((low & 7) as usize)?;
            let value = dsp::extend(op, arg(0)?);
            let v = if flag(3) {
                dsp::extend_accumulate(op, arg(1)?, value)
            } else {
                value
            };
            Some((u64::from(v), 0))
        }
        _ => None,
    }
}

/// A result and `FPSCR` with the exceptions it raised folded in.
#[cfg(all(feature = "cpu-arm-v7m-fp", feature = "jit"))]
fn fp_result(value: u32, fpscr: u32, flags: crate::float::Flags) -> (u64, u64) {
    let mut out = fpscr;
    fp::accumulate(&mut out, flags);
    (u64::from(value), u64::from(out))
}

#[cfg(all(test, feature = "jit"))]
mod tests {
    use super::*;

    #[test]
    fn every_id_names_the_operation_it_was_made_from() {
        // Each family's tables hold every value of their enum exactly once,
        // so the index an id carries comes back as the same value.
        for (k, op) in SIMD_MODES.iter().enumerate() {
            assert_eq!(index(&SIMD_MODES, op), k as u32);
        }
        for op in SATQ_OPS {
            assert_eq!(SATQ_OPS[(dsp_satq(op) & 0xff) as usize], op);
        }
        for op in HALF_MUL_OPS {
            assert_eq!(
                HALF_MUL_OPS[(dsp_half_mul(op, true, false) & 0xf) as usize],
                op
            );
        }
        for op in DUAL_MUL_OPS {
            assert_eq!(DUAL_MUL_OPS[(dsp_dual_mul(op, true) & 0xf) as usize], op);
        }
        assert_eq!(eval(0xff << 16, &[]), None);
    }

    #[test]
    fn a_helper_answers_what_the_interpreter_s_function_answers() {
        // `QADD r0, r1, r2` with an overflow: `Q` comes back as the second
        // result rather than being set anywhere.
        let (v, q) = eval(dsp_satq(SatQOp::Qadd), &[1, 0x7fff_ffff]).expect("an id");
        assert_eq!((v, q), (0x7fff_ffff, 1));
        // `SADD16` with both lanes non-negative sets all four `GE` bits.
        let (v, ge) = eval(
            dsp_simd(SimdMode::Signed, SimdShape::Add16),
            &[0x0001_0002, 0x0003_0004, 0],
        )
        .expect("an id");
        assert_eq!((v, ge), (0x0004_0006, 0b1111));
        // `QADD16` does not set them, so `GE` comes back as it went in.
        let (_, ge) = eval(
            dsp_simd(SimdMode::SignedSat, SimdShape::Add16),
            &[1, 1, 0b0101],
        )
        .expect("an id");
        assert_eq!(ge, 0b0101);
    }

    #[cfg(feature = "cpu-arm-v7m-fp")]
    #[test]
    fn a_floating_point_helper_folds_its_exceptions_into_fpscr() {
        // `1.0 / 0.0` is `+∞` and raises divide-by-zero; `FPSCR`'s other
        // bits ride through.
        let fpscr = fp::fpscr::IXC | fp::fpscr::DN;
        let (v, out) = eval(
            fp_data(DataOp::Div),
            &[0, 0x3f80_0000, 0, u128::from(fpscr)],
        )
        .expect("an id");
        assert_eq!(v, 0x7f80_0000);
        assert_eq!(out as u32, fpscr | fp::fpscr::DZC);
        // `VCMP` of a NaN: unordered, `C` and `V`, and with `VCMPE` invalid.
        let (out, _) = eval(fp_cmp(true), &[0x7fc0_0000, 0, 0]).expect("an id");
        assert_eq!(out as u32, fp::fpscr::C | fp::fpscr::V | fp::fpscr::IOC);
    }
}
