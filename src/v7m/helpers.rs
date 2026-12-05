//! The pure helpers [`lift`](super::lift)'s blocks call: the floating-point
//! arithmetic, by id.
//!
//! It is arithmetic too wide for an IR opcode — a soft-float operation is
//! hundreds of instructions — and it is already written once, as functions
//! of register values, for the interpreter: [`fp`](super::fp)'s `data`,
//! `unary`, `cvt_*` and `compare`. So a block does not compute it; it calls
//! the interpreter's own
//! function through an [`Opcode::CALL_HELPER`](crate::ir::Opcode::CALL_HELPER)
//! marked [`HELPER_PURE`](crate::ir::HELPER_PURE), and the result is the
//! interpreter's to the bit, flags included, on every host — the software
//! IEEE-754 underneath is the one `ROADMAP.md` §9.1 requires, and no host
//! float is involved anywhere.
//!
//! Every helper here *is* pure: its results are a function of its operands,
//! which carry everything the interpreter would have read — the registers and
//! `FPSCR`, whose `RMode`, `FZ` and `DN` choose the environment — and it
//! changes nothing but what it returns. `FPSCR`'s cumulative flags come back
//! as a result, and the block binds it to its slot like any other value.
//!
//! # Ids
//!
//! An id is a family in the top byte and the instruction's static fields
//! below it, so one id names one function with everything decided at lift
//! time folded in, and [`eval`] has nothing to decode but the id.
//!
//! No emulator source of any licence was consulted (`ROADMAP.md` §1).

#[cfg(feature = "cpu-arm-v7m-fp")]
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
/// The family an id is in.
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

/// Where `x` is in `all`, which holds every value of its type.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn index<T: PartialEq>(all: &[T], x: &T) -> u32 {
    all.iter()
        .position(|v| v == x)
        .expect("the table names every value") as u32
}

#[cfg(feature = "cpu-arm-v7m-fp")]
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

/// Run the helper `id` names on `args`, or `None` for an id no lifter
/// emits (or an operand missing, which none does).
#[must_use]
pub(super) fn eval(id: u32, args: &[u128]) -> Option<(u64, u64)> {
    #[cfg(not(feature = "cpu-arm-v7m-fp"))]
    let _ = args;
    #[cfg(feature = "cpu-arm-v7m-fp")]
    let arg = |k: usize| args.get(k).map(|&v| v as u32);
    #[cfg(feature = "cpu-arm-v7m-fp")]
    let low = id & !FAMILY;
    #[cfg(feature = "cpu-arm-v7m-fp")]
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
        _ => None,
    }
}

/// A result and `FPSCR` with the exceptions it raised folded in.
#[cfg(feature = "cpu-arm-v7m-fp")]
fn fp_result(value: u32, fpscr: u32, flags: crate::float::Flags) -> (u64, u64) {
    let mut out = fpscr;
    fp::accumulate(&mut out, flags);
    (u64::from(value), u64::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;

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
