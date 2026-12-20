//! Shared AArch32 FPMulAdd, Arm DDI 0406C A8.8.317–.318 and DDI
//! 0403E. The addend has NaN priority. Infinity times zero overrides
//! a quiet NaN addend, after any input subnormal flush.

use rsemu_float::{Category, Env, Flags, Format};

/// Whether `v` is an infinity of either sign.
fn is_inf<F: Format>(v: u64) -> bool {
    matches!(
        rsemu_float::classify::<F>(v),
        Category::NegativeInfinity | Category::PositiveInfinity
    )
}

/// Whether `v` is a zero of either sign.
fn is_zero<F: Format>(v: u64) -> bool {
    matches!(
        rsemu_float::classify::<F>(v),
        Category::NegativeZero | Category::PositiveZero
    )
}

/// `FPMulAdd` at either precision.
pub(crate) fn mul_add_g<F: Format>(addend: u64, op1: u64, op2: u64, env: Env) -> (u64, Flags) {
    let operands = [addend, op1, op2];
    if let Some((nan, mut flags)) = process_nans3::<F>(operands, env) {
        // This path bypasses fma, so account for FPUnpack on every operand
        // here. A flushed multiplier is zero for the infinity override.
        let [a, x, y] = operands.map(|v| flush_operand::<F>(v, env, &mut flags));
        if rsemu_float::classify::<F>(a) == Category::QuietNan
            && ((is_inf::<F>(x) && is_zero::<F>(y)) || (is_zero::<F>(x) && is_inf::<F>(y)))
        {
            return (default_nan::<F>(env), flags | Flags::INVALID);
        }
        return (nan, flags);
    }
    rsemu_float::fma::<F>(op1, op2, addend, env)
}

/// `FPProcessNaNs3`: which NaN a three-operand instruction returns, or `None`
/// when no operand is a NaN and the caller should do arithmetic.
fn process_nans3<F: Format>(ops: [u64; 3], env: Env) -> Option<(u64, Flags)> {
    // Remember the first quiet NaN while looking for a signaling one.
    let mut pick = None;
    let mut flags = Flags::NONE;
    for v in ops {
        match rsemu_float::classify::<F>(v) {
            Category::SignalingNan => {
                pick = Some(v);
                flags |= Flags::INVALID;
                break;
            }
            Category::QuietNan if pick.is_none() => pick = Some(v),
            _ => {}
        }
    }
    let pick = pick?;
    if env.nan.propagate == rsemu_float::Propagate::Default {
        return Some((default_nan::<F>(env), flags));
    }
    // A propagated NaN always comes back quiet, sign and payload intact
    // (IEEE 754-2019 §6.2.3).
    Some((pick | F::QUIET, flags))
}

/// The environment's default NaN: `0x7FC0_0000` for a single and
/// `0x7FF8_0000_0000_0000` for a double, with the sign the environment gives
/// it.
fn default_nan<F: Format>(env: Env) -> u64 {
    if env.nan.default_sign {
        F::QUIET_NAN | F::SIGN
    } else {
        F::QUIET_NAN
    }
}

/// `FPUnpack` applies FPSCR.FZ even when a comparison or a NaN result
/// bypasses the arithmetic that usually reports the operand exceptions.
pub(crate) fn flush_operand<F: Format>(v: u64, env: Env, flags: &mut Flags) -> u64 {
    if env.subnormal_inputs.flushes()
        && matches!(
            rsemu_float::classify::<F>(v),
            Category::NegativeSubnormal | Category::PositiveSubnormal
        )
    {
        if env.subnormal_inputs.reports() {
            *flags |= Flags::DENORMAL;
        }
        v & F::SIGN
    } else {
        v
    }
}
