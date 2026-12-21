//! Floating-point rules beyond VFPv4: single-precision lane arithmetic
//! for Advanced SIMD and the Armv8 scalar additions. Every operation
//! goes through [`rsemu_float`].
//!
//! Advanced SIMD arithmetic uses the standard FPSCR value: default NaN,
//! flush-to-zero and round to nearest, with the cumulative flags still
//! going to the real `FPSCR` (DDI 0406C A2.6.4; DDI 0487 E1.3.5).
//! Rules follow the shared pseudocode of DDI 0487 (`FPRecipEstimate`,
//! `FPRSqrtEstimate`, `FPRecipStep`, `FPRSqrtStep`, `FPMaxNum`,
//! `FPRoundInt`, `FPToFixed`).

use super::super::vfp::{self, fpscr};
use rsemu_float::{B32, B64, Category, Env, Flags, Format, Round};

/// A lane result with the exceptions it raised.
pub(super) type Out = (u64, Flags);

/// `StandardFPSCRValue()`.
pub(super) fn standard() -> Env {
    vfp::env(fpscr::DN | fpscr::FZ)
}

/// The two-bit `RM` field of the Armv8 directed forms.
pub(super) const fn directed(rm: u32) -> Round {
    match rm & 3 {
        0 => Round::TiesAway,
        1 => Round::TiesEven,
        2 => Round::TowardPositive,
        _ => Round::TowardNegative,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Compare {
    Eq,
    Ge,
    Gt,
    AbsGe,
    AbsGt,
}

/// `FPCompareEQ`, `FPCompareGE` and `FPCompareGT` as lane masks. Only
/// equality is quiet for a quiet NaN.
pub(super) fn compare(kind: Compare, a: u64, b: u64, env: Env) -> Out {
    let (a, b) = if matches!(kind, Compare::AbsGe | Compare::AbsGt) {
        (vfp::abs(false, a), vfp::abs(false, b))
    } else {
        (a, b)
    };
    let (nzcv, flags) = vfp::compare(false, a, b, kind != Compare::Eq, env);
    let unordered = nzcv & fpscr::V != 0;
    let equal = nzcv & fpscr::Z != 0;
    let greater = nzcv & fpscr::C != 0 && !equal && !unordered;
    let held = match kind {
        Compare::Eq => equal,
        Compare::Ge | Compare::AbsGe => equal || greater,
        Compare::Gt | Compare::AbsGt => greater,
    };
    (if held { 0xffff_ffff } else { 0 }, flags)
}

/// `FPMax` and `FPMin` at either precision.
pub(super) fn max_min<F: Format>(a: u64, b: u64, want_min: bool, env: Env) -> Out {
    if want_min {
        rsemu_float::min::<F>(a, b, env)
    } else {
        rsemu_float::max::<F>(a, b, env)
    }
}

/// `FPMaxNum` and `FPMinNum`: a quiet NaN beside a number loses to it.
/// A signaling NaN still reaches `FPMax` and raises Invalid Operation.
pub(super) fn max_min_num<F: Format>(a: u64, b: u64, want_min: bool, env: Env) -> Out {
    let quiet = |v| rsemu_float::classify::<F>(v) == Category::QuietNan;
    let identity = if want_min { F::INF } else { F::INF | F::SIGN };
    let (a, b) = match (quiet(a), quiet(b)) {
        (true, false) => (identity, b),
        (false, true) => (a, identity),
        _ => (a, b),
    };
    max_min::<F>(a, b, want_min, env)
}

/// `FPRoundInt`. Only `VRINTX` reports Inexact.
pub(super) fn round_int<F: Format>(a: u64, env: Env, exact: bool) -> Out {
    rsemu_float::round_to_integral::<F>(a, env, exact)
}

fn flushed(a: u64, env: Env, flags: &mut Flags) -> u64 {
    crate::fma32::flush_operand::<B32>(a, env, flags)
}

fn nan(a: u64, env: Env) -> Option<Out> {
    let quiet = match rsemu_float::classify::<B32>(a) {
        Category::SignalingNan => Flags::INVALID,
        Category::QuietNan => Flags::NONE,
        _ => return None,
    };
    let value = if env.nan.propagate == rsemu_float::Propagate::Default {
        B32::QUIET_NAN
    } else {
        a | B32::QUIET
    };
    Some((value, quiet))
}

/// `RecipEstimate`: 9 bits in `256..512` to 9 bits in the same range.
const fn recip_estimate(a: u64) -> u64 {
    let a = a * 2 + 1;
    let b = (1 << 19) / a;
    b.div_ceil(2)
}

/// `RecipSqrtEstimate`: 9 bits in `128..512` to 9 bits in `256..512`.
const fn rsqrt_estimate(a: u64) -> u64 {
    let a = if a < 256 { a * 2 + 1 } else { (a | 1) * 2 };
    let mut b = 512;
    while a * (b + 1) * (b + 1) < (1 << 28) {
        b += 1;
    }
    b.div_ceil(2)
}

/// `UnsignedRecipEstimate` (`VRECPE` on integers).
pub(super) const fn recip_estimate_u32(a: u64) -> u64 {
    if a & 0x8000_0000 == 0 {
        0xffff_ffff
    } else {
        (recip_estimate(a >> 23) << 23) & 0xffff_ffff
    }
}

/// `UnsignedRSqrtEstimate` (`VRSQRTE` on integers).
pub(super) const fn rsqrt_estimate_u32(a: u64) -> u64 {
    if a & 0xc000_0000 == 0 {
        0xffff_ffff
    } else {
        (rsqrt_estimate(a >> 23) << 23) & 0xffff_ffff
    }
}

/// `FPRecipEstimate` for a single.
pub(super) fn recip_estimate_f32(a: u64, env: Env) -> Out {
    if let Some(out) = nan(a, env) {
        return out;
    }
    let mut flags = Flags::NONE;
    let a = flushed(a, env, &mut flags);
    let sign = a & B32::SIGN;
    let exp = (a >> 23) & 0xff;
    let fraction = a & B32::SIG_MASK;
    if exp == 0xff {
        return (sign, flags);
    }
    if exp == 0 && fraction == 0 {
        return (sign | B32::INF, flags | Flags::DIV_BY_ZERO);
    }
    // A subnormal that was not flushed is normalized first; only its top
    // bit can be clear while the reciprocal stays finite.
    let (exp, fraction) = if exp == 0 {
        if fraction & (1 << 22) == 0 {
            // Below 2^-128 the reciprocal overflows.
            let overflow = Flags::OVERFLOW | Flags::INEXACT;
            let to_inf = match env.round {
                Round::TiesEven | Round::TiesAway => true,
                Round::TowardPositive => sign == 0,
                Round::TowardNegative => sign != 0,
                Round::TowardZero => false,
            };
            let magnitude = if to_inf { B32::INF } else { B32::INF - 1 };
            return (sign | magnitude, flags | overflow);
        }
        (0i64, (fraction << 1) & B32::SIG_MASK)
    } else {
        (exp as i64, fraction)
    };
    if env.flush_outputs && exp >= 253 {
        return (sign, flags | Flags::UNDERFLOW);
    }
    let estimate = recip_estimate(256 | (fraction >> 15)) & 0xff;
    let result_exp = 253 - exp;
    let mut fraction = estimate << 15;
    let result_exp = if result_exp == 0 {
        fraction = (1 << 22) | (fraction >> 1);
        0
    } else if result_exp == -1 {
        fraction = (1 << 21) | (fraction >> 2);
        0
    } else {
        result_exp as u64
    };
    (sign | (result_exp << 23) | fraction, flags)
}

/// `FPRSqrtEstimate` for a single.
pub(super) fn rsqrt_estimate_f32(a: u64, env: Env) -> Out {
    if let Some(out) = nan(a, env) {
        return out;
    }
    let mut flags = Flags::NONE;
    let a = flushed(a, env, &mut flags);
    let sign = a & B32::SIGN;
    let mut exp = ((a >> 23) & 0xff) as i64;
    let mut fraction = a & B32::SIG_MASK;
    if exp == 0 && fraction == 0 {
        return (sign | B32::INF, flags | Flags::DIV_BY_ZERO);
    }
    if sign != 0 {
        return (B32::QUIET_NAN, flags | Flags::INVALID);
    }
    if exp == 0xff {
        return (0, flags);
    }
    if exp == 0 {
        while fraction & (1 << 22) == 0 {
            fraction <<= 1;
            exp -= 1;
        }
        fraction = (fraction << 1) & B32::SIG_MASK;
    }
    let scaled = if exp & 1 == 0 {
        256 | (fraction >> 15)
    } else {
        128 | (fraction >> 16)
    };
    let estimate = rsqrt_estimate(scaled) & 0xff;
    let result_exp = ((380 - exp) / 2) as u64;
    ((result_exp << 23) | (estimate << 15), flags)
}

fn is_inf(a: u64) -> bool {
    a & !B32::SIGN == B32::INF
}

/// `FPRecipStep` and `FPRSqrtStep` in AArch32: `2 - a*b` and
/// `(3 - a*b) / 2`. Infinity times zero counts as a zero product.
pub(super) fn step(a: u64, b: u64, rsqrt: bool, env: Env) -> Out {
    let mut flags = Flags::NONE;
    let (fa, fb) = (flushed(a, env, &mut flags), flushed(b, env, &mut flags));
    let zero = |v: u64| v & !B32::SIGN == 0;
    let any_nan = nan(a, env).is_some() || nan(b, env).is_some();
    let (product, f) = if !any_nan && ((is_inf(fa) && zero(fb)) || (zero(fa) && is_inf(fb))) {
        (0, flags)
    } else {
        vfp::mul(false, a, b, env)
    };
    if !rsqrt {
        let (value, g) = vfp::sub(false, 0x4000_0000, product, env);
        return (value, f | g);
    }
    if nan(product, env).is_some() || is_inf(product) {
        let (value, g) = vfp::sub(false, 0x4040_0000, product, env);
        return (value, f | g);
    }
    // Halve the exact difference before the single rounding. A double
    // holds 3 - product to within the sticky information a single needs.
    let exact = env.flush(false);
    let (wide, _) = rsemu_float::convert::<B32, B64>(product, exact);
    let (diff, g) = rsemu_float::sub::<B64>(0x4008_0000_0000_0000, wide, exact);
    let (half, _) = rsemu_float::mul::<B64>(diff, 0x3fe0_0000_0000_0000, exact);
    let (value, h) = rsemu_float::convert::<B64, B32>(half, env);
    let inexact = if g.contains(Flags::INEXACT) {
        Flags::INEXACT
    } else {
        Flags::NONE
    };
    (value, f | inexact | h)
}
