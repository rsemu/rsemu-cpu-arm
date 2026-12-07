//! The FPv4-SP / FPv5-SP / FPv5-DP floating-point extension: the register
//! file, `FPSCR`, and the Arm rules that wrap [`crate::float`].
//!
//! The arithmetic is not here. Every value this module computes comes out of
//! [`crate::float`], the crate's one software IEEE-754 implementation, because
//! `ROADMAP.md` §9.1 makes guest floating point bit-reproducible across hosts
//! and a second implementation of rounding would be a second set of bugs. What
//! *is* here is the paperwork that turns IEEE-754 into an Arm FPU:
//!
//! 1. **The register file.** Thirty-two single-precision registers `S0`–`S31`,
//!    which are also `D0`–`D15`: `Dk` is `S(2k+1):S(2k)`. A single-precision
//!    part still has the doublewords for the *transfer* instructions, and a
//!    double-precision one computes in them ([`Fpu::pair`]).
//! 2. **`FPSCR` as a [`float::Env`].** Every choice IEEE leaves open is a
//!    field of `Env`, and `Env::ARM` already spells Arm's answers; this module
//!    only decides which profile `FPSCR.DN` and `FPSCR.FZ` select and which
//!    direction `FPSCR.RMode` names.
//! 3. **The four rules that are Arm's pseudocode rather than IEEE's**, where
//!    calling `float` straight through would be subtly wrong: `FPMulAdd`'s
//!    operand order and its quiet-NaN-times-infinity override, `FPCompare`'s
//!    four-way `NZCV`, `FPMaxNum`'s substitution of an infinity for a quiet
//!    NaN, and the chained (twice-rounded) multiply-accumulates, which are
//!    *not* fused and must not be routed through `fma`.
//!
//! # What is implemented, and what is not
//!
//! Single precision — FPv4-SP as a Cortex-M4F has it, plus the FPv5 additions
//! a Cortex-M7 with the single-precision FPU has (`VSEL`, `VMAXNM`/`VMINNM`,
//! `VCVTA/N/P/M`, `VRINTA/N/P/M/X/Z/R`), selected per instance by
//! [`FpUnit`](super::FpUnit).
//!
//! **Double precision** is FPv5-DP-D16, the Cortex-M7 unit an STM32H7 has
//! ([`FpUnit::V5Dp`](super::FpUnit::V5Dp)): every data-processing instruction
//! at `.F64` — the arithmetic, the multiply-accumulates chained and fused,
//! `VSQRT`, `VCMP(E)`, `VMOV` immediate and register, `VCVT` between the two
//! precisions and between a double and an integer or a fixed-point value, and
//! the FPv5 group (`VSEL`, `VMAXNM`/`VMINNM`, `VRINT*`, `VCVTA/N/P/M`). The
//! rules above are written once over the `float` format and instantiated at
//! both precisions, so `FZ`, `DN`, `RMode` and the NaN rules cannot differ
//! between them. On the single-precision parts (FPv4-SP-D16, FPv5-SP-D16)
//! `MVFR0.D_Precision` reads zero and every double-precision data-processing
//! encoding is UNDEFINED, which is what those parts do.
//!
//! **`FPSCR.AHP` is RES0.** The alternative half-precision format is a second
//! encoding of binary16 with no infinities and no NaNs that only `VCVTB` and
//! `VCVTT` can reach. It is not implemented, so the bit reads back as zero
//! after a write and a guest can tell — which is the honest failure. Honouring
//! the write and then converting in the IEEE format would make every half
//! conversion quietly wrong instead. The IEEE half conversions (`AHP == 0`)
//! are implemented in full.
//!
//! **The exception-enable bits (`IDE`, `IXE`, `UFE`, `OFE`, `DZE`, `IOE`) are
//! RES0**, as they are on every Cortex-M part: trapped floating-point
//! exceptions are not implemented and `MVFR0.FP_Exception_Trapping` says so.
//! `Len` and `Stride` are RES0 too — short vectors are a VFPv2 feature no
//! M-profile part has — and so is `QC`, which needs Advanced SIMD.
//!
//! # Sources
//!
//! *ARMv7-M Architecture Reference Manual*, ARM DDI 0403E: A2.5 (the
//! floating-point data types and `FPSCR`), A6.4 and A7.5 (the encodings),
//! A7.7 (the per-instruction pseudocode and the shared `FPAdd`, `FPMul`,
//! `FPMulAdd`, `FPCompare`, `FPProcessNaN`, `FPProcessNaNs`,
//! `FPProcessNaNs3`, `FPRoundInt`, `FPToFixed`, `FixedToFP` and
//! `VFPExpandImm`), B1.5.7 (`FPCCR`, `FPCAR`, `FPDSCR` and lazy state
//! preservation), B3.2.20 (`CPACR`). The `MVFR0`/`MVFR1`/`MVFR2` values are
//! the Cortex-M4 and Cortex-M7 Technical Reference Manuals'. No emulator
//! source of any licence was consulted (`ROADMAP.md` §1).

use crate::float::{self, B16, B32, B64, Category, Env, Flags, Format, Round};

// ---------------------------------------------------------------------------
// The register file
// ---------------------------------------------------------------------------

/// How many single-precision registers a `D16` part has.
pub const S_COUNT: usize = 32;

/// The names a disassembler prints for them.
pub const S_NAMES: [&str; S_COUNT] = [
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
    "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27",
    "s28", "s29", "s30", "s31",
];

/// The floating-point register file and `FPSCR`.
///
/// `FPCCR`, `FPCAR` and `FPDSCR` are **not** here: they are memory-mapped
/// registers in the system block at `0xE000EF34`, so they live in
/// [`super::sys::Sys`] with the rest of the map. What is here is the state an
/// exception frame carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fpu {
    /// `S0`–`S31`. Architecturally UNKNOWN at reset, zero here.
    pub s: [u32; S_COUNT],
    /// `FPSCR`.
    pub fpscr: u32,
}

impl Fpu {
    /// The reset state.
    #[must_use]
    pub const fn new() -> Fpu {
        Fpu {
            s: [0; S_COUNT],
            fpscr: 0,
        }
    }

    /// Read `Sn`.
    #[inline]
    #[must_use]
    pub const fn s(&self, index: u8) -> u32 {
        self.s[(index & 31) as usize]
    }

    /// Write `Sn`.
    #[inline]
    pub const fn set_s(&mut self, index: u8, value: u32) {
        self.s[(index & 31) as usize] = value;
    }

    /// Read the doubleword whose low half is `Sn` — `Dk` is `pair(2k)`.
    ///
    /// `D0`–`D15` are not separate storage: `Dk` *is* `S(2k+1):S(2k)`, the
    /// high word in the odd register (DDI 0403E A2.5.1). The decoder names
    /// every double operand by its low single, so this takes that number.
    #[inline]
    #[must_use]
    pub const fn pair(&self, index: u8) -> u64 {
        let lo = self.s(index) as u64;
        let hi = self.s(index.wrapping_add(1)) as u64;
        (hi << 32) | lo
    }

    /// Write the doubleword whose low half is `Sn`.
    #[inline]
    pub const fn set_pair(&mut self, index: u8, value: u64) {
        self.set_s(index, value as u32);
        self.set_s(index.wrapping_add(1), (value >> 32) as u32);
    }

    /// [`Fpu::finish`] for a double-precision result.
    #[inline]
    pub fn finish_pair(&mut self, d: u8, value: u64, flags: Flags) {
        self.set_pair(d, value);
        accumulate(&mut self.fpscr, flags);
    }

    /// The environment the current `FPSCR` describes.
    #[inline]
    #[must_use]
    pub fn env(&self) -> Env {
        env(self.fpscr)
    }

    /// Write a result to `Sd` and fold the exceptions it raised into `FPSCR`,
    /// which is what almost every data-processing instruction ends with.
    #[inline]
    pub fn finish(&mut self, d: u8, value: u32, flags: Flags) {
        self.set_s(d, value);
        accumulate(&mut self.fpscr, flags);
    }
}

impl Default for Fpu {
    fn default() -> Fpu {
        Fpu::new()
    }
}

// ---------------------------------------------------------------------------
// FPSCR
// ---------------------------------------------------------------------------

/// The `FPSCR` bits (DDI 0403E A2.5.3).
pub mod fpscr {
    /// Negative condition flag, written by `VCMP`.
    pub const N: u32 = 1 << 31;
    /// Zero condition flag.
    pub const Z: u32 = 1 << 30;
    /// Carry condition flag.
    pub const C: u32 = 1 << 29;
    /// Overflow condition flag.
    pub const V: u32 = 1 << 28;
    /// Alternative half-precision. **RES0 here** — see the module docs.
    pub const AHP: u32 = 1 << 26;
    /// Default NaN mode.
    pub const DN: u32 = 1 << 25;
    /// Flush-to-zero mode.
    pub const FZ: u32 = 1 << 24;
    /// The low bit of the rounding-mode field.
    pub const RMODE_SHIFT: u32 = 22;
    /// The rounding-mode field, in place.
    pub const RMODE: u32 = 3 << RMODE_SHIFT;
    /// Input denormal, cumulative.
    pub const IDC: u32 = 1 << 7;
    /// Inexact, cumulative.
    pub const IXC: u32 = 1 << 4;
    /// Underflow, cumulative.
    pub const UFC: u32 = 1 << 3;
    /// Overflow, cumulative.
    pub const OFC: u32 = 1 << 2;
    /// Divide by zero, cumulative.
    pub const DZC: u32 = 1 << 1;
    /// Invalid operation, cumulative.
    pub const IOC: u32 = 1 << 0;

    /// The four condition flags together.
    pub const FLAGS: u32 = N | Z | C | V;
    /// The six cumulative exception bits together.
    pub const CUMULATIVE: u32 = IDC | IXC | UFC | OFC | DZC | IOC;
    /// Every bit a `VMSR` may set.
    ///
    /// `AHP`, the six trap enables, `Len`, `Stride` and `QC` are all absent:
    /// each is RES0 on this core and the module docs say why for each.
    pub const WRITABLE: u32 = FLAGS | DN | FZ | RMODE | CUMULATIVE;
}

/// The rounding direction `FPSCR.RMode` selects.
///
/// **Not** the order [`Round`] declares them in, and not x86's: `00` nearest
/// even, `01` toward `+∞`, `10` toward `−∞`, `11` toward zero. Assuming
/// otherwise gives a core that rounds up where the guest asked for down, and
/// no ordinary test finds it.
#[must_use]
pub const fn rounding(fpscr: u32) -> Round {
    match (fpscr >> fpscr::RMODE_SHIFT) & 3 {
        0b00 => Round::TiesEven,
        0b01 => Round::TowardPositive,
        0b10 => Round::TowardNegative,
        _ => Round::TowardZero,
    }
}

/// The floating-point environment `FPSCR` describes.
#[must_use]
pub fn env(fpscr: u32) -> Env {
    let base = if fpscr & fpscr::DN != 0 {
        Env::ARM_DEFAULT_NAN
    } else {
        Env::ARM
    };
    base.round(rounding(fpscr)).flush(fpscr & fpscr::FZ != 0)
}

/// Fold a set of exceptions into `FPSCR`'s cumulative bits.
///
/// The flags are sticky: an operation only ever sets them and nothing but a
/// `VMSR` clears one (IEEE 754-2019 §7.1). `FPSCR`'s cumulative bits are in
/// the same order as `FPSR`'s, which is why this is
/// [`Flags::to_fpsr`](crate::float::Flags::to_fpsr) and not a fourth encoding.
#[inline]
pub fn accumulate(fpscr: &mut u32, flags: Flags) {
    *fpscr |= flags.to_fpsr();
}

// ---------------------------------------------------------------------------
// The arithmetic, all of it through `crate::float`
// ---------------------------------------------------------------------------

// Every rule below is written once, generic over the `float` format, and
// instantiated twice: the `u32` functions are single precision and the
// functions ending in `64` are double precision (FPv5-DP-D16). `FPSCR.FZ`,
// `FPSCR.DN` and `FPSCR.RMode` mean the same thing at both precisions
// (DDI 0403E A2.5.3), so one `Env` serves both. A single travels through
// `float` in the low 32 bits of a `u64`, which is how `float` holds one.

/// The sign bit of a single.
const SIGN: u32 = 1 << 31;

/// Whether `v` is an infinity of either sign.
fn is_inf<F: Format>(v: u64) -> bool {
    matches!(
        float::classify::<F>(v),
        Category::NegativeInfinity | Category::PositiveInfinity
    )
}

/// Whether `v` is a zero of either sign.
fn is_zero<F: Format>(v: u64) -> bool {
    matches!(
        float::classify::<F>(v),
        Category::NegativeZero | Category::PositiveZero
    )
}

/// `FPNeg`: flip the sign bit, and nothing else.
///
/// Not an arithmetic negation — it neither quietens a NaN nor raises an
/// exception, which is why `VNEG` of a signaling NaN leaves it signaling
/// (DDI 0403E A7.7.226).
#[must_use]
#[inline]
pub const fn neg(a: u32) -> u32 {
    a ^ SIGN
}

/// `FPAbs`: clear the sign bit, with the same caveat as [`neg`].
#[must_use]
#[inline]
pub const fn abs(a: u32) -> u32 {
    a & !SIGN
}

/// [`neg`] for a double.
#[must_use]
#[inline]
pub const fn neg64(a: u64) -> u64 {
    a ^ (1 << 63)
}

/// [`abs`] for a double.
#[must_use]
#[inline]
pub const fn abs64(a: u64) -> u64 {
    a & !(1 << 63)
}

/// Classify a single.
#[must_use]
#[inline]
pub fn classify(a: u32) -> Category {
    float::classify::<B32>(u64::from(a))
}

/// Classify a double.
#[must_use]
#[inline]
pub fn classify64(a: u64) -> Category {
    float::classify::<B64>(a)
}

/// Narrow a `float` result back to a single.
#[inline]
fn single((v, f): (u64, Flags)) -> (u32, Flags) {
    (v as u32, f)
}

/// `a + b`.
#[must_use]
pub fn add(a: u32, b: u32, env: Env) -> (u32, Flags) {
    single(float::add::<B32>(u64::from(a), u64::from(b), env))
}

/// `a - b`.
#[must_use]
pub fn sub(a: u32, b: u32, env: Env) -> (u32, Flags) {
    single(float::sub::<B32>(u64::from(a), u64::from(b), env))
}

/// `a * b`.
#[must_use]
pub fn mul(a: u32, b: u32, env: Env) -> (u32, Flags) {
    single(float::mul::<B32>(u64::from(a), u64::from(b), env))
}

/// `a / b`.
#[must_use]
pub fn div(a: u32, b: u32, env: Env) -> (u32, Flags) {
    single(float::div::<B32>(u64::from(a), u64::from(b), env))
}

/// `sqrt(a)`.
#[must_use]
pub fn sqrt(a: u32, env: Env) -> (u32, Flags) {
    single(float::sqrt::<B32>(u64::from(a), env))
}

/// `FPRoundInt`: round to an integral value, staying in the format.
///
/// `signal_inexact` is `VRINTX`'s and nothing else's — `VRINTR` and the
/// explicit-mode `VRINTA/N/P/M/Z` are all "exact" in IEEE's vocabulary, which
/// means they do *not* raise inexact for a value they changed.
#[must_use]
pub fn round_int(a: u32, env: Env, signal_inexact: bool) -> (u32, Flags) {
    single(float::round_to_integral::<B32>(
        u64::from(a),
        env,
        signal_inexact,
    ))
}

/// [`round_int`] for a double.
#[must_use]
pub fn round_int64(a: u64, env: Env, signal_inexact: bool) -> (u64, Flags) {
    float::round_to_integral::<B64>(a, env, signal_inexact)
}

/// `FPMaxNum`/`FPMinNum`, which is `VMAXNM`/`VMINNM` (FPv5).
///
/// DDI 0403E writes it as a substitution followed by `FPMax`, and it is
/// written that way here for the same reason: only a *quiet* NaN is replaced,
/// only when the other operand is not also one, and a signaling NaN still
/// reaches `FPMax` and still raises invalid there. Reaching for `float`'s
/// `MinMax::NonNan` instead would get the signaling case wrong, because that
/// rule returns the other operand for any NaN at all.
#[must_use]
pub fn max_min_num(a: u32, b: u32, want_min: bool, env: Env) -> (u32, Flags) {
    single(max_min_num_g::<B32>(
        u64::from(a),
        u64::from(b),
        want_min,
        env,
    ))
}

/// [`max_min_num`] for doubles.
#[must_use]
pub fn max_min_num64(a: u64, b: u64, want_min: bool, env: Env) -> (u64, Flags) {
    max_min_num_g::<B64>(a, b, want_min, env)
}

/// `FPMaxNum`/`FPMinNum` at either precision.
fn max_min_num_g<F: Format>(a: u64, b: u64, want_min: bool, env: Env) -> (u64, Flags) {
    let quiet = |v: u64| float::classify::<F>(v) == Category::QuietNan;
    // The identity element: `−∞` for a maximum, `+∞` for a minimum.
    let identity = if want_min { F::INF } else { F::INF | F::SIGN };
    let (a, b) = match (quiet(a), quiet(b)) {
        (true, false) => (identity, b),
        (false, true) => (a, identity),
        _ => (a, b),
    };
    if want_min {
        float::min::<F>(a, b, env)
    } else {
        float::max::<F>(a, b, env)
    }
}

/// `FPMulAdd(addend, op1, op2)`: `addend + op1 × op2`, rounded **once**.
///
/// Two things here are Arm's and not IEEE's, and both are why this is not a
/// call straight through to `float::fma`:
///
/// * **The NaN order puts the addend first.** `FPProcessNaNs3` looks for a
///   signaling NaN in the addend, then `op1`, then `op2`, and only then for a
///   quiet one in the same order. `float::fma`'s arguments are `a × b + c`,
///   which would put the addend last and return a different payload from real
///   silicon.
/// * **A quiet-NaN addend loses to `∞ × 0`.** If the addend is a quiet NaN
///   *and* the product is `∞ × 0`, the result is the default NaN with invalid
///   raised; the propagation is overridden. Nothing in IEEE 754 predicts that.
#[must_use]
pub fn mul_add(addend: u32, op1: u32, op2: u32, env: Env) -> (u32, Flags) {
    single(mul_add_g::<B32>(
        u64::from(addend),
        u64::from(op1),
        u64::from(op2),
        env,
    ))
}

/// [`mul_add`] for doubles.
#[must_use]
pub fn mul_add64(addend: u64, op1: u64, op2: u64, env: Env) -> (u64, Flags) {
    mul_add_g::<B64>(addend, op1, op2, env)
}

/// `FPMulAdd` at either precision.
fn mul_add_g<F: Format>(addend: u64, op1: u64, op2: u64, env: Env) -> (u64, Flags) {
    if float::classify::<F>(addend) == Category::QuietNan
        && ((is_inf::<F>(op1) && is_zero::<F>(op2)) || (is_zero::<F>(op1) && is_inf::<F>(op2)))
    {
        return (default_nan::<F>(env), Flags::INVALID);
    }
    if let Some(result) = process_nans3::<F>([addend, op1, op2], env) {
        return result;
    }
    float::fma::<F>(op1, op2, addend, env)
}

/// `FPProcessNaNs3`: which NaN a three-operand instruction returns, or `None`
/// when no operand is a NaN and the caller should do arithmetic.
fn process_nans3<F: Format>(ops: [u64; 3], env: Env) -> Option<(u64, Flags)> {
    let class = |v: u64| float::classify::<F>(v);
    let signaling = ops.iter().any(|&v| class(v) == Category::SignalingNan);
    let flags = if signaling {
        Flags::INVALID
    } else {
        Flags::NONE
    };
    let pick = ops
        .iter()
        .find(|&&v| class(v) == Category::SignalingNan)
        .or_else(|| ops.iter().find(|&&v| class(v) == Category::QuietNan))?;
    if env.nan.propagate == float::Propagate::Default {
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

/// `FPCompare`: the four `FPSCR` condition bits a comparison writes.
///
/// The four results are **not** the integer comparison's: *unordered* is
/// `0b0011`, which sets `C` and `V` both, so `VMRS APSR_nzcv` followed by
/// `BVS` is the "was a NaN involved" test and `BHS` is "greater or equal or
/// unordered". Deriving these from a subtraction gets every one of them wrong.
///
/// `signal_all` is `VCMPE`: it raises invalid for a quiet NaN too, where
/// `VCMP` raises only for a signaling one.
#[must_use]
pub fn compare(a: u32, b: u32, signal_all: bool, env: Env) -> (u32, Flags) {
    compare_g::<B32>(u64::from(a), u64::from(b), signal_all, env)
}

/// [`compare`] for doubles.
#[must_use]
pub fn compare64(a: u64, b: u64, signal_all: bool, env: Env) -> (u32, Flags) {
    compare_g::<B64>(a, b, signal_all, env)
}

/// `FPCompare` at either precision.
fn compare_g<F: Format>(a: u64, b: u64, signal_all: bool, env: Env) -> (u32, Flags) {
    use core::cmp::Ordering;
    let mut flags = Flags::NONE;
    // `FPCompare` unpacks its operands *through* `FPSCR`, so flush-to-zero
    // applies here as it does to arithmetic: with `FZ` set, a subnormal
    // compares equal to a zero of the same sign and sets `IDC`. A comparison
    // that read the raw encodings would call the same pair unequal.
    let mut flush = |v: u64| {
        let subnormal = matches!(
            float::classify::<F>(v),
            Category::NegativeSubnormal | Category::PositiveSubnormal
        );
        if subnormal && env.subnormal_inputs.flushes() {
            if env.subnormal_inputs.reports() {
                flags |= Flags::DENORMAL;
            }
            v & F::SIGN
        } else {
            v
        }
    };
    let (a, b) = (flush(a), flush(b));
    let nzcv = match float::compare::<F>(a, b) {
        Some(Ordering::Equal) => fpscr::Z | fpscr::C,
        Some(Ordering::Less) => fpscr::N,
        Some(Ordering::Greater) => fpscr::C,
        None => {
            let snan = float::classify::<F>(a) == Category::SignalingNan
                || float::classify::<F>(b) == Category::SignalingNan;
            if snan || signal_all {
                flags |= Flags::INVALID;
            }
            fpscr::C | fpscr::V
        }
    };
    (nzcv, flags)
}

/// `VCVT.F64.F32`: a single to a double.
///
/// Exact for every finite single, but not free of exceptions: `FPSCR.FZ`
/// flushes a subnormal operand (with `IDC`), a signaling NaN raises invalid
/// and comes back quiet with its payload shifted up into the wider fraction,
/// and `FPSCR.DN` replaces any NaN with the default one (DDI 0403E A7.7,
/// `VCVT (between double-precision and single-precision)`, and A2.5's
/// `FPConvert`).
#[must_use]
pub fn single_to_double(a: u32, env: Env) -> (u64, Flags) {
    float::convert::<B32, B64>(u64::from(a), env)
}

/// `VCVT.F32.F64`: a double to a single, rounded in the `FPSCR` mode, with
/// overflow, underflow and flush-to-zero on the result as for any other
/// single-precision result.
#[must_use]
pub fn double_to_single(a: u64, env: Env) -> (u32, Flags) {
    single(float::convert::<B64, B32>(a, env))
}

/// `VCVTB`/`VCVTT` half to single.
///
/// Flush-to-zero never applies to a half-precision *operand*: `FPSCR.FZ` is
/// defined on single precision, and every subnormal half is exactly
/// representable as a *normal* single, so flushing it would throw away a value
/// the destination format holds perfectly well.
#[must_use]
pub fn half_to_single(half: u16, env: Env) -> (u32, Flags) {
    single(float::convert::<B16, B32>(
        u64::from(half),
        env.flush(false),
    ))
}

/// `VCVTB`/`VCVTT` single to half, with the same rule about flushing.
#[must_use]
pub fn single_to_half(value: u32, env: Env) -> (u16, Flags) {
    let (v, f) = float::convert::<B32, B16>(u64::from(value), env.flush(false));
    (v as u16, f)
}

/// `FPToFixed`: float to a `bits`-wide integer, scaled by `2^fbits`.
///
/// Out of range saturates and a NaN gives zero, both with invalid raised —
/// [`float::IntOverflow::SaturateNanZero`], which `Env::ARM` already carries.
/// The result is returned in the low `bits` of a word because that is where a
/// `VCVT` leaves it in `Sd`.
#[must_use]
pub fn to_fixed(value: u32, bits: u32, unsigned: bool, fbits: u32, env: Env) -> (u32, Flags) {
    let (scaled, mut flags) = scale_by_pow2(value, fbits as i32, env);
    let out = if unsigned {
        let (v, f) = float::to_unsigned::<B32>(u64::from(scaled), bits, env);
        flags |= f;
        v as u32
    } else {
        let (v, f) = float::to_signed::<B32>(u64::from(scaled), bits, env);
        flags |= f;
        v as u32
    };
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    };
    (out & mask, flags)
}

/// `FixedToFP`: a `bits`-wide integer scaled by `2^-fbits`, to a single.
///
/// The two steps round once between them for every width this core can name:
/// a 32-bit integer rounds to binary32 in [`float::from_signed`], and the
/// subsequent scaling by a power of two is exact, because no `VCVT` encoding
/// can express an `fbits` large enough to push the result into the subnormal
/// range.
#[must_use]
pub fn from_fixed(value: u32, bits: u32, unsigned: bool, fbits: u32, env: Env) -> (u32, Flags) {
    let (v, mut flags) = if unsigned {
        let masked = if bits >= 32 {
            u64::from(value)
        } else {
            u64::from(value) & ((1 << bits) - 1)
        };
        single(float::from_unsigned::<B32>(masked, bits, env))
    } else {
        single(float::from_signed::<B32>(
            sign_extend(value, bits),
            bits,
            env,
        ))
    };
    let (out, f) = scale_by_pow2(v, -(fbits as i32), env);
    flags |= f;
    (out, flags)
}

/// Sign-extend the low `bits` of `value` to a full `i64`.
///
/// `bits` is 16 or 32 — the two fixed-point container widths a `VCVT` can
/// name — so the shift is always in range.
const fn sign_extend(value: u32, bits: u32) -> i64 {
    if bits >= 32 {
        return value as i32 as i64;
    }
    let v = (value as u64) << (64 - bits);
    (v as i64) >> (64 - bits)
}

/// Scale by `2^shift`, for the fixed-point conversions.
///
/// A real multiply rather than an exponent poke, because the overflow and
/// underflow a conversion at an extreme scale genuinely can produce then come
/// out of the same rounding step as everything else. `FixedToFP` and
/// `FPToFixed` both spell it as a multiplication too. The count is at most
/// thirty-two, so the loop is bounded by the encoding.
#[must_use]
pub fn scale_by_pow2(value: u32, shift: i32, env: Env) -> (u32, Flags) {
    /// `2.0`.
    const TWO: u32 = 0x4000_0000;
    /// `0.5`.
    const HALF: u32 = 0x3f00_0000;
    let (step, count) = if shift >= 0 {
        (TWO, shift)
    } else {
        (HALF, -shift)
    };
    let mut out = value;
    let mut flags = Flags::NONE;
    for _ in 0..count {
        let (v, f) = mul(out, step, env);
        out = v;
        flags |= f;
    }
    (out, flags)
}

/// `VFPExpandImm` for single precision (DDI 0403E A7.7.239).
///
/// The eight-bit field is a sign, a three-bit exponent offset from `1.0` and a
/// four-bit significand: `imm8<7> : NOT(imm8<6>) : Replicate(imm8<6>, 5) :
/// imm8<5:4> : imm8<3:0> : Zeros(19)`.
#[must_use]
pub const fn expand_imm(imm8: u8) -> u32 {
    let imm8 = imm8 as u32;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let replicated: u32 = if b6 != 0 { 0x1f } else { 0 };
    let exp = ((b6 ^ 1) << 7) | (replicated << 2) | ((imm8 >> 4) & 3);
    let frac = (imm8 & 0xf) << 19;
    (sign << 31) | (exp << 23) | frac
}

// ---------------------------------------------------------------------------
// The instructions' arithmetic, as functions of their operands
// ---------------------------------------------------------------------------
//
// One description of what each floating-point instruction computes, shared by
// the interpreter (`exec`'s `fp_instruction`) and the translated engines'
// helpers (`lift`, `helpers`): each takes the register values and the
// environment `FPSCR` describes and returns the result and the exceptions it
// raised, so the two cannot drift apart.

use super::fpisa::{DataOp, FpInsn, RoundMode, UnaryOp};

/// `Sd op= Sn, Sm` for every [`DataOp`]: `d` is `Sd`'s value before the
/// instruction, which only the accumulating forms read.
///
/// The chained forms are deliberately two operations: `VMLA` is
/// `FPAdd(Sd, FPMul(Sn, Sm))` and rounds twice. `VFMA` and its three siblings
/// are the fused ones (DDI 0403E A7.7.224, A7.7.227).
#[must_use]
pub fn data(op: DataOp, d: u32, n: u32, m: u32, env: Env) -> (u32, Flags) {
    single(data_g::<B32>(
        op,
        u64::from(d),
        u64::from(n),
        u64::from(m),
        env,
    ))
}

/// [`data`] for doubles: `Dd op= Dn, Dm`.
#[must_use]
pub fn data64(op: DataOp, d: u64, n: u64, m: u64, env: Env) -> (u64, Flags) {
    data_g::<B64>(op, d, n, m, env)
}

/// Every [`DataOp`] at either precision.
fn data_g<F: Format>(op: DataOp, d: u64, n: u64, m: u64, env: Env) -> (u64, Flags) {
    let (a, b, c) = (d, n, m);
    let neg = neg_g::<F>;
    let chained = |acc: u64, negate_product: bool| {
        let (p, f1) = float::mul::<F>(b, c, env);
        let p = if negate_product { neg(p) } else { p };
        let (v, f2) = float::add::<F>(acc, p, env);
        (v, f1 | f2)
    };
    match op {
        DataOp::Add => float::add::<F>(b, c, env),
        DataOp::Sub => float::sub::<F>(b, c, env),
        DataOp::Mul => float::mul::<F>(b, c, env),
        DataOp::Nmul => {
            let (v, f) = float::mul::<F>(b, c, env);
            (neg(v), f)
        }
        DataOp::Div => float::div::<F>(b, c, env),
        DataOp::Mla => chained(a, false),
        DataOp::Mls => chained(a, true),
        DataOp::Nmla => chained(neg(a), true),
        DataOp::Nmls => chained(neg(a), false),
        DataOp::Fma => mul_add_g::<F>(a, b, c, env),
        DataOp::Fms => mul_add_g::<F>(a, neg(b), c, env),
        DataOp::Fnma => mul_add_g::<F>(neg(a), neg(b), c, env),
        DataOp::Fnms => mul_add_g::<F>(neg(a), b, c, env),
        DataOp::Maxnm => max_min_num_g::<F>(b, c, false, env),
        DataOp::Minnm => max_min_num_g::<F>(b, c, true, env),
    }
}

/// `FPNeg` at either precision.
const fn neg_g<F: Format>(a: u64) -> u64 {
    a ^ F::SIGN
}

/// `Sd = op Sm` for every [`UnaryOp`].
///
/// `VMOV`, `VABS` and `VNEG` are bit operations: they raise nothing, they do
/// not quieten a signaling NaN, and flush-to-zero does not touch them.
#[must_use]
pub fn unary(op: UnaryOp, a: u32, env: Env) -> (u32, Flags) {
    single(unary_g::<B32>(op, u64::from(a), env))
}

/// [`unary`] for doubles: `Dd = op Dm`.
#[must_use]
pub fn unary64(op: UnaryOp, a: u64, env: Env) -> (u64, Flags) {
    unary_g::<B64>(op, a, env)
}

/// Every [`UnaryOp`] at either precision.
fn unary_g<F: Format>(op: UnaryOp, a: u64, env: Env) -> (u64, Flags) {
    let round_int = |env, signal| float::round_to_integral::<F>(a, env, signal);
    match op {
        UnaryOp::Mov => (a, Flags::NONE),
        UnaryOp::Abs => (a & !F::SIGN, Flags::NONE),
        UnaryOp::Neg => (neg_g::<F>(a), Flags::NONE),
        UnaryOp::Sqrt => float::sqrt::<F>(a, env),
        UnaryOp::RintR => round_int(env, false),
        UnaryOp::RintZ => round_int(env.round(Round::TowardZero), false),
        UnaryOp::RintX => round_int(env, true),
    }
}

/// `VCVT`/`VCVTR` between a single and a 32-bit integer
/// ([`FpInsn::CvtInt`]).
#[must_use]
pub fn cvt_int(a: u32, to_int: bool, signed: bool, round_zero: bool, env: Env) -> (u32, Flags) {
    if to_int {
        let env = if round_zero {
            env.round(Round::TowardZero)
        } else {
            env
        };
        to_fixed(a, 32, !signed, 0, env)
    } else {
        from_fixed(a, 32, !signed, 0, env)
    }
}

/// `VCVTA/N/P/M` to a 32-bit integer ([`FpInsn::CvtMode`]).
#[must_use]
pub fn cvt_mode(mode: RoundMode, a: u32, signed: bool, env: Env) -> (u32, Flags) {
    to_fixed(a, 32, !signed, 0, env.round(mode.round()))
}

/// `VRINTA/N/P/M` ([`FpInsn::RintMode`]).
#[must_use]
pub fn rint_mode(mode: RoundMode, a: u32, env: Env) -> (u32, Flags) {
    round_int(a, env.round(mode.round()), false)
}

/// `VCVT` between a single and a fixed-point value in the same register
/// ([`FpInsn::CvtFixed`]).
#[must_use]
pub fn cvt_fixed(
    a: u32,
    to_fixed_point: bool,
    unsigned: bool,
    wide: bool,
    frac: u8,
    env: Env,
) -> (u32, Flags) {
    let bits = if wide { 32 } else { 16 };
    if to_fixed_point {
        // Float to fixed always rounds toward zero; there is no `VCVTR` form
        // of this one.
        to_fixed(
            a,
            bits,
            unsigned,
            u32::from(frac),
            env.round(Round::TowardZero),
        )
    } else {
        from_fixed(a, bits, unsigned, u32::from(frac), env)
    }
}

/// `VCVTB`/`VCVTT` ([`FpInsn::CvtHalf`]): `m` is `Sm`'s value and `d` is
/// `Sd`'s before the instruction, whose other half a conversion to half
/// precision keeps — which is what makes `VCVTB`/`VCVTT` a pair.
#[must_use]
pub fn cvt_half(m: u32, d: u32, to_half: bool, top: bool, env: Env) -> (u32, Flags) {
    if to_half {
        let (half, flags) = single_to_half(m, env);
        let value = if top {
            (d & 0x0000_ffff) | (u32::from(half) << 16)
        } else {
            (d & 0xffff_0000) | u32::from(half)
        };
        (value, flags)
    } else {
        let half = if top { (m >> 16) as u16 } else { m as u16 };
        half_to_single(half, env)
    }
}

/// `VCVT`/`VCVTR` from a double to a 32-bit integer in `Sd`
/// ([`FpInsn::CvtInt`] with `double` and `to_int`).
///
/// `FPToFixed` with no fraction bits, at double precision: out of range
/// saturates and a NaN gives zero, both raising only invalid, and `FPSCR.FZ`
/// flushes a subnormal operand with `IDC` (DDI 0403E A7.7, `VCVT, VCVTR
/// (between floating-point and integer)`).
#[must_use]
pub fn to_int64(a: u64, signed: bool, round_zero: bool, env: Env) -> (u32, Flags) {
    let env = if round_zero {
        env.round(Round::TowardZero)
    } else {
        env
    };
    let (v, f) = to_fixed_g::<B64>(a, 32, !signed, 0, env);
    (v as u32, f)
}

/// `VCVT.F64.S32`/`.U32`: a 32-bit integer in `Sm` to a double, which is
/// always exact — every 32-bit integer is a double.
#[must_use]
pub fn from_int64(a: u32, signed: bool, env: Env) -> (u64, Flags) {
    from_fixed_g::<B64>(u64::from(a), 32, !signed, 0, env)
}

/// `VCVTA/N/P/M.S32.F64` and the unsigned forms: a double to a 32-bit
/// integer at the mode the instruction names.
#[must_use]
pub fn cvt_mode64(mode: RoundMode, a: u64, signed: bool, env: Env) -> (u32, Flags) {
    let (v, f) = to_fixed_g::<B64>(a, 32, !signed, 0, env.round(mode.round()));
    (v as u32, f)
}

/// `VRINTA/N/P/M.F64`.
#[must_use]
pub fn rint_mode64(mode: RoundMode, a: u64, env: Env) -> (u64, Flags) {
    round_int64(a, env.round(mode.round()), false)
}

/// `VCVT` between a double and a fixed-point value in the same `Dd`
/// ([`FpInsn::CvtFixed`] with `double`).
///
/// DDI 0403E A7.7, `VCVT (between floating-point and fixed-point)`: the
/// fixed-point operand is the low `size` bits of `Dd`, and a result is
/// written back sign- or zero-extended to the full sixty-four bits —
/// `D[d] = if unsigned then ZeroExtend(result, 64) else SignExtend(result,
/// 64)`. The scaling by `2^fbits` is exact and the value is rounded once,
/// toward zero for float to fixed and in the `FPSCR` mode for fixed to float.
#[must_use]
pub fn cvt_fixed64(
    a: u64,
    to_fixed_point: bool,
    unsigned: bool,
    wide: bool,
    frac: u8,
    env: Env,
) -> (u64, Flags) {
    let bits = if wide { 32 } else { 16 };
    if to_fixed_point {
        to_fixed_g::<B64>(
            a,
            bits,
            unsigned,
            u32::from(frac),
            env.round(Round::TowardZero),
        )
    } else {
        from_fixed_g::<B64>(a, bits, unsigned, u32::from(frac), env)
    }
}

/// `FPToFixed` at either precision: `value × 2^fbits` rounded once to a
/// `bits`-wide integer, returned zero-extended (unsigned) or sign-extended
/// (signed) to sixty-four bits. The scaling moves the exponent, so a value
/// near the top of the format saturates with invalid alone rather than first
/// overflowing to an infinity.
fn to_fixed_g<F: Format>(
    value: u64,
    bits: u32,
    unsigned: bool,
    fbits: u32,
    env: Env,
) -> (u64, Flags) {
    if unsigned {
        float::to_unsigned_fixed::<F>(value, bits, fbits, env)
    } else {
        let (v, f) = float::to_signed_fixed::<F>(value, bits, fbits, env);
        (v as u64, f)
    }
}

/// `FixedToFP` at either precision: the low `bits` of `value`, as a signed or
/// unsigned integer, times `2^-fbits`, rounded once.
fn from_fixed_g<F: Format>(
    value: u64,
    bits: u32,
    unsigned: bool,
    fbits: u32,
    env: Env,
) -> (u64, Flags) {
    if unsigned {
        float::from_unsigned_fixed::<F>(value, bits, fbits, env)
    } else {
        float::from_signed_fixed::<F>(value as i64, bits, fbits, env)
    }
}

/// `VFPExpandImm` for double precision (DDI 0403E A7.7.239): the same eight
/// bits as [`expand_imm`], with the exponent replicated to eleven bits —
/// `imm8<7> : NOT(imm8<6>) : Replicate(imm8<6>, 8) : imm8<5:4> : imm8<3:0> :
/// Zeros(48)`.
#[must_use]
pub const fn expand_imm64(imm8: u8) -> u64 {
    let imm8 = imm8 as u64;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let replicated: u64 = if b6 != 0 { 0xff } else { 0 };
    let exp = ((b6 ^ 1) << 10) | (replicated << 2) | ((imm8 >> 4) & 3);
    let frac = (imm8 & 0xf) << 48;
    (sign << 63) | (exp << 52) | frac
}

/// The cycles an instruction takes beyond the one every instruction is
/// charged: the Cortex-M4 TRM's floating-point timings — fourteen for `VDIV`
/// and `VSQRT`, three for the multiply-accumulates, two for a `VMOV` of a
/// pair of core registers. A transfer's words are charged by its accesses.
#[must_use]
pub const fn extra_cycles(insn: FpInsn) -> u64 {
    match insn {
        FpInsn::Data { op, .. } => match op {
            DataOp::Div => 13,
            DataOp::Mla
            | DataOp::Mls
            | DataOp::Nmla
            | DataOp::Nmls
            | DataOp::Fma
            | DataOp::Fms
            | DataOp::Fnma
            | DataOp::Fnms => 2,
            _ => 0,
        },
        FpInsn::Unary {
            op: UnaryOp::Sqrt, ..
        } => 13,
        FpInsn::MovCore2 { .. } => 1,
        _ => 0,
    }
}
